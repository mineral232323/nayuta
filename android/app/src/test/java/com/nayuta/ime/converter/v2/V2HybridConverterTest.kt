package com.nayuta.ime.converter.v2

import com.nayuta.ime.converter.bert.RefinerOutput
import com.nayuta.ime.converter.bert.RefinerPathRequest
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [V2HybridConverter] の振る舞いを、偽の [V2Backend] / [V2PathRefiner] で検証する。
 *
 * `.so` も `.nv2b` も ONNX も使わないので JVM 単体テストとして動く。固定する仕様:
 *
 * - `hybrid_gated` のカスケード条件（上位 2 本のスコア差が 2000 未満でだけ Stage 2）
 * - Stage 2 の勝者を先頭に置くこと（表記の差し替えはしない）
 * - ユーザー辞書・英単語・数詞の候補順序
 * - `segments()` の候補 0 番が採用表記であること
 * - 文脈（`context` / `rightContext`）の転送
 * - ネイティブが無いときのかなフォールバック
 */
class V2HybridConverterTest {

    // ------------------------------------------------------------------
    // 偽物
    // ------------------------------------------------------------------

    private class FakeBackend(
        private val paths: List<V2DecodedPath> = emptyList(),
        private val candidates: Map<String, List<V2Candidate>> = emptyMap(),
        private val knownPairs: Set<Pair<String, String>> = emptySet(),
    ) : V2Backend {
        var decodeCalls = 0
        var closed = false
        var lastBoundary: FloatArray? = null
        var lastKatakana: FloatArray? = null
        var lastMaxPaths = -1
        var lastLeftRightId = -1

        override fun decodeNbest(
            reading: String,
            boundaryProbs: FloatArray?,
            katakanaProbs: FloatArray?,
            leftSemIds: IntArray?,
            leftIsFunc: ByteArray?,
            leftRightId: Int,
            seedSurface: String?,
            seedLemma: String?,
            seedParticle: String?,
            maxPaths: Int,
        ): List<V2DecodedPath> {
            decodeCalls++
            lastBoundary = boundaryProbs
            lastKatakana = katakanaProbs
            lastMaxPaths = maxPaths
            lastLeftRightId = leftRightId
            return paths
        }

        override fun candidatesFor(reading: String, maxCands: Int): List<V2Candidate> =
            candidates[reading].orEmpty().take(maxCands)

        override fun containsPair(reading: String, surface: String): Boolean =
            (reading to surface) in knownPairs

        override fun close() {
            closed = true
        }
    }

    private class FakeRefiner(
        private val outputs: (List<RefinerPathRequest>) -> List<RefinerOutput>,
        override val maxCandidates: Int = 8,
        override val pathWCost: Float = 0.819f,
        override val pathWHead: Float = 1.085f,
        override val pathWErr: Float = 0f,
        override val pathWCand: Float = 0f,
    ) : V2PathRefiner {
        var calls = 0
        var lastContext: String? = null
        var lastRightContext: String? = null
        var lastPaths: List<RefinerPathRequest> = emptyList()

        override fun refineBatch(
            context: String,
            rightContext: String,
            paths: List<RefinerPathRequest>,
        ): List<RefinerOutput> {
            calls++
            lastContext = context
            lastRightContext = rightContext
            lastPaths = paths
            return outputs(paths)
        }
    }

    private class FakeBoundary(
        private val boundary: FloatArray,
        private val katakana: FloatArray?,
    ) : V2BoundaryPredictor {
        var calls = 0
        var lastReading: String? = null

        override fun predict(reading: String): Pair<FloatArray, FloatArray?> {
            calls++
            lastReading = reading
            return boundary to katakana
        }
    }

    // ------------------------------------------------------------------
    // 組み立て補助
    // ------------------------------------------------------------------

    /** `(start, end, 表記)` の並びから経路を作る（単語コストは 1000 固定）。 */
    private fun path(total: Double, vararg spans: Triple<Int, Int, String>): V2DecodedPath =
        V2DecodedPath(
            totalScore = total,
            baseScore = total * 0.9,
            surface = spans.joinToString("") { it.third },
            edges = spans.map { V2DecodedEdge(it.first, it.second, 1000) },
        )

    /** 「今日 / は / いい / 天気」の読みと候補。 */
    private val reading = "きょうはいいてんき"

    private val todaySpans = arrayOf(
        Triple(0, 3, "今日"),
        Triple(3, 4, "は"),
        Triple(4, 6, "いい"),
        Triple(6, 9, "天気"),
    )

    private val betterSpans = arrayOf(
        Triple(0, 3, "今日"),
        Triple(3, 4, "は"),
        Triple(4, 6, "良い"),
        Triple(6, 9, "天気"),
    )

    private val spanCandidates = mapOf(
        "きょう" to listOf(V2Candidate("今日", 1000), V2Candidate("京", 2000)),
        "は" to listOf(V2Candidate("は", 500), V2Candidate("派", 1800)),
        "いい" to listOf(V2Candidate("いい", 600), V2Candidate("良い", 700)),
        "てんき" to listOf(V2Candidate("天気", 900), V2Candidate("天妃", 1500)),
    )

    private fun converter(
        backend: V2Backend?,
        refiner: V2PathRefiner? = null,
        boundary: V2BoundaryPredictor? = null,
        userEntries: Map<String, List<String>> = emptyMap(),
        english: Map<String, String> = emptyMap(),
    ): V2HybridConverter = V2HybridConverter(
        backendProvider = { backend },
        boundaryProvider = { boundary },
        refinerProvider = { refiner },
        userEntryProvider = { UserEntrySource { r -> userEntries[r].orEmpty() } },
        englishProvider = {
            if (english.isEmpty()) null else EnglishSource { r -> english[r] }
        },
    )

    // ------------------------------------------------------------------
    // カスケード条件
    // ------------------------------------------------------------------

    @Test
    fun `上位 2 本が十分に離れているときは Stage 2 を呼ばない`() {
        val backend = FakeBackend(
            paths = listOf(path(0.0, *todaySpans), path(-3000.0, *todaySpans)),
            candidates = spanCandidates,
        )
        val refiner = FakeRefiner({ error("Stage 2 を呼んではいけない") })
        val out = converter(backend, refiner).convert(reading, "", "")

        assertEquals("今日はいい天気", out.first())
        assertEquals(0, refiner.calls)
    }

    @Test
    fun `マージンが小さいときStage 2 が勝者を先頭に置く`() {
        val backend = FakeBackend(
            paths = listOf(path(0.0, *todaySpans), path(-100.0, *betterSpans)),
            candidates = spanCandidates,
        )
        // 1 本目は経路ヘッドが低く、2 本目が高い → 2 本目が勝つ。
        val refiner = FakeRefiner({ reqs ->
            reqs.mapIndexed { i, req ->
                RefinerOutput(
                    errProbs = FloatArray(req.surfaces.size),
                    candLogits = Array(req.surfaces.size) { FloatArray(8) },
                    pathLogit = if (i == 0) -10f else 10f,
                )
            }
        })
        val out = converter(backend, refiner).convert(reading, "", "")

        assertEquals("今日は良い天気", out.first())
        assertTrue("Stage 1 の経路も候補に残る", out.contains("今日はいい天気"))
        assertEquals(1, refiner.calls)
        assertEquals(2, refiner.lastPaths.size)
        // 文節候補の 0 番は Stage 1 が採用した表記。
        assertEquals(listOf("今日", "は", "良い", "天気"), refiner.lastPaths[1].surfaces)
        assertEquals("良い", refiner.lastPaths[1].candidates[2].first())
        assertEquals(listOf("きょう", "は", "いい", "てんき"), refiner.lastPaths[1].spanReadings)
    }

    @Test
    fun `Stage 2 の勝者が Stage 1 と同じなら順序は変わらない`() {
        val backend = FakeBackend(
            paths = listOf(path(0.0, *todaySpans), path(-100.0, *betterSpans)),
            candidates = spanCandidates,
        )
        val refiner = FakeRefiner({ reqs ->
            reqs.map { req ->
                RefinerOutput(
                    errProbs = FloatArray(req.surfaces.size),
                    candLogits = Array(req.surfaces.size) { FloatArray(8) },
                    pathLogit = 0f,
                )
            }
        })
        val out = converter(backend, refiner).convert(reading, "", "")
        assertEquals(1, refiner.calls)
        assertEquals("今日はいい天気", out.first())
    }

    @Test
    fun `表記を復元できない経路しか無ければ Stage 2 を省く`() {
        // 各弧のどの候補を連結しても経路全体の表記にならない（壊れた表記）。
        val broken = V2DecodedPath(
            totalScore = 0.0,
            baseScore = 0.0,
            surface = "ああああ",
            edges = listOf(V2DecodedEdge(0, 3, 1000), V2DecodedEdge(3, 4, 1000)),
        )
        val backend = FakeBackend(
            paths = listOf(broken, broken.copy(totalScore = -100.0)),
            candidates = spanCandidates,
        )
        val refiner = FakeRefiner({ error("Stage 2 を呼んではいけない") })
        val out = converter(backend, refiner).convert(reading, "", "")
        assertEquals(0, refiner.calls)
        assertEquals("ああああ", out.first())
    }

    // ------------------------------------------------------------------
    // 文脈・境界入力
    // ------------------------------------------------------------------

    @Test
    fun `文脈と右文脈が Refiner に渡る`() {
        val backend = FakeBackend(
            paths = listOf(path(0.0, *todaySpans), path(-100.0, *betterSpans)),
            candidates = spanCandidates,
        )
        val refiner = FakeRefiner({ reqs ->
            reqs.map { req ->
                RefinerOutput(
                    errProbs = FloatArray(req.surfaces.size),
                    candLogits = Array(req.surfaces.size) { FloatArray(8) },
                )
            }
        })
        converter(backend, refiner).convert(reading, "きのうは", "。")
        assertEquals("きのうは", refiner.lastContext)
        assertEquals("。", refiner.lastRightContext)
    }

    @Test
    fun `境界とカタカナの確率がデコードへ渡る`() {
        val boundaryProbs = floatArrayOf(0.1f, 0.9f, 0.5f)
        val katakanaProbs = floatArrayOf(0.2f, 0.3f)
        val boundary = FakeBoundary(boundaryProbs, katakanaProbs)
        val backend = FakeBackend(paths = listOf(path(0.0, *todaySpans)))
        converter(backend, boundary = boundary).convert(reading, "", "")

        assertEquals(1, boundary.calls)
        assertEquals(reading, boundary.lastReading)
        assertArrayEquals(boundaryProbs, backend.lastBoundary!!, 0f)
        assertArrayEquals(katakanaProbs, backend.lastKatakana!!, 0f)
        assertEquals("Stage 1 からは 4 本取る", 4, backend.lastMaxPaths)
        assertEquals(0, backend.lastLeftRightId)
    }

    // ------------------------------------------------------------------
    // ユーザー辞書・英単語・数詞
    // ------------------------------------------------------------------

    @Test
    fun `ユーザー辞書の読み全体一致が最優先になる`() {
        val backend = FakeBackend(paths = listOf(path(0.0, Triple(0, 4, "ぐーぐる"))))
        val out = converter(backend, userEntries = mapOf("ぐーぐる" to listOf("Google"))).convert(
            "ぐーぐる",
            "",
            "",
        )
        assertEquals("Google", out.first())
        assertTrue("Stage 1 の候補も残る", out.contains("ぐーぐる"))
    }

    @Test
    fun `語の候補はユーザー辞書 英語 ネイティブ カタカナ 読みの順`() {
        val backend = FakeBackend(
            candidates = mapOf("あんどろいど" to listOf(V2Candidate("アンドロイド", 3000))),
        )
        val conv = converter(
            backend,
            userEntries = mapOf("あんどろいど" to listOf("あんどろいど星人")),
            english = mapOf("あんどろいど" to "Android"),
        )
        assertEquals(
            listOf("あんどろいど星人", "Android", "アンドロイド", "あんどろいど"),
            conv.candidatesFor("あんどろいど"),
        )
    }

    @Test
    fun `数詞の候補がカタカナの後ろに入る`() {
        val conv = converter(FakeBackend())
        assertEquals(
            listOf("サンビャク", "300", "さんびゃく"),
            conv.candidatesFor("さんびゃく"),
        )
    }

    @Test
    fun `英単語は候補の最後に足される`() {
        val backend = FakeBackend(paths = listOf(path(0.0, Triple(0, 6, "あんどろいど"))))
        val out = converter(backend, english = mapOf("あんどろいど" to "Android")).convert(
            "あんどろいど",
            "",
            "",
        )
        assertEquals(listOf("あんどろいど", "Android"), out)
    }

    // ------------------------------------------------------------------
    // 自動学習の可否
    // ------------------------------------------------------------------

    @Test
    fun `辞書にある語は自動学習しない`() {
        val backend = FakeBackend(knownPairs = setOf("ぐーぐる" to "Google"))
        val conv = converter(backend)
        assertFalse(conv.shouldAutoLearnUserWord("ぐーぐる", "Google"))
        assertTrue(conv.shouldAutoLearnUserWord("いーろんますく", "イーロンマスク"))
    }

    @Test
    fun `読みそのまま 数詞 英単語は自動学習しない`() {
        val conv = converter(
            FakeBackend(),
            english = mapOf("あんどろいど" to "Android"),
        )
        assertFalse(conv.shouldAutoLearnUserWord("かな", "かな"))
        assertFalse(conv.shouldAutoLearnUserWord("さんびゃく", "300"))
        assertFalse(conv.shouldAutoLearnUserWord("あんどろいど", "Android"))
        assertFalse(conv.shouldAutoLearnUserWord("", "今日"))
        assertFalse(conv.shouldAutoLearnUserWord("きょう", ""))
    }

    @Test
    fun `ネイティブが無ければ自動学習しない`() {
        assertFalse(converter(null).shouldAutoLearnUserWord("きょう", "今日"))
    }

    // ------------------------------------------------------------------
    // 単語分割
    // ------------------------------------------------------------------

    @Test
    fun `segments の候補 0 番は採用表記`() {
        val backend = FakeBackend(
            paths = listOf(path(0.0, *todaySpans), path(-100.0, *betterSpans)),
            candidates = spanCandidates,
        )
        val refiner = FakeRefiner({ reqs ->
            reqs.mapIndexed { i, req ->
                RefinerOutput(
                    errProbs = if (i == 0) {
                        FloatArray(req.surfaces.size)
                    } else {
                        floatArrayOf(0.1f, 0.9f, 0.2f, 0.05f)
                    },
                    candLogits = Array(req.surfaces.size) { FloatArray(8) },
                    pathLogit = if (i == 0) -10f else 10f,
                )
            }
        })
        val segments = converter(backend, refiner).segments(reading, "", "")

        assertEquals(4, segments.size)
        assertEquals(0, segments[0].start)
        assertEquals(3, segments[0].end)
        assertEquals("今日", segments[0].candidates.first())
        assertEquals(3, segments[1].start)
        assertEquals(4, segments[1].end)
        // 勝者（2 本目）の表記が 0 番に来る。
        assertEquals("良い", segments[2].candidates.first())
        assertEquals("天気", segments[3].candidates.first())
        // 勝者経路の誤変換確率が曖昧さに写る。
        assertEquals(0.9f, segments[1].ambiguityScore, 1e-6f)
        assertTrue(segments[1].ambiguous)
        assertFalse(segments[0].ambiguous)
    }

    @Test
    fun `Stage 2 が無いときの segments は Stage 1 の表記`() {
        val backend = FakeBackend(paths = listOf(path(0.0, *todaySpans)), candidates = spanCandidates)
        val segments = converter(backend).segments(reading, "", "")
        assertEquals(4, segments.size)
        assertEquals(listOf("今日", "は", "いい", "天気"), segments.map { it.candidates.first() })
        assertTrue(segments.none { it.ambiguous })
        assertEquals(0f, segments[0].ambiguityScore, 0f)
    }

    @Test
    fun `表記を復元できないときは採用表記を 1 文節で返す`() {
        val broken = V2DecodedPath(
            totalScore = 0.0,
            baseScore = 0.0,
            surface = "ああああ",
            edges = listOf(V2DecodedEdge(0, 3, 1000), V2DecodedEdge(3, 4, 1000)),
        )
        val segments = converter(FakeBackend(paths = listOf(broken))).segments(reading, "", "")
        assertEquals(1, segments.size)
        assertEquals(0, segments[0].start)
        assertEquals(reading.length, segments[0].end)
        assertEquals("ああああ", segments[0].candidates.first())
    }

    // ------------------------------------------------------------------
    // フォールバック
    // ------------------------------------------------------------------

    @Test
    fun `ネイティブが無いときは読みを返す`() {
        val conv = converter(null)
        assertEquals(listOf("きょう"), conv.convert("きょう", "", ""))
        assertTrue(conv.segments("きょう", "", "").isEmpty())
        assertTrue(conv.convert("", "", "").isEmpty())
        assertTrue(conv.candidatesFor("").isEmpty())
    }

    @Test
    fun `経路が 0 本でも読みへ落ちる`() {
        val conv = converter(FakeBackend(paths = emptyList()))
        assertEquals(listOf("きょう"), conv.convert("きょう", "", ""))
        assertTrue(conv.segments("きょう", "", "").isEmpty())
    }

    @Test
    fun `経路の表記が重複しても 1 度しか出さない`() {
        val backend = FakeBackend(
            paths = listOf(path(0.0, *todaySpans), path(-500.0, *todaySpans)),
            candidates = spanCandidates,
        )
        val out = converter(backend).convert(reading, "", "")
        assertEquals(1, out.count { it == "今日はいい天気" })
    }
}
