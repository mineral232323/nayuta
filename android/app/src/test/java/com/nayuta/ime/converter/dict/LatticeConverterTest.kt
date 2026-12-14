package com.nayuta.ime.converter.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [Lattice.kt] の中核ロジックの単体テスト（Android 非依存の純 Kotlin）。
 *
 * Python 側 `train/lattice_v4.py` の `build_arcs` / `beam_search` / `rerank_paths`
 * を端末用に落とした実装なので、その仕様をここで固定する。
 */
class LatticeConverterTest {

    // ------------------------------------------------------------------
    // テスト用の偽辞書 / 偽 bigram
    // ------------------------------------------------------------------

    /** `entries[読み] = [(表記, コスト), ...]`（コスト昇順で持つ前提）。 */
    private class FakeSource(
        private val entries: Map<String, List<Pair<String, Int>>>,
    ) : CandidateSource {
        override fun candidates(read: String, from: Int, to: Int): List<ArcCandidate>? {
            val list = entries[read.substring(from, to)] ?: return null
            if (list.isEmpty()) return null
            return list.map { ArcCandidate(it.first, it.second) }
        }
    }

    /** `pairs[prev to cur] = cost`。 */
    private class FakeBigram(private val pairs: Map<Pair<String, String>, Int>) : BigramCost {
        override fun cost(prev: String?, cur: String): Int? {
            if (prev == null) return null
            return pairs[prev to cur]
        }
    }

    private val noUser: (String) -> List<String> = { emptyList() }

    private fun Arc.sig(): String = "$start..$end:$surface:$cost"

    private fun latticeArcs(l: Lattice, i: Int): List<Arc> = l.arcsAt(i)

    // ------------------------------------------------------------------
    // 1. 重複する未知語 1 文字弧
    // ------------------------------------------------------------------

    @Test
    fun `1 文字辞書弧と同表記の未知語弧は追加されない`() {
        // 「あ」の 1 文字読みに、ひらがな本人そのものが辞書候補としてある。
        val src = FakeSource(mapOf("あ" to listOf("あ" to 400)))
        val l = buildLattice("あ", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)

        val oneCharArcs = latticeArcs(l, 0).filter { it.end == 1 }
        val sameSurface = oneCharArcs.filter { it.surface == "あ" }
        assertEquals("未知語弧が重複して 2 本になっている: $oneCharArcs", 1, sameSurface.size)
        // 辞書由来（コスト 400）が残り、未知語コスト 2500 の弧は無い
        assertEquals(400, sameSurface.single().cost)
    }

    @Test
    fun `辞書にひらがな本人が無ければ到達不能防止で未知語弧を足す`() {
        // 「あ」の読みには「亜」しか無い -> 到達不能を避けるため「あ」を足す必要がある
        val src = FakeSource(mapOf("あ" to listOf("亜" to 300)))
        val l = buildLattice("あ", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)

        val oneChar = latticeArcs(l, 0).filter { it.end == 1 }
        assertTrue("ひらがな本人の弧が無い: $oneChar", oneChar.any { it.surface == "あ" })
        assertEquals(UNKNOWN_COST, oneChar.single { it.surface == "あ" }.cost)
        // 辞書候補「亜」も残っている
        assertTrue(oneChar.any { it.surface == "亜" })
    }

    @Test
    fun `辞書に 1 文字読みが無い場合も未知語弧で到達できる`() {
        val src = FakeSource(emptyMap())
        val l = buildLattice("あい", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        assertEquals("あ", latticeArcs(l, 0).single { it.end == 1 }.surface)
        assertEquals("い", latticeArcs(l, 1).single { it.end == 2 }.surface)
    }

    // ------------------------------------------------------------------
    // 2. bigram 誘導 nbest
    // ------------------------------------------------------------------

    private fun simpleLattice(): Lattice {
        // 読み「かき」: か(100) / かき(250) / き(100)。未知語弧は辞書にあるので足されない。
        val src = FakeSource(
            mapOf(
                "か" to listOf("蚊" to 100),
                "き" to listOf("木" to 100),
                "かき" to listOf("柿" to 250),
            ),
        )
        return buildLattice("かき", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
    }

    @Test
    fun `文頭では delta を足さない`() {
        val l = simpleLattice()
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = null, delta = 999)
        val best = paths.first().map { it.surface }
        // unigram 最短路は 蚊(100)+木(100)=200 か 柿(250)。文頭で +delta されないので
        // 「蚊木」が負けることはない（delta が効いていれば 柿 が勝ってしまう）
        assertEquals(listOf("蚊", "木"), best)
        assertEquals(200, paths.first().sumOf { it.cost })
    }

    @Test
    fun `第 2 語以降は観測ペアで conn 未観測ペアで cost プラス delta`() {
        val l = simpleLattice()
        // 「蚊→木」だけ観測済みで、そのコストを 1000 にしておく（unigram 100 より高い）。
        val lm = FakeBigram(mapOf(("蚊" to "木") to 1000))
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = lm, delta = 10)

        // 第 2 語のコストは arc.cost(100) ではなく conn(1000) に置換される
        val kado = paths.single { p -> p.map { a -> a.surface } == listOf("蚊", "木") }
        assertEquals(100 + 1000, pathCost(kado, lm, 10))
        // 弧自体のコストは辞書値のまま（置換は経路コストの計算時だけ）
        assertEquals(200, kado.sumOf { it.cost })

        // したがって unigram 最短路（蚊木 = 200）より 柿(250) が勝つ
        assertEquals(listOf("柿"), paths.first().map { it.surface })
    }

    @Test
    fun `未観測ペアは cost プラス delta を使う`() {
        // 「あ」「い」は辞書に無い 1 文字。どちらも unknown=2500。連接は未観測。
        val src = FakeSource(emptyMap())
        val l = buildLattice("あい", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val lm = FakeBigram(emptyMap())
        val d = 100
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = lm, delta = d)
        // 文頭「あ」: 2500、第 2 語「い」: 2500 + delta
        // 経路コストを再計算して 5000 + delta になっていることを確かめる
        assertEquals(2500 + 2500 + d, pathCost(paths.first(), lm, d))
    }

    @Test
    fun `lm が null なら unigram にフォールバックする`() {
        val src = FakeSource(emptyMap())
        val l = buildLattice("あい", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = null, delta = 0)
        assertEquals(2500 + 2500, paths.first().sumOf { it.cost })
        assertEquals(2500 + 2500, pathCost(paths.first(), null, 0))
    }

    /** nbest と同じ遷移式で経路コストを再計算する（検証用）。 */
    private fun pathCost(path: List<Arc>, lm: BigramCost?, delta: Int, userCost: Int = 0): Int {
        var c = 0
        var prev: String? = null
        for (a in path) {
            c += when {
                a.cost == userCost -> a.total
                prev == null -> a.total
                lm != null -> lm.cost(prev, a.surface) ?: (a.total + delta)
                else -> a.total
            }
            prev = a.surface
        }
        return c
    }

    // ------------------------------------------------------------------
    // 3. ビームが同コストの重複クローンで埋まらない
    // ------------------------------------------------------------------

    @Test
    fun `同一コストの重複クローンでビームが埋まらず distinct 候補が残る`() {
        // 「あ」に辞書候補 3 つ + 未知語弧。どれも同コスト 100 にして、
        // 1 文字ずつ 6 文字進む 6 段のラティスを作る（組み合わせ 4^6 通り）。
        val entries = mapOf(
            "あ" to listOf("亜" to 100, "阿" to 100, "唖" to 100),
        )
        val src = FakeSource(entries)
        val read = "あ".repeat(6)
        val l = buildLattice(read, src, MAX_SPAN_LEN, 8, 2500, noUser)

        val paths = nbest(l.n, l.byStart, beam = 4, want = 16, lm = null, delta = 0)
        val surfaces = paths.map { p -> p.joinToString("") { it.surface } }
        assertEquals("distinct 仮説が want 本そろっていない", 16, surfaces.size)
        assertEquals("重複仮説が混じっている", surfaces.size, surfaces.toSet().size)
    }

    @Test
    fun `want を超える仮説は返さない`() {
        val src = FakeSource(mapOf("あ" to listOf("亜" to 100, "阿" to 101, "唖" to 102)))
        val l = buildLattice("あああ", src, MAX_SPAN_LEN, 8, 2500, noUser)
        val paths = nbest(l.n, l.byStart, beam = 32, want = 3, lm = null, delta = 0)
        assertEquals(3, paths.size)
    }

    @Test
    fun `同コストのクローンでビームが埋まらず別表記が残る`() {
        // 全弧が同コスト（= 同コストのクローンが大量に出る条件）でも、
        // ビームを絞ったときに別表記の候補が潰されないことを見る。
        // 「あ」に 8 表記、その先にも十分な表記がある読みで、
        // beam=4 に絞っても上位の仮説文字列がすべて distinct であること。
        val src = FakeSource(
            mapOf(
                "あ" to listOf("亜" to 100, "阿" to 100, "唖" to 100, "娃" to 100),
                "ああ" to listOf("阿呆" to 200),
            ),
        )
        val l = buildLattice("ああ", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val paths = nbest(l.n, l.byStart, beam = 4, want = 16, lm = null, delta = 0)
        val surfaces = paths.map { p -> p.joinToString("") { it.surface } }
        assertEquals("クローンでビームが埋まった: $surfaces", surfaces.size, surfaces.toSet().size)
        // 2 語分割で作れる別表記が 4 本保持されている（潰されていない）
        assertTrue("distinct 候補が保持されていない: $surfaces", surfaces.size >= 4)
    }

    @Test
    fun `同コストの重複クローンは 1 本にまとまる`() {
        // 全候補同コストで、2 語の分割は 1 通りしかない読み。
        // 同じ仮説文字列が重複して並ぶことはない。
        val src = FakeSource(mapOf("あ" to listOf("亜" to 100, "阿" to 100)))
        val l = buildLattice("ああ", src, MAX_SPAN_LEN, 8, 2500, noUser)
        val paths = nbest(l.n, l.byStart, beam = 32, want = 16, lm = null, delta = 0)
        val surfaces = paths.map { p -> p.joinToString("") { it.surface } }
        assertEquals("重複仮説が残っている: $surfaces", surfaces.size, surfaces.toSet().size)
    }

    // ------------------------------------------------------------------
    // 4. rerank の候補集合構築
    // ------------------------------------------------------------------

    @Test
    fun `候補集合は paths の表記を優先し残りを辞書 top K で埋める`() {
        // 読み「かき」の辞書候補は 柿(250) だけだとする（top-8 も 1 件）。
        val src = FakeSource(
            mapOf(
                "か" to listOf("蚊" to 100),
                "き" to listOf("木" to 100),
                "かき" to listOf("柿" to 250),
            ),
        )
        val l = buildLattice("かき", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = null, delta = 0)
        val spans = buildSpanSurfaces(paths, "かき", src, 8)

        // (0,1) は paths に出た「蚊」
        val s01 = spans[spanKey(0, 1)]!!
        assertEquals("蚊", s01.first())

        // (0,2) は paths に出た「柿」が先頭
        val s02 = spans[spanKey(0, 2)]!!
        assertEquals("柿", s02.first())
    }

    @Test
    fun `ユーザー辞書と辞書が同じ表記なら弧は 1 本でコスト 0 になる`() {
        // 同じ表記を辞書とユーザー辞書の両方が持つ場合、弧を 2 本作らずに
        // 既存の弧のコストをユーザー辞書のコストへ差し替える（重複と負けを防ぐ）。
        val src = FakeSource(mapOf("かき" to listOf("花器" to 900)))
        val lattice = buildLattice(
            "かき", src, MAX_SPAN_LEN, 8, UNKNOWN_COST,
            userEntries = { span -> if (span == "かき") listOf("花器") else emptyList() },
            userCost = 0,
        )
        val arcs = lattice.byStart[0].filter { it.end == 2 && it.surface == "花器" }
        assertEquals("同じ表記の弧が重複している: $arcs", 1, arcs.size)
        assertEquals("ユーザー辞書のコストになっていない", 0, arcs[0].cost)
    }

    @Test
    fun `paths にしか無い表記も候補集合に入る`() {
        // ユーザー辞書の表記は辞書に無いが、paths には出る。
        val src = FakeSource(mapOf("かき" to listOf("柿" to 250)))
        val lattice = buildLattice(
            "かき", src, MAX_SPAN_LEN, 8, UNKNOWN_COST,
            userEntries = { span -> if (span == "かき") listOf("花器") else emptyList() },
            userCost = 0,
        )
        val paths = nbest(lattice.n, lattice.byStart, beam = 8, want = 8, lm = null, delta = 0, userCost = 0)
        assertTrue(paths.any { p -> p.any { it.surface == "花器" } })

        val spans = buildSpanSurfaces(paths, "かき", src, 8)
        val s02 = spans[spanKey(0, 2)]!!
        assertTrue("ユーザー辞書語が候補集合から漏れている: $s02", s02.contains("花器"))
        assertTrue("辞書候補が埋まっていない: $s02", s02.contains("柿"))
    }

    @Test
    fun `候補集合は maxCandidates を超えない`() {
        // 辞書に 12 候補ある読みでも、8 件で打ち切る（ONNX の K=8 固定）。
        val many = (1..12).map { "候補$it" to (100 + it) }
        val src = FakeSource(mapOf("あ" to many))
        val l = buildLattice("あ", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = null, delta = 0)
        val spans = buildSpanSurfaces(paths, "あ", src, 8)
        assertTrue(spans.getValue(spanKey(0, 1)).size <= 8)
    }

    // ------------------------------------------------------------------
    // 5. MAX_SPAN_LEN = 24
    // ------------------------------------------------------------------

    @Test
    fun `MAX_SPAN_LEN は 24 で 17 から 24 文字のスパンも拾う`() {
        val read = "あ".repeat(24)
        // 24 文字ぶんの長い辞書エントリだけを持つ辞書
        val src = FakeSource(mapOf(read to listOf("長い表記" to 500)))
        val l = buildLattice(read, src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)

        val longArc = latticeArcs(l, 0).firstOrNull { it.end == 24 }
        assertNotNull("24 文字スパンが切られている（MAX_SPAN_LEN=24 が効いていない）", longArc)
        assertEquals(24, longArc!!.end - longArc.start)
        assertEquals("長い表記", longArc.surface)

        // 17 文字のスパンも同様に拾える
        val read17 = "い".repeat(17)
        val src17 = FakeSource(mapOf(read17 to listOf("十七" to 500)))
        val l17 = buildLattice(read17, src17, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        assertNotNull(latticeArcs(l17, 0).firstOrNull { it.end == 17 })
    }

    @Test
    fun `25 文字超のスパンは切られる`() {
        // 同じ読みに 24 文字語と 30 文字語の両方を入れておく。
        // 30 文字語は上限 24 を超えるのでラティスに載ってはいけない。
        val src = FakeSource(
            mapOf(
                "あ".repeat(24) to listOf("二十四" to 500),
                "あ".repeat(30) to listOf("三十" to 400),
            ),
        )
        val l = buildLattice("あ".repeat(30), src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)

        assertNull(
            "MAX_SPAN_LEN=24 を超えるスパンが残っている",
            latticeArcs(l, 0).firstOrNull { it.end - it.start > 24 },
        )
        assertTrue(
            "30 文字語が載ってしまっている",
            latticeArcs(l, 0).none { it.surface == "三十" },
        )
        // 24 文字までは拾える
        assertEquals("二十四", latticeArcs(l, 0).single { it.end - it.start == 24 }.surface)
    }

    // ------------------------------------------------------------------
    // 6. ユーザー辞書コストが bigram に負けない
    // ------------------------------------------------------------------

    @Test
    fun `ユーザー辞書コストは bigram 連接コストに置換されない`() {
        // 「か」→「き」の連接が極端に高い（5000）。辞書候補「木」だけなら 1 語が安い。
        val src = FakeSource(
            mapOf(
                "か" to listOf("蚊" to 100),
                "き" to listOf("木" to 100),
                "かき" to listOf("柿" to 250),
            ),
        )
        val lattice = buildLattice("かき", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val lm = FakeBigram(mapOf(("蚊" to "木") to 5000))

        // ユーザー辞書「かき → 花器」（コスト 0）を入れる
        val latticeU = buildLattice(
            "かき", src, MAX_SPAN_LEN, 8, UNKNOWN_COST,
            userEntries = { span -> if (span == "かき") listOf("花器") else emptyList() },
            userCost = 0,
        )
        val paths = nbest(latticeU.n, latticeU.byStart, beam = 8, want = 8, lm = lm, delta = 10, userCost = 0)
        assertEquals(
            "ユーザー辞書語が bigram に負けている",
            listOf("花器"),
            paths.first().map { it.surface },
        )

        // rerank でも負けない
        val spans = buildSpanSurfaces(paths, "かき", src, 8)
        val logp = spans.mapValues { (_, surfaces) ->
            surfaces.associateWith { -5.0f }
        }
        val reranked = rerank(paths, logp, lm, beta = 1.2f, userCost = 0)
        assertEquals(listOf("花器"), reranked.first().map { it.surface })
    }

    @Test
    fun `通常の辞書弧では bigram 連接コストが使われる`() {
        val src = FakeSource(mapOf("か" to listOf("蚊" to 100)))
        val l = buildLattice("か", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val paths = nbest(l.n, l.byStart, beam = 8, want = 8, lm = FakeBigram(emptyMap()), delta = 0, userCost = 0)
        // 1 語なら文頭扱いで arc.total のまま
        assertEquals(100, pathCost(paths.first(), FakeBigram(emptyMap()), 0, 0))
    }

    // ------------------------------------------------------------------
    // log_softmax
    // ------------------------------------------------------------------

    @Test
    fun `logSoftmax は有効候補だけで正規化し残りを WORST にする`() {
        val row = floatArrayOf(2f, 0f, 1f, 5f, 5f)
        val out = logSoftmax(row, 3)
        // 有効 3 件の exp の和が 1 になる
        val sum = (0 until 3).sumOf { Math.exp(out[it].toDouble()) }
        assertEquals(1.0, sum, 1e-5)
        // 無効候補（k=3 以降）は WORST_LOGPROB_RAW で埋める
        assertEquals(WORST_LOGPROB_RAW, out[3], 1e-6f)
        assertEquals(WORST_LOGPROB_RAW, out[4], 1e-6f)
        // 行の最大値でも logP は 0 ではなく -log(Σexp) になる
        val lse = Math.log(1.0 + Math.exp(-2.0) + Math.exp(-1.0))
        assertEquals(-lse, out[0].toDouble(), 1e-5)
    }

    @Test
    fun `logSoftmax は候補 1 件なら 0 になる`() {
        val out = logSoftmax(floatArrayOf(3.5f, 0f), 1)
        assertEquals(0.0, out[0].toDouble(), 1e-6)
    }

    // ------------------------------------------------------------------
    // 定数の固定（回帰防止）
    // ------------------------------------------------------------------

    @Test
    fun `端末の定数が dev 検算済みの値と一致する`() {
        // companion object の `const val` は外側クラスの static フィールドに展開される。
        fun const(name: String): Int {
            val field = LatticeConverter::class.java.getDeclaredField(name)
            field.isAccessible = true
            return field.get(null) as Int
        }

        assertEquals("BEAM が Python 側と不一致", 32, const("BEAM"))
        assertEquals("WANT が dev 検算値と不一致", 48, const("WANT"))
        assertEquals("MAX_SPAN_LEN が lexicon.maxReadingLength と不一致", 24, const("MAX_SPAN_LEN"))
        assertEquals("GEN_DELTA が dev 最良値(1.0 nat)と不一致", 100, const("GEN_DELTA"))
        assertEquals("USER_COST は 0 でなければならない", 0, const("USER_COST"))

        val beta = LatticeConverter::class.java.getDeclaredField("BETA").also { it.isAccessible = true }
            .get(null) as Float
        assertEquals("BETA が dev 最良値と不一致", 0.5f, beta, 1e-6f)
    }

    // ------------------------------------------------------------------
    // 数詞ラティス拡張
    // ------------------------------------------------------------------

    @Test
    fun `Numeral は複合数詞を算用数字に変換し曖昧な単一語は無視する`() {
        assertEquals("1991", Numeral.parseCompound("せんきゅうひゃくきゅうじゅういち"))
        assertEquals("2005", Numeral.parseCompound("にせんご"))
        assertEquals("300", Numeral.parseCompound("さんびゃく"))
        assertEquals("45", Numeral.parseCompound("よんじゅうご"))
        assertEquals("100", Numeral.parseCompound("ひゃく"))
        assertEquals("15000", Numeral.parseCompound("いちまんごせん"))
        // 単一の曖昧語は対象外
        assertNull(Numeral.parseCompound("に"))
        assertNull(Numeral.parseCompound("せん"))
        assertNull(Numeral.parseCompound("ご"))
        assertNull(Numeral.parseCompound("じゅう"))
    }

    @Test
    fun `buildLattice は辞書に無い複合数詞スパンへ数字弧を補う`() {
        val src = FakeSource(mapOf("ねん" to listOf("年" to 480)))
        val l = buildLattice("せんきゅうひゃくきゅうじゅういちねん", src, MAX_SPAN_LEN, 8, UNKNOWN_COST, noUser)
        val arcs = latticeArcs(l, 0).filter { it.end == 16 }
        assertTrue("1991 の数詞弧が無い: $arcs", arcs.any { it.surface == "1991" })
        assertEquals(Numeral.DEFAULT_NUMERAL_COST, arcs.single { it.surface == "1991" }.cost)
    }

    @Test
    fun `先頭固定をやめた登録語はスパン候補の後ろへ回る`() {
        val spanCands = listOf(ArcCandidate("帰社", 100), ArcCandidate("記者", 200))

        val onTop = buildSegmentCandidates(
            chosenSurface = "記者",
            userCandidates = listOf("貴社"),
            englishCandidate = null,
            spanCandidates = spanCands,
            logp = null,
            reading = "きしゃ",
        )
        assertEquals("先頭固定オンでは採用表記の次に登録語", listOf("記者", "貴社", "帰社"), onTop.take(3))

        val deferred = buildSegmentCandidates(
            chosenSurface = "記者",
            userCandidates = emptyList(),
            englishCandidate = null,
            spanCandidates = spanCands,
            logp = null,
            reading = "きしゃ",
            deferredUserCandidates = listOf("貴社"),
        )
        assertEquals(
            "先頭固定オフでは辞書候補の後ろに回る",
            listOf("記者", "帰社", "貴社"),
            deferred.take(3),
        )
    }

    private companion object {
        /** テスト用の未知語コスト（`Dictionary.unknownCost` と同じ 2500）。 */
        const val UNKNOWN_COST = 2500

        /** テストで使うスパン上限（`LatticeConverter.MAX_SPAN_LEN` と同じ 24）。 */
        const val MAX_SPAN_LEN = 24
    }
}
