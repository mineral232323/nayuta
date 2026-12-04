package com.nayuta.ime.converter.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 単語ごとの変換モード（「変換」キー押下後）の単体テスト（Android 非依存）。
 *
 * 対象は [sortCandidatesByCost] / [buildSegmentCandidates] / [evaluateSegmentAmbiguity] /
 * [initialSegmentIndex] / [nextSegmentIndex] の純 Kotlin 関数。
 *
 * 背景: 実機で `動機は間もなく空港に着陸いたします` が「変換」を押した瞬間に
 * `どうきはまもなく空孔にちゃく陸いたします` へ崩れていた。原因は
 *   1. `lexicon.ndict` の同一読み内は Unicode 順（コスト順ではない）
 *   2. 単語モードが採用表記ではなく辞書の生順を候補 0 番目にしていた
 * の 2 つなので、その再発防止をここで固定する。
 */
class SegmentModeTest {

    // ------------------------------------------------------------------
    // テスト用ヘルパー
    // ------------------------------------------------------------------

    /** `entry[読み] = [(表記, コスト), ...]`（**未ソート**で持つ）から `.ndict` 相当を組む。 */
    private fun dictionaryOf(entries: List<Pair<String, List<Pair<String, Int>>>>): Dictionary {
        val readings = ArrayList<String>(entries.size)
        val surfaces = ArrayList<String>()
        val costs = ArrayList<Int>()
        val starts = ArrayList<Int>(entries.size)
        val counts = ArrayList<Int>(entries.size)
        var acc = 0
        for ((reading, cands) in entries) {
            readings.add(reading)
            starts.add(acc)
            counts.add(cands.size)
            for ((surface, cost) in cands) {
                surfaces.add(surface)
                costs.add(cost)
            }
            acc += cands.size
        }
        return Dictionary.packForTest(readings, surfaces, costs, starts, counts)
    }

    /** `.ndict` から 1 読み分のエントリを**生順（Unicode 順）のまま**取り出す。 */
    private fun rawCandidates(d: Dictionary, reading: String): List<ArcCandidate> {
        val idx = d.indexOfReading(reading, 0, reading.length)
        if (idx < 0) return emptyList()
        val n = d.surfaceCountOf(idx)
        return ArrayList<ArcCandidate>(n).apply {
            for (k in 0 until n) add(ArcCandidate(d.surfaceOf(idx, k), d.costOf(idx, k)))
        }
    }

    private fun surfacesOf(cands: List<ArcCandidate>): List<String> = cands.map { it.surface }

    // ------------------------------------------------------------------
    // 1. 未ソート（Unicode 順）の `.ndict` でもコスト昇順に並ぶ
    // ------------------------------------------------------------------

    @Test
    fun `未ソートの ndict でも辞書コスト昇順に候補が並ぶ`() {
        // 「空孔(U+5B54)」<「空港(U+6E2F)」、「ちゃく陸(U+3061…)」<「着陸(U+7740)」なので、
        // 素の `.ndict` は誤変換側が先頭に来る。ここを並べ直さないと変換キーで崩れる。
        val d = dictionaryOf(
            listOf(
                "くうこう" to listOf("空孔" to 5000, "空港" to 100),
                "ちゃくりく" to listOf("ちゃく陸" to 9000, "着陸" to 200),
            ),
        )

        val kuukou = rawCandidates(d, "くうこう")
        assertEquals("前提: ndict は Unicode 順なので 空孔 が先頭", "空孔", kuukou[0].surface)
        assertEquals(
            "コスト昇順に並べ直す（100 の 空港 が先）",
            listOf("空港", "空孔"),
            surfacesOf(sortCandidatesByCost(kuukou)),
        )

        val chakuriku = rawCandidates(d, "ちゃくりく")
        assertEquals("前提: ndict は Unicode 順なので ちゃく陸 が先頭", "ちゃく陸", chakuriku[0].surface)
        assertEquals(
            "コスト昇順に並べ直す（200 の 着陸 が先）",
            listOf("着陸", "ちゃく陸"),
            surfacesOf(sortCandidatesByCost(chakuriku)),
        )
    }

    // ------------------------------------------------------------------
    // 2. buildSegmentCandidates
    // ------------------------------------------------------------------

    @Test
    fun `buildSegmentCandidates は採用表記を必ず 0 番目に保つ`() {
        // ライブ変換は 3 位の「空港」を採用したが、辞書の生順では 0 番目は「空孔」。
        val span = listOf(ArcCandidate("空孔", 5000), ArcCandidate("空港", 100))
        val got = buildSegmentCandidates(
            chosenSurface = "空港",
            userCandidates = emptyList(),
            englishCandidate = null,
            spanCandidates = span,
            logp = null,
            reading = "くうこう",
        )

        assertEquals("1 位は必ずライブ変換の採用表記", "空港", got[0])
        assertEquals("2 番目以降は辞書候補（重複は除く）", listOf("空港", "空孔"), got.take(2))
        assertEquals("末尾はカタカナ → ひらがな", listOf("クウコウ", "くうこう"), got.takeLast(2))
        assertEquals("重複しない", got.size, got.distinct().size)
    }

    @Test
    fun `buildSegmentCandidates は 2 番目以降を BERT の logP 降順に並べる`() {
        val span = listOf(
            ArcCandidate("動機", 400),
            ArcCandidate("同機", 300),
            ArcCandidate("導機", 200),
        )
        // logP は「同機」がいちばん高い。辞書コストだけなら 導機 が先だが logP が無いので最下位。
        val logp = mapOf("動機" to -1.5f, "同機" to -0.1f)
        val got = buildSegmentCandidates(
            chosenSurface = "動機",
            userCandidates = listOf("どうき変換"),
            englishCandidate = "Doki",
            spanCandidates = span,
            logp = logp,
            reading = "どうき",
        )

        assertEquals("採用表記が 0 番目", "動機", got[0])
        assertEquals("ユーザー辞書 → 英語 の順", listOf("どうき変換", "Doki"), got.subList(1, 3))
        assertEquals(
            "スパン候補は logP 降順、スコア無しは後ろ",
            listOf("同機", "導機"),
            got.subList(3, 5),
        )
        assertEquals("末尾はカタカナ → ひらがな", listOf("ドウキ", "どうき"), got.takeLast(2))
    }

    @Test
    fun `buildSegmentCandidates は logP が無いとき辞書コスト昇順にする`() {
        val span = listOf(ArcCandidate("雄基", 500), ArcCandidate("動機", 400))
        val got = buildSegmentCandidates(
            chosenSurface = "動機",
            userCandidates = emptyList(),
            englishCandidate = null,
            spanCandidates = span,
            logp = null,
            reading = "どうき",
        )
        assertEquals(listOf("動機", "雄基"), got.take(2))
    }

    // ------------------------------------------------------------------
    // 3. evaluateSegmentAmbiguity
    // ------------------------------------------------------------------

    private val beta = 0.5f

    @Test
    fun `ユーザー辞書語は曖昧にしない`() {
        // ユーザー辞書弧は cost == USER_COST(0)。候補が並んでいても常に正。
        val span = listOf(ArcCandidate("空港", 0), ArcCandidate("空孔", 100))
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 0,
            userCost = 0,
            spanCandidates = span,
            logp = mapOf("空港" to -0.7f, "空孔" to -0.7f),
            beta = beta,
        )
        assertFalse("ユーザー辞書は迷わない", ambiguous)
        assertEquals(Float.NEGATIVE_INFINITY, score, 0f)
    }

    @Test
    fun `候補が 1 個の語は曖昧にしない`() {
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("空港", 100)),
            logp = mapOf("空港" to -0.1f),
            beta = beta,
        )
        assertFalse("迷いようがない", ambiguous)
        assertEquals(Float.NEGATIVE_INFINITY, score, 0f)
    }

    @Test
    fun `1 文字のひらがな（助詞）は曖昧にしない`() {
        // 「は」に同音の漢字候補があっても、助詞として使われているので候補を出さない。
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "は",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("は", 100), ArcCandidate("葉", 500)),
            logp = mapOf("は" to -0.05f, "葉" to -3f),
            beta = beta,
        )
        assertFalse("助詞では止まらない", ambiguous)
        assertEquals(Float.NEGATIVE_INFINITY, score, 0f)
    }

    @Test
    fun `接戦の同音異義語は曖昧と判定する`() {
        // 動機(-30.00 + 0.5*-1.00 = -30.50) と 同機(-31.00 + 0.5*-1.00 = -31.50)。
        // margin = 1.00 nat < 2.5 nat なので曖昧。ambigutyScore は -margin。
        val span = listOf(ArcCandidate("動機", 3000), ArcCandidate("同機", 3100))
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "動機",
            chosenCost = 3000,
            userCost = 0,
            spanCandidates = span,
            logp = mapOf("動機" to -1.0f, "同機" to -1.0f),
            beta = beta,
        )
        assertTrue("接戦は曖昧", ambiguous)
        assertEquals(-1.0f, score, 1e-4f)
    }

    @Test
    fun `自信のある語は曖昧にしないがスコアは負値で残す`() {
        // 動機(-1.00 + 0.5*-0.5 = -1.25) と 同機(-50.00 + 0.5*-3.0 = -51.50)。
        // margin = 50.25 nat なので自信あり。フォールバック比較用に -margin を返す。
        val span = listOf(ArcCandidate("動機", 100), ArcCandidate("同機", 5000))
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "動機",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = span,
            logp = mapOf("動機" to -0.5f, "同機" to -3.0f),
            beta = beta,
        )
        assertFalse("大差なら曖昧ではない", ambiguous)
        assertEquals(-50.25f, score, 1e-3f)
    }

    @Test
    fun `logP が無いときは辞書コストだけで曖昧さを測る`() {
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("空港", 100), ArcCandidate("空孔", 150)),
            logp = null,
            beta = beta,
        )
        assertTrue("コスト差 0.5 nat は接戦", ambiguous)
        assertEquals(-0.5f, score, 1e-4f)
    }

    // ------------------------------------------------------------------
    // 4. 巡回ナビゲーション
    // ------------------------------------------------------------------

    @Test
    fun `ベータ OFF は先頭から 1 語ずつ進み最後で確定する`() {
        val ambiguous = listOf(false, true, true)
        val scores = listOf(-10f, -1f, -2f)

        assertEquals("ベータ OFF は常に先頭", 0, initialSegmentIndex(ambiguous, scores, false))
        assertEquals(1, nextSegmentIndex(0, ambiguous, false))
        assertEquals(2, nextSegmentIndex(1, ambiguous, false))
        assertNull("最後の語の次は確定", nextSegmentIndex(2, ambiguous, false))
    }

    @Test
    fun `ベータ ON は最初の曖昧語に飛び次の曖昧語だけ巡回する`() {
        val ambiguous = listOf(false, true, false, true, false)

        assertEquals("最初の曖昧語へ飛ぶ", 1, initialSegmentIndex(ambiguous, List(5) { 0f }, true))
        assertEquals("自信のある語は飛ばす", 3, nextSegmentIndex(1, ambiguous, true))
        assertNull("後ろに曖昧語が無ければ即確定", nextSegmentIndex(3, ambiguous, true))
        assertNull("最後の語からも確定", nextSegmentIndex(4, ambiguous, true))
    }

    @Test
    fun `ベータ ON で全語が自信満々ならスコア最大の語に落として即確定する`() {
        val ambiguous = listOf(false, false, false)
        val scores = listOf(Float.NEGATIVE_INFINITY, -3.0f, Float.NEGATIVE_INFINITY)

        assertEquals(
            "曖昧語が無ければ最も迷っている語へ",
            1,
            initialSegmentIndex(ambiguous, scores, true),
        )
        assertNull("次に曖昧語は無いので即確定", nextSegmentIndex(1, ambiguous, true))
    }

    @Test
    fun `ベータ ON でスコアもすべて無効なら先頭に置く`() {
        val ambiguous = listOf(false, false)
        val scores = listOf(Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY)
        assertEquals(0, initialSegmentIndex(ambiguous, scores, true))
    }
}
