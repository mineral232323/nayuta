package com.nayuta.ime.converter.dict

import com.nayuta.ime.converter.bert.encodeRefinerInput
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 2 段目 表記 Refiner（Phase 2）の純 Kotlin 部分の単体テスト。
 *
 * 対象:
 * - `SurfaceRefiner.encodeRefinerInput`（`[CLS] ctx[:32] [SEP] s_0 ... [SEP]` の組み立て）
 * - [computeSpanLocalScores]（Python `build_refiner_data.align_segments` の局所スコア）
 * - [applySurfaceRefiner]（Python `eval_surface_refiner.condition_surface` の自動修正ゲート）
 * - [evaluateSegmentAmbiguity] の `refinerErrProb` 連動
 * - [buildSegmentCandidates] の `refinerScores` 降順ソート
 */
class SurfaceRefinerTest {

    // ------------------------------------------------------------------
    // テスト用ヘルパー
    // ------------------------------------------------------------------

    private val pad = 0L
    private val unk = 1L
    private val cls = 2L
    private val sep = 3L

    /** 1 文字 = 1 id の最小語彙（本番と同じく文字単位で 1:1 対応させる）。 */
    private fun encode(text: String): LongArray = LongArray(text.length) { text[it].code.toLong() }

    /** 合成 bigram。`prev -> cur -> 1/100 nat`。 */
    private class FakeBigram(private val table: Map<Pair<String, String>, Int>) : BigramCost {
        override fun cost(prev: String?, cur: String): Int? =
            if (prev == null) null else table[prev to cur]
    }

    /** `Map<String, Int>` から `Map<Long, Map<String, Float>>`（スパンキー）を作る。 */
    private fun logpOf(vararg entries: Pair<Long, Map<String, Float>>): Map<Long, Map<String, Float>> =
        entries.toMap()

    // ------------------------------------------------------------------
    // 1. encodeRefinerInput
    // ------------------------------------------------------------------

    @Test
    fun `文脈と文節を CLS SEP 区切りで並べ starts ends が文字単位で対応する`() {
        val enc = encodeRefinerInput(
            context = "あい",
            surfaces = listOf("うえ", "お"),
            candidates = listOf(listOf("うえ"), listOf("お")),
            maxCtx = 32,
            maxCandidates = 2,
            maxCandLen = 12,
            cls = cls,
            sep = sep,
            unk = unk,
            pad = pad,
            encodeText = ::encode,
        )

        // [CLS] あ い [SEP] う え お [SEP]
        assertArrayEquals(
            longArrayOf(cls, 'あ'.code.toLong(), 'い'.code.toLong(), sep, 'う'.code.toLong(), 'え'.code.toLong(), 'お'.code.toLong(), sep),
            enc.inputIds,
        )
        assertArrayEquals(longArrayOf(4L, 6L), enc.starts)
        assertArrayEquals(longArrayOf(6L, 7L), enc.ends)
        assertEquals(2, enc.spanCount)
        assertEquals(8, enc.seqLen)
        assertTrue("attention_mask は全 1", enc.attentionMask.all { it == 1L })
        assertTrue("境界は本文の内側に収まる", enc.starts[0] >= 1 && enc.ends.last() <= enc.seqLen - 1)
    }

    @Test
    fun `32 文字を超える文脈は末尾 32 文字に切り詰める`() {
        val context = (1..40).map { ('ぁ'.code + it - 1).toChar() }.joinToString("")
        val enc = encodeRefinerInput(
            context = context,
            surfaces = listOf("あ"),
            candidates = listOf(listOf("あ")),
            maxCtx = 32,
            maxCandidates = 2,
            maxCandLen = 12,
            cls = cls,
            sep = sep,
            unk = unk,
            pad = pad,
            encodeText = ::encode,
        )
        // [CLS] + 32 文字 + [SEP] + 1 文字 + [SEP]
        assertEquals(36, enc.seqLen)
        assertEquals(34L, enc.starts[0])
        assertEquals(35L, enc.ends[0])
        assertEquals("末尾 32 文字の先頭が文脈の 9 文字目", context[8].code.toLong(), enc.inputIds[1])
    }

    @Test
    fun `空表記は UNK 1 トークンで位置を確保する`() {
        val enc = encodeRefinerInput(
            context = "",
            surfaces = listOf("", "あ"),
            candidates = listOf(emptyList(), listOf("あ")),
            maxCtx = 32,
            maxCandidates = 2,
            maxCandLen = 12,
            cls = cls,
            sep = sep,
            unk = unk,
            pad = pad,
            encodeText = ::encode,
        )
        // [CLS] [SEP] [UNK] あ [SEP]
        assertArrayEquals(longArrayOf(unk, 'あ'.code.toLong(), sep), enc.inputIds.copyOfRange(2, 5))
        assertEquals(2L, enc.starts[0])
        assertEquals(3L, enc.ends[0])
        assertEquals(3L, enc.starts[1])
        assertEquals(4L, enc.ends[1])
        assertTrue("空表記でも starts < ends", enc.ends[0] > enc.starts[0])
    }

    @Test
    fun `cand_ids と cand_mask は K 件 S 文字でパディングする`() {
        val enc = encodeRefinerInput(
            context = "",
            surfaces = listOf("あ", "い"),
            candidates = listOf(listOf("うえ", ""), listOf("おけ", "か")),
            maxCtx = 32,
            maxCandidates = 2,
            maxCandLen = 4,
            cls = cls,
            sep = sep,
            unk = unk,
            pad = pad,
            encodeText = ::encode,
        )
        assertEquals(2 * 2 * 4, enc.candIds.size)
        assertEquals(2 * 2 * 4, enc.candMask.size)

        // 文節 0 / 候補 0 = "うえ"
        assertEquals('う'.code.toLong(), enc.candIds[0])
        assertEquals('え'.code.toLong(), enc.candIds[1])
        assertEquals(1L, enc.candMask[0])
        assertEquals(1L, enc.candMask[1])
        assertEquals("未使用文字はパディング", pad, enc.candIds[2])
        assertEquals(0L, enc.candMask[2])

        // 文節 0 / 候補 1 は空表記なので丸ごとパディング（無効候補）
        for (t in 4 until 8) {
            assertEquals(pad, enc.candIds[t])
            assertEquals(0L, enc.candMask[t])
        }

        // 文節 1 / 候補 0 = "おけ"（base = (1*2+0)*4 = 8）
        assertEquals('お'.code.toLong(), enc.candIds[8])
        assertEquals('け'.code.toLong(), enc.candIds[9])
        // 文節 1 / 候補 1 = "か"（base = 12）
        assertEquals('か'.code.toLong(), enc.candIds[12])
        assertEquals(1L, enc.candMask[12])
        assertEquals(0L, enc.candMask[13])
    }

    @Test
    fun `候補が S 文字を超えるときは先頭 S 文字だけを詰める`() {
        val enc = encodeRefinerInput(
            context = "",
            surfaces = listOf("あ"),
            candidates = listOf(listOf("うえおかき")),
            maxCtx = 32,
            maxCandidates = 2,
            maxCandLen = 3,
            cls = cls,
            sep = sep,
            unk = unk,
            pad = pad,
            encodeText = ::encode,
        )
        assertEquals('う'.code.toLong(), enc.candIds[0])
        assertEquals('え'.code.toLong(), enc.candIds[1])
        assertEquals('お'.code.toLong(), enc.candIds[2])
        assertEquals(pad, enc.candIds[3])
        assertEquals(
            "先頭 3 文字だけが有効",
            listOf(1L, 1L, 1L, 0L),
            (0 until 4).map { enc.candMask[it] },
        )
    }

    // ------------------------------------------------------------------
    // 2. computeSpanLocalScores
    // ------------------------------------------------------------------

    @Test
    fun `局所スコアは BOS の unigram フォールバックと左右 bigram と beta logp で決まる`() {
        val path = listOf(
            Arc(0, 1, "A", 100),
            Arc(1, 2, "B", 200),
            Arc(2, 3, "C", 300),
        )
        val spanCands = listOf(
            listOf(ArcCandidate("A", 100), ArcCandidate("X", 400)),
            listOf(ArcCandidate("B", 200)),
            listOf(ArcCandidate("C", 300)),
        )
        val lm = FakeBigram(mapOf(("A" to "B") to 80, ("X" to "B") to 50, ("B" to "C") to 120))
        val logp = logpOf(
            spanKey(0, 1) to mapOf("A" to -1.0f, "X" to -2.0f),
            spanKey(2, 3) to mapOf("C" to -3.0f),
        )
        val scores = computeSpanLocalScores(path, spanCands, lm, logp, beta = 0.5f)

        assertEquals(3, scores.size)
        // w=0: prev 無し → A の unigram 100/100、右は conn(A,B)=80/100、logp -1 → -beta*logp = +0.5
        assertEquals(-2.3f, scores[0][0], 1e-4f)
        // X は unigram 400/100、右 conn(X,B)=50/100、logp -2 → +1.0
        assertEquals(-5.5f, scores[0][1], 1e-4f)
        // w=1: logp 未計算 → 既定 -6.0、conn(A,B)=0.8 + conn(B,C)=1.2 → -5.0
        assertEquals(-5.0f, scores[1][0], 1e-4f)
        // w=2: 末端なので右項なし、conn(B,C)=1.2、logp -3 → +1.5
        assertEquals(-2.7f, scores[2][0], 1e-4f)
    }

    @Test
    fun `bigram が無いときは unigram コストだけで局所スコアを作る`() {
        val path = listOf(Arc(0, 1, "A", 250))
        val spanCands = listOf(listOf(ArcCandidate("A", 250), ArcCandidate("B", 100)))
        val scores = computeSpanLocalScores(path, spanCands, lm = null, logp = null, beta = 0.5f)
        // 文頭は unigram/100。logp 無しは既定 -6.0（-beta*logp = +3.0）
        assertEquals(-(2.5f + 3.0f), scores[0][0], 1e-4f)
        assertEquals(-(1.0f + 3.0f), scores[0][1], 1e-4f)
    }

    // ------------------------------------------------------------------
    // 3. applySurfaceRefiner
    // ------------------------------------------------------------------

    @Test
    fun `p_err が閾値以上で fused が逆転していれば表記を差し替える`() {
        val path = listOf(Arc(0, 2, "A", 100))
        val spanCands = listOf(listOf(ArcCandidate("A", 100), ArcCandidate("B", 200)))
        val res = applySurfaceRefiner(
            path = path,
            spanCands = spanCands,
            s1Scores = listOf(floatArrayOf(0f, -1f)),
            errProbs = floatArrayOf(0.9f),
            candLogits = arrayOf(floatArrayOf(0f, 5f)),
            gammaCand = 1.0f,
        )
        assertEquals(1, res.repairedCount)
        assertEquals("B", res.path[0].surface)
        assertEquals("差し替え後のコストは候補のコスト", 200, res.path[0].cost)
        assertEquals("start/end は変えない", 0, res.path[0].start)
        assertEquals(2, res.path[0].end)
        // 統合スコアは s1 + gamma * cand_logit
        assertEquals(0f, res.fusedScores[0]["A"]!!, 1e-4f)
        assertEquals(4f, res.fusedScores[0]["B"]!!, 1e-4f)
    }

    @Test
    fun `p_err が閾値未満なら修正しない`() {
        val path = listOf(Arc(0, 2, "A", 100))
        val res = applySurfaceRefiner(
            path = path,
            spanCands = listOf(listOf(ArcCandidate("A", 100), ArcCandidate("B", 200))),
            s1Scores = listOf(floatArrayOf(0f, -1f)),
            errProbs = floatArrayOf(0.14f),
            candLogits = arrayOf(floatArrayOf(0f, 5f)),
            gammaCand = 1.0f,
        )
        assertEquals(0, res.repairedCount)
        assertEquals("A", res.path[0].surface)
        assertTrue("fused は p_err が低くても記録する", res.fusedScores[0].containsKey("B"))
    }

    @Test
    fun `ユーザー辞書弧は p_err が高くても書き換えない`() {
        val path = listOf(Arc(0, 2, "自作", 0))
        val res = applySurfaceRefiner(
            path = path,
            spanCands = listOf(listOf(ArcCandidate("自作", 0), ArcCandidate("地作", 900))),
            s1Scores = listOf(floatArrayOf(0f, -10f)),
            errProbs = floatArrayOf(0.99f),
            candLogits = arrayOf(floatArrayOf(0f, 50f)),
            gammaCand = 1.0f,
            userCost = 0,
        )
        assertEquals(0, res.repairedCount)
        assertEquals("自作", res.path[0].surface)
    }

    @Test
    fun `有効候補が 1 件なら修正しない`() {
        val path = listOf(Arc(0, 2, "A", 100))
        val res = applySurfaceRefiner(
            path = path,
            spanCands = listOf(listOf(ArcCandidate("A", 100))),
            s1Scores = listOf(floatArrayOf(0f)),
            errProbs = floatArrayOf(0.99f),
            candLogits = arrayOf(floatArrayOf(9f)),
            gammaCand = 1.0f,
        )
        assertEquals(0, res.repairedCount)
        assertEquals("A", res.path[0].surface)
    }

    @Test
    fun `fused の逆転幅が tauMargin 未満なら修正しない`() {
        val path = listOf(Arc(0, 2, "A", 100))
        val res = applySurfaceRefiner(
            path = path,
            spanCands = listOf(listOf(ArcCandidate("A", 100), ArcCandidate("B", 200))),
            s1Scores = listOf(floatArrayOf(0f, 0f)),
            errProbs = floatArrayOf(0.5f),
            candLogits = arrayOf(floatArrayOf(0f, 0.3f)),
            gammaCand = 1.0f,
            tauMargin = 0.5f,
        )
        assertEquals(0, res.repairedCount)
        assertEquals("A", res.path[0].surface)
    }

    @Test
    fun `複数文節では誤りと判定された文節だけを直す`() {
        val path = listOf(Arc(0, 1, "A", 100), Arc(1, 3, "誤", 400))
        val spanCands = listOf(
            listOf(ArcCandidate("A", 100), ArcCandidate("Z", 900)),
            listOf(ArcCandidate("誤", 400), ArcCandidate("正", 500)),
        )
        val res = applySurfaceRefiner(
            path = path,
            spanCands = spanCands,
            s1Scores = listOf(floatArrayOf(0f, -5f), floatArrayOf(-2f, -2.2f)),
            errProbs = floatArrayOf(0.01f, 0.8f),
            candLogits = arrayOf(floatArrayOf(3f, 0f), floatArrayOf(0f, 1f)),
            gammaCand = 1.0f,
        )
        assertEquals(1, res.repairedCount)
        assertEquals("A", res.path[0].surface)
        assertEquals("正", res.path[1].surface)
    }

    // ------------------------------------------------------------------
    // 4. evaluateSegmentAmbiguity の refinerErrProb 連動
    // ------------------------------------------------------------------

    private val twoCands = listOf(ArcCandidate("空港", 100), ArcCandidate("空孔", 5000))

    @Test
    fun `refinerErrProb が閾値以上なら曖昧と判定し p_err をそのまま返す`() {
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = twoCands,
            logp = null,
            beta = 0.5f,
            refinerErrProb = 0.3f,
        )
        assertTrue(ambiguous)
        assertEquals(0.3f, score, 1e-6f)
    }

    @Test
    fun `refinerErrProb が閾値未満なら曖昧ではない`() {
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = twoCands,
            logp = null,
            beta = 0.5f,
            refinerErrProb = 0.2f,
        )
        assertFalse(ambiguous)
        assertEquals(0.2f, score, 1e-6f)
    }

    @Test
    fun `1 文字ひらがなとユーザー辞書弧は refinerErrProb が高くても除外する`() {
        val hira = evaluateSegmentAmbiguity(
            chosenSurface = "の",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("の", 100), ArcCandidate("野", 500)),
            logp = null,
            beta = 0.5f,
            refinerErrProb = 0.9f,
        )
        assertFalse(hira.first)
        assertEquals(Float.NEGATIVE_INFINITY, hira.second, 0f)

        val user = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 0,
            userCost = 0,
            spanCandidates = twoCands,
            logp = null,
            beta = 0.5f,
            refinerErrProb = 0.9f,
        )
        assertFalse(user.first)
        assertEquals(Float.NEGATIVE_INFINITY, user.second, 0f)

        val single = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("空港", 100)),
            logp = null,
            beta = 0.5f,
            refinerErrProb = 0.9f,
        )
        assertFalse(single.first)
    }

    @Test
    fun `refinerErrProb が null なら従来の 1 段目マージン判定に戻る`() {
        // コスト差 40（= 0.4 nat）だけなので従来の閾値 2.5 nat では接戦 → 曖昧
        val (ambiguous, score) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("空港", 100), ArcCandidate("向こう", 140)),
            logp = null,
            beta = 0.5f,
            refinerErrProb = null,
        )
        assertTrue("従来のマージン方式では接戦", ambiguous)
        assertEquals("ambiguityScore = -margin", -0.4f, score, 1e-4f)

        // 十分離れていれば曖昧ではない
        val (clear, _) = evaluateSegmentAmbiguity(
            chosenSurface = "空港",
            chosenCost = 100,
            userCost = 0,
            spanCandidates = listOf(ArcCandidate("空港", 100), ArcCandidate("向こう", 900)),
            logp = null,
            beta = 0.5f,
            refinerErrProb = null,
        )
        assertFalse(clear)
    }

    // ------------------------------------------------------------------
    // 5. buildSegmentCandidates の refinerScores 連動
    // ------------------------------------------------------------------

    private val threeCands = listOf(
        ArcCandidate("A", 100),
        ArcCandidate("B", 200),
        ArcCandidate("C", 300),
    )

    @Test
    fun `refinerScores があるときは fused の降順で並べ 0 番目は採用表記のまま`() {
        val out = buildSegmentCandidates(
            chosenSurface = "A",
            userCandidates = emptyList(),
            englishCandidate = null,
            spanCandidates = threeCands,
            logp = mapOf("A" to -5.0f, "B" to -1.0f, "C" to -0.5f),
            reading = "あ",
            refinerScores = mapOf("A" to -10.0f, "B" to 5.0f, "C" to 3.0f),
        )
        // 0 番目は採用表記 A（fused が最低でも動かさない）、以降は B(5) → C(3)
        assertEquals(listOf("A", "B", "C", "ア", "あ"), out)
    }

    @Test
    fun `refinerScores が null なら従来どおり logp 降順とコスト昇順で並べる`() {
        val out = buildSegmentCandidates(
            chosenSurface = "A",
            userCandidates = emptyList(),
            englishCandidate = null,
            spanCandidates = threeCands,
            logp = mapOf("A" to -5.0f, "B" to -1.0f, "C" to -0.5f),
            reading = "あ",
        )
        assertEquals(listOf("A", "C", "B", "ア", "あ"), out)
    }

    @Test
    fun `refinerScores に無い表記は最下位に落とす`() {
        val out = buildSegmentCandidates(
            chosenSurface = "A",
            userCandidates = emptyList(),
            englishCandidate = null,
            spanCandidates = threeCands,
            logp = null,
            reading = "あ",
            refinerScores = mapOf("A" to 1.0f),
        )
        assertEquals(listOf("A", "B", "C", "ア", "あ"), out)
    }
}
