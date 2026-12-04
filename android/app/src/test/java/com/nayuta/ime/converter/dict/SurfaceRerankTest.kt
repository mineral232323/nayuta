package com.nayuta.ime.converter.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 2 段目表記文リランカー（[rerankBySurface]）の単体テスト（Android 非依存）。
 *
 * ONNX も `Context` も使わず、「1 段目のコスト付き経路」と偽のスコアラーだけを渡して
 * 確信度ゲート・重複除去・ユーザー辞書保護・`topK` 制限の挙動を検証する。
 */
class SurfaceRerankTest {

    /** 表記と辞書コストの並びから経路を組む（読みの添字は表記長から機械的に決める）。 */
    private fun pathOf(vararg parts: Pair<String, Int>): List<Arc> {
        var pos = 0
        val out = ArrayList<Arc>(parts.size)
        for ((surface, cost) in parts) {
            out.add(Arc(pos, pos + surface.length, surface, cost))
            pos += surface.length
        }
        return out
    }

    /** 経路を表記文（候補欄に出る文字列）に戻す。 */
    private fun surfaceOf(path: List<Arc>): String = buildString { for (a in path) append(a.surface) }

    private fun surfacesOf(paths: List<List<Arc>>): List<String> = paths.map { surfaceOf(it) }

    /** 呼ばれたかどうかと、渡された表記列を記録する偽スコアラー。 */
    private class Recorder(private val scores: FloatArray) {
        var calls = 0
        var lastSurfaces: List<String>? = null

        fun score(surfaces: List<String>): FloatArray {
            calls++
            lastSurfaces = surfaces
            return scores
        }
    }

    @Test
    fun `確信度ゲートは 1 位と 2 位の差が閾値以上ならスコアラーを呼ばない`() {
        // 記者する(300) と 帰社する(600) は 300 差 = 閾値ちょうど。1 段目を信頼してスキップする。
        val reporter = pathOf("記者" to 50, "する" to 50)
        val returnToOffice = pathOf("帰社" to 50, "する" to 50)
        val rec = Recorder(FloatArray(2) { 1f })

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(300, reporter), Pair(600, returnToOffice)),
            topK = 8,
            marginThreshold = 300,
            gamma = 1.0f,
            scorer = rec::score,
        )

        assertFalse("閾値ちょうどは接戦ではないのでスキップする", res.triggered)
        assertEquals("確信度ゲートでスキップしたらモデルを走らせない", 0, rec.calls)
        assertEquals(listOf("記者する", "帰社する"), surfacesOf(res.paths))
    }

    @Test
    fun `接戦時は 2 段目のスコアで 1 位を逆転できる`() {
        // きしゃする → 記者する(300) / 帰社する(340)。40 差なので接戦として 2 段目が発火する。
        val reporter = pathOf("記者" to 50, "する" to 50)
        val returnToOffice = pathOf("帰社" to 50, "する" to 50)
        val rec = Recorder(floatArrayOf(0f, 2f))

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(300, reporter), Pair(340, returnToOffice)),
            topK = 8,
            marginThreshold = 300,
            gamma = 1.0f,
            scorer = rec::score,
        )

        assertTrue("接戦なので 2 段目が発火する", res.triggered)
        assertEquals(1, rec.calls)
        // 統合式は stage1Cost - (gamma * score * 100)。
        // 帰社する = 340 - 200 = 140 < 記者する = 300 - 0 = 300 で逆転する。
        assertEquals(listOf("帰社する", "記者する"), surfacesOf(res.paths))

        // スコア差が小さいと 100 倍しても 40 差を覆せない（スケーリングの確認）。
        val weak = Recorder(floatArrayOf(0f, 0.1f))
        val kept = rerankBySurface(
            scoredPaths = listOf(Pair(300, reporter), Pair(340, returnToOffice)),
            topK = 8,
            marginThreshold = 300,
            gamma = 1.0f,
            scorer = weak::score,
        )
        assertTrue(kept.triggered)
        assertEquals(listOf("記者する", "帰社する"), surfacesOf(kept.paths))
    }

    @Test
    fun `同一表記は最小コストの分割に統合してからゲート判定する`() {
        // 「あい」が 2 分割で並ぶ。安い方(100) を残すと かき(350) との差は 250 で閾値ちょうど＝スキップ。
        // 統合しないと差が 200 になり、誤って 2 段目が発火する。
        val split = pathOf("あ" to 50, "い" to 50)
        val merged = pathOf("あい" to 50)
        val kaki = pathOf("かき" to 50)
        val rec = Recorder(FloatArray(2) { 1f })

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(100, split), Pair(300, merged), Pair(350, kaki)),
            topK = 8,
            marginThreshold = 250,
            gamma = 1.0f,
            scorer = rec::score,
        )

        assertFalse("重複除去後の差 250 は閾値以上なのでスキップする", res.triggered)
        assertEquals(0, rec.calls)
        assertEquals(listOf("あい", "かき"), surfacesOf(res.paths))
        assertEquals("残すのは最小コストの分割", listOf("あ", "い"), res.paths[0].map { it.surface })
    }

    @Test
    fun `重複除去後も接戦なら最小コストの 1 件だけを採点する`() {
        val split = pathOf("あ" to 50, "い" to 50)
        val merged = pathOf("あい" to 50)
        val kaki = pathOf("かき" to 50)
        val sashi = pathOf("さし" to 50)
        val rec = Recorder(floatArrayOf(1f, 0f, 0f))

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(100, split), Pair(300, merged), Pair(340, kaki), Pair(345, sashi)),
            topK = 8,
            marginThreshold = 250,
            gamma = 1.0f,
            scorer = rec::score,
        )

        assertTrue("重複除去後の差 240 は閾値未満なので発火する", res.triggered)
        assertEquals("同一表記は 1 回だけ採点する", listOf("あい", "かき", "さし"), rec.lastSurfaces)
        assertEquals(listOf("あい", "かき", "さし"), surfacesOf(res.paths))
        assertEquals("残すのは最小コストの分割", listOf("あ", "い"), res.paths[0].map { it.surface })
    }

    @Test
    fun `1 位にユーザー辞書語を含むときは 2 段目をスキップして最優先を守る`() {
        val user = pathOf("未来" to 0)
        val alternative = pathOf("味" to 50)
        val rec = Recorder(floatArrayOf(0f, 5f))

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(0, user), Pair(50, alternative)),
            topK = 8,
            marginThreshold = 300,
            gamma = 1.0f,
            userCost = 0,
            scorer = rec::score,
        )

        assertFalse("ユーザー辞書語を含む 1 位は再ランクしない", res.triggered)
        assertEquals(0, rec.calls)
        assertEquals(listOf("未来", "味"), surfacesOf(res.paths))
    }

    @Test
    fun `topK を超える末尾候補は採点せず元の順序で後ろに残す`() {
        val a = pathOf("あ" to 10)
        val i = pathOf("い" to 20)
        val u = pathOf("う" to 30)
        val e = pathOf("え" to 40)
        val rec = Recorder(floatArrayOf(1f, 0f))

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(100, a), Pair(110, i), Pair(120, u), Pair(130, e)),
            topK = 2,
            marginThreshold = 0, // 0 は常時発火
            gamma = 1.0f,
            scorer = rec::score,
        )

        assertTrue("marginThreshold = 0 なら常に 2 段目を走らせる", res.triggered)
        assertEquals("採点するのは上位 topK 件だけ", listOf("あ", "い"), rec.lastSurfaces)
        assertEquals(listOf("あ", "い", "う", "え"), surfacesOf(res.paths))
    }

    @Test
    fun `候補が 0 件または 1 件なら安全にスキップする`() {
        val rec = Recorder(floatArrayOf(1f))

        val empty = rerankBySurface(
            scoredPaths = emptyList(),
            topK = 8,
            marginThreshold = 300,
            gamma = 1.0f,
            scorer = rec::score,
        )
        assertFalse(empty.triggered)
        assertTrue(empty.paths.isEmpty())

        val single = rerankBySurface(
            scoredPaths = listOf(Pair(100, pathOf("あ" to 10))),
            topK = 8,
            marginThreshold = 0,
            gamma = 1.0f,
            scorer = rec::score,
        )
        assertFalse("候補 1 件なら比較対象が無いので走らせない", single.triggered)
        assertEquals(listOf("あ"), surfacesOf(single.paths))
        assertEquals(0, rec.calls)
    }

    @Test
    fun `スコアラーが本数不足を返したら 1 段目の順序を保つ`() {
        val a = pathOf("あ" to 10)
        val i = pathOf("い" to 20)
        val rec = Recorder(floatArrayOf(9f))

        val res = rerankBySurface(
            scoredPaths = listOf(Pair(100, a), Pair(110, i)),
            topK = 8,
            marginThreshold = 0,
            gamma = 1.0f,
            scorer = rec::score,
        )

        assertFalse("採点結果が揃わないときは 1 段目をそのまま返す", res.triggered)
        assertEquals(listOf("あ", "い"), surfacesOf(res.paths))
    }
}
