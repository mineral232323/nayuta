package com.nayuta.ime.converter.dict

import com.nayuta.ime.converter.Segment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 誤変換訂正（文節再変換・テキスト欄タップ逆引き・直前文脈組み立て）の純 Kotlin 単体テスト。
 */
class SegmentEditorTest {

    // ------------------------------------------------------------------
    // 1. buildPrefixContext
    // ------------------------------------------------------------------

    @Test
    fun `buildPrefixContext は既存文脈と先頭側の確定文節を連結する`() {
        val ctx = buildPrefixContext(
            baseContext = "昨日は",
            prefixSurfaces = listOf("今日", "は"),
            maxLength = 64,
        )
        assertEquals("昨日は今日は", ctx)
    }

    @Test
    fun `buildPrefixContext は上限文字数を超えると末尾側を残す`() {
        val base = "あ".repeat(60)
        val ctx = buildPrefixContext(
            baseContext = base,
            prefixSurfaces = listOf("記者", "の", "汽車"),
            maxLength = 10,
        )
        assertEquals(10, ctx.length)
        assertTrue(ctx.endsWith("記者の汽車"))
    }

    // ------------------------------------------------------------------
    // 2. normalizeTailSegments（区切り変更後の末尾リスプリット）
    // ------------------------------------------------------------------

    @Test
    fun `normalizeTailSegments は末尾セグメントにオフセットを加算して曖昧フラグを保持する`() {
        // 全文 "きしゃのきしゃ" の先頭 "きしゃ" (0..3) を固定し、残り "のきしゃ" (3..7) を再変換した想定
        val tail = listOf(
            Segment(start = 0, end = 1, candidates = listOf("の"), ambiguous = false, ambiguityScore = Float.NEGATIVE_INFINITY),
            Segment(start = 1, end = 4, candidates = listOf("汽車", "記者"), ambiguous = true, ambiguityScore = -0.6f),
        )
        val got = normalizeTailSegments(
            fullReading = "きしゃのきしゃ",
            tailStart = 3,
            tailSegments = tail,
            fallbackCandidates = { listOf(it) },
        )

        assertEquals(2, got.size)
        assertEquals(3, got[0].start)
        assertEquals(4, got[0].end)
        assertEquals(listOf("の"), got[0].candidates)
        assertFalse(got[0].ambiguous)

        assertEquals(4, got[1].start)
        assertEquals(7, got[1].end)
        assertEquals(listOf("汽車", "記者"), got[1].candidates)
        assertTrue(got[1].ambiguous)
        assertEquals(-0.6f, got[1].ambiguityScore, 1e-4f)
    }

    @Test
    fun `normalizeTailSegments は変換結果が空でもフォールバックで末尾まで覆う`() {
        val got = normalizeTailSegments(
            fullReading = "きょうははれ",
            tailStart = 3,
            tailSegments = emptyList(),
            fallbackCandidates = { part -> listOf("は晴れ", part) },
        )
        assertEquals(1, got.size)
        assertEquals(3, got[0].start)
        assertEquals(6, got[0].end)
        assertEquals(listOf("は晴れ", "ははれ"), got[0].candidates)
    }

    @Test
    fun `normalizeTailSegments は不連続なセグメントを無視して残りを補完する`() {
        val broken = listOf(
            Segment(start = 0, end = 1, candidates = listOf("は")),
            // start=2 は cursor=1 と繋がらないので無視される
            Segment(start = 2, end = 3, candidates = listOf("れ")),
        )
        val got = normalizeTailSegments(
            fullReading = "きょうははれ",
            tailStart = 3,
            tailSegments = broken,
            fallbackCandidates = { part -> if (part == "はれ") listOf("晴れ", "はれ") else listOf(part) },
        )
        assertEquals(2, got.size)
        assertEquals(3 to 4, got[0].start to got[0].end)
        assertEquals(4 to 6, got[1].start to got[1].end)
        assertEquals(listOf("晴れ", "はれ"), got[1].candidates)
    }

    @Test
    fun `normalizeTailSegments は末尾がすでに終端なら空を返す`() {
        val got = normalizeTailSegments(
            fullReading = "きょう",
            tailStart = 3,
            tailSegments = emptyList(),
            fallbackCandidates = { listOf(it) },
        )
        assertTrue(got.isEmpty())
    }

    // ------------------------------------------------------------------
    // 3. segmentIndexForSurfaceOffset（テキスト欄タップ → 文節逆引き）
    // ------------------------------------------------------------------

    @Test
    fun `segmentIndexForSurfaceOffset は各文節内のオフセットを正しく逆引きする`() {
        val surfaces = listOf("今日", "は", "晴れ")
        // "今日": [0, 2), "は": [2, 3), "晴れ": [3, 5)
        assertEquals(0, segmentIndexForSurfaceOffset(surfaces, 0))
        assertEquals(0, segmentIndexForSurfaceOffset(surfaces, 1))
        assertEquals(1, segmentIndexForSurfaceOffset(surfaces, 2))
        assertEquals(2, segmentIndexForSurfaceOffset(surfaces, 3))
        assertEquals(2, segmentIndexForSurfaceOffset(surfaces, 4))
    }

    @Test
    fun `segmentIndexForSurfaceOffset は末尾オフセットをフラグに応じて扱う`() {
        val surfaces = listOf("今日", "は", "晴れ")
        assertNull("既定では末尾エコーを除外する", segmentIndexForSurfaceOffset(surfaces, 5, includeTrailingEnd = false))
        assertEquals(2, segmentIndexForSurfaceOffset(surfaces, 5, includeTrailingEnd = true))
        assertNull("範囲外は null", segmentIndexForSurfaceOffset(surfaces, 6, includeTrailingEnd = true))
        assertNull("負値は null", segmentIndexForSurfaceOffset(surfaces, -1, includeTrailingEnd = true))
    }

    @Test
    fun `segmentIndexForSurfaceOffset は空文節が含まれていても安全にスキップする`() {
        val surfaces = listOf("今日", "", "晴れ")
        assertEquals(0, segmentIndexForSurfaceOffset(surfaces, 1))
        assertEquals(2, segmentIndexForSurfaceOffset(surfaces, 2))
        assertEquals(2, segmentIndexForSurfaceOffset(surfaces, 4, includeTrailingEnd = true))
    }
}
