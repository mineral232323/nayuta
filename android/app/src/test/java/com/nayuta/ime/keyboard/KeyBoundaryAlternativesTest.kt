package com.nayuta.ime.keyboard

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * [KeyHitTester.boundaryAlternatives] の回帰テスト。
 *
 * Keys は整数座標に収まる 4 列グリッド（単位幅 243px）で組み、
 * ペナルティの線形補間まで厳密に検証する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class KeyBoundaryAlternativesTest {

    private val gapPx = 4f
    private val edgePx = 8f
    private val rowHeightPx = 90f
    private val viewWidthPx = 1000f
    private val marginPx = 20f

    /** 4 列 × 2 行の文字キーグリッド。単位幅 = (1000 - 16 - 12) / 4 = 243px。 */
    private fun gridLayout(): KeyboardLayout = KeyboardLayout(
        rows = listOf(
            KeyboardRow("abcd".map { FlickKey(label = it.toString()) }),
            KeyboardRow("efgh".map { FlickKey(label = it.toString()) }),
        ),
        inputBehavior = InputBehavior.QWERTY,
    )

    /** `FlickKeyboardView.rebuildRects` と同じ規則で rows × cols の矩形を作る。 */
    private fun rectsFor(layout: KeyboardLayout): List<List<RectF>> {
        val result = mutableListOf<MutableList<RectF>>()
        var y = edgePx
        layout.rows.forEach { row ->
            val columns = row.keys.size.coerceAtLeast(1)
            val usableWidth = viewWidthPx - 2 * edgePx - gapPx * (columns - 1)
            val weightSum = row.keys.sumOf { it.widthWeight.toDouble() }.toFloat()
            val unitWidth = usableWidth / weightSum
            val rowRects = mutableListOf<RectF>()
            var x = edgePx
            row.keys.forEach { key ->
                val cellWidth = unitWidth * key.widthWeight
                rowRects.add(RectF(x, y, x + cellWidth, y + rowHeightPx))
                x += cellWidth + gapPx
            }
            result.add(rowRects)
            y += rowHeightPx + gapPx
        }
        return result
    }

    private fun alts(
        x: Float,
        y: Float,
        primaryRow: Int = 0,
        primaryCol: Int = 0,
        layout: KeyboardLayout = gridLayout(),
        rects: List<List<RectF>> = rectsFor(layout),
        margin: Float = marginPx,
        maxAlts: Int = 2,
    ): List<Pair<Pair<Int, Int>, Int>> = KeyHitTester.boundaryAlternatives(
        x = x,
        y = y,
        primaryRow = primaryRow,
        primaryCol = primaryCol,
        layout = layout,
        keyRects = rects,
        marginPx = margin,
        maxAlts = maxAlts,
    )

    @Test
    fun `primary の中央付近は境界際ではないので空`() {
        // a の中心 (129.5, 53): 全辺から 45px 以上離れている
        assertEquals(emptyList<Pair<Pair<Int, Int>, Int>>(), alts(129.5f, 53f))
    }

    @Test
    fun `右端際のタップは右隣のキーを候補にする`() {
        // a の右端から 6px 内側。b までの距離 = 6 + 4(隙間) = 10 → t=0.5 → 1250
        assertEquals(listOf((0 to 1) to 1250), alts(245f, 53f))
    }

    @Test
    fun `下端際のタップは真下のキーを候補にする`() {
        // a の下端から 5px 内側。e までの距離 = 5 + 4 = 9 → t=0.45 → 1195
        assertEquals(listOf((1 to 0) to 1195), alts(129.5f, 93f))
    }

    @Test
    fun `角際のタップは近い順に最大 2 件を返す`() {
        // a の右下角付近。e=9, b=10, f=hypot(10,9)=13.45 の 3 件が範囲内だが 2 件に絞られる
        assertEquals(
            listOf((1 to 0) to 1195, (0 to 1) to 1250),
            alts(245f, 93f),
        )
        // maxAlts = 1 なら最も近い 1 件だけ
        assertEquals(listOf((1 to 0) to 1195), alts(245f, 93f, maxAlts = 1))
    }

    @Test
    fun `primary の外側の隙間でも近いキーを候補にする`() {
        // a と b の隙間の中央 (253, 53)。primaryEdge=2, b まで 2 → t=0.1 → 810
        assertEquals(listOf((0 to 1) to 810), alts(253f, 53f))
    }

    @Test
    fun `FunctionKey は候補にしない`() {
        val layout = KeyboardLayout(
            rows = listOf(
                KeyboardRow(
                    listOf(
                        FlickKey(label = "a"),
                        FunctionKey(label = "⌫", action = KeyAction.DELETE),
                        FunctionKey(label = "✓", action = KeyAction.ENTER),
                        FlickKey(label = "b"),
                    ),
                ),
            ),
            inputBehavior = InputBehavior.QWERTY,
        )
        // a の右端際だが、隣はすべて FunctionKey で範囲内の FlickKey が無い
        assertEquals(emptyList<Pair<Pair<Int, Int>, Int>>(), alts(245f, 53f, layout = layout))
    }

    @Test
    fun `SpacerKey は候補にしない`() {
        val layout = KeyboardLayout(
            rows = listOf(
                KeyboardRow(
                    listOf(
                        FlickKey(label = "a"),
                        SpacerKey(),
                        FlickKey(label = "b"),
                        FlickKey(label = "c"),
                    ),
                ),
            ),
            inputBehavior = InputBehavior.QWERTY,
        )
        val rects = rectsFor(layout)
        // b の左端から 5px 内側。隣の SpacerKey は距離 9 で範囲内だが候補から除外される
        assertEquals(
            emptyList<Pair<Pair<Int, Int>, Int>>(),
            alts(507f, 53f, primaryCol = 2, layout = layout, rects = rects),
        )
    }

    @Test
    fun `marginPx が 0 以下なら空`() {
        assertEquals(emptyList<Pair<Pair<Int, Int>, Int>>(), alts(245f, 53f, margin = 0f))
        assertEquals(emptyList<Pair<Pair<Int, Int>, Int>>(), alts(245f, 53f, margin = -1f))
    }

    @Test
    fun `primary の矩形が無ければ空`() {
        val layout = gridLayout()
        assertEquals(
            emptyList<Pair<Pair<Int, Int>, Int>>(),
            alts(245f, 53f, layout = layout, rects = emptyList()),
        )
    }

    @Test
    fun `ペナルティは距離に応じて線形補間される`() {
        // 距離 0（隣キーの矩形内）→ minPenalty、距離 = margin → maxPenalty
        val layout = gridLayout()
        val rects = rectsFor(layout)
        // b の矩形の内側（primary は a）: edge = 0 → 700
        val inside = alts(300f, 53f, layout = layout, rects = rects)
        assertEquals(listOf((0 to 1) to 700), inside)
        // 距離ちょうど margin の位置 → 1800
        val atMargin = alts(235f, 53f, layout = layout, rects = rects)
        assertEquals(listOf((0 to 1) to 1800), atMargin)
        assertTrue(atMargin[0].second > inside[0].second)
    }
}
