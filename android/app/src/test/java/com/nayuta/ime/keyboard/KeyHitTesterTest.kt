package com.nayuta.ime.keyboard

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * [KeyHitTester] の回帰テスト。
 *
 * キー矩形は `FlickKeyboardView.rebuildRects` と同じ規則（外周パディング・キー間の隙間あり）
 * で組み立て、実際の View と同じ「隙間のある」座標系で判定を検証する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class KeyHitTesterTest {

    private val gapPx = 4f
    private val edgePx = 8f
    private val rowHeightPx = 90f
    private val viewWidthPx = 1000f
    private val snapMaxPx = 24f

    private fun qwertyLayout(): KeyboardLayout = KeyboardLayout(
        rows = listOf(
            KeyboardRow("qwertyuiop".map { FlickKey(label = it.toString()) }),
            KeyboardRow(
                listOf(SpacerKey(0.5f)) +
                    "asdfghjkl".map { FlickKey(label = it.toString()) } +
                    listOf(SpacerKey(0.5f)),
            ),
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

    private fun hit(
        x: Float,
        y: Float,
        layout: KeyboardLayout = qwertyLayout(),
        rects: List<List<RectF>> = rectsFor(layout),
    ): Pair<Int, Int>? = KeyHitTester.hitTestQwerty(x, y, layout, rects, snapMaxPx)

    @Test
    fun `キーの中心と端では正しいキーが返る`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val w = rects[0][1]

        assertEquals(0 to 1, hit(w.centerX(), w.centerY(), layout, rects))
        assertEquals(0 to 1, hit(w.left + 1f, w.top + 1f, layout, rects))
        assertEquals(0 to 1, hit(w.right - 1f, w.bottom - 1f, layout, rects))
    }

    @Test
    fun `2 段目左端のスペーサーは a に吸収される`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val spacer = rects[1][0]

        assertEquals(1 to 1, hit(spacer.centerX(), spacer.centerY(), layout, rects))
        assertEquals(1 to 1, hit(spacer.left + 1f, spacer.centerY(), layout, rects))
    }

    @Test
    fun `2 段目右端のスペーサーは l に吸収される`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val spacer = rects[1].last()

        assertEquals(1 to 9, hit(spacer.centerX(), spacer.centerY(), layout, rects))
        assertEquals(1 to 9, hit(spacer.right - 1f, spacer.centerY(), layout, rects))
    }

    @Test
    fun `キー間の隙間はより近いキーが選ばれる`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val q = rects[0][0]
        val w = rects[0][1]
        val y = q.centerY()

        // 隙間の左寄り → q（q からの距離 1px / w からの距離 3px）。
        assertEquals(0 to 0, hit(q.right + 1f, y, layout, rects))
        // 隙間の右寄り → w（w からの距離 1px / q からの距離 3px）。
        assertEquals(0 to 1, hit(w.left - 1f, y, layout, rects))
    }

    @Test
    fun `段の隙間でも距離が近い方のキーが選ばれる`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        // 段の隙間の下寄りでは、走査順が先の 1 段目（e）ではなく
        // 距離が近い 2 段目（s）が選ばれる。
        val s = rects[1][2]
        assertEquals(1 to 2, hit(s.centerX(), rects[0][0].bottom + 3f, layout, rects))
        // 同じ x でも上寄りなら 1 段目の e が選ばれる。
        assertEquals(0 to 2, hit(s.centerX(), rects[0][0].bottom + 1f, layout, rects))
    }

    @Test
    fun `大きく外れた座標では null が返る`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val q = rects[0][0]

        // 右方向に大きく外れた座標。
        assertNull(hit(viewWidthPx + 500f, q.centerY(), layout, rects))
        // 上方向に大きく外れた座標。
        assertNull(hit(q.centerX(), -100f, layout, rects))
        // 矩形が空なら null。
        assertNull(KeyHitTester.hitTestQwerty(10f, 10f, layout, emptyList(), snapMaxPx))
    }

    @Test
    fun `フリック向けヒット判定はスペーサーを無視する`() {
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val a = rects[1][1]

        assertEquals(1 to 1, KeyHitTester.hitTestFlick(a.centerX(), a.centerY(), layout, rects, 3f))
        // スペーサー内は当たらない（従来どおりの先勝ち方式）。
        val spacer = rects[1][0]
        assertNull(KeyHitTester.hitTestFlick(spacer.centerX(), spacer.centerY(), layout, rects, 3f))
    }
}
