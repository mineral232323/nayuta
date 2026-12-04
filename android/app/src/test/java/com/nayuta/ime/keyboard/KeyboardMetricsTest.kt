package com.nayuta.ime.keyboard

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * QWERTY 用の寸法トークンとキー矩形計算の回帰テスト。
 *
 * 描画（[QwertyKeyRenderer]）はこの矩形をそのまま使うので、ここが崩れると
 * 「2 段目だけキーが細い」といった見た目の不整合が再発する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class KeyboardMetricsTest {

    private val density = 2.75f

    /** QWERTY の 4 段（2 段目は左右 [SpacerKey]）を最小構成で組む。 */
    private fun qwertyLayout(): KeyboardLayout {
        fun letter(c: String) = FlickKey(label = c, center = c)
        val row0 = "qwertyuiop".map { letter(it.toString()) }
        val row1 = listOf(SpacerKey(0.5f)) +
            "asdfghjkl".map { letter(it.toString()) } +
            listOf(SpacerKey(0.5f))
        val row2 = listOf(
            FunctionKey(label = "⇧", action = KeyAction.SHIFT, widthWeight = 1.5f),
        ) + "zxcvbnm".map { letter(it.toString()) } + listOf(
            FunctionKey(label = "⌫", action = KeyAction.DELETE, widthWeight = 1.5f),
        )
        val row3 = listOf(
            FunctionKey(label = "あa", action = KeyAction.MODE_TOGGLE, widthWeight = 1.5f),
            letter(","),
            FunctionKey(
                label = "空白",
                action = KeyAction.SPACE,
                widthWeight = 3f,
                visualStyle = KeyVisualStyle.NORMAL,
                supportsHorizontalSwipe = true,
            ),
            letter("."),
            FunctionKey(label = "123", action = KeyAction.SYMBOL_TOGGLE, widthWeight = 1.5f),
            FunctionKey(
                label = "⏎",
                action = KeyAction.ENTER,
                widthWeight = 2f,
                visualStyle = KeyVisualStyle.ACCENT,
            ),
        )
        return KeyboardLayout(
            rows = listOf(
                KeyboardRow(row0),
                KeyboardRow(row1),
                KeyboardRow(row2),
                KeyboardRow(row3),
            ),
            inputBehavior = InputBehavior.QWERTY,
        )
    }

    @Test
    fun `qwerty の 1 段目と 2 段目で 1 文字キーの幅が一致する`() {
        val rects = KeyboardLayoutCalculator.computeKeyRects(
            widthPx = 1080,
            heightPx = 900,
            layout = qwertyLayout(),
            metrics = KeyboardMetrics.QWERTY,
            density = density,
        )
        // 1 段目の q と、左右 SpacerKey に挟まれた 2 段目の a
        val q = rects[0][0]
        val a = rects[1][1]
        assertTrue("q の幅が不正: ${q.width()}", q.width() > 0f)
        assertEquals(q.width(), a.width(), 1f)

        // 3 段目の z も同じ幅（左右の機能キーのウェイトが違っても 1 文字キーは揃う）
        val z = rects[2][1]
        assertEquals(q.width(), z.width(), 1f)
    }

    @Test
    fun `qwerty のキーは横に重ならず view 内に収まる`() {
        val rects = KeyboardLayoutCalculator.computeKeyRects(
            widthPx = 1080,
            heightPx = 900,
            layout = qwertyLayout(),
            metrics = KeyboardMetrics.QWERTY,
            density = density,
        )
        rects.forEach { row ->
            row.forEach { rect ->
                assertTrue("左端がはみ出した: $rect", rect.left >= 0f)
                assertTrue("右端がはみ出した: $rect", rect.right <= 1080f)
                assertTrue("幅が 0 以下: $rect", rect.width() > 0f)
            }
            row.zipWithNext { left, right ->
                assertTrue("キーが重なった: $left / $right", left.right <= right.left + 0.01f)
            }
        }
    }

    @Test
    fun `qwerty は flick より横ギャップと角丸が小さい`() {
        val qwerty = KeyboardMetrics.QWERTY
        val flick = KeyboardMetrics.FLICK
        assertTrue(qwerty.colGapDp < flick.colGapDp)
        assertTrue(qwerty.cornerRadiusDp < flick.cornerRadiusDp)
        // QWERTY は行間を広めに取り、立体エッジを描く
        assertTrue(qwerty.rowGapDp > flick.rowGapDp)
        assertTrue(qwerty.drawKeyElevationEdge)
        assertTrue(!flick.drawKeyElevationEdge)
    }

    @Test
    fun `for behavior は入力方式に対応するトークンを返す`() {
        assertEquals(KeyboardMetrics.FLICK, KeyboardMetrics.forBehavior(InputBehavior.FLICK))
        assertEquals(KeyboardMetrics.QWERTY, KeyboardMetrics.forBehavior(InputBehavior.QWERTY))
    }

    /**
     * FLICK の計算が従来の 12 キーかな（`FlickKeyboardView.rebuildRects`）と
     * ピクセル単位で一致すること。ここがずれると既存のかな入力の見た目が変わる。
     */
    @Test
    fun `flick の矩形は従来の 12 キー計算と一致する`() {
        val layout = KeyboardLayouts.forMode(KeyboardMode.KANA)
        val width = 1080
        val height = 760
        val edge = 4f * density
        val gap = 4f * density
        val actual = KeyboardLayoutCalculator.computeKeyRects(
            widthPx = width,
            heightPx = height,
            layout = layout,
            metrics = KeyboardMetrics.FLICK,
            density = density,
        )

        // 従来実装（FlickKeyboardView.rebuildRects）をそのまま再現した期待値
        val rows = layout.rows
        val totalWeight = rows.sumOf { it.heightWeight.toDouble() }.toFloat()
        val usableHeight = height - 2 * edge - gap * (rows.size - 1)
        val unit = usableHeight / totalWeight
        var y = edge
        rows.forEachIndexed { rowIndex, row ->
            val columns = row.keys.size.coerceAtLeast(1)
            val rowHeight = unit * row.heightWeight
            val usableWidth = width - 2 * edge - gap * (columns - 1)
            val weightSum = row.keys.sumOf { it.widthWeight.toDouble() }.toFloat()
            val unitWidth = usableWidth / weightSum
            var x = edge
            row.keys.forEachIndexed { columnIndex, key ->
                val cellWidth = unitWidth * key.widthWeight
                val expected = RectF(x, y, x + cellWidth, y + rowHeight)
                val rect = actual[rowIndex][columnIndex]
                assertEquals(expected.left, rect.left, 1e-3f)
                assertEquals(expected.top, rect.top, 1e-3f)
                assertEquals(expected.right, rect.right, 1e-3f)
                assertEquals(expected.bottom, rect.bottom, 1e-3f)
                x += cellWidth + gap
            }
            y += rowHeight + gap
        }
    }

    @Test
    fun `必要な高さは従来の計算と一致する`() {
        val layout = KeyboardLayouts.forMode(KeyboardMode.KANA)
        val expected = density * 4f * 2f +
            layout.rows.sumOf { (44f * density * layout.heightScale * it.heightWeight).toDouble() }
                .toFloat() +
            density * 4f * (layout.rows.size - 1)
        val actual = KeyboardLayoutCalculator.desiredHeightPx(
            layout = layout,
            rowUnitDp = 44f,
            metrics = KeyboardMetrics.FLICK,
            density = density,
        )
        assertEquals(expected, actual, 1e-2f)
    }

    @Test
    fun `行が無いレイアウトでも高さを返す`() {
        val actual = KeyboardLayoutCalculator.desiredHeightPx(
            layout = KeyboardLayout(rows = emptyList()),
            rowUnitDp = 44f,
            metrics = KeyboardMetrics.QWERTY,
            density = density,
        )
        assertEquals(240f * density, actual, 1e-2f)
        assertTrue(
            KeyboardLayoutCalculator.computeKeyRects(
                widthPx = 0,
                heightPx = 0,
                layout = KeyboardLayout(rows = emptyList()),
                metrics = KeyboardMetrics.QWERTY,
                density = density,
            ).isEmpty(),
        )
    }
}
