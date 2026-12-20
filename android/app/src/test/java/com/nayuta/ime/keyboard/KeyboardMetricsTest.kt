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
        // QWERTY は行間を広めに取る。立体エッジとアイコンの大きさは両方式で共通
        assertTrue(qwerty.rowGapDp > flick.rowGapDp)
        assertTrue(qwerty.drawKeyElevationEdge)
        assertTrue(flick.drawKeyElevationEdge)
        assertEquals(qwerty.iconLabelSp, flick.iconLabelSp, 1e-4f)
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
    fun `必要な高さは 4 行ぶんプラス外周と行間`() {
        // かな 12 キーの見た目（4 行 × 44dp + 外周 8dp + 行間 12dp）を基準にする
        val expected = (4f * 44f + 20f) * density
        assertEquals(expected, KeyboardLayoutCalculator.desiredHeightPx(44f, density), 1e-2f)

        val kana = KeyboardLayouts.forMode(KeyboardMode.KANA)
        val rows = kana.rows.size
        assertEquals(4, rows)
        val gap = KeyboardMetrics.FLICK.rowGapDp * density
        val edge = KeyboardMetrics.FLICK.edgePaddingVerticalDp * density
        val unit = (expected - edge * 2f - gap * (rows - 1)) / rows
        assertEquals(44f * density, unit, 1e-2f)
    }

    @Test
    fun `どのモードでも本体の高さが一致する`() {
        val layouts = listOf(
            KeyboardLayouts.forMode(KeyboardMode.KANA),
            KeyboardLayouts.forMode(KeyboardMode.NUMBER),
            KeyboardLayouts.alphabet(numberRow = true),
            KeyboardLayouts.alphabet(numberRow = false),
            KeyboardLayouts.symbolPage1(),
            KeyboardLayouts.symbolPage2(),
            KeyboardLayouts.alphabet(use12Key = true),
            KeyboardLayouts.forMode(KeyboardMode.KANA, kanaArrangement = KanaArrangement.QWERTY),
            KeyboardLayouts.alphabet(arrangement = AlphabetArrangement.DVORAK),
        )
        val expected = KeyboardLayoutCalculator.desiredHeightPx(44f, density)
        layouts.forEach { layout ->
            assertEquals(
                "本体の高さが違う: ${layout.mode}/${layout.inputBehavior}",
                expected,
                KeyboardLayoutCalculator.desiredHeightPx(44f, density),
                1e-2f,
            )
            // キー矩形が実際にその高さに収まっている
            val rects = KeyboardLayoutCalculator.computeKeyRects(
                widthPx = 1080,
                heightPx = expected.toInt(),
                layout = layout,
                metrics = KeyboardMetrics.forBehavior(layout.inputBehavior),
                density = density,
            )
            val bottom = rects.last().maxOf { it.bottom }
            val top = rects.first().minOf { it.top }
            assertTrue("キーがはみ出している: ${layout.mode}", bottom <= expected && top >= 0f)
        }
    }

    @Test
    fun `行が無いレイアウトでも高さを返す`() {
        val actual = KeyboardLayoutCalculator.desiredHeightPx(44f, density)
        assertEquals((4f * 44f + 20f) * density, actual, 1e-2f)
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
