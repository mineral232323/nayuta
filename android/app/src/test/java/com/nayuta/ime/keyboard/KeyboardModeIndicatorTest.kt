package com.nayuta.ime.keyboard

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.util.TypedValue
import android.view.View
import com.nayuta.ime.NayutaSettings
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * 「あa」切替キーの入力モードインジケータ（かな=あ青 / 英字=a青）の検証。
 *
 * 12 キー（[FlickKeyboardView]）と QWERTY / Dvorak（[QwertyKeyRenderer]）の両方で、
 * 現在の [KeyboardMode] に応じた文字色で「あ」「a」が描画されることを確かめる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class KeyboardModeIndicatorTest {

    private val context = RuntimeEnvironment.getApplication()
    private val displayMetrics = context.resources.displayMetrics
    private val density = displayMetrics.density
    private val scaledDensity = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_SP,
        1f,
        displayMetrics,
    )

    @Before
    fun setUp() {
        NayutaSettings.init(context)
        KeyboardColors.setDark(false)
    }

    @After
    fun tearDown() {
        KeyboardColors.setDark(false)
    }

    private fun recordQwertyDrawnTexts(layout: KeyboardLayout): List<Pair<String, Int>> {
        val width = 1080
        val height = 760
        val rects = KeyboardLayoutCalculator.computeKeyRects(
            widthPx = width,
            heightPx = height,
            layout = layout,
            metrics = KeyboardMetrics.QWERTY,
            density = density,
        )
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val drawn = mutableListOf<Pair<String, Int>>()
        val canvas = object : Canvas(bitmap) {
            override fun drawText(text: String, x: Float, y: Float, paint: Paint) {
                drawn += text to paint.color
                super.drawText(text, x, y, paint)
            }
        }
        val renderer = QwertyKeyRenderer(density, scaledDensity)
        renderer.draw(
            canvas = canvas,
            viewWidth = width,
            layout = layout,
            keyRects = rects,
            touchState = QwertyTouchState(),
            metrics = KeyboardMetrics.QWERTY,
        )
        return drawn
    }

    private fun recordFlickDrawnTexts(layout: KeyboardLayout): List<Pair<String, Int>> {
        val view = FlickKeyboardView(context)
        view.setLayout(layout)
        view.measure(
            View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(760, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, 1080, 760)

        val bitmap = Bitmap.createBitmap(1080, 760, Bitmap.Config.ARGB_8888)
        val drawn = mutableListOf<Pair<String, Int>>()
        val canvas = object : Canvas(bitmap) {
            override fun drawText(text: String, x: Float, y: Float, paint: Paint) {
                drawn += text to paint.color
                super.drawText(text, x, y, paint)
            }
        }
        view.draw(canvas)
        return drawn
    }

    @Test
    fun `forMode assigns expected KeyboardMode across arrangements`() {
        for (kana in KanaArrangement.entries) {
            assertEquals(
                KeyboardMode.KANA,
                KeyboardLayouts.forMode(KeyboardMode.KANA, kanaArrangement = kana).mode,
            )
        }
        for (alpha in AlphabetArrangement.entries) {
            assertEquals(
                KeyboardMode.ALPHABET,
                KeyboardLayouts.forMode(KeyboardMode.ALPHABET, arrangement = alpha).mode,
            )
        }
        assertEquals(KeyboardMode.NUMBER, KeyboardLayouts.forMode(KeyboardMode.NUMBER).mode)
        assertEquals(KeyboardMode.SYMBOL, KeyboardLayouts.forMode(KeyboardMode.SYMBOL).mode)
        assertEquals(KeyboardMode.SYMBOL_2, KeyboardLayouts.forMode(KeyboardMode.SYMBOL_2).mode)
    }

    @Test
    fun `modeToggleColors highlights あ in KANA and a in ALPHABET`() {
        for (dark in listOf(false, true)) {
            KeyboardColors.setDark(dark)
            val (kanaKana, kanaAlpha) = modeToggleColors(KeyboardMode.KANA, KeyboardColors.keyText)
            assertEquals(KeyboardColors.keySubTextActive, kanaKana)
            assertEquals(KeyboardColors.keySubText, kanaAlpha)

            val (alphaKana, alphaAlpha) =
                modeToggleColors(KeyboardMode.ALPHABET, KeyboardColors.keyText)
            assertEquals(KeyboardColors.keySubText, alphaKana)
            assertEquals(KeyboardColors.keySubTextActive, alphaAlpha)

            for (other in listOf(KeyboardMode.NUMBER, KeyboardMode.SYMBOL, KeyboardMode.SYMBOL_2)) {
                val (c1, c2) = modeToggleColors(other, KeyboardColors.keyText)
                assertEquals(KeyboardColors.keyText, c1)
                assertEquals(KeyboardColors.keyText, c2)
            }
        }
    }

    @Test
    fun `qwerty kana mode draws あ in active blue and a in muted color`() {
        for (arrangement in listOf(KanaArrangement.QWERTY, KanaArrangement.DVORAK)) {
            val layout = KeyboardLayouts.forMode(KeyboardMode.KANA, kanaArrangement = arrangement)
            val drawn = recordQwertyDrawnTexts(layout)

            // 「あa」キーが分割描画され、「あ」が青（keySubTextActive）、「a」が控えめ色。
            assertFalse(drawn.any { it.first == "あa" })
            assertEquals(
                KeyboardColors.keySubTextActive,
                drawn.last { it.first == "あ" }.second,
            )
            // ローマ字 QWERTY の文字キー 'a' も同じリストに含まれるため、
            // 「あa」キー描画時の「a」（keySubText）が存在することで検証する。
            assertTrue(drawn.any { it.first == "a" && it.second == KeyboardColors.keySubText })
        }
    }

    @Test
    fun `qwerty alphabet mode draws a in active blue and あ in muted color`() {
        for (arrangement in listOf(AlphabetArrangement.QWERTY, AlphabetArrangement.DVORAK)) {
            val layout = KeyboardLayouts.forMode(KeyboardMode.ALPHABET, arrangement = arrangement)
            val drawn = recordQwertyDrawnTexts(layout)

            assertFalse(drawn.any { it.first == "あa" })
            assertEquals(
                KeyboardColors.keySubText,
                drawn.last { it.first == "あ" }.second,
            )
            assertTrue(drawn.any { it.first == "a" && it.second == KeyboardColors.keySubTextActive })
        }
    }

    @Test
    fun `twelve-key kana and alphabet modes draw matching indicator colors`() {
        val kanaDrawn = recordFlickDrawnTexts(KeyboardLayouts.forMode(KeyboardMode.KANA))
        assertEquals(KeyboardColors.keySubTextActive, kanaDrawn.last { it.first == "あ" }.second)
        assertEquals(KeyboardColors.keySubText, kanaDrawn.last { it.first == "a" }.second)

        val alphaDrawn = recordFlickDrawnTexts(
            KeyboardLayouts.forMode(KeyboardMode.ALPHABET, use12KeyAlphabet = true),
        )
        assertEquals(KeyboardColors.keySubText, alphaDrawn.last { it.first == "あ" }.second)
        assertEquals(KeyboardColors.keySubTextActive, alphaDrawn.last { it.first == "a" }.second)
    }

    @Test
    fun `number and symbol pages draw both characters in default function text color`() {
        val numberDrawn = recordFlickDrawnTexts(KeyboardLayouts.forMode(KeyboardMode.NUMBER))
        assertEquals(KeyboardColors.keyText, numberDrawn.last { it.first == "あ" }.second)
        assertEquals(KeyboardColors.keyText, numberDrawn.last { it.first == "a" }.second)

        val symbolDrawn = recordQwertyDrawnTexts(KeyboardLayouts.forMode(KeyboardMode.SYMBOL))
        assertEquals(KeyboardColors.keyText, symbolDrawn.last { it.first == "あ" }.second)
        assertEquals(KeyboardColors.keyText, symbolDrawn.last { it.first == "a" }.second)
    }
}
