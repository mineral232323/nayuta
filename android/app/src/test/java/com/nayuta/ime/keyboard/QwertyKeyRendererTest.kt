package com.nayuta.ime.keyboard

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.util.TypedValue
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * QWERTY 専用レンダラーの検証。
 *
 * - ライト / ダーク両テーマで新規配色トークンが有効で、面と文字のコントラストが取れていること
 * - 最上段キーのバルーンが上部バー領域へはみ出して指に隠れないこと（#10）
 * - 通常・押下・長押しポップアップ・Shift ON・CAPS_LOCK・スペーススワイプの
 *   すべての状態で描画が完走すること
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class QwertyKeyRendererTest {

    private val displayMetrics = RuntimeEnvironment.getApplication().resources.displayMetrics
    private val density = displayMetrics.density
    // API 34 で deprecated になった scaledDensity の代わりに単位変換で求める
    private val scaledDensity = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_SP,
        1f,
        displayMetrics,
    )
    private val renderer = QwertyKeyRenderer(density, scaledDensity)

    private val width = 1080
    private val height = 900

    @After
    fun tearDown() {
        // 他テストへテーマが漏れないよう既定（ライト）に戻す
        KeyboardColors.setDark(false)
    }

    /** Shift の状態だけ差し替えられる QWERTY レイアウト。 */
    private fun layout(shiftStyle: KeyVisualStyle = KeyVisualStyle.FUNCTION): KeyboardLayout {
        fun letter(c: String) = FlickKey(label = c, center = c)
        val row0 = "1234567890".map {
            FlickKey(label = it.toString(), center = it.toString(), longPressHint = null)
        }
        val row1 = "qwertyuiop".map { letter(it.toString()) }
        val row2 = listOf(SpacerKey(0.5f)) +
            "asdfghjkl".map { letter(it.toString()) } +
            listOf(SpacerKey(0.5f))
        val row3 = listOf(
            FunctionKey(
                label = "⇧",
                action = KeyAction.SHIFT,
                widthWeight = 1.5f,
                visualStyle = shiftStyle,
            ),
        ) + "zxcvbnm".map { letter(it.toString()) } + listOf(
            FunctionKey(label = "⌫", action = KeyAction.DELETE, widthWeight = 1.5f),
        )
        val row4 = listOf(
            FunctionKey(label = "あa", action = KeyAction.MODE_TOGGLE, widthWeight = 1.5f),
            FlickKey(label = ",", center = ","),
            FunctionKey(
                label = "空白",
                action = KeyAction.SPACE,
                widthWeight = 3f,
                visualStyle = KeyVisualStyle.NORMAL,
                supportsHorizontalSwipe = true,
            ),
            FlickKey(label = ".", center = "."),
            FunctionKey(label = "123", action = KeyAction.SYMBOL_TOGGLE, widthWeight = 1.5f),
            FunctionKey(
                label = "検索",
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
                KeyboardRow(row4),
            ),
            inputBehavior = InputBehavior.QWERTY,
        )
    }

    private fun drawOnce(
        layout: KeyboardLayout,
        state: QwertyTouchState,
        metrics: KeyboardMetrics = KeyboardMetrics.QWERTY,
        topOverflowAllowancePx: Float = 0f,
    ) {
        val rects = KeyboardLayoutCalculator.computeKeyRects(
            widthPx = width,
            heightPx = height,
            layout = layout,
            metrics = metrics,
            density = density,
        )
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        canvas.drawColor(KeyboardColors.keyboardBackground)
        renderer.draw(
            canvas = canvas,
            viewWidth = width,
            layout = layout,
            keyRects = rects,
            touchState = state,
            metrics = metrics,
            topOverflowAllowancePx = topOverflowAllowancePx,
        )
    }

    // ---- 1. 配色トークンとコントラスト ----

    /** WCAG の相対輝度。 */
    private fun luminance(color: Int): Double {
        fun channel(value: Int): Double {
            val c = value / 255.0
            return if (c <= 0.03928) c / 12.92 else ((c + 0.055) / 1.055).pow(2.4)
        }
        return 0.2126 * channel(Color.red(color)) +
            0.7152 * channel(Color.green(color)) +
            0.0722 * channel(Color.blue(color))
    }

    private fun contrast(a: Int, b: Int): Double {
        val la = luminance(a)
        val lb = luminance(b)
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    private fun assertTokens(colorName: String) {
        val fills = listOf(
            "accentKey" to KeyboardColors.accentKey,
            "accentKeyPressed" to KeyboardColors.accentKeyPressed,
            "activeKey" to KeyboardColors.activeKey,
            "activeKeyPressed" to KeyboardColors.activeKeyPressed,
            "lockedKey" to KeyboardColors.lockedKey,
            "lockedKeyPressed" to KeyboardColors.lockedKeyPressed,
            "keyHintText" to KeyboardColors.keyHintText,
            "keyBottomShadow" to KeyboardColors.keyBottomShadow,
            "popupSelectedBackground" to KeyboardColors.popupSelectedBackground,
        )
        fills.forEach { (name, value) ->
            assertTrue("$colorName の $name が未設定", value != 0)
        }
        listOf(
            "accentKeyText" to KeyboardColors.accentKeyText,
            "activeKeyText" to KeyboardColors.activeKeyText,
            "lockedKeyText" to KeyboardColors.lockedKeyText,
            "popupSelectedText" to KeyboardColors.popupSelectedText,
        ).forEach { (name, value) ->
            assertTrue("$colorName の $name が未設定", value != 0)
        }

        // 面と文字のコントラスト（QWERTY の主役キーは 4.5:1 以上を確保する）
        val pairs = listOf(
            "accentKey" to (KeyboardColors.accentKey to KeyboardColors.accentKeyText),
            "accentKeyPressed" to
                (KeyboardColors.accentKeyPressed to KeyboardColors.accentKeyText),
            "activeKey" to (KeyboardColors.activeKey to KeyboardColors.activeKeyText),
            "activeKeyPressed" to
                (KeyboardColors.activeKeyPressed to KeyboardColors.activeKeyText),
            "lockedKey" to (KeyboardColors.lockedKey to KeyboardColors.lockedKeyText),
            "lockedKeyPressed" to
                (KeyboardColors.lockedKeyPressed to KeyboardColors.lockedKeyText),
            "popupSelectedBackground" to
                (KeyboardColors.popupSelectedBackground to KeyboardColors.popupSelectedText),
            "key" to (KeyboardColors.key to KeyboardColors.keyText),
            "keyHintText" to (KeyboardColors.key to KeyboardColors.keyHintText),
        )
        pairs.forEach { (name, colors) ->
            val ratio = contrast(colors.first, colors.second)
            assertTrue("$colorName の $name のコントラスト不足: $ratio", ratio >= 3.0)
        }
    }

    @Test
    fun `ライトテーマの新規トークンはコントラストを満たす`() {
        KeyboardColors.setDark(false)
        assertTokens("ライト")
        // ライトの Enter は濃いブルー地に白文字
        assertTrue(contrast(KeyboardColors.accentKey, KeyboardColors.accentKeyText) >= 4.5)
    }

    @Test
    fun `ダークテーマの新規トークンもコントラストを満たす`() {
        KeyboardColors.setDark(true)
        assertTokens("ダーク")
        // ダークの Enter は淡いブルー地に濃紺文字
        assertTrue(contrast(KeyboardColors.accentKey, KeyboardColors.accentKeyText) >= 4.5)
    }

    // ---- 2. 最上段キーのポップアップ被り対策（#10） ----

    @Test
    fun `上部バーがあれば最上段キーのバルーンはキーの上に出る`() {
        val allowance = 48f * density
        // 最上段キー（外周余白 5dp ぶん下がった位置）を想定
        val anchor = RectF(360f, 5f * density, 460f, 60f * density)
        val balloon = renderer.computeBalloonRect(
            anchor = anchor,
            textWidthPx = 40f,
            viewWidthPx = width.toFloat(),
            topOverflowAllowancePx = allowance,
        )
        assertTrue(
            "バルーンの下端 ${balloon.bottom} がキー上端 ${anchor.top} より下にある",
            balloon.bottom < anchor.top,
        )
        assertTrue("バルーンの左端が画面外: ${balloon.left}", balloon.left >= 0f)
        assertTrue("バルーンの右端が画面外: ${balloon.right}", balloon.right <= width.toFloat())
    }

    @Test
    fun `上部バーが無いときはバルーンが view 内に収まる`() {
        val anchor = RectF(360f, 5f * density, 460f, 60f * density)
        val balloon = renderer.computeBalloonRect(
            anchor = anchor,
            textWidthPx = 40f,
            viewWidthPx = width.toFloat(),
            topOverflowAllowancePx = 0f,
        )
        // はみ出し不可なので View 上端付近へ寄せる（少なくとも画面外へは出さない）
        assertTrue("バルーンの上端が画面外: ${balloon.top}", balloon.top >= -0.01f)
        assertTrue(balloon.height() > 0f)
    }

    @Test
    fun `右端のキーでもバルーンは view 内にクランプされる`() {
        val anchor = RectF(width - 60f, 300f * density, width - 10f, 350f * density)
        val balloon = renderer.computeBalloonRect(
            anchor = anchor,
            textWidthPx = 200f,
            viewWidthPx = width.toFloat(),
            topOverflowAllowancePx = 48f * density,
        )
        assertTrue(balloon.right <= width.toFloat())
    }

    // ---- 3. 全状態で描画が完走する ----

    @Test
    fun `通常状態と押下状態を描画できる`() {
        val base = layout()
        drawOnce(base, QwertyTouchState())
        drawOnce(base, QwertyTouchState(pressedRow = 1, pressedCol = 0))
        drawOnce(base, QwertyTouchState(pressedRow = 0, pressedCol = 3))
    }

    @Test
    fun `長押しポップアップを描画できる`() {
        val state = QwertyTouchState(
            pressedRow = 0,
            pressedCol = 1,
            popupItems = listOf("1", "!", "?", ":"),
            popupSelectedIndex = 2,
            popupAnchorRow = 0,
            popupAnchorCol = 1,
        )
        drawOnce(layout(), state)
        // 左端のキー（クランプが効く位置）でも描ける
        drawOnce(
            layout(),
            state.copy(popupAnchorRow = 0, popupAnchorCol = 0, popupSelectedIndex = 0),
        )
    }

    @Test
    fun `shift on と caps lock とスペーススワイプを描画できる`() {
        drawOnce(layout(KeyVisualStyle.ACTIVE), QwertyTouchState())
        drawOnce(layout(KeyVisualStyle.LOCKED), QwertyTouchState())
        // スペースキーは 5 行構成の最終行、左から 3 番目
        drawOnce(
            layout(),
            QwertyTouchState(
                pressedRow = 4,
                pressedCol = 2,
                isSpaceSwiping = true,
            ),
        )
    }

    @Test
    fun `flick メトリクスでも例外なく描画できる`() {
        // Wave 2 で FLICK 側から誤って呼ばれても壊れないこと
        drawOnce(
            KeyboardLayouts.forMode(KeyboardMode.KANA),
            QwertyTouchState(pressedRow = 0, pressedCol = 0),
            metrics = KeyboardMetrics.FLICK,
        )
    }

    @Test
    fun `空の矩形でも描画が落ちない`() {
        // レイアウト直後（矩形未計算）に描かれても例外にしない
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        renderer.draw(
            canvas = Canvas(bitmap),
            viewWidth = width,
            layout = layout(),
            keyRects = emptyList(),
            touchState = QwertyTouchState(pressedRow = 3, pressedCol = 5),
            metrics = KeyboardMetrics.QWERTY,
        )
    }
}
