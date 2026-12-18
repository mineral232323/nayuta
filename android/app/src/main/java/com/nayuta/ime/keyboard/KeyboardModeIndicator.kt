package com.nayuta.ime.keyboard

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF

/** かな / 英字の切替キーに使うラベル。 */
internal const val MODE_TOGGLE_LABEL = "あa"

/** 現在の入力モード（かな / 英字）を色で示すべき「あa」切替キーか。 */
internal fun isModeToggleKey(key: FunctionKey): Boolean =
    key.label == MODE_TOGGLE_LABEL &&
        (key.action == KeyAction.MODE_TOGGLE || key.action == KeyAction.KANA_TOGGLE)

/**
 * 「あa」切替キーの（前半「あ」, 後半「a」）の文字色を返す。
 *
 * - かなモード（フリック / QWERTY / Dvorak）: 「あ」を青、「a」を控えめな色
 * - 英字モード（QWERTY / Dvorak / 12 キー）: 「あ」を控えめな色、「a」を青
 * - 数字・記号ページ: どちらも待機状態なので通常色のまま
 */
internal fun modeToggleColors(
    mode: KeyboardMode,
    defaultColor: Int,
): Pair<Int, Int> = when (mode) {
    KeyboardMode.KANA -> KeyboardColors.keySubTextActive to KeyboardColors.keySubText
    KeyboardMode.ALPHABET -> KeyboardColors.keySubText to KeyboardColors.keySubTextActive
    KeyboardMode.NUMBER,
    KeyboardMode.SYMBOL,
    KeyboardMode.SYMBOL_2,
    -> defaultColor to defaultColor
}

/**
 * 「あa」切替キーのラベルを、現在モード側だけ青（[KeyboardColors.keySubTextActive]）で描く。
 *
 * 12 キー（[FlickKeyboardView]）と QWERTY / Dvorak（[QwertyKeyRenderer]）で
 * 同じ見た目・同じサイズ調整になるよう共通化している。
 */
internal fun drawModeToggleLabel(
    canvas: Canvas,
    rect: RectF,
    paint: Paint,
    mode: KeyboardMode,
    defaultColor: Int,
    minSizePx: Float,
) {
    val baseSize = paint.textSize
    val savedAlign = paint.textAlign
    val savedColor = paint.color
    val maxWidth = rect.width() * 0.82f

    var size = baseSize
    var totalWidth = paint.measureText(MODE_TOGGLE_LABEL)
    repeat(4) {
        if (totalWidth <= maxWidth || size <= minSizePx) return@repeat
        size *= (maxWidth / totalWidth).coerceIn(0.5f, 1f)
        paint.textSize = size
        totalWidth = paint.measureText(MODE_TOGGLE_LABEL)
    }

    val (kanaColor, alphaColor) = modeToggleColors(mode, defaultColor)
    val kanaWidth = paint.measureText("あ")
    val alphaWidth = paint.measureText("a")
    val combinedWidth = kanaWidth + alphaWidth
    val startX = rect.centerX() - combinedWidth / 2f
    val baseline = rect.centerY() - (paint.ascent() + paint.descent()) / 2f

    paint.textAlign = Paint.Align.LEFT
    paint.color = kanaColor
    canvas.drawText("あ", startX, baseline, paint)
    paint.color = alphaColor
    canvas.drawText("a", startX + kanaWidth, baseline, paint)

    paint.textAlign = savedAlign
    paint.textSize = baseSize
    paint.color = savedColor
}
