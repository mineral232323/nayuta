package com.nayuta.ime.keyboard

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF

/**
 * かな 12 キー（[FlickKeyboardView]）と QWERTY / 記号（[QwertyKeyRenderer]）で共有する
 * キー面・アイコン・バルーンの描画ヘルパ。
 *
 * 2 つの描画系は寸法トークン（[KeyboardMetrics]）とキーの並べ方が違うだけで、
 * 「キーの面・立体エッジ・文字の収め方・改行アイコン・押下バルーン」は同じでなければ
 * ならない（モードを切り替えたときに別のキーボードに見える原因になる）。
 *
 * 描画のたびに [Paint] を作らないよう、呼び出し側が持っている Paint を渡す。
 * 状態は持たないので、どちらの View からも同じ関数を呼べる。
 */
object KeySurfaceRenderer {

    /** ラベルに使ってよいキー幅の割合（小さい画面ではみ出さないための余白）。 */
    private const val FITTED_TEXT_WIDTH_RATIO = 0.82f

    /** 押下バルーンの高さ（dp）。 */
    const val BALLOON_HEIGHT_DP = 44f

    /** 上部へはみ出せないときのコンパクトバルーンの高さ（dp）。 */
    const val COMPACT_BALLOON_HEIGHT_DP = 34f

    /** 押下バルーンの角丸（dp）と、キーとのすき間（dp）。 */
    private const val BALLOON_RADIUS_DP = 13f
    private const val BALLOON_GAP_DP = 8f

    /** 立体エッジの厚み（dp）。 */
    private const val ELEVATION_EDGE_DP = 1f

    /** 影の近似に使う半透明角丸の枚数と 1 枚あたりの広がり（dp）。 */
    private const val SHADOW_LAYERS = 3
    private const val SHADOW_GROW_DP = 1.2f

    /**
     * キー面の色。
     *
     * 文字キーは白面（押下で状態レイヤー）、機能キーは [KeyVisualStyle] に追従する。
     */
    fun fillColorOf(key: KeySpec, pressed: Boolean): Int = when (key) {
        is FunctionKey -> when (key.visualStyle) {
            KeyVisualStyle.NORMAL ->
                if (pressed) KeyboardColors.keyPressed else KeyboardColors.key

            KeyVisualStyle.FUNCTION ->
                if (pressed) KeyboardColors.functionKeyPressed else KeyboardColors.functionKey

            KeyVisualStyle.ACCENT ->
                if (pressed) KeyboardColors.accentKeyPressed else KeyboardColors.accentKey

            KeyVisualStyle.ACTIVE ->
                if (pressed) KeyboardColors.activeKeyPressed else KeyboardColors.activeKey

            KeyVisualStyle.LOCKED ->
                if (pressed) KeyboardColors.lockedKeyPressed else KeyboardColors.lockedKey
        }

        is FlickKey -> if (pressed) KeyboardColors.keyPressed else KeyboardColors.key
        is SpacerKey -> KeyboardColors.keyboardBackground
    }

    /** [KeyVisualStyle] に応じた文字色。 */
    fun textColorOf(key: KeySpec): Int = when (key) {
        is FunctionKey -> when (key.visualStyle) {
            KeyVisualStyle.ACCENT -> KeyboardColors.accentKeyText
            KeyVisualStyle.ACTIVE -> KeyboardColors.activeKeyText
            KeyVisualStyle.LOCKED -> KeyboardColors.lockedKeyText
            KeyVisualStyle.NORMAL, KeyVisualStyle.FUNCTION -> KeyboardColors.keyText
        }

        else -> KeyboardColors.keyText
    }

    /**
     * キー面を描く。
     *
     * [KeyboardMetrics.drawKeyElevationEdge] が true なら、下端に 1dp の薄いエッジを
     * 敷いてから面を塗る（かな 12 キーと QWERTY で同じ立体感にする）。
     */
    fun drawKeySurface(
        canvas: Canvas,
        rect: RectF,
        key: KeySpec,
        pressed: Boolean,
        radius: Float,
        metrics: KeyboardMetrics,
        fillPaint: Paint,
        edgePaint: Paint,
        density: Float,
    ) {
        if (metrics.drawKeyElevationEdge) {
            val edge = ELEVATION_EDGE_DP * density
            edgePaint.color = KeyboardColors.keyBottomShadow
            canvas.drawRoundRect(
                rect.left,
                rect.top + edge,
                rect.right,
                rect.bottom + edge,
                radius,
                radius,
                edgePaint,
            )
        }
        fillPaint.color = fillColorOf(key, pressed)
        canvas.drawRoundRect(rect, radius, radius, fillPaint)
    }

    /**
     * キー幅の [FITTED_TEXT_WIDTH_RATIO] に収まるよう [paint] の文字サイズを縮めて中央に描く。
     *
     * `"123"` / `"確定"` / `"日本語"` / `"検索"` のような 2 文字以上のラベルでも、
     * 幅 320dp の小さい画面や細い補助列ではみ出さないようにする。
     */
    fun drawFittedText(
        canvas: Canvas,
        text: String,
        rect: RectF,
        paint: Paint,
        centerY: Float,
        minSizePx: Float,
    ) {
        val baseSize = paint.textSize
        val maxWidth = rect.width() * FITTED_TEXT_WIDTH_RATIO
        var size = baseSize
        var width = paint.measureText(text)
        // 収まるまで段階的に縮める（文字数が多いラベルでも 1〜2 回で決まる）。
        repeat(4) {
            if (width <= maxWidth || size <= minSizePx) return@repeat
            size *= (maxWidth / width).coerceIn(0.5f, 1f)
            paint.textSize = size
            width = paint.measureText(text)
        }
        canvas.drawText(text, rect.centerX(), centerYFor(paint, centerY), paint)
        paint.textSize = baseSize
    }

    /**
     * Enter（改行）キーの折れ矢印アイコン。
     *
     * `"↵"` の文字は端末フォント依存で極端に小さく見えるため、両方のキーボードで
     * ベクターパスを描く（見た目を揃える）。
     */
    fun drawReturnIcon(
        canvas: Canvas,
        rect: RectF,
        color: Int,
        strokePaint: Paint,
        path: Path,
        density: Float,
    ) {
        fun dp(value: Float): Float = value * density
        val cx = rect.centerX()
        val cy = rect.centerY()
        val rightX = cx + dp(8f)
        val leftX = cx - dp(8f)
        val topY = cy - dp(5f)
        val midY = cy + dp(1.5f)
        val head = dp(4.5f)

        path.reset()
        // 右上から下に降りて左へ伸びる軸
        path.moveTo(rightX, topY)
        path.lineTo(rightX, midY)
        path.lineTo(leftX, midY)
        // 左向きの矢じり
        path.moveTo(leftX + head, midY - head)
        path.lineTo(leftX, midY)
        path.lineTo(leftX + head, midY + head)

        strokePaint.color = color
        strokePaint.strokeWidth = dp(2.1f)
        canvas.drawPath(path, strokePaint)
    }

    /** 影を [SHADOW_LAYERS] 層の半透明角丸で近似する（ハードウェア描画で軽く済ませる）。 */
    fun drawShadow(canvas: Canvas, rect: RectF, radius: Float, paint: Paint, density: Float) {
        for (layer in SHADOW_LAYERS downTo 1) {
            val grow = SHADOW_GROW_DP * density * layer
            paint.color = KeyboardColors.balloonShadow
            canvas.drawRoundRect(
                rect.left - grow,
                rect.top - grow + 1.5f * density,
                rect.right + grow,
                rect.bottom + grow + 1.5f * density,
                radius + grow,
                radius + grow,
                paint,
            )
        }
    }

    /**
     * 押下バルーンの矩形。
     *
     * 上部に [topOverflowAllowancePx] ぶんはみ出してよい場合（上部バー常設時）は、
     * 最上段のキーでもバルーンがキーの外（上）へ出るので指に隠れない。はみ出せない
     * 場合（0）は、収まらないときだけコンパクトサイズへ切り替える。
     */
    fun computeBalloonRect(
        anchor: RectF,
        widthPx: Float,
        viewWidthPx: Float,
        topOverflowAllowancePx: Float,
        density: Float,
    ): RectF {
        fun dp(value: Float): Float = value * density
        val normalHeight = dp(BALLOON_HEIGHT_DP)
        val compactHeight = dp(COMPACT_BALLOON_HEIGHT_DP)
        val gap = dp(BALLOON_GAP_DP)
        val minTop = -topOverflowAllowancePx + dp(2f)

        val normalTop = anchor.top - normalHeight - gap
        val useCompact = topOverflowAllowancePx < dp(44f) && normalTop < dp(2f)
        val height = if (useCompact) compactHeight else normalHeight
        val top = (anchor.top - height - gap).coerceAtLeast(minTop)

        val maxLeft = (viewWidthPx - widthPx - dp(4f)).coerceAtLeast(dp(4f))
        val left = (anchor.centerX() - widthPx / 2f).coerceIn(dp(4f), maxLeft)
        return RectF(left, top, left + widthPx, top + height)
    }

    /** 押下バルーンの角丸（px）。 */
    fun balloonRadius(density: Float): Float = BALLOON_RADIUS_DP * density

    /** テキストの縦中心を [centerY] に合わせるためのベースライン。 */
    fun centerYFor(paint: Paint, centerY: Float): Float =
        centerY - (paint.ascent() + paint.descent()) / 2f
}
