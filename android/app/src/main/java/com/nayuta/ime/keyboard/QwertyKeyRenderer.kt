package com.nayuta.ime.keyboard

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface

/**
 * QWERTY / 記号キーボード専用の描画クラス。
 *
 * 12 キーかな（[InputBehavior.FLICK]）と違い、QWERTY は 1 キーが小さく縦横比も違うため、
 * 専用の寸法トークン（[KeyboardMetrics]）と配色トークン（[KeyboardColors]）で描く。
 * 入力判定は持たず、[QwertyTouchState] のスナップショットを描くだけにしてある
 * （Task A のタッチエンジンと疎結合にするため）。
 *
 * 描画内容:
 * - キー面（[KeyVisualStyle] に応じた配色）と下端 1dp の薄い立体エッジ
 * - 1 文字ラベル / 機能キーラベル（キー幅に応じて自動縮小）
 * - キー右上の長押しヒント、CapsLock の下線インジケータ
 * - 押下中のバルーン（最上段でも上部バーへはみ出して指に隠れない）
 * - 長押し代替文字ポップアップ（横並び・選択中セルのハイライト）
 */
class QwertyKeyRenderer(
    private val density: Float,
    private val scaledDensity: Float,
) {

    private val surfacePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val outlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
    }
    private val iconStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val iconPath = Path()

    private val sans = Typeface.create("sans-serif", Typeface.NORMAL)
    private val sansMedium = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = sans
    }
    private val functionLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = sansMedium
    }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.RIGHT
        typeface = sans
    }

    /**
     * キーボード全体（全キー＋押下バルーン or 長押しポップアップ）を描画する。
     *
     * @param viewWidth View の幅（px）。ポップアップの左右クランプに使う。
     * @param keyRects [KeyboardLayoutCalculator.computeKeyRects] が返した矩形。
     * @param touchState 押下・ポップアップ・スワイプの現在状態。
     * @param metrics 入力方式ごとの寸法トークン。
     * @param topOverflowAllowancePx 親ビューの上部バー領域へはみ出して描画できる余白（px）。
     *   0 の場合は View 上端内に収めるフォールバックを行う。
     */
    fun draw(
        canvas: Canvas,
        viewWidth: Int,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        touchState: QwertyTouchState,
        metrics: KeyboardMetrics,
        topOverflowAllowancePx: Float = 0f,
    ) {
        layout.rows.forEachIndexed { rowIndex, row ->
            row.keys.forEachIndexed { columnIndex, key ->
                if (key is SpacerKey) return@forEachIndexed
                val rect = keyRects.getOrNull(rowIndex)?.getOrNull(columnIndex)
                    ?: return@forEachIndexed
                val pressed = touchState.pressedRow == rowIndex &&
                    touchState.pressedCol == columnIndex
                // 数字行（5 行構成の先頭行）だけラベルを小さくする。
                val isNumberRow = rowIndex == 0 && layout.rows.size >= 5
                drawKey(canvas, rect, key, pressed, metrics, isNumberRow, touchState, layout.mode)
            }
        }

        if (touchState.isPopupVisible) {
            drawPopup(canvas, viewWidth, keyRects, touchState, topOverflowAllowancePx)
        } else {
            drawBalloon(
                canvas,
                viewWidth,
                layout,
                keyRects,
                touchState,
                topOverflowAllowancePx,
            )
        }
    }

    // ------------------------------------------------------------------
    // キー 1 個
    // ------------------------------------------------------------------

    /** キー面・ラベル・ヒント・インジケータを描く。 */
    private fun drawKey(
        canvas: Canvas,
        rect: RectF,
        key: KeySpec,
        pressed: Boolean,
        metrics: KeyboardMetrics,
        isNumberRow: Boolean,
        touchState: QwertyTouchState,
        mode: KeyboardMode,
    ) {
        val radius = metrics.cornerRadiusDp * density
        drawKeySurface(canvas, rect, key, pressed, radius, metrics)

        when (key) {
            is FlickKey -> drawFlickKeyLabel(canvas, rect, key, metrics, isNumberRow)
            is FunctionKey ->
                drawFunctionKeyLabel(canvas, rect, key, metrics, touchState, mode)

            is SpacerKey -> Unit
        }
    }

    /** キー面を描く。QWERTY では下端 1dp の薄いエッジを敷いて立体感を出す。 */
    private fun drawKeySurface(
        canvas: Canvas,
        rect: RectF,
        key: KeySpec,
        pressed: Boolean,
        radius: Float,
        metrics: KeyboardMetrics,
    ) {
        if (metrics.drawKeyElevationEdge) {
            shadowPaint.color = KeyboardColors.keyBottomShadow
            val edge = dp(1f)
            canvas.drawRoundRect(
                rect.left,
                rect.top + edge,
                rect.right,
                rect.bottom + edge,
                radius,
                radius,
                shadowPaint,
            )
        }
        surfacePaint.color = fillColorOf(key, pressed)
        canvas.drawRoundRect(rect, radius, radius, surfacePaint)
    }

    /** [KeyVisualStyle] に応じたキー面の色。 */
    private fun fillColorOf(key: KeySpec, pressed: Boolean): Int = when (key) {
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
    private fun textColorOf(key: KeySpec): Int = when (key) {
        is FunctionKey -> when (key.visualStyle) {
            KeyVisualStyle.ACCENT -> KeyboardColors.accentKeyText
            KeyVisualStyle.ACTIVE -> KeyboardColors.activeKeyText
            KeyVisualStyle.LOCKED -> KeyboardColors.lockedKeyText
            KeyVisualStyle.NORMAL, KeyVisualStyle.FUNCTION -> KeyboardColors.keyText
        }

        else -> KeyboardColors.keyText
    }

    /**
     * 1 文字キーのラベル。
     *
     * 数字行（5 行構成の先頭行）だけは少し小さく描く。長押しヒントがあるキーは
     * ヒントと重ならないようメインラベルをわずかに下げる。
     */
    private fun drawFlickKeyLabel(
        canvas: Canvas,
        rect: RectF,
        key: FlickKey,
        metrics: KeyboardMetrics,
        isNumberRow: Boolean,
    ) {
        labelPaint.color = KeyboardColors.keyText
        val baseSp = if (isNumberRow) metrics.numberRowLabelSp else metrics.letterLabelSp
        labelPaint.textSize = sp(baseSp)
        val centerY = if (key.longPressHint != null) {
            rect.centerY() + dp(1.5f)
        } else {
            rect.centerY()
        }
        drawFittedText(canvas, key.label, rect, labelPaint, centerY)

        val hint = key.longPressHint
        if (hint != null) {
            hintPaint.color = KeyboardColors.keyHintText
            hintPaint.textSize = sp(metrics.hintLabelSp)
            canvas.drawText(
                hint,
                rect.right - dp(4f),
                centerYFor(hintPaint, rect.top + dp(9.5f)),
                hintPaint,
            )
        }
    }

    /** 機能キーのラベル。CapsLock のインジケータとスペーススワイプの表示もここで描く。 */
    private fun drawFunctionKeyLabel(
        canvas: Canvas,
        rect: RectF,
        key: FunctionKey,
        metrics: KeyboardMetrics,
        touchState: QwertyTouchState,
        mode: KeyboardMode,
    ) {
        val textColor = textColorOf(key)
        // Enter の改行アイコン「↵」は端末フォント依存で極端に小さく見えるため、
        // ベクターパスで視認性の高い折れ矢印を描く。
        if (key.action == KeyAction.ENTER && key.label == "↵") {
            drawReturnIcon(canvas, rect, textColor)
        } else if (isModeToggleKey(key)) {
            functionLabelPaint.textSize = sp(metrics.functionLabelSp)
            drawModeToggleLabel(
                canvas = canvas,
                rect = rect,
                paint = functionLabelPaint,
                mode = mode,
                defaultColor = textColor,
                minSizePx = dp(7f),
            )
        } else {
            functionLabelPaint.color = textColor
            val isSingleSymbol = key.label.length == 1
            val textSp = if (isSingleSymbol) ICON_FUNCTION_LABEL_SP else metrics.functionLabelSp
            functionLabelPaint.textSize = sp(textSp)
            drawFittedText(canvas, key.label, rect, functionLabelPaint, rect.centerY())
        }

        if (key.visualStyle == KeyVisualStyle.LOCKED) {
            drawCapsLockIndicator(canvas, rect)
        }
        if (touchState.isSpaceSwiping && key.supportsHorizontalSwipe) {
            drawSpaceSwipeHints(canvas, rect, metrics)
        }
    }

    /** Enter（改行）キーの折れ矢印アイコンをベクターパスで描く。 */
    private fun drawReturnIcon(canvas: Canvas, rect: RectF, color: Int) {
        val cx = rect.centerX()
        val cy = rect.centerY()
        val rightX = cx + dp(8f)
        val leftX = cx - dp(8f)
        val topY = cy - dp(5f)
        val midY = cy + dp(1.5f)
        val head = dp(4.5f)

        iconPath.reset()
        // 右上から下に降りて左へ伸びる軸
        iconPath.moveTo(rightX, topY)
        iconPath.lineTo(rightX, midY)
        iconPath.lineTo(leftX, midY)
        // 左向きの矢じり
        iconPath.moveTo(leftX + head, midY - head)
        iconPath.lineTo(leftX, midY)
        iconPath.lineTo(leftX + head, midY + head)

        iconStrokePaint.color = color
        iconStrokePaint.strokeWidth = dp(2.1f)
        canvas.drawPath(iconPath, iconStrokePaint)
    }

    /** スペースバーの左右スワイプ中に、カーソル移動中であることを示す薄い矢印。 */
    private fun drawSpaceSwipeHints(canvas: Canvas, rect: RectF, metrics: KeyboardMetrics) {
        functionLabelPaint.color = KeyboardColors.keySubTextActive
        functionLabelPaint.textSize = sp(metrics.functionLabelSp)
        val baseline = centerYFor(functionLabelPaint, rect.centerY())
        canvas.drawText("◀", rect.left + dp(12f), baseline, functionLabelPaint)
        canvas.drawText("▶", rect.right - dp(12f), baseline, functionLabelPaint)
    }

    /** CapsLock 中であることを示す丸角バー（Shift ラベルの下）。 */
    private fun drawCapsLockIndicator(canvas: Canvas, rect: RectF) {
        val width = dp(12f)
        val height = dp(2f)
        val centerY = rect.centerY() + dp(12f)
        surfacePaint.color = KeyboardColors.lockedKeyText
        canvas.drawRoundRect(
            rect.centerX() - width / 2f,
            centerY - height / 2f,
            rect.centerX() + width / 2f,
            centerY + height / 2f,
            height / 2f,
            height / 2f,
            surfacePaint,
        )
    }

    /**
     * キー幅の 82% に収まるよう [paint] の文字サイズを縮小して中央に描く。
     *
     * `"123"` / `"Space"` / `"検索"` / `"=<"` のような 2 文字以上のラベルでも
     * 幅 320dp の小さい画面ではみ出さないようにするための処理。
     */
    private fun drawFittedText(
        canvas: Canvas,
        text: String,
        rect: RectF,
        paint: Paint,
        centerY: Float,
    ) {
        val baseSize = paint.textSize
        val maxWidth = rect.width() * 0.82f
        var size = baseSize
        var width = paint.measureText(text)
        // 収まるまで段階的に縮める（文字数が多いラベルでも 1〜2 回で決まる）。
        repeat(4) {
            if (width <= maxWidth || size <= dp(7f)) return@repeat
            size *= (maxWidth / width).coerceIn(0.5f, 1f)
            paint.textSize = size
            width = paint.measureText(text)
        }
        canvas.drawText(text, rect.centerX(), centerYFor(paint, centerY), paint)
        paint.textSize = baseSize
    }

    // ------------------------------------------------------------------
    // 押下バルーン（最上段キーの被り対策 #10）
    // ------------------------------------------------------------------

    /**
     * 押下中のキーの上に出すバルーンの矩形（純粋関数・テスト用に公開）。
     *
     * 上部に [topOverflowAllowancePx] ぶんはみ出してよい場合（上部バー常設時）は、
     * 最上段キーでもバルーンがキーの外（上）に出るので指に隠れない。
     * はみ出せない場合（0）は、収まらないときだけコンパクトサイズへ切り替える。
     */
    fun computeBalloonRect(
        anchor: RectF,
        textWidthPx: Float,
        viewWidthPx: Float,
        topOverflowAllowancePx: Float,
    ): RectF {
        val normalHeight = dp(BALLOON_HEIGHT_DP)
        val compactHeight = dp(COMPACT_BALLOON_HEIGHT_DP)
        val gap = dp(8f)
        val minTop = -topOverflowAllowancePx + dp(2f)

        val normalTop = anchor.top - normalHeight - gap
        // 上部へはみ出せず、通常サイズではキーの上端より下にしか置けない場合だけ縮める。
        val useCompact = topOverflowAllowancePx < dp(44f) && normalTop < dp(2f)
        val height = if (useCompact) compactHeight else normalHeight
        val top = (anchor.top - height - gap).coerceAtLeast(minTop)

        val left = clampLeft(anchor.centerX(), textWidthPx, viewWidthPx)
        return RectF(left, top, left + textWidthPx, top + height)
    }

    /** 押している文字を出す Gboard 風バルーン。 */
    private fun drawBalloon(
        canvas: Canvas,
        viewWidth: Int,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        touchState: QwertyTouchState,
        topOverflowAllowancePx: Float,
    ) {
        if (!touchState.isPressed) return
        val key = layout.rows.getOrNull(touchState.pressedRow)
            ?.keys?.getOrNull(touchState.pressedCol) as? FlickKey ?: return
        val anchor = keyRects.getOrNull(touchState.pressedRow)
            ?.getOrNull(touchState.pressedCol) ?: return
        val text = key.output(FlickDirection.CENTER) ?: return

        labelPaint.textSize = sp(BALLOON_TEXT_SP)
        val width = labelPaint.measureText(text) + dp(16f) * 2f
        val bubble = computeBalloonRect(anchor, width, viewWidth.toFloat(), topOverflowAllowancePx)
        val radius = dp(13f)

        drawShadow(canvas, bubble, radius)

        surfacePaint.color = KeyboardColors.balloonBackground
        canvas.drawRoundRect(bubble, radius, radius, surfacePaint)

        outlinePaint.color = KeyboardColors.balloonOutline
        outlinePaint.strokeWidth = dp(0.7f)
        canvas.drawRoundRect(bubble, radius, radius, outlinePaint)

        labelPaint.color = KeyboardColors.balloonText
        labelPaint.typeface = sansMedium
        canvas.drawText(
            text,
            bubble.centerX(),
            centerYFor(labelPaint, bubble.centerY()),
            labelPaint,
        )
        labelPaint.typeface = sans
    }

    // ------------------------------------------------------------------
    // 長押し代替文字ポップアップ（#7）
    // ------------------------------------------------------------------

    /**
     * 長押しポップアップを描く。
     *
     * セル幅・左端は Wave 0 の [PopupGeometry] をそのまま使う。タッチ側（Task A）と
     * 同じ計算を共有することで、選択位置と描画位置が 1px もずれない。
     */
    private fun drawPopup(
        canvas: Canvas,
        viewWidth: Int,
        keyRects: List<List<RectF>>,
        touchState: QwertyTouchState,
        topOverflowAllowancePx: Float,
    ) {
        val items = touchState.popupItems
        if (items.isEmpty()) return
        val anchor = keyRects.getOrNull(touchState.popupAnchorRow)
            ?.getOrNull(touchState.popupAnchorCol) ?: return

        val cellWidth = dp(PopupGeometry.CELL_WIDTH_DP)
        val totalWidth = cellWidth * items.size
        val left = PopupGeometry.computePopupLeft(
            anchorCenterX = anchor.centerX(),
            itemCount = items.size,
            cellWidthPx = cellWidth,
            viewWidthPx = viewWidth.toFloat(),
            edgePaddingPx = dp(4f),
        )
        val height = dp(POPUP_HEIGHT_DP)
        val top = (anchor.top - height - dp(8f))
            .coerceAtLeast(-topOverflowAllowancePx + dp(2f))
        val popup = RectF(left, top, left + totalWidth, top + height)
        val radius = dp(12f)

        drawShadow(canvas, popup, radius)

        surfacePaint.color = KeyboardColors.balloonBackground
        canvas.drawRoundRect(popup, radius, radius, surfacePaint)

        outlinePaint.color = KeyboardColors.balloonOutline
        outlinePaint.strokeWidth = dp(0.7f)
        canvas.drawRoundRect(popup, radius, radius, outlinePaint)

        items.forEachIndexed { index, item ->
            val cellLeft = popup.left + cellWidth * index
            val cell = RectF(cellLeft, popup.top, cellLeft + cellWidth, popup.bottom)
            val selected = index == touchState.popupSelectedIndex
            if (selected) {
                val padding = dp(3f)
                surfacePaint.color = KeyboardColors.popupSelectedBackground
                val pill = RectF(
                    cell.left + padding,
                    cell.top + padding,
                    cell.right - padding,
                    cell.bottom - padding,
                )
                val pillRadius = dp(9f)
                canvas.drawRoundRect(pill, pillRadius, pillRadius, surfacePaint)
            }
            labelPaint.color = if (selected) {
                KeyboardColors.popupSelectedText
            } else {
                KeyboardColors.keyText
            }
            labelPaint.typeface = if (selected) sansMedium else sans
            labelPaint.textSize = sp(POPUP_TEXT_SP)
            drawFittedText(canvas, item, cell, labelPaint, cell.centerY())
            labelPaint.typeface = sans
        }
    }

    // ------------------------------------------------------------------
    // 共通処理
    // ------------------------------------------------------------------

    /** 影を 3 層の半透明角丸で近似する（ShadowLayer に頼らずハードウェア描画で軽く済む）。 */
    private fun drawShadow(canvas: Canvas, rect: RectF, radius: Float) {
        for (layer in 3 downTo 1) {
            val grow = dp(1.2f) * layer
            shadowPaint.color = KeyboardColors.balloonShadow
            canvas.drawRoundRect(
                rect.left - grow,
                rect.top - grow + dp(1.5f),
                rect.right + grow,
                rect.bottom + grow + dp(1.5f),
                radius + grow,
                radius + grow,
                shadowPaint,
            )
        }
    }

    /** ポップアップ・バルーンの左端を View 内に収める。 */
    private fun clampLeft(centerX: Float, width: Float, viewWidthPx: Float): Float {
        val maxLeft = (viewWidthPx - width - dp(4f)).coerceAtLeast(dp(4f))
        return (centerX - width / 2f).coerceIn(dp(4f), maxLeft)
    }

    /** テキストの縦中心を [centerY] に合わせるためのベースライン。 */
    private fun centerYFor(paint: Paint, centerY: Float): Float =
        centerY - (paint.ascent() + paint.descent()) / 2f

    private fun dp(value: Float): Float = value * density

    private fun sp(value: Float): Float = value * scaledDensity

    private companion object {
        /** バルーンの高さ（dp）。 */
        const val BALLOON_HEIGHT_DP = 44f

        /** 上部へはみ出せないときのコンパクトバルーンの高さ（dp）。 */
        const val COMPACT_BALLOON_HEIGHT_DP = 34f

        /** バルーンの文字サイズ（sp）。 */
        const val BALLOON_TEXT_SP = 21f

        /** 長押しポップアップ全体の高さ（dp）。 */
        const val POPUP_HEIGHT_DP = 46f

        /** 長押しポップアップの文字サイズ（sp）。 */
        const val POPUP_TEXT_SP = 20f

        /** 1 文字のアイコン機能キー（✓ / ⇧ / ⌫ 等）の文字サイズ（sp）。 */
        const val ICON_FUNCTION_LABEL_SP = 19f
    }
}
