package com.nayuta.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.util.TypedValue
import android.view.HapticFeedbackConstants
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View

/**
 * 12 キーフリック配列を自前で描画・入力処理する View。
 *
 * 配列の知識は一切持たず、[KeyboardLayouts] が渡す [KeyboardLayout] を
 * そのまま矩形に並べて描くだけにしてある（配列の変更はテーブル側だけで完結する）。
 *
 * 見た目は Gboard（Material 3）に寄せている:
 * - 白い角丸キー + ライトグレーの地、機能キーは一段暗いトーンで区別
 * - 押下は primary の状態レイヤー（薄いブルー）、フリック方向が決まったら
 *   そのサブラベルを primary 色・少し大きめ・太字で強調
 * - 押しているキーの上に、選択中の文字を出した白い角丸ポップアップ（影 + 輪郭）
 * - 機能キーはポップアップを出さない（Gboard と同じ）
 * - フリック判定は移動距離 [flickThresholdPx] を超えてから、上下左右のうち
 *   移動量が大きい軸で決める（8 方向ではなく 4 方向）
 */
class FlickKeyboardView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    /** サービス側への入力通知。キーボードは「どの文字か」を知るだけで、変換は知らない。 */
    interface Listener {
        fun onText(text: String)
        fun onDelete()
        fun onConvert()
        fun onSpace()
        fun onModeToggle()
        fun onCursorMove(direction: FlickDirection)
        fun onEnter()
        fun onTransformPrevious()
        fun onSmallPrevious()
        fun onDakutenPrevious()
        fun onHandakutenPrevious()
        fun onNumberToggle()
        fun onKanaToggle()
        /** FlickKey のダブルタップ。直前の [removeLast] を [insert] に置き換える。 */
        fun onDoubleTapText(removeLast: String, insert: String)
        fun onShift()
        fun onSymbolToggle()
        fun onAlphabetToggle()

        /**
         * Shift ダブルタップで CapsLock を切り替えた。
         * 既定は何もしない（Wave 1 以降でサービス側が実装する）。
         */
        fun onCapsLock() {}

        /** 記号 1 ページ目 ⇄ 2 ページ目の切替。 */
        fun onSymbolPage2Toggle() {}

        /** スペースバーの左右スワイプによるカーソル移動（負=左、正=右）。 */
        fun onSpaceSwipeCursor(steps: Int) {}

        /** Backspace 左スワイプによる単語削除。 */
        fun onDeleteWord() {}

        /** 長押しポップアップで選ばれた文字列の入力。既定では [onText] にフォールバック。 */
        fun onPopupText(text: String) {
            onText(text)
        }
    }

    var listener: Listener? = null

    private var layout: KeyboardLayout = KeyboardLayouts.forMode(KeyboardMode.KANA)

    /** rows × cols の矩形。layout かサイズが変わったときだけ作り直す。 */
    private var keyRects: List<List<RectF>> = emptyList()

    /**
     * 上部（親の候補バー帯）へはみ出して描いてよい高さ（px）。
     *
     * QWERTY の最上段キーの長押しポップアップ・押下バルーンは、キーボードの
     * 上端より上に出る必要がある。親が 48dp の帯を見せているときだけ
     * サービス側から `dp(48)` が入り、帯が無いときは 0 のままになる。
     */
    var topOverflowAllowancePx: Float = 0f

    /** QWERTY の副作用（入力・振動・再描画・遅延処理）を View 側へ戻すための境界。 */
    private val qwertyTouchHost = object : QwertyTouchHost {
        override fun onEmitText(text: String) {
            listener?.onText(text)
        }

        override fun onEmitPopupText(text: String) {
            listener?.onPopupText(text)
        }

        override fun onEmitAction(action: KeyAction) {
            dispatch(action)
        }

        override fun onSpaceSwipeCursor(steps: Int) {
            listener?.onSpaceSwipeCursor(steps)
        }

        override fun onDeleteWord() {
            listener?.onDeleteWord()
        }

        override fun onHaptic(isLight: Boolean) {
            haptic(
                if (isLight) {
                    HapticFeedbackConstants.KEYBOARD_TAP
                } else {
                    HapticFeedbackConstants.VIRTUAL_KEY
                },
            )
        }

        override fun onInvalidate() {
            invalidate()
        }

        override fun postDelayed(delayMs: Long, action: Runnable) {
            repeatHandler.postDelayed(action, delayMs)
        }

        override fun removeCallbacks(action: Runnable) {
            repeatHandler.removeCallbacks(action)
        }

        override val spaceSwipeCursorEnabled: Boolean
            get() = com.nayuta.ime.NayutaSettings.spaceSwipeCursorEnabled

        override val deleteSwipeWordEnabled: Boolean
            get() = com.nayuta.ime.NayutaSettings.deleteSwipeWordEnabled

        // 長押しポップアップの画面端クランプに必須。レイアウト前（幅 0）は
        // クランプ無しとして扱う。
        override val viewWidthPx: Float
            get() = this@FlickKeyboardView.width.toFloat().takeIf { it > 0f }
                ?: Float.POSITIVE_INFINITY
    }

    /** QWERTY / 記号のタッチ状態機械（[InputBehavior.FLICK] では使わない）。 */
    private val qwertyTouchEngine =
        QwertyTouchEngine(qwertyTouchHost, resources.displayMetrics.density)

    /** QWERTY / 記号の描画（[InputBehavior.FLICK] では使わない）。 */
    private val qwertyRenderer = QwertyKeyRenderer(
        resources.displayMetrics.density,
        resources.displayMetrics.scaledDensity,
    )

    // ---- Material 3 のタイポグラフィ ----
    private val sans = Typeface.create("sans-serif", Typeface.NORMAL)
    private val sansMedium = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    private val keyPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val shadowPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val outlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = sans
    }
    private val subLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = sans
    }
    private val functionLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = sansMedium
    }
    private val balloonTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = sansMedium
    }

    // ---- 押下状態 ----
    private var pressedRow = -1
    private var pressedCol = -1
    private var pressedDirection = FlickDirection.CENTER
    private var downX = 0f
    private var downY = 0f
    private var activePointerId = MotionEvent.INVALID_POINTER_ID

    /** 押下開始時刻（長押し判定用）。 */
    private var downTime = 0L

    private val repeatHandler = Handler(Looper.getMainLooper())
    private var repeatStarted = false

    /** 削除キーを押しっぱなしにしたときの連続削除。 */
    private val repeatDelete = object : Runnable {
        override fun run() {
            repeatStarted = true
            listener?.onDelete()
            repeatHandler.postDelayed(this, REPEAT_INTERVAL_MS)
        }
    }

    /** 直前のタップ位置と時刻（ダブルタップ判定用）。 */
    private var lastTapRow = -1
    private var lastTapCol = -1
    private var lastTapTime = 0L

    private val flickThresholdPx: Float
        get() = dp(com.nayuta.ime.NayutaSettings.flickThresholdDp)

    init {
        setBackgroundColor(KeyboardColors.keyboardBackground)
    }

    // ------------------------------------------------------------------
    // 公開 API
    // ------------------------------------------------------------------

    fun setLayout(layout: KeyboardLayout) {
        this.layout = layout
        clearPressed()
        // Shift タップのたびにレイアウトが作り直されるため、ここで CapsLock の
        // ダブルタップ履歴を消してはいけない（1 回目のタップで履歴が消えて
        // 2 回目がダブルタップにならない）。
        qwertyTouchEngine.reset(clearDoubleTap = false)
        // 幅・高さが決まっていれば、次の描画を待たずにキー矩形を作り直す
        // （モード切替直後にデバッグ API の `nayuta keyboard` が空を返さないように）。
        if (width > 0 && height > 0) rebuildRects(width, height) else keyRects = emptyList()
        requestLayout()
        invalidate()
    }

    /**
     * 入力欄が切り替わったときの状態リセット。
     *
     * 押下中・ジェスチャー中の状態に加えて、Shift ダブルタップの履歴も破棄する
     * （別の入力欄の 1 回目のタップと結び付いて勝手に CapsLock になるのを防ぐ）。
     */
    fun resetInputState() {
        clearPressed()
        repeatHandler.removeCallbacks(repeatDelete)
        repeatStarted = false
        qwertyTouchEngine.reset(clearDoubleTap = true)
    }

    /**
     * 現在のキー配置（View 内座標）を返す。読み取り専用。
     *
     * デバッグ API とテストが「どのキーがどこにあるか」を知るために使う。
     * 描画・入力の挙動には影響しない。
     */
    fun keyGeometry(): List<KeyGeometry> {
        val result = ArrayList<KeyGeometry>(keyRects.sumOf { it.size })
        layout.rows.forEachIndexed { rowIndex, row ->
            row.keys.forEachIndexed { columnIndex, key ->
                val rect = keyRects.getOrNull(rowIndex)?.getOrNull(columnIndex) ?: return@forEachIndexed
                result += KeyGeometry.from(rowIndex, columnIndex, key, rect)
            }
        }
        return result
    }

    /** レイアウト済みで、タッチを受け取れる状態か。 */
    fun isReadyForInput(): Boolean = keyRects.isNotEmpty() && width > 0 && height > 0

    /** フリック判定の閾値（px）。テストが同じ基準を使えるように公開する。 */
    fun flickThresholdPxForTest(): Float = flickThresholdPx

    // ------------------------------------------------------------------
    // 計測・レイアウト
    // ------------------------------------------------------------------

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        setMeasuredDimension(width, desiredHeight().toInt())
    }

    private fun desiredHeight(): Float =
        KeyboardLayoutCalculator.desiredHeightPx(
            layout = layout,
            rowUnitDp = com.nayuta.ime.NayutaSettings.rowUnitDp,
            metrics = KeyboardMetrics.forBehavior(layout.inputBehavior),
            density = resources.displayMetrics.density,
        )

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        rebuildRects(w, h)
    }

    /** 幅・高さからキー矩形を作り直す（計算は [KeyboardLayoutCalculator] に閉じている）。 */
    private fun rebuildRects(width: Int, height: Int) {
        keyRects = KeyboardLayoutCalculator.computeKeyRects(
            widthPx = width,
            heightPx = height,
            layout = layout,
            metrics = KeyboardMetrics.forBehavior(layout.inputBehavior),
            density = resources.displayMetrics.density,
        )
    }

    // ------------------------------------------------------------------
    // 描画
    // ------------------------------------------------------------------

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (keyRects.isEmpty()) rebuildRects(width, height)
        // QWERTY / 記号は専用レンダラーに丸投げする（押下・ポップアップ・スワイプの
        // 状態はタッチエンジンが持っている）。
        if (layout.inputBehavior == InputBehavior.QWERTY) {
            qwertyRenderer.draw(
                canvas = canvas,
                viewWidth = width,
                layout = layout,
                keyRects = keyRects,
                touchState = qwertyTouchEngine.state,
                metrics = KeyboardMetrics.QWERTY,
                topOverflowAllowancePx = topOverflowAllowancePx,
            )
            return
        }
        layout.rows.forEachIndexed { rowIndex, row ->
            row.keys.forEachIndexed { columnIndex, key ->
                if (key is SpacerKey) return@forEachIndexed
                val rect = keyRects.getOrNull(rowIndex)?.getOrNull(columnIndex) ?: return@forEachIndexed
                val isPressedKey = rowIndex == pressedRow && columnIndex == pressedCol
                drawKeyBackground(canvas, rect, key, isPressedKey)
                when (key) {
                    is FlickKey -> drawFlickKey(canvas, rect, key, isPressedKey)
                    is FunctionKey -> drawFunctionKey(canvas, rect, key, isPressedKey)
                    is SpacerKey -> Unit
                }
            }
        }
        drawBalloonIfNeeded(canvas)
    }

    private fun drawKeyBackground(canvas: Canvas, rect: RectF, key: KeySpec, isPressedKey: Boolean) {
        keyPaint.color = when (key) {
            is FunctionKey -> when (key.visualStyle) {
                KeyVisualStyle.NORMAL ->
                    if (isPressedKey) KeyboardColors.keyPressed else KeyboardColors.key

                KeyVisualStyle.FUNCTION ->
                    if (isPressedKey) {
                        KeyboardColors.functionKeyPressed
                    } else {
                        KeyboardColors.functionKey
                    }

                KeyVisualStyle.ACCENT ->
                    if (isPressedKey) KeyboardColors.accentKeyPressed else KeyboardColors.accentKey

                KeyVisualStyle.ACTIVE ->
                    if (isPressedKey) KeyboardColors.activeKeyPressed else KeyboardColors.activeKey

                KeyVisualStyle.LOCKED ->
                    if (isPressedKey) KeyboardColors.lockedKeyPressed else KeyboardColors.lockedKey
            }

            else -> if (isPressedKey) KeyboardColors.keyPressed else KeyboardColors.key
        }
        canvas.drawRoundRect(rect, keyCornerRadius, keyCornerRadius, keyPaint)
    }

    private fun drawFlickKey(canvas: Canvas, rect: RectF, key: FlickKey, isPressedKey: Boolean) {
        val centerX = rect.centerX()
        val centerY = rect.centerY()

        labelPaint.textSize = sp(20f)
        labelPaint.color = KeyboardColors.keyText
        canvas.drawText(key.label, centerX, baselineFor(labelPaint, centerY), labelPaint)

        drawSubLabels(canvas, rect, isPressedKey, key.subLabels)
    }

    private fun drawSubLabels(
        canvas: Canvas,
        rect: RectF,
        isPressedKey: Boolean,
        labels: List<Pair<FlickDirection, String>>,
    ) {
        if (labels.isEmpty()) return
        val hintMode = com.nayuta.ime.NayutaSettings.flickHintMode
        if (hintMode == HINT_HIDDEN) return
        val baseSize = if (hintMode == HINT_SMALL) 9f else 11f
        val activeSize = if (hintMode == HINT_SMALL) 10.5f else 13f

        labels.forEach { (direction, text) ->
            val active = isPressedKey && direction == pressedDirection
            subLabelPaint.textSize = sp(if (active) activeSize else baseSize)
            subLabelPaint.color = if (active) {
                KeyboardColors.keySubTextActive
            } else {
                KeyboardColors.keySubText
            }
            subLabelPaint.typeface = if (active) sansMedium else sans
            val (x, y) = subLabelCenter(rect, direction)
            canvas.drawText(text, x, baselineFor(subLabelPaint, y), subLabelPaint)
        }
    }

    private fun drawFunctionKey(
        canvas: Canvas,
        rect: RectF,
        key: FunctionKey,
        isPressedKey: Boolean,
    ) {
        functionLabelPaint.textSize = sp(13.5f)
        val textColor = when (key.visualStyle) {
            KeyVisualStyle.ACCENT -> KeyboardColors.accentKeyText
            KeyVisualStyle.ACTIVE -> KeyboardColors.activeKeyText
            KeyVisualStyle.LOCKED -> KeyboardColors.lockedKeyText
            KeyVisualStyle.NORMAL, KeyVisualStyle.FUNCTION -> KeyboardColors.keyText
        }
        if (isModeToggleKey(key)) {
            drawModeToggleLabel(
                canvas = canvas,
                rect = rect,
                paint = functionLabelPaint,
                mode = layout.mode,
                defaultColor = textColor,
                minSizePx = dp(7f),
            )
        } else {
            functionLabelPaint.color = textColor
            canvas.drawText(
                key.label,
                rect.centerX(),
                baselineFor(functionLabelPaint, rect.centerY()),
                functionLabelPaint,
            )
        }
        if (key.flickLabels.isNotEmpty()) {
            drawSubLabels(canvas, rect, isPressedKey, key.flickLabels.toList())
        }
    }

    /**
     * 押しているフリックキーの上に、選択中の文字を出す Gboard 風ポップアップ。
     * 影は半透明の角丸を 3 枚重ねて近似している（ハードウェア描画でも ShadowLayer に
     * 頼らず済むようにするため）。
     */
    private fun drawBalloonIfNeeded(canvas: Canvas) {
        val row = layout.rows.getOrNull(pressedRow) ?: return
        val key = row.keys.getOrNull(pressedCol) as? FlickKey ?: return
        val anchor = keyRects.getOrNull(pressedRow)?.getOrNull(pressedCol) ?: return
        val text = key.output(pressedDirection) ?: return

        balloonTextPaint.textSize = sp(21f)
        val horizontalPadding = dp(16f)
        val balloonHeight = dp(44f)
        val width = balloonTextPaint.measureText(text) + horizontalPadding * 2
        val maxLeft = (this.width - width - dp(4f)).coerceAtLeast(dp(4f))
        val left = (anchor.centerX() - width / 2).coerceIn(dp(4f), maxLeft)
        // 最上段のキーでは上に出すと画面外になるので、キーの上端付近に重ねる。
        val top = (anchor.top - balloonHeight - dp(8f)).coerceAtLeast(dp(2f))
        val bubble = RectF(left, top, left + width, top + balloonHeight)
        val radius = dp(13f)

        // 影（3 層の半透明角丸）
        for (layer in 3 downTo 1) {
            val grow = dp(1.2f) * layer
            shadowPaint.color = KeyboardColors.balloonShadow
            canvas.drawRoundRect(
                bubble.left - grow,
                bubble.top - grow + dp(1.5f),
                bubble.right + grow,
                bubble.bottom + grow + dp(1.5f),
                radius + grow,
                radius + grow,
                shadowPaint,
            )
        }

        keyPaint.color = KeyboardColors.balloonBackground
        canvas.drawRoundRect(bubble, radius, radius, keyPaint)

        outlinePaint.color = KeyboardColors.balloonOutline
        outlinePaint.strokeWidth = dp(0.7f)
        canvas.drawRoundRect(bubble, radius, radius, outlinePaint)

        balloonTextPaint.color = KeyboardColors.balloonText
        canvas.drawText(
            text,
            bubble.centerX(),
            baselineFor(balloonTextPaint, bubble.centerY()),
            balloonTextPaint,
        )
    }

    private fun subLabelCenter(rect: RectF, direction: FlickDirection): Pair<Float, Float> = when (direction) {
        FlickDirection.UP -> rect.centerX() to rect.top + dp(10f)
        FlickDirection.DOWN -> rect.centerX() to rect.bottom - dp(10f)
        FlickDirection.LEFT -> rect.left + dp(13f) to rect.centerY()
        FlickDirection.RIGHT -> rect.right - dp(13f) to rect.centerY()
        FlickDirection.CENTER -> rect.centerX() to rect.centerY()
    }

    // ------------------------------------------------------------------
    // タッチ入力
    // ------------------------------------------------------------------

    override fun onTouchEvent(event: MotionEvent): Boolean {
        // QWERTY / 記号はマルチタッチ・スライド修正・長押しポップアップを持つ
        // 専用エンジンへ委譲する（12 キーのフリック処理とは別物）。
        if (layout.inputBehavior == InputBehavior.QWERTY) {
            return handleQwertyTouchEvent(event)
        }
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val hit = hitTest(event.x, event.y) ?: return false
                downTime = event.eventTime
                // 削除キーは長押しで連続削除
                val pressedKey = layout.rows.getOrNull(hit.first)?.keys?.getOrNull(hit.second)
                if (pressedKey is FunctionKey && pressedKey.action == KeyAction.DELETE) {
                    repeatStarted = false
                    repeatHandler.postDelayed(repeatDelete, LONG_PRESS_MS)
                }
                pressedRow = hit.first
                pressedCol = hit.second
                pressedDirection = FlickDirection.CENTER
                downX = event.x
                downY = event.y
                activePointerId = event.getPointerId(0)
                isPressed = true
                haptic(HapticFeedbackConstants.VIRTUAL_KEY)
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                if (pressedRow < 0) return false
                val index = event.findPointerIndex(activePointerId)
                if (index < 0) return false
                val pressedKey = layout.rows.getOrNull(pressedRow)?.keys?.getOrNull(pressedCol)
                // フリック出力・フリック動作を持たないキー（数字キー・通常の機能キー等）では
                // 指が少し動いてもフリック判定に吸われないよう常に CENTER を維持する（#17）
                if (!hasFlick(pressedKey)) return true
                val direction = directionFor(
                    event.getX(index) - downX,
                    event.getY(index) - downY,
                )
                if (direction != pressedDirection) {
                    pressedDirection = direction
                    haptic(HapticFeedbackConstants.KEYBOARD_TAP)
                    invalidate()
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                if (pressedRow < 0) return false
                val rowIndex = pressedRow
                val columnIndex = pressedCol
                val direction = pressedDirection
                // 長押し扱いにするのは「指が動いていない（CENTER）とき」だけ。
                // ゆっくりフリックした場合に方向が捨てられて中央の文字が出るのを防ぐ。
                val longPress = event.eventTime - downTime > LONG_PRESS_MS &&
                    direction == FlickDirection.CENTER
                repeatHandler.removeCallbacks(repeatDelete)
                val repeated = repeatStarted
                repeatStarted = false
                clearPressed()
                if (repeated) {
                    return true
                }
                if (longPress) {
                    emitLongPress(rowIndex, columnIndex)
                } else {
                    emit(rowIndex, columnIndex, direction)
                }
                performClick()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                repeatHandler.removeCallbacks(repeatDelete)
                repeatStarted = false
                clearPressed()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    /**
     * QWERTY / 記号のタッチ処理。
     *
     * `ACTION_MOVE` はアクティブなポインタが `index == 0` にいるとは限らないため、
     * すべてのポインタについて [QwertyTouchEngine.onMove] を呼ぶ（エンジン側が
     * 担当ポインタ以外を無視する）。
     */
    private fun handleQwertyTouchEvent(event: MotionEvent): Boolean {
        if (keyRects.isEmpty()) rebuildRects(width, height)
        val engine = qwertyTouchEngine
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val index = event.actionIndex
                return engine.onDown(
                    pointerId = event.getPointerId(index),
                    x = event.getX(index),
                    y = event.getY(index),
                    eventTimeMs = event.eventTime,
                    layout = layout,
                    keyRects = keyRects,
                )
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                val index = event.actionIndex
                return engine.onPointerDown(
                    pointerId = event.getPointerId(index),
                    x = event.getX(index),
                    y = event.getY(index),
                    eventTimeMs = event.eventTime,
                    layout = layout,
                    keyRects = keyRects,
                )
            }

            MotionEvent.ACTION_MOVE -> {
                var handled = false
                for (i in 0 until event.pointerCount) {
                    val moved = engine.onMove(
                        pointerId = event.getPointerId(i),
                        x = event.getX(i),
                        y = event.getY(i),
                        eventTimeMs = event.eventTime,
                        layout = layout,
                        keyRects = keyRects,
                    )
                    if (moved) handled = true
                }
                return handled
            }

            MotionEvent.ACTION_POINTER_UP -> {
                val index = event.actionIndex
                return engine.onPointerUp(
                    pointerId = event.getPointerId(index),
                    x = event.getX(index),
                    y = event.getY(index),
                    eventTimeMs = event.eventTime,
                    layout = layout,
                    keyRects = keyRects,
                )
            }

            MotionEvent.ACTION_UP -> {
                val index = event.actionIndex
                val handled = engine.onUp(
                    pointerId = event.getPointerId(index),
                    x = event.getX(index),
                    y = event.getY(index),
                    eventTimeMs = event.eventTime,
                    layout = layout,
                    keyRects = keyRects,
                )
                performClick()
                return handled
            }

            MotionEvent.ACTION_CANCEL -> {
                engine.onCancel()
                return true
            }
        }
        return true
    }

    private fun clearPressed() {
        if (pressedRow < 0 && pressedCol < 0) return
        pressedRow = -1
        pressedCol = -1
        pressedDirection = FlickDirection.CENTER
        activePointerId = MotionEvent.INVALID_POINTER_ID
        isPressed = false
        invalidate()
    }

    /** 指の移動量からフリック方向を決める。閾値未満はタップ扱い。 */
    private fun directionFor(dx: Float, dy: Float): FlickDirection =
        flickDirectionFor(dx, dy, flickThresholdPx)

    /** フリック方向ごとの出力または動作を 1 つでも持つキーか（#17）。 */
    private fun hasFlick(key: KeySpec?): Boolean = when (key) {
        is FlickKey -> key.subLabels.isNotEmpty()
        is FunctionKey -> key.flickActions.isNotEmpty()
        is SpacerKey, null -> false
    }

    private fun hitTest(x: Float, y: Float): Pair<Int, Int>? {
        // キー間の隙間も押せるように、矩形を少し広げて判定する（タップの取りこぼし防止）。
        val slop = dp(3f)
        keyRects.forEachIndexed { rowIndex, rects ->
            rects.forEachIndexed { columnIndex, rect ->
                if (x >= rect.left - slop && x <= rect.right + slop &&
                    y >= rect.top - slop && y <= rect.bottom + slop
                ) {
                    // スペーサーは押せない
                    val key = layout.rows.getOrNull(rowIndex)?.keys?.getOrNull(columnIndex)
                    if (key is SpacerKey) return null
                    return rowIndex to columnIndex
                }
            }
        }
        return null
    }

    /** 長押し時の動作。未定義なら通常の入力をそのまま行う。 */
    private fun emitLongPress(rowIndex: Int, columnIndex: Int) {
        val key = layout.rows.getOrNull(rowIndex)?.keys?.getOrNull(columnIndex)
        val action = (key as? FunctionKey)?.longPressAction
        if (action != null) {
            dispatch(action)
        } else {
            emit(rowIndex, columnIndex, FlickDirection.CENTER)
        }
    }

    private fun dispatch(action: KeyAction) {
        when (action) {
            KeyAction.DELETE -> listener?.onDelete()
            KeyAction.CONVERT -> listener?.onConvert()
            KeyAction.SPACE -> listener?.onSpace()
            KeyAction.MODE_TOGGLE -> listener?.onModeToggle()
            KeyAction.CURSOR_LEFT -> listener?.onCursorMove(FlickDirection.LEFT)
            KeyAction.CURSOR_RIGHT -> listener?.onCursorMove(FlickDirection.RIGHT)
            KeyAction.CURSOR_UP -> listener?.onCursorMove(FlickDirection.UP)
            KeyAction.CURSOR_DOWN -> listener?.onCursorMove(FlickDirection.DOWN)
            KeyAction.ENTER -> listener?.onEnter()
            KeyAction.TRANSFORM -> listener?.onTransformPrevious()
            KeyAction.SMALL -> listener?.onSmallPrevious()
            KeyAction.DAKUTEN -> listener?.onDakutenPrevious()
            KeyAction.HANDAKUTEN -> listener?.onHandakutenPrevious()
            KeyAction.NUMBER_TOGGLE -> listener?.onNumberToggle()
            KeyAction.KANA_TOGGLE -> listener?.onKanaToggle()
            KeyAction.SHIFT -> listener?.onShift()
            KeyAction.SYMBOL_TOGGLE -> listener?.onSymbolToggle()
            KeyAction.ALPHABET_TOGGLE -> listener?.onAlphabetToggle()
            KeyAction.CAPS_LOCK -> listener?.onCapsLock()
            KeyAction.SYMBOL_PAGE_2_TOGGLE -> listener?.onSymbolPage2Toggle()
            // 英字 QWERTY ⇄ 12 キーの切替は設定（`alphabet_layout`）で行うため、
            // キーイベントからは何もしない。
            KeyAction.ALPHABET_LAYOUT_TOGGLE -> Unit
        }
    }

    private fun emit(rowIndex: Int, columnIndex: Int, direction: FlickDirection) {
        val key = layout.rows.getOrNull(rowIndex)?.keys?.getOrNull(columnIndex) ?: return
        // ダブルタップで別動作になるキー（小゛ → 半濁点、、。 → 。など）
        val hasDoubleTap = (key is FunctionKey && key.doubleTapAction != null) ||
            (key is FlickKey && key.doubleTapText != null)
        if (hasDoubleTap && direction == FlickDirection.CENTER) {
            val now = SystemClock.uptimeMillis()
            val isDouble = rowIndex == lastTapRow &&
                columnIndex == lastTapCol &&
                now - lastTapTime <= DOUBLE_TAP_MS
            lastTapRow = rowIndex
            lastTapCol = columnIndex
            lastTapTime = if (isDouble) 0L else now
            if (isDouble) {
                when (key) {
                    is FunctionKey -> dispatch(key.doubleTapAction!!)
                    is FlickKey -> key.doubleTapText?.let {
                        listener?.onDoubleTapText(key.center, it)
                    }
                    else -> Unit
                }
                return
            }
        }
        when (key) {
            is FlickKey -> key.output(direction)?.let { listener?.onText(it) }
            is FunctionKey -> dispatch(
                if (direction == FlickDirection.CENTER) {
                    key.action
                } else {
                    key.flickActions[direction] ?: key.action
                },
            )
            is SpacerKey -> Unit
        }
    }

    // ------------------------------------------------------------------
    // 寸法・単位変換
    // ------------------------------------------------------------------

    /** キーの角丸。Material 3 の medium shape（12dp）に近い値。 */
    private val keyCornerRadius: Float get() = dp(10f)

    /** ダーク/ライト切替の再適用（ラベルの色は描画時に参照しているので背景だけでよい）。 */
    fun applyTheme() {
        setBackgroundColor(KeyboardColors.keyboardBackground)
        invalidate()
    }

    /** 設定で振動がオフなら何もしない。 */
    private fun haptic(constant: Int) {
        if (com.nayuta.ime.NayutaSettings.vibrate) {
            performHapticFeedback(constant)
        }
    }

    override fun onDetachedFromWindow() {
        // 連続削除が残らないようにする
        repeatHandler.removeCallbacks(repeatDelete)
        repeatStarted = false
        // View が外れたら Shift ダブルタップの履歴も捨てる
        qwertyTouchEngine.reset(clearDoubleTap = true)
        super.onDetachedFromWindow()
    }

    private companion object {
        /** 長押しとみなす時間。 */
        const val LONG_PRESS_MS = 400L

        /** ダブルタップとみなす間隔。 */
        const val DOUBLE_TAP_MS = 300L

        /** 長押しで連続削除するときの間隔。 */
        const val REPEAT_INTERVAL_MS = 60L

        /** フリックヒントの設定値。 */
        const val HINT_SMALL = 1
        const val HINT_HIDDEN = 2
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        resources.displayMetrics,
    )

    private fun sp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_SP,
        value,
        resources.displayMetrics,
    )

    /** テキストの縦中心を centerY に合わせるためのベースライン。 */
    private fun baselineFor(paint: Paint, centerY: Float): Float =
        centerY - (paint.ascent() + paint.descent()) / 2f
}
