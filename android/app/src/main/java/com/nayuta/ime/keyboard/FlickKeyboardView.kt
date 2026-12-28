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
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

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
 *   移動量が大きい軸で決める（8 方向ではなく 4 方向）。軸が拮抗する斜めは
 *   タップ扱いにする（[flickDirectionFor]）
 * - 方向が決まる前の移動はスライド修正として働き、離した位置のキーで確定する
 * - 閾値の [FLICK_COMMIT_RATIO] 倍まで動いたら方向を固定し、離す直前に指が
 *   流れても狙った方向の文字を残す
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

        /** Backspace 左スワイプによる単語削除（かな入力中は未確定の一括破棄）。 */
        fun onDeleteWord() {}

        /** 文節変換中に 1 つ前の候補へ戻る（「変換」キーの上フリック）。既定は何もしない。 */
        fun onPreviousCandidate() {}

        /** 長押しポップアップで選ばれた文字列の入力。既定では [onText] にフォールバック。 */
        fun onPopupText(text: String) {
            onText(text)
        }

        /**
         * タッチ境界・フリック閾値際の曖昧な入力（代替候補付き）。
         * 既定では [onText] にフォールバックする（代替候補を使わないリスナー向け）。
         */
        fun onTextAmbiguous(primary: String, alts: List<SoftKeyAlt>) {
            onText(primary)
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

    /**
     * 1 行あたりの高さ（dp）の一時上書き（フローティングリサイズ用）。
     *
     * `null` のときは通常どおり設定値（`NayutaSettings.rowUnitDp`）を使う。
     */
    var rowUnitDpOverride: Float? = null
        set(value) {
            if (field == value) return
            field = value
            requestLayout()
            invalidate()
        }

    /** QWERTY の副作用（入力・振動・再描画・遅延処理）を View 側へ戻すための境界。 */
    private val qwertyTouchHost = object : QwertyTouchHost {
        override fun onEmitText(text: String) {
            listener?.onText(text)
        }

        override fun onEmitTextAmbiguous(primary: String, alts: List<SoftKeyAlt>) {
            listener?.onTextAmbiguous(primary, alts)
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
    private val iconStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val iconPath = android.graphics.Path()

    /** 入力方式ごとの寸法トークン（かな・数字テンキーは [InputBehavior.FLICK]）。 */
    private val metrics: KeyboardMetrics
        get() = KeyboardMetrics.forBehavior(layout.inputBehavior)

    // ---- 押下状態 ----
    private var pressedRow = -1
    private var pressedCol = -1
    private var pressedDirection = FlickDirection.CENTER

    /** フリック方向が確定したか（確定後は離すまで方向もキーも変えない）。 */
    private var flickLocked = false
    private var downX = 0f
    private var downY = 0f
    private var activePointerId = MotionEvent.INVALID_POINTER_ID

    /** 直近のリリース座標と押下開始点からの移動量（境界際の代替候補の計算用）。 */
    private var lastUpX = 0f
    private var lastUpY = 0f
    private var lastDx = 0f
    private var lastDy = 0f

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

    /** `⌫` の左スワイプを実行済みか（UP で通常の削除を重ねないため）。 */
    private var deleteSwiped = false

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

    /**
     * キー配列を差し替える。
     *
     * @param keepPress 押下中・ジェスチャー中の状態を残すか。ラベル（`変換 / 空白`、
     *   `確定` など）だけが変わってキーの形が同じ組み直しでは `true` を渡す。
     *   ロールオーバー入力の途中で配列が組み直されても、2 本目の指の入力が消えない。
     */
    fun setLayout(layout: KeyboardLayout, keepPress: Boolean = false) {
        this.layout = layout
        if (!keepPress) clearPressed()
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

    private fun desiredHeight(): Float = KeyboardLayoutCalculator.desiredHeightPx(
        rowUnitDp = rowUnitDpOverride ?: com.nayuta.ime.NayutaSettings.rowUnitDp,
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

    /**
     * キー面。立体エッジと配色は QWERTY と共通の [KeySurfaceRenderer] に任せる
     * （モードを切り替えてもキーの材質が変わらないようにする）。
     */
    private fun drawKeyBackground(canvas: Canvas, rect: RectF, key: KeySpec, isPressedKey: Boolean) {
        KeySurfaceRenderer.drawKeySurface(
            canvas = canvas,
            rect = rect,
            key = key,
            pressed = isPressedKey,
            radius = keyCornerRadius,
            metrics = metrics,
            fillPaint = keyPaint,
            edgePaint = shadowPaint,
            density = resources.displayMetrics.density,
        )
    }

    private fun drawFlickKey(canvas: Canvas, rect: RectF, key: FlickKey, isPressedKey: Boolean) {
        labelPaint.textSize = sp(metrics.letterLabelSp)
        labelPaint.color = KeyboardColors.keyText
        KeySurfaceRenderer.drawFittedText(
            canvas = canvas,
            text = key.label,
            rect = rect,
            paint = labelPaint,
            centerY = rect.centerY(),
            minSizePx = dp(11f),
        )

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

    /**
     * 機能キーのラベル。
     *
     * 1 文字のアイコン（`⌫` `✓` `◀` `▶` `⇧`）は英字面と同じ大きさ（[KeyboardMetrics.iconLabelSp]）、
     * 2 文字以上のラベル（`変換` `空白` `確定` `検索`）はキー幅に収まるよう自動縮小する。
     * 改行の `↵` は端末フォントに頼らずベクターで描く。
     */
    private fun drawFunctionKey(
        canvas: Canvas,
        rect: RectF,
        key: FunctionKey,
        isPressedKey: Boolean,
    ) {
        val textColor = KeySurfaceRenderer.textColorOf(key)
        when {
            key.action == KeyAction.ENTER && key.label == "↵" -> {
                KeySurfaceRenderer.drawReturnIcon(
                    canvas = canvas,
                    rect = rect,
                    color = textColor,
                    strokePaint = iconStrokePaint,
                    path = iconPath,
                    density = resources.displayMetrics.density,
                )
            }

            isModeToggleKey(key) -> {
                functionLabelPaint.textSize = sp(metrics.functionLabelSp)
                drawModeToggleLabel(
                    canvas = canvas,
                    rect = rect,
                    paint = functionLabelPaint,
                    mode = layout.mode,
                    defaultColor = textColor,
                    minSizePx = dp(7f),
                )
            }

            else -> {
                functionLabelPaint.color = textColor
                functionLabelPaint.textSize = sp(
                    if (key.label.length == 1) metrics.iconLabelSp else metrics.functionLabelSp,
                )
                KeySurfaceRenderer.drawFittedText(
                    canvas = canvas,
                    text = key.label,
                    rect = rect,
                    paint = functionLabelPaint,
                    centerY = rect.centerY(),
                    minSizePx = dp(7f),
                )
            }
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
        val width = balloonTextPaint.measureText(text) + horizontalPadding * 2
        // 上部バー（候補バー）が出ているときは、その帯へはみ出して指に隠れない位置へ出す。
        val bubble = KeySurfaceRenderer.computeBalloonRect(
            anchor = anchor,
            widthPx = width,
            viewWidthPx = this.width.toFloat(),
            topOverflowAllowancePx = topOverflowAllowancePx,
            density = resources.displayMetrics.density,
        )
        val radius = KeySurfaceRenderer.balloonRadius(resources.displayMetrics.density)

        KeySurfaceRenderer.drawShadow(
            canvas = canvas,
            rect = bubble,
            radius = radius,
            paint = shadowPaint,
            density = resources.displayMetrics.density,
        )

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
                val index = event.actionIndex
                return startPress(
                    pointerId = event.getPointerId(index),
                    x = event.getX(index),
                    y = event.getY(index),
                    eventTime = event.eventTime,
                )
            }

            // ロールオーバー: 1 本目が離れる前に 2 本目が着地したら、1 本目を今の方向で
            // 確定してから 2 本目の押下を始める（両手交互フリック・高速連打の入力抜け対策）。
            MotionEvent.ACTION_POINTER_DOWN -> {
                if (isPressed) commitPress(event.eventTime)
                val index = event.actionIndex
                return startPress(
                    pointerId = event.getPointerId(index),
                    x = event.getX(index),
                    y = event.getY(index),
                    eventTime = event.eventTime,
                )
            }

            MotionEvent.ACTION_MOVE -> return handleFlickMove(event)

            MotionEvent.ACTION_POINTER_UP -> {
                val index = event.actionIndex
                if (event.getPointerId(index) != activePointerId) return true
                rememberRelease(event.getX(index), event.getY(index))
                commitPress(event.eventTime)
                return true
            }

            MotionEvent.ACTION_UP -> {
                if (!isPressed) return false
                val index = event.actionIndex
                rememberRelease(event.getX(index), event.getY(index))
                commitPress(event.eventTime)
                performClick()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                cancelPress()
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    /**
     * 押下開始。ヒットしたキーが無ければ false。
     *
     * 指の本数は 1 本目でも 2 本目以降でも同じ扱いにする（[activePointerId] だけを見る）。
     */
    private fun startPress(pointerId: Int, x: Float, y: Float, eventTime: Long): Boolean {
        val hit = hitTest(x, y)
        if (hit == null) {
            cancelPress()
            return false
        }
        repeatHandler.removeCallbacks(repeatDelete)
        repeatStarted = false
        deleteSwiped = false
        val pressedKey = layout.rows.getOrNull(hit.first)?.keys?.getOrNull(hit.second)
        // 削除キーは長押しで連続削除
        if (pressedKey is FunctionKey && pressedKey.action == KeyAction.DELETE) {
            repeatHandler.postDelayed(repeatDelete, LONG_PRESS_MS)
        }
        pressedRow = hit.first
        pressedCol = hit.second
        pressedDirection = FlickDirection.CENTER
        flickLocked = false
        downX = x
        downY = y
        lastUpX = x
        lastUpY = y
        lastDx = 0f
        lastDy = 0f
        downTime = eventTime
        activePointerId = pointerId
        isPressed = true
        haptic(HapticFeedbackConstants.VIRTUAL_KEY)
        invalidate()
        return true
    }

    /**
     * 押下中のキーを確定して入力する。
     *
     * 長押し扱いにするのは「指が動いていない（CENTER）とき」だけ。ゆっくりフリックした
     * 場合に方向が捨てられて中央の文字が出るのを防ぐ。連続削除・スワイプ削除として
     * 処理済みの押下では、UP で余計な入力を出さない。
     */
    private fun commitPress(eventTime: Long) {
        if (!isPressed) return
        val rowIndex = pressedRow
        val columnIndex = pressedCol
        val direction = pressedDirection
        // clearPressed がリセットする前に控える（代替候補を作るかの判定に使う）
        val lockedAtCommit = flickLocked
        val longPress = eventTime - downTime > LONG_PRESS_MS && direction == FlickDirection.CENTER
        repeatHandler.removeCallbacks(repeatDelete)
        val consumed = repeatStarted || deleteSwiped
        repeatStarted = false
        deleteSwiped = false
        clearPressed()
        if (consumed) return
        if (longPress) {
            emitLongPress(rowIndex, columnIndex)
        } else {
            emit(rowIndex, columnIndex, direction, lockedAtCommit)
        }
    }

    /** 押下・ジェスチャーの状態を捨てる（入力はしない）。 */
    private fun cancelPress() {
        repeatHandler.removeCallbacks(repeatDelete)
        repeatStarted = false
        deleteSwiped = false
        clearPressed()
    }

    /**
     * 指の移動。フリック方向の更新と、`⌫` の左スワイプ（未確定の一括破棄）を扱う。
     */
    private fun handleFlickMove(event: MotionEvent): Boolean {
        if (!isPressed) return false
        val index = event.findPointerIndex(activePointerId)
        if (index < 0) return false
        val key = layout.rows.getOrNull(pressedRow)?.keys?.getOrNull(pressedCol)
        val dx = event.getX(index) - downX
        val dy = event.getY(index) - downY
        rememberRelease(event.getX(index), event.getY(index))

        // ⌫ の左スワイプ: 未確定をまとめて捨てる（英字ページの単語削除と同じ操作）。
        if (!deleteSwiped && key is FunctionKey && key.supportsSwipeDelete &&
            com.nayuta.ime.NayutaSettings.deleteSwipeWordEnabled &&
            !repeatStarted && abs(dx) > abs(dy) && -dx >= dp(DELETE_SWIPE_START_DP)
        ) {
            deleteSwiped = true
            repeatHandler.removeCallbacks(repeatDelete)
            listener?.onDeleteWord()
            haptic(HapticFeedbackConstants.KEYBOARD_TAP)
            invalidate()
            return true
        }
        if (deleteSwiped) return true

        // フリック出力・フリック動作を持たないキー（数字キー・通常の機能キー等）では
        // 指が少し動いてもフリック判定に吸われないよう常に CENTER を維持する（#17）
        if (!hasFlick(key)) return true

        // 方向が確定した後は、離すまで方向もキーも動かさない。
        if (flickLocked) return true

        val direction = directionFor(dx, dy)
        if (direction == FlickDirection.CENTER) {
            // まだ方向が決まっていない＝タップのつもり。離す位置のキーへ寄せる。
            slideToTouchedKey(event.getX(index), event.getY(index))
            return true
        }
        if (direction != pressedDirection) {
            pressedDirection = direction
            haptic(HapticFeedbackConstants.KEYBOARD_TAP)
            invalidate()
        }
        // 大きく動いたら方向を確定する。片手の親指は弧を描くので、離す直前の 1
        // サンプルが別方向・斜めに落ちても、狙って出した方向の文字を残す。
        // 浅い移動はタップのつもりの揺れかもしれないので、確定させずに引き直す。
        if (hypot(dx, dy) >= flickThresholdPx * FLICK_COMMIT_RATIO) flickLocked = true
        return true
    }

    /**
     * 押下中に指が別のキーへ移っていたら、押下対象をそのキーへ移す（スライド修正）。
     *
     * 方向が確定していないとき（＝タップのつもりの移動）だけ働く。かな 12 キーは
     * 1 キーが約 76dp と広く、フリック閾値（既定 18dp）を超える移動はまず起きない
     * ため、効くのは「着地が少しずれたあと親指が転がった」場合に限られる。
     *
     * 機能キー（`⌫` など）へは移らない。押下キーに紐づく長押し・スワイプを
     * 巻き込むと、隣をなでただけで削除が走るため。
     */
    private fun slideToTouchedKey(x: Float, y: Float) {
        val hit = hitTest(x, y) ?: return
        if (hit.first == pressedRow && hit.second == pressedCol) return
        if (layout.rows.getOrNull(hit.first)?.keys?.getOrNull(hit.second) !is FlickKey) return
        pressedRow = hit.first
        pressedCol = hit.second
        haptic(HapticFeedbackConstants.KEYBOARD_TAP)
        invalidate()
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

    /** リリース座標と押下開始点からの移動量を控える（境界際の代替候補の計算用）。 */
    private fun rememberRelease(x: Float, y: Float) {
        lastUpX = x
        lastUpY = y
        lastDx = x - downX
        lastDy = y - downY
    }

    private fun clearPressed() {
        if (pressedRow < 0 && pressedCol < 0) return
        pressedRow = -1
        pressedCol = -1
        pressedDirection = FlickDirection.CENTER
        flickLocked = false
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

    /**
     * キー間の隙間・外周のタップも、矩形境界までの距離が最短のキーへ吸収する。
     *
     * 走査順で先に当たったキーを採用する従来方式だと、4dp の隙間へ落ちたタップが
     * 左上寄りのキーに偏っていた（QWERTY と同じ最近傍スナップに揃える）。
     */
    private fun hitTest(x: Float, y: Float): Pair<Int, Int>? {
        if (keyRects.isEmpty()) rebuildRects(width, height)
        return KeyHitTester.hitTestQwerty(
            x = x,
            y = y,
            layout = layout,
            keyRects = keyRects,
            maxSnapDistancePx = dp(HIT_SNAP_MAX_DP),
        )
    }

    /** 長押し時の動作。未定義なら通常の入力をそのまま行う。 */
    private fun emitLongPress(rowIndex: Int, columnIndex: Int) {
        val key = layout.rows.getOrNull(rowIndex)?.keys?.getOrNull(columnIndex)
        val action = (key as? FunctionKey)?.longPressAction
        if (action != null) {
            dispatch(action)
        } else {
            // 長押しは意図が明確なので代替候補は付けない
            emit(rowIndex, columnIndex, FlickDirection.CENTER, allowAmbiguity = false)
        }
    }

    private fun dispatch(action: KeyAction) {
        when (action) {
            KeyAction.DELETE -> listener?.onDelete()
            KeyAction.CONVERT -> listener?.onConvert()
            KeyAction.PREVIOUS_CANDIDATE -> listener?.onPreviousCandidate()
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

    private fun emit(
        rowIndex: Int,
        columnIndex: Int,
        direction: FlickDirection,
        flickLockedAtCommit: Boolean = false,
        allowAmbiguity: Boolean = true,
    ) {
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
            is FlickKey -> {
                val text = key.output(direction) ?: return
                val alts = if (allowAmbiguity && !isClearStraightFlick(flickLockedAtCommit)) {
                    ambiguityAlts(key, rowIndex, columnIndex, direction, text)
                } else {
                    emptyList()
                }
                if (alts.isEmpty()) {
                    listener?.onText(text)
                } else {
                    listener?.onTextAmbiguous(text, alts)
                }
            }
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

    /**
     * 方向が確定済みで、大きく真っ直ぐフリックしたか。
     *
     * このときは意図が明確なので代替候補を作らない（誤った方向へ倒すより
     * 狙った方向の文字をそのまま残す）。「真っ直ぐ」は大きい軸が小さい軸の
     * [STRAIGHT_FLICK_AXIS_RATIO] 倍以上と定義する。
     */
    private fun isClearStraightFlick(flickLockedAtCommit: Boolean): Boolean {
        if (!flickLockedAtCommit) return false
        val dist = hypot(lastDx, lastDy)
        if (dist < flickThresholdPx * FLICK_COMMIT_RATIO) return false
        val ax = abs(lastDx)
        val ay = abs(lastDy)
        return max(ax, ay) >= min(ax, ay) * STRAIGHT_FLICK_AXIS_RATIO
    }

    /**
     * タッチ境界・フリック閾値際の代替文字候補を組み立てる。
     *
     * - フリック方向の曖昧さ（[flickDirectionAmbiguity]）: 閾値際・斜め際の副方向の文字
     * - キー境界の曖昧さ（[KeyHitTester.boundaryAlternatives]）: 中央タップのときだけ、
     *   離した位置の近くにある隣接キーの center 文字
     *
     * primary と同じ文字・空文字は除き、文字ごとの最小ペナルティで重複を畳み、
     * ペナルティ昇順で最大 [MAX_AMBIGUITY_ALTS] 件に絞る。
     */
    private fun ambiguityAlts(
        key: FlickKey,
        rowIndex: Int,
        columnIndex: Int,
        direction: FlickDirection,
        primary: String,
    ): List<SoftKeyAlt> {
        val byText = LinkedHashMap<String, Int>()

        fun add(text: String?, penalty: Int) {
            if (text.isNullOrEmpty() || text == primary) return
            val prev = byText[text]
            if (prev == null || penalty < prev) byText[text] = penalty
        }

        // フリック方向の曖昧さ（閾値際・斜め角度際の副方向）
        val ambiguity = flickDirectionAmbiguity(lastDx, lastDy, flickThresholdPx)
        for ((altDirection, penalty) in ambiguity.alts) {
            add(key.output(altDirection), penalty)
        }

        // キー境界の曖昧さ（中央タップのときだけ隣接キーの center を候補にする）
        if (direction == FlickDirection.CENTER) {
            val rect = keyRects.getOrNull(rowIndex)?.getOrNull(columnIndex)
            if (rect != null) {
                val marginPx = min(rect.width(), rect.height()) * BOUNDARY_MARGIN_RATIO
                val nearby = KeyHitTester.boundaryAlternatives(
                    x = lastUpX,
                    y = lastUpY,
                    primaryRow = rowIndex,
                    primaryCol = columnIndex,
                    layout = layout,
                    keyRects = keyRects,
                    marginPx = marginPx,
                )
                for ((pos, penalty) in nearby) {
                    val altKey = layout.rows.getOrNull(pos.first)?.keys?.getOrNull(pos.second)
                        as? FlickKey
                    add(altKey?.center, penalty)
                }
            }
        }

        return byText.entries
            .sortedBy { it.value }
            .take(MAX_AMBIGUITY_ALTS)
            .map { SoftKeyAlt(it.key, it.value) }
    }

    // ------------------------------------------------------------------
    // 寸法・単位変換
    // ------------------------------------------------------------------

    /** キーの角丸。Material 3 の medium shape（12dp）に近い値。 */
    private val keyCornerRadius: Float get() = dp(10f)

    /** フローティングカード内など、親の背景をそのまま使うときは true。 */
    var useTransparentBackground: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            setBackgroundColor(if (value) Color.TRANSPARENT else KeyboardColors.keyboardBackground)
        }

    /** ダーク/ライト切替の再適用（ラベルの色は描画時に参照しているので背景だけでよい）。 */
    fun applyTheme() {
        setBackgroundColor(if (useTransparentBackground) Color.TRANSPARENT else KeyboardColors.keyboardBackground)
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

        /** キー間の隙間・外周でスナップを許す最大距離（dp）。 */
        const val HIT_SNAP_MAX_DP = 24f

        /**
         * フリック方向を確定させる距離（フリック閾値の何倍か）。
         *
         * 閾値ちょうどではタップのつもりの揺れと区別できないので、1.5 倍まで
         * 動いたら「狙ったフリック」とみなして以後の移動で方向を変えない。
         */
        const val FLICK_COMMIT_RATIO = 1.5f

        /** `⌫` 左スワイプで一括削除を開始する距離（dp）。 */
        const val DELETE_SWIPE_START_DP = 28f

        /** 境界タップの代替候補を調べる余白（キー矩形の短い辺の何倍か）。 */
        const val BOUNDARY_MARGIN_RATIO = 0.22f

        /** 代替文字候補の最大件数。 */
        const val MAX_AMBIGUITY_ALTS = 2

        /** 「真っ直ぐなフリック」とみなす軸比（大きい軸 / 小さい軸）。 */
        const val STRAIGHT_FLICK_AXIS_RATIO = 2f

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
        KeySurfaceRenderer.centerYFor(paint, centerY)
}
