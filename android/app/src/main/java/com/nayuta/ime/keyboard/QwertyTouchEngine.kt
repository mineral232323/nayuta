package com.nayuta.ime.keyboard

import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.min

/**
 * QWERTY タッチエンジンが View 側に要求する機能。
 *
 * エンジンが `Handler` や `HapticFeedback` に直接依存しないようにするための境界で、
 * すべての副作用（入力・振動・再描画・遅延処理）をここ越しに呼ぶ。
 * これによりエンジン自体を純粋な状態機械として単体テストできる。
 */
interface QwertyTouchHost {

    /** 通常のキー文字入力。 */
    fun onEmitText(text: String)

    /**
     * キー境界際のタップで代替候補があるときの文字入力。
     * 既定は [onEmitText] へフォールバックする（代替候補を使わないホスト向け）。
     */
    fun onEmitTextAmbiguous(primary: String, alts: List<SoftKeyAlt>) {
        onEmitText(primary)
    }

    /** 長押しポップアップから選ばれた文字の入力。 */
    fun onEmitPopupText(text: String)

    /** 機能キーの実行。 */
    fun onEmitAction(action: KeyAction)

    /** スペースバー左右スワイプによるカーソル移動（負=左、正=右）。 */
    fun onSpaceSwipeCursor(steps: Int)

    /** Backspace 左スワイプによる単語削除。 */
    fun onDeleteWord()

    /** 振動フィードバック。`isLight = false` はキー押下、`true` は選択変化などの軽い通知。 */
    fun onHaptic(isLight: Boolean)

    /** 描画の更新要求。 */
    fun onInvalidate()

    /** 遅延コールバックの予約（長押し・連続削除用）。 */
    fun postDelayed(delayMs: Long, action: Runnable)

    /** [postDelayed] で予約したコールバックのキャンセル。 */
    fun removeCallbacks(action: Runnable)

    /** スペースバー左右スワイプによるカーソル移動が有効か（設定値）。 */
    val spaceSwipeCursorEnabled: Boolean

    /** `⌫` 左スワイプによる単語削除が有効か（設定値）。 */
    val deleteSwipeWordEnabled: Boolean

    /**
     * キーボードの幅（px）。長押しポップアップを画面内に収めるために使う。
     * 既定は `Infinity`（= クランプなし）。
     */
    val viewWidthPx: Float
        get() = Float.POSITIVE_INFINITY
}

/**
 * QWERTY 入力のタッチ状態機械。
 *
 * `FlickKeyboardView.onTouchEvent` から `layout.inputBehavior == InputBehavior.QWERTY`
 * のときに委譲される想定で、以下を担当する:
 *
 * - 指ズレ許容（同一キー内の移動では入力を取り消さない）
 * - スライド修正（離す直前に触れているキーで確定する）
 * - マルチタッチ / ロールオーバー（1 本目を離す前に 2 本目が着地しても両方入力する）
 * - 長押しポップアップ（代替文字の横並び選択）
 * - スペースバー左右スワイプ（カーソル移動）と `⌫` 左スワイプ（単語削除）
 * - Shift ダブルタップ（CapsLock）
 *
 * 再描画用の状態は [state] にイミュータブルなスナップショットとして公開する。
 * [QwertyTouchState] / [PopupGeometry] は Wave 0 の共通契約をそのまま使う。
 */
class QwertyTouchEngine(
    private val host: QwertyTouchHost,
    /** dp ↔ px 変換係数（テストでは 1f を渡すと px = dp になる）。 */
    private val density: Float = 1f,
) {

    /** 現在のタッチ状態（描画・テスト参照用）。 */
    var state: QwertyTouchState = QwertyTouchState()
        private set

    /** 現在アクティブなポインタ。未押下なら [INVALID_POINTER_ID]。 */
    private var activePointerId = INVALID_POINTER_ID

    private var downX = 0f
    private var downY = 0f

    /** スワイプ中の基準 x（移動した分だけ進める）。 */
    private var swipeAnchorX = 0f

    /** 長押しポップアップのアンカーキー中心 x（ポップアップ座標計算用）。 */
    private var popupAnchorCenterX = 0f

    /** `⌫` の連続削除が始まっているか（UP 時に DELETE を重複発火しないため）。 */
    private var repeatDeleteStarted = false

    /** Shift ダブルタップ（CapsLock）判定用の前回確定キー。 */
    private var lastTapRow = -1
    private var lastTapCol = -1
    private var lastTapTimeMs = 0L

    /** 直近のキー配列とキー矩形（遅延コールバックからも参照する）。 */
    private var currentLayout: KeyboardLayout? = null
    private var currentRects: List<List<RectF>> = emptyList()

    /** 連続削除の 1 回分。自分自身を再予約して繰り返す。 */
    private val repeatDeleteTick = Runnable { onRepeatDeleteTick() }

    /** 長押しポップアップの展開。 */
    private val expandPopupTick = Runnable { onExpandPopup() }

    // ------------------------------------------------------------------
    // 入力イベント API
    // ------------------------------------------------------------------

    /** 最初の指の着地（`ACTION_DOWN`）。 */
    fun onDown(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean {
        cancelTimers()
        return startPress(pointerId, x, y, eventTimeMs, layout, keyRects)
    }

    /**
     * 2 本目以降の指の着地（`ACTION_POINTER_DOWN`）。
     *
     * 1 本目がキー押下中なら、そのキーを即座に確定してから 2 本目の押下を始める
     * （ロールオーバー入力）。これにより「Shift を押したまま文字を押す」も
     * SHIFT → 文字 の順で正しく発火する。
     */
    fun onPointerDown(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean {
        // ジェスチャー・ポップアップ中の 2 本目は無視して誤爆を防ぐ。
        if (state.isSpaceSwiping || state.isDeleteSwiping || state.isPopupVisible) return true
        val previousPointerId = activePointerId
        if (previousPointerId != INVALID_POINTER_ID && state.isPressed) {
            cancelTimers()
            commitKey(state.pressedRow, state.pressedCol, eventTimeMs, layout)
            resetTransient()
        }
        return startPress(pointerId, x, y, eventTimeMs, layout, keyRects)
    }

    /** 指の移動（`ACTION_MOVE`）。アクティブでないポインタは無視する。 */
    fun onMove(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean {
        if (pointerId != activePointerId) return false
        rememberGeometry(layout, keyRects)

        if (state.isPopupVisible) {
            updatePopupSelection(x)
            return true
        }
        if (state.isSpaceSwiping) {
            handleSpaceSwipe(x)
            return true
        }
        if (state.isDeleteSwiping) {
            handleDeleteSwipe(x)
            return true
        }

        val key = keyAt(layout, state.pressedRow, state.pressedCol)
        val dx = x - downX
        val dy = y - downY
        val horizontal = abs(dx) > abs(dy)

        // スペースバーの左右スワイプ開始（カーソル移動）。
        if (key is FunctionKey && key.supportsHorizontalSwipe && host.spaceSwipeCursorEnabled &&
            abs(dx) >= SPACE_SWIPE_START_DP * density && horizontal
        ) {
            state = state.copy(isSpaceSwiping = true)
            swipeAnchorX = x
            host.onHaptic(true)
            host.onInvalidate()
            return true
        }

        // `⌫` の左スワイプ開始（単語削除）。連続削除が始まる前のみ。
        if (key is FunctionKey && key.supportsSwipeDelete && host.deleteSwipeWordEnabled &&
            !repeatDeleteStarted &&
            (downX - x) >= DELETE_SWIPE_START_DP * density && horizontal
        ) {
            host.removeCallbacks(repeatDeleteTick)
            state = state.copy(isDeleteSwiping = true)
            swipeAnchorX = x
            host.onDeleteWord()
            host.onHaptic(true)
            host.onInvalidate()
            return true
        }

        // スワイプ対象キー（スペース / ⌫）の押下中はスライド修正しない。
        // 端から隣キーへ跨いだ時点で押下キーが変わるとジェスチャーが成立せず、
        // 誤って隣の文字が入力されてしまうため。
        if (key is FunctionKey && isSwipeKey(key)) {
            if (hitTest(x, y, layout, keyRects) == null) {
                // 画面外へ大きく外れたときだけキャンセル扱いにする。
                cancelTimers()
                state = QwertyTouchState()
                host.onInvalidate()
            }
            return true
        }

        // スライド修正: 離した位置のキーで確定できるように押下キーを更新する。
        val hit = hitTest(x, y, layout, keyRects)
        if (hit == null) {
            // 大きく外れたら誤入力を避けてキャンセル扱いにする。
            cancelTimers()
            state = QwertyTouchState()
            host.onInvalidate()
            return true
        }
        if (hit.first != state.pressedRow || hit.second != state.pressedCol) {
            cancelTimers()
            state = QwertyTouchState(pressedRow = hit.first, pressedCol = hit.second)
            // 移動中の長押しはポップアップのみ再予約する（連続削除の暴発を避ける）。
            val moved = keyAt(layout, hit.first, hit.second)
            if (moved is FlickKey && moved.longPressPopup.isNotEmpty()) {
                host.postDelayed(LONG_PRESS_MS, expandPopupTick)
            }
            host.onInvalidate()
        }
        return true
    }

    /** 指の離脱（`ACTION_POINTER_UP`）。確定済みのポインタなら何もしない。 */
    fun onPointerUp(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean {
        if (pointerId != activePointerId) return false
        return onUp(pointerId, x, y, eventTimeMs, layout, keyRects)
    }

    /** 最後の指の離脱（`ACTION_UP`）。ここでキー確定とジェスチャー終了を行う。 */
    fun onUp(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean {
        if (pointerId != activePointerId) return false
        rememberGeometry(layout, keyRects)
        cancelTimers()

        when {
            // ジェスチャー・連続削除として処理済みの押下は追加発火しない。
            state.isSpaceSwiping || state.isDeleteSwiping || repeatDeleteStarted -> Unit

            state.isPopupVisible -> {
                val items = state.popupItems
                val index = state.popupSelectedIndex.coerceIn(0, items.lastIndex)
                lastTapRow = -1
                lastTapCol = -1
                lastTapTimeMs = 0L
                host.onEmitPopupText(items[index])
            }

            state.isPressed -> commitKey(state.pressedRow, state.pressedCol, eventTimeMs, layout, x, y, keyRects)
        }

        resetTransient()
        host.onInvalidate()
        return true
    }

    /** タッチのキャンセル（`ACTION_CANCEL`）。予約中のタイマーもすべて止める。 */
    fun onCancel() {
        cancelTimers()
        resetTransient()
        clearDoubleTapHistory()
        host.onInvalidate()
    }

    /**
     * レイアウト変更時・View デタッチ時の状態リセット。
     *
     * [clearDoubleTap] は Shift ダブルタップの履歴（`lastTapRow` / `lastTapCol` /
     * `lastTapTimeMs`）を消すかどうか。既定の `false` にしているのは、Wave 2 の
     * `FlickKeyboardView.setLayout` が Shift タップのたびにレイアウトを更新して
     * 引数なしの [reset] を呼ぶため。ここで履歴を消すと「Shift 1 回目 → レイアウト
     * 更新 → 2 回目のタップ」で CapsLock が発火できなくなる。
     * 入力欄の切替などで履歴を破棄したい呼び出し側は `true` を渡す。
     */
    fun reset(clearDoubleTap: Boolean = false) {
        cancelTimers()
        resetTransient()
        if (clearDoubleTap) clearDoubleTapHistory()
        host.onInvalidate()
    }

    // ------------------------------------------------------------------
    // 押下の開始・確定
    // ------------------------------------------------------------------

    /** 押下開始。ヒットしたキーが無ければ false。 */
    private fun startPress(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean {
        rememberGeometry(layout, keyRects)
        val hit = hitTest(x, y, layout, keyRects)
        if (hit == null) {
            activePointerId = INVALID_POINTER_ID
            state = QwertyTouchState()
            host.onInvalidate()
            return false
        }
        activePointerId = pointerId
        downX = x
        downY = y
        swipeAnchorX = x
        repeatDeleteStarted = false
        state = QwertyTouchState(pressedRow = hit.first, pressedCol = hit.second)
        host.onHaptic(false)
        scheduleLongPress(layout)
        host.onInvalidate()
        return true
    }

    /** 押下キーに応じた長押しタイマーを予約する。 */
    private fun scheduleLongPress(layout: KeyboardLayout) {
        when (val key = keyAt(layout, state.pressedRow, state.pressedCol)) {
            // `⌫` は長押しで連続削除。
            is FunctionKey -> {
                if (key.action == KeyAction.DELETE) {
                    host.postDelayed(LONG_PRESS_MS, repeatDeleteTick)
                }
            }

            // 代替文字を持つキーは長押しでポップアップを開く。
            is FlickKey -> {
                if (key.longPressPopup.isNotEmpty()) {
                    host.postDelayed(LONG_PRESS_MS, expandPopupTick)
                }
            }

            else -> Unit
        }
    }

    /**
     * 押下キーを確定して入力を発火する。Shift のダブルタップは CapsLock になる。
     *
     * [upX] / [upY] / [keyRects] が渡されたとき（[onUp] からの確定）は、
     * 離した位置がキー境界際なら隣接キーの代替候補も一緒に通知する。
     * 座標のない呼び出し（ロールオーバー確定など）では従来どおり [QwertyTouchHost.onEmitText] だけになる。
     */
    private fun commitKey(
        row: Int,
        col: Int,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        upX: Float? = null,
        upY: Float? = null,
        keyRects: List<List<RectF>>? = null,
    ) {
        when (val key = keyAt(layout, row, col)) {
            is FlickKey -> {
                lastTapRow = -1
                lastTapCol = -1
                lastTapTimeMs = 0L
                val alts = boundaryAltTexts(key, row, col, layout, upX, upY, keyRects)
                if (alts.isEmpty()) {
                    host.onEmitText(key.center)
                } else {
                    host.onEmitTextAmbiguous(key.center, alts)
                }
            }

            is FunctionKey -> {
                val doubleTapAction = key.doubleTapAction
                val isDoubleTap = doubleTapAction != null &&
                    lastTapTimeMs > 0L &&
                    lastTapRow == row &&
                    lastTapCol == col &&
                    eventTimeMs - lastTapTimeMs <= DOUBLE_TAP_MS
                if (isDoubleTap) {
                    lastTapTimeMs = 0L
                    host.onEmitAction(doubleTapAction ?: key.action)
                } else {
                    host.onEmitAction(key.action)
                    lastTapRow = row
                    lastTapCol = col
                    lastTapTimeMs = if (doubleTapAction != null) eventTimeMs else 0L
                }
            }

            is SpacerKey, null -> Unit
        }
    }

    /**
     * 離した位置がキー境界際だったときの隣接 [FlickKey] の代替文字（center・最大 2 件）。
     *
     * 座標が渡されない呼び出しでは空を返す。primary と同じ文字・空文字は除き、
     * 文字ごとの最小ペナルティで重複を畳んでペナルティ昇順に並べる。
     */
    private fun boundaryAltTexts(
        key: FlickKey,
        row: Int,
        col: Int,
        layout: KeyboardLayout,
        upX: Float?,
        upY: Float?,
        keyRects: List<List<RectF>>?,
    ): List<SoftKeyAlt> {
        if (upX == null || upY == null || keyRects == null) return emptyList()
        val rect = keyRects.getOrNull(row)?.getOrNull(col) ?: return emptyList()
        val marginPx = min(rect.width(), rect.height()) * BOUNDARY_MARGIN_RATIO
        val byText = LinkedHashMap<String, Int>()
        for ((pos, penalty) in KeyHitTester.boundaryAlternatives(
            x = upX,
            y = upY,
            primaryRow = row,
            primaryCol = col,
            layout = layout,
            keyRects = keyRects,
            marginPx = marginPx,
        )) {
            val altKey = layout.rows.getOrNull(pos.first)?.keys?.getOrNull(pos.second) as? FlickKey
                ?: continue
            val text = altKey.center
            if (text.isEmpty() || text == key.center) continue
            val prev = byText[text]
            if (prev == null || penalty < prev) byText[text] = penalty
        }
        return byText.entries
            .sortedBy { it.value }
            .take(MAX_BOUNDARY_ALTS)
            .map { SoftKeyAlt(it.key, it.value) }
    }

    // ------------------------------------------------------------------
    // 長押し・スワイプ
    // ------------------------------------------------------------------

    /** `⌫` 長押しの 1 回分。削除を発火して自分自身を再予約する。 */
    private fun onRepeatDeleteTick() {
        if (!state.isPressed || state.isPopupVisible) return
        repeatDeleteStarted = true
        host.onEmitAction(KeyAction.DELETE)
        host.onHaptic(true)
        host.onInvalidate()
        host.postDelayed(REPEAT_DELETE_INTERVAL_MS, repeatDeleteTick)
    }

    /** 長押しポップアップの展開。 */
    private fun onExpandPopup() {
        if (!state.isPressed) return
        val key = keyAt(currentLayout, state.pressedRow, state.pressedCol) as? FlickKey ?: return
        val items = key.longPressPopup
        if (items.isEmpty()) return
        val rect = rectAt(state.pressedRow, state.pressedCol) ?: return
        popupAnchorCenterX = rect.centerX()
        state = state.copy(
            popupItems = items,
            popupSelectedIndex = 0,
            popupAnchorRow = state.pressedRow,
            popupAnchorCol = state.pressedCol,
        )
        host.onHaptic(true)
        host.onInvalidate()
    }

    /** ポップアップ表示中の指の x 座標から選択インデックスを更新する。 */
    private fun updatePopupSelection(x: Float) {
        val items = state.popupItems
        if (items.isEmpty()) return
        val cellWidthPx = PopupGeometry.CELL_WIDTH_DP * density
        val popupLeft = PopupGeometry.computePopupLeft(
            anchorCenterX = popupAnchorCenterX,
            itemCount = items.size,
            cellWidthPx = cellWidthPx,
            viewWidthPx = host.viewWidthPx,
            edgePaddingPx = POPUP_EDGE_PADDING_DP * density,
        )
        val index = ((x - popupLeft) / cellWidthPx).toInt().coerceIn(0, items.lastIndex)
        if (index == state.popupSelectedIndex) return
        state = state.copy(popupSelectedIndex = index)
        host.onHaptic(true)
        host.onInvalidate()
    }

    /** スペースバーの左右スワイプ。`SPACE_SWIPE_STEP_DP` 動くたびに 1 文字動かす。 */
    private fun handleSpaceSwipe(x: Float) {
        val stepPx = SPACE_SWIPE_STEP_DP * density
        val steps = ((x - swipeAnchorX) / stepPx).toInt()
        if (steps == 0) return
        host.onSpaceSwipeCursor(steps)
        swipeAnchorX += steps * stepPx
        host.onHaptic(true)
    }

    /** `⌫` の左スワイプ。`DELETE_SWIPE_STEP_DP` 動くたびに 1 単語削除する。 */
    private fun handleDeleteSwipe(x: Float) {
        val stepPx = DELETE_SWIPE_STEP_DP * density
        val steps = ((swipeAnchorX - x) / stepPx).toInt()
        if (steps <= 0) return
        repeat(steps) { host.onDeleteWord() }
        swipeAnchorX -= steps * stepPx
        host.onHaptic(true)
    }

    // ------------------------------------------------------------------
    // 内部ユーティリティ
    // ------------------------------------------------------------------

    private fun rememberGeometry(layout: KeyboardLayout, keyRects: List<List<RectF>>) {
        currentLayout = layout
        currentRects = keyRects
    }

    private fun hitTest(
        x: Float,
        y: Float,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Pair<Int, Int>? = KeyHitTester.hitTestQwerty(
        x = x,
        y = y,
        layout = layout,
        keyRects = keyRects,
        maxSnapDistancePx = HIT_SNAP_MAX_DP * density,
    )

    private fun keyAt(layout: KeyboardLayout?, row: Int, col: Int): KeySpec? =
        layout?.rows?.getOrNull(row)?.keys?.getOrNull(col)

    private fun rectAt(row: Int, col: Int): RectF? =
        currentRects.getOrNull(row)?.getOrNull(col)

    private fun cancelTimers() {
        host.removeCallbacks(repeatDeleteTick)
        host.removeCallbacks(expandPopupTick)
    }

    /** 押下・ジェスチャーの一時状態をクリアする（ダブルタップ判定は保持）。 */
    private fun resetTransient() {
        activePointerId = INVALID_POINTER_ID
        repeatDeleteStarted = false
        state = QwertyTouchState()
    }

    /** Shift ダブルタップ（CapsLock）の履歴を破棄する。 */
    private fun clearDoubleTapHistory() {
        lastTapRow = -1
        lastTapCol = -1
        lastTapTimeMs = 0L
    }

    /** スワイプジェスチャーの対象になっている押下キーか（設定が有効なもののみ）。 */
    private fun isSwipeKey(key: FunctionKey): Boolean =
        (key.supportsHorizontalSwipe && host.spaceSwipeCursorEnabled) ||
            (key.supportsSwipeDelete && host.deleteSwipeWordEnabled)

    companion object {
        /** 長押しポップアップおよび連続削除の開始時間。 */
        const val LONG_PRESS_MS = 380L

        /** `⌫` 長押し時の連続削除間隔。 */
        const val REPEAT_DELETE_INTERVAL_MS = 60L

        /** Shift ダブルタップ（CapsLock）判定間隔。 */
        const val DOUBLE_TAP_MS = 300L

        /** スペースバーのカーソル移動スワイプ開始閾値（dp）。 */
        const val SPACE_SWIPE_START_DP = 14f

        /** カーソルを 1 文字動かす移動幅（dp）。 */
        const val SPACE_SWIPE_STEP_DP = 12f

        /** `⌫` 左スワイプで単語削除を開始する閾値（dp）。 */
        const val DELETE_SWIPE_START_DP = 28f

        /** 継続左スワイプで追加の 1 単語を削除する幅（dp）。 */
        const val DELETE_SWIPE_STEP_DP = 36f

        /** `KeyHitTester.hitTestQwerty` の最大スナップ距離（dp）。 */
        const val HIT_SNAP_MAX_DP = 24f

        /** 境界タップの代替候補を調べる余白（キー矩形の短い辺の何倍か）。 */
        const val BOUNDARY_MARGIN_RATIO = 0.28f

        /** 境界タップの代替候補の最大件数。 */
        const val MAX_BOUNDARY_ALTS = 2

        /** ポップアップを画面端から離す余白（dp）。 */
        const val POPUP_EDGE_PADDING_DP = 4f

        /** 未押下を表すポインタ ID。 */
        private const val INVALID_POINTER_ID = -1
    }
}
