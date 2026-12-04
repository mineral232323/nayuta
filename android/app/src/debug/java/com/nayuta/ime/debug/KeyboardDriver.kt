package com.nayuta.ime.debug

import android.os.SystemClock
import android.view.InputDevice
import android.view.MotionEvent
import android.view.View
import com.nayuta.ime.keyboard.FlickDirection
import com.nayuta.ime.keyboard.FlickKeyboardView
import com.nayuta.ime.keyboard.KeyGeometry
import kotlin.math.max

/**
 * キーボードへの「本物のタッチ」を合成する。
 *
 * 生成した [MotionEvent] を [FlickKeyboardView.dispatchTouchEvent] に流すので、
 * 実際の指と同じく
 *
 *   hitTest → directionFor（閾値判定）→ emit → listener
 *
 * を通る。フリック入力の UI テストはこれを使う。
 */
object KeyboardDriver {

    data class Spec(val row: Int? = null, val col: Int? = null, val label: String? = null)

    data class Resolution(val key: KeyGeometry, val matchCount: Int)

    /** `"か"`, `"1,2"`, `{"row":1,"col":2,"label":"か"}` を受け付ける。 */
    fun parseSpec(value: Json?): Spec {
        return when (value) {
            null -> throw DebugToolException("key が指定されていません", code = "bad_argument")
            is Json.Str -> {
                val text = value.value
                val comma = text.indexOf(',')
                if (comma > 0) {
                    val row = text.substring(0, comma).trim().toIntOrNull()
                    val col = text.substring(comma + 1).trim().toIntOrNull()
                    if (row != null && col != null) Spec(row = row, col = col) else Spec(label = text)
                } else {
                    Spec(label = text)
                }
            }

            is Json.Obj -> Spec(
                row = value.int("row"),
                col = value.int("col"),
                label = value.string("label"),
            )

            else -> throw DebugToolException("key は文字列か {row,col} で指定してください", code = "bad_argument")
        }
    }

    fun direction(name: String?): FlickDirection {
        return when (name?.lowercase()) {
            null, "", "center", "tap", "none" -> FlickDirection.CENTER
            "up" -> FlickDirection.UP
            "down" -> FlickDirection.DOWN
            "left" -> FlickDirection.LEFT
            "right" -> FlickDirection.RIGHT
            else -> throw DebugToolException(
                "direction が不正です: $name",
                code = "bad_argument",
                hint = "center / up / down / left / right のどれか",
            )
        }
    }

    fun waitForView(timeoutMs: Long = 3000): FlickKeyboardView {
        val deadline = SystemClock.uptimeMillis() + timeoutMs
        var lastView: FlickKeyboardView? = null
        while (SystemClock.uptimeMillis() < deadline) {
            val view = DebugHooks.keyboard
            lastView = view
            if (view != null && MainThread.run { view.isReadyForInput() }) return view
            Thread.sleep(25)
        }
        throw DebugToolException(
            if (lastView == null) "キーボードがまだ作られていません" else "キーボードのレイアウトが終わっていません",
            code = "no_keyboard",
            hint = "エディタにフォーカスして Nayuta のキーボードを表示してください",
            fix = listOf("nayuta open", "nayuta doctor --fix"),
        )
    }

    /** ラベル / 行・列からキーを 1 つ決める。同じラベルが複数ある場合は先頭を返す。 */
    fun resolve(view: FlickKeyboardView, spec: Spec): Resolution = MainThread.run {
        val keys = view.keyGeometry()
        if (spec.row == null && spec.col == null && spec.label == null) {
            throw DebugToolException("key が指定されていません", code = "bad_argument")
        }
        val matches = keys.filter { key ->
            (spec.row == null || key.row == spec.row) &&
                (spec.col == null || key.col == spec.col) &&
                (spec.label == null || key.label == spec.label)
        }
        if (matches.isEmpty()) {
            val sample = keys.map { it.label }.distinct().joinToString(" ")
            throw DebugToolException(
                "キーが見つかりません: ${describe(spec)}",
                code = "no_such_key",
                hint = "現在のキー: $sample",
            )
        }
        Resolution(matches.first(), matches.size)
    }

    fun defaultDistancePx(view: FlickKeyboardView): Float {
        val density = view.resources.displayMetrics.density
        return max(view.flickThresholdPxForTest() * 2f, 56f * density)
    }

    /**
     * DOWN →（必要なら MOVE）→ UP を合成する。
     *
     * [holdMs] は実時間で待つ。長押しの連続削除は Handler の実時間に依存するため、
     * イベント時刻を偽装するだけでは再現できない。
     */
    fun perform(
        view: FlickKeyboardView,
        key: KeyGeometry,
        direction: FlickDirection,
        distancePx: Float,
        holdMs: Long,
    ) {
        val downTime = SystemClock.uptimeMillis()
        MainThread.run {
            dispatch(view, downTime, downTime, MotionEvent.ACTION_DOWN, key.centerX, key.centerY)
        }
        if (holdMs > 0) Thread.sleep(holdMs)
        val upTime = SystemClock.uptimeMillis()
        val (dx, dy) = offsetFor(direction, distancePx)
        MainThread.run {
            if (direction != FlickDirection.CENTER && distancePx > 0f) {
                dispatch(
                    view, downTime, downTime + 1, MotionEvent.ACTION_MOVE,
                    key.centerX + dx * 0.5f, key.centerY + dy * 0.5f,
                )
                dispatch(
                    view, downTime, downTime + 2, MotionEvent.ACTION_MOVE,
                    key.centerX + dx, key.centerY + dy,
                )
                dispatch(
                    view, downTime, upTime, MotionEvent.ACTION_UP,
                    key.centerX + dx, key.centerY + dy,
                )
            } else {
                dispatch(view, downTime, upTime, MotionEvent.ACTION_UP, key.centerX, key.centerY)
            }
        }
    }

    /**
     * 指定キーの中心から相対距離 (dxPx, dyPx) へ複数ステップでドラッグする。
     *
     * スペースバーのカーソル移動スワイプや、⌫ の左スワイプ単語削除のように
     * 「押したまま一定方向へ動かす」ジェスチャーのテストに使う。
     * [steps] は ACTION_MOVE の回数で、1 以上に丸める。
     */
    fun swipe(
        view: FlickKeyboardView,
        key: KeyGeometry,
        dxPx: Float,
        dyPx: Float,
        steps: Int = 6,
    ) {
        val stepCount = steps.coerceAtLeast(1)
        val downTime = SystemClock.uptimeMillis()
        MainThread.run {
            dispatch(view, downTime, downTime, MotionEvent.ACTION_DOWN, key.centerX, key.centerY)
            for (i in 1..stepCount) {
                val ratio = i.toFloat() / stepCount
                dispatch(
                    view,
                    downTime,
                    downTime + i,
                    MotionEvent.ACTION_MOVE,
                    key.centerX + dxPx * ratio,
                    key.centerY + dyPx * ratio,
                )
            }
            dispatch(
                view,
                downTime,
                downTime + stepCount + 1,
                MotionEvent.ACTION_UP,
                key.centerX + dxPx,
                key.centerY + dyPx,
            )
        }
    }

    /**
     * 2 本指のロールオーバー入力
     * （key1 DOWN → key2 POINTER_DOWN → key1 POINTER_UP → key2 UP）を合成する。
     *
     * ロールオーバーとは「1 本目の指を離す前に 2 本目の指を置く」入力で、
     * QWERTY のマルチタッチ対応（2 文字目を先に離しても取りこぼさない）の
     * 検証に使う。
     */
    fun rollover(
        view: FlickKeyboardView,
        firstKey: KeyGeometry,
        secondKey: KeyGeometry,
    ) {
        val downTime = SystemClock.uptimeMillis()
        MainThread.run {
            // 1 本目を置く（id=0）
            dispatchPointers(
                view = view,
                downTime = downTime,
                eventTime = downTime,
                action = MotionEvent.ACTION_DOWN,
                ids = intArrayOf(0),
                xs = floatArrayOf(firstKey.centerX),
                ys = floatArrayOf(firstKey.centerY),
            )
            // 2 本目を置く（id=1 は index 1）
            dispatchPointers(
                view = view,
                downTime = downTime,
                eventTime = downTime + 1,
                action = MotionEvent.ACTION_POINTER_DOWN or (1 shl MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                ids = intArrayOf(0, 1),
                xs = floatArrayOf(firstKey.centerX, secondKey.centerX),
                ys = floatArrayOf(firstKey.centerY, secondKey.centerY),
            )
            // 1 本目を離す（id=0 は index 0。2 本目はまだ乗っている）
            dispatchPointers(
                view = view,
                downTime = downTime,
                eventTime = downTime + 2,
                action = MotionEvent.ACTION_POINTER_UP or (0 shl MotionEvent.ACTION_POINTER_INDEX_SHIFT),
                ids = intArrayOf(0, 1),
                xs = floatArrayOf(firstKey.centerX, secondKey.centerX),
                ys = floatArrayOf(firstKey.centerY, secondKey.centerY),
            )
            // 最後の 1 本（id=1）を離す
            dispatchPointers(
                view = view,
                downTime = downTime,
                eventTime = downTime + 3,
                action = MotionEvent.ACTION_UP,
                ids = intArrayOf(1),
                xs = floatArrayOf(secondKey.centerX),
                ys = floatArrayOf(secondKey.centerY),
            )
        }
    }

    private fun offsetFor(direction: FlickDirection, distance: Float): Pair<Float, Float> =
        when (direction) {
            FlickDirection.CENTER -> 0f to 0f
            FlickDirection.UP -> 0f to -distance
            FlickDirection.DOWN -> 0f to distance
            FlickDirection.LEFT -> -distance to 0f
            FlickDirection.RIGHT -> distance to 0f
        }

    private fun dispatch(
        view: View,
        downTime: Long,
        eventTime: Long,
        action: Int,
        x: Float,
        y: Float,
    ) {
        val event = MotionEvent.obtain(downTime, eventTime, action, x, y, 0)
        try {
            view.dispatchTouchEvent(event)
        } finally {
            event.recycle()
        }
    }

    /**
     * 複数ポインタの [MotionEvent] を合成して流す。
     *
     * [ids] / [xs] / [ys] は同じ長さで、配列の並びがそのままポインタの index になる。
     * [action] は `ACTION_POINTER_DOWN or (index shl ACTION_POINTER_INDEX_SHIFT)` のように
     * index を含めた形で渡す。
     */
    private fun dispatchPointers(
        view: View,
        downTime: Long,
        eventTime: Long,
        action: Int,
        ids: IntArray,
        xs: FloatArray,
        ys: FloatArray,
    ) {
        require(ids.size == xs.size && ids.size == ys.size) {
            "ids / xs / ys の長さが違います"
        }
        val properties = Array(ids.size) { i ->
            MotionEvent.PointerProperties().apply {
                id = ids[i]
                toolType = MotionEvent.TOOL_TYPE_FINGER
            }
        }
        val coords = Array(ids.size) { i ->
            MotionEvent.PointerCoords().apply {
                x = xs[i]
                y = ys[i]
                pressure = 1f
                size = 1f
            }
        }
        val event = MotionEvent.obtain(
            downTime,
            eventTime,
            action,
            ids.size,
            properties,
            coords,
            0, // metaState
            0, // buttonState
            1f, // xPrecision
            1f, // yPrecision
            0, // deviceId
            0, // edgeFlags
            InputDevice.SOURCE_TOUCHSCREEN,
            0, // flags
        )
        try {
            view.dispatchTouchEvent(event)
        } finally {
            event.recycle()
        }
    }

    private fun describe(spec: Spec): String = buildString {
        spec.label?.let { append("label=").append(it).append(' ') }
        spec.row?.let { append("row=").append(it).append(' ') }
        spec.col?.let { append("col=").append(it) }
    }.trim()
}
