package com.nayuta.ime.debug

import android.os.SystemClock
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

    private fun describe(spec: Spec): String = buildString {
        spec.label?.let { append("label=").append(it).append(' ') }
        spec.row?.let { append("row=").append(it).append(' ') }
        spec.col?.let { append("col=").append(it) }
    }.trim()
}
