package com.nayuta.ime.keyboard

import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.debug.KeyboardDriver
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * キーボードのフリック入力を、実機なしで通しで検証する。
 *
 * 実際に [FlickKeyboardView] をレイアウトし、[KeyboardDriver] が合成した
 * `MotionEvent` を `dispatchTouchEvent` に流す。つまりデバッグ API の
 * `nayuta flick` と同じ経路を通る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class FlickKeyboardViewTest {

    private lateinit var view: FlickKeyboardView
    private lateinit var listener: RecordingListener

    @Before
    fun setUp() {
        val context = RuntimeEnvironment.getApplication()
        NayutaSettings.init(context)
        NayutaSettings.vibrate = false

        listener = RecordingListener()
        view = FlickKeyboardView(context)
        view.setLayout(KeyboardLayouts.forMode(KeyboardMode.KANA))
        // apply { } の中で `listener = listener` と書くと View 自身のプロパティを
        // 自分に代入してしまうので、外から設定する。
        view.listener = listener
        view.measure(
            View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(760, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, 1080, 760)
    }

    private fun key(label: String): KeyGeometry =
        KeyboardDriver.resolve(view, KeyboardDriver.Spec(label = label)).key

    private fun flick(label: String, direction: FlickDirection, distanceDp: Double? = null) {
        val key = KeyboardDriver.resolve(view, KeyboardDriver.Spec(label = label)).key
        val density = view.resources.displayMetrics.density
        val distancePx = when (distanceDp) {
            null -> KeyboardDriver.defaultDistancePx(view)
            0.0 -> 0f
            else -> (distanceDp * density).toFloat()
        }
        KeyboardDriver.perform(view, key, direction, distancePx, holdMs = 0)
    }

    @Test
    fun `keyboard is laid out with every kana key`() {
        val keys = view.keyGeometry()
        assertTrue(view.isReadyForInput())
        assertNotNull(keys.firstOrNull { it.label == "か" })
        assertNotNull(keys.firstOrNull { it.label == "小゛" })
        assertNotNull(keys.firstOrNull { it.label == "空白" })
        assertEquals(20, keys.size)
    }

    @Test
    fun `flick down on か inputs こ`() {
        flick("か", FlickDirection.DOWN)
        assertEquals(listOf("text:こ"), listener.events)
    }

    @Test
    fun `all five directions on か`() {
        flick("か", FlickDirection.CENTER)
        flick("か", FlickDirection.UP)
        flick("か", FlickDirection.RIGHT)
        flick("か", FlickDirection.LEFT)
        flick("か", FlickDirection.DOWN)
        assertEquals(
            listOf("text:か", "text:く", "text:け", "text:き", "text:こ"),
            listener.events,
        )
    }

    @Test
    fun `movement below the threshold stays a tap`() {
        flick("か", FlickDirection.DOWN, distanceDp = 5.0)
        assertEquals(listOf("text:か"), listener.events)
    }

    @Test
    fun `movement above the threshold becomes a flick`() {
        flick("か", FlickDirection.DOWN, distanceDp = 40.0)
        assertEquals(listOf("text:こ"), listener.events)
    }

    /** MotionEvent を 1 本だけ流す（任意座標からの押下・移動の再現用）。 */
    private fun sendEvent(downTime: Long, eventTime: Long, action: Int, x: Float, y: Float) {
        val event = MotionEvent.obtain(downTime, eventTime, action, x, y, 0)
        try {
            view.dispatchTouchEvent(event)
        } finally {
            event.recycle()
        }
    }

    /** 任意の座標から押し始め、指定量だけ動かして離す。 */
    private fun pressAt(x: Float, y: Float, dx: Float = 0f, dy: Float = 0f) {
        val now = SystemClock.uptimeMillis()
        sendEvent(now, now, MotionEvent.ACTION_DOWN, x, y)
        if (dx != 0f || dy != 0f) {
            sendEvent(now, now + 1, MotionEvent.ACTION_MOVE, x + dx, y + dy)
        }
        sendEvent(now, now + 2, MotionEvent.ACTION_UP, x + dx, y + dy)
    }

    @Test
    fun `指が隣のキーへ転がったら離した位置のキーで確定する`() {
        val ka = key("か")
        // か の右端のすぐ内側に着地し、フリック閾値より小さい移動で さ へ転がす。
        // 着地点ではなく離した位置を採る（QWERTY のスライド修正と同じ）。
        pressAt(ka.right - 2f, ka.centerY, dx = 12f)
        assertEquals(listOf("text:さ"), listener.events)
    }

    @Test
    fun `大きく出た方向は離す直前の揺れで変わらない`() {
        val ka = key("か")
        val out = 40f * view.resources.displayMetrics.density
        val downTime = SystemClock.uptimeMillis()
        // 右へ十分フリックしたあと、離す直前に指が下へ流れる（片手の親指の弧）。
        // 方向は最初に決まった右（け）のまま確定する。
        sendEvent(downTime, downTime, MotionEvent.ACTION_DOWN, ka.centerX, ka.centerY)
        sendEvent(downTime, downTime + 1, MotionEvent.ACTION_MOVE, ka.centerX + out, ka.centerY)
        sendEvent(downTime, downTime + 2, MotionEvent.ACTION_MOVE, ka.centerX, ka.centerY + out)
        sendEvent(downTime, downTime + 3, MotionEvent.ACTION_UP, ka.centerX, ka.centerY + out)
        assertEquals(listOf("text:け"), listener.events)
    }

    @Test
    fun `function key flick dispatches the action`() {
        flick("小゛", FlickDirection.LEFT)
        flick("小゛", FlickDirection.RIGHT)
        flick("小゛", FlickDirection.UP)
        assertEquals(listOf("dakuten", "handakuten", "small"), listener.events)
    }

    @Test
    fun `double tap on punctuation removes the first character`() {
        flick("、。", FlickDirection.CENTER)
        flick("、。", FlickDirection.CENTER)
        assertEquals(
            listOf("text:、", "doubleTap:、>。"),
            listener.events,
        )
    }

    @Test
    fun `2 本目の指が先に着いても入力が抜けない`() {
        // 1 本目（た）を離す前に 2 本目（か）が着地するロールオーバー入力
        KeyboardDriver.rollover(view, key("た"), key("か"))

        assertEquals(listOf("text:た", "text:か"), listener.events)
    }

    @Test
    fun `空白キーの上フリックで前の候補が要求される`() {
        flick("空白", FlickDirection.UP)

        assertEquals(listOf("previousCandidate"), listener.events)
    }

    @Test
    fun `削除キーの左スワイプは 1 回だけ一括削除を要求する`() {
        val density = view.resources.displayMetrics.density
        KeyboardDriver.swipe(view, key("⌫"), dxPx = -60f * density, dyPx = 0f, steps = 5)

        // 通常の 1 文字削除（delete）は重ねて発火しない
        assertEquals(listOf("deleteWord"), listener.events)
    }

    @Test
    fun `labels are unique enough to resolve by name`() {
        // 未確定が無いときの SPACE キーは「空白」（未確定があると「変換」に変わる）
        val resolution = KeyboardDriver.resolve(view, KeyboardDriver.Spec(label = "空白"))
        assertEquals("空白", resolution.key.label)
        assertTrue(resolution.matchCount >= 1)
    }

    @Test
    fun `numpad keys without flick are not swallowed by finger movement`() {
        view.setLayout(KeyboardLayouts.forMode(KeyboardMode.NUMBER))
        view.measure(
            View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(760, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, 1080, 760)

        // フリック出力のない数字キーは閾値を超えて指が動いても CENTER のまま入力される（#17）
        flick("1", FlickDirection.DOWN, distanceDp = 40.0)
        flick("5", FlickDirection.LEFT, distanceDp = 40.0)
        flick("00", FlickDirection.UP, distanceDp = 40.0)
        // フリックを持つ記号キー（. の上 = -）は通常どおりフリック入力できる
        flick(".", FlickDirection.UP, distanceDp = 40.0)

        assertEquals(listOf("text:1", "text:5", "text:00", "text:-"), listener.events)
    }

    @Test
    fun `kana and number pad share identical key cell geometry`() {
        val kanaGeom = view.keyGeometry()

        view.setLayout(KeyboardLayouts.forMode(KeyboardMode.NUMBER))
        view.measure(
            View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(760, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, 1080, 760)
        val numberGeom = view.keyGeometry()

        assertEquals(kanaGeom.size, numberGeom.size)
        for (i in kanaGeom.indices) {
            assertEquals("cell $i left", kanaGeom[i].left, numberGeom[i].left, 0.5f)
            assertEquals("cell $i top", kanaGeom[i].top, numberGeom[i].top, 0.5f)
            assertEquals("cell $i right", kanaGeom[i].right, numberGeom[i].right, 0.5f)
            assertEquals("cell $i bottom", kanaGeom[i].bottom, numberGeom[i].bottom, 0.5f)
        }
    }

    /** 文字列入力だけを記録する簡易リスナー。 */
    private class RecordingListener : FlickKeyboardView.Listener {
        val events = mutableListOf<String>()

        override fun onText(text: String) {
            events += "text:$text"
        }

        override fun onDelete() {
            events += "delete"
        }

        override fun onDeleteWord() {
            events += "deleteWord"
        }

        override fun onPreviousCandidate() {
            events += "previousCandidate"
        }

        override fun onConvert() {
            events += "convert"
        }

        override fun onSpace() {
            events += "space"
        }

        override fun onModeToggle() {
            events += "mode"
        }

        override fun onCursorMove(direction: FlickDirection) {
            events += "cursor:${direction.name.lowercase()}"
        }

        override fun onEnter() {
            events += "enter"
        }

        override fun onTransformPrevious() {
            events += "transform"
        }

        override fun onSmallPrevious() {
            events += "small"
        }

        override fun onDakutenPrevious() {
            events += "dakuten"
        }

        override fun onHandakutenPrevious() {
            events += "handakuten"
        }

        override fun onNumberToggle() {
            events += "number"
        }

        override fun onKanaToggle() {
            events += "kana"
        }

        override fun onDoubleTapText(removeLast: String, insert: String) {
            events += "doubleTap:$removeLast>$insert"
        }

        override fun onShift() {
            events += "shift"
        }

        override fun onSymbolToggle() {
            events += "symbol"
        }

        override fun onAlphabetToggle() {
            events += "alphabet"
        }
    }
}
