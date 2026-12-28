package com.nayuta.ime.keyboard

import android.inputmethodservice.InputMethodService
import android.os.SystemClock
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import com.nayuta.ime.NayutaImeTestHarness
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * フローティングモードの状態保存・アクションバー・ドラッグハンドル・インセット処理のテスト。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class FloatingKeyboardUiTest {

    @Before
    fun setUp() {
        KeyboardColors.setDark(false)
    }

    @After
    fun tearDown() {
        KeyboardColors.setDark(false)
    }

    @Test
    fun `WindowStateStore は向き別の座標とサイズを保存復元する`() {
        val store = KeyboardWindowStateStore(RuntimeEnvironment.getApplication())
        val original = KeyboardWindowState(
            floating = true,
            floatingWidthDp = 460f,
            floatingHeightScale = 1.12f,
            portraitPosition = NormalizedFloatingPosition(0.2f, 0.3f),
            landscapePosition = NormalizedFloatingPosition(0.8f, 0.5f),
        )
        store.save(original)

        val restored = store.load()
        assertEquals(original.floating, restored.floating)
        assertEquals(original.floatingWidthDp, restored.floatingWidthDp, 1e-3f)
        assertEquals(original.floatingHeightScale, restored.floatingHeightScale, 1e-3f)
        assertEquals(original.portraitPosition.xRatio, restored.portraitPosition.xRatio, 1e-3f)
        assertEquals(original.portraitPosition.bottomRatio, restored.portraitPosition.bottomRatio, 1e-3f)
        assertEquals(original.landscapePosition.xRatio, restored.landscapePosition.xRatio, 1e-3f)
        assertEquals(original.landscapePosition.bottomRatio, restored.landscapePosition.bottomRatio, 1e-3f)
    }

    @Test
    fun `KeyboardQuickActionsView はフローティング切替ボタンを表示しタップ通知する`() {
        val actions = KeyboardQuickActionsView(RuntimeEnvironment.getApplication())
        var floatToggled = 0
        actions.onToggleFloating = { floatToggled++ }

        actions.updateState(floating = false)
        val floatBtn = actions.getChildAt(1)
        assertEquals(View.VISIBLE, floatBtn.visibility)
        assertEquals("フローティングモードにする", floatBtn.contentDescription)

        floatBtn.performClick()
        assertEquals(1, floatToggled)

        actions.updateState(floating = true)
        assertEquals(View.VISIBLE, floatBtn.visibility)
        assertEquals("キーボードを下に戻す", floatBtn.contentDescription)
    }

    @Test
    fun `FloatingHandleBar は中央ドラッグで移動 右端ドラッグでリサイズ ダブルタップでリセットする`() {
        val context = RuntimeEnvironment.getApplication()
        val bar = FloatingHandleBar(context)
        val density = context.resources.displayMetrics.density
        val width = (360f * density).toInt()
        val height = (TabletLayoutPolicy.FLOATING_HANDLE_HEIGHT_DP * density).toInt()
        bar.measure(
            View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY),
        )
        bar.layout(0, 0, width, height)

        var movedDx = 0f
        var movedDy = 0f
        var moveEnded = 0
        var resizedDx = 0f
        var resizedDy = 0f
        var resizeEnded = 0
        var resetCount = 0

        bar.listener = object : FloatingHandleBar.Listener {
            override fun onMoveStart() = Unit
            override fun onMoveBy(dxRawPx: Float, dyRawPx: Float) {
                movedDx += dxRawPx
                movedDy += dyRawPx
            }
            override fun onMoveEnd() { moveEnded++ }

            override fun onResizeStart() = Unit
            override fun onResizeBy(dxRawPx: Float, dyRawPx: Float) {
                resizedDx += dxRawPx
                resizedDy += dyRawPx
            }
            override fun onResizeEnd() { resizeEnded++ }

            override fun onResetGeometry() { resetCount++ }
        }

        // 中央ドラッグで移動
        val t0 = SystemClock.uptimeMillis()
        dispatchTouch(bar, MotionEvent.ACTION_DOWN, t0, t0, width / 2f, height / 2f)
        dispatchTouch(bar, MotionEvent.ACTION_MOVE, t0, t0 + 16, width / 2f + 40f, height / 2f - 25f)
        dispatchTouch(bar, MotionEvent.ACTION_UP, t0, t0 + 32, width / 2f + 40f, height / 2f - 25f)
        assertTrue(movedDx > 0f)
        assertTrue(movedDy < 0f)
        assertEquals(1, moveEnded)

        // 右端ドラッグでリサイズ
        val t1 = t0 + 500
        dispatchTouch(bar, MotionEvent.ACTION_DOWN, t1, t1, width - 10f, height / 2f)
        dispatchTouch(bar, MotionEvent.ACTION_MOVE, t1, t1 + 16, width + 50f, height / 2f + 30f)
        dispatchTouch(bar, MotionEvent.ACTION_UP, t1, t1 + 32, width + 50f, height / 2f + 30f)
        assertTrue(resizedDx > 0f)
        assertTrue(resizedDy > 0f)
        assertEquals(1, resizeEnded)

        // 中央ダブルタップでリセット
        val t2 = t1 + 500
        dispatchTouch(bar, MotionEvent.ACTION_DOWN, t2, t2, width / 2f, height / 2f)
        dispatchTouch(bar, MotionEvent.ACTION_UP, t2, t2 + 20, width / 2f, height / 2f)
        dispatchTouch(bar, MotionEvent.ACTION_DOWN, t2 + 100, t2 + 100, width / 2f, height / 2f)
        dispatchTouch(bar, MotionEvent.ACTION_UP, t2 + 100, t2 + 120, width / 2f, height / 2f)
        assertEquals(1, resetCount)
    }

    @Test
    fun `NayutaImeService のフローティングモードは TOUCHABLE_INSETS_REGION を返す`() {
        val harness = NayutaImeTestHarness()
        harness.setUp()
        try {
            val service = harness.service
            val root = service.onCreateInputView()
            root.measure(
                View.MeasureSpec.makeMeasureSpec(1280, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(800, View.MeasureSpec.EXACTLY),
            )
            root.layout(0, 0, 1280, 800)

            service.setFloatingMode(true)
            root.measure(
                View.MeasureSpec.makeMeasureSpec(1280, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(800, View.MeasureSpec.EXACTLY),
            )
            root.layout(0, 0, 1280, 800)

            val insets = InputMethodService.Insets()
            service.onComputeInsets(insets)
            assertEquals(InputMethodService.Insets.TOUCHABLE_INSETS_REGION, insets.touchableInsets)
            assertFalse(insets.touchableRegion.isEmpty)
            assertEquals(800, insets.contentTopInsets)
            assertEquals(800, insets.visibleTopInsets)

            service.setFloatingMode(false)
        } finally {
            harness.tearDown()
        }
    }

    @Test
    fun `WindowStateStore は片手モードの寄せ先を保存復元する`() {
        val store = KeyboardWindowStateStore(RuntimeEnvironment.getApplication())
        store.save(KeyboardWindowState(oneHandSide = OneHandSide.RIGHT))
        assertEquals(OneHandSide.RIGHT, store.load().oneHandSide)
        store.save(KeyboardWindowState(oneHandSide = OneHandSide.LEFT))
        assertEquals(OneHandSide.LEFT, store.load().oneHandSide)
        store.save(KeyboardWindowState())
        assertEquals(OneHandSide.NONE, store.load().oneHandSide)
    }

    @Test
    fun `片手モードはカードを狭めて親指の側へ寄せる`() {
        val harness = NayutaImeTestHarness()
        harness.setUp()
        try {
            val service = harness.service
            val root = service.onCreateInputView()
            root.measure(
                View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(2000, View.MeasureSpec.EXACTLY),
            )
            root.layout(0, 0, 1080, 2000)
            val card = (root as ViewGroup).getChildAt(0)
            val density = root.resources.displayMetrics.density

            // 通常は全幅・中央。
            assertEquals(
                FrameLayout.LayoutParams.MATCH_PARENT,
                card.layoutParams.width,
            )

            service.setOneHandSide(OneHandSide.RIGHT)
            val right = card.layoutParams as FrameLayout.LayoutParams
            assertEquals(TabletLayoutPolicy.oneHandWidthPx(1080, density), right.width)
            assertEquals(Gravity.BOTTOM or Gravity.END, right.gravity)

            service.setOneHandSide(OneHandSide.LEFT)
            val left = card.layoutParams as FrameLayout.LayoutParams
            assertEquals(Gravity.BOTTOM or Gravity.START, left.gravity)

            // オフに戻すと全幅へ戻る。
            service.setOneHandSide(OneHandSide.NONE)
            assertEquals(
                FrameLayout.LayoutParams.MATCH_PARENT,
                card.layoutParams.width,
            )
        } finally {
            harness.tearDown()
        }
    }

    private fun dispatchTouch(
        view: View,
        action: Int,
        downTime: Long,
        eventTime: Long,
        x: Float,
        y: Float,
    ) {        val event = MotionEvent.obtain(downTime, eventTime, action, x, y, 0)
        try {
            view.dispatchTouchEvent(event)
        } finally {
            event.recycle()
        }
    }
}
