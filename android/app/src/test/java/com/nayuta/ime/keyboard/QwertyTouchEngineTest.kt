package com.nayuta.ime.keyboard

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * [QwertyTouchEngine] の回帰テスト。
 *
 * View には依存せず、[QwertyTouchHost] のフェイク実装に対して
 * dp = px（`density = 1f`）でイベントを流す。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class QwertyTouchEngineTest {

    private val gapPx = 4f
    private val edgePx = 8f
    private val rowHeightPx = 90f
    private val viewWidthPx = 1000f

    /** テスト用の QWERTY 配列（Shift / ⌫ / 空白 / 123 / Enter 付き）。 */
    private fun qwertyLayout(): KeyboardLayout = KeyboardLayout(
        rows = listOf(
            KeyboardRow("qwertyuiop".map { FlickKey(label = it.toString()) }),
            KeyboardRow(
                listOf(SpacerKey(0.5f)) +
                    "asdfghjkl".map { FlickKey(label = it.toString()) } +
                    listOf(SpacerKey(0.5f)),
            ),
            KeyboardRow(
                listOf(
                    FunctionKey(
                        label = "⇧",
                        action = KeyAction.SHIFT,
                        widthWeight = 1.5f,
                        doubleTapAction = KeyAction.CAPS_LOCK,
                    ),
                ) + "zxcvbnm".map { FlickKey(label = it.toString()) } + listOf(
                    FunctionKey(
                        label = "⌫",
                        action = KeyAction.DELETE,
                        widthWeight = 1.5f,
                        supportsSwipeDelete = true,
                    ),
                ),
            ),
            KeyboardRow(
                listOf(
                    FunctionKey(label = "あa", action = KeyAction.MODE_TOGGLE, widthWeight = 1.5f),
                    FlickKey(label = ",", center = ",", widthWeight = 1f),
                    FunctionKey(
                        label = "空白",
                        action = KeyAction.SPACE,
                        widthWeight = 3f,
                        supportsHorizontalSwipe = true,
                    ),
                    FlickKey(label = ".", center = ".", widthWeight = 1f),
                    FunctionKey(label = "123", action = KeyAction.SYMBOL_TOGGLE, widthWeight = 1.5f),
                    FunctionKey(label = "✓", action = KeyAction.ENTER, widthWeight = 2f),
                ),
            ),
        ),
        inputBehavior = InputBehavior.QWERTY,
    )

    /** 長押しポップアップだけを検証するための最小配列。 */
    private fun popupLayout(): KeyboardLayout = KeyboardLayout(
        rows = listOf(
            KeyboardRow(
                listOf(
                    FlickKey(label = "?", center = "?", longPressPopup = listOf("?", "!", "/")),
                    FlickKey(label = "a", center = "a"),
                    FlickKey(label = "b", center = "b"),
                ),
            ),
        ),
        inputBehavior = InputBehavior.QWERTY,
    )

    /** `FlickKeyboardView.rebuildRects` と同じ規則で rows × cols の矩形を作る。 */
    private fun rectsFor(layout: KeyboardLayout): List<List<RectF>> {
        val result = mutableListOf<MutableList<RectF>>()
        var y = edgePx
        layout.rows.forEach { row ->
            val columns = row.keys.size.coerceAtLeast(1)
            val usableWidth = viewWidthPx - 2 * edgePx - gapPx * (columns - 1)
            val weightSum = row.keys.sumOf { it.widthWeight.toDouble() }.toFloat()
            val unitWidth = usableWidth / weightSum
            val rowRects = mutableListOf<RectF>()
            var x = edgePx
            row.keys.forEach { key ->
                val cellWidth = unitWidth * key.widthWeight
                rowRects.add(RectF(x, y, x + cellWidth, y + rowHeightPx))
                x += cellWidth + gapPx
            }
            result.add(rowRects)
            y += rowHeightPx + gapPx
        }
        return result
    }

    private fun centerOf(label: String, layout: KeyboardLayout, rects: List<List<RectF>>): Pair<Float, Float> {
        layout.rows.forEachIndexed { row, keyboardRow ->
            keyboardRow.keys.forEachIndexed { col, key ->
                if (key.label == label) {
                    val rect = rects[row][col]
                    return rect.centerX() to rect.centerY()
                }
            }
        }
        throw IllegalArgumentException("キーが見つからない: $label")
    }

    /** [QwertyTouchHost] のフェイク。遅延コールバックは手動で時間を進めて実行する。 */
    private class FakeHost : QwertyTouchHost {
        val texts = mutableListOf<String>()
        val ambiguousTexts = mutableListOf<Pair<String, List<SoftKeyAlt>>>()
        val popupTexts = mutableListOf<String>()
        val actions = mutableListOf<KeyAction>()
        val cursorSteps = mutableListOf<Int>()
        val haptics = mutableListOf<Boolean>()
        var deleteWordCount = 0
        var invalidations = 0

        override val spaceSwipeCursorEnabled: Boolean = true
        override val deleteSwipeWordEnabled: Boolean = true
        override val viewWidthPx: Float = 1000f

        private var now = 0L
        private val jobs = mutableListOf<Pair<Long, Runnable>>()

        val pendingTimers: Int get() = jobs.size

        override fun onEmitText(text: String) {
            texts += text
        }

        override fun onEmitTextAmbiguous(primary: String, alts: List<SoftKeyAlt>) {
            ambiguousTexts += primary to alts
        }

        override fun onEmitPopupText(text: String) {
            popupTexts += text
        }

        override fun onEmitAction(action: KeyAction) {
            actions += action
        }

        override fun onSpaceSwipeCursor(steps: Int) {
            cursorSteps += steps
        }

        override fun onDeleteWord() {
            deleteWordCount++
        }

        override fun onHaptic(isLight: Boolean) {
            haptics += isLight
        }

        override fun onInvalidate() {
            invalidations++
        }

        override fun postDelayed(delayMs: Long, action: Runnable) {
            jobs += (now + delayMs) to action
        }

        override fun removeCallbacks(action: Runnable) {
            jobs.removeAll { it.second === action }
        }

        /** 予約済みコールバックを期限順に実行しながら [ms] だけ時間を進める。 */
        fun advance(ms: Long) {
            val target = now + ms
            while (true) {
                val next = jobs.filter { it.first <= target }.minByOrNull { it.first } ?: break
                jobs.remove(next)
                now = next.first
                next.second.run()
            }
            now = target
        }
    }

    @Test
    fun `同一キー内で 20dp ずれても文字は消えない`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("e", layout, rects)

        assertTrue(engine.onDown(0, x, y, 0L, layout, rects))
        assertTrue(engine.onMove(0, x + 20f, y + 12f, 30L, layout, rects))
        assertEquals(0, engine.state.pressedRow)
        assertEquals(2, engine.state.pressedCol)
        assertTrue(engine.onUp(0, x + 20f, y + 12f, 60L, layout, rects))

        assertEquals(listOf("e"), host.texts)
        assertFalse(engine.state.isPressed)
    }

    @Test
    fun `e から r へスライドして離すと r が入力される`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (ex, ey) = centerOf("e", layout, rects)
        val (rx, ry) = centerOf("r", layout, rects)

        engine.onDown(0, ex, ey, 0L, layout, rects)
        engine.onMove(0, rx, ry, 40L, layout, rects)
        engine.onUp(0, rx, ry, 80L, layout, rects)

        assertEquals(listOf("r"), host.texts)
    }

    @Test
    fun `ロールオーバー入力で t と h が順序どおり入力される`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (tx, ty) = centerOf("t", layout, rects)
        val (hx, hy) = centerOf("h", layout, rects)

        engine.onDown(0, tx, ty, 0L, layout, rects)
        // 1 本目（t）を離す前に 2 本目（h）が着地 → ここで t が確定する。
        engine.onPointerDown(1, hx, hy, 30L, layout, rects)
        engine.onPointerUp(0, tx, ty, 40L, layout, rects)
        engine.onUp(1, hx, hy, 70L, layout, rects)

        assertEquals(listOf("t", "h"), host.texts)
        assertEquals(0, host.actions.size)
    }

    @Test
    fun `Shift を押したまま a をタップすると SHIFT の次に a が出る`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (sx, sy) = centerOf("⇧", layout, rects)
        val (ax, ay) = centerOf("a", layout, rects)

        engine.onDown(0, sx, sy, 0L, layout, rects)
        engine.onPointerDown(1, ax, ay, 50L, layout, rects)
        engine.onUp(1, ax, ay, 90L, layout, rects)

        assertEquals(listOf(KeyAction.SHIFT), host.actions)
        assertEquals(listOf("a"), host.texts)
    }

    @Test
    fun `Shift のダブルタップは 300ms 以内なら CapsLock になる`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (sx, sy) = centerOf("⇧", layout, rects)

        engine.onDown(0, sx, sy, 0L, layout, rects)
        engine.onUp(0, sx, sy, 50L, layout, rects)
        engine.onDown(0, sx, sy, 250L, layout, rects)
        engine.onUp(0, sx, sy, 300L, layout, rects)

        assertEquals(listOf(KeyAction.SHIFT, KeyAction.CAPS_LOCK), host.actions)
    }

    @Test
    fun `Shift の 2 回目が 500ms 後なら SHIFT のまま`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (sx, sy) = centerOf("⇧", layout, rects)

        engine.onDown(0, sx, sy, 0L, layout, rects)
        engine.onUp(0, sx, sy, 50L, layout, rects)
        engine.onDown(0, sx, sy, 500L, layout, rects)
        engine.onUp(0, sx, sy, 550L, layout, rects)

        assertEquals(listOf(KeyAction.SHIFT, KeyAction.SHIFT), host.actions)
    }

    @Test
    fun `Shift タップ後の reset ではダブルタップ履歴が残る`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (sx, sy) = centerOf("⇧", layout, rects)

        engine.onDown(0, sx, sy, 0L, layout, rects)
        engine.onUp(0, sx, sy, 50L, layout, rects)
        // Wave 2 の FlickKeyboardView.setLayout 相当（引数なし reset）。
        engine.reset()
        engine.onDown(0, sx, sy, 200L, layout, rects)
        engine.onUp(0, sx, sy, 250L, layout, rects)

        assertEquals(listOf(KeyAction.SHIFT, KeyAction.CAPS_LOCK), host.actions)
    }

    @Test
    fun `reset に clearDoubleTap を渡すとダブルタップ履歴が消える`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (sx, sy) = centerOf("⇧", layout, rects)

        engine.onDown(0, sx, sy, 0L, layout, rects)
        engine.onUp(0, sx, sy, 50L, layout, rects)
        // 入力欄の切替などで履歴を破棄したい場合。
        engine.reset(clearDoubleTap = true)
        engine.onDown(0, sx, sy, 200L, layout, rects)
        engine.onUp(0, sx, sy, 250L, layout, rects)

        assertEquals(listOf(KeyAction.SHIFT, KeyAction.SHIFT), host.actions)
    }

    @Test
    fun `onCancel はダブルタップ履歴も消す`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (sx, sy) = centerOf("⇧", layout, rects)

        engine.onDown(0, sx, sy, 0L, layout, rects)
        engine.onUp(0, sx, sy, 50L, layout, rects)
        engine.onCancel()
        engine.onDown(0, sx, sy, 200L, layout, rects)
        engine.onUp(0, sx, sy, 250L, layout, rects)

        assertEquals(listOf(KeyAction.SHIFT, KeyAction.SHIFT), host.actions)
    }

    @Test
    fun `長押しポップアップで右へスライドした文字が入力される`() {
        // 中央（既定位置）から少し右 → 2 番目の候補。
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = popupLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("?", layout, rects)

        engine.onDown(0, x, y, 0L, layout, rects)
        host.advance(QwertyTouchEngine.LONG_PRESS_MS + 20L)
        assertTrue(engine.state.isPopupVisible)
        assertEquals(0, engine.state.popupSelectedIndex)

        engine.onMove(0, x + 10f, y, 500L, layout, rects)
        assertEquals(1, engine.state.popupSelectedIndex)
        engine.onUp(0, x + 10f, y, 520L, layout, rects)

        assertEquals(listOf("!"), host.popupTexts)
        assertEquals(0, host.texts.size)
        assertFalse(engine.state.isPopupVisible)
    }

    @Test
    fun `長押しポップアップを大きく右へスライドすると末尾の候補が入力される`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = popupLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("?", layout, rects)

        engine.onDown(0, x, y, 0L, layout, rects)
        host.advance(QwertyTouchEngine.LONG_PRESS_MS + 20L)
        engine.onMove(0, x + 60f, y, 500L, layout, rects)
        assertEquals(2, engine.state.popupSelectedIndex)
        engine.onUp(0, x + 60f, y, 520L, layout, rects)

        assertEquals(listOf("/"), host.popupTexts)
    }

    @Test
    fun `スペースバーの右スワイプはカーソル移動になり SPACE は出ない`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("空白", layout, rects)

        engine.onDown(0, x, y, 0L, layout, rects)
        // 開始閾値（14dp）を超える → スワイプ開始。
        engine.onMove(0, x + 16f, y, 40L, layout, rects)
        assertTrue(engine.state.isSpaceSwiping)
        assertTrue(host.cursorSteps.isEmpty())

        // さらに右へ → 正のステップでカーソル移動。
        engine.onMove(0, x + 40f, y, 80L, layout, rects)
        assertTrue(host.cursorSteps.isNotEmpty())
        assertTrue(host.cursorSteps.all { it > 0 })

        engine.onUp(0, x + 40f, y, 120L, layout, rects)
        assertFalse(host.actions.contains(KeyAction.SPACE))
        assertFalse(engine.state.isSpaceSwiping)
    }

    @Test
    fun `Backspace の左スワイプは単語削除になり DELETE は出ない`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("⌫", layout, rects)

        engine.onDown(0, x, y, 0L, layout, rects)
        engine.onMove(0, x - 35f, y, 60L, layout, rects)
        assertTrue(engine.state.isDeleteSwiping)
        assertEquals(1, host.deleteWordCount)

        engine.onUp(0, x - 35f, y, 120L, layout, rects)
        assertEquals(1, host.deleteWordCount)
        assertFalse(host.actions.contains(KeyAction.DELETE))
        assertFalse(engine.state.isDeleteSwiping)
    }

    @Test
    fun `Backspace を左端付近から m の領域へ跨いでも単語削除になる`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val deleteRect = rects[2][8]
        val x = deleteRect.left + 2f
        val y = deleteRect.centerY()

        assertTrue(engine.onDown(0, x, y, 0L, layout, rects))
        // 閾値（28dp）未満の移動でも隣の m の矩形へ入る位置まで左へ動かす。
        val overM = x - 10f
        assertTrue("m の矩形へ跨いでいる", rects[2][7].contains(overM, y))
        engine.onMove(0, overM, y, 40L, layout, rects)
        assertEquals("押下キーは ⌫ を維持する", 8, engine.state.pressedCol)
        assertEquals(2, engine.state.pressedRow)

        // そのまま閾値を超えて左へ動かすと単語削除が発火する。
        engine.onMove(0, x - 30f, y, 80L, layout, rects)
        assertTrue(engine.state.isDeleteSwiping)
        assertEquals(1, host.deleteWordCount)

        engine.onUp(0, x - 30f, y, 120L, layout, rects)
        assertEquals(1, host.deleteWordCount)
        assertTrue("誤って m が入力されない", host.texts.isEmpty())
        assertFalse(host.actions.contains(KeyAction.DELETE))
    }

    @Test
    fun `スペースの端から隣のキーへ跨いでもカーソル移動になる`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val spaceRect = rects[3][2]
        val x = spaceRect.right - 2f
        val y = spaceRect.centerY()

        assertTrue(engine.onDown(0, x, y, 0L, layout, rects))
        // 閾値（14dp）未満でも隣の . の矩形へ入る位置まで右へ動かす。
        val overPeriod = x + 10f
        assertTrue("隣のキーの矩形へ跨いでいる", rects[3][3].contains(overPeriod, y))
        engine.onMove(0, overPeriod, y, 40L, layout, rects)
        assertEquals("押下キーは 空白 を維持する", 2, engine.state.pressedCol)
        assertFalse(engine.state.isSpaceSwiping)

        // 右へ動かし続けるとカーソル移動になり、文字は入力されない。
        engine.onMove(0, x + 20f, y, 80L, layout, rects)
        assertTrue(engine.state.isSpaceSwiping)
        engine.onMove(0, x + 40f, y, 120L, layout, rects)
        assertTrue(host.cursorSteps.isNotEmpty())
        assertTrue(host.cursorSteps.all { it > 0 })

        engine.onUp(0, x + 40f, y, 160L, layout, rects)
        assertTrue("誤って . が入力されない", host.texts.isEmpty())
        assertFalse(host.actions.contains(KeyAction.SPACE))
    }

    @Test
    fun `Backspace 長押しは連続削除になる`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("⌫", layout, rects)

        engine.onDown(0, x, y, 0L, layout, rects)
        host.advance(QwertyTouchEngine.LONG_PRESS_MS + QwertyTouchEngine.REPEAT_DELETE_INTERVAL_MS * 2 + 10L)
        assertTrue(host.actions.count { it == KeyAction.DELETE } >= 2)

        val firedBeforeUp = host.actions.size
        engine.onUp(0, x, y, 700L, layout, rects)
        assertEquals("UP で DELETE が重複発火しない", firedBeforeUp, host.actions.size)
        assertEquals(0, host.pendingTimers)
    }

    @Test
    fun `onCancel と reset はタイマーと状態をクリアする`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = popupLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("?", layout, rects)

        engine.onDown(0, x, y, 0L, layout, rects)
        assertEquals(1, host.pendingTimers)
        engine.onCancel()
        assertEquals(0, host.pendingTimers)
        assertFalse(engine.state.isPressed)

        // キャンセル後に長押しが発火しない。
        host.advance(QwertyTouchEngine.LONG_PRESS_MS + 100L)
        assertFalse(engine.state.isPopupVisible)
        assertEquals(0, host.popupTexts.size)

        // 削除の連続発火も reset で止まる。
        val deleteHost = FakeHost()
        val deleteEngine = QwertyTouchEngine(deleteHost, density = 1f)
        val qwerty = qwertyLayout()
        val qwertyRects = rectsFor(qwerty)
        val (dx, dy) = centerOf("⌫", qwerty, qwertyRects)
        deleteEngine.onDown(0, dx, dy, 0L, qwerty, qwertyRects)
        deleteEngine.reset()
        deleteHost.advance(QwertyTouchEngine.LONG_PRESS_MS * 3)
        assertEquals(0, deleteHost.actions.size)
        assertEquals(0, deleteHost.pendingTimers)
    }

    @Test
    fun `キー境界際のタップは隣接キーの代替候補付きで通知される`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val e = rects[0][2]
        // e の右端から 5px 内側（境界際）。margin = min(94.8, 90) * 0.28 = 25.2px。
        // 右隣の r までの距離 = 5 + 4(隙間) = 9px で範囲内。
        val x = e.right - 5f
        val y = e.centerY()

        assertTrue(engine.onDown(0, x, y, 0L, layout, rects))
        assertTrue(engine.onUp(0, x, y, 50L, layout, rects))

        assertEquals(0, host.texts.size)
        assertEquals(1, host.ambiguousTexts.size)
        val (primary, alts) = host.ambiguousTexts[0]
        assertEquals("e", primary)
        assertEquals(listOf("r"), alts.map { it.text })
        assertTrue("ペナルティは 700..1800 の範囲", alts[0].penalty in 700..1800)
    }

    @Test
    fun `キー中央のタップは代替候補なしで通常どおり通知される`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val (x, y) = centerOf("e", layout, rects)

        assertTrue(engine.onDown(0, x, y, 0L, layout, rects))
        assertTrue(engine.onUp(0, x, y, 50L, layout, rects))

        assertEquals(listOf("e"), host.texts)
        assertEquals(0, host.ambiguousTexts.size)
    }

    @Test
    fun `ロールオーバー確定には代替候補を付けない`() {
        val host = FakeHost()
        val engine = QwertyTouchEngine(host, density = 1f)
        val layout = qwertyLayout()
        val rects = rectsFor(layout)
        val e = rects[0][2]
        val (tx, ty) = centerOf("t", layout, rects)
        // 1 本目を e の境界際に置いたまま、2 本目（t）が着地しても
        // 1 本目の確定（ロールオーバー）には座標が渡らないので通常通知になる
        assertTrue(engine.onDown(0, e.right - 5f, e.centerY(), 0L, layout, rects))
        assertTrue(engine.onPointerDown(1, tx, ty, 30L, layout, rects))

        assertEquals(listOf("e"), host.texts)
        assertEquals(0, host.ambiguousTexts.size)
    }
}
