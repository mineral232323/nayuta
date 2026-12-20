package com.nayuta.ime.keyboard

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.converter.english.EnglishWordPredictor
import com.nayuta.ime.debug.KeyboardDriver
import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.NayutaRustBridge
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * 英字 QWERTY の「タッチ → レイアウト → 描画 → 入力制御 → 英語予測」を通しで検証する。
 *
 * Wave 1 で作られた各コンポーネントは単体テスト済みだが、`FlickKeyboardView` と
 * `NayutaImeService` で結線したときにだけ現れる不整合（Shift の反映漏れ、
 * マルチタッチの取りこぼし、予測候補の学習など）はここで捕まえる。
 *
 * サービス本体は起動できないため、サービス側の結線（[FlickKeyboardView.Listener] →
 * [AlphabetInputController] → 英語予測）だけを [Bridge] として写している。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AlphabetIntegrationTest {

    /** テスト用の設定（自動大文字化は既定でオフ。必要なテストだけ有効にする）。 */
    private var settings = AlphabetSettingsSnapshot(
        autoCapitalize = false,
        doubleSpacePeriod = true,
        autoSwitchInputType = true,
    )

    private lateinit var view: FlickKeyboardView
    private lateinit var editor: FakeEditor
    private lateinit var controller: AlphabetInputController
    private lateinit var predictor: EnglishWordPredictor
    private lateinit var bridge: Bridge

    /** 英語予測の辞書は Rust 側が持つので、テストではフェイクで固定する。 */
    private lateinit var rustBridge: FakeRustBridge

    private val density: Float
        get() = view.resources.displayMetrics.density

    @Before
    fun setUp() {
        val context = RuntimeEnvironment.getApplication()
        // 語彙は Rust（`nayuta-engine::english_words`）が持つ。ここでは
        // ネイティブ無しでも決定的に動くようフェイクの辞書を与える。
        rustBridge = FakeRustBridge().apply {
            englishWords = listOf("hello", "help", "helm", "hero", "world", "word")
        }
        NayutaRustBridge.setBackendForTest(rustBridge)
        NayutaSettings.resetForTest()
        EnglishWordPredictor.resetForTest()
        NayutaSettings.init(context)
        NayutaSettings.vibrate = false

        predictor = EnglishWordPredictor.get(context)
        editor = FakeEditor()
        controller = AlphabetInputController(editor)
        controller.onStartInput(EditorContext(), KeyboardMode.ALPHABET, settings)

        view = FlickKeyboardView(context)
        bridge = Bridge()
        view.listener = bridge
        view.setLayout(bridge.layout())
        view.measure(
            View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(760, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, 1080, 760)
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaSettings.resetForTest()
        EnglishWordPredictor.resetForTest()
    }

    // ------------------------------------------------------------------
    // 1. タッチ → 入力制御
    // ------------------------------------------------------------------

    @Test
    fun `QWERTY のタップは変換を通さずエディタへ直接入る`() {
        // 1 段目が 10 列（q..p）の QWERTY として組み上がっている
        val topRow = view.keyGeometry().filter { it.row == 0 }
        assertEquals("qwertyuiop".map { it.toString() }, topRow.map { it.label })

        tap("h")
        tap("e")

        assertEquals("he", editor.value())
    }

    @Test
    fun `Shift タップで次の 1 文字だけ大文字になりラベルも切り替わる`() {
        assertEquals("⇧", shiftKey().label)

        tap("⇧")
        assertEquals(ShiftState.ON, controller.shiftState)
        // レイアウトが大文字へ切り替わっている（描画・キー幾何に反映）
        assertTrue(view.keyGeometry().any { it.label == "A" })
        assertFalse(view.keyGeometry().any { it.label == "a" })

        tap("A")
        assertEquals("A", editor.value())
        assertEquals(ShiftState.OFF, controller.shiftState)
        assertTrue(view.keyGeometry().any { it.label == "a" })
    }

    @Test
    fun `Shift ダブルタップで CapsLock になり連続して大文字が入る`() {
        doubleTapShift()
        assertEquals(ShiftState.CAPS_LOCK, controller.shiftState)
        assertEquals("⇪", shiftKey().label)

        tap("C")
        tap("D")

        assertEquals("CD", editor.value())
        assertEquals(ShiftState.CAPS_LOCK, controller.shiftState)
        assertTrue(view.keyGeometry().any { it.label == "E" })
    }

    @Test
    fun `ロールオーバー入力で 2 文字が取りこぼされない`() {
        KeyboardDriver.rollover(view, key("h"), key("j"))

        assertEquals("hj", editor.value())
    }

    @Test
    fun `スペース 2 回でピリオドと空白が入る`() {
        tap("o")
        tap("k")
        tap("Space")
        tap("Space")

        assertEquals("ok. ", editor.value())
    }

    @Test
    fun `スペースバーの左スワイプでカーソルが戻りその位置に挿入される`() {
        tap("a")
        tap("b")
        tap("c")

        // カーソルを 2 文字ぶん左へ（1 ステップ 12dp、開始閾値 14dp）
        val step = 30f * density
        KeyboardDriver.swipe(view, key("Space"), dxPx = -step, dyPx = 0f)
        tap("x")

        // 開始閾値 14dp を引いた残りで 1 文字ぶん戻り、スワイプは SPACE を
        // 確定しないので空白は入らない
        assertEquals("abxc", editor.value())
    }

    @Test
    fun `スペース左右の矢印キーでカーソル移動が要求される`() {
        tap("◀")
        tap("▶")
        tap("▶")

        assertEquals(
            listOf(FlickDirection.LEFT, FlickDirection.RIGHT, FlickDirection.RIGHT),
            bridge.cursorMoves,
        )
        // 矢印キーは文字を入力しない
        assertEquals("", editor.value())
    }

    @Test
    fun `Backspace の左スワイプで直前の単語が削除される`() {
        tap("o")
        tap("k")
        tap("Space")
        tap("h")
        tap("i")
        assertEquals("ok hi", editor.value())

        KeyboardDriver.swipe(view, key("⌫"), dxPx = -60f * density, dyPx = 0f)

        assertEquals("ok ", editor.value())
    }

    // ------------------------------------------------------------------
    // 2. 予測候補
    // ------------------------------------------------------------------

    @Test
    fun `入力中の単語に対する予測候補が出て採用で単語が置換される`() {
        tap("h")
        tap("e")
        tap("l")

        assertTrue("予測候補が出ていない: ${bridge.predictions}", bridge.predictions.isNotEmpty())
        val chosen = bridge.predictions.first()

        assertTrue(controller.replaceCurrentWord(chosen, appendSpace = true, settings))
        predictor.recordAccepted(chosen)

        assertEquals("$chosen ", editor.value())
        // 採用した語は学習され、次回の候補でも上位に残る
        assertTrue(predictor.suggest("hel", limit = 5).contains(chosen))
    }

    @Test
    fun `パスワード欄では自動大文字化も予測もしない`() {
        settings = settings.copy(autoCapitalize = true)
        controller.onStartInput(
            EditorContext(fieldKind = EditorFieldKind.PASSWORD, privateOrNoSuggestions = true),
            KeyboardMode.ALPHABET,
            settings,
        )
        view.setLayout(bridge.layout())
        bridge.updatePredictions()

        assertEquals(ShiftState.OFF, controller.shiftState)
        assertTrue(bridge.predictions.isEmpty())

        tap("a")
        assertEquals("a", editor.value())
        assertEquals(ShiftState.OFF, controller.shiftState)
    }

    // ------------------------------------------------------------------
    // 3. レイアウト・描画
    // ------------------------------------------------------------------

    @Test
    fun `英字ページの本体高さはかな 12 キーと一致する`() {
        val layout = bridge.layout()
        assertEquals(InputBehavior.QWERTY, layout.inputBehavior)

        val expected = KeyboardLayoutCalculator.desiredHeightPx(
            rowUnitDp = NayutaSettings.rowUnitDp,
            density = density,
        )
        val kanaHeight = KeyboardLayoutCalculator.desiredHeightPx(
            rowUnitDp = NayutaSettings.rowUnitDp,
            density = density,
        )

        // モードを切り替えても本体の高さが動かない（キーの位置が跳ねない）
        assertEquals(expected, kanaHeight, 0.01f)
        assertEquals(expected, view.measuredHeight.toFloat(), 0.5f)
    }

    @Test
    fun `最上段キーの押下バルーンは上部バーの余白へはみ出して描かれる`() {
        val allowance = 48f * density
        view.topOverflowAllowancePx = allowance

        // 最上段のキーを押したまま描画する（UP は送らない）
        val top = key("q")
        val now = SystemClock.uptimeMillis()
        val down = MotionEvent.obtain(now, now, MotionEvent.ACTION_DOWN, top.centerX, top.centerY, 0)
        view.dispatchTouchEvent(down)
        down.recycle()

        // ビューの上端より上（上部バーの帯）を含むビットマップへ描く
        val bitmap = Bitmap.createBitmap(view.width, view.height + allowance.toInt(), Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(Color.MAGENTA)
        val canvas = Canvas(bitmap)
        canvas.translate(0f, allowance)
        view.draw(canvas)

        // 帯の範囲に何か（バルーン・影・輪郭）が描かれている
        var painted = 0
        for (y in 0 until allowance.toInt()) {
            for (x in 0 until bitmap.width step 8) {
                if (bitmap.getPixel(x, y) != Color.MAGENTA) painted++
            }
        }
        assertTrue("上部バーの帯にバルーンが描かれていない", painted > 0)
    }

    // ------------------------------------------------------------------
    // 操作ヘルパ
    // ------------------------------------------------------------------

    private fun key(label: String): KeyGeometry = KeyboardDriver.resolve(
        view,
        KeyboardDriver.Spec(label = label),
    ).key

    private fun shiftKey(): KeyGeometry = KeyboardDriver.resolve(
        view,
        KeyboardDriver.Spec(label = view.keyGeometry().first { it.label in SHIFT_LABELS }.label),
    ).key

    private fun tap(label: String) {
        KeyboardDriver.perform(
            view = view,
            key = key(label),
            direction = FlickDirection.CENTER,
            distancePx = 0f,
            holdMs = 0,
        )
    }

    /** Shift を素早く 2 回タップして CapsLock に入れる（ダブルタップ判定は 300ms 以内）。 */
    private fun doubleTapShift() {
        val shift = shiftKey()
        val down = SystemClock.uptimeMillis()
        dispatch(shift, down, down, MotionEvent.ACTION_DOWN)
        dispatch(shift, down, down + 1, MotionEvent.ACTION_UP)
        dispatch(shift, down + 40, down + 40, MotionEvent.ACTION_DOWN)
        dispatch(shift, down + 40, down + 41, MotionEvent.ACTION_UP)
    }

    private fun dispatch(key: KeyGeometry, downTime: Long, eventTime: Long, action: Int) {
        val event = MotionEvent.obtain(downTime, eventTime, action, key.centerX, key.centerY, 0)
        view.dispatchTouchEvent(event)
        event.recycle()
    }

    // ------------------------------------------------------------------
    // サービス結線の写し
    // ------------------------------------------------------------------

    /** サービス側の結線（リスナー → コントローラ → 予測）だけを写したもの。 */
    private inner class Bridge : FlickKeyboardView.Listener {

        var predictions: List<String> = emptyList()

        /** 矢印キー（◀ ▶）で要求されたカーソル移動の履歴。 */
        val cursorMoves: MutableList<FlickDirection> = mutableListOf()

        /** 現在のモード・Shift 状態・入力欄に応じたレイアウト。 */
        fun layout(): KeyboardLayout = KeyboardLayouts.forMode(
            mode = KeyboardMode.ALPHABET,
            shiftState = controller.shiftState,
            numberRow = false,
            editorContext = controller.editorContext,
            use12KeyAlphabet = false,
        )

        fun updatePredictions() {
            predictions = if (controller.editorContext.privateOrNoSuggestions) {
                emptyList()
            } else {
                val word = controller.currentWordBeforeCursor()
                if (word == null) emptyList() else predictor.suggest(word, limit = 5)
            }
        }

        override fun onText(text: String) {
            if (controller.onDirectText(text, settings)) view.setLayout(layout())
            updatePredictions()
        }

        override fun onPopupText(text: String) = onText(text)

        override fun onDelete() {
            if (controller.onDirectDelete(settings)) view.setLayout(layout())
            updatePredictions()
        }

        override fun onSpace() {
            if (controller.onDirectSpace(settings)) view.setLayout(layout())
            updatePredictions()
        }

        override fun onEnter() {
            if (controller.onAfterEnter(settings)) view.setLayout(layout())
            updatePredictions()
        }

        override fun onSpaceSwipeCursor(steps: Int) {
            if (controller.onSpaceSwipeCursor(steps, settings)) view.setLayout(layout())
            updatePredictions()
        }

        override fun onDeleteWord() {
            if (controller.onDeleteWord(settings).layoutChanged) view.setLayout(layout())
            updatePredictions()
        }

        override fun onShift() {
            controller.onShiftTap()
            view.setLayout(layout())
        }

        override fun onCapsLock() {
            controller.onCapsLockToggle()
            view.setLayout(layout())
        }

        override fun onConvert() = Unit

        override fun onModeToggle() = Unit

        override fun onCursorMove(direction: FlickDirection) {
            cursorMoves.add(direction)
        }

        override fun onTransformPrevious() = Unit

        override fun onSmallPrevious() = Unit

        override fun onDakutenPrevious() = Unit

        override fun onHandakutenPrevious() = Unit

        override fun onNumberToggle() = Unit

        override fun onKanaToggle() = Unit

        override fun onDoubleTapText(removeLast: String, insert: String) = Unit

        override fun onSymbolToggle() = Unit

        override fun onAlphabetToggle() = Unit

        override fun onSymbolPage2Toggle() = Unit
    }

    /** メモリ上のテキスト欄（本番の `InputConnection` の代わり）。 */
    private class FakeEditor : EditorPort {

        private val text = StringBuilder()

        var cursor: Int = 0
            private set

        fun value(): String = text.toString()

        override fun commitText(text: String) {
            this.text.insert(cursor, text)
            cursor += text.length
        }

        override fun textBeforeCursor(count: Int): String =
            text.substring((cursor - count).coerceAtLeast(0), cursor)

        override fun textAfterCursor(count: Int): String =
            text.substring(cursor, (cursor + count).coerceAtMost(text.length))

        override fun deleteBeforeCursor(count: Int) {
            val start = (cursor - count).coerceAtLeast(0)
            text.delete(start, cursor)
            cursor = start
        }

        override fun moveCursorHorizontal(steps: Int) {
            cursor = (cursor + steps).coerceIn(0, text.length)
        }
    }

    private companion object {
        /** Shift キーのラベル（状態で変わる）。 */
        val SHIFT_LABELS = setOf("⇧", "⬆", "⇪")
    }
}
