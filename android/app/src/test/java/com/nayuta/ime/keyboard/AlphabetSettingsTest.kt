package com.nayuta.ime.keyboard

import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.debug.CaseRunner
import com.nayuta.ime.debug.Json
import com.nayuta.ime.debug.JsonParser
import com.nayuta.ime.debug.KeyboardDriver
import com.nayuta.ime.debug.json
import java.io.File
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
 * 英字（アルファベット）UX の設定・デバッグ API・UI 回帰テストケースの検証。
 *
 * - Wave 0 で追加した 8 個の設定キーの既定値と読み書き
 * - [KeyboardDriver.swipe] / [KeyboardDriver.rollover] が合成する `MotionEvent` の形
 * - `tests/ui/11〜14` / `17` / `18` の JSON が [CaseRunner] で解釈できるステップ構造であること
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AlphabetSettingsTest {

    @Before
    fun setUp() {
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        // 既定値から始めたいので、書き換えた設定を既定へ戻しておく。
        NayutaSettings.autoCapitalizeEnabled = NayutaSettings.DEFAULT_AUTO_CAPITALIZE
        NayutaSettings.doubleSpacePeriodEnabled = NayutaSettings.DEFAULT_DOUBLE_SPACE_PERIOD
        NayutaSettings.spaceSwipeCursorEnabled = NayutaSettings.DEFAULT_SPACE_SWIPE_CURSOR
        NayutaSettings.deleteSwipeWordEnabled = NayutaSettings.DEFAULT_DELETE_SWIPE_WORD
        NayutaSettings.englishPredictionEnabled = NayutaSettings.DEFAULT_ENGLISH_PREDICTION
        NayutaSettings.alphabetToolbarEnabled = NayutaSettings.DEFAULT_ALPHABET_TOOLBAR
        NayutaSettings.autoSwitchInputTypeEnabled = NayutaSettings.DEFAULT_AUTO_SWITCH_INPUT_TYPE
        NayutaSettings.alphabetLayoutMode = NayutaSettings.DEFAULT_ALPHABET_LAYOUT
    }

    // ------------------------------------------------------------------
    // 1. 設定キーの既定値と読み書き
    // ------------------------------------------------------------------

    @Test
    fun `英字 ux の設定はすべて既定で有効`() {
        assertTrue(NayutaSettings.autoCapitalizeEnabled)
        assertTrue(NayutaSettings.doubleSpacePeriodEnabled)
        assertTrue(NayutaSettings.spaceSwipeCursorEnabled)
        assertTrue(NayutaSettings.deleteSwipeWordEnabled)
        assertTrue(NayutaSettings.englishPredictionEnabled)
        assertTrue(NayutaSettings.alphabetToolbarEnabled)
        assertTrue(NayutaSettings.autoSwitchInputTypeEnabled)
        assertEquals(0, NayutaSettings.alphabetLayoutMode)
    }

    @Test
    fun `英字 ux の設定は真偽値を書き換えられる`() {
        val switches = listOf<Pair<String, (Boolean) -> Unit>>(
            "auto_capitalize" to { on: Boolean -> NayutaSettings.autoCapitalizeEnabled = on },
            "double_space_period" to { on: Boolean -> NayutaSettings.doubleSpacePeriodEnabled = on },
            "space_swipe_cursor" to { on: Boolean -> NayutaSettings.spaceSwipeCursorEnabled = on },
            "delete_swipe_word" to { on: Boolean -> NayutaSettings.deleteSwipeWordEnabled = on },
            "english_prediction" to { on: Boolean -> NayutaSettings.englishPredictionEnabled = on },
            "alphabet_toolbar" to { on: Boolean -> NayutaSettings.alphabetToolbarEnabled = on },
            "auto_switch_input_type" to { on: Boolean -> NayutaSettings.autoSwitchInputTypeEnabled = on },
        )
        val readers = listOf<Pair<String, () -> Boolean>>(
            "auto_capitalize" to { NayutaSettings.autoCapitalizeEnabled },
            "double_space_period" to { NayutaSettings.doubleSpacePeriodEnabled },
            "space_swipe_cursor" to { NayutaSettings.spaceSwipeCursorEnabled },
            "delete_swipe_word" to { NayutaSettings.deleteSwipeWordEnabled },
            "english_prediction" to { NayutaSettings.englishPredictionEnabled },
            "alphabet_toolbar" to { NayutaSettings.alphabetToolbarEnabled },
            "auto_switch_input_type" to { NayutaSettings.autoSwitchInputTypeEnabled },
        )
        assertEquals(switches.map { it.first }, readers.map { it.first })

        for (i in switches.indices) {
            switches[i].second(false)
            assertFalse("${switches[i].first} が false にならない", readers[i].second())
            switches[i].second(true)
            assertTrue("${switches[i].first} が true にならない", readers[i].second())
        }
    }

    @Test
    fun `英字配列の設定は 0 から 2 の範囲で読み書きできる`() {
        for (mode in listOf(0, 1, 2)) {
            NayutaSettings.alphabetLayoutMode = mode
            assertEquals(mode, NayutaSettings.alphabetLayoutMode)
        }

        // 範囲外は丸める（設定画面のプルダウンから外れた値で落ちないように）
        NayutaSettings.alphabetLayoutMode = 5
        assertEquals(
            NayutaSettings.ALPHABET_LAYOUT_DVORAK,
            NayutaSettings.alphabetLayoutMode,
        )
        NayutaSettings.alphabetLayoutMode = -3
        assertEquals(0, NayutaSettings.alphabetLayoutMode)
    }

    @Test
    fun `英字配列の設定画面の並びと保存値が対応する`() {
        assertEquals(3, NayutaSettings.ALPHABET_LAYOUT_LABELS.size)
        assertEquals("QWERTY", NayutaSettings.ALPHABET_LAYOUT_LABELS[0])
        assertEquals("12キーフリック", NayutaSettings.ALPHABET_LAYOUT_LABELS[2])

        for (index in NayutaSettings.ALPHABET_LAYOUT_LABELS.indices) {
            val mode = NayutaSettings.alphabetLayoutModeOf(index)
            assertEquals("index $index の往復", index, NayutaSettings.alphabetLayoutIndex(mode))
        }
        // 保存値（0/1/2）と画面の並び（QWERTY/Dvorak/12キー）は一致しない
        assertEquals(
            NayutaSettings.ALPHABET_LAYOUT_TWELVE_KEY,
            NayutaSettings.alphabetLayoutModeOf(2),
        )
        assertEquals(2, NayutaSettings.alphabetLayoutIndex(NayutaSettings.ALPHABET_LAYOUT_TWELVE_KEY))
    }

    // ------------------------------------------------------------------
    // 2. KeyboardDriver.swipe / rollover が合成する MotionEvent
    // ------------------------------------------------------------------

    /** 記録した 1 イベント分。`MotionEvent` は recycle されるので値を持ち帰る。 */
    private data class Event(
        val action: Int,
        val pointers: List<Triple<Int, Float, Float>>,
    ) {
        val actionMasked: Int get() = action and MotionEvent.ACTION_MASK
        val pointerCount: Int get() = pointers.size
        val ids: List<Int> get() = pointers.map { it.first }
        val xs: List<Float> get() = pointers.map { it.second }
        val ys: List<Float> get() = pointers.map { it.third }
    }

    private lateinit var view: FlickKeyboardView
    private val events = ArrayList<Event>()

    /**
     * タッチを記録するだけのビューを作る。
     *
     * `OnTouchListener` が true を返すと `onTouchEvent` は呼ばれないので、
     * フリック判定などの入力処理を通さずに「合成されたイベントそのもの」を検証できる。
     */
    private fun recordTouches() {
        val context = RuntimeEnvironment.getApplication()
        view = FlickKeyboardView(context)
        view.setLayout(KeyboardLayouts.forMode(KeyboardMode.ALPHABET))
        view.measure(
            View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(760, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, 1080, 760)
        view.setOnTouchListener { _, event ->
            val pointers = (0 until event.pointerCount).map { i ->
                Triple(event.getPointerId(i), event.getX(i), event.getY(i))
            }
            events += Event(event.action, pointers)
            true
        }
    }

    private fun keyOf(label: String): KeyGeometry {
        val keys = view.keyGeometry()
        return keys.firstOrNull { it.label == label }
            ?: throw IllegalStateException("キーがありません: $label / ${keys.map { it.label }}")
    }

    @Test
    fun `swipe は down move を steps 回 up を合成する`() {
        recordTouches()
        val key = keyOf("Space")

        KeyboardDriver.swipe(view, key, dxPx = 60f, dyPx = 0f, steps = 4)

        assertEquals(6, events.size) // DOWN + MOVE×4 + UP
        assertEquals(MotionEvent.ACTION_DOWN, events.first().actionMasked)
        assertEquals(MotionEvent.ACTION_UP, events.last().actionMasked)
        assertEquals(
            List(4) { MotionEvent.ACTION_MOVE },
            events.subList(1, 5).map { it.actionMasked },
        )
        // すべてシングルタッチで、指は常に 1 本
        assertTrue(events.all { it.pointerCount == 1 })

        assertEquals(key.centerX, events.first().xs.single(), 1e-3f)
        assertEquals(key.centerY, events.first().ys.single(), 1e-3f)
        assertEquals(key.centerX + 60f, events.last().xs.single(), 1e-3f)
        assertEquals(key.centerY, events.last().ys.single(), 1e-3f)
        // MOVE は等間隔に補間される
        assertEquals(key.centerX + 15f, events[1].xs.single(), 1e-3f)
        assertEquals(key.centerX + 30f, events[2].xs.single(), 1e-3f)
        assertEquals(key.centerX + 45f, events[3].xs.single(), 1e-3f)
    }

    @Test
    fun `swipe は steps が 0 でも move を 1 回は出す`() {
        recordTouches()
        val key = keyOf("Space")

        KeyboardDriver.swipe(view, key, dxPx = -40f, dyPx = 20f, steps = 0)

        assertEquals(3, events.size) // DOWN + MOVE×1 + UP
        assertEquals(MotionEvent.ACTION_MOVE, events[1].actionMasked)
        assertEquals(key.centerX - 40f, events[1].xs.single(), 1e-3f)
        assertEquals(key.centerY + 20f, events[1].ys.single(), 1e-3f)
    }

    @Test
    fun `rollover は 2 本指の down pointer_down pointer_up up を合成する`() {
        recordTouches()
        val first = keyOf("h")
        val second = keyOf("j")

        KeyboardDriver.rollover(view, first, second)

        assertEquals(4, events.size)

        // 1 本目 DOWN（id=0）
        assertEquals(MotionEvent.ACTION_DOWN, events[0].actionMasked)
        assertEquals(listOf(0), events[0].ids)
        assertEquals(first.centerX, events[0].xs.single(), 1e-3f)
        assertEquals(first.centerY, events[0].ys.single(), 1e-3f)

        // 2 本目 POINTER_DOWN（id=1, index=1）
        assertEquals(MotionEvent.ACTION_POINTER_DOWN, events[1].actionMasked)
        assertEquals(
            1,
            (events[1].action and MotionEvent.ACTION_POINTER_INDEX_MASK) shr
                MotionEvent.ACTION_POINTER_INDEX_SHIFT,
        )
        assertEquals(listOf(0, 1), events[1].ids)
        assertEquals(second.centerX, events[1].xs[1], 1e-3f)
        assertEquals(second.centerY, events[1].ys[1], 1e-3f)

        // 1 本目 POINTER_UP（id=0, index=0）の後も 2 本目は乗っている
        assertEquals(MotionEvent.ACTION_POINTER_UP, events[2].actionMasked)
        assertEquals(
            0,
            (events[2].action and MotionEvent.ACTION_POINTER_INDEX_MASK) shr
                MotionEvent.ACTION_POINTER_INDEX_SHIFT,
        )
        assertEquals(listOf(0, 1), events[2].ids)

        // 最後の 1 本 UP（id=1）
        assertEquals(MotionEvent.ACTION_UP, events[3].actionMasked)
        assertEquals(listOf(1), events[3].ids)
        assertEquals(second.centerX, events[3].xs.single(), 1e-3f)
        assertEquals(second.centerY, events[3].ys.single(), 1e-3f)
    }

    // ------------------------------------------------------------------
    // 3. tests/ui/11〜14 のステップ構造
    // ------------------------------------------------------------------

    private val cases = listOf(
        "11_alphabet_direct_input.json",
        "12_alphabet_shift_capslock.json",
        "13_alphabet_symbols_pages.json",
        "14_alphabet_double_space_and_gestures.json",
        "17_last_char_delete.json",
        "18_dvorak_layout.json",
    )

    /** `tests/ui` をリポジトリ内から探す（Gradle の作業ディレクトリに依存しない）。 */
    private fun caseFile(name: String): File {
        var dir: File? = File(".").canonicalFile
        repeat(6) {
            val candidate = File(dir, "tests/ui/$name")
            if (candidate.isFile) return candidate
            dir = dir?.parentFile
        }
        throw IllegalStateException("tests/ui/$name が見つかりません")
    }

    @Test
    fun `ui ケース 11 から 14 と 17 18 は有効な json`() {
        for (name in cases) {
            val file = caseFile(name)
            assertTrue("$name が空です", file.readText().isNotBlank())
            val parsed = JsonParser.parse(file.readText())
            val case = parsed as? Json.Obj
                ?: throw AssertionError("$name のルートがオブジェクトではありません")
            assertTrue("$name に name がありません", (case.string("name") ?: "").isNotBlank())
            val steps = case.arr("steps") ?: throw AssertionError("$name に steps がありません")
            assertTrue("$name の steps が空です", steps.items.isNotEmpty())
        }
    }

    @Test
    fun `ui ケース 11 から 14 と 17 18 のステップは case runner が解釈できる`() {
        for (name in cases) {
            val case = JsonParser.parse(caseFile(name).readText()) as Json.Obj

            // デバッグ API の代わりに、常に空の状態を返す偽の実行器を使う。
            // 期待値の一致は端末でしか判定できないので、ここでは
            // 「解釈できないステップ（field == "step"）が無いこと」だけを見る。
            val interpreted = ArrayList<String>()
            val runner = CaseRunner { tool, args ->
                interpreted += tool
                json(
                    "state" to json(
                        "ime" to json(
                            "state" to "IDLE",
                            "reading" to "",
                            "mode" to "ALPHABET",
                            "shift" to false,
                            "segment" to json("active" to false),
                            "editor" to json("text" to ""),
                        ),
                    ),
                    "action" to args,
                )
            }

            val result = runner.run(case)
            val failures = result.arr("failures")?.items ?: emptyList()
            val badSteps = failures.filter { (it as? Json.Obj)?.string("field") == "step" }
            assertTrue(
                "$name に解釈できないステップがあります: ${badSteps.map { it.encode() }}",
                badSteps.isEmpty(),
            )
            assertTrue("$name でステップが実行されていません", interpreted.isNotEmpty())
        }
    }
}
