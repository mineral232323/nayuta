package com.nayuta.ime.keyboard

import android.graphics.RectF
import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.nayuta.ime.NayutaSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * Wave 0 で確定させた共通契約（型・既定値・設定キー・文脈抽出）の回帰テスト。
 *
 * ここが壊れると Wave 1 の並列タスクが全てビルドできなくなるので、
 * 「他タスクが前提にしている値」だけを検証する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class Wave0ContractTest {

    @Before
    fun setUp() {
        NayutaSettings.init(RuntimeEnvironment.getApplication())
    }

    // ---- KeyboardLayout の契約 ----

    @Test
    fun `flick key の長押し情報は既定で空`() {
        val key = FlickKey(label = "a")
        assertEquals("a", key.center)
        assertNull(key.longPressHint)
        assertTrue(key.longPressPopup.isEmpty())

        val withPopup = FlickKey(
            label = "a",
            longPressHint = "1",
            longPressPopup = listOf("1", "!", "?"),
        )
        assertEquals("1", withPopup.longPressHint)
        assertEquals(listOf("1", "!", "?"), withPopup.longPressPopup)
    }

    @Test
    fun `function key の見た目とスワイプ既定値`() {
        val key = FunctionKey(label = "abc", action = KeyAction.ENTER)
        assertEquals(KeyVisualStyle.FUNCTION, key.visualStyle)
        assertFalse(key.supportsHorizontalSwipe)
        assertFalse(key.supportsSwipeDelete)

        val accent = FunctionKey(
            label = "Enter",
            action = KeyAction.ENTER,
            visualStyle = KeyVisualStyle.ACCENT,
            supportsHorizontalSwipe = true,
            supportsSwipeDelete = true,
        )
        assertEquals(KeyVisualStyle.ACCENT, accent.visualStyle)
        assertTrue(accent.supportsHorizontalSwipe)
        assertTrue(accent.supportsSwipeDelete)
    }

    @Test
    fun `key action に新規種別が存在する`() {
        val names = KeyAction.entries.map { it.name }
        assertTrue(names.contains("CAPS_LOCK"))
        assertTrue(names.contains("SYMBOL_PAGE_2_TOGGLE"))
        assertTrue(names.contains("ALPHABET_LAYOUT_TOGGLE"))
    }

    @Test
    fun `layout の既定は flick オフ done`() {
        val layout = KeyboardLayout(rows = emptyList())
        assertEquals(InputBehavior.FLICK, layout.inputBehavior)
        assertEquals(ShiftState.OFF, layout.shiftState)
        assertEquals(EnterActionType.DONE, layout.enterAction)
    }

    @Test
    fun `既存かな配列は flick のまま`() {
        val kana = KeyboardLayouts.forMode(KeyboardMode.KANA)
        assertEquals(InputBehavior.FLICK, kana.inputBehavior)
    }

    // ---- KeyboardMode ----

    @Test
    fun `直接入力モードの判定`() {
        assertTrue(KeyboardMode.ALPHABET.isDirectInput)
        assertTrue(KeyboardMode.SYMBOL.isDirectInput)
        assertTrue(KeyboardMode.SYMBOL_2.isDirectInput)
        // 数字テンキーも未確定読みを積まない（数値入力欄での二重入力を避ける。#35）
        assertTrue(KeyboardMode.NUMBER.isDirectInput)
        // かなだけは日本語の読みを積むので直接入力ではない
        assertFalse(KeyboardMode.KANA.isDirectInput)
    }

    @Test
    fun `モード切替は記号 2 ページ目から英字へ戻る`() {
        assertEquals(KeyboardMode.ALPHABET, KeyboardMode.KANA.toggled())
        assertEquals(KeyboardMode.KANA, KeyboardMode.ALPHABET.toggled())
        assertEquals(KeyboardMode.KANA, KeyboardMode.NUMBER.toggled())
        assertEquals(KeyboardMode.ALPHABET, KeyboardMode.SYMBOL.toggled())
        assertEquals(KeyboardMode.ALPHABET, KeyboardMode.SYMBOL_2.toggled())
    }

    // ---- EditorContext ----

    @Test
    fun `editor info が null なら既定値`() {
        assertEquals(EditorContext(), EditorContext.from(null))
    }

    @Test
    fun `通常のテキスト欄は自動大文字化フラグを拾う`() {
        val info = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_ACTION_NONE
        }
        val context = EditorContext.from(info)
        assertEquals(EditorFieldKind.TEXT, context.fieldKind)
        assertEquals(EnterActionType.NEWLINE, context.enterAction)
        assertEquals(InputType.TYPE_TEXT_FLAG_CAP_SENTENCES, context.capFlags)
        assertFalse(context.privateOrNoSuggestions)
    }

    @Test
    fun `メール欄と URL 欄は予測なし`() {
        val email = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or
                InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS
        }
        assertEquals(EditorFieldKind.EMAIL, EditorContext.from(email).fieldKind)
        assertTrue(EditorContext.from(email).privateOrNoSuggestions)
        assertEquals(0, EditorContext.from(email).capFlags)

        val uri = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        }
        assertEquals(EditorFieldKind.URI, EditorContext.from(uri).fieldKind)
        assertTrue(EditorContext.from(uri).privateOrNoSuggestions)
    }

    @Test
    fun `パスワード欄は非公開扱い`() {
        val info = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or
                InputType.TYPE_TEXT_VARIATION_PASSWORD or
                // CAP フラグが付いていてもパスワードでは無視する
                InputType.TYPE_TEXT_FLAG_CAP_WORDS
        }
        val context = EditorContext.from(info)
        assertEquals(EditorFieldKind.PASSWORD, context.fieldKind)
        assertTrue(context.privateOrNoSuggestions)
        assertEquals(0, context.capFlags)
    }

    @Test
    fun `数値欄は number 種別`() {
        val number = EditorInfo().apply { inputType = InputType.TYPE_CLASS_NUMBER }
        assertEquals(EditorFieldKind.NUMBER, EditorContext.from(number).fieldKind)

        val phone = EditorInfo().apply { inputType = InputType.TYPE_CLASS_PHONE }
        assertEquals(EditorFieldKind.NUMBER, EditorContext.from(phone).fieldKind)
    }

    @Test
    fun `ime options から enter アクションを決める`() {
        fun actionOf(options: Int): EnterActionType {
            val info = EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT
                imeOptions = options
            }
            return EditorContext.from(info).enterAction
        }
        assertEquals(EnterActionType.SEARCH, actionOf(EditorInfo.IME_ACTION_SEARCH))
        assertEquals(EnterActionType.SEND, actionOf(EditorInfo.IME_ACTION_SEND))
        assertEquals(EnterActionType.GO, actionOf(EditorInfo.IME_ACTION_GO))
        assertEquals(EnterActionType.NEXT, actionOf(EditorInfo.IME_ACTION_NEXT))
        assertEquals(EnterActionType.DONE, actionOf(EditorInfo.IME_ACTION_DONE))
        assertEquals(EnterActionType.NEWLINE, actionOf(EditorInfo.IME_ACTION_NONE))
        // NO_ENTER_ACTION が付いていればアクションを無視して改行
        assertEquals(
            EnterActionType.NEWLINE,
            actionOf(EditorInfo.IME_ACTION_DONE or EditorInfo.IME_FLAG_NO_ENTER_ACTION),
        )
    }

    @Test
    fun `複数行の欄は送信アクションより改行を優先する`() {
        // Discord 等のメッセージ欄。アプリが送信を宣言していても Enter は改行にする（#72）。
        val info = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            imeOptions = EditorInfo.IME_ACTION_SEND
        }
        val context = EditorContext.from(info)
        assertTrue(context.multiline)
        assertEquals(EnterActionType.NEWLINE, context.enterAction)

        // 単一行なら送信のまま
        val singleLine = EditorContext.from(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT
                imeOptions = EditorInfo.IME_ACTION_SEND
            },
        )
        assertFalse(singleLine.multiline)
        assertEquals(EnterActionType.SEND, singleLine.enterAction)

        // NO_ENTER_ACTION だけでも複数行として扱う
        val flagged = EditorContext.from(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT
                imeOptions = EditorInfo.IME_FLAG_NO_ENTER_ACTION
            },
        )
        assertTrue(flagged.multiline)
        assertEquals(EnterActionType.NEWLINE, flagged.enterAction)
    }

    @Test
    fun `シークレットモードのフラグで学習を止める`() {
        // Chrome のシークレットモード等はパスワード variation ではなく
        // IME_FLAG_NO_PERSONALIZED_LEARNING で「学習するな」を伝えてくる。
        val info = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT
            imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
        }
        val context = EditorContext.from(info)
        assertTrue(context.privateOrNoSuggestions)
        assertTrue(context.noPersonalizedLearning)
        // 見た目は普通のテキスト欄（自動大文字化は殺さない）
        assertEquals(EditorFieldKind.TEXT, context.fieldKind)
    }

    @Test
    fun `フラグが無ければシークレット扱いにしない`() {
        val info = EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT }
        assertFalse(EditorContext.from(info).noPersonalizedLearning)
    }

    @Test
    fun `NO_SUGGESTIONS フラグを尊重する`() {
        val info = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        }
        assertTrue(EditorContext.from(info).privateOrNoSuggestions)
    }

    // ---- ポップアップの座標計算（PopupGeometry） ----

    @Test
    fun `ポップアップはアンカー中心に中央寄せされる`() {
        val left = PopupGeometry.computePopupLeft(
            anchorCenterX = 500f,
            itemCount = 3,
            cellWidthPx = 40f,
            viewWidthPx = 1080f,
            edgePaddingPx = 8f,
        )
        assertEquals(500f - 60f, left, 1e-4f)
    }

    @Test
    fun `ポップアップは左端で丸められる`() {
        val left = PopupGeometry.computePopupLeft(
            anchorCenterX = 10f,
            itemCount = 3,
            cellWidthPx = 40f,
            viewWidthPx = 1080f,
            edgePaddingPx = 8f,
        )
        assertEquals(8f, left, 1e-4f)
    }

    @Test
    fun `ポップアップは右端で丸められる`() {
        val left = PopupGeometry.computePopupLeft(
            anchorCenterX = 1075f,
            itemCount = 3,
            cellWidthPx = 40f,
            viewWidthPx = 1080f,
            edgePaddingPx = 8f,
        )
        assertEquals(1080f - 120f - 8f, left, 1e-4f)
    }

    // ---- QwertyTouchState ----

    @Test
    fun `qwerty タッチ状態の既定値`() {
        val state = QwertyTouchState()
        assertFalse(state.isPressed)
        assertFalse(state.isPopupVisible)
        assertFalse(state.isSpaceSwiping)
        assertFalse(state.isDeleteSwiping)

        val pressed = state.copy(pressedRow = 1, pressedCol = 2, popupItems = listOf("a", "á"))
        assertTrue(pressed.isPressed)
        assertTrue(pressed.isPopupVisible)
    }

    // ---- KeyboardGeometry の観測性 ----

    @Test
    fun `geometry に長押し情報が出る`() {
        val key = FlickKey(
            label = "a",
            longPressHint = "1",
            longPressPopup = listOf("1", "!"),
        )
        val geometry = KeyGeometry.from(0, 0, key, RectF(0f, 0f, 100f, 100f))
        assertEquals("1", geometry.longPressHint)
        assertEquals(listOf("1", "!"), geometry.longPressPopup)
        assertEquals("1", geometry.toMap()["longPressHint"])
        assertEquals(listOf("1", "!"), geometry.toMap()["longPressPopup"])
    }

    @Test
    fun `長押し情報の無いキーは geometry でも空`() {
        val geometry = KeyGeometry.from(0, 0, FunctionKey("abc", KeyAction.SPACE), RectF())
        assertNull(geometry.longPressHint)
        assertTrue(geometry.longPressPopup.isEmpty())
    }

    // ---- NayutaSettings の新規キー ----

    @Test
    fun `英字 ux の設定キー名と既定値`() {
        assertEquals("auto_capitalize", NayutaSettings.KEY_AUTO_CAPITALIZE)
        assertEquals("double_space_period", NayutaSettings.KEY_DOUBLE_SPACE_PERIOD)
        assertEquals("space_swipe_cursor", NayutaSettings.KEY_SPACE_SWIPE_CURSOR)
        assertEquals("delete_swipe_word", NayutaSettings.KEY_DELETE_SWIPE_WORD)
        assertEquals("english_prediction", NayutaSettings.KEY_ENGLISH_PREDICTION)
        assertEquals("alphabet_toolbar", NayutaSettings.KEY_ALPHABET_TOOLBAR)
        assertEquals("auto_switch_input_type", NayutaSettings.KEY_AUTO_SWITCH_INPUT_TYPE)
        assertEquals("alphabet_layout", NayutaSettings.KEY_ALPHABET_LAYOUT)

        assertTrue(NayutaSettings.autoCapitalizeEnabled)
        assertTrue(NayutaSettings.doubleSpacePeriodEnabled)
        assertTrue(NayutaSettings.spaceSwipeCursorEnabled)
        assertTrue(NayutaSettings.deleteSwipeWordEnabled)
        assertTrue(NayutaSettings.englishPredictionEnabled)
        assertTrue(NayutaSettings.alphabetToolbarEnabled)
        assertTrue(NayutaSettings.autoSwitchInputTypeEnabled)
        assertEquals(0, NayutaSettings.alphabetLayoutMode)
    }
}
