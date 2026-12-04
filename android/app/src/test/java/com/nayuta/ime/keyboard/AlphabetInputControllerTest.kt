package com.nayuta.ime.keyboard

import com.nayuta.ime.keyboard.AlphabetInputController.Companion.CAP_CHARACTERS_FLAG
import com.nayuta.ime.keyboard.AlphabetInputController.Companion.CAP_SENTENCES_FLAG
import com.nayuta.ime.keyboard.AlphabetInputController.Companion.CAP_WORDS_FLAG
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/**
 * [AlphabetInputController] の回帰テスト（Task D の必須ケース 1〜11）。
 *
 * `InputConnection` も Robolectric も使わず、[FakeEditorPort] と仮想時計だけで
 * Shift / CapsLock・自動大文字化・ダブルスペースピリオド・単語削除・
 * カーソル移動・`EditorInfo` 連動を決定的に検証する。
 */
class AlphabetInputControllerTest {

    /** テスト用のテキスト欄（StringBuilder + カーソル位置）。 */
    private class FakeEditorPort(
        initial: String,
        initialCursor: Int = initial.length,
    ) : EditorPort {
        private val buffer = StringBuilder(initial)
        var cursor: Int = initialCursor.coerceIn(0, initial.length)
            private set

        val text: String get() = buffer.toString()

        override fun commitText(text: String) {
            buffer.insert(cursor, text)
            cursor += text.length
        }

        override fun textBeforeCursor(count: Int): String =
            buffer.substring((cursor - count).coerceAtLeast(0), cursor)

        override fun textAfterCursor(count: Int): String =
            buffer.substring(cursor, (cursor + count).coerceAtMost(buffer.length))

        override fun deleteBeforeCursor(count: Int) {
            val from = (cursor - count).coerceAtLeast(0)
            buffer.delete(from, cursor)
            cursor = from
        }

        override fun moveCursorHorizontal(steps: Int) {
            cursor = (cursor + steps).coerceIn(0, buffer.length)
        }
    }

    /** 既定（すべて有効）の設定スナップショット。 */
    private val settings = AlphabetSettingsSnapshot()

    /** 通常テキスト欄 + 文単位の自動大文字化要求。 */
    private val textContext = EditorContext(
        fieldKind = EditorFieldKind.TEXT,
        capFlags = CAP_SENTENCES_FLAG,
    )

    private var nowMs = 1_000L
    private lateinit var port: FakeEditorPort
    private lateinit var controller: AlphabetInputController

    @Before
    fun setUp() {
        port = FakeEditorPort("")
        nowMs = 1_000L
        controller = AlphabetInputController(port) { nowMs }
    }

    private fun controllerFor(initial: String): AlphabetInputController {
        port = FakeEditorPort(initial)
        return AlphabetInputController(port) { nowMs }
    }

    /**
     * 通常テキスト欄のまま英字モードへ入り、初期 Shift 状態を評価させる。
     *
     * `EditorInfo` 連動の自動切替を切ることで「モードは変えずに英字欄へ入った」
     * 状況（= ユーザーが英字キーを選んだ直後）を再現する。
     */
    private fun enterAlphabet(
        c: AlphabetInputController = controller,
        s: AlphabetSettingsSnapshot = settings,
    ) {
        assertEquals(
            KeyboardMode.ALPHABET,
            c.onStartInput(textContext, KeyboardMode.ALPHABET, s.copy(autoSwitchInputType = false)),
        )
    }

    // ---- ケース 1: Shift / CapsLock ----

    @Test
    fun `Shift 単押しで OFF から ON へ もう一度で OFF へ戻る`() {
        assertEquals(ShiftState.OFF, controller.shiftState)

        assertTrue(controller.onShiftTap())
        assertEquals(ShiftState.ON, controller.shiftState)

        assertTrue(controller.onShiftTap())
        assertEquals(ShiftState.OFF, controller.shiftState)
    }

    @Test
    fun `Shift が ON のとき 1 文字入力すると OFF へ戻る`() {
        controller.onShiftTap()
        assertEquals(ShiftState.ON, controller.shiftState)

        assertTrue(controller.onDirectText("a", settings))
        assertEquals(ShiftState.OFF, controller.shiftState)
        assertEquals("a", port.text)
    }

    @Test
    fun `CapsLock 中は複数文字入力しても CAPS_LOCK が維持される`() {
        assertTrue(controller.onCapsLockToggle())
        assertEquals(ShiftState.CAPS_LOCK, controller.shiftState)

        controller.onDirectText("A", settings)
        controller.onDirectText("B", settings)
        controller.onDirectText("C", settings)
        assertEquals(ShiftState.CAPS_LOCK, controller.shiftState)
        assertEquals("ABC", port.text)

        assertTrue(controller.onCapsLockToggle())
        assertEquals(ShiftState.OFF, controller.shiftState)
    }

    @Test
    fun `Shift を明示的に OFF にした直後は同じ文の途中では再 ON しない`() {
        port = FakeEditorPort("Hello. ")
        controller = AlphabetInputController(port) { nowMs }

        controller.onDirectText("x", settings)
        controller.onShiftTap() // ON
        controller.onShiftTap() // ユーザーが明示的に OFF
        assertEquals(ShiftState.OFF, controller.shiftState)

        // 同じ文の途中（単語の内側）へカーソルを戻しても文頭ではないので OFF のまま。
        controller.onSpaceSwipeCursor(-3, settings)
        assertEquals(ShiftState.OFF, controller.shiftState)
    }

    @Test
    fun `手動 Shift OFF の後でも改行後の新しい文頭では自動大文字化が ON になる`() {
        enterAlphabet()
        assertEquals(ShiftState.ON, controller.shiftState)

        // 文頭でユーザーが明示的に Shift を解除する。
        controller.onShiftTap()
        assertEquals(ShiftState.OFF, controller.shiftState)

        assertTrue(controller.onDirectText("\n", settings))
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    @Test
    fun `手動 Shift OFF の後でも onAfterEnter の改行後は自動大文字化が ON になる`() {
        enterAlphabet()
        controller.onShiftTap()
        assertEquals(ShiftState.OFF, controller.shiftState)

        // 改行そのものは呼び出し側（Service）が確定する。
        controller.onDirectText("A", settings)
        controller.onShiftTap() // ON
        controller.onShiftTap() // 明示的に OFF
        assertEquals(ShiftState.OFF, controller.shiftState)

        port.commitText("\n")
        assertTrue(controller.onAfterEnter(settings))
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    @Test
    fun `手動 Shift OFF の後でも文末記号の後のスペースで自動大文字化が ON になる`() {
        val c = controllerFor("Hello.")
        enterAlphabet(c)
        assertEquals(ShiftState.OFF, c.shiftState)

        c.onShiftTap() // ON
        c.onShiftTap() // 明示的に OFF
        assertEquals(ShiftState.OFF, c.shiftState)

        assertTrue(c.onDirectSpace(settings))
        assertEquals("Hello. ", port.text)
        assertEquals(ShiftState.ON, c.shiftState)
    }

    @Test
    fun `手動 Shift OFF の後でもカーソル移動で文頭へ戻れば自動大文字化が ON になる`() {
        val c = controllerFor("Hello. world")
        enterAlphabet(c)
        c.onShiftTap() // ON
        c.onShiftTap() // 明示的に OFF
        assertEquals(ShiftState.OFF, c.shiftState)

        // "Hello. " の直後（= 2 文目の文頭）へ戻す。
        assertTrue(c.onSpaceSwipeCursor(-5, settings))
        assertEquals(7, port.cursor)
        assertEquals(ShiftState.ON, c.shiftState)
    }

    // ---- ケース 2: 文頭・改行後・文末記号の後の自動大文字化 ----

    @Test
    fun `入力欄の先頭では自動大文字化で Shift が ON になる`() {
        enterAlphabet()
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    @Test
    fun `改行後は自動大文字化で Shift が ON になる`() {
        enterAlphabet()
        controller.onDirectText("Hello", settings)
        assertEquals(ShiftState.OFF, controller.shiftState)

        assertTrue(controller.onDirectText("\n", settings))
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    @Test
    fun `ピリオドとスペースの後は自動大文字化で Shift が ON になる`() {
        enterAlphabet()
        controller.onDirectText("Hello", settings)

        // スペース無しの "." 直後はまだ文頭ではない（"example.Com" の誤爆防止）。
        controller.onDirectText(".", settings)
        assertEquals(ShiftState.OFF, controller.shiftState)

        controller.onDirectText("H", settings)
        assertEquals(ShiftState.OFF, controller.shiftState)
        controller.onDirectText("i.", settings)
        controller.onDirectSpace(settings)
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    @Test
    fun `感嘆符と疑問符の後ろのスペースでも自動大文字化で Shift が ON になる`() {
        for (sentence in listOf("Really!", "Really?")) {
            val c = controllerFor("")
            enterAlphabet(c)
            c.onDirectText(sentence, settings)
            assertEquals("$sentence の直後は OFF", ShiftState.OFF, c.shiftState)
            c.onDirectSpace(settings)
            assertEquals("$sentence の後ろのスペースで ON", ShiftState.ON, c.shiftState)
        }
    }

    @Test
    fun `文末記号の直後にスペースが無ければ自動大文字化しない`() {
        // スペース無しの "example." で大文字化すると "example.Com" になってしまう。
        for (ended in listOf("example.", "hello!", "what?")) {
            val withoutSpace = controllerFor("")
            enterAlphabet(withoutSpace)
            withoutSpace.onDirectText(ended, settings)
            assertEquals("$ended の直後（スペース無し）は OFF", ShiftState.OFF, withoutSpace.shiftState)

            // 続けて "com" を打っても大文字化されない（"example.Com" にならない）。
            withoutSpace.onDirectText("com", settings)
            assertEquals("${ended}com", port.text)
            assertEquals(ShiftState.OFF, withoutSpace.shiftState)

            // スペースを打って初めて次の文の先頭になる。
            val spaced = controllerFor("")
            enterAlphabet(spaced)
            spaced.onDirectText(ended, settings)
            spaced.onDirectSpace(settings)
            assertEquals("$ended とスペースの後は ON", ShiftState.ON, spaced.shiftState)
        }
    }

    @Test
    fun `スペース無しの文末記号の後に入力欄を開いても自動大文字化しない`() {
        for (ended in listOf("example.", "hello!", "what?")) {
            val c = controllerFor(ended)
            enterAlphabet(c)
            assertEquals("$ended は文頭ではない", ShiftState.OFF, c.shiftState)

            val spaced = controllerFor("$ended ")
            enterAlphabet(spaced)
            assertEquals("$ended  は文頭", ShiftState.ON, spaced.shiftState)
        }
    }

    @Test
    fun `CAP_WORDS の欄では単語の区切りで Shift が ON になる`() {
        val wordsContext = EditorContext(fieldKind = EditorFieldKind.TEXT, capFlags = CAP_WORDS_FLAG)
        controller.onStartInput(wordsContext, KeyboardMode.ALPHABET, settings.copy(autoSwitchInputType = false))
        assertEquals(ShiftState.ON, controller.shiftState)

        controller.onDirectText("Hello", settings)
        assertEquals(ShiftState.OFF, controller.shiftState)

        controller.onDirectSpace(settings)
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    @Test
    fun `連続ピリオドでは自動大文字化しない`() {
        // 文末記号 + スペースは文頭、".. " や読点は文頭ではない。
        assertTrue(AlphabetInputController.isSentenceStart("Hello. "))
        assertTrue(AlphabetInputController.isSentenceStart("Really? "))
        assertFalse(AlphabetInputController.isSentenceStart("Hello.. "))
        assertFalse(AlphabetInputController.isSentenceStart("Hello, "))

        val c = controllerFor("Hello.. ")
        enterAlphabet(c)
        assertEquals(ShiftState.OFF, c.shiftState)
    }

    @Test
    fun `CAP_CHARACTERS の欄では 1 文字入力後も Shift が ON のまま`() {
        val charsContext = EditorContext(fieldKind = EditorFieldKind.TEXT, capFlags = CAP_CHARACTERS_FLAG)
        controller.onStartInput(charsContext, KeyboardMode.ALPHABET, settings.copy(autoSwitchInputType = false))
        assertEquals(ShiftState.ON, controller.shiftState)

        controller.onDirectText("A", settings)
        assertEquals(ShiftState.ON, controller.shiftState)
        controller.onDirectText("B", settings)
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    // ---- ケース 3: パスワード・メール・URL 欄では絶対に自動大文字化しない ----

    @Test
    fun `パスワード メール URL 欄では文頭でも自動大文字化が OFF のまま`() {
        val kinds = listOf(EditorFieldKind.PASSWORD, EditorFieldKind.EMAIL, EditorFieldKind.URI)
        for (kind in kinds) {
            for (capFlags in listOf(0, CAP_SENTENCES_FLAG, CAP_WORDS_FLAG, CAP_CHARACTERS_FLAG)) {
                val c = controllerFor("")
                val context = EditorContext(fieldKind = kind, capFlags = capFlags)
                assertEquals(
                    "$kind(capFlags=$capFlags) は ALPHABET へ自動切替",
                    KeyboardMode.ALPHABET,
                    c.onStartInput(context, KeyboardMode.KANA, settings),
                )
                assertEquals("$kind(capFlags=$capFlags) は文頭でも OFF", ShiftState.OFF, c.shiftState)

                // 文末記号 + スペースでも大文字化しない。
                c.onDirectText("hello.", settings)
                c.onDirectSpace(settings)
                assertEquals("$kind は文末でも OFF", ShiftState.OFF, c.shiftState)

                // 予測・NO_SUGGESTIONS の欄も同様。
                val private = EditorContext(fieldKind = EditorFieldKind.TEXT, privateOrNoSuggestions = true)
                val p = controllerFor("")
                p.onStartInput(private, KeyboardMode.ALPHABET, settings)
                assertEquals("privateOrNoSuggestions は文頭でも OFF", ShiftState.OFF, p.shiftState)
            }
        }
    }

    @Test
    fun `数値欄でも自動大文字化しない`() {
        val c = controllerFor("")
        c.onStartInput(
            EditorContext(fieldKind = EditorFieldKind.NUMBER, capFlags = CAP_CHARACTERS_FLAG),
            KeyboardMode.NUMBER,
            settings,
        )
        assertEquals(ShiftState.OFF, c.shiftState)
    }

    // ---- ケース 4: 設定で自動大文字化を無効化 ----

    @Test
    fun `autoCapitalize が false なら文頭でも OFF`() {
        val off = settings.copy(autoCapitalize = false)
        controller.onStartInput(textContext, KeyboardMode.ALPHABET, settings = off)
        assertEquals(ShiftState.OFF, controller.shiftState)

        controller.onDirectText("Hello.", settings = off)
        controller.onDirectSpace(settings = off)
        assertEquals("設定 OFF なら文末でも OFF", ShiftState.OFF, controller.shiftState)
    }

    @Test
    fun `autoCapitalize が false でも手動で押した Shift は維持される`() {
        val off = settings.copy(autoCapitalize = false)
        controller.onStartInput(textContext, KeyboardMode.ALPHABET, settings = off)
        controller.onShiftTap()
        assertEquals(ShiftState.ON, controller.shiftState)

        controller.onSpaceSwipeCursor(-1, settings = off)
        assertEquals(ShiftState.ON, controller.shiftState)
    }

    // ---- ケース 5・6: ダブルスペースでピリオド ----

    @Test
    fun `300ms 以内の 2 回目のスペースでピリオドとスペースが入り Shift が ON になる`() {
        val c = controllerFor("hello")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)

        c.onDirectSpace(settings)
        assertEquals("hello ", port.text)

        nowMs += 300
        c.onDirectSpace(settings)
        assertEquals("hello. ", port.text)
        assertEquals(ShiftState.ON, c.shiftState)
    }

    @Test
    fun `3 回目のスペースでは hello ドット ドットにならず スペースが足されるだけ`() {
        val c = controllerFor("hello")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)

        c.onDirectSpace(settings)
        nowMs += 300
        c.onDirectSpace(settings)
        assertEquals("hello. ", port.text)

        nowMs += 100
        c.onDirectSpace(settings)
        assertEquals("hello.  ", port.text)
    }

    @Test
    fun `閉じ括弧の直後のダブルスペースでもピリオドが入る`() {
        val c = controllerFor("(hello)")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        c.onDirectSpace(settings)
        nowMs += 300
        c.onDirectSpace(settings)
        assertEquals("(hello). ", port.text)
    }

    @Test
    fun `スペース以外の入力が挟まるとダブルスペース判定はリセットされる`() {
        val c = controllerFor("hello")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)

        c.onDirectSpace(settings)
        nowMs += 100
        c.onDirectText("x", settings)
        nowMs += 100
        c.onDirectSpace(settings)
        assertEquals("hello x ", port.text)
    }

    // ---- ケース 7: ダブルスペースピリオドの誤爆防止 ----

    @Test
    fun `パスワード メール URL 欄ではダブルスペースピリオドが発火しない`() {
        val kinds = listOf(EditorFieldKind.PASSWORD, EditorFieldKind.EMAIL, EditorFieldKind.URI)
        for (kind in kinds) {
            val c = controllerFor("hello")
            c.onStartInput(EditorContext(fieldKind = kind), KeyboardMode.ALPHABET, settings)
            c.onDirectSpace(settings)
            nowMs += 100
            c.onDirectSpace(settings)
            assertEquals("$kind では発火しない", "hello  ", port.text)
        }
    }

    @Test
    fun `予測禁止欄と設定 OFF ではダブルスペースピリオドが発火しない`() {
        val private = controllerFor("hello")
        private.onStartInput(
            EditorContext(fieldKind = EditorFieldKind.TEXT, privateOrNoSuggestions = true),
            KeyboardMode.ALPHABET,
            settings,
        )
        private.onDirectSpace(settings)
        nowMs += 100
        private.onDirectSpace(settings)
        assertEquals("hello  ", port.text)

        val configured = controllerFor("hello")
        configured.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        configured.onDirectSpace(settings.copy(doubleSpacePeriod = false))
        nowMs += 100
        configured.onDirectSpace(settings.copy(doubleSpacePeriod = false))
        assertEquals("hello  ", port.text)
    }

    @Test
    fun `600ms 間隔のスペースではダブルスペースピリオドが発火しない`() {
        val c = controllerFor("hello")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)

        c.onDirectSpace(settings)
        nowMs += 600
        c.onDirectSpace(settings)
        assertEquals("hello  ", port.text)
    }

    @Test
    fun `直前がスペースや記号のときはダブルスペースピリオドが発火しない`() {
        val c = controllerFor("hello ,")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        c.onDirectSpace(settings)
        nowMs += 100
        c.onDirectSpace(settings)
        assertEquals("hello ,  ", port.text)
    }

    // ---- ケース 8: 単語削除 ----

    @Test
    fun `computeWordDeleteLength が各パターンで期待どおりの文字数を返す`() {
        assertEquals(0, AlphabetInputController.computeWordDeleteLength(""))
        assertEquals(5, AlphabetInputController.computeWordDeleteLength("hello world"))
        assertEquals(8, AlphabetInputController.computeWordDeleteLength("hello world   "))
        assertEquals(7, AlphabetInputController.computeWordDeleteLength("hello world  "))
        assertEquals(5, AlphabetInputController.computeWordDeleteLength("don't"))
        assertEquals(7, AlphabetInputController.computeWordDeleteLength("foo_bar"))
        assertEquals(2, AlphabetInputController.computeWordDeleteLength("hello, "))
        assertEquals(1, AlphabetInputController.computeWordDeleteLength("line1\n"))
        assertEquals(3, AlphabetInputController.computeWordDeleteLength("   "))
        assertEquals(2, AlphabetInputController.computeWordDeleteLength("!!"))
    }

    @Test
    fun `onDeleteWord が単語を 1 つ消して自動大文字化を再評価する`() {
        val c = controllerFor("hello world")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)

        val result = c.onDeleteWord(settings)
        assertEquals(5, result.deletedChars)
        assertEquals("hello ", port.text)
        // "hello " の末尾は空白だが文末記号ではないので Shift は OFF。
        assertEquals(ShiftState.OFF, c.shiftState)
        assertFalse(result.layoutChanged)
    }

    @Test
    fun `onDeleteWord が文末まで消したら Shift が ON になる`() {
        val c = controllerFor("hello")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        c.onDirectText("X", settings)
        assertEquals(ShiftState.OFF, c.shiftState)

        val result = c.onDeleteWord(settings)
        assertEquals(6, result.deletedChars)
        assertEquals("", port.text)
        assertEquals(ShiftState.ON, c.shiftState)
        assertTrue(result.layoutChanged)
    }

    @Test
    fun `onDeleteWord は空欄では何もしない`() {
        val result = controller.onDeleteWord(settings)
        assertEquals(0, result.deletedChars)
        assertFalse(result.layoutChanged)
    }

    @Test
    fun `onDirectDelete は 1 文字だけ消す`() {
        val c = controllerFor("abc")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        c.onDirectDelete(settings)
        assertEquals("ab", port.text)
    }

    // ---- ケース 9: スペースバー左右スワイプのカーソル移動 ----

    @Test
    fun `onSpaceSwipeCursor が指定文字数だけカーソルを動かす`() {
        val c = controllerFor("hello world")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)

        c.onSpaceSwipeCursor(-3, settings)
        assertEquals(8, port.cursor)

        c.onSpaceSwipeCursor(2, settings)
        assertEquals(10, port.cursor)
    }

    @Test
    fun `onSpaceSwipeCursor で文頭へ戻ると自動大文字化が再評価される`() {
        val c = controllerFor("hello world")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        c.onDirectText("X", settings)
        assertEquals(ShiftState.OFF, c.shiftState)

        // 末尾から文頭まで戻ると Shift が ON になる。
        assertTrue(c.onSpaceSwipeCursor(-12, settings))
        assertEquals(0, port.cursor)
        assertEquals(ShiftState.ON, c.shiftState)

        // 文中へ戻すと OFF に戻る。
        assertTrue(c.onSpaceSwipeCursor(3, settings))
        assertEquals(ShiftState.OFF, c.shiftState)
    }

    // ---- ケース 10: EditorInfo 連動の自動モード切替 ----

    @Test
    fun `通常欄からパスワード欄へ移り通常欄へ戻ると元のモードに復元される`() {
        // 通常欄でかなを使っていた。
        assertEquals(
            KeyboardMode.KANA,
            controller.onStartInput(textContext, KeyboardMode.KANA, settings),
        )
        assertEquals(KeyboardMode.KANA, controller.lastUserTextMode)

        // パスワード欄では自動で英字へ。
        assertEquals(
            KeyboardMode.ALPHABET,
            controller.onStartInput(EditorContext(fieldKind = EditorFieldKind.PASSWORD), KeyboardMode.KANA, settings),
        )
        assertEquals("パスワード欄でも lastUserTextMode は汚さない", KeyboardMode.KANA, controller.lastUserTextMode)

        // 通常欄へ戻るとかなへ復元。
        assertEquals(
            KeyboardMode.KANA,
            controller.onStartInput(textContext, KeyboardMode.ALPHABET, settings),
        )
    }

    @Test
    fun `通常欄で英字を選んでいれば戻ったときも英字に復元される`() {
        controller.onStartInput(textContext, KeyboardMode.KANA, settings)
        controller.onUserModeChanged(KeyboardMode.ALPHABET, settings)
        assertEquals(KeyboardMode.ALPHABET, controller.lastUserTextMode)

        assertEquals(
            KeyboardMode.ALPHABET,
            controller.onStartInput(EditorContext(fieldKind = EditorFieldKind.URI), KeyboardMode.KANA, settings),
        )
        assertEquals(
            KeyboardMode.ALPHABET,
            controller.onStartInput(textContext, KeyboardMode.KANA, settings),
        )
    }

    @Test
    fun `記号ページのまま終わっていても通常欄へ戻ると英字に戻る`() {
        controller.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        controller.onUserModeChanged(KeyboardMode.SYMBOL_2, settings)
        assertEquals(KeyboardMode.ALPHABET, controller.lastUserTextMode)
    }

    @Test
    fun `数値欄は NUMBER へ切り替えられ Shift は OFF に戻る`() {
        enterAlphabet()
        assertEquals(ShiftState.ON, controller.shiftState)

        assertEquals(
            KeyboardMode.NUMBER,
            controller.onStartInput(EditorContext(fieldKind = EditorFieldKind.NUMBER), KeyboardMode.ALPHABET, settings),
        )
        assertEquals(ShiftState.OFF, controller.shiftState)
    }

    @Test
    fun `autoSwitchInputType が false ならモードを変えない`() {
        val fixed = settings.copy(autoSwitchInputType = false)
        assertEquals(
            KeyboardMode.KANA,
            controller.onStartInput(EditorContext(fieldKind = EditorFieldKind.PASSWORD), KeyboardMode.KANA, fixed),
        )
    }

    @Test
    fun `onAfterEnter は改行後の自動大文字化を反映する`() {
        val c = controllerFor("")
        c.onStartInput(textContext, KeyboardMode.ALPHABET, settings)
        c.onDirectText("Hello", settings)
        assertEquals(ShiftState.OFF, c.shiftState)

        c.onDirectText("\n", settings)
        c.onDirectDelete(settings)
        assertEquals("改行を消したら文頭ではない", ShiftState.OFF, c.shiftState)

        c.onDirectText("\n", settings)
        c.onAfterEnter(settings)
        assertEquals(ShiftState.ON, c.shiftState)
    }

    // ---- ケース 11: 現在単語の抽出と置換 ----

    @Test
    fun `currentWordBeforeCursor が入力中の英単語を返す`() {
        val c = controllerFor("Hello wor")
        assertEquals("wor", c.currentWordBeforeCursor())

        val quoted = controllerFor("I don't")
        assertEquals("don't", quoted.currentWordBeforeCursor())

        val blank = controllerFor("Hello ")
        assertNull(blank.currentWordBeforeCursor())

        val symbol = controllerFor("Hello, ")
        assertNull(symbol.currentWordBeforeCursor())

        val empty = controllerFor("")
        assertNull(empty.currentWordBeforeCursor())

        val onlyQuote = controllerFor("'")
        assertNull(onlyQuote.currentWordBeforeCursor())
    }

    @Test
    fun `currentWordBeforeCursor は単語の途中のカーソルでは null を返す`() {
        val port = FakeEditorPort("Hello world", initialCursor = 8)
        val c = AlphabetInputController(port) { nowMs }
        assertNull(c.currentWordBeforeCursor())
        assertFalse(c.replaceCurrentWord("hi", appendSpace = false, settings))
        assertEquals("Hello world", port.text)
    }

    @Test
    fun `replaceCurrentWord が単語を置換してスペースを付与する`() {
        val c = controllerFor("Hello wor")
        assertTrue(c.replaceCurrentWord("world", appendSpace = true, settings))
        assertEquals("Hello world ", port.text)
    }

    @Test
    fun `replaceCurrentWord はカーソル直後が空白ならスペースを重ねない`() {
        val port = FakeEditorPort("Hello wor world", initialCursor = 9)
        val c = AlphabetInputController(port) { nowMs }
        assertEquals("wor", c.currentWordBeforeCursor())

        assertTrue(c.replaceCurrentWord("world", appendSpace = true, settings))
        assertEquals("Hello world world", port.text)
    }

    @Test
    fun `replaceCurrentWord で置換できなければ何もしない`() {
        val c = controllerFor("Hello ")
        assertFalse(c.replaceCurrentWord("world", appendSpace = true, settings))
        assertEquals("Hello ", port.text)
    }

    // ---- 補助: 設定スナップショット既定値 ----

    @Test
    fun `設定スナップショットの既定値はすべて有効`() {
        val defaults = AlphabetSettingsSnapshot()
        assertTrue(defaults.autoCapitalize)
        assertTrue(defaults.doubleSpacePeriod)
        assertTrue(defaults.autoSwitchInputType)
    }
}
