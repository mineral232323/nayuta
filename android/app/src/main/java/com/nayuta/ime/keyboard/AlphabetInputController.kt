package com.nayuta.ime.keyboard

/**
 * テキスト欄の読み書き・カーソル移動の抽象ポート。
 *
 * `InputConnection` を直接叩かずに済ませることで、Robolectric すら不要な
 * 高速・決定的な単体テストを可能にする。本番では `NayutaImeService` が
 * `InputConnection` をラップして渡す。
 */
interface EditorPort {
    /** カーソル位置にテキストを確定入力する。 */
    fun commitText(text: String)

    /** カーソル直前の最大 [count] 文字を取得する。 */
    fun textBeforeCursor(count: Int): String

    /** カーソル直後の最大 [count] 文字を取得する。 */
    fun textAfterCursor(count: Int): String

    /** カーソル直前の [count] 文字を削除する。 */
    fun deleteBeforeCursor(count: Int)

    /** カーソルを左右に 1 文字動かす（負=左、正=右）。 */
    fun moveCursorHorizontal(steps: Int)
}

/**
 * 英字入力の制御が参照する設定のスナップショット。
 *
 * `SharedPreferences` を直接読まないことで、単体テストから全設定パターンを検証できる。
 */
data class AlphabetSettingsSnapshot(
    /** 文頭・ピリオド後の自動大文字化を行うか。 */
    val autoCapitalize: Boolean = true,
    /** スペース 2 回押しで「. 」を入力するか。 */
    val doubleSpacePeriod: Boolean = true,
    /** 入力欄の種類に応じてキーボードモードを自動で切り替えるか。 */
    val autoSwitchInputType: Boolean = true,
)

/** 単語削除 1 回分の結果。 */
data class DeleteWordResult(
    /** 実際に削除した文字数。 */
    val deletedChars: Int,
    /** Shift 状態が変化してレイアウト再描画が必要か。 */
    val layoutChanged: Boolean,
)

/**
 * 英字直接入力（QWERTY / 記号 / 英字 12 キー）の状態遷移とテキスト操作を閉じ込めた純粋クラス。
 *
 * 日本語変換の状態（`reading` / `segMode` / `livePreview`）とは一切共有せず、
 * Shift / CapsLock、自動大文字化、ダブルスペースピリオド、カーソル移動、単語削除、
 * `EditorInfo` 連動のモード決定だけを担当する。描画や `InputConnection` には
 * [EditorPort] 経由でしか触れないため、端末なしで全ルールを検証できる。
 */
class AlphabetInputController(
    private val port: EditorPort,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {

    /** 現在の Shift 状態。 */
    var shiftState: ShiftState = ShiftState.OFF
        private set

    /**
     * ユーザーが押した Shift か（自動大文字化による ON を含まない）。
     *
     * ローマ字入力（#58）は、これが立っているときだけ「Shift + 英字＝一時英字」の
     * 逃げ道を使う。文頭の自動大文字化で勝手に英字モードへ入らないようにするため。
     */
    val shiftIsManual: Boolean
        get() = manualShiftOn

    /**
     * 1 文字ぶんの手動 Shift を消費する。
     *
     * かな QWERTY / Dvorak のローマ字入力は [onDirectText] を通らないので、
     * 打った 1 文字で Shift を解除する処理をここへ切り出す。
     *
     * @return 状態が変化してレイアウト再描画が必要なら `true`
     */
    fun consumeManualShift(settings: AlphabetSettingsSnapshot): Boolean {
        if (!manualShiftOn) return false
        manualShiftOn = false
        autoCapSuppressed = false
        return evaluateAutoCapitalize(settings)
    }

    /** 現在の入力欄コンテキスト（`onStartInput` で更新される）。 */
    var editorContext: EditorContext = EditorContext()
        private set

    /**
     * 通常テキスト入力欄（[EditorFieldKind.TEXT]）でユーザーが最後に選んだモード。
     * パスワード欄・URL 欄へ一時移動して戻ってきたときに元のかな/英字へ自動復元する。
     */
    var lastUserTextMode: KeyboardMode = KeyboardMode.KANA
        private set

    /** 直前にスペースを確定した時刻（0 はダブルスペース判定の待機なしを表す）。 */
    private var lastSpaceTimeMs: Long = 0L

    /** ユーザーが明示的に Shift を ON にした（自動評価で潰さない）。 */
    private var manualShiftOn: Boolean = false

    /** ユーザーが明示的に Shift を OFF にした（直後の自動大文字化で勝手に再 ON しない）。 */
    private var autoCapSuppressed: Boolean = false

    /**
     * 入力欄が変わったとき（`onStartInputView`）に呼ぶ。
     *
     * [context] を取り込み、[settings] の `autoSwitchInputType` に従って推奨モードを返す。
     * 返したモードが [KeyboardMode.ALPHABET] なら自動大文字化で初期 Shift 状態を決め、
     * それ以外なら [ShiftState.OFF] に戻す。
     */
    fun onStartInput(
        context: EditorContext,
        currentMode: KeyboardMode,
        settings: AlphabetSettingsSnapshot,
    ): KeyboardMode {
        editorContext = context
        lastSpaceTimeMs = 0L
        manualShiftOn = false
        autoCapSuppressed = false

        val target = if (!settings.autoSwitchInputType) {
            currentMode
        } else {
            when (context.fieldKind) {
                EditorFieldKind.PASSWORD, EditorFieldKind.EMAIL, EditorFieldKind.URI ->
                    KeyboardMode.ALPHABET

                EditorFieldKind.NUMBER -> KeyboardMode.NUMBER
                EditorFieldKind.TEXT -> lastUserTextMode
            }
        }

        if (target == KeyboardMode.ALPHABET) {
            evaluateAutoCapitalize(settings)
        } else {
            shiftState = ShiftState.OFF
        }
        return target
    }

    /**
     * ユーザーが手動でモードを切り替えたときに呼ぶ。
     *
     * 通常テキスト欄での選択だけを [lastUserTextMode] として記憶し、
     * 英字モードへ入った場合は自動大文字化を評価する。
     */
    fun onUserModeChanged(
        newMode: KeyboardMode,
        settings: AlphabetSettingsSnapshot,
    ) {
        if (editorContext.fieldKind == EditorFieldKind.TEXT) {
            lastUserTextMode = toUserTextMode(newMode)
        }
        lastSpaceTimeMs = 0L
        manualShiftOn = false
        autoCapSuppressed = false
        if (newMode == KeyboardMode.ALPHABET) {
            evaluateAutoCapitalize(settings)
        } else {
            shiftState = ShiftState.OFF
        }
    }

    /**
     * 英字・記号・ポップアップ文字の直接入力。
     *
     * @return Shift 状態が変化してレイアウト再描画が必要なら `true`。
     */
    fun onDirectText(
        text: String,
        settings: AlphabetSettingsSnapshot,
    ): Boolean {
        port.commitText(text)
        // スペース以外の入力が来たらダブルスペース判定はやり直しになる。
        lastSpaceTimeMs = 0L

        if (!text.any { it.isLetter() }) {
            // 改行は新しい行の文頭なので、ユーザーの明示解除は引き継がない。
            if (text.contains('\n')) autoCapSuppressed = false
            // 記号・数字・空白・改行は文末判定に影響するので自動大文字化を再評価する。
            return evaluateAutoCapitalize(settings)
        }

        manualShiftOn = false
        autoCapSuppressed = false
        if (shiftState != ShiftState.ON) return false
        // CAP_CHARACTERS の欄（すべて大文字の欄）では 1 文字入力後も大文字を維持する。
        if (editorContext.capFlags and CAP_CHARACTERS_FLAG != 0) {
            return evaluateAutoCapitalize(settings)
        }
        shiftState = ShiftState.OFF
        return true
    }

    /**
     * スペースキー押下（ダブルスペースピリオド対応）。
     *
     * @return Shift 状態が変化してレイアウト再描画が必要なら `true`。
     */
    fun onDirectSpace(
        settings: AlphabetSettingsSnapshot,
    ): Boolean {
        val now = clockMs()
        val before = textBeforeCursor(2)
        val isDoubleSpace = settings.doubleSpacePeriod &&
            isAutoAssistAllowed(editorContext) &&
            lastSpaceTimeMs > 0L &&
            now - lastSpaceTimeMs <= DOUBLE_SPACE_MS &&
            before.length == 2 &&
            before[1] == ' ' &&
            isDoubleSpacePrefixChar(before[0])

        if (isDoubleSpace) {
            port.deleteBeforeCursor(1)
            port.commitText(". ")
            // 3 回目の連続スペースで「.. 」にならないよう判定を打ち切る。
            lastSpaceTimeMs = 0L
        } else {
            port.commitText(" ")
            lastSpaceTimeMs = now
        }
        // 新しい文頭へ移った可能性があるので、ユーザーの明示解除は引き継がない。
        autoCapSuppressed = false
        return evaluateAutoCapitalize(settings)
    }

    /**
     * Backspace 1 文字削除。
     *
     * @return Shift 状態が変化してレイアウト再描画が必要なら `true`。
     */
    fun onDirectDelete(
        settings: AlphabetSettingsSnapshot,
    ): Boolean {
        port.deleteBeforeCursor(1)
        lastSpaceTimeMs = 0L
        return evaluateAutoCapitalize(settings)
    }

    /**
     * Backspace 左スワイプによる単語削除（[computeWordDeleteLength] の規則に従う）。
     */
    fun onDeleteWord(
        settings: AlphabetSettingsSnapshot,
    ): DeleteWordResult {
        val before = textBeforeCursor(WORD_DELETE_LOOKBEHIND)
        lastSpaceTimeMs = 0L
        val count = computeWordDeleteLength(before)
        if (count <= 0) return DeleteWordResult(deletedChars = 0, layoutChanged = false)
        port.deleteBeforeCursor(count)
        return DeleteWordResult(
            deletedChars = count,
            layoutChanged = evaluateAutoCapitalize(settings),
        )
    }

    /**
     * スペースバー左右スワイプによるカーソル移動（負=左、正=右）。
     *
     * @return Shift 状態が変化してレイアウト再描画が必要なら `true`。
     */
    fun onSpaceSwipeCursor(
        steps: Int,
        settings: AlphabetSettingsSnapshot,
    ): Boolean {
        if (steps != 0) port.moveCursorHorizontal(steps)
        lastSpaceTimeMs = 0L
        // カーソル移動先は別の文のことがあるので、ユーザーの明示解除は引き継がない。
        autoCapSuppressed = false
        return evaluateAutoCapitalize(settings)
    }

    /** Shift 単押し。[ShiftState.OFF] → [ShiftState.ON] → [ShiftState.OFF]（CapsLock 中は解除）。 */
    fun onShiftTap(): Boolean {
        shiftState = when (shiftState) {
            ShiftState.OFF -> {
                manualShiftOn = true
                autoCapSuppressed = false
                ShiftState.ON
            }

            ShiftState.ON -> {
                // ユーザーが明示的に解除した直後に自動大文字化で再 ON させない。
                manualShiftOn = false
                autoCapSuppressed = true
                ShiftState.OFF
            }

            ShiftState.CAPS_LOCK -> {
                manualShiftOn = false
                ShiftState.OFF
            }
        }
        return true
    }

    /** Shift ダブルタップによる CapsLock のトグル。 */
    fun onCapsLockToggle(): Boolean {
        shiftState = if (shiftState == ShiftState.CAPS_LOCK) {
            ShiftState.OFF
        } else {
            manualShiftOn = false
            ShiftState.CAPS_LOCK
        }
        return true
    }

    /**
     * Enter の改行確定後に呼ぶ（改行後の自動大文字化を反映する）。
     *
     * 改行そのものは呼び出し側（`NayutaImeService`）が確定する。ここでは状態のリセットと
     * 自動大文字化の評価だけを行う。
     *
     * @return Shift 状態が変化してレイアウト再描画が必要なら `true`。
     */
    fun onAfterEnter(settings: AlphabetSettingsSnapshot): Boolean {
        lastSpaceTimeMs = 0L
        // 改行後は必ず新しい行の文頭なので、ユーザーの明示解除は引き継がない。
        autoCapSuppressed = false
        return evaluateAutoCapitalize(settings)
    }

    /**
     * テキスト欄の選択位置変化（ユーザーによる直接タップ等）に合わせて自動大文字化だけを再評価する。
     *
     * 自分の入力直後に非同期で届く `onUpdateSelection` でダブルスペース判定の時刻や
     * 手動解除状態を壊さないよう、他の状態はリセットしない。
     *
     * @return Shift 状態が変化してレイアウト再描画が必要なら `true`。
     */
    fun syncAutoCapitalize(settings: AlphabetSettingsSnapshot): Boolean =
        evaluateAutoCapitalize(settings)

    /**
     * 現在のカーソル直前の「入力中の英単語」を抽出する（Task E の予測エンジン用）。
     *
     * 例: `"Hello wor"` → `"wor"`。空白直後・記号直後、またはカーソル直後が英字
     * （単語の途中）なら `null`。
     */
    fun currentWordBeforeCursor(): String? {
        if (textAfterCursor(1).firstOrNull()?.isLetter() == true) return null
        val before = textBeforeCursor(CURRENT_WORD_LOOKBEHIND)
        var start = before.length
        while (start > 0 && isWordChar(before[start - 1])) start--
        val word = before.substring(start)
        if (word.isEmpty() || word.all { it == '\'' }) return null
        return word
    }

    /**
     * 予測候補の採用時に、カーソル直前の現在単語を [replacement] で置き換える。
     *
     * [appendSpace] が `true` でカーソル直後が空白でなければ半角スペースを 1 つ付与する。
     *
     * @return 置換を実行したら `true`（置換対象の単語が無ければ `false`）。
     */
    fun replaceCurrentWord(
        replacement: String,
        appendSpace: Boolean,
        settings: AlphabetSettingsSnapshot,
    ): Boolean {
        val current = currentWordBeforeCursor() ?: return false
        port.deleteBeforeCursor(current.length)
        val needSpace = appendSpace && textAfterCursor(1).firstOrNull()?.isWhitespace() != true
        port.commitText(if (needSpace) "$replacement " else replacement)
        lastSpaceTimeMs = 0L
        manualShiftOn = false
        autoCapSuppressed = false
        shiftState = ShiftState.OFF
        evaluateAutoCapitalize(settings)
        return true
    }

    // ---- 内部処理 ----

    /**
     * 自動大文字化を評価して [shiftState] を更新する。
     *
     * @return 状態が変化してレイアウト再描画が必要なら `true`。
     */
    private fun evaluateAutoCapitalize(settings: AlphabetSettingsSnapshot): Boolean {
        val before = shiftState
        shiftState = when {
            // CapsLock はユーザーの明示的な固定なので何も上書きしない。
            shiftState == ShiftState.CAPS_LOCK -> ShiftState.CAPS_LOCK
            // ユーザーが手動で Shift を押した直後は自動評価で潰さない。
            manualShiftOn -> ShiftState.ON
            // ユーザーが明示的に解除した直後は勝手に再 ON しない。
            autoCapSuppressed -> ShiftState.OFF
            else -> resolveAutoCapitalizeShift(
                context = editorContext,
                before = textBeforeCursor(AUTO_CAP_LOOKBEHIND),
                settings = settings,
            )
        }
        return shiftState != before
    }

    /** [EditorPort.textBeforeCursor] の例外（未接続の `InputConnection` 等）を空文字に落とす。 */
    private fun textBeforeCursor(count: Int): String =
        runCatching { port.textBeforeCursor(count) }.getOrDefault("")

    /** [EditorPort.textAfterCursor] の例外を空文字に落とす。 */
    private fun textAfterCursor(count: Int): String =
        runCatching { port.textAfterCursor(count) }.getOrDefault("")

    private fun toUserTextMode(mode: KeyboardMode): KeyboardMode = when (mode) {
        // 数字テンキーはかなモードから入るので、戻り先はかな。
        KeyboardMode.KANA, KeyboardMode.NUMBER -> KeyboardMode.KANA
        // 記号ページのまま終わっていても英字へ戻す。
        KeyboardMode.ALPHABET, KeyboardMode.SYMBOL, KeyboardMode.SYMBOL_2 -> KeyboardMode.ALPHABET
    }

    companion object {
        /** ダブルスペースピリオドが成立する 2 回目スペースの最大間隔（ミリ秒）。 */
        const val DOUBLE_SPACE_MS = 500L

        /** 文頭判定で見るカーソル直前の文字数。 */
        const val AUTO_CAP_LOOKBEHIND = 32

        /** 現在単語の抽出で見るカーソル直前の文字数。 */
        const val CURRENT_WORD_LOOKBEHIND = 48

        /** 単語削除で見るカーソル直前の文字数。 */
        const val WORD_DELETE_LOOKBEHIND = 64

        /** `InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS` と同値（単体テストから android 非依存で参照するため）。 */
        const val CAP_CHARACTERS_FLAG = 0x00001000

        /** `InputType.TYPE_TEXT_FLAG_CAP_WORDS` と同値。 */
        const val CAP_WORDS_FLAG = 0x00002000

        /** `InputType.TYPE_TEXT_FLAG_CAP_SENTENCES` と同値。 */
        const val CAP_SENTENCES_FLAG = 0x00004000

        /**
         * 自動大文字化・予測・ダブルスペースピリオドを使ってよい入力欄か。
         *
         * パスワード・メール・URL・数値欄では、たとえ入力欄の先頭でも勝手に大文字へ
         * 変えてはいけない（最悪の UX になる）ので常に `false` を返す。
         */
        fun isAutoAssistAllowed(context: EditorContext): Boolean =
            context.fieldKind == EditorFieldKind.TEXT && !context.privateOrNoSuggestions

        /**
         * カーソル直前の [before] と入力欄コンテキストから、あるべき Shift 状態を求める純粋関数。
         *
         * これは [AlphabetInputController] の自動大文字化の本体で、CapsLock・手動 Shift・
         * ユーザーの明示解除といった上位状態を考慮しない「素の判定」を返す。
         */
        fun resolveAutoCapitalizeShift(
            context: EditorContext,
            before: String,
            settings: AlphabetSettingsSnapshot,
        ): ShiftState {
            // パスワード・URL・メール・数値欄は絶対に対象外。
            if (!isAutoAssistAllowed(context)) return ShiftState.OFF
            if (!settings.autoCapitalize) return ShiftState.OFF

            if (context.capFlags and CAP_CHARACTERS_FLAG != 0) return ShiftState.ON
            if (context.capFlags and CAP_WORDS_FLAG != 0 &&
                (before.isEmpty() || before.last().isWhitespace())
            ) {
                return ShiftState.ON
            }
            return if (isSentenceStart(before)) ShiftState.ON else ShiftState.OFF
        }

        /**
         * [before] の末尾が「文の開始位置」か。
         *
         * 入力欄の先頭・改行直後・`. ` / `! ` / `? `（スペースを打った後）の直後を文頭とみなす。
         * ただし `..` の途中や URL・小数点の誤爆を避けるため、`.` の直前が
         * 英数字か閉じ括弧のときだけ文末として扱う。
         */
        fun isSentenceStart(before: String): Boolean {
            if (before.isEmpty()) return true
            if (before.last() == '\n') return true
            // 末尾の半角スペースだけを無視して文末記号を探す。
            val trimmed = before.trimEnd(' ')
            if (trimmed.isEmpty()) return true
            // 文末記号の直後は、スペースを打ってから初めて次の文の先頭とみなす。
            // スペース無しで大文字化すると "example." の続きが "example.Com" になる。
            val hasTrailingSpace = trimmed.length < before.length
            return when (trimmed.last()) {
                '\n' -> true
                '!', '?' -> hasTrailingSpace
                '.' -> {
                    if (!hasTrailingSpace) return false
                    val prev = trimmed.getOrNull(trimmed.length - 2) ?: return true
                    prev.isLetterOrDigit() || prev == ')' || prev == ']' ||
                        prev == '"' || prev == '\''
                }

                else -> false
            }
        }

        /**
         * 単語単位削除で消す文字数を求める純粋関数。
         *
         * 末尾から先頭方向へスキャンし、改行は 1 文字だけ、語の前の空白は語と一緒に、
         * 英数字・アンダースコア・アポストロフィは 1 語として、それ以外の記号は
         * 同じ記号群として数える。
         */
        fun computeWordDeleteLength(before: String): Int {
            if (before.isEmpty()) return 0
            var index = before.length
            // 改行は 1 行まるごと誤消去しないよう 1 文字だけ消す。
            if (before[index - 1] == '\n') return 1

            // 語の後ろに続く空白・タブは語と一緒に消す。
            while (index > 0 && (before[index - 1] == ' ' || before[index - 1] == '\t')) index--
            val spaces = before.length - index
            if (index == 0) return spaces

            val tail = before[index - 1]
            if (isWordDeleteChar(tail)) {
                // 英数字・アンダースコア・アポストロフィの連続は 1 語として消す。
                while (index > 0 && isWordDeleteChar(before[index - 1])) index--
            } else {
                // 記号群は同じ塊として消す（改行・空白では止まる）。
                while (index > 0) {
                    val c = before[index - 1]
                    if (c == '\n' || c == ' ' || c == '\t' || isWordDeleteChar(c)) break
                    index--
                }
            }
            return before.length - index
        }

        /** 英単語を構成する文字か（英字・アポストロフィ）。 */
        private fun isWordChar(c: Char): Boolean =
            c in 'a'..'z' || c in 'A'..'Z' || c == '\''

        /** 単語削除の対象になる語構成文字か（英数字・アンダースコア・アポストロフィ）。 */
        private fun isWordDeleteChar(c: Char): Boolean =
            c.isLetterOrDigit() || c == '_' || c == '\''

        /** ダブルスペースピリオドの直前に置ける文字か（英数字・閉じ括弧・引用符）。 */
        private fun isDoubleSpacePrefixChar(c: Char): Boolean =
            c.isLetterOrDigit() || c == ')' || c == ']' || c == '"' || c == '\''
    }
}
