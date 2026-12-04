# Task D: 直接入力制御・Shift/CapsLock・自動大文字化・ダブルスペース・ジェスチャー・EditorInfo 連動

- **前提**: Wave 0（[00-overview.md](00-overview.md)）完了後に着手する。
- **対応改善項目**: #1（直接入力制御詳細）、#5（Shift/CapsLock・自動大文字化）、#6（カーソル移動・単語削除実行）、#11（`EditorInfo` 自動モード切替）、#13（ダブルスペースでピリオド）
- **編集・新規作成対象ファイル**:
  - `android/app/src/main/java/com/nayuta/ime/keyboard/AlphabetInputController.kt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/AlphabetInputControllerTest.kt`（**新規**）
- **編集禁止**: `NayutaImeService.kt` / `FlickKeyboardView.kt` / `KeyboardLayouts.kt`

---

## 1. 解決する課題

英字・記号入力に関わる状態とルールは `NayutaImeService.kt` にベタ書きすると日本語変換（`reading` / `segMode` / `livePreview`）と混線してバグの温床になる。
そのため、英字直接入力に関する状態遷移とテキスト操作をすべて純粋 Kotlin クラス `AlphabetInputController` に集約し、単体テストで完璧に検証した上で Wave 2 で `NayutaImeService` へ接続する。

---

## 2. インターフェース設計

### 2.1 `EditorPort`（`InputConnection` への薄い抽象）

`InputConnection` を直接叩かないことで、Robolectric すら不要な高速・決定的な JUnit テストを可能にする。

```kotlin
package com.nayuta.ime.keyboard

/**
 * テキスト欄の読み書き・カーソル移動の抽象ポート。
 * 本番では NayutaImeService が InputConnection をラップして渡す。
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
```

### 2.2 `AlphabetSettingsSnapshot`（設定参照の抽象）

テストで `SharedPreferences` を触らずに全設定パターンを検証できるよう、設定読み取り用の小さなインターフェース（またはデータクラスプロバイダ）を持つ。

```kotlin
data class AlphabetSettingsSnapshot(
    val autoCapitalize: Boolean = true,
    val doubleSpacePeriod: Boolean = true,
    val autoSwitchInputType: Boolean = true,
)
```

### 2.3 `AlphabetInputController` 公開 API

```kotlin
class AlphabetInputController(
    private val port: EditorPort,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    /** 現在の Shift 状態。 */
    var shiftState: ShiftState = ShiftState.OFF
        private set

    /** 現在の入力欄コンテキスト。 */
    var editorContext: EditorContext = EditorContext()
        private set

    /**
     * 通常テキスト入力欄（EditorFieldKind.TEXT）でユーザーが最後に選んだモード。
     * パスワード欄・URL 欄へ一時移動して戻ってきたときに元のかな/英字へ自動復元する。
     */
    var lastUserTextMode: KeyboardMode = KeyboardMode.KANA
        private set

    /**
     * 入力欄が変わったとき（onStartInputView）に呼ぶ。
     * 推奨されるキーボードモードを返し、必要なら自動大文字化を初期化する。
     */
    fun onStartInput(
        context: EditorContext,
        currentMode: KeyboardMode,
        settings: AlphabetSettingsSnapshot,
    ): KeyboardMode

    /**
     * ユーザーが手動でモードを切り替えたときに呼ぶ。
     * TEXT 欄での選択を記憶し、英字モードへ入った場合は自動大文字化を評価する。
     */
    fun onUserModeChanged(
        newMode: KeyboardMode,
        settings: AlphabetSettingsSnapshot,
    )

    /**
     * 英字・記号・ポップアップ文字の直接入力。
     * 戻り値: Shift 状態が変化してレイアウト再描画が必要なら true。
     */
    fun onDirectText(
        text: String,
        settings: AlphabetSettingsSnapshot,
    ): Boolean

    /**
     * スペースキー押下（ダブルスペースピリオド対応）。
     * 戻り値: Shift 状態が変化してレイアウト再描画が必要なら true。
     */
    fun onDirectSpace(
        settings: AlphabetSettingsSnapshot,
    ): Boolean

    /**
     * Backspace 1 文字削除。
     * 戻り値: Shift 状態が変化してレイアウト再描画が必要なら true。
     */
    fun onDirectDelete(
        settings: AlphabetSettingsSnapshot,
    ): Boolean

    /**
     * Backspace 左スワイプによる単語削除。
     * 戻り値: 1 文字以上削除できたか + Shift 状態変化のペア（または Result）。
     */
    fun onDeleteWord(
        settings: AlphabetSettingsSnapshot,
    ): DeleteWordResult

    /**
     * スペースバー左右スワイプによるカーソル移動。
     * 戻り値: Shift 状態が変化してレイアウト再描画が必要なら true。
     */
    fun onSpaceSwipeCursor(
        steps: Int,
        settings: AlphabetSettingsSnapshot,
    ): Boolean

    /** Shift 単押し。戻り値: 常に true（レイアウト更新が必要）。 */
    fun onShiftTap(): Boolean

    /** Shift ダブルタップによる CapsLock トグル。戻り値: 常に true。 */
    fun onCapsLockToggle(): Boolean

    /** Enter 改行後に呼ぶ（改行後の自動大文字化を反映）。 */
    fun onAfterEnter(settings: AlphabetSettingsSnapshot): Boolean

    /**
     * 現在のカーソル直前の「入力中の英単語」を抽出する（Task E の予測エンジン用）。
     * 例: "Hello wor" -> CurrentWord(word = "wor", length = 3)
     * 空白直後や記号直後なら null。
     */
    fun currentWordBeforeCursor(): String?

    /**
     * 予測候補の採用時に、カーソル直前の現在単語を [replacement] で置き換える。
     * [appendSpace] が true の場合、カーソル直後が空白でなければ半角スペースを 1 つ付与する。
     */
    fun replaceCurrentWord(
        replacement: String,
        appendSpace: Boolean,
        settings: AlphabetSettingsSnapshot,
    ): Boolean
}

data class DeleteWordResult(
    val deletedChars: Int,
    val layoutChanged: Boolean,
)
```

---

## 3. 各機能の詳細ルール

### 3.1 Shift / CapsLock 状態遷移（#5）

- `onShiftTap()`:
  - `OFF` → `ON`（手動 ON として扱う）
  - `ON` → `OFF`（ユーザー明示解除。直後の自動大文字化で勝手に再 ON しない）
  - `CAPS_LOCK` → `OFF`
- `onCapsLockToggle()`:
  - `OFF` / `ON` → `CAPS_LOCK`
  - `CAPS_LOCK` → `OFF`
- `onDirectText(text)`:
  - `port.commitText(text)` を実行。
  - `shiftState == ShiftState.ON` かつ `text` に英字が含まれる（または 1 文字以上の通常入力）なら、まず `shiftState = ShiftState.OFF` に戻す。
  - 続けて、もし `text` が改行やスペース等であれば自動大文字化を再評価する（例: 句点直後ではなくスペース後）。ただし通常文字入力直後は自動大文字化は発火しない（`CAP_CHARACTERS` の場合のみ維持）。

### 3.2 自動大文字化（Auto-capitalization）（#5）

`evaluateAutoCapitalize(settings)` の判定ルール：

1. `shiftState == ShiftState.CAPS_LOCK` → 変更しない（CapsLock 優先）。
2. `!settings.autoCapitalize` → `OFF`（ただしユーザーが手動で `Shift` を押した直後は維持）。
3. `editorContext.privateOrNoSuggestions` または `editorContext.fieldKind in setOf(PASSWORD, EMAIL, URI, NUMBER)` → **常に自動大文字化しない**（パスワード・URL・メールで勝手に大文字になると最悪のため）。
4. `editorContext.capFlags` と直前テキスト `before = port.textBeforeCursor(32)` による判定：
   - `(capFlags and TYPE_TEXT_FLAG_CAP_CHARACTERS) != 0` → `ON`
   - `(capFlags and TYPE_TEXT_FLAG_CAP_WORDS) != 0` かつ (`before.isEmpty()` または `before.last().isWhitespace()`) → `ON`
   - それ以外（通常の文単位、または `CAP_SENTENCES`）：
     - `before.isEmpty()`（入力欄の先頭）→ `ON`
     - `before.endsWith("\n")` → `ON`
     - `before` の末尾空白（1 文字以上の `' '`）を除いた文字が `.` / `!` / `?` のいずれか（例: `"Hello. "`, `"Really? "`）→ `ON`
     - ただし省略語や数字小数点・URL の誤爆を防ぐため、`.` の直前が空白でなく英字等であること（`..` の途中などは除外）
   - 上記に当てはまらなければ `OFF`。

> [!IMPORTANT]
> **パスワード欄・URL 欄・メール欄では自動大文字化を絶対に発火させないこと。** テストで明示的に検証する。

### 3.3 ダブルスペースでピリオド入力（#13）

`onDirectSpace(settings)` の動作：

1. `now = clockMs()`。
2. 以下の条件を**すべて**満たす場合、ダブルスペースピリオドを発火する：
   - `settings.doubleSpacePeriod == true`
   - `!editorContext.privateOrNoSuggestions`（パスワード・URL・メール欄では無効）
   - `lastSpaceTimeMs > 0L && (now - lastSpaceTimeMs) <= DOUBLE_SPACE_MS`（`DOUBLE_SPACE_MS = 500L`）
   - `before = port.textBeforeCursor(2)` が 2 文字あり、`before[1] == ' '` かつ `before[0]` が英数字または閉じ括弧（`before[0].isLetterOrDigit() || before[0] in setOf(')', ']', '"', '\'')`）である
3. 発火時の処理：
   - `port.deleteBeforeCursor(1)`（1 回目のスペースを消す）
   - `port.commitText(". ")`
   - `lastSpaceTimeMs = 0L`（3 回目連続スペースで `.. ` にしない）
   - 自動大文字化を再評価（`. ` の後なので自動で `ShiftState.ON` になる！）
4. 条件を満たさない場合：
   - `port.commitText(" ")`
   - `lastSpaceTimeMs = now`
   - 自動大文字化を再評価（直前が `.` なら `. ` になって `ShiftState.ON`）。
5. スペース以外の入力（`onDirectText` / `onDirectDelete` / `onSpaceSwipeCursor` 等）が来たら `lastSpaceTimeMs = 0L` にリセットする。

### 3.4 単語単位削除アルゴリズム（#6）

`computeWordDeleteLength(before: String): Int` を純粋関数（`internal` または `companion`）として切り出す。

ルール（末尾から先頭方向へスキャン）：
1. `before.isEmpty()` → `0`
2. 末尾に改行 `\n` があれば 1 文字だけ消す（1 行まるごと誤消去しない安全策）。
3. 末尾の連続するスペース/タブ（`' '`, `'\t'`）をスキップしてカウントに加える。
4. 残りの末尾文字種に応じて 1 塊をカウントに加える：
   - 英数字・アンダースコア・アポストロフィ（`c.isLetterOrDigit() || c == '_' || c == '\''`）→ 同じ種別が続く限り遡る（例: `"don't"`, `"foo_bar"` を 1 語として削除）。
   - それ以外の記号（句読点・括弧など）→ 同じ記号群が続く限り遡る（ただし改行・空白で止める）。
5. 合計文字数 `count` を `port.deleteBeforeCursor(count)` で削除し、自動大文字化を再評価する。

例：
- `"hello world"` → `5`（`"world"` を削除 → `"hello "`）
- `"hello world   "` → `8`（`"world   "` を削除 → `"hello "`）
- `"don't"` → `5`（`""`）
- `"hello, "` → `2`（`", "` を削除 → `"hello"`）
- `"line1\n"` → `1`（`"\n"` だけ削除）

### 3.5 `EditorInfo` に応じた自動モード切替（#11）

`onStartInput(context, currentMode, settings)`:
- `editorContext = context`
- `lastSpaceTimeMs = 0L`
- `settings.autoSwitchInputType == false` → モードを変えず `currentMode` を返す。
- `settings.autoSwitchInputType == true`:
  - `PASSWORD` / `EMAIL` / `URI` → `KeyboardMode.ALPHABET`
  - `NUMBER` → `KeyboardMode.NUMBER`
  - `TEXT` → `lastUserTextMode`（通常入力欄で最後に使っていた `KANA` または `ALPHABET` を復元。記号ページのまま終わっていた場合は `ALPHABET` に戻す）
- 返却モードが `KeyboardMode.ALPHABET` の場合は `evaluateAutoCapitalize(settings)` で初期 Shift 状態を決める。それ以外なら `shiftState = ShiftState.OFF`。

### 3.6 現在単語の抽出と置換（Task E 連携）

- `currentWordBeforeCursor()`:
  - `before = port.textBeforeCursor(48)`
  - 末尾から `c in 'a'..'z' || c in 'A'..'Z' || c == '\''` が連続する範囲を切り出す。
  - 空文字または先頭・末尾がアポストロフィのみなら `null`。
  - ただしカーソル直後の 1 文字（`port.textAfterCursor(1)`）が英字のとき（単語の途中にカーソルがあるとき）は誤置換防止のため `null` を返す。
- `replaceCurrentWord(replacement, appendSpace, settings)`:
  - `current = currentWordBeforeCursor() ?: return false`
  - `port.deleteBeforeCursor(current.length)`
  - `val needSpace = appendSpace && port.textAfterCursor(1).firstOrNull()?.isWhitespace() != true`
  - `port.commitText(if (needSpace) "$replacement " else replacement)`
  - `shiftState = ShiftState.OFF` → 自動大文字化再評価。

---

## 4. 必須単体テストケース（`AlphabetInputControllerTest.kt`）

フェイクの `FakeEditorPort`（内部に `StringBuilder` とカーソル位置を持つ）と制御可能な仮想時計を使って、以下をすべて検証する：

1. Shift 単押しで `OFF -> ON -> OFF`、1 文字入力で `ON -> OFF`、CapsLock で複数文字入力しても `CAPS_LOCK` が維持されること
2. 文頭・改行後・`". "` / `"! "` / `"? "` の後に自動大文字化で `ShiftState.ON` になること
3. `PASSWORD` / `EMAIL` / `URI` 欄では文頭であっても自動大文字化が絶対に `OFF` のままであること
4. `autoCapitalize = false` のときは文頭でも `OFF` であること
5. `"hello"` → スペース → 300ms 以内にスペース で `"hello. "` に変換され、かつ次の Shift が `ON` になること
6. 3 回目のスペースで `"hello.. "` にならず `"hello.  "` になること
7. `PASSWORD` / `URI` / `EMAIL` 欄や 600ms 間隔のスペースではダブルスペースピリオドが発火しないこと
8. `onDeleteWord` が `"hello world"`, `"hello world  "`, `"don't"`, `"foo_bar"`, `"hello, "`, `"line1\n"` の各ケースで期待どおりに削除すること
9. `onSpaceSwipeCursor(-3)` / `(+2)` でカーソルが正確に動き、移動先が文頭なら自動大文字化が再評価されること
10. `onStartInput`: 通常欄（`KANA`）→ パスワード欄（自動で `ALPHABET`）→ 通常欄（元の `KANA` に自動復元）の遷移が正しく動くこと
11. `currentWordBeforeCursor()` と `replaceCurrentWord("hello", appendSpace = true)` が単語の途中カーソルを避けつつ正しく置換・スペース付与できること
