# アルファベット画面 UX 改善 — 全体設計・並列実装ガイド

このディレクトリには、Nayuta の英字（QWERTY / 記号 / 英字 12 キー）入力 UX を抜本的に改善するための詳細設計書を格納している。
複数のエージェント（Mistral 等）が**並列に実装してもマージコンフリクトやインターフェース不整合を起こさない**よう、共通契約（Wave 0）と独立タスク（Wave 1）および統合手順（Wave 2）に分割している。

---

## 1. 対象機能一覧（全 15 項目）と担当タスク

| # | 改善項目 | 担当設計書 |
|---|---|---|
| 1 | 英字・記号モードの直接入力化（変換・ライブ変換を迂回） | [00-overview.md](00-overview.md) (Wave 0) / [04-shift-editor-gestures.md](04-shift-editor-gestures.md) |
| 2 | QWERTY フリック無効化・指ズレ許容・スライド修正 | [01-qwerty-touch-engine.md](01-qwerty-touch-engine.md) |
| 3 | マルチタッチ（ロールオーバー入力）対応 | [01-qwerty-touch-engine.md](01-qwerty-touch-engine.md) |
| 4 | ヒット判定改善（`SpacerKey` 端キー吸収・最近傍判定） | [01-qwerty-touch-engine.md](01-qwerty-touch-engine.md) |
| 5 | Shift / CapsLock（ダブルタップ固定・視覚表示・自動大文字化） | [03-qwerty-visuals.md](03-qwerty-visuals.md) / [04-shift-editor-gestures.md](04-shift-editor-gestures.md) |
| 6 | スペースバー左右スワイプカーソル移動・`⌫` 左スワイプ単語削除 | [01-qwerty-touch-engine.md](01-qwerty-touch-engine.md) / [04-shift-editor-gestures.md](04-shift-editor-gestures.md) |
| 7 | 記号 2 ページ目追加・長押し記号/数字ポップアップ入力 | [01-qwerty-touch-engine.md](01-qwerty-touch-engine.md) / [02-layouts-and-symbols.md](02-layouts-and-symbols.md) / [03-qwerty-visuals.md](03-qwerty-visuals.md) |
| 8 | 下段レイアウト刷新（スペース拡大・幅合計統一・Enter 統一） | [02-layouts-and-symbols.md](02-layouts-and-symbols.md) |
| 9 | QWERTY 専用プロポーション・配色・Enter アクセント＆アクション表示 | [03-qwerty-visuals.md](03-qwerty-visuals.md) |
| 10 | 最上段キーのポップアップ被り対策 | [03-qwerty-visuals.md](03-qwerty-visuals.md) / [05-english-toolbar-and-prediction.md](05-english-toolbar-and-prediction.md) |
| 11 | `EditorInfo.inputType` 連動（自動モード切替・メール/URL キー） | [02-layouts-and-symbols.md](02-layouts-and-symbols.md) / [04-shift-editor-gestures.md](04-shift-editor-gestures.md) / [05-english-toolbar-and-prediction.md](05-english-toolbar-and-prediction.md) |
| 12 | 上部バー活用（英字クイック記号・カーソルツールバー） | [05-english-toolbar-and-prediction.md](05-english-toolbar-and-prediction.md) |
| 13 | ダブルスペースでピリオド入力（`. `） | [04-shift-editor-gestures.md](04-shift-editor-gestures.md) |
| 14 | 英単語の予測候補・簡易スペル補完（完全オフライン） | [05-english-toolbar-and-prediction.md](05-english-toolbar-and-prediction.md) |
| 15 | 英字 12 キー（携帯配列 / フリック英字）の切替オプション | [02-layouts-and-symbols.md](02-layouts-and-symbols.md) / [06-settings-and-tests.md](06-settings-and-tests.md) |

---

## 2. 並列実行の進め方（Wave 構成）

```mermaid
flowchart TD
    W0["Wave 0: 共通契約・基盤実装（1本・先行マージ）"]
    W0 --> TA["Task A: タッチエンジン (01)"]
    W0 --> TB["Task B: 配列・記号・12キー英字 (02)"]
    W0 --> TC["Task C: 見た目・描画 (03)"]
    W0 --> TD["Task D: 入力制御・Shift・ジェスチャー (04)"]
    W0 --> TE["Task E: 上部バー・英語予測 (05)"]
    W0 --> TF["Task F: 設定UI・デバッグAPI・テスト (06)"]
    TA --> W2["Wave 2: View / Service 統合・全テスト・レビュー"]
    TB --> W2
    TC --> W2
    TD --> W2
    TE --> W2
    TF --> W2
```

### 実行ルール

1. **Wave 0 を最初に 1 エージェントで実装し、ビルド・テスト通過後にベースブランチへマージする**。
   - Wave 0 で型・定数・設定キー・Listener シグネチャ・直接入力の最小土台を確定させることで、Wave 1 の 6 エージェントが互いにブロックせず並列実行できる。
2. **Wave 1（Task A〜F）は最大 6 並列でブランチ/worktree を切って実装する**。
   - 各タスクは原則として「専有ファイル」だけを作成・編集する（下記ファイル所有権マトリクス参照）。
   - 他タスクが専有するファイルは**編集しない**（読み取り専用で参照のみ）。
3. **Wave 2 で各ブランチをマージし、`FlickKeyboardView.kt` と `NayutaImeService.kt` の結線を行う**。
   - 各モジュールが純粋クラス/独立コンポーネントとして単体テスト済みになっているため、Wave 2 の作業は薄い配線と結合テストのみになる。

---

## 3. ファイル所有権マトリクス

| ファイルパス | Wave 0 | Task A | Task B | Task C | Task D | Task E | Task F | Wave 2 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `keyboard/KeyboardLayout.kt` | **編集** | - | - | - | - | - | - | - |
| `keyboard/KeyboardGeometry.kt` | **編集** | - | - | - | - | - | - | - |
| `NayutaSettings.kt` | **編集** | - | - | - | - | - | - | - |
| `keyboard/QwertyTouchState.kt` | **新規** | 参照 | - | 参照 | - | - | - | 参照 |
| `keyboard/QwertyTouchEngine.kt` | - | **新規** | - | - | - | - | - | - |
| `keyboard/KeyHitTester.kt` | - | **新規** | - | - | - | - | - | - |
| `keyboard/KeyboardLayouts.kt` | - | - | **編集** | - | - | - | - | - |
| `keyboard/KeyboardColors.kt` | - | - | - | **編集** | - | - | - | - |
| `keyboard/KeyboardMetrics.kt` | - | - | - | **新規** | - | - | - | - |
| `keyboard/QwertyKeyRenderer.kt` | - | - | - | **新規** | - | - | - | - |
| `keyboard/AlphabetInputController.kt` | - | - | - | - | **新規** | - | - | - |
| `keyboard/EditorContext.kt` | **新規** | - | - | - | 参照 | 参照 | - | - |
| `keyboard/AlphabetToolbarView.kt` | - | - | - | - | - | **新規** | - | - |
| `converter/english/EnglishWordPredictor.kt` | - | - | - | - | - | **新規** | - | - |
| `res/raw/en_common_words.txt` | - | - | - | - | - | **新規** | - | - |
| `SettingsActivity.kt` | - | - | - | - | - | - | **編集** | - |
| `debug/DebugApi.kt`, `debug/KeyboardDriver.kt` | - | - | - | - | - | - | **編集** | - |
| `tests/ui/11_*.json`〜 | - | - | - | - | - | - | **新規** | - |
| `keyboard/FlickKeyboardView.kt` | Listener 拡張のみ | - | - | - | - | - | - | **統合** |
| `NayutaImeService.kt` | 直接入力の最小分岐 | - | - | - | - | - | - | **統合** |

> [!IMPORTANT]
> Wave 1 の各エージェントは、表で「**新規**」「**編集**」とマークされたファイル（および自身が追加する `src/test/` 配下のテストファイル）のみを変更すること。`FlickKeyboardView.kt` と `NayutaImeService.kt` は Wave 1 では触らず、Wave 2 でまとめて統合する。

---

## 4. Wave 0 詳細仕様（共通契約・基盤）

Wave 0 エージェントは以下を実装し、`bash scripts/android/build.sh testDebugUnitTest` および `bash scripts/android/build.sh lintDebug` が通る状態にする。

### 4.1 `keyboard/KeyboardLayout.kt` の拡張

既存の `FlickKey` / `FunctionKey` / `KeyboardLayout` / `KeyboardMode` に後方互換なデフォルト引数付きで以下を追加する。

```kotlin
/** キーボードの入力方式。 */
enum class InputBehavior {
    /** 12 キーフリック入力（かな・数字テンキー・英字 12 キー）。 */
    FLICK,

    /** タップ・スライド修正・マルチタッチ主体の QWERTY 入力（英字・記号）。 */
    QWERTY,
}

/** Shift キーの状態。 */
enum class ShiftState {
    OFF,
    /** 次の 1 文字だけ大文字。 */
    ON,
    /** 解除するまで連続大文字（ダブルタップ固定）。 */
    CAPS_LOCK,
}

/** Enter キーの種別（EditorInfo.imeOptions から判定）。 */
enum class EnterActionType {
    DONE,
    NEWLINE,
    SEARCH,
    SEND,
    GO,
    NEXT,
}

/** キーの視覚スタイル。 */
enum class KeyVisualStyle {
    /** 通常の文字キー。 */
    NORMAL,
    /** 補助・機能キー（グレー系）。 */
    FUNCTION,
    /** Enter 等のアクセントキー（primary 色）。 */
    ACCENT,
    /** Shift ON 等のアクティブ状態。 */
    ACTIVE,
    /** CapsLock 等のロック状態（アクティブ＋下線インジケータ）。 */
    LOCKED,
}
```

#### `FlickKey` への追加フィールド（すべてデフォルト引数付き）
```kotlin
data class FlickKey(
    override val label: String,
    val center: String = label,
    val up: String? = null,
    val right: String? = null,
    val left: String? = null,
    val down: String? = null,
    override val widthWeight: Float = 1f,
    val doubleTapText: String? = null,
    /** キー右上に小さく表示する長押しヒント（例: 数字行オフ時の "1" や "?"）。 */
    val longPressHint: String? = null,
    /** 長押し時に横並びポップアップで選択できる代替文字一覧。先頭が既定候補。 */
    val longPressPopup: List<String> = emptyList(),
) : KeySpec()
```

#### `FunctionKey` への追加フィールド（すべてデフォルト引数付き）
```kotlin
data class FunctionKey(
    override val label: String,
    val action: KeyAction,
    override val widthWeight: Float = 1f,
    val longPressAction: KeyAction? = null,
    val doubleTapAction: KeyAction? = null,
    val flickActions: Map<FlickDirection, KeyAction> = emptyMap(),
    val flickLabels: Map<FlickDirection, String> = emptyMap(),
    /** 描画時の見た目スタイル（Enter に ACCENT、Shift に ACTIVE/LOCKED 等）。 */
    val visualStyle: KeyVisualStyle = KeyVisualStyle.FUNCTION,
    /** スペースバー左右スワイプ（カーソル移動）を有効にするか。 */
    val supportsHorizontalSwipe: Boolean = false,
    /** 左スワイプでの単語削除（Backspace 用）を有効にするか。 */
    val supportsSwipeDelete: Boolean = false,
) : KeySpec()
```

#### `KeyAction` への追加
```kotlin
enum class KeyAction {
    // 既存維持:
    DELETE, CONVERT, SPACE, MODE_TOGGLE,
    CURSOR_LEFT, CURSOR_RIGHT, CURSOR_UP, CURSOR_DOWN,
    ENTER, TRANSFORM, SMALL, DAKUTEN, HANDAKUTEN,
    NUMBER_TOGGLE, KANA_TOGGLE, SHIFT, SYMBOL_TOGGLE, ALPHABET_TOGGLE,

    // 追加:
    /** Shift ダブルタップによる CapsLock トグル。 */
    CAPS_LOCK,
    /** 記号 1 ページ目 ⇄ 記号 2 ページ目。 */
    SYMBOL_PAGE_2_TOGGLE,
    /** 英字モード内での QWERTY ⇄ 12 キー英字切替（必要時）。 */
    ALPHABET_LAYOUT_TOGGLE,
}
```

#### `KeyboardLayout` への追加フィールド
```kotlin
data class KeyboardLayout(
    val rows: List<KeyboardRow>,
    val heightScale: Float = 1f,
    /** 入力方式。既定は FLICK（既存のかな・数字に影響させない）。 */
    val inputBehavior: InputBehavior = InputBehavior.FLICK,
    /** 現在の Shift 状態（描画・テスト参照用）。 */
    val shiftState: ShiftState = ShiftState.OFF,
    /** 現在の Enter アクション種別（描画・テスト参照用）。 */
    val enterAction: EnterActionType = EnterActionType.DONE,
)
```

#### `KeyboardMode` への追加
```kotlin
enum class KeyboardMode {
    KANA,
    ALPHABET,
    NUMBER,
    SYMBOL,
    /** 記号 2 ページ目（=\<）。 */
    SYMBOL_2;

    /** 直接入力（日本語の未確定読み・変換を通さない）モードか。 */
    val isDirectInput: Boolean
        get() = this == ALPHABET || this == SYMBOL || this == SYMBOL_2

    fun toggled(): KeyboardMode = when (this) {
        KANA -> ALPHABET
        ALPHABET -> KANA
        NUMBER -> KANA
        SYMBOL -> ALPHABET
        SYMBOL_2 -> ALPHABET
    }
}
```

> [!NOTE]
> `KeyboardMode.NUMBER` はかなモードから呼び出す数字テンキーであり、既存テスト（`tests/ui/07_mode_toggle.json` 等）との互換性のため `isDirectInput` は `false` のまま維持するか、必要なら個別確認する。今回の改善対象である `ALPHABET` / `SYMBOL` / `SYMBOL_2` を `isDirectInput = true` とする。

### 4.2 `keyboard/EditorContext.kt`（新規作成）

入力欄の属性（`EditorInfo`）から抽出した純粋データクラスを定義する（Android フレームワークに依存する変換関数は companion に置く）。

```kotlin
package com.nayuta.ime.keyboard

import android.text.InputType
import android.view.inputmethod.EditorInfo

/** 入力欄の用途種別。 */
enum class EditorFieldKind {
    TEXT,
    EMAIL,
    URI,
    PASSWORD,
    NUMBER,
}

/**
 * 現在の入力欄から導出した英字・レイアウト向けの文脈情報。
 */
data class EditorContext(
    val fieldKind: EditorFieldKind = EditorFieldKind.TEXT,
    val enterAction: EnterActionType = EnterActionType.DONE,
    /** 入力欄が要求する自動大文字化モード（InputType.TYPE_TEXT_FLAG_CAP_* のビットマスク）。 */
    val capFlags: Int = 0,
    /** 予測・補完や学習を禁止すべき欄か（パスワード・NO_SUGGESTIONS 等）。 */
    val privateOrNoSuggestions: Boolean = false,
) {
    companion object {
        fun from(info: EditorInfo?): EditorContext {
            if (info == null) return EditorContext()
            val inputType = info.inputType
            val clazz = inputType and InputType.TYPE_MASK_CLASS
            val variation = inputType and InputType.TYPE_MASK_VARIATION
            val flags = inputType and InputType.TYPE_MASK_FLAGS

            val isPassword = when (clazz) {
                InputType.TYPE_CLASS_TEXT -> variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
                    variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
                InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
                else -> false
            }

            val fieldKind = when {
                isPassword -> EditorFieldKind.PASSWORD
                clazz == InputType.TYPE_CLASS_NUMBER ||
                    clazz == InputType.TYPE_CLASS_PHONE ||
                    clazz == InputType.TYPE_CLASS_DATETIME -> EditorFieldKind.NUMBER
                clazz == InputType.TYPE_CLASS_TEXT && (
                    variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                        variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS
                    ) -> EditorFieldKind.EMAIL
                clazz == InputType.TYPE_CLASS_TEXT &&
                    variation == InputType.TYPE_TEXT_VARIATION_URI -> EditorFieldKind.URI
                else -> EditorFieldKind.TEXT
            }

            val imeOptions = info.imeOptions
            val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
            val action = imeOptions and EditorInfo.IME_MASK_ACTION
            val enterAction = if (noEnterAction) {
                EnterActionType.NEWLINE
            } else {
                when (action) {
                    EditorInfo.IME_ACTION_SEARCH -> EnterActionType.SEARCH
                    EditorInfo.IME_ACTION_SEND -> EnterActionType.SEND
                    EditorInfo.IME_ACTION_GO -> EnterActionType.GO
                    EditorInfo.IME_ACTION_NEXT -> EnterActionType.NEXT
                    EditorInfo.IME_ACTION_DONE -> EnterActionType.DONE
                    else -> EnterActionType.NEWLINE
                }
            }

            val capFlags = if (clazz == InputType.TYPE_CLASS_TEXT && !isPassword &&
                fieldKind == EditorFieldKind.TEXT
            ) {
                flags and (
                    InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS or
                        InputType.TYPE_TEXT_FLAG_CAP_WORDS or
                        InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
                    )
            } else {
                0
            }

            val noSuggestions = isPassword ||
                fieldKind == EditorFieldKind.URI ||
                fieldKind == EditorFieldKind.EMAIL ||
                (flags and InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS) != 0

            return EditorContext(
                fieldKind = fieldKind,
                enterAction = enterAction,
                capFlags = capFlags,
                privateOrNoSuggestions = noSuggestions,
            )
        }
    }
}
```

### 4.3 `keyboard/KeyboardGeometry.kt` の拡張

`KeyGeometry` に長押し候補とスタイル情報を追加する（デバッグ API とテストから観測できるようにする）。
- `val longPressHint: String? = null`
- `val longPressPopup: List<String> = emptyList()`
- `toMap()` にも `"longPressHint"` と `"longPressPopup"` を出力する。

### 4.4 `NayutaSettings.kt` への設定キー・プロパティ追加

すべての新規設定キーと Kotlin プロパティを Wave 0 で一括定義する（Wave 1 の全タスクが衝突せず参照できるようにする）。

| 定数名 | SharedPreferences キー | プロパティ名 | 型 | 既定値 | 説明 |
|---|---|---|---|---|---|
| `KEY_AUTO_CAPITALIZE` | `"auto_capitalize"` | `autoCapitalizeEnabled` | Boolean | `true` | 文頭・ピリオド後の自動大文字化 |
| `KEY_DOUBLE_SPACE_PERIOD` | `"double_space_period"` | `doubleSpacePeriodEnabled` | Boolean | `true` | スペース 2 回押しで `. ` 入力 |
| `KEY_SPACE_SWIPE_CURSOR` | `"space_swipe_cursor"` | `spaceSwipeCursorEnabled` | Boolean | `true` | スペースバー左右スワイプでカーソル移動 |
| `KEY_DELETE_SWIPE_WORD` | `"delete_swipe_word"` | `deleteSwipeWordEnabled` | Boolean | `true` | `⌫` 左スワイプで単語削除 |
| `KEY_ENGLISH_PREDICTION` | `"english_prediction"` | `englishPredictionEnabled` | Boolean | `true` | 英字モードの単語予測・スペル補完 |
| `KEY_ALPHABET_TOOLBAR` | `"alphabet_toolbar"` | `alphabetToolbarEnabled` | Boolean | `true` | 英字モードの上部クイックバー表示 |
| `KEY_AUTO_SWITCH_INPUT_TYPE` | `"auto_switch_input_type"` | `autoSwitchInputTypeEnabled` | Boolean | `true` | 入力欄（パスワード/URL/メール/数値）に応じた自動モード切替 |
| `KEY_ALPHABET_LAYOUT` | `"alphabet_layout"` | `alphabetLayoutMode` | Int | `0` | 英字キーボード配列（`0=QWERTY`, `1=12キーフリック`, `2=Dvorak`） |

`NayutaImeService.prefListener` でも、表示切替が必要なキー（`KEY_ALPHABET_TOOLBAR`, `KEY_ALPHABET_LAYOUT`）はレイアウト再構築、ロジック参照のみのキーは `Unit` で即時反映されるようにする。

### 4.4.5 `keyboard/QwertyTouchState.kt`（新規作成・Task A / Task C の共有契約）

Task A（タッチエンジン）と Task C（描画レンダラー）が互いに依存せず並列ビルドできるよう、両者が共有する状態スナップショットとポップアップ配置計算を Wave 0 で先に定義する。

```kotlin
package com.nayuta.ime.keyboard

/** QWERTY タッチの現在状態（描画・テスト参照用のイミュータブルなスナップショット）。 */
data class QwertyTouchState(
    val pressedRow: Int = -1,
    val pressedCol: Int = -1,
    val popupItems: List<String> = emptyList(),
    val popupSelectedIndex: Int = 0,
    val popupAnchorRow: Int = -1,
    val popupAnchorCol: Int = -1,
    val isSpaceSwiping: Boolean = false,
    val isDeleteSwiping: Boolean = false,
) {
    val isPressed: Boolean get() = pressedRow >= 0 && pressedCol >= 0
    val isPopupVisible: Boolean get() = popupItems.isNotEmpty()
}

/** 長押しポップアップのタッチ選択と描画で共有する座標計算。 */
object PopupGeometry {
    const val CELL_WIDTH_DP = 40f

    fun computePopupLeft(
        anchorCenterX: Float,
        itemCount: Int,
        cellWidthPx: Float,
        viewWidthPx: Float,
        edgePaddingPx: Float,
    ): Float {
        val totalWidth = itemCount * cellWidthPx
        val maxLeft = (viewWidthPx - totalWidth - edgePaddingPx).coerceAtLeast(edgePaddingPx)
        return (anchorCenterX - totalWidth / 2f).coerceIn(edgePaddingPx, maxLeft)
    }
}
```

### 4.5 `FlickKeyboardView.Listener` の拡張（デフォルト実装付き）

既存のリスナー実装（テストの `RecordingListener` 等）を壊さないよう、新規メソッドはすべてデフォルト空実装を付ける。

```kotlin
interface Listener {
    // 既存メソッド（変更なし）...

    /** Shift ダブルタップで CapsLock を切り替えた。 */
    fun onCapsLock() {}

    /** 記号 1 ページ目 ⇄ 2 ページ目の切替。 */
    fun onSymbolPage2Toggle() {}

    /** スペースバーの左右スワイプによるカーソル移動（負=左、正=右）。 */
    fun onSpaceSwipeCursor(steps: Int) {}

    /** Backspace 左スワイプによる単語削除。 */
    fun onDeleteWord() {}

    /** 長押しポップアップで選ばれた文字列の入力。既定では onText にフォールバック。 */
    fun onPopupText(text: String) { onText(text) }
}
```

### 4.6 `NayutaImeService.kt` での直接入力の最小土台（Wave 0）

- `mode.isDirectInput` が `true` のときは、`onText(text)` が `reading` へ積まずに直接 `currentInputConnection?.commitText(text, 1)` する（すでに未確定読みが残っていれば先に確定する）。
- `mode.isDirectInput` が `true` のときは、`onSpace()` が `startSegmentMode()` を呼ばず直接半角スペースを `commitText(" ", 1)` する。
- これにより、Wave 0 完了時点で「英字でスペースを押すと文節変換に入る」致命的不具合が解消される。

---

## 5. 全エージェント共通の開発規約

- **コメント・KDoc・ドキュメントはすべて日本語で書く**（[AGENTS.md](../../AGENTS.md) 準拠）。
- **既存の 12 キーかなフリックの挙動を一切壊さない**（既存の全ユニットテストおよび `tests/ui/01〜10` がそのまま通ること）。
- **Android 端末なしでビルド・テストを実行すること**：
  ```bash
  bash scripts/android/build.sh testDebugUnitTest
  bash scripts/android/build.sh lintDebug
  ```
- **外部ライブラリ・ネットワーク通信を増やさない**（プライバシー原則：入力内容は端末外に送信しない）。
- **ライトモード・ダークモード両対応**（ハードコードした色を使わず `KeyboardColors` 経由で参照する）。

---

## 6. Mistral エージェント向けプロンプト雛形

各並列エージェントを起動する際は、以下の形式でプロンプトを渡すとスムーズに進められる：

```text
あなたは Nayuta Android IME リポジトリの実装エージェントです。
まず `AGENTS.md`、`docs/alphabet-ux/00-overview.md`、および担当設計書 `docs/alphabet-ux/<担当ファイル>.md` を読んでください。

制約:
- 担当設計書の「編集対象ファイル」および関連する `src/test/` 配下のテストファイルのみを作成・変更すること
- 他タスクの専有ファイル（特に Wave 2 統合対象の `FlickKeyboardView.kt` / `NayutaImeService.kt`）は編集しないこと
- コメントと KDoc は日本語で書くこと
- 実装後、`bash scripts/android/build.sh testDebugUnitTest` と `bash scripts/android/build.sh lintDebug` を実行してすべて PASS させること
- 完了時に、変更ファイル一覧・追加テスト一覧・設計からの差異や懸念点を報告すること
```

---

## 7. Wave 2（統合・レビュー）チェックリスト

Wave 1 の全 PR / ブランチが揃ったら、統合フェーズおよび最終レビューで以下を確認する：

- [ ] `FlickKeyboardView` が `layout.inputBehavior == InputBehavior.QWERTY` のときに `QwertyTouchEngine` / `KeyHitTester` / `QwertyKeyRenderer` / `KeyboardMetrics` を使用し、`FLICK` のときは従来のフリック動作と完全互換であること
- [ ] `NayutaImeService` が `AlphabetInputController`、`AlphabetToolbarView`、`EnglishWordPredictor` を正しく結線し、かな ⇄ 英字 ⇄ 記号 ⇄ 記号2 ⇄ 数字 の遷移で状態がリークしないこと
- [ ] パスワード欄で「自動大文字化・予測候補・単語学習・ダブルスペースピリオド」がすべて無効になること
- [ ] 既存の `testDebugUnitTest` + 新規テスト + `lintDebug` がすべてエラー・警告なし（または既存レベル）で通ること
- [ ] 実機（またはエミュレータ）で `./scripts/nayuta/nayuta test tests/ui` が全件通ること
