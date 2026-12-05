# Task F: 設定画面 UI・デバッグ API 拡張・UI 回帰テスト・Wave 2 統合手順

- **前提**: Wave 0（[00-overview.md](00-overview.md)）完了後に着手する。
- **対応改善項目**: #1〜#15 の設定 UI、デバッグ検証基盤、UI 回帰テスト、および Wave 2 統合ガイド
- **編集・新規作成対象ファイル**:
  - `android/app/src/main/java/com/nayuta/ime/SettingsActivity.kt`（**編集**）
  - `android/app/src/debug/java/com/nayuta/ime/debug/KeyboardDriver.kt`（**編集**）
  - `android/app/src/debug/java/com/nayuta/ime/debug/DebugApi.kt`（**編集**）
  - `tests/ui/11_alphabet_direct_input.json`（**新規**）
  - `tests/ui/12_alphabet_shift_capslock.json`（**新規**）
  - `tests/ui/13_alphabet_symbols_pages.json`（**新規**）
  - `tests/ui/14_alphabet_double_space_and_gestures.json`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/AlphabetSettingsTest.kt`（**新規**）
- **編集禁止**: `FlickKeyboardView.kt` / `NayutaImeService.kt` / `KeyboardLayouts.kt`（Wave 2 で統合する）

---

## 1. `SettingsActivity.kt` への設定項目追加

既存の「キーボード」セクションの下に新しい **「英字入力」** セクション（Material 3 カード）を追加する。既存のカード構造（`sectionHeader` / `card` / `switchRow` / `dropdown` / `divider`）をそのまま踏襲する。

### 追加する設定項目一覧（すべて Wave 0 で `NayutaSettings.kt` に定義済み）

| UI 種別 | ラベル（日本語） | 紐づく `NayutaSettings` プロパティ |
|---|---|---|
| `dropdown` | `英字キーボードの配列`（選択肢: `QWERTY`, `Dvorak`, `12キーフリック`） | `alphabetLayoutMode` |
| `switchRow` | `英字の上に数字行を出す`（既存「キーボード」から移動しても残してもよいが、既存箇所を残すとテスト互換が高いので新設カードには重複させない） | （既存維持） |
| `switchRow` | `文頭を自動で大文字にする` | `autoCapitalizeEnabled` |
| `switchRow` | `スペース 2 回でピリオドを入力` | `doubleSpacePeriodEnabled` |
| `switchRow` | `スペースバーのスワイプでカーソル移動` | `spaceSwipeCursorEnabled` |
| `switchRow` | `削除キーの左スワイプで単語削除` | `deleteSwipeWordEnabled` |
| `switchRow` | `英単語の予測候補を表示` | `englishPredictionEnabled` |
| `switchRow` | `英字の上部クイックバーを表示` | `alphabetToolbarEnabled` |
| `switchRow` | `入力欄に応じて英字・数字へ自動切替` | `autoSwitchInputTypeEnabled` |

---

## 2. デバッグ API・`KeyboardDriver` 拡張

新しい QWERTY ジェスチャー（スペースバー左右スワイプ、削除キー左スワイプ、ロールオーバーマルチタッチ）を実機および Robolectric テストから再現できるよう拡張する。

### 2.1 `KeyboardDriver.kt` への追加メソッド

```kotlin
/**
 * 指定キーの中心から相対距離 (dxPx, dyPx) へ複数ステップでドラッグする。
 * スペースバーのカーソル移動スワイプや、⌫ の左スワイプ単語削除のテストに使う。
 */
fun swipe(
    view: FlickKeyboardView,
    key: KeyGeometry,
    dxPx: Float,
    dyPx: Float,
    steps: Int = 6,
)

/**
 * 2 本指のロールオーバー入力（key1 DOWN → key2 POINTER_DOWN → key1 POINTER_UP → key2 UP）を合成する。
 */
fun rollover(
    view: FlickKeyboardView,
    firstKey: KeyGeometry,
    secondKey: KeyGeometry,
)
```

- `rollover` では `MotionEvent.PointerProperties` と `MotionEvent.PointerCoords` を正しく構築し、`ACTION_DOWN` (id=0) → `ACTION_POINTER_DOWN` (id=1, index=1) → `ACTION_POINTER_UP` (id=0, index=0) → `ACTION_UP` (id=1) を送出する。

### 2.2 `DebugApi.kt` への追加ツール

`execute(tool, args)` に以下を追加（既存の全ツール・JSON フォーマットは不変）：

- `"swipe"`:
  - 引数: `key`（ラベルまたは `"row,col"`）、`dx_dp`（数値、既定 `0`）、`dy_dp`（数値、既定 `0`）、`steps`（整数、既定 `6`）
  - `KeyboardDriver.swipe(...)` を呼び、`state` を返す。
- `"rollover"`:
  - 引数: `first_key`, `second_key`
  - `KeyboardDriver.rollover(...)` を呼び、`state` を返す。

---

## 3. UI 回帰テストケース（`tests/ui/`）

`tests/ui/README.md` と既存テスト（`01`〜`10`）のフォーマットに従って、以下 4 件の JSON ケースを作成する。

### `11_alphabet_direct_input.json`
- 英字モードへ切替 → `h`, `i`, `Space`, `y`, `o` をタップ
- 検証:
  - `state == "IDLE"`（変換モード・未確定に入っていないこと）
  - `reading == ""`
  - `segment.active == false`
  - `editor.text` にスペース区切りの英字が確定入力されていること

### `12_alphabet_shift_capslock.json`
- 英字モードで Shift タップ → `a` → `b`（1 文字目だけ大文字、2 文字目は小文字に戻る）
- Shift ダブルタップ → `c` → `d`（両方大文字で維持）
- Shift タップで解除 → `e`（小文字）

### `13_alphabet_symbols_pages.json`
- 英字モード → `123` タップ（`mode == "SYMBOL"`）→ `_` タップ
- `=\<` タップ（`mode == "SYMBOL_2"`）→ `=` タップ → `[` タップ
- `123` タップ（`mode == "SYMBOL"`）→ `ABC` タップ（`mode == "ALPHABET"`）

### `14_alphabet_double_space_and_gestures.json`
- 英字モードで `o`, `k` → `Space` → `Space` で `"ok. "` になること（`double_space_period` 有効時）
- `Space` を左スワイプしてカーソルが左へ移動すること
- `⌫` を左スワイプして直前単語が削除されること

---

## 4. Wave 2 統合手順ガイド（全 Task マージ後の結線仕様）

Wave 1（Task A〜F）がすべてマージされた後、Wave 2 で以下の 2 ファイルだけを編集して全体を接続する。

### 4.1 `FlickKeyboardView.kt` の統合ポイント

1. フィールド追加：
   - `private val qwertyTouchEngine = QwertyTouchEngine(qwertyHost, resources.displayMetrics.density)`
   - `private val qwertyRenderer = QwertyKeyRenderer(resources.displayMetrics.density, resources.displayMetrics.scaledDensity)`
   - `var topOverflowAllowancePx: Float = 0f`（親に上部バーが表示されているときは `dp(48f)`、非表示なら `0f`）
2. `desiredHeight()` / `rebuildRects(width, height)`:
   - `val metrics = KeyboardMetrics.forBehavior(layout.inputBehavior)`
   - `KeyboardLayoutCalculator.desiredHeightPx(...)` / `KeyboardLayoutCalculator.computeKeyRects(...)` に委譲する。
3. `onDraw(canvas)`:
   - `if (layout.inputBehavior == InputBehavior.QWERTY)` なら `qwertyRenderer.draw(canvas, width, layout, keyRects, qwertyTouchEngine.state, KeyboardMetrics.QWERTY, topOverflowAllowancePx)` を呼んで return。
   - `InputBehavior.FLICK` なら従来の描画コードをそのまま実行（完全互換）。
4. `onTouchEvent(event)`:
   - `if (layout.inputBehavior == InputBehavior.QWERTY)` なら `qwertyTouchEngine` の `onDown` / `onPointerDown` / `onMove` / `onPointerUp` / `onUp` / `onCancel` へ振り分けて return。
   - `InputBehavior.FLICK` なら従来のフリック処理コードをそのまま実行（完全互換）。
5. `setLayout(layout)` / `onDetachedFromWindow()`:
   - `qwertyTouchEngine.reset()` も呼ぶ。
6. `dispatch(action)`:
   - `KeyAction.CAPS_LOCK -> listener?.onCapsLock()`
   - `KeyAction.SYMBOL_PAGE_2_TOGGLE -> listener?.onSymbolPage2Toggle()`

### 4.2 `NayutaImeService.kt` の統合ポイント

1. コンポーネント保持：
   - `private lateinit var alphabetController: AlphabetInputController`（`onCreate()` で `InputConnection` をラップする `EditorPort` と共に生成）
   - `private var englishPredictor: EnglishWordPredictor? = null`（遅延初期化、バックグラウンドまたは初回英字切替時に `EnglishWordPredictor.get(this)`）
   - `private var alphabetToolbarView: AlphabetToolbarView? = null`
2. `onCreateInputView()`:
   - `root.clipChildren = false`, `root.clipToPadding = false`（最上段ポップアップが上部 48dp バー領域へ自然にはみ出せるようにする）
   - `CandidateView` と `AlphabetToolbarView` を重ねる `FrameLayout`（高さ `48dp`）を上部バー枠として配置し、状況に応じてどちらかを表示（かなアイドル時は `FrameLayout` ごと `GONE` にして従来と完全一致）。
   - `keyboard.topOverflowAllowancePx` を上部バー可視状態に応じて更新（可視=`dp(48)`、非表示=`0`）。
3. `onStartInputView(info, restarting)`:
   - `val ctx = EditorContext.from(info)`
   - `mode = alphabetController.onStartInput(ctx, mode, currentAlphabetSettings())`
   - `alphabetToolbarView?.setFieldKind(ctx.fieldKind)`
   - レイアウト再適用と上部バー更新。
4. 直接入力イベントの委譲（`mode.isDirectInput` のとき）：
   - `onText(text)` / `onPopupText(text)` → `alphabetController.onDirectText(...)` → Shift 変化なら `refreshKeyboardLayout()` → 予測候補更新 (`updateEnglishPredictions()`)
   - `onSpace()` → `alphabetController.onDirectSpace(...)` → Shift 変化なら `refreshKeyboardLayout()` → 予測候補クリア＆ツールバー表示
   - `onDelete()` → `alphabetController.onDirectDelete(...)` → 予測候補更新
   - `onDeleteWord()` → `alphabetController.onDeleteWord(...)` → 予測候補更新
   - `onSpaceSwipeCursor(steps)` → `alphabetController.onSpaceSwipeCursor(...)` → 予測候補更新
   - `onShift()` → `alphabetController.onShiftTap()` → `refreshKeyboardLayout()`
   - `onCapsLock()` → `alphabetController.onCapsLockToggle()` → `refreshKeyboardLayout()`
   - `onSymbolPage2Toggle()` → `mode = if (mode == KeyboardMode.SYMBOL_2) KeyboardMode.SYMBOL else KeyboardMode.SYMBOL_2` → `refreshKeyboardLayout()`
   - `onEnter()` → 通常の改行/エディタアクション実行後に `alphabetController.onAfterEnter(...)`
5. 英語予測候補の更新 & 選択：
   - `updateEnglishPredictions()`:
     - `!mode.isDirectInput` または `!NayutaSettings.englishPredictionEnabled` または `alphabetController.editorContext.privateOrNoSuggestions` → 予測候補をクリアし、英字モードでツールバー設定 ON なら `AlphabetToolbarView` を表示。
     - `val word = alphabetController.currentWordBeforeCursor()` が非 null なら `englishPredictor.suggest(word, limit = 5)` を `CandidateView` に表示（`AlphabetToolbarView` は非表示）。
   - `CandidateView.onCandidateSelected` で `mode.isDirectInput` のとき：
     - `alphabetController.replaceCurrentWord(text, appendSpace = true, ...)`
     - `!alphabetController.editorContext.privateOrNoSuggestions` なら `englishPredictor?.recordAccepted(text)`
     - 上部バーをツールバーへ戻す。
6. `debugSnapshot()` の拡張：
   - 既存 `"shift" to (alphabetController.shiftState != ShiftState.OFF)` を維持しつつ、`"shiftState" to alphabetController.shiftState.name` を追加する。

---

## 5. 必須単体テストケース（`AlphabetSettingsTest.kt`）

1. Wave 0 で追加した全 8 設定キーの既定値と読み書き（`true`/`false`, `0`/`1`）が正しく動作すること
2. `KeyboardDriver.swipe` と `KeyboardDriver.rollover` が合成する `MotionEvent` のアクション列・座標が仕様どおりであること（Robolectric）
3. 新規追加した `tests/ui/11_*.json`〜`14_*.json` が有効な JSON かつ `CaseRunner` が解釈可能なステップ構造であること
