# Task A: QWERTY タッチエンジン・マルチタッチ・ヒット判定・ジェスチャー検出

- **前提**: Wave 0（[00-overview.md](00-overview.md)）完了後に着手する。
- **対応改善項目**: #2（フリック無効化・スライド修正）、#3（マルチタッチ / ロールオーバー）、#4（ヒット判定改善）、#6（スペース/削除スワイプ検出）、#7（長押しポップアップ操作）
- **編集・新規作成対象ファイル**:
  - `android/app/src/main/java/com/nayuta/ime/keyboard/KeyHitTester.kt`（**新規**）
  - `android/app/src/main/java/com/nayuta/ime/keyboard/QwertyTouchEngine.kt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/KeyHitTesterTest.kt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/QwertyTouchEngineTest.kt`（**新規**）
- **編集禁止**: `FlickKeyboardView.kt` / `NayutaImeService.kt` / `KeyboardLayouts.kt`（Wave 2 で統合する）

---

## 1. 解決する課題

現在の `FlickKeyboardView` は 12 キーかなフリック専用に作られており、QWERTY 配列で以下の UX 破綻が起きている：

1. **指ズレによる文字消失**: 英字キーは `up/down/left/right = null` の `FlickKey` なのに、18dp 動くとフリック判定が働き `output(direction) == null` で無反応になる。
2. **スライド修正不可**: 誤って隣のキーに触れたとき、指を滑らせて正しいキーで離す操作ができない。
3. **ロールオーバー文字落ち**: `activePointerId` を 1 本しか見ないため、両手親指の高速打鍵で 1 本目を離す前に 2 本目が着地すると 2 本目が捨てられる。
4. **2 段目端のデッドゾーンと先勝ちヒット**: `a` の左・`l` の右にある `SpacerKey` を押すと `null` で無視される。また `slop = 3dp` の先勝ちループのため、隙間タップが左上寄りに偏る。
5. **長押しポップアップ・スワイプジェスチャー未対応**: 長押し代替文字選択、スペースバー左右スワイプ（カーソル移動）、`⌫` 左スワイプ（単語削除）の入力経路がない。

---

## 2. `KeyHitTester.kt` 設計

`FlickKeyboardView` から独立した純粋関数オブジェクトとして実装する。Android 依存は `android.graphics.RectF` のみ（純粋計算用の `Float` 境界でも可だが、`FlickKeyboardView` が `List<List<RectF>>` を持つため `RectF` を受け取る）。

```kotlin
package com.nayuta.ime.keyboard

import android.graphics.RectF
import kotlin.math.hypot

/**
 * キーボード座標から対象キー (row, col) を特定するヒットテスター。
 */
object KeyHitTester {

    /**
     * QWERTY 配列向けのヒット判定。
     *
     * 優先順位:
     * 1. いずれかの非 SpacerKey の矩形内に直接入っていればそれを返す。
     * 2. SpacerKey の矩形内に入っていれば、同じ行内で最も近い非 SpacerKey（例: a や l）へ吸収する。
     * 3. キー間の隙間やキーボード端の余白に落ちた場合は、全非 SpacerKey の中で
     *    矩形までの最短距離（矩形外距離、同距離なら中心距離）が最小のキーを返す。
     *    ただし最短距離が [maxSnapDistancePx] を超える場合（画面外ドラッグ等）は null。
     */
    fun hitTestQwerty(
        x: Float,
        y: Float,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        maxSnapDistancePx: Float,
    ): Pair<Int, Int>?

    /**
     * 従来の 12 キーフリック向けヒット判定（後方互換用）。
     */
    fun hitTestFlick(
        x: Float,
        y: Float,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        slopPx: Float,
    ): Pair<Int, Int>?
}
```

### アルゴリズム詳細（`hitTestQwerty`）

1. **矩形直接ヒット**: 全 `(r, c)` を走査し、`rect.contains(x, y)` なら：
   - `key !is SpacerKey` → 即 `r to c` を返す。
   - `key is SpacerKey` → 同じ行 `r` の中で `key !is SpacerKey` かつ `rect` の水平距離が最小の `c2` を返す（見つからなければ次段へ）。
2. **最近傍スナップ（隙間・外周余白）**:
   - すべての非 `SpacerKey` に対して、点 `(x, y)` から矩形 `rect` の境界までの距離 `distToRect(x, y, rect)` を計算する：
     ```kotlin
     val dx = when {
         x < rect.left -> rect.left - x
         x > rect.right -> x - rect.right
         else -> 0f
     }
     val dy = when {
         y < rect.top -> rect.top - y
         y > rect.bottom -> y - rect.bottom
         else -> 0f
     }
     val edgeDist = hypot(dx, dy)
     ```
   - `edgeDist <= maxSnapDistancePx` の候補の中から、`edgeDist` が最小のもの（同点なら中心 `(centerX, centerY)` との距離が最小のもの）を返す。
   - 推奨 `maxSnapDistancePx`: `dp(24f)` 程度（通常の隙間や外周パディングは確実に拾い、大きく上へ外れたときはキャンセル可能）。

---

## 3. `QwertyTouchEngine.kt` 設計

`FlickKeyboardView` の `onTouchEvent` から `layout.inputBehavior == InputBehavior.QWERTY` のときに委譲されるタッチ状態機械。
**Handler や HapticFeedback に直接依存せず、すべて `Host` インターフェース越しに呼ぶ**ことで、純粋ユニットテストを可能にする。

### 3.1 公開状態（Wave 0 の `QwertyTouchState.kt` を使用）

描画層（`QwertyKeyRenderer`）と共有する `QwertyTouchState` および `PopupGeometry` は Wave 0 の `keyboard/QwertyTouchState.kt` に定義済みのため、重複定義せずそのまま参照・更新する。

### 3.2 Host インターフェース

```kotlin
interface QwertyTouchHost {
    /** 通常のキー文字入力。 */
    fun onEmitText(text: String)
    /** 長押しポップアップからの文字入力。 */
    fun onEmitPopupText(text: String)
    /** 機能キーの実行。 */
    fun onEmitAction(action: KeyAction)
    /** スペースバー左右スワイプでのカーソル移動（負=左、正=右）。 */
    fun onSpaceSwipeCursor(steps: Int)
    /** Backspace 左スワイプでの単語削除。 */
    fun onDeleteWord()
    /** 軽い振動フィードバック。 */
    fun onHaptic(isLight: Boolean)
    /** 描画の更新要求。 */
    fun onInvalidate()
    /** 遅延コールバックの予約（長押し・連続削除用）。戻り値はキャンセル用トークンまたは Runnable。 */
    fun postDelayed(delayMs: Long, action: Runnable)
    fun removeCallbacks(action: Runnable)
    /** 設定値参照。 */
    val spaceSwipeCursorEnabled: Boolean
    val deleteSwipeWordEnabled: Boolean
}
```

### 3.3 入力イベント API

`MotionEvent` の必要情報だけを渡す純粋メソッドと、`MotionEvent` を直接受け取るアダプタメソッドの両方を用意する。

```kotlin
class QwertyTouchEngine(
    private val host: QwertyTouchHost,
    private val density: Float,
) {
    var state: QwertyTouchState = QwertyTouchState()
        private set

    fun onDown(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean

    fun onPointerDown(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean

    fun onMove(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean

    fun onPointerUp(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean

    fun onUp(
        pointerId: Int,
        x: Float,
        y: Float,
        eventTimeMs: Long,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
    ): Boolean

    fun onCancel()

    /** レイアウト変更時・View デタッチ時の状態リセット。 */
    fun reset()
}
```

---

## 4. 状態遷移・挙動の詳細仕様

### 4.1 定数（すべて `dp` 基準で `density` を掛ける）

| 定数 | 値 | 用途 |
|---|---|---|
| `LONG_PRESS_MS` | `380L` | 長押しポップアップおよび連続削除の開始時間 |
| `REPEAT_DELETE_INTERVAL_MS` | `60L` | `⌫` 長押し時の連続削除間隔 |
| `DOUBLE_TAP_MS` | `300L` | Shift ダブルタップ（CapsLock）判定間隔 |
| `SPACE_SWIPE_START_DP` | `14f` | スペースバーのカーソル移動スワイプ開始閾値 |
| `SPACE_SWIPE_STEP_DP` | `12f` | カーソルを 1 文字動かす移動幅 |
| `DELETE_SWIPE_START_DP` | `28f` | `⌫` 左スワイプで単語削除を開始する閾値 |
| `DELETE_SWIPE_STEP_DP` | `36f` | 継続左スワイプで追加の 1 単語を削除する幅 |
| `PopupGeometry.CELL_WIDTH_DP` | `40f` | 長押しポップアップ 1 セルの幅（Wave 0 定義・描画層と共有） |
| `HIT_SNAP_MAX_DP` | `24f` | `KeyHitTester.hitTestQwerty` の最大スナップ距離 |

### 4.2 通常タップ & スライド修正（#2）

1. `onDown`:
   - `KeyHitTester.hitTestQwerty` で `(row, col)` を取得。`null` なら `false` を返す。
   - `activePointerId = pointerId`, `pressedRow = row`, `pressedCol = col`, `downX = x`, `downY = y`, `downTime = eventTimeMs`。
   - 振動 (`isLight = false`)。
   - 押下キーに応じたタイマーを予約：
     - `FunctionKey` で `action == KeyAction.DELETE` → 連続削除タイマー（`LONG_PRESS_MS` 後に開始、`REPEAT_DELETE_INTERVAL_MS` で繰り返し）。
     - `FlickKey` で `longPressPopup.isNotEmpty()` → ポップアップタイマー（`LONG_PRESS_MS` 後にポップアップ展開）。
2. `onMove`（`pointerId == activePointerId` のみ処理）：
   - **長押しポップアップ表示中**:
     - 指の `x` 座標からポップアップ内の選択インデックスを計算する。
     - ポップアップの左端 `popupLeft` は基準キー中心から中央寄せ（ただしキーボード幅 `[4dp, viewWidth - popupWidth - 4dp]` にクランプ）した位置とし、`index = ((x - popupLeft) / cellWidthPx).toInt().coerceIn(0, items.lastIndex)`。
     - インデックスが変化したら `onHaptic(isLight = true)` ＆ `onInvalidate()`。
   - **スペースバー押下中（`supportsHorizontalSwipe == true` かつ `host.spaceSwipeCursorEnabled`）**:
     - まだスワイプ未開始で `abs(x - downX) >= SPACE_SWIPE_START_DP * density` かつ `abs(x - downX) > abs(y - downY)` なら `isSpaceSwiping = true` に遷移し、基準点 `swipeAnchorX = x` を記録する。
     - スワイプ中は `delta = x - swipeAnchorX` から `steps = (delta / (SPACE_SWIPE_STEP_DP * density)).toInt()` を計算。`steps != 0` なら `host.onSpaceSwipeCursor(steps)`、`swipeAnchorX += steps * stepPx`、`onHaptic(isLight = true)`。
   - **`⌫` キー押下中（`supportsSwipeDelete == true` かつ `host.deleteSwipeWordEnabled`）**:
     - まだ連続削除もスワイプも未開始で、左方向移動 `(downX - x) >= DELETE_SWIPE_START_DP * density` かつ `abs(x - downX) > abs(y - downY)` なら連続削除タイマーをキャンセルし、`isDeleteSwiping = true` にして即 `host.onDeleteWord()` を 1 回発火、`swipeAnchorX = x` を記録、`onHaptic(isLight = true)`。
     - そのままさらに左へ `DELETE_SWIPE_STEP_DP * density` 動くたびに追加で `host.onDeleteWord()` を発火。
   - **その他の通常キー押下中（スライド修正）**:
     - `KeyHitTester.hitTestQwerty(x, y, ...)` で現在位置のキーを再取得する。
     - もし `(newRow, newCol)` が現在の `(pressedRow, pressedCol)` と異なり、かつ `newRow >= 0` なら：
       - 長押し・連続削除タイマーをキャンセル。
       - `pressedRow = newRow`, `pressedCol = newCol` に更新し、新しいキーの長押しタイマーを再予約（ただし頻繁に暴発しないよう `FlickKey` のポップアップのみ再予約）。
       - `onInvalidate()`。
     - 画面外に大きく外れて `null` になった場合は、直前のキー押下状態を保持せず `pressedRow = -1, pressedCol = -1` にしてキャンセル扱いにできる（誤入力防止）。
3. `onUp`（`pointerId == activePointerId` のみ処理）：
   - 全タイマーをキャンセル。
   - 状態に応じて発火：
     - `isSpaceSwiping || isDeleteSwiping || repeatDeleteStarted` → 何も追加発火せず終了。
     - `isPopupVisible` → `host.onEmitPopupText(popupItems[popupSelectedIndex])`。
     - 通常押下中 → `commitKey(pressedRow, pressedCol, eventTimeMs, layout)` を呼ぶ。
   - `resetTransient()` で押下状態をクリアし `onInvalidate()`。

### 4.3 マルチタッチ / ロールオーバー入力（#3）

両手親指での高速打鍵時、1 本目（例: `t`）を離す前に 2 本目（例: `h`）が押される（`ACTION_POINTER_DOWN`）：

1. `onPointerDown(newPointerId, x, y, eventTimeMs, ...)`:
   - もし `isSpaceSwiping`、`isDeleteSwiping`、`isPopupVisible` 中なら、2 本目のタッチは無視して `true` を返す（ジェスチャー中の誤爆防止）。
   - 現在 1 本目（`activePointerId`）がキー押下中であれば：
     - 1 本目のタイマーをすべてキャンセル。
     - **1 本目のキーを即座に確定発火**する（`commitKey(pressedRow, pressedCol, eventTimeMs, layout)`）。
       - これにより「Shift を押したまま文字を押す」ケースでも、先に `onEmitAction(KeyAction.SHIFT)` が走り、直後の 2 本目が大文字として入力される！
   - 続けて、2 本目の `(x, y)` に対して `startPress(newPointerId, x, y, eventTimeMs, layout, keyRects)` を実行し、`activePointerId = newPointerId` に切り替える。
2. `onPointerUp(upPointerId, ...)`:
   - `upPointerId != activePointerId`（すでにロールオーバー確定済みの 1 本目の指が離れた）→ 何もしない。
   - `upPointerId == activePointerId`（現在アクティブな 2 本目が離れた）→ `onUp` と同じく確定してクリア。

### 4.4 Shift ダブルタップ判定（CapsLock）

- `commitKey` で `FunctionKey` に `doubleTapAction != null` がある場合（`SHIFT` キーの `doubleTapAction = KeyAction.CAPS_LOCK`）：
  - 前回確定した `(lastTapRow, lastTapCol)` と一致し、`eventTimeMs - lastTapTimeMs <= DOUBLE_TAP_MS` なら `host.onEmitAction(key.doubleTapAction)` を呼び、`lastTapTimeMs = 0L` にリセットする。
  - それ以外は通常通り `host.onEmitAction(key.action)` を呼び、`lastTapRow/Col/TimeMs` を記録する。
- 文字キーなど別キーを確定したときは `lastTapRow = -1` にリセットし、誤ったダブルタップ判定を防ぐ。

### 4.5 幾何計算の共有（ポップアップ位置）

長押しポップアップの X 座標計算は Wave 0 の `PopupGeometry.CELL_WIDTH_DP` および `PopupGeometry.computePopupLeft(...)` をそのまま使用する（Task C の `QwertyKeyRenderer` と 1px のズレもなく一致させるため）。

---

## 5. 必須単体テストケース

### `KeyHitTesterTest.kt`
1. 通常のキー中心・端の座標で正しい `(row, col)` が返ること
2. 2 段目左端の `SpacerKey` 領域をタップしたとき `a` キーに吸収されること
3. 2 段目右端の `SpacerKey` 領域をタップしたとき `l` キーに吸収されること
4. キー間の隙間（2 キーの境界付近）をタップしたとき、より近い方のキーが選ばれること（左・上への先勝ちバイアスがないこと）
5. キーボード領域から大きく外れた座標（`maxSnapDistancePx` 超）では `null` が返ること

### `QwertyTouchEngineTest.kt`
1. 英字キーを押して 20dp 程度ズレても（同一キー内）文字が消えず正常に入力されること
2. `e` キーを押したまま `r` キーへスライドして離すと、`e` ではなく `r` が入力されること
3. ロールオーバー入力：`t` を DOWN → 離さずに別ポインタで `h` を DOWN → `t` を POINTER_UP → `h` を UP の順で、`["t", "h"]` が順序通りに出力されること
4. Shift を押したまま `a` を別ポインタでタップしたとき、先に `SHIFT` アクション、次に `a` が発火すること
5. Shift キーを 200ms 間隔で 2 回タップすると 2 回目は `CAPS_LOCK` アクションが発火し、500ms 間隔だと 2 回とも `SHIFT` になること
6. `longPressPopup = listOf("?", "!", "/")` を持つキーを長押し → ポップアップ展開 → 右へスライド → UP で `"!"` や `"/"` が `onEmitPopupText` で出力されること
7. スペースバーを右へ 30dp ドラッグすると `onSpaceSwipeCursor` が正のステップで呼ばれ、UP 時に `SPACE` アクションは発火しないこと
8. `⌫` キーを左へ 35dp ドラッグすると `onDeleteWord` が発火し、UP 時に通常の `DELETE` や連続削除が発火しないこと
9. `onCancel()` や `reset()` で予約中のタイマーがすべてキャンセルされ、状態がクリアされること
