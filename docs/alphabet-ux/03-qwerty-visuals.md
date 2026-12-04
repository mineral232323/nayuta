# Task C: QWERTY 専用プロポーション・配色・視覚表現・ポップアップ改善

- **前提**: Wave 0（[00-overview.md](00-overview.md)）完了後に着手する。
- **対応改善項目**: #5（Shift/CapsLock の視覚表示）、#7（長押しポップアップ描画）、#9（QWERTY プロポーション・配色・Enter アクセント）、#10（最上段キーのポップアップ被り対策）
- **編集・新規作成対象ファイル**:
  - `android/app/src/main/java/com/nayuta/ime/keyboard/KeyboardColors.kt`（**編集**）
  - `android/app/src/main/java/com/nayuta/ime/keyboard/KeyboardMetrics.kt`（**新規**）
  - `android/app/src/main/java/com/nayuta/ime/keyboard/QwertyKeyRenderer.kt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/KeyboardMetricsTest.kt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/QwertyKeyRendererTest.kt`（**新規**）
- **編集禁止**: `FlickKeyboardView.kt` / `KeyboardLayouts.kt` / `NayutaImeService.kt`

---

## 1. 解決する課題

現在の描画（[FlickKeyboardView.kt](file:///home/ryouta/orca/workspaces/Nayuta/noddy/android/app/src/main/java/com/nayuta/ime/keyboard/FlickKeyboardView.kt)）は 12 キーかなと QWERTY でまったく同じ寸法・配色を使っており、以下の違和感がある：

1. **キーが縦長カプセルに見える**: 10 列の狭いキーに対して `rowGap = 4dp`（横隙間が広すぎ）・`keyCornerRadius = 10dp`（角丸が大きすぎ）が適用されている。
2. **Enter キーに視認性の主役感がない**: 他の機能キーと同じ無彩色グレーで、検索・送信・確定の区別がつきにくい。
3. **Shift の ON / OFF / CapsLock が視覚的に判別できない**: キーの色もインジケータも変化しない。
4. **最上段キーのポップアップが指に隠れる**: `top = (anchor.top - balloonHeight - 8dp).coerceAtLeast(2dp)` でクランプされるため、数字行や 1 段目を押すと指の下に潜る。
5. **長押しヒント・長押し代替文字ポップアップの描画手段がない**。

---

## 2. `KeyboardColors.kt` の拡張

既存の `Palette` に以下のトークンを追加する（ライト・ダーク両対応）。既存プロパティは一切変更・削除しない。

| プロパティ名 | ライト値 | ダーク値 | 用途 |
|---|---|---|---|
| `accentKey` | `#0B57D0` | `#A8C7FA` | Enter キー（`KeyVisualStyle.ACCENT`）通常面 |
| `accentKeyPressed` | `#0842A0` | `#8AB4F8` | Enter キー押下面 |
| `accentKeyText` | `#FFFFFF` | `#041E49` | Enter キー文字色 |
| `activeKey` | `#D3E3FD` | `#394B72` | Shift ON（`KeyVisualStyle.ACTIVE`）面 |
| `activeKeyPressed` | `#C2D7FC` | `#465B88` | Shift ON 押下面 |
| `activeKeyText` | `#041E49` | `#D3E3FD` | Shift ON 文字色 |
| `lockedKey` | `#0B57D0` | `#A8C7FA` | CapsLock（`KeyVisualStyle.LOCKED`）面 |
| `lockedKeyPressed` | `#0842A0` | `#8AB4F8` | CapsLock 押下面 |
| `lockedKeyText` | `#FFFFFF` | `#041E49` | CapsLock 文字色 |
| `keyHintText` | `#747775` | `#8E918F` | キー右上の長押しヒント文字色 |
| `keyBottomShadow` | `#1A000000` | `#40000000` | QWERTY キー下端の薄い立体エッジ（1dp） |
| `popupSelectedBackground` | `#0B57D0` | `#A8C7FA` | 長押しポップアップの選択中セル背景 |
| `popupSelectedText` | `#FFFFFF` | `#041E49` | 長押しポップアップの選択中文字色 |

---

## 3. `KeyboardMetrics.kt` 設計

`InputBehavior` に応じた寸法トークンとキー矩形計算を純粋 Kotlin で切り出す。

```kotlin
package com.nayuta.ime.keyboard

import android.graphics.RectF

/**
 * 配列方式ごとの寸法トークン（すべて dp / sp 単位）。
 */
data class KeyboardMetrics(
    val colGapDp: Float,
    val rowGapDp: Float,
    val edgePaddingHorizontalDp: Float,
    val edgePaddingVerticalDp: Float,
    val cornerRadiusDp: Float,
    val letterLabelSp: Float,
    val numberRowLabelSp: Float,
    val functionLabelSp: Float,
    val hintLabelSp: Float,
    val drawKeyElevationEdge: Boolean,
) {
    companion object {
        /** 従来の 12 キーフリック向け（既存挙動と完全一致）。 */
        val FLICK = KeyboardMetrics(
            colGapDp = 4f,
            rowGapDp = 4f,
            edgePaddingHorizontalDp = 4f,
            edgePaddingVerticalDp = 4f,
            cornerRadiusDp = 10f,
            letterLabelSp = 20f,
            numberRowLabelSp = 20f,
            functionLabelSp = 13.5f,
            hintLabelSp = 9.5f,
            drawKeyElevationEdge = false,
        )

        /** QWERTY / 記号向け（10 列でも打ちやすく端正な Gboard 風プロポーション）。 */
        val QWERTY = KeyboardMetrics(
            colGapDp = 3f,
            rowGapDp = 6f,
            edgePaddingHorizontalDp = 3f,
            edgePaddingVerticalDp = 5f,
            cornerRadiusDp = 6.5f,
            letterLabelSp = 21f,
            numberRowLabelSp = 18f,
            functionLabelSp = 13f,
            hintLabelSp = 9f,
            drawKeyElevationEdge = true,
        )

        fun forBehavior(behavior: InputBehavior): KeyboardMetrics = when (behavior) {
            InputBehavior.FLICK -> FLICK
            InputBehavior.QWERTY -> QWERTY
        }
    }
}

/**
 * キーボードの必要高さと各キーの矩形（RectF）を計算する純粋レイアウト計算器。
 */
object KeyboardLayoutCalculator {

    fun desiredHeightPx(
        layout: KeyboardLayout,
        rowUnitDp: Float,
        metrics: KeyboardMetrics,
        density: Float,
    ): Float

    fun computeKeyRects(
        widthPx: Int,
        heightPx: Int,
        layout: KeyboardLayout,
        metrics: KeyboardMetrics,
        density: Float,
    ): List<List<RectF>>
}
```

### 矩形計算の注意点（`SpacerKey` と横ギャップ）
- 2 段目は `[SpacerKey(0.5), a, s, d, f, g, h, j, k, l, SpacerKey(0.5)]` の 11 要素だが、`SpacerKey` はキーではなく余白である。
- 1 段目（10 キー）と 2 段目（9 キー＋左右スペーサー）で**1 文字キーの実効幅が揃う**ようにする：
  - 行ごとのキー幅基準を「全ウェイト合計 `weightSum`（= 10.0）」で割り、各キーの矩形には左右 `colGapPx / 2f` のインセットを入れる方式にする！
  - これにより、`SpacerKey` の数に関わらず、1〜4 段目すべての `1.0f` キーが**ピクセル単位で完全一致する幅**になる（現状の `usableWidth = width - 2*edge - gap*(columns-1)` だと、要素数 11 の 2 段目は要素数 10 の 1 段目より 1 キー幅が微妙に狭くなっていた）。

---

## 4. `QwertyKeyRenderer.kt` 設計

`FlickKeyboardView.onDraw(canvas)` から `InputBehavior.QWERTY` 時に呼ばれる専用レンダラー。

```kotlin
package com.nayuta.ime.keyboard

import android.graphics.Canvas
import android.graphics.RectF

/**
 * QWERTY / 記号キーボード専用の描画クラス。
 */
class QwertyKeyRenderer(
    private val density: Float,
    private val scaledDensity: Float,
) {
    /**
     * キーボード全体（全キー＋押下バルーン or 長押しポップアップ）を描画する。
     *
     * @param topOverflowAllowancePx 親ビューの上部バー領域へはみ出して描画できる余白（px）。
     *   0 の場合は View 上端内に収めるフォールバックを行う。
     */
    fun draw(
        canvas: Canvas,
        viewWidth: Int,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        touchState: QwertyTouchState,
        metrics: KeyboardMetrics,
        topOverflowAllowancePx: Float = 0f,
    )
}
```

### 4.1 キー背景と立体エッジ描画
- `metrics.drawKeyElevationEdge == true` のとき、キー本体の下端 1dp に `KeyboardColors.keyBottomShadow` の薄い角丸を敷いてから本体角丸を描く（白キーがライトグレー地の上でくっきり浮き上がる）。
- キー色のマッピング：
  - `FlickKey`: 押下時は `keyPressed`、通常時は `key`
  - `FunctionKey` は `key.visualStyle` に従う：
    - `NORMAL` → `key` / `keyPressed`（スペースキー用）
    - `FUNCTION` → `functionKey` / `functionKeyPressed`
    - `ACCENT` → `accentKey` / `accentKeyPressed`（文字色 `accentKeyText`）
    - `ACTIVE` → `activeKey` / `activeKeyPressed`（文字色 `activeKeyText`）
    - `LOCKED` → `lockedKey` / `lockedKeyPressed`（文字色 `lockedKeyText`）

### 4.2 キーラベル・長押しヒント・CapsLock インジケータ
- **通常文字ラベル**:
  - 1 文字キーは `metrics.letterLabelSp`（数字行かつ 5 行構成の先頭行なら `metrics.numberRowLabelSp`）。
  - 2 文字以上のラベル（`"123"`, `"Space"`, `"検索"`, `"=\\<"` 等）は、キー幅の 82% を超えないよう動的に `textSize` を縮小する（小さい画面幅 320dp でも文字がはみ出ない）。
- **長押しヒント（`FlickKey.longPressHint`）**:
  - 非 null のとき、キーの右上（`right - dp(4f)`, `top + dp(9.5f)` 付近、右揃え）に `metrics.hintLabelSp`・`KeyboardColors.keyHintText` で小さく描画する。
  - メインラベルと重ならないよう、ヒントがあるキーはメインラベルをわずかに下（`+dp(1.5f)`）へずらす。
- **CapsLock インジケータ（`KeyVisualStyle.LOCKED`）**:
  - Shift ラベルの下（`rect.centerY() + dp(10f)`）に幅 `dp(12f)`・太さ `dp(2f)` の丸角バーを `lockedKeyText` 色で描く。
- **スペースバーのカーソルスワイプ中表示**:
  - `touchState.isSpaceSwiping == true` かつ `key.supportsHorizontalSwipe == true` のとき、スペースキーの左右端に `◀` と `▶` を `keySubTextActive` 色で薄く描き、カーソル移動中であることをフィードバックする。

### 4.3 最上段キーのポップアップ被り対策（#10）
- 押下中キーが `FlickKey` で、長押しポップアップ非表示（`!touchState.isPopupVisible`）のときにバルーンを描く。
- 配置計算（純粋関数 `computeBalloonRect(...)` としてテスト用に公開）：
  ```kotlin
  val desiredTop = anchor.top - balloonHeight - dp(8f)
  val minTop = -topOverflowAllowancePx + dp(2f)
  val top = desiredTop.coerceAtLeast(minTop)
  ```
  - **上部バー常設時（`topOverflowAllowancePx >= dp(44f)`）**: 親 `LinearLayout` で `clipChildren = false` とすることで、最上段キーでもバルーンが上部バーの上に自然にはみ出して表示され、**指に一切隠れない**。
  - **上部バー非表示時（`topOverflowAllowancePx == 0f`）**: `desiredTop < dp(2f)` となる最上段キーに限り、バルーンをコンパクトサイズ（高さ `dp(34f)`）にし、アンカーのすぐ上端へ寄せて文字の視認性を極力保つ。

### 4.4 長押し代替文字ポップアップ描画（#7）
- `touchState.isPopupVisible` が `true` のときに描画する（単一バルーンの代わりに出す）。
- セル幅は Wave 0 の `PopupGeometry.CELL_WIDTH_DP`（`40dp`）、左端は `PopupGeometry.computePopupLeft(...)` を使用する（Task A の `QwertyTouchEngine` とタッチ選択位置・描画位置を 1px のズレもなく一致させ、かつ並列ビルド時の相互依存をなくすため）。
- ポップアップ全体の高さは `dp(46f)`、角丸 `dp(12f)`、影 3 層 + `balloonBackground` + `balloonOutline`。
- 選択中セル（`index == touchState.popupSelectedIndex`）の内側に `dp(3f)` パディングの角丸ピル（`popupSelectedBackground`）を描き、文字を `popupSelectedText` の太字で描画する。

---

## 5. 必須単体テストケース

### `KeyboardMetricsTest.kt`
1. `KeyboardLayoutCalculator.computeKeyRects` で QWERTY 1 段目（10 キー）の `q` と 2 段目（9 キー＋左右 `SpacerKey`）の `a` のキー幅が 1px 未満の誤差で一致すること
2. `QWERTY` メトリクスの横ギャップ・角丸が `FLICK` より小さく設定されていること
3. `FLICK` メトリクスの計算結果が従来の 12 キーかな計算と互換であること

### `QwertyKeyRendererTest.kt`（Robolectric 使用）
1. ライトテーマ・ダークテーマ両方で `KeyboardColors` の新規トークンがすべて非 0 かつ背景と文字のコントラストが取れていること
2. `computeBalloonRect` で `topOverflowAllowancePx = 48dp` を渡したとき、最上段キーのバルーン `bottom` がキーの `top` より上（重ならない位置）に配置されること
3. `draw(...)` が通常状態・押下状態・長押しポップアップ表示状態・Shift ON / CAPS_LOCK・スペーススワイプ中のすべてで例外なく描画完了すること
