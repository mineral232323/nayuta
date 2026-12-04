# Task E: 英字クイックツールバー＆オフライン英単語予測・簡易スペル補完

- **前提**: Wave 0（[00-overview.md](00-overview.md)）完了後に着手する。
- **対応改善項目**: #10（上部バー常設による最上段ポップアップ空間の確保）、#11（入力欄別のツールバー内容切替）、#12（上部バー活用）、#14（英単語の予測候補・簡易スペル補完）
- **編集・新規作成対象ファイル**:
  - `android/app/src/main/java/com/nayuta/ime/keyboard/AlphabetToolbarView.kt`（**新規**）
  - `android/app/src/main/java/com/nayuta/ime/converter/english/EnglishWordPredictor.kt`（**新規**）
  - `android/app/src/main/res/raw/en_common_words.txt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/AlphabetToolbarViewTest.kt`（**新規**）
  - `android/app/src/test/java/com/nayuta/ime/converter/english/EnglishWordPredictorTest.kt`（**新規**）
- **編集禁止**: `CandidateView.kt` / `KeyboardColors.kt` / `NayutaImeService.kt` / `FlickKeyboardView.kt`

> [!NOTE]
> `KeyboardColors.kt` は Task C が編集するため、このタスクでは**既存の `KeyboardColors` プロパティ**（`stripBackground`, `key`, `keyText`, `divider`, `ripple`, `candidateSelectedBackground` 等）のみを参照すること。これにより Task C とのマージ競合とコンパイル依存を完全に回避できる。

---

## 1. 上部バー構成の全体像（Wave 2 での切り替えルール）

`NayutaImeService` の入力ビュー上部（高さ `48dp` 固定）は、状況に応じて以下を切り替える：

| 状態 | 上部 48dp に表示する View |
|---|---|
| かなモードで候補あり | `CandidateView`（日本語候補） |
| かなモードで候補なし | 非表示（従来どおり） |
| 英字・記号モードで英単語予測候補あり | `CandidateView`（英単語候補、タップで `replaceCurrentWord`） |
| 英字・記号モードで候補なし & ツールバー設定 ON | `AlphabetToolbarView`（カーソル `◀` `▶` ＋ よく使う記号チップ） |
| 英字・記号モードで候補なし & ツールバー設定 OFF | 非表示（または空プレースホルダなし） |

`CandidateView` と `AlphabetToolbarView` を同じ高さ `48dp` に揃えることで：
- 入力中にキーボード全体の高さが上下にガタつかない。
- 最上段キー（数字行 / `q〜p`）を押したときのポップアップバルーンが上部 48dp 領域へ自然にはみ出して表示でき、指に隠れない（#10 との協調）。

---

## 2. `AlphabetToolbarView.kt` 設計

Material 3 調の横スクロール可能なクイックツールバー。高さは親から `48dp` を指定される前提。

```kotlin
package com.nayuta.ime.keyboard

import android.content.Context
import android.util.AttributeSet
import android.widget.LinearLayout

/**
 * 英字・記号モードで予測候補が無いときに上部へ表示するクイックバー。
 *
 * 左端にカーソル移動ボタン（◀ ▶）を固定配置し、右側に用途別の
 * よく使う記号・スニペットチップを横スクロールで並べる。
 */
class AlphabetToolbarView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : LinearLayout(context, attrs) {

    /** チップ押下で文字・スニペットを挿入するコールバック。 */
    var onInsertText: ((String) -> Unit)? = null

    /** ◀ / ▶ ボタン押下でカーソルを移動するコールバック。 */
    var onCursorMove: ((FlickDirection) -> Unit)? = null

    /** 現在の入力欄種別に応じて表示チップを切り替える。 */
    fun setFieldKind(fieldKind: EditorFieldKind)

    /** ダーク/ライトテーマ切替の再適用。 */
    fun applyTheme()

    /** 現在表示中のチップ文字列一覧（テスト・デバッグ観測用）。 */
    fun currentChips(): List<String>
}
```

### 2.1 用途別のチップ定義

| `EditorFieldKind` | 表示チップ（順不同ではなく頻度順） |
|---|---|
| `TEXT` / `PASSWORD` / `NUMBER` | `"_"`, `"-"`, `"/"`, `"@"`, `"("`, `")"`, `"!"`, `"?"`, `":"`, `"\""` |
| `EMAIL` | `"@"`, `".com"`, `".jp"`, `".co.jp"`, `"_"`, `"-"`, `"+"` |
| `URI` | `"https://"`, `"/"`, `".com"`, `".jp"`, `"www."`, `"?"`, `"="`, `"&"`, `"#"` |

### 2.2 見た目仕様
- 背景色: `KeyboardColors.stripBackground`、下端に `1dp` の `KeyboardColors.divider` 線（`CandidateView` と統一）。
- 左端に `◀` / `▶` ボタン（各幅 `40dp` × 高さ `36dp`、`RippleDrawable` 付き）。右側に薄い縦セパレータ `1dp`。
- 各チップは角丸 `16dp`（ピル形）、背景 `KeyboardColors.key`、文字 `14sp`・`KeyboardColors.keyText`、最小幅 `40dp`、左右パディング `12dp`、チップ間隔 `6dp`。
- チップのクリックは `onInsertText?.invoke(chip)`、`◀` / `▶` は `onCursorMove?.invoke(FlickDirection.LEFT / RIGHT)` を呼ぶ。

---

## 3. `EnglishWordPredictor.kt` 設計（#14）

完全オフライン・外部依存ゼロ・超高速（1 クエリ `< 3ms`）な英単語予測＋簡易スペル補完エンジン。

### 3.1 公開 API

```kotlin
package com.nayuta.ime.converter.english

import android.content.Context

/**
 * 英字入力向けの軽量オフライン単語予測・簡易スペル補完エンジン。
 *
 * - 頻度順の頻出英単語リストを先頭文字バケットに保持し、プレフィックス一致を高速検索する
 * - 一致数が足りない場合は Damerau-Levenshtein 距離 1（1 文字誤り・抜け・余分・隣接転置）
 *   による簡易スペル補完を行う
 * - 入力文字列の大文字/小文字パターン（Title Case / ALL CAPS）を候補へ引き継ぐ
 * - プライバシー保護のため、パスワード欄等では呼び出し側が実行・学習をスキップする
 */
class EnglishWordPredictor(
    wordsByFrequency: List<String>,
) {
    /**
     * [prefix] に対する予測・補完候補を最大 [limit] 件返す。
     *
     * @param prefix 現在の入力中単語（例: "hel", "Hel", "teh"）
     * @param limit 最大返却件数（既定 5）
     */
    fun suggest(prefix: String, limit: Int = 5): List<String>

    /**
     * ユーザーが採用した語をセッション内（または軽量永続領域）で加点する。
     * パスワード欄や NO_SUGGESTIONS 欄では絶対に呼ばないこと。
     */
    fun recordAccepted(word: String)

    companion object {
        /** `res/raw/en_common_words.txt` からシングルトンを読み込む。 */
        fun get(context: Context): EnglishWordPredictor
    }
}
```

### 3.2 内蔵語彙リソース `res/raw/en_common_words.txt`

- 形式: UTF-8 テキスト、1 行 1 語、頻度降順（上位ほど優先度が高い）。空行・`#` 開始行は無視。
- 収録規模: **3,000〜5,000 語**（日常会話・SNS・メール・開発・ビジネスで頻出する英単語＋短縮形 `I'm`, `don't`, `can't`, `won't`, `it's`, `you're`, `we're`, `they're`, `didn't`, `doesn't`, `isn't`, `aren't`, `haven't`, `wouldn't`, `couldn't`, `shouldn't` ＋ 頻出 IT 用語 `Android`, `GitHub`, `API`, `URL`, `HTTP`, `HTTPS`, `JSON`, `Kotlin`, `Python`, `Linux`, `Google`, `Email`, `Wi-Fi` 等）。
- ファイルサイズ目安: 約 25〜45KB（APK への影響は実質ゼロ、`fetch_assets.sh` なしでも常にビルド可能）。
- 辞書内で大文字が意味を持つ語（`I`, `I'm`, `Android`, `GitHub`, `API` 等）はそのまま大文字表記で登録し、小文字正規化キーで検索しつつ出力時に固有表記を活かせるようにする。

### 3.3 検索・ランキングアルゴリズム

1. **正規化**:
   - `raw = prefix.trim()`。空または英字が含まれない場合は `emptyList()`。
   - `lower = raw.lowercase(Locale.ROOT)`。
   - 大文字パターンの判定：
     - `ALL_CAPS`: `raw.length >= 2 && raw.all { !it.isLetter() || it.isUpperCase() }`
     - `TITLE_CASE`: `raw.first().isUpperCase() && !ALL_CAPS`
     - `LOWER`: それ以外
2. **スコア定義**:
   - 基本スコア: 辞書ランク `rank`（0 が最高頻度）から `baseScore = 10_000f / (rank + 20f)`。
   - ユーザー採用ブースト: `acceptedCounts[lower] * 120f`（上限 `600f`）。
3. **第 1 段階: プレフィックス一致**:
   - 先頭文字 `lower[0]` のバケットを走査し、`entry.lower.startsWith(lower)` の語を収集。
   - 完全一致（`entry.lower == lower`）にはボーナス `+5_000f` を与えて最優先にする。
   - 入力文字数と候補文字数の差が小さい語（短い自然な補完）をわずかに優遇。
4. **第 2 段階: 簡易スペル補完（Damerau-Levenshtein 距離 1）**:
   - プレフィックス一致の件数が `limit` 未満、かつ `lower.length >= 3` のときに実行。
   - 長さ差 `abs(entry.lower.length - lower.length) <= 1` の語（全辞書を走査しても 3,000〜5,000 語なら Kotlin で 1ms 未満！）に対して、**編集距離がちょうど 1 かどうか**を高速判定する関数 `isEditDistanceOne(a: String, b: String): Boolean` を適用：
     - 1 文字置換（例: `hellp` → `hello`）
     - 1 文字削除（例: `helo` → `hello`）
     - 1 文字挿入（例: `helllo` → `hello`）
     - 隣接 2 文字転置（例: `teh` → `the`, `recieve` → `receive`, `adn` → `and`）
   - 置換誤りの場合、QWERTY キー盤上で物理的に隣接するキー同士（例: `p`↔`o`, `g`↔`h`, `a`↔`s`）ならボーナス `+80f` を加える。
   - スペル補完候補はプレフィックス一致より少し低い基準点（例: `baseScore * 0.7f`）で並べ、自然なタイポ修正を提案する。
5. **ケース変換と重複排除**:
   - `ALL_CAPS` → `candidate.uppercase(Locale.ROOT)`
   - `TITLE_CASE` → 先頭 1 文字を大文字化（ただし辞書側が `GitHub` や `iPhone` のように途中に大文字を持つ固有表記なら尊重）
   - `LOWER` → 辞書の canonical 表記（通常は小文字、`I` / `I'm` / `Android` 等はそのまま）
   - 重複を除いて上位 `limit` 件を返す。

### 3.4 高速 `isEditDistanceOne(a, b)` の実装指針（GC ゼロ）

2 次元配列を毎回アロケートすると遅くなるため、長さ比較だけで分岐する O(n)・ゼロアロケーション関数として実装する：
- `a.length == b.length`: 不一致箇所が 1 文字だけ（置換）、または連続する 2 文字が入れ替わっているだけ（隣接転置）。
- `abs(a.length - b.length) == 1`: 長い方から 1 文字スキップしたら残りが完全一致（挿入/削除）。

---

## 4. 必須単体テストケース

### `AlphabetToolbarViewTest.kt`（Robolectric 使用）
1. `EditorFieldKind.TEXT` で `_`, `-`, `/`, `@` を含むチップが表示されること
2. `EditorFieldKind.EMAIL` で `@`, `.com`, `.jp` が含まれること
3. `EditorFieldKind.URI` で `https://`, `/`, `.com` が含まれること
4. チップをクリックすると `onInsertText` が正しい文字列で呼ばれること
5. `◀` / `▶` をクリックすると `onCursorMove(LEFT / RIGHT)` が呼ばれること
6. `applyTheme()` がライト・ダーク切替で例外なく動くこと

### `EnglishWordPredictorTest.kt`
1. プレフィックス一致：`"hel"` → `"hello"`, `"help"` 等が頻度順で返ること
2. 完全一致優先：`"the"` の先頭候補が `"the"` であること
3. 大文字引き継ぎ：`"Hel"` → `"Hello"`、`"HEL"` → `"HELLO"`、`"i"` → `"I"`
4. タイポ補完（転置）：`"teh"` → `"the"`、`"adn"` → `"and"`
5. タイポ補完（置換・欠落・余分）：`"hellp"` → `"hello"`、`"helo"` → `"hello"`、`"helllo"` → `"hello"`
6. `recordAccepted("customword")` または既知語の採用後に順位が上がること
7. 空文字・記号のみ・極端に長い文字列（100 文字）で例外なく空リストが返ること
8. 5,000 語相当の辞書で 100 回連続クエリを実行しても十分高速（テスト環境で合計 500ms 以内目安）であること
