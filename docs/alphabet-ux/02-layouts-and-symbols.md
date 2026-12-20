# Task B: QWERTY 下段刷新・記号 2 ページ目・長押し候補・入力欄別配列・英字 12 キー

- **前提**: Wave 0（[00-overview.md](00-overview.md)）完了後に着手する。
- **対応改善項目**: #7（記号 2 ページ目・長押し候補）、#8（下段レイアウト刷新・幅統一）、#11（入力欄別の下段キー）、#15（英字 12 キーフリック配列）
- **編集・新規作成対象ファイル**:
  - `android/app/src/main/java/com/nayuta/ime/keyboard/KeyboardLayouts.kt`（**編集**）
  - `android/app/src/test/java/com/nayuta/ime/keyboard/AlphabetLayoutsTest.kt`（**新規**）
- **編集禁止**: `KeyboardLayout.kt` / `FlickKeyboardView.kt` / `NayutaImeService.kt` / `KeyboardColors.kt`

---

## 1. 解決する課題

現在の [KeyboardLayouts.kt](file:///home/ryouta/orca/workspaces/Nayuta/noddy/android/app/src/main/java/com/nayuta/ime/keyboard/KeyboardLayouts.kt) には以下の問題がある：

1. **下段のスペースキーが狭すぎる（`widthWeight = 3.0f`）** うえに、配置が `あa | , | 空白 | . | 123 | ✓` で一般的な Gboard 配列と異なり誤爆しやすい。
2. **記号ページが 1 ページのみ**で、`_` `=` `[` `]` `{` `}` `<` `>` `~` `^` `|` `\` `$` `` ` `` が一切入力できない。
3. **記号ページの幅合計が不揃い**（3 行目が `10.0` なのに 4 行目が `10.4`）、Enter ラベルも英字は `✓`・記号は `⏎` と不統一。
4. **長押し候補がゼロ**（数字行オフ時に数字が打てない、`.` 長押しで `?` `!` `.com` 等が出せない）。
5. **Shift のラベルが ON/OFF どちらも `"⇧"` のまま**（[KeyboardLayouts.kt](file:///home/ryouta/orca/workspaces/Nayuta/noddy/android/app/src/main/java/com/nayuta/ime/keyboard/KeyboardLayouts.kt#L278)）。
6. **入力欄種別（EMAIL / URI）に応じた専用キーがない**。
7. **片手打ち派向けの英字 12 キーフリック配列がない**。

---

## 2. 公開 API 設計（`KeyboardLayouts.kt`）

既存呼び出し元とテストを壊さないよう、既存の `alphabet(shift: Boolean, numberRow: Boolean = true)` および `forMode(mode: KeyboardMode)` は互換オーバーロードとして残し、新しい完全版メソッドを追加する。

```kotlin
object KeyboardLayouts {

    /**
     * 英字キーボードのレイアウトを組み立てる（完全版）。
     *
     * @param shiftState Shift / CapsLock 状態
     * @param numberRow 数字行を表示するか（QWERTY のみ有効）
     * @param editorContext 入力欄の用途・Enter アクション
     * @param use12Key true なら 12 キーフリック英字配列を返す（[arrangement] より優先）
     * @param arrangement 英字の配列（QWERTY / Dvorak / 12 キーフリック）
     */
    fun alphabet(
        shiftState: ShiftState = ShiftState.OFF,
        numberRow: Boolean = true,
        editorContext: EditorContext = EditorContext(),
        use12Key: Boolean = false,
        arrangement: AlphabetArrangement = AlphabetArrangement.QWERTY,
    ): KeyboardLayout

    /** 既存互換オーバーロード。 */
    fun alphabet(shift: Boolean, numberRow: Boolean = true): KeyboardLayout =
        alphabet(
            shiftState = if (shift) ShiftState.ON else ShiftState.OFF,
            numberRow = numberRow,
        )

    /** 記号 1 ページ目。 */
    fun symbolPage1(editorContext: EditorContext = EditorContext()): KeyboardLayout

    /** 記号 2 ページ目（=\<）。 */
    fun symbolPage2(editorContext: EditorContext = EditorContext()): KeyboardLayout

    /** モード指定の組み立て（Enter アクション等を反映）。 */
    fun forMode(
        mode: KeyboardMode,
        shiftState: ShiftState = ShiftState.OFF,
        numberRow: Boolean = true,
        editorContext: EditorContext = EditorContext(),
        use12KeyAlphabet: Boolean = false,
    ): KeyboardLayout

    /** 既存互換オーバーロード。 */
    fun forMode(mode: KeyboardMode): KeyboardLayout =
        forMode(mode = mode, shiftState = ShiftState.OFF)
}
```

---

## 3. QWERTY 英字配列の詳細仕様

- `inputBehavior = InputBehavior.QWERTY`
- `heightScale = ALPHA_HEIGHT_SCALE`（`0.82f`）
- **全行の `widthWeight` 合計を厳密に `10.0f` に統一する**。

### 3.1 行構成

```text
[任意] 数字行:  1   2   3   4   5   6   7   8   9   0        (各 1.0 = 10.0)
1 段目:        q   w   e   r   t   y   u   i   o   p        (各 1.0 = 10.0)
2 段目(英字): [0.5] a   s   d   f   g   h   j   k   l  [0.5] (0.5 + 9.0 + 0.5 = 10.0)
2 段目(かな): [0.5] a   s   d   f   g   h   j   k   l  ー(0.95) (0.5 + 9×0.95 + 0.95 = 10.0)
3 段目:      ⇧(1.5) z   x   c   v   b   n   m    ⌫(1.5)     (1.5 + 7.0 + 1.5 = 10.0)
4 段目(通常): あa(1.5) 123(1.2) ,(0.9) ◀(0.9) Space(2.2) ▶(0.9) .(0.9) ↵(1.5) (計 10.0)
```

### 3.2 4 段目（下段）の入力欄別バリエーション

| `EditorFieldKind` | 4 段目のキーと `widthWeight`（合計 `10.0f`） |
|---|---|
| `TEXT` / `PASSWORD` / `NUMBER` | `あa (1.5)` / `123 (1.2)` / `, (0.9)` / `◀ (0.9)` / `Space (2.2)` / `▶ (0.9)` / `. (0.9)` / `Enter (1.5)` |
| `EMAIL` | `あa (1.4)` / `123 (1.1)` / `@ (1.0)` / `◀ (0.9)` / `Space (1.8)` / `▶ (0.9)` / `. (1.4)` / `Enter (1.5)` |
| `URI` | `あa (1.4)` / `123 (1.1)` / `/ (1.0)` / `◀ (0.9)` / `Space (1.8)` / `▶ (0.9)` / `. (1.4)` / `Enter (1.5)` |

- `◀` / `▶` キー（カーソル移動。英字・記号 1/2・かな QWERTY の最下段で同じ位相）:
  - `label = "◀"` / `"▶"`, `action = KeyAction.CURSOR_LEFT` / `KeyAction.CURSOR_RIGHT`, `visualStyle = KeyVisualStyle.FUNCTION`
  - 幅は `0.9` 固定で、その 2 つぶん（`1.8`）だけ `Space` を縮める。QWERTY 入力方式はフリック方向を扱わないため `flickActions` は付けない（タップで 1 文字ずつ動く）
  - 未確定があれば読み / 文節のカーソル移動、無ければアプリへ `KEYCODE_DPAD_LEFT` / `RIGHT` を送る
- かな QWERTY のホーム行（`a` の段）だけは右端に長音キーを足す:
  - `label = "ー"`, `center = "ー"`, `widthWeight = 0.95`, `longPressPopup = ["〜", "…"]`
  - ローマ字かな入力には `-` のキーが無く `ー` を打てなかった。英字を `1.0` → `0.95` に詰め、左の余白だけ残して右端に置く（行の合計は `10.0` のまま）
  - 出力する `ー` は `is_romaji_char` の対象外なので、ローマ字テーブルを通らずにそのまま読みへ積まれる
- かなローマ字ページ（`kana_layout = qwerty|dvorak`）の `Space` はラベルでモードを示す:
  - 未確定なし → `日本語`、未確定あり → `変換`（英字ページは `Space` のまま）
- `Space` キー:
  - `label = "Space"`, `action = KeyAction.SPACE`, `supportsHorizontalSwipe = true`, `visualStyle = KeyVisualStyle.NORMAL`（スペースキーは文字キーと同系の明るい面にするのが Gboard 風で視認性が高い。あるいは `FUNCTION` でも可だが、`NORMAL` にして機能キーとメリハリを付ける）
- `⌫` キー:
  - `label = "⌫"`, `action = KeyAction.DELETE`, `supportsSwipeDelete = true`, `visualStyle = KeyVisualStyle.FUNCTION`
- `Shift` キー:
  - `action = KeyAction.SHIFT`, `doubleTapAction = KeyAction.CAPS_LOCK`
  - 状態別の `label` と `visualStyle`:
    - `ShiftState.OFF`: `label = "⇧"`, `visualStyle = KeyVisualStyle.FUNCTION`
    - `ShiftState.ON`: `label = "⬆"`, `visualStyle = KeyVisualStyle.ACTIVE`
    - `ShiftState.CAPS_LOCK`: `label = "⇪"`, `visualStyle = KeyVisualStyle.LOCKED`
- `Enter` キー:
  - `action = KeyAction.ENTER`, `visualStyle = KeyVisualStyle.ACCENT`
  - `EnterActionType` 別の `label`:
    - `DONE` → `"✓"`
    - `NEWLINE` → `"↵"`
    - `SEARCH` → `"検索"`
    - `SEND` → `"送信"`
    - `GO` → `"移動"`
    - `NEXT` → `"次へ"`

### 3.3 長押し候補マップ（`longPressHint` / `longPressPopup`）

#### (A) 数字行が **OFF** のときの 1 段目（`q`〜`p`）
上段キーに `1`〜`0` の `longPressHint` を付け、`longPressPopup` の先頭に数字を置く（アクセント文字がある母音は数字の後ろに並べる）。

| キー | `longPressHint` | `longPressPopup`（小文字時。Shift ON/CAPS_LOCK 時は英字アクセントも大文字化） |
|---|---|---|
| `q` | `"1"` | `["1"]` |
| `w` | `"2"` | `["2"]` |
| `e` | `"3"` | `["3", "é", "è", "ê", "ë"]` |
| `r` | `"4"` | `["4"]` |
| `t` | `"5"` | `["5"]` |
| `y` | `"6"` | `["6"]` |
| `u` | `"7"` | `["7", "ú", "ù", "û", "ü"]` |
| `i` | `"8"` | `["8", "í", "ì", "î", "ï"]` |
| `o` | `"9"` | `["9", "ó", "ò", "ô", "ö", "œ"]` |
| `p` | `"0"` | `["0"]` |

#### (B) 数字行が **ON** のときの数字行（`1`〜`0`）
数字キー長押しで対応する記号を打てるようにする（1 段目 `q`〜`p` の `longPressHint` は `null` にしてすっきりさせる。母音の長押しアクセントは引き続き利用可能）。

| 数字キー | `longPressPopup` |
|---|---|
| `1` | `["!", "¹"]` |
| `2` | `["@", "²"]` |
| `3` | `["#", "³"]` |
| `4` | `["$", "¥", "€", "£"]` |
| `5` | `["%"]` |
| `6` | `["^"]` |
| `7` | `["&"]` |
| `8` | `["*"]` |
| `9` | `["(", "[", "{", "<"]` |
| `0` | `[")", "]", "}", ">"]` |

#### (C) 2〜3 段目の長押しアクセント・記号

| キー | `longPressPopup` |
|---|---|
| `a` | `["á", "à", "â", "ä", "æ", "ã", "å"]` |
| `s` | `["ß", "ś", "š"]` |
| `c` | `["ç", "ć", "č"]` |
| `n` | `["ñ", "ń"]` |

#### (D) 下段の句読点・用途別キーの長押し

| キー | 場面 | `longPressHint` | `longPressPopup` |
|---|---|---|---|
| `.` | 通常 | `"?"` | `["?", "!", "/", "@", "_", "-", ":", ".com"]` |
| `.` | `EMAIL` | `".com"` | `[".com", ".jp", ".co.jp", ".ne.jp", ".org", "_"]` |
| `.` | `URI` | `".com"` | `[".com", ".jp", ".org", ".net", "https://", "www."]` |
| `,` | 通常 | `null` | `[";", ":", "'", "\""]` |
| `@` | `EMAIL` | `null` | `["_", "-", "+", "."]` |
| `/` | `URI` | `null` | `[":", "?", "&", "=", "#", "_"]` |

---

## 4. 記号ページ 1 / 2 の詳細仕様

- どちらも `inputBehavior = InputBehavior.QWERTY`, `heightScale = ALPHA_HEIGHT_SCALE`。
- **下段のキー位置と幅を英字 QWERTY と揃える**（`ABC` の位置 = `123` の位置、`あa`・`Space`・`Enter` がまったく動かない）。
- **全行の `widthWeight` 合計を厳密に `10.0f` に統一する**。

### 4.1 記号 1 ページ目（`KeyboardMode.SYMBOL`）

```text
1 段目:  1   2   3   4   5   6   7   8   9   0                  (各 1.0 = 10.0)
2 段目:  @   #   $   _   &   -   +   (   )   /                  (各 1.0 = 10.0)
3 段目:  =\<(1.5)  *   "   '   :   ;   !   ?   ⌫(1.5)           (1.5 + 7.0 + 1.5 = 10.0)
4 段目:  あa(1.5) ABC(1.2) ,(0.9) ◀(0.9) Space(2.2) ▶(0.9) .(0.9) Enter(1.5)  (計 10.0)
```

- `=\<` キー: `FunctionKey(label = "=\\<", action = KeyAction.SYMBOL_PAGE_2_TOGGLE, widthWeight = 1.5f)`
- `ABC` キー: `FunctionKey(label = "ABC", action = KeyAction.ALPHABET_TOGGLE, widthWeight = 1.5f)`
- `あa` キー: `FunctionKey(label = "あa", action = KeyAction.KANA_TOGGLE, widthWeight = 1.2f)`
- `$` キーの長押し候補: `listOf("¥", "€", "£", "¢")`
- `(` / `)` の長押し候補: `listOf("[", "{", "<", "「", "『", "【", "《", "〔")` / `listOf("]", "}", ">", "」", "』", "】", "》", "〕")`
  （先頭は ASCII のまま。長押しだけで指を離したときの出力を変えないため）
- `"` / `'` の長押し候補: `listOf("「", "」", "“", "”")` / `listOf("`", "‘", "’")`
- `-` の長押し候補: `listOf("_", "~", "—")`
- `⌫` は `supportsSwipeDelete = true`、`Space` は `supportsHorizontalSwipe = true`、`Enter` は `editorContext.enterAction` に連動。

### 4.2 記号 2 ページ目（`KeyboardMode.SYMBOL_2`）

```text
1 段目:  ~   `   |   •   √   π   ÷   ×   §   Δ                  (各 1.0 = 10.0)
2 段目:  £   ¢   €   ¥   ^   °   =   {   }   \                  (各 1.0 = 10.0)
3 段目:  123(1.0)  %   ©   ®   ™   「」   ✓   [   ]   ⌫(1.0)      (各 1.0 = 10.0)
4 段目:  あa(1.5) ABC(1.2) <(0.9) ◀(0.9) Space(2.2) ▶(0.9) >(0.9) Enter(1.5)  (計 10.0)
```

- `123` キー: `FunctionKey(label = "123", action = KeyAction.SYMBOL_TOGGLE, widthWeight = 1.0f)`（記号 1 ページ目へ戻る）
- `「」` キー（3 段目）: `center = "「"`、長押し候補 `listOf("」", "『", "』", "【", "】", "〈", "〉")`。
  日本語の括弧はこのキーと 1 ページ目の `(` / `)` の長押しで出す（#53）。記号ページは
  `InputBehavior.QWERTY` でフリック方向を扱わないため、代替の括弧はフリックではなく
  長押しポップアップに載せる（レンダラも方向のサブラベルを描かない）。
- この 2 ページで印刷可能な ASCII 記号 32 種（`` ! " # $ % & ' ( ) * + , - . / : ; < = > ? @ [ \ ] ^ _ ` { | } ~ ``）をすべて網羅する。
- 日本語の括弧は `「」『』【】〈〉《》〔〕` の 10 種をこの 2 ページで網羅する
  （ASCII と違って全角括弧は `"` `'` の長押しにも一部がある）。

---

## 4b. Dvorak 配列（`arrangement = DVORAK`）

設定 `alphabet_layout = 2` で選ぶ。QWERTY と同じ 4 段・同じ `widthWeight` の規則
（全行合計 `10.0f`）を保ちながら、英字の並びだけを Dvorak にする。

```text
[任意] 数字行:   1   2   3   4   5   6   7   8   9   0        (各 1.0)
1 段目:        '   ,   .   p   y   f   g   c   r   l        (各 1.0)
2 段目:        a   o   e   u   i   d   h   t   n   s        (各 1.0)
3 段目:      ⇧(1.5)  j  k  x  b  m  w  v          ⌫(1.5)    (英字は各 1.0)
4 段目:      あa(1.5) 123(1.2) q(0.9) ◀(0.9) Space(2.2) ▶(0.9) z(0.9) ↵(1.5)
```

- 標準 Dvorak の 3 段目は `; q j k x b m w v z` の 10 キーだが、10 キーを
  Shift / `⌫` と横に並べると 1 キーが極端に細くなる。Gboard の Dvorak と同じく
  **`q` と `z` を最下段のスペース左右へ移し、3 段目は 7 キー**にする。
- `;` は英字面から外し、記号 1 ページ目（`123`）から入力する（`'` `,` `.` は 1 段目に残す）。
- 数字行 OFF のときの数字ヒントは 1 段目の英字にだけ振る（`'` `,` `.` には振らない）。
  最下段の `q` / `z` は指の位置が変わるためヒントを付けない。
- 長押しのアクセント（`a` `e` `i` `o` `u` `s` `c` `n`）は QWERTY と同じ表を使う。

---

## 5. 英字 12 キーフリック配列（`use12Key = true`）

片手打ちを好むユーザー向けに、かな 12 キーと同じ 5 列 × 4 行グリッド（`AUX = 0.72f`, `heightScale = 1.0f`, `inputBehavior = InputBehavior.FLICK`）で英字フリック配列を提供する。

```text
Row 0:  1@(AUX)     .,@(1.0)    abc(1.0)    def(1.0)     ⌫(AUX)
Row 1:  ◀(AUX)      ghi(1.0)    jkl(1.0)    mno(1.0)     ▶(AUX)
Row 2:  数字(AUX)   pqrs(1.0)   tuv(1.0)    wxyz(1.0)    Space(AUX)
Row 3:  あa(AUX)    ⇧/Aa(1.0)   ' "(1.0)    .,?!(1.0)    Enter(AUX)
```

### 各フリックキーの方向割り当て（Shift ON / CAPS_LOCK 時は英字を大文字化）

| キー | CENTER | LEFT | UP | RIGHT | DOWN |
|---|---|---|---|---|---|
| `.,@` | `@` | `.` | `/` | `-` | `_` |
| `abc` | `a` | `b` | `c` | `null` | `null` |
| `def` | `d` | `e` | `f` | `null` | `null` |
| `ghi` | `g` | `h` | `i` | `null` | `null` |
| `jkl` | `j` | `k` | `l` | `null` | `null` |
| `mno` | `m` | `n` | `o` | `null` | `null` |
| `pqrs` | `p` | `q` | `r` | `s` | `null` |
| `tuv` | `t` | `u` | `v` | `null` | `null` |
| `wxyz` | `w` | `x` | `y` | `z` | `null` |
| `' "` | `'` | `"` | `(` | `)` | `:` |
| `.,?!` | `.` | `,` | `?` | `!` | `null` |

- `⇧` キー: `FunctionKey(label = ..., action = KeyAction.SHIFT, doubleTapAction = KeyAction.CAPS_LOCK, widthWeight = 1f, visualStyle = ...)`。
- かな 12 キーと同じく `◀` / `▶` は `cursorKey`（上下左右フリック対応）を使う。
- `Space` キーは `label = "空白"` または `"Space"`、`action = KeyAction.SPACE`。

---

## 6. 必須単体テストケース（`AlphabetLayoutsTest.kt`）

1. QWERTY 通常・数字行 ON / OFF・EMAIL・URI のすべての行で `sumOf { it.widthWeight }` が `10.0f`（誤差 `1e-4` 以内）であること
2. 記号 1 ページ目・2 ページ目のすべての行で `sumOf { it.widthWeight }` が `10.0f` であること
3. 記号 1 ページ目＋記号 2 ページ目の全キー出力を合わせた集合に、印刷可能 ASCII 記号 32 種すべてが含まれること
4. Shift の 3 状態（`OFF` / `ON` / `CAPS_LOCK`）で文字ラベル・出力・Shift キーの `label` と `visualStyle` が正しく変化すること
5. 数字行 OFF 時のみ `q`〜`p` に `"1"`〜`"0"` の `longPressHint` と `longPressPopup` 先頭要素が付くこと
6. `EditorFieldKind.EMAIL` では下段に `@` と `.com` 長押し候補、`URI` では `/` と `.com` 長押し候補が含まれること
7. `EnterActionType` 6 種すべてで Enter キーのラベルと `visualStyle == KeyVisualStyle.ACCENT` が正しく設定されること
8. 英字 12 キー配列で a〜z 全 26 文字がすべていずれかのキー・方向から入力でき、`inputBehavior == InputBehavior.FLICK` であること
9. 既存のかな 12 キー配列（`forMode(KeyboardMode.KANA)`）に一切変化がないこと
10. 英字・記号 1/2・かな QWERTY の最下段で、`Space` の左右が `CURSOR_LEFT` / `CURSOR_RIGHT` の機能キーであること
11. かな QWERTY のホーム行が `[余白] a … l ー` で、`ー` がホーム行の右端にだけ出ること（英字ページには出さない）

---

## 7. 本体の高さ・状態連動ラベル・ジェスチャー（モード横断の統一）

### 7.1 本体の高さは全モードで一定

`KeyboardLayoutCalculator.desiredHeightPx(rowUnitDp, density)` は **行数によらず**
`4 × rowUnitDp + 20dp` を返す（かな 12 キーの 4 行構成が基準）。行ごとの配分は
`computeKeyRects` が `heightWeight` の比で行う。

- かな 12 キー / 数字テンキー / 英字 12 キー: 1 行 = `rowUnitDp`
- 英字 QWERTY 4 行 / 記号 1・2 ページ: 1 行 ≈ `56dp`（大 `58dp` のとき）
- 英字 QWERTY 5 行（数字行 ON）: 数字行 `heightWeight = 0.8`、文字行 ≈ `45.4dp`

IME のウィンドウは画面下端基準なので、本体の高さを揃えると `あa` / `123` を押しても
キーの画面上の位置が 1px も動かない（上部 48dp バーの出入りはキーボードの上に足されるだけ）。
`KeyboardLayout.heightScale` は廃止した。

### 7.2 入力状態に応じたラベル

`KeyboardLayouts.forMode(..., isComposing, isSegmentConverting)` が状態を受け取り、
サービスは未確定の有無が変わったときだけ配列を組み直す（`syncComposingLabels`）。

| キー | 未確定なし | 未確定あり |
|---|---|---|
| かな 12 キーの `変換 / 空白` | `空白`（`NORMAL` の白面） | `変換`（`FUNCTION`） |
| かな 12 キー・数字テンキーの Enter | 入力欄の用途（`✓` / `↵` / `検索` / `送信` / `移動` / `次へ`） | `確定` |
| かなローマ字ページの Space | `日本語` | `変換` |
| かな 12 キーの `◀` `▶` | フリックヒントなし | 上下フリックのサブラベル `前文節` / `次文節` |

Enter はかな・数字テンキーでも `KeyVisualStyle.ACCENT`（英字と同じアクセント色）にした。

### 7.3 共通の見た目

かな 12 キーと QWERTY は `KeySurfaceRenderer` を共有する。

- キー面の下端 1dp の立体エッジ（`drawKeyElevationEdge` は両方式で `true`）
- 1 文字アイコンのラベルサイズ（`KeyboardMetrics.iconLabelSp = 19sp`）
- ラベルの自動縮小（キー幅の 82%）と `↵` のベクター描画
- 押下バルーンの位置計算（上部バーがあるときは帯へはみ出させ、無いときはコンパクト化）

### 7.4 ジェスチャー

| 操作 | かな 12 キー | かなローマ字 | 英字・記号 |
|---|---|---|---|
| Space 左右スワイプ | なし | 文節変換中は文節移動 / 読み入力中は読み内カーソル / 未確定なしはエディタのカーソル | エディタのカーソル |
| `⌫` 左スワイプ | 未確定をまとめて破棄（無ければ 1 文字削除） | 同左 | 直前の単語を削除 |
| `変換` 上フリック | 1 つ前の候補へ（先頭では末尾へ巡回） | 同左 | — |
| 2 本目の指 | 1 本目を即確定してから入力（ロールオーバー） | — | — |

候補バーのタップは `ReplaceSegmentCandidate` で、1 文節なら即確定・複数文節の途中なら
次の文節へ自動で進む・末尾なら全文確定する。候補は 9 件で切り捨てず全件を横スクロールで出し、
変換キーで巡回したときは選択中のピルへ自動追従する。
