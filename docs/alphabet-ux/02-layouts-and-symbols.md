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
2 段目:     [0.5] a   s   d   f   g   h   j   k   l  [0.5]  (0.5 + 9.0 + 0.5 = 10.0)
3 段目:      ⇧(1.5) z   x   c   v   b   n   m    ⌫(1.5)     (1.5 + 7.0 + 1.5 = 10.0)
4 段目(通常): あa(1.5) 123(1.2) ,(0.9) Space(4.0) .(0.9) ↵(1.5) (計 10.0)
```

### 3.2 4 段目（下段）の入力欄別バリエーション

| `EditorFieldKind` | 4 段目のキーと `widthWeight`（合計 `10.0f`） |
|---|---|
| `TEXT` / `PASSWORD` / `NUMBER` | `あa (1.5)` / `123 (1.2)` / `, (0.9)` / `Space (4.0)` / `. (0.9)` / `Enter (1.5)` |
| `EMAIL` | `あa (1.4)` / `123 (1.1)` / `@ (1.0)` / `Space (3.6)` / `. (1.4)` / `Enter (1.5)` |
| `URI` | `あa (1.4)` / `123 (1.1)` / `/ (1.0)` / `Space (3.6)` / `. (1.4)` / `Enter (1.5)` |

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
4 段目:  あa(1.5) ABC(1.2) ,(0.9) Space(4.0) .(0.9) Enter(1.5)  (計 10.0)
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
4 段目:  あa(1.5) ABC(1.2) <(0.9) Space(4.0) >(0.9) Enter(1.5)  (計 10.0)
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
4 段目:      あa(1.5) 123(1.2) q(0.9) Space(4.0) z(0.9) ↵(1.5)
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
