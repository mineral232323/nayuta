package com.nayuta.ime.keyboard

/**
 * キー配列の定義テーブル。Gboard の 12 キーに寄せた **5 列 × 4 行** 構成。
 *
 * かなモード:
 * ```
 *  1@      あ  か  さ   ⌫
 *  ◀       た  な  は   ▶
 *  数字    ま  や  ら   変換(空白)
 *  あa     小゛ わ  、。  ✓
 * ```
 * - 左右の細い列が補助キー。`た` の左に左矢印、`は` の右に右矢印を置いている。
 * - `小゛` は直前の 1 文字を変換するキー。Gboard と同じく
 *   中央/下 = 小文字 → 濁点 → 半濁点 を巡回、上 = 小文字、左 = 濁点、右 = 半濁点。
 * - `変換(空白)` は 1 キー。未確定なら変換、確定済みなら半角スペース。
 *
 * 母音は **中央=あ / 左=い / 上=う / 右=え / 下=お**（市販のフリック入力と同じ）:
 * ```
 *        う
 *   い ← あ → え
 *        お
 * ```
 * 配列を変えたいときはこの表だけを触ればよい。描画側は配列知識を持たない。
 *
 * 英字・記号は QWERTY（[InputBehavior.QWERTY]）で、**どの行も `widthWeight` の合計が
 * 10.0** になるように組む。行をまたいでキーの縦位置が揃うので、指ズレによる誤爆が減る。
 * 英字 12 キーフリック（片手打ち向け）は [alphabet] の `use12Key = true` で切り替える。
 *
 * QWERTY の最下段はスペースバーを縮めて、その左右にカーソル移動キー（`◀` `▶`）を置く。
 * 英字・記号ページ・かな QWERTY のどれでも同じ位相なので、ページを切り替えても
 * スペースの位置と幅が動かない。かな QWERTY はさらにホーム行（`a` の段）をわずかに
 * 詰めて、右端に長音キー（`ー`）を足す。
 */
object KeyboardLayouts {

    /** 左右の補助キーの幅比（中央のキーを 1.0 としたとき）。 */
    private const val AUX = 0.72f

    /**
     * 数字行（英字の 5 行構成の先頭行）の高さ比。
     *
     * 本体高さは全モードで一定なので、5 行のときは数字行だけを低くして
     * 文字キーの打鍵面積を確保する（Gboard と同じ配分）。
     */
    private const val NUMBER_ROW_HEIGHT_WEIGHT = 0.8f

    /** 最下段でスペースバーを挟むカーソル移動キー（`◀` `▶`）の幅比。 */
    private const val CURSOR_KEY_WIDTH = 0.9f

    /** かな QWERTY のホーム行で文字キーを詰める幅比（右端に `ー` を足すぶん）。 */
    private const val KANA_HOME_LETTER_WIDTH = 0.95f

    /** かな QWERTY のホーム行の左余白（`ー` を足しても合計 10.0 に収める）。 */
    private const val KANA_HOME_PAD = 0.5f

    private fun gojuon(label: String, i: String, u: String, e: String, o: String): FlickKey =
        FlickKey(
            label = label,
            center = label,
            up = u,
            right = e,
            left = i,
            down = o,
        )

    private fun aux(label: String, action: KeyAction, weight: Float = AUX): FunctionKey =
        FunctionKey(label = label, action = action, widthWeight = weight)

    /**
     * カーソル移動キー。タップは左右、フリックは上下左右に動く（Gboard と同じ）。
     *
     * @param segmentHints 文節変換中は上下フリックが「前 / 次の文節」に変わるので、
     *   そのサブラベルを出す（タップの区切り伸縮と合わせて操作が分かるようにする）。
     */
    private fun cursorKey(
        label: String,
        action: KeyAction,
        weight: Float = AUX,
        segmentHints: Boolean = false,
    ): FunctionKey = FunctionKey(
        label = label,
        action = action,
        widthWeight = weight,
        flickActions = mapOf(
            FlickDirection.UP to KeyAction.CURSOR_UP,
            FlickDirection.DOWN to KeyAction.CURSOR_DOWN,
            FlickDirection.LEFT to KeyAction.CURSOR_LEFT,
            FlickDirection.RIGHT to KeyAction.CURSOR_RIGHT,
        ),
        flickLabels = if (segmentHints) {
            mapOf(FlickDirection.UP to "前文節", FlickDirection.DOWN to "次文節")
        } else {
            emptyMap()
        },
    )

    /**
     * 直前の文字を小文字/濁点/半濁点に変えるキー。中央グリッド（ま の下）に置くので
     * 幅は通常キーと同じ 1.0（補助列の AUX ではない）。
     *
     * Gboard と同じ割り当て:
     *   中央 = 文字種に応じて 小文字 → 濁点 → 半濁点 を巡回
     *   上   = 小文字
     *   左   = 濁点
     *   右   = 半濁点
     *   下   = 中央と同じ
     */
    private val transformKey = FunctionKey(
        label = "小゛",
        action = KeyAction.TRANSFORM,
        widthWeight = 1f,
        flickActions = mapOf(
            FlickDirection.UP to KeyAction.SMALL,
            FlickDirection.LEFT to KeyAction.DAKUTEN,
            FlickDirection.RIGHT to KeyAction.HANDAKUTEN,
        ),
        flickLabels = mapOf(
            FlickDirection.UP to "小",
            FlickDirection.LEFT to "゛",
            FlickDirection.RIGHT to "゜",
        ),
    )

    /**
     * 変換と空白を兼ねるキー（未確定なら変換、確定済みなら半角スペース）。
     *
     * 未確定があるときは機能キーの面で `変換`、無いときは文字キーと同じ明るい面で
     * `空白` と出して、押すと何が起きるかを常に見せる（[KeyAction.SPACE] が両方を兼ねる）。
     */
    private fun convertOrSpaceKey(isComposing: Boolean): FunctionKey = FunctionKey(
        label = if (isComposing) "変換" else "空白",
        action = KeyAction.SPACE,
        widthWeight = AUX,
        visualStyle = if (isComposing) KeyVisualStyle.FUNCTION else KeyVisualStyle.NORMAL,
        // 上フリックで 1 つ前の候補へ戻る（連打で行き過ぎた候補を戻せる）
        flickActions = mapOf(FlickDirection.UP to KeyAction.PREVIOUS_CANDIDATE),
        flickLabels = mapOf(FlickDirection.UP to "前候補"),
    )

    /**
     * 12 キーの削除キー。左スワイプで未確定をまとめて捨てる
     * （英字ページの `⌫` 単語削除と同じ操作）。
     */
    private fun deleteAuxKey(): FunctionKey = FunctionKey(
        label = "⌫",
        action = KeyAction.DELETE,
        widthWeight = AUX,
        supportsSwipeDelete = true,
    )

    /**
     * 句読点キー（Gboard と同じ配置）。
     *
     *         ？
     *    。  、  ！
     *         …
     *
     * 中央をダブルタップすると「。」。
     */
    private val commaKey = FlickKey(
        label = "、。",
        center = "、",
        up = "？",
        right = "！",
        left = "。",
        down = "…",
        widthWeight = 1f,
        doubleTapText = "。",
    )

    /**
     * かな QWERTY のホーム行右端に置く長音キー（`ー`）。
     *
     * QWERTY 入力方式はフリック方向を扱わないので、代替の約物は長押しポップアップに載せる。
     * 出力する `ー` はローマ字を通らず（`is_romaji_char` の対象外）、そのまま読みに積まれる。
     */
    private val longVowelKey = FlickKey(
        label = "ー",
        center = "ー",
        widthWeight = KANA_HOME_LETTER_WIDTH,
        longPressPopup = listOf("〜", "…"),
    )

    // ---------------- かな ----------------

    /**
     * かな 12 キーの 4 行。[isComposing] で `変換 / 空白` と Enter のラベルを切り替える。
     */
    private fun kanaRows(
        editorContext: EditorContext,
        isComposing: Boolean,
        isSegmentConverting: Boolean,
    ): List<KeyboardRow> = listOf(
        KeyboardRow(
            listOf(
                // 数字・記号ページを呼び出す
                FunctionKey(
                    label = "1@",
                    action = KeyAction.SYMBOL_TOGGLE,
                    widthWeight = AUX,
                ),
                gojuon("あ", "い", "う", "え", "お"),
                gojuon("か", "き", "く", "け", "こ"),
                gojuon("さ", "し", "す", "せ", "そ"),
                deleteAuxKey(),
            ),
        ),
        KeyboardRow(
            listOf(
                cursorKey("◀", KeyAction.CURSOR_LEFT, segmentHints = isSegmentConverting),
                gojuon("た", "ち", "つ", "て", "と"),
                gojuon("な", "に", "ぬ", "ね", "の"),
                gojuon("は", "ひ", "ふ", "へ", "ほ"),
                cursorKey("▶", KeyAction.CURSOR_RIGHT, segmentHints = isSegmentConverting),
            ),
        ),
        KeyboardRow(
            listOf(
                aux("数字", KeyAction.NUMBER_TOGGLE),
                gojuon("ま", "み", "む", "め", "も"),
                // や行は や・ゆ・よ のみ。左右は Gboard と同じく括弧。
                FlickKey(
                    label = "や",
                    center = "や",
                    up = "ゆ",
                    down = "よ",
                    left = "（",
                    right = "）",
                ),
                gojuon("ら", "り", "る", "れ", "ろ"),
                convertOrSpaceKey(isComposing),
            ),
        ),
        KeyboardRow(
            listOf(
                aux("あa", KeyAction.MODE_TOGGLE),
                transformKey,
                // わ行（Gboard 準拠）: 中央=わ / 左=を / 上=ん / 右=ー / 下=〜
                FlickKey(
                    label = "わ",
                    center = "わ",
                    left = "を",
                    up = "ん",
                    right = "ー",
                    down = "〜",
                ),
                commaKey,
                statefulEnterKey(editorContext, isComposing),
            ),
        ),
    )

    // ---------------- 数字テンキー ----------------

    /**
     * 数字テンキーの補助列もかな 12 キーと同じ [AUX] 幅に揃える（#18）。
     * パレットを切り替えても 5 列 × 4 行すべてのキー位置・サイズが動かない。
     */
    private fun numAux(label: String, action: KeyAction): FunctionKey =
        FunctionKey(label = label, action = action, widthWeight = AUX)

    private fun digit(label: String): FlickKey = FlickKey(label = label, center = label)

    private fun numberRows(editorContext: EditorContext, isComposing: Boolean): List<KeyboardRow> = listOf(
        KeyboardRow(
            listOf(
                numAux("あa", KeyAction.KANA_TOGGLE),
                digit("1"),
                digit("2"),
                digit("3"),
                // 「3 の隣」に削除
                deleteAuxKey(),
            ),
        ),
        KeyboardRow(
            listOf(
                cursorKey("◀", KeyAction.CURSOR_LEFT, AUX),
                digit("4"),
                digit("5"),
                digit("6"),
                cursorKey("▶", KeyAction.CURSOR_RIGHT, AUX),
            ),
        ),
        KeyboardRow(
            listOf(
                FlickKey(
                    label = ".",
                    center = ".",
                    up = "-",
                    left = "/",
                    down = ":",
                    widthWeight = AUX,
                ),
                digit("7"),
                digit("8"),
                digit("9"),
                FlickKey(
                    label = ",",
                    center = ",",
                    up = "+",
                    left = "=",
                    down = "\\",
                    widthWeight = AUX,
                ),
            ),
        ),
        KeyboardRow(
            listOf(
                FlickKey(
                    label = "ー",
                    center = "ー",
                    up = "〜",
                    right = "…",
                    widthWeight = AUX,
                ),
                // かっこ。タップで「（」、上フリックで「）」
                FlickKey(
                    label = "（）",
                    center = "（",
                    up = "）",
                    right = "「",
                    left = "」",
                ),
                digit("0"),
                FlickKey(label = "00", center = "00"),
                statefulEnterKey(editorContext, isComposing),
            ),
        ),
    )

    // ---------------- 英字・記号の共通部品 ----------------

    private fun symbolKey(label: String): FlickKey = FlickKey(label = label, center = label)

    /** 英字の「123」キー（記号 1 ページ目へ）。 */
    private fun symbolToggleKey(weight: Float): FunctionKey =
        FunctionKey(label = "123", action = KeyAction.SYMBOL_TOGGLE, widthWeight = weight)

    /** かなへ戻る「あa」キー。 */
    private fun kanaToggleKey(weight: Float, action: KeyAction = KeyAction.KANA_TOGGLE): FunctionKey =
        FunctionKey(label = "あa", action = action, widthWeight = weight)

    /** 英字へ戻る「ABC」キー。 */
    private fun alphabetToggleKey(weight: Float): FunctionKey =
        FunctionKey(label = "ABC", action = KeyAction.ALPHABET_TOGGLE, widthWeight = weight)

    /** スペースキー。文字キーと同じ明るい面（[KeyVisualStyle.NORMAL]）にして機能キーとメリハリを付ける。 */
    private fun spaceKey(weight: Float, label: String = "Space"): FunctionKey =
        FunctionKey(
            label = label,
            action = KeyAction.SPACE,
            widthWeight = weight,
            visualStyle = KeyVisualStyle.NORMAL,
            supportsHorizontalSwipe = true,
        )

    /** 削除キー。左スワイプで単語削除できる。 */
    private fun deleteKey(weight: Float): FunctionKey =
        FunctionKey(
            label = "⌫",
            action = KeyAction.DELETE,
            widthWeight = weight,
            supportsSwipeDelete = true,
        )

    /**
     * 最下段のキー列の `Space` を挟むようにカーソル移動キー（`◀` `▶`）を差し込む。
     *
     * スペースバーは左右に `CURSOR_KEY_WIDTH` ずつ縮めて、行の合計 10.0 を保つ
     * （キーの縦位置が全行で揃う）。QWERTY 入力方式はフリック方向を扱わないので、
     * かな 12 キーの矢印と違ってタップで 1 文字ずつ動かす機能キーにする。
     */
    private fun withCursorKeys(keys: List<KeySpec>): List<KeySpec> {
        val index = keys.indexOfFirst { it is FunctionKey && it.action == KeyAction.SPACE }
        if (index < 0) return keys
        val space = keys[index] as FunctionKey
        return keys.subList(0, index) +
            listOf(
                FunctionKey(
                    label = "◀",
                    action = KeyAction.CURSOR_LEFT,
                    widthWeight = CURSOR_KEY_WIDTH,
                ),
                space.copy(widthWeight = space.widthWeight - CURSOR_KEY_WIDTH * 2f),
                FunctionKey(
                    label = "▶",
                    action = KeyAction.CURSOR_RIGHT,
                    widthWeight = CURSOR_KEY_WIDTH,
                ),
            ) +
            keys.subList(index + 1, keys.size)
    }

    /** Shift キー。状態に応じてラベルと見た目を変える（ダブルタップで CapsLock）。 */
    private fun shiftKey(shiftState: ShiftState, weight: Float): FunctionKey =
        FunctionKey(
            label = when (shiftState) {
                ShiftState.OFF -> "⇧"
                ShiftState.ON -> "⬆"
                ShiftState.CAPS_LOCK -> "⇪"
            },
            action = KeyAction.SHIFT,
            widthWeight = weight,
            doubleTapAction = KeyAction.CAPS_LOCK,
            visualStyle = when (shiftState) {
                ShiftState.OFF -> KeyVisualStyle.FUNCTION
                ShiftState.ON -> KeyVisualStyle.ACTIVE
                ShiftState.CAPS_LOCK -> KeyVisualStyle.LOCKED
            },
        )

    /**
     * かな・数字テンキーの Enter キー。
     *
     * 英字と同じくアクセント色にし、未確定があるときは `確定` と出して
     * 「今押しても送信・改行にならず文字確定になる」ことを示す。
     */
    private fun statefulEnterKey(
        editorContext: EditorContext,
        isComposing: Boolean,
        weight: Float = AUX,
    ): FunctionKey = FunctionKey(
        label = if (isComposing) "確定" else enterLabel(editorContext.enterAction),
        action = KeyAction.ENTER,
        widthWeight = weight,
        visualStyle = KeyVisualStyle.ACCENT,
    )

    /** Enter キーのラベル（入力欄の `imeOptions` に追従する）。 */
    private fun enterLabel(type: EnterActionType): String = when (type) {
        EnterActionType.DONE -> "✓"
        EnterActionType.NEWLINE -> "↵"
        EnterActionType.SEARCH -> "検索"
        EnterActionType.SEND -> "送信"
        EnterActionType.GO -> "移動"
        EnterActionType.NEXT -> "次へ"
    }

    /** Enter キー。アクセント色（[KeyVisualStyle.ACCENT]）で目立たせる。 */
    private fun enterKey(editorContext: EditorContext, weight: Float): FunctionKey =
        FunctionKey(
            label = enterLabel(editorContext.enterAction),
            action = KeyAction.ENTER,
            widthWeight = weight,
            visualStyle = KeyVisualStyle.ACCENT,
        )

    // ---------------- 英字（QWERTY） ----------------

    /** 数字行 OFF のときに 1 段目 `q`〜`p` へ割り当てる数字。 */
    private val numberRowHints: Map<Char, String> = "qwertyuiop".mapIndexed { i, c ->
        c to (i + 1).toString().let { if (it == "10") "0" else it }
    }.toMap()

    /**
     * Dvorak の 1・2 段目。
     *
     * ```
     *  ',.pyfgcrl
     *   aoeuidhtns
     * ```
     * 記号 `'` `,` `.` も Dvorak では英字面に並ぶので、そのまま記号キーとして置く
     * （記号ページにも同じ記号がある）。
     */
    private val dvorakTopRows: List<String> = listOf(
        "',.pyfgcrl",
        "aoeuidhtns",
    )

    /**
     * Dvorak の 3 段目。標準の Dvorak は `; q j k x b m w v z` の 10 キーだが、
     * 10 キーを Shift / ⌫ と横に並べると 1 キーが極端に細くなる。
     * Gboard の Dvorak と同じく `q` と `z` を最下段へ移し、`;` は記号ページに任せる。
     */
    private const val DVORAK_THIRD_ROW = "jkxbmwv"

    /** Dvorak で最下段（スペースの左右）に置く英字。 */
    private const val DVORAK_BOTTOM_LEFT = 'q'
    private const val DVORAK_BOTTOM_RIGHT = 'z'

    /**
     * 数字行 OFF のときに 1 段目へ割り当てる数字。QWERTY と同じ「打った指の位置」で
     * 1〜0 を出す（記号キーには数字を振らない）。
     */
    private val dvorakNumberRowHints: Map<Char, String> = run {
        val top = dvorakTopRows.first()
        val hints = mutableMapOf<Char, String>()
        top.forEachIndexed { i, c ->
            if (c.isLetter()) {
                hints[c] = (i + 1).toString().let { if (it == "10") "0" else it }
            }
        }
        hints
    }


    /** 長押しで選べる英字アクセント（Shift ON / CapsLock 時は大文字化する）。 */
    private val letterAccents: Map<Char, List<String>> = mapOf(
        'a' to listOf("á", "à", "â", "ä", "æ", "ã", "å"),
        's' to listOf("ß", "ś", "š"),
        'c' to listOf("ç", "ć", "č"),
        'n' to listOf("ñ", "ń"),
        'e' to listOf("é", "è", "ê", "ë"),
        'u' to listOf("ú", "ù", "û", "ü"),
        'i' to listOf("í", "ì", "î", "ï"),
        'o' to listOf("ó", "ò", "ô", "ö", "œ"),
    )

    /** 数字キー長押しの記号候補（数字行 ON のとき）。 */
    private val digitLongPress: Map<Char, List<String>> = mapOf(
        '1' to listOf("!", "¹"),
        '2' to listOf("@", "²"),
        '3' to listOf("#", "³"),
        '4' to listOf("$", "¥", "€", "£"),
        '5' to listOf("%"),
        '6' to listOf("^"),
        '7' to listOf("&"),
        '8' to listOf("*"),
        '9' to listOf("(", "[", "{", "<"),
        '0' to listOf(")", "]", "}", ">"),
    )

    /** 1 文字だけの文字列を大文字化する（`ß` のように 1 対 1 変換できない字はそのまま）。 */
    private fun String.uppercaseSingle(): String =
        map { it.uppercaseChar() }.joinToString("")

    /**
     * 英字 1 文字キー。
     *
     * @param digitHint 数字行 OFF のときだけ `1`〜`0` を長押しヒントに出す（ON のときは null）。
     */
    private fun letterKey(
        char: Char,
        upper: Boolean,
        digitHint: String?,
        widthWeight: Float = 1f,
    ): FlickKey {
        val output = if (upper) char.uppercaseChar().toString() else char.toString()
        val accents = letterAccents[char].orEmpty()
            .map { if (upper) it.uppercaseSingle() else it }
        // 数字を先頭に置き、アクセントはその後ろに並べる（長押しポップアップの既定候補が数字になる）
        val popup = listOfNotNull(digitHint) + accents
        return FlickKey(
            label = output,
            center = output,
            widthWeight = widthWeight,
            longPressHint = digitHint,
            longPressPopup = popup,
        )
    }

    /** 数字行のキー（長押しで記号を出す）。 */
    private fun longPressDigitKey(char: Char): FlickKey =
        FlickKey(
            label = char.toString(),
            center = char.toString(),
            longPressPopup = digitLongPress[char].orEmpty(),
        )

    /**
     * 英字 QWERTY / Dvorak の 4 段目（下段）。入力欄の用途に応じて `,` `.` の位置に専用キーを置く。
     * 左下はかな 12 キーと同じ「あa」に揃え、隣に「123」を置く。
     *
     * - `TEXT` / `PASSWORD` / `NUMBER`: `あa 123 , ◀ Space ▶ . Enter`
     * - `EMAIL`: `あa 123 @ ◀ Space ▶ . Enter`
     * - `URI`: `あa 123 / ◀ Space ▶ . Enter`
     *
     * スペースバーは左右のカーソルキー（[withCursorKeys]）のぶんだけ縮む。
     */
    private fun alphabetBottomRow(
        editorContext: EditorContext,
        spaceLabel: String,
    ): KeyboardRow {
        val enter = enterKey(editorContext, 1.5f)
        val keys = when (editorContext.fieldKind) {
            EditorFieldKind.EMAIL -> listOf(
                kanaToggleKey(1.4f, KeyAction.MODE_TOGGLE),
                symbolToggleKey(1.1f),
                FlickKey(
                    label = "@",
                    center = "@",
                    widthWeight = 1.0f,
                    longPressPopup = listOf("_", "-", "+", "."),
                ),
                spaceKey(3.6f, label = spaceLabel),
                periodKey(editorContext, 1.4f),
                enter,
            )

            EditorFieldKind.URI -> listOf(
                kanaToggleKey(1.4f, KeyAction.MODE_TOGGLE),
                symbolToggleKey(1.1f),
                FlickKey(
                    label = "/",
                    center = "/",
                    widthWeight = 1.0f,
                    longPressPopup = listOf(":", "?", "&", "=", "#", "_"),
                ),
                spaceKey(3.6f, label = spaceLabel),
                periodKey(editorContext, 1.4f),
                enter,
            )

            // TEXT / PASSWORD / NUMBER は同じ並び
            else -> listOf(
                kanaToggleKey(1.5f, KeyAction.MODE_TOGGLE),
                symbolToggleKey(1.2f),
                FlickKey(
                    label = ",",
                    center = ",",
                    widthWeight = 0.9f,
                    longPressPopup = listOf(";", ":", "'", "\""),
                ),
                spaceKey(4.0f, label = spaceLabel),
                periodKey(editorContext, 0.9f),
                enter,
            )
        }
        return KeyboardRow(withCursorKeys(keys))
    }

    /** ピリオドキー。長押しで `?` や `.com` などのドメイン補完を出す。 */
    private fun periodKey(editorContext: EditorContext, weight: Float): FlickKey = when (editorContext.fieldKind) {
        EditorFieldKind.EMAIL -> FlickKey(
            label = ".",
            center = ".",
            widthWeight = weight,
            longPressHint = ".com",
            longPressPopup = listOf(".com", ".jp", ".co.jp", ".ne.jp", ".org", "_"),
        )

        EditorFieldKind.URI -> FlickKey(
            label = ".",
            center = ".",
            widthWeight = weight,
            longPressHint = ".com",
            longPressPopup = listOf(".com", ".jp", ".org", ".net", "https://", "www."),
        )

        else -> FlickKey(
            label = ".",
            center = ".",
            widthWeight = weight,
            longPressHint = "?",
            longPressPopup = listOf("?", "!", "/", "@", "_", "-", ":", ".com"),
        )
    }

    /**
     * 英字（QWERTY / Dvorak）の配列。どちらも同じ 4 段構成で、英字の並びだけが違う。
     *
     * Dvorak は 1・2 段目を本来の並び（`' , . p y f g c r l` / `a o e u i d h t n s`）にし、
     * 3 段目は Gboard と同じく 7 キー（`j k x b m w v`）だけにする。`q` と `z` は
     * 最下段のスペース左右へ移す（[dvorakBottomRow]）。こうすると全段が 10 幅のまま
     * 1 キーの幅を揃えられる。`;` は記号ページにある。
     *
     * @param longVowelInHomeRow かなページとして描くとき `true`。ホーム行をわずかに詰めて
     *   右端に長音キー（`ー`）を足す（[kanaHomeRow]）。Dvorak のホーム行は 10 キーで
     *   埋まっているため、この指定は QWERTY のときだけ意味を持つ。
     */
    private fun alphabetQwerty(
        shiftState: ShiftState,
        numberRow: Boolean,
        editorContext: EditorContext,
        arrangement: AlphabetArrangement = AlphabetArrangement.QWERTY,
        longVowelInHomeRow: Boolean = false,
        spaceLabel: String = "Space",
    ): KeyboardLayout {
        val upper = shiftState != ShiftState.OFF
        val rows = mutableListOf<KeyboardRow>()
        val dvorak = arrangement == AlphabetArrangement.DVORAK
        val hints = if (dvorak) dvorakNumberRowHints else numberRowHints

        if (numberRow) {
            rows.add(
                KeyboardRow(
                    "1234567890".map { longPressDigitKey(it) },
                    heightWeight = NUMBER_ROW_HEIGHT_WEIGHT,
                ),
            )
        }

        val letterRows = if (dvorak) {
            dvorakTopRows
        } else {
            listOf("qwertyuiop", "asdfghjkl", "zxcvbnm")
        }

        // 1 段目。数字行があるときはヒントを出さない（すっきりさせる）。アクセントは残す。
        rows.add(
            KeyboardRow(
                letterRows[0].map { c ->
                    letterKey(c, upper, if (numberRow) null else hints[c])
                },
            ),
        )
        // 2 段目。QWERTY は 9 キーなので左右に余白、Dvorak は 10 キーで埋まる。
        // かな QWERTY は余白の代わりに右端へ長音キー（ー）を置く。
        rows.add(
            KeyboardRow(
                if (longVowelInHomeRow && !dvorak) {
                    kanaHomeRow(letterRows[1], upper)
                } else {
                    letterKeysWithSidePadding(letterRows[1], upper)
                },
            ),
        )
        // 3 段目。QWERTY は 7 キー、Dvorak は Gboard と同じ 7 キー（q と z は最下段）。
        val thirdRow = if (dvorak) DVORAK_THIRD_ROW else "zxcvbnm"
        val thirdRowLetterWidth = (10f - 1.5f - 1.5f) / thirdRow.length
        rows.add(
            KeyboardRow(
                listOf(shiftKey(shiftState, 1.5f)) +
                    thirdRow.map { c ->
                        letterKey(c, upper, null, widthWeight = thirdRowLetterWidth)
                    } +
                    listOf(deleteKey(1.5f)),
            ),
        )
        rows.add(
            if (dvorak) {
                dvorakBottomRow(editorContext, upper, spaceLabel)
            } else {
                alphabetBottomRow(editorContext, spaceLabel)
            },
        )

        return KeyboardLayout(
            rows = rows,
            inputBehavior = InputBehavior.QWERTY,
            shiftState = shiftState,
            enterAction = editorContext.enterAction,
        )
    }

    /**
     * Dvorak の最下段。`q` と `z` をスペースの左右に置く（Gboard の Dvorak と同じ考え方）。
     *
     * メール / URL 欄では QWERTY と同じく `@` / `/` を出す。そのぶんスペースを詰める
     * （合計はどの欄でも 10.0）。`.` は 1 段目に、`;` は記号ページにある。
     * カーソルキー（`◀` `▶`）は QWERTY と同じくスペースを挟んで置く。
     */
    private fun dvorakBottomRow(
        editorContext: EditorContext,
        upper: Boolean,
        spaceLabel: String,
    ): KeyboardRow {
        fun q(weight: Float = 0.9f) = letterKey(DVORAK_BOTTOM_LEFT, upper, null, weight)
        fun z(weight: Float = 0.9f) = letterKey(DVORAK_BOTTOM_RIGHT, upper, null, weight)

        val fieldKey: FlickKey? = when (editorContext.fieldKind) {
            EditorFieldKind.EMAIL -> FlickKey(
                label = "@",
                center = "@",
                widthWeight = 0.9f,
                longPressPopup = listOf("_", "-", "+", ":"),
            )

            EditorFieldKind.URI -> FlickKey(
                label = "/",
                center = "/",
                widthWeight = 0.9f,
                longPressPopup = listOf(":", "?", "&", "=", "#", "_"),
            )

            else -> null
        }

        val keys = if (fieldKey == null) {
            listOf(
                kanaToggleKey(1.5f, KeyAction.MODE_TOGGLE),
                symbolToggleKey(1.2f),
                q(),
                spaceKey(4.0f, label = spaceLabel),
                z(),
            )
        } else {
            listOf(
                kanaToggleKey(1.4f, KeyAction.MODE_TOGGLE),
                symbolToggleKey(1.1f),
                q(),
                spaceKey(3.3f, label = spaceLabel),
                fieldKey,
                z(),
            )
        }
        return KeyboardRow(withCursorKeys(keys) + enterKey(editorContext, 1.5f))
    }

    /** 中央寄せの英字行。端数は左右の余白に配す（QWERTY の 2 段目など）。 */
    private fun letterKeysWithSidePadding(row: String, upper: Boolean): List<KeySpec> {
        val padding = (10f - row.length) / 2f
        if (padding <= 0f) return row.map { letterKey(it, upper, null) }
        return listOf(SpacerKey(padding)) +
            row.map { letterKey(it, upper, null) } +
            listOf(SpacerKey(padding))
    }

    /**
     * かな QWERTY のホーム行。左右の余白の代わりに、右端へ長音キー（`ー`）を置く。
     *
     * ```text
     *  [0.5] a s d f g h j k l ー     (0.5 + 9 × 0.95 + 0.95 = 10.0)
     * ```
     *
     * ローマ字かな入力では `-` のキーが無く `ー` を打てなかったので、英字をわずかに
     * 詰めて（0.95）1 タップで出せる位置を空ける。数字行の有無には影響しない。
     */
    private fun kanaHomeRow(row: String, upper: Boolean): List<KeySpec> =
        listOf(SpacerKey(KANA_HOME_PAD)) +
            row.map { letterKey(it, upper, null, widthWeight = KANA_HOME_LETTER_WIDTH) } +
            listOf(longVowelKey)

    // ---------------- 英字 12 キーフリック ----------------

    /**
     * 片手打ち向けの英字 12 キーフリック配列。かな 12 キーと同じ 5 列 × 4 行。
     *
     * ```
     *  1@       .,@    abc    def    ⌫
     *  ◀        ghi    jkl    mno    ▶
     *  数字     pqrs   tuv    wxyz   空白
     *  あa      ⇧      ' "    .,?!   Enter
     * ```
     */
    private fun alphabet12Key(
        shiftState: ShiftState,
        editorContext: EditorContext,
    ): KeyboardLayout {
        val upper = shiftState != ShiftState.OFF

        /** 英字グループのフリックキー。Shift ON / CapsLock 時は出力を大文字化する。 */
        fun group(
            label: String,
            center: Char,
            left: Char? = null,
            up: Char? = null,
            right: Char? = null,
            down: Char? = null,
        ): FlickKey {
            fun text(c: Char): String = if (upper) c.uppercaseChar().toString() else c.toString()
            // 入力前に大文字モードだと分かるよう、Shift ON / CapsLock 時はグループラベルも大文字にする
            return FlickKey(
                label = if (upper) label.uppercase() else label,
                center = text(center),
                left = left?.let(::text),
                up = up?.let(::text),
                right = right?.let(::text),
                down = down?.let(::text),
            )
        }

        val rows = listOf(
            KeyboardRow(
                listOf(
                    FunctionKey(label = "1@", action = KeyAction.SYMBOL_TOGGLE, widthWeight = AUX),
                    FlickKey(
                        label = ".,@",
                        center = "@",
                        left = ".",
                        up = "/",
                        right = "-",
                        down = "_",
                    ),
                    group("abc", 'a', left = 'b', up = 'c'),
                    group("def", 'd', left = 'e', up = 'f'),
                    deleteKey(AUX),
                ),
            ),
            KeyboardRow(
                listOf(
                    cursorKey("◀", KeyAction.CURSOR_LEFT),
                    group("ghi", 'g', left = 'h', up = 'i'),
                    group("jkl", 'j', left = 'k', up = 'l'),
                    group("mno", 'm', left = 'n', up = 'o'),
                    cursorKey("▶", KeyAction.CURSOR_RIGHT),
                ),
            ),
            KeyboardRow(
                listOf(
                    aux("数字", KeyAction.NUMBER_TOGGLE),
                    group("pqrs", 'p', left = 'q', up = 'r', right = 's'),
                    group("tuv", 't', left = 'u', up = 'v'),
                    group("wxyz", 'w', left = 'x', up = 'y', right = 'z'),
                    spaceKey(AUX, label = "空白"),
                ),
            ),
            KeyboardRow(
                listOf(
                    kanaToggleKey(AUX, KeyAction.MODE_TOGGLE),
                    shiftKey(shiftState, 1f),
                    FlickKey(
                        label = "' \"",
                        center = "'",
                        left = "\"",
                        up = "(",
                        right = ")",
                        down = ":",
                    ),
                    FlickKey(
                        label = ".,?!",
                        center = ".",
                        left = ",",
                        up = "?",
                        right = "!",
                    ),
                    enterKey(editorContext, AUX),
                ),
            ),
        )

        return KeyboardLayout(
            rows = rows,
            inputBehavior = InputBehavior.FLICK,
            shiftState = shiftState,
            enterAction = editorContext.enterAction,
            mode = KeyboardMode.ALPHABET,
        )
    }

    // ---------------- 英字（公開 API） ----------------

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
    ): KeyboardLayout = when {
        use12Key || arrangement == AlphabetArrangement.TWELVE_KEY ->
            alphabet12Key(shiftState, editorContext)

        else -> alphabetQwerty(shiftState, numberRow, editorContext, arrangement)
            .copy(mode = KeyboardMode.ALPHABET)
    }

    /** 既存互換オーバーロード。 */
    fun alphabet(shift: Boolean, numberRow: Boolean = true): KeyboardLayout =
        alphabet(
            shiftState = if (shift) ShiftState.ON else ShiftState.OFF,
            numberRow = numberRow,
        )

    // ---------------- 記号 1 / 2 ページ目 ----------------

    /**
     * 記号ページの下段（左下の「あa」と隣の「ABC」の位置を英字の「あa」「123」と揃える）。
     * スペース左右のカーソルキーも英字ページと同じ位置に出す（位相を変えない）。
     */
    private fun symbolBottomRow(editorContext: EditorContext): KeyboardRow = KeyboardRow(
        withCursorKeys(
            listOf(
                kanaToggleKey(1.5f),
                alphabetToggleKey(1.2f),
                FlickKey(label = ",", center = ",", widthWeight = 0.9f),
                spaceKey(4.0f),
                FlickKey(label = ".", center = ".", widthWeight = 0.9f),
                enterKey(editorContext, 1.5f),
            ),
        ),
    )

    /**
     * 記号 1 ページ目。数字・基本記号・引用符をまとめる。
     *
     * ```
     *  1 2 3 4 5 6 7 8 9 0
     *  @ # $ _ & - + ( ) /
     *  =\< * " ' : ; ! ? ⌫
     *  ABC あa , 空白 . ⏎
     * ```
     */
    fun symbolPage1(editorContext: EditorContext = EditorContext()): KeyboardLayout {
        val rows = listOf(
            KeyboardRow("1234567890".map { symbolKey(it.toString()) }),
            // 2 段目は 1 ページ目でしか出せない記号を長押しで補完する
            KeyboardRow(
                listOf(
                    symbolKey("@"),
                    symbolKey("#"),
                    FlickKey(
                        label = "$",
                        center = "$",
                        longPressPopup = listOf("¥", "€", "£", "¢"),
                    ),
                    symbolKey("_"),
                    symbolKey("&"),
                    FlickKey(
                        label = "-",
                        center = "-",
                        longPressPopup = listOf("_", "~", "—"),
                    ),
                    symbolKey("+"),
                    // 括弧の長押しは全角・ASCII の対応をまとめて出す（#53）。先頭は
                    // 従来どおり ASCII のまま（長押しだけして指を離したときの出力を変えない）。
                    FlickKey(
                        label = "(",
                        center = "(",
                        longPressPopup = listOf("[", "{", "<", "「", "『", "【", "《", "〔"),
                    ),
                    FlickKey(
                        label = ")",
                        center = ")",
                        longPressPopup = listOf("]", "}", ">", "」", "』", "】", "》", "〕"),
                    ),
                    symbolKey("/"),
                ),
            ),
            KeyboardRow(
                listOf(
                    FunctionKey(
                        label = "=\\<",
                        action = KeyAction.SYMBOL_PAGE_2_TOGGLE,
                        widthWeight = 1.5f,
                    ),
                    symbolKey("*"),
                    FlickKey(
                        label = "\"",
                        center = "\"",
                        longPressPopup = listOf("「", "」", "“", "”"),
                    ),
                    FlickKey(
                        label = "'",
                        center = "'",
                        longPressPopup = listOf("`", "‘", "’"),
                    ),
                    symbolKey(":"),
                    symbolKey(";"),
                    symbolKey("!"),
                    symbolKey("?"),
                    deleteKey(1.5f),
                ),
            ),
            symbolBottomRow(editorContext),
        )

        return KeyboardLayout(
            rows = rows,
            inputBehavior = InputBehavior.QWERTY,
            enterAction = editorContext.enterAction,
            mode = KeyboardMode.SYMBOL,
        )
    }

    /**
     * 記号 2 ページ目。1 ページ目で出せない記号・通貨・数学記号をまとめ、
     * 2 ページで印刷可能 ASCII 記号 32 種をすべて網羅する。日本語の括弧
     * （『』【】〈〉《》〔〕）もここにまとめる。
     *
     * ```
     *  ~ ` | • √ π ÷ × § Δ
     *  £ ¢ € ¥ ^ ° = { } \
     *  123 % © ® ™ 「」 ✓ [ ] ⌫
     *  ABC あa < 空白 > ⏎
     * ```
     */
    fun symbolPage2(editorContext: EditorContext = EditorContext()): KeyboardLayout {
        val rows = listOf(
            KeyboardRow("~`|•√π÷×§Δ".map { symbolKey(it.toString()) }),
            KeyboardRow("£¢€¥^°={}\\".map { symbolKey(it.toString()) }),
            KeyboardRow(
                listOf(
                    symbolToggleKey(1f),
                    symbolKey("%"),
                    symbolKey("©"),
                    symbolKey("®"),
                    symbolKey("™"),
                    // 日本語の括弧。1 ページ目の ( ) の長押しにも全角の括弧が並ぶが、
                    // よく使う「はここから 1 タップで、」『』【】〈〉は長押しポップアップで出す。
                    // 記号ページは QWERTY 入力方式でフリック方向を扱わないため、
                    // 代替の括弧はフリックではなく長押しポップアップに載せる（#53）。
                    FlickKey(
                        label = "「」",
                        center = "「",
                        longPressPopup = listOf("」", "『", "』", "【", "】", "〈", "〉"),
                    ),
                    symbolKey("✓"),
                    symbolKey("["),
                    symbolKey("]"),
                    deleteKey(1f),
                ),
            ),
            KeyboardRow(
                withCursorKeys(
                    listOf(
                        kanaToggleKey(1.5f),
                        alphabetToggleKey(1.2f),
                        FlickKey(label = "<", center = "<", widthWeight = 0.9f),
                        spaceKey(4.0f),
                        FlickKey(label = ">", center = ">", widthWeight = 0.9f),
                        enterKey(editorContext, 1.5f),
                    ),
                ),
            ),
        )

        return KeyboardLayout(
            rows = rows,
            inputBehavior = InputBehavior.QWERTY,
            enterAction = editorContext.enterAction,
            mode = KeyboardMode.SYMBOL_2,
        )
    }

    // ---------------- モード別の組み立て ----------------

    /**
     * モード指定の組み立て（Enter アクション等を反映）。
     *
     * かなは [kanaArrangement] で配列を選べる（フリック / かな QWERTY / かな Dvorak）。
     * QWERTY / Dvorak を選んだときは英字配列をかなページとして描くので、入力方式は
     * [InputBehavior.QWERTY] になる。英字と記号ページは従来どおり。かな QWERTY だけは
     * ローマ字で `ー` を打てるよう、ホーム行右端に長音キーを足す。
     */
    fun forMode(
        mode: KeyboardMode,
        shiftState: ShiftState = ShiftState.OFF,
        numberRow: Boolean = true,
        editorContext: EditorContext = EditorContext(),
        use12KeyAlphabet: Boolean = false,
        arrangement: AlphabetArrangement =
            if (use12KeyAlphabet) AlphabetArrangement.TWELVE_KEY else AlphabetArrangement.QWERTY,
        kanaArrangement: KanaArrangement = KanaArrangement.FLICK,
        isComposing: Boolean = false,
        isSegmentConverting: Boolean = false,
    ): KeyboardLayout = when (mode) {
        KeyboardMode.KANA -> when (kanaArrangement) {
            KanaArrangement.FLICK -> KeyboardLayout(
                kanaRows(editorContext, isComposing, isSegmentConverting),
            )

            KanaArrangement.QWERTY -> alphabetQwerty(
                shiftState = shiftState,
                numberRow = numberRow,
                editorContext = editorContext,
                arrangement = AlphabetArrangement.QWERTY,
                longVowelInHomeRow = true,
                spaceLabel = kanaSpaceLabel(isComposing),
            )

            KanaArrangement.DVORAK -> alphabetQwerty(
                shiftState = shiftState,
                numberRow = numberRow,
                editorContext = editorContext,
                arrangement = AlphabetArrangement.DVORAK,
                spaceLabel = kanaSpaceLabel(isComposing),
            )
        }

        KeyboardMode.ALPHABET -> alphabet(
            shiftState = shiftState,
            numberRow = numberRow,
            editorContext = editorContext,
            arrangement = arrangement,
        )

        KeyboardMode.NUMBER -> KeyboardLayout(
            numberRows(editorContext, isComposing),
            mode = KeyboardMode.NUMBER,
        )
        KeyboardMode.SYMBOL -> symbolPage1(editorContext)
        KeyboardMode.SYMBOL_2 -> symbolPage2(editorContext)
    }.copy(mode = mode)

    /**
     * かなローマ字ページのスペースキーのラベル。
     *
     * 英字ページの `Space` と同じ見た目だが、押すとかなの変換・空白になるので
     * 「日本語」/「変換」と出してモードの取り違えを防ぐ。
     */
    private fun kanaSpaceLabel(isComposing: Boolean): String =
        if (isComposing) "変換" else "日本語"

    /** 既存互換オーバーロード。 */
    fun forMode(mode: KeyboardMode): KeyboardLayout =
        forMode(mode = mode, shiftState = ShiftState.OFF)
}
