package com.nayuta.ime.keyboard

/**
 * フリック方向。
 *
 * 12 キーかな配列の母音は **中央=あ / 左=い / 上=う / 右=え / 下=お**:
 * ```
 *        う
 *   い ← あ → え
 *        お
 * ```
 */
enum class FlickDirection {
    CENTER,
    UP,
    RIGHT,
    LEFT,
    DOWN,
}

/**
 * 英字キーボードの配列。
 *
 * - [QWERTY]: 一般的な QWERTY（既定）
 * - [DVORAK]: ホームポジション重視の Dvorak。QWERTY と同じ 4 段＋数字行の形で、
 *   英字の並びだけを差し替える
 * - [TWELVE_KEY]: 片手打ち向けの 12 キーフリック英字
 */
enum class AlphabetArrangement {
    QWERTY,
    DVORAK,
    TWELVE_KEY,
}

/**
 * かな入力（日本語入力）の配列。
 *
 * - [FLICK]: 12 キーフリック（既定）。キーはかなを直接出す
 * - [QWERTY] / [DVORAK]: かなページに英字配列を描き、打った英字をローマ字として
 *   セッションへ流してかなに変換する（`k` `a` → `か`）
 */
enum class KanaArrangement {
    FLICK,
    QWERTY,
    DVORAK,
}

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

/** Enter キーの種別（`EditorInfo.imeOptions` から判定）。 */
enum class EnterActionType {
    DONE,
    NEWLINE,
    SEARCH,
    SEND,
    GO,
    NEXT,
}

/** キーの視覚スタイル。描画側（Task C）が配色を決めるのに使う。 */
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

/**
 * フリック入力できるキー。`label` はキー上に大きく出す表示、
 * CENTER 以外の出力は母音の並び（左=い / 上=う / 右=え / 下=お）に対応する。
 *
 * 例: あ行 -> CENTER あ / LEFT い / UP う / RIGHT え / DOWN お
 */
data class FlickKey(
    override val label: String,
    val center: String = label,
    val up: String? = null,
    val right: String? = null,
    val left: String? = null,
    val down: String? = null,
    override val widthWeight: Float = 1f,
    /** 中央をダブルタップしたときの出力（例: 、 のキーで 。）。 */
    val doubleTapText: String? = null,
    /** キー右上に小さく表示する長押しヒント（例: 記号キーの "?" や数字行オフ時の "1"）。 */
    val longPressHint: String? = null,
    /** 長押し時に横並びポップアップで選択できる代替文字一覧。先頭が既定候補。 */
    val longPressPopup: List<String> = emptyList(),
) : KeySpec() {

    /** 指定方向の出力。未定義方向は null（= 何も入力しない）。 */
    fun output(direction: FlickDirection): String? = when (direction) {
        FlickDirection.CENTER -> center
        FlickDirection.UP -> up
        FlickDirection.RIGHT -> right
        FlickDirection.LEFT -> left
        FlickDirection.DOWN -> down
    }

    /** 方向ごとのサブラベル（描画用）。CENTER は label を大きく出すので含めない。 */
    val subLabels: List<Pair<FlickDirection, String>>
        get() = buildList {
            up?.let { add(FlickDirection.UP to it) }
            right?.let { add(FlickDirection.RIGHT to it) }
            left?.let { add(FlickDirection.LEFT to it) }
            down?.let { add(FlickDirection.DOWN to it) }
        }
}

/** 入力ではなく動作を起こすキー（削除・変換・空白・英数切替）。 */
data class FunctionKey(
    override val label: String,
    val action: KeyAction,
    override val widthWeight: Float = 1f,
    /** 長押ししたときの動作（任意）。 */
    val longPressAction: KeyAction? = null,
    /** 短時間に 2 回押したときの動作（任意）。 */
    val doubleTapAction: KeyAction? = null,
    /** フリック方向ごとの動作。未定義の方向は [action]（中央と同じ）。 */
    val flickActions: Map<FlickDirection, KeyAction> = emptyMap(),
    /** フリック方向のサブラベル（描画用）。 */
    val flickLabels: Map<FlickDirection, String> = emptyMap(),
    /** 描画時の見た目スタイル（Enter に ACCENT、Shift に ACTIVE / LOCKED 等）。 */
    val visualStyle: KeyVisualStyle = KeyVisualStyle.FUNCTION,
    /** スペースバーの左右スワイプ（カーソル移動）を有効にするか。 */
    val supportsHorizontalSwipe: Boolean = false,
    /** 左スワイプでの単語削除（Backspace 用）を有効にするか。 */
    val supportsSwipeDelete: Boolean = false,
) : KeySpec()

enum class KeyAction {
    DELETE,
    CONVERT,

    /** 文節変換中に 1 つ前の候補へ戻る（「変換」キーの上フリック）。 */
    PREVIOUS_CANDIDATE,
    SPACE,
    MODE_TOGGLE,
    CURSOR_LEFT,
    CURSOR_RIGHT,
    CURSOR_UP,
    CURSOR_DOWN,
    ENTER,

    /** 直前の 1 文字を、文字種に応じて濁点化 or 小文字化する（トグル）。 */
    TRANSFORM,

    /** 直前の 1 文字を小文字化する（小゛キーの上フリック）。 */
    SMALL,

    /** 直前の 1 文字を濁点化する（小゛キーの左フリック）。 */
    DAKUTEN,

    /** 直前の 1 文字を半濁点化する（小゛キーの右フリック）。 */
    HANDAKUTEN,

    /** かな ⇄ 数字テンキー。 */
    NUMBER_TOGGLE,

    /** 数字テンキー → かな。 */
    KANA_TOGGLE,

    /** 変換候補の訂正（未実装・予約）。 */

    /** 英字の大文字/小文字切り替え。 */
    SHIFT,

    /** 英字 → 数字・記号（QWERTY 配列の記号ページ）。 */
    SYMBOL_TOGGLE,

    /** 数字・記号 → 英字。 */
    ALPHABET_TOGGLE,

    /** Shift ダブルタップによる CapsLock トグル。 */
    CAPS_LOCK,

    /** 記号 1 ページ目 ⇄ 記号 2 ページ目。 */
    SYMBOL_PAGE_2_TOGGLE,

    /** 英字モード内での QWERTY ⇄ 12 キー英字切替。 */
    ALPHABET_LAYOUT_TOGGLE,
}

/** キー 1 個の抽象。 */

/**
 * 何も描かない・何も入力しないスペーサー。QWERTY の段のずれを作るのに使う。
 */
data class SpacerKey(
    override val widthWeight: Float = 1f,
) : KeySpec() {
    override val label: String get() = ""
}

/** キー 1 個の抽象。`widthWeight` は行内での横幅比（左右の補助キーを細くする）。 */
sealed class KeySpec {
    abstract val label: String
    abstract val widthWeight: Float
}

/**
 * 単独の濁点・半濁点記号（U+309B / U+309C）。
 *
 * キーボードはこの文字をそのまま通知し、サービス側が直前のかなと合成する
 * （「か」+ ゛ -> 「が」）。リテラルを複数箇所に書くと文字コードがずれるので定数化する。
 */
object KanaMarks {
    const val DAKUTEN = "\u309B"
    const val HANDAKUTEN = "\u309C"
    const val DAKUTEN_CHAR = '\u309B'
    const val HANDAKUTEN_CHAR = '\u309C'
}

/**
 * 1 行分のキー列。`heightWeight` はキーボード内での行の高さ比
 * （かな行 = 1.0 に対して機能行を 0.78 などにする）。
 */
data class KeyboardRow(
    val keys: List<KeySpec>,
    val heightWeight: Float = 1f,
)

/**
 * キーボード全体のレイアウト定義。描画は FlickKeyboardView が行う。
 *
 * 本体の高さは [KeyboardLayoutCalculator.desiredHeightPx] がモードによらず一定に決めるので、
 * 配列ごとに高さの倍率は持たない（行数が違う配列は行の高さを `heightWeight` で配分する）。
 */
data class KeyboardLayout(
    val rows: List<KeyboardRow>,
    /** 入力方式。既定は FLICK（既存のかな・数字の挙動を変えない）。 */
    val inputBehavior: InputBehavior = InputBehavior.FLICK,
    /** 現在の Shift 状態（描画・テスト参照用）。 */
    val shiftState: ShiftState = ShiftState.OFF,
    /** 現在の Enter アクション種別（描画・テスト参照用）。 */
    val enterAction: EnterActionType = EnterActionType.DONE,
    /** このレイアウトが属する入力モード（「あa」インジケータの判定に使用）。 */
    val mode: KeyboardMode = KeyboardMode.KANA,
)

/** かな入力と英数入力のモード。 */
enum class KeyboardMode {
    KANA,
    ALPHABET,
    /** かなの「数字」キーから入る 12 キーのテンキー。 */
    NUMBER,
    /** 英字の「123」キーから入る 数字＋記号のページ。 */
    SYMBOL,

    /** 記号 2 ページ目（`=\<` など）。 */
    SYMBOL_2;

    /**
     * 直接入力（日本語の未確定読み・変換を通さない）モードか。
     *
     * [NUMBER] も直接入力に含める。テンキーの数字を未確定読みに積むと、金額欄のような
     * 数値入力欄でプリエディットを更新するたびにアプリ側が同じ数字を確定し直し、
     * 二重に入力されることがあるため（#35）。
     */
    val isDirectInput: Boolean
        get() = this == ALPHABET || this == SYMBOL || this == SYMBOL_2 || this == NUMBER

    fun toggled(): KeyboardMode = when (this) {
        KANA -> ALPHABET
        ALPHABET -> KANA
        NUMBER -> KANA
        SYMBOL -> ALPHABET
        SYMBOL_2 -> ALPHABET
    }
}
