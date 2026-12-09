package com.nayuta.ime.converter

/**
 * Nayuta の変換エンジンと Android 側の唯一の接点。
 *
 * 設計書 docs/design.md §4 の「①候補生成 (単語ラティス + Viterbi) → ②BERT 採点 →
 * ③再ランク」は、すべてこの 1 メソッドの向こう側に隠す。UI 側 (service / view) は
 * `convert()` が候補文字列のリストを返すことだけを知っていればよい。
 *
 * 実装差し替えは [Converters.create] の 1 箇所だけで済む。
 *
 * ## 契約
 * - [reading] はひらがなのみの読み列（例: `"きょうはいいてんき"`）。
 * - [context] は変換対象より前の文脈文字列（最大 64 文字程度、無ければ空文字）。
 *   文脈は「直前の確定済みテキスト」で、読み自体は含まない。
 * - 戻り値は**優先順の候補リスト**。空リストは「候補なし」を意味し、
 *   UI 側は読みをそのまま表示・確定する。
 * - 呼び出しはメインスレッド外（単一スレッドの executor）から行われる前提。
 *   実装はブロッキングしてよい（ONNX 推論をそのまま書ける）。
 */
interface Converter {
    fun convert(reading: String, context: String): List<String>

    /** 右文脈付きの候補変換。対応していない実装は従来どおり [convert] へ委譲する。 */
    fun convert(reading: String, context: String, rightContext: String): List<String> =
        convert(reading, context)

    /**
     * 読みを単語単位に区切り、各語の候補を返す（単語ごとの変換モード用）。
     *
     * `convert()` が「文章全体の候補」を返すのに対し、こちらは
     * 「どこで区切るか」と「各語の候補」を返す。UI 側は選択中の語の候補だけを出す。
     */
    fun segments(reading: String, context: String): List<Segment>

    /** 右文脈付きの文節分割。対応していない実装は従来どおり [segments] へ委譲する。 */
    fun segments(reading: String, context: String, rightContext: String): List<Segment> =
        segments(reading, context)

    /** 読み 1 語分の表記候補（区切りを手動で変えたときの引き直しに使う）。 */
    fun candidatesFor(reading: String): List<String>

    /**
     * 手動選択した表記をユーザー辞書へ自動登録してよいか。
     * システム辞書や英単語辞書に既存の一般語は false を返し、同音異義語の強制固定を防ぐ。
     */
    fun shouldAutoLearnUserWord(reading: String, surface: String): Boolean = true

    /**
     * 確定した内容から「薄い層」をオンライン更新する。
     * 対応していない実装は何もしなくてよい。
     */
    fun learn(context: String, reading: String, candidates: List<String>, chosen: Int) {}
}

/**
 * 単語 1 つ分。[start] / [end] は読み文字列の添字。
 * [candidates] はその語の表記候補（優先順、0 番目はライブ変換が採用した表記）。
 *
 * [ambiguous] と [ambiguityScore] はベータ機能「曖昧な語だけ候補を出す」用の情報で、
 * 既存実装が返さない場合は既定値のまま（＝自信あり）でよい。
 */
data class Segment(
    val start: Int,
    val end: Int,
    val candidates: List<String>,
    /** 候補が接戦など「曖昧（誤変換の可能性がある）」と判定されたか。 */
    val ambiguous: Boolean = false,
    /** 曖昧さスコア（大きいほど迷っている。フォールバック先選択に使う）。 */
    val ambiguityScore: Float = 0f,
)
