package com.nayuta.ime.converter.dict

/**
 * ユーザー辞書に登録する語の品詞。
 *
 * 宣言順がそのまま候補の優先順位になる（固有名詞 → 人名 → 地名 → 名詞 → その他）。
 * 名前（固有名詞・人名・地名）は読みから推測できないため、候補欄で先頭に置く。
 *
 * TSV へは [id] を 3 列目に書き出す。既定の [NOUN] は列ごと省くので、
 * 品詞を知らない旧バージョンでも 2 列の TSV として読める。
 */
enum class UserPos(val id: String, val label: String) {
    PROPER_NOUN("proper", "固有名詞"),
    PERSON("person", "人名"),
    PLACE("place", "地名"),
    NOUN("noun", "名詞"),
    OTHER("other", "その他"),
    ;

    /** 読みから推測できない語（先頭固定にする）。 */
    val isProper: Boolean
        get() = this == PROPER_NOUN || this == PERSON || this == PLACE

    /** 一覧で品詞を押したときに切り替わる次の品詞。 */
    fun next(): UserPos = entries[(ordinal + 1) % entries.size]

    companion object {
        /** 登録時の既定。 */
        val DEFAULT = NOUN

        /** 保存値から復元する。未知の値は既定に落とす。 */
        fun ofId(id: String?): UserPos = entries.firstOrNull { it.id == id } ?: DEFAULT
    }
}
