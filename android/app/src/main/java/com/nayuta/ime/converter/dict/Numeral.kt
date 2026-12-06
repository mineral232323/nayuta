package com.nayuta.ime.converter.dict

/**
 * 日本語の数詞読み（ひらがな）を算用数字表記に変換するトランスデューサ。
 *
 * Python 側 `train/numeral.py` と同一の規則で、複数桁・複合数詞（例:
 * `せんきゅうひゃくきゅうじゅういち` → `1991`, `さんびゃく` → `300`,
 * `よんじゅうご` → `45`）のみをラティス候補へ補う。
 * `に`（助詞）・`せん`（線）等の単一曖昧語は誤変換を防ぐため対象外とする。
 */
internal object Numeral {

    /** 数詞候補に与える既定コスト（1/100 nat 単位 = 12.00 nat）。 */
    const val DEFAULT_NUMERAL_COST: Int = 1200

    private data class ReadingVal(val reading: String, val value: Long)

    private val SINGLE_DIGITS = listOf(
        ReadingVal("きゅう", 9),
        ReadingVal("しち", 7),
        ReadingVal("なな", 7),
        ReadingVal("はち", 8),
        ReadingVal("よん", 4),
        ReadingVal("ろく", 6),
        ReadingVal("いち", 1),
        ReadingVal("さん", 3),
        ReadingVal("ご", 5),
        ReadingVal("く", 9),
        ReadingVal("し", 4),
        ReadingVal("に", 2),
    )

    private val HUNDREDS = listOf(
        ReadingVal("きゅうひゃく", 900),
        ReadingVal("はっぴゃく", 800),
        ReadingVal("ななひゃく", 700),
        ReadingVal("ろっぴゃく", 600),
        ReadingVal("さんびゃく", 300),
        ReadingVal("よんひゃく", 400),
        ReadingVal("にひゃく", 200),
        ReadingVal("ごひゃく", 500),
        ReadingVal("ひゃく", 100),
    )

    private val THOUSANDS = listOf(
        ReadingVal("きゅうせん", 9000),
        ReadingVal("はっせん", 8000),
        ReadingVal("ななせん", 7000),
        ReadingVal("ろくせん", 6000),
        ReadingVal("よんせん", 4000),
        ReadingVal("さんぜん", 3000),
        ReadingVal("いっせん", 1000),
        ReadingVal("にせん", 2000),
        ReadingVal("ごせん", 5000),
        ReadingVal("せん", 1000),
    )

    private val TEN_MULTS = listOf(
        ReadingVal("きゅう", 9),
        ReadingVal("はち", 8),
        ReadingVal("なな", 7),
        ReadingVal("ろく", 6),
        ReadingVal("よん", 4),
        ReadingVal("さん", 3),
        ReadingVal("ご", 5),
        ReadingVal("に", 2),
    )

    private data class Under10000(
        val value: Long,
        val nextPos: Int,
        val parts: Int,
        val ambigSingle: Boolean,
    )

    private fun parseUnder10000(s: String, pos: Int): Under10000? {
        val n = s.length
        if (pos >= n) return null
        var value = 0L
        var parts = 0
        var ambigSingle = false
        var cur = pos

        for ((rd, v) in THOUSANDS) {
            if (s.startsWith(rd, cur)) {
                value += v
                cur += rd.length
                parts++
                if (rd == "せん") ambigSingle = true
                break
            }
        }

        for ((rd, v) in HUNDREDS) {
            if (s.startsWith(rd, cur)) {
                value += v
                cur += rd.length
                parts++
                ambigSingle = false
                break
            }
        }

        var matchedTen = false
        for ((rd, mult) in TEN_MULTS) {
            val prefix = rd + "じゅう"
            if (s.startsWith(prefix, cur)) {
                value += mult * 10L
                cur += prefix.length
                parts++
                matchedTen = true
                ambigSingle = false
                break
            }
        }
        if (!matchedTen && s.startsWith("じゅう", cur)) {
            value += 10L
            cur += 3
            parts++
            if (parts == 1) ambigSingle = true
        }

        for ((rd, d) in SINGLE_DIGITS) {
            if (s.startsWith(rd, cur)) {
                value += d
                cur += rd.length
                parts++
                ambigSingle = (parts == 1)
                break
            }
        }

        if (parts == 0) return null
        if (parts > 1) ambigSingle = false
        return Under10000(value, cur, parts, ambigSingle)
    }

    /**
     * 複合数詞（例: `1991`, `300`, `45`, `100`）であれば算用数字文字列を返す。
     * 単一の曖昧数詞（`に`, `ご`, `じゅう`, `せん` 等）や非数詞は `null`。
     */
    fun parseCompound(reading: String): String? {
        if (reading.isEmpty()) return null
        val n = reading.length
        var pos = 0
        var total = 0L
        var totalParts = 0
        var isAmbigSingle = false

        if ("おく" in reading) {
            val p = parseUnder10000(reading, pos)
            if (p != null && reading.startsWith("おく", p.nextPos)) {
                total += p.value * 100_000_000L
                pos = p.nextPos + 2
                totalParts += p.parts + 1
            }
        }

        if ("まん" in reading.substring(pos)) {
            val p = parseUnder10000(reading, pos)
            if (p != null && reading.startsWith("まん", p.nextPos)) {
                total += p.value * 10_000L
                pos = p.nextPos + 2
                totalParts += p.parts + 1
            }
        }

        if (pos < n) {
            val p = parseUnder10000(reading, pos) ?: return null
            if (p.nextPos != n) return null
            total += p.value
            pos = p.nextPos
            totalParts += p.parts
            isAmbigSingle = if (totalParts == p.parts) p.ambigSingle else false
        } else if (totalParts == 0) {
            return null
        }

        if (pos != n || total <= 0L) return null
        val isCompound = (totalParts >= 2) || (!isAmbigSingle)
        return if (isCompound) total.toString() else null
    }
}
