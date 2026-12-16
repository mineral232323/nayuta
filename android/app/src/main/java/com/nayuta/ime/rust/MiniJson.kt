package com.nayuta.ime.rust

/**
 * `libnayuta_android.so` と JSON をやり取りするための最小実装。
 *
 * `org.json` を使うと Robolectric 以外の JVM 単体テストで android.jar のスタブに当たって
 * 落ちるため、プラットフォーム非依存の純 Kotlin で持つ。扱うのは
 * `NayutaConfig` / `Segment` / `UserDictEntry` など形の決まった JSON だけなので、
 * 汎用ライブラリを足すより小さい。
 *
 * - オブジェクトは挿入順を保つ（`config.toml` の差分を読みやすくするため）
 * - 数値は**字面のまま**保持する（`0` を `0.0` にすると Rust 側の `u64` が読めない）
 * - 深さ上限つき（壊れた入力でスタックを溢れさせない）
 * - 不正な入力でも例外を投げず `null` を返す（JNI 境界の値をそのまま渡せる）
 */
internal object MiniJson {

    /** JSON として読む深さの上限。 */
    private const val MAX_DEPTH = 32

    /** 数値を字面のまま保持する。`1` と `1.0` を取り違えないため。 */
    class RawNumber(val raw: String) {
        val int: Int? get() = raw.toIntOrNull() ?: raw.toDoubleOrNull()?.toInt()
        val long: Long? get() = raw.toLongOrNull() ?: raw.toDoubleOrNull()?.toLong()
        val double: Double? get() = raw.toDoubleOrNull()
    }

    /** 挿入順を保つ JSON オブジェクトを作る。 */
    fun obj(vararg pairs: Pair<String, Any?>): MutableMap<String, Any?> =
        LinkedHashMap<String, Any?>(pairs.size).apply {
            for ((key, value) in pairs) put(key, value)
        }

    /** 文字列を読む。 */
    fun parse(text: String): Any? = Parser(text).run {
        skipWhitespace()
        val value = if (atEnd()) null else parseValue(0)
        value
    }

    /** オブジェクトとして読む（読めなければ空）。 */
    fun parseObject(text: String): MutableMap<String, Any?> = asObject(parse(text))

    /** 配列として読む（読めなければ空）。 */
    fun parseArray(text: String): List<Any?> = asArray(parse(text))

    /** `Map` を書き出す。 */
    fun write(value: Any?): String = StringBuilder().also { writeValue(it, value, 0) }.toString()

    /** JSON オブジェクトとして見る（違えば空）。 */
    @Suppress("UNCHECKED_CAST")
    fun asObject(value: Any?): MutableMap<String, Any?> =
        value as? MutableMap<String, Any?> ?: LinkedHashMap()

    /** JSON 配列として見る（違えば空）。 */
    fun asArray(value: Any?): List<Any?> =
        value as? List<Any?> ?: emptyList()

    /** 文字列として見る。 */
    fun string(value: Any?): String? = value as? String

    /** 整数として見る（数値の字面・数値型のどちらでもよい）。 */
    fun int(value: Any?): Int? = when (value) {
        is RawNumber -> value.int
        is Int -> value
        is Long -> value.toInt()
        is Double -> value.toInt()
        else -> null
    }

    /** 長整数として見る。 */
    fun long(value: Any?): Long? = when (value) {
        is RawNumber -> value.long
        is Int -> value.toLong()
        is Long -> value
        is Double -> value.toLong()
        else -> null
    }

    /** 実数として見る。 */
    fun double(value: Any?): Double? = when (value) {
        is RawNumber -> value.double
        is Int -> value.toDouble()
        is Long -> value.toDouble()
        is Double -> value
        else -> null
    }

    /** 真偽値として見る。 */
    fun bool(value: Any?): Boolean? = value as? Boolean

    // ------------------------------------------------------------------
    // 書き出し
    // ------------------------------------------------------------------

    private fun writeValue(out: StringBuilder, value: Any?, depth: Int) {
        when (value) {
            null -> out.append("null")
            is Boolean -> out.append(if (value) "true" else "false")
            is RawNumber -> out.append(value.raw)
            is Int, is Long -> out.append(value.toString())
            is Double ->
                if (value.isFinite() && value == value.toLong().toDouble()) {
                    out.append(value.toLong())
                } else {
                    out.append(value)
                }
            is Float -> writeValue(out, value.toDouble(), depth)
            is String -> writeString(out, value)
            is Map<*, *> -> {
                out.append('{')
                var first = true
                for ((key, item) in value) {
                    if (!first) out.append(',')
                    first = false
                    writeString(out, key.toString())
                    out.append(':')
                    writeValue(out, item, depth + 1)
                }
                out.append('}')
            }
            is Iterable<*> -> {
                out.append('[')
                var first = true
                for (item in value) {
                    if (!first) out.append(',')
                    first = false
                    writeValue(out, item, depth + 1)
                }
                out.append(']')
            }
            is Array<*> -> writeValue(out, value.toList(), depth)
            else -> writeString(out, value.toString())
        }
    }

    private fun writeString(out: StringBuilder, text: String) {
        out.append('"')
        for (ch in text) {
            when (ch) {
                '"' -> out.append("\\\"")
                '\\' -> out.append("\\\\")
                '\n' -> out.append("\\n")
                '\r' -> out.append("\\r")
                '\t' -> out.append("\\t")
                '\b' -> out.append("\\b")
                '\u000C' -> out.append("\\f")
                else ->
                    if (ch < ' ') {
                        out.append("\\u").append(ch.code.toString(16).padStart(4, '0'))
                    } else {
                        // 日本語はそのまま出す（Rust 側も UTF-8 で読む）
                        out.append(ch)
                    }
            }
        }
        out.append('"')
    }

    // ------------------------------------------------------------------
    // 読み取り
    // ------------------------------------------------------------------

    private class Parser(private val text: String) {

        private var position = 0

        fun atEnd(): Boolean = position >= text.length

        fun skipWhitespace() {
            while (position < text.length && text[position].isWhitespace()) position++
        }

        fun parseValue(depth: Int): Any? {
            if (depth > MAX_DEPTH) return null
            skipWhitespace()
            if (atEnd()) return null
            return when (val ch = text[position]) {
                '{' -> parseObject(depth)
                '[' -> parseArray(depth)
                '"' -> parseString()
                't' -> parseLiteral("true", true)
                'f' -> parseLiteral("false", false)
                'n' -> parseLiteral("null", null)
                else ->
                    if (ch == '-' || ch in '0'..'9') parseNumber() else parseBareWord()
            }
        }

        private fun parseLiteral(literal: String, value: Any?): Any? {
            if (text.startsWith(literal, position)) {
                position += literal.length
                return value
            }
            return parseBareWord()
        }

        /** JSON として読めない語は `null`（呼び出し側は既定値へ落ちる）。 */
        private fun parseBareWord(): Any? {
            while (!atEnd() && text[position] != ',' && text[position] != '}' && text[position] != ']') {
                position++
            }
            return null
        }

        private fun parseObject(depth: Int): MutableMap<String, Any?> {
            val out = LinkedHashMap<String, Any?>()
            position++ // '{'
            skipWhitespace()
            if (!atEnd() && text[position] == '}') {
                position++
                return out
            }
            while (!atEnd()) {
                skipWhitespace()
                if (atEnd()) break
                if (text[position] == '}') {
                    position++
                    break
                }
                if (text[position] == ',') {
                    position++
                    continue
                }
                if (text[position] != '"') {
                    parseBareWord()
                    break
                }
                val key = parseString() ?: break
                skipWhitespace()
                if (atEnd() || text[position] != ':') break
                position++
                out[key] = parseValue(depth + 1)
                skipWhitespace()
            }
            return out
        }

        private fun parseArray(depth: Int): List<Any?> {
            val out = ArrayList<Any?>()
            position++ // '['
            skipWhitespace()
            if (!atEnd() && text[position] == ']') {
                position++
                return out
            }
            while (!atEnd()) {
                skipWhitespace()
                if (atEnd()) break
                if (text[position] == ']') {
                    position++
                    break
                }
                if (text[position] == ',') {
                    position++
                    continue
                }
                out.add(parseValue(depth + 1))
                skipWhitespace()
            }
            return out
        }

        private fun parseString(): String? {
            if (atEnd() || text[position] != '"') return null
            position++
            val out = StringBuilder()
            while (!atEnd()) {
                when (val ch = text[position]) {
                    '"' -> {
                        position++
                        return out.toString()
                    }
                    '\\' -> {
                        position++
                        if (atEnd()) return out.toString()
                        when (val escaped = text[position]) {
                            '"' -> out.append('"')
                            '\\' -> out.append('\\')
                            '/' -> out.append('/')
                            'b' -> out.append('\b')
                            'f' -> out.append('\u000C')
                            'n' -> out.append('\n')
                            'r' -> out.append('\r')
                            't' -> out.append('\t')
                            'u' -> {
                                val hex = text.substring(
                                    (position + 1).coerceAtMost(text.length),
                                    (position + 5).coerceAtMost(text.length),
                                )
                                position += hex.length
                                out.append(hex.toIntOrNull(16)?.toChar() ?: '?')
                            }
                            else -> out.append(escaped)
                        }
                        position++
                    }
                    else -> {
                        out.append(ch)
                        position++
                    }
                }
            }
            return out.toString()
        }

        private fun parseNumber(): RawNumber {
            val start = position
            if (!atEnd() && text[position] == '-') position++
            while (!atEnd() && text[position] in '0'..'9') position++
            if (!atEnd() && text[position] == '.') {
                position++
                while (!atEnd() && text[position] in '0'..'9') position++
            }
            if (!atEnd() && (text[position] == 'e' || text[position] == 'E')) {
                position++
                if (!atEnd() && (text[position] == '+' || text[position] == '-')) position++
                while (!atEnd() && text[position] in '0'..'9') position++
            }
            return RawNumber(text.substring(start, position))
        }
    }
}
