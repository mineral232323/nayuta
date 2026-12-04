package com.nayuta.ime.debug

/**
 * デバッグ API 用の最小 JSON 実装。
 *
 * 端末側（`org.json`）と JVM 単体テストで同じコードを使いたいので、
 * Android に依存しない純 Kotlin で書いている。外部依存も増えない。
 *
 * - 出力は **非 ASCII をそのまま出す**（日本語のデバッグ結果を読めるように）
 * - オブジェクトは挿入順を保つ（差分を見やすくするため）
 * - 深さ上限つき（壊れた入力でスタックを溢れさせない）
 */
sealed class Json {

    data class Obj(val fields: LinkedHashMap<String, Json> = LinkedHashMap()) : Json() {
        operator fun get(key: String): Json? = fields[key]

        fun put(key: String, value: Json): Obj {
            fields[key] = value
            return this
        }

        fun put(key: String, value: Any?): Obj = put(key, from(value))

        val size: Int get() = fields.size
    }

    data class Arr(val items: MutableList<Json> = mutableListOf()) : Json() {
        val size: Int get() = items.size

        fun add(value: Json): Arr {
            items.add(value)
            return this
        }

        fun add(value: Any?): Arr = add(from(value))
    }

    data class Str(val value: String) : Json()

    /** 数値は元の表記を保つ（`1` と `1.0` を取り違えないため）。 */
    data class Num(val raw: String) : Json() {
        val double: Double get() = raw.toDoubleOrNull() ?: 0.0
        val int: Int get() = raw.toIntOrNull() ?: double.toInt()
        val long: Long get() = raw.toLongOrNull() ?: double.toLong()
    }

    data class Bool(val value: Boolean) : Json()

    object Null : Json()

    // ------------------------------------------------------------------
    // 読み取りヘルパ
    // ------------------------------------------------------------------

    fun asString(): String? = (this as? Str)?.value
    fun asNumber(): Double? = (this as? Num)?.double
    fun asInt(): Int? = (this as? Num)?.int
    fun asBool(): Boolean? = (this as? Bool)?.value
    fun asObj(): Obj? = this as? Obj
    fun asArr(): Arr? = this as? Arr

    fun string(key: String): String? = (asObj()?.fields?.get(key) as? Str)?.value
    fun int(key: String): Int? = (asObj()?.fields?.get(key) as? Num)?.int
    fun number(key: String): Double? = (asObj()?.fields?.get(key) as? Num)?.double
    fun bool(key: String): Boolean? = (asObj()?.fields?.get(key) as? Bool)?.value
    fun obj(key: String): Obj? = asObj()?.fields?.get(key) as? Obj
    fun arr(key: String): Arr? = asObj()?.fields?.get(key) as? Arr

    /** `a.b.0.c` のようなパスで辿る。無ければ null。 */
    fun at(path: String): Json? {
        if (path.isEmpty()) return this
        var current: Json? = this
        for (part in path.split('.')) {
            current = when (val c = current) {
                is Obj -> c.fields[part]
                is Arr -> part.toIntOrNull()?.let { c.items.getOrNull(it) }
                else -> null
            } ?: return null
        }
        return current
    }

    // ------------------------------------------------------------------
    // 出力
    // ------------------------------------------------------------------

    fun encode(pretty: Boolean = false): String {
        val sb = StringBuilder()
        writeJson(sb, this, pretty, 0)
        return sb.toString()
    }

    override fun toString(): String = encode()

    companion object {
        fun from(value: Any?): Json = when (value) {
            null -> Null
            is Json -> value
            is Boolean -> Bool(value)
            is String -> Str(value)
            is Char -> Str(value.toString())
            is Int -> Num(value.toString())
            is Long -> Num(value.toString())
            is Short -> Num(value.toString())
            is Byte -> Num(value.toString())
            is Float -> if (value.isFinite()) Num(value.toString()) else Null
            is Double -> if (value.isFinite()) Num(value.toString()) else Null
            is Map<*, *> -> Obj().also { obj ->
                for ((k, v) in value) obj.fields[k.toString()] = from(v)
            }

            is Iterable<*> -> Arr().also { arr -> for (v in value) arr.items.add(from(v)) }
            is Array<*> -> Arr().also { arr -> for (v in value) arr.items.add(from(v)) }
            is IntArray -> Arr().also { arr -> for (v in value) arr.items.add(from(v)) }
            is LongArray -> Arr().also { arr -> for (v in value) arr.items.add(from(v)) }
            is BooleanArray -> Arr().also { arr -> for (v in value) arr.items.add(from(v)) }
            is DoubleArray -> Arr().also { arr -> for (v in value) arr.items.add(from(v)) }
            else -> Str(value.toString())
        }
    }
}

/** `json("key" to value, ...)` の形で書けるようにする。 */
fun json(vararg pairs: Pair<String, Any?>): Json.Obj {
    val obj = Json.Obj()
    for ((key, value) in pairs) obj.fields[key] = Json.from(value)
    return obj
}

fun jsonArray(vararg values: Any?): Json.Arr {
    val arr = Json.Arr()
    for (value in values) arr.items.add(Json.from(value))
    return arr
}

private fun writeJson(sb: StringBuilder, value: Json, pretty: Boolean, depth: Int) {
    when (value) {
        is Json.Null -> sb.append("null")
        is Json.Bool -> sb.append(if (value.value) "true" else "false")
        is Json.Num -> sb.append(value.raw)
        is Json.Str -> writeJsonString(sb, value.value)
        is Json.Arr -> {
            if (value.items.isEmpty()) {
                sb.append("[]")
                return
            }
            sb.append('[')
            value.items.forEachIndexed { index, item ->
                if (index > 0) sb.append(',')
                if (pretty) {
                    sb.append('\n')
                    writeIndent(sb, depth + 1)
                }
                writeJson(sb, item, pretty, depth + 1)
            }
            if (pretty) {
                sb.append('\n')
                writeIndent(sb, depth)
            }
            sb.append(']')
        }

        is Json.Obj -> {
            if (value.fields.isEmpty()) {
                sb.append("{}")
                return
            }
            sb.append('{')
            var first = true
            for ((key, item) in value.fields) {
                if (!first) sb.append(',')
                first = false
                if (pretty) {
                    sb.append('\n')
                    writeIndent(sb, depth + 1)
                }
                writeJsonString(sb, key)
                sb.append(if (pretty) ": " else ":")
                writeJson(sb, item, pretty, depth + 1)
            }
            if (pretty) {
                sb.append('\n')
                writeIndent(sb, depth)
            }
            sb.append('}')
        }
    }
}

private fun writeIndent(sb: StringBuilder, depth: Int) {
    repeat(depth) { sb.append("  ") }
}

private fun writeJsonString(sb: StringBuilder, text: String) {
    sb.append('"')
    for (ch in text) {
        when (ch) {
            '"' -> sb.append("\\\"")
            '\\' -> sb.append("\\\\")
            '\n' -> sb.append("\\n")
            '\r' -> sb.append("\\r")
            '\t' -> sb.append("\\t")
            '\b' -> sb.append("\\b")
            '\u000C' -> sb.append("\\f")
            else -> if (ch < ' ') {
                sb.append("\\u")
                sb.append(ch.code.toString(16).padStart(4, '0'))
            } else {
                sb.append(ch)
            }
        }
    }
    sb.append('"')
}

class JsonException(message: String, val position: Int) :
    RuntimeException("$message (at $position)")

/** 再帰下降の JSON パーサ。 */
object JsonParser {

    private const val MAX_DEPTH = 128

    fun parse(text: String): Json {
        val parser = Parser(text)
        val value = parser.parseValue(0)
        parser.skipWhitespace()
        if (!parser.atEnd()) throw JsonException("unexpected trailing characters", parser.position)
        return value
    }

    private class Parser(private val text: String) {
        var position: Int = 0
            private set

        fun atEnd(): Boolean = position >= text.length

        fun skipWhitespace() {
            while (position < text.length && text[position].isWhitespace()) position++
        }

        fun parseValue(depth: Int): Json {
            if (depth > MAX_DEPTH) throw JsonException("nesting too deep", position)
            skipWhitespace()
            if (atEnd()) throw JsonException("unexpected end of input", position)
            return when (val ch = text[position]) {
                '{' -> parseObject(depth)
                '[' -> parseArray(depth)
                '"' -> Json.Str(parseString())
                't' -> parseLiteral("true", Json.Bool(true))
                'f' -> parseLiteral("false", Json.Bool(false))
                'n' -> parseLiteral("null", Json.Null)
                else -> if (ch == '-' || ch.isDigit()) {
                    parseNumber()
                } else {
                    throw JsonException("unexpected character '$ch'", position)
                }
            }
        }

        private fun parseLiteral(literal: String, value: Json): Json {
            if (!text.startsWith(literal, position)) {
                throw JsonException("expected $literal", position)
            }
            position += literal.length
            return value
        }

        private fun parseObject(depth: Int): Json {
            position++ // {
            val obj = Json.Obj()
            skipWhitespace()
            if (peek() == '}') {
                position++
                return obj
            }
            while (true) {
                skipWhitespace()
                if (peek() != '"') throw JsonException("expected object key", position)
                val key = parseString()
                skipWhitespace()
                expect(':')
                obj.fields[key] = parseValue(depth + 1)
                skipWhitespace()
                when (peek()) {
                    ',' -> position++
                    '}' -> {
                        position++
                        return obj
                    }

                    else -> throw JsonException("expected ',' or '}'", position)
                }
            }
        }

        private fun parseArray(depth: Int): Json {
            position++ // [
            val arr = Json.Arr()
            skipWhitespace()
            if (peek() == ']') {
                position++
                return arr
            }
            while (true) {
                arr.items.add(parseValue(depth + 1))
                skipWhitespace()
                when (peek()) {
                    ',' -> position++
                    ']' -> {
                        position++
                        return arr
                    }

                    else -> throw JsonException("expected ',' or ']'", position)
                }
            }
        }

        private fun parseString(): String {
            expect('"')
            val sb = StringBuilder()
            while (true) {
                if (atEnd()) throw JsonException("unterminated string", position)
                val ch = text[position++]
                when (ch) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        if (atEnd()) throw JsonException("unterminated escape", position)
                        when (val esc = text[position++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (position + 4 > text.length) {
                                    throw JsonException("invalid unicode escape", position)
                                }
                                val hex = text.substring(position, position + 4)
                                val code = hex.toIntOrNull(16)
                                    ?: throw JsonException("invalid unicode escape", position)
                                sb.append(code.toChar())
                                position += 4
                            }

                            else -> throw JsonException("invalid escape '\\$esc'", position)
                        }
                    }

                    else -> sb.append(ch)
                }
            }
        }

        private fun parseNumber(): Json.Num {
            val start = position
            if (peek() == '-') position++
            while (!atEnd() && text[position].isDigit()) position++
            if (!atEnd() && text[position] == '.') {
                position++
                while (!atEnd() && text[position].isDigit()) position++
            }
            if (!atEnd() && (text[position] == 'e' || text[position] == 'E')) {
                position++
                if (!atEnd() && (text[position] == '+' || text[position] == '-')) position++
                while (!atEnd() && text[position].isDigit()) position++
            }
            val raw = text.substring(start, position)
            if (raw.isEmpty() || raw == "-") throw JsonException("invalid number", start)
            return Json.Num(raw)
        }

        private fun peek(): Char {
            if (atEnd()) throw JsonException("unexpected end of input", position)
            return text[position]
        }

        private fun expect(ch: Char) {
            if (atEnd() || text[position] != ch) {
                throw JsonException("expected '$ch'", position)
            }
            position++
        }
    }
}
