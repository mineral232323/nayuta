package com.nayuta.ime.debug

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class JsonTest {

    @Test
    fun `encode keeps japanese readable`() {
        val encoded = json("reading" to "こんにちは", "n" to 3).encode()
        assertEquals("""{"reading":"こんにちは","n":3}""", encoded)
    }

    @Test
    fun `encode escapes control characters and quotes`() {
        val text = "a\"b\\c\nd\te\u0001"
        val encoded = json("s" to text).encode()
        assertEquals("""{"s":"a\"b\\c\nd\te\u0001"}""", encoded)
        val parsed = JsonParser.parse(encoded)
        assertEquals(text, parsed.string("s"))
    }

    @Test
    fun `pretty output is still parseable`() {
        val value = json(
            "ime" to json("reading" to "こ", "candidates" to listOf("甲", "乙")),
            "ok" to true,
            "none" to null,
        )
        val parsed = JsonParser.parse(value.encode(pretty = true))
        assertEquals("こ", parsed.at("ime.reading")?.asString())
        assertEquals(2, parsed.at("ime.candidates")?.asArr()?.size)
        assertEquals(true, parsed.at("ok")?.asBool())
        assertTrue(parsed.at("none") is Json.Null)
    }

    @Test
    fun `parse numbers keeps raw representation`() {
        val parsed = JsonParser.parse("""{"i":1,"f":1.5,"e":1e3,"neg":-2}""")
        assertEquals(1, parsed.int("i"))
        assertEquals(1.5, parsed.number("f")!!, 0.0)
        assertEquals(1000.0, parsed.number("e")!!, 0.0)
        assertEquals(-2, parsed.int("neg"))
    }

    @Test
    fun `parse unicode escapes`() {
        val parsed = JsonParser.parse("""{"s":"\u3053\u3093"}""")
        assertEquals("こん", parsed.string("s"))
    }

    @Test
    fun `at walks nested paths`() {
        val parsed = JsonParser.parse("""{"a":{"b":[{"c":7}]}}""")
        assertEquals(7, parsed.at("a.b.0.c")?.asInt())
        assertNull(parsed.at("a.b.1.c"))
        assertNull(parsed.at("a.x"))
    }

    @Test(expected = JsonException::class)
    fun `reject unterminated object`() {
        JsonParser.parse("""{"a":1""")
    }

    @Test(expected = JsonException::class)
    fun `reject trailing characters`() {
        JsonParser.parse("""{"a":1} x""")
    }

    @Test(expected = JsonException::class)
    fun `reject too deep nesting`() {
        JsonParser.parse("[".repeat(200) + "]".repeat(200))
    }

    @Test
    fun `from converts maps lists and primitives`() {
        val value = Json.from(
            linkedMapOf<String, Any?>(
                "list" to listOf(1, "x"),
                "flag" to false,
                "n" to 2L,
                "nan" to Double.NaN,
            ),
        )
        assertEquals(2, value.at("list")?.asArr()?.size)
        assertEquals(false, value.at("flag")?.asBool())
        assertEquals(2, value.at("n")?.asInt())
        assertTrue(value.at("nan") is Json.Null)
    }

    @Test
    fun `jsonEquals treats 1 and 1_0 as equal`() {
        assertTrue(CaseRunner.jsonEquals(Json.Num("1"), Json.Num("1.0")))
        assertFalse(CaseRunner.jsonEquals(Json.Num("1"), Json.Num("2")))
        assertTrue(CaseRunner.jsonEquals(Json.Str("こ"), Json.Str("こ")))
        assertFalse(CaseRunner.jsonEquals(Json.Str("こ"), null))
    }
}
