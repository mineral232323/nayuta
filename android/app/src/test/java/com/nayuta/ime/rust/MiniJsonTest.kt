package com.nayuta.ime.rust

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [MiniJson] の往復と壊れた入力への耐性。
 *
 * Rust とやり取りする JSON はここでしか組み立てないので、
 * 「数値の字面」「日本語」「入れ子」の 3 点を重点的に見る。
 */
class MiniJsonTest {

    @Test
    fun `数値は字面のまま往復する`() {
        val text = "{\"live_conversion_ms\":500,\"flick_sensitivity\":2,\"last_update_check_ms\":0}"

        val parsed = MiniJson.parseObject(text)

        assertEquals(500, MiniJson.int(parsed["live_conversion_ms"]))
        assertEquals(2, MiniJson.int(parsed["flick_sensitivity"]))
        assertEquals(0L, MiniJson.long(parsed["last_update_check_ms"]))
        // 0 が 0.0 になると Rust の u64 が読めなくなる。
        assertEquals(text, MiniJson.write(parsed))
    }

    @Test
    fun `日本語と入れ子を往復する`() {
        val value = MiniJson.obj(
            "theme" to "dark",
            "android" to MiniJson.obj("key_height" to "small", "last_notified_tag" to "v0.3.5@abc"),
            "notes" to "リリースノート\n2 行目",
        )

        val round = MiniJson.parseObject(MiniJson.write(value))

        assertEquals("dark", MiniJson.string(round["theme"]))
        assertEquals("small", MiniJson.string(MiniJson.asObject(round["android"])["key_height"]))
        assertEquals(
            "v0.3.5@abc",
            MiniJson.string(MiniJson.asObject(round["android"])["last_notified_tag"]),
        )
        assertEquals("リリースノート\n2 行目", MiniJson.string(round["notes"]))
    }

    @Test
    fun `配列と null と真偽値を読める`() {
        val parsed = MiniJson.parseObject(
            "{\"candidates\":[\"今日\",\"京\"],\"apk_name\":null,\"available\":true}",
        )

        assertEquals(listOf("今日", "京"), MiniJson.asArray(parsed["candidates"]).map { it as String })
        assertNull(MiniJson.string(parsed["apk_name"]))
        assertEquals(true, MiniJson.bool(parsed["available"]))
        assertTrue(MiniJson.asArray(parsed["missing"]).isEmpty())
    }

    @Test
    fun `壊れた入力でも例外を投げない`() {
        assertTrue(MiniJson.parseObject("").isEmpty())
        assertTrue(MiniJson.parseObject("{not json}").isEmpty())
        // 途中で切れた値は null として読む（例外にはしない）。
        assertNull(MiniJson.string(MiniJson.parseObject("{\"a\":")["a"]))
        // 途中まで読めた配列は、読めた分だけ返す。
        assertEquals(2, MiniJson.parseArray("[1,2").size)
        // 空配列は「変換結果なし」として扱える。
        assertTrue(MiniJson.parseArray("").isEmpty())
        assertTrue(MiniJson.parseArray("[]").isEmpty())
    }

    @Test
    fun `制御文字はエスケープする`() {
        val json = MiniJson.write(mapOf("k" to "a\u0001b"))

        assertEquals("{\"k\":\"a\\u0001b\"}", json)
        assertEquals("a\u0001b", MiniJson.string(MiniJson.parseObject(json)["k"]))
    }

    @Test
    fun `実数と小数の字面を保つ`() {
        val parsed = MiniJson.parseObject("{\"ambiguity_score\":1.5}")

        assertEquals(1.5, MiniJson.double(parsed["ambiguity_score"])!!, 1e-9)
        assertEquals("{\"ambiguity_score\":1.5}", MiniJson.write(parsed))
    }
}
