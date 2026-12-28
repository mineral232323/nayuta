package com.nayuta.ime.rust

import com.nayuta.ime.keyboard.SoftKeyAlt
import com.nayuta.ime.rust.NayutaRustBridge.InputActions
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * [InputActions.insertKanaAmbiguous] / [InputActions.keyCharAmbiguous] の JSON 形式。
 *
 * Rust 側（`nayuta-proto` の serde 外部タグ表現）に渡す文字列なので、
 * キー順まで含めて厳密に検証する。
 */
class InputActionsAmbiguousTest {

    @Test
    fun `insertKanaAmbiguous の JSON 形式`() {
        val json = InputActions.insertKanaAmbiguous("く", listOf(SoftKeyAlt("け", 900)))
        assertEquals(
            """{"InsertKanaAmbiguous":{"primary":"く","alts":[{"text":"け","penalty":900}]}}""",
            json,
        )
    }

    @Test
    fun `insertKanaAmbiguous は複数候補と空 alts のフォールバック`() {
        val json = InputActions.insertKanaAmbiguous(
            "く",
            listOf(SoftKeyAlt("け", 900), SoftKeyAlt("き", 1200)),
        )
        assertEquals(
            """{"InsertKanaAmbiguous":{"primary":"く","alts":[{"text":"け","penalty":900},{"text":"き","penalty":1200}]}}""",
            json,
        )
        // alts が空なら既存の InsertKana と同じ JSON になる
        assertEquals(
            InputActions.insertKana("く"),
            InputActions.insertKanaAmbiguous("く", emptyList()),
        )
    }

    @Test
    fun `keyCharAmbiguous の JSON 形式`() {
        val json = InputActions.keyCharAmbiguous('k', listOf(SoftKeyAlt("j", 950)))
        assertEquals(
            """{"KeyAmbiguous":{"key":{"code":{"Char":"k"},"modifiers":{"shift":false,"ctrl":false,"alt":false,"super_key":false}},"alts":[{"text":"j","penalty":950}]}}""",
            json,
        )
    }

    @Test
    fun `keyCharAmbiguous は修飾キーと空 alts のフォールバック`() {
        val json = InputActions.keyCharAmbiguous(
            'k',
            listOf(SoftKeyAlt("j", 950)),
            shift = true,
            ctrl = true,
        )
        assertEquals(
            """{"KeyAmbiguous":{"key":{"code":{"Char":"k"},"modifiers":{"shift":true,"ctrl":true,"alt":false,"super_key":false}},"alts":[{"text":"j","penalty":950}]}}""",
            json,
        )
        // alts が空なら既存の keyChar と同じ JSON になる
        assertEquals(
            InputActions.keyChar('k', shift = true),
            InputActions.keyCharAmbiguous('k', emptyList(), shift = true),
        )
    }
}
