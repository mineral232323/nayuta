package com.nayuta.ime.debug

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CaseRunnerTest {

    private fun emptyState(reading: String = "", state: String = "IDLE"): Json.Obj =
        json("ime" to json("reading" to reading, "state" to state), "keyboard" to json("laidOut" to true))

    @Test
    fun `runs flick then checks reading`() {
        val calls = ArrayList<String>()
        var state = emptyState()
        val runner = CaseRunner { tool, args ->
            calls += tool
            if (tool == "flick") {
                state = emptyState(reading = "こ", state = "COMPOSING")
                assertEquals("down", args.string("direction"))
            }
            json("state" to state)
        }

        val case = JsonParser.parse(
            """
            {"name":"flick", "steps":[
              {"reset":true},
              {"flick":"か","direction":"down"},
              {"expect":{"reading":"こ","state":"COMPOSING"}}
            ]}
            """,
        ) as Json.Obj

        val result = runner.run(case)
        assertTrue(result.encode(), result.bool("passed") == true)
        assertEquals(listOf("clear", "flick"), calls)
        assertEquals(2, result.int("steps"))
        assertEquals(0, result.arr("failures")!!.size)
    }

    @Test
    fun `reports which field failed`() {
        var state = emptyState(reading = "か")
        val runner = CaseRunner { _, _ -> json("state" to state) }
        val case = JsonParser.parse(
            """{"steps":[{"flick":"か","direction":"down"},{"expect":{"reading":"こ"}}]}""",
        ) as Json.Obj

        val result = runner.run(case)
        assertFalse(result.bool("passed")!!)
        val failure = result.arr("failures")!!.items.single()
        assertEquals("reading", failure.string("field"))
        assertEquals("こ", failure.string("expected"))
        assertEquals("か", failure.string("actual"))
        assertEquals(2, failure.int("step"))
    }

    @Test
    fun `expect can follow an action in the same step`() {
        var state = emptyState()
        val runner = CaseRunner { tool, _ ->
            if (tool == "type") state = emptyState(reading = "あい")
            json("state" to state)
        }
        val case = JsonParser.parse(
            """{"steps":[{"type":"あい","expect":{"reading":"あい"}}]}""",
        ) as Json.Obj
        assertTrue(runner.run(case).bool("passed")!!)
    }

    @Test
    fun `candidate helpers and editor_contains`() {
        val state = json(
            "ime" to json(
                "candidates" to listOf("今日", "京", "きょう"),
                "selected" to 0,
                "editor" to json("text" to "今日はいい天気"),
            ),
        )
        val runner = CaseRunner { _, _ -> json("state" to state) }
        val case = JsonParser.parse(
            """
            {"steps":[
              {"wait":0},
              {"expect":{
                "candidate0":"今日",
                "candidate_count":3,
                "selected":0,
                "editor_contains":"いい天気"
              }}
            ]}
            """,
        ) as Json.Obj
        val result = runner.run(case)
        assertTrue(result.encode(), result.bool("passed")!!)
    }

    @Test
    fun `editor_not_contains は消えたことを検証する`() {
        val state = json(
            "ime" to json("editor" to json("text" to "こんにちは")),
        )
        val runner = CaseRunner { _, _ -> json("state" to state) }
        val pass = runner.run(
            JsonParser.parse(
                """{"steps":[{"wait":0},{"expect":{"editor_not_contains":"さようなら"}}]}""",
            ) as Json.Obj,
        )
        assertTrue(pass.encode(), pass.bool("passed")!!)

        val fail = runner.run(
            JsonParser.parse(
                """{"steps":[{"wait":0},{"expect":{"editor_not_contains":"んに"}}]}""",
            ) as Json.Obj,
        )
        assertFalse(fail.bool("passed")!!)
        assertEquals("editor_not_contains", fail.arr("failures")!!.items.single().string("field"))
    }

    @Test
    fun `clear_editor は入力欄を消すツールを呼ぶ`() {
        val calls = mutableListOf<String>()
        val runner = CaseRunner { tool, _ ->
            calls += tool
            json("state" to emptyState())
        }
        val case = JsonParser.parse(
            """{"steps":[{"clear_editor":true},{"clear":true}]}""",
        ) as Json.Obj

        val result = runner.run(case)
        assertTrue(result.encode(), result.bool("passed")!!)
        // `clear`（未確定の破棄）とは別のツールで、入力欄そのものを消す
        assertEquals(listOf("clear_editor", "clear"), calls)
    }

    @Test
    fun `tool error stops the case`() {
        var calls = 0
        val runner = CaseRunner { _, _ ->
            calls++
            throw DebugToolException("no_keyboard", code = "no_keyboard")
        }
        val case = JsonParser.parse(
            """{"steps":[{"flick":"か","direction":"down"},{"expect":{"reading":"こ"}}]}""",
        ) as Json.Obj
        val result = runner.run(case)
        assertFalse(result.bool("passed")!!)
        assertEquals(1, calls)
        assertEquals("error", result.arr("failures")!!.items.single().string("field"))
    }

    @Test
    fun `evaluate returns empty for matching numbers`() {
        val state = json("ime" to json("candidates" to listOf("a")))
        val failures = CaseRunner.evaluate(
            JsonParser.parse("""{"candidate_count":1.0}""") as Json.Obj,
            state,
        )
        assertTrue(failures.isEmpty())
    }

    @Test
    fun `comparison operators allow ranges`() {
        val state = json("ime" to json("reading" to "あああ", "state" to "COMPOSING"))
        val ok = CaseRunner.evaluate(
            JsonParser.parse("""{"reading_length":{"gt":0,"lt":10},"state":{"not":"IDLE"}}""") as Json.Obj,
            state,
        )
        assertTrue(ok.isEmpty())
        val ng = CaseRunner.evaluate(
            JsonParser.parse("""{"reading_length":{"gte":10}}""") as Json.Obj,
            state,
        )
        assertEquals(1, ng.size)
    }
}
