package com.nayuta.ime.debug

/**
 * UI テストケースの実行。
 *
 * ケースは「ツール呼び出しの列」で、デバッグ API と同じ操作をそのまま並べる。
 * 実機のキーボードを本物のタッチで叩くので、フリック入力の回帰テストになる。
 *
 * ```json
 * {
 *   "name": "か↓で こ",
 *   "steps": [
 *     {"reset": true},
 *     {"flick": "か", "direction": "down"},
 *     {"expect": {"reading": "こ"}}
 *   ]
 * }
 * ```
 *
 * このクラス自体は Android に依存しないので、JVM 単体テストで評価ロジックを検証できる。
 */
class CaseRunner(private val execute: (String, Json.Obj) -> Json.Obj) {

    data class Failure(
        val step: Int,
        val action: String,
        val field: String,
        val expected: Json?,
        val actual: Json?,
    )

    fun run(case: Json.Obj): Json.Obj {
        val name = case.string("name") ?: "case"
        val steps = case.arr("steps")
            ?: throw DebugToolException("steps がありません", code = "bad_case")
        val started = System.currentTimeMillis()

        var state: Json.Obj = json("ime" to json("running" to false))
        val failures = ArrayList<Json.Obj>()
        var passed = true
        var executed = 0
        var stopped = false

        steps.items.forEachIndexed { index, stepJson ->
            if (stopped) return@forEachIndexed
            val stepNumber = index + 1
            val step = stepJson.asObj() ?: run {
                passed = false
                failures += failureJson(stepNumber, "?", "step", Json.Str("object"), Json.Str("not an object"))
                stopped = true
                return@forEachIndexed
            }

            val action = parseAction(step)
            val label = action?.let { describeAction(it) } ?: "expect"
            try {
                if (action != null) {
                    executed++
                    val result = execute(action.tool, action.args)
                    result.obj("state")?.let { state = it }
                }
                val expect = step.obj("expect")
                if (expect != null) {
                    val found = evaluate(expect, state)
                    if (found.isNotEmpty()) {
                        passed = false
                        for (failure in found) {
                            failures += failureJson(stepNumber, label, failure.field, failure.expected, failure.actual)
                        }
                    }
                }
                if (action == null && expect == null) {
                    passed = false
                    failures += failureJson(
                        stepNumber, "?", "step",
                        Json.Str("flick/tap/type/expect などのキー"), Json.Str("unknown step"),
                    )
                    stopped = true
                }
            } catch (e: DebugToolException) {
                passed = false
                failures += failureJson(stepNumber, label, "error", Json.Null, Json.Str(e.message ?: "error"))
                stopped = true
            }
        }

        return json(
            "name" to name,
            "passed" to passed,
            "steps" to executed,
            "failures" to failures,
            "elapsed_ms" to (System.currentTimeMillis() - started),
            "state" to state,
        )
    }

    // ------------------------------------------------------------------
    // ステップの解釈
    // ------------------------------------------------------------------

    private data class Action(val tool: String, val args: Json.Obj)

    private fun parseAction(step: Json.Obj): Action? {
        step.obj("flick")?.let { return Action("flick", argsFrom(step, "key" to it)) }
        step.string("flick")?.let {
            return Action(
                "flick",
                json(
                    "key" to it,
                    "direction" to (step.string("direction") ?: "center"),
                    "distance_dp" to step["distance_dp"],
                    "hold_ms" to step["hold_ms"],
                ),
            )
        }
        step.obj("tap")?.let { return Action("tap", argsFrom(step, "key" to it)) }
        step.string("tap")?.let { return Action("tap", json("key" to it)) }
        step.obj("long_press")?.let { return Action("long_press", argsFrom(step, "key" to it)) }
        step.string("long_press")?.let {
            return Action("long_press", json("key" to it, "hold_ms" to step["hold_ms"]))
        }
        step.obj("double_tap")?.let { return Action("double_tap", argsFrom(step, "key" to it)) }
        step.string("double_tap")?.let { return Action("double_tap", json("key" to it)) }
        step.string("type")?.let { return Action("type", json("text" to it)) }
        step.obj("swipe")?.let { return Action("swipe", it) }
        step.string("press")?.let { return Action("press", json("action" to it)) }
        step.string("set_reading")?.let { return Action("set_reading", json("text" to it)) }
        step.int("select")?.let { return Action("select", json("index" to it)) }
        step.obj("segment")?.let { return Action("segment", it) }
        step.string("segment")?.let { return Action("segment", json("direction" to it)) }
        step.obj("set")?.let { return Action("settings", it) }
        step.obj("convert")?.let { return Action("convert", it) }
        step.string("convert")?.let { return Action("convert", json("reading" to it)) }
        step.int("wait")?.let { return Action("wait", json("ms" to it)) }
        step.obj("wait")?.let { return Action("wait", it) }
        if (step.bool("reset") == true) return Action("clear", json())
        if (step.bool("commit") == true) return Action("commit", json())
        if (step.bool("clear") == true) return Action("clear", json())
        if (step.bool("clear_editor") == true) return Action("clear_editor", json())
        step.obj("open_editor")?.let { return Action("open_editor", it) }
        if (step.bool("open_editor") == true) return Action("open_editor", json())
        return null
    }

    private fun argsFrom(step: Json.Obj, vararg extra: Pair<String, Any?>): Json.Obj {
        val args = json()
        for ((key, value) in extra) args.put(key, value)
        for (key in listOf("direction", "distance_dp", "hold_ms", "index")) {
            step[key]?.let { args.put(key, it) }
        }
        return args
    }

    private fun describeAction(action: Action): String {
        val key = action.args["key"]?.asString()
            ?: action.args["text"]?.asString()
            ?: action.args["action"]?.asString()
            ?: ""
        val direction = action.args["direction"]?.asString()
        return buildString {
            append(action.tool)
            if (key.isNotEmpty()) append(' ').append(key)
            if (direction != null) append(' ').append(direction)
        }
    }

    // ------------------------------------------------------------------
    // 期待値の評価
    // ------------------------------------------------------------------

    companion object {

        /** [expect] の各フィールドを [state] と比べる。空なら合格。 */
        fun evaluate(expect: Json.Obj, state: Json.Obj): List<Failure> {
            val failures = ArrayList<Failure>()
            for ((field, expected) in expect.fields) {
                if (field == "editor_contains" || field == "editor_not_contains") {
                    val actualText = actualValue("editor_text", state)?.asString() ?: ""
                    val want = expected.asString() ?: ""
                    val ok = if (field == "editor_contains") {
                        actualText.contains(want)
                    } else {
                        !actualText.contains(want)
                    }
                    if (!ok) {
                        failures += Failure(0, "", field, expected, Json.Str(actualText))
                    }
                    continue
                }
                val actual = actualValue(field, state)
                if (!compare(expected, actual)) {
                    failures += Failure(0, "", field, expected, actual)
                }
            }
            return failures
        }

        /**
         * 期待値の比較。
         *
         * 便利な比較演算子も受ける:
         * `{"reading_length": {"lt": 10}}`, `{"candidates": {"contains": "今日"}}`,
         * `{"state": {"not": "IDLE"}}`
         */
        fun compare(expected: Json, actual: Json?): Boolean {
            if (expected is Json.Obj && expected.fields.isNotEmpty() &&
                expected.fields.keys.all { it in COMPARISON_OPS }
            ) {
                return expected.fields.all { (op, operand) -> compareOp(op, operand, actual) }
            }
            return jsonEquals(expected, actual)
        }

        private fun compareOp(op: String, operand: Json, actual: Json?): Boolean {
            if (op == "contains") {
                return (actual?.asString() ?: "").contains(operand.asString() ?: "")
            }
            if (op == "not") return !jsonEquals(operand, actual)
            val left = actual?.asNumber() ?: return false
            val right = operand.asNumber() ?: return false
            return when (op) {
                "lt" -> left < right
                "lte" -> left <= right
                "gt" -> left > right
                "gte" -> left >= right
                "eq" -> left == right
                else -> false
            }
        }

        private val COMPARISON_OPS = setOf("lt", "lte", "gt", "gte", "eq", "contains", "not")

        private fun actualValue(field: String, state: Json.Obj): Json? = when (field) {
            "reading" -> state.at("ime.reading")
            "reading_length" ->
                Json.Num((state.at("ime.reading")?.asString()?.length ?: 0).toString())

            "state" -> state.at("ime.state")
            "mode" -> state.at("ime.mode")
            "live", "live_preview", "livePreview" -> state.at("ime.livePreview")
            "candidates" -> state.at("ime.candidates")
            "candidate0", "first_candidate" -> state.at("ime.candidates.0")
            "candidate_count" -> Json.Num((state.at("ime.candidates")?.asArr()?.size ?: 0).toString())
            "selected" -> state.at("ime.selected")
            "cursor" -> state.at("ime.cursor")
            "shift" -> state.at("ime.shift")
            "segment_count" ->
                Json.Num((state.at("ime.segment.candidates")?.asArr()?.size ?: 0).toString())

            "segment_active" -> state.at("ime.segment.active")
            "segment_index" -> state.at("ime.segment.index")
            "segment_resplitting" -> state.at("ime.segment.resplitting")
            "editor_text" -> state.at("ime.editor.text")
            "editor_package" -> state.at("ime.editor.package")
            "keyboard_laidOut" -> state.at("keyboard.laidOut")
            else -> state.at(field)
        }

        /** 数値は 1 と 1.0 を同じとみなす。それ以外は構造まで比較する。 */
        fun jsonEquals(expected: Json?, actual: Json?): Boolean {
            if (expected == null) return actual == null || actual is Json.Null
            return when {
                expected is Json.Null -> actual == null || actual is Json.Null
                expected is Json.Num && actual is Json.Num -> expected.double == actual.double
                expected is Json.Obj && actual is Json.Obj -> {
                    expected.fields.keys == actual.fields.keys &&
                        expected.fields.all { (key, value) -> jsonEquals(value, actual.fields[key]) }
                }

                expected is Json.Arr && actual is Json.Arr ->
                    expected.items.size == actual.items.size &&
                        expected.items.indices.all { jsonEquals(expected.items[it], actual.items[it]) }

                else -> expected == actual
            }
        }
    }

    private fun failureJson(
        step: Int,
        action: String,
        field: String,
        expected: Json?,
        actual: Json?,
    ): Json.Obj = json(
        "step" to step,
        "action" to action,
        "field" to field,
        "expected" to expected,
        "actual" to actual,
    )
}
