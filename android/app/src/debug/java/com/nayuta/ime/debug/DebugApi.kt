package com.nayuta.ime.debug

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.SystemClock
import android.view.View
import com.nayuta.ime.NayutaImeService
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.update.UpdateScheduler
import com.nayuta.ime.TestInputActivity
import com.nayuta.ime.keyboard.FlickDirection
import com.nayuta.ime.keyboard.OneHandSide
import java.io.ByteArrayOutputStream

/**
 * デバッグ API の中身。
 *
 * HTTP のルーティングと、ツール 1 回分の処理だけを持つ。
 * すべての IME 状態アクセスは [MainThread] 経由でメインスレッドに寄せる。
 */
class DebugApi(private val context: Context) {

    data class Response(val status: Int, val contentType: String, val body: ByteArray)

    private val caseRunner = CaseRunner { tool, args -> execute(tool, args) }

    // ------------------------------------------------------------------
    // エントリポイント
    // ------------------------------------------------------------------

    fun handle(request: HttpRequest): Response {
        val started = SystemClock.uptimeMillis()
        val response = try {
            route(request)
        } catch (e: DebugToolException) {
            errorResponse(400, e)
        } catch (e: Throwable) {
            DebugLog.error("internal error: ${request.method} ${request.path}", e)
            errorResponse(500, DebugToolException("${e.javaClass.simpleName}: ${e.message}", code = "internal"))
        }
        DebugLog.add(
            "${request.method} ${request.path} -> ${response.status} (${SystemClock.uptimeMillis() - started}ms)",
        )
        return response
    }

    private fun route(request: HttpRequest): Response {
        val path = request.path
        val method = request.method

        if (method == "GET" && (path == "/" || path == "/v1")) {
            return jsonResponse(index())
        }
        if (method == "GET" && path == "/v1/ping") {
            return jsonResponse(json("server" to SERVER_NAME, "version" to DebugServer.VERSION))
        }
        if (method == "GET" && path == "/v1/log") {
            return jsonResponse(json("entries" to DebugLog.snapshot(), "last_error" to DebugHooks.lastError))
        }
        if (method == "GET" && path == "/v1/screenshot.png") {
            return Response(200, "image/png", screenshot())
        }

        val tool = when {
            method == "GET" && path == "/v1/state" -> "state"
            method == "GET" && path == "/v1/keyboard" -> "keyboard"
            method == "GET" && path == "/v1/doctor" -> "doctor"
            method == "GET" && path == "/v1/settings" -> "settings"
            method == "POST" && path.startsWith("/v1/") -> path.removePrefix("/v1/")
            method == "POST" && path == "/v1/call" -> "call"
            else -> throw DebugToolException("not found: $method $path", code = "not_found")
        }

        val args = parseBody(request.body)
        val result = if (tool == "call") {
            val name = args.string("tool")
                ?: throw DebugToolException("tool がありません", code = "bad_argument")
            execute(name, args.obj("args") ?: json())
        } else {
            execute(tool, args)
        }
        return jsonResponse(json("ok" to true, "data" to result))
    }

    // ------------------------------------------------------------------
    // ツール
    // ------------------------------------------------------------------

    fun execute(tool: String, args: Json.Obj): Json.Obj = when (tool) {
        "state" -> json("state" to stateJson())
        "keyboard" -> keyboardJson()
        "doctor" -> doctor()
        "ping" -> json("server" to SERVER_NAME, "version" to DebugServer.VERSION)
        "flick" -> gesture(args, defaultHoldMs = 0, forcedDirection = null)
        "tap" -> gesture(args, defaultHoldMs = 0, forcedDirection = "center", distanceDp = 0.0)
        "long_press" -> gesture(args, defaultHoldMs = 600, forcedDirection = "center", distanceDp = 0.0)
        "double_tap" -> doubleTap(args)
        "swipe" -> swipe(args)
        "one_handed" -> oneHanded(args)
        "rollover" -> rollover(args)
        "type" -> typeText(args)
        "press" -> press(args)
        "set_reading" -> setReading(args)
        "commit" -> simpleAction("commit") { it.debugCommit() }
        "clear" -> simpleAction("clear") { it.debugClear() }
        "clear_editor" -> simpleAction("clear_editor") { it.debugClearEditor() }
        "select" -> select(args)
        "segment" -> segment(args)
        "convert" -> engineConvert(args)
        "segments" -> engineSegments(args)
        "settings" -> settings(args)
        "wait" -> wait(args)
        "open_editor" -> openEditor(args)
        "screenshot" -> throw DebugToolException(
            "screenshot は GET /v1/screenshot.png で取得してください",
            code = "bad_request",
        )

        "run_case" -> runCase(args)
        "log" -> json("entries" to DebugLog.snapshot(), "last_error" to DebugHooks.lastError)
        else -> throw DebugToolException("unknown tool: $tool", code = "unknown_tool")
    }

    // ------------------------------------------------------------------
    // 観測
    // ------------------------------------------------------------------

    /** 現在の状態。`ime` と `keyboard` の 2 ブロック。 */
    fun stateJson(): Json.Obj {
        val service = DebugHooks.service
        // 先にセッションワーカーを捌き、uiHandler.post(applyResult) をメインループへ
        // 積ませておくと、下の MainThread.run が必ず InputConnection 更新後の状態を読める。
        service?.awaitWorkerForTest()
        val keyboard = DebugHooks.keyboard
        val snapshot = MainThread.run {
            val ime = service?.debugSnapshot()
            val kb = keyboard?.let {
                linkedMapOf<String, Any?>(
                    "attached" to it.isAttachedToWindow,
                    "laidOut" to it.isReadyForInput(),
                    "width" to it.width,
                    "height" to it.height,
                    "threshold_px" to it.flickThresholdPxForTest(),
                    "key_count" to it.keyGeometry().size,
                )
            }
            ime to kb
        }

        val imeFields = LinkedHashMap<String, Any?>()
        imeFields["running"] = service != null
        snapshot.first?.let { imeFields.putAll(it) }
        return json(
            "ime" to imeFields,
            "keyboard" to (snapshot.second ?: linkedMapOf("attached" to false, "laidOut" to false)),
            "server" to json("version" to DebugServer.VERSION, "pid" to android.os.Process.myPid()),
        )
    }

    private fun keyboardJson(): Json.Obj {
        val view = KeyboardDriver.waitForView()
        val info = MainThread.run {
            linkedMapOf<String, Any?>(
                "width" to view.width,
                "height" to view.height,
                "laidOut" to view.isReadyForInput(),
                "threshold_px" to view.flickThresholdPxForTest(),
                "keys" to view.keyGeometry().map { it.toMap() },
            )
        }
        return json("keyboard" to info, "state" to stateJson())
    }

    private fun doctor(): Json.Obj {
        val state = stateJson()
        val problems = ArrayList<String>()
        val fix = ArrayList<String>()

        if (DebugHooks.service == null) {
            problems += "IME サービスが起動していない（Nayuta が入力方法に選ばれていない可能性）"
            fix += "nayuta doctor --fix"
        }
        if (state.at("ime.editor.connected")?.asBool() != true) {
            problems += "エディタにフォーカスがない"
            fix += "nayuta open"
        }
        if (state.at("keyboard.laidOut")?.asBool() != true) {
            problems += "キーボードが描画されていない"
            fix += "nayuta open"
        }
        if (state.at("ime.running")?.asBool() == true &&
            state.at("ime.editor.connected")?.asBool() == true &&
            state.at("keyboard.laidOut")?.asBool() == true
        ) {
            DebugHooks.lastError = null
        }
        return json(
            "ok" to problems.isEmpty(),
            "problems" to problems,
            "fix" to fix.distinct(),
            "state" to state,
        )
    }

    private fun index(): Json.Obj = json(
        "server" to SERVER_NAME,
        "version" to DebugServer.VERSION,
        "socket" to DebugServer.SOCKET_NAME,
        "usage" to "adb forward tcp:8765 localabstract:${DebugServer.SOCKET_NAME}",
        "get" to listOf("/v1/state", "/v1/keyboard", "/v1/doctor", "/v1/settings", "/v1/log", "/v1/screenshot.png"),
        "post" to listOf(
            "/v1/call {\"tool\":\"flick\",\"args\":{\"key\":\"か\",\"direction\":\"down\"}}",
            "/v1/flick {\"key\":\"か\",\"direction\":\"down\",\"distance_dp\":64}",
            "/v1/tap {\"key\":\"変換\"}",
            "/v1/long_press {\"key\":\"⌫\",\"hold_ms\":800}",
            "/v1/type {\"text\":\"きょうはいいてんき\"}",
            "/v1/press {\"action\":\"CONVERT\"}",
            "/v1/select {\"index\":0}",
            "/v1/convert {\"reading\":\"きょうはいいてんき\"}",
            "/v1/settings {\"live_delay_ms\":0}",
            "/v1/wait {\"until\":{\"reading\":\"こ\"},\"timeout_ms\":3000}",
            "/v1/run_case {..テストケース..}",
        ),
    )

    // ------------------------------------------------------------------
    // 入力
    // ------------------------------------------------------------------

    private fun gesture(
        args: Json.Obj,
        defaultHoldMs: Long,
        forcedDirection: String?,
        distanceDp: Double? = null,
    ): Json.Obj {
        val view = KeyboardDriver.waitForView()
        val spec = KeyboardDriver.parseSpec(args["key"])
        val direction = KeyboardDriver.direction(forcedDirection ?: args.string("direction"))
        val resolution = KeyboardDriver.resolve(view, spec)

        val density = view.resources.displayMetrics.density
        val requestedDp = distanceDp ?: args.number("distance_dp")
        val distancePx = when {
            requestedDp != null -> (requestedDp * density).toFloat()
            direction == FlickDirection.CENTER -> 0f
            else -> KeyboardDriver.defaultDistancePx(view)
        }
        val holdMs = args.number("hold_ms")?.toLong() ?: defaultHoldMs

        KeyboardDriver.perform(view, resolution.key, direction, distancePx, holdMs)
        return json(
            "action" to json(
                "key" to resolution.key.toMap(),
                "direction" to direction.name.lowercase(),
                "distance_px" to distancePx,
                "hold_ms" to holdMs,
                "ambiguous" to (resolution.matchCount > 1),
            ),
            "state" to stateJson(),
        )
    }

    private fun doubleTap(args: Json.Obj): Json.Obj {
        val view = KeyboardDriver.waitForView()
        val resolution = KeyboardDriver.resolve(view, KeyboardDriver.parseSpec(args["key"]))
        KeyboardDriver.perform(view, resolution.key, FlickDirection.CENTER, 0f, 0)
        KeyboardDriver.perform(view, resolution.key, FlickDirection.CENTER, 0f, 0)
        return json(
            "action" to json(
                "key" to resolution.key.toMap(),
                "direction" to "center",
                "count" to 2,
            ),
            "state" to stateJson(),
        )
    }

    /**
     * キー中心からの相対ドラッグ。
     *
     * スペースバーの左右スワイプ（カーソル移動）や ⌫ の左スワイプ（単語削除）を
     * 実機で再現する。`dx_dp` / `dy_dp` は dp 指定（既定はどちらも 0）。
     */
    private fun swipe(args: Json.Obj): Json.Obj {
        val view = KeyboardDriver.waitForView()
        val resolution = KeyboardDriver.resolve(view, KeyboardDriver.parseSpec(args["key"]))
        val density = view.resources.displayMetrics.density
        val dxDp = args.number("dx_dp") ?: 0.0
        val dyDp = args.number("dy_dp") ?: 0.0
        val steps = (args.int("steps") ?: DEFAULT_SWIPE_STEPS).coerceAtLeast(1)

        KeyboardDriver.swipe(
            view,
            resolution.key,
            (dxDp * density).toFloat(),
            (dyDp * density).toFloat(),
            steps,
        )
        return json(
            "action" to json(
                "key" to resolution.key.toMap(),
                "dx_dp" to dxDp,
                "dy_dp" to dyDp,
                "steps" to steps,
            ),
            "state" to stateJson(),
        )
    }

    /**
     * 片手モードの寄せ先を切り替える（`side`: `none` / `right` / `left`）。
     *
     * 設定画面から変えるのと同じ経路（`NayutaImeService.setOneHandSide`）を通す。
     * 返り値は切替後のキーボードのジオメトリ（幅が詰まったことを座標で確認できる）。
     */
    private fun oneHanded(args: Json.Obj): Json.Obj {
        val side = when ((args.string("side") ?: "none").lowercase()) {
            "right" -> OneHandSide.RIGHT
            "left" -> OneHandSide.LEFT
            "none" -> OneHandSide.NONE
            else -> throw DebugToolException(
                "side が不正です: ${args.string("side")}",
                code = "bad_argument",
                hint = "none / right / left",
            )
        }
        val service = service()
        MainThread.run { service.setOneHandSide(side) }
        return json("side" to side.name.lowercase(), "keyboard" to keyboardJson())
    }

    /** 2 本指のロールオーバー（1 本目を離す前に 2 本目を置く）を再現する。 */
    private fun rollover(args: Json.Obj): Json.Obj {
        val view = KeyboardDriver.waitForView()
        val first = KeyboardDriver.resolve(view, KeyboardDriver.parseSpec(args["first_key"]))
        val second = KeyboardDriver.resolve(view, KeyboardDriver.parseSpec(args["second_key"]))
        KeyboardDriver.rollover(view, first.key, second.key)
        return json(
            "action" to json(
                "first_key" to first.key.toMap(),
                "second_key" to second.key.toMap(),
            ),
            "state" to stateJson(),
        )
    }

    private fun typeText(args: Json.Obj): Json.Obj {
        val text = args.string("text")
            ?: throw DebugToolException("text がありません", code = "bad_argument")
        val service = service()
        MainThread.run { service.onText(text) }
        return json("action" to json("typed" to text), "state" to stateJson())
    }

    private fun setReading(args: Json.Obj): Json.Obj {
        val text = args.string("text")
            ?: throw DebugToolException("text がありません", code = "bad_argument")
        val service = service()
        MainThread.run { service.debugSetReading(text) }
        return json("action" to json("reading" to text), "state" to stateJson())
    }

    private fun press(args: Json.Obj): Json.Obj {
        val name = args.string("action")?.uppercase()
            ?: throw DebugToolException("action がありません", code = "bad_argument")
        val service = service()
        MainThread.run {
            when (name) {
                "DELETE" -> service.onDelete()
                "CONVERT" -> service.onConvert()
                "SPACE" -> service.onSpace()
                "ENTER" -> service.onEnter()
                "CURSOR_LEFT" -> service.onCursorMove(FlickDirection.LEFT)
                "CURSOR_RIGHT" -> service.onCursorMove(FlickDirection.RIGHT)
                "CURSOR_UP" -> service.onCursorMove(FlickDirection.UP)
                "CURSOR_DOWN" -> service.onCursorMove(FlickDirection.DOWN)
                "TRANSFORM" -> service.onTransformPrevious()
                "SMALL" -> service.onSmallPrevious()
                "DAKUTEN" -> service.onDakutenPrevious()
                "HANDAKUTEN" -> service.onHandakutenPrevious()
                "SHIFT" -> service.onShift()
                "MODE_TOGGLE" -> service.onModeToggle()
                "NUMBER_TOGGLE" -> service.onNumberToggle()
                "KANA_TOGGLE" -> service.onKanaToggle()
                "SYMBOL_TOGGLE" -> service.onSymbolToggle()
                "ALPHABET_TOGGLE" -> service.onAlphabetToggle()
                "LIVE_CONVERT" -> service.debugStartConversion()
                else -> throw DebugToolException(
                    "unknown action: $name",
                    code = "bad_argument",
                    hint = "DELETE / CONVERT / SPACE / ENTER / CURSOR_* / TRANSFORM / SHIFT / *_TOGGLE / LIVE_CONVERT",
                )
            }
        }
        return json("action" to json("pressed" to name), "state" to stateJson())
    }

    private fun select(args: Json.Obj): Json.Obj {
        val index = args.int("index")
            ?: throw DebugToolException("index がありません", code = "bad_argument")
        val service = service()
        MainThread.run { service.debugSelectCandidate(index) }
        return json("action" to json("selected" to index), "state" to stateJson())
    }

    private fun segment(args: Json.Obj): Json.Obj {
        val service = service()
        val tapOffset = args.int("tap_offset")
        if (tapOffset != null) {
            MainThread.run { service.debugTapComposingOffset(tapOffset) }
            return json("action" to json("tap_offset" to tapOffset), "state" to stateJson())
        }
        val state = stateJson()
        if (state.at("ime.segment.active")?.asBool() != true) {
            throw DebugToolException(
                "単語ごとの変換モードではありません",
                code = "not_segment_mode",
                hint = "先に変換キー（press CONVERT / flick 変換）を押すか tap_offset を使ってください",
            )
        }
        val index = args.int("index")
        if (index != null) {
            MainThread.run { service.debugFocusSegment(index) }
            return json("action" to json("segment_index" to index), "state" to stateJson())
        }
        val action = args.string("action")?.lowercase()
        if (action == "commit") {
            MainThread.run { service.debugCommitSegments() }
            return json("action" to json("segment_action" to "commit"), "state" to stateJson())
        }
        val direction = args.string("direction")?.lowercase()
            ?: throw DebugToolException("direction / index / tap_offset / action のいずれかが必要です", code = "bad_argument")
        val flick = when (direction) {
            "left", "◀" -> FlickDirection.LEFT
            "right", "▶" -> FlickDirection.RIGHT
            "up", "▲" -> FlickDirection.UP
            "down", "▼" -> FlickDirection.DOWN
            else -> throw DebugToolException("direction は left / right / up / down", code = "bad_argument")
        }
        MainThread.run { service.onCursorMove(flick) }
        return json("action" to json("segment" to direction), "state" to stateJson())
    }

    private fun simpleAction(name: String, block: (NayutaImeService) -> Unit): Json.Obj {
        val service = service()
        MainThread.run { block(service) }
        return json("action" to json("tool" to name), "state" to stateJson())
    }

    private fun service(): NayutaImeService = DebugHooks.service ?: throw DebugToolException(
        "IME が起動していません（Nayuta が入力方法として選択されていない可能性）",
        code = "no_ime",
        hint = "nayuta doctor --fix で IME を有効化・選択してください",
        fix = listOf(
            "adb shell ime enable ${imeComponent()}",
            "adb shell ime set ${imeComponent()}",
            "nayuta open",
        ),
    )

    /**
     * 実行中のパッケージの IME コンポーネント名。
     *
     * クラス名は namespace 基準（`com.nayuta.ime.NayutaImeService`）なので、
     * `package/.Class` の相対表記は使えない（debug は applicationId が
     * `com.nayuta.ime.debug` になるため）。完全修飾で返す。
     */
    private fun imeComponent(): String =
        "${context.packageName}/${NayutaImeService::class.java.name}"

    // ------------------------------------------------------------------
    // 変換エンジン単体
    // ------------------------------------------------------------------

    private fun engineConvert(args: Json.Obj): Json.Obj {
        val reading = args.string("reading") ?: currentReading()
        val context = args.string("context") ?: ""
        val result = service().debugEngineConvert(reading, context)
        return json("reading" to reading, "context" to context, "result" to result)
    }

    private fun engineSegments(args: Json.Obj): Json.Obj {
        val reading = args.string("reading") ?: currentReading()
        val context = args.string("context") ?: ""
        val result = service().debugEngineSegments(reading, context)
        return json("reading" to reading, "context" to context, "result" to result)
    }

    private fun currentReading(): String =
        stateJson().at("ime.reading")?.asString()
            ?: throw DebugToolException("reading がありません", code = "bad_argument")

    // ------------------------------------------------------------------
    // 設定・待機・画面
    // ------------------------------------------------------------------

    private fun settings(args: Json.Obj): Json.Obj {
        for ((key, value) in args.fields) {
            when (key) {
                "live_delay_ms" -> {
                    val ms = value.asInt()
                        ?: throw DebugToolException("live_delay_ms は数値", code = "bad_argument")
                    if (ms !in NayutaSettings.LIVE_DELAY_OPTIONS) {
                        throw DebugToolException(
                            "live_delay_ms は ${NayutaSettings.LIVE_DELAY_OPTIONS.joinToString("/")} のどれか",
                            code = "bad_argument",
                        )
                    }
                    NayutaSettings.liveDelayMs = ms
                }

                "english" -> NayutaSettings.englishEnabled = value.asBool()
                    ?: throw DebugToolException("english は真偽値", code = "bad_argument")

                "ambiguous_focus_beta" ->
                    NayutaSettings.ambiguousFocusBetaEnabled = boolSetting(key, value)

                "key_height" -> NayutaSettings.keyHeightIndex = value.asInt()
                    ?: throw DebugToolException("key_height は数値", code = "bad_argument")

                "vibrate" -> NayutaSettings.vibrate = value.asBool()
                    ?: throw DebugToolException("vibrate は真偽値", code = "bad_argument")

                "theme" -> NayutaSettings.themeMode = value.asInt()
                    ?: throw DebugToolException("theme は数値", code = "bad_argument")

                "flick_hint" -> NayutaSettings.flickHintMode = value.asInt()
                    ?: throw DebugToolException("flick_hint は数値", code = "bad_argument")

                "flick_sensitivity" -> NayutaSettings.flickSensitivityIndex = value.asInt()
                    ?: throw DebugToolException("flick_sensitivity は数値", code = "bad_argument")

                "number_row" -> NayutaSettings.numberRowEnabled = value.asBool()
                    ?: throw DebugToolException("number_row は真偽値", code = "bad_argument")

                "auto_update_check" -> {
                    NayutaSettings.autoUpdateCheckEnabled = value.asBool()
                        ?: throw DebugToolException("auto_update_check は真偽値", code = "bad_argument")
                    // 設定画面を開かなくても定期ジョブの登録状態を合わせる。
                    UpdateScheduler.sync(context)
                }

                // ---- 英字（アルファベット）入力 UX ----
                // UI テストケースが「その場の設定」を明示できるようにする。
                "auto_capitalize" -> NayutaSettings.autoCapitalizeEnabled = boolSetting(key, value)

                "double_space_period" ->
                    NayutaSettings.doubleSpacePeriodEnabled = boolSetting(key, value)

                "space_swipe_cursor" ->
                    NayutaSettings.spaceSwipeCursorEnabled = boolSetting(key, value)

                "delete_swipe_word" ->
                    NayutaSettings.deleteSwipeWordEnabled = boolSetting(key, value)

                "english_prediction" ->
                    NayutaSettings.englishPredictionEnabled = boolSetting(key, value)

                "alphabet_toolbar" -> NayutaSettings.alphabetToolbarEnabled = boolSetting(key, value)

                "auto_switch_input_type" ->
                    NayutaSettings.autoSwitchInputTypeEnabled = boolSetting(key, value)

                "alphabet_layout" -> NayutaSettings.alphabetLayoutMode = value.asInt()
                    ?: throw DebugToolException("alphabet_layout は数値", code = "bad_argument")

                "kana_layout" -> NayutaSettings.kanaLayoutMode = value.asInt()
                    ?: throw DebugToolException("kana_layout は数値", code = "bad_argument")

                // 初回起動チュートリアルの完了フラグ（UI テストで出し分けるため）。
                "onboarding_completed" ->
                    NayutaSettings.onboardingCompleted = boolSetting(key, value)

                // ---- ユーザー辞書（#37）----
                "user_dict_auto_learn" ->
                    NayutaSettings.userDictAutoLearnEnabled = boolSetting(key, value)

                "user_dict_prefer_top" ->
                    NayutaSettings.userDictPreferTopEnabled = boolSetting(key, value)

                else -> throw DebugToolException("unknown setting: $key", code = "bad_argument")
            }
        }
        return json("settings" to settingsJson(), "state" to stateJson())
    }

    private fun boolSetting(name: String, value: Json): Boolean = value.asBool()
        ?: throw DebugToolException("$name は真偽値", code = "bad_argument")

    private fun settingsJson(): Json.Obj = json(
        "live_delay_ms" to NayutaSettings.liveDelayMs,
        "english" to NayutaSettings.englishEnabled,
        "ambiguous_focus_beta" to NayutaSettings.ambiguousFocusBetaEnabled,
        "key_height" to NayutaSettings.keyHeightIndex,
        "vibrate" to NayutaSettings.vibrate,
        "theme" to NayutaSettings.themeMode,
        "flick_hint" to NayutaSettings.flickHintMode,
        "flick_sensitivity" to NayutaSettings.flickSensitivityIndex,
        "number_row" to NayutaSettings.numberRowEnabled,
        "auto_update_check" to NayutaSettings.autoUpdateCheckEnabled,
        "auto_capitalize" to NayutaSettings.autoCapitalizeEnabled,
        "double_space_period" to NayutaSettings.doubleSpacePeriodEnabled,
        "space_swipe_cursor" to NayutaSettings.spaceSwipeCursorEnabled,
        "delete_swipe_word" to NayutaSettings.deleteSwipeWordEnabled,
        "english_prediction" to NayutaSettings.englishPredictionEnabled,
        "alphabet_toolbar" to NayutaSettings.alphabetToolbarEnabled,
        "auto_switch_input_type" to NayutaSettings.autoSwitchInputTypeEnabled,
        "alphabet_layout" to NayutaSettings.alphabetLayoutMode,
        "kana_layout" to NayutaSettings.kanaLayoutMode,
        "onboarding_completed" to NayutaSettings.onboardingCompleted,
        "user_dict_auto_learn" to NayutaSettings.userDictAutoLearnEnabled,
        "user_dict_prefer_top" to NayutaSettings.userDictPreferTopEnabled,
    )

    private fun wait(args: Json.Obj): Json.Obj {
        val started = SystemClock.uptimeMillis()
        val ms = args.int("ms")?.toLong()
        if (ms != null) {
            Thread.sleep(ms)
            return json("state" to stateJson(), "waited_ms" to (SystemClock.uptimeMillis() - started))
        }
        val until = args.obj("until")
            ?: throw DebugToolException("until か ms が必要です", code = "bad_argument")
        val timeout = args.int("timeout_ms")?.toLong() ?: 5000L
        var last: List<CaseRunner.Failure> = emptyList()
        while (SystemClock.uptimeMillis() - started < timeout) {
            val state = stateJson()
            last = CaseRunner.evaluate(until, state)
            if (last.isEmpty()) {
                return json("state" to state, "waited_ms" to (SystemClock.uptimeMillis() - started))
            }
            Thread.sleep(25)
        }
        throw DebugToolException(
            "wait がタイムアウトしました (${timeout}ms)",
            code = "timeout",
            hint = last.joinToString("; ") {
                "${it.field}: expected ${it.expected?.encode()} actual ${it.actual?.encode()}"
            },
        )
    }

    /**
     * テスト入力画面を開く。
     *
     * `hero` を付けると、入力欄をキーボードの直前へ寄せた撮影用のレイアウトになる
     * （LP の画面録画で、入力中の文字とキーボードを 1 枚に収めるため）。
     * `ime_action` に `send` などを渡すと、その送信アクションを宣言した入力欄になる
     * （Discord 等の「Enter = 送信」な欄を再現するため）。
     */
    private fun openEditor(args: Json.Obj): Json.Obj {
        // すでに開いているときは新しいレイアウトを反映できないので、作り直す
        val layoutChanged = args.fields.containsKey("hero") ||
            args.fields.containsKey("field_lines") ||
            args.fields.containsKey("ime_action")
        val intent = Intent(context, TestInputActivity::class.java).addFlags(
            Intent.FLAG_ACTIVITY_NEW_TASK or
                Intent.FLAG_ACTIVITY_SINGLE_TOP or
                Intent.FLAG_ACTIVITY_REORDER_TO_FRONT,
        )
        if (layoutChanged) {
            intent.addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP)
            args.bool("hero")?.let { intent.putExtra("hero", it) }
            args.int("field_lines")?.let { intent.putExtra("field_lines", it) }
            args.string("ime_action")?.let { intent.putExtra("ime_action", it) }
        }
        context.startActivity(intent)
        val ready = try {
            KeyboardDriver.waitForView(6000)
            true
        } catch (e: DebugToolException) {
            false
        }
        return json(
            "opened" to true,
            "hero" to args.bool("hero"),
            "keyboard_ready" to ready,
            "state" to stateJson(),
        )
    }

    fun screenshot(): ByteArray {
        val view = KeyboardDriver.waitForView()
        val bitmap = MainThread.run {
            val root = (view.parent as? View) ?: view
            if (root.width <= 0 || root.height <= 0) {
                throw DebugToolException("ビューのサイズが 0 です", code = "not_ready")
            }
            val bmp = Bitmap.createBitmap(root.width, root.height, Bitmap.Config.ARGB_8888)
            root.draw(Canvas(bmp))
            bmp
        }
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        bitmap.recycle()
        return out.toByteArray()
    }

    // ------------------------------------------------------------------
    // ケース実行
    // ------------------------------------------------------------------

    private fun runCase(args: Json.Obj): Json.Obj {
        val case = if (args.fields.containsKey("steps")) args else args.obj("case") ?: args
        return caseRunner.run(case)
    }

    // ------------------------------------------------------------------
    // ユーティリティ
    // ------------------------------------------------------------------

    private fun parseBody(text: String): Json.Obj {
        if (text.isBlank()) return json()
        val parsed = try {
            JsonParser.parse(text)
        } catch (e: JsonException) {
            throw DebugToolException("JSON が壊れています: ${e.message}", code = "bad_json")
        }
        return parsed as? Json.Obj
            ?: throw DebugToolException("JSON のルートはオブジェクトにしてください", code = "bad_json")
    }

    private fun jsonResponse(payload: Json): Response = Response(
        status = 200,
        contentType = JSON_CONTENT_TYPE,
        body = payload.encode(pretty = true).toByteArray(Charsets.UTF_8),
    )

    private fun errorResponse(status: Int, e: DebugToolException): Response {
        DebugHooks.lastError = e.message
        val body = json(
            "ok" to false,
            "error" to json(
                "code" to e.code,
                "message" to (e.message ?: e.code),
                "hint" to e.hint,
                "fix" to e.fix,
            ),
        )
        return Response(status, JSON_CONTENT_TYPE, body.encode(pretty = true).toByteArray(Charsets.UTF_8))
    }

    private companion object {
        const val SERVER_NAME = "nayuta-debug"
        const val JSON_CONTENT_TYPE = "application/json; charset=utf-8"

        /** `swipe` の ACTION_MOVE の既定回数。 */
        const val DEFAULT_SWIPE_STEPS = 6
    }
}
