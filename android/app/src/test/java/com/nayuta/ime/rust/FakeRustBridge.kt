package com.nayuta.ime.rust

/**
 * テスト用のフェイクバックエンド。
 *
 * 設定・ユーザー辞書・学習 JSON・カスタム英単語は本物のメモリ内実装
 * （[InMemoryBackend]）へそのまま委譲し、**変換結果・リリース判定・セッションの
 * 状態機械だけ**をテストから差し替える。これにより
 * 「Rust が返した JSON を Kotlin がどう解釈するか」を、実際のネイティブ無しで
 * 検証できる（`docs/rust-unification.md` §6.3）。
 *
 * セッションは本物（`crates/nayuta-session`）の**最小の写し**で、
 * `NayutaImeService` が薄いアダプタとして正しく振る舞うかだけを見る。
 * 変換の正しさは Rust 側のテストが受け持つので、ここでは
 * 「読みの積み上げ・Backspace・確定・文節モード・`゛゜小` の巡回」だけを再現する。
 *
 * 使い方:
 * ```
 * @Before fun setUp() {
 *     bridge = FakeRustBridge()
 *     NayutaRustBridge.setBackendForTest(bridge)
 *     NayutaSettings.resetForTest()
 *     NayutaSettings.init(context)
 * }
 * @After fun tearDown() {
 *     NayutaRustBridge.setBackendForTest(null)
 *     NayutaSettings.resetForTest()
 * }
 * ```
 */
internal class FakeRustBridge(
    private val memory: InMemoryBackend = InMemoryBackend(),
) : NayutaRustBridge.RustBridgeBackend by memory {

    /** `nativeConvertJson` が返す候補（優先順）。 */
    var convertResult: List<String> = emptyList()

    /** `nativeSegmentsJson` が返す文節（JSON のオブジェクト相当）。 */
    var segmentsResult: List<Map<String, Any?>> = emptyList()

    /** `nativeCandidatesForJson` が返す候補。 */
    var candidatesForResult: List<String> = emptyList()

    /** `nativeShouldAutoLearnUserWord` の戻り値。 */
    var autoLearn: Boolean = true

    /** `nativeEvaluateReleaseUpdateJson` が返す JSON。既定は「更新なし」。 */
    var releaseEvaluationJson: String = NO_UPDATE

    /** `nativeShouldCheckUpdates` の戻り値。 */
    var shouldCheck: Boolean = true

    /** `nativeIsAllowedReleaseUrl` の戻り値。 */
    var allowedReleaseUrl: Boolean = true

    /** 英語予測の辞書（前方一致だけを行う簡易版）。 */
    var englishWords: List<String> = emptyList()

    /** `learn` の呼び出し記録。 */
    data class LearnCall(
        val handle: Long,
        val context: String,
        val reading: String,
        val candidatesJson: String,
        val chosen: Int,
    )

    val learnCalls = mutableListOf<LearnCall>()

    /** `recordAcceptedEnglish` の呼び出し記録。 */
    val acceptedEnglish = mutableListOf<String>()

    // ---- セッションの記録（薄いアダプタの検証用） ----

    /** `processActionJson` に流れたアクション JSON の記録（順序どおり）。 */
    val actions = mutableListOf<String>()

    /** 直近の `processActionJson` に渡されたカーソル前文脈。 */
    var lastLeftContext: String? = null

    /** 直近の `processActionJson` に渡された機密欄フラグ。 */
    var lastInhibitLearning: Boolean = false

    /** 直近の `processActionJson` に渡されたカーソル後文脈。 */
    var lastRightContext: String? = null

    /** `triggerLiveConvertJson` の呼び出し回数。 */
    var liveConvertCount: Int = 0
        private set

    /** セッションが返すライブ変換の待ち時間（0 ならタイマーを張らない）。 */
    var liveDelayMs: Int = 0

    /**
     * 読みを文節へ区切る関数。既定は 1 文字 = 1 文節。
     *
     * 文節モードのテストでは `{ r -> listOf(FakeSegment(0, 2, listOf("明日")), ...) }` のように差し替える。
     */
    var sessionSegmenter: (String) -> List<FakeSegment> = { reading ->
        reading.indices.map { i ->
            FakeSegment(i, i + 1, listOf(reading[i].toString()))
        }
    }

    /** 文節 1 つ分の候補（区切りを手で変えたときの引き直しに使う）。 */
    var sessionCandidatesFor: (String) -> List<String> = { part -> listOf(part) }

    /** フェイクの文節。 */
    data class FakeSegment(
        val start: Int,
        val end: Int,
        val candidates: List<String>,
        val ambiguous: Boolean = false,
        val score: Float = Float.NEGATIVE_INFINITY,
    )

    /** `createRuntime` に渡された引数（最後の 1 回）。 */
    var lastCreateArgs: CreateArgs? = null
        private set

    data class CreateArgs(
        val dataDir: String?,
        val configPath: String?,
        val ortLibPath: String?,
        val bundleFd: Int,
        val bundleLength: Long,
        val boundaryFd: Int,
        val refinerFd: Int,
        val unigramBytes: ByteArray?,
        val englishBytes: ByteArray?,
    )

    override fun createRuntime(
        dataDir: String?,
        configPath: String?,
        assetsDir: String?,
        ortLibPath: String?,
        bundleFd: Int,
        bundleOffset: Long,
        bundleLength: Long,
        boundaryFd: Int,
        boundaryOffset: Long,
        boundaryLength: Long,
        refinerFd: Int,
        refinerOffset: Long,
        refinerLength: Long,
        unigramBytes: ByteArray?,
        englishBytes: ByteArray?,
    ): Long {
        lastCreateArgs = CreateArgs(
            dataDir = dataDir,
            configPath = configPath,
            ortLibPath = ortLibPath,
            bundleFd = bundleFd,
            bundleLength = bundleLength,
            boundaryFd = boundaryFd,
            refinerFd = refinerFd,
            unigramBytes = unigramBytes,
            englishBytes = englishBytes,
        )
        return memory.createRuntime(
            dataDir,
            configPath,
            assetsDir,
            ortLibPath,
            bundleFd,
            bundleOffset,
            bundleLength,
            boundaryFd,
            boundaryOffset,
            boundaryLength,
            refinerFd,
            refinerOffset,
            refinerLength,
            unigramBytes,
            englishBytes,
        )
    }

    override fun convertJson(
        handle: Long,
        reading: String,
        leftContext: String,
        rightContext: String,
    ): String = MiniJson.write(convertResult)

    override fun segmentsJson(
        handle: Long,
        reading: String,
        leftContext: String,
        rightContext: String,
    ): String = MiniJson.write(segmentsResult)

    override fun candidatesForJson(handle: Long, reading: String): String =
        MiniJson.write(candidatesForResult)

    override fun shouldAutoLearnUserWord(handle: Long, reading: String, surface: String): Boolean =
        autoLearn

    override fun learn(
        handle: Long,
        context: String,
        reading: String,
        candidatesJson: String,
        chosen: Int,
    ) {
        learnCalls.add(LearnCall(handle, context, reading, candidatesJson, chosen))
    }

    override fun suggestEnglishJson(handle: Long, prefix: String, limit: Int): String {
        if (limit <= 0 || prefix.isEmpty()) return "[]"
        val lower = prefix.lowercase()
        return MiniJson.write(
            englishWords.filter { it.lowercase().startsWith(lower) }.take(limit),
        )
    }

    override fun recordAcceptedEnglish(handle: Long, word: String) {
        val text = word.trim()
        if (text.isEmpty()) return
        acceptedEnglish.add(text)
        if (englishWords.none { it.equals(text, ignoreCase = true) }) {
            englishWords = englishWords + text
        }
    }

    var lastIncludePrereleases: Boolean? = null

    override fun evaluateReleaseUpdateJson(
        releasesJson: String,
        currentVersion: String,
        currentApkSha256: String?,
        includePrereleases: Boolean,
    ): String {
        lastIncludePrereleases = includePrereleases
        return releaseEvaluationJson
    }

    override fun shouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean = shouldCheck

    override fun isAllowedReleaseUrl(url: String): Boolean = allowedReleaseUrl

    // ==================================================================
    // セッション
    // ==================================================================

    /** セッション 1 本分の状態（Rust の `Session` の最小写し）。 */
    private class FakeSession {
        val reading = StringBuilder()
        var cursor = 0
        var state = "Idle"
        var mode = "hiragana"
        var livePreview: String? = null
        var focused = 0

        /** 文節の境界（先頭 0 と各文節の終端）。 */
        val bounds = mutableListOf<Int>()
        val candidates = mutableListOf<MutableList<String>>()
        val selected = mutableListOf<Int>()
        val touched = mutableListOf<Boolean>()
        val ambiguous = mutableListOf<Boolean>()
        val scores = mutableListOf<Float>()

        fun clearSegments() {
            bounds.clear()
            candidates.clear()
            selected.clear()
            touched.clear()
            ambiguous.clear()
            scores.clear()
            focused = 0
            livePreview = null
        }

        fun reset() {
            reading.setLength(0)
            cursor = 0
            state = "Idle"
            clearSegments()
        }

        fun surfaces(): List<String> = candidates.indices.map { i ->
            candidates[i].getOrNull(selected.getOrElse(i) { 0 }) ?: ""
        }

        fun focusedCandidates(): List<String> = candidates.getOrNull(focused).orEmpty()

        fun focusedSelected(): Int = selected.getOrElse(focused) { 0 }
    }

    private val sessions = LinkedHashMap<Long, FakeSession>()
    private var nextSessionId = 100L

    override fun createSession(handle: Long): Long {
        val id = nextSessionId++
        sessions[id] = FakeSession()
        return id
    }

    override fun destroySession(handle: Long, sessionId: Long) {
        sessions.remove(sessionId)
    }

    override fun processActionJson(
        handle: Long,
        sessionId: Long,
        actionJson: String,
        leftContext: String?,
        rightContext: String?,
        inhibitLearning: Boolean,
    ): String {
        val session = sessions[sessionId] ?: return PASSTHROUGH
        actions.add(actionJson)
        lastLeftContext = leftContext
        lastRightContext = rightContext
        lastInhibitLearning = inhibitLearning
        val action = MiniJson.parse(actionJson)
        // 英数モードでは物理キーと英単語予測だけが通る（Rust と同じ）
        if (session.mode == "alphanumeric" && !isPassThroughInAlphanumeric(action)) {
            return PASSTHROUGH
        }
        return when (action) {
            is String -> applyUnitAction(session, action)
            is Map<*, *> -> applyVariantAction(session, MiniJson.asObject(action))
            else -> PASSTHROUGH
        }
    }

    override fun triggerLiveConvertJson(
        handle: Long,
        sessionId: Long,
        leftContext: String?,
        rightContext: String?,
    ): String {
        val session = sessions[sessionId] ?: return PASSTHROUGH
        liveConvertCount++
        if (session.state != "Composing" || session.reading.isEmpty()) return currentUi(session)
        buildSegments(session)
        if (session.candidates.isEmpty()) return composingUi(session).also { session.clearSegments() }
        val joined = session.surfaces().joinToString("")
        if (joined == session.reading.toString()) {
            session.clearSegments()
            return composingUi(session)
        }
        session.state = "LiveConverted"
        session.livePreview = joined
        return segmentsUi(session, withCandidates = false)
    }

    override fun focusOutJson(handle: Long, sessionId: Long): String {
        val session = sessions[sessionId] ?: return PASSTHROUGH
        val handled = session.state != "Idle"
        session.reset()
        return emptyUi(handled)
    }

    override fun resetSessionJson(handle: Long, sessionId: Long): String {
        val session = sessions[sessionId] ?: return PASSTHROUGH
        val handled = session.state != "Idle"
        session.reset()
        return emptyUi(handled)
    }

    override fun setInputModeJson(handle: Long, sessionId: Long, modeJson: String): String {
        val session = sessions[sessionId] ?: return PASSTHROUGH
        val mode = if (modeJson.contains("alphanumeric")) "alphanumeric" else "hiragana"
        if (session.mode == mode) return currentUi(session)
        val committed = if (session.state == "Idle") "" else session.reading.toString()
        session.reset()
        session.mode = mode
        return uiUpdate(handled = true, commit = committed.ifEmpty { null }, mode = mode)
    }

    override fun sessionSnapshotJson(handle: Long, sessionId: Long): String {
        val session = sessions[sessionId] ?: return SNAPSHOT_IDLE
        return MiniJson.write(
            mapOf(
                "state" to session.state,
                "reading" to session.reading.toString(),
                "cursor" to session.cursor,
                "mode" to session.mode,
                "live_preview" to session.livePreview,
                "segment_bounds" to (0 until session.candidates.size).map { i ->
                    listOf(session.bounds[i], session.bounds[i + 1])
                },
                "segment_surfaces" to session.surfaces(),
                "segment_candidates" to session.candidates.map { it.toList() },
                "segment_selected" to session.selected.toList(),
                "segment_touched" to session.touched.toList(),
                "segment_ambiguous" to session.ambiguous.toList(),
                "segment_ambiguity_scores" to session.scores.toList(),
                "focused_segment" to session.focused,
                "ambiguous_focus" to true,
            ),
        )
    }

    /** かな 1 文字の変換（`crates/nayuta-session/src/kana.rs` の写し）。 */
    override fun transformKanaChar(ch: String, kind: String): String {
        if (ch.length != 1) return ""
        val next = when (kind) {
            "cycle" -> cycleKanaMark(ch[0])
            "small" -> applySmall(ch[0])
            "dakuten" -> applyDakuten(ch[0])
            "handakuten" -> applyHandakuten(ch[0])
            else -> null
        }
        return next?.toString() ?: ""
    }

    // ---- アクションの適用 ----

    private fun isPassThroughInAlphanumeric(action: Any?): Boolean {
        if (action !is Map<*, *>) return false
        val key = action.keys.firstOrNull() ?: return false
        return key == "Key" || key == "SuggestEnglish" || key == "RecordAcceptedEnglish"
    }

    private fun applyUnitAction(session: FakeSession, name: String): String = when (name) {
        "CycleKanaMark" -> transformKanaMark(session) { cycleKanaMark(it) }
        "ApplySmall" -> transformKanaMark(session) { applySmall(it) }
        "Convert" -> convert(session)
        "Commit" -> commit(session)
        "Backspace" -> backspace(session)
        else -> PASSTHROUGH
    }

    private fun applyVariantAction(session: FakeSession, obj: Map<String, Any?>): String {
        val entry = obj.entries.firstOrNull() ?: return PASSTHROUGH
        return when (entry.key) {
            "InsertKana" -> insertKana(session, MiniJson.string(entry.value).orEmpty())
            "MoveComposingCursor" -> moveComposingCursor(session, MiniJson.int(entry.value) ?: 0)
            "CycleKanaMark" -> transformKanaMark(session) { cycleKanaMark(it) }
            "ApplySmall" -> transformKanaMark(session) { applySmall(it) }
            "ResizeSegment" -> {
                resizeSegment(session, MiniJson.int(entry.value) ?: 0)
                segmentUi(session, withCandidates = true)
            }

            "FocusSegment" -> {
                focusSegment(session, MiniJson.int(entry.value) ?: 0)
                segmentUi(session, withCandidates = true)
            }

            "SelectCandidate" -> selectCandidate(session, MiniJson.int(entry.value) ?: 0)
            "ReplaceSegmentCandidate" -> replaceSegmentCandidate(session, MiniJson.int(entry.value) ?: 0)
            "SelectSegmentAtSurfaceOffset" -> selectSegmentAtOffset(
                session,
                MiniJson.int(MiniJson.asObject(entry.value)["offset"]) ?: 0,
            )

            "Key" -> keyAction(session, MiniJson.asObject(entry.value))
            "SuggestEnglish" -> {
                val args = MiniJson.asObject(entry.value)
                val prefix = MiniJson.string(args["prefix"]).orEmpty()
                val limit = MiniJson.int(args["limit"]) ?: 5
                suggestEnglish(prefix, limit)
            }

            "RecordAcceptedEnglish" -> {
                val word = MiniJson.string(entry.value).orEmpty()
                if (word.isNotEmpty()) acceptedEnglish.add(word)
                PASSTHROUGH
            }

            else -> PASSTHROUGH
        }
    }

    private fun insertKana(session: FakeSession, text: String): String {
        var committed: String? = null
        val isKanaMark = text.length == 1 && (text[0] == DAKUTEN || text[0] == HANDAKUTEN)
        if (session.state == "LiveConverted" || (session.state == "SegmentConverting" && isKanaMark)) {
            // ライブ変換中と単独の濁点・半濁点は確定せず、読みを保ったまま Composing へ戻す（Rust と同じ）。
            session.clearSegments()
        } else if (session.state == "SegmentConverting") {
            committed = session.surfaces().joinToString("").ifEmpty { null }
            session.clearSegments()
        }
        session.state = "Composing"
        if (text.isEmpty()) return composingUi(session)
        if (text.length == 1 && (text[0] == DAKUTEN || text[0] == HANDAKUTEN)) {
            val transform = if (text[0] == DAKUTEN) ::applyDakuten else ::applyHandakuten
            if (session.reading.isNotEmpty() && session.cursor > 0) {
                val index = session.cursor - 1
                val replaced = transform(session.reading[index])
                if (replaced != null) {
                    session.reading.setCharAt(index, replaced)
                } else {
                    session.reading.insert(session.cursor, text)
                    session.cursor++
                }
            } else if (session.reading.isEmpty()) {
                session.reading.append(text)
                session.cursor = session.reading.length
            }
        } else {
            session.reading.insert(session.cursor, text)
            session.cursor += text.length
        }
        val json = composingUi(session)
        return if (committed == null) json else withCommit(json, committed)
    }

    private fun transformKanaMark(session: FakeSession, transform: (Char) -> Char?): String {
        if (session.state == "Idle" || session.state == "LatinComposing") return PASSTHROUGH
        if (session.state == "LiveConverted" || session.state == "SegmentConverting") {
            session.clearSegments()
            session.state = "Composing"
            session.cursor = session.reading.length
        }
        if (session.cursor > 0) {
            val index = session.cursor - 1
            val next = transform(session.reading[index])
            if (next != null) session.reading.setCharAt(index, next)
        }
        return composingUi(session)
    }

    private fun moveComposingCursor(session: FakeSession, delta: Int): String {
        if (session.state == "Idle" || session.state == "LatinComposing") {
            return currentUi(session)
        }
        if (session.state == "LiveConverted" || session.state == "SegmentConverting") {
            session.clearSegments()
            session.state = "Composing"
        }
        session.cursor = (session.cursor + delta).coerceIn(0, session.reading.length)
        return composingUi(session)
    }

    private fun convert(session: FakeSession): String {
        if (session.state == "Composing") {
            buildSegments(session)
            if (session.candidates.isEmpty()) {
                session.clearSegments()
                return composingUi(session)
            }
            session.state = "SegmentConverting"
            session.livePreview = session.surfaces().joinToString("")
            session.focused = 0
            return segmentUi(session, withCandidates = true)
        }
        return when (session.state) {
            "LiveConverted" -> {
                session.state = "SegmentConverting"
                segmentUi(session, withCandidates = true)
            }

            "SegmentConverting" -> {
                val candidates = session.focusedCandidates()
                if (candidates.size > 1) {
                    val i = session.focused
                    session.selected[i] = (session.selected[i] + 1) % candidates.size
                    session.touched[i] = true
                }
                segmentUi(session, withCandidates = true)
            }

            else -> PASSTHROUGH
        }
    }

    private fun backspace(session: FakeSession): String = when (session.state) {
        "Idle" -> PASSTHROUGH
        "LiveConverted" -> {
            // ライブ変換中の ⌫ は変換の取り消しではなく 1 文字削除（Rust と同じ）
            session.clearSegments()
            session.state = "Composing"
            session.cursor = session.reading.length
            if (session.reading.isNotEmpty()) {
                session.reading.deleteCharAt(session.cursor - 1)
                session.cursor--
            }
            if (session.reading.isEmpty()) {
                session.reset()
                emptyUi(true)
            } else {
                composingUi(session)
            }
        }

        "SegmentConverting" -> {
            // 文節モードを抜けて読みの編集に戻る（文字は消さない）
            session.clearSegments()
            session.state = "Composing"
            session.cursor = session.reading.length
            composingUi(session)
        }

        else -> {
            if (session.cursor > 0) {
                session.reading.deleteCharAt(session.cursor - 1)
                session.cursor--
            }
            if (session.reading.isEmpty()) {
                session.reset()
                emptyUi(true)
            } else {
                composingUi(session)
            }
        }
    }

    private fun commit(session: FakeSession): String {
        if (session.state == "Idle") return PASSTHROUGH
        val text = when (session.state) {
            "LiveConverted", "SegmentConverting" -> session.surfaces().joinToString("")
            else -> session.reading.toString()
        }
        session.reset()
        if (text.isEmpty()) return emptyUi(true)
        return uiUpdate(handled = true, commit = text)
    }

    private fun selectCandidate(session: FakeSession, index: Int): String {
        if (session.state != "LiveConverted" && session.state != "SegmentConverting") {
            return currentUi(session)
        }
        if (session.state == "LiveConverted") session.state = "SegmentConverting"
        if (session.candidates.isEmpty()) return segmentUi(session, withCandidates = true)
        val i = session.focused.coerceIn(0, session.candidates.size - 1)
        if (index < session.candidates[i].size) {
            session.selected[i] = index
            session.touched[i] = true
        }
        if (session.candidates.size == 1) {
            val text = session.surfaces().joinToString("")
            session.reset()
            return uiUpdate(handled = true, commit = text)
        }
        return segmentUi(session, withCandidates = true)
    }

    private fun replaceSegmentCandidate(session: FakeSession, index: Int): String {
        if (session.state != "LiveConverted" && session.state != "SegmentConverting") {
            return currentUi(session)
        }
        if (session.state == "LiveConverted") session.state = "SegmentConverting"
        if (session.candidates.isEmpty()) return segmentUi(session, withCandidates = true)
        val i = session.focused.coerceIn(0, session.candidates.size - 1)
        if (index < session.candidates[i].size) {
            session.selected[i] = index
            session.touched[i] = true
        }
        return segmentUi(session, withCandidates = true)
    }

    private fun selectSegmentAtOffset(session: FakeSession, offset: Int): String {
        if (session.state != "LiveConverted" && session.state != "SegmentConverting") {
            return currentUi(session)
        }
        val surfaces = session.surfaces()
        val index = segmentIndexForSurfaceOffset(surfaces, offset) ?: return currentUi(session)
        session.state = "SegmentConverting"
        session.focused = index
        return segmentUi(session, withCandidates = true)
    }

    private fun focusSegment(session: FakeSession, delta: Int) {
        if (session.state != "SegmentConverting" || session.candidates.isEmpty()) return
        val last = session.candidates.size - 1
        session.focused = (session.focused + delta).coerceIn(0, last)
    }

    private fun resizeSegment(session: FakeSession, delta: Int) {
        if (session.state != "SegmentConverting" || session.candidates.isEmpty()) return
        val reading = session.reading.toString()
        val i = session.focused.coerceIn(0, session.candidates.size - 1)
        if (delta < 0) {
            if (session.bounds[i + 1] - session.bounds[i] > 1) {
                session.bounds[i + 1] -= 1
                if (i == session.candidates.size - 1 && session.bounds[i + 1] < reading.length) {
                    session.bounds.add(reading.length)
                    addSegment(session, session.bounds[i + 1], reading.length)
                }
                refreshSegment(session, i)
                if (i + 1 < session.candidates.size) refreshSegment(session, i + 1)
                session.touched[i] = true
            } else if (i > 0) {
                session.focused = i - 1
            }
        } else if (session.bounds[i + 1] < reading.length) {
            session.bounds[i + 1] += 1
            while (i + 1 < session.candidates.size && session.bounds[i + 2] <= session.bounds[i + 1]) {
                removeSegmentAt(session, i + 1)
            }
            refreshSegment(session, i)
            if (i + 1 < session.candidates.size) refreshSegment(session, i + 1)
            session.touched[i] = true
        } else if (i < session.candidates.size - 1) {
            session.focused = i + 1
        }
    }

    private fun keyAction(session: FakeSession, event: Map<String, Any?>): String {
        // 英数モードでは Rust はキーを一切握らない
        if (session.mode == "alphanumeric") return PASSTHROUGH
        val modifiers = MiniJson.asObject(event["modifiers"])
        val shift = MiniJson.bool(modifiers["shift"]) ?: false
        val rawCode = event["code"]
        val code = if (rawCode is String) {
            rawCode
        } else {
            MiniJson.string(MiniJson.asObject(rawCode)["Char"])
        } ?: return PASSTHROUGH
        return when {
            code == "Backspace" -> backspace(session)
            code == "Enter" -> commit(session)
            code == "Space" -> convert(session)
            code == "Escape" -> {
                val handled = session.state != "Idle"
                session.reset()
                emptyUi(handled)
            }

            code == "Left" -> moveComposingCursor(session, -1)
            code == "Right" -> moveComposingCursor(session, 1)
            code.length == 1 -> {
                if (shift) PASSTHROUGH else insertKana(session, code)
            }

            else -> PASSTHROUGH
        }
    }

    private fun suggestEnglish(prefix: String, limit: Int): String {
        if (prefix.isEmpty() || limit <= 0) return PASSTHROUGH
        val lower = prefix.lowercase()
        val matches = englishWords.filter { it.lowercase().startsWith(lower) }.take(limit)
        if (matches.isEmpty()) return PASSTHROUGH
        return uiUpdate(
            handled = false,
            candidates = matches,
        )
    }

    // ---- 文節の組み立て ----

    private fun buildSegments(session: FakeSession) {
        val reading = session.reading.toString()
        session.bounds.clear()
        session.candidates.clear()
        session.selected.clear()
        session.touched.clear()
        session.ambiguous.clear()
        session.scores.clear()
        session.bounds.add(0)
        for (segment in sessionSegmenter(reading)) {
            if (segment.end <= session.bounds.last()) continue
            session.bounds.add(segment.end)
            session.candidates.add(segment.candidates.toMutableList())
            session.selected.add(0)
            session.touched.add(false)
            session.ambiguous.add(segment.ambiguous)
            session.scores.add(segment.score)
        }
        if (session.candidates.isEmpty()) {
            session.bounds.clear()
            return
        }
        if (session.bounds.last() != reading.length) {
            val start = session.bounds.last()
            session.bounds.add(reading.length)
            addSegment(session, start, reading.length)
        }
    }

    private fun addSegment(session: FakeSession, start: Int, end: Int) {
        val part = session.reading.substring(start, end)
        session.candidates.add(sessionCandidatesFor(part).toMutableList())
        session.selected.add(0)
        session.touched.add(false)
        session.ambiguous.add(false)
        session.scores.add(Float.NEGATIVE_INFINITY)
    }

    private fun refreshSegment(session: FakeSession, index: Int) {
        if (index < 0 || index >= session.candidates.size) return
        val part = session.reading.substring(session.bounds[index], session.bounds[index + 1])
        session.candidates[index] = sessionCandidatesFor(part).toMutableList()
        session.selected[index] = 0
        session.ambiguous[index] = false
        session.scores[index] = Float.NEGATIVE_INFINITY
    }

    private fun removeSegmentAt(session: FakeSession, index: Int) {
        if (index < 0 || index >= session.candidates.size) return
        session.bounds.removeAt(index)
        session.candidates.removeAt(index)
        session.selected.removeAt(index)
        session.touched.removeAt(index)
        session.ambiguous.removeAt(index)
        session.scores.removeAt(index)
    }

    /** 未確定テキスト内のオフセットから文節を逆引きする（`segment_editor.rs` の写し）。 */
    private fun segmentIndexForSurfaceOffset(surfaces: List<String>, offset: Int): Int? {
        if (surfaces.isEmpty() || offset < 0) return null
        var position = 0
        var lastNonEmpty = -1
        for (i in surfaces.indices) {
            val length = surfaces[i].length
            if (length <= 0) continue
            lastNonEmpty = i
            if (offset < position + length) return i
            position += length
        }
        if (offset == position && lastNonEmpty >= 0) return lastNonEmpty
        return null
    }

    // ---- UiUpdate の組み立て ----

    private fun currentUi(session: FakeSession): String = when (session.state) {
        "Idle" -> emptyUi(false)
        "Composing" -> composingUi(session)
        "LiveConverted" -> segmentsUi(session, withCandidates = false)
        "SegmentConverting" -> segmentUi(session, withCandidates = true)
        else -> emptyUi(false)
    }

    private fun emptyUi(handled: Boolean): String = uiUpdate(handled = handled)

    private fun composingUi(session: FakeSession): String {
        val text = session.reading.toString()
        val cursor = session.cursor.coerceIn(0, text.length)
        val liveAfter = if (liveDelayMs > 0 && text.isNotEmpty() && cursor >= text.length) {
            liveDelayMs
        } else {
            null
        }
        return uiUpdate(
            handled = true,
            preedit = if (text.isEmpty()) emptyList() else listOf(text to "Underline"),
            preeditCursor = if (cursor < text.length) cursor else null,
            liveAfterMs = liveAfter,
        )
    }

    private fun segmentUi(session: FakeSession, withCandidates: Boolean): String =
        segmentsUi(session, withCandidates)

    private fun segmentsUi(session: FakeSession, withCandidates: Boolean): String {
        val spans = session.candidates.indices.map { i ->
            val surface = session.candidates[i]
                .getOrNull(session.selected.getOrElse(i) { 0 })
                .orEmpty()
            val style = when {
                i == session.focused && (session.state == "SegmentConverting") -> "Selected"
                session.ambiguous.getOrElse(i) { false } -> "Ambiguous"
                else -> "Underline"
            }
            surface to style
        }
        val candidates = if (withCandidates) session.focusedCandidates() else emptyList()
        return uiUpdate(
            handled = true,
            preedit = spans,
            candidates = candidates.ifEmpty { null },
            candidateCursor = session.focusedSelected(),
        )
    }

    private fun uiUpdate(
        handled: Boolean,
        commit: String? = null,
        preedit: List<Pair<String, String>> = emptyList(),
        preeditCursor: Int? = null,
        candidates: List<String>? = null,
        candidateCursor: Int = 0,
        liveAfterMs: Int? = null,
        mode: String? = null,
    ): String = MiniJson.write(
        mapOf(
            "handled" to handled,
            "commit_text" to commit,
            "preedit" to preedit.map { (text, style) ->
                mapOf("text" to text, "style" to style)
            },
            "preedit_cursor" to preeditCursor,
            "aux_text" to null,
            "candidates" to candidates?.let { surfaces ->
                mapOf(
                    "items" to surfaces.map { mapOf("surface" to it, "annotation" to null) },
                    "cursor" to candidateCursor,
                    "page_size" to 9,
                )
            },
            "live_convert_after_ms" to liveAfterMs,
            "mode" to mode,
        ),
    )

    /** 既存の JSON へ確定テキストを足す（未確定と確定が同時に返るケース用）。 */
    private fun withCommit(json: String, commit: String): String {
        val obj = MiniJson.parseObject(json)
        obj["commit_text"] = commit
        return MiniJson.write(obj)
    }

    companion object {
        /** Rust が返す「更新なし」JSON（キー構成は本物と同じ）。 */
        const val NO_UPDATE =
            "{\"available\":false,\"is_same_version_rebuild\":false,\"tag_name\":\"\",\"version\":\"\"," +
                "\"name\":\"\",\"body\":\"\",\"html_url\":\"\",\"apk_name\":null," +
                "\"apk_download_url\":null,\"apk_size_bytes\":null,\"apk_sha256\":null," +
                "\"notify_key\":\"\",\"error\":null}"

        /** 何もしない `UiUpdate`（Rust の `UiUpdate::passthrough()`）。 */
        const val PASSTHROUGH =
            "{\"handled\":false,\"commit_text\":null,\"preedit\":[],\"preedit_cursor\":null," +
                "\"aux_text\":null,\"candidates\":null,\"live_convert_after_ms\":null,\"mode\":null}"

        /** セッションが無いときのスナップショット。 */
        const val SNAPSHOT_IDLE =
            "{\"state\":\"Idle\",\"reading\":\"\",\"cursor\":0,\"mode\":\"hiragana\"," +
                "\"live_preview\":null,\"segment_bounds\":[],\"segment_surfaces\":[]," +
                "\"segment_candidates\":[],\"segment_selected\":[],\"segment_touched\":[]," +
                "\"segment_ambiguous\":[],\"segment_ambiguity_scores\":[]," +
                "\"focused_segment\":0,\"ambiguous_focus\":true}"

        /** 単独入力の濁点。 */
        private const val DAKUTEN = '\u309B'

        /** 単独入力の半濁点。 */
        private const val HANDAKUTEN = '\u309C'

        private val DAKUTEN_PAIRS = listOf(
            'か' to 'が', 'き' to 'ぎ', 'く' to 'ぐ', 'け' to 'げ', 'こ' to 'ご',
            'さ' to 'ざ', 'し' to 'じ', 'す' to 'ず', 'せ' to 'ぜ', 'そ' to 'ぞ',
            'た' to 'だ', 'ち' to 'ぢ', 'つ' to 'づ', 'て' to 'で', 'と' to 'ど',
            'は' to 'ば', 'ひ' to 'び', 'ふ' to 'ぶ', 'へ' to 'べ', 'ほ' to 'ぼ',
            'う' to 'ゔ',
            'カ' to 'ガ', 'キ' to 'ギ', 'ク' to 'グ', 'ケ' to 'ゲ', 'コ' to 'ゴ',
            'サ' to 'ザ', 'シ' to 'ジ', 'ス' to 'ズ', 'セ' to 'ゼ', 'ソ' to 'ゾ',
            'タ' to 'ダ', 'チ' to 'ヂ', 'ツ' to 'ヅ', 'テ' to 'デ', 'ト' to 'ド',
            'ハ' to 'バ', 'ヒ' to 'ビ', 'フ' to 'ブ', 'ヘ' to 'ベ', 'ホ' to 'ボ',
            'ウ' to 'ヴ',
        )

        private val HANDAKUTEN_PAIRS = listOf(
            'は' to 'ぱ', 'ひ' to 'ぴ', 'ふ' to 'ぷ', 'へ' to 'ぺ', 'ほ' to 'ぽ',
            'ハ' to 'パ', 'ヒ' to 'ピ', 'フ' to 'プ', 'ヘ' to 'ペ', 'ホ' to 'ポ',
        )

        private val SMALL_PAIRS = listOf(
            'あ' to 'ぁ', 'い' to 'ぃ', 'う' to 'ぅ', 'え' to 'ぇ', 'お' to 'ぉ',
            'つ' to 'っ', 'や' to 'ゃ', 'ゆ' to 'ゅ', 'よ' to 'ょ', 'わ' to 'ゎ',
            'ア' to 'ァ', 'イ' to 'ィ', 'ウ' to 'ゥ', 'エ' to 'ェ', 'オ' to 'ォ',
            'ツ' to 'ッ', 'ヤ' to 'ャ', 'ユ' to 'ュ', 'ヨ' to 'ョ', 'ワ' to 'ヮ',
        )

        private fun forward(pairs: List<Pair<Char, Char>>, ch: Char): Char? =
            pairs.firstOrNull { it.first == ch }?.second

        private fun inverse(pairs: List<Pair<Char, Char>>, ch: Char): Char? =
            pairs.firstOrNull { it.second == ch }?.first

        /** 濁点を付ける（か→が、は→ば、う→ゔ）。 */
        fun applyDakuten(ch: Char): Char? = forward(DAKUTEN_PAIRS, ch)

        /** 半濁点を付ける（は→ぱ、ば→ぱ）。 */
        fun applyHandakuten(ch: Char): Char? {
            inverse(DAKUTEN_PAIRS, ch)?.let { base ->
                forward(HANDAKUTEN_PAIRS, base)?.let { return it }
            }
            return forward(HANDAKUTEN_PAIRS, ch)
        }

        /** 小書きにする（あ→ぁ、つ→っ）。 */
        fun applySmall(ch: Char): Char? = forward(SMALL_PAIRS, ch)

        /**
         * 「゛゜小」1 回分の巡回（`crates/nayuta-session/src/kana.rs` と同じ順序）。
         */
        fun cycleKanaMark(ch: Char): Char? {
            when (ch) {
                'っ' -> return 'づ'
                'ッ' -> return 'ヅ'
                'う' -> return 'ゔ'
                'ウ' -> return 'ヴ'
            }
            inverse(SMALL_PAIRS, ch)?.let { return it }
            inverse(HANDAKUTEN_PAIRS, ch)?.let { return it }
            inverse(DAKUTEN_PAIRS, ch)?.let { base ->
                return forward(HANDAKUTEN_PAIRS, base) ?: base
            }
            applySmall(ch)?.let { return it }
            if (ch != 'つ' && ch != 'ツ') {
                applyDakuten(ch)?.let { return it }
            }
            return null
        }
    }
}
