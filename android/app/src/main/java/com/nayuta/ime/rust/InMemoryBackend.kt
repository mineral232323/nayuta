package com.nayuta.ime.rust

/**
 * ネイティブライブラリが無い環境（ホスト JVM / Robolectric）向けのメモリ内実装。
 *
 * `System.loadLibrary("nayuta_android")` は Linux x86_64 の JVM では必ず
 * `UnsatisfiedLinkError` になる。そこで落とさずに済ませるための**安全弁**で、
 * 変換・推論はできないが、設定の読み書き・ユーザー辞書・英語辞書・学習 JSON の
 * 往復だけは実際に動くようにしてある。これにより `testDebugUnitTest` では
 * 純 Kotlin / Android 側の振る舞い（設定の反映・辞書の委譲・マイグレーション）を
 * そのまま検証できる。
 *
 * **Rust の判定ロジックをここへ複製しないこと。** アップデート判定と変換は
 * ネイティブ側が唯一の実装で、ここは「何も無い」を返す。
 */
internal class InMemoryBackend : NayutaRustBridge.RustBridgeBackend {

    /** このインスタンスが返すハンドル（テストで使い回せる固定値）。 */
    private val handle = nextHandle()

    /** 学習 JSON の「確定回数」（表示用）。 */
    var learningCount: Long = 0L
        private set

    /** `NayutaConfig` の JSON（`setConfigJson` で置き換わる）。 */
    @Volatile
    private var configJson: String = "{}"

    /** カスタム英単語リスト（`en_words.txt` 相当）。 */
    @Volatile
    private var englishWords: String = ""

    /** 語彙（`model/unigram_vocab.tsv` 相当。この実装では使わない）。 */
    @Volatile
    private var unigramBytes: ByteArray? = null

    @Volatile
    private var englishBytes: ByteArray? = null

    /** ユーザー辞書（読み → 表記と品詞の並び、登録順は新しいものが先頭）。 */
    private val userDict = LinkedHashMap<String, MutableList<Pair<String, String>>>()

    /** 学習 JSON（`semantic_learner.json` 相当）。 */
    @Volatile
    private var learningJson: String = "{}"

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
        this.unigramBytes = unigramBytes
        this.englishBytes = englishBytes
        return handle
    }

    override fun destroyRuntime(handle: Long) = Unit

    override fun awaitEngineReady(handle: Long, timeoutMs: Long): Boolean = false

    override fun statusJson(handle: Long): String = MiniJson.write(
        mapOf(
            "engine_status" to "unavailable",
            "has_scorer" to false,
            "has_refiner" to false,
            "online_updates" to learningCount,
            "user_dict_entries" to userDictSize(),
            "engine_loaded" to false,
            "sessions" to 0,
        ),
    )

    override fun createSession(handle: Long): Long = SESSION_ID

    override fun destroySession(handle: Long, sessionId: Long) = Unit

    override fun processActionJson(
        handle: Long,
        sessionId: Long,
        actionJson: String,
        leftContext: String?,
        rightContext: String?,
        inhibitLearning: Boolean,
    ): String = PASSTHROUGH

    override fun triggerLiveConvertJson(
        handle: Long,
        sessionId: Long,
        leftContext: String?,
        rightContext: String?,
    ): String = PASSTHROUGH

    override fun focusOutJson(handle: Long, sessionId: Long): String = PASSTHROUGH

    override fun resetSessionJson(handle: Long, sessionId: Long): String = PASSTHROUGH

    override fun setInputModeJson(handle: Long, sessionId: Long, modeJson: String): String {
        val mode = if (modeJson.contains("alphanumeric")) "alphanumeric" else "hiragana"
        return MiniJson.write(
            mapOf(
                "handled" to true,
                "commit_text" to null,
                "preedit" to emptyList<Any?>(),
                "preedit_cursor" to null,
                "aux_text" to null,
                "candidates" to null,
                "live_convert_after_ms" to null,
                "mode" to mode,
            ),
        )
    }

    /**
     * 状態機械を持たないので「Idle の空スナップショット」を返す。
     *
     * **Rust の状態遷移をここへ複製しないこと。** テスト用の振る舞いは
     * `FakeRustBridge`（`app/src/test`）側で組み立てる。
     */
    override fun sessionSnapshotJson(handle: Long, sessionId: Long): String = MiniJson.write(
        mapOf(
            "state" to "Idle",
            "reading" to "",
            "cursor" to 0,
            "mode" to "hiragana",
            "live_preview" to null,
            "segment_bounds" to emptyList<Any?>(),
            "segment_surfaces" to emptyList<Any?>(),
            "segment_candidates" to emptyList<Any?>(),
            "segment_selected" to emptyList<Any?>(),
            "segment_touched" to emptyList<Any?>(),
            "segment_ambiguous" to emptyList<Any?>(),
            "segment_ambiguity_scores" to emptyList<Any?>(),
            "focused_segment" to 0,
            "ambiguous_focus" to true,
        ),
    )

    /** かな種の変換表は Rust 側にしかないので、ここでは「変化しない」を返す。 */
    override fun transformKanaChar(ch: String, kind: String): String = ""

    override fun convertJson(
        handle: Long,
        reading: String,
        leftContext: String,
        rightContext: String,
    ): String = EMPTY_ARRAY

    override fun segmentsJson(
        handle: Long,
        reading: String,
        leftContext: String,
        rightContext: String,
    ): String = EMPTY_ARRAY

    override fun candidatesForJson(handle: Long, reading: String): String = EMPTY_ARRAY

    override fun shouldAutoLearnUserWord(handle: Long, reading: String, surface: String): Boolean =
        true

    override fun learn(
        handle: Long,
        context: String,
        reading: String,
        candidatesJson: String,
        chosen: Int,
    ) {
        learningCount++
    }

    override fun suggestEnglishJson(handle: Long, prefix: String, limit: Int): String {
        if (limit <= 0 || prefix.isEmpty()) return EMPTY_ARRAY
        val lower = prefix.lowercase()
        val matches = englishWordSet()
            .filter { it.lowercase().startsWith(lower) }
            .take(limit)
        return MiniJson.write(matches)
    }

    override fun recordAcceptedEnglish(handle: Long, word: String) {
        val text = word.trim()
        if (text.isEmpty()) return
        val known = englishWordSet()
        if (known.any { it.equals(text, ignoreCase = true) }) return
        englishWords = if (englishWords.isBlank()) text else "$englishWords\n$text"
    }

    override fun getConfigJson(handle: Long): String = configJson

    override fun setConfigJson(handle: Long, configJson: String): String {
        val parsed = MiniJson.parseObject(configJson)
        if (parsed.isNotEmpty() || configJson.trim() == "{}") this.configJson = configJson
        return this.configJson
    }

    /**
     * 設定カタログ（6 カテゴリ）。
     *
     * Rust の `SettingsCatalog::categories` を呼べないので、同じ内容を持つ
     * [SettingsCatalogFallback] を返す。設定画面はここを読んで描画するため、
     * `.so` 無しの Robolectric 単体テストでもカタログ駆動の描画がそのまま通る。
     */
    override fun settingsCatalogJson(platform: String): String =
        SettingsCatalogFallback.json(platform)

    override fun userDictListJson(handle: Long): String {
        val out = ArrayList<Map<String, String>>()
        for (reading in userDict.keys.sorted()) {
            for ((surface, pos) in userDict[reading].orEmpty()) {
                out.add(mapOf("reading" to reading, "surface" to surface, "pos" to pos))
            }
        }
        return MiniJson.write(out)
    }

    override fun userDictAdd(handle: Long, reading: String, surface: String, posId: String): Boolean {
        if (reading.isEmpty() || surface.isEmpty()) return false
        val list = userDict.getOrPut(reading) { ArrayList() }
        val index = list.indexOfFirst { it.first == surface }
        if (index >= 0) {
            list[index] = surface to posId
            return false
        }
        list.add(0, surface to posId)
        return true
    }

    override fun userDictSetPos(
        handle: Long,
        reading: String,
        surface: String,
        posId: String,
    ): Boolean {
        val list = userDict[reading] ?: return false
        val index = list.indexOfFirst { it.first == surface }
        if (index < 0) return false
        val changed = list[index].second != posId
        list[index] = surface to posId
        return changed
    }

    override fun userDictRemove(handle: Long, reading: String, surface: String): Boolean {
        val list = userDict[reading] ?: return false
        val removed = list.removeAll { it.first == surface }
        if (list.isEmpty()) userDict.remove(reading)
        return removed
    }

    override fun userDictClear(handle: Long): Boolean {
        userDict.clear()
        return true
    }

    override fun userDictExportTsv(handle: Long): String {
        val out = StringBuilder()
        for (reading in userDict.keys) {
            for ((surface, pos) in userDict[reading].orEmpty()) {
                out.append(reading).append('\t').append(surface)
                if (pos != DEFAULT_POS) out.append('\t').append(pos)
                out.append('\n')
            }
        }
        return out.toString()
    }

    /** TSV を取り込み、**新規に増えた件数**を返す（既存は品詞だけ更新する）。 */
    override fun userDictImportTsv(handle: Long, tsv: String): Int {
        var added = 0
        for (line in tsv.lines().asReversed()) {
            if (line.isEmpty() || line.startsWith("#")) continue
            val columns = line.split('\t')
            if (columns.size < 2) continue
            val reading = columns[0]
            val surface = columns[1]
            if (reading.isEmpty() || surface.isEmpty()) continue
            val pos = columns.getOrNull(2)?.takeIf { it.isNotEmpty() } ?: DEFAULT_POS
            if (userDictAdd(handle, reading, surface, pos)) added++
        }
        return added
    }

    override fun resetLearning(handle: Long): Boolean {
        learningJson = "{}"
        learningCount = 0L
        return true
    }

    override fun exportLearningJson(handle: Long): String = learningJson

    override fun importLearningJson(handle: Long, json: String): Long {
        learningJson = if (json.isBlank()) "{}" else json
        learningCount = MiniJson.long(MiniJson.parseObject(learningJson)["updates"]) ?: 0L
        return learningCount
    }

    override fun getEnglishWords(handle: Long): String = englishWords

    override fun setEnglishWords(handle: Long, content: String): Boolean {
        englishWords = content
        return true
    }

    override fun evaluateReleaseUpdateJson(
        releasesJson: String,
        currentVersion: String,
        currentApkSha256: String?,
        includePrereleases: Boolean,
    ): String = NO_UPDATE_JSON

    override fun shouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean = false

    override fun isAllowedReleaseUrl(url: String): Boolean = false

    // ---- 内部 ----

    private fun userDictSize(): Int = userDict.values.sumOf { it.size }

    private fun englishWordSet(): List<String> = englishWords.lines()
        .map { it.trim() }
        .filter { it.isNotEmpty() && !it.startsWith("#") }

    private companion object {
        /** 既定の品詞 ID（Rust の `UserPos::Noun`）。 */
        const val DEFAULT_POS = "noun"
        const val EMPTY_ARRAY = "[]"

        /** この実装が返すセッション ID（`0` は Rust 側の無効ハンドルなので使わない）。 */
        const val SESSION_ID = 1L

        /** 状態機械が無いので「何もしない」を表す `UiUpdate`（確定も未確定も作らない）。 */
        const val PASSTHROUGH =
            "{\"handled\":false,\"commit_text\":null,\"preedit\":[],\"preedit_cursor\":null," +
                "\"aux_text\":\"native runtime unavailable\",\"candidates\":null," +
                "\"live_convert_after_ms\":null,\"mode\":null}"

        /** リリース判定の形（全キーあり）を保った「更新なし」。 */
        const val NO_UPDATE_JSON =
            "{\"available\":false,\"is_same_version_rebuild\":false,\"tag_name\":\"\"," +
                "\"version\":\"\",\"name\":\"\",\"body\":\"\",\"html_url\":\"\"," +
                "\"apk_name\":null,\"apk_download_url\":null,\"apk_size_bytes\":null," +
                "\"apk_sha256\":null,\"notify_key\":\"\"," +
                "\"error\":\"native runtime unavailable\"}"

        /** インスタンスごとに別のハンドルを返す（テストで取り違えないように）。 */
        private val handles = java.util.concurrent.atomic.AtomicLong(1L)

        fun nextHandle(): Long = handles.getAndIncrement()
    }
}
