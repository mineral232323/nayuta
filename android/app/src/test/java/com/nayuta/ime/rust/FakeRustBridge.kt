package com.nayuta.ime.rust

/**
 * テスト用のフェイクバックエンド。
 *
 * 設定・ユーザー辞書・学習 JSON・カスタム英単語は本物のメモリ内実装
 * （[InMemoryBackend]）へそのまま委譲し、**変換結果とリリース判定だけ**を
 * テストから差し替える。これにより
 * 「Rust が返した JSON を Kotlin がどう解釈するか」を、実際のネイティブ無しで
 * 検証できる（`docs/rust-unification.md` §6.3）。
 *
 * 使い方:
 * ```
 * @Before fun setUp() {
 *     bridge = FakeRustBridge().apply { convertResult = listOf("今日", "京") }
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

    override fun evaluateReleaseUpdateJson(
        releasesJson: String,
        currentVersion: String,
        currentApkSha256: String?,
        includePrereleases: Boolean,
    ): String = releaseEvaluationJson

    override fun shouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean = shouldCheck

    override fun isAllowedReleaseUrl(url: String): Boolean = allowedReleaseUrl

    companion object {
        /** Rust が返す「更新なし」JSON（キー構成は本物と同じ）。 */
        const val NO_UPDATE =
            "{\"available\":false,\"is_same_version_rebuild\":false,\"tag_name\":\"\"," +
                "\"version\":\"\",\"name\":\"\",\"body\":\"\",\"html_url\":\"\"," +
                "\"apk_name\":null,\"apk_download_url\":null,\"apk_size_bytes\":null," +
                "\"apk_sha256\":null,\"notify_key\":\"\",\"error\":null}"
    }
}
