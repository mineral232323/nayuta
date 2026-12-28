package com.nayuta.ime.rust

import android.content.Context
import android.content.res.AssetFileDescriptor
import android.content.res.AssetManager
import android.util.Log
import com.nayuta.ime.keyboard.SoftKeyAlt
import java.io.File

/**
 * `libnayuta_android.so`（`crates/nayuta-android-jni`）への唯一の接点。
 *
 * 設計書 `docs/rust-unification.md` §5.1 / §5.2 / §5.4 / §5.5 / §6.2 の Phase 3 で、
 * 変換・ユーザー辞書・英単語予測・設定・アップデート判定の実体を Rust へ移した。
 * Kotlin 側に残るのは「JNI の宣言」「アセットの fd 渡し」「旧データの一度きりの
 * マイグレーション」だけ。
 *
 * ## 38 本の JNI エントリポイント
 *
 * [RustBridgeBackend] が全 API の契約で、[NativeBackend] が下の `@JvmStatic external fun`
 * をそのまま呼ぶ。ホスト JVM / Robolectric では `System.loadLibrary("nayuta_android")` が
 * `UnsatisfiedLinkError` になるため、その場合は [InMemoryBackend] へ静かに切り替える
 * （例外は投げない）。テストは [setBackendForTest] でフェイクへ差し替えられる。
 *
 * ## アセットの渡し方
 *
 * `build.gradle.kts` の `noCompress = listOf("nv2b", "onnx")` により
 * `AssetManager.openFd()` が「fd + オフセット + 長さ」を返せる。これを
 * `nativeCreateRuntime` へ渡すと Rust 側が同期 `dup(2)` してから `mmap(2)` するので、
 * Kotlin の `use { }` を抜けて fd を閉じても読み込みは壊れない
 * （`crates/nayuta-android-jni/src/bridge.rs` の `dup_asset_fds`）。
 */
object NayutaRustBridge {

    private const val TAG = "NayutaRustBridge"

    /** ネイティブライブラリ名（`jniLibs/<abi>/libnayuta_android.so`）。 */
    private const val LIBRARY = "nayuta_android"

    /** 共有ライブラリの読み込みに成功したか（失敗してもアプリは動かす）。 */
    private val nativeLoaded: Boolean = try {
        System.loadLibrary(LIBRARY)
        true
    } catch (e: UnsatisfiedLinkError) {
        Log.i(TAG, "lib$LIBRARY.so を読み込めないためメモリ内実装で動きます: ${e.message}")
        false
    } catch (e: SecurityException) {
        Log.i(TAG, "lib$LIBRARY.so の読み込みが許可されていません: ${e.message}")
        false
    }

    /**
     * 全 API の契約。型は Rust 側の `jni_api.rs` と 1:1 で対応する。
     *
     * `Long` はハンドル（`0` が無効）、`Int` は fd、`Boolean` / 文字列はそのまま。
     * どのメソッドも例外を投げない（失敗は既定値）。
     */
    interface RustBridgeBackend {
        // ---- ランタイム ----
        fun createRuntime(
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
        ): Long

        fun destroyRuntime(handle: Long)

        fun awaitEngineReady(handle: Long, timeoutMs: Long): Boolean

        fun statusJson(handle: Long): String

        // ---- セッション（Phase 4 で使う） ----
        fun createSession(handle: Long): Long

        fun destroySession(handle: Long, sessionId: Long)

        fun processActionJson(
            handle: Long,
            sessionId: Long,
            actionJson: String,
            leftContext: String?,
            rightContext: String?,
            inhibitLearning: Boolean = false,
        ): String

        fun triggerLiveConvertJson(
            handle: Long,
            sessionId: Long,
            leftContext: String?,
            rightContext: String?,
        ): String

        fun focusOutJson(handle: Long, sessionId: Long): String

        fun resetSessionJson(handle: Long, sessionId: Long): String

        fun setInputModeJson(handle: Long, sessionId: Long, modeJson: String): String

        /** セッション内部状態のデバッグスナップショット（[SessionSnapshot] の JSON）。 */
        fun sessionSnapshotJson(handle: Long, sessionId: Long): String

        /**
         * かな 1 文字を `kind` で変換する（`"cycle"` / `"small"` / `"dakuten"` / `"handakuten"`）。
         *
         * セッションを通さず確定済みテキストを書き換えるときだけ使う純粋関数。
         * 変換できない（変化しない）場合は空文字列が返る。
         */
        fun transformKanaChar(ch: String, kind: String): String

        // ---- 変換 ----
        fun convertJson(handle: Long, reading: String, leftContext: String, rightContext: String): String

        fun segmentsJson(handle: Long, reading: String, leftContext: String, rightContext: String): String

        fun candidatesForJson(handle: Long, reading: String): String

        fun shouldAutoLearnUserWord(handle: Long, reading: String, surface: String): Boolean

        fun learn(handle: Long, context: String, reading: String, candidatesJson: String, chosen: Int)

        // ---- 英単語 ----
        fun suggestEnglishJson(handle: Long, prefix: String, limit: Int): String

        fun recordAcceptedEnglish(handle: Long, word: String)

        // ---- 設定 ----
        fun getConfigJson(handle: Long): String

        fun setConfigJson(handle: Long, configJson: String): String

        fun settingsCatalogJson(platform: String): String

        // ---- ユーザー辞書 ----
        fun userDictListJson(handle: Long): String

        fun userDictAdd(handle: Long, reading: String, surface: String, posId: String): Boolean

        fun userDictSetPos(handle: Long, reading: String, surface: String, posId: String): Boolean

        fun userDictRemove(handle: Long, reading: String, surface: String): Boolean

        fun userDictClear(handle: Long): Boolean

        fun userDictExportTsv(handle: Long): String

        fun userDictImportTsv(handle: Long, tsv: String): Int

        // ---- 学習（旧 OnlineLearner の置き換え先） ----
        fun resetLearning(handle: Long): Boolean

        fun exportLearningJson(handle: Long): String

        fun importLearningJson(handle: Long, json: String): Long

        fun getEnglishWords(handle: Long): String

        fun setEnglishWords(handle: Long, content: String): Boolean

        // ---- アップデート判定（通信は Kotlin 側だけ） ----
        fun evaluateReleaseUpdateJson(
            releasesJson: String,
            currentVersion: String,
            currentApkSha256: String?,
            includePrereleases: Boolean,
        ): String

        fun shouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean

        fun isAllowedReleaseUrl(url: String): Boolean
    }

    // ==================================================================
    // JNI 宣言（`crates/nayuta-android-jni/src/jni_api.rs` と完全一致）
    // ==================================================================

    @JvmStatic
    external fun nativeCreateRuntime(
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
    ): Long

    @JvmStatic
    external fun nativeDestroyRuntime(handle: Long)

    @JvmStatic
    external fun nativeAwaitEngineReady(handle: Long, timeoutMs: Long): Boolean

    @JvmStatic
    external fun nativeStatusJson(handle: Long): String

    @JvmStatic
    external fun nativeCreateSession(handle: Long): Long

    @JvmStatic
    external fun nativeDestroySession(handle: Long, sessionId: Long)

    @JvmStatic
    external fun nativeProcessActionJson(
        handle: Long,
        sessionId: Long,
        actionJson: String,
        leftContext: String?,
        rightContext: String?,
        inhibitLearning: Boolean,
    ): String

    @JvmStatic
    external fun nativeTriggerLiveConvertJson(
        handle: Long,
        sessionId: Long,
        leftContext: String?,
        rightContext: String?,
    ): String

    @JvmStatic
    external fun nativeFocusOutJson(handle: Long, sessionId: Long): String

    @JvmStatic
    external fun nativeResetSessionJson(handle: Long, sessionId: Long): String

    @JvmStatic
    external fun nativeSetInputModeJson(handle: Long, sessionId: Long, modeJson: String): String

    @JvmStatic
    external fun nativeSessionSnapshotJson(handle: Long, sessionId: Long): String

    @JvmStatic
    external fun nativeTransformKanaChar(ch: String, kind: String): String

    @JvmStatic
    external fun nativeConvertJson(
        handle: Long,
        reading: String,
        leftContext: String,
        rightContext: String,
    ): String

    @JvmStatic
    external fun nativeSegmentsJson(
        handle: Long,
        reading: String,
        leftContext: String,
        rightContext: String,
    ): String

    @JvmStatic
    external fun nativeCandidatesForJson(handle: Long, reading: String): String

    @JvmStatic
    external fun nativeShouldAutoLearnUserWord(handle: Long, reading: String, surface: String): Boolean

    @JvmStatic
    external fun nativeLearn(
        handle: Long,
        context: String,
        reading: String,
        candidatesJson: String,
        chosen: Int,
    )

    @JvmStatic
    external fun nativeSuggestEnglishJson(handle: Long, prefix: String, limit: Int): String

    @JvmStatic
    external fun nativeRecordAcceptedEnglish(handle: Long, word: String)

    @JvmStatic
    external fun nativeGetConfigJson(handle: Long): String

    @JvmStatic
    external fun nativeSetConfigJson(handle: Long, configJson: String): String

    @JvmStatic
    external fun nativeSettingsCatalogJson(platform: String): String

    @JvmStatic
    external fun nativeUserDictListJson(handle: Long): String

    @JvmStatic
    external fun nativeUserDictAdd(handle: Long, reading: String, surface: String, posId: String): Boolean

    @JvmStatic
    external fun nativeUserDictSetPos(
        handle: Long,
        reading: String,
        surface: String,
        posId: String,
    ): Boolean

    @JvmStatic
    external fun nativeUserDictRemove(handle: Long, reading: String, surface: String): Boolean

    @JvmStatic
    external fun nativeUserDictClear(handle: Long): Boolean

    @JvmStatic
    external fun nativeUserDictExportTsv(handle: Long): String

    @JvmStatic
    external fun nativeUserDictImportTsv(handle: Long, tsv: String): Int

    @JvmStatic
    external fun nativeResetLearning(handle: Long): Boolean

    @JvmStatic
    external fun nativeExportLearningJson(handle: Long): String

    @JvmStatic
    external fun nativeImportLearningJson(handle: Long, json: String): Long

    @JvmStatic
    external fun nativeGetEnglishWords(handle: Long): String

    @JvmStatic
    external fun nativeSetEnglishWords(handle: Long, content: String): Boolean

    @JvmStatic
    external fun nativeEvaluateReleaseUpdateJson(
        releasesJson: String,
        currentVersion: String,
        currentApkSha256: String?,
        includePrereleases: Boolean,
    ): String

    @JvmStatic
    external fun nativeShouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean

    @JvmStatic
    external fun nativeIsAllowedReleaseUrl(url: String): Boolean

    // ==================================================================
    // バックエンドの選択
    // ==================================================================

    @Volatile
    private var testBackend: RustBridgeBackend? = null

    @Volatile
    private var resolvedBackend: RustBridgeBackend? = null

    @Volatile
    private var runtimeHandle: Long = INVALID_HANDLE

    /** 無効なハンドル（Rust 側の `INVALID_HANDLE` と同じ `0`）。 */
    const val INVALID_HANDLE: Long = 0L

    /** 使う実装。テスト差し替え > ネイティブ > メモリ内、の順。 */
    fun backend(): RustBridgeBackend {
        testBackend?.let { return it }
        resolvedBackend?.let { return it }
        return synchronized(this) {
            testBackend
                ?: resolvedBackend
                ?: (if (nativeLoaded) NativeBackend else inMemory()).also { resolvedBackend = it }
        }
    }

    @Volatile
    private var fallbackBackend: InMemoryBackend? = null

    private fun inMemory(): InMemoryBackend = synchronized(this) {
        fallbackBackend ?: InMemoryBackend().also { fallbackBackend = it }
    }

    /**
     * テスト用に実装を差し替える（`null` で既定へ戻す）。
     *
     * 差し替えるとランタイムは作り直しになるので、呼び出し側は改めて
     * [initialize] を呼ぶこと。
     */
    fun setBackendForTest(backend: RustBridgeBackend?) {
        synchronized(this) {
            testBackend = backend
            runtimeHandle = INVALID_HANDLE
        }
    }

    /** ネイティブライブラリを読み込めたか（診断・テスト用）。 */
    fun isNativeAvailable(): Boolean = nativeLoaded

    // ==================================================================
    // ランタイムのライフサイクル
    // ==================================================================

    /** 確保済みのハンドル（未初期化なら [INVALID_HANDLE]）。 */
    fun handle(): Long = runtimeHandle

    /**
     * ランタイムを 1 回だけ作る。APK 内アセットは fd で、語彙と英語辞書は
     * バイト列で渡し、旧 `SharedPreferences` があれば初回だけ移行する。
     *
     * 2 回目以降は同じハンドルを返す（作り直さない）。
     */
    fun initialize(context: Context): Long {
        runtimeHandle.takeIf { it != INVALID_HANDLE }?.let { return it }
        synchronized(this) {
            runtimeHandle.takeIf { it != INVALID_HANDLE }?.let { return it }
            val app = context.applicationContext
            val handle = createRuntime(app)
            runtimeHandle = handle
            LegacySettingsMigration.migrateOnce(app, handle)
            return handle
        }
    }

    /** ハンドルを破棄する（主にテスト）。 */
    fun shutdown() {
        synchronized(this) {
            val handle = runtimeHandle
            runtimeHandle = INVALID_HANDLE
            if (handle != INVALID_HANDLE) backend().destroyRuntime(handle)
        }
    }

    /** エンジンの読み込み完了を待つ。 */
    fun awaitEngineReady(handle: Long = runtimeHandle, timeoutMs: Long = 10_000L): Boolean =
        backend().awaitEngineReady(handle, timeoutMs)

    /** エンジンの状態。`online_updates` は設定画面の学習回数表示に使う。 */
    data class RustStatus(
        val engineStatus: String = "unavailable",
        val hasScorer: Boolean = false,
        val hasRefiner: Boolean = false,
        val onlineUpdates: Long = 0L,
        val userDictEntries: Int = 0,
        val engineLoaded: Boolean = false,
        val sessions: Int = 0,
    )

    /** エンジンの状態を読む（読めなければ既定値）。 */
    fun status(handle: Long = runtimeHandle): RustStatus {
        val json = MiniJson.parseObject(backend().statusJson(handle))
        return RustStatus(
            engineStatus = MiniJson.string(json["engine_status"]) ?: "unavailable",
            hasScorer = MiniJson.bool(json["has_scorer"]) ?: false,
            hasRefiner = MiniJson.bool(json["has_refiner"]) ?: false,
            onlineUpdates = MiniJson.long(json["online_updates"]) ?: 0L,
            userDictEntries = MiniJson.int(json["user_dict_entries"]) ?: 0,
            engineLoaded = MiniJson.bool(json["engine_loaded"]) ?: false,
            sessions = MiniJson.int(json["sessions"]) ?: 0,
        )
    }

    // ==================================================================
    // 設定カタログ（`nayuta-proto` の `SettingsCatalog`）
    // ==================================================================

    /** 択一項目の 1 選択肢（Rust の `SettingChoice`）。 */
    data class CatalogChoice(
        /** 保存値（`config.toml` の正規文字列）。 */
        val value: String,
        /** 画面に出す日本語ラベル。 */
        val label: String,
    )

    /** 項目の入力 UI 種別（Rust の `SettingControl`）。 */
    sealed class CatalogControl {
        /** ON / OFF スイッチ。 */
        object Toggle : CatalogControl()

        /** 択一（プルダウン / チップ）。 */
        data class Choice(val options: List<CatalogChoice>) : CatalogControl()

        /** 段階スライダー。 */
        data class Slider(val min: Int, val max: Int, val step: Int) : CatalogControl()

        /** 単一行テキスト。 */
        object Text : CatalogControl()

        /** 複数行テキスト（`en_words.txt` の編集など）。 */
        object MultilineText : CatalogControl()

        /** ボタン（「今すぐ確認」など）。 */
        object Action : CatalogControl()

        /** 表示のみ（バージョン・辞書語数など）。 */
        object Info : CatalogControl()

        /** 未知の種別（Rust 側に増えたとき）。表示のみとして扱う。 */
        object Unknown : CatalogControl()
    }

    /** 1 項目のメタデータ（Rust の `SettingDescriptor`）。 */
    data class CatalogItem(
        /** 項目 ID（画面をまたいで一意）。 */
        val id: String,
        /** 日本語タイトル。 */
        val title: String,
        /** 説明文。 */
        val description: String,
        /** 入力 UI 種別と値域。 */
        val control: CatalogControl,
        /** 対象プラットフォーム（`common` / `android` / `desktop`）。 */
        val scope: String,
        /** 対応する `config.toml` のキー（表示専用の項目は null）。 */
        val configKey: String?,
    )

    /** 1 カテゴリ（Rust の `SettingsCategory`）。 */
    data class CatalogCategory(
        /** カテゴリ ID（`conversion` など）。 */
        val id: String,
        /** 日本語タイトル。 */
        val title: String,
        /** 説明文。 */
        val description: String,
        /** このカテゴリの項目（プラットフォームで絞り込み済み）。 */
        val items: List<CatalogItem>,
    )

    /** Android 設定画面のプラットフォーム名。 */
    const val PLATFORM_ANDROID = "android"

    /** Desktop 設定 GUI のプラットフォーム名。 */
    const val PLATFORM_DESKTOP = "desktop"

    /**
     * 設定画面のカタログ（6 カテゴリ）を読む。
     *
     * 戻り値が空になることはない。ネイティブが無い環境（ホスト JVM / Robolectric）や
     * JSON が壊れている場合は、`crates/nayuta-proto/src/catalog.rs` と同じ
     * 6 カテゴリを返す同梱フォールバック（[SettingsCatalogFallback]）を使う。
     */
    fun settingsCatalog(platform: String = PLATFORM_ANDROID): List<CatalogCategory> {
        val parsed = parseCatalog(backend().settingsCatalogJson(platform))
        return parsed.ifEmpty { parseCatalog(SettingsCatalogFallback.json(platform)) }
    }

    /** カタログ JSON（`[{id, title, description, items}]`）を読む。 */
    fun parseCatalog(json: String): List<CatalogCategory> =
        MiniJson.parseArray(json).mapNotNull { raw ->
            val category = MiniJson.asObject(raw)
            val id = MiniJson.string(category["id"]) ?: return@mapNotNull null
            CatalogCategory(
                id = id,
                title = MiniJson.string(category["title"]).orEmpty(),
                description = MiniJson.string(category["description"]).orEmpty(),
                items = MiniJson.asArray(category["items"]).mapNotNull { item -> parseCatalogItem(item) },
            )
        }

    private fun parseCatalogItem(value: Any?): CatalogItem? {
        val item = MiniJson.asObject(value)
        val id = MiniJson.string(item["id"]) ?: return null
        return CatalogItem(
            id = id,
            title = MiniJson.string(item["title"]).orEmpty(),
            description = MiniJson.string(item["description"]).orEmpty(),
            control = parseCatalogControl(item["control"]),
            scope = MiniJson.string(item["scope"]) ?: "common",
            configKey = MiniJson.string(item["config_key"]),
        )
    }

    /**
     * `control` を読む。
     *
     * データ無しの種別は文字列（`"Toggle"`）、データ付きは
     * `{"Choice":{"options":[...]}}` / `{"Slider":{"min":0,...}}` の形になる
     * （`nayuta-proto` の serde 既定表現）。
     */
    private fun parseCatalogControl(value: Any?): CatalogControl {
        when (MiniJson.string(value)) {
            "Toggle" -> return CatalogControl.Toggle
            "Text" -> return CatalogControl.Text
            "MultilineText" -> return CatalogControl.MultilineText
            "Action" -> return CatalogControl.Action
            "Info" -> return CatalogControl.Info
            // データ付き（あるいは未知）は下で中身を見る。
            "Choice", "Slider", null -> Unit
            else -> return CatalogControl.Unknown
        }
        val wrapper = MiniJson.asObject(value)
        val choice = MiniJson.asObject(wrapper["Choice"])
        if (choice.isNotEmpty()) {
            val options = MiniJson.asArray(choice["options"]).mapNotNull { raw ->
                val option = MiniJson.asObject(raw)
                val optionValue = MiniJson.string(option["value"]) ?: return@mapNotNull null
                CatalogChoice(optionValue, MiniJson.string(option["label"]).orEmpty())
            }
            return CatalogControl.Choice(options)
        }
        val slider = MiniJson.asObject(wrapper["Slider"])
        if (slider.isNotEmpty()) {
            return CatalogControl.Slider(
                min = MiniJson.int(slider["min"]) ?: 0,
                max = MiniJson.int(slider["max"]) ?: 100,
                step = MiniJson.int(slider["step"]) ?: 1,
            )
        }
        return CatalogControl.Unknown
    }

    /** カスタム英単語リスト（`en_words.txt` 相当）。読めなければ空。 */
    fun englishWords(handle: Long = runtimeHandle): String = backend().getEnglishWords(handle)

    /** カスタム英単語リストを保存する（1 行 1 語）。 */
    fun setEnglishWords(content: String, handle: Long = runtimeHandle): Boolean =
        backend().setEnglishWords(handle, content)

    // ==================================================================
    // セッション（Phase 4: 状態機械は Rust の `nayuta-session` が唯一の実装）
    // ==================================================================

    /** 未確定テキスト 1 区間の見た目（Rust の `PreeditStyle`）。 */
    enum class PreeditStyle {
        /** 装飾なし。 */
        PLAIN,

        /** 通常の下線。 */
        UNDERLINE,

        /** 注目文節（ハイライト + 下線）。 */
        SELECTED,

        /** 誤変換の可能性がある文節（薄いハイライト）。 */
        AMBIGUOUS,
    }

    /** 未確定テキストの 1 区間。 */
    data class PreeditSpan(val text: String, val style: PreeditStyle = PreeditStyle.UNDERLINE)

    /** 候補 1 件。 */
    data class CandidateItem(val surface: String, val annotation: String? = null)

    /** 候補ウィンドウの中身（`CandidateList`）。 */
    data class CandidateList(
        val items: List<CandidateItem> = emptyList(),
        val cursor: Int = 0,
        val pageSize: Int = 9,
    ) {
        /** 表記だけの並び。 */
        val surfaces: List<String> get() = items.map { it.surface }
    }

    /** セッションがキーを日本語入力として扱うか（Rust の `InputMode`）。 */
    enum class InputMode {
        /** かな入力（キーを未確定読みにする）。 */
        HIRAGANA,

        /** 英数入力（キーをすべてアプリへ素通しする）。 */
        ALPHANUMERIC,
        ;

        /** 日本語入力中か。 */
        val isComposing: Boolean get() = this == HIRAGANA

        /** 切り替え先。 */
        fun toggled(): InputMode = if (this == HIRAGANA) ALPHANUMERIC else HIRAGANA

        /** JSON に書く値（`nayuta-proto` の `snake_case` 表現）。 */
        val json: String get() = if (this == HIRAGANA) "hiragana" else "alphanumeric"
    }

    /** セッションの状態（Rust の `SessionState`）。 */
    enum class SessionState {
        /** 何も入力していない。 */
        IDLE,

        /** 読み（かな）を入力中。 */
        COMPOSING,

        /** Shift + 英字による一時的な英字入力中。 */
        LATIN_COMPOSING,

        /** ライブ変換の結果を表示中（候補ウィンドウなし）。 */
        LIVE_CONVERTED,

        /** 文節ごとの変換中（候補ウィンドウあり）。 */
        SEGMENT_CONVERTING,
    }

    /** 確定済み 1 文字の変換種別（`nativeTransformKanaChar` の `kind`）。 */
    enum class KanaTransform(val kind: String) {
        /** 小文字 → 濁点 → 半濁点 → 元 と巡回する。 */
        CYCLE("cycle"),

        /** 小書きにする。 */
        SMALL("small"),

        /** 濁点を付ける。 */
        DAKUTEN("dakuten"),

        /** 半濁点を付ける。 */
        HANDAKUTEN("handakuten"),
    }

    /**
     * 1 アクション分の描画指示（Rust の `UiUpdate`）。
     *
     * フロントはこれだけを見て `InputConnection` / 候補バー / タイマーを更新する。
     */
    data class UiUpdate(
        val handled: Boolean = false,
        val commitText: String? = null,
        val preedit: List<PreeditSpan> = emptyList(),
        val preeditCursor: Int? = null,
        val auxText: String? = null,
        val candidates: CandidateList? = null,
        val liveConvertAfterMs: Int? = null,
        val mode: InputMode? = null,
    ) {
        /** 未確定テキストを連結したもの。 */
        val preeditText: String get() = preedit.joinToString("") { it.text }
    }

    /**
     * セッション内部状態のデバッグスナップショット（`nativeSessionSnapshotJson`）。
     *
     * デバッグブリッジ（`docs/debug-bridge.md`）とテストが参照する。
     */
    data class SessionSnapshot(
        val state: SessionState = SessionState.IDLE,
        val reading: String = "",
        val cursor: Int = 0,
        val mode: InputMode = InputMode.HIRAGANA,
        val livePreview: String? = null,
        val segmentBounds: List<Pair<Int, Int>> = emptyList(),
        val segmentSurfaces: List<String> = emptyList(),
        val segmentCandidates: List<List<String>> = emptyList(),
        val segmentSelected: List<Int> = emptyList(),
        val segmentTouched: List<Boolean> = emptyList(),
        val segmentAmbiguous: List<Boolean> = emptyList(),
        val segmentAmbiguityScores: List<Float> = emptyList(),
        val focusedSegment: Int = 0,
        val ambiguousFocus: Boolean = true,
    ) {
        /** 未確定入力を持っているか（`Idle` 以外）。 */
        val isComposing: Boolean get() = state != SessionState.IDLE

        /** 文節ごとの変換中か。 */
        val isSegmentConverting: Boolean get() = state == SessionState.SEGMENT_CONVERTING

        /** ライブ変換のプレビュー中か。 */
        val isLiveConverted: Boolean get() = state == SessionState.LIVE_CONVERTED

        /** 注目文節の候補（無ければ空）。 */
        val focusedCandidates: List<String>
            get() = segmentCandidates.getOrNull(focusedSegment).orEmpty()

        /** 注目文節の選択中候補インデックス。 */
        val focusedSelected: Int get() = segmentSelected.getOrNull(focusedSegment) ?: 0
    }

    // ---- セッションのライフサイクル（すべてワーカースレッドから呼ぶ） ----

    /** セッションを 1 本作る（失敗は [INVALID_HANDLE]）。 */
    fun createSession(handle: Long = runtimeHandle): Long = backend().createSession(handle)

    /** セッションを破棄する。 */
    fun destroySession(sessionId: Long, handle: Long = runtimeHandle) {
        if (sessionId == INVALID_HANDLE) return
        backend().destroySession(handle, sessionId)
    }

    /** 論理アクションを 1 つ流し、描画指示を受け取る。 */
    fun processAction(
        sessionId: Long,
        actionJson: String,
        leftContext: String? = null,
        rightContext: String? = null,
        handle: Long = runtimeHandle,
        inhibitLearning: Boolean = false,
    ): UiUpdate = parseUiUpdate(
        backend().processActionJson(
            handle,
            sessionId,
            actionJson,
            leftContext,
            rightContext,
            inhibitLearning,
        ),
    )

    /** ライブ変換タイマー発火時の更新。 */
    fun triggerLiveConvert(
        sessionId: Long,
        leftContext: String? = null,
        rightContext: String? = null,
        handle: Long = runtimeHandle,
    ): UiUpdate = parseUiUpdate(
        backend().triggerLiveConvertJson(handle, sessionId, leftContext, rightContext),
    )

    /** フォーカスを外したときの更新（未確定を確定する）。 */
    fun focusOut(sessionId: Long, handle: Long = runtimeHandle): UiUpdate =
        parseUiUpdate(backend().focusOutJson(handle, sessionId))

    /** セッションを初期状態へ戻す。 */
    fun resetSession(sessionId: Long, handle: Long = runtimeHandle): UiUpdate =
        parseUiUpdate(backend().resetSessionJson(handle, sessionId))

    /** 入力モードを切り替える（未確定は確定される）。 */
    fun setInputMode(
        sessionId: Long,
        mode: InputMode,
        handle: Long = runtimeHandle,
    ): UiUpdate = parseUiUpdate(backend().setInputModeJson(handle, sessionId, mode.json))

    /** セッション内部状態を読む（デバッグ・テスト用）。 */
    fun sessionSnapshot(sessionId: Long, handle: Long = runtimeHandle): SessionSnapshot =
        parseSessionSnapshot(backend().sessionSnapshotJson(handle, sessionId))

    /** 確定済み 1 文字を [kind] で変換する（変化しなければ空文字列）。 */
    fun transformKanaChar(ch: String, kind: KanaTransform): String =
        backend().transformKanaChar(ch, kind.kind)

    // ---- JSON のパース ----

    /** `UiUpdate` の JSON を読む（壊れていても安全側の既定値になる）。 */
    fun parseUiUpdate(json: String): UiUpdate {
        val obj = MiniJson.parseObject(json)
        return UiUpdate(
            handled = MiniJson.bool(obj["handled"]) ?: false,
            commitText = MiniJson.string(obj["commit_text"]),
            preedit = parsePreedit(obj["preedit"]),
            preeditCursor = MiniJson.int(obj["preedit_cursor"]),
            auxText = MiniJson.string(obj["aux_text"]),
            candidates = parseCandidateList(obj["candidates"]),
            liveConvertAfterMs = MiniJson.int(obj["live_convert_after_ms"]),
            mode = when (MiniJson.string(obj["mode"])) {
                "hiragana" -> InputMode.HIRAGANA
                "alphanumeric" -> InputMode.ALPHANUMERIC
                else -> null
            },
        )
    }

    /** `SessionDebugSnapshot` の JSON を読む。 */
    fun parseSessionSnapshot(json: String): SessionSnapshot {
        val obj = MiniJson.parseObject(json)
        return SessionSnapshot(
            state = when (MiniJson.string(obj["state"])) {
                "Composing" -> SessionState.COMPOSING
                "LatinComposing" -> SessionState.LATIN_COMPOSING
                "LiveConverted" -> SessionState.LIVE_CONVERTED
                "SegmentConverting" -> SessionState.SEGMENT_CONVERTING
                else -> SessionState.IDLE
            },
            reading = MiniJson.string(obj["reading"]).orEmpty(),
            cursor = MiniJson.int(obj["cursor"]) ?: 0,
            mode = when (MiniJson.string(obj["mode"])) {
                "alphanumeric" -> InputMode.ALPHANUMERIC
                else -> InputMode.HIRAGANA
            },
            livePreview = MiniJson.string(obj["live_preview"]),
            segmentBounds = MiniJson.asArray(obj["segment_bounds"]).mapNotNull { raw ->
                val pair = MiniJson.asArray(raw)
                val start = MiniJson.int(pair.getOrNull(0)) ?: return@mapNotNull null
                val end = MiniJson.int(pair.getOrNull(1)) ?: return@mapNotNull null
                start to end
            },
            segmentSurfaces = strings(obj["segment_surfaces"]),
            segmentCandidates = MiniJson.asArray(obj["segment_candidates"]).map { strings(it) },
            segmentSelected = MiniJson.asArray(obj["segment_selected"]).map {
                MiniJson.int(it) ?: 0
            },
            segmentTouched = MiniJson.asArray(obj["segment_touched"]).map {
                MiniJson.bool(it) ?: false
            },
            segmentAmbiguous = MiniJson.asArray(obj["segment_ambiguous"]).map {
                MiniJson.bool(it) ?: false
            },
            // f32 の `-Infinity` は serde_json が `null` にするので既定値へ落とす
            segmentAmbiguityScores = MiniJson.asArray(obj["segment_ambiguity_scores"]).map {
                MiniJson.double(it)?.toFloat() ?: Float.NEGATIVE_INFINITY
            },
            focusedSegment = MiniJson.int(obj["focused_segment"]) ?: 0,
            ambiguousFocus = MiniJson.bool(obj["ambiguous_focus"]) ?: true,
        )
    }

    private fun parsePreedit(value: Any?): List<PreeditSpan> =
        MiniJson.asArray(value).mapNotNull { raw ->
            val span = MiniJson.asObject(raw)
            val text = MiniJson.string(span["text"]) ?: return@mapNotNull null
            PreeditSpan(
                text = text,
                style = when (MiniJson.string(span["style"])) {
                    "Plain" -> PreeditStyle.PLAIN
                    "Selected" -> PreeditStyle.SELECTED
                    "Ambiguous" -> PreeditStyle.AMBIGUOUS
                    else -> PreeditStyle.UNDERLINE
                },
            )
        }

    private fun parseCandidateList(value: Any?): CandidateList? {
        if (value !is Map<*, *>) return null
        val obj = MiniJson.asObject(value)
        val items = MiniJson.asArray(obj["items"]).mapNotNull { raw ->
            val item = MiniJson.asObject(raw)
            val surface = MiniJson.string(item["surface"]) ?: return@mapNotNull null
            CandidateItem(surface, MiniJson.string(item["annotation"]))
        }
        return CandidateList(
            items = items,
            cursor = MiniJson.int(obj["cursor"]) ?: 0,
            pageSize = MiniJson.int(obj["page_size"]) ?: 9,
        )
    }

    private fun strings(value: Any?): List<String> =
        MiniJson.asArray(value).mapNotNull { MiniJson.string(it) }

    /**
     * `InputAction` の JSON 生成。
     *
     * `nayuta-proto` の serde 既定表現（外部タグ）に合わせる。データ無しの
     * バリアントは文字列（`"Commit"`）、データ付きは
     * `{"InsertKana":"か"}` / `{"SelectCandidate":0}` の形になる。
     */
    object InputActions {

        private fun unit(name: String): String = MiniJson.write(name)

        private fun variant(name: String, value: Any?): String =
            MiniJson.write(mapOf(name to value))

        private fun modifiers(
            shift: Boolean,
            ctrl: Boolean,
            alt: Boolean,
            superKey: Boolean,
        ): Map<String, Any?> = mapOf(
            "shift" to shift,
            "ctrl" to ctrl,
            "alt" to alt,
            "super_key" to superKey,
        )

        /** 物理キー（修飾なし）。 */
        fun key(
            code: String,
            shift: Boolean = false,
            ctrl: Boolean = false,
            alt: Boolean = false,
            superKey: Boolean = false,
        ): String = variant(
            "Key",
            mapOf(
                "code" to code,
                "modifiers" to modifiers(shift, ctrl, alt, superKey),
            ),
        )

        /** 文字キー（`KeyCode::Char`）。 */
        fun keyChar(
            ch: Char,
            shift: Boolean = false,
            ctrl: Boolean = false,
            alt: Boolean = false,
            superKey: Boolean = false,
        ): String = variant(
            "Key",
            mapOf(
                "code" to mapOf("Char" to ch.toString()),
                "modifiers" to modifiers(shift, ctrl, alt, superKey),
            ),
        )

        /** かな直接挿入。 */
        fun insertKana(text: String): String = variant("InsertKana", text)

        /** 代替候補の並びを JSON の配列へ写す（`[{"text":"け","penalty":900}]`）。 */
        private fun altsJson(alts: List<SoftKeyAlt>): List<Map<String, Any?>> =
            alts.map { mapOf("text" to it.text, "penalty" to it.penalty) }

        /**
         * かな直接挿入（タッチ境界・フリック閾値際の代替候補付き）。
         *
         * `alts` が空のときは既存の [insertKana] と同じ JSON へフォールバックする。
         */
        fun insertKanaAmbiguous(primary: String, alts: List<SoftKeyAlt>): String {
            if (alts.isEmpty()) return insertKana(primary)
            return variant(
                "InsertKanaAmbiguous",
                mapOf(
                    "primary" to primary,
                    "alts" to altsJson(alts),
                ),
            )
        }

        /**
         * 文字キー（タッチ境界際の代替候補付き）。
         *
         * `alts` が空のときは既存の [keyChar] と同じ JSON へフォールバックする。
         */
        fun keyCharAmbiguous(
            ch: Char,
            alts: List<SoftKeyAlt>,
            shift: Boolean = false,
            ctrl: Boolean = false,
            alt: Boolean = false,
            superKey: Boolean = false,
        ): String {
            if (alts.isEmpty()) return keyChar(ch, shift, ctrl, alt, superKey)
            return variant(
                "KeyAmbiguous",
                mapOf(
                    "key" to mapOf(
                        "code" to mapOf("Char" to ch.toString()),
                        "modifiers" to modifiers(shift, ctrl, alt, superKey),
                    ),
                    "alts" to altsJson(alts),
                ),
            )
        }

        /** 「゛゜小」の巡回変換。 */
        val cycleKanaMark: String get() = unit("CycleKanaMark")

        /** カーソル直前 1 文字の強制小書き。 */
        val applySmall: String get() = unit("ApplySmall")

        /** 読みの中のカーソル移動（文字単位）。 */
        fun moveComposingCursor(delta: Int): String = variant("MoveComposingCursor", delta)

        /** 未確定テキストのタップ位置から文節を選ぶ。 */
        fun selectSegmentAtSurfaceOffset(
            offset: Int,
            includeTrailingEnd: Boolean = true,
        ): String = variant(
            "SelectSegmentAtSurfaceOffset",
            mapOf(
                "offset" to offset,
                "include_trailing_end" to includeTrailingEnd,
            ),
        )

        /** 文節変換中に 1 つ前の候補へ戻る（「変換」キーの上フリック）。 */
        val previousCandidate: String get() = unit("PreviousCandidate")

        /** 変換開始 / 次候補。 */
        val convert: String get() = unit("Convert")

        /** 注目文節の区切り伸縮。 */
        fun resizeSegment(delta: Int): String = variant("ResizeSegment", delta)

        /** 注目文節の移動。 */
        fun focusSegment(delta: Int): String = variant("FocusSegment", delta)

        /** 候補インデックス指定の選択。 */
        fun selectCandidate(index: Int): String = variant("SelectCandidate", index)

        /** 注目文節の候補だけを差し替える（全文確定せず文節編集に留める）。 */
        fun replaceSegmentCandidate(index: Int): String = variant("ReplaceSegmentCandidate", index)

        /** 未確定の確定。 */
        val commit: String get() = unit("Commit")

        /** 1 文字削除。 */
        val backspace: String get() = unit("Backspace")

        /** 英単語予測クエリ。 */
        fun suggestEnglish(prefix: String, limit: Int = 5): String =
            variant("SuggestEnglish", mapOf("prefix" to prefix, "limit" to limit))

        /** 英単語予測候補の採用記録。 */
        fun recordAcceptedEnglish(word: String): String = variant("RecordAcceptedEnglish", word)
    }

    // ==================================================================
    // APK 内アセット
    // ==================================================================

    /** Stage 1 のバンドル（v2 が無い端末では v1 名で探す）。 */
    private val BUNDLE_ASSETS = listOf("dict/nayuta_v2_p6.nv2b", "dict/nayuta.nv2b")
    private const val BOUNDARY_ASSET = "model/boundary_katakana.onnx"
    private const val REFINER_ASSET = "model/surface_refiner.onnx"
    private const val UNIGRAM_ASSET = "model/unigram_vocab.tsv"
    private const val ENGLISH_ASSET = "dict/english.tsv"

    /** ランタイムを作る。アセットは開けなければ「無い」として `fd = -1` を渡す。 */
    private fun createRuntime(context: Context): Long {
        val currentBackend = backend()
        val filesDir = context.filesDir
        val dataDir = filesDir.absolutePath
        val configPath = File(filesDir, CONFIG_FILE_NAME).absolutePath
        val assetsDir = File(filesDir, "assets").absolutePath
        // JVM / Robolectric など非ネイティブバックエンドは fd やバイト列を読まないため、
        // 巨大アセットの openFd によるヒープ圧迫を避ける。
        if (currentBackend !== NativeBackend) {
            return currentBackend.createRuntime(
                dataDir = dataDir,
                configPath = configPath,
                assetsDir = assetsDir,
                ortLibPath = null,
                bundleFd = -1,
                bundleOffset = 0L,
                bundleLength = 0L,
                boundaryFd = -1,
                boundaryOffset = 0L,
                boundaryLength = 0L,
                refinerFd = -1,
                refinerOffset = 0L,
                refinerLength = 0L,
                unigramBytes = null,
                englishBytes = null,
            )
        }

        val assets = context.assets
        val bundle = BUNDLE_ASSETS.firstNotNullOfOrNull { openFdOrNull(assets, it) }
        val unigram = readAssetBytes(assets, UNIGRAM_ASSET)
        val english = readAssetBytes(assets, ENGLISH_ASSET)
        val ortLib = File(context.applicationInfo.nativeLibraryDir, "libonnxruntime.so")
            .takeIf { it.isFile }
            ?.absolutePath
        Log.i(TAG, "createRuntime ortLib=$ortLib bundle=${bundle != null}")

        return useFd(bundle) { b ->
            useFd(openFdOrNull(assets, BOUNDARY_ASSET)) { boundary ->
                useFd(openFdOrNull(assets, REFINER_ASSET)) { refiner ->
                    currentBackend.createRuntime(
                        dataDir = dataDir,
                        configPath = configPath,
                        assetsDir = assetsDir,
                        ortLibPath = ortLib,
                        bundleFd = b.fdOrUnused,
                        bundleOffset = b.offsetOrZero,
                        bundleLength = b.lengthOrZero,
                        boundaryFd = boundary.fdOrUnused,
                        boundaryOffset = boundary.offsetOrZero,
                        boundaryLength = boundary.lengthOrZero,
                        refinerFd = refiner.fdOrUnused,
                        refinerOffset = refiner.offsetOrZero,
                        refinerLength = refiner.lengthOrZero,
                        unigramBytes = unigram,
                        englishBytes = english,
                    )
                }
            }
        }
    }

    /** `config.toml`（`filesDir` 直下）。 */
    const val CONFIG_FILE_NAME = "config.toml"

    /** `user_dict.tsv`（`filesDir` 直下）。 */
    const val USER_DICT_FILE_NAME = "user_dict.tsv"

    /**
     * `AssetFileDescriptor` を `use { }` で閉じる。
     *
     * 開けなかったアセットは `null` のままブロックへ渡し、呼び出し側が `fd = -1` を
     * 渡せるようにする。Rust 側は復帰前に fd を `dup` しているので、ここを抜けて
     * 閉じても読み込みは続く。
     */
    private inline fun <T> useFd(afd: AssetFileDescriptor?, block: (AssetFileDescriptor?) -> T): T =
        if (afd == null) block(null) else afd.use { block(it) }

    /** 開けなかったアセットは `-1`（Rust 側の「未使用」）。 */
    private val AssetFileDescriptor?.fdOrUnused: Int
        get() = this?.parcelFileDescriptor?.fd ?: -1

    private val AssetFileDescriptor?.offsetOrZero: Long
        get() = this?.startOffset ?: 0L

    private val AssetFileDescriptor?.lengthOrZero: Long
        get() = this?.length ?: 0L

    /** 非圧縮で入っているアセットを開く（無い・圧縮されている場合は `null`）。 */
    private fun openFdOrNull(assets: AssetManager, name: String): AssetFileDescriptor? = try {
        assets.openFd(name)
    } catch (e: Exception) {
        Log.i(TAG, "アセット $name を openFd できないためファイル読み込みへ任せます: ${e.message}")
        null
    }

    /** 小さめのアセットをバイト列で読む（無ければ `null`）。 */
    private fun readAssetBytes(assets: AssetManager, name: String): ByteArray? = try {
        assets.open(name).use { it.readBytes() }.takeIf { it.isNotEmpty() }
    } catch (e: Exception) {
        Log.i(TAG, "アセット $name を読めません: ${e.message}")
        null
    }

    // ==================================================================
    // 実装
    // ==================================================================

    /** JNI をそのまま呼ぶ実装。 */
    private object NativeBackend : RustBridgeBackend {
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
        ): Long = nativeCreateRuntime(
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

        override fun destroyRuntime(handle: Long) = nativeDestroyRuntime(handle)

        override fun awaitEngineReady(handle: Long, timeoutMs: Long): Boolean =
            nativeAwaitEngineReady(handle, timeoutMs)

        override fun statusJson(handle: Long): String = nativeStatusJson(handle)

        override fun createSession(handle: Long): Long = nativeCreateSession(handle)

        override fun destroySession(handle: Long, sessionId: Long) =
            nativeDestroySession(handle, sessionId)

        override fun processActionJson(
            handle: Long,
            sessionId: Long,
            actionJson: String,
            leftContext: String?,
            rightContext: String?,
            inhibitLearning: Boolean,
        ): String = nativeProcessActionJson(
            handle,
            sessionId,
            actionJson,
            leftContext,
            rightContext,
            inhibitLearning,
        )

        override fun triggerLiveConvertJson(
            handle: Long,
            sessionId: Long,
            leftContext: String?,
            rightContext: String?,
        ): String = nativeTriggerLiveConvertJson(handle, sessionId, leftContext, rightContext)

        override fun focusOutJson(handle: Long, sessionId: Long): String =
            nativeFocusOutJson(handle, sessionId)

        override fun resetSessionJson(handle: Long, sessionId: Long): String =
            nativeResetSessionJson(handle, sessionId)

        override fun setInputModeJson(handle: Long, sessionId: Long, modeJson: String): String =
            nativeSetInputModeJson(handle, sessionId, modeJson)

        override fun sessionSnapshotJson(handle: Long, sessionId: Long): String =
            nativeSessionSnapshotJson(handle, sessionId)

        override fun transformKanaChar(ch: String, kind: String): String =
            nativeTransformKanaChar(ch, kind)

        override fun convertJson(
            handle: Long,
            reading: String,
            leftContext: String,
            rightContext: String,
        ): String = nativeConvertJson(handle, reading, leftContext, rightContext)

        override fun segmentsJson(
            handle: Long,
            reading: String,
            leftContext: String,
            rightContext: String,
        ): String = nativeSegmentsJson(handle, reading, leftContext, rightContext)

        override fun candidatesForJson(handle: Long, reading: String): String =
            nativeCandidatesForJson(handle, reading)

        override fun shouldAutoLearnUserWord(handle: Long, reading: String, surface: String): Boolean =
            nativeShouldAutoLearnUserWord(handle, reading, surface)

        override fun learn(
            handle: Long,
            context: String,
            reading: String,
            candidatesJson: String,
            chosen: Int,
        ) = nativeLearn(handle, context, reading, candidatesJson, chosen)

        override fun suggestEnglishJson(handle: Long, prefix: String, limit: Int): String =
            nativeSuggestEnglishJson(handle, prefix, limit)

        override fun recordAcceptedEnglish(handle: Long, word: String) =
            nativeRecordAcceptedEnglish(handle, word)

        override fun getConfigJson(handle: Long): String = nativeGetConfigJson(handle)

        override fun setConfigJson(handle: Long, configJson: String): String =
            nativeSetConfigJson(handle, configJson)

        override fun settingsCatalogJson(platform: String): String =
            nativeSettingsCatalogJson(platform)

        override fun userDictListJson(handle: Long): String = nativeUserDictListJson(handle)

        override fun userDictAdd(
            handle: Long,
            reading: String,
            surface: String,
            posId: String,
        ): Boolean = nativeUserDictAdd(handle, reading, surface, posId)

        override fun userDictSetPos(
            handle: Long,
            reading: String,
            surface: String,
            posId: String,
        ): Boolean = nativeUserDictSetPos(handle, reading, surface, posId)

        override fun userDictRemove(handle: Long, reading: String, surface: String): Boolean =
            nativeUserDictRemove(handle, reading, surface)

        override fun userDictClear(handle: Long): Boolean = nativeUserDictClear(handle)

        override fun userDictExportTsv(handle: Long): String = nativeUserDictExportTsv(handle)

        override fun userDictImportTsv(handle: Long, tsv: String): Int =
            nativeUserDictImportTsv(handle, tsv)

        override fun resetLearning(handle: Long): Boolean = nativeResetLearning(handle)

        override fun exportLearningJson(handle: Long): String = nativeExportLearningJson(handle)

        override fun importLearningJson(handle: Long, json: String): Long =
            nativeImportLearningJson(handle, json)

        override fun getEnglishWords(handle: Long): String = nativeGetEnglishWords(handle)

        override fun setEnglishWords(handle: Long, content: String): Boolean =
            nativeSetEnglishWords(handle, content)

        override fun evaluateReleaseUpdateJson(
            releasesJson: String,
            currentVersion: String,
            currentApkSha256: String?,
            includePrereleases: Boolean,
        ): String = nativeEvaluateReleaseUpdateJson(
            releasesJson,
            currentVersion,
            currentApkSha256,
            includePrereleases,
        )

        override fun shouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean =
            nativeShouldCheckUpdates(lastCheckedMs, nowMs)

        override fun isAllowedReleaseUrl(url: String): Boolean = nativeIsAllowedReleaseUrl(url)
    }
}
