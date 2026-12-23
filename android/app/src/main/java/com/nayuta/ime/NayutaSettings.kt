package com.nayuta.ime

import android.content.Context
import android.content.SharedPreferences
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge
import java.util.concurrent.CopyOnWriteArrayList

/**
 * アプリの設定。
 *
 * 値の正（single source of truth）は Rust の `filesDir/config.toml` で、ここは
 * `NayutaRustBridge`（`getConfigJson` / `setConfigJson`）への薄いファサードでしかない
 * （`docs/rust-unification.md` §5.4）。読み書きのたびに JSON を往復させると
 * キー入力のたびに呼ばれる読み取りが重くなるため、内容はメモリにキャッシュし、
 * 書き込み時だけ Rust へ保存して返ってきた設定でキャッシュを置き換える。
 *
 * IME サービスと設定画面の両方から読むので、[init] を一度呼んでから使う。
 * 未初期化のときは既定値を返す（落ちない）。
 *
 * `KEY_*` は旧 `SharedPreferences` のキー名で、[register] の購読者へ「どの設定が
 * 変わったか」を伝える識別子として残している（`NayutaImeService` の再描画判定）。
 */
object NayutaSettings {

    // ---- キー ----
    const val KEY_LIVE_DELAY = "live_delay_ms"
    const val KEY_ENGLISH = "english_convert"
    const val KEY_SURFACE_RERANK = "surface_rerank"
    const val KEY_AMBIGUOUS_FOCUS_BETA = "ambiguous_focus_beta"
    const val KEY_LIVE_AMBIGUOUS_CANDIDATES = "live_ambiguous_candidates"
    const val KEY_INCLUDE_PRERELEASES = "include_prereleases"
    const val KEY_ONLINE_LEARNING = "online_learning"
    const val KEY_KEY_HEIGHT = "key_height"
    const val KEY_VIBRATE = "vibrate"
    const val KEY_THEME = "theme"
    const val KEY_FLICK_HINT = "flick_hint"
    const val KEY_FLICK_SENSITIVITY = "flick_sensitivity"
    const val KEY_NUMBER_ROW = "number_row"
    const val KEY_AUTO_UPDATE_CHECK = "auto_update_check"
    const val KEY_LAST_NOTIFIED_TAG = "last_notified_tag"
    const val KEY_LAST_UPDATE_CHECK_MS = "last_update_check_ms"
    const val KEY_ONBOARDING_COMPLETED = "onboarding_completed"

    // ---- ユーザー辞書 ----
    const val KEY_USER_DICT_AUTO_LEARN = "user_dict_auto_learn"
    const val KEY_USER_DICT_PREFER_TOP = "user_dict_prefer_top"

    // ---- 英字（アルファベット）入力 UX のキー ----
    const val KEY_AUTO_CAPITALIZE = "auto_capitalize"
    const val KEY_DOUBLE_SPACE_PERIOD = "double_space_period"
    const val KEY_SPACE_SWIPE_CURSOR = "space_swipe_cursor"
    const val KEY_DELETE_SWIPE_WORD = "delete_swipe_word"
    const val KEY_ENGLISH_PREDICTION = "english_prediction"
    const val KEY_ALPHABET_TOOLBAR = "alphabet_toolbar"
    const val KEY_AUTO_SWITCH_INPUT_TYPE = "auto_switch_input_type"
    const val KEY_ALPHABET_LAYOUT = "alphabet_layout"
    const val KEY_KANA_LAYOUT = "kana_layout"
    const val KEY_FLOATING_KANA_FLICK = "floating_kana_flick"

    // ---- 既定値 ----
    const val DEFAULT_LIVE_DELAY = 500
    const val DEFAULT_ENGLISH = true
    const val DEFAULT_SURFACE_RERANK = true
    const val DEFAULT_AMBIGUOUS_FOCUS_BETA = true
    const val DEFAULT_LIVE_AMBIGUOUS_CANDIDATES = false
    const val DEFAULT_INCLUDE_PRERELEASES = true
    const val DEFAULT_ONLINE_LEARNING = false
    const val DEFAULT_KEY_HEIGHT = 2        // 0=小 / 1=中 / 2=大
    const val DEFAULT_VIBRATE = true
    const val DEFAULT_THEME = 0             // 0=システム / 1=ライト / 2=ダーク
    const val DEFAULT_FLICK_HINT = 2        // 0=標準 / 1=小さめ / 2=非表示
    const val DEFAULT_FLICK_SENSITIVITY = 2 // 0=とても低い / 1=低い / 2=標準 / 3=高い / 4=とても高い
    const val DEFAULT_NUMBER_ROW = true     // 英字の上に数字行を出す
    const val DEFAULT_AUTO_UPDATE_CHECK = true
    const val DEFAULT_ONBOARDING_COMPLETED = false

    // ---- ユーザー辞書の既定値 ----
    const val DEFAULT_USER_DICT_AUTO_LEARN = true
    const val DEFAULT_USER_DICT_PREFER_TOP = true

    // ---- 英字（アルファベット）入力 UX の既定値 ----
    const val DEFAULT_AUTO_CAPITALIZE = true
    const val DEFAULT_DOUBLE_SPACE_PERIOD = true
    const val DEFAULT_SPACE_SWIPE_CURSOR = true
    const val DEFAULT_DELETE_SWIPE_WORD = true
    const val DEFAULT_ENGLISH_PREDICTION = true
    const val DEFAULT_ALPHABET_TOOLBAR = true
    const val DEFAULT_AUTO_SWITCH_INPUT_TYPE = true
    const val DEFAULT_ALPHABET_LAYOUT = 0 // 0=QWERTY / 1=12 キーフリック英字 / 2=Dvorak

    /** かな入力の配列の既定値（従来どおり 12 キーフリック）。 */
    const val DEFAULT_KANA_LAYOUT = 0

    /** フローティング時のかな入力を強制的に 12 キーフリックにするか（既定はオフ）。 */
    const val DEFAULT_FLOATING_KANA_FLICK = false

    /** かな入力の配列の保存値（[kanaLayoutMode] に入る値）。 */
    const val KANA_LAYOUT_FLICK = 0
    const val KANA_LAYOUT_QWERTY = 1
    const val KANA_LAYOUT_DVORAK = 2

    private const val KANA_LAYOUT_MAX = KANA_LAYOUT_DVORAK

    /** かな入力の配列の設定画面での並び（保存値ではなく表示順）。 */
    val KANA_LAYOUT_LABELS = listOf("フリック", "QWERTY", "Dvorak")

    /** 設定画面の並び順 → 保存値。設定画面と保存値の対応を 1 箇所に持つ。 */
    private val KANA_LAYOUT_ORDER = intArrayOf(
        KANA_LAYOUT_FLICK,
        KANA_LAYOUT_QWERTY,
        KANA_LAYOUT_DVORAK,
    )

    /** 保存値 → 設定画面の並び順。 */
    fun kanaLayoutIndex(mode: Int): Int =
        KANA_LAYOUT_ORDER.indexOf(mode).let { if (it < 0) 0 else it }

    /** 設定画面の並び順 → 保存値。 */
    fun kanaLayoutModeOf(index: Int): Int =
        KANA_LAYOUT_ORDER.getOrElse(index) { KANA_LAYOUT_FLICK }

    /** 英字キーボードの配列の保存値（[alphabetLayoutMode] に入る値）。 */
    const val ALPHABET_LAYOUT_QWERTY = 0
    const val ALPHABET_LAYOUT_TWELVE_KEY = 1
    const val ALPHABET_LAYOUT_DVORAK = 2

    private const val ALPHABET_LAYOUT_MAX = ALPHABET_LAYOUT_DVORAK

    /**
     * 英字キーボード配列の設定画面での並び（保存値ではなく表示順）。
     *
     * 保存値は [alphabetLayoutMode]（[ALPHABET_LAYOUT_QWERTY] 等）。
     */
    val ALPHABET_LAYOUT_LABELS = listOf("QWERTY", "Dvorak", "12キーフリック")

    /** 設定画面の並び順 → 保存値。設定画面と保存値の対応を 1 箇所に持つ。 */
    private val ALPHABET_LAYOUT_ORDER = intArrayOf(
        ALPHABET_LAYOUT_QWERTY,
        ALPHABET_LAYOUT_DVORAK,
        ALPHABET_LAYOUT_TWELVE_KEY,
    )

    /** 保存値 → 設定画面の並び順。 */
    fun alphabetLayoutIndex(mode: Int): Int =
        ALPHABET_LAYOUT_ORDER.indexOf(mode).let { if (it < 0) 0 else it }

    /** 設定画面の並び順 → 保存値。 */
    fun alphabetLayoutModeOf(index: Int): Int =
        ALPHABET_LAYOUT_ORDER.getOrElse(index) { ALPHABET_LAYOUT_QWERTY }

    /** ライブ変換の待ち時間の選択肢（0 はオフ）。 */
    val LIVE_DELAY_OPTIONS = intArrayOf(0, 300, 500, 800, 1000)

    /** キーの高さ（dp）。 */
    private val KEY_HEIGHT_DP = floatArrayOf(44f, 50f, 58f)

    /** フリック判定の移動距離閾値（dp）。感度が高いほど短い距離で反応する。 */
    internal val FLICK_THRESHOLD_DP = floatArrayOf(28f, 22f, 18f, 14f, 10f)

    /** 旧 `SharedPreferences` の名前（移行元・購読者の受け取り口として残す）。 */
    private const val PREFS = "nayuta_settings"

    private val listeners =
        CopyOnWriteArrayList<SharedPreferences.OnSharedPreferenceChangeListener>()

    @Volatile
    private var legacyPrefs: SharedPreferences? = null

    /**
     * `config.toml` のメモリキャッシュ。
     *
     * 入れ子（`[android]` テーブル）は `MutableMap` で持つ。
     */
    @Volatile
    private var values: Map<String, Any?> = emptyMap()

    /** 設定の読み書きを始められる状態か（Rust のランタイムができているか）。 */
    val isReady: Boolean
        get() = NayutaRustBridge.handle() != NayutaRustBridge.INVALID_HANDLE

    /**
     * 初期化する。1 回だけ効く（2 回目以降は何もしない）。
     *
     * Rust のランタイム作成（＝旧 `SharedPreferences` の自動マイグレーション）も
     * ここで走る。重い処理はランタイム側がバックグラウンドで進める。
     */
    fun init(context: Context) {
        // ランタイムが破棄された（テストの後始末など）ときは作り直す。
        if (legacyPrefs != null && isReady) return
        synchronized(this) {
            if (legacyPrefs != null && isReady) return
            val app = context.applicationContext
            legacyPrefs = app.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val handle = NayutaRustBridge.initialize(app)
            values = reload(handle)
        }
    }

    /**
     * テスト用に状態を捨てる（次の [init] で読み直す）。
     *
     * ランタイムも破棄するので、[isReady] は false に戻る
     * （＝未初期化の振る舞いも検証できる）。
     */
    fun resetForTest() {
        synchronized(this) {
            listeners.clear()
            legacyPrefs = null
            values = emptyMap()
        }
        NayutaRustBridge.shutdown()
    }

    fun register(context: Context, listener: SharedPreferences.OnSharedPreferenceChangeListener) {
        init(context)
        if (!listeners.contains(listener)) listeners.add(listener)
    }

    fun unregister(listener: SharedPreferences.OnSharedPreferenceChangeListener) {
        listeners.remove(listener)
    }

    // ---- 内部 ----

    private fun reload(handle: Long): Map<String, Any?> =
        if (handle == NayutaRustBridge.INVALID_HANDLE) {
            emptyMap()
        } else {
            MiniJson.parseObject(NayutaRustBridge.backend().getConfigJson(handle))
        }

    /** `[android]` テーブル。 */
    @Suppress("UNCHECKED_CAST")
    private fun android(): Map<String, Any?> =
        (values["android"] as? Map<String, Any?>) ?: emptyMap()

    private fun bool(key: String, fallback: Boolean): Boolean =
        MiniJson.bool(values[key]) ?: fallback

    private fun int(key: String, fallback: Int): Int =
        MiniJson.int(values[key]) ?: fallback

    private fun androidBool(key: String, fallback: Boolean): Boolean =
        MiniJson.bool(android()[key]) ?: fallback

    private fun androidInt(key: String, fallback: Int): Int =
        MiniJson.int(android()[key]) ?: fallback

    private fun androidString(key: String): String? = MiniJson.string(android()[key])

    /**
     * 設定を 1 つ書き換えて保存する。
     *
     * 未初期化（テスト・起動直後）なら何もしない。保存後の設定でキャッシュを
     * 置き換え、[listeners] へ変わったキーを知らせる。
     */
    private fun update(legacyKey: String, block: (MutableMap<String, Any?>) -> Unit) {
        val handle = NayutaRustBridge.handle()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return
        val updated = deepCopy(values)
        block(updated)
        val saved = NayutaRustBridge.backend().setConfigJson(handle, MiniJson.write(updated))
        values = MiniJson.parseObject(saved)
        notifyListeners(legacyKey)
    }

    /** トップレベルのキーを書く。 */
    private fun MutableMap<String, Any?>.setTop(key: String, value: Any?) {
        this[key] = value
    }

    /** `[android]` テーブルのキーを書く。 */
    @Suppress("UNCHECKED_CAST")
    private fun MutableMap<String, Any?>.setAndroid(key: String, value: Any?) {
        val table = (this["android"] as? MutableMap<String, Any?>)
            ?: LinkedHashMap<String, Any?>().also { this["android"] = it }
        table[key] = value
    }

    private fun deepCopy(source: Map<String, Any?>): MutableMap<String, Any?> {
        val out = LinkedHashMap<String, Any?>(source.size)
        for ((key, value) in source) {
            out[key] = if (value is Map<*, *>) {
                @Suppress("UNCHECKED_CAST")
                deepCopy(value as Map<String, Any?>)
            } else {
                value
            }
        }
        return out
    }

    private fun notifyListeners(key: String) {
        val prefs = legacyPrefs ?: return
        for (listener in listeners) {
            try {
                listener.onSharedPreferenceChanged(prefs, key)
            } catch (e: Exception) {
                // 購読側の失敗で設定の保存を巻き戻さない。
                android.util.Log.w("NayutaSettings", "設定変更の通知に失敗: ${e.message}")
            }
        }
    }

    // ---- 読み書き ----

    /** 0 のときはライブ変換オフ。 */
    var liveDelayMs: Int
        get() = if (bool("live_conversion", true)) int("live_conversion_ms", DEFAULT_LIVE_DELAY) else 0
        set(value) = update(KEY_LIVE_DELAY) { config ->
            if (value > 0) {
                config.setTop("live_conversion", true)
                config.setTop("live_conversion_ms", value)
            } else {
                config.setTop("live_conversion", false)
            }
        }

    /** カタカナ外来語を英単語にするか。 */
    var englishEnabled: Boolean
        get() = bool("english_conversion", DEFAULT_ENGLISH)
        set(value) = update(KEY_ENGLISH) { it.setTop("english_conversion", value) }

    /** 接戦時に 2 段目の表記文 AI リランカーを動かすか。 */
    var surfaceRerankEnabled: Boolean
        get() = bool("surface_refiner", DEFAULT_SURFACE_RERANK)
        set(value) = update(KEY_SURFACE_RERANK) { it.setTop("surface_refiner", value) }

    /**
     * 単語モードで変換時に曖昧な語へ自動でフォーカスを合わせる設定。
     * 既定はオン。キー名は後方互換のため維持する。
     */
    var ambiguousFocusBetaEnabled: Boolean
        get() = bool("ambiguous_focus", DEFAULT_AMBIGUOUS_FOCUS_BETA)
        set(value) = update(KEY_AMBIGUOUS_FOCUS_BETA) { it.setTop("ambiguous_focus", value) }

    /**
     * ライブ変換の直後に、曖昧な文節の候補一覧を自動で開くか（既定はオフ）。
     *
     * 変換の実体は Rust のセッションなので、値は `config.toml` の
     * `live_ambiguous_candidates` として保存するだけでよい
     * （`crates/nayuta-session` が起動時に読む）。
     */
    var liveAmbiguousCandidatesEnabled: Boolean
        get() = bool("live_ambiguous_candidates", DEFAULT_LIVE_AMBIGUOUS_CANDIDATES)
        set(value) = update(KEY_LIVE_AMBIGUOUS_CANDIDATES) {
            it.setTop("live_ambiguous_candidates", value)
        }

    /**
     * アップデート確認でプレリリース（`v0.3.0-pre` など）も候補に含めるか。
     * 既定はオン（このリポジトリは prerelease で配布している）。
     */
    var includePrereleasesEnabled: Boolean
        get() = bool("include_prereleases", DEFAULT_INCLUDE_PRERELEASES)
        set(value) = update(KEY_INCLUDE_PRERELEASES) { it.setTop("include_prereleases", value) }

    /**
     * 確定結果からの学習（`semantic_learner.json`）を有効にするか（既定はオフ）。
     * 旧バージョンで精度歪みの原因になりやすかったため明示オンにする。
     */
    var onlineLearningEnabled: Boolean
        get() = bool("online_learning", DEFAULT_ONLINE_LEARNING)
        set(value) = update(KEY_ONLINE_LEARNING) { it.setTop("online_learning", value) }

    /** キーの高さの段階（0=小 / 1=中 / 2=大）。 */
    var keyHeightIndex: Int
        get() = keyHeightIndexOf(androidString("key_height"))
            .coerceIn(0, KEY_HEIGHT_DP.size - 1)
        set(value) = update(KEY_KEY_HEIGHT) { config ->
            val index = value.coerceIn(0, KEY_HEIGHT_DP.size - 1)
            config.setAndroid("key_height", keyHeightNameOf(index))
        }

    /** 1 行ぶんのキーの高さ（dp）。 */
    val rowUnitDp: Float get() = KEY_HEIGHT_DP[keyHeightIndex]

    var vibrate: Boolean
        get() = androidBool("vibrate", DEFAULT_VIBRATE)
        set(value) = update(KEY_VIBRATE) { it.setAndroid("vibrate", value) }

    /** 英字キーボードの上に数字行（1234567890）を出すか。 */
    var numberRowEnabled: Boolean
        get() = androidBool("number_row", DEFAULT_NUMBER_ROW)
        set(value) = update(KEY_NUMBER_ROW) { it.setAndroid("number_row", value) }

    /** フリックのヒント表示: 0=標準 / 1=小さめ / 2=非表示。 */
    var flickHintMode: Int
        get() = flickHintIndexOf(androidString("flick_hint")).coerceIn(0, 2)
        set(value) = update(KEY_FLICK_HINT) { config ->
            config.setAndroid("flick_hint", flickHintNameOf(value.coerceIn(0, 2)))
        }

    /** フリック感度（0=とても低い / 1=低い / 2=標準 / 3=高い / 4=とても高い）。 */
    var flickSensitivityIndex: Int
        get() = androidInt("flick_sensitivity", DEFAULT_FLICK_SENSITIVITY)
            .coerceIn(0, FLICK_THRESHOLD_DP.size - 1)
        set(value) = update(KEY_FLICK_SENSITIVITY) { config ->
            config.setAndroid(
                "flick_sensitivity",
                value.coerceIn(0, FLICK_THRESHOLD_DP.size - 1),
            )
        }

    /** フリック判定の移動距離閾値（dp）。 */
    val flickThresholdDp: Float get() = FLICK_THRESHOLD_DP[flickSensitivityIndex]

    /** アップデートを定期確認して通知するか（通信はアップデート確認だけ）。 */
    var autoUpdateCheckEnabled: Boolean
        get() = bool("auto_update_check", DEFAULT_AUTO_UPDATE_CHECK)
        set(value) = update(KEY_AUTO_UPDATE_CHECK) { it.setTop("auto_update_check", value) }

    /**
     * 初回起動チュートリアルを完了（またはスキップ）したか。
     * false のまま SettingsActivity を開くと、チュートリアルへ転送される。
     */
    var onboardingCompleted: Boolean
        get() = androidBool("onboarding_completed", DEFAULT_ONBOARDING_COMPLETED)
        set(value) = update(KEY_ONBOARDING_COMPLETED) { it.setAndroid("onboarding_completed", value) }

    /** 最後に通知したリリースの識別子（`tag@sha256`）。同じ通知の重複を抑止する。 */
    var lastNotifiedTag: String
        get() = androidString("last_notified_tag").orEmpty()
        set(value) = update(KEY_LAST_NOTIFIED_TAG) { it.setAndroid("last_notified_tag", value) }

    /** 最後にアップデート確認へ成功した時刻（epoch ms）。6 時間クールダウンに使う。 */
    var lastUpdateCheckMs: Long
        get() = MiniJson.long(android()["last_update_check_ms"]) ?: 0L
        set(value) = update(KEY_LAST_UPDATE_CHECK_MS) { it.setAndroid("last_update_check_ms", value) }

    /** 0=システム / 1=ライト / 2=ダーク。 */
    var themeMode: Int
        get() = themeIndexOf(MiniJson.string(values["theme"])).coerceIn(0, 2)
        set(value) = update(KEY_THEME) { config ->
            config.setTop("theme", themeNameOf(value.coerceIn(0, 2)))
        }

    // ---- ユーザー辞書 ----

    /**
     * 候補を手で選び直したとき、辞書に無い語をユーザー辞書へ自動登録するか。
     * オフにすると登録は手動（インポート）だけになる。
     */
    var userDictAutoLearnEnabled: Boolean
        get() = bool("auto_user_dict", DEFAULT_USER_DICT_AUTO_LEARN)
        set(value) = update(KEY_USER_DICT_AUTO_LEARN) { it.setTop("auto_user_dict", value) }

    /**
     * ユーザー辞書の語を変換・候補の先頭に固定するか。
     *
     * オフにすると通常の辞書と同じ土俵（文脈判定に任せる）になる。ただし固有名詞・
     * 人名・地名は読みから推測できないため、オフでも候補の先頭に残す。
     */
    var userDictPreferTopEnabled: Boolean
        get() = bool("user_dict_prefer_top", DEFAULT_USER_DICT_PREFER_TOP)
        set(value) = update(KEY_USER_DICT_PREFER_TOP) { it.setTop("user_dict_prefer_top", value) }

    // ---- 英字（アルファベット）入力 UX ----

    /** 文頭・ピリオド後の自動大文字化を行うか。 */
    var autoCapitalizeEnabled: Boolean
        get() = androidBool("auto_capitalize", DEFAULT_AUTO_CAPITALIZE)
        set(value) = update(KEY_AUTO_CAPITALIZE) { it.setAndroid("auto_capitalize", value) }

    /** スペース 2 回押しで「. 」を入力するか。 */
    var doubleSpacePeriodEnabled: Boolean
        get() = androidBool("double_space_period", DEFAULT_DOUBLE_SPACE_PERIOD)
        set(value) = update(KEY_DOUBLE_SPACE_PERIOD) { it.setAndroid("double_space_period", value) }

    /** スペースバーの左右スワイプでカーソル移動するか。 */
    var spaceSwipeCursorEnabled: Boolean
        get() = androidBool("space_swipe_cursor", DEFAULT_SPACE_SWIPE_CURSOR)
        set(value) = update(KEY_SPACE_SWIPE_CURSOR) { it.setAndroid("space_swipe_cursor", value) }

    /** ⌫ キーの左スワイプで単語削除するか。 */
    var deleteSwipeWordEnabled: Boolean
        get() = androidBool("delete_swipe_word", DEFAULT_DELETE_SWIPE_WORD)
        set(value) = update(KEY_DELETE_SWIPE_WORD) { it.setAndroid("delete_swipe_word", value) }

    /** 英字モードで英単語の予測・簡易スペル補完を行うか。 */
    var englishPredictionEnabled: Boolean
        get() = bool("english_prediction", DEFAULT_ENGLISH_PREDICTION)
        set(value) = update(KEY_ENGLISH_PREDICTION) { it.setTop("english_prediction", value) }

    /** 英字モードで上部クイック記号バーを表示するか。 */
    var alphabetToolbarEnabled: Boolean
        get() = androidBool("alphabet_toolbar", DEFAULT_ALPHABET_TOOLBAR)
        set(value) = update(KEY_ALPHABET_TOOLBAR) { it.setAndroid("alphabet_toolbar", value) }

    /** 入力欄の種類（パスワード / URL / メール / 数値）に応じて自動でモードを切り替えるか。 */
    var autoSwitchInputTypeEnabled: Boolean
        get() = androidBool("auto_switch_input_type", DEFAULT_AUTO_SWITCH_INPUT_TYPE)
        set(value) = update(KEY_AUTO_SWITCH_INPUT_TYPE) {
            it.setAndroid("auto_switch_input_type", value)
        }

    /**
     * かな入力（日本語入力）の配列（0=フリック / 1=QWERTY / 2=Dvorak）。
     *
     * QWERTY / Dvorak ではかなページに英字配列を描き、打った英字をローマ字として
     * セッションへ流してかなに変換する（#58）。
     */
    var kanaLayoutMode: Int
        get() = kanaLayoutIndexOf(androidString("kana_layout")).coerceIn(0, KANA_LAYOUT_MAX)
        set(value) = update(KEY_KANA_LAYOUT) { config ->
            config.setAndroid("kana_layout", kanaLayoutNameOf(value.coerceIn(0, KANA_LAYOUT_MAX)))
        }

    /** かな入力がローマ字配列（QWERTY / Dvorak）か。 */
    val kanaLayoutIsRomaji: Boolean
        get() = kanaLayoutMode != KANA_LAYOUT_FLICK

    /** フローティング表示のかな入力を強制的に 12 キーフリックにするか。 */
    var floatingKanaFlickEnabled: Boolean
        get() = androidBool("floating_kana_flick", DEFAULT_FLOATING_KANA_FLICK)
        set(value) = update(KEY_FLOATING_KANA_FLICK) {
            it.setAndroid("floating_kana_flick", value)
        }

    /** 英字キーボードの配列（0=QWERTY / 1=12 キーフリック英字 / 2=Dvorak）。 */
    var alphabetLayoutMode: Int
        get() = alphabetLayoutIndexOf(androidString("alphabet_layout"))
            .coerceIn(0, ALPHABET_LAYOUT_MAX)
        set(value) = update(KEY_ALPHABET_LAYOUT) { config ->
            config.setAndroid("alphabet_layout", alphabetLayoutNameOf(value.coerceIn(0, ALPHABET_LAYOUT_MAX)))
        }

    // ---- 列挙値の相互変換（Rust は文字列で保存する） ----

    /** `small` / `medium` / `large` → 0..2。 */
    private fun keyHeightIndexOf(name: String?): Int = when (name) {
        "small" -> 0
        "medium" -> 1
        else -> DEFAULT_KEY_HEIGHT
    }

    private fun keyHeightNameOf(index: Int): String = when (index) {
        0 -> "small"
        1 -> "medium"
        else -> "large"
    }

    /** `system` / `light` / `dark` → 0..2。 */
    private fun themeIndexOf(name: String?): Int = when (name) {
        "light" -> 1
        "dark" -> 2
        else -> DEFAULT_THEME
    }

    private fun themeNameOf(index: Int): String = when (index) {
        1 -> "light"
        2 -> "dark"
        else -> "system"
    }

    /** `normal` / `small` / `hidden` → 0..2。 */
    private fun flickHintIndexOf(name: String?): Int = when (name) {
        "normal" -> 0
        "small" -> 1
        else -> DEFAULT_FLICK_HINT
    }

    private fun flickHintNameOf(index: Int): String = when (index) {
        0 -> "normal"
        1 -> "small"
        else -> "hidden"
    }

    /** `qwerty` / `dvorak` / `twelve_key` → 0..2（保存値の並びは [ALPHABET_LAYOUT_*]）。 */
    private fun alphabetLayoutIndexOf(name: String?): Int = when (name) {
        "twelve_key" -> ALPHABET_LAYOUT_TWELVE_KEY
        "dvorak" -> ALPHABET_LAYOUT_DVORAK
        else -> DEFAULT_ALPHABET_LAYOUT
    }

    private fun alphabetLayoutNameOf(mode: Int): String = when (mode) {
        ALPHABET_LAYOUT_TWELVE_KEY -> "twelve_key"
        ALPHABET_LAYOUT_DVORAK -> "dvorak"
        else -> "qwerty"
    }

    /** `flick` / `qwerty` / `dvorak` → 0..2（保存値の並びは [KANA_LAYOUT_*]）。 */
    private fun kanaLayoutIndexOf(name: String?): Int = when (name) {
        "qwerty" -> KANA_LAYOUT_QWERTY
        "dvorak" -> KANA_LAYOUT_DVORAK
        else -> DEFAULT_KANA_LAYOUT
    }

    private fun kanaLayoutNameOf(mode: Int): String = when (mode) {
        KANA_LAYOUT_QWERTY -> "qwerty"
        KANA_LAYOUT_DVORAK -> "dvorak"
        else -> "flick"
    }
}
