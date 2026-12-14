package com.nayuta.ime

import android.content.Context
import android.content.SharedPreferences

/**
 * アプリの設定。SharedPreferences に保存する。
 *
 * IME サービスと設定画面の両方から読むので、[init] を一度呼んでから使う。
 * 未初期化のときは既定値を返す（落ちない）。
 */
object NayutaSettings {

    // ---- キー ----
    const val KEY_LIVE_DELAY = "live_delay_ms"
    const val KEY_ENGLISH = "english_convert"
    const val KEY_SURFACE_RERANK = "surface_rerank"
    const val KEY_AMBIGUOUS_FOCUS_BETA = "ambiguous_focus_beta"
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

    // ---- 既定値 ----
    const val DEFAULT_LIVE_DELAY = 500
    const val DEFAULT_ENGLISH = true
    const val DEFAULT_SURFACE_RERANK = true
    const val DEFAULT_AMBIGUOUS_FOCUS_BETA = true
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

    private const val PREFS = "nayuta_settings"

    @Volatile
    private var prefs: SharedPreferences? = null

    fun init(context: Context) {
        if (prefs != null) return
        prefs = context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
    }

    private fun p(): SharedPreferences? = prefs

    fun register(context: Context, listener: SharedPreferences.OnSharedPreferenceChangeListener) {
        init(context)
        prefs?.registerOnSharedPreferenceChangeListener(listener)
    }

    fun unregister(listener: SharedPreferences.OnSharedPreferenceChangeListener) {
        prefs?.unregisterOnSharedPreferenceChangeListener(listener)
    }

    // ---- 読み書き ----

    /** 0 のときはライブ変換オフ。 */
    var liveDelayMs: Int
        get() = p()?.getInt(KEY_LIVE_DELAY, DEFAULT_LIVE_DELAY) ?: DEFAULT_LIVE_DELAY
        set(value) = p()?.edit()?.putInt(KEY_LIVE_DELAY, value)?.apply() ?: Unit

    /** カタカナ外来語を英単語にするか。 */
    var englishEnabled: Boolean
        get() = p()?.getBoolean(KEY_ENGLISH, DEFAULT_ENGLISH) ?: DEFAULT_ENGLISH
        set(value) = p()?.edit()?.putBoolean(KEY_ENGLISH, value)?.apply() ?: Unit

    /** 接戦時に 2 段目の表記文 AI リランカーを動かすか。 */
    var surfaceRerankEnabled: Boolean
        get() = p()?.getBoolean(KEY_SURFACE_RERANK, DEFAULT_SURFACE_RERANK) ?: DEFAULT_SURFACE_RERANK
        set(value) = p()?.edit()?.putBoolean(KEY_SURFACE_RERANK, value)?.apply() ?: Unit

    /**
     * 単語モードで変換時に曖昧な語へ自動でフォーカスを合わせる設定。
     * 既定はオン。キー名は後方互換のため維持する。
     */
    var ambiguousFocusBetaEnabled: Boolean
        get() = p()?.getBoolean(KEY_AMBIGUOUS_FOCUS_BETA, DEFAULT_AMBIGUOUS_FOCUS_BETA)
            ?: DEFAULT_AMBIGUOUS_FOCUS_BETA
        set(value) = p()?.edit()?.putBoolean(KEY_AMBIGUOUS_FOCUS_BETA, value)?.apply() ?: Unit

    /**
     * 確定結果からのオンライン線形重み学習を有効にするか（既定はオフ）。
     * 旧バージョンで精度歪みの原因になりやすかったため明示オンにする。
     */
    var onlineLearningEnabled: Boolean
        get() = p()?.getBoolean(KEY_ONLINE_LEARNING, DEFAULT_ONLINE_LEARNING)
            ?: DEFAULT_ONLINE_LEARNING
        set(value) = p()?.edit()?.putBoolean(KEY_ONLINE_LEARNING, value)?.apply() ?: Unit

    /** キーの高さの段階（0=小 / 1=中 / 2=大）。 */
    var keyHeightIndex: Int
        get() = (p()?.getInt(KEY_KEY_HEIGHT, DEFAULT_KEY_HEIGHT) ?: DEFAULT_KEY_HEIGHT)
            .coerceIn(0, KEY_HEIGHT_DP.size - 1)
        set(value) = p()?.edit()?.putInt(KEY_KEY_HEIGHT, value.coerceIn(0, KEY_HEIGHT_DP.size - 1))
            ?.apply() ?: Unit

    /** 1 行ぶんのキーの高さ（dp）。 */
    val rowUnitDp: Float get() = KEY_HEIGHT_DP[keyHeightIndex]

    var vibrate: Boolean
        get() = p()?.getBoolean(KEY_VIBRATE, DEFAULT_VIBRATE) ?: DEFAULT_VIBRATE
        set(value) = p()?.edit()?.putBoolean(KEY_VIBRATE, value)?.apply() ?: Unit

    /** 英字キーボードの上に数字行（1234567890）を出すか。 */
    var numberRowEnabled: Boolean
        get() = p()?.getBoolean(KEY_NUMBER_ROW, DEFAULT_NUMBER_ROW) ?: DEFAULT_NUMBER_ROW
        set(value) = p()?.edit()?.putBoolean(KEY_NUMBER_ROW, value)?.apply() ?: Unit

    /** フリックのヒント表示: 0=標準 / 1=小さめ / 2=非表示。 */
    var flickHintMode: Int
        get() = (p()?.getInt(KEY_FLICK_HINT, DEFAULT_FLICK_HINT) ?: DEFAULT_FLICK_HINT)
            .coerceIn(0, 2)
        set(value) = p()?.edit()?.putInt(KEY_FLICK_HINT, value.coerceIn(0, 2))?.apply() ?: Unit

    /** フリック感度（0=とても低い / 1=低い / 2=標準 / 3=高い / 4=とても高い）。 */
    var flickSensitivityIndex: Int
        get() = (p()?.getInt(KEY_FLICK_SENSITIVITY, DEFAULT_FLICK_SENSITIVITY)
            ?: DEFAULT_FLICK_SENSITIVITY)
            .coerceIn(0, FLICK_THRESHOLD_DP.size - 1)
        set(value) = p()?.edit()
            ?.putInt(KEY_FLICK_SENSITIVITY, value.coerceIn(0, FLICK_THRESHOLD_DP.size - 1))
            ?.apply() ?: Unit

    /** フリック判定の移動距離閾値（dp）。 */
    val flickThresholdDp: Float get() = FLICK_THRESHOLD_DP[flickSensitivityIndex]

    /** アップデートを定期確認して通知するか（通信はアップデート確認だけ）。 */
    var autoUpdateCheckEnabled: Boolean
        get() = p()?.getBoolean(KEY_AUTO_UPDATE_CHECK, DEFAULT_AUTO_UPDATE_CHECK)
            ?: DEFAULT_AUTO_UPDATE_CHECK
        set(value) = p()?.edit()?.putBoolean(KEY_AUTO_UPDATE_CHECK, value)?.apply() ?: Unit

    /**
     * 初回起動チュートリアルを完了（またはスキップ）したか。
     * false のまま SettingsActivity を開くと、チュートリアルへ転送される。
     */
    var onboardingCompleted: Boolean
        get() = p()?.getBoolean(KEY_ONBOARDING_COMPLETED, DEFAULT_ONBOARDING_COMPLETED)
            ?: DEFAULT_ONBOARDING_COMPLETED
        set(value) = p()?.edit()?.putBoolean(KEY_ONBOARDING_COMPLETED, value)?.apply() ?: Unit

    /** 最後に通知した GitHub タグ（同じタグの重複通知を抑止する）。 */
    var lastNotifiedTag: String
        get() = p()?.getString(KEY_LAST_NOTIFIED_TAG, "") ?: ""
        set(value) = p()?.edit()?.putString(KEY_LAST_NOTIFIED_TAG, value)?.apply() ?: Unit

    /** 最後にアップデート確認へ成功した時刻（epoch ms）。6 時間クールダウンに使う。 */
    var lastUpdateCheckMs: Long
        get() = p()?.getLong(KEY_LAST_UPDATE_CHECK_MS, 0L) ?: 0L
        set(value) = p()?.edit()?.putLong(KEY_LAST_UPDATE_CHECK_MS, value)?.apply() ?: Unit

    /** 0=システム / 1=ライト / 2=ダーク。 */
    var themeMode: Int
        get() = p()?.getInt(KEY_THEME, DEFAULT_THEME) ?: DEFAULT_THEME
        set(value) = p()?.edit()?.putInt(KEY_THEME, value)?.apply() ?: Unit

    // ---- ユーザー辞書 ----

    /**
     * 候補を手で選び直したとき、辞書に無い語をユーザー辞書へ自動登録するか。
     * オフにすると登録は手動（インポート）だけになる。
     */
    var userDictAutoLearnEnabled: Boolean
        get() = p()?.getBoolean(KEY_USER_DICT_AUTO_LEARN, DEFAULT_USER_DICT_AUTO_LEARN)
            ?: DEFAULT_USER_DICT_AUTO_LEARN
        set(value) = p()?.edit()?.putBoolean(KEY_USER_DICT_AUTO_LEARN, value)?.apply() ?: Unit

    /**
     * ユーザー辞書の語を変換・候補の先頭に固定するか。
     *
     * オフにすると通常の辞書と同じ土俵（文脈判定に任せる）になる。ただし固有名詞・
     * 人名・地名は読みから推測できないため、オフでも候補の先頭に残す。
     */
    var userDictPreferTopEnabled: Boolean
        get() = p()?.getBoolean(KEY_USER_DICT_PREFER_TOP, DEFAULT_USER_DICT_PREFER_TOP)
            ?: DEFAULT_USER_DICT_PREFER_TOP
        set(value) = p()?.edit()?.putBoolean(KEY_USER_DICT_PREFER_TOP, value)?.apply() ?: Unit

    // ---- 英字（アルファベット）入力 UX ----

    /** 文頭・ピリオド後の自動大文字化を行うか。 */
    var autoCapitalizeEnabled: Boolean
        get() = p()?.getBoolean(KEY_AUTO_CAPITALIZE, DEFAULT_AUTO_CAPITALIZE)
            ?: DEFAULT_AUTO_CAPITALIZE
        set(value) = p()?.edit()?.putBoolean(KEY_AUTO_CAPITALIZE, value)?.apply() ?: Unit

    /** スペース 2 回押しで「. 」を入力するか。 */
    var doubleSpacePeriodEnabled: Boolean
        get() = p()?.getBoolean(KEY_DOUBLE_SPACE_PERIOD, DEFAULT_DOUBLE_SPACE_PERIOD)
            ?: DEFAULT_DOUBLE_SPACE_PERIOD
        set(value) = p()?.edit()?.putBoolean(KEY_DOUBLE_SPACE_PERIOD, value)?.apply() ?: Unit

    /** スペースバーの左右スワイプでカーソル移動するか。 */
    var spaceSwipeCursorEnabled: Boolean
        get() = p()?.getBoolean(KEY_SPACE_SWIPE_CURSOR, DEFAULT_SPACE_SWIPE_CURSOR)
            ?: DEFAULT_SPACE_SWIPE_CURSOR
        set(value) = p()?.edit()?.putBoolean(KEY_SPACE_SWIPE_CURSOR, value)?.apply() ?: Unit

    /** ⌫ キーの左スワイプで単語削除するか。 */
    var deleteSwipeWordEnabled: Boolean
        get() = p()?.getBoolean(KEY_DELETE_SWIPE_WORD, DEFAULT_DELETE_SWIPE_WORD)
            ?: DEFAULT_DELETE_SWIPE_WORD
        set(value) = p()?.edit()?.putBoolean(KEY_DELETE_SWIPE_WORD, value)?.apply() ?: Unit

    /** 英字モードで英単語の予測・簡易スペル補完を行うか。 */
    var englishPredictionEnabled: Boolean
        get() = p()?.getBoolean(KEY_ENGLISH_PREDICTION, DEFAULT_ENGLISH_PREDICTION)
            ?: DEFAULT_ENGLISH_PREDICTION
        set(value) = p()?.edit()?.putBoolean(KEY_ENGLISH_PREDICTION, value)?.apply() ?: Unit

    /** 英字モードで上部クイック記号バーを表示するか。 */
    var alphabetToolbarEnabled: Boolean
        get() = p()?.getBoolean(KEY_ALPHABET_TOOLBAR, DEFAULT_ALPHABET_TOOLBAR)
            ?: DEFAULT_ALPHABET_TOOLBAR
        set(value) = p()?.edit()?.putBoolean(KEY_ALPHABET_TOOLBAR, value)?.apply() ?: Unit

    /** 入力欄の種類（パスワード / URL / メール / 数値）に応じて自動でモードを切り替えるか。 */
    var autoSwitchInputTypeEnabled: Boolean
        get() = p()?.getBoolean(KEY_AUTO_SWITCH_INPUT_TYPE, DEFAULT_AUTO_SWITCH_INPUT_TYPE)
            ?: DEFAULT_AUTO_SWITCH_INPUT_TYPE
        set(value) = p()?.edit()?.putBoolean(KEY_AUTO_SWITCH_INPUT_TYPE, value)?.apply() ?: Unit

    /** 英字キーボードの配列（0=QWERTY / 1=12 キーフリック英字 / 2=Dvorak）。 */
    var alphabetLayoutMode: Int
        get() = (p()?.getInt(KEY_ALPHABET_LAYOUT, DEFAULT_ALPHABET_LAYOUT)
            ?: DEFAULT_ALPHABET_LAYOUT).coerceIn(0, ALPHABET_LAYOUT_MAX)
        set(value) = p()?.edit()
            ?.putInt(KEY_ALPHABET_LAYOUT, value.coerceIn(0, ALPHABET_LAYOUT_MAX))
            ?.apply() ?: Unit
}
