package com.nayuta.ime.rust

import android.content.Context
import android.util.Log
import java.io.File

/**
 * 旧 `SharedPreferences` から Rust の `config.toml` / `user_dict.tsv` への一度きりの移行。
 *
 * `docs/rust-unification.md` §5.4「既存 Android ユーザーデータの自動マイグレーション」の実装。
 * アップデートで設定と登録辞書を失わないよう、初回起動時にだけ次を行う。
 *
 * 1. `filesDir/config.toml` が無く、`SharedPreferences("nayuta_settings")` がある場合、
 *    28 キー相当を [NayutaConfig][NayutaRustBridge] の JSON へ詰め替えて保存する。
 * 2. `filesDir/user_dict.tsv` が無く、`SharedPreferences("nayuta_user_dict")` の
 *    `entries` がある場合、`読み\t表記[\t品詞]` の TSV をそのまま取り込む。
 *
 * **再実行しない仕組み**: 移行すると Rust が `config.toml` / `user_dict.tsv` を書くので、
 * 2 回目以降はファイルが存在して早期に戻る。旧 `SharedPreferences` は消さない
 * （新しい版で問題が出たときに戻せるようにするため）。
 */
internal object LegacySettingsMigration {

    private const val TAG = "NayutaMigration"

    private const val SETTINGS_PREFS = "nayuta_settings"
    private const val USER_DICT_PREFS = "nayuta_user_dict"
    private const val USER_DICT_KEY = "entries"

    // 旧 SharedPreferences のキー（`NayutaSettings` の KEY_* と同じ文字列）
    private const val KEY_LIVE_DELAY = "live_delay_ms"
    private const val KEY_ENGLISH = "english_convert"
    private const val KEY_SURFACE_RERANK = "surface_rerank"
    private const val KEY_AMBIGUOUS_FOCUS_BETA = "ambiguous_focus_beta"
    private const val KEY_ONLINE_LEARNING = "online_learning"
    private const val KEY_KEY_HEIGHT = "key_height"
    private const val KEY_VIBRATE = "vibrate"
    private const val KEY_THEME = "theme"
    private const val KEY_FLICK_HINT = "flick_hint"
    private const val KEY_FLICK_SENSITIVITY = "flick_sensitivity"
    private const val KEY_NUMBER_ROW = "number_row"
    private const val KEY_AUTO_UPDATE_CHECK = "auto_update_check"
    private const val KEY_LAST_NOTIFIED_TAG = "last_notified_tag"
    private const val KEY_LAST_UPDATE_CHECK_MS = "last_update_check_ms"
    private const val KEY_ONBOARDING_COMPLETED = "onboarding_completed"
    private const val KEY_USER_DICT_AUTO_LEARN = "user_dict_auto_learn"
    private const val KEY_USER_DICT_PREFER_TOP = "user_dict_prefer_top"
    private const val KEY_AUTO_CAPITALIZE = "auto_capitalize"
    private const val KEY_DOUBLE_SPACE_PERIOD = "double_space_period"
    private const val KEY_SPACE_SWIPE_CURSOR = "space_swipe_cursor"
    private const val KEY_DELETE_SWIPE_WORD = "delete_swipe_word"
    private const val KEY_ENGLISH_PREDICTION = "english_prediction"
    private const val KEY_ALPHABET_TOOLBAR = "alphabet_toolbar"
    private const val KEY_AUTO_SWITCH_INPUT_TYPE = "auto_switch_input_type"
    private const val KEY_ALPHABET_LAYOUT = "alphabet_layout"

    /** 移行が必要なら実行する（何度呼んでも 1 回しか効かない）。 */
    fun migrateOnce(context: Context, handle: Long) {
        val app = context.applicationContext
        try {
            migrateConfig(app, handle)
        } catch (e: Exception) {
            Log.w(TAG, "設定の移行に失敗しました（既定値で起動します）: ${e.message}")
        }
        try {
            migrateUserDict(app, handle)
        } catch (e: Exception) {
            Log.w(TAG, "ユーザー辞書の移行に失敗しました: ${e.message}")
        }
    }

    /** `SharedPreferences("nayuta_settings")` → `config.toml`。 */
    fun migrateConfig(context: Context, handle: Long) {
        if (File(context.filesDir, NayutaRustBridge.CONFIG_FILE_NAME).exists()) return
        val prefs = context.getSharedPreferences(SETTINGS_PREFS, Context.MODE_PRIVATE)
        val values = prefs.all
        if (values.isEmpty()) return
        val json = MiniJson.write(configJson(values))
        NayutaRustBridge.backend().setConfigJson(handle, json)
        Log.i(TAG, "旧設定 ${values.size} キーを config.toml へ移行しました")
    }

    /** `SharedPreferences("nayuta_user_dict").entries` → `user_dict.tsv`。 */
    fun migrateUserDict(context: Context, handle: Long) {
        if (File(context.filesDir, NayutaRustBridge.USER_DICT_FILE_NAME).exists()) return
        val prefs = context.getSharedPreferences(USER_DICT_PREFS, Context.MODE_PRIVATE)
        val tsv = prefs.getString(USER_DICT_KEY, null)
        if (tsv.isNullOrBlank()) return
        val added = NayutaRustBridge.backend().userDictImportTsv(handle, tsv)
        Log.i(TAG, "旧ユーザー辞書を user_dict.tsv へ移行しました（$added 件）")
    }

    /**
     * 旧 25 キーを `NayutaConfig` の JSON へ詰め替える。
     *
     * 保存されていないキーは**入れない**（Rust 側の `serde(default)` に任せる）。
     * 列挙型は保存値（`0` / `1` / `2`）から名前へ変換する。
     */
    fun configJson(values: Map<String, *>): Map<String, Any?> {
        val config = LinkedHashMap<String, Any?>()

        if (values.containsKey(KEY_LIVE_DELAY)) {
            // 0 は「ライブ変換オフ」。Rust は live_conversion と ms の 2 つで表す。
            val raw = (values[KEY_LIVE_DELAY] as? Number)?.toInt() ?: DEFAULT_LIVE_DELAY
            val ms = raw.coerceAtLeast(0)
            config["live_conversion"] = ms > 0
            config["live_conversion_ms"] = ms
        }
        boolOf(values, KEY_ENGLISH)?.let { config["english_conversion"] = it }
        boolOf(values, KEY_SURFACE_RERANK)?.let { config["surface_refiner"] = it }
        boolOf(values, KEY_AMBIGUOUS_FOCUS_BETA)?.let { config["ambiguous_focus"] = it }
        boolOf(values, KEY_ONLINE_LEARNING)?.let { config["online_learning"] = it }
        boolOf(values, KEY_AUTO_UPDATE_CHECK)?.let { config["auto_update_check"] = it }
        boolOf(values, KEY_USER_DICT_AUTO_LEARN)?.let { config["auto_user_dict"] = it }
        boolOf(values, KEY_USER_DICT_PREFER_TOP)?.let { config["user_dict_prefer_top"] = it }
        boolOf(values, KEY_ENGLISH_PREDICTION)?.let { config["english_prediction"] = it }

        val android = LinkedHashMap<String, Any?>()
        intOf(values, KEY_KEY_HEIGHT)?.let { android["key_height"] = keyHeightName(it) }
        boolOf(values, KEY_VIBRATE)?.let { android["vibrate"] = it }
        intOf(values, KEY_THEME)?.let { config["theme"] = themeName(it) }
        intOf(values, KEY_FLICK_HINT)?.let { android["flick_hint"] = flickHintName(it) }
        intOf(values, KEY_FLICK_SENSITIVITY)?.let { android["flick_sensitivity"] = it }
        boolOf(values, KEY_NUMBER_ROW)?.let { android["number_row"] = it }
        boolOf(values, KEY_AUTO_CAPITALIZE)?.let { android["auto_capitalize"] = it }
        boolOf(values, KEY_DOUBLE_SPACE_PERIOD)?.let { android["double_space_period"] = it }
        boolOf(values, KEY_SPACE_SWIPE_CURSOR)?.let { android["space_swipe_cursor"] = it }
        boolOf(values, KEY_DELETE_SWIPE_WORD)?.let { android["delete_swipe_word"] = it }
        boolOf(values, KEY_ALPHABET_TOOLBAR)?.let { android["alphabet_toolbar"] = it }
        boolOf(values, KEY_AUTO_SWITCH_INPUT_TYPE)?.let { android["auto_switch_input_type"] = it }
        intOf(values, KEY_ALPHABET_LAYOUT)?.let {
            android["alphabet_layout"] = alphabetLayoutName(it)
        }
        boolOf(values, KEY_ONBOARDING_COMPLETED)?.let { android["onboarding_completed"] = it }
        values[KEY_LAST_NOTIFIED_TAG]?.let { android["last_notified_tag"] = it.toString() }
        longOf(values, KEY_LAST_UPDATE_CHECK_MS)?.let { android["last_update_check_ms"] = it }

        if (android.isNotEmpty()) config["android"] = android
        return config
    }

    /** キーの高さ: `0 -> small` / `1 -> medium` / `2 -> large`。 */
    fun keyHeightName(index: Int): String = when (index) {
        0 -> "small"
        1 -> "medium"
        else -> "large"
    }

    /** テーマ: `0 -> system` / `1 -> light` / `2 -> dark`。 */
    fun themeName(index: Int): String = when (index) {
        1 -> "light"
        2 -> "dark"
        else -> "system"
    }

    /** フリックガイド: `0 -> normal` / `1 -> small` / `2 -> hidden`。 */
    fun flickHintName(index: Int): String = when (index) {
        0 -> "normal"
        1 -> "small"
        else -> "hidden"
    }

    /** 英字配列: `0 -> qwerty` / `1 -> twelve_key` / `2 -> dvorak`。 */
    fun alphabetLayoutName(index: Int): String = when (index) {
        1 -> "twelve_key"
        2 -> "dvorak"
        else -> "qwerty"
    }

    // ---- 型つき読み取り（無い・型違いは null） ----

    private fun boolOf(values: Map<String, *>, key: String): Boolean? = values[key] as? Boolean

    private fun intOf(values: Map<String, *>, key: String): Int? =
        (values[key] as? Number)?.toInt()

    private fun longOf(values: Map<String, *>, key: String): Long? =
        (values[key] as? Number)?.toLong()

    private const val DEFAULT_LIVE_DELAY = 500
}
