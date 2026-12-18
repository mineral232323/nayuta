package com.nayuta.ime.settings

import com.nayuta.ime.update.UpdateManager

/**
 * 設定画面の階層。
 *
 * トップ（[HOME]）に 6 つのカテゴリを並べ、それぞれの詳細画面へ進む 2 階層構成。
 * 6 カテゴリは Rust の `SettingsCatalog::categories(Platform::Android)` と 1:1 で対応する
 * （`docs/rust-unification.md` §5.4）。画面そのものの組み立ては
 * [com.nayuta.ime.SettingsActivity] が行い、ここは「どの画面がどれで、タイトルは何か」
 * という純粋な対応表だけを持つ。
 *
 * ここは Android の API を触らないので、Robolectric 無しの JVM 単体テストで検証できる。
 * カタログの ID・日本語タイトルとの一致は `SettingsCatalogTest`（Robolectric）が見る。
 */
enum class SettingsScreen {
    /** トップ画面（戻る矢印なし）。 */
    HOME,

    /** 変換・学習（カタログ `conversion`）。 */
    CONVERSION,

    /** 英字入力（カタログ `english`）。 */
    ENGLISH,

    /** キーボード・操作（カタログ `keyboard`）。 */
    KEYBOARD,

    /** ユーザー辞書（カタログ `user_dict`）。 */
    USER_DICT,

    /** 試打スペース（カタログ `playground`）。 */
    PLAYGROUND,

    /** ステータス・アップデート（カタログ `status`）。 */
    STATUS,
}

/**
 * 画面遷移・タイトル・トップ画面のサマリ文を組み立てる純関数群。
 *
 * （[UpdateManager.UpdateState] は値クラスとしてのみ参照する）
 */
object SettingsNavigation {

    /** 画面回転で現在の画面を復元するときの Bundle キー。 */
    const val STATE_SCREEN = "com.nayuta.ime.state.SETTINGS_SCREEN"

    /** トップ画面のタイトル。 */
    private const val HOME_TITLE = "Nayuta 設定"

    // ---- Rust カタログのカテゴリ ID（`catalog.rs` の `CATEGORY_*`） ----

    /** 変換・学習。 */
    const val CATEGORY_CONVERSION = "conversion"

    /** 英字入力。 */
    const val CATEGORY_ENGLISH = "english"

    /** キーボード・操作。 */
    const val CATEGORY_KEYBOARD = "keyboard"

    /** ユーザー辞書。 */
    const val CATEGORY_USER_DICT = "user_dict"

    /** 試打スペース。 */
    const val CATEGORY_PLAYGROUND = "playground"

    /** ステータス・アップデート。 */
    const val CATEGORY_STATUS = "status"

    /** 画面のツールバータイトル。 */
    fun titleOf(screen: SettingsScreen): String = when (screen) {
        SettingsScreen.HOME -> HOME_TITLE
        SettingsScreen.CONVERSION -> "変換・学習"
        SettingsScreen.ENGLISH -> "英字入力"
        SettingsScreen.KEYBOARD -> "キーボード・操作"
        SettingsScreen.USER_DICT -> "ユーザー辞書"
        SettingsScreen.PLAYGROUND -> "試打スペース"
        SettingsScreen.STATUS -> "ステータス・アップデート"
    }

    /**
     * Rust カタログのカテゴリ ID（トップ画面は null）。
     *
     * 各画面はこの ID でカタログを引き、項目のタイトル・説明・選択肢を描く。
     */
    fun categoryIdOf(screen: SettingsScreen): String? = when (screen) {
        SettingsScreen.HOME -> null
        SettingsScreen.CONVERSION -> CATEGORY_CONVERSION
        SettingsScreen.ENGLISH -> CATEGORY_ENGLISH
        SettingsScreen.KEYBOARD -> CATEGORY_KEYBOARD
        SettingsScreen.USER_DICT -> CATEGORY_USER_DICT
        SettingsScreen.PLAYGROUND -> CATEGORY_PLAYGROUND
        SettingsScreen.STATUS -> CATEGORY_STATUS
    }

    /** トップ画面に並べる 6 カテゴリ（表示順）。 */
    val CATEGORY_SCREENS = listOf(
        SettingsScreen.CONVERSION,
        SettingsScreen.ENGLISH,
        SettingsScreen.KEYBOARD,
        SettingsScreen.USER_DICT,
        SettingsScreen.PLAYGROUND,
        SettingsScreen.STATUS,
    )

    /** 戻る矢印で戻る先。トップ画面は戻り先を持たない。 */
    fun parentOf(screen: SettingsScreen): SettingsScreen? =
        if (screen == SettingsScreen.HOME) null else SettingsScreen.HOME

    /** 保存された名前から画面を復元する。null や不正値は [SettingsScreen.HOME]。 */
    fun screenAt(name: String?): SettingsScreen =
        SettingsScreen.entries.firstOrNull { it.name == name } ?: SettingsScreen.HOME

    /**
     * 起動直後に表示する画面を決める。
     *
     * アップデート通知からの起動は、回転復元より優先してステータス画面を開く
     * （通知タップの意図は「更新内容を見せたい」なので）。
     */
    fun initialScreen(openUpdateIntent: Boolean, savedScreenName: String?): SettingsScreen = when {
        openUpdateIntent -> SettingsScreen.STATUS
        else -> screenAt(savedScreenName)
    }

    // ------------------------------------------------------------------
    // トップ画面のサマリ（現在の設定値を 1 行で表す）
    // ------------------------------------------------------------------

    /** 例: 「ライブ変換 500ms ・ AI補正オン」 */
    fun conversionSummary(liveDelayMs: Int, surfaceRerank: Boolean): String =
        "ライブ変換 ${liveDelayLabel(liveDelayMs)} ・ AI補正${onOff(surfaceRerank)}"

    /** 例: 「QWERTY ・ 予測候補オン」 */
    fun englishSummary(alphabetLayoutMode: Int, englishPrediction: Boolean): String =
        "${ALPHABET_LAYOUT_LABELS[alphabetLayoutMode.coerceIn(
            0,
            ALPHABET_LAYOUT_LABELS.size - 1,
        )]} ・ 予測候補${onOff(englishPrediction)}"

    /** 例: 「高さ 大 ・ 感度 標準 ・ システム」 */
    fun keyboardSummary(
        keyHeightIndex: Int,
        flickSensitivityIndex: Int,
        themeMode: Int,
    ): String {
        val height = KEY_HEIGHT_LABELS[keyHeightIndex.coerceIn(0, KEY_HEIGHT_LABELS.size - 1)]
        val sensitivity =
            FLICK_SENSITIVITY_LABELS[flickSensitivityIndex.coerceIn(
                0,
                FLICK_SENSITIVITY_LABELS.size - 1,
            )]
        val theme = THEME_LABELS[themeMode.coerceIn(0, THEME_LABELS.size - 1)]
        return "高さ $height ・ 感度 $sensitivity ・ $theme"
    }

    /** 例: 「ユーザー辞書 12 語 ・ 品詞つき」 */
    fun userDictSummary(userDictSize: Int): String = "ユーザー辞書 $userDictSize 語 ・ 品詞つき"

    /** 例: 「その場で試打 ・ チュートリアル」 */
    fun playgroundSummary(): String = "その場で試打 ・ チュートリアル"

    /** 例: 「v0.3.4 ・ 最新です」「v0.3.5 が利用可能」 */
    fun statusSummary(versionName: String, state: UpdateManager.UpdateState): String {
        val current = "v$versionName"
        return when (state) {
            is UpdateManager.UpdateState.Idle -> "$current ・ 未確認"
            is UpdateManager.UpdateState.Checking -> "$current ・ 確認中…"
            is UpdateManager.UpdateState.UpToDate -> "$current ・ 最新です"
            is UpdateManager.UpdateState.Available -> "${state.release.tagName} が利用可能"
            is UpdateManager.UpdateState.Error -> "$current ・ 更新確認に失敗"
        }
    }

    /**
     * トップ画面のアップデート案内バナーの文言。
     * 新しいバージョンがあるときだけ非 null を返し、それ以外は null（バナーは非表示）。
     */
    fun updateBannerText(state: UpdateManager.UpdateState): String? = when (state) {
        is UpdateManager.UpdateState.Available ->
            "新しいバージョン ${state.release.tagName} が利用可能です"
        else -> null
    }

    // ------------------------------------------------------------------
    // ステータス画面の表示文言（エンジンの状態）
    // ------------------------------------------------------------------

    /**
     * `nativeStatusJson` の `engine_status` を日本語にする。
     *
     * Rust は `loading` / `ready` / `degraded` / `failed` を返す
     * （ネイティブ未読込のメモリ内実装は `unavailable`）。
     */
    fun engineStatusLabel(engineStatus: String): String = when (engineStatus) {
        "ready" -> "Ready（変換できます）"
        "degraded" -> "Degraded（ONNX 無し・辞書のみ）"
        "loading" -> "Loading（モデルを読み込み中）"
        "failed" -> "Failed（エンジンを開けませんでした）"
        else -> "利用できません（ネイティブ未読込）"
    }

    /** 例: 「境界モデル あり ・ 表記補正 あり」 */
    fun loadedModelsLabel(hasScorer: Boolean, hasRefiner: Boolean): String =
        "境界モデル ${present(hasScorer)} ・ 表記補正 ${present(hasRefiner)}"

    // ------------------------------------------------------------------
    // サマリ用のラベル
    // ------------------------------------------------------------------

    /** キーの高さ（[com.nayuta.ime.NayutaSettings.keyHeightIndex] の並び順）。 */
    val KEY_HEIGHT_LABELS = listOf("小", "中", "大")

    /** フリック感度（0 が最も鈍い）。 */
    val FLICK_SENSITIVITY_LABELS =
        listOf("とても低い", "低い", "標準", "高い", "とても高い")

    /** 外観。 */
    val THEME_LABELS = listOf("システム", "ライト", "ダーク")

    /** 英字キーボードの配列（保存値の並び。0=QWERTY / 1=12キー / 2=Dvorak）。 */
    val ALPHABET_LAYOUT_LABELS = listOf("QWERTY", "12キー", "Dvorak")

    /** ライブ変換の待ち時間（0 はオフ）。画面の値表示にも使う。 */
    fun liveDelayLabel(ms: Int): String = when (ms) {
        0 -> "オフ"
        1000 -> "1秒"
        else -> "${ms}ms"
    }

    private fun onOff(value: Boolean): String = if (value) "オン" else "オフ"

    private fun present(value: Boolean): String = if (value) "あり" else "なし"
}
