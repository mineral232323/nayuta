package com.nayuta.ime.settings

import com.nayuta.ime.update.UpdateManager

/**
 * 設定画面の階層。
 *
 * トップ（[HOME]）に 6 つのカテゴリを並べ、それぞれの詳細画面へ進む 2 階層構成。
 * 画面そのものの組み立ては [com.nayuta.ime.SettingsActivity] が行い、ここは
 * 「どの画面がどれで、タイトルは何か」という純粋な対応表だけを持つ。
 */
enum class SettingsScreen {
    /** トップ画面（戻る矢印なし）。 */
    HOME,

    /** 変換・AI。 */
    CONVERSION,

    /** キーボード・見た目。 */
    KEYBOARD,

    /** 英字入力。 */
    ALPHABET,

    /** 辞書・学習データ。 */
    DATA,

    /** アップデート。 */
    UPDATE,

    /** アプリ情報・ツール。 */
    ABOUT,
}

/**
 * 画面遷移・タイトル・トップ画面のサマリ文を組み立てる純関数群。
 *
 * Android の API を触らないので、Robolectric 無しの JVM 単体テストで検証できる。
 * （[UpdateManager.UpdateState] は値クラスとしてのみ参照する）
 */
object SettingsNavigation {

    /** 画面回転で現在の画面を復元するときの Bundle キー。 */
    const val STATE_SCREEN = "com.nayuta.ime.state.SETTINGS_SCREEN"

    /** トップ画面のタイトル。 */
    private const val HOME_TITLE = "Nayuta 設定"

    /** 画面のツールバータイトル。 */
    fun titleOf(screen: SettingsScreen): String = when (screen) {
        SettingsScreen.HOME -> HOME_TITLE
        SettingsScreen.CONVERSION -> "変換・AI"
        SettingsScreen.KEYBOARD -> "キーボード・見た目"
        SettingsScreen.ALPHABET -> "英字入力"
        SettingsScreen.DATA -> "辞書・学習データ"
        SettingsScreen.UPDATE -> "アップデート"
        SettingsScreen.ABOUT -> "アプリ情報・ツール"
    }

    /** 戻る矢印で戻る先。トップ画面は戻り先を持たない。 */
    fun parentOf(screen: SettingsScreen): SettingsScreen? =
        if (screen == SettingsScreen.HOME) null else SettingsScreen.HOME

    /** 保存された名前から画面を復元する。null や不正値は [SettingsScreen.HOME]。 */
    fun screenAt(name: String?): SettingsScreen =
        SettingsScreen.entries.firstOrNull { it.name == name } ?: SettingsScreen.HOME

    /**
     * 起動直後に表示する画面を決める。
     *
     * アップデート通知からの起動は、回転復元より優先してアップデート詳細を開く
     * （通知タップの意図は「更新内容を見せたい」なので）。
     */
    fun initialScreen(openUpdateIntent: Boolean, savedScreenName: String?): SettingsScreen = when {
        openUpdateIntent -> SettingsScreen.UPDATE
        else -> screenAt(savedScreenName)
    }

    // ------------------------------------------------------------------
    // トップ画面のサマリ（現在の設定値を 1 行で表す）
    // ------------------------------------------------------------------

    /** 例: 「ライブ変換 500ms ・ AI補正オン」 */
    fun conversionSummary(liveDelayMs: Int, surfaceRerank: Boolean): String =
        "ライブ変換 ${liveDelayLabel(liveDelayMs)} ・ AI補正${onOff(surfaceRerank)}"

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

    /** 例: 「QWERTY ・ 予測候補オン」 */
    fun alphabetSummary(alphabetLayoutMode: Int, englishPrediction: Boolean): String =
        "${ALPHABET_LAYOUT_LABELS[alphabetLayoutMode.coerceIn(
            0,
            ALPHABET_LAYOUT_LABELS.size - 1,
        )]} ・ 予測候補${onOff(englishPrediction)}"

    /** 例: 「ユーザー辞書 12 語 ・ 学習 34 回」 */
    fun dataSummary(userDictSize: Int, learnerUpdates: Int): String =
        "ユーザー辞書 $userDictSize 語 ・ 学習 $learnerUpdates 回"

    /** 例: 「v0.2.18 ・ 最新です」「v0.2.19 が利用可能」 */
    fun updateSummary(versionName: String, state: UpdateManager.UpdateState): String {
        val current = "v$versionName"
        return when (state) {
            is UpdateManager.UpdateState.Idle -> "$current ・ 未確認"
            is UpdateManager.UpdateState.Checking -> "$current ・ 確認中…"
            is UpdateManager.UpdateState.UpToDate -> "$current ・ 最新です"
            is UpdateManager.UpdateState.Available -> "${state.release.tagName} が利用可能"
            is UpdateManager.UpdateState.Downloading ->
                "${state.release.tagName} をダウンロード中…"
            is UpdateManager.UpdateState.Verifying -> "${state.release.tagName} を検証中…"
            is UpdateManager.UpdateState.ReadyToInstall ->
                "${state.release.tagName} の準備ができました"
            is UpdateManager.UpdateState.Error -> "$current ・ 更新確認に失敗"
        }
    }

    /**
     * トップ画面のアップデート案内バナーの文言。
     * バナーを出すべき状態（入手可能・ダウンロード中・インストール準備完了）だけ
     * 非 null を返し、それ以外は null（バナーは非表示）。
     */
    fun updateBannerText(state: UpdateManager.UpdateState): String? = when (state) {
        is UpdateManager.UpdateState.Available ->
            "新しいバージョン ${state.release.tagName} が利用可能です"
        is UpdateManager.UpdateState.Downloading -> "ダウンロード中…"
        is UpdateManager.UpdateState.ReadyToInstall -> "インストールの準備ができました"
        else -> null
    }

    /** 例: 「テスト入力 ・ チュートリアル ・ v0.2.18」 */
    fun aboutSummary(versionName: String): String =
        "テスト入力 ・ チュートリアル ・ v$versionName"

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

    /** ライブ変換の待ち時間（0 はオフ）。 */
    private fun liveDelayLabel(ms: Int): String = when (ms) {
        0 -> "オフ"
        1000 -> "1秒"
        else -> "${ms}ms"
    }

    private fun onOff(value: Boolean): String = if (value) "オン" else "オフ"
}
