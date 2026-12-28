package com.nayuta.ime.settings

import com.nayuta.ime.update.UpdateManager

/**
 * 設定画面の階層。
 *
 * トップ（[HOME]）に 3 つのセクションカード（「入力とキーボード」「辞書と学習」
 * 「ツール・アプリ情報」）を並べ、それぞれの詳細画面へ進む構成。
 * 6 つのカテゴリ画面は Rust の `SettingsCatalog::categories(Platform::Android)`
 * と 1:1 で対応する（`docs/rust-unification.md` §5.4）。これとは別に、
 * カテゴリ画面から遷移するサブ画面（[ENGLISH_WORDS] / [USER_DICT_MANAGER] /
 * [SYSTEM_DETAILS]）を持つ。画面そのものの組み立ては
 * [com.nayuta.ime.SettingsActivity] が行い、ここは「どの画面がどれで、
 * タイトルは何か・親画面は何か」という純粋な対応表だけを持つ。
 *
 * ここは Android の API を触らないので、Robolectric 無しの JVM 単体テストで検証できる。
 * カタログの ID・日本語タイトルとの一致は `SettingsCatalogTest`（Robolectric）が見る。
 */
enum class SettingsScreen {
    /** トップ画面（戻る矢印なし）。 */
    HOME,

    /** 変換・AI補正（カタログ `conversion`）。 */
    CONVERSION,

    /** 英字入力補助（カタログ `english`）。 */
    ENGLISH,

    /** キーボード・外観（カタログ `keyboard`）。 */
    KEYBOARD,

    /** 辞書・パーソナライズ（カタログ `user_dict`）。 */
    USER_DICT,

    /** 試打スペース・チュートリアル（カタログ `playground`）。 */
    PLAYGROUND,

    /** アプリ情報・アップデート（カタログ `status`）。 */
    STATUS,

    /** カスタム英単語リスト（[ENGLISH] から遷移するサブ画面）。 */
    ENGLISH_WORDS,

    /** ユーザー辞書の管理（[USER_DICT] から遷移するサブ画面）。 */
    USER_DICT_MANAGER,

    /** システム詳細・プライバシー（[STATUS] から遷移するサブ画面）。 */
    SYSTEM_DETAILS,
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

    /**
     * 画面のツールバータイトル。
     *
     * 6 カテゴリ画面は Rust カタログのカテゴリ名と一致させる（`SettingsCatalogTest` が
     * この一致を検証している）。トップとサブ画面はこの対応表の独自タイトルを使う。
     * トップ画面のカテゴリ行に並べる表示名は [homeTitleOf] を使う。
     */
    fun titleOf(screen: SettingsScreen): String = when (screen) {
        SettingsScreen.HOME -> HOME_TITLE
        SettingsScreen.CONVERSION -> "変換・学習"
        SettingsScreen.ENGLISH -> "英字入力"
        SettingsScreen.KEYBOARD -> "キーボード・操作"
        SettingsScreen.USER_DICT -> "ユーザー辞書"
        SettingsScreen.PLAYGROUND -> "試打スペース"
        SettingsScreen.STATUS -> "ステータス・アップデート"
        SettingsScreen.ENGLISH_WORDS -> "カスタム英単語リスト"
        SettingsScreen.USER_DICT_MANAGER -> "ユーザー辞書"
        SettingsScreen.SYSTEM_DETAILS -> "システム詳細・プライバシー"
    }

    /**
     * トップ画面のカテゴリ行に表示するタイトル。
     *
     * カタログのカテゴリ名（[titleOf]）とは別に、整理後の画面構成に合わせた
     * わかりやすい名前をここで持つ。ツールバーのタイトルはカタログ側が正なので、
     * ホームの行とツールバーで名前が異なってもよい。
     */
    fun homeTitleOf(screen: SettingsScreen): String = when (screen) {
        SettingsScreen.CONVERSION -> "変換・AI補正"
        SettingsScreen.ENGLISH -> "英字入力補助"
        SettingsScreen.KEYBOARD -> "キーボード・外観"
        SettingsScreen.USER_DICT -> "辞書・パーソナライズ"
        SettingsScreen.PLAYGROUND -> "試打スペース・チュートリアル"
        SettingsScreen.STATUS -> "アプリ情報・アップデート"
        else -> titleOf(screen)
    }

    /**
     * Rust カタログのカテゴリ ID（トップ画面は null）。
     *
     * 各画面はこの ID でカタログを引き、項目のタイトル・説明・選択肢を描く。
     * サブ画面は親カテゴリの ID を返す（例: [SettingsScreen.ENGLISH_WORDS] は
     * `english`）ので、サブ画面でも `catalog.item(categoryId, itemId)` がそのまま使える。
     */
    fun categoryIdOf(screen: SettingsScreen): String? = when (screen) {
        SettingsScreen.HOME -> null
        SettingsScreen.CONVERSION -> CATEGORY_CONVERSION
        SettingsScreen.ENGLISH -> CATEGORY_ENGLISH
        SettingsScreen.KEYBOARD -> CATEGORY_KEYBOARD
        SettingsScreen.USER_DICT -> CATEGORY_USER_DICT
        SettingsScreen.PLAYGROUND -> CATEGORY_PLAYGROUND
        SettingsScreen.STATUS -> CATEGORY_STATUS
        SettingsScreen.ENGLISH_WORDS -> CATEGORY_ENGLISH
        SettingsScreen.USER_DICT_MANAGER -> CATEGORY_USER_DICT
        SettingsScreen.SYSTEM_DETAILS -> CATEGORY_STATUS
    }

    /**
     * トップ画面に並べる 6 カテゴリ（Rust カタログの並び順）。
     *
     * `SettingsCatalogTest` がこの一覧とカタログの一致を検証する。
     * サブ画面はここには含めない（カタログのカテゴリとは 1:1 で対応しないため）。
     */
    val CATEGORY_SCREENS = listOf(
        SettingsScreen.CONVERSION,
        SettingsScreen.ENGLISH,
        SettingsScreen.KEYBOARD,
        SettingsScreen.USER_DICT,
        SettingsScreen.PLAYGROUND,
        SettingsScreen.STATUS,
    )

    /**
     * トップ画面のセクション（見出しと、そこに並べる画面）。
     *
     * ゴチャつきを減らすため、6 カテゴリを 3 つのカードにグループ化する。
     */
    val HOME_SECTIONS: List<Pair<String, List<SettingsScreen>>> = listOf(
        "入力とキーボード" to listOf(
            SettingsScreen.KEYBOARD,
            SettingsScreen.CONVERSION,
            SettingsScreen.ENGLISH,
        ),
        "辞書と学習" to listOf(
            SettingsScreen.USER_DICT,
        ),
        "ツール・アプリ情報" to listOf(
            SettingsScreen.PLAYGROUND,
            SettingsScreen.STATUS,
        ),
    )

    /**
     * 戻る矢印・システムバックで戻る先。
     *
     * サブ画面は直前の親画面へ、カテゴリ画面はトップへ戻る。
     * トップ画面は戻り先を持たない（null を返すと通常の終了動作になる）。
     */
    fun parentOf(screen: SettingsScreen): SettingsScreen? = when (screen) {
        SettingsScreen.HOME -> null
        SettingsScreen.ENGLISH_WORDS -> SettingsScreen.ENGLISH
        SettingsScreen.USER_DICT_MANAGER -> SettingsScreen.USER_DICT
        SettingsScreen.SYSTEM_DETAILS -> SettingsScreen.STATUS
        else -> SettingsScreen.HOME
    }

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

    /** 例: 「予測候補オン ・ カスタム 12語」 */
    fun englishSummary(englishPrediction: Boolean, customWordCount: Int): String =
        "予測候補${onOff(englishPrediction)} ・ カスタム $customWordCount 語"

    /** 例: 「フリック / QWERTY ・ 高さ 大 ・ システム」 */
    fun keyboardSummary(
        kanaLayoutMode: Int,
        alphabetLayoutMode: Int,
        keyHeightIndex: Int,
        themeMode: Int,
    ): String {
        val kana = KANA_LAYOUT_SUMMARY_LABELS[kanaLayoutMode.coerceIn(0, KANA_LAYOUT_SUMMARY_LABELS.size - 1)]
        val alphabet =
            ALPHABET_LAYOUT_LABELS[alphabetLayoutMode.coerceIn(0, ALPHABET_LAYOUT_LABELS.size - 1)]
        val height = KEY_HEIGHT_LABELS[keyHeightIndex.coerceIn(0, KEY_HEIGHT_LABELS.size - 1)]
        val theme = THEME_LABELS[themeMode.coerceIn(0, THEME_LABELS.size - 1)]
        return "$kana / $alphabet ・ 高さ $height ・ $theme"
    }

    /** 例: 「ユーザー辞書 12 語 ・ 学習 34 回」 */
    fun userDictSummary(userDictSize: Int, learnerUpdates: Int): String =
        "ユーザー辞書 $userDictSize 語 ・ 学習 $learnerUpdates 回"

    /** 例: 「その場で試打 ・ 初回ガイド」 */
    fun playgroundSummary(): String = "その場で試打 ・ 初回ガイド"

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

    /**
     * 片手モードの選択肢。
     *
     * 保存値は [com.nayuta.ime.keyboard.OneHandSide] の ordinal なので、並び順を変えてはいけない。
     */
    val ONE_HAND_LABELS = listOf("オフ", "右寄せ（右手）", "左寄せ（左手）")

    /** 外観。 */
    val THEME_LABELS = listOf("システム", "ライト", "ダーク")

    /** 英字キーボードの配列（保存値の並び。0=QWERTY / 1=12キー / 2=Dvorak）。 */
    val ALPHABET_LAYOUT_LABELS = listOf("QWERTY", "12キー", "Dvorak")

    /** かな入力の配列（サマリ用の短いラベル。保存値の並び。0=フリック / 1=QWERTY / 2=Dvorak）。 */
    val KANA_LAYOUT_SUMMARY_LABELS = listOf("フリック", "QWERTY", "Dvorak")

    /** ライブ変換の待ち時間（0 はオフ）。画面の値表示にも使う。 */
    fun liveDelayLabel(ms: Int): String = when (ms) {
        0 -> "オフ"
        1000 -> "1秒"
        else -> "${ms}ms"
    }

    private fun onOff(value: Boolean): String = if (value) "オン" else "オフ"

    private fun present(value: Boolean): String = if (value) "あり" else "なし"
}
