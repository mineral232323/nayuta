package com.nayuta.ime.rust

/**
 * 設定カタログの同梱フォールバック。
 *
 * 設定画面の正は Rust の `SettingsCatalog::categories(Platform::Android)`
 * （`crates/nayuta-proto/src/catalog.rs`、`docs/rust-unification.md` §5.4 の 6 カテゴリ）で、
 * ここはその**写し**でしかない。用途は 2 つ。
 *
 * 1. `libnayuta_android.so` が無い環境（ホスト JVM / Robolectric）でも、
 *    `InMemoryBackend` が 6 カテゴリのカタログを返せるようにする
 *    （これで `.so` 無しの単体テストでもカタログ駆動の描画が通る）。
 * 2. ネイティブが空の JSON を返したときの [NayutaRustBridge.settingsCatalog] の受け皿。
 *
 * **カテゴリ ID・日本語タイトル・項目 ID・選択肢の value は `catalog.rs` と一致させること。**
 * ずれると Desktop と同じ `config.toml` を共有できなくなる。並びが一致していることは
 * `SettingsCatalogTest` が見ている。
 *
 * 文言の追加・変更は `catalog.rs` 側を直し、そのあとここへ反映する（逆向きはしない）。
 */
internal object SettingsCatalogFallback {

    /** 両方のプラットフォームに出す項目。 */
    private const val SCOPE_COMMON = "common"

    /** Android だけに出す項目。 */
    private const val SCOPE_ANDROID = "android"

    /** Desktop だけに出す項目。 */
    private const val SCOPE_DESKTOP = "desktop"

    /** カテゴリ ID（表示順は [all] の並び）。 */
    const val CATEGORY_CONVERSION = "conversion"
    const val CATEGORY_ENGLISH = "english"
    const val CATEGORY_KEYBOARD = "keyboard"
    const val CATEGORY_USER_DICT = "user_dict"
    const val CATEGORY_PLAYGROUND = "playground"
    const val CATEGORY_STATUS = "status"

    /**
     * `platform`（`android` / `desktop`）向けの 6 カテゴリ。
     *
     * カテゴリ自体は常に 6 個返り、対象外プラットフォームの項目だけが落ちる
     * （Rust の `SettingsCatalog::categories` と同じ規則）。
     */
    fun categories(platform: String): List<Map<String, Any?>> {
        val scope = if (platform.trim().equals(SCOPE_DESKTOP, ignoreCase = true)) {
            SCOPE_DESKTOP
        } else {
            SCOPE_ANDROID
        }
        return all().map { category ->
            @Suppress("UNCHECKED_CAST")
            val items = category["items"] as List<Map<String, Any?>>
            LinkedHashMap(category).apply {
                put("items", items.filter { it["scope"] == SCOPE_COMMON || it["scope"] == scope })
            }
        }
    }

    /** `platform` 向けのカタログ JSON。 */
    fun json(platform: String): String = MiniJson.write(categories(platform))

    // ------------------------------------------------------------------
    // 6 カテゴリ（`catalog.rs` の `all_categories` の写し）
    // ------------------------------------------------------------------

    private fun all(): List<Map<String, Any?>> = listOf(
        category(
            CATEGORY_CONVERSION,
            "変換・学習",
            "変換のタイミングと、変換結果の学習の扱いを決めます。",
            listOf(
                toggle(
                    "live_conversion",
                    "ライブ変換",
                    "入力が落ち着いたら自動で変換します。",
                    SCOPE_COMMON,
                    "live_conversion",
                ),
                slider(
                    "live_conversion_ms",
                    "ライブ変換の待機時間",
                    "ライブ変換が走るまでの無入力時間（ミリ秒）。",
                    0,
                    5_000,
                    50,
                    SCOPE_COMMON,
                    "live_conversion_ms",
                ),
                toggle(
                    "ambiguous_focus",
                    "曖昧語を自動で選択",
                    "変換開始時に、誤変換の可能性が高い文節を自動で選択します。",
                    SCOPE_COMMON,
                    "ambiguous_focus",
                ),
                toggle(
                    "live_ambiguous_candidates",
                    "ライブ変換時に曖昧語の候補を表示",
                    "ライブ変換の直後、曖昧な文節の候補一覧を開きます。",
                    SCOPE_COMMON,
                    "live_ambiguous_candidates",
                ),
                toggle(
                    "surface_refiner",
                    "表記文の補正",
                    "文脈から表記を補正する Stage 2 モデルを使います。",
                    SCOPE_COMMON,
                    "surface_refiner",
                ),
                toggle(
                    "english_conversion",
                    "カタカナ語の英語変換",
                    "カタカナの読みに対して英単語の表記も候補に出します。",
                    SCOPE_COMMON,
                    "english_conversion",
                ),
                toggle(
                    "auto_user_dict",
                    "修正した語を自動で辞書に登録",
                    "候補を手で選び直した語を、確定時にユーザー辞書へ自動登録します。",
                    SCOPE_COMMON,
                    "auto_user_dict",
                ),
                toggle(
                    "user_dict_prefer_top",
                    "登録語を先頭に固定",
                    "オン: すべての登録語を最優先します。オフ: 固有名詞・人名・地名だけを先頭に固定し、" +
                        "名詞・その他は文脈で並べ替えます。",
                    SCOPE_COMMON,
                    "user_dict_prefer_top",
                ),
                toggle(
                    "online_learning",
                    "自動パーソナライズ学習",
                    "確定した選択を学習して候補順に反映します。",
                    SCOPE_COMMON,
                    "online_learning",
                ),
                action(
                    "learning_export",
                    "学習データを書き出す",
                    "学習した選択履歴を JSON で保存します。",
                    SCOPE_COMMON,
                ),
                action(
                    "learning_reset",
                    "学習データをリセット",
                    "学習した選択履歴を消して初期状態に戻します。",
                    SCOPE_COMMON,
                ),
                slider(
                    "intra_threads",
                    "推論スレッド数",
                    "モデル推論に使うスレッド数。デーモンの再起動で反映されます。",
                    1,
                    32,
                    1,
                    SCOPE_DESKTOP,
                    "intra_threads",
                ),
            ),
        ),
        category(
            CATEGORY_ENGLISH,
            "英字入力",
            "英単語の予測・補完と、英字キーボードの挙動を決めます。",
            listOf(
                toggle(
                    "english_prediction",
                    "英単語予測・スペル補完",
                    "英字入力中に入力済みの綴りから候補を出します。",
                    SCOPE_COMMON,
                    "english_prediction",
                ),
                multiline(
                    "english_words",
                    "カスタム英単語リスト",
                    "1 行 1 語で追加します（en_words.txt）。",
                    SCOPE_COMMON,
                ),
                toggle(
                    "shift_latin",
                    "Shift + 英字で英字入力",
                    "Shift を押しながら英字を打つと、一時的に英字入力へ切り替えます。",
                    SCOPE_DESKTOP,
                    "shift_latin",
                ),
                choice(
                    "auto_english",
                    "小文字の英単語を自動で英語入力",
                    "日本語入力中に小文字の英単語を打ったときの挙動。",
                    listOf(
                        "auto" to "そのまま英語で確定",
                        "candidates" to "変換候補に混ぜる",
                        "off" to "何もしない",
                    ),
                    SCOPE_DESKTOP,
                    "auto_english",
                ),
                toggle(
                    "auto_return_to_japanese",
                    "英単語の確定後に日本語へ戻す",
                    "自動で切り替えた英単語を確定したら、続けて日本語を打てるようにします。",
                    SCOPE_DESKTOP,
                    "auto_return_to_japanese",
                ),
                choice(
                    "alphabet_layout",
                    "英字配列",
                    "英字キーボードの配列。",
                    listOf("qwerty" to "QWERTY", "dvorak" to "Dvorak", "twelve_key" to "12 キー"),
                    SCOPE_ANDROID,
                    "android.alphabet_layout",
                ),
                toggle(
                    "number_row",
                    "数字行を表示",
                    "キーボードの最上段に数字キーを並べます。",
                    SCOPE_ANDROID,
                    "android.number_row",
                ),
                toggle(
                    "auto_capitalize",
                    "自動で先頭を大文字に",
                    "文の先頭を自動で大文字にします。",
                    SCOPE_ANDROID,
                    "android.auto_capitalize",
                ),
                toggle(
                    "double_space_period",
                    "スペース 2 回でピリオド",
                    "スペースを続けて 2 回押すと「. 」を入力します。",
                    SCOPE_ANDROID,
                    "android.double_space_period",
                ),
                toggle(
                    "alphabet_toolbar",
                    "上部に記号バーを表示",
                    "英字キーボードの上に記号キーの帯を出します。",
                    SCOPE_ANDROID,
                    "android.alphabet_toolbar",
                ),
            ),
        ),
        category(
            CATEGORY_KEYBOARD,
            "キーボード・操作",
            "キーの大きさ・操作・外観と、キー割り当てを決めます。",
            listOf(
                choice(
                    "kana_layout",
                    "かな入力の配列",
                    "日本語入力のキー配列。QWERTY / Dvorak はローマ字でかなを打ちます（k a → か）。",
                    listOf("flick" to "フリック", "qwerty" to "QWERTY", "dvorak" to "Dvorak"),
                    SCOPE_ANDROID,
                    "android.kana_layout",
                ),
                toggle(
                    "floating_kana_flick",
                    "フローティング時はかなをフリック",
                    "フローティング表示のかな入力を 12 キーフリックにします。オフやドッキング時は「かな入力の配列」の設定に従います。",
                    SCOPE_ANDROID,
                    "android.floating_kana_flick",
                ),
                choice(
                    "key_height",
                    "キーの高さ",
                    "キー 1 段の高さ。",
                    listOf(
                        "small" to "小（44dp）",
                        "medium" to "中（50dp）",
                        "large" to "大（58dp）",
                    ),
                    SCOPE_ANDROID,
                    "android.key_height",
                ),
                slider(
                    "flick_sensitivity",
                    "フリックの感度",
                    "値が大きいほど、短い指の移動でフリックと判定します。",
                    0,
                    4,
                    1,
                    SCOPE_ANDROID,
                    "android.flick_sensitivity",
                ),
                choice(
                    "flick_hint",
                    "フリックガイド",
                    "キーに表示する方向ガイドの大きさ。",
                    listOf("normal" to "通常", "small" to "小さく", "hidden" to "表示しない"),
                    SCOPE_ANDROID,
                    "android.flick_hint",
                ),
                toggle(
                    "vibrate",
                    "キー押下で振動",
                    "キーを押したときに短く振動します。",
                    SCOPE_ANDROID,
                    "android.vibrate",
                ),
                toggle(
                    "space_swipe_cursor",
                    "スペースのスワイプでカーソル移動",
                    "スペースキーを左右に払うとカーソルを動かします。",
                    SCOPE_ANDROID,
                    "android.space_swipe_cursor",
                ),
                toggle(
                    "delete_swipe_word",
                    "削除キーのスワイプで単語削除",
                    "削除キーを左に払うと直前の単語をまとめて消します。",
                    SCOPE_ANDROID,
                    "android.delete_swipe_word",
                ),
                toggle(
                    "auto_switch_input_type",
                    "入力欄に応じて自動で切り替え",
                    "URL・メール・数値・パスワードの入力欄では英数字入力へ切り替えます。",
                    SCOPE_ANDROID,
                    "android.auto_switch_input_type",
                ),
                choice(
                    "theme",
                    "外観テーマ",
                    "設定画面とキーボードの配色。",
                    listOf(
                        "system" to "端末の設定に合わせる",
                        "light" to "明るい",
                        "dark" to "暗い",
                    ),
                    SCOPE_COMMON,
                    "theme",
                ),
                action(
                    "keymap",
                    "モード切替キーの割り当て",
                    "半角/全角・英数・かなの切り替えキーを編集します。",
                    SCOPE_DESKTOP,
                ),
                text(
                    "exclusions",
                    "除外アプリ",
                    "1 行 1 件で登録します。名前はプロセス名、パスは末尾一致、`*` だけがワイルドカードです。",
                    SCOPE_DESKTOP,
                    "exclusions.apps",
                ),
            ),
        ),
        category(
            CATEGORY_USER_DICT,
            "ユーザー辞書",
            "読みと表記の組を登録して、変換で優先させます。",
            listOf(
                text(
                    "user_dict_search",
                    "絞り込み",
                    "読み・表記のどちらかで一覧を絞り込みます。",
                    SCOPE_COMMON,
                    null,
                ),
                choice(
                    "user_dict_pos",
                    "品詞",
                    "登録する語の品詞。名詞は TSV の 3 列目を省略します。",
                    listOf(
                        "proper" to "固有名詞",
                        "person" to "人名",
                        "place" to "地名",
                        "noun" to "名詞",
                        "other" to "その他",
                    ),
                    SCOPE_COMMON,
                    null,
                ),
                action(
                    "user_dict_add",
                    "新規登録",
                    "読み・表記・品詞を入力して登録します。",
                    SCOPE_COMMON,
                ),
                action(
                    "user_dict_export",
                    "TSV を書き出す",
                    "`読み\\t表記\\t品詞` の TSV を保存します（名詞は 3 列目を省略）。",
                    SCOPE_COMMON,
                ),
                action(
                    "user_dict_import",
                    "TSV を読み込む",
                    "TSV を読み込み、既存の登録語に追記します。",
                    SCOPE_COMMON,
                ),
                action(
                    "user_dict_clear",
                    "すべて削除",
                    "登録した語をすべて消します。",
                    SCOPE_COMMON,
                ),
            ),
        ),
        category(
            CATEGORY_PLAYGROUND,
            "試打スペース",
            "設定を変えた結果をその場で確かめられます。",
            listOf(
                multiline(
                    "playground_input",
                    "試打入力欄",
                    "ここに入力した内容は保存されません。",
                    SCOPE_COMMON,
                ),
                action(
                    "playground_clear",
                    "入力を消す",
                    "試打スペースの内容だけを消します。",
                    SCOPE_COMMON,
                ),
            ),
        ),
        category(
            CATEGORY_STATUS,
            "ステータス・アップデート",
            "エンジンの状態とバージョンを確認し、更新を確認します。",
            listOf(
                info(
                    "engine_status",
                    "エンジンの状態",
                    "Ready / Degraded（ONNX 無し）/ Loading / Failed。",
                    SCOPE_COMMON,
                ),
                info(
                    "loaded_models",
                    "読み込み済みのモデル",
                    "辞書・境界モデル・表記補正モデルの読み込み状況。",
                    SCOPE_COMMON,
                ),
                info(
                    "user_dict_entries",
                    "辞書語数",
                    "ユーザー辞書に登録されている語数。",
                    SCOPE_COMMON,
                ),
                info(
                    "version",
                    "現在のバージョン",
                    "実行中の Nayuta のバージョン。",
                    SCOPE_COMMON,
                ),
                toggle(
                    "auto_update_check",
                    "起動時に更新を確認",
                    "設定画面を開いたときに新しいリリースを確認します。",
                    SCOPE_COMMON,
                    "auto_update_check",
                ),
                toggle(
                    "include_prereleases",
                    "プレリリースも対象にする",
                    "`-pre` 付きのリリースも更新候補に含めます。",
                    SCOPE_COMMON,
                    "include_prereleases",
                ),
                action(
                    "check_update_now",
                    "今すぐ確認",
                    "最新リリースをすぐに確認します。",
                    SCOPE_COMMON,
                ),
                action(
                    "release_notes",
                    "リリースノート",
                    "Desktop はアプリ内で表示、Android は Releases ページを開きます。",
                    SCOPE_COMMON,
                ),
            ),
        ),
    )

    // ------------------------------------------------------------------
    // 組み立て
    // ------------------------------------------------------------------

    private fun category(
        id: String,
        title: String,
        description: String,
        items: List<Map<String, Any?>>,
    ): Map<String, Any?> = mapOf(
        "id" to id,
        "title" to title,
        "description" to description,
        "items" to items,
    )

    private fun item(
        id: String,
        title: String,
        description: String,
        control: Any?,
        scope: String,
        configKey: String?,
    ): Map<String, Any?> = mapOf(
        "id" to id,
        "title" to title,
        "description" to description,
        "control" to control,
        "scope" to scope,
        "config_key" to configKey,
    )

    /** ON / OFF 項目。 */
    private fun toggle(
        id: String,
        title: String,
        description: String,
        scope: String,
        configKey: String?,
    ): Map<String, Any?> = item(id, title, description, "Toggle", scope, configKey)

    /** 択一項目。 */
    private fun choice(
        id: String,
        title: String,
        description: String,
        options: List<Pair<String, String>>,
        scope: String,
        configKey: String?,
    ): Map<String, Any?> = item(
        id,
        title,
        description,
        mapOf(
            "Choice" to mapOf(
                "options" to options.map { (value, label) ->
                    mapOf<String, Any?>("value" to value, "label" to label)
                },
            ),
        ),
        scope,
        configKey,
    )

    /** 段階スライダー。 */
    private fun slider(
        id: String,
        title: String,
        description: String,
        min: Int,
        max: Int,
        step: Int,
        scope: String,
        configKey: String?,
    ): Map<String, Any?> = item(
        id,
        title,
        description,
        mapOf("Slider" to mapOf<String, Any?>("min" to min, "max" to max, "step" to step)),
        scope,
        configKey,
    )

    /** 複数行テキスト。 */
    private fun multiline(
        id: String,
        title: String,
        description: String,
        scope: String,
    ): Map<String, Any?> = item(id, title, description, "MultilineText", scope, null)

    /** 単一行テキスト。 */
    private fun text(
        id: String,
        title: String,
        description: String,
        scope: String,
        configKey: String?,
    ): Map<String, Any?> = item(id, title, description, "Text", scope, configKey)

    /** ボタン。 */
    private fun action(
        id: String,
        title: String,
        description: String,
        scope: String,
    ): Map<String, Any?> = item(id, title, description, "Action", scope, null)

    /** 表示のみ。 */
    private fun info(
        id: String,
        title: String,
        description: String,
        scope: String,
    ): Map<String, Any?> = item(id, title, description, "Info", scope, null)
}
