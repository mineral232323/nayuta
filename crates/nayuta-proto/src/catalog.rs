//! 設定画面の宣言的カタログ。
//!
//! [`crate::config`] のスキーマは「値の置き場所」を決めるが、Android 設定画面（Kotlin /
//! Compose）と Desktop 設定 GUI（Tauri）は「どの項目を・どの順で・どんなコントロールで出すか」
//! も揃えたい。その構造を Rust 側の 1 箇所に宣言し、両プラットフォームは
//! [`SettingsCatalog::categories`] を描画するだけで済ませる。
//!
//! カテゴリ構成は `docs/rust-unification.md` §5.4 の 6 カテゴリに一致する。
//! 項目は [`PlatformScope`] で絞り込むので、Android には Android 固有の項目だけが、
//! Desktop には Desktop 固有の項目だけが出る。
//!
//! ```
//! use nayuta_proto::catalog::{Platform, SettingsCatalog};
//!
//! // Android 設定画面は、返ってきた 6 カテゴリをそのまま並べるだけでよい。
//! let categories = SettingsCatalog::categories(Platform::Android);
//! assert_eq!(categories.len(), 6);
//! for category in &categories {
//!     // `category.items` の `title` / `description` / `control` をそのまま描画する。
//!     assert!(!category.title.is_empty());
//! }
//! assert!(!categories[0].items.is_empty());
//! ```

use serde::{Deserialize, Serialize};

use crate::types::UserPos;

/// 設定画面を持つプラットフォーム。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    /// Linux / Windows / macOS のデスクトップ IME。
    #[default]
    Desktop,
    /// Android IME。
    Android,
}

/// 1 項目がどのプラットフォームに出るか。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlatformScope {
    /// 共通設定（両方に出す）。
    #[default]
    Common,
    /// Desktop だけに出す。
    Desktop,
    /// Android だけに出す。
    Android,
}

impl PlatformScope {
    /// `platform` の設定画面にこの項目を出すか。
    pub const fn matches(self, platform: Platform) -> bool {
        match self {
            PlatformScope::Common => true,
            PlatformScope::Desktop => matches!(platform, Platform::Desktop),
            PlatformScope::Android => matches!(platform, Platform::Android),
        }
    }
}

/// 択一項目の 1 選択肢。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingChoice {
    /// 保存される値（`config.toml` の正規文字列）。
    pub value: String,
    /// 画面に出す日本語ラベル。
    pub label: String,
}

impl SettingChoice {
    /// 値とラベルから作る。
    pub fn new(value: impl Into<String>, label: impl Into<String>) -> Self {
        SettingChoice {
            value: value.into(),
            label: label.into(),
        }
    }
}

/// 項目の入力 UI 種別。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SettingControl {
    /// ON / OFF スイッチ。
    Toggle,
    /// 択一（プルダウン / セグメント）。
    Choice {
        /// 選択肢（空にはならない）。
        options: Vec<SettingChoice>,
    },
    /// 段階スライダー。
    Slider {
        /// 最小値。
        min: i64,
        /// 最大値。
        max: i64,
        /// 刻み幅（1 以上）。
        step: i64,
    },
    /// 単一行テキスト。
    Text,
    /// 複数行テキスト（`en_words.txt` の編集など）。
    MultilineText,
    /// ボタン（「今すぐ確認」「TSV を書き出す」など）。
    Action,
    /// 表示のみ（バージョン・辞書語数など）。
    Info,
}

/// 1 項目のメタデータ。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingDescriptor {
    /// 項目 ID（画面をまたいで一意）。
    pub id: String,
    /// 日本語タイトル。
    pub title: String,
    /// 説明文。
    pub description: String,
    /// 入力 UI 種別と値域。
    pub control: SettingControl,
    /// 対象プラットフォーム。
    pub scope: PlatformScope,
    /// 対応する `config.toml` のキー（`android.flick_sensitivity` など）。
    ///
    /// 純粋な操作ボタンや表示専用の項目は `None`。
    pub config_key: Option<String>,
}

impl SettingDescriptor {
    /// この項目を `platform` の設定画面に出すか。
    pub const fn visible_on(&self, platform: Platform) -> bool {
        self.scope.matches(platform)
    }
}

/// 1 カテゴリ（タブ / セクション）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SettingsCategory {
    /// カテゴリ ID。
    pub id: String,
    /// 日本語タイトル。
    pub title: String,
    /// 説明文。
    pub description: String,
    /// このカテゴリの項目（`platform` で絞り込み済み）。
    pub items: Vec<SettingDescriptor>,
}

/// 変換・学習カテゴリの ID。
pub const CATEGORY_CONVERSION: &str = "conversion";
/// 英字入力カテゴリの ID。
pub const CATEGORY_ENGLISH: &str = "english";
/// キーボード・操作カテゴリの ID。
pub const CATEGORY_KEYBOARD: &str = "keyboard";
/// ユーザー辞書カテゴリの ID。
pub const CATEGORY_USER_DICT: &str = "user_dict";
/// 試打スペースカテゴリの ID。
pub const CATEGORY_PLAYGROUND: &str = "playground";
/// ステータス・アップデートカテゴリの ID。
pub const CATEGORY_STATUS: &str = "status";

/// 設定画面のカタログ（静的・依存なし）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SettingsCatalog;

impl SettingsCatalog {
    /// カテゴリ ID の一覧（表示順）。
    pub const fn category_ids() -> [&'static str; 6] {
        [
            CATEGORY_CONVERSION,
            CATEGORY_ENGLISH,
            CATEGORY_KEYBOARD,
            CATEGORY_USER_DICT,
            CATEGORY_PLAYGROUND,
            CATEGORY_STATUS,
        ]
    }

    /// `platform` の設定画面に出す 6 カテゴリを表示順で返す。
    ///
    /// カテゴリ自体は常に 6 個返る（タブの並びは両プラットフォームで同一）。
    /// 対象外プラットフォームの項目だけが取り除かれ、[`SettingsCategory::items`] が空になる
    /// カテゴリもある（例: 試打スペースの中身は共通なので空にはならない）。
    pub fn categories(platform: Platform) -> Vec<SettingsCategory> {
        Self::all_categories()
            .into_iter()
            .map(|mut category| {
                category.items.retain(|item| item.visible_on(platform));
                category
            })
            .collect()
    }

    /// `id` のカテゴリを `platform` 向けに絞って返す。
    pub fn category(id: &str, platform: Platform) -> Option<SettingsCategory> {
        Self::categories(platform)
            .into_iter()
            .find(|category| category.id == id)
    }

    /// 項目 ID から項目を引く（対象プラットフォームを問わない）。
    ///
    /// 設定 GUI が「このキーはどの値域か」を引くためのもの。
    pub fn item(id: &str) -> Option<SettingDescriptor> {
        Self::all_categories()
            .into_iter()
            .flat_map(|category| category.items)
            .find(|item| item.id == id)
    }

    /// 全カテゴリ（プラットフォームで絞らない）。
    fn all_categories() -> Vec<SettingsCategory> {
        use PlatformScope::{Android, Common, Desktop};

        vec![
            category(
                CATEGORY_CONVERSION,
                "変換・学習",
                "変換のタイミングと、変換結果の学習の扱いを決めます。",
                vec![
                    toggle(
                        "live_conversion",
                        "ライブ変換",
                        "入力が落ち着いたら自動で変換します。",
                        Common,
                        Some("live_conversion"),
                    ),
                    slider(
                        "live_conversion_ms",
                        "ライブ変換の待機時間",
                        "ライブ変換が走るまでの無入力時間（ミリ秒）。",
                        0,
                        5_000,
                        50,
                        Common,
                        Some("live_conversion_ms"),
                    ),
                    toggle(
                        "ambiguous_focus",
                        "曖昧語を自動で選択",
                        "変換開始時に、誤変換の可能性が高い文節を自動で選択します。",
                        Common,
                        Some("ambiguous_focus"),
                    ),
                    toggle(
                        "live_ambiguous_candidates",
                        "ライブ変換時に曖昧語の候補を表示",
                        "ライブ変換の直後、曖昧な文節の候補一覧を開きます。",
                        Common,
                        Some("live_ambiguous_candidates"),
                    ),
                    toggle(
                        "surface_refiner",
                        "表記文の補正",
                        "文脈から表記を補正する Stage 2 モデルを使います。",
                        Common,
                        Some("surface_refiner"),
                    ),
                    toggle(
                        "english_conversion",
                        "カタカナ語の英語変換",
                        "カタカナの読みに対して英単語の表記も候補に出します。",
                        Common,
                        Some("english_conversion"),
                    ),
                    toggle(
                        "auto_user_dict",
                        "修正した語を自動で辞書に登録",
                        "候補を手で選び直した語を、確定時にユーザー辞書へ自動登録します。",
                        Common,
                        Some("auto_user_dict"),
                    ),
                    toggle(
                        "touch_typo_correction",
                        "タッチの打ち間違いを補正",
                        "キーの境界やフリック閾値際で打った文字を、代替候補つきで変換に反映します。",
                        Common,
                        Some("touch_typo_correction"),
                    ),
                    toggle(
                        "user_dict_prefer_top",
                        "登録語を先頭に固定",
                        "オン: すべての登録語を最優先します。オフ: 固有名詞・人名・地名だけを先頭に固定し、名詞・その他は文脈で並べ替えます。",
                        Common,
                        Some("user_dict_prefer_top"),
                    ),
                    toggle(
                        "online_learning",
                        "自動パーソナライズ学習",
                        "選び直した候補から、文脈の意味ベクトルと単語コストを学習します。",
                        Common,
                        Some("online_learning"),
                    ),
                    action(
                        "learning_export",
                        "学習データを書き出す",
                        "学習した選択履歴を JSON で保存します。",
                        Common,
                    ),
                    action(
                        "learning_reset",
                        "学習データをリセット",
                        "学習した選択履歴を消して初期状態に戻します。",
                        Common,
                    ),
                    slider(
                        "intra_threads",
                        "推論スレッド数",
                        "モデル推論に使うスレッド数。デーモンの再起動で反映されます。",
                        1,
                        32,
                        1,
                        Desktop,
                        Some("intra_threads"),
                    ),
                ],
            ),
            category(
                CATEGORY_ENGLISH,
                "英字入力",
                "英単語の予測・補完と、英字キーボードの挙動を決めます。",
                vec![
                    toggle(
                        "english_prediction",
                        "英単語予測・スペル補完",
                        "英字入力中に入力済みの綴りから候補を出します。",
                        Common,
                        Some("english_prediction"),
                    ),
                    multiline(
                        "english_words",
                        "カスタム英単語リスト",
                        "1 行 1 語で追加します（en_words.txt）。",
                        Common,
                    ),
                    toggle(
                        "shift_latin",
                        "Shift + 英字で英字入力",
                        "Shift を押しながら英字を打つと、一時的に英字入力へ切り替えます。",
                        Desktop,
                        Some("shift_latin"),
                    ),
                    choice(
                        "auto_english",
                        "小文字の英単語を自動で英語入力",
                        "日本語入力中に小文字の英単語を打ったときの挙動。",
                        &[
                            ("auto", "そのまま英語で確定"),
                            ("candidates", "変換候補に混ぜる"),
                            ("off", "何もしない"),
                        ],
                        Desktop,
                        Some("auto_english"),
                    ),
                    toggle(
                        "auto_return_to_japanese",
                        "英単語の確定後に日本語へ戻す",
                        "自動で切り替えた英単語を確定したら、続けて日本語を打てるようにします。",
                        Desktop,
                        Some("auto_return_to_japanese"),
                    ),
                    choice(
                        "alphabet_layout",
                        "英字配列",
                        "英字キーボードの配列。",
                        &[
                            ("qwerty", "QWERTY"),
                            ("dvorak", "Dvorak"),
                            ("twelve_key", "12 キー"),
                        ],
                        Android,
                        Some("android.alphabet_layout"),
                    ),
                    toggle(
                        "number_row",
                        "数字行を表示",
                        "キーボードの最上段に数字キーを並べます。",
                        Android,
                        Some("android.number_row"),
                    ),
                    toggle(
                        "auto_capitalize",
                        "自動で先頭を大文字に",
                        "文の先頭を自動で大文字にします。",
                        Android,
                        Some("android.auto_capitalize"),
                    ),
                    toggle(
                        "double_space_period",
                        "スペース 2 回でピリオド",
                        "スペースを続けて 2 回押すと「. 」を入力します。",
                        Android,
                        Some("android.double_space_period"),
                    ),
                    toggle(
                        "alphabet_toolbar",
                        "上部に記号バーを表示",
                        "英字キーボードの上に記号キーの帯を出します。",
                        Android,
                        Some("android.alphabet_toolbar"),
                    ),
                ],
            ),
            category(
                CATEGORY_KEYBOARD,
                "キーボード・操作",
                "キーの大きさ・操作・外観と、キー割り当てを決めます。",
                vec![
                    choice(
                        "kana_layout",
                        "かな入力の配列",
                        "日本語入力のキー配列。QWERTY / Dvorak はローマ字でかなを打ちます（k a → か）。",
                        &[
                            ("flick", "フリック"),
                            ("qwerty", "QWERTY"),
                            ("dvorak", "Dvorak"),
                        ],
                        Android,
                        Some("android.kana_layout"),
                    ),
                    toggle(
                        "floating_kana_flick",
                        "フローティング時はかなをフリック",
                        "フローティング表示のかな入力を 12 キーフリックにします。オフやドッキング時は「かな入力の配列」の設定に従います。",
                        Android,
                        Some("android.floating_kana_flick"),
                    ),
                    choice(
                        "key_height",
                        "キーの高さ",
                        "キー 1 段の高さ。",
                        &[("small", "小（44dp）"), ("medium", "中（50dp）"), ("large", "大（58dp）")],
                        Android,
                        Some("android.key_height"),
                    ),
                    slider(
                        "flick_sensitivity",
                        "フリックの感度",
                        "値が大きいほど、短い指の移動でフリックと判定します。",
                        0,
                        4,
                        1,
                        Android,
                        Some("android.flick_sensitivity"),
                    ),
                    choice(
                        "flick_hint",
                        "フリックガイド",
                        "キーに表示する方向ガイドの大きさ。",
                        &[("normal", "通常"), ("small", "小さく"), ("hidden", "表示しない")],
                        Android,
                        Some("android.flick_hint"),
                    ),
                    toggle(
                        "vibrate",
                        "キー押下で振動",
                        "キーを押したときに短く振動します。",
                        Android,
                        Some("android.vibrate"),
                    ),
                    toggle(
                        "space_swipe_cursor",
                        "スペースのスワイプでカーソル移動",
                        "スペースキーを左右に払うとカーソルを動かします。",
                        Android,
                        Some("android.space_swipe_cursor"),
                    ),
                    toggle(
                        "delete_swipe_word",
                        "削除キーのスワイプで単語削除",
                        "削除キーを左に払うと直前の単語をまとめて消します。",
                        Android,
                        Some("android.delete_swipe_word"),
                    ),
                    toggle(
                        "auto_switch_input_type",
                        "入力欄に応じて自動で切り替え",
                        "URL・メール・数値・パスワードの入力欄では英数字入力へ切り替えます。",
                        Android,
                        Some("android.auto_switch_input_type"),
                    ),
                    choice(
                        "theme",
                        "外観テーマ",
                        "設定画面とキーボードの配色。",
                        &[("system", "端末の設定に合わせる"), ("light", "明るい"), ("dark", "暗い")],
                        Common,
                        Some("theme"),
                    ),
                    action(
                        "keymap",
                        "モード切替キーの割り当て",
                        "半角/全角・英数・かなの切り替えキーを編集します。",
                        Desktop,
                    ),
                    text(
                        "exclusions",
                        "除外アプリ",
                        "1 行 1 件で登録します。名前はプロセス名、パスは末尾一致、`*` だけがワイルドカードです。",
                        Desktop,
                        Some("exclusions.apps"),
                    ),
                ],
            ),
            category(
                CATEGORY_USER_DICT,
                "ユーザー辞書",
                "読みと表記の組を登録して、変換で優先させます。",
                vec![
                    text(
                        "user_dict_search",
                        "絞り込み",
                        "読み・表記のどちらかで一覧を絞り込みます。",
                        Common,
                        None,
                    ),
                    choice(
                        "user_dict_pos",
                        "品詞",
                        "登録する語の品詞。名詞は TSV の 3 列目を省略します。",
                        &[
                            (UserPos::ProperNoun.id(), UserPos::ProperNoun.label()),
                            (UserPos::Person.id(), UserPos::Person.label()),
                            (UserPos::Place.id(), UserPos::Place.label()),
                            (UserPos::Noun.id(), UserPos::Noun.label()),
                            (UserPos::Other.id(), UserPos::Other.label()),
                        ],
                        Common,
                        None,
                    ),
                    action(
                        "user_dict_add",
                        "新規登録",
                        "読み・表記・品詞を入力して登録します。",
                        Common,
                    ),
                    action(
                        "user_dict_export",
                        "TSV を書き出す",
                        "`読み\\t表記\\t品詞` の TSV を保存します（名詞は 3 列目を省略）。",
                        Common,
                    ),
                    action(
                        "user_dict_import",
                        "TSV を読み込む",
                        "TSV を読み込み、既存の登録語に追記します。",
                        Common,
                    ),
                    action(
                        "user_dict_clear",
                        "すべて削除",
                        "登録した語をすべて消します。",
                        Common,
                    ),
                ],
            ),
            category(
                CATEGORY_PLAYGROUND,
                "試打スペース",
                "設定を変えた結果をその場で確かめられます。",
                vec![
                    multiline(
                        "playground_input",
                        "試打入力欄",
                        "ここに入力した内容は保存されません。",
                        Common,
                    ),
                    action(
                        "playground_clear",
                        "入力を消す",
                        "試打スペースの内容だけを消します。",
                        Common,
                    ),
                ],
            ),
            category(
                CATEGORY_STATUS,
                "ステータス・アップデート",
                "エンジンの状態とバージョンを確認し、更新を確認します。",
                vec![
                    info(
                        "engine_status",
                        "エンジンの状態",
                        "Ready / Degraded（ONNX 無し）/ Loading / Failed。",
                        Common,
                    ),
                    info(
                        "loaded_models",
                        "読み込み済みのモデル",
                        "辞書・境界モデル・表記補正モデルの読み込み状況。",
                        Common,
                    ),
                    info(
                        "user_dict_entries",
                        "辞書語数",
                        "ユーザー辞書に登録されている語数。",
                        Common,
                    ),
                    info(
                        "version",
                        "現在のバージョン",
                        "実行中の Nayuta のバージョン。",
                        Common,
                    ),
                    toggle(
                        "auto_update_check",
                        "起動時に更新を確認",
                        "設定画面を開いたときに新しいリリースを確認します。",
                        Common,
                        Some("auto_update_check"),
                    ),
                    toggle(
                        "include_prereleases",
                        "プレリリースも対象にする",
                        "`-pre` 付きのリリースも更新候補に含めます。",
                        Common,
                        Some("include_prereleases"),
                    ),
                    action(
                        "check_update_now",
                        "今すぐ確認",
                        "最新リリースをすぐに確認します。",
                        Common,
                    ),
                    action(
                        "release_notes",
                        "リリースノート",
                        "Desktop はアプリ内で表示、Android は Releases ページを開きます。",
                        Common,
                    ),
                ],
            ),
        ]
    }
}

/// カテゴリを組み立てる。
fn category(
    id: &str,
    title: &str,
    description: &str,
    items: Vec<SettingDescriptor>,
) -> SettingsCategory {
    SettingsCategory {
        id: id.to_string(),
        title: title.to_string(),
        description: description.to_string(),
        items,
    }
}

/// 項目を組み立てる。
fn item(
    id: &str,
    title: &str,
    description: &str,
    control: SettingControl,
    scope: PlatformScope,
    config_key: Option<&str>,
) -> SettingDescriptor {
    SettingDescriptor {
        id: id.to_string(),
        title: title.to_string(),
        description: description.to_string(),
        control,
        scope,
        config_key: config_key.map(str::to_string),
    }
}

/// ON / OFF 項目。
fn toggle(
    id: &str,
    title: &str,
    description: &str,
    scope: PlatformScope,
    config_key: Option<&str>,
) -> SettingDescriptor {
    item(
        id,
        title,
        description,
        SettingControl::Toggle,
        scope,
        config_key,
    )
}

/// 択一項目。
fn choice(
    id: &str,
    title: &str,
    description: &str,
    options: &[(&str, &str)],
    scope: PlatformScope,
    config_key: Option<&str>,
) -> SettingDescriptor {
    item(
        id,
        title,
        description,
        SettingControl::Choice {
            options: options
                .iter()
                .map(|(value, label)| SettingChoice::new(*value, *label))
                .collect(),
        },
        scope,
        config_key,
    )
}

/// スライダー項目。
#[allow(clippy::too_many_arguments)]
fn slider(
    id: &str,
    title: &str,
    description: &str,
    min: i64,
    max: i64,
    step: i64,
    scope: PlatformScope,
    config_key: Option<&str>,
) -> SettingDescriptor {
    item(
        id,
        title,
        description,
        SettingControl::Slider { min, max, step },
        scope,
        config_key,
    )
}

/// 単一行テキスト項目。
fn text(
    id: &str,
    title: &str,
    description: &str,
    scope: PlatformScope,
    config_key: Option<&str>,
) -> SettingDescriptor {
    item(
        id,
        title,
        description,
        SettingControl::Text,
        scope,
        config_key,
    )
}

/// 複数行テキスト項目。
fn multiline(
    id: &str,
    title: &str,
    description: &str,
    scope: PlatformScope,
) -> SettingDescriptor {
    item(
        id,
        title,
        description,
        SettingControl::MultilineText,
        scope,
        None,
    )
}

/// ボタン項目。
fn action(
    id: &str,
    title: &str,
    description: &str,
    scope: PlatformScope,
) -> SettingDescriptor {
    item(id, title, description, SettingControl::Action, scope, None)
}

/// 表示専用項目。
fn info(
    id: &str,
    title: &str,
    description: &str,
    scope: PlatformScope,
) -> SettingDescriptor {
    item(id, title, description, SettingControl::Info, scope, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 全カテゴリの全項目を平坦に集める。
    fn all_items() -> Vec<SettingDescriptor> {
        SettingsCatalog::all_categories()
            .into_iter()
            .flat_map(|category| category.items)
            .collect()
    }

    #[test]
    fn the_catalog_has_the_six_designed_categories_in_order() {
        let ids: Vec<String> = SettingsCatalog::all_categories()
            .into_iter()
            .map(|category| category.id)
            .collect();
        assert_eq!(ids, SettingsCatalog::category_ids().to_vec());
        assert_eq!(
            ids,
            vec![
                CATEGORY_CONVERSION,
                CATEGORY_ENGLISH,
                CATEGORY_KEYBOARD,
                CATEGORY_USER_DICT,
                CATEGORY_PLAYGROUND,
                CATEGORY_STATUS,
            ]
        );
        // どちらのプラットフォームでも 6 カテゴリは残る。
        for platform in [Platform::Desktop, Platform::Android] {
            assert_eq!(SettingsCatalog::categories(platform).len(), 6);
        }
    }

    #[test]
    fn item_ids_are_unique_and_every_category_has_items() {
        let items = all_items();
        let mut ids: Vec<&str> = items.iter().map(|item| item.id.as_str()).collect();
        ids.sort_unstable();
        let unique = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), unique, "項目 ID が重複している");

        for category in SettingsCatalog::all_categories() {
            assert!(
                !category.items.is_empty(),
                "カテゴリ {} に項目が無い",
                category.id
            );
            assert!(!category.title.is_empty());
            assert!(!category.description.is_empty());
        }
        for item in items {
            assert!(!item.title.is_empty(), "{} にタイトルが無い", item.id);
            assert!(!item.description.is_empty(), "{} に説明が無い", item.id);
        }
    }

    #[test]
    fn controls_have_a_valid_range() {
        for item in all_items() {
            match &item.control {
                SettingControl::Choice { options } => {
                    assert!(!options.is_empty(), "{} の選択肢が空", item.id);
                    for option in options {
                        assert!(!option.value.is_empty());
                        assert!(!option.label.is_empty());
                    }
                }
                SettingControl::Slider { min, max, step } => {
                    assert!(min <= max, "{} の値域が逆転している", item.id);
                    assert!(*step > 0, "{} の刻み幅が 0 以下", item.id);
                    // 保存される値域は config.toml のサニタイズ範囲に収める。
                    assert!(*min >= 0);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn android_only_items_stay_off_the_desktop_and_vice_versa() {
        let android = SettingsCatalog::categories(Platform::Android);
        let android_ids: Vec<&str> = android
            .iter()
            .flat_map(|category| category.items.iter().map(|item| item.id.as_str()))
            .collect();
        // Android 固有の項目は出る。
        assert!(android_ids.contains(&"key_height"));
        assert!(android_ids.contains(&"flick_sensitivity"));
        assert!(android_ids.contains(&"alphabet_layout"));
        assert!(android_ids.contains(&"kana_layout"));
        assert!(android_ids.contains(&"floating_kana_flick"));
        // Desktop 固有の項目は出ない。
        assert!(!android_ids.contains(&"intra_threads"));
        assert!(!android_ids.contains(&"keymap"));
        assert!(!android_ids.contains(&"auto_english"));

        let desktop = SettingsCatalog::categories(Platform::Desktop);
        let desktop_ids: Vec<&str> = desktop
            .iter()
            .flat_map(|category| category.items.iter().map(|item| item.id.as_str()))
            .collect();
        assert!(desktop_ids.contains(&"intra_threads"));
        assert!(desktop_ids.contains(&"exclusions"));
        assert!(!desktop_ids.contains(&"key_height"));
        assert!(!desktop_ids.contains(&"flick_hint"));
        assert!(!desktop_ids.contains(&"floating_kana_flick"));

        // 共通項目は両方に出る。
        for id in ["live_conversion", "theme", "user_dict_add", "engine_status"] {
            assert!(android_ids.contains(&id), "{id} が Android に無い");
            assert!(desktop_ids.contains(&id), "{id} が Desktop に無い");
        }
    }

    #[test]
    fn android_facing_items_point_at_the_android_config_keys() {
        let ids: Vec<String> = SettingsCatalog::categories(Platform::Android)
            .into_iter()
            .flat_map(|category| category.items)
            .filter_map(|item| item.config_key)
            .collect();
        for key in [
            "android.key_height",
            "android.vibrate",
            "android.flick_hint",
            "android.flick_sensitivity",
            "android.number_row",
            "android.auto_capitalize",
            "android.double_space_period",
            "android.space_swipe_cursor",
            "android.delete_swipe_word",
            "android.alphabet_toolbar",
            "android.auto_switch_input_type",
            "android.alphabet_layout",
        ] {
            assert!(ids.iter().any(|candidate| candidate == key), "{key} が無い");
        }
        // 共通設定はトップレベルのキーのまま。
        assert!(ids.iter().any(|candidate| candidate == "theme"));
        assert!(ids.iter().any(|candidate| candidate == "user_dict_prefer_top"));
        assert!(ids.iter().any(|candidate| candidate == "english_prediction"));
    }

    #[test]
    fn the_user_dict_pos_choice_matches_the_wire_ids() {
        let pos_item = SettingsCatalog::item("user_dict_pos").expect("品詞の項目がある");
        let SettingControl::Choice { options } = pos_item.control else {
            panic!("品詞は択一であるべき");
        };
        let values: Vec<&str> = options.iter().map(|option| option.value.as_str()).collect();
        assert_eq!(values, vec!["proper", "person", "place", "noun", "other"]);
        for option in &options {
            assert_eq!(
                UserPos::from_id(&option.value).map(UserPos::label),
                Some(option.label.as_str())
            );
        }
    }

    #[test]
    fn the_catalog_survives_the_wire() {
        let categories = SettingsCatalog::categories(Platform::Android);
        let bytes = postcard::to_allocvec(&categories).expect("encode");
        let decoded: Vec<SettingsCategory> = postcard::from_bytes(&bytes).expect("decode");
        assert_eq!(decoded, categories);
        // 引ける項目と引けない項目。
        assert!(SettingsCatalog::item("key_height").is_some());
        assert!(SettingsCatalog::item("no_such_setting").is_none());
        assert!(SettingsCatalog::category(CATEGORY_STATUS, Platform::Desktop).is_some());
    }
}
