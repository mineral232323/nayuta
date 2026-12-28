//! Shared user configuration types (`config.toml` + IPC).
//!
//! Kept dependency-free (serde only) inside `nayuta-proto` so every crate — daemon, client,
//! session, CLI, and settings GUI — shares the exact same schema.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::exclusion::AppExclusions;
use crate::keymap::Keymap;

/// Environment variable overriding the `config.toml` path.
pub const CONFIG_PATH_ENV: &str = "NAYUTA_CONFIG_PATH";

/// Default live-conversion delay in milliseconds.
pub const DEFAULT_LIVE_CONVERSION_MS: u32 = 500;

/// Default ONNX Runtime intra-op thread count.
pub const DEFAULT_INTRA_THREADS: usize = 2;

/// Maximum allowed live-conversion delay in milliseconds.
pub const MAX_LIVE_CONVERSION_MS: u32 = 5_000;

/// Maximum allowed ONNX intra-op thread count.
pub const MAX_INTRA_THREADS: usize = 32;

/// Maximum number of mode-switch bindings accepted from `config.toml`.
pub const MAX_KEYMAP_BINDINGS: usize = 32;

/// Behavior when typing lowercase English words during Japanese composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutoEnglishConfig {
    /// Switch the preedit immediately into Latin mode on romaji break + word-list prefix match.
    #[default]
    Auto,
    /// Stay in Japanese composition and show matching English words in Space candidates.
    Candidates,
    /// Disable lowercase auto-English detection (`Shift + letter` is controlled separately).
    Off,
}

impl AutoEnglishConfig {
    /// Parses `"auto"`, `"candidates"`, or `"off"` (case-insensitive).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" | "1" | "true" | "on" => Some(AutoEnglishConfig::Auto),
            "candidates" | "candidate" | "cand" => Some(AutoEnglishConfig::Candidates),
            "off" | "0" | "false" | "none" => Some(AutoEnglishConfig::Off),
            _ => None,
        }
    }

    /// Canonical lowercase string form.
    pub const fn as_str(self) -> &'static str {
        match self {
            AutoEnglishConfig::Auto => "auto",
            AutoEnglishConfig::Candidates => "candidates",
            AutoEnglishConfig::Off => "off",
        }
    }
}

/// 外観テーマ。Android 設定画面と Desktop 設定画面で共通。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    /// OS の外観設定に追従する。
    #[default]
    System,
    /// 常に明るい配色。
    Light,
    /// 常に暗い配色。
    Dark,
}

impl ThemeMode {
    /// `config.toml` と SharedPreferences に書く正規文字列。
    pub const fn as_str(self) -> &'static str {
        match self {
            ThemeMode::System => "system",
            ThemeMode::Light => "light",
            ThemeMode::Dark => "dark",
        }
    }

    /// `"system"` / `"light"` / `"dark"` を解析する（大小文字と前後空白は無視し、
    /// Android 側の旧キー `"auto"` も `System` として受け付ける）。
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "system" | "auto" | "default" => Some(ThemeMode::System),
            "light" => Some(ThemeMode::Light),
            "dark" => Some(ThemeMode::Dark),
            _ => None,
        }
    }
}

/// Android のかな入力（日本語入力）のキー配列。
///
/// `qwerty` / `dvorak` はローマ字でかなを打つ配列で、キーの文字を
/// `InputAction::Key` としてセッションへ流し、`nayuta-session` のローマ字テーブルで
/// かなに変換する（`k` `a` → `か`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KanaLayout {
    /// 12 キーフリック（既定）。
    #[default]
    Flick,
    /// QWERTY 配列（ローマ字入力）。
    Qwerty,
    /// Dvorak 配列（ローマ字入力）。
    Dvorak,
}

impl KanaLayout {
    /// `config.toml` に書く正規文字列。
    pub const fn as_str(self) -> &'static str {
        match self {
            KanaLayout::Flick => "flick",
            KanaLayout::Qwerty => "qwerty",
            KanaLayout::Dvorak => "dvorak",
        }
    }
}

/// Android 英字キーボードの配列。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphabetLayout {
    /// 一般的な QWERTY 配列。
    #[default]
    Qwerty,
    /// Dvorak 配列。
    Dvorak,
    /// 12 キー（T9 風）配列。
    TwelveKey,
}

impl AlphabetLayout {
    /// `config.toml` に書く正規文字列。
    pub const fn as_str(self) -> &'static str {
        match self {
            AlphabetLayout::Qwerty => "qwerty",
            AlphabetLayout::Dvorak => "dvorak",
            AlphabetLayout::TwelveKey => "twelve_key",
        }
    }

    /// `"qwerty"` / `"dvorak"` / `"twelve_key"` を解析する（`"12key"` などの表記も受け付ける）。
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "qwerty" | "qwert" => Some(AlphabetLayout::Qwerty),
            "dvorak" => Some(AlphabetLayout::Dvorak),
            "twelve_key" | "twelvekey" | "12key" | "12_key" => Some(AlphabetLayout::TwelveKey),
            _ => None,
        }
    }
}

/// Android キーボードのキーの高さ。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyHeight {
    /// 44dp。
    Small,
    /// 50dp。
    Medium,
    /// 58dp（既定）。
    #[default]
    Large,
}

impl KeyHeight {
    /// `config.toml` に書く正規文字列。
    pub const fn as_str(self) -> &'static str {
        match self {
            KeyHeight::Small => "small",
            KeyHeight::Medium => "medium",
            KeyHeight::Large => "large",
        }
    }

    /// キー 1 段の高さ（dp）。Android の `KeyboardView` がそのまま使う。
    pub const fn dp(self) -> u32 {
        match self {
            KeyHeight::Small => 44,
            KeyHeight::Medium => 50,
            KeyHeight::Large => 58,
        }
    }

    /// `"small"` / `"medium"` / `"large"` を解析する。
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "small" | "low" => Some(KeyHeight::Small),
            "medium" | "mid" => Some(KeyHeight::Medium),
            "large" | "high" => Some(KeyHeight::Large),
            _ => None,
        }
    }
}

/// フリックガイド（キー上の小さな方向表示）の出し方。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlickHintMode {
    /// 通常サイズで表示する。
    Normal,
    /// 小さく表示する。
    Small,
    /// 表示しない（既定）。
    #[default]
    Hidden,
}

impl FlickHintMode {
    /// `config.toml` に書く正規文字列。
    pub const fn as_str(self) -> &'static str {
        match self {
            FlickHintMode::Normal => "normal",
            FlickHintMode::Small => "small",
            FlickHintMode::Hidden => "hidden",
        }
    }

    /// `"normal"` / `"small"` / `"hidden"` を解析する（`"off"` は `Hidden` として受け付ける）。
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "normal" | "full" => Some(FlickHintMode::Normal),
            "small" | "compact" => Some(FlickHintMode::Small),
            "hidden" | "off" | "none" => Some(FlickHintMode::Hidden),
            _ => None,
        }
    }
}

/// Android 固有設定（`config.toml` の `[android]` テーブル）。
///
/// すべての項目に既定値があるので、`[android]` テーブルを持たない既存の
/// Desktop `config.toml` をそのまま読める。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AndroidConfig {
    /// キーの高さ（`small` / `medium` / `large`）。
    pub key_height: KeyHeight,
    /// キー押下時に振動する。
    pub vibrate: bool,
    /// フリックガイドの表示モード（`normal` / `small` / `hidden`）。
    pub flick_hint: FlickHintMode,
    /// フリック判定の感度（`0..=4`、値が大きいほど短い移動でフリックと判定する）。
    pub flick_sensitivity: u8,
    /// 数字行を表示する。
    pub number_row: bool,
    /// 文頭を自動で大文字化する。
    pub auto_capitalize: bool,
    /// スペースを 2 回押すとピリオドを挿入する。
    pub double_space_period: bool,
    /// スペースキーの左右スワイプでカーソルを移動する。
    pub space_swipe_cursor: bool,
    /// 削除キーの左スワイプで直前の単語を削除する。
    pub delete_swipe_word: bool,
    /// 英字キーボードの上部に記号バーを表示する。
    pub alphabet_toolbar: bool,
    /// 入力欄の種別（URL / メール / 数値 / パスワード）に応じて入力モードを切り替える。
    pub auto_switch_input_type: bool,
    /// 英字キーボードの配列（`qwerty` / `dvorak` / `twelve_key`）。
    pub alphabet_layout: AlphabetLayout,
    /// かな入力（日本語入力）の配列（`flick` / `qwerty` / `dvorak`）。
    ///
    /// `qwerty` / `dvorak` ではかなページに英字配列を描き、打った文字を
    /// `InputAction::Key` としてセッションへ流してローマ字からかなに変換する。
    /// かなへの変換は Desktop と同じ共通テーブルなので、配列が違っても経路は 1 本（#58）。
    pub kana_layout: KanaLayout,
    /// フローティング表示時のかな入力を強制的に 12 キーフリックにする。
    ///
    /// `false`（既定）またはドッキング時は `kana_layout` の設定に従う。
    pub floating_kana_flick: bool,
    /// 初回起動時のチュートリアルを完了済みか。
    pub onboarding_completed: bool,
    /// 最後に通知したリリースの識別子（`tag@sha256`）。二重通知を防ぐ。
    pub last_notified_tag: String,
    /// 最後に更新確認した時刻（Unix ミリ秒）。6 時間クールダウン判定に使う。
    pub last_update_check_ms: u64,
}

/// フリック感度の既定値。
pub const DEFAULT_FLICK_SENSITIVITY: u8 = 2;

/// フリック感度の上限（`0..=MAX`）。
pub const MAX_FLICK_SENSITIVITY: u8 = 4;

impl Default for AndroidConfig {
    fn default() -> Self {
        AndroidConfig {
            key_height: KeyHeight::Large,
            vibrate: true,
            flick_hint: FlickHintMode::Hidden,
            flick_sensitivity: DEFAULT_FLICK_SENSITIVITY,
            number_row: true,
            auto_capitalize: true,
            double_space_period: true,
            space_swipe_cursor: true,
            delete_swipe_word: true,
            alphabet_toolbar: true,
            auto_switch_input_type: true,
            alphabet_layout: AlphabetLayout::Qwerty,
            kana_layout: KanaLayout::Flick,
            floating_kana_flick: false,
            onboarding_completed: false,
            last_notified_tag: String::new(),
            last_update_check_ms: 0,
        }
    }
}

impl AndroidConfig {
    /// 数値を安全な範囲へ丸める（`flick_sensitivity` は `0..=4` にクランプする）。
    pub fn sanitized(mut self) -> Self {
        self.flick_sensitivity = self.flick_sensitivity.min(MAX_FLICK_SENSITIVITY);
        self
    }
}

/// Persistent user configuration (`~/.config/nayuta/config.toml` on Linux/macOS,
/// `%APPDATA%\nayuta\config.toml` on Windows).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NayutaConfig {
    /// Enable automatic live conversion after typing pauses.
    pub live_conversion: bool,
    /// Delay before live conversion triggers, in milliseconds.
    pub live_conversion_ms: u32,
    /// Enter temporary Latin input mode when pressing `Shift + letter`.
    pub shift_latin: bool,
    /// Lowercase auto-English behavior (`auto` | `candidates` | `off`).
    pub auto_english: AutoEnglishConfig,
    /// Automatically commit an auto-switched English word and return to Japanese when kana follows.
    pub auto_return_to_japanese: bool,
    /// Learn from candidate selections on commit.
    ///
    /// Off by default since v0.2.23 parity: the online layer can drift the scorer away from the
    /// model's own judgement, so it is opt-in.
    pub online_learning: bool,
    /// Automatically focus the first ambiguous segment when entering conversion.
    pub ambiguous_focus: bool,
    /// Automatically show candidates for the first ambiguous segment after live conversion.
    pub live_ambiguous_candidates: bool,
    /// Automatically add manually selected segment candidates to the user dictionary on commit.
    pub auto_user_dict: bool,
    /// タッチ曖昧打鍵の補正を有効にするか。
    ///
    /// `true`（既定）は、ソフトキーボードがキー境界やフリック閾値際で送ってくる
    /// 代替候補（[`crate::types::SoftKeyAlt`]）をタッチペナルティ付きで変換に反映する。
    /// `false` は主文字・主キーだけを使い、代替候補を無視する。
    #[serde(default = "default_true")]
    pub touch_typo_correction: bool,
    /// ユーザー辞書の登録語を先頭に固定するか。
    ///
    /// `true`（既定）はすべての登録語をコスト 0 で最優先する。`false` は読みから推測できない
    /// 固有名詞系（[`crate::types::UserPos::is_proper`]）だけを先頭に固定し、名詞・その他は
    /// 文脈ランキングの候補プールへ合流させる。
    #[serde(default = "default_true")]
    pub user_dict_prefer_top: bool,
    /// 英単語予測・スペル補完（`en_words.txt` を含む）を有効にするか。
    #[serde(default = "default_true")]
    pub english_prediction: bool,
    /// 外観テーマ（`system` / `light` / `dark`）。
    #[serde(default = "default_theme")]
    pub theme: ThemeMode,
    /// Include English surface suggestions from `dict/english.tsv` during conversion.
    pub english_conversion: bool,
    /// Enable the stage-2 surface refiner reranker (`model/surface_refiner.onnx`).
    pub surface_refiner: bool,
    /// Check GitHub Releases for newer versions when opening the settings app.
    pub auto_update_check: bool,
    /// Include GitHub pre-releases (e.g. `v0.1.x-pre`) when checking for updates.
    pub include_prereleases: bool,
    /// ONNX Runtime intra-op thread count per model session (applied on daemon restart).
    pub intra_threads: usize,
    /// Mode-switch keys (半角/全角, 英数, かな, …).
    ///
    /// An absent keymap table means [`Keymap::default()`]. `sanitized()` drops bindings that
    /// would steal an editing shortcut; [`NayutaConfig::keymap_conflicts`] reports them so the
    /// settings GUI can warn instead of silently discarding the user's choice.
    pub keymap: Keymap,
    /// Programs the IME leaves alone (games, remote desktops, editors with their own completion).
    ///
    /// See [`AppExclusions`]: a bare name matches the process name, a path is matched as a
    /// suffix, and `*` is the only wildcard.
    pub exclusions: AppExclusions,
    /// Android 固有設定（`[android]` テーブル）。
    ///
    /// TOML ではテーブルはスカラーより後ろにしか置けないため、この項目は必ず最後に置く。
    #[serde(default)]
    pub android: AndroidConfig,
}

/// `serde` のフィールド既定値（`true`）。
fn default_true() -> bool {
    true
}

/// `serde` のフィールド既定値（[`ThemeMode::System`]）。
fn default_theme() -> ThemeMode {
    ThemeMode::System
}

impl Default for NayutaConfig {
    fn default() -> Self {
        NayutaConfig {
            live_conversion: true,
            live_conversion_ms: DEFAULT_LIVE_CONVERSION_MS,
            shift_latin: true,
            auto_english: AutoEnglishConfig::Auto,
            auto_return_to_japanese: true,
            online_learning: false,
            ambiguous_focus: true,
            live_ambiguous_candidates: false,
            auto_user_dict: true,
            touch_typo_correction: true,
            user_dict_prefer_top: true,
            english_prediction: true,
            theme: ThemeMode::System,
            english_conversion: true,
            surface_refiner: true,
            auto_update_check: true,
            include_prereleases: true,
            intra_threads: DEFAULT_INTRA_THREADS,
            keymap: Keymap::default(),
            exclusions: AppExclusions::default(),
            android: AndroidConfig::default(),
        }
    }
}

impl NayutaConfig {
    /// Effective live-conversion timer delay (`0` when live conversion is disabled).
    pub const fn effective_live_delay_ms(&self) -> u32 {
        if self.live_conversion {
            self.live_conversion_ms
        } else {
            0
        }
    }

    /// Clamps numeric fields to safe bounds, repairs the keymap, and tidies the exclusion list.
    ///
    /// The keymap is repaired rather than rejected because a bad binding fails silently: a config
    /// that bound `Ctrl + C` would simply stop copy from working in every application. Bindings
    /// that steal an editing shortcut or a bare printable key are dropped, duplicates keep the
    /// first occurrence (matching is first-match-wins), at most [`MAX_KEYMAP_BINDINGS`] survive,
    /// and a keymap left empty falls back to the defaults so nobody can lock themselves out of
    /// Japanese input.
    pub fn sanitized(mut self) -> Self {
        self.live_conversion_ms = self.live_conversion_ms.min(MAX_LIVE_CONVERSION_MS);
        self.intra_threads = self.intra_threads.clamp(1, MAX_INTRA_THREADS);
        self.keymap = self.keymap.repair(MAX_KEYMAP_BINDINGS);
        self.exclusions = self.exclusions.sanitized();
        self.android = self.android.sanitized();
        self
    }

    /// Bindings in this config that a text service must not claim.
    ///
    /// Non-empty after loading a `config.toml` means the user wrote bindings that would have
    /// broken `Ctrl + C`-style shortcuts, so the settings GUI should say which ones were ignored.
    pub fn keymap_conflicts(&self) -> Vec<crate::keymap::Chord> {
        self.keymap.conflicts()
    }
}

/// Default path for `config.toml`, honoring `NAYUTA_CONFIG_PATH`.
pub fn default_config_path() -> PathBuf {
    if let Ok(path) = std::env::var(CONFIG_PATH_ENV) {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.is_empty() {
                return PathBuf::from(appdata).join("nayuta").join("config.toml");
            }
        }
        PathBuf::from("nayuta-config.toml")
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("nayuta")
                    .join("config.toml");
            }
        }
        PathBuf::from("nayuta-config.toml")
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("nayuta").join("config.toml");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home)
                    .join(".config")
                    .join("nayuta")
                    .join("config.toml");
            }
        }
        PathBuf::from("nayuta-config.toml")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keymap::{Action, Binding, Chord, KeyName};

    #[test]
    fn default_config_has_the_default_keymap() {
        assert_eq!(NayutaConfig::default().keymap, Keymap::default());
        assert!(NayutaConfig::default().keymap_conflicts().is_empty());
    }

    #[test]
    fn a_config_without_an_exclusions_table_has_none() {
        let parsed: NayutaConfig = toml::from_str("live_conversion = false\n").expect("parse");
        assert!(!parsed.exclusions.excludes("notepad.exe", None));
    }

    #[test]
    fn exclusions_survive_a_toml_round_trip_and_sanitize_on_load() {
        // `[exclusions] apps = [...]` in a hand-written file is the same thing, spelled out.
        let text = "exclusions.apps = [\" notepad.exe \", \"\", \"NOTEPAD.EXE\", \"*steam*\"]\n";
        let parsed: NayutaConfig = toml::from_str(text).expect("parse");
        // Not sanitized yet: what the file says is what the GUI shows before saving.
        assert_eq!(parsed.exclusions.apps.len(), 4);
        let sanitized = parsed.sanitized();
        assert_eq!(sanitized.exclusions.apps, vec!["notepad.exe", "*steam*"]);
        assert!(sanitized.exclusions.excludes("Notepad.EXE", None));
        assert!(!sanitized.exclusions.excludes("code.exe", None));
    }

    #[test]
    fn a_config_without_a_keymap_table_keeps_the_defaults() {
        // Backward compatibility: an existing config.toml has no `[keymap]` table and must keep
        // 半角/全角 etc. working, not silently fall back to an empty keymap.
        let parsed: NayutaConfig = toml::from_str("live_conversion = false\n").expect("parse");
        assert_eq!(parsed.keymap, Keymap::default());
    }

    #[test]
    fn a_ctrl_space_binding_survives_a_toml_round_trip() {
        let mut config = NayutaConfig::default();
        config.keymap.bindings.insert(
            0,
            Binding {
                chord: Chord::ctrl(KeyName::Space),
                action: Action::ToggleOpen,
            },
        );
        let text = toml::to_string(&config).expect("serialize");
        let parsed: NayutaConfig = toml::from_str(&text).expect("parse");
        assert_eq!(parsed.keymap, config.keymap);
        assert_eq!(
            parsed.keymap.lookup(KeyName::Space, crate::types::Modifiers {
                ctrl: true,
                ..crate::types::Modifiers::none()
            }),
            Some(Action::ToggleOpen)
        );
    }

    #[test]
    fn sanitized_drops_a_ctrl_c_binding_but_keeps_the_rest() {
        let text = r#"
[[keymap.bindings]]
action = "toggle_open"
[keymap.bindings.chord]
key = "space"
[keymap.bindings.chord.mods]
ctrl = true

[[keymap.bindings]]
action = "toggle_open"
[keymap.bindings.chord]
key = { char = "c" }
[keymap.bindings.chord.mods]
ctrl = true
"#;
        let raw: NayutaConfig = toml::from_str(text).expect("parse");
        assert_eq!(raw.keymap.bindings.len(), 2);
        assert_eq!(raw.keymap_conflicts().len(), 1);

        let clean = raw.clone().sanitized();
        assert_eq!(clean.keymap.bindings.len(), 1);
        assert_eq!(
            clean
                .keymap
                .lookup(KeyName::Space, crate::types::Modifiers {
                    ctrl: true,
                    ..crate::types::Modifiers::none()
                }),
            Some(Action::ToggleOpen)
        );
        // The offending binding is reported before it is dropped.
        assert_eq!(raw.keymap_conflicts()[0].key, KeyName::Char('c'));
    }

    #[test]
    fn sanitized_clamps_numeric_fields() {
        let config = NayutaConfig {
            live_conversion_ms: 999_999,
            intra_threads: 0,
            ..NayutaConfig::default()
        }
        .sanitized();
        assert_eq!(config.live_conversion_ms, MAX_LIVE_CONVERSION_MS);
        assert_eq!(config.intra_threads, 1);
    }

    #[test]
    fn ctrl_space_and_alt_space_survive_toml_pretty_round_trip() {
        // Mirrors `save_config_file`, which uses `toml::to_string_pretty` + `sanitized()`.
        let mut config = NayutaConfig::default();
        config.keymap.bindings.push(Binding {
            chord: Chord::ctrl(KeyName::Space),
            action: Action::ToggleOpen,
        });
        config.keymap.bindings.push(Binding {
            chord: Chord::alt(KeyName::Space),
            action: Action::ToHiragana,
        });
        let sanitized = config.sanitized();
        let toml_text = toml::to_string_pretty(&sanitized).expect("toml pretty");
        let reparsed = toml::from_str::<NayutaConfig>(&toml_text)
            .expect("toml parse")
            .sanitized();
        assert_eq!(reparsed.keymap, sanitized.keymap);
        assert_eq!(
            reparsed.keymap.lookup(
                KeyName::Space,
                crate::types::Modifiers {
                    ctrl: true,
                    ..crate::types::Modifiers::none()
                }
            ),
            Some(Action::ToggleOpen)
        );
        assert_eq!(
            reparsed.keymap.lookup(
                KeyName::Space,
                crate::types::Modifiers {
                    alt: true,
                    ..crate::types::Modifiers::none()
                }
            ),
            Some(Action::ToHiragana)
        );
    }

    #[test]
    fn ambiguous_candidate_settings_default_and_round_trip() {
        let defaults = NayutaConfig::default();
        assert!(defaults.ambiguous_focus);
        assert!(!defaults.live_ambiguous_candidates);
        assert!(defaults.auto_user_dict);
        assert!(defaults.touch_typo_correction);
        assert!(defaults.english_conversion);
        assert!(defaults.surface_refiner);
        assert!(defaults.auto_update_check);
        assert!(defaults.include_prereleases);

        // Existing config.toml without these keys keeps the defaults.
        let legacy: NayutaConfig = toml::from_str("live_conversion = true\n").expect("parse");
        assert!(legacy.ambiguous_focus);
        assert!(!legacy.live_ambiguous_candidates);
        assert!(legacy.auto_user_dict);
        assert!(legacy.touch_typo_correction);
        assert!(legacy.english_conversion);
        assert!(legacy.surface_refiner);
        assert!(legacy.auto_update_check);
        assert!(legacy.include_prereleases);

        let custom = NayutaConfig {
            ambiguous_focus: false,
            live_ambiguous_candidates: true,
            auto_user_dict: false,
            touch_typo_correction: false,
            english_conversion: false,
            surface_refiner: false,
            auto_update_check: false,
            include_prereleases: false,
            ..NayutaConfig::default()
        };
        let toml_text = toml::to_string_pretty(&custom).expect("toml pretty");
        let reparsed: NayutaConfig = toml::from_str(&toml_text).expect("toml parse");
        assert!(!reparsed.ambiguous_focus);
        assert!(reparsed.live_ambiguous_candidates);
        assert!(!reparsed.auto_user_dict);
        assert!(!reparsed.touch_typo_correction);
        assert!(!reparsed.english_conversion);
        assert!(!reparsed.surface_refiner);
        assert!(!reparsed.auto_update_check);
        assert!(!reparsed.include_prereleases);
    }

    #[test]
    fn a_legacy_config_without_the_new_keys_keeps_the_defaults() {
        // v0.3.4 以前の Desktop config.toml をそのまま読む（新キーも `[android]` も無い）。
        let legacy = r#"
live_conversion = true
live_conversion_ms = 500
ambiguous_focus = true
live_ambiguous_candidates = false
english_conversion = true
surface_refiner = true
auto_user_dict = true
online_learning = false
auto_update_check = true
include_prereleases = true
intra_threads = 2
shift_latin = true
auto_english = "auto"
auto_return_to_japanese = true
"#;
        let parsed: NayutaConfig = toml::from_str(legacy).expect("parse");
        assert!(parsed.user_dict_prefer_top);
        assert!(parsed.english_prediction);
        assert!(parsed.touch_typo_correction);
        assert_eq!(parsed.theme, ThemeMode::System);
        assert_eq!(parsed.android, AndroidConfig::default());
        // 既存の値は失われない。
        assert!(parsed.live_conversion);
        assert_eq!(parsed.intra_threads, 2);
    }

    #[test]
    fn android_settings_survive_a_toml_round_trip() {
        let android = AndroidConfig {
            key_height: KeyHeight::Medium,
            vibrate: false,
            flick_hint: FlickHintMode::Normal,
            flick_sensitivity: 4,
            number_row: false,
            auto_capitalize: false,
            double_space_period: false,
            space_swipe_cursor: false,
            delete_swipe_word: false,
            alphabet_toolbar: false,
            auto_switch_input_type: false,
            alphabet_layout: AlphabetLayout::Dvorak,
            kana_layout: KanaLayout::Dvorak,
            floating_kana_flick: true,
            onboarding_completed: true,
            last_notified_tag: "v0.4.0@abcd".to_string(),
            last_update_check_ms: 1_700_000_000_000,
        };
        let config = NayutaConfig {
            user_dict_prefer_top: false,
            english_prediction: false,
            theme: ThemeMode::Dark,
            android,
            ..NayutaConfig::default()
        };

        // TOML はスカラーがテーブルより先でなければならない（`[android]` は末尾）。
        let text = toml::to_string_pretty(&config).expect("toml pretty");
        let parsed: NayutaConfig = toml::from_str(&text).expect("toml parse");
        assert_eq!(parsed, config);
        assert_eq!(parsed.theme.as_str(), "dark");
        assert_eq!(parsed.android.key_height.dp(), 50);
        assert!(parsed.android.onboarding_completed);
    }

    #[test]
    fn a_partial_android_table_falls_back_to_the_defaults() {
        let parsed: NayutaConfig =
            toml::from_str("[android]\nkey_height = \"small\"\nvibrate = false\n").expect("parse");
        assert_eq!(parsed.android.key_height, KeyHeight::Small);
        assert_eq!(parsed.android.key_height.dp(), 44);
        assert!(!parsed.android.vibrate);
        // 書かれていない項目は既定値のまま。
        assert_eq!(parsed.android.flick_sensitivity, DEFAULT_FLICK_SENSITIVITY);
        assert_eq!(parsed.android.alphabet_layout, AlphabetLayout::Qwerty);
        assert_eq!(parsed.android.flick_hint, FlickHintMode::Hidden);
    }

    #[test]
    fn sanitized_clamps_the_flick_sensitivity() {
        let config = NayutaConfig {
            android: AndroidConfig {
                flick_sensitivity: 9,
                ..AndroidConfig::default()
            },
            ..NayutaConfig::default()
        };
        assert_eq!(
            config.clone().sanitized().android.flick_sensitivity,
            MAX_FLICK_SENSITIVITY
        );
        // 範囲内の値はそのまま。
        let mut in_range = config;
        in_range.android.flick_sensitivity = 3;
        assert_eq!(in_range.sanitized().android.flick_sensitivity, 3);
    }

    #[test]
    fn platform_enums_parse_their_canonical_spellings() {
        assert_eq!(ThemeMode::parse(" System "), Some(ThemeMode::System));
        assert_eq!(ThemeMode::parse("dark"), Some(ThemeMode::Dark));
        assert_eq!(ThemeMode::parse("neon"), None);
        assert_eq!(ThemeMode::default().as_str(), "system");

        assert_eq!(AlphabetLayout::parse("12key"), Some(AlphabetLayout::TwelveKey));
        assert_eq!(AlphabetLayout::TwelveKey.as_str(), "twelve_key");
        assert_eq!(AlphabetLayout::default(), AlphabetLayout::Qwerty);

        assert_eq!(KeyHeight::parse("LARGE"), Some(KeyHeight::Large));
        assert_eq!(KeyHeight::default(), KeyHeight::Large);
        assert_eq!(KeyHeight::Small.dp(), 44);

        assert_eq!(FlickHintMode::parse("off"), Some(FlickHintMode::Hidden));
        assert_eq!(FlickHintMode::default().as_str(), "hidden");
    }
}
