//! Input session state machine: romaji → kana → live conversion → segment conversion.
//!
//! Implements `docs/PROTOCOL.md` §3.2. Every method returns a
//! [`UiUpdate`] so a frontend never needs to know about the internal state; it only renders what
//! it is given and arms its own timer when `live_convert_after_ms` is set.

use std::fmt;

use nayuta_engine::{initial_segment_index, next_segment_index, Converter};
use nayuta_proto::{
    AutoEnglishConfig, CandidateList, EngineStatus, InputAction, InputMode, KeyCode, KeyEvent,
    NayutaConfig, PreeditSpan, PreeditStyle, UiUpdate,
};

use crate::kana;
use crate::romaji::{is_romaji_char, RomajiState};
use crate::segment_editor;

/// Live-conversion delay when neither the caller nor `NAYUTA_LIVE_CONVERSION_MS` sets one.
pub const DEFAULT_LIVE_DELAY_MS: u32 = 500;

/// Candidates per candidate-window page.
pub const DEFAULT_PAGE_SIZE: usize = 9;

/// Environment variable overriding [`DEFAULT_LIVE_DELAY_MS`].
pub const LIVE_DELAY_ENV: &str = "NAYUTA_LIVE_CONVERSION_MS";

/// Environment variable overriding [`AutoEnglishMode`] (`auto` | `candidates` | `off`).
pub const AUTO_ENGLISH_ENV: &str = "NAYUTA_AUTO_ENGLISH";

/// How lowercase ASCII typing interacts with the English word list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutoEnglishMode {
    /// Switch the preedit directly into `LatinComposing` as soon as the typed sequence breaks
    /// Japanese romaji and matches a known English word or prefix (default).
    #[default]
    Auto,
    /// Keep the Japanese preedit, but surface matching English words in conversion candidates.
    Candidates,
    /// Disable lowercase auto-English detection (`Shift + letter` still triggers `LatinComposing`).
    Off,
}

impl AutoEnglishMode {
    /// Parses `auto`, `candidates`, or `off` (case-insensitive).
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" | "switch" | "on" | "1" | "true" => Some(AutoEnglishMode::Auto),
            "candidates" | "candidate" => Some(AutoEnglishMode::Candidates),
            "off" | "0" | "false" | "none" => Some(AutoEnglishMode::Off),
            _ => None,
        }
    }
}

impl From<AutoEnglishConfig> for AutoEnglishMode {
    fn from(value: AutoEnglishConfig) -> Self {
        match value {
            AutoEnglishConfig::Auto => AutoEnglishMode::Auto,
            AutoEnglishConfig::Candidates => AutoEnglishMode::Candidates,
            AutoEnglishConfig::Off => AutoEnglishMode::Off,
        }
    }
}

impl From<AutoEnglishMode> for AutoEnglishConfig {
    fn from(value: AutoEnglishMode) -> Self {
        match value {
            AutoEnglishMode::Auto => AutoEnglishConfig::Auto,
            AutoEnglishMode::Candidates => AutoEnglishConfig::Candidates,
            AutoEnglishMode::Off => AutoEnglishConfig::Off,
        }
    }
}

/// Reads `NAYUTA_AUTO_ENGLISH`, defaulting to [`AutoEnglishMode::Auto`].
pub fn auto_english_from_env() -> AutoEnglishMode {
    std::env::var(AUTO_ENGLISH_ENV)
        .ok()
        .and_then(|value| AutoEnglishMode::parse(&value))
        .unwrap_or_default()
}

/// Which of the input states the session is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionState {
    /// Nothing typed.
    Idle,
    /// Reading (hiragana) is being typed.
    Composing,
    /// Temporary Latin/English mode triggered by Shift+letter; returns to Japanese on commit.
    LatinComposing,
    /// Live conversion result shown, no candidate window.
    LiveConverted,
    /// Per-segment conversion with a candidate window.
    SegmentConverting,
}

/// One word of the converted sentence.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// Start index in the reading (characters).
    pub start: usize,
    /// End index in the reading (characters, exclusive).
    pub end: usize,
    /// Candidate surfaces; index 0 is the adopted surface.
    pub candidates: Vec<String>,
    /// Whether the engine flagged this segment as a probable mis-conversion.
    pub ambiguous: bool,
    /// Ambiguity score from the engine (larger means less certain; `-inf` when certain).
    pub ambiguity_score: f32,
}

impl Segment {
    /// Surface at `selected`, falling back to the first candidate.
    pub fn surface(&self, selected: usize) -> &str {
        self.candidates
            .get(selected)
            .or_else(|| self.candidates.first())
            .map(String::as_str)
            .unwrap_or("")
    }

    fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }
}

/// A converter that never finds anything, used while the daemon is still loading assets.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullConverter;

impl Converter for NullConverter {
    fn convert(&self, _reading: &str, _context: &str) -> Vec<String> {
        Vec::new()
    }

    fn segments(&self, _reading: &str, _context: &str) -> Vec<nayuta_engine::Segment> {
        Vec::new()
    }

    fn candidates_for(&self, _reading: &str) -> Vec<String> {
        Vec::new()
    }

    fn learn(&self, _context: &str, _reading: &str, _candidates: &[String], _chosen: usize) {}
}

/// One input context (an application's text field) on the daemon side.
pub struct Session {
    romaji: RomajiState,
    reading: String,
    /// Character cursor inside `reading` (`0..=reading.chars().count()`) while `Composing`.
    cursor: usize,
    /// Raw ASCII romaji keystrokes typed for the current Japanese composition (cleared on
    /// non-ASCII input or mid-reading deletion so auto-English never fires on stale text).
    raw_romaji: String,
    state: SessionState,
    segments: Vec<Segment>,
    selected: Vec<usize>,
    /// Whether the user manually picked or cycled a candidate for each segment.
    touched: Vec<bool>,
    focused: usize,
    live_delay_ms: u32,
    shift_latin: bool,
    auto_english: AutoEnglishMode,
    auto_return_to_japanese: bool,
    online_learning: bool,
    auto_user_dict: bool,
    ambiguous_focus: bool,
    live_ambiguous_candidates: bool,
    english_prediction: bool,
    /// Whether the current `LatinComposing` session was entered automatically (from lowercase
    /// `AutoEnglishMode::Auto`) rather than explicitly via `Shift + letter`.
    auto_latin: bool,
    /// Whether this session consumes keys ([`InputMode::Hiragana`]) or passes them all through.
    mode: InputMode,
    /// Confirmed text after the cursor, refreshed on every request (empty for secure fields).
    right_context: String,
    /// 機密入力欄（パスワード・シークレットモード等）で学習と辞書登録を止める。
    learning_inhibited: bool,
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("state", &self.state)
            .field("reading", &self.reading)
            .field("cursor", &self.cursor)
            .field("raw_romaji", &self.raw_romaji)
            .field("pending", &self.romaji.pending())
            .field("segments", &self.segments.len())
            .field("focused", &self.focused)
            .field("live_delay_ms", &self.live_delay_ms)
            .field("shift_latin", &self.shift_latin)
            .field("auto_english", &self.auto_english)
            .field("auto_return_to_japanese", &self.auto_return_to_japanese)
            .field("online_learning", &self.online_learning)
            .field("auto_user_dict", &self.auto_user_dict)
            .field("right_context", &self.right_context)
            .field("learning_inhibited", &self.learning_inhibited)
            .field("ambiguous_focus", &self.ambiguous_focus)
            .field("live_ambiguous_candidates", &self.live_ambiguous_candidates)
            .field("english_prediction", &self.english_prediction)
            .field("auto_latin", &self.auto_latin)
            .field("mode", &self.mode)
            .finish()
    }
}

impl Default for Session {
    fn default() -> Self {
        Session::new()
    }
}

fn context(context: Option<&str>) -> &str {
    context.unwrap_or("")
}

fn span_string(chars: &[char], start: usize, end: usize) -> String {
    chars
        .get(start.min(chars.len())..end.min(chars.len()))
        .map(|slice| slice.iter().collect())
        .unwrap_or_default()
}

fn hiragana_to_katakana(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{3041}'..='\u{3096}' => {
                char::from_u32(c as u32 + 0x60).unwrap_or(c)
            }
            _ => c,
        })
        .collect()
}

fn ascii_to_fullwidth(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '!'..='~' => char::from_u32(c as u32 + 0xFEE0).unwrap_or(c),
            ' ' => '\u{3000}',
            _ => c,
        })
        .collect()
}

impl Session {
    /// A session using `NAYUTA_LIVE_CONVERSION_MS` and `NAYUTA_AUTO_ENGLISH`.
    pub fn new() -> Self {
        Session::with_options(live_delay_from_env(), auto_english_from_env())
    }

    /// A session with an explicit live-conversion delay (`0` disables the timer) and the default
    /// auto-English mode.
    pub fn with_live_delay_ms(live_delay_ms: u32) -> Self {
        Session::with_options(live_delay_ms, AutoEnglishMode::default())
    }

    /// A session with explicit live-conversion delay and auto-English mode.
    pub fn with_options(live_delay_ms: u32, auto_english: AutoEnglishMode) -> Self {
        Session {
            romaji: RomajiState::new(),
            reading: String::new(),
            cursor: 0,
            raw_romaji: String::new(),
            state: SessionState::Idle,
            segments: Vec::new(),
            selected: Vec::new(),
            touched: Vec::new(),
            focused: 0,
            live_delay_ms,
            shift_latin: true,
            auto_english,
            auto_return_to_japanese: true,
            online_learning: false,
            auto_user_dict: true,
            right_context: String::new(),
            learning_inhibited: false,
            ambiguous_focus: true,
            live_ambiguous_candidates: false,
            english_prediction: true,
            auto_latin: false,
            mode: InputMode::Hiragana,
        }
    }

    /// A session initialized from [`NayutaConfig`].
    pub fn from_config(config: &NayutaConfig) -> Self {
        let mut session = Session::with_options(
            config.effective_live_delay_ms(),
            config.auto_english.into(),
        );
        session.apply_config(config);
        session
    }

    /// Applies updated user configuration without clearing in-progress input.
    pub fn apply_config(&mut self, config: &NayutaConfig) {
        self.live_delay_ms = config.effective_live_delay_ms();
        self.shift_latin = config.shift_latin;
        self.auto_english = config.auto_english.into();
        self.auto_return_to_japanese = config.auto_return_to_japanese;
        self.online_learning = config.online_learning;
        self.auto_user_dict = config.auto_user_dict;
        self.ambiguous_focus = config.ambiguous_focus;
        self.live_ambiguous_candidates = config.live_ambiguous_candidates;
        self.english_prediction = config.english_prediction;
    }

    /// Configured live-conversion delay in milliseconds.
    pub fn live_delay_ms(&self) -> u32 {
        self.live_delay_ms
    }

    /// Updates the live-conversion delay (`0` disables the timer).
    pub fn set_live_delay_ms(&mut self, live_delay_ms: u32) {
        self.live_delay_ms = live_delay_ms;
    }

    /// Configured auto-English mode.
    pub fn auto_english_mode(&self) -> AutoEnglishMode {
        self.auto_english
    }

    /// Updates the auto-English mode.
    pub fn set_auto_english_mode(&mut self, mode: AutoEnglishMode) {
        self.auto_english = mode;
    }

    /// Whether entering conversion focuses the first ambiguous segment automatically.
    pub fn ambiguous_focus(&self) -> bool {
        self.ambiguous_focus
    }

    /// Updates automatic focus on ambiguous segments when entering conversion.
    pub fn set_ambiguous_focus(&mut self, enabled: bool) {
        self.ambiguous_focus = enabled;
    }

    /// Whether live conversion opens candidates automatically when an ambiguous segment exists.
    pub fn live_ambiguous_candidates(&self) -> bool {
        self.live_ambiguous_candidates
    }

    /// Updates automatic candidate display for ambiguous segments after live conversion.
    pub fn set_live_ambiguous_candidates(&mut self, enabled: bool) {
        self.live_ambiguous_candidates = enabled;
    }

    /// Whether manually chosen segment candidates are saved to the user dictionary on commit.
    pub fn auto_user_dict(&self) -> bool {
        self.auto_user_dict
    }

    /// Confirmed text after the cursor that the next conversion will see.
    pub fn right_context(&self) -> &str {
        &self.right_context
    }

    /// Records the confirmed text after the cursor for the next conversion.
    pub fn set_right_context(&mut self, right_context: Option<&str>) {
        self.right_context = right_context.unwrap_or("").to_string();
    }

    /// Updates automatic user-dictionary registration for manually chosen candidates.
    pub fn set_auto_user_dict(&mut self, enabled: bool) {
        self.auto_user_dict = enabled;
    }

    /// 確定結果からの学習を切り替える（設定の `online_learning` に対応）。
    pub fn set_online_learning(&mut self, enabled: bool) {
        self.online_learning = enabled;
    }

    /// 確定結果からの学習が有効か。
    pub fn online_learning(&self) -> bool {
        self.online_learning
    }

    /// 機密入力欄かどうかを設定する。
    ///
    /// `true` の間は、自動ユーザー辞書登録も確定履歴学習も一切行わない
    /// （パスワード欄・シークレットモード・`IME_FLAG_NO_PERSONALIZED_LEARNING`）。
    pub fn set_learning_inhibited(&mut self, inhibited: bool) {
        self.learning_inhibited = inhibited;
    }

    /// 学習を止めているか。
    pub fn is_learning_inhibited(&self) -> bool {
        self.learning_inhibited
    }

    /// Character cursor position inside [`reading`](Self::reading) while composing.
    pub fn composing_cursor(&self) -> usize {
        self.cursor
    }

    /// Current state.
    pub fn state(&self) -> SessionState {
        self.state
    }

    /// Confirmed reading (hiragana) for the current input.
    pub fn reading(&self) -> &str {
        &self.reading
    }

    /// Pending (unconverted) romaji.
    pub fn pending_romaji(&self) -> &str {
        self.romaji.pending()
    }

    /// Converted segments of the current sentence.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Index of the focused segment.
    pub fn focused_segment(&self) -> usize {
        self.focused
    }

    /// Selected candidate index of `segment`.
    pub fn selected_candidate(&self, segment: usize) -> usize {
        self.selected.get(segment).copied().unwrap_or(0)
    }

    /// 各文節の選択候補インデックス列。
    pub fn selected_indices(&self) -> &[usize] {
        &self.selected
    }

    /// 各文節を手動操作したかのフラグ列。
    pub fn touched_flags(&self) -> &[bool] {
        &self.touched
    }

    // ---------------------------------------------------------------- keys

    /// Handles one key press.
    ///
    /// `surrounding_context` is the confirmed text before the cursor and
    /// `surrounding_context_after` the text after it (used by the stage-2 right context).
    pub fn process_key(
        &mut self,
        key: &KeyEvent,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        self.set_right_context(surrounding_context_after);
        // 英字/直接入力 mode: nothing is composed, so every key belongs to the application.
        if self.mode == InputMode::Alphanumeric {
            return UiUpdate::passthrough();
        }
        match self.state {
            SessionState::Idle => self.key_idle(key),
            SessionState::Composing => {
                self.key_composing(key, surrounding_context, converter, engine_status)
            }
            SessionState::LatinComposing => self.key_latin(key, converter),
            SessionState::LiveConverted => {
                self.key_live(key, surrounding_context, converter, engine_status)
            }
            SessionState::SegmentConverting => {
                self.key_segment(key, surrounding_context, converter)
            }
        }
    }

    /// Called by the frontend when its live-conversion timer expires.
    pub fn trigger_live_convert(
        &mut self,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        self.set_right_context(surrounding_context_after);
        if self.state != SessionState::Composing {
            return self.current_ui(false);
        }
        if self.reading.is_empty() {
            return self.empty_ui(false);
        }
        if !engine_status.is_usable() {
            return self
                .composing_ui(true)
                .aux("エンジン読み込み中…")
                .live_after(None);
        }
        if !self.romaji.is_ready_to_live_convert() {
            // Incomplete romaji (including a single bare "n"): wait for the next character.
            return self.composing_ui(true).live_after(None);
        }

        self.absorb_pending_romaji();
        let engine_segments = converter.segments_with_right_context(
            &self.reading,
            context(surrounding_context),
            &self.right_context,
        );
        if engine_segments.is_empty() {
            return self.composing_ui(true).live_after(None);
        }
        self.adopt_segments(engine_segments, converter);
        self.inject_english_candidates(converter);
        let converted: String = self
            .segments
            .iter()
            .filter_map(|segment| segment.candidates.first())
            .cloned()
            .collect();
        if converted == self.reading {
            self.segments.clear();
            self.selected.clear();
            self.focused = 0;
            // Nothing to show yet: stay in Composing without re-arming the timer.
            return self.composing_ui(true).live_after(None);
        }

        if self.live_ambiguous_candidates && self.has_ambiguous_segment() {
            self.focus_initial_segment(true);
        }
        self.state = SessionState::LiveConverted;
        self.current_ui(true)
    }

    // ----------------------------------------------------------- actions

    /// 論理入力アクション [`InputAction`] を 1 つ処理する。
    ///
    /// Desktop の物理キーは [`InputAction::Key`] として [`Session::process_key`] へそのまま
    /// 委譲し、Android のソフトキーボード（フリックかな / 「゛゜小」/ 文節タップ）は
    /// かな直接挿入や文節操作として実行する。`surrounding_context` はカーソル前、
    /// `surrounding_context_after` はカーソル後の確定済みテキスト（右文脈）。
    ///
    /// [`InputAction::SuggestEnglish`] と [`InputAction::RecordAcceptedEnglish`] は
    /// [`Converter::suggest_english_words`] / [`Converter::record_accepted_english`] へ委譲し、
    /// 変換状態を変えずに候補一覧だけを返す（`Alphanumeric` モードでもそのまま動く）。
    pub fn process_action(
        &mut self,
        action: &InputAction,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        self.set_right_context(surrounding_context_after);
        // 英字/直接入力 mode: かな挿入も文節操作も対象が無いのでアプリへ素通しする。
        // ただし物理キーと英単語予測（`SuggestEnglish` / `RecordAcceptedEnglish`）は通す。
        if self.mode == InputMode::Alphanumeric
            && !matches!(
                action,
                InputAction::Key(_)
                    | InputAction::SuggestEnglish { .. }
                    | InputAction::RecordAcceptedEnglish(_)
            )
        {
            return UiUpdate::passthrough();
        }
        match action {
            InputAction::Key(key) => self.process_key(
                key,
                surrounding_context,
                surrounding_context_after,
                converter,
                engine_status,
            ),
            InputAction::InsertKana(text) => {
                self.action_insert_kana(text, surrounding_context, converter)
            }
            InputAction::CycleKanaMark => self.action_transform_kana_mark(kana::cycle_kana_mark),
            InputAction::ApplySmall => self.action_transform_kana_mark(kana::apply_small),
            InputAction::MoveComposingCursor(delta) => self.action_move_composing_cursor(*delta),
            InputAction::SelectSegmentAtSurfaceOffset {
                offset,
                include_trailing_end,
            } => self.action_select_segment_at_surface_offset(*offset, *include_trailing_end),
            InputAction::Convert => {
                self.action_convert(surrounding_context, converter, engine_status)
            }
            InputAction::PreviousCandidate => self.action_previous_candidate(),
            InputAction::ResizeSegment(delta) => {
                self.action_resize_segment(*delta, surrounding_context, converter)
            }
            InputAction::FocusSegment(delta) => self.action_focus_segment(*delta),
            InputAction::SelectCandidate(index) => self.select_candidate(
                *index,
                surrounding_context,
                surrounding_context_after,
                converter,
            ),
            InputAction::ReplaceSegmentCandidate(index) => self.replace_segment_candidate(
                *index,
                surrounding_context,
                surrounding_context_after,
                converter,
            ),
            InputAction::Commit => self.action_commit(surrounding_context, converter),
            InputAction::Backspace => {
                self.action_backspace(surrounding_context, converter, engine_status)
            }
            InputAction::SuggestEnglish { prefix, limit } => {
                if !self.english_prediction {
                    return UiUpdate::passthrough();
                }
                suggest_english(prefix, *limit, converter)
            }
            InputAction::RecordAcceptedEnglish(word) => {
                if self.english_prediction && !word.trim().is_empty() {
                    converter.record_accepted_english(word);
                }
                UiUpdate::passthrough()
            }
        }
    }

    /// かな直接挿入（Android のフリック / QWERTY ソフトキーボード）。
    ///
    /// ライブ変換中は確定せず、読みを保ったまま `Composing` へ戻して続けて打てるようにする
    /// （Desktop の `key_live` と同じ）。文節変換中（変換キーで候補を選んでいる最中）と
    /// 一時英字入力中は、かなを打つ前に未確定を確定させる。`Composing` のカーソル位置へ
    /// `text` を差し込み、ローマ字の途中入力は捨てる（かな入力と混ざると自動英字切替が
    /// 壊れるため）。`text` が単独の濁点 / 半濁点（`゛` / `゜`）なら、直前 1 文字を
    /// 濁音 / 半濁音へ置き換える。
    fn action_insert_kana(
        &mut self,
        text: &str,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        let mut committed = String::new();
        let mut chars = text.chars();
        let is_kana_mark = matches!(
            (chars.next(), chars.next()),
            (Some(kana::DAKUTEN | kana::HANDAKUTEN), None)
        );
        match self.state {
            // 打ち続けたら確定…ではなく、読みを保って Composing へ戻す（打鍵で確定しない）。
            SessionState::LiveConverted => self.return_to_composing(),
            // 単独の濁点 / 半濁点は `CycleKanaMark` / `ApplySmall` と同じく直前の読みを変換する。
            // 文節変換中でも確定せず `Composing` へ戻す（確定して単独の「゛」が入るのを防ぐ）。
            SessionState::SegmentConverting if is_kana_mark => self.return_to_composing(),
            SessionState::SegmentConverting | SessionState::LatinComposing => {
                committed = self.commit_pending(context(surrounding_context), converter);
            }
            _ => {}
        }
        if text.is_empty() {
            let mut update = self.current_ui(true);
            if !committed.is_empty() {
                update.commit_text = Some(committed);
            }
            return update;
        }

        self.state = SessionState::Composing;
        self.raw_romaji.clear();
        self.romaji.reset();

        let mut chars = text.chars();
        match (chars.next(), chars.next()) {
            (Some(kana::DAKUTEN), None) => {
                self.apply_mark(kana::apply_dakuten, kana::DAKUTEN);
            }
            (Some(kana::HANDAKUTEN), None) => {
                self.apply_mark(kana::apply_handakuten, kana::HANDAKUTEN);
            }
            _ => self.insert_at_cursor(text),
        }

        let mut update = self.composing_ui(true);
        if !committed.is_empty() {
            update.commit_text = Some(committed);
        }
        update
    }

    /// カーソル直前の 1 文字を `map`（[`kana::cycle_kana_mark`] や [`kana::apply_small`]）で変換する。
    ///
    /// 文節変換 / ライブ変換の最中は、読みを保ったまま `Composing` へ戻してから変換する
    /// （確定済みテキストの書き換えは `deleteSurroundingText` を伴うため、セッションが
    /// 未確定のまま扱える範囲に留める）。
    fn action_transform_kana_mark(&mut self, map: fn(char) -> Option<char>) -> UiUpdate {
        match self.state {
            SessionState::Idle | SessionState::LatinComposing => UiUpdate::passthrough(),
            SessionState::LiveConverted | SessionState::SegmentConverting => {
                self.return_to_composing();
                self.transform_previous_char(map)
            }
            SessionState::Composing => {
                self.absorb_pending_romaji();
                self.transform_previous_char(map)
            }
        }
    }

    /// カーソル直前の 1 文字を `map` で置換する（変化しなければ何もしない）。
    fn transform_previous_char(&mut self, map: fn(char) -> Option<char>) -> UiUpdate {
        if self.cursor > 0 {
            let index = self.cursor - 1;
            let next = self.reading.chars().nth(index).and_then(map);
            if let Some(next) = next {
                self.replace_char_at(index, next);
                // 文字種が変わると生ローマ字は現在の読みを説明しない。
                self.raw_romaji.clear();
            }
        }
        self.composing_ui(true)
    }

    /// 未確定読みの中のカーソル移動（文字単位）。
    ///
    /// 変換中は読みを保ったまま `Composing` へ戻して移動する。読みの途中にカーソルがある
    /// 間はライブ変換タイマーを張らない（[`Session::composing_ui`] が判定する）。
    fn action_move_composing_cursor(&mut self, delta: i32) -> UiUpdate {
        match self.state {
            SessionState::Idle | SessionState::LatinComposing => return self.current_ui(false),
            SessionState::LiveConverted | SessionState::SegmentConverting => {
                self.return_to_composing();
            }
            SessionState::Composing => {}
        }
        self.raw_romaji.clear();
        self.absorb_pending_romaji();
        let len = self.reading_len() as i64;
        self.cursor = (self.cursor as i64 + i64::from(delta)).clamp(0, len) as usize;
        self.composing_ui(true)
    }

    /// エディタ上でタップされた未確定テキスト位置から文節を選び、その文節を注目させる。
    fn action_select_segment_at_surface_offset(
        &mut self,
        offset: usize,
        include_trailing_end: bool,
    ) -> UiUpdate {
        if !matches!(
            self.state,
            SessionState::LiveConverted | SessionState::SegmentConverting
        ) {
            return self.current_ui(false);
        }
        let surfaces: Vec<String> = self
            .segments
            .iter()
            .enumerate()
            .map(|(index, segment)| segment.surface(self.selected_candidate(index)).to_string())
            .collect();
        let Some(index) = segment_editor::segment_index_for_surface_offset(
            &surfaces,
            offset,
            include_trailing_end,
        ) else {
            return self.current_ui(true);
        };
        self.state = SessionState::SegmentConverting;
        self.focused = index;
        self.segment_ui(true)
    }

    /// 「変換」キー: 変換開始、または文節変換中の次候補。
    fn action_convert(
        &mut self,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        match self.state {
            SessionState::Idle | SessionState::LatinComposing => self.current_ui(false),
            SessionState::Composing => {
                if !self.romaji.is_ready_to_convert() {
                    // 未完成の子音（`k` / `vim`）: 英単語として確定できるならそちらへ進む。
                    if let Some(update) = self.try_english_segment_on_space(converter) {
                        return update;
                    }
                    return self.composing_ui(true).live_after(None);
                }
                self.start_segment_conversion(surrounding_context, converter, engine_status)
            }
            SessionState::LiveConverted => {
                self.state = SessionState::SegmentConverting;
                self.focus_initial_segment(self.ambiguous_focus);
                self.current_ui(true)
            }
            SessionState::SegmentConverting => {
                self.cycle_candidate(true);
                self.segment_ui(true)
            }
        }
    }

    /// 「変換」キーの上フリック: 文節変換中に 1 つ前の候補へ戻る。
    ///
    /// 先頭の候補では末尾へ巡回する（連打で行き過ぎた候補を 1 つずつ戻せる）。
    /// 変換中でなければ何もしない（読みを勝手に確定しない）。
    fn action_previous_candidate(&mut self) -> UiUpdate {
        if self.state != SessionState::SegmentConverting {
            return self.current_ui(false);
        }
        self.cycle_candidate(false);
        self.segment_ui(true)
    }

    /// 注目文節の区切り伸縮（`-1` で縮める、`+1` で伸ばす）。
    fn action_resize_segment(
        &mut self,
        delta: i32,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        if self.state != SessionState::SegmentConverting {
            return self.current_ui(false);
        }
        self.resize_segment(delta, context(surrounding_context), converter);
        self.segment_ui(true)
    }

    /// 注目文節の左右移動（`-1` で前、`+1` で次）。
    fn action_focus_segment(&mut self, delta: i32) -> UiUpdate {
        if self.state != SessionState::SegmentConverting || self.segments.is_empty() {
            return self.current_ui(false);
        }
        let last = (self.segments.len() - 1) as i64;
        self.focused = (self.focused as i64 + i64::from(delta)).clamp(0, last) as usize;
        self.segment_ui(true)
    }

    /// 未確定の内容を確定する（`Idle` では何もせずアプリへ委譲）。
    fn action_commit(
        &mut self,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        if self.state == SessionState::Idle {
            return UiUpdate::passthrough();
        }
        let text = self.commit_pending(context(surrounding_context), converter);
        if text.is_empty() {
            return self.empty_ui(true);
        }
        self.commit_ui(text, true)
    }

    /// 1 文字削除。未確定の内容は各状態の既存キー処理（読みの 1 文字削除 / 文節解除）に任せ、
    /// `Idle` では削除せず `handled = false` でエディタへ委譲する。
    fn action_backspace(
        &mut self,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        let key = KeyEvent::plain(KeyCode::Backspace);
        match self.state {
            SessionState::Idle => UiUpdate::passthrough(),
            SessionState::Composing => {
                self.key_composing(&key, surrounding_context, converter, engine_status)
            }
            SessionState::LatinComposing => self.key_latin(&key, converter),
            SessionState::LiveConverted => {
                self.key_live(&key, surrounding_context, converter, engine_status)
            }
            SessionState::SegmentConverting => {
                self.key_segment(&key, surrounding_context, converter)
            }
        }
    }

    /// Candidate picked directly (mouse click, or a frontend that renders its own list).
    pub fn select_candidate(
        &mut self,
        index: usize,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        self.set_right_context(surrounding_context_after);
        match self.state {
            SessionState::Idle | SessionState::LatinComposing => self.current_ui(false),
            SessionState::SegmentConverting => {
                self.pick_candidate_index(index, surrounding_context, converter)
            }
            SessionState::LiveConverted if self.has_live_candidates() => {
                self.state = SessionState::SegmentConverting;
                self.pick_candidate_index(index, surrounding_context, converter)
            }
            SessionState::LiveConverted | SessionState::Composing => {
                if self.reading.is_empty() {
                    return self.current_ui(false);
                }
                self.absorb_pending_romaji();
                let text = self.reading.clone();
                let candidates = converter.convert_with_right_context(
                    &text,
                    context(surrounding_context),
                    &self.right_context,
                );
                let Some(chosen) = candidates.get(index).cloned() else {
                    return self.current_ui(true);
                };
                self.learn_sentence(context(surrounding_context), &text, &candidates, index, converter);
                self.reset_state();
                self.commit_ui(chosen, true)
            }
        }
    }

    /// Application lost focus: drop the pending input without committing anything.
    pub fn focus_out(&mut self) -> UiUpdate {
        let handled = self.state != SessionState::Idle;
        self.reset_state();
        self.learning_inhibited = false;
        self.empty_ui(handled)
    }

    /// Explicit reset (`Request::Reset`).
    pub fn reset(&mut self) -> UiUpdate {
        let handled = self.state != SessionState::Idle;
        self.reset_state();
        self.learning_inhibited = false;
        self.empty_ui(handled)
    }

    /// Current [`InputMode`].
    pub fn input_mode(&self) -> InputMode {
        self.mode
    }

    /// Switches to `mode` (`Request::SetInputMode`).
    ///
    /// A mode key pressed mid-composition commits what is already typed instead of dropping it
    /// (matching MS-IME: 変換中に半角/全角を押すと確定してから切り替わる), then the session is
    /// cleared. In [`InputMode::Alphanumeric`] every later key is passed through untouched, which
    /// is what makes 英数 / 半角全角 actually stop Japanese input rather than only relabel it.
    pub fn set_input_mode(&mut self, mode: InputMode) -> UiUpdate {
        if mode == self.mode {
            return self.current_ui(false);
        }
        // `commit_reading_as_hiragana` resets the state machine, so clearing here would drop the
        // pending romaji a second time (and, in `LatinComposing`, the typed latin text).
        let update = if self.state == SessionState::Idle {
            self.empty_ui(true)
        } else {
            self.commit_reading_as_hiragana()
        };
        self.mode = mode;
        update.mode(mode).handled(true)
    }

    /// Toggles between [`InputMode::Hiragana`] and [`InputMode::Alphanumeric`].
    pub fn toggle_input_mode(&mut self) -> UiUpdate {
        self.set_input_mode(self.mode.toggled())
    }

    // ------------------------------------------------------------- handlers

    fn key_idle(&mut self, key: &KeyEvent) -> UiUpdate {
        if key.modifiers.has_command() {
            return UiUpdate::passthrough();
        }
        match &key.code {
            KeyCode::Char(c) if self.shift_latin && is_latin_trigger(*c, key.modifiers.shift) => {
                self.enter_latin(latin_char(*c, key.modifiers.shift), None)
            }
            KeyCode::Char(c) if is_typing_char(*c, key) => {
                self.state = SessionState::Composing;
                self.reading.clear();
                self.cursor = 0;
                self.begin_typing(*c);
                self.composing_ui(true)
            }
            _ => UiUpdate::passthrough(),
        }
    }

    fn key_latin(&mut self, key: &KeyEvent, converter: &dyn Converter) -> UiUpdate {
        if key.modifiers.has_command() {
            return self.latin_ui(false);
        }
        match &key.code {
            KeyCode::Char(c) if is_latin_char(*c) => {
                let ch = latin_char(*c, key.modifiers.shift);
                if key.modifiers.shift && ch.is_ascii_uppercase() {
                    self.auto_latin = false;
                }
                self.reading.push(ch);
                if let Some(update) = self.maybe_return_to_japanese_from_latin(converter) {
                    return update;
                }
                self.latin_ui(true)
            }
            KeyCode::Backspace => {
                self.reading.pop();
                if self.reading.is_empty() {
                    self.reset_state();
                    return self.empty_ui(true);
                }
                self.latin_ui(true)
            }
            KeyCode::Escape => {
                self.reset_state();
                self.empty_ui(true)
            }
            KeyCode::Enter | KeyCode::F10 => {
                let text = std::mem::take(&mut self.reading);
                self.reset_state();
                if text.is_empty() {
                    return self.empty_ui(false);
                }
                self.commit_ui(text, true)
            }
            KeyCode::Space => {
                let mut text = std::mem::take(&mut self.reading);
                self.reset_state();
                text.push(' ');
                self.commit_ui(text, true)
            }
            KeyCode::F9 => {
                let text = ascii_to_fullwidth(&std::mem::take(&mut self.reading));
                self.reset_state();
                if text.is_empty() {
                    return self.empty_ui(false);
                }
                self.commit_ui(text, true)
            }
            _ => self.latin_ui(false),
        }
    }

    fn enter_latin(&mut self, first: char, committed_prefix: Option<String>) -> UiUpdate {
        self.reset_state();
        self.state = SessionState::LatinComposing;
        self.reading.push(first);
        let mut update = self.latin_ui(true);
        if let Some(prefix) = committed_prefix.filter(|s| !s.is_empty()) {
            update.commit_text = Some(prefix);
        }
        update
    }

    fn key_composing(
        &mut self,
        key: &KeyEvent,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        if key.modifiers.has_command() {
            return self.composing_ui(false);
        }
        match &key.code {
            KeyCode::Char(c) if self.shift_latin && is_latin_trigger(*c, key.modifiers.shift) => {
                self.absorb_pending_romaji();
                let prev = std::mem::take(&mut self.reading);
                self.enter_latin(latin_char(*c, key.modifiers.shift), Some(prev))
            }
            KeyCode::Char(c) if is_typing_char(*c, key) => {
                self.begin_typing(*c);
                if let Some(update) = self.maybe_auto_switch_latin(converter) {
                    return update;
                }
                self.composing_ui(true)
            }
            KeyCode::Char(c) if c.is_ascii_graphic() => {
                // Commit the pending Japanese reading followed by the literal ASCII char (e.g.
                // digits or symbols) so text order never scrambles.
                self.absorb_pending_romaji();
                let mut text = std::mem::take(&mut self.reading);
                text.push(*c);
                self.reset_state();
                self.commit_ui(text, true)
            }
            KeyCode::Backspace => {
                let was_at_end = self.cursor >= self.reading_len();
                let pending_len = self.romaji.pending().len();
                if self.romaji.backspace() {
                    if was_at_end {
                        let removed = pending_len.saturating_sub(self.romaji.pending().len());
                        for _ in 0..removed {
                            self.raw_romaji.pop();
                        }
                    } else {
                        self.raw_romaji.clear();
                    }
                    self.reabsorb_romaji_at_cursor();
                    if self.reading.is_empty() && self.romaji.is_empty() {
                        self.reset_state();
                        return self.empty_ui(true);
                    }
                    return self.composing_ui(true);
                }
                if self.cursor > 0 {
                    // Once an already-converted kana is deleted, stop tracking raw romaji for this
                    // composition so auto-English never mismatches the edited text.
                    self.raw_romaji.clear();
                    let (mut prefix, suffix) = self.split_reading_at_cursor();
                    if prefix.pop().is_some() {
                        self.romaji.reabsorb_suffix(&mut prefix);
                        self.cursor = prefix.chars().count();
                        prefix.push_str(&suffix);
                        self.reading = prefix;
                        if self.reading.is_empty() && self.romaji.is_empty() {
                            self.reset_state();
                            return self.empty_ui(true);
                        }
                        return self.composing_ui(true);
                    }
                }
                if !self.reading.is_empty() || !self.romaji.is_empty() {
                    return self.composing_ui(true).live_after(None);
                }
                UiUpdate::passthrough()
            }
            KeyCode::Delete => {
                if !self.romaji.is_empty() {
                    self.raw_romaji.clear();
                    self.absorb_pending_romaji();
                }
                if self.cursor < self.reading_len() {
                    self.raw_romaji.clear();
                    let (mut prefix, suffix) = self.split_reading_at_cursor();
                    let mut chars = suffix.chars();
                    let _ = chars.next();
                    prefix.push_str(chars.as_str());
                    self.reading = prefix;
                    if self.reading.is_empty() && self.romaji.is_empty() {
                        self.reset_state();
                        return self.empty_ui(true);
                    }
                    return self.composing_ui(true);
                }
                self.composing_ui(true).live_after(None)
            }
            KeyCode::Left if !key.modifiers.shift => {
                self.raw_romaji.clear();
                self.absorb_pending_romaji();
                self.cursor = self.cursor.saturating_sub(1);
                self.composing_ui(true).live_after(None)
            }
            KeyCode::Right if !key.modifiers.shift => {
                self.raw_romaji.clear();
                self.absorb_pending_romaji();
                let len = self.reading_len();
                if self.cursor < len {
                    self.cursor += 1;
                }
                self.composing_ui(true).live_after(None)
            }
            KeyCode::Home => {
                self.raw_romaji.clear();
                self.absorb_pending_romaji();
                self.cursor = 0;
                self.composing_ui(true).live_after(None)
            }
            KeyCode::End => {
                self.raw_romaji.clear();
                self.absorb_pending_romaji();
                self.cursor = self.reading_len();
                self.composing_ui(true).live_after(None)
            }
            KeyCode::Escape => {
                self.reset_state();
                self.empty_ui(true)
            }
            KeyCode::Enter if key.modifiers.shift => self.commit_reading_as_hiragana(),
            KeyCode::Enter => {
                self.absorb_pending_romaji();
                let text = std::mem::take(&mut self.reading);
                if text.is_empty() {
                    self.reset_state();
                    return self.empty_ui(false);
                }
                self.reset_state();
                self.commit_ui(text, true)
            }
            KeyCode::Muhenkan => self.composing_ui(true).live_after(None),
            KeyCode::F6 => self.commit_reading_as_hiragana(),
            KeyCode::F7 => self.commit_reading_as_katakana(),
            KeyCode::F9 => self.commit_raw_ascii(true),
            KeyCode::F10 => self.commit_raw_ascii(false),
            KeyCode::Space | KeyCode::Henkan => {
                if !self.romaji.is_ready_to_convert() {
                    // Pending consonant (e.g. "git", "linux", "vim"): if the raw ASCII matches a
                    // known English word, promote it into English conversion instead of stalling.
                    if let Some(update) = self.try_english_segment_on_space(converter) {
                        return update;
                    }
                    // Otherwise an incomplete syllable ("k", "ky") cannot be converted yet; keeping
                    // it in Composing avoids stranding it in the romaji buffer during segment mode.
                    return self.composing_ui(true).live_after(None);
                }
                self.start_segment_conversion(surrounding_context, converter, engine_status)
            }
            _ => self.composing_ui(false),
        }
    }

    fn key_live(
        &mut self,
        key: &KeyEvent,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        if key.modifiers.has_command() {
            return self.current_ui(false);
        }
        let has_live_candidates = self.has_live_candidates();
        let shift = key.modifiers.shift;
        match &key.code {
            KeyCode::Char(c) if self.shift_latin && is_latin_trigger(*c, shift) => {
                let text = self.commit_segments(context(surrounding_context), converter);
                self.enter_latin(latin_char(*c, shift), Some(text))
            }
            KeyCode::Char(c)
                if has_live_candidates && c.is_ascii_digit() && !shift && *c != '0' =>
            {
                self.state = SessionState::SegmentConverting;
                self.key_segment(key, surrounding_context, converter)
            }
            KeyCode::Char(c) if is_typing_char(*c, key) => {
                // Typing through a live conversion returns to Composing without committing.
                self.state = SessionState::Composing;
                self.segments.clear();
                self.selected.clear();
                self.touched.clear();
                self.focused = 0;
                self.cursor = self.reading_len();
                self.begin_typing(*c);
                self.composing_ui(true)
            }
            KeyCode::Char(c) if c.is_ascii_graphic() => {
                let mut text = self.commit_segments(context(surrounding_context), converter);
                text.push(*c);
                self.commit_ui(text, true)
            }
            KeyCode::Enter if shift => self.commit_reading_as_hiragana(),
            KeyCode::Enter => {
                let text = self.commit_segments(context(surrounding_context), converter);
                self.commit_ui(text, true)
            }
            KeyCode::Space
            | KeyCode::Down
            | KeyCode::PageDown
            | KeyCode::Up
            | KeyCode::PageUp
            | KeyCode::Right
            | KeyCode::Left
            | KeyCode::Tab
                if has_live_candidates =>
            {
                self.state = SessionState::SegmentConverting;
                self.key_segment(key, surrounding_context, converter)
            }
            KeyCode::Space | KeyCode::Down => {
                self.state = SessionState::SegmentConverting;
                self.focus_initial_segment(self.ambiguous_focus);
                self.current_ui(true)
            }
            KeyCode::Tab => {
                self.state = SessionState::SegmentConverting;
                self.focus_initial_segment(true);
                self.current_ui(true)
            }
            // ライブ変換中の ⌫ は「変換の取り消し」ではなく 1 文字削除。読みを保ったまま
            // `Composing` へ戻して、かな入力と同じ削除処理へ流す（削除後にタイマーも張り直す）。
            KeyCode::Backspace => {
                self.return_to_composing();
                self.key_composing(key, surrounding_context, converter, engine_status)
            }
            KeyCode::Escape | KeyCode::Muhenkan => {
                self.state = SessionState::Composing;
                self.segments.clear();
                self.selected.clear();
                self.touched.clear();
                self.focused = 0;
                self.cursor = self.reading_len();
                // Do not re-arm live conversion after an explicit cancel so the user can commit
                // the hiragana reading with Enter without fighting the timer.
                self.composing_ui(true).live_after(None)
            }
            KeyCode::F6 => self.commit_reading_as_hiragana(),
            KeyCode::F7 => self.commit_reading_as_katakana(),
            KeyCode::F9 => self.commit_raw_ascii(true),
            KeyCode::F10 => self.commit_raw_ascii(false),
            _ => self.current_ui(false),
        }
    }

    fn key_segment(
        &mut self,
        key: &KeyEvent,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        let shift = key.modifiers.shift;
        if key.modifiers.has_command() {
            return self.current_ui(false);
        }
        match &key.code {
            KeyCode::Char(c) if c.is_ascii_digit() && !shift && *c != '0' => {
                let index = (*c as u8 - b'1') as usize;
                self.pick_candidate_index(index, surrounding_context, converter)
            }
            KeyCode::Char(c) if self.shift_latin && is_latin_trigger(*c, shift) => {
                let text = self.commit_segments(context(surrounding_context), converter);
                self.enter_latin(latin_char(*c, shift), Some(text))
            }
            KeyCode::Char(c) if is_typing_char_for_typing(*c, shift) => {
                // Commit (and learn) the current sentence, then start a fresh composing buffer.
                let text = self.commit_segments(context(surrounding_context), converter);
                self.state = SessionState::Composing;
                self.begin_typing(*c);
                let mut update = self.composing_ui(true);
                update.commit_text = Some(text);
                update
            }
            KeyCode::Char(c) if c.is_ascii_graphic() => {
                let mut text = self.commit_segments(context(surrounding_context), converter);
                text.push(*c);
                self.commit_ui(text, true)
            }
            KeyCode::Space if shift => {
                // Shift + Space walks back through the candidates like Up / PageUp.
                self.cycle_candidate(false);
                self.segment_ui(true)
            }
            KeyCode::Space | KeyCode::Down | KeyCode::PageDown => {
                self.cycle_candidate(true);
                self.segment_ui(true)
            }
            KeyCode::Up | KeyCode::PageUp => {
                self.cycle_candidate(false);
                self.segment_ui(true)
            }
            KeyCode::Right if shift => {
                self.resize_segment(1, context(surrounding_context), converter);
                self.segment_ui(true)
            }
            KeyCode::Left if shift => {
                self.resize_segment(-1, context(surrounding_context), converter);
                self.segment_ui(true)
            }
            KeyCode::Right => {
                if self.focused + 1 < self.segments.len() {
                    self.focused += 1;
                }
                self.segment_ui(true)
            }
            KeyCode::Left => {
                self.focused = self.focused.saturating_sub(1);
                self.segment_ui(true)
            }
            KeyCode::Tab if shift => {
                self.jump_ambiguous(false);
                self.segment_ui(true)
            }
            KeyCode::Tab => {
                self.jump_ambiguous(true);
                self.segment_ui(true)
            }
            KeyCode::Enter if shift => self.commit_reading_as_hiragana(),
            KeyCode::Enter => {
                let text = self.commit_segments(context(surrounding_context), converter);
                self.commit_ui(text, true)
            }
            KeyCode::Escape | KeyCode::Backspace | KeyCode::Muhenkan => {
                self.state = SessionState::Composing;
                self.segments.clear();
                self.selected.clear();
                self.touched.clear();
                self.focused = 0;
                self.cursor = self.reading_len();
                self.composing_ui(true).live_after(None)
            }
            KeyCode::F6 => self.commit_reading_as_hiragana(),
            KeyCode::F7 => self.commit_reading_as_katakana(),
            KeyCode::F9 => self.commit_raw_ascii(true),
            KeyCode::F10 => self.commit_raw_ascii(false),
            _ => self.segment_ui(false),
        }
    }

    // ------------------------------------------------------------- helpers

    /// カーソル直前の 1 文字を `transform` で置き換える。
    ///
    /// 読みが空なら `fallback` を単独文字として挿入し、読みの先頭にカーソルがあるときは
    /// 直前文字が無いので何もしない（Android の `applyMark` と同じ規則）。
    /// 置換ではなく挿入した場合も含めて、何か書いたら `true`。
    fn apply_mark(&mut self, transform: fn(char) -> Option<char>, fallback: char) -> bool {
        if self.reading.is_empty() {
            let mut buf = [0u8; 4];
            self.insert_at_cursor(fallback.encode_utf8(&mut buf));
            return true;
        }
        if self.cursor == 0 {
            return false;
        }
        let index = self.cursor - 1;
        let replaced = self
            .reading
            .chars()
            .nth(index)
            .and_then(transform)
            .map(|next| self.replace_char_at(index, next));
        if replaced.is_some() {
            return true;
        }
        let mut buf = [0u8; 4];
        self.insert_at_cursor(fallback.encode_utf8(&mut buf));
        true
    }

    /// 読みの `char_index` 番目を `ch` に置き換える（範囲外なら何もしない）。
    fn replace_char_at(&mut self, char_index: usize, ch: char) {
        let mut chars: Vec<char> = self.reading.chars().collect();
        if char_index >= chars.len() {
            return;
        }
        chars[char_index] = ch;
        self.reading = chars.into_iter().collect();
    }

    /// 文節変換 / ライブ変換を解除し、読みを保ったまま `Composing` へ戻す。
    ///
    /// 読みが空なら `Idle` に落とす（空の `Composing` を残さない）。
    fn return_to_composing(&mut self) {
        self.segments.clear();
        self.selected.clear();
        self.touched.clear();
        self.focused = 0;
        self.cursor = self.reading_len();
        self.state = if self.reading.is_empty() {
            SessionState::Idle
        } else {
            SessionState::Composing
        };
    }

    /// 未確定の内容を確定して文字列で返す（セッションは `Idle` に戻る）。
    ///
    /// 文節変換 / ライブ変換は選択中の表記を学習しながら確定し、読み・ラテン入力・
    /// ローマ字の途中入力はそのまま確定する。
    fn commit_pending(&mut self, surrounding_context: &str, converter: &dyn Converter) -> String {
        if matches!(
            self.state,
            SessionState::LiveConverted | SessionState::SegmentConverting
        ) && !self.segments.is_empty()
        {
            return self.commit_segments(surrounding_context, converter);
        }
        self.absorb_pending_romaji();
        let text = std::mem::take(&mut self.reading);
        self.reset_state();
        text
    }

    fn reading_len(&self) -> usize {
        self.reading.chars().count()
    }

    fn split_reading_at_cursor(&self) -> (String, String) {
        let len = self.reading_len();
        let pos = self.cursor.min(len);
        if pos == len {
            return (self.reading.clone(), String::new());
        }
        let byte_idx = self
            .reading
            .char_indices()
            .nth(pos)
            .map(|(i, _)| i)
            .unwrap_or(self.reading.len());
        (
            self.reading[..byte_idx].to_string(),
            self.reading[byte_idx..].to_string(),
        )
    }

    fn insert_at_cursor(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let len = self.reading_len();
        if self.cursor >= len {
            self.reading.push_str(text);
            self.cursor = self.reading_len();
        } else {
            let (mut prefix, suffix) = self.split_reading_at_cursor();
            prefix.push_str(text);
            self.cursor = prefix.chars().count();
            prefix.push_str(&suffix);
            self.reading = prefix;
        }
    }

    fn reabsorb_romaji_at_cursor(&mut self) {
        let (mut prefix, suffix) = self.split_reading_at_cursor();
        self.romaji.reabsorb_suffix(&mut prefix);
        self.cursor = prefix.chars().count();
        prefix.push_str(&suffix);
        self.reading = prefix;
    }

    /// Inserts one typed character (romaji or full-width kana) at the composing cursor.
    fn begin_typing(&mut self, c: char) {
        let at_end = self.cursor >= self.reading_len();
        if is_romaji_char(c) {
            if at_end && c.is_ascii_alphabetic() {
                // Only keep raw_romaji clean when we started from empty or already tracking ASCII.
                if self.reading.is_empty() && self.romaji.is_empty() || !self.raw_romaji.is_empty() {
                    self.raw_romaji.push(c);
                }
            } else {
                self.raw_romaji.clear();
            }
            let kana = self.romaji.input(c);
            self.insert_at_cursor(&kana);
        } else {
            self.raw_romaji.clear();
            let mut buf = [0u8; 4];
            self.insert_at_cursor(c.encode_utf8(&mut buf));
        }
    }

    /// Returns from auto-entered `LatinComposing` to Japanese `Composing` when the user seamlessly
    /// continues typing Japanese after an English word (e.g. `rustnobenkyouhou` → commit `rust`,
    /// compose `のべんきょうほう`; `gitno...` → commit `git`, compose `の...`).
    ///
    /// Explicit `Shift + letter` Latin sessions (`auto_latin == false`) never auto-split, so
    /// arbitrary proper nouns and identifiers (e.g. `Pokemon`, `Warhammer`, `Ratatui`) stay intact.
    ///
    /// Additional guards against false splits:
    /// - valid English continuations (`rustup`, `dockerfile`, `github`) via `has_english_prefix`
    /// - English inflections (`rusted`, `rusting`, `rusty`, `tests`) because those suffixes do not
    ///   form pure hiragana
    /// - identifiers / paths / numbers / CamelCase (`rust_no`, `nayuta-desktop`, `rustHub`)
    fn maybe_return_to_japanese_from_latin(
        &mut self,
        converter: &dyn Converter,
    ) -> Option<UiUpdate> {
        if !self.auto_latin
            || !self.auto_return_to_japanese
            || self.auto_english == AutoEnglishMode::Off
        {
            return None;
        }
        // Only plain alphabetic words split back into Japanese; symbols or digits indicate
        // code, paths, identifiers, or URLs.
        if self.reading.len() < 5 || !self.reading.bytes().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        if converter.has_english_prefix(&self.reading) {
            return None;
        }

        // Look for the longest known English word prefix (>= 3 chars) followed by a lowercase
        // suffix (>= 2 chars) that converts cleanly to pure hiragana with no pending buffer.
        let total = self.reading.len();
        for split in (3..=total - 2).rev() {
            let (prefix, suffix) = self.reading.split_at(split);
            if !suffix.bytes().all(|b| b.is_ascii_lowercase()) {
                continue;
            }
            if converter.english_word(prefix).is_none() {
                continue;
            }
            if let Some(kana) = pure_hiragana_from_romaji(suffix) {
                let committed = prefix.to_string();
                let raw = suffix.to_string();
                self.reset_state();
                self.state = SessionState::Composing;
                self.reading = kana;
                self.cursor = self.reading_len();
                self.raw_romaji = raw;
                let mut update = self.composing_ui(true);
                update.commit_text = Some(committed);
                return Some(update);
            }
        }
        None
    }

    /// Switches to `LatinComposing` immediately when `AutoEnglishMode::Auto` is active, the typed
    /// ASCII sequence has at least 3 letters, Japanese romaji conversion has already broken (an
    /// ASCII letter leaked into `reading`), and either:
    /// - the word list recognizes the current sequence as an English prefix (`cmake`, `rust`), or
    /// - the preceding sequence (`len - 1 >= 3`) is an exact English word whose trailing consonant
    ///   just leaked when the user started typing Japanese after it (`gitn` → `gitno`, `linuxn` →
    ///   `linuxno`).
    fn maybe_auto_switch_latin(&mut self, converter: &dyn Converter) -> Option<UiUpdate> {
        if self.auto_english != AutoEnglishMode::Auto {
            return None;
        }
        if self.raw_romaji.len() < 3
            || !self.raw_romaji.bytes().all(|b| b.is_ascii_alphabetic())
        {
            return None;
        }
        if !has_romaji_break(&self.reading) {
            return None;
        }
        let matches_prefix = converter.has_english_prefix(&self.raw_romaji);
        let matches_preceding_word = self.raw_romaji.len() >= 4
            && converter
                .english_word(&self.raw_romaji[..self.raw_romaji.len() - 1])
                .is_some();
        if !matches_prefix && !matches_preceding_word {
            return None;
        }
        let latin = std::mem::take(&mut self.raw_romaji);
        self.reset_state();
        self.state = SessionState::LatinComposing;
        self.auto_latin = true;
        self.reading = latin;
        Some(self.latin_ui(true))
    }

    /// Promotes a pending-consonant English word (e.g. `git`, `linux`, `vim`) on `Space`.
    fn try_english_segment_on_space(&mut self, converter: &dyn Converter) -> Option<UiUpdate> {
        if self.auto_english == AutoEnglishMode::Off || self.raw_romaji.len() < 3 {
            return None;
        }
        let canonical = converter.english_word(&self.raw_romaji)?;
        let raw = self.raw_romaji.clone();
        self.absorb_pending_romaji();
        let fallback = self.reading.clone();
        let mut candidates = Vec::new();
        candidates.push(raw.clone());
        if canonical != raw {
            candidates.push(canonical);
        }
        if !fallback.is_empty() && !candidates.contains(&fallback) {
            candidates.push(fallback);
        }
        let len = self.reading.chars().count().max(1);
        self.segments = vec![Segment {
            start: 0,
            end: len,
            candidates,
            ambiguous: false,
            ambiguity_score: f32::NEG_INFINITY,
        }];
        self.selected = vec![0];
        self.touched = vec![false];
        self.focused = 0;
        self.state = SessionState::SegmentConverting;
        Some(self.current_ui(true))
    }

    /// Injects matching English candidates when `AutoEnglishMode != Off`.
    fn inject_english_candidates(&mut self, converter: &dyn Converter) {
        if self.auto_english == AutoEnglishMode::Off || self.raw_romaji.len() < 3 {
            return;
        }
        let Some(canonical) = converter.english_word(&self.raw_romaji) else {
            return;
        };
        let romaji_broken = has_romaji_break(&self.reading);
        // For pure-hiragana words (e.g. `made`, `home`, `code`), require >= 4 chars so short
        // particles/words (`no`, `to`, `are`) stay undisturbed, and place English after the top
        // Japanese candidate. When romaji broke (e.g. `Candidates` mode on `cmake`/`rust`), put
        // English first.
        if !romaji_broken && self.raw_romaji.len() < 4 {
            return;
        }
        let mut english_forms = Vec::new();
        english_forms.push(self.raw_romaji.clone());
        if canonical != self.raw_romaji {
            english_forms.push(canonical);
        }
        if romaji_broken {
            let len = self.reading.chars().count().max(1);
            let mut candidates = english_forms;
            for seg_cand in self
                .segments
                .first()
                .map(|s| s.candidates.as_slice())
                .unwrap_or(&[])
            {
                if !candidates.contains(seg_cand) {
                    candidates.push(seg_cand.clone());
                }
            }
            self.segments = vec![Segment {
                start: 0,
                end: len,
                candidates,
                ambiguous: false,
                ambiguity_score: f32::NEG_INFINITY,
            }];
            self.selected = vec![0];
            self.touched = vec![false];
            self.focused = 0;
        } else if self.segments.len() == 1 {
            let cands = &mut self.segments[0].candidates;
            let insert_at = cands.len().min(1);
            let mut offset = 0;
            for form in english_forms {
                if !cands.contains(&form) {
                    cands.insert(insert_at + offset, form);
                    offset += 1;
                }
            }
        }
    }

    fn commit_raw_ascii(&mut self, fullwidth: bool) -> UiUpdate {
        let base = if !self.raw_romaji.is_empty() {
            std::mem::take(&mut self.raw_romaji)
        } else {
            self.absorb_pending_romaji();
            std::mem::take(&mut self.reading)
        };
        self.reset_state();
        if base.is_empty() {
            return self.empty_ui(false);
        }
        let text = if fullwidth {
            ascii_to_fullwidth(&base)
        } else {
            base
        };
        self.commit_ui(text, true)
    }

    /// Folds the pending romaji into the reading.
    ///
    /// A trailing `n` / `nn` is displayed as ん and therefore committed as ん; any other
    /// incomplete syllable (`k`, `ky`, `tch`) is kept verbatim so an Enter or F6/F7 commit never
    /// silently drops typed characters.
    fn absorb_pending_romaji(&mut self) {
        let pending = self.romaji.take_pending();
        if pending.is_empty() {
            return;
        }
        if pending == "n" || pending == "nn" {
            self.insert_at_cursor("ん");
        } else {
            self.insert_at_cursor(&pending);
        }
    }

    fn start_segment_conversion(
        &mut self,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
        engine_status: EngineStatus,
    ) -> UiUpdate {
        if !engine_status.is_usable() {
            return self
                .composing_ui(true)
                .aux("エンジン読み込み中…")
                .live_after(None);
        }
        self.absorb_pending_romaji();
        if self.reading.is_empty() {
            return self.empty_ui(false);
        }
        let engine_segments = converter.segments_with_right_context(
            &self.reading,
            context(surrounding_context),
            &self.right_context,
        );
        if engine_segments.is_empty() {
            return self.composing_ui(true);
        }
        self.adopt_segments(engine_segments, converter);
        self.inject_english_candidates(converter);
        self.focus_initial_segment(self.ambiguous_focus);
        self.state = SessionState::SegmentConverting;
        self.current_ui(true)
    }

    /// Replaces the segment list with the engine result, filling in candidates when missing.
    fn adopt_segments(
        &mut self,
        engine_segments: Vec<nayuta_engine::Segment>,
        converter: &dyn Converter,
    ) {
        let chars = self.reading_chars();
        let mut segments = Vec::with_capacity(engine_segments.len());
        for engine in engine_segments {
            let mut candidates = engine.candidates;
            let start = engine.start.min(chars.len());
            let end = engine.end.min(chars.len());
            if candidates.is_empty() {
                let span = span_string(&chars, start, end);
                candidates = converter.candidates_for(&span);
                if candidates.is_empty() {
                    candidates.push(span);
                }
            }
            if end > start {
                segments.push(Segment {
                    start,
                    end,
                    candidates,
                    ambiguous: engine.ambiguous,
                    ambiguity_score: engine.ambiguity_score,
                });
            }
        }
        self.selected = vec![0; segments.len()];
        self.touched = vec![false; segments.len()];
        self.segments = segments;
        self.focused = 0;
    }

    fn reading_chars(&self) -> Vec<char> {
        self.reading.chars().collect()
    }

    /// Re-queries the candidates of one segment after its span changed.
    fn requery_segment(&mut self, index: usize, converter: &dyn Converter) {
        let chars = self.reading_chars();
        let Some(segment) = self.segments.get(index).cloned() else {
            return;
        };
        let span = span_string(&chars, segment.start, segment.end);
        if span.is_empty() {
            return;
        }
        let mut candidates = converter.candidates_for(&span);
        if candidates.is_empty() {
            candidates.push(span);
        }
        if let Some(slot) = self.segments.get_mut(index) {
            slot.candidates = candidates;
            // The engine's ambiguity score is not recomputed for hand-edited spans; erring on the
            // side of "certain" keeps the ambiguity jump predictable after a resize.
            slot.ambiguous = false;
            slot.ambiguity_score = f32::NEG_INFINITY;
        }
        if let Some(selected) = self.selected.get_mut(index) {
            *selected = 0;
        }
        if let Some(touched) = self.touched.get_mut(index) {
            *touched = false;
        }
    }

    /// 注目文節の区切りを 1 文字単位で伸縮し、残りの読みを再変換する。
    ///
    /// 伸ばすと次の文節の先頭 1 文字を飲み込み、縮めると注目文節の末尾 1 文字を後続へ返す。
    /// 読みの端・文節長 1 文字を超える伸縮はそこで止める。区切りを変えた文節は候補を
    /// 引き直し、その後ろは `resplit_suffix_after` が直前文脈付きで再分割する
    /// （Android の `adjustSegmentBoundary` + `resplitSuffixAfter` と同じ流れ）。
    fn resize_segment(&mut self, delta: i32, surrounding_context: &str, converter: &dyn Converter) {
        if self.segments.is_empty() || delta == 0 {
            return;
        }
        let focused = self.focused.min(self.segments.len() - 1);
        let chars_len = self.reading_len();
        if delta > 0 {
            for _ in 0..delta.unsigned_abs() as usize {
                if self.segments[focused].end >= chars_len {
                    break;
                }
                self.segments[focused].end += 1;
            }
        } else {
            for _ in 0..delta.unsigned_abs() as usize {
                if self.segments[focused].len() <= 1 {
                    break;
                }
                self.segments[focused].end -= 1;
            }
        }
        self.requery_segment(focused, converter);
        self.resplit_suffix_after(focused, surrounding_context, converter);
    }

    /// [prefix_index] までの文節を固定し、残りの読みを直前文脈付きで再変換してマージする。
    ///
    /// 直前文脈は `segment_editor::build_prefix_context`（エディタ上のカーソル前テキスト +
    /// 固定済み文節の表記、末尾 64 文字）で組み立て、変換結果は
    /// `segment_editor::normalize_tail_segments` で `[tail_start, 読みの末尾)` へ安全に
    /// マージする。変換器が何も返さなくても読みを取りこぼさないよう、残り区間は必ず
    /// 1 文節で埋める。
    fn resplit_suffix_after(
        &mut self,
        prefix_index: usize,
        surrounding_context: &str,
        converter: &dyn Converter,
    ) {
        let chars = self.reading_chars();
        let chars_len = chars.len();
        let Some(tail_start) = self
            .segments
            .get(prefix_index)
            .map(|segment| segment.end.min(chars_len))
        else {
            return;
        };
        self.segments.truncate(prefix_index + 1);
        self.selected.truncate(prefix_index + 1);
        self.touched.truncate(prefix_index + 1);
        self.focused = self.focused.min(self.segments.len().saturating_sub(1));
        if tail_start >= chars_len {
            return;
        }

        let prefix_surfaces: Vec<String> = (0..self.segments.len())
            .map(|index| {
                self.segments[index]
                    .surface(self.selected_candidate(index))
                    .to_string()
            })
            .collect();
        let prefix_context = segment_editor::build_prefix_context(
            surrounding_context,
            &prefix_surfaces,
            segment_editor::PREFIX_CONTEXT_MAX_LEN,
        );
        let suffix_reading = span_string(&chars, tail_start, chars_len);
        let tail_segments = converter.segments_with_right_context(
            &suffix_reading,
            &prefix_context,
            &self.right_context,
        );
        let mut merged = segment_editor::normalize_tail_segments(
            &self.reading,
            tail_start,
            &tail_segments,
            |span| {
                let candidates = converter.candidates_for(span);
                if candidates.is_empty() {
                    vec![span.to_string()]
                } else {
                    candidates
                }
            },
        );
        if merged.is_empty() {
            let span = span_string(&chars, tail_start, chars_len);
            let mut candidates = converter.candidates_for(&span);
            if candidates.is_empty() {
                candidates.push(span);
            }
            merged.push(Segment {
                start: tail_start,
                end: chars_len,
                candidates,
                ambiguous: false,
                ambiguity_score: f32::NEG_INFINITY,
            });
        }
        for segment in merged {
            self.segments.push(segment);
            self.selected.push(0);
            self.touched.push(false);
        }
    }

    fn cycle_candidate(&mut self, forward: bool) {
        let Some(segment) = self.segments.get(self.focused) else {
            return;
        };
        let count = segment.candidates.len();
        if count < 2 {
            return;
        }
        let current = self.selected_candidate(self.focused);
        self.selected[self.focused] = if forward {
            (current + 1) % count
        } else {
            (current + count - 1) % count
        };
        if let Some(slot) = self.touched.get_mut(self.focused) {
            *slot = true;
        }
    }

    fn has_ambiguous_segment(&self) -> bool {
        self.segments.iter().any(|segment| segment.ambiguous)
    }

    fn has_live_candidates(&self) -> bool {
        self.state == SessionState::LiveConverted
            && self.live_ambiguous_candidates
            && self.has_ambiguous_segment()
    }

    fn focus_initial_segment(&mut self, ambiguous_focus: bool) {
        let ambiguous: Vec<bool> = self.segments.iter().map(|s| s.ambiguous).collect();
        let scores: Vec<f32> = self.segments.iter().map(|s| s.ambiguity_score).collect();
        self.focused = initial_segment_index(&ambiguous, &scores, ambiguous_focus);
    }

    /// Moves the focus to the next/previous ambiguous segment, else the next/previous segment.
    fn jump_ambiguous(&mut self, forward: bool) -> bool {
        let count = self.segments.len();
        if count == 0 {
            return false;
        }
        // Never re-select the current segment through the wrap-around.
        for offset in 1..count {
            let index = if forward {
                (self.focused + offset) % count
            } else {
                (self.focused + count - offset) % count
            };
            if self.segments[index].ambiguous {
                self.focused = index;
                return true;
            }
        }
        if forward && self.focused + 1 < count {
            self.focused += 1;
            return true;
        }
        if !forward && self.focused > 0 {
            self.focused -= 1;
            return true;
        }
        false
    }

    /// Applies `index` to the focused segment, then advances or commits.
    fn pick_candidate_index(
        &mut self,
        index: usize,
        surrounding_context: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        let Some(segment) = self.segments.get(self.focused) else {
            return self.segment_ui(false);
        };
        if index >= segment.candidates.len() {
            return self.segment_ui(true);
        }
        self.selected[self.focused] = index;
        if let Some(slot) = self.touched.get_mut(self.focused) {
            *slot = true;
        }
        if self.segments.len() == 1 {
            let text = self.commit_segments(context(surrounding_context), converter);
            return self.commit_ui(text, true);
        }
        let ambiguous: Vec<bool> = self.segments.iter().map(|s| s.ambiguous).collect();
        if let Some(next) = next_segment_index(self.focused, &ambiguous, self.ambiguous_focus) {
            self.focused = next;
            self.segment_ui(true)
        } else {
            let text = self.commit_segments(context(surrounding_context), converter);
            self.commit_ui(text, true)
        }
    }

    /// 候補バーのタップ（タッチ UI 向け）。文節を 1 つずつ整えていく。
    ///
    /// | 状態 | 遷移 |
    /// |---|---|
    /// | 1 文節だけ | 候補を採用して即確定（`Idle`。単語変換で ✓ を押す手間を無くす） |
    /// | 複数文節の途中 | 表記を差し替えて注目を次の文節へ進める（`SegmentConverting` を維持） |
    /// | 複数文節の末尾 | 候補を採用して全文確定 |
    ///
    /// 変換キー（[InputAction::Convert]）の巡回と違い、曖昧語を飛ばして次へ進めたりはしない。
    /// 先頭から順に選ぶだけで全文が整う。
    fn replace_segment_candidate(
        &mut self,
        index: usize,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
        converter: &dyn Converter,
    ) -> UiUpdate {
        self.set_right_context(surrounding_context_after);
        match self.state {
            SessionState::SegmentConverting => {}
            SessionState::LiveConverted if self.has_live_candidates() => {
                self.state = SessionState::SegmentConverting;
            }
            _ => {
                return self.select_candidate(
                    index,
                    surrounding_context,
                    surrounding_context_after,
                    converter,
                );
            }
        }
        let Some(segment) = self.segments.get(self.focused) else {
            return self.segment_ui(false);
        };
        if index >= segment.candidates.len() {
            return self.segment_ui(true);
        }
        self.selected[self.focused] = index;
        if let Some(slot) = self.touched.get_mut(self.focused) {
            *slot = true;
        }
        if let Some(seg) = self.segments.get_mut(self.focused) {
            seg.ambiguous = false;
            seg.ambiguity_score = f32::NEG_INFINITY;
        }
        // 1 文節だけ、または末尾の文節を選び終えたら全文確定する。
        if self.segments.len() == 1 || self.focused + 1 >= self.segments.len() {
            let text = self.commit_segments(context(surrounding_context), converter);
            return self.commit_ui(text, true);
        }
        // 途中の文節は、注目を次の文節へ進めて変換を続ける。
        self.focused += 1;
        self.segment_ui(true)
    }

    /// Joins the selected surfaces, learns every segment and returns to `Idle`.
    ///
    /// 日本語は SOV なので、先頭文節の表記を決める手がかりは後ろの文節にある。
    /// 各文節 `i` は「周辺文脈 + 前方文節」を左文脈、「後続文節 + カーソル後」を
    /// 右文脈として学習する。
    fn commit_segments(&mut self, surrounding_context: &str, converter: &dyn Converter) -> String {
        let chars = self.reading_chars();
        // 右文脈を組むために、全文節の表記を先に確定させる。
        let readings: Vec<String> = self
            .segments
            .iter()
            .map(|segment| span_string(&chars, segment.start, segment.end))
            .collect();
        let surfaces: Vec<String> = self
            .segments
            .iter()
            .enumerate()
            .map(|(index, segment)| {
                if segment.candidates.is_empty() {
                    readings[index].clone()
                } else {
                    segment.surface(self.selected_candidate(index)).to_string()
                }
            })
            .collect();

        let mut sentence = String::new();
        for index in 0..self.segments.len() {
            let chosen = self.selected_candidate(index);
            let reading = readings[index].clone();
            let surface = surfaces[index].clone();
            let touched = self.touched.get(index).copied().unwrap_or(false);
            sentence.push_str(&surface);

            if self.auto_user_dict
                && !self.learning_inhibited
                && touched
                && !reading.is_empty()
                && !surface.is_empty()
                && converter.should_auto_learn_user_word(&reading, &surface)
            {
                converter.remember_user_entry(&reading, &surface);
            }

            if !self.online_learning || self.learning_inhibited {
                continue;
            }
            let candidates = self.segments[index].candidates.clone();
            if candidates.is_empty() || chosen >= candidates.len() {
                continue;
            }
            // 左文脈 = 周辺文脈 + 確定済みの前方文節。
            let left = if index == 0 {
                surrounding_context.to_string()
            } else {
                format!("{surrounding_context}{}", surfaces[..index].concat())
            };
            // 右文脈 = 後続文節 + カーソル後ろの確定済みテキスト。
            let mut right: String = surfaces[index + 1..].concat();
            right.push_str(&self.right_context);
            converter.learn_with_right_context(
                &left,
                &right,
                &reading,
                &candidates,
                chosen,
                touched,
            );
        }
        self.reset_state();
        sentence
    }

    /// Learns a whole-sentence selection (used by `select_candidate` outside segment mode).
    ///
    /// 文全体をそのまま 1 語として学習するとラティスに長大な合成エッジが入るため、
    /// 単一文節のとき、または 1 位経路との差分が単一文節に特定できたときだけ
    /// その文節単位で学習する。
    fn learn_sentence(
        &self,
        surrounding_context: &str,
        reading: &str,
        candidates: &[String],
        chosen: usize,
        converter: &dyn Converter,
    ) {
        if !self.online_learning || self.learning_inhibited || chosen >= candidates.len() {
            return;
        }
        let segs =
            converter.segments_with_right_context(reading, surrounding_context, &self.right_context);
        if segs.len() == 1 {
            converter.learn_with_right_context(
                surrounding_context,
                &self.right_context,
                reading,
                candidates,
                chosen,
                true,
            );
            return;
        }
        if segs.len() > 1 {
            let chars: Vec<char> = reading.chars().collect();
            let chosen_text = &candidates[chosen];
            let top_surfaces: Vec<&str> = segs
                .iter()
                .map(|s| s.candidates.first().map(String::as_str).unwrap_or(""))
                .collect();
            if *chosen_text == top_surfaces.concat() {
                // 全文候補 1 位をそのまま確定したときは、各文節について
                // 未知語のウォームアップ（`record_usage`）だけを許す。
                // 既知語はエンジン側で `chosen == 0` 時に即スキップされる。
                for (index, seg) in segs.iter().enumerate() {
                    if seg.candidates.is_empty() {
                        continue;
                    }
                    let seg_reading = span_string(&chars, seg.start, seg.end);
                    let left = if index == 0 {
                        surrounding_context.to_string()
                    } else {
                        format!("{surrounding_context}{}", top_surfaces[..index].concat())
                    };
                    let mut right: String = top_surfaces[index + 1..].concat();
                    right.push_str(&self.right_context);
                    converter.learn_with_right_context(
                        &left,
                        &right,
                        &seg_reading,
                        &seg.candidates,
                        0,
                        false,
                    );
                }
                return;
            }
            let mut matched: Option<(usize, usize)> = None;
            for (index, seg) in segs.iter().enumerate() {
                let prefix: String = top_surfaces[..index].concat();
                let suffix: String = top_surfaces[index + 1..].concat();
                for (cand_idx, cand) in seg.candidates.iter().enumerate() {
                    if chosen_text.len() == prefix.len() + cand.len() + suffix.len()
                        && chosen_text.starts_with(&prefix)
                        && chosen_text.ends_with(&suffix)
                        && &chosen_text[prefix.len()..chosen_text.len() - suffix.len()] == cand
                    {
                        if matched.is_some() {
                            return;
                        }
                        matched = Some((index, cand_idx));
                    }
                }
            }
            if let Some((index, cand_idx)) = matched {
                let seg = &segs[index];
                let seg_reading = span_string(&chars, seg.start, seg.end);
                let left = if index == 0 {
                    surrounding_context.to_string()
                } else {
                    format!("{surrounding_context}{}", top_surfaces[..index].concat())
                };
                let mut right: String = top_surfaces[index + 1..].concat();
                right.push_str(&self.right_context);
                converter.learn_with_right_context(
                    &left,
                    &right,
                    &seg_reading,
                    &seg.candidates,
                    cand_idx,
                    true,
                );
            }
        }
        // `segments` が空のときは単一語かどうか判定できないため学習しない。
    }

    fn commit_reading_as_hiragana(&mut self) -> UiUpdate {
        self.absorb_pending_romaji();
        let text = std::mem::take(&mut self.reading);
        self.reset_state();
        if text.is_empty() {
            return self.empty_ui(false);
        }
        self.commit_ui(text, true)
    }

    fn commit_reading_as_katakana(&mut self) -> UiUpdate {
        self.absorb_pending_romaji();
        let text = hiragana_to_katakana(&std::mem::take(&mut self.reading));
        self.reset_state();
        if text.is_empty() {
            return self.empty_ui(false);
        }
        self.commit_ui(text, true)
    }

    fn reset_state(&mut self) {
        self.romaji.reset();
        self.reading.clear();
        self.cursor = 0;
        self.raw_romaji.clear();
        self.state = SessionState::Idle;
        self.auto_latin = false;
        self.segments.clear();
        self.selected.clear();
        self.touched.clear();
        self.focused = 0;
    }

    // ----------------------------------------------------------- rendering

    fn current_ui(&self, handled: bool) -> UiUpdate {
        match self.state {
            SessionState::Idle => self.empty_ui(handled),
            SessionState::Composing => self.composing_ui(handled),
            SessionState::LatinComposing => self.latin_ui(handled),
            SessionState::LiveConverted if self.has_live_candidates() => self.segment_ui(handled),
            SessionState::LiveConverted => self.segments_ui(handled, None),
            SessionState::SegmentConverting => self.segment_ui(handled),
        }
    }

    fn latin_ui(&self, handled: bool) -> UiUpdate {
        let mut update = UiUpdate::passthrough().handled(handled);
        if !self.reading.is_empty() {
            update.preedit = vec![PreeditSpan {
                text: self.reading.clone(),
                style: PreeditStyle::Underline,
            }];
        }
        update.live_convert_after_ms = None;
        update
    }

    fn empty_ui(&self, handled: bool) -> UiUpdate {
        UiUpdate::passthrough().handled(handled)
    }

    fn commit_ui(&self, text: String, handled: bool) -> UiUpdate {
        UiUpdate::passthrough().handled(handled).commit(text)
    }

    fn composing_ui(&self, handled: bool) -> UiUpdate {
        let reading_len = self.reading_len();
        let cursor = self.cursor.min(reading_len);
        let pending = self.romaji.pending_display();
        let text = if cursor >= reading_len {
            format!("{}{}", self.reading, pending)
        } else {
            let (prefix, suffix) = self.split_reading_at_cursor();
            format!("{prefix}{pending}{suffix}")
        };
        let mut update = UiUpdate::passthrough().handled(handled);
        if !text.is_empty() {
            update.preedit = vec![PreeditSpan {
                text,
                style: PreeditStyle::Underline,
            }];
            if cursor < reading_len {
                update.preedit_cursor = Some(cursor + pending.chars().count());
            }
        }
        if self.live_delay_ms > 0
            && !self.reading.is_empty()
            && cursor >= reading_len
            && self.romaji.is_ready_to_live_convert()
        {
            update.live_convert_after_ms = Some(self.live_delay_ms);
        }
        update
    }

    fn segment_ui(&self, handled: bool) -> UiUpdate {
        let candidates = self.segments.get(self.focused).map(|segment| {
            CandidateList::new(segment.candidates.clone(), self.selected_candidate(self.focused))
        });
        self.segments_ui(handled, candidates)
    }

    fn segments_ui(&self, handled: bool, candidates: Option<CandidateList>) -> UiUpdate {
        let mut update = UiUpdate::passthrough()
            .handled(handled)
            .preedit(self.segment_preedit())
            .candidates(candidates);
        update.live_convert_after_ms = None;
        update
    }

    fn segment_preedit(&self) -> Vec<PreeditSpan> {
        let show_focus = self.state == SessionState::SegmentConverting || self.has_live_candidates();
        self.segments
            .iter()
            .enumerate()
            .map(|(index, segment)| {
                let style = if show_focus && index == self.focused {
                    PreeditStyle::Selected
                } else if segment.ambiguous {
                    PreeditStyle::Ambiguous
                } else {
                    PreeditStyle::Underline
                };
                PreeditSpan {
                    text: segment.surface(self.selected_candidate(index)).to_string(),
                    style,
                }
            })
            .collect()
    }
}

/// 英単語予測クエリ（[`InputAction::SuggestEnglish`]）。
///
/// [`Converter::suggest_english_words`] で前方一致・距離 1 スペル補完を引いて
/// 候補一覧として返す。セッションの変換状態自体は変更しない。
fn suggest_english(prefix: &str, limit: usize, converter: &dyn Converter) -> UiUpdate {
    if prefix.is_empty() || limit == 0 {
        return UiUpdate::passthrough();
    }
    let items = converter.suggest_english_words(prefix, limit);
    if items.is_empty() {
        return UiUpdate::passthrough();
    }
    UiUpdate::passthrough().candidates(Some(CandidateList::new(items, 0)))
}

/// Reads `NAYUTA_LIVE_CONVERSION_MS`, falling back to [`DEFAULT_LIVE_DELAY_MS`].
pub fn live_delay_from_env() -> u32 {
    std::env::var(LIVE_DELAY_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_LIVE_DELAY_MS)
}

/// Converts `ascii` through [`RomajiState`] and returns `Some(kana)` only when every byte was
/// consumed cleanly into non-ASCII hiragana (no pending buffer, no leaked ASCII characters).
fn pure_hiragana_from_romaji(ascii: &str) -> Option<String> {
    let mut romaji = RomajiState::new();
    let mut out = String::new();
    for ch in ascii.chars() {
        out.push_str(&romaji.input(ch));
    }
    if !romaji.is_empty() || out.is_empty() || out.bytes().any(|b| b.is_ascii()) {
        return None;
    }
    Some(out)
}

/// Whether `reading` already contains an ASCII letter that could not be consumed as Japanese
/// romaji (e.g. `'c'` in `"cまけ"` for `cmake`, `'s'` in `"るs"` for `rust`).
fn has_romaji_break(reading: &str) -> bool {
    reading.bytes().any(|b| b.is_ascii_alphabetic())
}

/// Whether `c` should enter temporary Latin/English input mode (Shift + ASCII letter).
fn is_latin_trigger(c: char, shift: bool) -> bool {
    c.is_ascii_uppercase() || (shift && c.is_ascii_alphabetic())
}

/// Whether `c` is accepted while inside `LatinComposing` (printable ASCII letters, digits, symbols).
fn is_latin_char(c: char) -> bool {
    c.is_ascii_graphic()
}

/// Applies Shift to an ASCII letter while leaving digits/symbols untouched.
fn latin_char(c: char, shift: bool) -> char {
    if shift && c.is_ascii_lowercase() {
        c.to_ascii_uppercase()
    } else {
        c
    }
}

/// Whether `c` should be appended to the reading.
fn is_typing_char(c: char, key: &KeyEvent) -> bool {
    is_typing_char_for_typing(c, key.modifiers.shift)
}

fn is_typing_char_for_typing(c: char, shift: bool) -> bool {
    if !c.is_ascii() {
        return !c.is_control();
    }
    if is_romaji_char(c) {
        // Shift + letter is an uppercase command key, not romaji input.
        return !(shift && c.is_ascii_alphabetic());
    }
    false
}
