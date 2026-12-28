//! Protocol vocabulary shared by the daemon, the client and the frontends.
//!
//! The definitions mirror `docs/PROTOCOL.md` §2 exactly. Frontends normalise their platform key
//! codes to [`KeyCode`] + [`Modifiers`] before sending them, so the daemon never sees X11
//! KeySyms, Windows virtual keys or macOS key codes.

use serde::{Deserialize, Serialize};

use crate::config::NayutaConfig;

/// Version of the wire protocol. Sent in [`Request::Hello`].
///
/// `postcard` は列挙体・構造体をフィールド順で符号化するため、バリアントやフィールドを
/// 足したときはバージョンを上げて双方の不一致を `Hello` で検知する。6 は
/// `SessionAction::inhibit_learning` の追加（5 は 0.3.5 / 0.3.6 系の統一）。7 は
/// `InputAction::InsertKanaAmbiguous` / `InputAction::KeyAmbiguous`（と [`SoftKeyAlt`]）および
/// `NayutaConfig::touch_typo_correction` の追加（タッチ曖昧打鍵への対応）。
pub const PROTOCOL_VERSION: u32 = 7;

/// Largest accepted `postcard` payload, in bytes. Larger frames are rejected and the connection
/// dropped.
pub const MAX_FRAME_SIZE: usize = 4 * 1024 * 1024;

/// Modifier state that accompanied a key press.
///
/// `#[serde(default)]` is what lets `config.toml` write a chord as `{ ctrl = true }` instead of
/// spelling out all four fields; the postcard wire format is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
}

impl Modifiers {
    /// No modifiers held.
    pub const fn none() -> Self {
        Modifiers {
            shift: false,
            ctrl: false,
            alt: false,
            super_key: false,
        }
    }

    /// Whether no modifier at all is held (neither command nor `Shift`).
    pub const fn is_none(&self) -> bool {
        !self.shift && !self.ctrl && !self.alt && !self.super_key
    }

    /// Whether a command modifier (Ctrl/Alt/Super) is held; such keys are passed through to the
    /// application instead of being consumed by the IME.
    pub const fn has_command(&self) -> bool {
        self.ctrl || self.alt || self.super_key
    }
}

/// OS-independent logical key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyCode {
    /// Printable character (ASCII lowercase/uppercase/digits/symbols, or full-width kana).
    Char(char),
    Space,
    Enter,
    Backspace,
    Delete,
    Escape,
    Tab,
    Left,
    Right,
    Up,
    Down,
    PageUp,
    PageDown,
    Home,
    End,
    F6,
    F7,
    F8,
    F9,
    F10,
    Muhenkan,
    Henkan,
    HiraganaKatakana,
    Eisu,
}

/// One key press.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyEvent {
    pub code: KeyCode,
    pub modifiers: Modifiers,
}

impl KeyEvent {
    /// A key press without modifiers.
    pub fn plain(code: KeyCode) -> Self {
        KeyEvent {
            code,
            modifiers: Modifiers::none(),
        }
    }

    /// A printable character key press without modifiers.
    pub fn ch(c: char) -> Self {
        KeyEvent::plain(KeyCode::Char(c))
    }
}

/// Identifier of a daemon-side session.
pub type SessionId = u64;

/// Whether a session composes Japanese or leaves the keys to the application.
///
/// The daemon tracks the active global [`InputMode`] across sessions so switching input fields
/// or applications preserves Japanese/direct input; Windows TSF mirrors it with its
/// `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE` compartment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    /// Japanese input: keys become a preedit.
    #[default]
    Hiragana,
    /// Direct input: every key is passed through to the application.
    Alphanumeric,
}

impl InputMode {
    /// Whether keys are composed.
    pub fn is_composing(&self) -> bool {
        matches!(self, InputMode::Hiragana)
    }

    /// The mode a toggle key switches to.
    pub fn toggled(&self) -> Self {
        match self {
            InputMode::Hiragana => InputMode::Alphanumeric,
            InputMode::Alphanumeric => InputMode::Hiragana,
        }
    }
}

/// ユーザー辞書登録語の品詞。
///
/// Android `UserPos.kt` の仕様を Rust 側へ昇格させ、`user_dict.tsv` の 3 列目
/// （`読み\t表記\t品詞ID`）として全プラットフォームで共有する。既定の [`UserPos::Noun`] は
/// 3 列目を省略するため、既存の 2 列 TSV と 100% 互換。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserPos {
    /// 固有名詞（製品名・サービス名など）。
    ProperNoun,
    /// 人名。
    Person,
    /// 地名。
    Place,
    /// 名詞（既定）。
    #[default]
    Noun,
    /// その他。
    Other,
}

impl UserPos {
    /// TSV / JSON に書く正規 ID。
    pub const fn id(self) -> &'static str {
        match self {
            UserPos::ProperNoun => "proper",
            UserPos::Person => "person",
            UserPos::Place => "place",
            UserPos::Noun => "noun",
            UserPos::Other => "other",
        }
    }

    /// 設定画面・候補バッジに出す日本語ラベル。
    pub const fn label(self) -> &'static str {
        match self {
            UserPos::ProperNoun => "固有名詞",
            UserPos::Person => "人名",
            UserPos::Place => "地名",
            UserPos::Noun => "名詞",
            UserPos::Other => "その他",
        }
    }

    /// 読みから推測できない固有名詞系の品詞か。
    ///
    /// [`crate::config::NayutaConfig::user_dict_prefer_top`] が `false` のとき、`true` を返す
    /// 品詞だけが最優先（コスト 0）に固定され、名詞・その他は文脈ランキングへ合流する。
    pub const fn is_proper(self) -> bool {
        matches!(self, UserPos::ProperNoun | UserPos::Person | UserPos::Place)
    }

    /// 候補の並び順（`ProperNoun=0 < Person=1 < Place=2 < Noun=3 < Other=4`）。
    pub const fn priority(self) -> u8 {
        match self {
            UserPos::ProperNoun => 0,
            UserPos::Person => 1,
            UserPos::Place => 2,
            UserPos::Noun => 3,
            UserPos::Other => 4,
        }
    }

    /// 正規 ID、日本語ラベル（`"固有名詞"` など）から解析する。
    ///
    /// 旧 TSV の 3 列目には空文字が入りうるので、空文字は [`UserPos::Noun`] として扱う。
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim() {
            "" => Some(UserPos::Noun),
            other => {
                let lower = other.to_ascii_lowercase();
                match lower.as_str() {
                    "proper" | "proper_noun" | "propernoun" => Some(UserPos::ProperNoun),
                    "person" | "name" => Some(UserPos::Person),
                    "place" | "location" => Some(UserPos::Place),
                    "noun" | "common" => Some(UserPos::Noun),
                    "other" => Some(UserPos::Other),
                    _ => match other {
                        "固有名詞" => Some(UserPos::ProperNoun),
                        "人名" => Some(UserPos::Person),
                        "地名" => Some(UserPos::Place),
                        "名詞" => Some(UserPos::Noun),
                        "その他" => Some(UserPos::Other),
                        _ => None,
                    },
                }
            }
        }
    }
}

/// 品詞付きのユーザー辞書エントリ。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserDictEntry {
    /// 読み（ひらがな）。
    pub reading: String,
    /// 表記（確定させる語）。
    pub surface: String,
    /// 品詞。
    pub pos: UserPos,
}

impl UserDictEntry {
    /// 既定の品詞（[`UserPos::Noun`]）で作る。
    pub fn new(reading: impl Into<String>, surface: impl Into<String>) -> Self {
        UserDictEntry {
            reading: reading.into(),
            surface: surface.into(),
            pos: UserPos::default(),
        }
    }

    /// 品詞を指定して作る。
    pub fn with_pos(
        reading: impl Into<String>,
        surface: impl Into<String>,
        pos: UserPos,
    ) -> Self {
        UserDictEntry {
            reading: reading.into(),
            surface: surface.into(),
            pos,
        }
    }
}

/// タッチ境界やフリック閾値際の打鍵に伴う代替文字候補。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SoftKeyAlt {
    /// 代替文字（かな 1 文字または英字 1 文字）。
    pub text: String,
    /// 辞書コストへ加算するタッチペナルティ（1/100 nat 相当、正の値）。
    pub penalty: i32,
}

/// 論理入力アクション。
///
/// Desktop の物理キーボードと Android のソフトキーボード（フリックかな / QWERTY）を同じ
/// [`SessionAction`] で流すための語彙。既存の [`Request::ProcessKey`] は
/// `InputAction::Key(KeyEvent)` の糖衣として残す。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputAction {
    /// 物理キー押下（Desktop、および Android にハードウェアキーボードを繋いだとき）。
    Key(KeyEvent),
    /// ソフトキーボードからのかな直接挿入（ローマ字テーブルを通さず reading のカーソル位置へ）。
    InsertKana(String),
    /// 「゛゜小」キーによるカーソル直前文字の循環変換（か→が→か、つ→っ→づ→つ、は→ば→ぱ→は など）。
    CycleKanaMark,
    /// 未確定読み内のカーソル移動（文字単位、負=左 / 正=右）。
    MoveComposingCursor(i32),
    /// エディタ上の未確定テキストのタップ位置（char オフセット）から対象文節を選ぶ。
    SelectSegmentAtSurfaceOffset {
        /// 未確定テキストの先頭からの文字オフセット。
        offset: usize,
        /// 文節末尾に接するタップを末尾側の文節に寄せるか。
        include_trailing_end: bool,
    },
    /// 変換開始 / 次候補（Android「変換」キー、Desktop の Space 相当）。
    Convert,
    /// 文節変換中に 1 つ前の候補へ戻る（Android「変換」キーの上フリック）。
    /// 先頭の候補では末尾へ巡回する。変換中でなければ何もしない。
    PreviousCandidate,
    /// 注目文節の区切り伸縮（`-1` で 1 文字縮め、`+1` で 1 文字伸ばして再変換）。
    ResizeSegment(i32),
    /// 注目文節の移動（`-1` で前、`+1` で次）。
    FocusSegment(i32),
    /// 候補インデックス指定の選択（タップ / クリック）。
    SelectCandidate(usize),
    /// 現在の未確定文字列を確定する。
    Commit,
    /// 1 文字削除（未確定中は読み / 文節解除、Idle 時は `handled=false` でエディタへ委譲）。
    Backspace,
    /// 英字直接入力中の予測候補クエリ（パスワード欄ではフロント側が呼ばない）。
    SuggestEnglish {
        /// 入力済みの接頭辞（大小文字はそのまま渡す）。
        prefix: String,
        /// 返す候補の最大件数。
        limit: usize,
    },
    /// 英単語予測候補の採用を記録する（セッション内ブースト）。
    RecordAcceptedEnglish(String),
    /// カーソル直前 1 文字の強制小書き変換（Android「小゛」上フリック等、つ→っ・あ→ぁ）。
    ApplySmall,
    /// 注目文節の表記だけを候補から差し替える（文節変換中は全文確定せず留まる、タッチ UI 用）。
    ReplaceSegmentCandidate(usize),
    /// ソフトキーボードからの曖昧かな直接挿入（主文字 + タッチ代替候補）。
    InsertKanaAmbiguous {
        /// 主文字（かな 1 文字）。
        primary: String,
        /// タッチ境界・フリック閾値際の代替候補。
        alts: Vec<SoftKeyAlt>,
    },
    /// ソフトキーボードからの曖昧ローマ字キー（主キー + タッチ代替候補）。
    KeyAmbiguous {
        /// 主キー。
        key: KeyEvent,
        /// タッチ境界・フリック閾値際の代替候補。
        alts: Vec<SoftKeyAlt>,
    },
}

/// セッションへ流す 1 つの論理アクションと、その時点の周辺テキスト。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAction {
    /// 対象セッション。
    pub session_id: SessionId,
    /// 実行するアクション。
    pub action: InputAction,
    /// カーソル前の確定済みテキスト（フロントが ~64 文字へ切り詰めてよい）。
    #[serde(default)]
    pub surrounding_context: Option<String>,
    /// カーソル後の確定済みテキスト（~32 文字）。安全な入力欄では `None`。
    #[serde(default)]
    pub surrounding_context_after: Option<String>,
    /// 機密入力欄（パスワード・シークレットモード等）で学習・辞書登録を止める。
    #[serde(default)]
    pub inhibit_learning: bool,
}

impl SessionAction {
    /// 周辺テキスト無しでアクションを包む。
    pub fn new(session_id: SessionId, action: InputAction) -> Self {
        SessionAction {
            session_id,
            action,
            surrounding_context: None,
            surrounding_context_after: None,
            inhibit_learning: false,
        }
    }

    /// カーソル前後の周辺テキストを付ける。
    pub fn with_context(mut self, before: Option<String>, after: Option<String>) -> Self {
        self.surrounding_context = before;
        self.surrounding_context_after = after;
        self
    }

    /// 機密入力欄フラグを付ける（学習・辞書登録を止める）。
    pub fn with_learning_inhibited(mut self, inhibited: bool) -> Self {
        self.inhibit_learning = inhibited;
        self
    }
}

/// Requests sent by a frontend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Request {
    Hello {
        protocol_version: u32,
        client_name: String,
    },
    Status,
    CreateSession,
    DestroySession {
        session_id: SessionId,
    },
    ProcessKey {
        session_id: SessionId,
        key: KeyEvent,
        /// Already-confirmed text before the cursor (the frontend may cut this to ~64 chars).
        surrounding_context: Option<String>,
        /// Already-confirmed text after the cursor (cut to ~32 chars); feeds the stage-2
        /// refiner's right context and is empty for secure input fields.
        #[serde(default)]
        surrounding_context_after: Option<String>,
    },
    /// Called by the frontend one-shot timer once the live-conversion delay elapsed.
    TriggerLiveConvert {
        session_id: SessionId,
        surrounding_context: Option<String>,
        #[serde(default)]
        surrounding_context_after: Option<String>,
    },
    /// Candidate picked by mouse click or direct selection.
    SelectCandidate {
        session_id: SessionId,
        index: usize,
        surrounding_context: Option<String>,
        #[serde(default)]
        surrounding_context_after: Option<String>,
    },
    FocusOut {
        session_id: SessionId,
    },
    Reset {
        session_id: SessionId,
    },
    UserDictAdd {
        reading: String,
        surface: String,
    },
    UserDictRemove {
        reading: String,
        surface: String,
    },
    UserDictList,
    UserDictExport,
    UserDictImport {
        tsv: String,
    },
    UserDictClear,
    /// Switches the session's mode (半角/全角, 英数/かな, Win+Space …).
    ///
    /// Frontends call this for every mode-key press instead of only painting a label: while a
    /// session is [`InputMode::Alphanumeric`] it passes every key straight through, so the mode a
    /// user sees is the mode the application actually gets.
    SetInputMode {
        session_id: SessionId,
        mode: InputMode,
    },
    Shutdown,
    GetConfig,
    SetConfig(NayutaConfig),
    ResetLearning,
    LearningExport,
    LearningImport {
        json: String,
    },
    EnglishWordsGet,
    EnglishWordsSet {
        content: String,
    },
    /// Returns the daemon-wide input mode shared across input fields and applications.
    GetInputMode,
    /// Updates the daemon-wide input mode without requiring an active session.
    SetGlobalInputMode {
        mode: InputMode,
    },
    /// 品詞付きでユーザー辞書へ登録する（既存 2 列 TSV の 3 列目に落ちる）。
    UserDictAddWithPos {
        reading: String,
        surface: String,
        pos: UserPos,
    },
    /// 品詞付きでユーザー辞書の全エントリを取得する。
    UserDictListWithPos,
    /// 論理入力アクションを流す（Android ソフトキーボード・物理キー共通）。
    ///
    /// 既存の [`Request::ProcessKey`] は `InputAction::Key` の糖衣として残る。
    SessionAction(SessionAction),
    /// 登録済みユーザー辞書エントリの品詞を更新する。
    UserDictSetPos {
        reading: String,
        surface: String,
        pos: UserPos,
    },
}

/// Engine readiness, reported in every [`Response::Hello`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineStatus {
    /// Assets are still loading in the background.
    Loading,
    /// Fully operational (dictionary + bigram + ONNX rerankers).
    Ready,
    /// Operational without ONNX (dictionary + bigram only).
    Degraded,
    /// The engine could not be opened at all.
    Failed,
}

impl EngineStatus {
    /// Whether conversions can run with this status.
    pub fn is_usable(&self) -> bool {
        matches!(self, EngineStatus::Ready | EngineStatus::Degraded)
    }
}

/// Styling of one preedit span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreeditStyle {
    /// Plain unconfirmed text.
    Plain,
    /// Converted or currently typed text (usually underlined).
    Underline,
    /// The focused segment of a segment conversion (inverted/highlighted).
    Selected,
    /// A segment the stage-2 refiner flagged as a probable mis-conversion (`p_err >= 0.25`).
    Ambiguous,
}

/// One styled run of preedit text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreeditSpan {
    pub text: String,
    pub style: PreeditStyle,
}

/// One entry of the candidate window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateItem {
    pub surface: String,
    pub annotation: Option<String>,
}

/// Candidate window contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateList {
    pub items: Vec<CandidateItem>,
    pub cursor: usize,
    /// Candidates per page (9 by default).
    pub page_size: usize,
}

impl CandidateList {
    /// Candidate window for `surfaces` with `cursor` selected, 9 entries per page.
    pub fn new(surfaces: impl IntoIterator<Item = String>, cursor: usize) -> Self {
        let items: Vec<CandidateItem> = surfaces
            .into_iter()
            .map(|surface| CandidateItem {
                surface,
                annotation: None,
            })
            .collect();
        let cursor = if items.is_empty() {
            0
        } else {
            cursor.min(items.len() - 1)
        };
        CandidateList {
            items,
            cursor,
            page_size: 9,
        }
    }
}

/// The single thing the frontend has to render after every request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiUpdate {
    /// Consume the key: do not forward it to the application.
    pub handled: bool,
    /// Commit this text to the application.
    pub commit_text: Option<String>,
    /// Empty clears the preedit.
    pub preedit: Vec<PreeditSpan>,
    /// Optional character offset of the caret inside the flattened `preedit` (`None` = end of `Selected` span or end of preedit).
    pub preedit_cursor: Option<usize>,
    /// Auxiliary message (e.g. "engine loading").
    pub aux_text: Option<String>,
    /// `Some` shows the candidate window.
    pub candidates: Option<CandidateList>,
    /// `Some(ms)` arms the frontend's live-conversion timer, `None` disarms it.
    pub live_convert_after_ms: Option<u32>,
    /// `Some` reports that the session's mode changed (a mode key, or a toggle during input), so
    /// the frontend can repaint its own indicator from the value actually in effect.
    pub mode: Option<InputMode>,
}

impl UiUpdate {
    /// An update that forwards the key untouched.
    pub fn passthrough() -> Self {
        UiUpdate {
            handled: false,
            commit_text: None,
            preedit: Vec::new(),
            preedit_cursor: None,
            aux_text: None,
            candidates: None,
            live_convert_after_ms: None,
            mode: None,
        }
    }

    /// Builder: set `handled`.
    pub fn handled(mut self, handled: bool) -> Self {
        self.handled = handled;
        self
    }

    /// Builder: set the committed text.
    pub fn commit(mut self, text: impl Into<String>) -> Self {
        self.commit_text = Some(text.into());
        self
    }

    /// Builder: set the preedit.
    pub fn preedit(mut self, preedit: Vec<PreeditSpan>) -> Self {
        self.preedit = preedit;
        self
    }

    /// Builder: set the character caret position inside the flattened preedit.
    pub fn preedit_cursor(mut self, cursor: Option<usize>) -> Self {
        self.preedit_cursor = cursor;
        self
    }

    /// Builder: set the auxiliary message.
    pub fn aux(mut self, text: impl Into<String>) -> Self {
        self.aux_text = Some(text.into());
        self
    }

    /// Builder: set the candidate window.
    pub fn candidates(mut self, candidates: Option<CandidateList>) -> Self {
        self.candidates = candidates;
        self
    }

    /// Builder: arm (or disarm) the frontend live-conversion timer.
    pub fn live_after(mut self, ms: Option<u32>) -> Self {
        self.live_convert_after_ms = ms;
        self
    }

    /// Builder: report a mode change to the frontend.
    pub fn mode(mut self, mode: InputMode) -> Self {
        self.mode = Some(mode);
        self
    }
}

/// Replies to [`Request`]; exactly one per request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Response {
    Hello {
        protocol_version: u32,
        engine_status: EngineStatus,
        daemon_pid: u32,
    },
    Status {
        engine_status: EngineStatus,
        has_scorer: bool,
        has_refiner: bool,
        online_updates: u64,
        user_dict_entries: usize,
    },
    SessionCreated {
        session_id: SessionId,
    },
    Ui(UiUpdate),
    UserDictEntries(Vec<(String, String)>),
    UserDictTsv(String),
    ImportedCount(usize),
    LearningJson(String),
    LearningUpdates(u64),
    Ok,
    Error {
        message: String,
    },
    Config(NayutaConfig),
    EnglishWords(String),
    /// デーモン全体の入力モード（[`Request::GetInputMode`] への応答）。
    InputMode(InputMode),
    /// 品詞付きユーザー辞書の全エントリ（[`Request::UserDictListWithPos`] への応答）。
    UserDictEntriesWithPos(Vec<UserDictEntry>),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// postcard で往復させ、壊れていないことを確かめる。
    fn postcard_round_trip<T>(value: T)
    where
        T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let bytes = postcard::to_allocvec(&value).expect("encode");
        let decoded: T = postcard::from_bytes(&bytes).expect("decode");
        assert_eq!(decoded, value);
    }

    #[test]
    fn user_pos_ids_and_labels_round_trip() {
        let all = [
            (UserPos::ProperNoun, "proper", "固有名詞"),
            (UserPos::Person, "person", "人名"),
            (UserPos::Place, "place", "地名"),
            (UserPos::Noun, "noun", "名詞"),
            (UserPos::Other, "other", "その他"),
        ];
        for (pos, id, label) in all {
            assert_eq!(pos.id(), id);
            assert_eq!(pos.label(), label);
            assert_eq!(UserPos::from_id(id), Some(pos));
            assert_eq!(UserPos::from_id(label), Some(pos));
        }
        // 既定の名詞は 3 列目を省略するので、空文字は Noun として読む。
        assert_eq!(UserPos::from_id(""), Some(UserPos::Noun));
        assert_eq!(UserPos::from_id("  "), Some(UserPos::Noun));
        assert_eq!(UserPos::from_id("動詞"), None);
        assert_eq!(UserPos::default(), UserPos::Noun);
    }

    #[test]
    fn proper_pos_are_the_ones_pinned_to_the_top() {
        assert!(UserPos::ProperNoun.is_proper());
        assert!(UserPos::Person.is_proper());
        assert!(UserPos::Place.is_proper());
        assert!(!UserPos::Noun.is_proper());
        assert!(!UserPos::Other.is_proper());
    }

    #[test]
    fn user_pos_priority_is_ordered() {
        let order = [
            UserPos::ProperNoun,
            UserPos::Person,
            UserPos::Place,
            UserPos::Noun,
            UserPos::Other,
        ];
        for (index, pos) in order.iter().enumerate() {
            assert_eq!(usize::from(pos.priority()), index);
        }
    }

    #[test]
    fn user_dict_entry_serializes_with_its_pos() {
        postcard_round_trip(UserDictEntry::new("なゆた", "Nayuta"));
        assert_eq!(UserDictEntry::new("なゆた", "Nayuta").pos, UserPos::Noun);
        let entry = UserDictEntry::with_pos("なゆた", "Nayuta", UserPos::ProperNoun);
        postcard_round_trip(entry);
    }

    #[test]
    fn every_input_action_survives_the_wire() {
        let actions = vec![
            InputAction::Key(KeyEvent::ch('a')),
            InputAction::Key(KeyEvent::plain(KeyCode::Left)),
            InputAction::InsertKana("か".to_string()),
            InputAction::CycleKanaMark,
            InputAction::MoveComposingCursor(-2),
            InputAction::SelectSegmentAtSurfaceOffset {
                offset: 3,
                include_trailing_end: true,
            },
            InputAction::Convert,
            InputAction::ResizeSegment(-1),
            InputAction::FocusSegment(1),
            InputAction::SelectCandidate(4),
            InputAction::Commit,
            InputAction::Backspace,
            InputAction::SuggestEnglish {
                prefix: "hel".to_string(),
                limit: 8,
            },
            InputAction::RecordAcceptedEnglish("hello".to_string()),
            InputAction::ApplySmall,
            InputAction::ReplaceSegmentCandidate(2),
            InputAction::InsertKanaAmbiguous {
                primary: "く".to_string(),
                alts: vec![SoftKeyAlt {
                    text: "け".to_string(),
                    penalty: 900,
                }],
            },
            InputAction::KeyAmbiguous {
                key: KeyEvent::ch('k'),
                alts: vec![SoftKeyAlt {
                    text: "j".to_string(),
                    penalty: 950,
                }],
            },
        ];
        assert_eq!(actions.len(), 18);
        // 17 バリアント + `Key` の別表現 1 つ。
        for action in actions {
            postcard_round_trip(action);
        }
    }

    /// Android のソフトキーボードと JSON 形式を一致させるため、新しい曖昧打鍵
    /// バリアントの JSON 表現を固定する。
    #[test]
    fn ambiguous_input_actions_match_the_android_json_shape() {
        let insert = InputAction::InsertKanaAmbiguous {
            primary: "く".to_string(),
            alts: vec![SoftKeyAlt {
                text: "け".to_string(),
                penalty: 900,
            }],
        };
        let json = serde_json::to_string(&insert).expect("encode");
        assert_eq!(
            json,
            r#"{"InsertKanaAmbiguous":{"primary":"く","alts":[{"text":"け","penalty":900}]}}"#
        );
        let decoded: InputAction = serde_json::from_str(&json).expect("decode");
        assert_eq!(decoded, insert);

        let key = InputAction::KeyAmbiguous {
            key: KeyEvent::ch('k'),
            alts: vec![SoftKeyAlt {
                text: "j".to_string(),
                penalty: 950,
            }],
        };
        let json = serde_json::to_string(&key).expect("encode");
        assert_eq!(
            json,
            r#"{"KeyAmbiguous":{"key":{"code":{"Char":"k"},"modifiers":{"shift":false,"ctrl":false,"alt":false,"super_key":false}},"alts":[{"text":"j","penalty":950}]}}"#
        );
        let decoded: InputAction = serde_json::from_str(&json).expect("decode");
        assert_eq!(decoded, key);

        // `SoftKeyAlt` 単体も postcard で往復できる。
        postcard_round_trip(SoftKeyAlt {
            text: "け".to_string(),
            penalty: 900,
        });
    }

    #[test]
    fn session_action_carries_the_surrounding_context() {
        let action = SessionAction::new(7, InputAction::Convert)
            .with_context(Some("きょうは".to_string()), Some("です".to_string()));
        assert_eq!(action.session_id, 7);
        assert_eq!(action.surrounding_context.as_deref(), Some("きょうは"));
        postcard_round_trip(Request::SessionAction(action));

        let bare = SessionAction::new(1, InputAction::Commit);
        assert!(bare.surrounding_context.is_none());
        assert!(bare.surrounding_context_after.is_none());
    }

    #[test]
    fn user_dict_requests_and_responses_round_trip() {
        postcard_round_trip(Request::UserDictAddWithPos {
            reading: "なゆた".to_string(),
            surface: "Nayuta".to_string(),
            pos: UserPos::ProperNoun,
        });
        postcard_round_trip(Request::UserDictListWithPos);
        postcard_round_trip(Request::UserDictSetPos {
            reading: "なゆた".to_string(),
            surface: "Nayuta".to_string(),
            pos: UserPos::Place,
        });
        postcard_round_trip(Response::UserDictEntriesWithPos(vec![
            UserDictEntry::with_pos("なゆた", "Nayuta", UserPos::ProperNoun),
            UserDictEntry::new("とうきょう", "東京"),
        ]));
    }
}
