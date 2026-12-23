# Nayuta Desktop IPC Protocol, Session & C ABI Specification

本ドキュメントは `nayuta-proto`, `nayuta-session`, `nayuta-daemon`, `nayuta-client`, `nayuta-client-ffi` の契約を定義する。

---

## 1. Transport & Framing (`nayuta-proto`)

### Transport
- **Linux / macOS**: Unix Domain Socket (`$XDG_RUNTIME_DIR/nayuta/daemon.sock`)
- **Windows**: Named Pipe (`\\.\pipe\nayuta-daemon-<user-sid>`)
- `interprocess::local_socket` を用いて OS 差を吸収する。

### Wire Framing
- リクエスト・レスポンスともに **Length-Prefixed Binary Frame**:
  - `[length: u32 LE][payload: postcard-encoded bytes]`
  - `MAX_FRAME_SIZE = 4 * 1024 * 1024`（4 MiB 上限。超過フレームは即切断）
- 接続はセッション単位またはフロントエンドプロセス単位で 1 本張り、**完全同期 Request-Response** でやり取りする（1 Request に対して必ず 1 Response が返る）。

### Protocol Version
```rust
pub const PROTOCOL_VERSION: u32 = 6;
```
クライアントは初回接続時に `Request::Hello { protocol_version: PROTOCOL_VERSION, client_name: String }` を送り、デーモンが `Response::Hello { protocol_version, engine_status, daemon_pid }` を返す。バージョン不一致時は `Response::Error` に `protocol version mismatch: daemon 6, client 5` のようなメッセージを載せて返す（デーモン・クライアントの双方が同じ検査を行う）。

バージョン履歴:

| 版 | 追加内容 |
|---|---|
| **6**（現行） | `SessionAction::inhibit_learning`（機密入力欄での学習・辞書登録抑止）の追加 |
| 5 | 0.3.5（全フロント共有の入力モード）と 0.3.6 系（品詞付きユーザー辞書・論理入力アクション）の統合。`Request` 末尾は `GetInputMode` / `SetGlobalInputMode` → `UserDictAddWithPos` / `UserDictListWithPos` / `SessionAction` / `UserDictSetPos` の順、`Response` 末尾は `InputMode` → `UserDictEntriesWithPos` の順 |
| 4 | 品詞付きユーザー辞書（`UserDictAddWithPos` / `UserDictListWithPos` / `UserDictSetPos`、`UserPos`、`UserDictEntry`、`Response::UserDictEntriesWithPos`）、論理入力アクション（`InputAction` / `SessionAction`）、`UiUpdate::preedit_cursor` ／ 全フロント共有の入力モード（`GetInputMode` / `SetGlobalInputMode` / `Response::InputMode`） |

v4 への引き上げは commit `40420af`（`feat(proto): PROTOCOL_VERSION を 4 へ上げ UserDictSetPos を追加`）、v5 への引き上げは `feat/56-rust-unification` への `origin/master` 統合（両系統が同じ 4 を別々に使っていたため）。

`postcard` は列挙子を**宣言順の添字**で符号化するため、`Request` / `Response` / `InputAction` のバリアント順序は wire 形式の一部である。並べ替えは破壊的変更として扱うこと。

> **実装状況（v5）**: `nayuta-runtime` / `nayuta-daemon`・`nayuta-client`・`nayuta-cli` で品詞付き辞書要求（`UserDictAddWithPos` / `UserDictListWithPos` / `UserDictSetPos`）と `SessionAction` を含め全 `Request` バリアントが実装済みである。

---

## 2. Protocol Types (`nayuta-proto`)

### OS-Independent Logical Key
OS 固有のキーコード（X11 KeySym, Windows VK, macOS keyCode）は **各フロントエンドで論理キーへ正規化** してから送信する。

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Modifiers {
    pub shift: bool,
    pub ctrl: bool,
    pub alt: bool,
    pub super_key: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeyCode {
    Char(char),      // 印字可能文字（ASCII 小文字/大文字/数字/記号、全角かな・記号含む）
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
    F6,              // ひらがな変換
    F7,              // 全角カタカナ変換
    F8,              // 半角カタカナ / 半角英数
    F9,              // 全角英数
    F10,             // 半角英数
    Muhenkan,
    Henkan,
    HiraganaKatakana,
    Eisu,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyEvent {
    pub code: KeyCode,
    pub modifiers: Modifiers,
}
```

### 品詞付きユーザー辞書 (`UserPos` / `UserDictEntry`)

```rust
/// 登録語の品詞。`user_dict.tsv` の 3 列目として全プラットフォームで共有する。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserPos {
    ProperNoun,  // "proper" / 固有名詞
    Person,      // "person" / 人名
    Place,       // "place"  / 地名
    Noun,        // "noun"   / 名詞（既定）
    Other,       // "other"  / その他
}

pub struct UserDictEntry {
    pub reading: String,
    pub surface: String,
    pub pos: UserPos,
}
```

- `UserPos::id()` が TSV / JSON に書く正規 ID（`proper` / `person` / `place` / `noun` / `other`）、`UserPos::label()` が画面に出す日本語ラベル。`UserPos::from_id()` は正規 ID・ラベル・旧 TSV の空文字（= `Noun`）をすべて受け付ける。
- `is_proper()` は `ProperNoun` / `Person` / `Place` で真。`NayutaConfig::user_dict_prefer_top = false` のとき、先頭固定されるのはこの 3 品詞だけになる。
- `priority()` は `ProperNoun=0 < Person=1 < Place=2 < Noun=3 < Other=4`。一覧の並べ替えと候補順に使う。
- `UserDictEntry::new(reading, surface)` は `Noun` で作り、`with_pos(reading, surface, pos)` は品詞を明示する。

### 論理入力アクション (`InputAction` / `SessionAction`)

物理キーボード（Desktop）と Android ソフトキーボード（フリックかな / QWERTY）を同じ語彙で流すための型。`Request::ProcessKey` は `InputAction::Key(KeyEvent)` の糖衣として残り、`Request::SessionAction` が完全形にあたる。

```rust
pub enum InputAction {
    /// 物理キー押下（Desktop、および Android にハードウェアキーボードを繋いだとき）。
    Key(KeyEvent),
    /// ソフトキーボードからのかな直接挿入（ローマ字テーブルを通さず読みのカーソル位置へ）。
    InsertKana(String),
    /// 「゛゜小」キー: カーソル直前文字の循環変換（か→が→か、つ→っ→づ→つ、は→ば→ぱ→は など）。
    CycleKanaMark,
    /// 未確定読み内のカーソル移動（文字単位、負=左 / 正=右）。
    MoveComposingCursor(i32),
    /// 未確定テキストのタップ位置（char オフセット）から対象文節を選ぶ。
    SelectSegmentAtSurfaceOffset {
        offset: usize,
        /// 文節末尾に接するタップを末尾側の文節に寄せるか。
        include_trailing_end: bool,
    },
    /// 変換開始 / 次候補（Android「変換」キー、Desktop の Space 相当）。
    Convert,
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
        prefix: String,
        limit: usize,
    },
    /// 英単語予測候補の採用を記録する（セッション内ブースト）。
    RecordAcceptedEnglish(String),
    /// カーソル直前 1 文字の強制小書き変換（Android「小゛」上フリック等、つ→っ・あ→ぁ）。
    ApplySmall,
    /// 注目文節の表記だけを候補から差し替える（文節変換中は全文確定せず留まる、タッチ UI 用）。
    ReplaceSegmentCandidate(usize),
}

pub struct SessionAction {
    pub session_id: SessionId,
    pub action: InputAction,
    /// カーソル前の確定済みテキスト（フロントが ~64 文字へ切り詰めてよい）。`#[serde(default)]`
    pub surrounding_context: Option<String>,
    /// カーソル後の確定済みテキスト（~32 文字）。機密入力欄では `None`。`#[serde(default)]`
    pub surrounding_context_after: Option<String>,
}
```

`SessionAction::new(session_id, action)` は周辺テキスト無しで包み、`with_context(before, after)` が付与する。

`InputAction` は全 15 バリアント。`postcard` は宣言順の添字で符号化するので、**末尾への追加は互換**（既存バリアントの添字は変わらない）だが、途中への挿入・並べ替えは破壊的変更になる。Phase 4 で末尾に `ApplySmall`、実機検証時に `ReplaceSegmentCandidate` を追加した。

`nayuta-session` 側の対応（`Session::process_action`）:

| `InputAction` | セッションでの扱い |
|---|---|
| `Key` | `Session::process_key` へ委譲（既存のキー処理と完全に同一） |
| `InsertKana` | 変換中なら確定してから `Composing` のカーソル位置へ差し込む。単独の `゛` / `゜` は直前 1 文字を濁音 / 半濁音へ置換 |
| `CycleKanaMark` | カーソル直前 1 文字を清音 → 濁音 → 半濁音 → 小書き の循環で置き換える |
| `ApplySmall` | 同じ経路で `kana::apply_small` を適用し、カーソル直前 1 文字を小書きへ強制する（つ→っ、あ→ぁ。既に小書き・対象外の文字では読みを変えない）。`Idle` / `LatinComposing` では `handled = false` |
| `MoveComposingCursor` / `SelectSegmentAtSurfaceOffset` / `ResizeSegment` / `FocusSegment` | 読みカーソル移動、文節タップ選択、区切り伸縮、文節フォーカス移動 |
| `Convert` / `SelectCandidate` / `Commit` / `Backspace` | 変換開始（Space 相当）、候補選択（Desktop 向け自動進行・確定）、確定、削除 |
| `ReplaceSegmentCandidate` | 文節変換中の候補選択で注目文節の表記だけを差し替え、全文確定せず文節編集に留める（タッチ UI 向け） |
| `SuggestEnglish` | 変換状態を変えずに `Converter::suggest_english_words(prefix, limit)` の候補を返す |
| `RecordAcceptedEnglish` | `Converter::record_accepted_english(word)` に記録し、`handled = false` の更新を返す |

`InputMode::Alphanumeric` のセッションは `Key` / `SuggestEnglish` / `RecordAcceptedEnglish` 以外を `UiUpdate::passthrough()`（`handled = false`）で返す。つまり英字モードではかな挿入も文節操作もアプリへ素通しになる。

### Requests & Responses

```rust
pub type SessionId = u64;

#[derive(Debug, Clone, Serialize, Deserialize)]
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
        /// カーソル直前の確定済み文脈（最大 64 文字程度でフロント側が切り出してよい）
        surrounding_context: Option<String>,
        /// カーソル直後の確定済み文脈（最大 32 文字・改行まで）。2 段目 Refiner の右文脈。
        /// 機密入力欄（パスワード等）ではフロント側が空を送る。
        #[serde(default)]
        surrounding_context_after: Option<String>,
    },
    /// フロント側のワンショットタイマー満了時に呼ぶライブ変換トリガ
    TriggerLiveConvert {
        session_id: SessionId,
        surrounding_context: Option<String>,
        #[serde(default)]
        surrounding_context_after: Option<String>,
    },
    /// 候補リストをマウスクリック等で直接選択したとき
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
    /// ユーザー辞書を TSV（`読み\t表記[\t品詞ID]`）で書き出す。
    UserDictExport,
    UserDictImport {
        tsv: String,
    },
    UserDictClear,
    /// 日本語入力 / 直接入力の切り替え (詳細は「入力モード」)。
    SetInputMode {
        session_id: SessionId,
        mode: InputMode,
    },
    Shutdown,
    GetConfig,
    SetConfig(NayutaConfig),
    ResetLearning,
    /// 学習データ（`semantic_learner.json`）を JSON で書き出す。
    LearningExport,
    /// 確定履歴 JSON を取り込む。旧 `nayuta-online-learner` 形式は拒否する。
    LearningImport {
        json: String,
    },
    EnglishWordsGet,
    EnglishWordsSet {
        content: String,
    },
    /// デーモン全体で共有する現在の入力モードを取得する。
    GetInputMode,
    /// セッションを作らずにデーモン全体の入力モードを更新する。
    SetGlobalInputMode {
        mode: InputMode,
    },
    /// 品詞付きでユーザー辞書へ登録する（TSV の 3 列目に落ちる）。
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EngineStatus {
    Loading,
    Ready,
    Degraded, // ONNX 未ロードだが辞書+Bigram で動作中
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreeditStyle {
    Plain,      // 通常の未確定テキスト
    Underline,  // 通常の変換済み/入力中テキスト
    Selected,   // 単語モードで現在フォーカス中の文節（反転/ハイライト）
    Ambiguous,  // 2段目 Refiner が誤変換候補 (p_err >= AMBIGUOUS_ERR_PROB = 0.35) と判定した文節
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreeditSpan {
    pub text: String,
    pub style: PreeditStyle,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateItem {
    pub surface: String,
    pub annotation: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateList {
    pub items: Vec<CandidateItem>,
    pub cursor: usize,
    pub page_size: usize, // 既定 9
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiUpdate {
    /// true の場合、フロントエンドはキーイベントを消費（アプリに渡さない）
    pub handled: bool,
    /// Some(text) の場合、アプリへ確定文字列をコミットする
    pub commit_text: Option<String>,
    /// 空ならプリエディット消去
    pub preedit: Vec<PreeditSpan>,
    /// 平坦化した `preedit` 内のキャレット位置（文字数）。`None` は `Selected` 文節の末尾、
    /// もしくはプリエディット末尾。
    pub preedit_cursor: Option<usize>,
    /// 補助メッセージ（例: エンジン読み込み中表示）
    pub aux_text: Option<String>,
    /// Some なら候補ウィンドウ表示、None なら非表示
    pub candidates: Option<CandidateList>,
    /// Some(ms) ならフロント側タイマーを ms 後にセット、None ならタイマー解除
    pub live_convert_after_ms: Option<u32>,
    /// Some ならセッションの入力モードが確定した（インジケータ描画用）
    pub mode: Option<InputMode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Response {
    Hello {
        protocol_version: u32,
        engine_status: EngineStatus,
        daemon_pid: u32,
    },
    Status {
        engine_status: EngineStatus,
        /// 境界カタカナモデルか 2 段目 Refiner のどちらかが載っているか。
        has_scorer: bool,
        has_refiner: bool,
        /// `SemanticLearner` の累計更新回数（`semantic_learner.json` の `updateCount`）。
        online_updates: u64,
        user_dict_entries: usize,
    },
    SessionCreated {
        session_id: SessionId,
    },
    Ui(UiUpdate),
    UserDictEntries(Vec<(String, String)>),
    /// `Request::UserDictExport` への応答（TSV 全文）。
    UserDictTsv(String),
    /// `Request::UserDictImport` への応答（取り込んだ件数）。
    ImportedCount(usize),
    /// `Request::LearningExport` への応答（`semantic_learner.json` と同じ形式）。
    LearningJson(String),
    /// `Request::LearningImport` への応答（取り込み後の累計確定回数）。
    LearningUpdates(u64),
    Ok,
    Error {
        message: String,
    },
    Config(NayutaConfig),
    EnglishWords(String),
    /// デーモン全体の入力モード（`Request::GetInputMode` への応答）。
    InputMode(InputMode),
    /// 品詞付きユーザー辞書の全エントリ（`Request::UserDictListWithPos` への応答、v5）。
    UserDictEntriesWithPos(Vec<UserDictEntry>),
}
```

### 入力モード (`InputMode`)

```rust
pub enum InputMode { Hiragana, Alphanumeric }
```

- モードはデーモン全体で現在値を共有し、セッション側にも反映する。`SetInputMode` はセッションを日本語⇄直接入力に切り替えると同時にデーモンの共有モードも更新し、応答の `UiUpdate.mode` に反映後の値を返す。
- `SetGlobalInputMode` / `GetInputMode` により、セッション未作成のフロントエンドや別ウィンドウ・別入力欄へフォーカスが移った際も現在のモードを引き継ぐ。新規作成されるセッション（`CreateSession`）もその時点の共有モードで初期化される。
- `Alphanumeric` のセッションはどのキーも消費せず `handled = false` で返す。つまり日本語入力が実際に止まる（ラベルだけ変わるのではない）。
- 変換中に切り替えると、保留中の読みを**確定してから**モードを変える（MS-IME と同じ）。プリエディットは破棄しない。
- 結果が変わらない `SetInputMode` は何もせず、現在の `UiUpdate` を `handled = true` で返す。

どのキーがモード切替かは各フロントエンドではなく `nayuta-proto` の `keymap` (`NayutaConfig::keymap`) が決める。各フロントエンド（Windows TSF / fcitx5 / IBus）はフォーカス取得時にデーモンの共有モードへ同期し、Windows TSF は TSF の open/close コンパートメントへ反映する（詳細は `docs/HANDOFF_WINDOWS.md` §5.3 と各フロントエンドの README）。

### Configuration (`NayutaConfig`)

`GetConfig` / `SetConfig` は設定ファイルの内容そのものを往復させる。`SetConfig` はデーモン側で `sanitized()` を通してから保存・適用されるため、返ってくる `Response::Ok` の後に `GetConfig` を呼ぶと**実際に採用された値**が得られる（GUI はこれを表示する）。

```rust
pub struct NayutaConfig {
    pub live_conversion: bool,                        // 既定 true
    pub live_conversion_ms: u32,                      // sanitized: <= MAX_LIVE_CONVERSION_MS (5000)、既定 500
    pub shift_latin: bool,                            // Shift + 英字で一時英字入力、既定 true
    pub auto_english: AutoEnglishConfig,              // "auto" | "candidates" | "off"、既定 auto
    pub auto_return_to_japanese: bool,                // 既定 true
    pub online_learning: bool,                        // 既定 false（オプトイン）
    pub ambiguous_focus: bool,                        // 既定 true
    pub live_ambiguous_candidates: bool,              // 既定 false
    pub auto_user_dict: bool,                         // 既定 true
    pub user_dict_prefer_top: bool,                   // 既定 true（serde default）
    pub english_prediction: bool,                     // 既定 true（serde default）
    pub theme: ThemeMode,                             // 既定 system（serde default）
    pub english_conversion: bool,                     // 既定 true
    pub surface_refiner: bool,                        // 既定 true
    pub auto_update_check: bool,                      // 既定 true
    pub include_prereleases: bool,                    // 既定 true
    pub intra_threads: usize,                         // sanitized: 1..=MAX_INTRA_THREADS (32)、既定 2
    pub keymap: Keymap,                               // モード切替キー（下記）
    pub exclusions: AppExclusions,                    // 除外アプリ（下記）
    pub android: AndroidConfig,                       // `[android]` テーブル（下記）
}
```

設定ファイルは TOML。欠けているテーブル・キーは既定値で補われる（`serde(default)`）。TOML ではスカラーをテーブルより前にしか置けないため、`android` は必ず構造体の最後に置く（`[android]` テーブルが末尾に出す）。

#### 列挙型（プラットフォーム共通）

```rust
#[serde(rename_all = "lowercase")]
pub enum AutoEnglishConfig { Auto, Candidates, Off }

#[serde(rename_all = "snake_case")]
pub enum ThemeMode { System, Light, Dark }          // 既定 System

#[serde(rename_all = "snake_case")]
pub enum AlphabetLayout { Qwerty, Dvorak, TwelveKey } // 既定 Qwerty

#[serde(rename_all = "snake_case")]
pub enum KeyHeight { Small, Medium, Large }         // 44 / 50 / 58 dp、既定 Large

#[serde(rename_all = "snake_case")]
pub enum FlickHintMode { Normal, Small, Hidden }    // 既定 Hidden
```

どの型も `as_str()`（正規文字列）と `parse()`（大小文字・前後空白を無視、`12key` → `TwelveKey`、`off` → `Hidden`、`auto` → `System` などの別名も受理）を持つ。`config.toml` と Android の `SharedPreferences` は同じ文字列を使う。

#### `[android]` テーブル（`AndroidConfig`）

Android 設定画面の項目。**すべて既定値を持つ**ので、`[android]` を持たない既存の Desktop `config.toml` をそのまま読める（Desktop では使わないが、`SettingsCatalog` の Android 項目の保存先になる）。

```toml
[android]
key_height = "large"            # small(44dp) | medium(50dp) | large(58dp)
vibrate = true
flick_hint = "hidden"           # normal | small | hidden
flick_sensitivity = 2           # 0..=4（sanitized で MAX_FLICK_SENSITIVITY=4 へクランプ）
number_row = true
auto_capitalize = true
double_space_period = true
space_swipe_cursor = true
delete_swipe_word = true
alphabet_toolbar = true
auto_switch_input_type = true
alphabet_layout = "qwerty"      # qwerty | dvorak | twelve_key
onboarding_completed = false
last_notified_tag = ""          # 最後に通知したリリース（"tag@sha256"）
last_update_check_ms = 0        # 最後の更新確認時刻（Unix ミリ秒、6 時間クールダウン）
```

`sanitized()` はアプリ全体で 1 回かかり、`live_conversion_ms` のクランプ、`intra_threads` の `1..=32` クランプ、`keymap.repair(MAX_KEYMAP_BINDINGS = 32)`、`exclusions.sanitized()`、`android.sanitized()`（`flick_sensitivity` のクランプ）をまとめて行う。

`config.toml` の既定パスは `~/.config/nayuta/config.toml`（`XDG_CONFIG_HOME` 尊重）。`NAYUTA_CONFIG_PATH` で上書きできる。

`nayuta-runtime`（およびそれを使う `nayuta-daemon`）が起動時・`SetConfig` 時にエンジンへ反映するのは `english_conversion`（`set_english_enabled`）、`surface_refiner`（`set_surface_refiner_enabled`）、`online_learning`（`set_online_learning_enabled`）、`user_dict_prefer_top`（`set_user_dict_prefer_top`）の 4 つ。

#### `keymap`: モード切替キー

ひらがな／英字の切り替えを担うキー割り当て。**先頭ほど優先**され、修飾キー `shift` は一致判定に影響しない（Shift 併用でも同じ割り当てが反応する）。

```toml
[[keymap.bindings]]
chord  = { key = "zenkaku_hankaku", mods = {} }
action = "toggle_open"

[[keymap.bindings]]
chord  = { key = { char = "`" }, mods = { alt = true } }
action = "toggle_open"

[[keymap.bindings]]
chord  = { key = "space", mods = { ctrl = true } }   # 既定では未割り当て
action = "toggle_open"
```

- `key`: 名前付きキー `zenkaku_hankaku` / `eisu` / `kana` / `muhenkan` / `henkan` / `space` / `enter` / `escape` / `tab` / `backspace` / `delete`、または任意文字 `{ char = "x" }`。
- `action`: `toggle_open`（ON/OFF 反転） / `to_alphanumeric`（英字へ） / `to_hiragana`（日本語へ） / `to_hiragana_only`（日本語へ、閉じない）。
- `keymap` テーブル自体を書かなければ既定の割り当てになる。

`SetConfig` 時に `Keymap::repair(MAX_KEYMAP_BINDINGS = 32)` が適用される:

1. **予約キーを落とす** — `Ctrl`/`Win` + 英数字、`Alt` + 英数字、修飾なしの印字可能キー、修飾なしの `Space`/`Enter`/`Tab`/`Backspace`/`Delete`/`Escape`。これらを奪うとホストアプリの編集操作が壊れるため。`Ctrl+Space` は予約ではないので割り当て可能。
2. **重複を落とす** — 同じキーの組は先勝ち。
3. **件数を 32 に切る**。
4. 結果が空になったら（全滅したら）既定の割り当てに戻す。日本語入力に到達できない状態を作らないため。

GUI は保存前に `keymap_conflicts`（`Keymap::conflicts()`）で予約キーを問い合わせ、該当行に警告を出す。保存後の `Response::Config` には repair 後の内容が入っているので、画面はそれを再描画する。

#### `exclusions`: 除外アプリ

特定のアプリでは日本語入力に切り替わらないようにする。ゲーム・リモートデスクトップ・独自の補完を持つエディタなど、IME がキーを奪うと壊れるアプリのための逃げ道。

```toml
[exclusions]
apps = ["notepad.exe", "*steam*", 'C:\\Games\\game.exe']
```

一致規則（`nayuta_proto::exclusion::AppExclusions`、全 OS で単体テスト済み）:

- **大文字小文字を区別しない**。
- 素の名前は**プロセス名**にだけ一致する（`notepad.exe`）。パスには一致しない。
- `/` または `\` を含む、あるいは `.exe` / `.app` で終わるものは**実行ファイルパス**として扱い、パスの末尾一致で判定する。`C:\Games\game.exe` はインストール先が変わっても効く。
- パスを書いても、そのファイル名だけの一致も同時に試す（ホストがプロセス名しか教えない場合があるため。そこで一致を諦めると除外が黙って効かなくなる）。
- `*` が唯一のワイルドカード（任意の文字列）。`?` も使える。
- `sanitized()` が空白除去・重複除去・`MAX_EXCLUSIONS = 128` 件への切り詰めを行う。

**対応範囲**: Windows TSF と fcitx5 が対応する。IBus の `FocusIn` は D-Bus シグナルにアプリ情報を運ばないため未対応（`IBusEngine` の `FocusIn` は引数を取らない）。素の `IBus` でも `org.freedesktop.IBus` 側の情報で拡張できるが、現状は未実装である旨をここに明記しておく。

- Windows: `GetForegroundWindow` → `GetWindowThreadProcessId` → `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` → `QueryFullProcessImageNameW`。結果は HWND 単位でキャッシュし、フォーカスが動いたときだけ引き直す（キー入力ごとにプロセスを開かない。保護されたホストでは失敗も同じウィンドウのあいだ記憶する）。除外中はキーを一切奪わず、TSF の open 状態を閉じる。そのアプリを離れたら元の状態に戻す。
- fcitx5: `InputContext::program()` / `programPath()` を FFI `nayuta_keymap_excludes_app` に渡す。除外中は `keyEvent` が即座に戻り、モードキーも奪わない。

### 設定カタログ (`SettingsCatalog`)

`NayutaConfig` は「値の置き場所」だけを決める。**どの項目を・どの順で・どんなコントロールで出すか**は `nayuta-proto` の `catalog` モジュールが 1 箇所で宣言し、Desktop（Tauri）と Android（Compose）の設定画面はそれを描画するだけになる。

```rust
pub enum Platform { Desktop, Android }                 // 既定 Desktop
pub enum PlatformScope { Common, Desktop, Android }    // 既定 Common

pub enum SettingControl {
    Toggle,
    Choice { options: Vec<SettingChoice> },
    Slider { min: i64, max: i64, step: i64 },
    Text,
    MultilineText,
    Action,
    Info,
}

pub struct SettingChoice { pub value: String, pub label: String }

pub struct SettingDescriptor {
    pub id: String,                       // 画面をまたいで一意
    pub title: String,                    // 日本語タイトル
    pub description: String,
    pub control: SettingControl,
    pub scope: PlatformScope,
    /// 対応する `config.toml` のキー（`android.flick_sensitivity` など）。純粋な操作ボタンは None。
    pub config_key: Option<String>,
}

pub struct SettingsCategory {
    pub id: String,
    pub title: String,
    pub description: String,
    pub items: Vec<SettingDescriptor>,
}

pub struct SettingsCatalog;               // 静的・依存なし

impl SettingsCatalog {
    pub const fn category_ids() -> [&'static str; 6];
    pub fn categories(platform: Platform) -> Vec<SettingsCategory>;
    pub fn category(id: &str, platform: Platform) -> Option<SettingsCategory>;
    pub fn item(id: &str) -> Option<SettingDescriptor>;
}
```

- カテゴリは常に 6 個返り、並びは `conversion` → `english` → `keyboard` → `user_dict` → `playground` → `status` で固定（`CATEGORY_*` 定数）。`PlatformScope::matches` に合わない項目だけが `items` から落ちる。
- 主な `id` と `config_key` の対応: `live_conversion` / `live_conversion_ms` / `ambiguous_focus` / `live_ambiguous_candidates` / `surface_refiner` / `english_conversion` / `auto_user_dict` / `user_dict_prefer_top` / `online_learning` / `intra_threads`（Desktop）/ `english_prediction` / `shift_latin` / `auto_english` / `auto_return_to_japanese`（Desktop）/ `theme` / `keymap`（Desktop）/ `exclusions`（Desktop）/ `user_dict_pos`（`config_key = None`。`UserPos::id()` と `label()` を選択肢に使う）/ `auto_update_check` / `include_prereleases`。
- Android 専用項目は `config_key` が `android.*` を指す（`android.key_height` / `android.flick_hint` / `android.flick_sensitivity` / `android.alphabet_layout` など）。
- `SettingControl::Action` / `Info` は `config_key = None`。GUI 側の操作（`learning_export`、`user_dict_import`、`check_update_now`、`engine_status` 表示など）に対応する。

---

## 3. Session State Machine (`nayuta-session`)

### 3.1 Romaji-to-Kana (`RomajiState`)
[nayuta-linux/src/fcitx5/romaji.cpp](file:///home/ryouta/products/nayuta-linux/src/fcitx5/romaji.cpp) の仕様を完全移植する:
- `"n'"` → `ん`
- `"nn"` + 次文字（母音または `y`）→ 先頭 `n` だけ `ん` にし残りを次音節へ（`konnichiha` → `こんにちは`）；それ以外は `"nn"` を `ん` にする。`"nn"` 単独は次文字待ち（`pending_display()` は `"ん"` を返す）。
- `"n"` + 子音（母音でも `y` でもない）→ `ん`
- 同一促音子音の連続（`n/x/l/y/w` 以外）→ `っ`
- 最大 4 文字の最長一致テーブル（母音・各行・拗音・小書き `x`/`l`・`tch` 系・記号 `- . , ? ! [ ] / ~`・vim 風矢印 `zh/zj/zk/zl`）。`c` 行は一般的な日本語 IME に合わせて `ca`→`か` / `ci`→`し` / `cu`→`く` / `ce`→`せ` / `co`→`こ` も持つ（`cha` / `cya` 系と併存し、`cco` は `っこ`）。
- `backspace()`: `pending` が `"n"` / `"nn"` のときは 1 回で消去。それ以外は末尾 1 文字削除。
- `flush()`: 確定・変換開始時に末尾の `"n"` / `"nn"` を `"ん"` に確定する。

### 3.2 Input States

`sessions` の状態は 5 つ:

```rust
pub enum SessionState {
    Idle,              // 未入力
    Composing,         // 読み入力中
    LatinComposing,    // Shift + 英字の一時英字入力（確定で日本語へ戻る）
    LiveConverted,     // ライブ変換済み（候補ウィンドウなし）
    SegmentConverting, // 文節ごとの変換・候補選択
}
```

1. **`Idle`（未入力）**:
   - `Ctrl` / `Alt` / `Super` 付きキーはすべて `handled: false`（アプリへ素通し）。
   - 小文字ローマ字対象文字または全角かな/記号を受け取ると `Composing` へ遷移。
   - 大文字英字・数字・Space・Enter・Backspace 等は `handled: false` で素通し。
2. **`Composing`（読み入力中）**:
   - ローマ字入力でカーソル位置へ `reading` を挿入・更新し、カーソルが末尾かつ未確定ローマ字が空または `"n"`/`"nn"` のときに `live_convert_after_ms = Some(live_delay_ms)` を返す。
   - `Left` / `Right` / `Home` / `End`: 未確定読み内のカーソルを移動し、`preedit_cursor` でフロントエンドへカーソル位置を伝える（途中編集中はライブ変換タイマーを止める）。
   - `Backspace` / `Delete`: まず `romaji.backspace()`、空ならカーソル前後 1 文字を削除。空になれば `Idle` へ。
   - `Escape`: 全消去して `Idle` へ。
   - `Enter`: `romaji.flush()` して未変換のまま確定（`commit_text`）→ `Idle`。
   - `F6` / `F7`: 読みをひらがな / カタカナに一発変換して表示（または確定）。
   - `Space` / `Henkan`（`InputAction::Convert`）: `romaji.flush()` して `converter.segments_with_right_context()` を引き、**直接 `SegmentConverting`** へ遷移する（v1 の `Converting` / `WholeConverting` は廃止）。未完成の子音（`k` / `vim`）のときは英単語として確定できるならそちらへ進み、そうでなければ `Composing` に留まる。エンジンが `Loading` / `Failed` のときは `aux_text`（「エンジン読み込み中…」）を添えて留まる。
   - `TriggerLiveConvert`（タイマー満了）: エンジン準備完了かつ変換可能読みなら変換を実行し **`LiveConverted`** 状態へ遷移（ライブ変換結果が読みと同一なら `Composing` のまま維持）。
3. **`LiveConverted`（ライブ変換済み）**:
   - 変換結果を `PreeditSpan`（文節ごと。`ambiguous == true` の文節は `PreeditStyle::Ambiguous`、それ以外は `Underline`）で表示し、通常は候補ウィンドウを出さない。`live_ambiguous_candidates` が有効で曖昧な文節がある場合は、最初の曖昧文節を `PreeditStyle::Selected` としてその候補ウィンドウを自動で開く。
   - **続けて文字キーを打った場合**: 確定せずに `Composing` へ戻し、入力文字を `reading` へ追加して再変換タイマーをセットする（Android / `nayuta-linux` と同じ直感的なライブ変換体験）。
   - `Enter`: 現在の変換結果を確定し、`Converter::learn()`（＝`SemanticLearner` への学習記録。`online_learning` 有効時のみ）を呼んで `Idle` へ。
   - `Space` / `Down` / `Tab`: **`SegmentConverting`**（文節ごとの候補選択モード）へ移行（候補ウィンドウが既に開いている場合は `Space` / `Down` で次候補へ進み、`1`..`9`・クリック・`Right`/`Left`・`Tab` もそのまま文節操作として機能する）。
     - `ambiguous_focus` が有効（既定）の場合、`Space` / `Down` でも最初の曖昧語（曖昧語が無ければ曖昧さスコア最大の文節）へフォーカスする。`Tab` は常に最初の曖昧語へフォーカス移動する。
   - `Escape` / `Backspace`: 変換解除して `Composing`（読み）へ戻る。
4. **`SegmentConverting`（文節ごとの変換・候補選択モード）**:
   - `segments: Vec<Segment>` と `focused_segment: usize`、`selected_candidate: Vec<usize>` を保持する。
   - `ambiguous_focus` が有効（既定）のとき、変換開始時の初期フォーカスは最初の曖昧語（無ければ曖昧さスコア最大の文節）になる。
   - `preedit` は各文節を出力し、`focused_segment` を `PreeditStyle::Selected`、他の曖昧文節を `PreeditStyle::Ambiguous`、その他を `PreeditStyle::Underline` とする。
   - 候補ウィンドウには `segments[focused_segment].candidates` を表示（`page_size = 9`）。
   - キー操作:
     - `Space` / `Down` / `PageDown`: フォーカス文節の次候補へ（循環）
     - `Shift + Space` / `Up` / `PageUp`: 前候補へ（循環）
     - `1`..`9`: 該当候補を選択（単一文節なら即確定、複数文節なら `ambiguous_focus` 有効時は次の曖昧語へ進み、無ければ確定；無効時は次文節へ進み末尾で確定）
     - `Right` / `Left`（修飾なし）: フォーカス文節を右/左へ移動
     - `Shift + Right` / `Shift + Left`: フォーカス文節の区切りを 1 文字伸ばす / 縮める（該当文節を `candidates_for` で引き直し、残りの末尾は確定済み前半を文脈として `segments()` で再分割する）
     - `Tab` / `Shift+Tab`: 次の/前の曖昧語（`ambiguous == true`）へジャンプ（無ければ次/前の文節）
     - `Enter`: 全文節を結合して確定し、各文節（または確定語）に対して `Converter::learn()` を呼ぶ（`online_learning` 有効時のみ。`SemanticLearner` が意味ベクトル差分と基礎コストを更新し、`DecodeOverlay` 経由で Stage 1 に反映する）とともに、`auto_user_dict` 有効時は手動変更した文節をユーザー辞書へ記憶して `Idle` へ。ただしシステム辞書・数詞・英語辞書に既にある語は `should_auto_learn_user_word` が偽を返すため記憶しない（同音異義語の固定化防止）
     - `Escape` / `Backspace`: `Composing`（読み）へ戻る
     - 文字キー（小文字ローマ字等）: 現在の変換結果を確定して `learn()` し、新しい文字から `Composing` を開始
5. **`FocusOut` / `Reset`**:
   - 未確定入力がある場合はクリーンにリセットし、`preedit` / `candidates` を空・タイマー解除で返す（`FocusOut` 時に設定で自動確定しない既定＝他IME互換の安全動作）。

---

## 4. Daemon Lifecycle & Client Auto-Start (`nayuta-daemon`, `nayuta-client`)

- **デーモン起動**:
  1. 起動直後にソケットをバインドして `Hello` / `Status` / `CreateSession` 等を受付開始する。
  2. 別スレッドで `NayutaEngine`（v2 Hybrid: `dict/nayuta_v2_p6.nv2b`、任意で `model/boundary_katakana.onnx` / `model/surface_refiner.onnx` + `model/unigram_vocab.tsv`、`dict/english.tsv`）をロードし、完了時に `EngineStatus` を `Loading` → `Ready`（ONNX が無い・ロード失敗時は `Degraded`）へ原子的に切り替える。旧 v1 の `lexicon.ndict` / `bigram.bin` / `scorer.onnx` は読まない。
  3. 複数起動防止のため、起動前に既存ソケットへ `Ping/Hello` を試み、応答があれば即終了（0）する。応答しない古いソケットファイル（stale socket）は削除して再バインドする。
- **クライアント自動起動 (`nayuta-client`)**:
  - 接続失敗時、`nayuta-daemon` バイナリ（環境変数 `NAYUTA_DAEMON_BIN` → 同階層 → `PATH`）をデタッチドプロセスとして起動し、短いバックオフ（例: 20ms × 最大 15 回 = 300ms）で再接続を試みる。
  - それでも接続できない場合、フロントエンドへエラーを返し、フロントエンドはキーを素通しする（フリーズ・クラッシュ禁止）。

---

## 5. C ABI Specification (`nayuta-client-ffi`)

`cbindgen` で `include/nayuta_client.h` を生成する。すべての関数は `panic::catch_unwind` で保護し、NULL ポインタ安全にする。

```c
typedef struct NayutaClient NayutaClient;

typedef enum NayutaKeyCode {
    NAYUTA_KEY_CHAR = 0,
    NAYUTA_KEY_SPACE,
    NAYUTA_KEY_ENTER,
    NAYUTA_KEY_BACKSPACE,
    NAYUTA_KEY_DELETE,
    NAYUTA_KEY_ESCAPE,
    NAYUTA_KEY_TAB,
    NAYUTA_KEY_LEFT,
    NAYUTA_KEY_RIGHT,
    NAYUTA_KEY_UP,
    NAYUTA_KEY_DOWN,
    NAYUTA_KEY_PAGE_UP,
    NAYUTA_KEY_PAGE_DOWN,
    NAYUTA_KEY_HOME,
    NAYUTA_KEY_END,
    NAYUTA_KEY_F6,
    NAYUTA_KEY_F7,
    NAYUTA_KEY_F8,
    NAYUTA_KEY_F9,
    NAYUTA_KEY_F10,
    NAYUTA_KEY_MUHENKAN,
    NAYUTA_KEY_HENKAN,
    NAYUTA_KEY_HIRAGANA_KATAKANA,
    NAYUTA_KEY_EISU,
} NayutaKeyCode;

typedef struct NayutaKeyEvent {
    NayutaKeyCode code;
    uint32_t unicode_char; // code == NAYUTA_KEY_CHAR のとき有効 (UTF-32)
    bool shift;
    bool ctrl;
    bool alt;
    bool super_key;
} NayutaKeyEvent;

typedef enum NayutaInputMode {
    NAYUTA_INPUT_HIRAGANA = 0,
    NAYUTA_INPUT_ALPHANUMERIC = 1,
} NayutaInputMode;

// モードキーが何をするか（共有 keymap で解決した結果）
typedef enum NayutaModeAction {
    NAYUTA_MODE_NONE = 0,
    NAYUTA_MODE_TOGGLE = 1,
    NAYUTA_MODE_ALPHANUMERIC = 2,
    NAYUTA_MODE_HIRAGANA = 3,
} NayutaModeAction;

typedef enum NayutaPreeditStyle {
    NAYUTA_PREEDIT_PLAIN = 0,
    NAYUTA_PREEDIT_UNDERLINE = 1,
    NAYUTA_PREEDIT_SELECTED = 2,
    NAYUTA_PREEDIT_AMBIGUOUS = 3,
} NayutaPreeditStyle;

typedef struct NayutaPreeditSpan {
    const char *text; // UTF-8 NUL-terminated
    NayutaPreeditStyle style;
} NayutaPreeditSpan;

typedef struct NayutaCandidateItem {
    const char *surface;    // UTF-8 NUL-terminated
    const char *annotation; // nullable
} NayutaCandidateItem;

typedef struct NayutaUiUpdate {
    bool ok;                // false の場合通信失敗（フロントは素通し）
    bool handled;
    const char *commit_text; // nullable
    const char *aux_text;    // nullable
    const NayutaPreeditSpan *preedit;
    size_t preedit_len;
    int32_t preedit_cursor;  // 平坦化した preedit 内のキャレット位置（文字数）、未指定は -1
    const NayutaCandidateItem *candidates; // nullable
    size_t candidates_len;
    size_t candidate_cursor;
    size_t candidate_page_size;
    bool has_live_timer;
    uint32_t live_convert_after_ms;
    bool has_mode;           // false の場合モード変更の通知なし
    NayutaInputMode mode;
} NayutaUiUpdate;

NayutaClient *nayuta_client_new(const char *client_name); // nullable socket override via env
void nayuta_client_free(NayutaClient *client);

uint64_t nayuta_session_create(NayutaClient *client); // 0 on failure
void nayuta_session_destroy(NayutaClient *client, uint64_t session_id);

NayutaUiUpdate *nayuta_session_process_key(
    NayutaClient *client,
    uint64_t session_id,
    NayutaKeyEvent key,
    const char *surrounding_context,       // nullable UTF-8（カーソル前）
    const char *surrounding_context_after  // nullable UTF-8（カーソル後）
);
NayutaUiUpdate *nayuta_session_trigger_live_convert(
    NayutaClient *client,
    uint64_t session_id,
    const char *surrounding_context,
    const char *surrounding_context_after
);
NayutaUiUpdate *nayuta_session_select_candidate(
    NayutaClient *client,
    uint64_t session_id,
    size_t index,
    const char *surrounding_context,
    const char *surrounding_context_after
);
NayutaUiUpdate *nayuta_session_focus_out(NayutaClient *client, uint64_t session_id);
NayutaUiUpdate *nayuta_session_reset(NayutaClient *client, uint64_t session_id);
NayutaUiUpdate *nayuta_session_set_input_mode(
    NayutaClient *client,
    uint64_t session_id,
    NayutaInputMode mode
);

void nayuta_ui_update_free(NayutaUiUpdate *update);

// --- 共有 keymap / 除外アプリ（フロントが config.toml を直接読まないための C ABI） ---

typedef struct NayutaKeymap NayutaKeymap; // opaque

NayutaKeymap *nayuta_client_keymap(NayutaClient *client); // デーモン未接続なら NULL
void nayuta_keymap_free(NayutaKeymap *keymap);
bool nayuta_keymap_excludes_app(
    const NayutaKeymap *keymap,
    const char *process_name, // NULL 可
    const char *path          // NULL 可（実行ファイルのフルパス）
);
NayutaModeAction nayuta_keymap_resolve(
    const NayutaKeymap *keymap,
    const NayutaKeyEvent *event,
    bool open,       // 日本語入力が ON か
    bool composing   // プリエディット表示中か
);

// --- 診断 ---

// 0=Loading, 1=Ready, 2=Degraded, 3=Failed, UINT32_MAX=取得失敗
uint32_t nayuta_client_status_code(NayutaClient *client);
```

`nayuta_keymap_*` は `NayutaConfig::keymap` と `NayutaConfig::exclusions` のスナップショットを扱う。`nayuta_keymap_excludes_app` は `nayuta_proto::exclusion` の規則（プロセス名 / パス末尾一致 / `*` ワイルドカード）をそのまま使うため、Windows TSF と fcitx5 で判定がずれない。`nayuta_keymap_resolve` は `Ctrl+Space` などの割り当てを `NayutaModeAction` へ解決し、Windows TSF と同じ判断を C++ 側でも再現できるようにする。
