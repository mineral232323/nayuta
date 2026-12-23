//! エンジン・セッション・設定のライフサイクルを 1 箇所で管理するランタイム。
//!
//! [`NayutaRuntime`] はソケットにも UI にも依存しない。`nayuta-daemon` は
//! [`NayutaRuntime::handle_request`] を UDS / 名前付きパイプの上へ公開するだけになり、
//! Phase 3 の Android JNI は型付きメソッドを直接呼ぶ。

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;

use nayuta_engine::{Converter, EngineAssetOverrides, EngineConfig, EngineError, NayutaEngine};
use nayuta_proto::{
    default_config_path, EngineStatus, InputMode, KeyEvent, NayutaConfig, Request, Response,
    SessionAction, SessionId, UiUpdate, UserDictEntry, UserPos, PROTOCOL_VERSION,
};
use nayuta_session::{NullConverter, Session, SessionState};

use crate::config_store::{load_config_file, save_config_file};

/// ランタイムの初期化パラメータ。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// アセットディレクトリ（`dict/` と `model/`）。`None` なら自動探索。
    pub assets: Option<PathBuf>,
    /// データディレクトリ（`user_dict.tsv` / `semantic_learner.json` / `en_words.txt`）。
    pub data: Option<PathBuf>,
    /// `config.toml` のパス。`None` なら [`RuntimeConfig::default_config_path`]。
    pub config_path: Option<PathBuf>,
    /// ONNX Runtime のモデルセッションあたり intra-op スレッド数。
    ///
    /// [`NayutaRuntime::start_engine_load`] / [`NayutaRuntime::load_engine_sync`] に渡す値より
    /// こちらが優先される。
    pub intra_threads: Option<usize>,
}

impl RuntimeConfig {
    /// `NAYUTA_CONFIG_PATH` を尊重した既定の `config.toml` パス。
    pub fn default_config_path() -> PathBuf {
        default_config_path()
    }

    /// この設定が読み書きする `config.toml` のパス。
    pub fn resolved_config_path(&self) -> PathBuf {
        self.config_path.clone().unwrap_or_else(default_config_path)
    }
}

/// ランタイムの失敗。
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// `config.toml` の読み書きなど、ファイル入出力の失敗。
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// エンジン側の失敗（ユーザー辞書の永続化など）。
    #[error(transparent)]
    Engine(#[from] EngineError),
    /// エンジンがまだ読み込み中、または読み込みに失敗している。
    #[error("engine is not ready yet")]
    EngineUnavailable,
    /// 存在しないセッション ID。
    #[error("unknown session {0}")]
    UnknownSession(SessionId),
    /// 品詞を変えようとした語がユーザー辞書に無い。
    #[error("user dictionary entry not found: {reading} -> {surface}")]
    UserDictEntryMissing { reading: String, surface: String },
}

/// デバッグブリッジ・状態診断用のセッション内部スナップショット。
///
/// Android `DebugApi` が `Session` 内部の読み・文節・ライブ変換状態を観測するために使う。
#[derive(Debug, Clone, PartialEq)]
pub struct SessionDebugSnapshot {
    /// セッション状態名（`Idle` / `Composing` / `LatinComposing` / `LiveConverted` / `SegmentConverting`）。
    pub state: &'static str,
    /// 未確定の読み（ひらがな）。
    pub reading: String,
    /// 未確定読み内のカーソル位置（文字単位）。
    pub cursor: usize,
    /// 現在の入力モード。
    pub mode: InputMode,
    /// ライブ変換済み文字列（`LiveConverted` / `SegmentConverting` 中の結合表記）。
    pub live_preview: Option<String>,
    /// 文節一覧の区間読み開始・終了文字インデックス（`[start0, end0, start1, end1, ...]` 相当ではなく各文節）。
    pub segment_bounds: Vec<(usize, usize)>,
    /// 各文節の確定表記。
    pub segment_surfaces: Vec<String>,
    /// 各文節の候補リスト。
    pub segment_candidates: Vec<Vec<String>>,
    /// 各文節の選択中候補インデックス。
    pub segment_selected: Vec<usize>,
    /// 各文節の手動編集フラグ。
    pub segment_touched: Vec<bool>,
    /// 各文節の曖昧フラグ。
    pub segment_ambiguous: Vec<bool>,
    /// 各文節の曖昧さスコア。
    pub segment_ambiguity_scores: Vec<f32>,
    /// 注目中の文節インデックス。
    pub focused_segment: usize,
    /// ライブ曖昧フォーカス beta が有効か。
    pub ambiguous_focus: bool,
}
/// [`NayutaRuntime::status`] が返すエンジン稼働状況。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeStatus {
    /// エンジンの読み込み状態。
    pub engine_status: EngineStatus,
    /// 境界・カタカナモデル（v2 の Stage 2）が読み込めているか。
    pub has_scorer: bool,
    /// 表層リファイナ（`model/surface_refiner.onnx`）が読み込めているか。
    pub has_refiner: bool,
    /// 確定履歴学習の更新回数。
    pub online_updates: u64,
    /// ユーザー辞書の登録語数。
    pub user_dict_entries: usize,
}

fn session_state_name(state: SessionState) -> &'static str {
    match state {
        SessionState::Idle => "Idle",
        SessionState::Composing => "Composing",
        SessionState::LatinComposing => "LatinComposing",
        SessionState::LiveConverted => "LiveConverted",
        SessionState::SegmentConverting => "SegmentConverting",
    }
}

fn status_code(status: EngineStatus) -> u8 {
    match status {
        EngineStatus::Loading => 0,
        EngineStatus::Ready => 1,
        EngineStatus::Degraded => 2,
        EngineStatus::Failed => 3,
    }
}

fn status_from_code(code: u8) -> EngineStatus {
    match code {
        1 => EngineStatus::Ready,
        2 => EngineStatus::Degraded,
        3 => EngineStatus::Failed,
        _ => EngineStatus::Loading,
    }
}

/// 入力モードを `AtomicU8` に載せるためのコード（`InputMode` は `Copy` だが
/// `AtomicU8` で持つとモード参照がロック不要になる）。
fn input_mode_code(mode: InputMode) -> u8 {
    match mode {
        InputMode::Hiragana => 0,
        InputMode::Alphanumeric => 1,
    }
}

fn input_mode_from_code(code: u8) -> InputMode {
    match code {
        1 => InputMode::Alphanumeric,
        _ => InputMode::Hiragana,
    }
}

/// OS 非依存のランタイム本体。
///
/// 1 プロセスにつき 1 個を持つ想定で、内部はすべて `&self` から操作できる（JNI の
/// `Arc` 共有にも耐える）。
pub struct NayutaRuntime {
    engine: RwLock<Option<Arc<NayutaEngine>>>,
    status: AtomicU8,
    sessions: Mutex<HashMap<SessionId, Arc<Mutex<Session>>>>,
    next_session: AtomicU64,
    shutdown: AtomicBool,
    user_config: RwLock<NayutaConfig>,
    config_path: PathBuf,
    /// 全フロントエンド・入力欄をまたいで共有する現在の入力モード（かな／英数）。
    global_input_mode: AtomicU8,
    assets: Option<PathBuf>,
    data: Option<PathBuf>,
    intra_threads: Option<usize>,
    assets_override: Option<EngineAssetOverrides>,
    ort_dylib_path: Option<PathBuf>,
}

impl std::fmt::Debug for NayutaRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NayutaRuntime")
            .field("config_path", &self.config_path)
            .field("assets", &self.assets)
            .field("data", &self.data)
            .field("engine_status", &self.engine_status())
            .field("sessions", &self.session_count())
            .finish()
    }
}

impl NayutaRuntime {
    /// `config_path` の `config.toml` を読み込んで初期化する（無ければ既定値）。
    ///
    /// エンジンはまだ読み込まない。[`NayutaRuntime::start_engine_load`] か
    /// [`NayutaRuntime::load_engine_sync`] で読み込む。
    pub fn new(config: RuntimeConfig) -> Self {
        let user_config = load_config_file(&config.resolved_config_path());
        NayutaRuntime::with_user_config(config, user_config)
    }

    /// 呼び出し側が読み込み・マージ済みの設定で初期化する（`config.toml` は読まない）。
    ///
    /// CLI フラグや環境変数の上書きを反映済みの設定を渡したいときに使う。
    /// APK 内アセットを使う Android は
    /// [`NayutaRuntime::new_with_engine_assets`] を使う。
    pub fn with_user_config(config: RuntimeConfig, user_config: NayutaConfig) -> Self {
        NayutaRuntime::build(config, user_config, None, None)
    }

    /// Android JNI 用: APK 内アセットの差し替えと ONNX Runtime の明示パスを添えて初期化する。
    ///
    /// `RuntimeConfig` は Desktop（`nayuta-daemon`）が構造体リテラルで組み立てているため
    /// フィールドを増やさず、Android 固有の 2 つはここで受け取る。
    /// `config.toml` を読む点は [`NayutaRuntime::new`] と同じ。
    pub fn new_with_engine_assets(
        config: RuntimeConfig,
        assets_override: Option<EngineAssetOverrides>,
        ort_dylib_path: Option<PathBuf>,
    ) -> Self {
        let user_config = load_config_file(&config.resolved_config_path());
        NayutaRuntime::build(config, user_config, assets_override, ort_dylib_path)
    }

    /// 共通の組み立て。
    fn build(
        config: RuntimeConfig,
        user_config: NayutaConfig,
        assets_override: Option<EngineAssetOverrides>,
        ort_dylib_path: Option<PathBuf>,
    ) -> Self {
        NayutaRuntime {
            engine: RwLock::new(None),
            status: AtomicU8::new(status_code(EngineStatus::Loading)),
            sessions: Mutex::new(HashMap::new()),
            next_session: AtomicU64::new(1),
            shutdown: AtomicBool::new(false),
            user_config: RwLock::new(user_config.sanitized()),
            config_path: config.resolved_config_path(),
            global_input_mode: AtomicU8::new(input_mode_code(InputMode::Hiragana)),
            assets: config.assets,
            data: config.data,
            intra_threads: config.intra_threads,
            assets_override,
            ort_dylib_path,
        }
    }

    /// バックグラウンドでエンジンを読み込む。
    ///
    /// 返り値の [`JoinHandle`] は読み込み完了まで待つためのもの（デーモンの停止時に join する）。
    /// スレッドを起動できなかった場合は `None` を返し、状態を
    /// [`EngineStatus::Failed`] にする。
    pub fn start_engine_load(self: &Arc<Self>, intra_threads: usize) -> Option<JoinHandle<()>> {
        let runtime = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("nayuta-engine-load".to_string())
            .spawn(move || runtime.open_and_install(intra_threads));
        match spawned {
            Ok(handle) => Some(handle),
            Err(error) => {
                tracing::error!("could not start the engine loader: {error}");
                self.set_engine_status(EngineStatus::Failed);
                None
            }
        }
    }

    /// 呼び出し元スレッドで同期的にエンジンを読み込む。
    ///
    /// Android JNI のように「読み込み中」を UI へ見せない呼び出し元向け。
    pub fn load_engine_sync(&self, intra_threads: usize) {
        self.open_and_install(intra_threads);
    }

    /// エンジンを開いて差し替え、現在の設定をエンジンへ反映する。
    fn open_and_install(&self, intra_threads: usize) {
        let cfg = self.get_config();
        let engine_config = EngineConfig {
            assets_dir: self.assets.clone(),
            data_dir: self.data.clone(),
            intra_threads: Some(self.intra_threads.unwrap_or(intra_threads)),
            // 学習器を開くかどうかはユーザー設定を見てから決める。
            online_learning_enabled: Some(cfg.online_learning),
            // Android の APK 内アセット（`AssetManager.openFd()`）と ONNX Runtime の明示パス。
            assets_override: self.assets_override.clone(),
            ort_dylib_path: self.ort_dylib_path.clone(),
            ..EngineConfig::default()
        };
        match NayutaEngine::open(engine_config) {
            Ok(engine) => {
                engine.set_english_enabled(cfg.english_conversion);
                engine.set_surface_refiner_enabled(cfg.surface_refiner);
                engine.set_online_learning_enabled(cfg.online_learning);
                engine.set_user_dict_prefer_top(cfg.user_dict_prefer_top);
                let status = if engine.has_scorer() {
                    EngineStatus::Ready
                } else {
                    EngineStatus::Degraded
                };
                self.set_engine(Some(Arc::new(engine)));
                self.set_engine_status(status);
                tracing::info!("engine ready ({status:?})");
            }
            Err(error) => {
                self.set_engine(None);
                self.set_engine_status(EngineStatus::Failed);
                tracing::error!("engine failed to load: {error}");
            }
        }
    }

    /// 読み込み済みエンジン。読み込み中・失敗時は `None`。
    pub fn engine(&self) -> Option<Arc<NayutaEngine>> {
        self.engine
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// エンジンを差し替える（主にテストとインジェクション用）。
    pub fn set_engine(&self, engine: Option<Arc<NayutaEngine>>) {
        *self
            .engine
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = engine;
    }

    /// 現在のエンジン稼働状況。
    pub fn engine_status(&self) -> EngineStatus {
        status_from_code(self.status.load(Ordering::SeqCst))
    }

    /// エンジン稼働状況を設定する（読み込みスレッドとテストが使う）。
    pub fn set_engine_status(&self, status: EngineStatus) {
        self.status.store(status_code(status), Ordering::SeqCst);
    }

    /// 停止要求が出ているか。
    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// 停止要求を記録する（実際にスレッドを止めるのは呼び出し側）。
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    /// [`Response::Status`] の中身を組み立てる。
    pub fn status(&self) -> RuntimeStatus {
        let engine = self.engine();
        RuntimeStatus {
            engine_status: self.engine_status(),
            has_scorer: engine.as_ref().is_some_and(|engine| engine.has_scorer()),
            has_refiner: engine.as_ref().is_some_and(|engine| engine.has_refiner()),
            online_updates: engine
                .as_ref()
                .map(|engine| engine.online_update_count())
                .unwrap_or(0),
            user_dict_entries: engine
                .as_ref()
                .map(|engine| engine.user_dict_len())
                .unwrap_or(0),
        }
    }

    /// 現在のユーザー設定。
    pub fn get_config(&self) -> NayutaConfig {
        self.user_config
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// 設定を保存し、開いているセッションとエンジンへ即時反映する。
    ///
    /// `user_dict_prefer_top` を含む全項目を反映する（エンジンを開く前に設定された値も
    /// [`NayutaRuntime::open_and_install`] が読み直す）。
    pub fn set_config(&self, config: &NayutaConfig) -> Result<NayutaConfig, RuntimeError> {
        self.apply_config(config.clone())
    }

    /// [`NayutaRuntime::set_config`] と同じ。所有権を受け取る版。
    pub fn apply_config(&self, config: NayutaConfig) -> Result<NayutaConfig, RuntimeError> {
        let sanitized = config.sanitized();
        save_config_file(&self.config_path, &sanitized)?;
        *self
            .user_config
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = sanitized.clone();
        let sessions = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for session in sessions.values() {
            session
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .apply_config(&sanitized);
        }
        drop(sessions);
        if let Some(engine) = self.engine() {
            engine.set_english_enabled(sanitized.english_conversion);
            engine.set_surface_refiner_enabled(sanitized.surface_refiner);
            engine.set_online_learning_enabled(sanitized.online_learning);
            engine.set_user_dict_prefer_top(sanitized.user_dict_prefer_top);
        }
        Ok(sanitized)
    }

    /// 新しいセッションを作る。
    ///
    /// 起動直後のセッションはデーモン全体の入力モードを引き継ぐ（入力欄やアプリを
    /// 移っても「かな／英数」が揃う。`0.3.5` の全フロント共有モード）。
    pub fn create_session(&self) -> SessionId {
        let session_id = self.next_session.fetch_add(1, Ordering::SeqCst);
        let mut session = Session::from_config(&self.get_config());
        let mode = self.global_input_mode();
        if mode != InputMode::Hiragana {
            let _ = session.set_input_mode(mode);
        }
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(session_id, Arc::new(Mutex::new(session)));
        session_id
    }

    /// セッションを破棄する（存在しなくても成功扱い）。
    pub fn destroy_session(&self, session_id: SessionId) {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&session_id);
    }

    /// セッションのハンドル。存在しなければ `None`。
    pub fn session(&self, session_id: SessionId) -> Option<Arc<Mutex<Session>>> {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&session_id)
            .cloned()
    }

    /// 現在のセッション数。
    pub fn session_count(&self) -> usize {
        self.sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// セッションをロックし、現在のコンバータとエンジン状態を添えて処理する。
    fn with_session<T>(
        &self,
        session_id: SessionId,
        f: impl FnOnce(&mut Session, &dyn Converter, EngineStatus) -> T,
    ) -> Result<T, RuntimeError> {
        static NULL_CONVERTER: NullConverter = NullConverter;
        let session = self
            .session(session_id)
            .ok_or(RuntimeError::UnknownSession(session_id))?;
        let engine = self.engine();
        let converter: &dyn Converter = match engine.as_deref() {
            Some(engine) => engine,
            None => &NULL_CONVERTER,
        };
        let status = self.engine_status();
        let mut session = session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(f(&mut session, converter, status))
    }

    /// 物理キー入力を処理する。
    ///
    /// 入力前にセッションのモードをデーモン全体のモードへ揃える。揃えたのに UI 更新が
    /// モードを持っていない場合は、インジケータ描画用にモードを載せる。
    pub fn process_key(
        &self,
        session_id: SessionId,
        key: &KeyEvent,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
    ) -> Result<UiUpdate, RuntimeError> {
        self.with_session(session_id, |session, converter, status| {
            let synced = self.sync_input_mode(session);
            let mut update = session.process_key(
                key,
                surrounding_context,
                surrounding_context_after,
                converter,
                status,
            );
            if let Some(mode) = synced {
                if update.mode.is_none() {
                    update = update.mode(mode);
                }
            }
            update
        })
    }

    /// 論理入力アクションを処理する（Android のソフトキーボードを含む共通経路）。
    ///
    /// モード同期は [`NayutaRuntime::process_key`] と同じ扱いにする。
    pub fn process_action(&self, action: &SessionAction) -> Result<UiUpdate, RuntimeError> {
        self.with_session(action.session_id, |session, converter, status| {
            let synced = self.sync_input_mode(session);
            // 機密入力欄（パスワード・シークレットモード等）では学習も辞書登録もしない。
            session.set_learning_inhibited(action.inhibit_learning);
            let mut update = session.process_action(
                &action.action,
                action.surrounding_context.as_deref(),
                action.surrounding_context_after.as_deref(),
                converter,
                status,
            );
            if let Some(mode) = synced {
                if update.mode.is_none() {
                    update = update.mode(mode);
                }
            }
            update
        })
    }

    /// ライブ変換タイマーが発火したときに呼ぶ。
    pub fn trigger_live_convert(
        &self,
        session_id: SessionId,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
    ) -> Result<UiUpdate, RuntimeError> {
        self.with_session(session_id, |session, converter, status| {
            session.trigger_live_convert(
                surrounding_context,
                surrounding_context_after,
                converter,
                status,
            )
        })
    }

    /// 候補ウィンドウから候補を選ぶ。
    pub fn select_candidate(
        &self,
        session_id: SessionId,
        index: usize,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
    ) -> Result<UiUpdate, RuntimeError> {
        self.with_session(session_id, |session, converter, _status| {
            session.select_candidate(
                index,
                surrounding_context,
                surrounding_context_after,
                converter,
            )
        })
    }

    /// フォーカスが外れたとき未確定を確定する。
    pub fn focus_out(&self, session_id: SessionId) -> Result<UiUpdate, RuntimeError> {
        self.with_session(session_id, |session, _converter, _status| {
            session.focus_out()
        })
    }

    /// セッションを初期状態に戻す。
    pub fn reset(&self, session_id: SessionId) -> Result<UiUpdate, RuntimeError> {
        self.with_session(session_id, |session, _converter, _status| session.reset())
    }

    /// デーモン全体（全フロントエンド・全入力欄）で共有する入力モード。
    pub fn global_input_mode(&self) -> InputMode {
        input_mode_from_code(self.global_input_mode.load(Ordering::SeqCst))
    }

    /// セッションを作らずにデーモン全体の入力モードを更新する。
    pub fn set_global_input_mode(&self, mode: InputMode) {
        self.global_input_mode
            .store(input_mode_code(mode), Ordering::SeqCst);
    }

    /// セッションのモードをデーモン全体のモードへ揃える。
    ///
    /// 揃えた場合はそのモードを返す。入力処理の入口（[`NayutaRuntime::process_key`] /
    /// [`NayutaRuntime::process_action`]）で呼び、フロントエンドが自分のモードだけを
    /// 更新した場合でも入力の解釈がずれないようにする。
    fn sync_input_mode(&self, session: &mut Session) -> Option<InputMode> {
        let mode = self.global_input_mode();
        if session.input_mode() == mode {
            return None;
        }
        let _ = session.set_input_mode(mode);
        Some(mode)
    }

    /// 入力モードを切り替える（未確定があれば確定する）。
    ///
    /// デーモン全体のモードも同時に更新するので、次に作られるセッションもこのモードで始まる。
    pub fn set_input_mode(
        &self,
        session_id: SessionId,
        mode: InputMode,
    ) -> Result<UiUpdate, RuntimeError> {
        self.set_global_input_mode(mode);
        self.with_session(session_id, |session, _converter, _status| {
            session.set_input_mode(mode)
        })
    }

    /// セッション内部のデバッグスナップショットを返す（未知の ID は `None`）。
    pub fn session_snapshot(&self, session_id: SessionId) -> Option<SessionDebugSnapshot> {
        let session = self.session(session_id)?;
        let session = session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = session.state();
        let segments = session.segments();
        let segment_selected = session.selected_indices().to_vec();
        let segment_surfaces: Vec<String> = segments
            .iter()
            .enumerate()
            .map(|(i, s)| s.surface(session.selected_candidate(i)).to_string())
            .collect();
        let live_preview = if matches!(
            state,
            SessionState::LiveConverted | SessionState::SegmentConverting
        ) && !segment_surfaces.is_empty()
        {
            Some(segment_surfaces.concat())
        } else {
            None
        };
        Some(SessionDebugSnapshot {
            state: session_state_name(state),
            reading: session.reading().to_string(),
            cursor: session.composing_cursor(),
            mode: session.input_mode(),
            live_preview,
            segment_bounds: segments.iter().map(|s| (s.start, s.end)).collect(),
            segment_surfaces,
            segment_candidates: segments.iter().map(|s| s.candidates.clone()).collect(),
            segment_selected,
            segment_touched: session.touched_flags().to_vec(),
            segment_ambiguous: segments.iter().map(|s| s.ambiguous).collect(),
            segment_ambiguity_scores: segments.iter().map(|s| s.ambiguity_score).collect(),
            focused_segment: session.focused_segment(),
            ambiguous_focus: session.ambiguous_focus(),
        })
    }

    /// エンジンが無ければ [`RuntimeError::EngineUnavailable`]。
    fn engine_or_err(&self) -> Result<Arc<NayutaEngine>, RuntimeError> {
        self.engine().ok_or(RuntimeError::EngineUnavailable)
    }

    /// 既定の品詞（名詞）でユーザー辞書へ追加する。
    pub fn user_dict_add(&self, reading: &str, surface: &str) -> Result<bool, RuntimeError> {
        Ok(self.engine_or_err()?.add_user_entry(reading, surface)?)
    }

    /// 品詞を指定してユーザー辞書へ追加する。
    pub fn user_dict_add_with_pos(
        &self,
        reading: &str,
        surface: &str,
        pos: UserPos,
    ) -> Result<bool, RuntimeError> {
        Ok(self
            .engine_or_err()?
            .add_user_entry_with_pos(reading, surface, pos)?)
    }

    /// ユーザー辞書から削除する（未登録なら `false`）。
    pub fn user_dict_remove(&self, reading: &str, surface: &str) -> Result<bool, RuntimeError> {
        Ok(self.engine_or_err()?.remove_user_entry(reading, surface)?)
    }

    /// 登録済みエントリの品詞を更新する。
    ///
    /// 戻り値は「実際に変更したか」。同じ品詞を再指定した場合は `false` だが成功扱い。
    /// 未登録の `(reading, surface)` は [`RuntimeError::UserDictEntryMissing`]。
    pub fn user_dict_set_pos(
        &self,
        reading: &str,
        surface: &str,
        pos: UserPos,
    ) -> Result<bool, RuntimeError> {
        let engine = self.engine_or_err()?;
        let registered = engine
            .user_dict_entries_with_pos(reading)
            .iter()
            .any(|entry| entry.surface == surface);
        if !registered {
            return Err(RuntimeError::UserDictEntryMissing {
                reading: reading.to_string(),
                surface: surface.to_string(),
            });
        }
        Ok(engine.set_user_entry_pos(reading, surface, pos)?)
    }

    /// 全登録内容（読み順、`(reading, surface)`）。
    pub fn user_dict_entries(&self) -> Result<Vec<(String, String)>, RuntimeError> {
        Ok(self.engine_or_err()?.user_dict_all_entries())
    }

    /// 全登録内容（読み順、品詞込み）。
    pub fn user_dict_entries_with_pos(&self) -> Result<Vec<UserDictEntry>, RuntimeError> {
        Ok(self.engine_or_err()?.user_dict_all_entries_with_pos())
    }

    /// `読み\t表記[\t品詞]` の TSV を書き出す。
    pub fn user_dict_export_tsv(&self) -> Result<String, RuntimeError> {
        Ok(self.engine_or_err()?.export_user_dict_tsv())
    }

    /// `読み\t表記[\t品詞]` 行を取り込み、追加件数を返す。
    pub fn user_dict_import_tsv(&self, tsv: &str) -> Result<usize, RuntimeError> {
        Ok(self.engine_or_err()?.import_user_dict_tsv(tsv)?)
    }

    /// ユーザー辞書を空にする。
    pub fn user_dict_clear(&self) -> Result<(), RuntimeError> {
        Ok(self.engine_or_err()?.clear_user_dict()?)
    }

    /// 確定履歴学習をリセットする。
    pub fn learning_reset(&self) -> Result<(), RuntimeError> {
        Ok(self.engine_or_err()?.reset_online_learning()?)
    }

    /// 意味ベクトル学習の JSON（`semantic_learner.json` と同じ形式）。
    pub fn learning_export_json(&self) -> Result<String, RuntimeError> {
        Ok(self.engine_or_err()?.export_online_learning_json()?)
    }

    /// 確定履歴学習の JSON を取り込み、新しい確定回数を返す。
    pub fn learning_import_json(&self, json: &str) -> Result<u64, RuntimeError> {
        Ok(self.engine_or_err()?.import_online_learning_json(json)?)
    }

    /// カスタム英単語ファイル（`en_words.txt`）を読む。
    pub fn english_words_get(&self) -> Result<String, RuntimeError> {
        Ok(self.engine_or_err()?.read_user_english_words()?)
    }

    /// カスタム英単語ファイル（`en_words.txt`）を書き、予測器へ即時反映する。
    pub fn english_words_set(&self, content: &str) -> Result<(), RuntimeError> {
        Ok(self.engine_or_err()?.write_user_english_words(content)?)
    }

    /// 1 つの [`Request`] を処理する。
    ///
    /// 返り値の `bool` は「応答後にプロセスを止めるべきか」（[`Request::Shutdown`]）。
    /// ソケット層はこれをそのまま使う。
    pub fn handle_request(&self, request: &Request) -> (Response, bool) {
        match request {
            Request::Hello {
                protocol_version,
                client_name,
            } => {
                if *protocol_version != PROTOCOL_VERSION {
                    return (
                        Response::Error {
                            message: format!(
                                "protocol version mismatch: runtime {PROTOCOL_VERSION}, client {protocol_version}"
                            ),
                        },
                        false,
                    );
                }
                tracing::debug!(client = %client_name, "client connected");
                (
                    Response::Hello {
                        protocol_version: PROTOCOL_VERSION,
                        engine_status: self.engine_status(),
                        // インプロセス（Android）ではプロセス ID がそのままアプリのものになる。
                        daemon_pid: std::process::id(),
                    },
                    false,
                )
            }
            Request::Status => {
                let status = self.status();
                (
                    Response::Status {
                        engine_status: status.engine_status,
                        has_scorer: status.has_scorer,
                        has_refiner: status.has_refiner,
                        online_updates: status.online_updates,
                        user_dict_entries: status.user_dict_entries,
                    },
                    false,
                )
            }
            Request::CreateSession => (
                Response::SessionCreated {
                    session_id: self.create_session(),
                },
                false,
            ),
            Request::DestroySession { session_id } => {
                self.destroy_session(*session_id);
                (Response::Ok, false)
            }
            Request::ProcessKey {
                session_id,
                key,
                surrounding_context,
                surrounding_context_after,
            } => ui(self.process_key(
                *session_id,
                key,
                surrounding_context.as_deref(),
                surrounding_context_after.as_deref(),
            )),
            Request::SessionAction(action) => ui(self.process_action(action)),
            Request::TriggerLiveConvert {
                session_id,
                surrounding_context,
                surrounding_context_after,
            } => ui(self.trigger_live_convert(
                *session_id,
                surrounding_context.as_deref(),
                surrounding_context_after.as_deref(),
            )),
            Request::SelectCandidate {
                session_id,
                index,
                surrounding_context,
                surrounding_context_after,
            } => ui(self.select_candidate(
                *session_id,
                *index,
                surrounding_context.as_deref(),
                surrounding_context_after.as_deref(),
            )),
            Request::FocusOut { session_id } => ui(self.focus_out(*session_id)),
            Request::Reset { session_id } => ui(self.reset(*session_id)),
            Request::SetInputMode { session_id, mode } => {
                ui(self.set_input_mode(*session_id, *mode))
            }
            Request::GetInputMode => (Response::InputMode(self.global_input_mode()), false),
            Request::SetGlobalInputMode { mode } => {
                self.set_global_input_mode(*mode);
                (Response::Ok, false)
            }
            Request::UserDictAdd { reading, surface } => {
                done(self.user_dict_add(reading, surface).map(|_| ()))
            }
            Request::UserDictAddWithPos {
                reading,
                surface,
                pos,
            } => done(
                self.user_dict_add_with_pos(reading, surface, *pos)
                    .map(|_| ()),
            ),
            Request::UserDictSetPos {
                reading,
                surface,
                pos,
            } => done(self.user_dict_set_pos(reading, surface, *pos).map(|_| ())),
            Request::UserDictRemove { reading, surface } => {
                done(self.user_dict_remove(reading, surface).map(|_| ()))
            }
            Request::UserDictList => match self.user_dict_entries() {
                Ok(entries) => (Response::UserDictEntries(entries), false),
                Err(error) => error_response(error),
            },
            Request::UserDictListWithPos => match self.user_dict_entries_with_pos() {
                Ok(entries) => (Response::UserDictEntriesWithPos(entries), false),
                Err(error) => error_response(error),
            },
            Request::UserDictExport => match self.user_dict_export_tsv() {
                Ok(tsv) => (Response::UserDictTsv(tsv), false),
                Err(error) => error_response(error),
            },
            Request::UserDictImport { tsv } => match self.user_dict_import_tsv(tsv) {
                Ok(count) => (Response::ImportedCount(count), false),
                Err(error) => error_response(error),
            },
            Request::UserDictClear => done(self.user_dict_clear()),
            Request::Shutdown => {
                self.shutdown();
                (Response::Ok, true)
            }
            Request::GetConfig => (Response::Config(self.get_config()), false),
            Request::SetConfig(new_config) => match self.set_config(new_config) {
                Ok(saved) => (Response::Config(saved), false),
                Err(error) => (
                    Response::Error {
                        message: format!("failed to save config: {error}"),
                    },
                    false,
                ),
            },
            Request::ResetLearning => done(self.learning_reset()),
            Request::LearningExport => match self.learning_export_json() {
                Ok(json) => (Response::LearningJson(json), false),
                Err(error) => error_response(error),
            },
            Request::LearningImport { json } => match self.learning_import_json(json) {
                Ok(updates) => (Response::LearningUpdates(updates), false),
                Err(error) => error_response(error),
            },
            Request::EnglishWordsGet => match self.english_words_get() {
                Ok(content) => (Response::EnglishWords(content), false),
                Err(error) => error_response(error),
            },
            Request::EnglishWordsSet { content } => done(self.english_words_set(content)),
        }
    }
}

fn error_response(error: RuntimeError) -> (Response, bool) {
    (
        Response::Error {
            message: error.to_string(),
        },
        false,
    )
}

fn ui(result: Result<UiUpdate, RuntimeError>) -> (Response, bool) {
    match result {
        Ok(update) => (Response::Ui(update), false),
        Err(error) => error_response(error),
    }
}

fn done(result: Result<(), RuntimeError>) -> (Response, bool) {
    match result {
        Ok(()) => (Response::Ok, false),
        Err(error) => error_response(error),
    }
}
