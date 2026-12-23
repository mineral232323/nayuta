//! # nayuta-client
//!
//! Synchronous client for `nayuta-daemon`: framing, auto-start, safe reconnect and typed
//! helpers for every request/response pair of `docs/PROTOCOL.md`.
//!
//! ```no_run
//! use nayuta_client::{ClientConfig, NayutaClient};
//! use nayuta_proto::{KeyCode, KeyEvent};
//!
//! # fn main() -> Result<(), nayuta_client::ClientError> {
//! let mut client = NayutaClient::connect_or_spawn(ClientConfig::default())?;
//! let session = client.create_session()?;
//! let update = client.process_key(session, &KeyEvent::ch('a'), None, None)?;
//! println!("{:?}", update.preedit);
//! client.destroy_session(session)?;
//! # Ok(())
//! # }
//! ```

#![deny(missing_debug_implementations)]

use std::fmt;
use std::io;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use interprocess::local_socket::{ConnectOptions, Stream};
use nayuta_proto::{
    default_endpoint, read_frame, to_name, write_frame, EngineStatus, FrameError, InputMode,
    KeyEvent, NayutaConfig, Request, Response, SessionAction, SessionId, UiUpdate, UserDictEntry,
    UserPos, PROTOCOL_VERSION,
};

/// Environment variable pointing at the daemon binary used by `auto_spawn`.
pub const DAEMON_BIN_ENV: &str = "NAYUTA_DAEMON_BIN";

/// File name of the daemon binary.
pub const DAEMON_BIN_NAME: &str = "nayuta-daemon";

/// Default client name reported in `Request::Hello`.
pub const DEFAULT_CLIENT_NAME: &str = "nayuta-client";

/// Delay between connection attempts while auto-spawning the daemon.
const SPAWN_RETRY_DELAY: Duration = Duration::from_millis(20);

/// Number of connection attempts after spawning the daemon (20ms × 100 = 2s).
///
/// The daemon binds its socket immediately, but a cold start still has to load a 10–20 MB
/// executable (plus antivirus scanning on Windows), so 500 ms was too short: the frontend gave up
/// while the daemon was still starting and the next attempt re-spawned it.
const SPAWN_RETRIES: usize = 100;

/// Everything needed to connect.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    /// Socket path (Unix) or pipe name (Windows); defaults to [`default_endpoint`].
    pub endpoint: String,
    /// Name reported to the daemon in `Hello`.
    pub client_name: String,
    /// Spawn `nayuta-daemon` when the first connect fails.
    pub auto_spawn: bool,
    /// Explicit daemon binary; `None` uses `NAYUTA_DAEMON_BIN`, then the sibling binary, then
    /// `PATH`.
    pub daemon_bin: Option<PathBuf>,
    /// Connect timeout, and the time budget spent retrying after an auto-spawn.
    pub timeout: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        ClientConfig {
            endpoint: default_endpoint(),
            client_name: DEFAULT_CLIENT_NAME.to_string(),
            auto_spawn: true,
            daemon_bin: None,
            timeout: Duration::from_secs(2),
        }
    }
}

impl ClientConfig {
    /// Config for an explicit endpoint, with auto-spawn enabled.
    pub fn with_endpoint(endpoint: impl Into<String>) -> Self {
        ClientConfig {
            endpoint: endpoint.into(),
            ..ClientConfig::default()
        }
    }
}

/// Errors produced by the client.
#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("local socket error: {0}")]
    Io(#[from] io::Error),
    #[error("framing error: {0}")]
    Frame(#[from] FrameError),
    #[error("could not connect to {endpoint}: {source}")]
    Connect {
        endpoint: String,
        #[source]
        source: io::Error,
    },
    #[error("daemon reported an error: {0}")]
    Remote(String),
    #[error("unexpected response (expected {expected})")]
    Unexpected { expected: &'static str },
    #[error("protocol version mismatch: daemon speaks {daemon}, client speaks {client}")]
    VersionMismatch { daemon: u32, client: u32 },
    #[error("failed to start {bin}: {source}")]
    Spawn {
        bin: String,
        #[source]
        source: io::Error,
    },
}

/// What the daemon answered to `Hello`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HelloInfo {
    pub protocol_version: u32,
    pub engine_status: EngineStatus,
    pub daemon_pid: u32,
}

/// What the daemon answered to `Status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatusInfo {
    pub engine_status: EngineStatus,
    pub has_scorer: bool,
    pub has_refiner: bool,
    pub online_updates: u64,
    pub user_dict_entries: usize,
}

/// A connected daemon session stream.
pub struct NayutaClient {
    stream: Stream,
    config: ClientConfig,
    hello: HelloInfo,
}

impl fmt::Debug for NayutaClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NayutaClient")
            .field("endpoint", &self.config.endpoint)
            .field("client_name", &self.config.client_name)
            .field("hello", &self.hello)
            .finish()
    }
}

impl NayutaClient {
    /// Connects (without spawning) and performs the `Hello` handshake.
    pub fn connect(config: ClientConfig) -> Result<Self, ClientError> {
        let (stream, hello) = Self::open(&config)?;
        Ok(NayutaClient {
            stream,
            config,
            hello,
        })
    }

    /// Connects, spawning `nayuta-daemon` when allowed and the first attempt fails.
    pub fn connect_or_spawn(config: ClientConfig) -> Result<Self, ClientError> {
        match Self::connect(config.clone()) {
            Ok(client) => Ok(client),
            Err(first) => {
                if !config.auto_spawn {
                    return Err(first);
                }
                if let Err(source) = spawn_daemon(&config) {
                    return Err(ClientError::Spawn {
                        bin: resolve_daemon_bin(&config).display().to_string(),
                        source,
                    });
                }
                let deadline = std::time::Instant::now() + config.timeout;
                let mut last = first;
                for _ in 0..SPAWN_RETRIES {
                    std::thread::sleep(SPAWN_RETRY_DELAY);
                    match Self::connect(config.clone()) {
                        Ok(client) => return Ok(client),
                        Err(error) => last = error,
                    }
                    if std::time::Instant::now() > deadline {
                        break;
                    }
                }
                Err(last)
            }
        }
    }

    fn open(config: &ClientConfig) -> Result<(Stream, HelloInfo), ClientError> {
        let name = to_name(&config.endpoint).map_err(|source| ClientError::Connect {
            endpoint: config.endpoint.clone(),
            source,
        })?;
        let stream = ConnectOptions::new()
            .name(name)
            .wait_mode(interprocess::ConnectWaitMode::Timeout(
                config.timeout,
            ))
            .connect_sync()
            .map_err(|source| ClientError::Connect {
                endpoint: config.endpoint.clone(),
                source,
            })?;
        let mut client = NayutaClient {
            stream,
            config: config.clone(),
            hello: HelloInfo {
                protocol_version: PROTOCOL_VERSION,
                engine_status: EngineStatus::Loading,
                daemon_pid: 0,
            },
        };
        client.hello = client.handshake()?;
        Ok((client.stream, client.hello))
    }

    /// Configuration this client was built with.
    pub fn config(&self) -> &ClientConfig {
        &self.config
    }

    /// Result of the initial `Hello`.
    pub fn hello_info(&self) -> HelloInfo {
        self.hello
    }

    /// Endpoint this client is connected to.
    pub fn endpoint(&self) -> &str {
        &self.config.endpoint
    }

    /// Re-opens the stream and repeats the `Hello` handshake.
    pub fn reconnect(&mut self) -> Result<(), ClientError> {
        let (stream, hello) = Self::open(&self.config)?;
        self.stream = stream;
        self.hello = hello;
        Ok(())
    }

    fn handshake(&mut self) -> Result<HelloInfo, ClientError> {
        let request = Request::Hello {
            protocol_version: PROTOCOL_VERSION,
            client_name: self.config.client_name.clone(),
        };
        let response = self.roundtrip(&request)?;
        match response {
            Response::Hello {
                protocol_version,
                engine_status,
                daemon_pid,
            } => {
                if protocol_version != PROTOCOL_VERSION {
                    return Err(ClientError::VersionMismatch {
                        daemon: protocol_version,
                        client: PROTOCOL_VERSION,
                    });
                }
                Ok(HelloInfo {
                    protocol_version,
                    engine_status,
                    daemon_pid,
                })
            }
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "Hello",
            }),
        }
    }

    fn write_request(&mut self, request: &Request) -> Result<(), ClientError> {
        write_frame(&mut self.stream, request)?;
        Ok(())
    }

    fn read_response(&mut self) -> Result<Response, ClientError> {
        match read_frame::<_, Response>(&mut self.stream)? {
            Some(response) => Ok(response),
            None => Err(ClientError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "daemon closed the connection",
            ))),
        }
    }

    /// One immediate request/response exchange, no reconnect.
    fn roundtrip(&mut self, request: &Request) -> Result<Response, ClientError> {
        self.write_request(request)?;
        self.read_response()
    }

    /// Sends a request, transparently reconnecting and retrying once on a transport failure.
    pub fn send(&mut self, request: &Request) -> Result<Response, ClientError> {
        let retryable = !matches!(request, Request::Shutdown);
        match self.roundtrip(request) {
            Ok(response) => Ok(response),
            Err(error) if retryable && error.is_transport() => {
                self.reconnect()?;
                self.roundtrip(request)
            }
            Err(error) => Err(error),
        }
    }

    /// Raw typed request/response.
    pub fn request(&mut self, request: &Request) -> Result<Response, ClientError> {
        self.send(request)
    }

    fn session_ui(&mut self, request: &Request) -> Result<UiUpdate, ClientError> {
        expect_ui(self.send(request)?)
    }

    /// `Status`.
    pub fn status(&mut self) -> Result<StatusInfo, ClientError> {
        match self.send(&Request::Status)? {
            Response::Status {
                engine_status,
                has_scorer,
                has_refiner,
                online_updates,
                user_dict_entries,
            } => Ok(StatusInfo {
                engine_status,
                has_scorer,
                has_refiner,
                online_updates,
                user_dict_entries,
            }),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected { expected: "Status" }),
        }
    }

    /// `CreateSession`.
    pub fn create_session(&mut self) -> Result<SessionId, ClientError> {
        match self.send(&Request::CreateSession)? {
            Response::SessionCreated { session_id } => Ok(session_id),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "SessionCreated",
            }),
        }
    }

    /// `DestroySession`.
    pub fn destroy_session(&mut self, session_id: SessionId) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::DestroySession { session_id })?)
    }

    /// `ProcessKey`.
    pub fn process_key(
        &mut self,
        session_id: SessionId,
        key: &KeyEvent,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
    ) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::ProcessKey {
            session_id,
            key: key.clone(),
            surrounding_context: surrounding_context.map(str::to_string),
            surrounding_context_after: surrounding_context_after.map(str::to_string),
        })
    }

    /// `SessionAction`: 論理入力アクション（かな直接入力・文節編集・候補選択など）を 1 つ流す。
    ///
    /// 対象セッションと周辺テキストは [`SessionAction`] 自身が持つので、`ProcessKey` のように
    /// 別引数で渡す必要はない。
    pub fn session_action(&mut self, action: &SessionAction) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::SessionAction(action.clone()))
    }

    /// `TriggerLiveConvert`.
    pub fn trigger_live_convert(
        &mut self,
        session_id: SessionId,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
    ) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::TriggerLiveConvert {
            session_id,
            surrounding_context: surrounding_context.map(str::to_string),
            surrounding_context_after: surrounding_context_after.map(str::to_string),
        })
    }

    /// `SelectCandidate`.
    pub fn select_candidate(
        &mut self,
        session_id: SessionId,
        index: usize,
        surrounding_context: Option<&str>,
        surrounding_context_after: Option<&str>,
    ) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::SelectCandidate {
            session_id,
            index,
            surrounding_context: surrounding_context.map(str::to_string),
            surrounding_context_after: surrounding_context_after.map(str::to_string),
        })
    }

    /// `FocusOut`.
    pub fn focus_out(&mut self, session_id: SessionId) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::FocusOut { session_id })
    }

    /// `Reset`.
    pub fn reset(&mut self, session_id: SessionId) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::Reset { session_id })
    }

    /// `SetInputMode`: switches the session between Japanese and direct input.
    pub fn set_input_mode(
        &mut self,
        session_id: SessionId,
        mode: InputMode,
    ) -> Result<UiUpdate, ClientError> {
        self.session_ui(&Request::SetInputMode { session_id, mode })
    }

    /// `GetInputMode`: reads the daemon-wide input mode shared across sessions.
    pub fn get_input_mode(&mut self) -> Result<InputMode, ClientError> {
        match self.send(&Request::GetInputMode)? {
            Response::InputMode(mode) => Ok(mode),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "InputMode",
            }),
        }
    }

    /// `SetGlobalInputMode`: updates the daemon-wide input mode without requiring a session.
    pub fn set_global_input_mode(&mut self, mode: InputMode) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::SetGlobalInputMode { mode })?)
    }

    /// `UserDictAdd`; returns whether the entry was new.
    pub fn user_dict_add(
        &mut self,
        reading: &str,
        surface: &str,
    ) -> Result<Response, ClientError> {
        self.send(&Request::UserDictAdd {
            reading: reading.to_string(),
            surface: surface.to_string(),
        })
    }

    /// `UserDictAddWithPos`: 品詞付きで登録する（`user_dict.tsv` の 3 列目に落ちる）。
    pub fn user_dict_add_with_pos(
        &mut self,
        reading: &str,
        surface: &str,
        pos: UserPos,
    ) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::UserDictAddWithPos {
            reading: reading.to_string(),
            surface: surface.to_string(),
            pos,
        })?)
    }

    /// `UserDictListWithPos`: 品詞付きで全エントリを取得する。
    pub fn user_dict_list_with_pos(&mut self) -> Result<Vec<UserDictEntry>, ClientError> {
        match self.send(&Request::UserDictListWithPos)? {
            Response::UserDictEntriesWithPos(entries) => Ok(entries),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "UserDictEntriesWithPos",
            }),
        }
    }

    /// `UserDictSetPos`: 登録済みエントリの品詞だけを更新する。
    pub fn user_dict_set_pos(
        &mut self,
        reading: &str,
        surface: &str,
        pos: UserPos,
    ) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::UserDictSetPos {
            reading: reading.to_string(),
            surface: surface.to_string(),
            pos,
        })?)
    }

    /// `UserDictRemove`.
    pub fn user_dict_remove(
        &mut self,
        reading: &str,
        surface: &str,
    ) -> Result<Response, ClientError> {
        self.send(&Request::UserDictRemove {
            reading: reading.to_string(),
            surface: surface.to_string(),
        })
    }

    /// `UserDictList`.
    pub fn user_dict_list(&mut self) -> Result<Vec<(String, String)>, ClientError> {
        match self.send(&Request::UserDictList)? {
            Response::UserDictEntries(entries) => Ok(entries),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "UserDictEntries",
            }),
        }
    }

    /// `UserDictExport`: exports the user dictionary as `reading\tsurface\n` TSV.
    pub fn user_dict_export(&mut self) -> Result<String, ClientError> {
        match self.send(&Request::UserDictExport)? {
            Response::UserDictTsv(tsv) => Ok(tsv),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "UserDictTsv",
            }),
        }
    }

    /// `UserDictImport`: imports `reading\tsurface\n` TSV lines and returns newly added count.
    pub fn user_dict_import(&mut self, tsv: &str) -> Result<usize, ClientError> {
        match self.send(&Request::UserDictImport {
            tsv: tsv.to_string(),
        })? {
            Response::ImportedCount(count) => Ok(count),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "ImportedCount",
            }),
        }
    }

    /// `UserDictClear`: removes every entry in the user dictionary.
    pub fn user_dict_clear(&mut self) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::UserDictClear)?)
    }

    /// `Shutdown`; the daemon replies before exiting.
    pub fn shutdown(&mut self) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::Shutdown)?)
    }

    /// `GetConfig`.
    pub fn get_config(&mut self) -> Result<NayutaConfig, ClientError> {
        match self.send(&Request::GetConfig)? {
            Response::Config(config) => Ok(config),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected { expected: "Config" }),
        }
    }

    /// `SetConfig`: persists to `config.toml` and applies immediately to active sessions.
    pub fn set_config(&mut self, config: &NayutaConfig) -> Result<NayutaConfig, ClientError> {
        match self.send(&Request::SetConfig(config.clone()))? {
            Response::Config(saved) => Ok(saved),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected { expected: "Config" }),
        }
    }

    /// `ResetLearning`.
    pub fn reset_learning(&mut self) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::ResetLearning)?)
    }

    /// `LearningExport`: exports `semantic_learner.json`.
    pub fn learning_export(&mut self) -> Result<String, ClientError> {
        match self.send(&Request::LearningExport)? {
            Response::LearningJson(json) => Ok(json),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "LearningJson",
            }),
        }
    }

    /// `LearningImport`: imports `semantic_learner.json` (or legacy `choice_learner.json`) and returns the new update count.
    pub fn learning_import(&mut self, json: &str) -> Result<u64, ClientError> {
        match self.send(&Request::LearningImport {
            json: json.to_string(),
        })? {
            Response::LearningUpdates(updates) => Ok(updates),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "LearningUpdates",
            }),
        }
    }

    /// `EnglishWordsGet`: reads `<data_dir>/en_words.txt`.
    pub fn english_words_get(&mut self) -> Result<String, ClientError> {
        match self.send(&Request::EnglishWordsGet)? {
            Response::EnglishWords(content) => Ok(content),
            Response::Error { message } => Err(ClientError::Remote(message)),
            _ => Err(ClientError::Unexpected {
                expected: "EnglishWords",
            }),
        }
    }

    /// `EnglishWordsSet`: saves `<data_dir>/en_words.txt` and reloads the daemon's word list.
    pub fn english_words_set(&mut self, content: &str) -> Result<(), ClientError> {
        expect_ok(self.send(&Request::EnglishWordsSet {
            content: content.to_string(),
        })?)
    }
}

impl ClientError {
    fn is_transport(&self) -> bool {
        matches!(self, ClientError::Io(_) | ClientError::Frame(FrameError::Io(_)))
    }
}

/// `ERROR_ACCESS_DENIED` (Windows `os error 5`; `EIO` elsewhere, which a connect never returns).
const ACCESS_DENIED: i32 = 5;

/// Advice to show when the endpoint's access control refused the connection.
///
/// A `nayuta-daemon` running in another security context still owns the pipe name: one started by
/// the elevated Windows installer creates the pipe owned by `BUILTIN\Administrators`, and an
/// AppContainer host that auto-spawned the daemon makes it a low-box process. Either way every
/// non-elevated frontend is refused with `ERROR_ACCESS_DENIED`, which reads like "the daemon is not
/// running" but is really "the daemon cannot be reached". The pipe DACL now spells out the owning
/// user's SID, so only stale daemons from an older install hit this.
pub fn access_denied_hint(error: &ClientError) -> Option<&'static str> {
    let ClientError::Connect { source, .. } = error else {
        return None;
    };
    (source.raw_os_error() == Some(ACCESS_DENIED)).then_some(
        "管理者権限で起動した古い nayuta-daemon がパイプを占有しています。\
         管理者としてタスク マネージャーを開いて nayuta-daemon.exe を終了するか、\
         Windows を再起動してから、もう一度お試しください。",
    )
}

fn expect_ok(response: Response) -> Result<(), ClientError> {
    match response {
        Response::Ok => Ok(()),
        Response::Error { message } => Err(ClientError::Remote(message)),
        _ => Err(ClientError::Unexpected { expected: "Ok" }),
    }
}

fn expect_ui(response: Response) -> Result<UiUpdate, ClientError> {
    match response {
        Response::Ui(update) => Ok(update),
        Response::Error { message } => Err(ClientError::Remote(message)),
        _ => Err(ClientError::Unexpected { expected: "Ui" }),
    }
}

/// Directories probed for the daemon binary, in priority order.
///
/// The frontend that spawns the daemon is not always installed next to it: fcitx5 lives in
/// `/usr/bin` and loads the addon from `${prefix}/lib/fcitx5`, so the sibling lookup only works for
/// `nayuta-settings`. The documented install prefixes (`~/.local/bin`, `/usr/local/bin`, `/usr/bin`)
/// are therefore probed explicitly instead of relying on the session's `PATH`, which usually lacks
/// `~/.local/bin` when fcitx5 is started as a systemd user service.
fn daemon_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
        }
    }
    #[cfg(windows)]
    {
        for key in ["ProgramFiles", "LOCALAPPDATA"] {
            if let Some(base) = std::env::var_os(key) {
                dirs.push(PathBuf::from(base).join("Nayuta"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        // macOS: the IME bundle and the settings app nested inside it do not sit in the same
        // directory, so the daemon is looked up at the bundle's `Contents/MacOS` too.
        #[cfg(target_os = "macos")]
        {
            // `Contents/Helpers/Nayuta Settings.app/Contents/MacOS/` -> `Contents/MacOS/`.
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    dirs.push(dir.join("../../../MacOS"));
                }
            }
            if let Some(home) = std::env::var_os("HOME") {
                if !home.is_empty() {
                    dirs.push(
                        PathBuf::from(home).join("Library/Input Methods/Nayuta.app/Contents/MacOS"),
                    );
                }
            }
            dirs.push(PathBuf::from(
                "/Library/Input Methods/Nayuta.app/Contents/MacOS",
            ));
        }
        if let Some(home) = std::env::var_os("HOME") {
            if !home.is_empty() {
                dirs.push(PathBuf::from(home).join(".local").join("bin"));
            }
        }
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/usr/bin"));
    }
    dirs
}

/// First directory in `dirs` that contains the daemon binary.
fn find_daemon_bin(dirs: &[PathBuf]) -> Option<PathBuf> {
    let file = format!("{DAEMON_BIN_NAME}{}", std::env::consts::EXE_SUFFIX);
    dirs.iter().map(|dir| dir.join(&file)).find(|dir| dir.is_file())
}

/// Resolves the daemon binary to spawn.
///
/// Order: `NAYUTA_DAEMON_BIN`, the explicit `daemon_bin`, then the directories in
/// [`daemon_search_dirs`] (a sibling of the current executable first), finally `nayuta-daemon`
/// from `PATH`.
pub fn resolve_daemon_bin(config: &ClientConfig) -> PathBuf {
    if let Some(path) = std::env::var_os(DAEMON_BIN_ENV) {
        if !path.is_empty() {
            return PathBuf::from(path);
        }
    }
    if let Some(path) = config.daemon_bin.clone() {
        return path;
    }
    if let Some(found) = find_daemon_bin(&daemon_search_dirs()) {
        return found;
    }
    PathBuf::from(format!("{DAEMON_BIN_NAME}{}", std::env::consts::EXE_SUFFIX))
}

fn spawn_daemon(config: &ClientConfig) -> io::Result<()> {
    let bin = resolve_daemon_bin(config);
    let mut command = Command::new(&bin);
    command
        .arg("--socket")
        .arg(&config.endpoint)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        // Detach from the frontend's process group so terminal signals do not kill the daemon.
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        // CREATE_NO_WINDOW | DETACHED_PROCESS so auto-spawn never flashes a console window.
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        command.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
    }
    command.spawn().map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use interprocess::local_socket::traits::Listener;
    use interprocess::local_socket::ListenerOptions;
    use nayuta_proto::InputAction;

    #[test]
    fn default_config_honours_the_socket_environment() {
        // `default_endpoint` is the only source of the default endpoint.
        let config = ClientConfig::default();
        assert_eq!(config.endpoint, default_endpoint());
        assert_eq!(config.client_name, DEFAULT_CLIENT_NAME);
        assert!(config.auto_spawn);
    }

    #[test]
    fn with_endpoint_overrides_only_the_endpoint() {
        let config = ClientConfig::with_endpoint("/tmp/nayuta-test.sock");
        assert_eq!(config.endpoint, "/tmp/nayuta-test.sock");
        assert_eq!(config.client_name, DEFAULT_CLIENT_NAME);
    }

    #[test]
    fn connect_to_a_missing_socket_reports_the_endpoint() {
        let config = ClientConfig {
            auto_spawn: false,
            ..ClientConfig::with_endpoint("/tmp/nayuta-does-not-exist-12345.sock")
        };
        let error = NayutaClient::connect(config).unwrap_err();
        assert!(matches!(error, ClientError::Connect { .. }));
        assert!(error.to_string().contains("nayuta-does-not-exist-12345"));
    }

    #[test]
    fn access_denied_gets_a_hint_but_other_connect_failures_do_not() {
        let denied = ClientError::Connect {
            endpoint: r"\\.\pipe\nayuta-daemon-test".to_string(),
            source: io::Error::from_raw_os_error(ACCESS_DENIED),
        };
        assert!(access_denied_hint(&denied).is_some());
        // The message itself stays as-is; the hint is appended by the frontend.
        assert!(denied.to_string().contains("nayuta-daemon-test"));

        let missing = ClientError::Connect {
            endpoint: "/tmp/nayuta-test.sock".to_string(),
            source: io::Error::from_raw_os_error(2),
        };
        assert!(access_denied_hint(&missing).is_none());
        assert!(access_denied_hint(&ClientError::Remote("boom".to_string())).is_none());
    }

    #[test]
    fn find_daemon_bin_picks_the_first_directory_that_has_it() {
        let root = std::env::temp_dir().join(format!("nayuta-client-{}", std::process::id()));
        let empty = root.join("empty");
        let filled = root.join("filled");
        std::fs::create_dir_all(&empty).expect("temp dirs");
        std::fs::create_dir_all(&filled).expect("temp dirs");
        let file = format!("{DAEMON_BIN_NAME}{}", std::env::consts::EXE_SUFFIX);
        std::fs::write(filled.join(&file), b"").expect("stub daemon");

        let both = vec![empty.clone(), filled.clone()];
        assert_eq!(find_daemon_bin(&both), Some(filled.join(&file)));

        let empty_only = vec![empty.clone()];
        assert_eq!(find_daemon_bin(&empty_only), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(windows))]
    #[test]
    fn daemon_search_dirs_covers_the_documented_prefixes() {
        // fcitx5 は /usr/bin から起動し、アドオンは ${prefix}/lib/fcitx5 にあるため、
        // 実行ファイルの隣だけでは見つからない。導入先の標準パスを必ず含める。
        let dirs = daemon_search_dirs();
        assert!(dirs.iter().any(|dir| dir.ends_with(".local/bin")));
        assert!(dirs.contains(&PathBuf::from("/usr/local/bin")));
        assert!(dirs.contains(&PathBuf::from("/usr/bin")));
    }

    // ---- プロトコル v4: 品詞付きユーザー辞書と論理入力アクション ----
    //
    // 新しいリクエストは `nayuta-daemon` 側のハンドラがまだ無いビルドでも通るよう、
    // クライアント（組み立てる [`Request`] と応答の解釈）だけをモックで確かめる。

    /// テストごとに衝突しないエンドポイント。
    ///
    /// Unix は一時ディレクトリのソケットファイル、Windows はプロセス ID 付きのパイプ名。
    fn test_endpoint(tag: &str) -> String {
        let unique = format!("nayuta-client-test-{}-{tag}", std::process::id());
        if cfg!(windows) {
            format!(r"\\.\pipe\{unique}")
        } else {
            std::env::temp_dir()
                .join(format!("{unique}.sock"))
                .to_string_lossy()
                .into_owned()
        }
    }

    /// 1 接続だけ受けるモックデーモンを立て、`responses` を順に返す。
    ///
    /// 受け取った [`Request`] を順番どおりに記録して返すので、クライアントが実際に流した
    /// フレームをそのまま検査できる。エンジンは起動しないため辞書アセットも不要。
    fn spawn_mock_daemon(
        endpoint: &str,
        responses: Vec<Response>,
    ) -> std::thread::JoinHandle<Vec<Request>> {
        let name = to_name(endpoint).expect("mock endpoint");
        let listener = ListenerOptions::new()
            .name(name)
            .create_sync()
            .expect("bind mock listener");
        std::thread::spawn(move || {
            let mut stream = listener.accept().expect("accept the client");
            let mut seen = Vec::with_capacity(responses.len());
            for response in responses {
                let request = read_frame::<_, Request>(&mut stream)
                    .expect("read request frame")
                    .expect("client closed before sending the request");
                seen.push(request);
                write_frame(&mut stream, &response).expect("write response frame");
            }
            seen
        })
    }

    /// `Hello` を済ませたクライアントと、そのモックデーモンのハンドル。
    fn client_with_mock(
        tag: &str,
        responses: Vec<Response>,
    ) -> (NayutaClient, std::thread::JoinHandle<Vec<Request>>) {
        let endpoint = test_endpoint(tag);
        let mut script = vec![Response::Hello {
            protocol_version: PROTOCOL_VERSION,
            engine_status: EngineStatus::Ready,
            daemon_pid: 4242,
        }];
        script.extend(responses);
        let server = spawn_mock_daemon(&endpoint, script);
        let config = ClientConfig {
            auto_spawn: false,
            ..ClientConfig::with_endpoint(endpoint)
        };
        let client = NayutaClient::connect(config).expect("connect to the mock daemon");
        (client, server)
    }

    #[test]
    fn session_action_sends_the_action_and_returns_the_ui_update() {
        let update = UiUpdate::passthrough().handled(true);
        let (mut client, server) =
            client_with_mock("session-action", vec![Response::Ui(update.clone())]);
        let action = SessionAction::new(7, InputAction::InsertKana("か".to_string()))
            .with_context(Some("きょうは".to_string()), None);

        let got = client.session_action(&action).expect("session action");

        assert_eq!(got, update);
        let requests = server.join().expect("mock daemon");
        assert_eq!(requests.len(), 2, "Hello のあとに 1 リクエスト");
        assert_eq!(requests[1], Request::SessionAction(action));
    }

    #[test]
    fn user_dict_add_with_pos_sends_the_pos_variant() {
        let (mut client, server) = client_with_mock("add-with-pos", vec![Response::Ok]);

        client
            .user_dict_add_with_pos("とうきょう", "東京", UserPos::Place)
            .expect("add with pos");

        let requests = server.join().expect("mock daemon");
        assert_eq!(
            requests[1],
            Request::UserDictAddWithPos {
                reading: "とうきょう".to_string(),
                surface: "東京".to_string(),
                pos: UserPos::Place,
            }
        );
    }

    #[test]
    fn user_dict_set_pos_sends_the_pos_variant() {
        let (mut client, server) = client_with_mock("set-pos", vec![Response::Ok]);

        client
            .user_dict_set_pos("ぱいそん", "Python", UserPos::ProperNoun)
            .expect("set pos");

        let requests = server.join().expect("mock daemon");
        assert_eq!(
            requests[1],
            Request::UserDictSetPos {
                reading: "ぱいそん".to_string(),
                surface: "Python".to_string(),
                pos: UserPos::ProperNoun,
            }
        );
    }

    #[test]
    fn user_dict_list_with_pos_decodes_the_entries() {
        let entries = vec![
            UserDictEntry::new("とうきょう", "東京"),
            UserDictEntry::with_pos("ぱいそん", "Python", UserPos::ProperNoun),
        ];
        let (mut client, server) = client_with_mock(
            "list-with-pos",
            vec![Response::UserDictEntriesWithPos(entries.clone())],
        );

        let got = client.user_dict_list_with_pos().expect("list with pos");

        assert_eq!(got, entries);
        let requests = server.join().expect("mock daemon");
        assert_eq!(requests[1], Request::UserDictListWithPos);
    }

    #[test]
    fn pos_requests_surface_daemon_errors() {
        // daemon が `"unsupported"` などのエラーを返した場合も `Remote` に落とす。
        let (mut client, server) = client_with_mock(
            "pos-error",
            vec![Response::Error {
                message: "unsupported request in this daemon build".to_string(),
            }],
        );

        let error = client
            .user_dict_add_with_pos("よみ", "表記", UserPos::Noun)
            .expect_err("daemon error");

        assert!(
            matches!(error, ClientError::Remote(ref message) if message.contains("unsupported"))
        );
        server.join().expect("mock daemon");
    }

    #[test]
    fn pos_listing_reports_an_unexpected_response() {
        let (mut client, server) = client_with_mock("pos-unexpected", vec![Response::Ok]);

        let error = client.user_dict_list_with_pos().expect_err("unexpected");

        assert!(matches!(
            error,
            ClientError::Unexpected {
                expected: "UserDictEntriesWithPos"
            }
        ));
        server.join().expect("mock daemon");
    }

    /// 新バリアントがフレーム（`u32 LE` 長 + postcard）をそのまま往復できること。
    ///
    /// ソケットを使わない分、daemon 側のハンドラ実装の有無に左右されない。
    #[test]
    fn protocol_v4_frames_round_trip_through_the_wire_format() {
        let requests = [
            Request::UserDictAddWithPos {
                reading: "うみ".to_string(),
                surface: "海".to_string(),
                pos: UserPos::Noun,
            },
            Request::UserDictSetPos {
                reading: "うみ".to_string(),
                surface: "海".to_string(),
                pos: UserPos::Other,
            },
            Request::UserDictListWithPos,
            Request::SessionAction(SessionAction::new(1, InputAction::CycleKanaMark)),
        ];
        for request in requests {
            let mut buffer = Vec::new();
            write_frame(&mut buffer, &request).expect("encode request");
            let decoded = read_frame::<_, Request>(&mut buffer.as_slice())
                .expect("decode request")
                .expect("a frame");
            assert_eq!(decoded, request);
        }

        let response = Response::UserDictEntriesWithPos(vec![UserDictEntry::with_pos(
            "こおり",
            "氷",
            UserPos::Person,
        )]);
        let mut buffer = Vec::new();
        write_frame(&mut buffer, &response).expect("encode response");
        let decoded = read_frame::<_, Response>(&mut buffer.as_slice())
            .expect("decode response")
            .expect("a frame");
        assert_eq!(decoded, response);
    }
}
