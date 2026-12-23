//! # nayuta-daemon
//!
//! 常駐変換デーモン。ローカルソケットを即座にバインドし、エンジンは
//! [`nayuta_runtime::NayutaRuntime`] がバックグラウンドで読み込み、接続ごとのスレッドが
//! `nayuta-proto` の [`Request`] を [`NayutaRuntime::handle_request`] へ渡すだけの薄い層。
//!
//! このクレートが持つのはソケット / 名前付きパイプの待受、Windows AppContainer ACL、
//! PID ロック、シグナル待機だけ。エンジン・セッション・設定の状態はすべてランタイム側に
//! あるため、Android JNI（インプロセス）と同じコードが動く。
//!
//! ライブラリ半分（[`DaemonServer`], [`DaemonConfig`]）は `nayuta-daemon` バイナリが実行する
//! ものであり、統合テストが一時ソケット上でインプロセスに動かすものでもある。

#![deny(missing_debug_implementations)]

use std::io;
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use interprocess::local_socket::{
    prelude::*, ConnectOptions, Listener as LocalSocketListener, ListenerNonblockingMode,
    ListenerOptions, Stream as LocalSocketStream,
};
#[cfg(unix)]
use nayuta_proto::endpoint_parent_dir;
use nayuta_proto::{
    default_endpoint, read_frame, to_name, write_frame, EngineStatus, NayutaConfig, Request,
    Response, PROTOCOL_VERSION,
};
use nayuta_runtime::{NayutaRuntime, RuntimeConfig};
use nayuta_session::{auto_english_from_env, live_delay_from_env, AutoEnglishMode};

pub mod config_store;
mod signals;
pub mod windows_acl;

pub use config_store::{load_config_file, save_config_file};
pub use nayuta_runtime::{RuntimeError, RuntimeStatus};
pub use signals::{install_signal_handlers, reset_signal_flag, stop_requested};

/// Live-conversion delay used when neither the CLI nor `NAYUTA_LIVE_CONVERSION_MS` sets one.
pub const DEFAULT_LIVE_MS: u32 = 500;

/// How long the single-instance probe waits for an answer.
const PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// Idle poll interval of the non-blocking accept loop.
const ACCEPT_POLL: Duration = Duration::from_millis(20);

/// Daemon configuration (CLI flags map 1:1).
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    /// Socket path (Unix) or pipe name (Windows).
    pub socket: String,
    /// Assets directory (`dict/`, `model/`); `None` auto-discovers.
    pub assets: Option<PathBuf>,
    /// Data directory (`user_dict.tsv`, `semantic_learner.json`); `None` auto-discovers.
    pub data: Option<PathBuf>,
    /// Live-conversion delay advertised to frontends (`0` disables the timer).
    pub live_ms: u32,
    /// ONNX Runtime intra-op thread count per session.
    pub intra_threads: Option<usize>,
    /// Lowercase auto-English behavior (`auto` | `candidates` | `off`).
    pub auto_english: AutoEnglishMode,
    /// Path to `config.toml` used when persisting `SetConfig`.
    pub config_path: PathBuf,
    /// Full user config (when `None`, synthesized from `live_ms` / `auto_english` / `intra_threads`).
    pub user_config: Option<NayutaConfig>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        DaemonConfig {
            socket: default_endpoint(),
            assets: None,
            data: None,
            live_ms: live_delay_from_env(),
            intra_threads: None,
            auto_english: auto_english_from_env(),
            config_path: RuntimeConfig::default_config_path(),
            user_config: None,
        }
    }
}

impl DaemonConfig {
    /// Config for an explicit socket, everything else default.
    pub fn with_socket(socket: impl Into<String>) -> Self {
        DaemonConfig {
            socket: socket.into(),
            ..DaemonConfig::default()
        }
    }

    fn resolved_user_config(&self) -> NayutaConfig {
        if let Some(cfg) = &self.user_config {
            return cfg.clone().sanitized();
        }
        let mut cfg = NayutaConfig {
            live_conversion: self.live_ms > 0,
            live_conversion_ms: if self.live_ms > 0 {
                self.live_ms
            } else {
                DEFAULT_LIVE_MS
            },
            auto_english: self.auto_english.into(),
            ..NayutaConfig::default()
        };
        if let Some(threads) = self.intra_threads {
            cfg.intra_threads = threads;
        }
        cfg.sanitized()
    }

    /// ランタイムへ渡す初期化パラメータ。
    fn runtime_config(&self) -> RuntimeConfig {
        RuntimeConfig {
            assets: self.assets.clone(),
            data: self.data.clone(),
            config_path: Some(self.config_path.clone()),
            intra_threads: self.intra_threads,
        }
    }
}

/// Daemon failures.
#[derive(Debug, thiserror::Error)]
pub enum DaemonError {
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("framing error: {0}")]
    Frame(#[from] nayuta_proto::FrameError),
    #[error("cannot use socket {endpoint}: {source}")]
    Socket {
        endpoint: String,
        #[source]
        source: io::Error,
    },
    #[error("another nayuta-daemon is already serving {0}")]
    AlreadyRunning(String),
}

/// A bound, serving daemon.
pub struct DaemonServer {
    runtime: Arc<NayutaRuntime>,
    listener: Option<LocalSocketListener>,
    loader: Option<JoinHandle<()>>,
    config: DaemonConfig,
}

impl Drop for DaemonServer {
    fn drop(&mut self) {
        self.listener.take();
        if let Some(loader) = self.loader.take() {
            let _ = loader.join();
        }
    }
}

impl std::fmt::Debug for DaemonServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonServer")
            .field("socket", &self.config.socket)
            .field("engine_status", &self.runtime.engine_status())
            .finish()
    }
}

impl DaemonServer {
    /// Binds the socket and starts loading the engine in the background.
    ///
    /// Returns [`DaemonError::AlreadyRunning`] when a live daemon already answers on the
    /// endpoint; a stale socket file is removed and rebound.
    pub fn bind(config: DaemonConfig) -> Result<Self, DaemonError> {
        if probe_endpoint(&config.socket) {
            return Err(DaemonError::AlreadyRunning(config.socket));
        }
        prepare_socket_path(&config.socket)?;

        let name = to_name(&config.socket).map_err(|source| DaemonError::Socket {
            endpoint: config.socket.clone(),
            source,
        })?;
        // The binding is reassigned only by the Windows AppContainer ACL below.
        #[cfg_attr(not(windows), allow(unused_mut))]
        let mut listener_opts = ListenerOptions::new()
            .name(name)
            .nonblocking(ListenerNonblockingMode::Accept)
            .reclaim_name(true);
        #[cfg(windows)]
        {
            use interprocess::os::windows::local_socket::ListenerOptionsExt;
            match windows_acl::appcontainer_security_descriptor() {
                Ok(sd) => {
                    listener_opts = listener_opts.security_descriptor(sd);
                }
                Err(error) => {
                    tracing::warn!(error = %error, "could not construct AppContainer ACL; using default pipe ACL");
                }
            }
        }
        let listener = listener_opts
            .create_sync()
            .map_err(|source| DaemonError::Socket {
                endpoint: config.socket.clone(),
                source,
            })?;
        tighten_socket_permissions(&config.socket);

        let user_config = config.resolved_user_config();
        let runtime = Arc::new(NayutaRuntime::with_user_config(
            config.runtime_config(),
            user_config.clone(),
        ));
        let loader = runtime.start_engine_load(user_config.intra_threads);
        tracing::info!(socket = %config.socket, "nayuta-daemon listening");
        Ok(DaemonServer {
            runtime,
            listener: Some(listener),
            loader,
            config,
        })
    }

    /// Endpoint this server is bound to.
    pub fn endpoint(&self) -> &str {
        &self.config.socket
    }

    /// Current engine status.
    pub fn engine_status(&self) -> EngineStatus {
        self.runtime.engine_status()
    }

    /// Blocks, serving clients until `Shutdown` or a signal.
    pub fn serve(mut self) -> Result<(), DaemonError> {
        let runtime = Arc::clone(&self.runtime);
        let listener = self.listener.take();
        let socket = self.config.socket.clone();
        if let Some(listener) = listener {
            let incoming = listener.incoming();
            for connection in incoming {
                if runtime.is_shutdown() || stop_requested() {
                    break;
                }
                match connection {
                    Ok(stream) => {
                        let runtime = Arc::clone(&runtime);
                        std::thread::spawn(move || serve_connection(runtime, stream));
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(ACCEPT_POLL);
                    }
                    Err(error) => {
                        tracing::warn!("accept failed: {error}");
                        std::thread::sleep(ACCEPT_POLL);
                    }
                }
            }
            drop(listener);
        }
        remove_socket_file(&socket);
        if let Some(loader) = self.loader.take() {
            let _ = loader.join();
        }
        tracing::info!("nayuta-daemon stopped");
        Ok(())
    }

    /// Serves on a background thread and returns a handle for shutdown/join.
    pub fn spawn(self) -> DaemonHandle {
        let runtime = Arc::clone(&self.runtime);
        let endpoint = self.config.socket.clone();
        let handle = std::thread::Builder::new()
            .name("nayuta-daemon".to_string())
            .spawn(move || {
                if let Err(error) = self.serve() {
                    tracing::error!("daemon stopped with an error: {error}");
                }
            })
            .expect("failed to spawn the daemon thread");
        DaemonHandle {
            runtime,
            endpoint,
            thread: Some(handle),
        }
    }
}

/// Handle to a daemon serving on a background thread.
#[derive(Debug)]
pub struct DaemonHandle {
    runtime: Arc<NayutaRuntime>,
    endpoint: String,
    thread: Option<JoinHandle<()>>,
}

impl DaemonHandle {
    /// Endpoint the daemon is bound to.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Current engine status.
    pub fn engine_status(&self) -> EngineStatus {
        self.runtime.engine_status()
    }

    /// Asks the daemon to stop after the current request.
    pub fn shutdown(&self) {
        self.runtime.shutdown();
    }

    /// Waits for the accept loop to finish.
    pub fn join(mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn serve_connection(runtime: Arc<NayutaRuntime>, mut stream: LocalSocketStream) {
    // macOS / BSD では accept() したソケットがリスナーの O_NONBLOCK を継承し、
    // interprocess の ListenerNonblockingMode::Accept が false を戻さないため、
    // ここで明示的に解除する。
    if let Err(error) = stream.set_nonblocking(false) {
        tracing::debug!("failed to clear nonblocking mode on accepted stream: {error}");
        return;
    }
    loop {
        let request = match read_frame::<_, Request>(&mut stream) {
            Ok(Some(request)) => request,
            Ok(None) => break,
            Err(error) => {
                tracing::debug!("client hung up: {error}");
                break;
            }
        };
        let (response, stop) = runtime.handle_request(&request);
        if let Err(error) = write_frame(&mut stream, &response) {
            tracing::debug!("failed to reply: {error}");
            break;
        }
        if stop {
            break;
        }
    }
}

/// Probes `endpoint`, returning `true` when a live daemon answers `Hello`.
fn probe_endpoint(endpoint: &str) -> bool {
    let endpoint = endpoint.to_string();
    let (sender, receiver) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("nayuta-daemon-probe".to_string())
        .spawn(move || {
            let _ = sender.send(probe_once(&endpoint));
        });
    if spawned.is_err() {
        return false;
    }
    receiver.recv_timeout(PROBE_TIMEOUT).unwrap_or(false)
}

fn probe_once(endpoint: &str) -> bool {
    let Ok(name) = to_name(endpoint) else {
        return false;
    };
    let Ok(mut stream) = ConnectOptions::new()
        .name(name)
        .wait_mode(interprocess::ConnectWaitMode::Timeout(Duration::from_millis(200)))
        .connect_sync()
    else {
        return false;
    };
    let hello = Request::Hello {
        protocol_version: PROTOCOL_VERSION,
        client_name: "nayuta-daemon-probe".to_string(),
    };
    if write_frame(&mut stream, &hello).is_err() {
        return false;
    }
    matches!(
        read_frame::<_, Response>(&mut stream),
        Ok(Some(Response::Hello { .. }))
    )
}

/// Creates the parent directory (mode `0700`) and removes a stale socket file.
fn prepare_socket_path(endpoint: &str) -> Result<(), DaemonError> {
    #[cfg(unix)]
    {
        if let Some(parent) = endpoint_parent_dir(endpoint) {
            if !parent.as_os_str().is_empty() {
                create_private_dir(&parent)?;
            }
        }
        let path = Path::new(endpoint);
        if path.exists() {
            tracing::warn!(socket = %endpoint, "removing stale socket file");
            match std::fs::remove_file(path) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(source) => {
                    return Err(DaemonError::Socket {
                        endpoint: endpoint.to_string(),
                        source,
                    })
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = endpoint;
    }
    Ok(())
}

#[cfg(unix)]
fn create_private_dir(dir: &Path) -> Result<(), DaemonError> {
    use std::os::unix::fs::PermissionsExt;

    // A socket directly inside a pre-existing directory (`--socket /tmp/nayuta-test.sock`) must
    // not touch that directory's mode: it is not ours to tighten, and `chmod` on a shared parent
    // such as /tmp fails with EPERM.
    if dir.exists() {
        return Ok(());
    }

    if let Err(source) = std::fs::create_dir_all(dir) {
        // Lost a race with another process creating it: it exists, so carry on.
        if !dir.exists() {
            return Err(DaemonError::Socket {
                endpoint: dir.display().to_string(),
                source,
            });
        }
        return Ok(());
    }

    match std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)) {
        Ok(()) => Ok(()),
        // Not ours to chmod after all (another user created it in the meantime); the bind itself
        // reports the real problem if the directory is unusable.
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            tracing::warn!(dir = %dir.display(), "could not tighten socket directory permissions: {error}");
            Ok(())
        }
        Err(source) => Err(DaemonError::Socket {
            endpoint: dir.display().to_string(),
            source,
        }),
    }
}

#[cfg(unix)]
fn tighten_socket_permissions(endpoint: &str) {
    use std::os::unix::fs::PermissionsExt;

    let _ = std::fs::set_permissions(endpoint, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn tighten_socket_permissions(_endpoint: &str) {}

#[cfg(unix)]
fn remove_socket_file(endpoint: &str) {
    let _ = std::fs::remove_file(endpoint);
}

#[cfg(not(unix))]
fn remove_socket_file(_endpoint: &str) {}
