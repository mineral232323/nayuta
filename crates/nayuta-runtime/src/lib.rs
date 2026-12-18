//! # nayuta-runtime
//!
//! OS 非依存のランタイムコア。`nayuta-daemon`（UDS / 名前付きパイプ）からも、Phase 3 の
//! Android JNI（インプロセス、ソケット不使用）からも同じ API を使う。
//!
//! * エンジン [`NayutaEngine`](nayuta_engine::NayutaEngine) の非同期 / 同期ロードと
//!   [`EngineStatus`](nayuta_proto::EngineStatus) の管理。 APK 内アセットの直接 `mmap` と
//!   ONNX Runtime の明示パスは [`NayutaRuntime::new_with_engine_assets`] で渡す（Android）。
//! * セッション [`Session`](nayuta_session::Session) の生成・破棄と全
//!   [`Request`](nayuta_proto::Request) のディスパッチ
//! * `config.toml` の永続化と即時反映（ユーザー辞書・確定履歴学習・英単語ファイルを含む）
//!
//! ソケット / 名前付きパイプの待受、Windows ACL、PID ロック、シグナル待機は
//! `nayuta-daemon` の責務で、ここには含めない。

#![deny(missing_debug_implementations)]

pub mod config_store;
mod runtime;

pub use config_store::{load_config_file, save_config_file};
pub use runtime::{
    NayutaRuntime, RuntimeConfig, RuntimeError, RuntimeStatus, SessionDebugSnapshot,
};
