//! `config.toml` の原子的な読み書き。
//!
//! 実体は `nayuta-runtime` に移した。デーモン側の公開パス
//! (`nayuta_daemon::config_store`) を保つための再エクスポート。

pub use nayuta_runtime::config_store::{load_config_file, save_config_file};
