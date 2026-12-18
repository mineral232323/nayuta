//! アセット・データディレクトリの探索。
//!
//! v2 Hybrid エンジンが読むアセットは次の 5 本（`docs/rust-unification.md` §6.1）:
//!
//! * `dict/nayuta_v2_p6.nv2b`（旧名 `dict/nayuta.nv2b`）
//! * `model/boundary_katakana.onnx`
//! * `model/surface_refiner.onnx` + `model/unigram_vocab.tsv`
//! * `dict/english.tsv`
//!
//! 旧 v1 の `dict/lexicon.ndict` / `dict/bigram.bin` / `model/scorer.onnx` は廃止したため、
//! 探索の可否は `.nv2b` バンドルの有無だけで判定する。

use std::path::{Path, PathBuf};

use crate::error::{EngineError, Result};

/// アセットルートを上書きする環境変数。
pub const ASSETS_ENV: &str = "NAYUTA_ASSETS_DIR";
/// ユーザーデータルートを上書きする環境変数。
pub const DATA_ENV: &str = "NAYUTA_DATA_DIR";

/// 採用するバンドルのファイル名（優先順）。
///
/// `nayuta_v2_p6.nv2b` が校正済みの本番バンドルで、`nayuta.nv2b` は旧名・別枝の成果物を
/// そのまま置いた場合のフォールバック。
pub const BUNDLE_NAMES: [&str; 2] = ["nayuta_v2_p6.nv2b", "nayuta.nv2b"];

/// `dir` 配下の Stage 1 バンドルを探す（優先順で最初に見つかったもの）。
pub fn find_bundle(dir: &Path) -> Option<PathBuf> {
    BUNDLE_NAMES
        .iter()
        .map(|name| dir.join("dict").join(name))
        .find(|path| path.is_file())
}

fn has_bundle(dir: &Path) -> bool {
    find_bundle(dir).is_some()
}

/// アセットルートの候補（優先順）。
fn candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    if let Some(dir) = explicit {
        out.push(dir.to_path_buf());
    }
    if let Some(dir) = std::env::var_os(ASSETS_ENV) {
        out.push(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            out.push(dir.join("assets"));
            out.push(dir.join("../share/nayuta/assets"));
            // A macOS `.app` bundle keeps data out of `Contents/MacOS/` (codesign --strict rejects
            // a data directory next to the executables), so the daemon finds its assets one level
            // up in `Contents/Resources/assets`.
            #[cfg(target_os = "macos")]
            out.push(dir.join("../Resources/assets"));
        }
    }
    // `cargo test` / `cargo run` をリポジトリルートで叩いたときの便宜
    // （`./assets` はリポジトリ直下にシンボリックリンクされている）。
    if let Ok(cwd) = std::env::current_dir() {
        out.push(cwd.join("assets"));
        // Android 側と同じアセットをホストのテストで使い回すための候補。
        out.push(cwd.join("android/app/src/main/assets"));
        out.push(cwd.join("../android/app/src/main/assets"));
        out.push(cwd.join("../../android/app/src/main/assets"));
    }
    // クレートディレクトリ基準（`cargo test -p nayuta-engine` の cwd が
    // `crates/nayuta-engine` になる場合）。
    if let Some(manifest) = std::env::var_os("CARGO_MANIFEST_DIR") {
        let manifest = PathBuf::from(manifest);
        for relative in ["../../assets", "../../android/app/src/main/assets"] {
            out.push(manifest.join(relative));
        }
    }
    if let Some(data) = dirs::data_dir() {
        out.push(data.join("nayuta").join("assets"));
    }
    out.push(PathBuf::from("/usr/share/nayuta/assets"));
    out
}

/// Stage 1 バンドルを含むアセットディレクトリを解決する。
pub fn resolve_assets_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        if !has_bundle(dir) {
            return Err(EngineError::AssetsDirMissing(format!(
                "{} (no dict/{})",
                dir.display(),
                BUNDLE_NAMES[0]
            )));
        }
        return Ok(dir.to_path_buf());
    }
    let candidates = candidates(None);
    if let Some(found) = candidates.iter().find(|dir| has_bundle(dir)) {
        return Ok(found.clone());
    }
    let tried = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(EngineError::AssetsDirMissing(tried))
}

/// 書き込み可能なデータディレクトリ（ユーザー辞書・確定履歴学習）を解決する。
///
/// 順序: 明示引数 → `NAYUTA_DATA_DIR` → プラットフォームのデータディレクトリ。
pub fn resolve_data_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Some(dir) = std::env::var_os(DATA_ENV) {
        return PathBuf::from(dir);
    }
    match dirs::data_dir() {
        Some(dir) => dir.join("nayuta"),
        None => PathBuf::from("."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_directory_must_contain_a_bundle() {
        let dir = tempfile::tempdir().unwrap();
        assert!(resolve_assets_dir(Some(dir.path())).is_err());
        std::fs::create_dir_all(dir.path().join("dict")).unwrap();
        // 旧 v1 の辞書だけを置いても v2 としては認識しない。
        std::fs::write(dir.path().join("dict/lexicon.ndict"), b"x").unwrap();
        assert!(resolve_assets_dir(Some(dir.path())).is_err());
        std::fs::write(dir.path().join("dict/nayuta_v2_p6.nv2b"), b"x").unwrap();
        assert_eq!(
            resolve_assets_dir(Some(dir.path())).unwrap(),
            dir.path().to_path_buf()
        );
    }

    #[test]
    fn legacy_bundle_name_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("dict")).unwrap();
        std::fs::write(dir.path().join("dict/nayuta.nv2b"), b"x").unwrap();
        assert_eq!(
            find_bundle(dir.path()).unwrap(),
            dir.path().join("dict/nayuta.nv2b")
        );
    }

    #[test]
    fn explicit_data_directory_wins() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(resolve_data_dir(Some(dir.path())), dir.path());
    }
}
