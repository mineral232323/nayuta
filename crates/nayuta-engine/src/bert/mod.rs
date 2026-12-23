//! ONNX Runtime まわり: 境界・カタカナ予測、Stage 2 表記 Refiner、確定履歴学習。

mod boundary;
mod learner;
mod refiner;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub use boundary::{
    encode_chars, parse_vocab, BoundaryKatakanaModel, BoundaryPrediction, BOUNDARY_ASSET,
    DEFAULT_PAD_ID, DEFAULT_UNK_ID,
};
pub use learner::{
    Correction, LearnedWord, SemanticEntry, SemanticLearner, SemanticLearnerState, MAX_ENTRIES,
    STATE_KIND, STATE_VERSION,
};
pub use refiner::{
    collate_refiner_batch, encode_refiner_input, encode_refiner_input_full,
    encode_refiner_input_with_vocab, CollatedRefinerBatch, EncodedRefinerInput, RefinerInputOptions,
    RefinerOutput, RefinerPathRequest, RefinerVocab, SurfaceRefiner, VOCAB_TYPE_CHAR,
    VOCAB_TYPE_SUBWORD,
};

use ort::environment::{Environment, EnvironmentBuilder};

/// Default ONNX Runtime intra-op thread count per model session.
///
/// The daemon hosts desktop-sized (12-layer) rerankers; two threads per session keep latency low
/// without starving the other sessions or the IPC loop.
pub const DEFAULT_INTRA_THREADS: usize = 2;

/// Platform file name of the ONNX Runtime dynamic library.
///
/// * Linux: `libonnxruntime.so`
/// * Windows: `onnxruntime.dll`
/// * macOS: `libonnxruntime.dylib`
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const SYSTEM_DYLIB: &str = "libonnxruntime.so";
#[cfg(target_os = "windows")]
pub const SYSTEM_DYLIB: &str = "onnxruntime.dll";
#[cfg(target_os = "macos")]
pub const SYSTEM_DYLIB: &str = "libonnxruntime.dylib";
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "windows",
    target_os = "macos"
)))]
pub const SYSTEM_DYLIB: &str = "onnxruntime";

/// Absolute candidate locations searched before the executable directory.
///
/// Only Linux ships a distribution package for Nayuta; Windows and macOS rely on the library
/// sitting next to the executable (or on `ORT_DYLIB_PATH`).
fn platform_candidates() -> Vec<PathBuf> {
    #[allow(unused_mut)]
    let mut out: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "linux")]
    {
        // Prefix-relative layout written by the `.deb` and by `install.sh` (both put the runtime
        // in `<prefix>/lib/nayuta` next to the binaries in `<prefix>/bin`),
        // so a `~/.local` or `/usr/local` install also finds it without env vars.
        if let Some(bin_dir) = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf))
        {
            if let Some(prefix) = bin_dir.parent() {
                out.push(prefix.join("lib/nayuta/libonnxruntime.so"));
                out.push(prefix.join("lib/nayuta/libonnxruntime.so.1.31.1"));
            }
        }
        out.push(PathBuf::from("/usr/lib/nayuta/libonnxruntime.so"));
        out.push(PathBuf::from("/usr/lib/nayuta/libonnxruntime.so.1.31.1"));
    }
    out
}

/// Looks next to the executable, then at the given absolute path.
fn existing_candidate(path: &std::path::Path) -> Option<PathBuf> {
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf))
    {
        let beside_exe = exe_dir.join(path);
        if beside_exe.is_file() {
            return Some(beside_exe);
        }
    }
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    None
}

/// 明示指定された ONNX Runtime の動的ライブラリパス。
///
/// Android の `Application.onCreate()` が `nativeLibraryDir/libonnxruntime.so` を渡す。
/// プロセスで最初の 1 回だけが採用される（[`set_ort_dylib_path_override`]）。
static ORT_DYLIB_OVERRIDE: OnceLock<PathBuf> = OnceLock::new();

/// ONNX Runtime の動的ライブラリ探索を明示パスで上書きする。
///
/// `ORT_DYLIB_PATH` より優先する。 `OnceLock` なので最初の呼び出しだけが通り、以降は
/// 何もせず `false` を返す（2 回目以降の設定と、ライブラリの再ロードは行わない）。
pub fn set_ort_dylib_path_override(path: impl AsRef<Path>) -> bool {
    ORT_DYLIB_OVERRIDE.set(path.as_ref().to_path_buf()).is_ok()
}

/// Discovers the ONNX Runtime dynamic library.
///
/// Order: [`set_ort_dylib_path_override`] (Android の `nativeLibraryDir/libonnxruntime.so`)
/// → `ORT_DYLIB_PATH` → platform package paths (Linux: `<prefix>/lib/nayuta/libonnxruntime.so`
/// for a prefix install, `/usr/lib/nayuta/libonnxruntime.so`,
/// `/usr/lib/nayuta/libonnxruntime.so.1.31.1`) → executable directory → plain [`SYSTEM_DYLIB`]
/// (resolved by the dynamic loader).
pub fn onnx_runtime_library_path() -> Option<PathBuf> {
    if let Some(explicit) = ORT_DYLIB_OVERRIDE.get() {
        if explicit.is_file() {
            return Some(explicit.clone());
        }
        tracing::warn!(
            "ONNX Runtime override is not a readable file: {}",
            explicit.display()
        );
    }
    if let Some(explicit) = std::env::var_os("ORT_DYLIB_PATH") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
    }
    for candidate in platform_candidates() {
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Some(found) = existing_candidate(std::path::Path::new(SYSTEM_DYLIB)) {
        return Some(found);
    }
    Some(PathBuf::from(SYSTEM_DYLIB))
}

fn build_environment() -> Option<Environment> {
    let path = onnx_runtime_library_path()?;
    let builder: EnvironmentBuilder = match ort::init_from(&path) {
        Ok(builder) => builder,
        Err(e) => {
            tracing::warn!("failed to load ONNX Runtime from {}: {e}", path.display());
            return None;
        }
    };
    match builder.with_name("nayuta").build() {
        Ok(env) => {
            tracing::info!("ONNX Runtime loaded from {}", path.display());
            Some(env)
        }
        Err(e) => {
            tracing::warn!("failed to create ONNX Runtime environment: {e}");
            None
        }
    }
}

/// Process-global ONNX Runtime environment, or `None` when the runtime cannot be loaded.
pub(crate) fn environment() -> Option<&'static Environment> {
    static ENV: OnceLock<Option<Environment>> = OnceLock::new();
    ENV.get_or_init(build_environment).as_ref()
}

pub(crate) fn ort_error(context: &str, err: impl std::fmt::Display) -> crate::error::EngineError {
    crate::error::EngineError::Inference(format!("{context}: {err}"))
}

/// Last `max` characters of `text`.
pub(crate) fn tail_chars(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_string();
    }
    text.chars().skip(count - max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_dylib_name_is_platform_specific() {
        let expected = if cfg!(target_os = "windows") {
            "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            "libonnxruntime.dylib"
        } else {
            "libonnxruntime.so"
        };
        assert_eq!(SYSTEM_DYLIB, expected);
    }

    #[test]
    fn discovered_library_matches_the_platform_naming() {
        let path = onnx_runtime_library_path().expect("a candidate is always produced");
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .expect("utf-8 file name");
        assert!(name.contains("onnxruntime"), "{name}");
        if cfg!(target_os = "windows") {
            assert!(name.ends_with(".dll"), "{name}");
        } else if cfg!(target_os = "macos") {
            assert!(name.ends_with(".dylib"), "{name}");
        } else {
            assert!(name.starts_with("libonnxruntime.so"), "{name}");
        }
    }
}
