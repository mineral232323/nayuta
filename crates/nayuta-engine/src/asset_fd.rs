//! APK 内アセットの直接 `mmap`（Android の `AssetManager.openFd()` 経路）。
//!
//! `docs/rust-unification.md` §5.1「Android におけるアセットゼロコピー読込」の実装。
//! Android の `AssetManager.openFd()` は、`noCompress` 指定したアセットについて
//! 「APK 内のファイル記述子 + 開始オフセット + 長さ」を返す。 その 3 つ組を
//! [`EngineAssetFd`] として受け取り、`mmap` したスライスを `from_bytes` 系へ渡すことで、
//!
//! * `readBytes()` による **Java ヒープの一時確保スパイク**（`surface_refiner.onnx` で約 100 MB）
//! * `filesDir` への **巨大なコピー**
//!
//! の両方を無くす。 記述子は [`dup`] してから `mmap` するので、Kotlin 側が
//! `AssetFileDescriptor.close()` を呼んでも Rust 側の寿命に影響しない
//! （逆に Rust 側の `munmap` も Kotlin 側の fd を閉じない）。
//!
//! Desktop ではこの経路を使わず、従来どおり `assets_dir` 配下のファイルを読む。
//! そのため [`EngineAssetOverrides`] は全フィールドが `Option` で、既定値は「上書きなし」。

use crate::error::{EngineError, Result};

/// APK 内アセット 1 本の位置（`AssetManager.openFd()` の戻り値そのもの）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineAssetFd {
    /// アセットのファイル記述子（`AssetFileDescriptor.getFileDescriptor()` の fd）。
    pub fd: i32,
    /// APK 内の開始オフセット（`AssetFileDescriptor.getStartOffset()`）。
    pub offset: u64,
    /// アセットの長さ（`AssetFileDescriptor.getLength()`）。
    pub length: u64,
}

impl EngineAssetFd {
    /// `fd < 0` を「未使用」として扱うための判定。
    ///
    /// Kotlin 側は未使用アセットを `fd = -1` で渡すので、`Option` へ落とすときに使う。
    pub const fn is_usable(self) -> bool {
        self.fd >= 0 && self.length > 0
    }
}

/// アセットの差し替え（Android の APK 内アセット直接 `mmap` / メモリ渡し）。
///
/// すべて `Option` で、`None` のフィールドは従来どおり `assets_dir` 配下のファイルから読む。
/// `AssetManager` から `openFd()` できない小さなアセット（`unigram_vocab.tsv` など）は
/// Kotlin が `readBytes()` したものを `*_bytes` で渡す。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EngineAssetOverrides {
    /// `dict/nayuta_v2_p6.nv2b`（Stage 1 バンドル）。
    pub bundle_fd: Option<EngineAssetFd>,
    /// `model/boundary_katakana.onnx`。
    pub boundary_fd: Option<EngineAssetFd>,
    /// `model/surface_refiner.onnx`。
    pub refiner_fd: Option<EngineAssetFd>,
    /// `model/unigram_vocab.tsv` の中身（`vocab_type = "subword"` の Refiner 用）。
    pub unigram_vocab_bytes: Option<Vec<u8>>,
    /// `dict/english.tsv` の中身（gzip 圧縮のままでもよい）。
    pub english_lexicon_bytes: Option<Vec<u8>>,
    /// `model/vocab.txt` の中身（`vocab_type = "char"` の Refiner 用）。
    pub char_vocab_bytes: Option<Vec<u8>>,
}

impl EngineAssetOverrides {
    /// どのアセットも上書きしない（Desktop と同じ挙動）。
    pub fn is_empty(&self) -> bool {
        self.bundle_fd.is_none()
            && self.boundary_fd.is_none()
            && self.refiner_fd.is_none()
            && self.unigram_vocab_bytes.is_none()
            && self.english_lexicon_bytes.is_none()
            && self.char_vocab_bytes.is_none()
    }
}

/// `fd` を複製して読み取り専用の `mmap` を得る。
///
/// `offset` はページ境界に揃っていなくてよい（`memmap2` が内部で切り下げてから
/// 差分を足す）。 返る [`memmap2::Mmap`] は `Drop` で `munmap` する。
#[cfg(unix)]
pub(crate) fn map_asset(spec: EngineAssetFd) -> Result<memmap2::Mmap> {
    use std::os::fd::FromRawFd;

    if spec.fd < 0 {
        return Err(EngineError::other(format!(
            "asset fd must be non-negative (got {})",
            spec.fd
        )));
    }
    if spec.length == 0 {
        return Err(EngineError::other(format!(
            "asset length must be positive (fd {})",
            spec.fd
        )));
    }
    // Kotlin 側の `AssetFileDescriptor` と所有権を共有しないよう、先に複製する。
    // SAFETY: `dup` は新しい記述子を返すだけの副作用で、失敗時は負の値を返す。
    let dup_fd = unsafe { libc::dup(spec.fd) };
    if dup_fd < 0 {
        return Err(EngineError::other(format!(
            "dup(fd {}) failed: {}",
            spec.fd,
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: `dup_fd` は直前に `dup` が返した有効な記述子で、以降この `File` だけが閉じる。
    let file = unsafe { std::fs::File::from_raw_fd(dup_fd) };
    let mapped = {
        // SAFETY: `mmap` は `offset`/`length` がファイル長を超えるとエラーを返すだけで、
        // 返った `Mmap` は読み取り専用（`MAP_PRIVATE | PROT_READ`）で安全に共有できる。
        unsafe {
            memmap2::MmapOptions::new()
                .offset(spec.offset)
                .len(spec.length as usize)
                .map(&file)
        }
    };
    mapped.map_err(|e| {
        EngineError::other(format!(
            "mmap(fd {}, offset {}, length {}) failed: {e}",
            spec.fd, spec.offset, spec.length
        ))
    })
}

/// 非 unix では `dup` が無いため、この経路は使えない（Desktop はファイル読み込みを使う）。
#[cfg(not(unix))]
pub(crate) fn map_asset(spec: EngineAssetFd) -> Result<memmap2::Mmap> {
    Err(EngineError::other(format!(
        "asset fd mapping is only supported on unix (fd {}, {} bytes at offset {})",
        spec.fd, spec.length, spec.offset
    )))
}

/// `fd` の `(offset, length)` で指すアセットを `read` でメモリへ読み出す。
///
/// `mmap` 経路の検証用（テスト専用）。位置の解釈は [`map_asset`] と同じ。
#[cfg(all(unix, test))]
pub(crate) fn read_asset(spec: EngineAssetFd) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    use std::os::fd::FromRawFd;

    let dup_fd = unsafe { libc::dup(spec.fd) };
    if dup_fd < 0 {
        return Err(EngineError::other(format!(
            "dup(fd {}) failed: {}",
            spec.fd,
            std::io::Error::last_os_error()
        )));
    }
    let mut file = unsafe { std::fs::File::from_raw_fd(dup_fd) };
    let label = std::path::PathBuf::from(format!("fd {}", spec.fd));
    file.seek(SeekFrom::Start(spec.offset))
        .map_err(|e| EngineError::io(label.clone(), e))?;
    let mut out = Vec::with_capacity(spec.length as usize);
    file.take(spec.length)
        .read_to_end(&mut out)
        .map_err(|e| EngineError::io(label, e))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一時ファイルの fd + offset + length を APK アセットに見立てる。
    ///
    /// `mmap` は読み取り専用で張るので、fd は読み書き両対応で開く
    /// （Android の `AssetManager.openFd()` は読み取り専用の fd を返す）。
    #[cfg(unix)]
    fn sparse_file(total: usize) -> std::fs::File {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("asset.bin");
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let mut payload = vec![b'.'; total];
        for (index, byte) in payload.iter_mut().enumerate() {
            *byte = b'a' + (index % 26) as u8;
        }
        file.write_all(&payload).unwrap();
        file
    }

    #[test]
    fn usable_requires_a_fd_and_a_length() {
        assert!(EngineAssetFd {
            fd: 3,
            offset: 0,
            length: 1
        }
        .is_usable());
        assert!(!EngineAssetFd {
            fd: -1,
            offset: 0,
            length: 1
        }
        .is_usable());
        assert!(!EngineAssetFd {
            fd: 3,
            offset: 0,
            length: 0
        }
        .is_usable());
    }

    #[test]
    fn empty_overrides_are_reported_as_empty() {
        assert!(EngineAssetOverrides::default().is_empty());
        let with_bundle = EngineAssetOverrides {
            bundle_fd: Some(EngineAssetFd {
                fd: 1,
                offset: 0,
                length: 1,
            }),
            ..EngineAssetOverrides::default()
        };
        assert!(!with_bundle.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn mapped_slice_matches_the_requested_window() {
        use std::os::fd::AsRawFd;

        let file = sparse_file(4096);
        let spec = EngineAssetFd {
            fd: file.as_raw_fd(),
            offset: 100,
            length: 32,
        };
        let mapped = map_asset(spec).unwrap();
        assert_eq!(mapped.len(), 32);
        let read_back = read_asset(spec).unwrap();
        assert_eq!(&mapped[..], &read_back[..]);
        // 先頭は 100 バイト目（'a' 始まりの循環）。
        assert_eq!(read_back[0], b'a' + 22);
    }

    #[cfg(unix)]
    #[test]
    fn mapping_survives_closing_the_original_descriptor() {
        use std::os::fd::AsRawFd;

        let file = sparse_file(4096);
        let spec = EngineAssetFd {
            fd: file.as_raw_fd(),
            offset: 0,
            length: 64,
        };
        let mapped = map_asset(spec).unwrap();
        // 元の `file` を閉じても `dup` した fd からの `mmap` は生きている。
        drop(file);
        assert_eq!(mapped.len(), 64);
        assert_eq!(mapped[0], b'a');
    }

    #[cfg(unix)]
    #[test]
    fn invalid_descriptor_is_an_error() {
        let spec = EngineAssetFd {
            fd: -5,
            offset: 0,
            length: 8,
        };
        assert!(map_asset(spec).is_err());
        assert!(read_asset(spec).is_err());
        let zero_length = EngineAssetFd {
            fd: 0,
            offset: 0,
            length: 0,
        };
        assert!(map_asset(zero_length).is_err());
    }
}
