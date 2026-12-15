//! `NV2B` バイナリバンドル: ファイル形式・`mmap` 領域・型付きテーブルビュー。
//!
//! Android の APK アセットは `AssetManager.openFd()` で「未圧縮アセットの
//! ファイル記述子 + 開始オフセット + 長さ」として取り出せる。 その fd をその
//! まま `mmap` すれば、`malloc` もコピーも発生せずに 100 MB 級の辞書・意味
//! テーブルを読み取り専用ページとして共有できる。 このモジュールはそのために
//! 必要な 3 つを提供する。
//!
//! * [`BundleRegion`] — `mmap`（または非 unix ではヒープ）が所有する連続バイト列。
//! * [`Bundle`] — ヘッダ + セクション表を検証し、名前からセクションを引く。
//! * [`Table`] — `Vec<T>`（`nayuta_engine_create` 経路）と `mmap` 上のスライス
//!   （バンドル経路）を同じ `[T]` として見せる入れ物。 `Deref<Target = [T]>` を
//!   実装しているので、デコーダ側は従来どおり `self.conn[i]` のように書ける。
//!
//! ## 形式 (`NV2B`, version 1 / 2)
//!
//! version 2 はセクションの中身だけを詰めたもので、ヘッダとセクション表の
//! 構造は version 1 と同じ。詰め方は `scripts/assets/pack_nv2b_v2.py` を参照
//! （バケット表の統合・`entries` の 12 バイトパック・辞書形の疎テーブル化・
//! 文字列オフセットのブロック化・同音 residual の非ゼロ行だけへの間引き）。
//! 読み手はセクションの有無でレイアウトを判別するので、v1 のバンドルも読める。
//!
//! すべてリトルエンディアン。 ヘッダ 32 バイト:
//!
//! | 位置 | 型 | 内容 |
//! | --- | --- | --- |
//! | 0 | `[u8;4]` | マジック `NV2B` |
//! | 4 | `u16` | バージョン (`1`) |
//! | 6 | `u16` | フラグ（予約、`0`） |
//! | 8 | `u64` | 総長（ファイル全体のバイト数） |
//! | 16 | `u64` | セクション表の開始オフセット |
//! | 24 | `u32` | セクション数 |
//! | 28 | `u32` | 予約（`0`） |
//!
//! セクション表の 1 エントリは 40 バイト: 名前 16 バイト（ASCII、NUL 埋め）、
//! オフセット `u64`、長さ `u64`、要素サイズ `u32`、予約 `u32`。 データ本体は
//! すべて 8 バイト境界に整列させる（`u64`/`f64` を直接キャストするため）。

use std::fmt;
use std::io;
use std::ops::Deref;
use std::sync::Arc;

/// バンドルのマジックナンバー。
pub const BUNDLE_MAGIC: [u8; 4] = *b"NV2B";
/// この実装が書き出す形式バージョン。
pub const BUNDLE_VERSION: u16 = 2;
/// この実装が読める最小の形式バージョン。
///
/// v1 のバンドル（`scripts/assets/pack_nv2b_v2.py` を通す前のもの）も、
/// セクションの有無でレイアウトを判別して読む。
pub const BUNDLE_VERSION_MIN: u16 = 1;
/// ヘッダ長（バイト）。
pub const BUNDLE_HEADER_LEN: usize = 32;
/// セクション表 1 エントリの長さ（バイト）。
pub const BUNDLE_DIR_ENTRY_LEN: usize = 40;
/// セクション名に使えるバイト数（NUL 埋め）。
pub const BUNDLE_NAME_LEN: usize = 16;
/// データセクションの整列境界。
pub const BUNDLE_ALIGN: usize = 8;
/// `params` セクションの要素数。
pub const BUNDLE_PARAM_COUNT: usize = 20;

/// `params` セクションの添字。 並びは形式バージョン 1 の固定仕様。
pub mod param {
    /// 読み（バケット）数。
    pub const N_READINGS: usize = 0;
    /// `entries` の要素数。
    pub const N_ENTRIES: usize = 1;
    /// 表記（surface）数。
    pub const N_SURFACES: usize = 2;
    /// インデックス作成時の最大読み文字数。
    pub const MAX_READING_CHARS: usize = 3;
    /// Mozc 連接行列の一辺。
    pub const CONN_STRIDE: usize = 4;
    /// POS 配列の要素数。
    pub const N_POS: usize = 5;
    /// 意味テーブルの行数。
    pub const SEM_VOCAB: usize = 6;
    /// 意味ベクトル次元。
    pub const SEM_DIM: usize = 7;
    /// 文脈窓の最大距離 `K`。
    pub const SEM_MAX_K: usize = 8;
    /// 左文脈射影行列の枚数。
    pub const M_LEFT_K: usize = 9;
    /// 右文脈射影行列の枚数。
    pub const M_RIGHT_K: usize = 10;
    /// 距離減衰 `1/d` を使うか（`0`/`1`）。
    pub const DISTANCE_DECAY: usize = 11;
    /// 連接（collocation）表の要素数。
    pub const N_COLLOC: usize = 12;
    /// 同音異義 residual の意味次元。
    pub const HR_SEM_DIM: usize = 13;
    /// 同音異義 residual の隠れ次元。
    pub const HR_HIDDEN_DIM: usize = 14;
    /// 同音異義 residual の出力次元。
    pub const HR_RES_DIM: usize = 15;
    /// 同音異義 residual の行数。
    pub const HR_VOCAB: usize = 16;
    /// residual の `max_delta` (`f64` のビット列)。
    pub const HR_MAX_DELTA_BITS: usize = 17;
    /// residual の `zero_context_invariant`（`0`/`1`）。
    pub const HR_ZERO_CONTEXT: usize = 18;
    /// 意味テーブルの float32 行を同梱したか（`0`/`1`）。
    pub const KEEP_FLOAT_ROWS: usize = 19;
}

/// バンドル読み込みの失敗理由。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleError {
    /// マッピングが小さすぎる / セクションが範囲外。
    Truncated,
    /// マジックナンバーが `NV2B` でない。
    BadMagic,
    /// 未対応のバージョン。
    UnsupportedVersion(u16),
    /// セクション表が壊れている。
    BadDirectory(&'static str),
    /// 必須セクションが無い。
    MissingSection(&'static str),
    /// セクションの長さ・要素サイズが期待と違う。
    BadSection(&'static str),
    /// `T` の整列要件を満たさないオフセット。
    Misaligned(&'static str),
    /// OS 由来のエラー。
    Io(String),
    /// この環境では `mmap` を使えない。
    Unsupported(&'static str),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "bundle is truncated"),
            Self::BadMagic => write!(f, "bundle magic is not NV2B"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported bundle version {v}"),
            Self::BadDirectory(what) => write!(f, "bundle directory is invalid: {what}"),
            Self::MissingSection(name) => write!(f, "bundle is missing section {name}"),
            Self::BadSection(name) => write!(f, "bundle section {name} has an unexpected shape"),
            Self::Misaligned(name) => write!(f, "bundle section {name} is misaligned"),
            Self::Io(message) => write!(f, "bundle i/o error: {message}"),
            Self::Unsupported(what) => write!(f, "bundle is unsupported here: {what}"),
        }
    }
}

impl std::error::Error for BundleError {}

// --------------------------------------------------------------------------- #
// mmap 領域
// --------------------------------------------------------------------------- #

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut u8,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn sysconf(name: i32) -> i64;
}

/// `PROT_READ`
#[cfg(unix)]
const PROT_READ: i32 = 1;
/// `MAP_PRIVATE`
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x0002;
/// `_SC_PAGESIZE`（glibc / bionic 共通の 30 番）。 39 番は `_SC_` の別項目で、
/// 1000 のような「ページサイズではない値」が返るので使ってはいけない。
#[cfg(unix)]
const SC_PAGESIZE: i32 = 30;
/// ページサイズが取れないときの整列（4096 / 16384 / 65536 の公倍数）。
#[cfg(unix)]
const FALLBACK_PAGE: usize = 65_536;

/// `mmap` のオフセット整列に使うページサイズ。
///
/// `sysconf` が失敗した場合や、返った値が 4 KiB 未満・2 の冪でない場合は
/// 64 KiB に丸める。 64 KiB は 4 KiB / 16 KiB / 64 KiB ページのいずれでも
/// 倍数になるので、`mmap` の要求を必ず満たす。
#[cfg(unix)]
fn page_size() -> usize {
    let value = unsafe { sysconf(SC_PAGESIZE) };
    if value >= 4096 {
        let value = value as usize;
        if value.is_power_of_two() {
            return value;
        }
    }
    FALLBACK_PAGE
}

enum RegionBacking {
    /// `mmap` した読み取り専用領域。 `data_off` はページ整列の差分。
    #[cfg(unix)]
    Mapped {
        ptr: *mut u8,
        map_len: usize,
        data_off: usize,
        data_len: usize,
    },
    /// `mmap` を使えない環境（およびテスト）向けのヒープ領域。
    Heap(Box<[u8]>),
}

impl Drop for RegionBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Self::Mapped { ptr, map_len, .. } = self {
            if !ptr.is_null() && *map_len > 0 {
                unsafe {
                    munmap(*ptr, *map_len);
                }
            }
        }
    }
}

/// バンドル全体を保持する連続バイト列（`mmap` またはヒープ）。
///
/// 中身は書き換えない。 `Arc` で共有するので、`Table::Mapped` もこの型への
/// 参照カウントを保持し、デコーダより先に領域が解放されることはない。
pub struct BundleRegion {
    backing: RegionBacking,
}

// `mmap` した読み取り専用領域（またはヒープの `Box<[u8]>`）を保持するだけで、
// 可変アクセスを提供しないため、スレッド間で共有してよい。
unsafe impl Send for BundleRegion {}
unsafe impl Sync for BundleRegion {}

impl fmt::Debug for BundleRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.backing {
            #[cfg(unix)]
            RegionBacking::Mapped { map_len, data_off, data_len, .. } => write!(
                f,
                "BundleRegion::Mapped(map_len={map_len}, data_off={data_off}, data_len={data_len})"
            ),
            RegionBacking::Heap(bytes) => write!(f, "BundleRegion::Heap(len={})", bytes.len()),
        }
    }
}

impl BundleRegion {
    /// ファイル全体を読み取り専用で `mmap` する。
    pub fn open_path(path: &str) -> Result<Self, BundleError> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = std::fs::File::open(path)
                .map_err(|err: io::Error| BundleError::Io(format!("{path}: {err}")))?;
            let len = file
                .metadata()
                .map_err(|err: io::Error| BundleError::Io(format!("{path}: {err}")))?
                .len();
            if len == 0 {
                return Err(BundleError::Truncated);
            }
            let fd = file.as_raw_fd();
            Self::open_fd(fd, 0, len)
        }
        #[cfg(not(unix))]
        {
            let bytes = std::fs::read(path)
                .map_err(|err: io::Error| BundleError::Io(format!("{path}: {err}")))?;
            if bytes.is_empty() {
                return Err(BundleError::Truncated);
            }
            Ok(Self {
                backing: RegionBacking::Heap(bytes.into_boxed_slice()),
            })
        }
    }

    /// `fd` の `[offset, offset + length)` を読み取り専用で `mmap` する。
    ///
    /// Android の `AssetManager.openFd()` が返す「アセット開始オフセット」が
    /// ページ境界でない場合でも動くよう、`mmap` はページ境界に切り下げて
    /// 要求し、差分を `data_off` として保持する。
    pub fn open_fd(fd: i32, offset: u64, length: u64) -> Result<Self, BundleError> {
        if length == 0 {
            return Err(BundleError::Truncated);
        }
        #[cfg(unix)]
        {
            let offset = offset as usize;
            let length = length as usize;
            // ページサイズの判定が外れている環境（16 KiB ページ端末など）でも
            // 開けるよう、4 KiB 系 → 64 KiB の順に整列を試す。
            let mut candidates = vec![page_size(), FALLBACK_PAGE];
            candidates.sort_unstable();
            candidates.dedup();
            let mut last_error: Option<std::io::Error> = None;
            for page in candidates {
                let align = offset / page * page;
                let delta = offset - align;
                let map_len = delta + length;
                let ptr = unsafe {
                    mmap(
                        std::ptr::null_mut(),
                        map_len,
                        PROT_READ,
                        MAP_PRIVATE,
                        fd,
                        align as i64,
                    )
                };
                if ptr as usize == usize::MAX || ptr.is_null() {
                    last_error = Some(std::io::Error::last_os_error());
                    continue;
                }
                return Ok(Self {
                    backing: RegionBacking::Mapped {
                        ptr,
                        map_len,
                        data_off: delta,
                        data_len: length,
                    },
                });
            }
            let errno = last_error
                .map(|error| error.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            Err(BundleError::Io(format!(
                "mmap(fd={fd}, offset={offset}, len={length}) failed: {errno}"
            )))
        }
        #[cfg(not(unix))]
        {
            let _ = (fd, offset, length);
            Err(BundleError::Unsupported("mmap is unix only"))
        }
    }

    /// ヒープ上のバイト列から作る（テストと非 unix フォールバック用）。
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, BundleError> {
        if bytes.is_empty() {
            return Err(BundleError::Truncated);
        }
        Ok(Self {
            backing: RegionBacking::Heap(bytes.into_boxed_slice()),
        })
    }

    /// バンドル本体のバイト列。
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        match &self.backing {
            #[cfg(unix)]
            RegionBacking::Mapped {
                ptr,
                data_off,
                data_len,
                ..
            } => unsafe { std::slice::from_raw_parts(ptr.add(*data_off), *data_len) },
            RegionBacking::Heap(bytes) => bytes,
        }
    }

    /// バンドル本体の長さ（バイト）。
    #[inline]
    pub fn len(&self) -> usize {
        self.bytes().len()
    }

    /// 長さが 0 か（`from_bytes` が空を弾くので通常 `false`）。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// --------------------------------------------------------------------------- #
// 型付きテーブル
// --------------------------------------------------------------------------- #

/// `Vec<T>` と `mmap` 上の `&[T]` を同じ `[T]` として見せるテーブル。
///
/// `Deref<Target = [T]>` のおかげで、`nayuta_engine_create` 経路（`Owned`）と
/// バンドル経路（`Mapped`）でデコーダ側のコードは 1 行も変わらない。
pub enum Table<T> {
    /// ヒープにコピーしたテーブル。
    Owned(Vec<T>),
    /// `mmap` 領域を指すゼロコピーのテーブル。
    Mapped {
        region: Arc<BundleRegion>,
        offset: usize,
        len: usize,
    },
}

impl<T> Table<T> {
    /// ヒープ版を作る。
    #[inline]
    pub fn owned(values: Vec<T>) -> Self {
        Self::Owned(values)
    }

    /// 空テーブル。
    #[inline]
    pub fn empty() -> Self {
        Self::Owned(Vec::new())
    }

    /// 要素数。
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(values) => values.len(),
            Self::Mapped { len, .. } => *len,
        }
    }

    /// 要素数が 0 か。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 中身を `&[T]` として返す（[`Deref`] の明示版）。
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self
    }
}

impl<T: Copy> Table<T> {
    /// バンドルの 1 セクションをゼロコピーで参照する。
    ///
    /// `open_fd` は `mmap` をページ境界に切り下げて要求し、差分を `data_off` に持つ。
    /// `AssetManager.openFd()` が返すアセット位置がページ境界でない場合、領域の先頭は
    /// `T` の整列を満たさないので、そのテーブルだけヒープへコピーして未整列参照を作らない。
    pub fn mapped(
        region: Arc<BundleRegion>,
        offset: usize,
        len: usize,
    ) -> Result<Self, BundleError> {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        let end = offset
            .checked_add(len.checked_mul(size).ok_or(BundleError::Truncated)?)
            .ok_or(BundleError::Truncated)?;
        if end > region.len() {
            return Err(BundleError::Truncated);
        }
        if align > 1 && !offset.is_multiple_of(align) {
            return Err(BundleError::Misaligned("table"));
        }
        if align > 1 {
            let bytes = region.bytes();
            if !(bytes.as_ptr() as usize + offset).is_multiple_of(align) {
                let mut values = Vec::with_capacity(len);
                for index in 0..len {
                    let ptr = unsafe { bytes.as_ptr().add(offset + index * size) as *const T };
                    values.push(unsafe { std::ptr::read_unaligned(ptr) });
                }
                return Ok(Self::Owned(values));
            }
        }
        Ok(Self::Mapped { region, offset, len })
    }
}

impl<T> Deref for Table<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Owned(values) => values,
            Self::Mapped {
                region,
                offset,
                len,
            } => {
                let bytes = region.bytes();
                debug_assert!(
                    std::mem::align_of::<T>() <= 1
                        || (bytes.as_ptr() as usize + *offset)
                            .is_multiple_of(std::mem::align_of::<T>()),
                    "Table::Mapped の実アドレスが T の整列を満たしていない"
                );
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().add(*offset) as *const T, *len) }
            }
        }
    }
}

impl<T> Default for Table<T> {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl<T> fmt::Debug for Table<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Owned(values) => write!(f, "Table::Owned(len={})", values.len()),
            Self::Mapped { offset, len, .. } => {
                write!(f, "Table::Mapped(offset={offset}, len={len})")
            }
        }
    }
}

impl<T> From<Vec<T>> for Table<T> {
    fn from(values: Vec<T>) -> Self {
        Self::Owned(values)
    }
}

// --------------------------------------------------------------------------- #
// バンドル本体
// --------------------------------------------------------------------------- #

/// セクション表の 1 エントリ。
#[derive(Debug, Clone, Copy)]
struct Section {
    name: [u8; BUNDLE_NAME_LEN],
    offset: usize,
    len: usize,
    elem_size: u32,
}

impl Section {
    fn matches(&self, name: &str) -> bool {
        let bytes = name.as_bytes();
        if bytes.len() > BUNDLE_NAME_LEN {
            return false;
        }
        self.name[..bytes.len()] == *bytes
            && self.name[bytes.len()..].iter().all(|&b| b == 0)
    }
}

/// 検証済みの `NV2B` バンドル。
#[derive(Debug)]
pub struct Bundle {
    region: Arc<BundleRegion>,
    sections: Vec<Section>,
    params: [u64; BUNDLE_PARAM_COUNT],
}

impl Bundle {
    /// ファイルパスから開く。
    pub fn open_path(path: &str) -> Result<Self, BundleError> {
        Self::from_region(BundleRegion::open_path(path)?)
    }

    /// ファイル記述子の `[offset, offset + length)` から開く。
    pub fn open_fd(fd: i32, offset: u64, length: u64) -> Result<Self, BundleError> {
        Self::from_region(BundleRegion::open_fd(fd, offset, length)?)
    }

    /// 任意の領域から開く（テスト用）。
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, BundleError> {
        Self::from_region(BundleRegion::from_bytes(bytes)?)
    }

    /// `mmap` 済み領域を検証してバンドルにする。
    pub fn from_region(region: BundleRegion) -> Result<Self, BundleError> {
        let region = Arc::new(region);
        let bytes = region.bytes();
        if bytes.len() < BUNDLE_HEADER_LEN {
            return Err(BundleError::Truncated);
        }
        if bytes[0..4] != BUNDLE_MAGIC {
            return Err(BundleError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if !(BUNDLE_VERSION_MIN..=BUNDLE_VERSION).contains(&version) {
            return Err(BundleError::UnsupportedVersion(version));
        }
        let total_len = read_u64(bytes, 8)? as usize;
        let dir_offset = read_u64(bytes, 16)? as usize;
        let n_sections = read_u32(bytes, 24)? as usize;
        if total_len != bytes.len() {
            return Err(BundleError::BadDirectory("total length mismatch"));
        }
        let dir_end = dir_offset
            .checked_add(n_sections * BUNDLE_DIR_ENTRY_LEN)
            .ok_or(BundleError::BadDirectory("directory overflows"))?;
        if dir_offset < BUNDLE_HEADER_LEN || dir_end > total_len {
            return Err(BundleError::BadDirectory("directory out of bounds"));
        }

        let mut sections = Vec::with_capacity(n_sections);
        for i in 0..n_sections {
            let base = dir_offset + i * BUNDLE_DIR_ENTRY_LEN;
            let mut name = [0u8; BUNDLE_NAME_LEN];
            name.copy_from_slice(&bytes[base..base + BUNDLE_NAME_LEN]);
            let offset = read_u64(bytes, base + 16)? as usize;
            let len = read_u64(bytes, base + 24)? as usize;
            let elem_size = read_u32(bytes, base + 32)?;
            let end = offset
                .checked_add(len)
                .ok_or(BundleError::BadDirectory("section overflows"))?;
            if end > total_len {
                return Err(BundleError::BadDirectory("section out of bounds"));
            }
            sections.push(Section {
                name,
                offset,
                len,
                elem_size,
            });
        }

        let params_section = sections
            .iter()
            .find(|section| section.matches("params"))
            .ok_or(BundleError::MissingSection("params"))?;
        if params_section.len != BUNDLE_PARAM_COUNT * 8 {
            return Err(BundleError::BadSection("params"));
        }
        let mut params = [0u64; BUNDLE_PARAM_COUNT];
        let params_offset = params_section.offset;
        for (idx, slot) in params.iter_mut().enumerate() {
            *slot = read_u64(bytes, params_offset + idx * 8)?;
        }
        Ok(Self {
            region,
            sections,
            params,
        })
    }

    /// バンドル全体のバイト列。
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        self.region.bytes()
    }

    /// 保持している領域（`Table::mapped` に渡す）。
    #[inline]
    pub fn region(&self) -> &Arc<BundleRegion> {
        &self.region
    }

    /// セクション名の一覧（デバッグ・manifest 用）。
    pub fn section_names(&self) -> Vec<String> {
        self.sections
            .iter()
            .map(|section| {
                let end = section
                    .name
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(BUNDLE_NAME_LEN);
                String::from_utf8_lossy(&section.name[..end]).into_owned()
            })
            .collect()
    }

    /// セクションが存在するか（`NV2B` v1 / v2 のレイアウト判定に使う）。
    pub fn has_section(&self, name: &str) -> bool {
        self.sections.iter().any(|section| section.matches(name))
    }

    /// セクションの生バイト列。
    pub fn raw_section(&self, name: &'static str) -> Result<&[u8], BundleError> {
        let section = self
            .sections
            .iter()
            .find(|section| section.matches(name))
            .ok_or(BundleError::MissingSection(name))?;
        let bytes = self.region.bytes();
        Ok(&bytes[section.offset..section.offset + section.len])
    }

    /// セクションを型付きテーブルとして参照する（要素サイズも検証する）。
    pub fn table<T: Copy>(&self, name: &'static str) -> Result<Table<T>, BundleError> {
        let section = self
            .sections
            .iter()
            .find(|section| section.matches(name))
            .ok_or(BundleError::MissingSection(name))?;
        if section.elem_size as usize != std::mem::size_of::<T>() {
            return Err(BundleError::BadSection(name));
        }
        if section.len % std::mem::size_of::<T>() != 0 {
            return Err(BundleError::BadSection(name));
        }
        Table::mapped(
            Arc::clone(&self.region),
            section.offset,
            section.len / std::mem::size_of::<T>(),
        )
        .map_err(|_| BundleError::Misaligned(name))
    }

    /// セクションを型付きテーブルとして参照し、長さが `expected` と一致することを求める。
    pub fn table_exact<T: Copy>(
        &self,
        name: &'static str,
        expected: usize,
    ) -> Result<Table<T>, BundleError> {
        let table: Table<T> = self.table(name)?;
        if table.len() != expected {
            return Err(BundleError::BadSection(name));
        }
        Ok(table)
    }

    /// セクションが存在すれば型付きテーブルを返す（省略可能なセクション用）。
    pub fn optional_table<T: Copy>(
        &self,
        name: &'static str,
    ) -> Result<Option<Table<T>>, BundleError> {
        match self.table::<T>(name) {
            Ok(table) if !table.is_empty() => Ok(Some(table)),
            Ok(_) => Ok(None),
            Err(BundleError::MissingSection(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// 整数パラメータ。
    #[inline]
    pub fn param_u64(&self, index: usize) -> u64 {
        self.params.get(index).copied().unwrap_or(0)
    }

    /// `usize` パラメータ。
    #[inline]
    pub fn param_usize(&self, index: usize) -> usize {
        self.param_u64(index) as usize
    }

    /// `f64` パラメータ（ビット列で格納されている）。
    #[inline]
    pub fn param_f64(&self, index: usize) -> f64 {
        f64::from_bits(self.param_u64(index))
    }

    /// フラグパラメータ。
    #[inline]
    pub fn param_bool(&self, index: usize) -> bool {
        self.param_u64(index) != 0
    }

    /// 全パラメータ（`manifest.json` 用のスナップショット）。
    pub fn params(&self) -> [u64; BUNDLE_PARAM_COUNT] {
        self.params
    }
}

#[inline]
fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, BundleError> {
    let slice = bytes.get(offset..offset + 4).ok_or(BundleError::Truncated)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, BundleError> {
    let slice = bytes.get(offset..offset + 8).ok_or(BundleError::Truncated)?;
    let mut buf = [0u8; 8];
    buf.copy_from_slice(slice);
    Ok(u64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 最小構成のバンドルを組み立てる（Python エクスポータの縮小版）。
    fn build_bundle() -> Vec<u8> {
        let sections: Vec<(&str, Vec<u8>, u32)> = vec![
            (
                "params",
                {
                    let mut bytes = Vec::new();
                    for value in [3u64, 1, 2, 5, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0] {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    bytes
                },
                8,
            ),
            ("r_bytes", b"\xe3\x81\x82\xe3\x81\x84\xe3\x81\x86".to_vec(), 1),
            (
                "r_offs",
                {
                    let mut bytes = Vec::new();
                    for value in [0u32, 3, 6, 9] {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    bytes
                },
                4,
            ),
        ];

        let mut body = Vec::new();
        let mut dir = Vec::new();
        let dir_offset = BUNDLE_HEADER_LEN;
        let data_start = (dir_offset + sections.len() * BUNDLE_DIR_ENTRY_LEN)
            .div_ceil(BUNDLE_ALIGN)
            * BUNDLE_ALIGN;
        let mut offset = data_start;
        for (name, bytes, elem) in &sections {
            let mut name_field = [0u8; BUNDLE_NAME_LEN];
            name_field[..name.len()].copy_from_slice(name.as_bytes());
            dir.extend_from_slice(&name_field);
            dir.extend_from_slice(&(offset as u64).to_le_bytes());
            dir.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            dir.extend_from_slice(&elem.to_le_bytes());
            dir.extend_from_slice(&0u32.to_le_bytes());
            body.extend_from_slice(bytes);
            let pad = (BUNDLE_ALIGN - (bytes.len() % BUNDLE_ALIGN)) % BUNDLE_ALIGN;
            body.extend(std::iter::repeat_n(0u8, pad));
            offset += bytes.len() + pad;
        }

        let total_len = data_start + body.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&BUNDLE_MAGIC);
        out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(total_len as u64).to_le_bytes());
        out.extend_from_slice(&(dir_offset as u64).to_le_bytes());
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&dir);
        out.resize(data_start, 0);
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn test_bundle_round_trip() {
        let bytes = build_bundle();
        let bundle = Bundle::from_bytes(bytes.clone()).expect("bundle");
        assert_eq!(bundle.param_usize(param::N_READINGS), 3);
        assert!(bundle.param_bool(param::DISTANCE_DECAY));
        let r_bytes: Table<u8> = bundle.table("r_bytes").expect("r_bytes");
        assert_eq!(&*r_bytes, b"\xe3\x81\x82\xe3\x81\x84\xe3\x81\x86".as_slice());
        let r_offs: Table<u32> = bundle.table_exact("r_offs", 4).expect("r_offs");
        assert_eq!(&*r_offs, [0u32, 3, 6, 9].as_slice());
        // ゼロコピー: mmap 領域のポインタがそのまま見えている。
        let probe = &r_bytes[0..3];
        assert_eq!(probe, b"\xe3\x81\x82");

        // 不正なマジックは弾く。
        let mut broken = bytes;
        broken[0] = b'X';
        assert_eq!(Bundle::from_bytes(broken).unwrap_err(), BundleError::BadMagic);
    }

    #[test]
    fn test_bundle_rejects_bad_directory() {
        let mut bytes = build_bundle();
        // セクション数を巨大にして範囲外参照を作る。
        bytes[24..28].copy_from_slice(&4000u32.to_le_bytes());
        assert!(matches!(
            Bundle::from_bytes(bytes).unwrap_err(),
            BundleError::BadDirectory(_)
        ));
    }

    /// ページ境界でない位置に置いたバンドルを fd + offset で開けること
    /// （Android の `AssetManager.openFd()` と同じ状況）。
    #[cfg(unix)]
    #[test]
    fn test_open_fd_with_page_unaligned_offset() {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        let bundle_bytes = build_bundle();
        let prefix = vec![b'X'; 4133];
        let mut path = std::env::temp_dir();
        path.push(format!("nayuta_bundle_fd_{}.bin", std::process::id()));
        {
            let mut file = std::fs::File::create(&path).expect("create");
            file.write_all(&prefix).expect("prefix");
            file.write_all(&bundle_bytes).expect("bundle");
            file.write_all(b"TRAILER").expect("trailer");
        }
        let file = std::fs::File::open(&path).expect("open");
        let bundle = Bundle::open_fd(
            file.as_raw_fd(),
            prefix.len() as u64,
            bundle_bytes.len() as u64,
        )
        .expect("bundle from fd");
        assert_eq!(bundle.param_usize(param::N_READINGS), 3);
        let r_offs: Table<u32> = bundle.table_exact("r_offs", 4).expect("r_offs");
        assert_eq!(&*r_offs, [0u32, 3, 6, 9].as_slice());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_table_owned_and_mapped_agree() {
        let owned: Table<i32> = Table::owned(vec![3, 1, 4]);
        assert_eq!(&*owned, [3, 1, 4].as_slice());
        assert_eq!(owned.len(), 3);
        assert!(Table::<i32>::empty().is_empty());
    }
}
