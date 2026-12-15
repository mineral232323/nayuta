//! Compact Mozc reading index & interned UTF-8 surface/lemma store.
//!
//! Two backing stores share one lookup path:
//!
//! * [`IndexBacking::Owned`] — the `from_packed` path the Python `ctypes` FFI
//!   uploads (hash buckets of `Box<str>` keys, owned vectors).
//! * [`IndexBacking::Mapped`] — the zero-copy `NV2B` path: sorted UTF-8 readings
//!   binary-searched **directly inside the `mmap`ped bytes**, flat `entries`
//!   and `ortho_groups` slices straight out of the bundle.
//!
//! Neither path allocates on lookup: `get_range` returns a flat entry range and
//! `entry` / `surface` / `lemma` borrow from either the owned vectors or the
//! mapped region.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use crate::bundle::{param, Bundle, BundleError, Table};

/// Fast non-cryptographic FNV-1a hasher for short UTF-8 reading keys.
#[derive(Default, Clone, Copy)]
pub struct FnvBuildHasher;

pub struct FnvHasher(u64);

impl Default for FnvHasher {
    #[inline]
    fn default() -> Self {
        Self(0xcbf29ce484222325)
    }
}

impl Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

impl BuildHasher for FnvBuildHasher {
    type Hasher = FnvHasher;
    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FnvHasher::default()
    }
}

/// One flat `entries` row (`surface_id: u32, left_id: u16, right_id: u16,
/// word_cost: i32, sem_id: i32`).
///
/// `#[repr(C)]` keeps this exactly 16 bytes with no padding, so the `NV2B`
/// `entries` section is decoded by casting the mapped bytes to `&[CompactEntry]`
/// instead of copying 16 bytes per lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct CompactEntry {
    pub surface_id: u32,
    pub left_id: u16,
    pub right_id: u16,
    pub word_cost: i32,
    pub sem_id: i32,
}

const _: () = assert!(std::mem::size_of::<CompactEntry>() == 16);

/// Owned backing built by [`RustReadingIndex::from_packed`].
struct OwnedIndex {
    buckets: HashMap<Box<str>, (u32, u32), FnvBuildHasher>,
    entries: Vec<CompactEntry>,
    surfaces: Vec<Box<str>>,
    lemmas: Vec<Box<str>>,
    ortho_groups: Vec<i32>,
}

/// `u8` 長テーブルのブロックサイズ（`1 << OFFSET_BLOCK_SHIFT` 件ごとに基準値）。
const OFFSET_BLOCK_SHIFT: usize = 5;
/// 辞書形の有無ビットセットの rank を置く間隔（`1 << LEMMA_RANK_SHIFT` 件ごと）。
const LEMMA_RANK_SHIFT: usize = 6;

/// ブロック基準 + 要素長で表す可変長文字列のオフセット列（`NV2B` v2）。
///
/// v1 の `r_offs` / `s_offs` は 1 要素 4 バイトの `u32` 配列だったが、要素長は
/// どれも 1 バイトに収まる（読み 96 / 表記 60 バイトが最大）。そこで
/// `OFFSET_BLOCK` 件ごとの先頭オフセットを `u32` で持ち、各要素の長さを `u8` で
/// 並べる。 参照は「ブロック先頭 + ブロック内の累積長」で済み、多くても
/// 31 回の加算になる。
struct BlockOffsets {
    bases: Table<u32>,
    lens: Table<u8>,
    count: usize,
}

impl BlockOffsets {
    fn from_sections(
        bundle: &Bundle,
        bases: &'static str,
        lens: &'static str,
        count: usize,
    ) -> Result<Self, BundleError> {
        let blocks = count.div_ceil(1 << OFFSET_BLOCK_SHIFT);
        Ok(Self {
            bases: bundle.table_exact(bases, blocks + 1)?,
            lens: bundle.table_exact(lens, count)?,
            count,
        })
    }

    /// `index` 番目の要素の開始オフセット（`index == count` は終端）。
    #[inline]
    fn offset(&self, index: usize) -> usize {
        if index >= self.count {
            return self.bases.last().copied().unwrap_or(0) as usize;
        }
        let block = index >> OFFSET_BLOCK_SHIFT;
        let mut value = self.bases.get(block).copied().unwrap_or(0) as usize;
        for slot in (block << OFFSET_BLOCK_SHIFT)..index {
            value += self.lens.get(slot).copied().unwrap_or(0) as usize;
        }
        value
    }

    #[inline]
    fn range(&self, index: usize) -> Option<(usize, usize)> {
        if index >= self.count {
            return None;
        }
        Some((self.offset(index), self.offset(index + 1)))
    }
}

/// 可変長文字列のオフセット列（v1 の `u32` 配列 / v2 のブロック表 / 無し）。
enum Offsets {
    Flat(Table<u32>),
    /// ブロック表は大きいので箱に入れる（`Offsets` 自体を軽く保つ）。
    Block(Box<BlockOffsets>),
}

impl Offsets {
    #[inline]
    fn range(&self, index: usize) -> Option<(usize, usize)> {
        match self {
            Self::Flat(offsets) => {
                let start = *offsets.get(index)?;
                let end = *offsets.get(index + 1)?;
                Some((start as usize, end as usize))
            }
            Self::Block(block) => block.range(index),
        }
    }
}

/// 読み → エントリ範囲（v1 の `bucket_starts` + `bucket_counts` / v2 の `bucket_offs`）。
enum BucketRanges {
    Split {
        starts: Table<u32>,
        counts: Table<u32>,
    },
    Merged(Table<u32>),
}

impl BucketRanges {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Split { starts, .. } => starts.len(),
            Self::Merged(offsets) => offsets.len().saturating_sub(1),
        }
    }

    #[inline]
    fn range(&self, index: usize) -> Option<(u32, u32)> {
        match self {
            Self::Split { starts, counts } => {
                let start = *starts.get(index)?;
                Some((start, start + *counts.get(index)?))
            }
            Self::Merged(offsets) => {
                let start = *offsets.get(index)?;
                let end = *offsets.get(index + 1)?;
                Some((start, end))
            }
        }
    }
}

/// `entries` の持ち方（v1 の 16 バイト配列 / v2 の 12 バイトパック）。
enum EntryStore {
    Flat(Table<CompactEntry>),
    /// 1 エントリ 3 ワード。`w0` = surface_id (20 bit) | left_id (12 bit)、
    /// `w1` = right_id (12 bit) | word_cost (14 bit) | sem_id+1 の下位 6 bit、
    /// `w2` = sem_id+1 の上位ビット。
    Packed(Table<u32>),
}

impl EntryStore {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Flat(entries) => entries.len(),
            Self::Packed(words) => words.len() / 3,
        }
    }

    #[inline]
    fn get(&self, index: usize) -> Option<CompactEntry> {
        match self {
            Self::Flat(entries) => entries.get(index).copied(),
            Self::Packed(words) => {
                let base = index.checked_mul(3)?;
                let w0 = *words.get(base)?;
                let w1 = *words.get(base + 1)?;
                let w2 = *words.get(base + 2)?;
                let packed_sem = (w1 >> 26) | (w2 << 6);
                Some(CompactEntry {
                    surface_id: w0 & 0x000F_FFFF,
                    left_id: (w0 >> 20) as u16,
                    right_id: (w1 & 0x0FFF) as u16,
                    word_cost: ((w1 >> 12) & 0x3FFF) as i32,
                    sem_id: packed_sem as i32 - 1,
                })
            }
        }
    }
}

/// 表記グループの持ち方（v1 の `i32` / v2 の `u16`、`0xffff` が「無し」）。
enum OrthoStore {
    None,
    Wide(Table<i32>),
    Narrow(Table<u16>),
}

impl OrthoStore {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    fn get(&self, index: usize) -> i32 {
        match self {
            Self::None => -1,
            Self::Wide(groups) => groups.get(index).copied().unwrap_or(-1),
            Self::Narrow(groups) => match groups.get(index).copied() {
                Some(u16::MAX) | None => -1,
                Some(group) => group as i32,
            },
        }
    }
}

/// 辞書形（lemma）の持ち方。
enum LemmaStore {
    None,
    /// v1: 全表記ぶんの `u32` オフセット（空は前後が同じ値）。
    Flat(Table<u32>),
    /// v2: 「辞書形を持つか」のビットセット + rank + 詰めたオフセット。
    Sparse {
        bits: Table<u8>,
        rank: Table<u32>,
        vals: Table<u32>,
    },
}

impl LemmaStore {
    #[inline]
    fn range(&self, id: usize) -> Option<(usize, usize)> {
        match self {
            Self::None => None,
            Self::Flat(offsets) => {
                let start = *offsets.get(id)?;
                let end = *offsets.get(id + 1)?;
                (end > start).then_some((start as usize, end as usize))
            }
            Self::Sparse { bits, rank, vals } => {
                let byte = *bits.get(id >> 3)?;
                if (byte >> (id & 7)) & 1 == 0 {
                    return None;
                }
                let block = id >> LEMMA_RANK_SHIFT;
                let mut slot = *rank.get(block)?;
                for index in (block << LEMMA_RANK_SHIFT)..id {
                    slot += ((*bits.get(index >> 3)? >> (index & 7)) & 1) as u32;
                }
                let start = *vals.get(slot as usize)?;
                let end = *vals.get(slot as usize + 1)?;
                (end > start).then_some((start as usize, end as usize))
            }
        }
    }
}

/// Zero-copy backing built by [`RustReadingIndex::from_bundle`].
struct MappedIndex {
    /// Concatenated UTF-8 readings, sorted by bytes (so binary search works).
    r_bytes: Table<u8>,
    /// Byte offsets into `r_bytes` (one per reading, plus the end).
    r_offs: Offsets,
    /// Flat entry range of each reading bucket.
    buckets: BucketRanges,
    entries: EntryStore,
    /// Concatenated UTF-8 surfaces + offsets.
    s_bytes: Table<u8>,
    s_offs: Offsets,
    /// Concatenated UTF-8 dictionary forms + offsets (may be empty).
    l_bytes: Table<u8>,
    lemmas: LemmaStore,
    ortho: OrthoStore,
}

enum IndexBacking {
    Owned(OwnedIndex),
    /// `mmap` ビューは大きいので箱に入れる（`IndexBacking` を軽く保つ）。
    Mapped(Box<MappedIndex>),
}

/// Reading -> contiguous `entries` range, plus the surface/lemma interning.
pub struct RustReadingIndex {
    backing: IndexBacking,
    pub max_reading_chars: usize,
}

impl RustReadingIndex {
    /// Construct from flat unpacked buffers passed by Python/loader.
    #[allow(clippy::too_many_arguments)]
    pub fn from_packed(
        reading_bytes: &[u8],
        reading_offsets: &[u32],
        bucket_counts: &[u32],
        entry_surface_id: &[u32],
        entry_left_id: &[i32],
        entry_right_id: &[i32],
        entry_word_cost: &[i32],
        entry_sem_id: &[i32],
        surface_bytes: &[u8],
        surface_offsets: &[u32],
        lemma_bytes: &[u8],
        lemma_offsets: &[u32],
        max_reading_len: usize,
    ) -> Result<Self, &'static str> {
        let n_readings = bucket_counts.len();
        if reading_offsets.len() != n_readings + 1 {
            return Err("reading_offsets length mismatch");
        }
        let n_entries = entry_surface_id.len();
        if entry_left_id.len() != n_entries
            || entry_right_id.len() != n_entries
            || entry_word_cost.len() != n_entries
            || entry_sem_id.len() != n_entries
        {
            return Err("entry array length mismatch");
        }
        if surface_offsets.is_empty() {
            return Err("surface_offsets cannot be empty");
        }
        let n_surfaces = surface_offsets.len() - 1;
        let mut surfaces = Vec::with_capacity(n_surfaces);
        for i in 0..n_surfaces {
            let s = surface_offsets[i] as usize;
            let e = surface_offsets[i + 1] as usize;
            if e > surface_bytes.len() || s > e {
                return Err("surface_offsets out of bounds");
            }
            let text = std::str::from_utf8(&surface_bytes[s..e])
                .map_err(|_| "invalid utf8 in surface_bytes")?;
            surfaces.push(text.into());
        }

        let mut lemmas = Vec::with_capacity(n_surfaces);
        if lemma_offsets.len() == n_surfaces + 1 {
            for i in 0..n_surfaces {
                let s = lemma_offsets[i] as usize;
                let e = lemma_offsets[i + 1] as usize;
                if e > lemma_bytes.len() || s > e {
                    return Err("lemma_offsets out of bounds");
                }
                let text = std::str::from_utf8(&lemma_bytes[s..e])
                    .map_err(|_| "invalid utf8 in lemma_bytes")?;
                lemmas.push(text.into());
            }
        } else {
            lemmas.resize_with(n_surfaces, || "".into());
        }

        let mut entries = Vec::with_capacity(n_entries);
        for i in 0..n_entries {
            let sid = entry_surface_id[i];
            if (sid as usize) >= n_surfaces {
                return Err("entry_surface_id out of bounds");
            }
            entries.push(CompactEntry {
                surface_id: sid,
                left_id: entry_left_id[i].clamp(0, u16::MAX as i32) as u16,
                right_id: entry_right_id[i].clamp(0, u16::MAX as i32) as u16,
                word_cost: entry_word_cost[i],
                sem_id: entry_sem_id[i],
            });
        }

        let mut buckets = HashMap::with_capacity_and_hasher(n_readings, FnvBuildHasher);
        let mut offset = 0usize;
        let mut observed_max_chars = 1usize;
        for i in 0..n_readings {
            let s = reading_offsets[i] as usize;
            let e = reading_offsets[i + 1] as usize;
            if e > reading_bytes.len() || s > e {
                return Err("reading_offsets out of bounds");
            }
            let reading = std::str::from_utf8(&reading_bytes[s..e])
                .map_err(|_| "invalid utf8 in reading_bytes")?;
            let count = bucket_counts[i] as usize;
            if offset + count > n_entries {
                return Err("bucket_counts sum exceeds entry count");
            }
            let c_len = reading.chars().count();
            if c_len > observed_max_chars {
                observed_max_chars = c_len;
            }
            buckets.insert(reading.into(), (offset as u32, count as u32));
            offset += count;
        }
        if offset != n_entries {
            return Err("bucket_counts sum != entry count");
        }

        Ok(Self {
            backing: IndexBacking::Owned(OwnedIndex {
                buckets,
                entries,
                surfaces,
                lemmas,
                ortho_groups: Vec::new(),
            }),
            max_reading_chars: if max_reading_len > 0 {
                max_reading_len.min(observed_max_chars).max(1)
            } else {
                observed_max_chars
            },
        })
    }

    /// Build the zero-copy view of one `NV2B` bundle.
    pub fn from_bundle(bundle: &Bundle) -> Result<Self, BundleError> {
        let n_readings = bundle.param_usize(param::N_READINGS);
        let n_entries = bundle.param_usize(param::N_ENTRIES);
        let n_surfaces = bundle.param_usize(param::N_SURFACES);
        // v1 / v2 はセクションの有無で判別する（`pack_nv2b_v2.py` を通す前でも読める）。
        let r_offs = read_offsets(bundle, "r_bases", "r_lens", "r_offs", n_readings)?;
        let s_offs = read_offsets(bundle, "s_bases", "s_lens", "s_offs", n_surfaces)?;
        let buckets = if bundle.has_section("bucket_offs") {
            BucketRanges::Merged(bundle.table_exact("bucket_offs", n_readings + 1)?)
        } else {
            BucketRanges::Split {
                starts: bundle.table_exact("bucket_starts", n_readings)?,
                counts: bundle.table_exact("bucket_counts", n_readings)?,
            }
        };
        let entries = if bundle.has_section("entry_words") {
            EntryStore::Packed(bundle.table_exact("entry_words", n_entries * 3)?)
        } else {
            EntryStore::Flat(bundle.table_exact("entries", n_entries)?)
        };
        let lemmas = if bundle.has_section("l_vals") {
            LemmaStore::Sparse {
                bits: bundle.table_exact("l_bits", n_surfaces.div_ceil(8))?,
                rank: bundle.table_exact(
                    "l_rank",
                    n_surfaces.div_ceil(1 << LEMMA_RANK_SHIFT) + 1,
                )?,
                vals: bundle.table("l_vals")?,
            }
        } else {
            match bundle.optional_table::<u32>("l_offs")? {
                Some(offsets) if offsets.len() >= 2 => LemmaStore::Flat(offsets),
                _ => LemmaStore::None,
            }
        };
        let ortho = if bundle.has_section("ortho16") {
            OrthoStore::Narrow(bundle.table_exact("ortho16", n_entries)?)
        } else {
            match bundle.optional_table::<i32>("ortho_groups")? {
                Some(groups) => OrthoStore::Wide(groups),
                None => OrthoStore::None,
            }
        };
        let mapped = MappedIndex {
            r_bytes: bundle.table("r_bytes")?,
            r_offs,
            buckets,
            entries,
            s_bytes: bundle.table("s_bytes")?,
            s_offs,
            l_bytes: bundle.optional_table("l_bytes")?.unwrap_or_default(),
            lemmas,
            ortho,
        };
        // `s_offs` / `r_offs` が `*_bytes` の長さを超えていないかはここで 1 度だけ
        // 確かめる（以降のスライスは境界検査なしで引く）。
        validate_offsets(&mapped.r_offs, mapped.r_bytes.len(), "r_offs")?;
        validate_offsets(&mapped.s_offs, mapped.s_bytes.len(), "s_offs")?;
        Ok(Self {
            backing: IndexBacking::Mapped(Box::new(mapped)),
            max_reading_chars: bundle
                .param_usize(param::MAX_READING_CHARS)
                .max(1),
        })
    }

    /// Attach the orthographic-variant group id of every flat entry.
    ///
    /// Only the owned backing stores this: a bundle already carries
    /// `ortho_groups` as its own section, so an upload would be meaningless.
    pub fn set_ortho_groups(&mut self, groups: &[i32]) -> Result<(), &'static str> {
        match &mut self.backing {
            IndexBacking::Owned(owned) => {
                if groups.len() != owned.entries.len() {
                    return Err("ortho_groups length mismatch");
                }
                owned.ortho_groups = groups.to_vec();
                Ok(())
            }
            IndexBacking::Mapped(_) => Err("bundle indexes carry their own ortho_groups"),
        }
    }

    /// Flat entry range `[start, end)` of `reading` (`(0, 0)` when unknown).
    #[inline]
    pub fn get_range(&self, reading: &str) -> (u32, u32) {
        match &self.backing {
            IndexBacking::Owned(owned) => match owned.buckets.get(reading) {
                Some(&(off, len)) => (off, off + len),
                None => (0, 0),
            },
            IndexBacking::Mapped(mapped) => {
                let target = reading.as_bytes();
                let mut lo = 0usize;
                let mut hi = mapped.buckets.len();
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    match mapped.reading_bytes(mid).cmp(target) {
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                        std::cmp::Ordering::Equal => {
                            return mapped.buckets.range(mid).unwrap_or((0, 0));
                        }
                    }
                }
                (0, 0)
            }
        }
    }

    /// Whether `reading` exists in the index (no allocation).
    #[inline]
    pub fn contains_reading(&self, reading: &str) -> bool {
        let (start, end) = self.get_range(reading);
        end > start
    }

    /// One flat `entries` row.
    #[inline]
    pub fn entry(&self, entry_idx: usize) -> CompactEntry {
        match &self.backing {
            IndexBacking::Owned(owned) => owned
                .entries
                .get(entry_idx)
                .copied()
                .unwrap_or(EMPTY_ENTRY),
            IndexBacking::Mapped(mapped) => mapped.entries.get(entry_idx).unwrap_or(EMPTY_ENTRY),
        }
    }

    /// Number of flat entries.
    #[inline]
    pub fn n_entries(&self) -> usize {
        match &self.backing {
            IndexBacking::Owned(owned) => owned.entries.len(),
            IndexBacking::Mapped(mapped) => mapped.entries.len(),
        }
    }

    /// Orthographic group of one flat entry (`-1` = unknown).
    #[inline]
    pub fn ortho_group(&self, entry_idx: usize) -> i32 {
        match &self.backing {
            IndexBacking::Owned(owned) => owned.ortho_groups.get(entry_idx).copied().unwrap_or(-1),
            IndexBacking::Mapped(mapped) => mapped.ortho.get(entry_idx),
        }
    }

    /// Whether any entry carries an orthographic group.
    #[inline]
    pub fn has_ortho_groups(&self) -> bool {
        match &self.backing {
            IndexBacking::Owned(owned) => !owned.ortho_groups.is_empty(),
            IndexBacking::Mapped(mapped) => !mapped.ortho.is_empty(),
        }
    }

    /// Surface of a `surface_id` (`""` when out of bounds).
    #[inline]
    pub fn surface(&self, surface_id: u32) -> &str {
        match &self.backing {
            IndexBacking::Owned(owned) => owned
                .surfaces
                .get(surface_id as usize)
                .map(|s| s.as_ref())
                .unwrap_or(""),
            IndexBacking::Mapped(mapped) => str_at(&mapped.s_bytes, mapped.s_offs.range(surface_id as usize)),
        }
    }

    /// Dictionary form of a `surface_id` (`""` when absent).
    #[inline]
    pub fn lemma(&self, surface_id: u32) -> &str {
        match &self.backing {
            IndexBacking::Owned(owned) => owned
                .lemmas
                .get(surface_id as usize)
                .map(|s| s.as_ref())
                .unwrap_or(""),
            IndexBacking::Mapped(mapped) => {
                str_at(&mapped.l_bytes, mapped.lemmas.range(surface_id as usize))
            }
        }
    }
}

const EMPTY_ENTRY: CompactEntry = CompactEntry {
    surface_id: 0,
    left_id: 0,
    right_id: 0,
    word_cost: 0,
    sem_id: -1,
};

impl MappedIndex {
    /// UTF-8 bytes of reading bucket `idx`.
    #[inline]
    fn reading_bytes(&self, idx: usize) -> &[u8] {
        let bytes: &[u8] = &self.r_bytes;
        match self.r_offs.range(idx) {
            Some((start, end)) if start <= end && end <= bytes.len() => &bytes[start..end],
            _ => &[],
        }
    }
}

/// `bytes` の `range` が指す UTF-8（範囲外・不正 UTF-8 は `""`）。
#[inline]
fn str_at(bytes: &[u8], range: Option<(usize, usize)>) -> &str {
    match range {
        Some((start, end)) if start <= end && end <= bytes.len() => {
            std::str::from_utf8(&bytes[start..end]).unwrap_or("")
        }
        _ => "",
    }
}

/// v2 のブロック表 / v1 の `u32` 配列をセクションの有無で選ぶ。
fn read_offsets(
    bundle: &Bundle,
    bases: &'static str,
    lens: &'static str,
    flat: &'static str,
    count: usize,
) -> Result<Offsets, BundleError> {
    if bundle.has_section(bases) {
        return Ok(Offsets::Block(Box::new(BlockOffsets::from_sections(
            bundle, bases, lens, count,
        )?)));
    }
    Ok(Offsets::Flat(bundle.table_exact(flat, count + 1)?))
}

fn validate_offsets(
    offsets: &Offsets,
    data_len: usize,
    what: &'static str,
) -> Result<(), BundleError> {
    let values: &[u32] = match offsets {
        Offsets::Flat(values) => values,
        // ブロック表は基準値だけを確かめる（要素単位の範囲は参照時に弾く）。
        Offsets::Block(block) => &block.bases,
    };
    if values.is_empty() {
        return Ok(());
    }
    if values[0] != 0 {
        return Err(BundleError::BadSection(what));
    }
    let mut previous = 0u32;
    for &value in values.iter() {
        if value < previous || value as usize > data_len {
            return Err(BundleError::BadSection(what));
        }
        previous = value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed_index() -> RustReadingIndex {
        // 2 readings (`あ` -> 2 entries, `い` -> 1 entry), 2 surfaces.
        let readings = "あい".as_bytes();
        let r_offs = [0u32, 3, 6];
        let bucket_counts = [2u32, 1];
        let surfaces = ["亜", "伊"].concat();
        let s_bytes = surfaces.as_bytes();
        let s_offs = [0u32, 3, 6];
        RustReadingIndex::from_packed(
            readings,
            &r_offs,
            &bucket_counts,
            &[0u32, 1, 0],
            &[1i32, 2, 1],
            &[1i32, 2, 1],
            &[100i32, 200, 300],
            &[0i32, 1, 0],
            s_bytes,
            &s_offs,
            &[],
            &[],
            3,
        )
        .expect("packed index")
    }

    #[test]
    fn test_owned_lookup_and_entries() {
        let index = packed_index();
        assert_eq!(index.get_range("あ"), (0, 2));
        assert_eq!(index.get_range("い"), (2, 3));
        assert_eq!(index.get_range("う"), (0, 0));
        assert_eq!(index.surface(index.entry(1).surface_id), "伊");
        assert_eq!(index.lemma(1), "");
        assert_eq!(index.n_entries(), 3);
        assert!(!index.has_ortho_groups());
        assert_eq!(index.max_reading_chars, 1);
    }

    /// `NV2B` v2 のセクション並び（`pack_nv2b_v2.py` の出力）を組み立てる。
    fn v2_bundle() -> Bundle {
        use crate::bundle::{
            BUNDLE_ALIGN, BUNDLE_DIR_ENTRY_LEN, BUNDLE_HEADER_LEN, BUNDLE_MAGIC, BUNDLE_NAME_LEN,
            BUNDLE_PARAM_COUNT, BUNDLE_VERSION,
        };

        let mut params = vec![0u64; BUNDLE_PARAM_COUNT];
        params[param::N_READINGS] = 2;
        params[param::N_ENTRIES] = 3;
        params[param::N_SURFACES] = 2;
        params[param::MAX_READING_CHARS] = 1;
        // 1 エントリ 3 ワード: w0 = sid | lid << 20、w1 = rid | cost << 12 |
        // (sem + 1) の下位 6 bit、w2 = (sem + 1) >> 6。
        let pack = |sid: u32, lid: u16, rid: u16, cost: i32, sem: i32| {
            let packed = (sem + 1) as u32;
            [
                sid | (lid as u32) << 20,
                rid as u32 | (cost as u32) << 12 | (packed & 0x3F) << 26,
                packed >> 6,
            ]
        };
        let mut words: Vec<u32> = Vec::new();
        words.extend(pack(0, 1, 1, 100, 0));
        words.extend(pack(1, 2, 2, 200, 1));
        words.extend(pack(0, 1, 1, 300, -1));

        let u32s = |values: &[u32]| {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        };
        let u64s = |values: &[u64]| {
            let mut out = Vec::with_capacity(values.len() * 8);
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out
        };

        let sections: Vec<(&str, Vec<u8>, u32)> = vec![
            ("params", u64s(&params), 8),
            // 読み `あ` (2 エントリ) / `い` (1 エントリ)。長さは u8 で持つ。
            ("r_bytes", "あい".as_bytes().to_vec(), 1),
            ("r_bases", u32s(&[0, 6]), 4),
            ("r_lens", vec![3, 3], 1),
            ("bucket_offs", u32s(&[0, 2, 3]), 4),
            ("entry_words", u32s(&words), 4),
            ("s_bytes", "亜伊".as_bytes().to_vec(), 1),
            ("s_bases", u32s(&[0, 6]), 4),
            ("s_lens", vec![3, 3], 1),
            // 辞書形は表記 0 だけが `あ` を持つ。
            ("l_bytes", "あ".as_bytes().to_vec(), 1),
            ("l_bits", vec![0b0000_0001], 1),
            ("l_rank", u32s(&[0, 1]), 4),
            ("l_vals", u32s(&[0, 3]), 4),
            ("ortho16", vec![5, 0, 0xFF, 0xFF, 7, 0], 2),
        ];

        let mut dir = Vec::new();
        let mut body = Vec::new();
        let data_start = (BUNDLE_HEADER_LEN + sections.len() * BUNDLE_DIR_ENTRY_LEN)
            .div_ceil(BUNDLE_ALIGN)
            * BUNDLE_ALIGN;
        let mut offset = data_start;
        for (name, bytes, elem) in &sections {
            let mut field = [0u8; BUNDLE_NAME_LEN];
            field[..name.len()].copy_from_slice(name.as_bytes());
            dir.extend_from_slice(&field);
            dir.extend_from_slice(&(offset as u64).to_le_bytes());
            dir.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            dir.extend_from_slice(&elem.to_le_bytes());
            dir.extend_from_slice(&0u32.to_le_bytes());
            body.extend_from_slice(bytes);
            let pad = (BUNDLE_ALIGN - bytes.len() % BUNDLE_ALIGN) % BUNDLE_ALIGN;
            body.extend(std::iter::repeat_n(0u8, pad));
            offset += bytes.len() + pad;
        }
        let total = data_start + body.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&BUNDLE_MAGIC);
        out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(total as u64).to_le_bytes());
        out.extend_from_slice(&(BUNDLE_HEADER_LEN as u64).to_le_bytes());
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&dir);
        out.resize(data_start, 0);
        out.extend_from_slice(&body);
        Bundle::from_bytes(out).expect("v2 bundle")
    }

    #[test]
    fn test_v2_layout_matches_the_v1_semantics() {
        let bundle = v2_bundle();
        let index = RustReadingIndex::from_bundle(&bundle).expect("v2 index");
        assert_eq!(index.get_range("あ"), (0, 2));
        assert_eq!(index.get_range("い"), (2, 3));
        assert_eq!(index.get_range("う"), (0, 0));
        assert_eq!(index.n_entries(), 3);
        // 12 バイトパックから元のフィールドが戻る。
        let second = index.entry(1);
        assert_eq!(
            (second.surface_id, second.left_id, second.right_id, second.word_cost, second.sem_id),
            (1, 2, 2, 200, 1)
        );
        let third = index.entry(2);
        assert_eq!((third.word_cost, third.sem_id), (300, -1));
        // 表記・辞書形・表記グループ。
        assert_eq!(index.surface(0), "亜");
        assert_eq!(index.surface(1), "伊");
        assert_eq!(index.lemma(0), "あ");
        assert_eq!(index.lemma(1), "");
        assert!(index.has_ortho_groups());
        assert_eq!(index.ortho_group(0), 5);
        assert_eq!(index.ortho_group(1), -1);
        assert_eq!(index.ortho_group(2), 7);
    }

    #[test]
    fn test_set_ortho_groups_only_for_owned() {
        let mut index = packed_index();
        index.set_ortho_groups(&[5, 5, -1]).expect("owned");
        assert!(index.has_ortho_groups());
        assert_eq!(index.ortho_group(0), 5);
        assert_eq!(index.ortho_group(2), -1);
    }
}
