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

/// Zero-copy backing built by [`RustReadingIndex::from_bundle`].
struct MappedIndex {
    /// Concatenated UTF-8 readings, sorted by bytes (so binary search works).
    r_bytes: Table<u8>,
    /// `n_readings + 1` byte offsets into `r_bytes`.
    r_offs: Table<u32>,
    /// First flat entry index of each bucket.
    bucket_starts: Table<u32>,
    /// Entry count of each bucket.
    bucket_counts: Table<u32>,
    entries: Table<CompactEntry>,
    /// Concatenated UTF-8 surfaces + offsets.
    s_bytes: Table<u8>,
    s_offs: Table<u32>,
    /// Concatenated UTF-8 dictionary forms + offsets (may be empty).
    l_bytes: Table<u8>,
    l_offs: Table<u32>,
    ortho_groups: Table<i32>,
}

enum IndexBacking {
    Owned(OwnedIndex),
    Mapped(MappedIndex),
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
        let mapped = MappedIndex {
            r_bytes: bundle.table("r_bytes")?,
            r_offs: bundle.table_exact("r_offs", n_readings + 1)?,
            bucket_starts: bundle.table_exact("bucket_starts", n_readings)?,
            bucket_counts: bundle.table_exact("bucket_counts", n_readings)?,
            entries: bundle.table_exact("entries", n_entries)?,
            s_bytes: bundle.table("s_bytes")?,
            s_offs: bundle.table_exact("s_offs", n_surfaces + 1)?,
            l_bytes: bundle.optional_table("l_bytes")?.unwrap_or_default(),
            l_offs: bundle.optional_table("l_offs")?.unwrap_or_default(),
            ortho_groups: bundle.optional_table("ortho_groups")?.unwrap_or_default(),
        };
        // `s_offs` / `r_offs` が `*_bytes` の長さを超えていないかはここで 1 度だけ
        // 確かめる（以降のスライスは境界検査なしで引く）。
        validate_offsets(&mapped.r_offs, mapped.r_bytes.len(), "r_offs")?;
        validate_offsets(&mapped.s_offs, mapped.s_bytes.len(), "s_offs")?;
        if !mapped.l_offs.is_empty() {
            validate_offsets(&mapped.l_offs, mapped.l_bytes.len(), "l_offs")?;
        }
        Ok(Self {
            backing: IndexBacking::Mapped(mapped),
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
                let n = mapped.bucket_starts.len();
                let mut lo = 0usize;
                let mut hi = n;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let start = mapped.bucket_starts[mid] as u32;
                    match mapped.reading_bytes(mid).cmp(target) {
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                        std::cmp::Ordering::Equal => {
                            return (start, start + mapped.bucket_counts[mid]);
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
            IndexBacking::Mapped(mapped) => mapped
                .entries
                .get(entry_idx)
                .copied()
                .unwrap_or(EMPTY_ENTRY),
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
            IndexBacking::Mapped(mapped) => mapped
                .ortho_groups
                .get(entry_idx)
                .copied()
                .unwrap_or(-1),
        }
    }

    /// Whether any entry carries an orthographic group.
    #[inline]
    pub fn has_ortho_groups(&self) -> bool {
        match &self.backing {
            IndexBacking::Owned(owned) => !owned.ortho_groups.is_empty(),
            IndexBacking::Mapped(mapped) => !mapped.ortho_groups.is_empty(),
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
            IndexBacking::Mapped(mapped) => utf8_at(&mapped.s_bytes, &mapped.s_offs, surface_id),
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
                if mapped.l_offs.len() < 2 {
                    ""
                } else {
                    utf8_at(&mapped.l_bytes, &mapped.l_offs, surface_id)
                }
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
        let start = self.r_offs[idx] as usize;
        let end = self.r_offs[idx + 1] as usize;
        &self.r_bytes[start..end]
    }
}

#[inline]
fn utf8_at<'a>(bytes: &'a Table<u8>, offsets: &'a Table<u32>, id: u32) -> &'a str {
    let idx = id as usize;
    if idx + 1 >= offsets.len() {
        return "";
    }
    let start = offsets[idx] as usize;
    let end = offsets[idx + 1] as usize;
    if start > end || end > bytes.len() {
        return "";
    }
    std::str::from_utf8(&bytes[start..end]).unwrap_or("")
}

fn validate_offsets(offsets: &Table<u32>, data_len: usize, what: &'static str) -> Result<(), BundleError> {
    if offsets.is_empty() {
        return Ok(());
    }
    if offsets[0] != 0 {
        return Err(BundleError::BadSection(what));
    }
    let mut previous = 0u32;
    for &value in offsets.iter() {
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

    #[test]
    fn test_set_ortho_groups_only_for_owned() {
        let mut index = packed_index();
        index.set_ortho_groups(&[5, 5, -1]).expect("owned");
        assert!(index.has_ortho_groups());
        assert_eq!(index.ortho_group(0), 5);
        assert_eq!(index.ortho_group(2), -1);
    }
}
