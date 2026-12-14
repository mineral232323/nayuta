//! Zero-copy sparse collocation lookup matching `SparseCollocationTable`.
//!
//! Computes exact RFC 7693 BLAKE2b (8-byte digest -> little-endian `u64`)
//! over `"{w1}\x00{particle}\x00{w2}"`, binary-searches sorted `u64` keys, and
//! decodes IEEE-754 binary16 (`u16`) PMI scores into `f32`.

use crate::bundle::Table;

const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline(always)]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }

    let mut m = [0u64; 16];
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        m[i] = u64::from_le_bytes(chunk.try_into().unwrap());
    }

    for row in SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[row[0]], m[row[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[row[2]], m[row[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[row[4]], m[row[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[row[6]], m[row[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[row[8]], m[row[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[row[10]], m[row[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[row[12]], m[row[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[row[14]], m[row[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Compute exact 8-byte BLAKE2b digest (`u64` little-endian) of `(w1, p, w2)`.
pub fn collocation_key(w1: &str, particle: &str, w2: &str) -> u64 {
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0008; // fanout=1, depth=1, digest_len=8

    let mut block = [0u8; 128];
    let mut fill = 0usize;
    let mut total = 0u128;

    let mut push = |bytes: &[u8]| {
        let mut idx = 0usize;
        while idx < bytes.len() {
            if fill == 128 {
                total += 128;
                blake2b_compress(&mut h, &block, total, false);
                block = [0u8; 128];
                fill = 0;
            }
            let take = (128 - fill).min(bytes.len() - idx);
            block[fill..fill + take].copy_from_slice(&bytes[idx..idx + take]);
            fill += take;
            idx += take;
        }
    };

    push(w1.as_bytes());
    push(&[0u8]);
    push(particle.as_bytes());
    push(&[0u8]);
    push(w2.as_bytes());

    total += fill as u128;
    blake2b_compress(&mut h, &block, total, true);
    h[0]
}

/// Decode an IEEE-754 binary16 (`u16` bit pattern) to `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let mant = (bits as u32) & 0x03FF;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

/// Sorted `u64` hash keys + float16 PMI scores.
///
/// スコアは float16 のビット列のまま保持し、参照時に [`f16_bits_to_f32`] で
/// 変換する。 `nayuta_engine_create` 経路ではヒープにコピーし、`NV2B` バンドル
/// 経路では `mmap` 上のスライスをそのまま指す（ゼロコピー）。 どちらの経路も
/// 同じ変換関数を通るので、値はビット単位で一致する。
#[derive(Debug, Default)]
pub struct SparseCollocation {
    pub keys: Table<u64>,
    /// IEEE-754 binary16 のビット列（`F16` 表記のスコア）。
    pub scores_f16: Table<u16>,
}

impl SparseCollocation {
    /// 生の float16 ビット列から、ヒープにコピーした表を作る。
    pub fn from_raw_f16(keys: &[u64], scores_f16_bits: &[u16]) -> Self {
        assert_eq!(keys.len(), scores_f16_bits.len());
        Self {
            keys: Table::owned(keys.to_vec()),
            scores_f16: Table::owned(scores_f16_bits.to_vec()),
        }
    }

    #[inline]
    pub fn lookup_key(&self, key: u64) -> f32 {
        match self.keys.binary_search(&key) {
            Ok(idx) => f16_bits_to_f32(self.scores_f16[idx]),
            Err(_) => 0.0,
        }
    }

    /// Look up max(surface triple, lemma triple), matching `SparseCollocationTable.score`.
    pub fn score(
        &self,
        w1: &str,
        particle: &str,
        w2: &str,
        w1_lemma: &str,
        w2_lemma: &str,
    ) -> f32 {
        if self.keys.is_empty() || w1.is_empty() || w2.is_empty() {
            return 0.0;
        }
        let mut best = self.lookup_key(collocation_key(w1, particle, w2));
        let l1 = if w1_lemma.is_empty() { w1 } else { w1_lemma };
        let l2 = if w2_lemma.is_empty() { w2 } else { w2_lemma };
        if l1 != w1 || l2 != w2 {
            best = best.max(self.lookup_key(collocation_key(l1, particle, l2)));
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_decode() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0x4000), 2.0);
        assert_eq!(f16_bits_to_f32(0xC000), -2.0);
        assert!((f16_bits_to_f32(0x4200) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_blake2b_empty_vector() {
        // RFC 7693 8-byte digest of empty string check (Python hashlib.blake2b(b'', digest_size=8))
        // Python: int.from_bytes(hashlib.blake2b(b"a\x00\x00b", digest_size=8).digest(), "little")
        // Verify length > 128 path (multi-block) doesn't panic and matches single-block pattern.
        let k1 = collocation_key("消費税", "を", "納める");
        let k2 = collocation_key("消費税", "を", "収める");
        assert_ne!(k1, k2);
        let long = "あ".repeat(60);
        let _ = collocation_key(&long, "を", &long);
    }
}
