//! SIMD Int8 quantization and dot-product kernels with runtime ISA dispatch.
//!
//! Computes exact `i32` dot products (`sum_j a_j * b_j`) between signed `i8`
//! context vectors and `i8` candidate table rows, matching `Int8Quantizer`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdKind {
    Avx512Bw,
    Avx2,
    Neon,
    Scalar,
}

impl SimdKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Bw => "avx512bw",
            Self::Avx2 => "avx2",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

/// Detect the fastest Int8 dot-product ISA available on the current CPU.
pub fn active_simd_kind() -> SimdKind {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512f") {
            return SimdKind::Avx512Bw;
        }
        if std::is_x86_feature_detected!("avx2") {
            return SimdKind::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdKind::Neon;
        }
    }
    SimdKind::Scalar
}

/// Quantize a single `f32` vector into signed `i8` `[-127, 127]` + `scale`.
///
/// Mirrors `Int8Quantizer.quantize`: `scale = max(abs_max, eps) / 127.0`,
/// `q = clamp(round_ties_even(x / scale), -127, 127)`.
pub fn quantize_row_i8(src: &[f32], dst: &mut [i8], eps: f32) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut abs_max = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > abs_max {
            abs_max = a;
        }
    }
    let scale = abs_max.max(eps) / 127.0f32;
    let inv = 1.0f32 / scale;
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        // Use `/ scale` rather than `* inv` for closer float parity with numpy.
        let r = (s / scale).round_ties_even().clamp(-127.0f32, 127.0f32);
        *d = r as i8;
    }
    let _ = inv;
    scale
}

/// Scalar `i8 · i8 -> i32` fallback (auto-vectorized cleanly by LLVM).
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i32) * (y as i32);
    }
    acc
}

/// Exact `i8 · i8 -> i32` dot product on baseline ARMv8-A Advanced SIMD.
///
/// Widens 16 `i8` lanes to `i16` (`vmull_s8`), accumulates the pair sums into
/// four `i32` lanes (`vpadalq_s16`) and folds them at the end (`vaddvq_s32`).
/// Only mandatory NEON instructions are used, so this runs on every `aarch64`
/// device: no `dotprod`, `i8mm` or `sve` requirement.  Integer accumulation is
/// exact, so the result matches [`dot_i8_scalar`] bit for bit.
///
/// # Safety
///
/// Caller must run on a CPU with Advanced SIMD, which is architecturally
/// guaranteed on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    use core::arch::aarch64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let va = vld1q_s8(pa.add(i));
        let vb = vld1q_s8(pb.add(i));
        // 16 x i8 -> 2 x (8 x i16) products, then pairwise-add into i32 lanes.
        let lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        let hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
        i += 16;
    }

    let mut total = vaddvq_s32(acc);
    while i < n {
        total += (*pa.add(i) as i32) * (*pb.add(i) as i32);
        i += 1;
    }
    total
}

/// Exact `i8 · i8 -> i32` dot product using AVX2 (`_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_si256();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 16 <= n {
        let va8 = _mm_loadu_si128(pa.add(i) as *const __m128i);
        let vb8 = _mm_loadu_si128(pb.add(i) as *const __m128i);
        let va16 = _mm256_cvtepi8_epi16(va8);
        let vb16 = _mm256_cvtepi8_epi16(vb8);
        let prod = _mm256_madd_epi16(va16, vb16);
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }

    let hi = _mm256_extracti128_si256::<1>(acc);
    let lo = _mm256_castsi256_si128(acc);
    let sum128 = _mm_add_epi32(lo, hi);
    let mut buf = [0i32; 4];
    _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, sum128);
    let mut total = buf[0] + buf[1] + buf[2] + buf[3];

    while i < n {
        total += (*pa.add(i) as i32) * (*pb.add(i) as i32);
        i += 1;
    }
    total
}

/// Exact `i8 · i8 -> i32` dot product using AVX-512BW (`_mm512_cvtepi8_epi16` + `_mm512_madd_epi16`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn dot_i8_avx512bw(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len();
    let mut i = 0usize;
    let mut acc = _mm512_setzero_si512();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 32 <= n {
        let va8 = _mm256_loadu_si256(pa.add(i) as *const __m256i);
        let vb8 = _mm256_loadu_si256(pb.add(i) as *const __m256i);
        let va16 = _mm512_cvtepi8_epi16(va8);
        let vb16 = _mm512_cvtepi8_epi16(vb8);
        let prod = _mm512_madd_epi16(va16, vb16);
        acc = _mm512_add_epi32(acc, prod);
        i += 32;
    }

    let mut total = _mm512_reduce_add_epi32(acc);
    if i + 16 <= n {
        let va8 = _mm_loadu_si128(pa.add(i) as *const __m128i);
        let vb8 = _mm_loadu_si128(pb.add(i) as *const __m128i);
        let va16 = _mm256_cvtepi8_epi16(va8);
        let vb16 = _mm256_cvtepi8_epi16(vb8);
        let prod = _mm256_madd_epi16(va16, vb16);
        let hi = _mm256_extracti128_si256::<1>(prod);
        let lo = _mm256_castsi256_si128(prod);
        let sum128 = _mm_add_epi32(lo, hi);
        let mut buf = [0i32; 4];
        _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, sum128);
        total += buf[0] + buf[1] + buf[2] + buf[3];
        i += 16;
    }
    while i < n {
        total += (*pa.add(i) as i32) * (*pb.add(i) as i32);
        i += 1;
    }
    total
}

/// Dispatch an exact `i8 · i8 -> i32` dot product on the active CPU ISA.
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8], kind: SimdKind) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    match kind {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdKind::Avx512Bw => unsafe { dot_i8_avx512bw(a, b) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdKind::Avx2 => unsafe { dot_i8_avx2(a, b) },
        #[cfg(target_arch = "aarch64")]
        SimdKind::Neon => unsafe { dot_i8_neon(a, b) },
        _ => dot_i8_scalar(a, b),
    }
}

/// Batch-score `sem_ids` against a quantized query `(query_i8, query_scale)`.
///
/// Entries with `sem_id < 0` or out of bounds write `0.0f32`.
#[allow(clippy::too_many_arguments)]
pub fn score_candidates_i8_batch(
    query_i8: &[i8],
    query_scale: f32,
    table_i8: &[i8],
    row_scales: &[f32],
    dim: usize,
    sem_ids: &[i32],
    out_scores: &mut [f32],
    kind: SimdKind,
) {
    debug_assert_eq!(query_i8.len(), dim);
    debug_assert_eq!(sem_ids.len(), out_scores.len());
    let n_rows = row_scales.len();
    match kind {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdKind::Avx512Bw => unsafe {
            score_batch_avx512bw(
                query_i8,
                query_scale,
                table_i8,
                row_scales,
                dim,
                n_rows,
                sem_ids,
                out_scores,
            );
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SimdKind::Avx2 => unsafe {
            score_batch_avx2(
                query_i8,
                query_scale,
                table_i8,
                row_scales,
                dim,
                n_rows,
                sem_ids,
                out_scores,
            );
        },
        #[cfg(target_arch = "aarch64")]
        SimdKind::Neon => unsafe {
            score_batch_neon(
                query_i8,
                query_scale,
                table_i8,
                row_scales,
                dim,
                n_rows,
                sem_ids,
                out_scores,
            );
        },
        _ => {
            for (&sid, dst) in sem_ids.iter().zip(out_scores.iter_mut()) {
                if sid >= 0 && (sid as usize) < n_rows {
                    let row = sid as usize;
                    let off = row * dim;
                    let acc = dot_i8_scalar(query_i8, &table_i8[off..off + dim]);
                    *dst = (acc as f32) * (query_scale * row_scales[row]);
                } else {
                    *dst = 0.0;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_batch_neon(
    query_i8: &[i8],
    query_scale: f32,
    table_i8: &[i8],
    row_scales: &[f32],
    dim: usize,
    n_rows: usize,
    sem_ids: &[i32],
    out_scores: &mut [f32],
) {
    for (&sid, dst) in sem_ids.iter().zip(out_scores.iter_mut()) {
        if sid >= 0 && (sid as usize) < n_rows {
            let row = sid as usize;
            let off = row * dim;
            let cand = &table_i8[off..off + dim];
            let acc = dot_i8_neon(query_i8, cand);
            *dst = (acc as f32) * (query_scale * row_scales[row]);
        } else {
            *dst = 0.0;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_batch_avx512bw(
    query_i8: &[i8],
    query_scale: f32,
    table_i8: &[i8],
    row_scales: &[f32],
    dim: usize,
    n_rows: usize,
    sem_ids: &[i32],
    out_scores: &mut [f32],
) {
    for (&sid, dst) in sem_ids.iter().zip(out_scores.iter_mut()) {
        if sid >= 0 && (sid as usize) < n_rows {
            let row = sid as usize;
            let off = row * dim;
            let cand = table_i8.get_unchecked(off..off + dim);
            let acc = dot_i8_avx512bw(query_i8, cand);
            *dst = (acc as f32) * (query_scale * *row_scales.get_unchecked(row));
        } else {
            *dst = 0.0;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_batch_avx2(
    query_i8: &[i8],
    query_scale: f32,
    table_i8: &[i8],
    row_scales: &[f32],
    dim: usize,
    n_rows: usize,
    sem_ids: &[i32],
    out_scores: &mut [f32],
) {
    for (&sid, dst) in sem_ids.iter().zip(out_scores.iter_mut()) {
        if sid >= 0 && (sid as usize) < n_rows {
            let row = sid as usize;
            let off = row * dim;
            let cand = table_i8.get_unchecked(off..off + dim);
            let acc = dot_i8_avx2(query_i8, cand);
            *dst = (acc as f32) * (query_scale * *row_scales.get_unchecked(row));
        } else {
            *dst = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_dot_matches_scalar() {
        let mut a = vec![0i8; 135];
        let mut b = vec![0i8; 135];
        for i in 0..135 {
            a[i] = ((i * 37) as i32 % 255 - 127) as i8;
            b[i] = ((i * 73) as i32 % 255 - 127) as i8;
        }
        let expected = dot_i8_scalar(&a, &b);
        let kind = active_simd_kind();
        assert_eq!(dot_i8(&a, &b, kind), expected);
        assert_eq!(dot_i8(&a[..128], &b[..128], kind), dot_i8_scalar(&a[..128], &b[..128]));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            assert_eq!(dot_i8(&a, &b, SimdKind::Avx2), expected);
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512f") {
            assert_eq!(dot_i8(&a, &b, SimdKind::Avx512Bw), expected);
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(unsafe { dot_i8_neon(&a, &b) }, expected);
            assert_eq!(dot_i8(&a, &b, SimdKind::Neon), expected);
        }
    }

    /// NEON 版は 16 要素ブロック + 端数のスカラー処理なので、
    /// ブロック境界をまたぐ全長で `dot_i8_scalar` と完全一致することを確かめる。
    #[test]
    fn test_simd_dot_all_lengths_match_scalar() {
        for n in 0..=40usize {
            let a: Vec<i8> = (0..n).map(|i| ((i as i32 * 37) % 255 - 127) as i8).collect();
            let b: Vec<i8> = (0..n).map(|i| ((i as i32 * 73) % 255 - 127) as i8).collect();
            let expected = dot_i8_scalar(&a, &b);
            assert_eq!(dot_i8(&a, &b, active_simd_kind()), expected, "len {n}");
            #[cfg(target_arch = "aarch64")]
            assert_eq!(unsafe { dot_i8_neon(&a, &b) }, expected, "neon len {n}");
        }
        // 飽和しない上限側: 127 * 127 * 135 は i32 に余裕で収まる。
        let a = vec![127i8; 135];
        let b = vec![-128i8; 135];
        assert_eq!(dot_i8(&a, &b, active_simd_kind()), 127i32 * -128 * 135);
    }

    #[test]
    fn test_batch_scoring_matches_scalar_path() {
        let dim = 37usize; // 16 の倍数でない次元で端数処理も通す
        let n_rows = 5usize;
        let table: Vec<i8> = (0..n_rows * dim)
            .map(|i| ((i as i32 * 29) % 251 - 125) as i8)
            .collect();
        let scales: Vec<f32> = (0..n_rows).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let query: Vec<i8> = (0..dim).map(|i| ((i as i32 * 17) % 253 - 126) as i8).collect();
        let sem_ids = [0i32, 3, -1, 4, 99];
        let mut got = [0.0f32; 5];
        let mut want = [0.0f32; 5];
        score_candidates_i8_batch(
            &query,
            0.5,
            &table,
            &scales,
            dim,
            &sem_ids,
            &mut got,
            active_simd_kind(),
        );
        score_candidates_i8_batch(
            &query,
            0.5,
            &table,
            &scales,
            dim,
            &sem_ids,
            &mut want,
            SimdKind::Scalar,
        );
        assert_eq!(got, want);
    }

    #[test]
    fn test_quantize_round_trip_bounds() {
        let src = [-1.0f32, -0.5, 0.0, 0.25, 1.0];
        let mut dst = [0i8; 5];
        let scale = quantize_row_i8(&src, &mut dst, 1e-12);
        assert!((scale - 1.0 / 127.0).abs() < 1e-7);
        assert_eq!(dst, [-127, -64, 0, 32, 127]);
    }
}
