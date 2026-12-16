//! Stable C ABI exposing `NayutaEngine` for Python `ctypes` FFI.

use std::ffi::{c_char, CStr};
use std::slice;
use std::sync::OnceLock;

use crate::bundle::{Bundle, Table};
use crate::colloc::{collocation_key, SparseCollocation};
use crate::decoder::{
    DecodeOutput, DecodedEdgeInfo, DecoderParams, HomophoneResidualTable, LeftContextInput,
    NayutaEngine, SemanticTables, TableMode,
};
use crate::index::RustReadingIndex;
use crate::simd::{active_simd_kind, dot_i8, quantize_row_i8, score_candidates_i8_batch};

#[repr(C)]
#[derive(Default)]
pub struct CDecodeParams {
    pub beam_size: u32,
    pub max_reading_len: u32,
    pub context_k: u32,
    pub two_pass_top_paths: u32,
    pub unknown_cost: i32,
    pub table_mode: u8,
    pub use_boundary: u8,
    pub use_collocation: u8,
    pub two_pass: u8,
    pub use_confidence_gating: u8,
    pub char_length_scaling: u8,
    pub apply_pos_weight: u8,
    pub distance_decay: u8,
    pub mozc_scale: f64,
    pub word_cost_scale: f64,
    pub word_cost_transform: u8,
    pub span_cost_saturate: f64,
    pub span_cost_deadband: f64,
    pub boundary_weight: f64,
    pub semantic_scale: f64,
    pub colloc_scale: f64,
    pub conf_tau: f64,
    pub prior_grace: f64,
    pub prior_decay: f64,
    /// P0 knobs (all off by default, which keeps Phase B parity exact).
    pub sem_nonneg: u8,
    pub len_scale_mode: u8,
    pub punct_hard_boundary: u8,
    pub katakana_noun_id: u16,
    pub katakana_t13n_cost: i32,
    pub numeral_t13n_cost: i32,
    pub numeral_noun_id: u16,
    pub single_char_cost_floor: i32,
    pub protect_unindexed_margin: f64,
    pub dominant_mozc_margin: f64,
    pub colloc_transform: u8,
    pub colloc_cap: f64,
    pub tail_pred_weight: f64,
    pub far_right_weight: f64,
    pub content_right_window: u8,
    pub tie_orthographic_variants: u8,
    pub left_zero_sem_boost: f64,
    pub pass2_reselect_pos0: u8,
    /// Re-run the local same-span reselection at every Pass 2 position.
    pub pass2_reselect_all: u8,
    /// `0` = `sem_nonneg`, `1` = always clamp, `2` = relative clamp.
    pub sem_nonneg_mode: u8,
    /// Keep per-clause case slots and score arguments against their clause's
    /// predicate (`0` = the single previous-content-word pairing).
    pub case_slot_collocation: u8,
    /// T3-1 multiplier on the homophone residual delta (`0.0` disables it).
    pub homophone_residual_scale: f64,
    /// T3-2 mean katakana probability a span needs to be synthesized (`0.0`
    /// disables the neural trigger).
    pub katakana_prob_threshold: f64,
    /// T3-2 reward (Mozc cost units) for a span above the katakana threshold.
    pub katakana_prob_bonus: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CDecodeEdge {    pub start: u32,
    pub end: u32,
    pub surface_id: i32,
    pub word_cost: i32,
    pub sem_id: i32,
    pub left_id: u16,
    pub right_id: u16,
    pub unknown: u8,
}

#[repr(C)]
pub struct CDecodeResult {
    pub text_len: u32,
    pub n_path_edges: u32,
    pub total_score: f64,
    pub base_score: f64,
    pub semantic_score: f64,
    pub colloc_score: f64,
    pub latency_ms: f64,
    pub n_edges: u32,
    pub n_hypotheses: u32,
    pub n_collocation_pairs: u32,
}

/// Read an optional C string, mapping null / invalid UTF-8 to `""`.
///
/// # Safety
///
/// `ptr` must be null or a valid NUL-terminated C string.
#[inline]
unsafe fn read_c_str(ptr: *const c_char) -> &'static str {
    if ptr.is_null() {
        ""
    } else {
        CStr::from_ptr(ptr).to_str().unwrap_or("")
    }
}

impl From<&CDecodeParams> for DecoderParams {
    fn from(c: &CDecodeParams) -> Self {
        let mode = match c.table_mode {
            1 => TableMode::Float,
            2 => TableMode::Int8,
            _ => TableMode::None,
        };
        Self {
            beam_size: (c.beam_size as usize).max(1),
            max_reading_len: c.max_reading_len as usize,
            context_k: (c.context_k as usize).max(1),
            two_pass_top_paths: c.two_pass_top_paths as usize,
            mozc_scale: c.mozc_scale,
            word_cost_scale: if c.word_cost_scale.is_nan() {
                1.0
            } else {
                c.word_cost_scale
            },
            word_cost_transform: c.word_cost_transform,
            span_cost_saturate: if c.span_cost_saturate.is_nan() {
                0.0
            } else {
                c.span_cost_saturate
            },
            span_cost_deadband: if c.span_cost_deadband.is_nan() {
                0.0
            } else {
                c.span_cost_deadband
            },
            boundary_weight: c.boundary_weight,
            semantic_scale: c.semantic_scale,
            colloc_scale: c.colloc_scale,
            conf_tau: c.conf_tau.max(1e-6),
            unknown_cost: c.unknown_cost,
            char_length_scaling: c.char_length_scaling != 0,
            apply_pos_weight: c.apply_pos_weight != 0,
            distance_decay: c.distance_decay != 0,
            use_boundary: c.use_boundary != 0,
            table_mode: mode,
            use_collocation: c.use_collocation != 0,
            two_pass: c.two_pass != 0,
            use_confidence_gating: c.use_confidence_gating != 0,
            prior_grace: c.prior_grace,
            prior_decay: c.prior_decay,
            sem_nonneg: c.sem_nonneg != 0,
            len_scale_mode: c.len_scale_mode,
            protect_unindexed_margin: c.protect_unindexed_margin,
            dominant_mozc_margin: c.dominant_mozc_margin,
            punct_hard_boundary: c.punct_hard_boundary != 0,
            katakana_t13n_cost: c.katakana_t13n_cost,
            katakana_noun_id: c.katakana_noun_id,
            single_char_cost_floor: c.single_char_cost_floor,
            numeral_t13n_cost: c.numeral_t13n_cost,
            numeral_noun_id: if c.numeral_noun_id != 0 {
                c.numeral_noun_id
            } else {
                2044
            },
            colloc_transform: c.colloc_transform,
            colloc_cap: c.colloc_cap,
            tail_pred_weight: c.tail_pred_weight,
            far_right_weight: c.far_right_weight,
            content_right_window: c.content_right_window != 0,
            tie_orthographic_variants: c.tie_orthographic_variants != 0,
            left_zero_sem_boost: if c.left_zero_sem_boost > 0.0 {
                c.left_zero_sem_boost
            } else {
                1.0
            },
            pass2_reselect_pos0: c.pass2_reselect_pos0 != 0,
            pass2_reselect_all: c.pass2_reselect_all != 0,
            sem_nonneg_mode: c.sem_nonneg_mode.min(2),
            case_slot_collocation: c.case_slot_collocation != 0,
            homophone_residual_scale: if c.homophone_residual_scale > 0.0 {
                c.homophone_residual_scale
            } else {
                0.0
            },
            katakana_prob_threshold: if c.katakana_prob_threshold > 0.0 {
                c.katakana_prob_threshold
            } else {
                0.0
            },
            katakana_prob_bonus: if c.katakana_prob_bonus > 0.0 {
                c.katakana_prob_bonus
            } else {
                0.0
            },
        }
    }
}

/// The integer a hiragana numeral reading denotes, or `-1` when it is not one.
///
/// The Python bridge calls this to render a synthesized numeral edge (which
/// carries no `surface_id`) exactly as the decoder scored it.
///
/// # Safety
///
/// `reading` must be null or a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn nayuta_numeral_value(reading: *const c_char) -> i64 {
    if reading.is_null() {
        return -1;
    }
    let text = match unsafe { CStr::from_ptr(reading) }.to_str() {
        Ok(text) => text,
        Err(_) => return -1,
    };
    let val = crate::decoder::numeral_value(text).or_else(|| crate::decoder::digit_pair_value(text));
    match val {
        Some(value) if value <= i64::MAX as u64 => value as i64,
        _ => -1,
    }
}

#[no_mangle]
pub extern "C" fn nayuta_active_simd_name() -> *const c_char {
    match active_simd_kind().as_str() {
        "avx512bw" => c"avx512bw".as_ptr(),
        "avx2" => c"avx2".as_ptr(),
        "neon" => c"neon".as_ptr(),
        _ => c"scalar".as_ptr(),
    }
}

/// The Blake2b key the decoder uses for one `(w1, particle, w2)` collocation row.
///
/// # Safety
///
/// `w1` / `particle` / `w2` must be null or NUL-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn nayuta_collocation_key(
    w1: *const c_char,
    particle: *const c_char,
    w2: *const c_char,
) -> u64 {
    let s1 = if w1.is_null() { "" } else { CStr::from_ptr(w1).to_str().unwrap_or("") };
    let sp = if particle.is_null() { "" } else { CStr::from_ptr(particle).to_str().unwrap_or("") };
    let s2 = if w2.is_null() { "" } else { CStr::from_ptr(w2).to_str().unwrap_or("") };
    collocation_key(s1, sp, s2)
}

/// Batch-scores `n_cands` semantic ids against a quantized `(query_f32, dim)` query.
///
/// # Safety
///
/// `query_f32` must be readable for `dim` floats, `table_i8` for
/// `n_rows * dim` bytes, `row_scales` for `n_rows` floats, `sem_ids` for
/// `n_cands` ints, and `out_scores` writable for `n_cands` floats.
#[no_mangle]
pub unsafe extern "C" fn nayuta_score_candidates_i8(
    query_f32: *const f32,
    dim: u32,
    table_i8: *const i8,
    row_scales: *const f32,
    n_rows: u32,
    sem_ids: *const i32,
    n_cands: u32,
    out_scores: *mut f32,
) {
    let d = dim as usize;
    let nc = n_cands as usize;
    if query_f32.is_null() || table_i8.is_null() || row_scales.is_null() || sem_ids.is_null() || out_scores.is_null() || d == 0 || nc == 0 {
        return;
    }
    let q_f32 = slice::from_raw_parts(query_f32, d);
    let mut q_i8 = vec![0i8; d];
    let q_scale = quantize_row_i8(q_f32, &mut q_i8, 1e-12);
    let table = slice::from_raw_parts(table_i8, (n_rows as usize) * d);
    let scales = slice::from_raw_parts(row_scales, n_rows as usize);
    let sids = slice::from_raw_parts(sem_ids, nc);
    let out = slice::from_raw_parts_mut(out_scores, nc);
    score_candidates_i8_batch(&q_i8, q_scale, table, scales, d, sids, out, active_simd_kind());
}

/// Times `iters` rounds of the batch i8 scoring kernel and returns the elapsed
/// milliseconds; `out_checksum` (nullable) receives the accumulated scores.
///
/// # Safety
///
/// `queries_f32` must be readable for `iters * dim` floats, `table_i8` for
/// `n_rows * dim` bytes, `row_scales` for `n_rows` floats, `sem_ids` for
/// `iters * batch_cands` ints, and `out_checksum` must be null or writable for
/// one `f64`.
#[no_mangle]
pub unsafe extern "C" fn nayuta_bench_i8_batch(
    queries_f32: *const f32,
    dim: u32,
    table_i8: *const i8,
    row_scales: *const f32,
    n_rows: u32,
    sem_ids: *const i32,
    batch_cands: u32,
    iters: u32,
    out_checksum: *mut f64,
) -> f64 {
    if queries_f32.is_null()
        || table_i8.is_null()
        || row_scales.is_null()
        || sem_ids.is_null()
        || dim == 0
        || batch_cands == 0
        || iters == 0
    {
        return 0.0;
    }
    let d = dim as usize;
    let bc = batch_cands as usize;
    let it = iters as usize;
    let queries = slice::from_raw_parts(queries_f32, it * d);
    let table = slice::from_raw_parts(table_i8, (n_rows as usize) * d);
    let scales = slice::from_raw_parts(row_scales, n_rows as usize);
    let ids = slice::from_raw_parts(sem_ids, it * bc);
    let kind = active_simd_kind();
    let mut q_i8 = vec![0i8; d];
    let mut out = vec![0.0f32; bc];
    let mut checksum = 0.0f64;

    let started = std::time::Instant::now();
    for i in 0..it {
        let q_scale = quantize_row_i8(&queries[i * d..(i + 1) * d], &mut q_i8, 1e-12);
        score_candidates_i8_batch(
            &q_i8,
            q_scale,
            table,
            scales,
            d,
            &ids[i * bc..(i + 1) * bc],
            &mut out,
            kind,
        );
        checksum += out[0] as f64;
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !out_checksum.is_null() {
        *out_checksum = checksum;
    }
    elapsed_ms
}

/// Int8 dot product over `len` elements, or `0` for null pointers / `len == 0`.
///
/// # Safety
///
/// `a` and `b` must be null or readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn nayuta_dot_i8(a: *const i8, b: *const i8, len: u32) -> i32 {
    if a.is_null() || b.is_null() || len == 0 {
        return 0;
    }
    let sa = slice::from_raw_parts(a, len as usize);
    let sb = slice::from_raw_parts(b, len as usize);
    dot_i8(sa, sb, active_simd_kind())
}

/// Builds an owned engine from raw index / connection / semantic tables.
///
/// Returns a null pointer when the tables are inconsistent.
///
/// # Safety
///
/// Every non-null pointer must be readable for the count implied by its
/// neighbour argument: `reading_offsets` / `surface_offsets` for
/// `n_readings + 1` / `n_surfaces + 1` entries, the `entry_*` arrays for
/// `n_entries`, `conn_i16` for `conn_stride * conn_stride`, the `pos_*` arrays
/// for `n_pos`, the semantic tables for `sem_vocab * sem_dim` (rows / scales)
/// and the collocation tables for `n_colloc`. The returned engine must be
/// released with `nayuta_engine_free`.
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_create(
    // Index buffers
    reading_bytes: *const u8,
    reading_bytes_len: u32,
    reading_offsets: *const u32,
    n_readings: u32,
    bucket_counts: *const u32,
    entry_surface_id: *const u32,
    entry_left_id: *const i32,
    entry_right_id: *const i32,
    entry_word_cost: *const i32,
    entry_sem_id: *const i32,
    n_entries: u32,
    surface_bytes: *const u8,
    surface_bytes_len: u32,
    surface_offsets: *const u32,
    n_surfaces: u32,
    lemma_bytes: *const u8,
    lemma_bytes_len: u32,
    lemma_offsets: *const u32,
    max_reading_len: u32,
    // Connection matrix & POS arrays
    conn_i16: *const i16,
    conn_stride: u32,
    pos_weights: *const f32,
    pos_is_func: *const u8,
    pos_is_particle: *const u8,
    n_pos: u32,
    // Semantic tables (vocab == 0 omits semantics)
    sem_vocab: u32,
    sem_dim: u32,
    sem_max_k: u32,
    sem_int8_rows: *const i8,
    sem_int8_scales: *const f32,
    sem_float_rows: *const f32, // nullable
    sem_m_left: *const f32,     // nullable
    sem_m_left_k: u32,
    sem_m_right: *const f32,    // nullable
    sem_m_right_k: u32,
    // Collocation table (n_colloc == 0 omits collocation)
    colloc_keys: *const u64,
    colloc_scores_f16: *const u16,
    n_colloc: u32,
) -> *mut NayutaEngine {
    let r_bytes = if reading_bytes.is_null() { &[] } else { slice::from_raw_parts(reading_bytes, reading_bytes_len as usize) };
    let r_offs = slice::from_raw_parts(reading_offsets, (n_readings as usize) + 1);
    let b_counts = slice::from_raw_parts(bucket_counts, n_readings as usize);
    let e_sid = slice::from_raw_parts(entry_surface_id, n_entries as usize);
    let e_lid = slice::from_raw_parts(entry_left_id, n_entries as usize);
    let e_rid = slice::from_raw_parts(entry_right_id, n_entries as usize);
    let e_cost = slice::from_raw_parts(entry_word_cost, n_entries as usize);
    let e_sem = slice::from_raw_parts(entry_sem_id, n_entries as usize);
    let s_bytes = if surface_bytes.is_null() { &[] } else { slice::from_raw_parts(surface_bytes, surface_bytes_len as usize) };
    let s_offs = slice::from_raw_parts(surface_offsets, (n_surfaces as usize) + 1);

    let l_bytes = if lemma_bytes.is_null() || lemma_bytes_len == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(lemma_bytes, lemma_bytes_len as usize)
    };
    let l_offs = if lemma_offsets.is_null() || lemma_bytes_len == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(lemma_offsets, (n_surfaces as usize) + 1)
    };

    let Ok(index) = RustReadingIndex::from_packed(
        r_bytes,
        r_offs,
        b_counts,
        e_sid,
        e_lid,
        e_rid,
        e_cost,
        e_sem,
        s_bytes,
        s_offs,
        l_bytes,
        l_offs,
        max_reading_len as usize,
    ) else {
        return std::ptr::null_mut();
    };

    let stride = conn_stride as usize;
    let conn: Table<i16> = if conn_i16.is_null() || stride == 0 {
        Table::empty()
    } else {
        Table::owned(slice::from_raw_parts(conn_i16, stride * stride).to_vec())
    };

    let np = n_pos as usize;
    let pw: Table<f32> = if pos_weights.is_null() || np == 0 {
        Table::empty()
    } else {
        Table::owned(slice::from_raw_parts(pos_weights, np).to_vec())
    };
    let pf: Table<u8> = if pos_is_func.is_null() || np == 0 {
        Table::empty()
    } else {
        Table::owned(slice::from_raw_parts(pos_is_func, np).to_vec())
    };
    let pp: Table<u8> = if pos_is_particle.is_null() || np == 0 {
        Table::empty()
    } else {
        Table::owned(slice::from_raw_parts(pos_is_particle, np).to_vec())
    };

    let tables = if sem_vocab > 0 && sem_dim > 0 && !sem_int8_rows.is_null() && !sem_int8_scales.is_null() {
        let v = sem_vocab as usize;
        let d = sem_dim as usize;
        let mk_l = sem_m_left_k as usize;
        let mk_r = sem_m_right_k as usize;
        Some(SemanticTables {
            dim: d,
            vocab: v,
            max_k: (sem_max_k as usize).max(1),
            int8_rows: Table::owned(slice::from_raw_parts(sem_int8_rows, v * d).to_vec()),
            int8_scales: Table::owned(slice::from_raw_parts(sem_int8_scales, v).to_vec()),
            float_rows: if sem_float_rows.is_null() {
                None
            } else {
                Some(Table::owned(
                    slice::from_raw_parts(sem_float_rows, v * d).to_vec(),
                ))
            },
            m_left: if sem_m_left.is_null() || mk_l == 0 {
                None
            } else {
                Some(Table::owned(
                    slice::from_raw_parts(sem_m_left, mk_l * d * d).to_vec(),
                ))
            },
            m_right: if sem_m_right.is_null() || mk_r == 0 {
                None
            } else {
                Some(Table::owned(
                    slice::from_raw_parts(sem_m_right, mk_r * d * d).to_vec(),
                ))
            },
            m_left_k: mk_l,
            m_right_k: mk_r,
        })
    } else {
        None
    };

    let collocation = if n_colloc > 0 && !colloc_keys.is_null() && !colloc_scores_f16.is_null() {
        let nc = n_colloc as usize;
        Some(SparseCollocation::from_raw_f16(
            slice::from_raw_parts(colloc_keys, nc),
            slice::from_raw_parts(colloc_scores_f16, nc),
        ))
    } else {
        None
    };

    let engine = NayutaEngine {
        index,
        conn,
        conn_stride: stride,
        pos_weights: pw,
        pos_is_func: pf,
        pos_is_particle: pp,
        pos_is_pred: Table::empty(),
        tables,
        collocation,
        homophone_residual: None,
        simd: active_simd_kind(),
        left_context_surfaces: OnceLock::new(),
    };
    Box::into_raw(Box::new(engine))
}

/// Releases an engine obtained from [`nayuta_engine_create`].
///
/// # Safety
///
/// `engine` must be null or a live pointer returned by
/// [`nayuta_engine_create`], and must not be used or freed again afterwards.
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_free(engine: *mut NayutaEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Decodes one reading into the caller's `out_utf8` / `out_edges` buffers.
///
/// # Safety
///
/// `engine` must come from [`nayuta_engine_create`] and stay alive for the call.
/// `reading_utf8` / `boundaries_f32` / `params` must be readable for the lengths
/// given, `out_utf8` writable for `out_capacity` bytes, `out_edges` writable for
/// `max_edges` entries, and `out_result` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_decode(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    out_utf8: *mut u8,
    out_capacity: u32,
    out_edges: *mut CDecodeEdge,
    max_edges: u32,
    out_result: *mut CDecodeResult,
) -> i32 {
    nayuta_engine_decode_with_context(
        engine,
        reading_utf8,
        reading_len_bytes,
        boundaries_f32,
        n_boundaries,
        params,
        std::ptr::null(),
        std::ptr::null(),
        0,
        out_utf8,
        out_capacity,
        out_edges,
        max_edges,
        out_result,
    )
}

/// `nayuta_engine_decode` plus an optional left context and P0 boundary handoff.
///
/// `left_sem_ids` is `n_left` semantic ids (`-1` = unknown slot, kept in place so
/// the distance weights match the Python context build) and `left_is_func` is
/// `n_left` flags (`1` = functional POS). A null pointer or `n_left == 0`
/// decodes with an empty left semantic context, which is exactly
/// `nayuta_engine_decode`.
///
/// `left_right_id` is the Mozc `right_id` of the word that ends the left
/// context (`0` = BOS), and `seed_surface` / `seed_lemma` / `seed_particle` are
/// that word's surface, its dictionary form and the particle(s) between it and
/// `reading`, so a connection cost / collocation can span the boundary. Null
/// pointers and empty strings mean "no left context word".
///
/// # Safety
///
/// `engine` must come from `nayuta_engine_create` and stay alive for the call.
/// `reading_utf8` / `boundaries_f32` / `params` / `left_sem_ids` / `left_is_func`
/// / the seed strings must be readable for the lengths given, `out_utf8`
/// writable for `out_capacity` bytes, `out_edges` for `max_edges` entries, and
/// `out_result` must be writable. Passing null for the left context pointers is
/// allowed.
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_decode_p0(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    left_sem_ids: *const i32,
    left_is_func: *const u8,
    n_left: u32,
    left_right_id: u16,
    seed_surface: *const c_char,
    seed_lemma: *const c_char,
    seed_particle: *const c_char,
    out_utf8: *mut u8,
    out_capacity: u32,
    out_edges: *mut CDecodeEdge,
    max_edges: u32,
    out_result: *mut CDecodeResult,
) -> i32 {
    decode_impl(
        engine,
        reading_utf8,
        reading_len_bytes,
        boundaries_f32,
        n_boundaries,
        params,
        left_sem_ids,
        left_is_func,
        n_left,
        left_right_id,
        seed_surface,
        seed_lemma,
        seed_particle,
        out_utf8,
        out_capacity,
        out_edges,
        max_edges,
        out_result,
        std::ptr::null(),
        0,
    )
}

/// `nayuta_engine_decode_p0` plus the T3-2 per-character katakana probabilities.
///
/// `katakana_probs_f32` is `n_katakana` `f32` values (`P(char j is katakana)`,
/// one per character of `reading`) and drives
/// [`DecoderParams::katakana_prob_threshold`].  A null pointer or `n_katakana ==
/// 0` is exactly `nayuta_engine_decode_p0`, which keeps its own symbol and ABI
/// untouched.
///
/// # Safety
///
/// Same contract as [`nayuta_engine_decode_p0`], plus `katakana_probs_f32` must
/// be readable for `n_katakana` floats (null is allowed).
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_decode_tier3(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    left_sem_ids: *const i32,
    left_is_func: *const u8,
    n_left: u32,
    left_right_id: u16,
    seed_surface: *const c_char,
    seed_lemma: *const c_char,
    seed_particle: *const c_char,
    out_utf8: *mut u8,
    out_capacity: u32,
    out_edges: *mut CDecodeEdge,
    max_edges: u32,
    out_result: *mut CDecodeResult,
    katakana_probs_f32: *const f32,
    n_katakana: u32,
) -> i32 {
    decode_impl(
        engine,
        reading_utf8,
        reading_len_bytes,
        boundaries_f32,
        n_boundaries,
        params,
        left_sem_ids,
        left_is_func,
        n_left,
        left_right_id,
        seed_surface,
        seed_lemma,
        seed_particle,
        out_utf8,
        out_capacity,
        out_edges,
        max_edges,
        out_result,
        katakana_probs_f32,
        n_katakana,
    )
}

/// One entry of an n-best list returned by `nayuta_engine_decode_tier3_nbest`.
///
/// `edge_offset` / `text_offset` are absolute indices into the caller's
/// `out_edges` and `out_utf8` buffers, so every path can be recovered without a
/// second copy.  The score columns mirror [`CDecodeResult`] for that path.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CDecodePath {
    pub edge_offset: u32,
    pub text_offset: u32,
    pub text_len: u32,
    pub n_path_edges: u32,
    pub total_score: f64,
    pub base_score: f64,
    pub semantic_score: f64,
    pub colloc_score: f64,
    pub n_collocation_pairs: u32,
}

/// Borrowed view of the inputs every `decode*` entry point shares.
struct CallArgs<'a> {
    engine: &'a NayutaEngine,
    reading: &'a str,
    bounds: &'a [f32],
    left_ids: &'a [i32],
    left_func: Vec<bool>,
    left_right_id: u16,
    seed_surface: &'a str,
    seed_lemma: &'a str,
    seed_particle: &'a str,
    katakana: &'a [f32],
    params: DecoderParams,
}

impl<'a> CallArgs<'a> {
    /// The left context these arguments describe (semantic window + handoff).
    fn left(&self) -> LeftContextInput<'_> {
        LeftContextInput {
            hist_ids: self.left_ids,
            hist_func: &self.left_func,
            seed_right_id: self.left_right_id,
            seed_surface: self.seed_surface,
            seed_lemma: self.seed_lemma,
            seed_particle: self.seed_particle,
        }
    }
}

/// Parse the shared half of every `decode*` argument list.
///
/// # Safety
///
/// Every pointer must be null or readable for the length given, exactly as
/// documented on [`nayuta_engine_decode_p0`].
#[allow(clippy::too_many_arguments)]
unsafe fn parse_call<'a>(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    left_sem_ids: *const i32,
    left_is_func: *const u8,
    n_left: u32,
    left_right_id: u16,
    seed_surface: *const c_char,
    seed_lemma: *const c_char,
    seed_particle: *const c_char,
    katakana_probs_f32: *const f32,
    n_katakana: u32,
) -> Result<CallArgs<'a>, i32> {
    if engine.is_null() || reading_utf8.is_null() || params.is_null() {
        return Err(-1);
    }
    let r_slice = slice::from_raw_parts(reading_utf8, reading_len_bytes as usize);
    let Ok(reading) = std::str::from_utf8(r_slice) else {
        return Err(-2);
    };
    let bounds = if boundaries_f32.is_null() || n_boundaries == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(boundaries_f32, n_boundaries as usize)
    };
    let n_ctx = if left_sem_ids.is_null() { 0 } else { n_left as usize };
    let left_ids: &[i32] = if n_ctx == 0 {
        &[]
    } else {
        slice::from_raw_parts(left_sem_ids, n_ctx)
    };
    let left_func: Vec<bool> = if n_ctx == 0 || left_is_func.is_null() {
        vec![false; n_ctx]
    } else {
        slice::from_raw_parts(left_is_func, n_ctx)
            .iter()
            .map(|&flag| flag != 0)
            .collect()
    };
    let katakana: &[f32] = if katakana_probs_f32.is_null() || n_katakana == 0 {
        &[]
    } else {
        slice::from_raw_parts(katakana_probs_f32, n_katakana as usize)
    };
    Ok(CallArgs {
        engine: &*engine,
        reading,
        bounds,
        left_ids,
        left_func,
        left_right_id,
        seed_surface: read_c_str(seed_surface),
        seed_lemma: read_c_str(seed_lemma),
        seed_particle: read_c_str(seed_particle),
        katakana,
        params: DecoderParams::from(&*params),
    })
}

/// Write a decoded path's edges into `dst`, returning how many were written.
///
/// # Safety
///
/// `dst` must be null or writable for `max` entries.
unsafe fn write_edges(dst: *mut CDecodeEdge, max: u32, path: &[DecodedEdgeInfo]) -> usize {
    let write = path.len().min(max as usize);
    if !dst.is_null() && write > 0 {
        let edges = slice::from_raw_parts_mut(dst, write);
        for (slot, src) in edges.iter_mut().zip(path.iter().take(write)) {
            *slot = CDecodeEdge {
                start: src.start as u32,
                end: src.end as u32,
                surface_id: src.surface_id,
                word_cost: src.word_cost,
                sem_id: src.sem_id,
                left_id: src.left_id,
                right_id: src.right_id,
                unknown: if src.unknown { 1 } else { 0 },
            };
        }
    }
    write
}

/// The aggregate columns of one [`DecodeOutput`].
fn result_of(out: &DecodeOutput) -> CDecodeResult {
    CDecodeResult {
        text_len: out.text.len() as u32,
        n_path_edges: out.path.len() as u32,
        total_score: out.total_score,
        base_score: out.base_score,
        semantic_score: out.semantic_score,
        colloc_score: out.colloc_score,
        latency_ms: out.latency_ms,
        n_edges: out.n_edges as u32,
        n_hypotheses: out.n_hypotheses as u32,
        n_collocation_pairs: out.n_collocation_pairs as u32,
    }
}

/// Shared body of the `p0` / `tier3` entry points.
#[allow(clippy::too_many_arguments)]
unsafe fn decode_impl(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    left_sem_ids: *const i32,
    left_is_func: *const u8,
    n_left: u32,
    left_right_id: u16,
    seed_surface: *const c_char,
    seed_lemma: *const c_char,
    seed_particle: *const c_char,
    out_utf8: *mut u8,
    out_capacity: u32,
    out_edges: *mut CDecodeEdge,
    max_edges: u32,
    out_result: *mut CDecodeResult,
    katakana_probs_f32: *const f32,
    n_katakana: u32,
) -> i32 {
    if out_result.is_null() {
        return -1;
    }
    let call = match parse_call(
        engine,
        reading_utf8,
        reading_len_bytes,
        boundaries_f32,
        n_boundaries,
        params,
        left_sem_ids,
        left_is_func,
        n_left,
        left_right_id,
        seed_surface,
        seed_lemma,
        seed_particle,
        katakana_probs_f32,
        n_katakana,
    ) {
        Ok(call) => call,
        Err(code) => return code,
    };
    let out = call.engine.decode_with_katakana(
        call.reading,
        call.bounds,
        call.katakana,
        &call.params,
        &call.left(),
    );
    let out_bytes = out.text.as_bytes();
    let write_len = out_bytes.len().min(out_capacity as usize);
    if !out_utf8.is_null() && write_len > 0 {
        std::ptr::copy_nonoverlapping(out_bytes.as_ptr(), out_utf8, write_len);
    }
    write_edges(out_edges, max_edges, &out.path);
    *out_result = result_of(&out);
    0
}

/// `nayuta_engine_decode_tier3` plus the N-best paths the search already held.
///
/// Up to `max_paths` distinct surfaces are written: path `p` owns
/// `out_edges[paths[p].edge_offset .. + n_path_edges]` and
/// `out_utf8[paths[p].text_offset .. + text_len]`.  `paths[0]` is byte-identical
/// to what `nayuta_engine_decode_tier3` returns, and `*out_result` carries that
/// same Top-1 summary.  `*out_n_paths` receives the number of paths written.
///
/// A path that does not fit the buffers left is dropped together with every path
/// after it (never truncated), so the caller always receives whole UTF-8 texts;
/// size `out_utf8` from the reading and `out_edges` from `len(reading) + 8` times
/// `max_paths` to keep every path.
///
/// # Safety
///
/// Same contract as [`nayuta_engine_decode_p0`], plus `out_paths` must be
/// writable for `max_paths` entries and `out_n_paths` writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nayuta_engine_decode_tier3_nbest(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    left_sem_ids: *const i32,
    left_is_func: *const u8,
    n_left: u32,
    left_right_id: u16,
    seed_surface: *const c_char,
    seed_lemma: *const c_char,
    seed_particle: *const c_char,
    out_utf8: *mut u8,
    out_capacity: u32,
    out_edges: *mut CDecodeEdge,
    max_edges: u32,
    out_paths: *mut CDecodePath,
    max_paths: u32,
    out_result: *mut CDecodeResult,
    out_n_paths: *mut u32,
    katakana_probs_f32: *const f32,
    n_katakana: u32,
) -> i32 {
    if out_result.is_null() || out_n_paths.is_null() || out_paths.is_null() {
        return -1;
    }
    *out_n_paths = 0;
    let call = match parse_call(
        engine,
        reading_utf8,
        reading_len_bytes,
        boundaries_f32,
        n_boundaries,
        params,
        left_sem_ids,
        left_is_func,
        n_left,
        left_right_id,
        seed_surface,
        seed_lemma,
        seed_particle,
        katakana_probs_f32,
        n_katakana,
    ) {
        Ok(call) => call,
        Err(code) => return code,
    };
    let paths = call.engine.decode_with_katakana_nbest(
        call.reading,
        call.bounds,
        call.katakana,
        &call.params,
        &call.left(),
        max_paths.max(1) as usize,
    );
    // `decode_with_katakana_nbest` always reports at least one path.
    *out_result = result_of(&paths[0]);

    let slots = slice::from_raw_parts_mut(out_paths, max_paths as usize);
    let mut text_cursor = 0u32;
    let mut edge_cursor = 0usize;
    let mut written = 0u32;
    for out in &paths {
        let bytes = out.text.as_bytes();
        let text_len = bytes.len() as u32;
        let n_path_edges = out.path.len();
        if written as usize >= slots.len()
            || text_cursor as usize + bytes.len() > out_capacity as usize
            || edge_cursor + n_path_edges > max_edges as usize
        {
            break;
        }
        if !out_utf8.is_null() && !bytes.is_empty() {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                out_utf8.add(text_cursor as usize),
                bytes.len(),
            );
        }
        write_edges(
            if out_edges.is_null() {
                std::ptr::null_mut()
            } else {
                out_edges.add(edge_cursor)
            },
            (max_edges as usize - edge_cursor) as u32,
            &out.path,
        );
        slots[written as usize] = CDecodePath {
            edge_offset: edge_cursor as u32,
            text_offset: text_cursor,
            text_len,
            n_path_edges: n_path_edges as u32,
            total_score: out.total_score,
            base_score: out.base_score,
            semantic_score: out.semantic_score,
            colloc_score: out.colloc_score,
            n_collocation_pairs: out.n_collocation_pairs as u32,
        };
        text_cursor += text_len;
        edge_cursor += n_path_edges;
        written += 1;
    }
    *out_n_paths = written;
    0
}

/// `nayuta_engine_decode_p0` without the boundary handoff.
///
/// Kept as its own symbol so callers that only pass a semantic left context
/// (the Phase B parity path) never have to build the P0 seed arguments.
///
/// # Safety
///
/// Same contract as [`nayuta_engine_decode_p0`].
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_decode_with_context(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    boundaries_f32: *const f32,
    n_boundaries: u32,
    params: *const CDecodeParams,
    left_sem_ids: *const i32,
    left_is_func: *const u8,
    n_left: u32,
    out_utf8: *mut u8,
    out_capacity: u32,
    out_edges: *mut CDecodeEdge,
    max_edges: u32,
    out_result: *mut CDecodeResult,
) -> i32 {
    nayuta_engine_decode_p0(
        engine,
        reading_utf8,
        reading_len_bytes,
        boundaries_f32,
        n_boundaries,
        params,
        left_sem_ids,
        left_is_func,
        n_left,
        0,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        out_utf8,
        out_capacity,
        out_edges,
        max_edges,
        out_result,
    )
}

/// Attach per-entry orthographic variant group ids to an existing engine.
///
/// `len` must equal the number of entries packed into `RustReadingIndex`.
///
/// # Safety
///
/// `engine` must be a valid handle returned by `nayuta_engine_create` and
/// `groups` must be readable for `len` `i32` values.
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_set_ortho_groups(
    engine: *mut NayutaEngine,
    groups: *const i32,
    len: u32,
) -> i32 {
    if engine.is_null() || (len > 0 && groups.is_null()) {
        return -1;
    }
    let eng = &mut *engine;
    let slice = if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(groups, len as usize)
    };
    if eng.index.set_ortho_groups(slice).is_err() {
        return -2;
    }
    0
}

/// Attach the per-POS predicate flags used by `case_slot_collocation`.
///
/// `flags[i] != 0` marks the POS id `i` as a 用言 (`動詞`/`形容詞`/`形状詞`) that
/// closes its clause and spends the pending case slots. `len` is the same
/// `n_pos` the engine was created with; `len == 0` clears the map, which makes
/// the decoder treat every content word as a potential predicate.
///
/// Kept as its own symbol so `nayuta_engine_create` keeps its ABI and callers
/// that never enable case slots pay nothing.
///
/// # Safety
///
/// `engine` must be a valid handle returned by `nayuta_engine_create` and
/// `flags` must be readable for `len` `u8` values (null is allowed when
/// `len == 0`).
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_set_pred_pos(
    engine: *mut NayutaEngine,
    flags: *const u8,
    len: u32,
) -> i32 {
    if engine.is_null() || (len > 0 && flags.is_null()) {
        return -1;
    }
    let eng = &mut *engine;
    eng.pos_is_pred = if len == 0 {
        Table::empty()
    } else {
        Table::owned(slice::from_raw_parts(flags, len as usize).to_vec())
    };
    0
}

/// Attach the T3-1 homophone residual table to an existing engine.
///
/// `w1` is `(hidden_dim, 2 * sem_dim)`, `w2` is `(res_dim, hidden_dim)`,
/// `entry_q` is `(vocab, res_dim)` int8, and `entry_scales_f16` /
/// `entry_bias_f16` are the `vocab` float16 **bit patterns** of the per-entry
/// dequantization scale and bias.  The float16 scales are what keeps the table
/// inside the `<= 8.5 MiB` budget at `V = 300_000`, so the caller passes raw
/// `u16` rows (`np.float16(...).view(np.uint16)`).
///
/// `zero_context_invariant != 0` gates the residual to exactly `0.0` when both
/// context halves are zero, which is what makes Mozc's rank order survive
/// `v_ctx = 0` bit for bit.
///
/// Kept as its own symbol so `nayuta_engine_create` keeps its ABI untouched.
/// Returns `0` on success and `-1` on invalid arguments (null engine, empty
/// dimensions, null buffers).
///
/// # Safety
///
/// `engine` must be a valid handle returned by `nayuta_engine_create`, and every
/// pointer must be readable for the length its dimension implies.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nayuta_engine_set_homophone_residual(
    engine: *mut NayutaEngine,
    sem_dim: u32,
    hidden_dim: u32,
    res_dim: u32,
    max_delta: f64,
    zero_context_invariant: u8,
    vocab: u32,
    w1: *const f32,
    b1: *const f32,
    w2: *const f32,
    b2: *const f32,
    entry_q: *const i8,
    entry_scales_f16: *const u16,
    entry_bias_f16: *const u16,
) -> i32 {
    if engine.is_null()
        || sem_dim == 0
        || hidden_dim == 0
        || res_dim == 0
        || vocab == 0
        || w1.is_null()
        || b1.is_null()
        || w2.is_null()
        || b2.is_null()
        || entry_q.is_null()
        || entry_scales_f16.is_null()
        || entry_bias_f16.is_null()
    {
        return -1;
    }
    let sd = sem_dim as usize;
    let hd = hidden_dim as usize;
    let rd = res_dim as usize;
    let n = vocab as usize;
    let eng = &mut *engine;
    eng.homophone_residual = Some(HomophoneResidualTable {
        sem_dim: sd,
        hidden_dim: hd,
        res_dim: rd,
        vocab: n,
        max_delta: if max_delta.is_finite() { max_delta } else { 0.0 },
        zero_context_invariant: zero_context_invariant != 0,
        w1: Table::owned(slice::from_raw_parts(w1, hd * 2 * sd).to_vec()),
        b1: Table::owned(slice::from_raw_parts(b1, hd).to_vec()),
        w2: Table::owned(slice::from_raw_parts(w2, rd * hd).to_vec()),
        b2: Table::owned(slice::from_raw_parts(b2, rd).to_vec()),
        entry_q: Table::owned(slice::from_raw_parts(entry_q, n * rd).to_vec()),
        entry_scales_f16: Table::owned(
            slice::from_raw_parts(entry_scales_f16, n).to_vec(),
        ),
        entry_bias_f16: Table::owned(slice::from_raw_parts(entry_bias_f16, n).to_vec()),
    });
    0
}

// --------------------------------------------------------------------------- #
// NV2B バンドル経路
// --------------------------------------------------------------------------- #

/// `CDecodeParams` のフィールド数。 `decode_profile` セクションはこの数だけ
/// `f64` を並べたもの（Python 側は `_CDecodeParams._fields_` の順で書き出す）。
pub const PROFILE_COUNT: usize = 48;

/// `decode_profile`（`f64` の配列）から `CDecodeParams` を復元する。
///
/// `decode_profile` は Android の JNI 層が使う「バンドルに同梱した動作点」で、
/// 並びは [`CDecodeParams`] のフィールド宣言順そのもの。 値は小さい整数と
/// `f64` の両方を表現できるようすべて `f64` で持つ。
pub fn cdparams_from_profile(values: &[f64]) -> Option<CDecodeParams> {
    if values.len() < PROFILE_COUNT {
        return None;
    }
    let u8_at = |i: usize| values[i].clamp(0.0, 255.0) as u8;
    let u16_at = |i: usize| values[i].clamp(0.0, 65535.0) as u16;
    let u32_at = |i: usize| values[i].clamp(0.0, u32::MAX as f64) as u32;
    let i32_at = |i: usize| {
        values[i].clamp(i32::MIN as f64, i32::MAX as f64) as i32
    };
    Some(CDecodeParams {
        beam_size: u32_at(0).max(1),
        max_reading_len: u32_at(1),
        context_k: u32_at(2),
        two_pass_top_paths: u32_at(3),
        unknown_cost: i32_at(4),
        table_mode: u8_at(5),
        use_boundary: u8_at(6),
        use_collocation: u8_at(7),
        two_pass: u8_at(8),
        use_confidence_gating: u8_at(9),
        char_length_scaling: u8_at(10),
        apply_pos_weight: u8_at(11),
        distance_decay: u8_at(12),
        mozc_scale: values[13],
        word_cost_scale: values[14],
        word_cost_transform: u8_at(15),
        span_cost_saturate: values[16],
        span_cost_deadband: values[17],
        boundary_weight: values[18],
        semantic_scale: values[19],
        colloc_scale: values[20],
        conf_tau: values[21],
        prior_grace: values[22],
        prior_decay: values[23],
        sem_nonneg: u8_at(24),
        len_scale_mode: u8_at(25),
        punct_hard_boundary: u8_at(26),
        katakana_noun_id: u16_at(27),
        katakana_t13n_cost: i32_at(28),
        numeral_t13n_cost: i32_at(29),
        numeral_noun_id: u16_at(30),
        single_char_cost_floor: i32_at(31),
        protect_unindexed_margin: values[32],
        dominant_mozc_margin: values[33],
        colloc_transform: u8_at(34),
        colloc_cap: values[35],
        tail_pred_weight: values[36],
        far_right_weight: values[37],
        content_right_window: u8_at(38),
        tie_orthographic_variants: u8_at(39),
        left_zero_sem_boost: values[40],
        pass2_reselect_pos0: u8_at(41),
        pass2_reselect_all: u8_at(42),
        sem_nonneg_mode: u8_at(43),
        case_slot_collocation: u8_at(44),
        homophone_residual_scale: values[45],
        katakana_prob_threshold: values[46],
        katakana_prob_bonus: values[47],
    })
}

/// [`cdparams_from_profile`] の逆変換（テストと Rust 側での書き出し用）。
pub fn cdparams_to_profile(params: &CDecodeParams) -> Vec<f64> {
    vec![
        params.beam_size as f64,
        params.max_reading_len as f64,
        params.context_k as f64,
        params.two_pass_top_paths as f64,
        params.unknown_cost as f64,
        params.table_mode as f64,
        params.use_boundary as f64,
        params.use_collocation as f64,
        params.two_pass as f64,
        params.use_confidence_gating as f64,
        params.char_length_scaling as f64,
        params.apply_pos_weight as f64,
        params.distance_decay as f64,
        params.mozc_scale,
        params.word_cost_scale,
        params.word_cost_transform as f64,
        params.span_cost_saturate,
        params.span_cost_deadband,
        params.boundary_weight,
        params.semantic_scale,
        params.colloc_scale,
        params.conf_tau,
        params.prior_grace,
        params.prior_decay,
        params.sem_nonneg as f64,
        params.len_scale_mode as f64,
        params.punct_hard_boundary as f64,
        params.katakana_noun_id as f64,
        params.katakana_t13n_cost as f64,
        params.numeral_t13n_cost as f64,
        params.numeral_noun_id as f64,
        params.single_char_cost_floor as f64,
        params.protect_unindexed_margin,
        params.dominant_mozc_margin,
        params.colloc_transform as f64,
        params.colloc_cap,
        params.tail_pred_weight,
        params.far_right_weight,
        params.content_right_window as f64,
        params.tie_orthographic_variants as f64,
        params.left_zero_sem_boost,
        params.pass2_reselect_pos0 as f64,
        params.pass2_reselect_all as f64,
        params.sem_nonneg_mode as f64,
        params.case_slot_collocation as f64,
        params.homophone_residual_scale,
        params.katakana_prob_threshold,
        params.katakana_prob_bonus,
    ]
}

/// バンドルの `decode_profile` セクションを `f64` の並びとして読み出す。
///
/// セクションが無い、または 8 バイト境界が崩れている場合は空ベクタを返す
/// （呼び出し側は [`DecoderParams::default`] へ落ちる）。
pub fn profile_from_bundle(bundle: &Bundle) -> Vec<f64> {
    let Ok(bytes) = bundle.raw_section("decode_profile") else {
        return Vec::new();
    };
    if bytes.len() % 8 != 0 {
        return Vec::new();
    }
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect()
}

/// `NV2B` バンドルを開いてゼロコピーエンジンを作る。
///
/// 成功時は `*out_engine` にハンドルを書き `0` を返す。 失敗時は
/// `*out_engine = null` にして負の値を返す（`-1` 引数不正 / `-2` ファイルを
/// 開けない / `-3` 形式が不正）。
///
/// # Safety
///
/// `path_utf8` は NUL 終端の UTF-8 文字列、`out_engine` は書き込み可能な
/// `*mut *mut NayutaEngine` でなければならない。
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_open_bundle(
    path_utf8: *const c_char,
    out_engine: *mut *mut NayutaEngine,
) -> i32 {
    if path_utf8.is_null() || out_engine.is_null() {
        return -1;
    }
    *out_engine = std::ptr::null_mut();
    let Ok(path) = CStr::from_ptr(path_utf8).to_str() else {
        return -1;
    };
    let bundle = match Bundle::open_path(path) {
        Ok(bundle) => bundle,
        Err(_) => return -2,
    };
    match NayutaEngine::from_bundle(&bundle) {
        Ok(engine) => {
            *out_engine = Box::into_raw(Box::new(engine));
            0
        }
        Err(_) => -3,
    }
}

/// `fd` の `[offset, offset + length)` を `mmap` してゼロコピーエンジンを作る。
///
/// Android の `AssetManager.openFd()` が返す `(fd, startOffset, length)` を
/// そのまま渡せる（`offset` はページ境界でなくてよい）。 戻り値は
/// [`nayuta_engine_open_bundle`] と同じ。
///
/// # Safety
///
/// `fd` は読み取り可能なオープン済みファイル記述子、`out_engine` は
/// 書き込み可能な `*mut *mut NayutaEngine` でなければならない。
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_open_bundle_fd(
    fd: i32,
    offset: u64,
    length: u64,
    out_engine: *mut *mut NayutaEngine,
) -> i32 {
    if fd < 0 || out_engine.is_null() || length == 0 {
        if !out_engine.is_null() {
            *out_engine = std::ptr::null_mut();
        }
        return -1;
    }
    *out_engine = std::ptr::null_mut();
    let bundle = match Bundle::open_fd(fd, offset, length) {
        Ok(bundle) => bundle,
        Err(_) => return -2,
    };
    match NayutaEngine::from_bundle(&bundle) {
        Ok(engine) => {
            *out_engine = Box::into_raw(Box::new(engine));
            0
        }
        Err(_) => -3,
    }
}

/// `reading` の Mozc 候補表記を `(word_cost, surface)` 昇順で書き出す。
///
/// `out_utf8` に表記の UTF-8 を連結し、`out_offsets[i]` / `out_lens[i]` /
/// `out_costs[i]` にそれぞれの開始バイト・長さ・`word_cost` を書く。
/// `*out_n_cands` には書き出した件数を入れる。 バッファが足りないときは
/// `*out_n_cands = 0` にして `-2` を返す。
///
/// # Safety
///
/// `engine` は有効なハンドル、`reading_utf8` は `reading_len_bytes` バイト
/// 読める（null 可は長さ 0 のときのみ）、出力ポインタはそれぞれ
/// `max_cands` 要素以上書ける必要がある。
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_candidates_for(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    max_cands: u32,
    out_utf8: *mut u8,
    out_cap: u32,
    out_offsets: *mut u32,
    out_lens: *mut u32,
    out_costs: *mut i32,
    out_n_cands: *mut u32,
) -> i32 {
    if engine.is_null() || out_n_cands.is_null() {
        return -1;
    }
    *out_n_cands = 0;
    if reading_utf8.is_null() || reading_len_bytes == 0 || max_cands == 0 {
        return 0;
    }
    if out_utf8.is_null()
        || out_offsets.is_null()
        || out_lens.is_null()
        || out_costs.is_null()
    {
        return -1;
    }
    let reading_bytes = slice::from_raw_parts(reading_utf8, reading_len_bytes as usize);
    let Ok(reading) = std::str::from_utf8(reading_bytes) else {
        return -1;
    };
    let candidates = (*engine).candidates_for(reading, max_cands as usize);
    let offsets = slice::from_raw_parts_mut(out_offsets, max_cands as usize);
    let lens = slice::from_raw_parts_mut(out_lens, max_cands as usize);
    let costs = slice::from_raw_parts_mut(out_costs, max_cands as usize);
    let mut cursor = 0usize;
    let mut written = 0u32;
    for (surface, cost) in &candidates {
        let bytes = surface.as_bytes();
        if cursor + bytes.len() > out_cap as usize {
            *out_n_cands = 0;
            return -2;
        }
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            out_utf8.add(cursor),
            bytes.len(),
        );
        offsets[written as usize] = cursor as u32;
        lens[written as usize] = bytes.len() as u32;
        costs[written as usize] = *cost;
        cursor += bytes.len();
        written += 1;
    }
    *out_n_cands = written;
    0
}

/// `reading` の Mozc バケットに `surface` があるかを `1` / `0` で返す。
///
/// Android の `shouldAutoLearnUserWord` が使う（Mozc 既知語を学習語と誤認しない
/// ための判定）。 引数不正は負の値。
///
/// # Safety
///
/// `engine` は有効なハンドルで、両ポインタはそれぞれの長さだけ読めること。
#[no_mangle]
pub unsafe extern "C" fn nayuta_engine_contains_pair(
    engine: *const NayutaEngine,
    reading_utf8: *const u8,
    reading_len_bytes: u32,
    surface_utf8: *const u8,
    surface_len_bytes: u32,
) -> i32 {
    if engine.is_null() || reading_utf8.is_null() || surface_utf8.is_null() {
        return -1;
    }
    let Ok(reading) = std::str::from_utf8(slice::from_raw_parts(
        reading_utf8,
        reading_len_bytes as usize,
    )) else {
        return -1;
    };
    let Ok(surface) = std::str::from_utf8(slice::from_raw_parts(
        surface_utf8,
        surface_len_bytes as usize,
    )) else {
        return -1;
    };
    i32::from((*engine).contains_pair(reading, surface))
}

#[cfg(test)]
mod profile_tests {
    use super::*;

    /// 全フィールドに固有の値を入れて、往復で 1 つも壊れないことを確かめる。
    #[test]
    fn test_profile_round_trip() {
        let params = CDecodeParams {
            beam_size: 16,
            max_reading_len: 12,
            context_k: 4,
            two_pass_top_paths: 4,
            unknown_cost: -9000,
            table_mode: 2,
            use_boundary: 1,
            use_collocation: 1,
            two_pass: 1,
            use_confidence_gating: 1,
            char_length_scaling: 1,
            apply_pos_weight: 1,
            distance_decay: 1,
            mozc_scale: 1.25,
            word_cost_scale: 0.75,
            word_cost_transform: 1,
            span_cost_saturate: 12000.0,
            span_cost_deadband: 250.0,
            boundary_weight: 400.0,
            semantic_scale: 1350.0,
            colloc_scale: 1325.0,
            conf_tau: 0.4,
            prior_grace: 600.0,
            prior_decay: 800.0,
            sem_nonneg: 1,
            len_scale_mode: 1,
            punct_hard_boundary: 1,
            katakana_noun_id: 1851,
            katakana_t13n_cost: 6500,
            numeral_t13n_cost: 3500,
            numeral_noun_id: 1850,
            single_char_cost_floor: 1200,
            protect_unindexed_margin: 400.0,
            dominant_mozc_margin: 0.0,
            colloc_transform: 1,
            colloc_cap: 3000.0,
            tail_pred_weight: 0.25,
            far_right_weight: 0.5,
            content_right_window: 1,
            tie_orthographic_variants: 1,
            left_zero_sem_boost: 1.0,
            pass2_reselect_pos0: 1,
            pass2_reselect_all: 0,
            sem_nonneg_mode: 2,
            case_slot_collocation: 1,
            homophone_residual_scale: 0.18,
            katakana_prob_threshold: 0.88,
            katakana_prob_bonus: 800.0,
        };
        let values = cdparams_to_profile(&params);
        assert_eq!(values.len(), PROFILE_COUNT);
        let restored = cdparams_from_profile(&values).expect("profile");
        assert_eq!(cdparams_to_profile(&restored), values);
        assert_eq!(restored.beam_size, 16);
        assert_eq!(restored.semantic_scale, 1350.0);
        assert_eq!(restored.homophone_residual_scale, 0.18);
        assert_eq!(restored.katakana_prob_bonus, 800.0);
        assert!(cdparams_from_profile(&values[..PROFILE_COUNT - 1]).is_none());
    }
}
