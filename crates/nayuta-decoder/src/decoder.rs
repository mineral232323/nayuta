//! Core Rust Mozc soft-lattice + Int8 SIMD + collocation + 2-pass decoder.

use std::hash::Hasher;
use std::sync::OnceLock;

use crate::bundle::{param, Bundle, BundleError, Table};
use crate::colloc::SparseCollocation;
use crate::index::RustReadingIndex;
use crate::overlay::DecodeOverlay;
use crate::simd::{
    active_simd_kind, dot_i8, quantize_row_i8, score_candidates_i8_batch, SimdKind,
};

const BOS_RIGHT_ID: u16 = 0;
const EOS_LEFT_ID: u16 = 0;
const LOG_EPS: f64 = 1e-6;
const FUNCTIONAL_WEIGHT: f32 = 0.2;

/// Surface id of the OOV single-character fallback edge.
const OOV_SURFACE_ID: i32 = -1;
/// Surface id of a lattice edge synthesized by T13N (katakana echo); the
/// surface itself lives on the edge (`LatticeEdge::synth_surface`).
const SYNTH_SURFACE_ID: i32 = -2;

/// Characters that end a clause hard when `punct_hard_boundary` is on.
#[inline]
fn is_punct_char(ch: char) -> bool {
    matches!(
        ch,
        '、' | '。'
            | '，'
            | '．'
            | '（'
            | '）'
            | '「'
            | '」'
            | '『'
            | '』'
            | '・'
            | ','
            | '.'
            | '('
            | ')'
            | ' '
            | '　'
    )
}

/// Katakana echo of `reading`: hiragana block shifted by 0x60, `ー` preserved.
fn hira_to_kata(reading: &str) -> String {
    reading
        .chars()
        .map(|ch| match ch {
            '\u{3041}'..='\u{3096}' => char::from_u32(ch as u32 + 0x60).unwrap_or(ch),
            _ => ch,
        })
        .collect()
}

/// Hiragana numeral readings and the value each one contributes.
///
/// Digits (`いち` .. `く`) are the mantissas; `じゅう` / `ひゃく` / `せん` are the
/// in-section multipliers and `まん` starts a new section.
const NUMERAL_TOKENS: &[(&str, u64)] = &[
    ("れい", 0),
    ("ぜろ", 0),
    ("いち", 1),
    ("に", 2),
    ("さん", 3),
    ("よん", 4),
    ("し", 4),
    ("ご", 5),
    ("ろく", 6),
    ("なな", 7),
    ("しち", 7),
    ("はち", 8),
    ("きゅう", 9),
    ("く", 9),
    ("じゅう", 10),
    ("じゅっ", 10),
    ("ひゃく", 100),
    ("びゃく", 100),
    ("ぴゃく", 100),
    ("ろっぴゃく", 600),
    ("はっぴゃく", 800),
    ("せん", 1000),
    ("さんぜん", 3000),
    ("まん", 10000),
];

/// Particles that may follow a Japanese numeral (single-char checks).
const NUMERAL_PARTICLE_FOLLOWERS: &str = "はがをにのでともやかへねよぞさ";

/// Counter and unit prefixes that may follow a Japanese numeral.
///
/// Checked as string prefixes (`rest.starts_with(...)`) rather than single
/// characters, so the `ん` in `ねん` never lets `いちれいれいれいに` (10002)
/// swallow the `に` out of `にん` (`1000人の` -> `10002ンの`).
const NUMERAL_COUNTER_FOLLOWERS: &[&str] = &[
    "ねん", "がつ", "にち", "じ", "ふん", "ぷん", "びょう", "かい", "がい",
    "こ", "けん", "にん", "まい", "だい", "えん", "さい", "ばん", "ほん",
    "ぼん", "ぽん", "はい", "さつ", "ひき", "とう", "わ", "そく", "わり",
    "ど", "ばい", "じょう", "めん", "りょう", "せき", "てん", "つ", "め",
    "きろ", "しゅう", "せいき", "ぱー", "ぐらむ", "めーとる", "たーん",
    "ごう", "かげつ", "しゅうかん", "さいちゅう", "．", ".",
];

#[inline]
fn is_counter_follower(rest: &str) -> bool {
    NUMERAL_COUNTER_FOLLOWERS
        .iter()
        .any(|prefix| rest.starts_with(prefix))
}

#[inline]
fn is_numeral_follower(rest: &str) -> bool {
    match rest.chars().next() {
        None => true,
        Some(ch) => NUMERAL_PARTICLE_FOLLOWERS.contains(ch) || is_counter_follower(rest),
    }
}

/// Two-digit sequential reading (`いちれい` -> 10, `ななれい` -> 70) allowed
/// only immediately before a strict counter/unit, avoiding 2-kana words.
pub fn digit_pair_value(reading: &str) -> Option<u64> {
    if matches!(
        reading,
        "にし" | "くに" | "しご" | "にい" | "しい" | "くし" | "にに" | "にしち" | "ごご"
    ) {
        return None;
    }
    let tokens = tokenize_numeral_tokens(reading)?;
    if tokens.len() == 2 && tokens[0] >= 1 && tokens[0] <= 9 && tokens[1] <= 9 {
        return Some(tokens[0] * 10 + tokens[1]);
    }
    None
}

/// Kanji numerals, so a synthesized digit span can tell the number it replaces
/// (`十五`) from an ordinary word read the same way (`戦後`).
const KANJI_NUMERALS: &str = "〇零一二三四五六七八九十百千万億兆";

/// Whether `surface` is written with kanji numerals only (`十五`, `三`).
fn is_kanji_numeral_surface(surface: &str) -> bool {
    !surface.is_empty() && surface.chars().all(|ch| KANJI_NUMERALS.contains(ch))
}

/// The integer a hiragana numeral reading denotes, or `None` when the reading
/// is not a single well-formed numeral (`さんじゅう` -> 30, `にせんご` -> 2005).
///
/// Two spellings parse: a positional reading (`positional_value`) and a digit
/// run read one figure at a time (`いちきゅうきゅうさん` -> 1993).
fn tokenize_numeral_tokens(reading: &str) -> Option<Vec<u64>> {
    let chars: Vec<char> = reading.chars().collect();
    let mut tokens: Vec<u64> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let mut matched: Option<(usize, u64)> = None;
        for &(token, value) in NUMERAL_TOKENS {
            let width = token.chars().count();
            if i + width > chars.len() {
                continue;
            }
            if chars[i..i + width].iter().copied().eq(token.chars())
                && matched.is_none_or(|(best, _): (usize, u64)| width > best)
            {
                matched = Some((width, value));
            }
        }
        let (width, value) = matched?;
        tokens.push(value);
        i += width;
    }
    Some(tokens)
}

pub fn numeral_value(reading: &str) -> Option<u64> {
    let tokens = tokenize_numeral_tokens(reading)?;
    match tokens.len() {
        0 => None,
        1 => Some(tokens[0]),
        _ if tokens.iter().any(|&value| value >= 10) => positional_value(&tokens),
        _ => {
            // `ごごご`(午後五時) / `ごごいち`(午後一時) のような衝突を弾く。
            if reading.starts_with("ごご")
                || (tokens.len() == 3 && tokens[0] == tokens[1] && tokens[1] == tokens[2])
            {
                return None;
            }
            digit_run_value(&tokens)
        }
    }
}

/// Positional reading: digit mantissas in front of `じゅう` / `ひゃく` / `せん` /
/// `まん` (`さんじゅう` -> 30, `にひゃくごじゅうまん` -> 2_500_000).
///
/// The multipliers must appear in decreasing order inside a section, so
/// `せんきゅうひゃく` parses while `ひゃくせん` does not.
fn positional_value(tokens: &[u64]) -> Option<u64> {
    let mut section = 0u64;
    let mut total = 0u64;
    let mut pending: Option<u64> = None;
    let mut last_mult = u64::MAX;
    for &value in tokens {
        match value {
            0..=9 => {
                if pending.is_some() {
                    return None;
                }
                pending = Some(value);
            }
            10..=9999 => {
                // `ろっぴゃく`(600)・`はっぴゃく`(800)・`さんぜん`(3000) のような
                // 促音・連濁込みのトークンをそのまま受けるため、桁の位に丸めて比較する。
                let (mult, implicit_one) = match value {
                    10 => (10, true),
                    100 => (100, true),
                    1000 => (1000, true),
                    101..=999 => (100, false),
                    _ => (1000, false),
                };
                if mult >= last_mult {
                    return None;
                }
                let mantissa = if implicit_one {
                    pending.take().unwrap_or(1)
                } else {
                    // すでに前の係数が付いている形（例: `いちはっぴゃく`）は不正。
                    if pending.is_some() {
                        return None;
                    }
                    1
                };
                if mantissa == 0 {
                    return None;
                }
                section = section.checked_add(mantissa.checked_mul(value)?)?;
                last_mult = mult;
            }
            _ => {
                let mantissa = section + pending.take().unwrap_or(0);
                let mantissa = if mantissa == 0 { 1 } else { mantissa };
                total = total.checked_add(mantissa.checked_mul(value)?)?;
                section = 0;
                last_mult = u64::MAX;
            }
        }
    }
    let subtotal = total.checked_add(section)?;
    subtotal.checked_add(pending.unwrap_or(0))
}

/// Digit run read one figure at a time (`いちきゅうきゅうさん` -> 1993,
/// `いちれいれいれい` -> 1000).
///
/// Three tokens minimum and no leading zero: `にし` (西) and `くに` (国) are
/// digit pairs that are ordinary words, and no `u64` spells `ぜろいち` as `01`.
fn digit_run_value(digits: &[u64]) -> Option<u64> {
    if digits.len() < 3 || digits[0] == 0 {
        return None;
    }
    let mut value = 0u64;
    for &digit in digits {
        value = value.checked_mul(10)?.checked_add(digit)?;
    }
    Some(value)
}

/// Character multiplier for the semantic term under `len_scale_mode`.
#[inline]
fn scaled_edge_len(edge_len: f64, mode: u8) -> f64 {
    match mode {
        1 => edge_len.min(3.0),
        2 => edge_len.sqrt(),
        _ => edge_len,
    }
}

/// Saturate a positive collocation lookup score (`0` raw, `1` log1p, `2` sqrt, `3` tanh)
/// and optionally clamp it at `cap` (`> 0.0`).
#[inline]
fn transform_colloc_score(raw: f64, mode: u8, cap: f64) -> f64 {
    if raw <= 0.0 {
        return 0.0;
    }
    let val = match mode {
        1 => raw.ln_1p(),
        2 => raw.sqrt(),
        3 => {
            if cap > 0.0 {
                return cap * (raw / cap).tanh();
            }
            raw.tanh()
        }
        _ => raw,
    };
    if cap > 0.0 {
        val.min(cap)
    } else {
        val
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TableMode {
    None = 0,
    Float = 1,
    Int8 = 2,
}

#[derive(Debug, Clone)]
pub struct DecoderParams {
    pub beam_size: usize,
    pub max_reading_len: usize,
    pub context_k: usize,
    pub two_pass_top_paths: usize,
    pub mozc_scale: f64,
    /// Multiplier on the dictionary **word** cost only, leaving the
    /// connection cost intact.  `0.0` removes the word-frequency prior so
    /// segment choice rests on connection, boundary, semantic and
    /// collocation scores (`1.0` keeps Mozc's own ranking).
    pub word_cost_scale: f64,
    /// Soft cap (in Mozc cost units) on how far a **content-word** candidate may
    /// sit above the cheapest content candidate of the same `(start, end)` span.
    /// Only the excess above `span_cost_deadband` is compressed, and only for
    /// candidates that are content words on both sides, so particles and
    /// kana/katakana spelling pairs keep their raw Mozc preference.  `<= 0.0`
    /// disables it.
    pub span_cost_saturate: f64,
    /// Excess (Mozc cost units) left untouched before `span_cost_saturate`
    /// starts compressing.  Small cost differences therefore survive verbatim.
    pub span_cost_deadband: f64,
    /// Shape applied to the word cost before `word_cost_scale`: `0` linear,
    /// `1` square root (`sqrt(c) * 30`), `2` logarithm (`ln(c + 1) * 150`).
    /// The shaped value stays on Mozc's ~10^3 scale so ``SEMANTIC_SCALE``-style
    /// weights keep their meaning while expensive and cheap words get closer.
    pub word_cost_transform: u8,
    pub boundary_weight: f64,
    pub semantic_scale: f64,
    pub colloc_scale: f64,
    pub conf_tau: f64,
    pub unknown_cost: i32,
    pub char_length_scaling: bool,
    pub apply_pos_weight: bool,
    pub distance_decay: bool,
    pub use_boundary: bool,
    pub table_mode: TableMode,
    pub use_collocation: bool,
    pub two_pass: bool,
    pub use_confidence_gating: bool,
    /// Phase C anti-over-override margin gate: grace margin (Mozc cost units)
    /// above local span minimum Mozc cost before semantic attenuation begins.
    /// `0.0` + `prior_decay == 0.0` disables gating (exact Phase B parity).
    pub prior_grace: f64,
    /// Decay width in Mozc cost units (`<= 0.0` disables margin gating).
    pub prior_decay: f64,
    /// Clamp a candidate's cosine similarity at `0.0`, so negative similarity
    /// noise can never penalize an indexed word below an unindexed spelling.
    pub sem_nonneg: bool,
    /// Character multiplier for the semantic term (`0` linear, `1` capped at 3,
    /// `2` square root) when `char_length_scaling` is on.
    pub len_scale_mode: u8,
    /// Protect an unindexed span winner whose Mozc cost beats every indexed
    /// homophone by at least this margin (`<= 0.0` disables the protection).
    pub protect_unindexed_margin: f64,
    /// Suppress the semantic override of a candidate this far above its span's
    /// cheapest Mozc candidate (`<= 0.0` disables the protection).
    pub dominant_mozc_margin: f64,
    /// Treat Japanese punctuation as a hard boundary: boundary probability 1.0,
    /// zero-cost punctuation edges, no span crossing punctuation, and a full
    /// collocation reset across it.
    pub punct_hard_boundary: bool,
    /// Word cost of a synthesized katakana T13N candidate (`0` disables it).
    pub katakana_t13n_cost: i32,
    /// `left_id` / `right_id` of a synthesized katakana T13N candidate.
    pub katakana_noun_id: u16,
    /// Word cost of a synthesized Arabic-digit numeral candidate (`0` disables
    /// it).  Mozc carries `3` for `さん` and `十` for `じゅう` but never the
    /// composed `30` / `300` / `2005`.
    pub numeral_t13n_cost: i32,
    /// `left_id` / `right_id` of a synthesized numeral candidate (Mozc's 数詞).
    pub numeral_noun_id: u16,
    /// Lower bound on the word cost of a single-character content entry (`0`
    /// disables it).  Mozc prices `区` at 1 and `不` at 0, which makes splitting a
    /// compound (`区` + `形状`) cheaper than the real word by thousands.
    pub single_char_cost_floor: i32,
    /// Runtime saturation transform on collocation scores (`0` raw, `1` log1p,
    /// `2` sqrt, `3` tanh).
    pub colloc_transform: u8,
    /// Optional cap on the transformed collocation score (`<= 0.0` disables).
    pub colloc_cap: f64,
    /// Pass 2 blend weight for the sentence-final predicate / content tail
    /// (last 2 non-functional content tokens of the path; `<= 0.0` disables).
    pub tail_pred_weight: f64,
    /// Pass 2 decay weight for right-side content tokens beyond `context_k`
    /// (`<= 0.0` disables).
    pub far_right_weight: f64,
    /// In Pass 2, build the right context window from non-functional content
    /// tokens only (skipping particles/auxiliaries when assigning distances).
    pub content_right_window: bool,
    /// Tie the semantic delta across candidates within the same `(start, end)`
    /// span that share an orthographic variant group (`ortho_group >= 0`), so
    /// kana/kanji spelling variants compete purely on Mozc cost.
    pub tie_orthographic_variants: bool,
    /// Pass 2 multiplier applied to `semantic_delta` when left semantic context
    /// is empty (`norm_l == 0.0`) and right context is present (`1.0` = off).
    pub left_zero_sem_boost: f64,
    /// In Pass 2, re-evaluate all same-span candidates in `buckets[0]` at
    /// `pos_i == 0` using the finalist's right context, rescuing words pruned in
    /// blind Pass 1.
    pub pass2_reselect_pos0: bool,
    /// In Pass 2, run that same local same-span reselection at *every* position
    /// of the finalist (a single ICM sweep), so a high-cost correct word pruned
    /// mid-sentence can still be rescued by its right context.
    pub pass2_reselect_all: bool,
    /// How a negative cosine similarity is clamped: `0` follows `sem_nonneg`,
    /// `1` always clamps at `0.0`, `2` clamps only when the `(start, end)` span
    /// also holds an unindexed spelling (`sem_id < 0`).  Mode `2` keeps negative
    /// cosine as repulsive evidence between two indexed homophones while still
    /// shielding unindexed kana spellings from similarity noise.
    pub sem_nonneg_mode: u8,
    /// Keep a small per-clause buffer of pending case slots (`が`/`は`/`を`/`に`/
    /// `で`/…) and score each argument against the verb that closes its clause,
    /// so a long-range SOV collocation (`汽車が汽笛を鳴らして駅を出た` ->
    /// `(汽車, が, 出る)`) fires across the intervening modifier clause.
    /// `false` keeps the single previous-content-word pairing every shipped
    /// table was built with, which is exact parity with the P0/P3 behaviour.
    pub case_slot_collocation: bool,
    /// T3-1 multiplier on the homophone residual `delta(w)` (`<= 0.0` disables
    /// the whole residual pass, leaving Mozc's ordering untouched).
    pub homophone_residual_scale: f64,
    /// T3-2 mean katakana probability a span needs before it may be synthesized
    /// as a katakana echo (`<= 0.0` disables the neural trigger).
    pub katakana_prob_threshold: f64,
    /// T3-2 reward (Mozc cost units) subtracted from `katakana_t13n_cost` for a
    /// span whose mean katakana probability exceeds the threshold.
    pub katakana_prob_bonus: f64,
}

impl Default for DecoderParams {
    fn default() -> Self {
        Self {
            beam_size: 16,
            max_reading_len: 0,
            context_k: 4,
            two_pass_top_paths: 8,
            mozc_scale: 1.0,
            word_cost_scale: 1.0,
            span_cost_saturate: 0.0,
            span_cost_deadband: 0.0,
            word_cost_transform: 0,
            boundary_weight: 200.0,
            semantic_scale: 2500.0,
            colloc_scale: 400.0,
            conf_tau: 0.4,
            unknown_cost: 12000,
            char_length_scaling: true,
            apply_pos_weight: true,
            distance_decay: true,
            use_boundary: true,
            table_mode: TableMode::Int8,
            use_collocation: true,
            two_pass: true,
            use_confidence_gating: true,
            prior_grace: 0.0,
            prior_decay: 0.0,
            sem_nonneg: false,
            len_scale_mode: 0,
            protect_unindexed_margin: 0.0,
            dominant_mozc_margin: 0.0,
            punct_hard_boundary: false,
            katakana_t13n_cost: 0,
            katakana_noun_id: 1851,
            numeral_t13n_cost: 0,
            numeral_noun_id: 2044,
            single_char_cost_floor: 0,
            colloc_transform: 0,
            colloc_cap: 0.0,
            tail_pred_weight: 0.0,
            far_right_weight: 0.0,
            content_right_window: false,
            tie_orthographic_variants: false,
            left_zero_sem_boost: 1.0,
            pass2_reselect_pos0: false,
            pass2_reselect_all: false,
            sem_nonneg_mode: 0,
            case_slot_collocation: false,
            homophone_residual_scale: 0.0,
            katakana_prob_threshold: 0.0,
            katakana_prob_bonus: 0.0,
        }
    }
}

/// 採用経路の 1 エッジ（区間・状態・辞書コストと採用表記）。
///
/// `surface` はデコーダが採用した表記そのもの（`surface_id == -1` の未知語は
/// 読みの切片、合成語は合成表記）。 表記をここに持たせておくことで、呼び出し側は
/// 候補プール上の DP で各文節の表記を逆算しなくてよい。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedEdgeInfo {
    pub start: usize,
    pub end: usize,
    pub surface_id: i32,
    pub left_id: u16,
    pub right_id: u16,
    pub word_cost: i32,
    pub sem_id: i32,
    pub unknown: bool,
    /// 採用表記。
    pub surface: String,
    /// [`SoftReadingAlt`] から生成されたエッジが採用されたときの代替読み。
    /// 通常のエッジは `None`。
    pub matched_reading: Option<String>,
}

/// 再変換時に読み区間 `[start, end)`（文字添字）の表記を固定する制約。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedSpan {
    pub start: usize,
    pub end: usize,
    pub surface: String,
}

/// 主読みの `[start, end)`（文字添字）を `alt` に差し替えた代替読み候補。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftReadingAlt {
    pub start: usize,
    pub end: usize,
    pub alt: String,
    /// 辞書コストへ加算するペナルティ（Mozc コスト単位、正の値）。
    pub penalty: i32,
}

/// Stage 1 ラティス構築へ渡す追加ヒント（ピン留め制約・ソフト代替読み）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeHints<'a> {
    pub pinned_spans: &'a [PinnedSpan],
    pub soft_alts: &'a [SoftReadingAlt],
}

/// Left context supplied by the caller: the words that precede `reading`.
///
/// Mirrors Python's `left_context: Sequence[tuple[int, str]]` (semantic id plus
/// POS tag per slot): a `-1` id keeps its slot so the per-distance weights stay
/// aligned with the Python context build, and `hist_func` carries the
/// functional-POS down-weighting flag for that same slot.
///
/// `seed_right_id` / `seed_surface` / `seed_lemma` / `seed_particle` are the P0
/// boundary handoff: the last word before `reading` as Mozc state (connection
/// cost), as a collocation key (a particle may sit between it and `reading`),
/// and so on. All four default to "no left context", which is exact Phase B.
#[derive(Debug, Clone, Copy)]
pub struct LeftContextInput<'a> {
    pub hist_ids: &'a [i32],
    pub hist_func: &'a [bool],
    /// `right_id` of the word ending `hist_ids` (`0` = BOS).
    pub seed_right_id: u16,
    /// Surface of the content word ending the left context (`""` = none).
    pub seed_surface: &'a str,
    /// Dictionary form of `seed_surface` (`""` = none).
    pub seed_lemma: &'a str,
    /// Particle(s) between `seed_surface` and `reading` (`""` = none).
    pub seed_particle: &'a str,
}

impl<'a> LeftContextInput<'a> {
    /// Left context with no boundary handoff (semantic window only).
    pub fn new(hist_ids: &'a [i32], hist_func: &'a [bool]) -> Self {
        Self {
            hist_ids,
            hist_func,
            seed_right_id: BOS_RIGHT_ID,
            seed_surface: "",
            seed_lemma: "",
            seed_particle: "",
        }
    }
}

/// 確定済みの左文脈を `.nv2b` の表層テーブルで分割した結果（所有型）。
///
/// [`LeftContextInput`] は借用ビューなので、文脈文字列から毎回組み立てると
/// 呼び出し側が一時バッファを抱えることになる。 ここでは分割結果をそのまま
/// 所有し、[`LeftContextEncoded::as_input`] で Stage 1 に渡す。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LeftContextEncoded {
    /// 直近 `max_slots` 語の意味 id（古い順、`-1` は意味ベクトル無し）。
    pub hist_ids: Vec<i32>,
    /// 同じ並びの「機能語か」フラグ。
    pub hist_func: Vec<bool>,
    /// 左文脈を終える語の `right_id`（`0` は BOS＝左文脈無し）。
    pub seed_right_id: u16,
    /// 左文脈を終える内容語の表記（`""` は無し）。
    pub seed_surface: String,
    /// `seed_surface` の辞書形。
    pub seed_lemma: String,
    /// `seed_surface` と読みの間の助詞。
    pub seed_particle: String,
}

impl LeftContextEncoded {
    /// Stage 1 に渡す借用ビュー。
    pub fn as_input(&self) -> LeftContextInput<'_> {
        LeftContextInput {
            hist_ids: &self.hist_ids,
            hist_func: &self.hist_func,
            seed_right_id: self.seed_right_id,
            seed_surface: &self.seed_surface,
            seed_lemma: &self.seed_lemma,
            seed_particle: &self.seed_particle,
        }
    }
}

/// 左文脈の分割に使う「表層 → エントリ」のコンパクトなハッシュ表。
///
/// 全表層を `HashMap<Box<str>, _>` へ複製すると辞書と同規模のメモリを余分に
/// 抱えるので、`entry_idx + 1` の `u32` スロットだけを並べたオープンアドレス表
/// にし（`0` が空きスロット）、キーの照合は
/// [`RustReadingIndex::surface`] から引き直した表層との比較で行う。
pub(crate) struct SurfaceHash {
    /// 各スロットの `entry_idx + 1`。同じ表層では最小 `word_cost` のエントリが先頭。
    slots: Vec<u32>,
    /// 同じ表層を持つ次のエントリの `entry_idx + 1`（`0` は終端）。
    next: Vec<u32>,
}

impl SurfaceHash {
    /// `index` の全エントリから組む。
    ///
    /// 同じ表層が複数のエントリ（別の品詞行）を持つときは `word_cost` が最小の
    /// 1 件を先頭にし、残りを `next` 連鎖で保持して左文脈の連接コスト選別で参照する。
    fn build(index: &RustReadingIndex) -> Self {
        let n = index.n_entries();
        // 使用率を半分以下に保ち、線形探索の平均プローブ数を 1.5 前後に抑える。
        let capacity = n.saturating_mul(2).max(64).next_power_of_two();
        let mut table = Self {
            slots: vec![0u32; capacity],
            next: vec![0u32; n],
        };
        for entry_idx in 0..n {
            table.insert(index, entry_idx);
        }
        table
    }

    /// `entry_idx` を挿入する。
    fn insert(&mut self, index: &RustReadingIndex, entry_idx: usize) {
        let entry = index.entry(entry_idx);
        let surface = index.surface(entry.surface_id);
        if surface.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut slot = fnv1a64(surface.as_bytes()) as usize & mask;
        loop {
            let current = self.slots[slot];
            if current == 0 {
                self.slots[slot] = entry_idx as u32 + 1;
                return;
            }
            let other_idx = current as usize - 1;
            let other = index.entry(other_idx);
            if index.surface(other.surface_id) == surface {
                if entry.word_cost < other.word_cost {
                    // より安価なエントリを先頭に差し替え、旧先頭を次へ繋ぐ。
                    self.next[entry_idx] = current;
                    self.slots[slot] = entry_idx as u32 + 1;
                } else {
                    // 先頭は変えず、先頭の直後にぶら下げる。
                    self.next[entry_idx] = self.next[other_idx];
                    self.next[other_idx] = entry_idx as u32 + 1;
                }
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    /// `surface` に一致するエントリ（同じ表層では `word_cost` 最小のもの）。
    fn get(&self, index: &RustReadingIndex, surface: &str) -> Option<usize> {
        if self.slots.is_empty() || surface.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut slot = fnv1a64(surface.as_bytes()) as usize & mask;
        loop {
            let current = self.slots[slot];
            if current == 0 {
                return None;
            }
            let entry_idx = current as usize - 1;
            if index.surface(index.entry(entry_idx).surface_id) == surface {
                return Some(entry_idx);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// `surface` に一致する全エントリを `(left_id, right_id)` ごとの最安コスト順に返す。
    fn collect_entries(&self, index: &RustReadingIndex, surface: &str) -> Vec<usize> {
        let Some(head) = self.get(index, surface) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut cur = head as u32 + 1;
        while cur != 0 {
            let idx = cur as usize - 1;
            let e = index.entry(idx);
            // 同一 (left_id, right_id) でより高い行は Viterbi 上で勝てないため省く。
            if let Some(pos) = out.iter().position(|&prev_idx: &usize| {
                let p = index.entry(prev_idx);
                p.left_id == e.left_id && p.right_id == e.right_id
            }) {
                if e.word_cost < index.entry(out[pos]).word_cost {
                    out[pos] = idx;
                }
            } else {
                out.push(idx);
                if out.len() >= 64 {
                    break;
                }
            }
            cur = self.next.get(idx).copied().unwrap_or(0);
        }
        out
    }
}

/// 文脈品詞 DP（[`Stage1Engine::solve_context_pos`]）の 1 候補。
#[derive(Clone, Copy)]
struct PosCand {
    /// 静的辞書エントリ index（オーバーレイ動的語は `None`）。
    entry_idx: Option<usize>,
    left_id: u16,
    right_id: u16,
    word_cost: i32,
}

/// 表層キーの FNV-1a 64bit ハッシュ（[`crate::index::FnvHasher`] と同じ関数）。
#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hasher = crate::index::FnvHasher::default();
    hasher.write(bytes);
    hasher.finish()
}

/// `text` の全文字の開始バイト位置と末尾（`text.len()`）。
fn char_bounds(text: &str) -> Vec<usize> {
    let mut bounds: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    bounds.push(text.len());
    bounds
}

/// 左文脈エンコードで拾う語の最大数（既定）。
pub const LEFT_CONTEXT_SLOTS: usize = 6;
/// 文脈末尾の助詞として切り出す最大文字数。
const MAX_PARTICLE_CHARS: usize = 3;
/// 1 語として探す表層の最大文字数（`.nv2b` の表記は最長 60 バイト）。
const MAX_SURFACE_CHARS: usize = 20;
/// `pos_is_particle` が空のバンドルでも末尾の助詞を切り離せるようにする文字集合。
const PARTICLE_CHARS: &str = "がはをにでとものへやかねよぞぜさなわたらば";

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub text: String,
    pub path: Vec<DecodedEdgeInfo>,
    pub total_score: f64,
    pub base_score: f64,
    pub semantic_score: f64,
    pub colloc_score: f64,
    pub n_edges: usize,
    pub n_hypotheses: usize,
    pub n_collocation_pairs: usize,
    pub latency_ms: f64,
}

/// One completed search: the beam's finalists plus what materializing them needs.
///
/// Both `decode_with_katakana` and `decode_with_katakana_nbest` read this, so the
/// two entry points share a single beam/Pass-2 implementation.
struct DecodeRun {
    /// Byte offset of every character of the reading, plus `reading.len()`.
    char_bytes: Vec<usize>,
    arena: Vec<LatticeEdge>,
    finalists: Vec<Hypothesis>,
    n_edges: usize,
    n_hypotheses: usize,
    /// Characters in the reading (`0` for an empty reading).
    reading_len: usize,
    started: std::time::Instant,
}

#[derive(Debug, Clone)]
struct LatticeEdge {
    start: usize,
    end: usize,
    surface_id: i32, // -1 = OOV single-char fallback, -2 = synthesized T13N
    left_id: u16,
    right_id: u16,
    word_cost: i32,
    sem_id: i32,
    ortho_group: i32,
    unknown: bool,
    /// True for the zero-cost punctuation edge emitted by `punct_hard_boundary`.
    punct: bool,
    /// Surface of a synthesized (`surface_id == -2`) edge, e.g. the katakana
    /// echo of a hiragana reading.
    synth_surface: Option<String>,
    /// [`SoftReadingAlt`] から生成したエッジが持つ代替読み。通常のエッジは `None`。
    matched_reading: Option<String>,
}

#[derive(Debug, Clone)]
struct Hypothesis {
    score: f64,
    base: f64,
    semantic: f64,
    colloc: f64,
    prev_right_id: u16,
    /// Fixed-depth history window (`oldest -> newest`, up to `max_keep`).
    hist_ids: Vec<i32>,
    hist_func: Vec<bool>,
    /// Indices into flat `all_path_edges` arena.
    edge_indices: Vec<u32>,
    last_content_surface_id: i32,
    /// Left-context content word (`left.seed_surface`), valid only while no
    /// in-sentence content word has been chosen yet.
    init_content_surface: String,
    /// Dictionary form of `init_content_surface`.
    init_content_lemma: String,
    pending_particle: String,
    /// Arguments of the clause being decoded that are still waiting for their
    /// predicate, oldest first (`empty` unless `case_slot_collocation`, so the
    /// default path allocates nothing).
    case_slots: Vec<CaseSlot>,
    n_colloc: usize,
}

/// Maximum pending case slots per clause; the oldest local slot is evicted
/// (mirrors `collocation.MAX_CASE_SLOTS`).
const MAX_CASE_SLOTS: usize = 3;

/// One argument of the clause being decoded that has not met its predicate yet.
///
/// `surface_id >= 0` resolves through the index (`self.index.surface`/`lemma`);
/// `surface_id < 0` is the left-context boundary seed, whose surface and
/// dictionary form only exist as strings (`init_surface` / `init_lemma`).
///
/// The buffer itself is `_add_case_slot` in `models/collocation.py`: a predicate
/// spends every local case slot, while the `が`/`は` theme slot survives a
/// `て`-form subordinate verb until the clause ends.
#[derive(Debug, Clone)]
struct CaseSlot {
    particle: String,
    surface_id: i32,
    init_surface: String,
    init_lemma: String,
}

/// Whether `particle` is the subject/topic marker that hangs off the whole
/// clause instead of one predicate (`THEME_PARTICLES`).
#[inline]
fn is_theme_particle(particle: &str) -> bool {
    particle == "が" || particle == "は"
}

/// Whether `particle` binds rightward to the next noun (連体 `の`, coordinating
/// `と`) instead of opening a case slot.
#[inline]
fn ends_adnominal(particle: &str) -> bool {
    particle.ends_with('の') || particle.ends_with('と')
}

/// Record one pending `(particle, noun)` slot, mirroring `_add_case_slot`.
///
/// `が`/`は` replace the earlier subject/topic (a clause has one), a repeated
/// `(particle, noun)` is a duplicate, and past `MAX_CASE_SLOTS` the oldest local
/// case slot is evicted so the theme slot survives to the end of the clause.
fn add_case_slot(slots: &mut Vec<CaseSlot>, slot: CaseSlot) {
    if is_theme_particle(&slot.particle) {
        slots.retain(|existing| !is_theme_particle(&existing.particle));
    } else {
        slots.retain(|existing| {
            !(existing.particle == slot.particle
                && existing.surface_id == slot.surface_id
                && existing.init_surface == slot.init_surface)
        });
    }
    slots.push(slot);
    if slots.len() > MAX_CASE_SLOTS {
        match slots
            .iter()
            .position(|existing| !is_theme_particle(&existing.particle))
        {
            Some(oldest_local) => {
                slots.remove(oldest_local);
            }
            None => {
                slots.remove(0);
            }
        }
    }
}

/// Result of one `case_slot_collocation` walk over a finished path.
struct CaseSlotWalk {
    /// Sum of every scored pair's weighted delta.
    total: f64,
    /// How many `(w1, particle, w2)` lookups the walk made.
    pairs: usize,
    /// Weighted delta of every pair whose second word is position `i`.
    edge_in: Vec<f64>,
    /// Weighted delta of every pair whose first word is position `i`.
    edge_out: Vec<f64>,
    /// Pending case slots just before each position, so a reselected candidate
    /// can be scored against the arguments its clause has already collected.
    slots_at: Vec<Vec<CaseSlot>>,
}

pub struct SemanticTables {
    pub dim: usize,
    pub vocab: usize,
    pub max_k: usize,
    pub int8_rows: Table<i8>,
    pub int8_scales: Table<f32>,
    /// Optional float32 rows. When omitted (`None`), `context_vector` dequantizes
    /// only the `<= K` lookup rows directly from `int8_rows` + `int8_scales`,
    /// saving ~51.6 MB on device!
    pub float_rows: Option<Table<f32>>,
    pub m_left: Option<Table<f32>>,  // shape (K_l, D, D), row-major: v @ M[k]
    pub m_right: Option<Table<f32>>, // shape (K_r, D, D)
    pub m_left_k: usize,
    pub m_right_k: usize,
}

impl SemanticTables {
    #[inline]
    fn add_scaled_projected_row(
        &self,
        sem_id: i32,
        distance: usize, // 1..=max_k
        weight: f32,
        right: bool,
        acc: &mut [f32],
        overlay: Option<&DecodeOverlay>,
    ) {
        let d = self.dim;
        let (mats, mat_k) = if right {
            if let Some(ref mr) = self.m_right {
                (Some(mr.as_slice()), self.m_right_k)
            } else {
                (self.m_left.as_deref(), self.m_left_k)
            }
        } else {
            (self.m_left.as_deref(), self.m_left_k)
        };

        let mut tmp = [0.0f32; 512];
        let vec_slice: &[f32] = if let Some(row) = overlay.and_then(|ov| ov.row(sem_id)) {
            // 学習で得た仮想語彙は正規化済みの行をそのまま射影する。
            row
        } else {
            if sem_id < 0 || (sem_id as usize) >= self.vocab {
                return;
            }
            let row_idx = sem_id as usize;
            let off = row_idx * d;
            if let Some(ref floats) = self.float_rows {
                &floats[off..off + d]
            } else {
                let scale = self.int8_scales[row_idx];
                let q = &self.int8_rows[off..off + d];
                for j in 0..d {
                    tmp[j] = (q[j] as f32) * scale;
                }
                &tmp[..d]
            }
        };

        if let Some(m) = mats {
            if distance >= 1 && distance <= mat_k {
                let mat = &m[(distance - 1) * d * d..distance * d * d];
                // Compute weight * (vec @ mat) where mat is (D, D):
                // output[c] += weight * sum_r vec[r] * mat[r * D + c]
                for r in 0..d {
                    let vr = weight * vec_slice[r];
                    if vr == 0.0 {
                        continue;
                    }
                    let row_m = &mat[r * d..r * d + d];
                    for c in 0..d {
                        acc[c] += vr * row_m[c];
                    }
                }
                return;
            }
        }
        for c in 0..d {
            acc[c] += weight * vec_slice[c];
        }
    }

    /// Accumulate `weight * table[sem_id]` with the **raw** (dequantized) row.
    ///
    /// The T3-1 residual is trained on unprojected semantic rows, so it must not
    /// go through `add_scaled_projected_row`'s `M_left` / `M_right` blend.
    #[inline]
    fn add_raw_row(&self, sem_id: i32, weight: f32, acc: &mut [f32]) {
        if sem_id < 0 || (sem_id as usize) >= self.vocab {
            return;
        }
        let d = self.dim;
        if acc.len() < d {
            return;
        }
        let row_idx = sem_id as usize;
        let off = row_idx * d;
        if let Some(ref floats) = self.float_rows {
            for j in 0..d {
                acc[j] += weight * floats[off + j];
            }
        } else {
            let scale = self.int8_scales[row_idx];
            let q = &self.int8_rows[off..off + d];
            for j in 0..d {
                acc[j] += weight * ((q[j] as f32) * scale);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_one_side(
        &self,
        ids: &[i32],
        is_func: &[bool],
        context_k: usize,
        distance_decay: bool,
        right: bool,
        raw_out: &mut [f32],
        overlay: Option<&DecodeOverlay>,
    ) -> f32 {
        raw_out.fill(0.0);
        if ids.is_empty() {
            return 0.0;
        }
        let limit = context_k.min(self.max_k);
        // 静的語彙に無くても、学習で意味ベクトルを得た語は文脈に寄与する。
        let indexed = |sid: i32| -> bool {
            (sid >= 0 && (sid as usize) < self.vocab)
                || overlay.is_some_and(|ov| ov.row(sid).is_some())
        };
        if right {
            let take = ids.len().min(limit);
            for pos in 0..take {
                let sid = ids[pos];
                if !indexed(sid) {
                    continue;
                }
                let distance = pos + 1;
                let mut w = if distance_decay {
                    1.0 / (distance as f32)
                } else {
                    1.0
                };
                if is_func[pos] {
                    w *= FUNCTIONAL_WEIGHT;
                }
                self.add_scaled_projected_row(sid, distance, w, true, raw_out, overlay);
            }
        } else {
            let start = ids.len().saturating_sub(limit);
            let slice = &ids[start..];
            let f_slice = &is_func[start..];
            let len = slice.len();
            for pos in 0..len {
                let idx = len - 1 - pos; // nearest first
                let sid = slice[idx];
                if !indexed(sid) {
                    continue;
                }
                let distance = pos + 1;
                let mut w = if distance_decay {
                    1.0 / (distance as f32)
                } else {
                    1.0
                };
                if f_slice[idx] {
                    w *= FUNCTIONAL_WEIGHT;
                }
                self.add_scaled_projected_row(sid, distance, w, false, raw_out, overlay);
            }
        }
        l2_norm(raw_out)
    }
}

#[inline]
fn l2_norm(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum.sqrt()
}

#[inline]
fn normalize_into(src: &[f32], norm: f32, dst: &mut [f32]) {
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = *s * inv;
        }
    } else {
        dst.copy_from_slice(src);
    }
}

/// Nearest content neighbours gathered per side for the T3-1 residual context
/// (the Phase B corpus context window is `left_k = 4`).
const HOMOPHONE_CONTEXT_K: usize = 4;

/// Error function with absolute error `<= 1.5e-7` (Abramowitz & Stegun 7.1.26).
///
/// `std` ships no `erf`, and the T3-1 MLP needs the exact (erf-based) GELU that
/// `nn.GELU()` uses rather than the `tanh` approximation, so the residual
/// arithmetic matches the Python `HomophoneResidualScorer` bit for bit.
#[inline]
fn erf(x: f64) -> f64 {
    const P: f64 = 0.327_591_1;
    const A: [f64; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + P * ax);
    let poly = t * (A[0] + t * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact (`erf`-based) GELU, the twin of the Python `_gelu` helper.
#[inline]
fn gelu(x: f32) -> f32 {
    let xf = x as f64;
    (0.5 * xf * (1.0 + erf(xf / std::f64::consts::SQRT_2))) as f32
}

/// T3-1 homophone residual table: a tiny MLP over the context pair plus an
/// int8-per-entry matrix with float16 scale/bias rows.
///
/// ``delta(w) = max_delta * tanh((q_res . u_w + b_w) / max_delta)``
///
/// where ``q_res`` is the encoded ``[q_left, q_right]`` context.  Keeping the
/// entry matrix int8 and its scale/bias float16 costs `res_dim + 4` bytes per
/// entry, so `V = 300_000` at `res_dim = 24` stays inside the `<= 8.5 MiB`
/// on-device budget while the MLP itself is only a few tens of KB.
pub struct HomophoneResidualTable {
    pub sem_dim: usize,
    pub hidden_dim: usize,
    pub res_dim: usize,
    pub vocab: usize,
    /// Hard cap on `|delta|`, in Mozc cost units.
    pub max_delta: f64,
    /// Gate the residual to exactly `0.0` when both context halves are zero.
    pub zero_context_invariant: bool,
    /// `(hidden_dim, 2 * sem_dim)`, row-major (`[q_left, q_right]` columns).
    pub w1: Table<f32>,
    pub b1: Table<f32>,
    /// `(res_dim, hidden_dim)`, row-major.
    pub w2: Table<f32>,
    pub b2: Table<f32>,
    /// `(vocab, res_dim)` int8 entry matrix.
    pub entry_q: Table<i8>,
    /// Per-entry float16 (bit pattern) dequantization scale.
    pub entry_scales_f16: Table<u16>,
    /// Per-entry float16 (bit pattern) bias.
    pub entry_bias_f16: Table<u16>,
}

impl HomophoneResidualTable {
    /// Exact byte count of the arrays this table holds.
    pub fn estimated_bytes(&self) -> usize {
        self.w1.len() * 4
            + self.b1.len() * 4
            + self.w2.len() * 4
            + self.b2.len() * 4
            + self.entry_q.len()
            + self.entry_scales_f16.len() * 2
            + self.entry_bias_f16.len() * 2
    }

    /// Weighted `sum_k w_k * table[id_k] * weight` over the nearest content
    /// slots of one side, returning the L2 norm of the raw sum.
    ///
    /// `right` walks `ids` forwards (nearest first), the left side walks it
    /// backwards.  Functional slots and unresolved (`< 0`) ids are skipped, and
    /// the slot index drives the weight `1 / (slot + 1)`, matching
    /// `_fill_context`'s content-only layout.  The rows are the **raw**
    /// dequantized semantic rows: the residual never sees `M_left` / `M_right`.
    fn gather_side(
        &self,
        tables: &SemanticTables,
        ids: &[i32],
        is_func: &[bool],
        right: bool,
        raw: &mut [f32],
    ) -> f32 {
        raw.fill(0.0);
        if ids.is_empty() {
            return 0.0;
        }
        let mut slot = 0usize;
        for step in 0..ids.len() {
            if slot >= HOMOPHONE_CONTEXT_K {
                break;
            }
            let idx = if right { step } else { ids.len() - 1 - step };
            let sid = ids[idx];
            if sid < 0 || (sid as usize) >= tables.vocab {
                continue;
            }
            if is_func.get(idx).copied().unwrap_or(false) {
                continue;
            }
            let weight = 1.0f32 / ((slot + 1) as f32);
            tables.add_raw_row(sid, weight, raw);
            slot += 1;
        }
        l2_norm(raw)
    }

    /// `q_res = W2 @ gelu(W1 @ [q_left, q_right] + b1) + b2`, or `None` when the
    /// position carries no usable context.
    ///
    /// `None` also covers the `zero_context_invariant` gate: an all-zero context
    /// pair must leave Mozc's ordering untouched, so no residual is produced at
    /// all (a zero *query* would still keep the entry bias alive).
    pub fn context_query(
        &self,
        tables: &SemanticTables,
        l_ids: &[i32],
        l_func: &[bool],
        r_ids: &[i32],
        r_func: &[bool],
    ) -> Option<Vec<f32>> {
        let mut q_res = Vec::new();
        if self.context_query_into(tables, l_ids, l_func, r_ids, r_func, &mut q_res) {
            Some(q_res)
        } else {
            None
        }
    }

    /// [`Self::context_query`], writing the query into `out` instead.
    ///
    /// Pass 2 asks this question at every re-openable position of every
    /// hypothesis and every sweep, so the caller owns the buffer and the
    /// answer costs no allocation.  Returns whether a query was produced; `out`
    /// is empty and must not be read when this returns `false`.
    pub fn context_query_into(
        &self,
        tables: &SemanticTables,
        l_ids: &[i32],
        l_func: &[bool],
        r_ids: &[i32],
        r_func: &[bool],
        out: &mut Vec<f32>,
    ) -> bool {
        out.clear();
        let d = tables.dim;
        if d == 0 || d != self.sem_dim || self.hidden_dim == 0 || self.res_dim == 0 {
            return false;
        }
        if d <= 256 && self.hidden_dim <= 256 {
            let mut ql_buf = [0.0f32; 256];
            let mut qr_buf = [0.0f32; 256];
            let mut hid_buf = [0.0f32; 256];
            let q_left = &mut ql_buf[..d];
            let q_right = &mut qr_buf[..d];
            let norm_l = self.gather_side(tables, l_ids, l_func, false, q_left);
            let norm_r = self.gather_side(tables, r_ids, r_func, true, q_right);
            if norm_l > 0.0 {
                let inv = 1.0 / norm_l;
                for x in q_left.iter_mut() {
                    *x *= inv;
                }
            }
            if norm_r > 0.0 {
                let inv = 1.0 / norm_r;
                for x in q_right.iter_mut() {
                    *x *= inv;
                }
            }
            if self.zero_context_invariant {
                let activity: f32 = q_left
                    .iter()
                    .chain(q_right.iter())
                    .map(|x| x.abs())
                    .sum();
                if activity == 0.0 {
                    return false;
                }
            }
            let width = 2 * d;
            let hidden = &mut hid_buf[..self.hidden_dim];
            for (h, slot) in hidden.iter_mut().enumerate() {
                let base = h * width;
                // Split the row at `d` so both halves walk in lockstep with
                // their own query vector: no per-element bounds test, and the
                // accumulation order stays exactly the one above.
                let (row_left, row_right) = self.w1[base..base + width].split_at(d);
                let mut acc = self.b1.get(h).copied().unwrap_or(0.0);
                for j in 0..d {
                    acc += row_left[j] * q_left[j] + row_right[j] * q_right[j];
                }
                *slot = gelu(acc);
            }
            out.reserve(self.res_dim);
            for r in 0..self.res_dim {
                let base = r * self.hidden_dim;
                let row = &self.w2[base..base + self.hidden_dim];
                let mut acc = self.b2.get(r).copied().unwrap_or(0.0);
                for (w, h) in row.iter().zip(hidden.iter()) {
                    acc += w * h;
                }
                out.push(acc);
            }
            return true;
        }
        let mut q_left = vec![0.0f32; d];
        let mut q_right = vec![0.0f32; d];
        let norm_l = self.gather_side(tables, l_ids, l_func, false, &mut q_left);
        let norm_r = self.gather_side(tables, r_ids, r_func, true, &mut q_right);
        if norm_l > 0.0 {
            let inv = 1.0 / norm_l;
            for x in &mut q_left {
                *x *= inv;
            }
        }
        if norm_r > 0.0 {
            let inv = 1.0 / norm_r;
            for x in &mut q_right {
                *x *= inv;
            }
        }
        if self.zero_context_invariant {
            let activity: f32 = q_left
                .iter()
                .chain(q_right.iter())
                .map(|x| x.abs())
                .sum();
            if activity == 0.0 {
                return false;
            }
        }

        let width = 2 * d;
        let mut hidden = vec![0.0f32; self.hidden_dim];
        for (h, slot) in hidden.iter_mut().enumerate() {
            let base = h * width;
            let row = &self.w1[base..base + width];
            let mut acc = self.b1.get(h).copied().unwrap_or(0.0);
            for j in 0..d {
                acc += row[j] * q_left[j];
                acc += row[d + j] * q_right[j];
            }
            *slot = gelu(acc);
        }
        out.resize(self.res_dim, 0.0);
        for (r, slot) in out.iter_mut().enumerate() {
            let base = r * self.hidden_dim;
            let row = &self.w2[base..base + self.hidden_dim];
            let mut acc = self.b2.get(r).copied().unwrap_or(0.0);
            for h in 0..self.hidden_dim {
                acc += row[h] * hidden[h];
            }
            *slot = acc;
        }
        true
    }

    /// Bounded residual delta of `sem_id` in Mozc cost units.
    ///
    /// Candidates without an entry row (synthesized / unindexed spans) and
    /// disabled bounds yield exactly `0.0`.
    pub fn delta(&self, q_res: &[f32], sem_id: i32) -> f64 {
        if sem_id < 0 || (sem_id as usize) >= self.vocab || self.max_delta <= 0.0 {
            return 0.0;
        }
        let row = sem_id as usize;
        let off = row * self.res_dim;
        let scale = crate::colloc::f16_bits_to_f32(self.entry_scales_f16[row]);
        let mut dot = 0.0f32;
        for (j, &q) in q_res.iter().take(self.res_dim).enumerate() {
            dot += q * ((self.entry_q[off + j] as f32) * scale);
        }
        let raw = dot as f64 + crate::colloc::f16_bits_to_f32(self.entry_bias_f16[row]) as f64;
        let bound = self.max_delta;
        bound * (raw / bound).tanh()
    }
}

#[inline]
fn safe_log(p: f32) -> f64 {
    (p as f64).max(LOG_EPS).ln()
}

#[inline]
fn last_n_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        s.chars().skip(count - max_chars).collect()
    }
}

pub struct NayutaEngine {
    pub index: RustReadingIndex,
    /// Mozc 連接行列（`mmap` 由来ならゼロコピー）。 `conn_stride^2` 要素。
    pub conn: Table<i16>,
    pub conn_stride: usize,
    pub pos_weights: Table<f32>,
    pub pos_is_func: Table<u8>,
    pub pos_is_particle: Table<u8>,
    /// `1` for the POS ids that close a clause as its predicate (`動詞` /
    /// `形容詞` / `形状詞`).  Uploaded by `nayuta_engine_set_pred_pos` and empty
    /// by default, so it costs nothing until `case_slot_collocation` is on.
    pub pos_is_pred: Table<u8>,
    pub tables: Option<SemanticTables>,
    pub collocation: Option<SparseCollocation>,
    /// T3-1 homophone residual table (`None` until
    /// `nayuta_engine_set_homophone_residual` uploads one).
    pub homophone_residual: Option<HomophoneResidualTable>,
    pub simd: SimdKind,
    /// 左文脈エンコード用の表層ハッシュ表。
    ///
    /// 初回の `encode_left_context` まで構築しない（使わない経路では辞書と同規模の
    /// 表を持たない）。
    pub(crate) left_context_surfaces: OnceLock<SurfaceHash>,
}

/// 同音 residual の行テーブル `(entry_q, entry_scales_f16, entry_bias_f16)`。
type ResidualRows = (Table<i8>, Table<u16>, Table<u16>);

/// 同音 residual の行テーブル `(entry_q, entry_scales, entry_bias)`。
///
/// `NV2B` v2 は「非ゼロの行だけ」を持つ（`hr_rows_idx` / `hr_rows_q` /
/// `hr_rows_scales` / `hr_rows_bias`）ので、ここで全行に展開する。 1 行は
/// `res_dim` バイト + 2 + 2 バイトで、全行に戻しても数 MB。 `delta()` の内側で
/// 疎表を引くより参照側を単純に保てる。
fn residual_rows(
    bundle: &Bundle,
    vocab: usize,
    res_dim: usize,
) -> Result<ResidualRows, BundleError> {
    if !bundle.has_section("hr_rows_idx") {
        return Ok((
            bundle.table_exact("hr_entry_q", vocab * res_dim)?,
            bundle.table_exact("hr_entry_scales", vocab)?,
            bundle.table_exact("hr_entry_bias", vocab)?,
        ));
    }
    let rows_index: Table<u32> = bundle.table("hr_rows_idx")?;
    let rows: Table<i8> = bundle.table("hr_rows_q")?;
    let scales: Table<u16> = bundle.table("hr_rows_scales")?;
    let bias: Table<u16> = bundle.table("hr_rows_bias")?;
    let n_rows = rows_index.len();
    if rows.len() != n_rows * res_dim || scales.len() != n_rows || bias.len() != n_rows {
        return Err(BundleError::BadSection("hr_rows_idx"));
    }
    let mut entry_q = vec![0i8; vocab * res_dim];
    let mut entry_scales = vec![0u16; vocab];
    let mut entry_bias = vec![0u16; vocab];
    for (slot, &row) in rows_index.iter().enumerate() {
        let row = row as usize;
        if row >= vocab {
            return Err(BundleError::BadSection("hr_rows_idx"));
        }
        entry_q[row * res_dim..(row + 1) * res_dim]
            .copy_from_slice(&rows[slot * res_dim..(slot + 1) * res_dim]);
        entry_scales[row] = scales[slot];
        entry_bias[row] = bias[slot];
    }
    Ok((
        Table::owned(entry_q),
        Table::owned(entry_scales),
        Table::owned(entry_bias),
    ))
}

/// `NV2B` の `decode_profile` セクションから動作点 [`DecoderParams`] を復元する。
///
/// `decode_profile` はバンドルに同梱された「そのモデルの動作点」で、
/// [`crate::ffi::CDecodeParams`] のフィールド宣言順に `f64` を並べたもの。
/// セクションが無い・長さが足りない・値が読めない場合は
/// [`DecoderParams::default`] へ落とす（JNI 経路と同じ振る舞い）。
pub fn decoder_params_from_bundle(bundle: &Bundle) -> DecoderParams {
    let profile = crate::ffi::profile_from_bundle(bundle);
    if profile.len() >= crate::ffi::PROFILE_COUNT {
        if let Some(params) = crate::ffi::cdparams_from_profile(&profile) {
            return DecoderParams::from(&params);
        }
    }
    DecoderParams::default()
}

impl NayutaEngine {
    #[inline]
    fn connection_cost(&self, prev_right: u16, left: u16) -> i32 {
        let r = prev_right as usize;
        let l = left as usize;
        if r < self.conn_stride && l < self.conn_stride {
            self.conn[r * self.conn_stride + l] as i32
        } else {
            0
        }
    }

    #[inline]
    fn is_functional(&self, edge: &LatticeEdge) -> bool {
        if edge.unknown {
            return false;
        }
        self.pos_is_func
            .get(edge.left_id as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    #[inline]
    fn is_particle(&self, edge: &LatticeEdge) -> bool {
        if edge.unknown {
            return false;
        }
        self.pos_is_particle
            .get(edge.left_id as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    #[inline]
    fn is_content(&self, edge: &LatticeEdge) -> bool {
        if edge.unknown {
            return false;
        }
        if self.pos_is_func.is_empty() {
            return true;
        }
        !self.is_functional(edge)
    }

    /// Whether `edge` closes its clause as the predicate (用言) the pending case
    /// slots wait for.
    ///
    /// `pos_is_pred` arrives from the Python bridge (`nayuta_engine_set_pred_pos`)
    /// and is empty when no POS map was supplied; then any content word may
    /// close a clause, so every slot is spent at the next content word instead
    /// of leaking past the sentence.
    #[inline]
    fn is_predicate(&self, edge: &LatticeEdge) -> bool {
        if edge.unknown {
            return false;
        }
        if self.pos_is_pred.is_empty() {
            return true;
        }
        self.pos_is_pred
            .get(edge.left_id as usize)
            .copied()
            .unwrap_or(0)
            != 0
    }

    /// `(surface, lemma)` of the argument that opened `slot`.
    #[inline]
    fn case_slot_word<'a>(&'a self, slot: &'a CaseSlot) -> (&'a str, &'a str) {
        if slot.surface_id >= 0 {
            let id = slot.surface_id as u32;
            (self.index.surface(id), self.index.lemma(id))
        } else {
            (slot.init_surface.as_str(), slot.init_lemma.as_str())
        }
    }

    /// `(surface, lemma)` of the content word that precedes `reading` in `hyp`:
    /// the last chosen content word, or the left-context seed while no
    /// in-sentence content word has been chosen yet.
    #[inline]
    fn hyp_prev_content<'a>(&'a self, hyp: &'a Hypothesis) -> Option<(&'a str, &'a str)> {
        if hyp.last_content_surface_id >= 0 {
            let id = hyp.last_content_surface_id as u32;
            Some((self.index.surface(id), self.index.lemma(id)))
        } else if !hyp.init_content_surface.is_empty() {
            Some((
                hyp.init_content_surface.as_str(),
                hyp.init_content_lemma.as_str(),
            ))
        } else {
            None
        }
    }

    /// `colloc_scale` times one transformed `(w1, particle, w2)` lookup.
    #[inline]
    fn colloc_pair_delta(
        params: &DecoderParams,
        col: &SparseCollocation,
        w1: (&str, &str),
        particle: &str,
        w2: (&str, &str),
    ) -> f64 {
        let raw = col.score(w1.0, particle, w2.0, w1.1, w2.1) as f64;
        params.colloc_scale * transform_colloc_score(raw, params.colloc_transform, params.colloc_cap)
    }

    /// Collocation contribution of one outgoing `edge` under
    /// `case_slot_collocation`, and how many lookups it made.
    ///
    /// Two sources, both keyed on the clause's pending argument buffer:
    ///
    /// * the immediate `(previous content word, pending particle, edge)` pair,
    ///   but only when it really is a pair: `edge` closes the clause as its
    ///   predicate, or the bridge is 連体 `の` / coordinating `と` between two
    ///   nouns.  A case particle (`が`/`を`/`に`/`で`) followed by another noun is
    ///   not a collocation -- the noun opens a slot instead (see the caller) --
    ///   so `(公演, を, 劇場)` never scores;
    /// * every pending case slot when `edge` *is* the clause predicate, which is
    ///   what reaches `(汽車, が, 出る)` across `汽笛を鳴らして`.
    fn case_slot_edge_colloc(
        &self,
        params: &DecoderParams,
        col: &SparseCollocation,
        hyp: &Hypothesis,
        edge: &LatticeEdge,
        reading: &str,
        char_bytes: &[usize],
    ) -> (f64, usize) {
        let curr = (
            self.edge_surface(edge, reading, char_bytes),
            self.edge_lemma(edge),
        );
        let prev = self.hyp_prev_content(hyp);
        let pred = self.is_predicate(edge);
        let bridge = hyp.pending_particle.as_str();
        let immediate = !bridge.is_empty() && (pred || ends_adnominal(bridge));
        let mut delta = 0.0f64;
        let mut counted = 0usize;
        if immediate {
            if let Some((w1_surf, w1_lemma)) = prev {
                delta += Self::colloc_pair_delta(params, col, (w1_surf, w1_lemma), bridge, curr);
                counted += 1;
            }
        }
        if pred {
            for slot in &hyp.case_slots {
                let (w1_surf, w1_lemma) = self.case_slot_word(slot);
                if w1_surf.is_empty() {
                    continue;
                }
                // The immediate pair above already scored this argument.
                let duplicate = immediate
                    && slot.particle == bridge
                    && prev.is_some_and(|(surf, _)| surf == w1_surf);
                if duplicate {
                    continue;
                }
                delta += Self::colloc_pair_delta(
                    params,
                    col,
                    (w1_surf, w1_lemma),
                    &slot.particle,
                    curr,
                );
                counted += 1;
            }
        }
        (delta, counted)
    }

    /// Recompute a finished path's whole `case_slot_collocation` score.
    ///
    /// This is the exact Pass 1 walk replayed on a settled edge sequence: the
    /// same slot buffer, the same predicate checks and the same "only 連体/`と`
    /// bridges pair directly with the following noun" rule, so the two passes can
    /// never disagree on `(汽車, が, 出る)`.
    #[allow(clippy::too_many_arguments)]
    fn case_slot_colloc_walk(
        &self,
        params: &DecoderParams,
        col: &SparseCollocation,
        reading: &str,
        char_bytes: &[usize],
        arena: &[LatticeEdge],
        edges: &[u32],
        left: &LeftContextInput,
    ) -> CaseSlotWalk {
        let n = edges.len();
        let mut walk = CaseSlotWalk {
            total: 0.0,
            pairs: 0,
            edge_in: vec![0.0f64; n],
            edge_out: vec![0.0f64; n],
            slots_at: Vec::with_capacity(n),
        };

        let mut slots: Vec<CaseSlot> = Vec::new();
        let mut bridge = String::new();
        let mut prev: Option<(String, String)> = None;
        let mut prev_surface_id: i32 = -1;
        let mut prev_pos: Option<usize> = None;
        if !left.seed_surface.is_empty() {
            prev = Some((
                left.seed_surface.to_string(),
                left.seed_lemma.to_string(),
            ));
            bridge = left.seed_particle.to_string();
            if !bridge.is_empty() && !ends_adnominal(&bridge) {
                slots.push(CaseSlot {
                    particle: bridge.clone(),
                    surface_id: -1,
                    init_surface: left.seed_surface.to_string(),
                    init_lemma: left.seed_lemma.to_string(),
                });
            }
        }

        for (pos_i, &e_idx) in edges.iter().enumerate() {
            walk.slots_at.push(slots.clone());

            let edge = &arena[e_idx as usize];
            if edge.punct {
                prev = None;
                prev_surface_id = -1;
                prev_pos = None;
                bridge.clear();
                slots.clear();
                continue;
            }
            if !(self.is_content(edge) && edge.surface_id >= 0) {
                if self.is_particle(edge) {
                    bridge.push_str(self.edge_surface(edge, reading, char_bytes));
                    if bridge.chars().count() > 3 {
                        bridge = last_n_chars(&bridge, 3);
                    }
                }
                continue;
            }

            let word = (
                self.edge_surface(edge, reading, char_bytes).to_string(),
                self.edge_lemma(edge).to_string(),
            );
            let pred = self.is_predicate(edge);
            let immediate = !bridge.is_empty() && (pred || ends_adnominal(&bridge));
            if immediate {
                if let Some((ref w1_surf, ref w1_lemma)) = prev {
                    let delta = Self::colloc_pair_delta(
                        params,
                        col,
                        (w1_surf, w1_lemma),
                        &bridge,
                        (&word.0, &word.1),
                    );
                    walk.edge_in[pos_i] += delta;
                    // Only a real path word opens the pair; a left-seed host has
                    // no position, so it is credited to the total alone.
                    if let Some(host) = prev_pos {
                        walk.edge_out[host] += delta;
                    }
                    walk.total += delta;
                    walk.pairs += 1;
                }
            }
            if pred {
                for slot in &slots {
                    let (w1_surf, w1_lemma) = self.case_slot_word(slot);
                    if w1_surf.is_empty() {
                        continue;
                    }
                    let duplicate = immediate
                        && slot.particle == bridge
                        && prev.as_ref().is_some_and(|(surf, _)| surf == w1_surf);
                    if duplicate {
                        continue;
                    }
                    let delta = Self::colloc_pair_delta(
                        params,
                        col,
                        (w1_surf, w1_lemma),
                        &slot.particle,
                        (&word.0, &word.1),
                    );
                    walk.edge_in[pos_i] += delta;
                    walk.total += delta;
                    walk.pairs += 1;
                }
                // The predicate spends every local case slot; `が`/`は` survive
                // a て-form subordinate verb until a new subject or the end.
                slots.retain(|slot| is_theme_particle(&slot.particle));
            } else if !bridge.is_empty() && !ends_adnominal(&bridge) {
                // `名詞 + 格助詞` opens an argument instead of pairing with the
                // next noun, so `(公演, を, 劇場)` is never scored.  The slot
                // belongs to the noun the bridge follows, not to `edge`; a
                // left-context seed has no `surface_id`, so its strings carry it.
                let seed = prev_pos.is_none();
                let (init_surface, init_lemma) = match prev {
                    Some((ref surface, ref lemma)) if seed => (surface.clone(), lemma.clone()),
                    _ => (String::new(), String::new()),
                };
                add_case_slot(
                    &mut slots,
                    CaseSlot {
                        particle: bridge.clone(),
                        surface_id: if seed { -1 } else { prev_surface_id },
                        init_surface,
                        init_lemma,
                    },
                );
            }
            prev = Some(word);
            prev_surface_id = edge.surface_id;
            prev_pos = Some(pos_i);
            bridge.clear();
        }
        walk
    }

    #[inline]
    fn semantic_pos_weight(&self, edge: &LatticeEdge, apply_pos: bool) -> f64 {
        if !apply_pos || self.pos_weights.is_empty() {
            return 1.0;
        }
        self.pos_weights
            .get(edge.left_id as usize)
            .copied()
            .unwrap_or(1.0) as f64
    }

    #[inline]
    fn edge_surface<'a>(
        &'a self,
        edge: &'a LatticeEdge,
        reading: &'a str,
        char_bytes: &'a [usize],
    ) -> &'a str {
        if edge.surface_id == SYNTH_SURFACE_ID {
            edge.synth_surface.as_deref().unwrap_or("")
        } else if edge.surface_id >= 0 {
            self.index.surface(edge.surface_id as u32)
        } else {
            &reading[char_bytes[edge.start]..char_bytes[edge.end]]
        }
    }

    #[inline]
    fn edge_lemma(&self, edge: &LatticeEdge) -> &str {
        if edge.surface_id >= 0 {
            self.index.lemma(edge.surface_id as u32)
        } else {
            ""
        }
    }

    /// Word cost after the `word_cost_transform` shape and `word_cost_scale`.
    #[inline]
    fn shaped_word_cost(params: &DecoderParams, word_cost: i32) -> f64 {
        let raw = word_cost.max(0) as f64;
        let shaped = match params.word_cost_transform {
            1 => raw.sqrt() * 30.0,
            2 => (raw + 1.0).ln() * 150.0,
            _ => raw,
        };
        params.word_cost_scale * shaped
    }

    /// Compress `cost` toward `floor` (the cheapest candidate of the same span):
    /// the first `band` units survive verbatim, anything above is soft-capped at
    /// `cap` via `cap * tanh(excess / cap)`.  Monotone in `cost`, so ordering is
    /// preserved; only the magnitude of a large gap shrinks.
    #[inline]
    pub fn saturate_span_cost(cost: f64, floor: f64, cap: f64, band: f64) -> f64 {
        if !floor.is_finite() || cap <= 0.0 || cost <= floor {
            return cost;
        }
        let excess = cost - floor;
        if excess <= band {
            return cost;
        }
        floor + band + cap * ((excess - band) / cap).tanh()
    }

    /// Mozc cost of `edge` given its left neighbour: the shaped, scaled dictionary
    /// word cost, plus the unscaled connection cost.
    #[inline]
    fn edge_mozc_cost(&self, params: &DecoderParams, edge: &LatticeEdge, prev_right: u16) -> f64 {
        Self::shaped_word_cost(params, edge.word_cost)
            + self.connection_cost(prev_right, edge.left_id) as f64
    }

    /// Cheapest Mozc cost in `bucket` for the span ending at `end`, that
    /// span-winner's `sem_id` and functional-POS flag, and the cheapest
    /// `sem_id >= 0` cost in it.
    ///
    /// Ties keep the first candidate in lattice order.
    fn span_mozc_stats(
        &self,
        params: &DecoderParams,
        bucket: &[LatticeEdge],
        end: usize,
        prev_right: u16,
    ) -> (f64, i32, f64, bool) {
        let mut best = f64::INFINITY;
        let mut best_sem = -1;
        let mut best_is_func = false;
        let mut min_indexed = f64::INFINITY;
        for cand in bucket.iter().filter(|cand| cand.end == end) {
            let cost = self.edge_mozc_cost(params, cand, prev_right);
            if cost < best {
                best = cost;
                best_sem = cand.sem_id;
                best_is_func = self.is_functional(cand);
            }
            if cand.sem_id >= 0 && cost < min_indexed {
                min_indexed = cost;
            }
        }
        (best, best_sem, min_indexed, best_is_func)
    }

    /// Whether the P0 unindexed / dominant-Mozc / functional-word protections
    /// suppress the semantic override of a candidate inside its `(start, end)`
    /// span.
    ///
    /// `best_is_func` / `cand_is_func` describe the span's cheapest candidate and
    /// the candidate being scored, so a cheaper functional word can hold its
    /// span against a content word that only has semantics on its side.  Both
    /// are `false` when `pos_is_func` is empty, which leaves the rules inert.
    #[inline]
    fn func_protects(
        params: &DecoderParams,
        best_path_mozc: f64,
        best_is_func: bool,
        cand_path_mozc: f64,
        cand_is_func: bool,
        colloc_delta: f64,
    ) -> bool {
        params.protect_unindexed_margin > 0.0
            && best_is_func
            && !cand_is_func
            && colloc_delta <= 0.0
            && cand_path_mozc - best_path_mozc >= params.protect_unindexed_margin * 0.5
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn span_protects(
        params: &DecoderParams,
        best_mozc: f64,
        best_sem: i32,
        min_indexed_mozc: f64,
        cand_mozc: f64,
        colloc_delta: f64,
        best_is_func: bool,
        cand_is_func: bool,
    ) -> bool {
        if params.protect_unindexed_margin > 0.0 && best_sem < 0 {
            let min_indexed = min_indexed_mozc;
            if !min_indexed.is_finite()
                || min_indexed - best_mozc >= params.protect_unindexed_margin
            {
                return true;
            }
        }
        if params.dominant_mozc_margin > 0.0
            && cand_mozc - best_mozc > params.dominant_mozc_margin
            && colloc_delta <= 0.0
        {
            return true;
        }
        // A cheaper functional word (`いや` 接続詞 over `嫌` 名詞) that is only
        // half a margin ahead still wins: a content reading needs a collocation
        // pair to justify overtaking it, semantic cosine alone is not evidence.
        Self::func_protects(
            params,
            best_mozc,
            best_is_func,
            cand_mozc,
            cand_is_func,
            colloc_delta,
        )
    }

    /// Whether a candidate's cosine similarity is clamped at `0.0`.
    ///
    /// `sem_nonneg_mode == 2` keeps negative cosine as repulsive evidence as long
    /// as every non-unknown candidate of the `(start, end)` span is indexed, and
    /// only clamps when the span also holds an unindexed spelling whose
    /// similarity is pure noise.
    #[inline]
    fn sem_clamps(params: &DecoderParams, span: &[LatticeEdge], end: usize) -> bool {
        match params.sem_nonneg_mode {
            1 => true,
            2 => span
                .iter()
                .any(|cand| cand.end == end && cand.sem_id < 0 && !cand.unknown),
            _ => params.sem_nonneg,
        }
    }

    /// True when the `(start, end)` span holds at least two competing indexed
    /// candidates, the only place the T3-1 residual carries evidence.
    ///
    /// A span with a single indexed surface (or none) is not a homophone choice,
    /// so paying for the MLP there would only perturb Mozc for nothing.
    fn span_has_competing_homophones(span: &[LatticeEdge], end: usize) -> bool {
        let mut first: Option<(i32, &str)> = None;
        for cand in span {
            if cand.end == end && !cand.unknown && cand.sem_id >= 0 {
                // 合成エッジは `surface_id` が共通なので、表記そのもので区別する。
                let key = (
                    cand.surface_id,
                    cand.synth_surface.as_deref().unwrap_or(""),
                );
                match first {
                    None => first = Some(key),
                    Some(prev) if prev != key => return true,
                    Some(_) => {}
                }
            }
        }
        false
    }

    /// Rebuild the Pass 1 base score of a finished path from scratch.
    ///
    /// Pass 1 accumulates `-mozc_scale * (shaped word cost + connection)` and
    /// `boundary_weight * (log P(start) + log P(end))` per edge, then the `EOS`
    /// tail.  Recomputing it along the reselected path (instead of patching a
    /// per-position delta) keeps a multi-position reselection drift free.
    fn path_base_score(
        &self,
        params: &DecoderParams,
        boundary_logs: &[f64],
        buckets: &[Vec<LatticeEdge>],
        arena: &[LatticeEdge],
        edges: &[u32],
        bos_prev_right: u16,
    ) -> f64 {
        let mut base = 0.0f64;
        let mut prev_right = bos_prev_right;
        for &e_idx in edges {
            let edge = &arena[e_idx as usize];
            let mut mozc = self.edge_mozc_cost(params, edge, prev_right);
            if params.span_cost_saturate > 0.0 && self.is_content(edge) {
                if let Some(bucket) = buckets.get(edge.start) {
                    let mut floor = f64::INFINITY;
                    let mut floor_is_content = false;
                    for cand in bucket.iter().filter(|cand| cand.end == edge.end) {
                        let cost = self.edge_mozc_cost(params, cand, prev_right);
                        if cost < floor {
                            floor = cost;
                            floor_is_content = self.is_content(cand);
                        }
                    }
                    if floor_is_content {
                        mozc = Self::saturate_span_cost(
                            mozc,
                            floor,
                            params.span_cost_saturate,
                            params.span_cost_deadband.max(0.0),
                        );
                    }
                }
            }
            base -= params.mozc_scale * mozc;
            if params.use_boundary && params.boundary_weight != 0.0 {
                base += params.boundary_weight
                    * (boundary_logs[edge.start] + boundary_logs[edge.end]);
            }
            prev_right = edge.right_id;
        }
        base -= params.mozc_scale * self.connection_cost(prev_right, EOS_LEFT_ID) as f64;
        if params.use_boundary && params.boundary_weight != 0.0 {
            if let Some(log) = boundary_logs.last() {
                base += params.boundary_weight * log;
            }
        }
        base
    }

    #[allow(clippy::too_many_arguments)]
    fn build_lattice(
        &self,
        reading: &str,
        char_bytes: &[usize],
        params: &DecoderParams,
        boundaries: &[f32],
        katakana_probs: &[f32],
        overlay: Option<&DecodeOverlay>,
        hints: &DecodeHints<'_>,
    ) -> (Vec<Vec<LatticeEdge>>, Vec<LatticeEdge>, Vec<Vec<u32>>) {
        let len = char_bytes.len() - 1;
        // 有効なピンだけを取り出す。無効なピン（区間が空・読み長を超える・
        // 表記が空）や、先に採用したピンと重複するピンは安全にスキップする。
        let mut pins: Vec<(usize, usize, &str)> = Vec::new();
        for pin in hints.pinned_spans {
            if pin.start >= pin.end || pin.end > len || pin.surface.is_empty() {
                continue;
            }
            if pins
                .iter()
                .any(|&(ps, pe, _)| pin.start < pe && ps < pin.end)
            {
                continue;
            }
            pins.push((pin.start, pin.end, pin.surface.as_str()));
        }
        // 学習で足した語は `.nv2b` の最長読みより長いことがある。
        let overlay_max = overlay.map_or(0, |ov| ov.max_reading_chars);
        let max_len = if params.max_reading_len > 0 {
            params
                .max_reading_len
                .min(self.index.max_reading_chars.max(overlay_max))
        } else {
            self.index.max_reading_chars.max(overlay_max)
        };
        let mut buckets = vec![Vec::new(); len];
        let mut arena = Vec::new();
        let mut bucket_edge_ids = vec![Vec::new(); len];

        for start in 0..len {
            let limit = len.min(start + max_len);
            for end in (start + 1)..=limit {
                let sub = &reading[char_bytes[start]..char_bytes[end]];
                // A hard punctuation boundary forbids any multi-char span that
                // crosses punctuation: only the punctuation edge itself covers it.
                if params.punct_hard_boundary && sub.chars().any(is_punct_char) {
                    continue;
                }
                let (entry_start, entry_end) = self.index.get_range(sub);
                for entry_idx in entry_start..entry_end {
                    let entry = self.index.entry(entry_idx as usize);
                    let mut word_cost = entry.word_cost;
                    if params.single_char_cost_floor > 0
                        && word_cost < params.single_char_cost_floor
                        && self.index.surface(entry.surface_id).chars().count() == 1
                    {
                        // `区` (cost 1) must not outbid `矩形` by splitting 矩形状.
                        word_cost = params.single_char_cost_floor;
                    }
                    let edge = LatticeEdge {
                        start,
                        end,
                        surface_id: entry.surface_id as i32,
                        left_id: entry.left_id,
                        right_id: entry.right_id,
                        word_cost,
                        sem_id: entry.sem_id,
                        ortho_group: self.index.ortho_group(entry_idx as usize),
                        unknown: false,
                        punct: false,
                        synth_surface: None,
                        matched_reading: None,
                    };
                    let idx = arena.len() as u32;
                    arena.push(edge.clone());
                    buckets[start].push(edge);
                    bucket_edge_ids[start].push(idx);
                }

                // 学習オーバーレイ: 既知語はコストと意味 ID を差し替え、
                // `.nv2b` に無い登録語は合成エッジとしてラティスへ足す。
                if let Some(ov) = overlay {
                    if let Some(words) = ov.by_reading.get(sub) {
                        for word in words {
                            let mut found = false;
                            for k in 0..buckets[start].len() {
                                let surface_id = buckets[start][k].surface_id;
                                if buckets[start][k].end != end || surface_id < 0 {
                                    continue;
                                }
                                if self.index.surface(surface_id as u32) != &*word.surface {
                                    continue;
                                }
                                found = true;
                                if word.dynamic {
                                    // 同じ表記の静的エッジがあるなら二重に足さない。
                                    continue;
                                }
                                let arena_idx = bucket_edge_ids[start][k] as usize;
                                for edge in [&mut arena[arena_idx], &mut buckets[start][k]] {
                                    edge.word_cost =
                                        (edge.word_cost + word.cost_or_delta).clamp(1, 16000);
                                    if word.virt_sem_id >= 0 {
                                        edge.sem_id = word.virt_sem_id;
                                    }
                                }
                            }
                            if word.dynamic && !found {
                                let edge = LatticeEdge {
                                    start,
                                    end,
                                    surface_id: SYNTH_SURFACE_ID,
                                    left_id: word.pos_id,
                                    right_id: word.pos_id,
                                    word_cost: word.cost_or_delta.clamp(1, 16000),
                                    sem_id: word.virt_sem_id,
                                    ortho_group: -1,
                                    unknown: false,
                                    punct: false,
                                    synth_surface: Some(word.surface.to_string()),
                                    matched_reading: None,
                                };
                                let idx = arena.len() as u32;
                                arena.push(edge.clone());
                                buckets[start].push(edge);
                                bucket_edge_ids[start].push(idx);
                            }
                        }
                    }
                }

                // ソフト代替読み（`SoftReadingAlt`）: 主読みの 1 箇所だけを
                // `alt` に差し替えた読みで辞書・オーバーレイを引き、ペナルティ
                // 付きのエッジを同じスパンへ足す。置換は 1 エッジにつき 1 箇所
                // まで（組み合わせ爆発を防ぐ）。ピンと交わるスパンでは展開しない。
                if !hints.soft_alts.is_empty()
                    && !pins.iter().any(|&(ps, pe, _)| start < pe && ps < end)
                {
                    for alt in hints.soft_alts {
                        if alt.penalty < 0
                            || alt.start < start
                            || alt.end > end
                            || alt.end <= alt.start
                        {
                            continue;
                        }
                        let alt_reading = format!(
                            "{}{}{}",
                            &reading[char_bytes[start]..char_bytes[alt.start]],
                            alt.alt,
                            &reading[char_bytes[alt.end]..char_bytes[end]]
                        );
                        if alt_reading == sub {
                            continue;
                        }
                        self.push_soft_alt_edges(
                            reading,
                            char_bytes,
                            start,
                            end,
                            &alt_reading,
                            alt.penalty,
                            params,
                            overlay,
                            &mut buckets,
                            &mut arena,
                            &mut bucket_edge_ids,
                        );
                    }
                }
            }
            let is_punct = params.punct_hard_boundary
                && reading[char_bytes[start]..char_bytes[start + 1]]
                    .chars()
                    .next()
                    .is_some_and(is_punct_char);
            let oov = LatticeEdge {
                start,
                end: start + 1,
                surface_id: OOV_SURFACE_ID,
                left_id: 0,
                right_id: 0,
                // Punctuation is carried by the lattice, not penalized as OOV.
                word_cost: if is_punct { 0 } else { params.unknown_cost },
                sem_id: -1,
                ortho_group: -1,
                unknown: true,
                punct: is_punct,
                synth_surface: None,
                matched_reading: None,
            };
            let idx = arena.len() as u32;
            arena.push(oov.clone());
            buckets[start].push(oov);
            bucket_edge_ids[start].push(idx);

            if params.katakana_t13n_cost > 0 {
                self.push_katakana_t13n(
                    reading,
                    char_bytes,
                    start,
                    len,
                    max_len,
                    params,
                    boundaries,
                    katakana_probs,
                    &mut buckets,
                    &mut arena,
                    &mut bucket_edge_ids,
                );
            }
            if params.numeral_t13n_cost > 0 {
                self.push_numeral_t13n(
                    reading,
                    char_bytes,
                    start,
                    len,
                    params,
                    &mut buckets,
                    &mut arena,
                    &mut bucket_edge_ids,
                );
            }
        }

        if !pins.is_empty() {
            // ピンを跨ぐ／部分重複するスパンのエッジは一切落とし（OOV・
            // katakana_t13n・numeral_t13n・オーバーレイを含む）、ピンと完全一致
            // するスパンでは表記が `surface` と一致するエッジだけを残す。
            for bucket in buckets.iter_mut() {
                bucket.retain(|edge| {
                    if pins.iter().any(|&(ps, pe, _)| {
                        edge.start < pe && ps < edge.end && !(edge.start == ps && edge.end == pe)
                    }) {
                        return false;
                    }
                    match pins
                        .iter()
                        .find(|&&(ps, pe, _)| ps == edge.start && pe == edge.end)
                    {
                        Some(&(_, _, psurf)) => {
                            self.edge_surface(edge, reading, char_bytes) == psurf
                        }
                        None => true,
                    }
                });
            }
            // 一致するエッジが 1 本も無いピン（辞書外のカタカナ・数詞・英語・
            // ひらがな等のピン留め）には合成エッジを 1 本立てる。
            for &(ps, pe, psurf) in &pins {
                if !buckets[ps].iter().any(|edge| edge.end == pe) {
                    let edge = self.pinned_synth_edge(ps, pe, psurf, params);
                    buckets[ps].push(edge);
                }
            }
            // フィルタ後の buckets から arena と bucket_edge_ids を組み直す。
            // arena の添字は bucket_edge_ids 経由でしか参照されないので、
            // ここで付け直せば Pass 2 の再選択もフィルタ後の buckets だけを
            // 参照し、ピンは自然に守られる。
            arena.clear();
            for start in 0..len {
                bucket_edge_ids[start].clear();
                for edge in std::mem::take(&mut buckets[start]) {
                    let idx = arena.len() as u32;
                    arena.push(edge.clone());
                    buckets[start].push(edge);
                    bucket_edge_ids[start].push(idx);
                }
            }
        }
        (buckets, arena, bucket_edge_ids)
    }

    /// ピン留め区間 `(start, end)` に一致するエッジが 1 本も無かったときの
    /// 合成エッジ（`SYNTH_SURFACE_ID`）。表層ハッシュに表記が載っていればその
    /// エントリの意味 ID・品詞 ID・コストを引き継ぎ、無ければカタカナ名詞の
    /// 品詞 ID と固定コスト 1000 のフォールバックにする。
    fn pinned_synth_edge(
        &self,
        start: usize,
        end: usize,
        surface: &str,
        params: &DecoderParams,
    ) -> LatticeEdge {
        let (left_id, right_id, sem_id, word_cost) =
            match self.surface_hash().get(&self.index, surface) {
                Some(entry_idx) => {
                    let entry = self.index.entry(entry_idx);
                    (
                        entry.left_id,
                        entry.right_id,
                        entry.sem_id,
                        entry.word_cost.max(1),
                    )
                }
                None => (
                    params.katakana_noun_id,
                    params.katakana_noun_id,
                    -1,
                    1000,
                ),
            };
        LatticeEdge {
            start,
            end,
            surface_id: SYNTH_SURFACE_ID,
            left_id,
            right_id,
            word_cost,
            sem_id,
            ortho_group: -1,
            unknown: false,
            // ピン留めされた句読点区間が punct_hard_boundary で潰れないよう、
            // 句読点だけの表記は硬い境界のまま残す。
            punct: params.punct_hard_boundary && surface.chars().all(is_punct_char),
            synth_surface: Some(surface.to_string()),
            matched_reading: None,
        }
    }

    /// スパン `(start, end)` に、同じ `(end, 表記, left_id, right_id)` で
    /// `cost` 以下のエッジが既にあるか（ソフト代替読みの重複追加防止）。
    #[allow(clippy::too_many_arguments)]
    fn span_has_cheaper_edge(
        &self,
        bucket: &[LatticeEdge],
        end: usize,
        surface: &str,
        left_id: u16,
        right_id: u16,
        cost: i32,
        reading: &str,
        char_bytes: &[usize],
    ) -> bool {
        bucket.iter().any(|edge| {
            edge.end == end
                && edge.left_id == left_id
                && edge.right_id == right_id
                && edge.word_cost <= cost
                && self.edge_surface(edge, reading, char_bytes) == surface
        })
    }

    /// `alt_reading` の辞書エントリとオーバーレイ語を、ペナルティ付きの
    /// ソフト代替読みエッジとしてスパン `(start, end)` へ追加する。
    ///
    /// 主読み側に同じ `(end, 表記, left_id, right_id)` がより安い（または同額の）
    /// コストで既にあるときは重複して追加しない。追加するエッジは
    /// `matched_reading = Some(alt_reading)` を持つ。
    #[allow(clippy::too_many_arguments)]
    fn push_soft_alt_edges(
        &self,
        reading: &str,
        char_bytes: &[usize],
        start: usize,
        end: usize,
        alt_reading: &str,
        penalty: i32,
        params: &DecoderParams,
        overlay: Option<&DecodeOverlay>,
        buckets: &mut [Vec<LatticeEdge>],
        arena: &mut Vec<LatticeEdge>,
        bucket_edge_ids: &mut [Vec<u32>],
    ) {
        let (entry_start, entry_end) = self.index.get_range(alt_reading);
        for entry_idx in entry_start..entry_end {
            let entry = self.index.entry(entry_idx as usize);
            let surface = self.index.surface(entry.surface_id);
            let mut base_cost = entry.word_cost;
            if params.single_char_cost_floor > 0
                && base_cost < params.single_char_cost_floor
                && surface.chars().count() == 1
            {
                base_cost = params.single_char_cost_floor;
            }
            let word_cost = (base_cost + penalty).clamp(1, 16000);
            if self.span_has_cheaper_edge(
                &buckets[start],
                end,
                surface,
                entry.left_id,
                entry.right_id,
                word_cost,
                reading,
                char_bytes,
            ) {
                continue;
            }
            let edge = LatticeEdge {
                start,
                end,
                surface_id: entry.surface_id as i32,
                left_id: entry.left_id,
                right_id: entry.right_id,
                word_cost,
                sem_id: entry.sem_id,
                ortho_group: self.index.ortho_group(entry_idx as usize),
                unknown: false,
                punct: false,
                synth_surface: None,
                matched_reading: Some(alt_reading.to_string()),
            };
            let idx = arena.len() as u32;
            arena.push(edge.clone());
            buckets[start].push(edge);
            bucket_edge_ids[start].push(idx);
        }
        let Some(ov) = overlay else {
            return;
        };
        let Some(words) = ov.by_reading.get(alt_reading) else {
            return;
        };
        for word in words {
            if word.dynamic {
                let word_cost = (word.cost_or_delta + penalty).clamp(1, 16000);
                if self.span_has_cheaper_edge(
                    &buckets[start],
                    end,
                    &word.surface,
                    word.pos_id,
                    word.pos_id,
                    word_cost,
                    reading,
                    char_bytes,
                ) {
                    continue;
                }
                let edge = LatticeEdge {
                    start,
                    end,
                    surface_id: SYNTH_SURFACE_ID,
                    left_id: word.pos_id,
                    right_id: word.pos_id,
                    word_cost,
                    sem_id: word.virt_sem_id,
                    ortho_group: -1,
                    unknown: false,
                    punct: false,
                    synth_surface: Some(word.surface.to_string()),
                    matched_reading: Some(alt_reading.to_string()),
                };
                let idx = arena.len() as u32;
                arena.push(edge.clone());
                buckets[start].push(edge);
                bucket_edge_ids[start].push(idx);
            } else {
                // 既知語のコスト差分は、この代替読みから作った静的エッジへ
                // 加算する（主読みのエッジには触れない）。
                for k in 0..buckets[start].len() {
                    let edge = &buckets[start][k];
                    if edge.end != end
                        || edge.surface_id < 0
                        || edge.matched_reading.as_deref() != Some(alt_reading)
                        || self.index.surface(edge.surface_id as u32) != &*word.surface
                    {
                        continue;
                    }
                    let arena_idx = bucket_edge_ids[start][k] as usize;
                    for e in [&mut arena[arena_idx], &mut buckets[start][k]] {
                        e.word_cost = (e.word_cost + word.cost_or_delta).clamp(1, 16000);
                        if word.virt_sem_id >= 0 {
                            e.sem_id = word.virt_sem_id;
                        }
                    }
                }
            }
        }
    }

    /// Synthesize katakana T13N candidates for `start`.
    ///
    /// Two triggers, both priced at `katakana_t13n_cost` unless the dictionary
    /// already covers that exact surface in this bucket:
    ///
    /// * **legacy** -- a hiragana span that contains `ー` has no dictionary entry
    ///   in practice (`まくねーあ`, `こーぽれーと`), so it becomes one katakana
    ///   echo unless the dictionary can split the span into words
    ///   (`ぼーるなし`), which is ordinary text rather than a loanword.
    /// * **T3-2 neural** -- the boundary model's auxiliary katakana head scores
    ///   every character, and a span the head is confident about is synthesized
    ///   even without a `ー` (`てんとうむし` -> `テントウムシ`, `ほこり` ->
    ///   `ホコリ`).  A dictionary split must *not* veto it: `てんとう` + `むし`
    ///   is exactly the multi-token reading the echo has to beat.  The echo is
    ///   priced down by `katakana_prob_bonus` in proportion to how far its mean
    ///   probability exceeds the threshold, floored at 1200.
    #[allow(clippy::too_many_arguments)]
    fn push_katakana_t13n(
        &self,
        reading: &str,
        char_bytes: &[usize],
        start: usize,
        len: usize,
        max_len: usize,
        params: &DecoderParams,
        boundaries: &[f32],
        katakana_probs: &[f32],
        buckets: &mut [Vec<LatticeEdge>],
        arena: &mut Vec<LatticeEdge>,
        bucket_edge_ids: &mut [Vec<u32>],
    ) {
        // A katakana echo is not a dictionary row, so the index's longest reading
        // does not bound it: `てんとうむし` is six characters even when no entry
        // reads that long. The legacy `ー` rule keeps its index-derived limit so
        // Phase C parity stays exact.
        let span_cap = len.min(start + 12);
        let legacy_limit = span_cap.min(start + max_len);
        // Only a per-character probability row that covers the whole reading can
        // drive the neural trigger.
        let neural = params.katakana_prob_threshold > 0.0 && katakana_probs.len() == len;
        let threshold = params.katakana_prob_threshold;
        let limit = if neural { span_cap } else { legacy_limit };
        let use_bound_gate = neural && params.use_boundary && boundaries.len() == len + 1;
        if use_bound_gate && boundaries[start] < 0.35 {
            return;
        }
        for end in (start + 2)..=limit {
            if use_bound_gate && boundaries[end] < 0.35 {
                continue;
            }
            let sub = &reading[char_bytes[start]..char_bytes[end]];
            if !sub
                .chars()
                .all(|ch| ('\u{3041}'..='\u{3096}').contains(&ch) || ch == 'ー')
            {
                continue;
            }
            let kata = hira_to_kata(sub);
            let covered = buckets[start].iter().any(|edge| {
                edge.end == end
                    && if edge.surface_id == SYNTH_SURFACE_ID {
                        edge.synth_surface.as_deref() == Some(kata.as_str())
                    } else {
                        edge.surface_id >= 0 && self.index.surface(edge.surface_id as u32) == kata
                    }
            });
            if covered {
                continue;
            }
            let mut word_cost: Option<i32> = None;
            if !neural
                && end <= legacy_limit
                && sub.contains('ー')
                && !self.span_has_dictionary_split(reading, char_bytes, start, end)
            {
                word_cost = Some(params.katakana_t13n_cost);
            }
            if word_cost.is_none() && neural {
                let has_common_dict = buckets[start].iter().any(|edge| {
                    edge.end == end && !edge.unknown && edge.word_cost < 4800
                });
                if !has_common_dict {
                    let probs = &katakana_probs[start..end];
                    let count = probs.len() as f64;
                    let mean_p = probs.iter().map(|&p| p as f64).sum::<f64>() / count;
                    let min_p = probs
                        .iter()
                        .copied()
                        .fold(f32::INFINITY, f32::min) as f64;
                    let enough = (end - start) >= 3 || mean_p >= threshold.max(0.95);
                    if enough && mean_p >= threshold && min_p >= threshold * 0.65 {
                        let base = params.katakana_t13n_cost as f64;
                        let floor = 1200.0f64.min(base);
                        let priced = (base - params.katakana_prob_bonus * (mean_p - threshold))
                            .round()
                            .clamp(floor, base);
                        word_cost = Some(priced as i32);
                    }
                }
            }
            let Some(word_cost) = word_cost else {
                continue;
            };
            let edge = LatticeEdge {
                start,
                end,
                surface_id: SYNTH_SURFACE_ID,
                left_id: params.katakana_noun_id,
                right_id: params.katakana_noun_id,
                word_cost,
                sem_id: -1,
                ortho_group: -1,
                unknown: false,
                punct: false,
                synth_surface: Some(kata),
                matched_reading: None,
            };
            let idx = arena.len() as u32;
            arena.push(edge.clone());
            buckets[start].push(edge);
            bucket_edge_ids[start].push(idx);
        }
    }

    /// Synthesize Arabic-digit candidates for a hiragana numeral span.
    ///
    /// Mozc ships `3` for `さん` and `十` for `じゅう`, but never the composed
    /// `30`, `300` or `2005`, so `さんじゅう` lands on `3重` and `にせんご` on
    /// `2千5`.  Every span that parses as a numeral of at least ten gets one
    /// digit edge priced at `numeral_t13n_cost`; single digits are left to the
    /// dictionary, which already covers them (`に` -> `2`, `ご` -> `5`).
    #[allow(clippy::too_many_arguments)]
    fn push_numeral_t13n(
        &self,
        reading: &str,
        char_bytes: &[usize],
        start: usize,
        len: usize,
        params: &DecoderParams,
        buckets: &mut [Vec<LatticeEdge>],
        arena: &mut Vec<LatticeEdge>,
        bucket_edge_ids: &mut [Vec<u32>],
    ) {
        // Number readings are not dictionary rows, so the index's longest
        // reading does not bound them; 24 kana covers `にせんごねん` style dates.
        let limit = len.min(start + 24);
        // Only the *longest* numeral starting here is a real number: `せんきゅう`
        // before `ひゃく` is 1900 in progress (1909), not a finished 1009, and a
        // later `じゅう` keeps extending it (1990 -> 1991).
        let mut longest: Option<(usize, u64)> = None;
        for end in (start + 2)..=limit {
            let span = &reading[char_bytes[start]..char_bytes[end]];
            let rest = &reading[char_bytes[end]..];
            if let Some(value) = numeral_value(span) {
                // `きゅうにご` + `めん`（急にごめん → 925面）のように、
                // positional でない桁並びが `めん` 等の直前で一般語と衝突するのを防ぐ。
                let boundary_word_hit = !rest.is_empty()
                    && rest.starts_with("めん")
                    && span.ends_with("ご")
                    && self.index.get_range("ごめん").1 > self.index.get_range("ごめん").0;
                if !boundary_word_hit && is_numeral_follower(rest) {
                    longest = Some((end, value));
                }
            } else if is_counter_follower(rest) {
                if let Some(value) = digit_pair_value(span) {
                    longest = Some((end, value));
                }
            }
        }
        let Some((end, value)) = longest else {
            return;
        };
        if value >= 1_000_000_000 {
            return;
        }
        // `れい` / `ぜろ` read zero, but `れい` is also the word 例; only the
        // bare zero token itself may become an Arabic `0`.
        if value == 0 {
            let span = &reading[char_bytes[start]..char_bytes[end]];
            if span != "れい" && span != "ぜろ" {
                return;
            }
        }
        let digits = value.to_string();
        let covered = buckets[start].iter().any(|edge| {
            edge.end == end
                && if edge.surface_id == SYNTH_SURFACE_ID {
                    edge.synth_surface.as_deref() == Some(digits.as_str())
                } else {
                    edge.surface_id >= 0 && self.index.surface(edge.surface_id as u32) == digits
                }
        });
        if covered {
            return;
        }
        let word_cost = self.numeral_span_cost(params, &buckets[start], end, value);
        let edge = LatticeEdge {
            start,
            end,
            surface_id: SYNTH_SURFACE_ID,
            left_id: params.numeral_noun_id,
            right_id: params.numeral_noun_id,
            word_cost,
            sem_id: -1,
            ortho_group: -1,
            unknown: false,
            punct: false,
            synth_surface: Some(digits),
            matched_reading: None,
        };
        let idx = arena.len() as u32;
        arena.push(edge.clone());
        buckets[start].push(edge);
        bucket_edge_ids[start].push(idx);
    }

    /// Word cost of the synthesized numeral spanning `(start, end)`.
    ///
    /// A composed kanji numeral read the same kana (`三十` 2543, `二十` 2461) is
    /// the number the digits replace, so the digit span is priced just below it.
    /// Everything else keeps the fixed `numeral_t13n_cost` and competes on its
    /// own cost: a base numeral in kanji (`百` 589, `千` 213) is the ordinary
    /// spelling of one digit, and an ordinary word (`戦後` 3470) must win.
    fn numeral_span_cost(
        &self,
        params: &DecoderParams,
        bucket: &[LatticeEdge],
        end: usize,
        value: u64,
    ) -> i32 {
        let mut cost = params.numeral_t13n_cost;
        if value < 10 {
            return cost;
        }
        for edge in bucket
            .iter()
            .filter(|edge| edge.end == end && edge.surface_id >= 0)
        {
            let surface = self.index.surface(edge.surface_id as u32);
            if is_kanji_numeral_surface(surface) && surface.chars().count() > 1 {
                cost = cost.min(edge.word_cost.saturating_sub(1));
            }
        }
        cost
    }

    /// True when the dictionary already splits the span into words.
    ///
    /// `ぼーるなし` is real text (`ぼーる` + `なし`), so echoing it as
    /// `ボールナシ` only steals the following particle; an unregistered
    /// loanword like `こーぽれーと` has no such split and still gets its echo.
    fn span_has_dictionary_split(
        &self,
        reading: &str,
        char_bytes: &[usize],
        start: usize,
        end: usize,
    ) -> bool {
        let mut prefix_hit = false;
        let mut suffix_hit = false;
        for mid in (start + 1)..end {
            let (ps, pe) = self.index.get_range(&reading[char_bytes[start]..char_bytes[mid]]);
            if pe > ps {
                prefix_hit = true;
            }
            let (ss, se) = self.index.get_range(&reading[char_bytes[mid]..char_bytes[end]]);
            if se > ss {
                suffix_hit = true;
            }
            if prefix_hit && suffix_hit {
                return true;
            }
        }
        false
    }

    /// 静的語彙または学習オーバーレイの仮想語彙に載っているか。
    fn sem_indexed(
        tables: &SemanticTables,
        sem_id: i32,
        overlay: Option<&DecodeOverlay>,
    ) -> bool {
        (sem_id >= 0 && (sem_id as usize) < tables.vocab)
            || overlay.is_some_and(|ov| ov.row(sem_id).is_some())
    }

    /// 学習で足した仮想意味ベクトルを持つ候補か。
    ///
    /// 表記揺れの意味タイイングから外す対象になる。
    fn is_virtual(edge: &LatticeEdge, overlay: Option<&DecodeOverlay>) -> bool {
        overlay.is_some_and(|ov| ov.row(edge.sem_id).is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn score_bucket_similarities(
        &self,
        tables: &SemanticTables,
        mode: TableMode,
        ctx_f32: &[f32],
        ctx_i8: &[i8],
        ctx_scale: f32,
        sem_ids: &[i32],
        out_sims: &mut [f32],
        overlay: Option<&DecodeOverlay>,
    ) {
        let d = tables.dim;
        let vocab = tables.vocab;
        match mode {
            TableMode::None => out_sims.fill(0.0),
            TableMode::Int8 => {
                score_candidates_i8_batch(
                    ctx_i8,
                    ctx_scale,
                    &tables.int8_rows,
                    &tables.int8_scales,
                    d,
                    sem_ids,
                    out_sims,
                    self.simd,
                );
            }
            TableMode::Float => {
                if let Some(ref floats) = tables.float_rows {
                    for (&sid, dst) in sem_ids.iter().zip(out_sims.iter_mut()) {
                        if sid >= 0 && (sid as usize) < vocab {
                            let off = (sid as usize) * d;
                            let row = &floats[off..off + d];
                            let mut dot = 0.0f32;
                            for j in 0..d {
                                dot += ctx_f32[j] * row[j];
                            }
                            *dst = dot;
                        } else {
                            *dst = 0.0;
                        }
                    }
                } else {
                    score_candidates_i8_batch(
                        ctx_i8,
                        ctx_scale,
                        &tables.int8_rows,
                        &tables.int8_scales,
                        d,
                        sem_ids,
                        out_sims,
                        self.simd,
                    );
                }
            }
        }
        // 仮想語彙（学習で意味ベクトルを得た語）は静的 Int8 カーネルの外側で
        // `f32` 内積に差し替える。 静的範囲の計算結果には触れない。
        if let Some(ov) = overlay {
            for (&sid, dst) in sem_ids.iter().zip(out_sims.iter_mut()) {
                if let Some(row) = ov.row(sid) {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += ctx_f32[j] * row[j];
                    }
                    *dst = dot;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn single_similarity(
        &self,
        tables: &SemanticTables,
        mode: TableMode,
        ctx_f32: &[f32],
        ctx_i8: &[i8],
        ctx_scale: f32,
        sem_id: i32,
        overlay: Option<&DecodeOverlay>,
    ) -> f32 {
        if let Some(row) = overlay.and_then(|ov| ov.row(sem_id)) {
            let mut dot = 0.0f32;
            for j in 0..tables.dim {
                dot += ctx_f32[j] * row[j];
            }
            return dot;
        }
        if sem_id < 0 || (sem_id as usize) >= tables.vocab {
            return 0.0;
        }
        let d = tables.dim;
        let row = sem_id as usize;
        let off = row * d;
        match mode {
            TableMode::None => 0.0,
            TableMode::Int8 => {
                let acc = dot_i8(ctx_i8, &tables.int8_rows[off..off + d], self.simd);
                (acc as f32) * (ctx_scale * tables.int8_scales[row])
            }
            TableMode::Float => {
                if let Some(ref floats) = tables.float_rows {
                    let cand = &floats[off..off + d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += ctx_f32[j] * cand[j];
                    }
                    dot
                } else {
                    let acc = dot_i8(ctx_i8, &tables.int8_rows[off..off + d], self.simd);
                    (acc as f32) * (ctx_scale * tables.int8_scales[row])
                }
            }
        }
    }

    /// `NV2B` バンドルの全テーブルをゼロコピーで開いたエンジンを作る。
    ///
    /// `nayuta_engine_create`（Python が配列をコピーして渡す経路）と違い、
    /// ここでは読み・辞書・意味テーブル・連接表・同音異義 residual のすべてが
    /// `mmap` した 1 ファイルを指すだけなので、ヒープには `NayutaEngine`
    /// 本体（数百バイト）しか残らない。
    pub fn from_bundle(bundle: &Bundle) -> Result<Self, BundleError> {
        let index = RustReadingIndex::from_bundle(bundle)?;

        let conn_stride = bundle.param_usize(param::CONN_STRIDE);
        let conn: Table<i16> = bundle.table_exact("mozc_conn", conn_stride * conn_stride)?;

        let n_pos = bundle.param_usize(param::N_POS);
        let pos_weights: Table<f32> = bundle.table_exact("pos_weights", n_pos)?;
        let pos_is_func: Table<u8> = bundle.table_exact("pos_is_func", n_pos)?;
        let pos_is_particle: Table<u8> = bundle.table_exact("pos_is_particle", n_pos)?;
        let pos_is_pred: Table<u8> = bundle.table_exact("pos_is_pred", n_pos)?;

        let sem_vocab = bundle.param_usize(param::SEM_VOCAB);
        let sem_dim = bundle.param_usize(param::SEM_DIM);
        let m_left_k = bundle.param_usize(param::M_LEFT_K);
        let m_right_k = bundle.param_usize(param::M_RIGHT_K);
        let tables = if sem_vocab > 0 && sem_dim > 0 {
            let m_left = if m_left_k == 0 {
                None
            } else {
                Some(bundle.table_exact::<f32>("sem_m_left", m_left_k * sem_dim * sem_dim)?)
            };
            let m_right = if m_right_k == 0 {
                None
            } else {
                Some(bundle.table_exact::<f32>("sem_m_right", m_right_k * sem_dim * sem_dim)?)
            };
            Some(SemanticTables {
                dim: sem_dim,
                vocab: sem_vocab,
                max_k: bundle.param_usize(param::SEM_MAX_K).max(1),
                int8_rows: bundle.table_exact("sem_int8_rows", sem_vocab * sem_dim)?,
                int8_scales: bundle.table_exact("sem_int8_scales", sem_vocab)?,
                float_rows: match bundle.optional_table::<f32>("sem_float_rows")? {
                    Some(rows) if rows.len() == sem_vocab * sem_dim => Some(rows),
                    _ => None,
                },
                m_left,
                m_right,
                m_left_k,
                m_right_k,
            })
        } else {
            None
        };

        let n_colloc = bundle.param_usize(param::N_COLLOC);
        let collocation = if n_colloc > 0 {
            Some(SparseCollocation {
                keys: bundle.table_exact("colloc_keys", n_colloc)?,
                scores_f16: bundle.table_exact("colloc_scores", n_colloc)?,
            })
        } else {
            None
        };

        let hr_vocab = bundle.param_usize(param::HR_VOCAB);
        let homophone_residual = if hr_vocab > 0 {
            let hr_sem_dim = bundle.param_usize(param::HR_SEM_DIM);
            let hr_hidden_dim = bundle.param_usize(param::HR_HIDDEN_DIM);
            let hr_res_dim = bundle.param_usize(param::HR_RES_DIM);
            let (entry_q, entry_scales_f16, entry_bias_f16) =
                residual_rows(bundle, hr_vocab, hr_res_dim)?;
            Some(HomophoneResidualTable {
                sem_dim: hr_sem_dim,
                hidden_dim: hr_hidden_dim,
                res_dim: hr_res_dim,
                vocab: hr_vocab,
                max_delta: bundle.param_f64(param::HR_MAX_DELTA_BITS),
                zero_context_invariant: bundle.param_bool(param::HR_ZERO_CONTEXT),
                w1: bundle.table_exact("hr_w1", hr_hidden_dim * 2 * hr_sem_dim)?,
                b1: bundle.table_exact("hr_b1", hr_hidden_dim)?,
                w2: bundle.table_exact("hr_w2", hr_res_dim * hr_hidden_dim)?,
                b2: bundle.table_exact("hr_b2", hr_res_dim)?,
                entry_q,
                entry_scales_f16,
                entry_bias_f16,
            })
        } else {
            None
        };

        Ok(Self {
            index,
            conn,
            conn_stride,
            pos_weights,
            pos_is_func,
            pos_is_particle,
            pos_is_pred,
            tables,
            collocation,
            homophone_residual,
            simd: active_simd_kind(),
            left_context_surfaces: OnceLock::new(),
        })
    }

    /// バンドルを開き、同梱の `decode_profile` から復元した動作点も返す。
    ///
    /// JNI 層（`jni.rs`）がハンドルと動作点を 1 回のオープンで揃えるための経路で、
    /// [`decoder_params_from_bundle`] の結果をそのまま返す。
    pub fn from_bundle_with_profile(
        bundle: &Bundle,
    ) -> Result<(Self, DecoderParams), BundleError> {
        let engine = Self::from_bundle(bundle)?;
        let params = decoder_params_from_bundle(bundle);
        Ok((engine, params))
    }

    /// `reading` の Mozc 候補表記を `(word_cost, surface)` 昇順で最大
    /// `max_cands` 件返す。
    ///
    /// Stage 2（v1 Refiner）が区間候補を作るときと、Android 側がセグメント長を
    /// 変更するときに使う。 同じ表記が複数の品詞行を持つ場合は最小の
    /// `word_cost` を残す（バケット自体が `(word_cost, surface)` 昇順なので
    /// 最初の出現が最小になる）。 未知の読みは空ベクタ。
    pub fn candidates_for(&self, reading: &str, max_cands: usize) -> Vec<(String, i32)> {
        self.candidates_for_with_overlay(reading, max_cands, None)
    }

    /// [`Self::candidates_for`] plus the learned overlay.
    ///
    /// 既知語は学習したコスト差分を足し、学習で覚えた語は候補として加える。
    /// 並びは実効コストの昇順（同コストは表記順）で、`max_cands` で切る。
    pub fn candidates_for_with_overlay(
        &self,
        reading: &str,
        max_cands: usize,
        overlay: Option<&DecodeOverlay>,
    ) -> Vec<(String, i32)> {
        if max_cands == 0 || reading.is_empty() {
            return Vec::new();
        }
        let (start, end) = self.index.get_range(reading);
        let mut picked: Vec<(i32, String)> = Vec::with_capacity((end - start).min(32) as usize);
        for entry_idx in start..end {
            let entry = self.index.entry(entry_idx as usize);
            let surface = self.index.surface(entry.surface_id).to_string();
            if picked.iter().any(|(_, s)| s == &surface) {
                continue;
            }
            picked.push((entry.word_cost, surface));
        }
        if let Some(ov) = overlay {
            if let Some(words) = ov.by_reading.get(reading) {
                for word in words {
                    match picked
                        .iter_mut()
                        .find(|(_, s)| s.as_str() == &*word.surface)
                    {
                        Some(slot) if !word.dynamic => {
                            slot.0 = (slot.0 + word.cost_or_delta).clamp(1, 16000);
                        }
                        Some(_) => {}
                        None if word.dynamic => {
                            picked.push((
                                word.cost_or_delta.clamp(1, 16000),
                                word.surface.to_string(),
                            ));
                        }
                        None => {}
                    }
                }
            }
        }
        picked.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
        picked.truncate(max_cands);
        picked
            .into_iter()
            .map(|(cost, surface)| (surface, cost))
            .collect()
    }

    /// `reading` の Mozc バケットに `surface` が載っているか。
    ///
    /// Android の `shouldAutoLearnUserWord`（学習済み語を辞書既知語と混同しない
    /// 判定）が使う。 読みが未知なら `false`。
    pub fn contains_pair(&self, reading: &str, surface: &str) -> bool {
        let (start, end) = self.index.get_range(reading);
        if end <= start {
            return false;
        }
        (start..end).any(|entry_idx| {
            let entry = self.index.entry(entry_idx as usize);
            self.index.surface(entry.surface_id) == surface
        })
    }

    /// 意味空間の次元（意味テーブルが無ければ `0`）。
    pub fn semantic_dim(&self) -> usize {
        self.tables.as_ref().map_or(0, |tables| tables.dim)
    }

    /// 静的意味語彙数。学習の仮想 ID はこの値から始まる。
    pub fn semantic_vocab(&self) -> usize {
        self.tables.as_ref().map_or(0, |tables| tables.vocab)
    }

    /// `(reading, surface)` の静的意味 ID。
    ///
    /// 辞書に無ければ `None`、載っていても全品詞行が意味ベクトルを持たなければ `Some(-1)`。
    /// 同じ `(reading, surface)` に複数品詞行があるときは、`sem_id >= 0` の行を優先して返す
    /// （先頭の固有名詞行が `-1` でも後続の一般名詞行の事前学習ベクトルを失わないため）。
    pub fn sem_id_of(&self, reading: &str, surface: &str) -> Option<i32> {
        let (start, end) = self.index.get_range(reading);
        let mut found_unindexed = false;
        for entry_idx in start..end {
            let entry = self.index.entry(entry_idx as usize);
            if self.index.surface(entry.surface_id) == surface {
                if entry.sem_id >= 0 {
                    return Some(entry.sem_id);
                }
                found_unindexed = true;
            }
        }
        found_unindexed.then_some(-1)
    }

    /// 静的意味ベクトルの行（正規化前の生値）。
    pub fn semantic_row(&self, sem_id: i32) -> Option<Vec<f32>> {
        let tables = self.tables.as_ref()?;
        if sem_id < 0 || (sem_id as usize) >= tables.vocab {
            return None;
        }
        let d = tables.dim;
        let off = sem_id as usize * d;
        let mut out = vec![0.0f32; d];
        if let Some(ref floats) = tables.float_rows {
            out.copy_from_slice(&floats[off..off + d]);
        } else {
            let scale = tables.int8_scales[sem_id as usize];
            let row = &tables.int8_rows[off..off + d];
            for (value, quantized) in out.iter_mut().zip(row.iter()) {
                *value = *quantized as f32 * scale;
            }
        }
        Some(out)
    }

    /// 左文脈の分割に使う表層ハッシュ表（初回だけ構築する）。
    fn surface_hash(&self) -> &SurfaceHash {
        self.left_context_surfaces
            .get_or_init(|| SurfaceHash::build(&self.index))
    }

    /// 確定済み左文脈 `left_context` を `.nv2b` の表層で最長一致分割し、
    /// Stage 1 へ渡す左文脈データを組む。
    ///
    /// 文脈末尾が助詞（最大 3 文字）で終わるときは直前の内容語を
    /// `seed_surface` / `seed_lemma` に、その助詞を `seed_particle` に回すので、
    /// 「鉄道博物館の」+「きしゃ」のような同音異義語の選択に文脈が効く。
    /// 空文字列や辞書に載らない文脈では [`LeftContextEncoded::default`]
    /// （＝左文脈無し、`seed_right_id = 0`）を返す。
    pub fn encode_left_context(&self, left_context: &str) -> LeftContextEncoded {
        self.encode_left_context_slots(left_context, LEFT_CONTEXT_SLOTS)
    }

    /// [`Self::encode_left_context`] の語数指定版。
    pub fn encode_left_context_slots(
        &self,
        left_context: &str,
        max_slots: usize,
    ) -> LeftContextEncoded {
        let mut encoded = LeftContextEncoded::default();
        if left_context.is_empty() || max_slots == 0 {
            return encoded;
        }
        let table = self.surface_hash();

        // 先に文脈全体で最長一致分割を行う。「こんにちは」や「走った」のように末尾に
        // 助詞と同じ文字を含む 1 語を誤って「こんにち + は」へ引き裂かないため。
        let mut words = self.walk_back(left_context, max_slots + MAX_PARTICLE_CHARS, table);
        if words.is_empty() {
            return encoded;
        }
        // 同じ表記に複数の品詞行（「の」の終助詞と連体化など）があるとき、
        // 直前語との Mozc 連接コストを含めて自然な品詞行へ絞り込む。
        self.disambiguate_word_pos(left_context, &mut words, table);

        // 末尾に辞書未登録の助詞文字列（例: ミニテスト辞書に「を」が無い「汽車を」）が
        // 残っている場合だけ、未一致末尾を助詞として切り出す。
        let mut trailing_right_id = None;
        let mut particle = String::new();
        let last_end = words[0].2;
        if last_end < left_context.len() {
            let tail = &left_context[last_end..];
            if tail.chars().count() <= MAX_PARTICLE_CHARS
                && self.is_particle_surface(tail, table)
            {
                particle = tail.to_string();
            }
        } else {
            // 末尾が辞書語として一致した場合、それが助詞（かつ前に別の語がある）なら
            // seed_particle へ移し、文末の Mozc right_id だけは助詞側の値を残す。
            let mut popped = 0usize;
            let mut particle_chars = 0usize;
            while popped + 1 < words.len() {
                let (entry_idx, start, end) = words[popped];
                let slice = &left_context[start..end];
                let chars = slice.chars().count();
                if particle_chars + chars > MAX_PARTICLE_CHARS || !self.is_particle_entry(entry_idx, slice) {
                    break;
                }
                if trailing_right_id.is_none() {
                    trailing_right_id = Some(self.index.entry(entry_idx).right_id);
                }
                particle_chars += chars;
                popped += 1;
            }
            if popped > 0 {
                for &(_, start, end) in words[..popped].iter().rev() {
                    particle.push_str(&left_context[start..end]);
                }
                words.drain(..popped);
            }
        }

        words.truncate(max_slots);
        let Some(&(nearest_idx, _, _)) = words.first() else {
            return encoded;
        };

        // 履歴は古い順に並べる（`words` は直近順）。
        for &(entry_idx, _, _) in words.iter().rev() {
            let entry = self.index.entry(entry_idx);
            encoded.hist_ids.push(entry.sem_id);
            encoded
                .hist_func
                .push(self.pos_is_func.get(entry.left_id as usize).copied().unwrap_or(0) != 0);
        }

        let nearest = self.index.entry(nearest_idx);
        // seed_right_id は直後に続く「読み」と連接する実際の末尾トークンの right_id。
        encoded.seed_right_id = trailing_right_id.unwrap_or(nearest.right_id);
        // seed に使えるのは内容語だけ。直前が助詞などの機能語なら接続状態
        // （`seed_right_id`）だけを引き継ぎ、表記は空に戻す。
        if !encoded.hist_func[encoded.hist_func.len() - 1] {
            encoded.seed_surface = self.index.surface(nearest.surface_id).to_string();
            encoded.seed_lemma = self.index.lemma(nearest.surface_id).to_string();
            encoded.seed_particle = particle;
        }
        encoded
    }

    /// [`Self::encode_left_context_slots`] plus the learned overlay.
    ///
    /// 学習で覚えた語（`.nv2b` に無い登録語）も 1 トークンとして切り出し、
    /// 仮想意味 ID を履歴に載せる。 オーバーレイが空なら
    /// [`Self::encode_left_context_slots`] と完全に同じ結果になる。
    pub fn encode_left_context_slots_with_overlay(
        &self,
        left_context: &str,
        max_slots: usize,
        overlay: Option<&DecodeOverlay>,
    ) -> LeftContextEncoded {
        let Some(overlay) = overlay.filter(|ov| !ov.by_surface.is_empty()) else {
            return self.encode_left_context_slots(left_context, max_slots);
        };
        let mut encoded = LeftContextEncoded::default();
        if left_context.is_empty() || max_slots == 0 {
            return encoded;
        }
        let table = self.surface_hash();
        let bounds = char_bounds(left_context);

        /// 左文脈の 1 トークン。
        struct Token {
            sem_id: i32,
            entry_idx: Option<usize>,
            surface: String,
            pos_id: u16,
            start: usize,
            end: usize,
            is_func: bool,
        }

        let mut tokens: Vec<Token> = Vec::with_capacity(max_slots + MAX_PARTICLE_CHARS);
        let mut end = bounds.len() - 1;
        while tokens.len() < max_slots + MAX_PARTICLE_CHARS && end > 0 {
            let mut hit = None;
            for start in end.saturating_sub(MAX_SURFACE_CHARS)..end {
                let slice = &left_context[bounds[start]..bounds[end]];
                // 静的辞書にある語は本来の品詞・連接・辞書形を保ち、学習ベクトルだけ差し替える。
                if let Some(entry_idx) = table.get(&self.index, slice) {
                    let entry = self.index.entry(entry_idx);
                    let sem_id = overlay
                        .surface(slice)
                        .filter(|ov| ov.virt_sem_id >= 0)
                        .map_or(entry.sem_id, |ov| ov.virt_sem_id);
                    hit = Some(Token {
                        sem_id,
                        entry_idx: Some(entry_idx),
                        surface: slice.to_string(),
                        pos_id: entry.right_id,
                        start,
                        end,
                        is_func: self
                            .pos_is_func
                            .get(entry.left_id as usize)
                            .copied()
                            .unwrap_or(0)
                            != 0,
                    });
                    break;
                }
                if let Some(ov) = overlay.surface(slice).filter(|ov| ov.dynamic) {
                    hit = Some(Token {
                        sem_id: ov.virt_sem_id,
                        entry_idx: None,
                        surface: slice.to_string(),
                        pos_id: ov.pos_id,
                        start,
                        end,
                        is_func: false,
                    });
                    break;
                }
            }
            match hit {
                Some(token) => {
                    end = token.start;
                    tokens.push(token);
                }
                None => end -= 1,
            }
        }
        if tokens.is_empty() {
            return encoded;
        }
        // 静的語に複数品詞行があるとき、オーバーレイが非空でも通常経路と同じ
        // Mozc 連接コスト最小化 DP で品詞行を選び直す（「の」の終助詞化や
        // 「で」の助詞剥がし不発を防ぐ）。
        {
            let n = tokens.len();
            let mut cand_lists: Vec<Vec<PosCand>> = Vec::with_capacity(n);
            let mut has_gap: Vec<bool> = Vec::with_capacity(n);
            for t in 0..n {
                let token = &tokens[n - 1 - t];
                has_gap.push(t > 0 && tokens[n - t].end != token.start);
                if let Some(idx) = token.entry_idx {
                    let entries = table.collect_entries(&self.index, &token.surface);
                    if entries.is_empty() {
                        let e = self.index.entry(idx);
                        cand_lists.push(vec![PosCand {
                            entry_idx: Some(idx),
                            left_id: e.left_id,
                            right_id: e.right_id,
                            word_cost: e.word_cost,
                        }]);
                    } else {
                        cand_lists.push(
                            entries
                                .into_iter()
                                .map(|idx| {
                                    let e = self.index.entry(idx);
                                    PosCand {
                                        entry_idx: Some(idx),
                                        left_id: e.left_id,
                                        right_id: e.right_id,
                                        word_cost: e.word_cost,
                                    }
                                })
                                .collect(),
                        );
                    }
                } else {
                    cand_lists.push(vec![PosCand {
                        entry_idx: None,
                        left_id: token.pos_id,
                        right_id: token.pos_id,
                        word_cost: overlay
                            .surface(&token.surface)
                            .map_or(0, |ov| ov.effective_cost),
                    }]);
                }
            }
            let chosen = self.solve_context_pos(&cand_lists, &has_gap);
            for (t, cand) in chosen.into_iter().enumerate() {
                let token = &mut tokens[n - 1 - t];
                if let Some(idx) = cand.entry_idx {
                    let entry = self.index.entry(idx);
                    token.entry_idx = Some(idx);
                    token.pos_id = entry.right_id;
                    token.is_func = self
                        .pos_is_func
                        .get(entry.left_id as usize)
                        .copied()
                        .unwrap_or(0)
                        != 0;
                    token.sem_id = overlay
                        .surface(&token.surface)
                        .filter(|ov| ov.virt_sem_id >= 0)
                        .map_or(entry.sem_id, |ov| ov.virt_sem_id);
                }
            }
        }

        // 文脈末尾に辞書未登録の助詞文字列が残っている場合だけ切り出す。
        let mut particle = String::new();
        let mut trailing_right_id = None;
        let last_byte_end = bounds[tokens[0].end];
        if last_byte_end < left_context.len() {
            let tail = &left_context[last_byte_end..];
            if tail.chars().count() <= MAX_PARTICLE_CHARS && self.is_particle_surface(tail, table)
            {
                particle = tail.to_string();
            }
        } else {
            let mut popped = 0usize;
            let mut particle_chars = 0usize;
            while popped + 1 < tokens.len() {
                let token = &tokens[popped];
                let chars = token.surface.chars().count();
                let is_particle = token
                    .entry_idx
                    .is_some_and(|idx| self.is_particle_entry(idx, &token.surface));
                if !is_particle || particle_chars + chars > MAX_PARTICLE_CHARS {
                    break;
                }
                if trailing_right_id.is_none() {
                    trailing_right_id = token.entry_idx.map(|idx| self.index.entry(idx).right_id);
                }
                particle_chars += chars;
                popped += 1;
            }
            if popped > 0 {
                for token in tokens[..popped].iter().rev() {
                    particle.push_str(&token.surface);
                }
                tokens.drain(..popped);
            }
        }
        if tokens.is_empty() {
            return encoded;
        }
        tokens.truncate(max_slots);

        for token in tokens.iter().rev() {
            encoded.hist_ids.push(token.sem_id);
            encoded.hist_func.push(token.is_func);
        }
        let nearest = &tokens[0];
        encoded.seed_right_id = trailing_right_id.unwrap_or(nearest.pos_id);
        if !nearest.is_func {
            encoded.seed_surface = nearest.surface.clone();
            encoded.seed_lemma = match nearest.entry_idx {
                Some(idx) => self.index.lemma(self.index.entry(idx).surface_id).to_string(),
                None => nearest.surface.clone(),
            };
            encoded.seed_particle = particle;
        }
        encoded
    }

    /// 確定文節の前後文脈から Stage 1 と同一の射影で文脈ベクトルを作る。
    ///
    /// 左は [`Self::encode_left_context_slots_with_overlay`] の履歴、右は
    /// `right_context` の先頭から前方最長一致で拾った語（`content_right_window`
    /// が有効なら機能語を飛ばして内容語だけ）を使う。 Pass 2 と同じく左右を
    /// 個別に正規化してから合成し、信頼度だけ生ノルム和から
    /// `tanh(||raw_left + raw_right|| / conf_tau)` で出す。
    /// 文脈が両側とも空なら `None`。
    pub fn build_context_vector(
        &self,
        left_context: &str,
        right_context: &str,
        params: &DecoderParams,
        overlay: Option<&DecodeOverlay>,
    ) -> Option<(Vec<f32>, f32)> {
        let tables = self.tables.as_ref()?;
        let dim = tables.dim;
        if dim == 0 {
            return None;
        }
        let left = self.encode_left_context_slots_with_overlay(
            left_context,
            params.context_k,
            overlay,
        );
        let mut raw_left = vec![0.0f32; dim];
        let norm_l = tables.build_one_side(
            &left.hist_ids,
            &left.hist_func,
            params.context_k,
            params.distance_decay,
            false,
            &mut raw_left,
            overlay,
        );

        let mut r_ids: Vec<i32> = Vec::new();
        let mut r_func: Vec<bool> = Vec::new();
        if !right_context.is_empty() && params.context_k > 0 {
            struct RightToken {
                surface: String,
                entry_idx: Option<usize>,
                pos_id: u16,
                virt_sem_id: i32,
                effective_cost: i32,
                start: usize,
                end: usize,
            }

            let table = self.surface_hash();
            let bounds = char_bounds(right_context);
            // 機能語を飛ばして `content_right_window` を埋めるため少し余裕を持って収集し、
            // 左文脈と同じ Mozc 連接コスト最小化 DP で品詞行を確定してから間引く。
            let collect_limit = if params.content_right_window {
                params.context_k + 8
            } else {
                params.context_k
            };
            let mut r_tokens: Vec<RightToken> = Vec::with_capacity(collect_limit);
            let mut start = 0usize;
            while start + 1 < bounds.len() && r_tokens.len() < collect_limit {
                let limit = (start + MAX_SURFACE_CHARS).min(bounds.len() - 1);
                let mut hit = None;
                // 前方最長一致で切り出し、`新幹線` が `新`+`幹`+`線` に砕けないようにする。
                for end in ((start + 1)..=limit).rev() {
                    let slice = &right_context[bounds[start]..bounds[end]];
                    if let Some(entry_idx) = table.get(&self.index, slice) {
                        let virt_sem_id = overlay
                            .and_then(|ov| ov.surface(slice))
                            .filter(|ov| ov.virt_sem_id >= 0)
                            .map_or(-1, |ov| ov.virt_sem_id);
                        hit = Some(RightToken {
                            surface: slice.to_string(),
                            entry_idx: Some(entry_idx),
                            pos_id: 0,
                            virt_sem_id,
                            effective_cost: 0,
                            start,
                            end,
                        });
                        break;
                    }
                    if let Some(ov) = overlay
                        .and_then(|ov| ov.surface(slice))
                        .filter(|ov| ov.dynamic)
                    {
                        hit = Some(RightToken {
                            surface: slice.to_string(),
                            entry_idx: None,
                            pos_id: ov.pos_id,
                            virt_sem_id: ov.virt_sem_id,
                            effective_cost: ov.effective_cost,
                            start,
                            end,
                        });
                        break;
                    }
                }
                match hit {
                    Some(token) => {
                        start = token.end;
                        r_tokens.push(token);
                    }
                    None => start += 1,
                }
            }
            if !r_tokens.is_empty() {
                let mut cand_lists: Vec<Vec<PosCand>> = Vec::with_capacity(r_tokens.len());
                let mut has_gap: Vec<bool> = Vec::with_capacity(r_tokens.len());
                for (t, token) in r_tokens.iter().enumerate() {
                    has_gap.push(t > 0 && r_tokens[t - 1].end != token.start);
                    if let Some(fallback_idx) = token.entry_idx {
                        let entries = table.collect_entries(&self.index, &token.surface);
                        if entries.is_empty() {
                            let e = self.index.entry(fallback_idx);
                            cand_lists.push(vec![PosCand {
                                entry_idx: Some(fallback_idx),
                                left_id: e.left_id,
                                right_id: e.right_id,
                                word_cost: e.word_cost,
                            }]);
                        } else {
                            cand_lists.push(
                                entries
                                    .into_iter()
                                    .map(|idx| {
                                        let e = self.index.entry(idx);
                                        PosCand {
                                            entry_idx: Some(idx),
                                            left_id: e.left_id,
                                            right_id: e.right_id,
                                            word_cost: e.word_cost,
                                        }
                                    })
                                    .collect(),
                            );
                        }
                    } else {
                        cand_lists.push(vec![PosCand {
                            entry_idx: None,
                            left_id: token.pos_id,
                            right_id: token.pos_id,
                            word_cost: token.effective_cost,
                        }]);
                    }
                }
                let chosen = self.solve_context_pos(&cand_lists, &has_gap);
                for (token, cand) in r_tokens.iter().zip(chosen) {
                    if r_ids.len() >= params.context_k {
                        break;
                    }
                    let (sid, is_func) = if let Some(idx) = cand.entry_idx {
                        let entry = self.index.entry(idx);
                        let func = self
                            .pos_is_func
                            .get(entry.left_id as usize)
                            .copied()
                            .unwrap_or(0)
                            != 0;
                        let sid = if token.virt_sem_id >= 0 {
                            token.virt_sem_id
                        } else {
                            entry.sem_id
                        };
                        (sid, func)
                    } else {
                        (token.virt_sem_id, false)
                    };
                    let indexed = Self::sem_indexed(tables, sid, overlay);
                    if indexed && !(params.content_right_window && is_func) {
                        r_ids.push(sid);
                        r_func.push(is_func);
                    }
                }
            }
        }

        let mut raw_right = vec![0.0f32; dim];
        let norm_r = if r_ids.is_empty() {
            0.0
        } else {
            tables.build_one_side(
                &r_ids,
                &r_func,
                params.context_k,
                params.distance_decay,
                true,
                &mut raw_right,
                overlay,
            )
        };
        if norm_l <= 0.0 && norm_r <= 0.0 {
            return None;
        }
        // Pass 2 と同じ左右個別正規化後に合成し、信頼度だけは生ノルム和から出す。
        let mut ctx_left_norm = vec![0.0f32; dim];
        let mut ctx_right_norm = vec![0.0f32; dim];
        normalize_into(&raw_left, norm_l, &mut ctx_left_norm);
        normalize_into(&raw_right, norm_r, &mut ctx_right_norm);
        let mut combined = vec![0.0f32; dim];
        for j in 0..dim {
            combined[j] = ctx_left_norm[j] + ctx_right_norm[j];
        }
        let both_norm = l2_norm(&combined);
        if both_norm <= 0.0 {
            return None;
        }
        let inv = 1.0 / both_norm;
        for value in combined.iter_mut() {
            *value *= inv;
        }
        let confidence = if params.use_confidence_gating {
            let mut raw_sum_sq = 0.0f32;
            for j in 0..dim {
                let dval = raw_left[j] + raw_right[j];
                raw_sum_sq += dval * dval;
            }
            ((raw_sum_sq.sqrt() as f64) / params.conf_tau).tanh()
        } else {
            1.0
        };
        Some((combined, confidence as f32))
    }

    /// `text` の末尾から最大 `max_slots` 語を後ろ向きに最長一致で拾う。
    ///
    /// 返すのは直近順の `(entry_idx, start_byte, end_byte)` で、先頭が文脈を終える語。
    /// 未知の 1 文字は語として数えずに読み飛ばすので、`.nv2b` に載らない漢字を挟んでいても
    /// その手前の語は拾える。
    fn walk_back(
        &self,
        text: &str,
        max_slots: usize,
        table: &SurfaceHash,
    ) -> Vec<(usize, usize, usize)> {
        let bounds = char_bounds(text);
        let mut words: Vec<(usize, usize, usize)> = Vec::with_capacity(max_slots);
        let mut end = bounds.len() - 1;
        while words.len() < max_slots && end > 0 {
            let mut hit = None;
            for start in end.saturating_sub(MAX_SURFACE_CHARS)..end {
                if let Some(entry_idx) = table.get(&self.index, &text[bounds[start]..bounds[end]]) {
                    hit = Some((entry_idx, bounds[start], bounds[end], start));
                    break;
                }
            }
            match hit {
                Some((entry_idx, sb, eb, start)) => {
                    words.push((entry_idx, sb, eb));
                    end = start;
                }
                None => end -= 1,
            }
        }
        words
    }

    /// `walk_back` が拾った語列（直近順）の各語に対し、同表記の別品詞行を含めて
    /// `word_cost + connection_cost` 最小の品詞行へ割り当て直す。
    fn disambiguate_word_pos(
        &self,
        text: &str,
        words: &mut [(usize, usize, usize)],
        table: &SurfaceHash,
    ) {
        let n = words.len();
        if n == 0 {
            return;
        }
        // 前向き（古い語→新しい語）に並べて各位置の品詞候補を集める。
        let mut cand_lists: Vec<Vec<PosCand>> = Vec::with_capacity(n);
        let mut has_gap: Vec<bool> = Vec::with_capacity(n);
        for t in 0..n {
            // `words` は逆順なので、前向き位置 t に対応する元要素は `n - 1 - t`。
            let (default_idx, start, end) = words[n - 1 - t];
            has_gap.push(t > 0 && words[n - t].2 != start);
            let entries = table.collect_entries(&self.index, &text[start..end]);
            let list = if entries.is_empty() {
                vec![default_idx]
            } else {
                entries
            };
            cand_lists.push(
                list.into_iter()
                    .map(|idx| {
                        let e = self.index.entry(idx);
                        PosCand {
                            entry_idx: Some(idx),
                            left_id: e.left_id,
                            right_id: e.right_id,
                            word_cost: e.word_cost,
                        }
                    })
                    .collect(),
            );
        }
        let chosen = self.solve_context_pos(&cand_lists, &has_gap);
        for (t, cand) in chosen.into_iter().enumerate() {
            if let Some(idx) = cand.entry_idx {
                words[n - 1 - t].0 = idx;
            }
        }
    }

    /// 前向き（古い語→新しい語）に並んだ品詞候補列に対し、
    /// `word_cost + connection_cost` 最小の品詞列を Viterbi DP で選ぶ。
    fn solve_context_pos(&self, cand_lists: &[Vec<PosCand>], has_gap: &[bool]) -> Vec<PosCand> {
        let n = cand_lists.len();
        if n == 0 {
            return Vec::new();
        }
        let mut dp: Vec<Vec<i64>> = Vec::with_capacity(n);
        let mut back: Vec<Vec<usize>> = Vec::with_capacity(n);
        for t in 0..n {
            let k = cand_lists[t].len();
            let mut costs = vec![0i64; k];
            let mut prevs = vec![0usize; k];
            for (c_i, c) in cand_lists[t].iter().enumerate() {
                if t == 0 || has_gap[t] {
                    costs[c_i] = c.word_cost as i64
                        + self.connection_cost(BOS_RIGHT_ID, c.left_id) as i64;
                } else {
                    let mut best = i64::MAX;
                    let mut best_p = 0usize;
                    for (p_i, p) in cand_lists[t - 1].iter().enumerate() {
                        let score = dp[t - 1][p_i]
                            + c.word_cost as i64
                            + self.connection_cost(p.right_id, c.left_id) as i64;
                        if score < best {
                            best = score;
                            best_p = p_i;
                        }
                    }
                    costs[c_i] = best;
                    prevs[c_i] = best_p;
                }
            }
            dp.push(costs);
            back.push(prevs);
        }
        let mut cur = dp[n - 1]
            .iter()
            .enumerate()
            .min_by_key(|&(_, &c)| c)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut out = Vec::with_capacity(n);
        for t in (0..n).rev() {
            out.push(cand_lists[t][cur]);
            cur = back[t][cur];
        }
        out.reverse();
        out
    }

    /// 辞書エントリが助詞か（`pos_is_particle` 優先、表が空なら `PARTICLE_CHARS` 互換）。
    fn is_particle_entry(&self, entry_idx: usize, slice: &str) -> bool {
        let entry = self.index.entry(entry_idx);
        if !self.pos_is_particle.is_empty() {
            return self
                .pos_is_particle
                .get(entry.left_id as usize)
                .copied()
                .unwrap_or(0)
                != 0;
        }
        !slice.is_empty() && slice.chars().all(|ch| PARTICLE_CHARS.contains(ch))
    }

    /// `slice` を助詞として扱えるか。
    fn is_particle_surface(&self, slice: &str, table: &SurfaceHash) -> bool {
        if slice.is_empty() {
            return false;
        }
        if let Some(entry_idx) = table.get(&self.index, slice) {
            return self.is_particle_entry(entry_idx, slice);
        }
        slice.chars().all(|ch| PARTICLE_CHARS.contains(ch))
    }

    pub fn decode(
        &self,
        reading: &str,
        boundaries: &[f32],
        params: &DecoderParams,
    ) -> DecodeOutput {
        self.decode_with_context(
            reading,
            boundaries,
            params,
            &LeftContextInput::new(&[], &[]),
        )
    }

    /// Decode `reading` with `left` seeded into the search history.
    ///
    /// `left` behaves like Python's `left_context`: it seeds `beams[0]` (so the
    /// first word's `v_ctx` is built from it) and it is prepended to the path
    /// history of the bidirectional second pass.
    pub fn decode_with_context(
        &self,
        reading: &str,
        boundaries: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
    ) -> DecodeOutput {
        self.decode_with_katakana(reading, boundaries, &[], params, left)
    }

    /// `decode_with_context` plus the T3-2 per-character katakana probabilities.
    ///
    /// `katakana_probs[j]` is `P(char j is katakana)` (length = characters of
    /// `reading`).  When `params.katakana_prob_threshold > 0.0` a high-confidence
    /// span is synthesized as a katakana echo even without a `ー`, so
    /// `てんとうむし` can render as `テントウムシ`.  An empty slice keeps the
    /// legacy `ー`-only behaviour.
    pub fn decode_with_katakana(
        &self,
        reading: &str,
        boundaries: &[f32],
        katakana_probs: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
    ) -> DecodeOutput {
        self.decode_with_katakana_overlay(
            reading,
            boundaries,
            katakana_probs,
            params,
            left,
            None,
        )
    }

    /// [`Self::decode_with_katakana`] plus the learned overlay.
    pub fn decode_with_katakana_overlay(
        &self,
        reading: &str,
        boundaries: &[f32],
        katakana_probs: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
        overlay: Option<&DecodeOverlay>,
    ) -> DecodeOutput {
        let run = self.decode_finalists(
            reading,
            boundaries,
            katakana_probs,
            params,
            left,
            overlay,
            &DecodeHints::default(),
        );
        self.run_output(&run, reading, 0)
    }

    /// The best `max_paths` distinct surface paths of the same search.
    ///
    /// `[0]` is byte-identical to [`Self::decode_with_katakana`]: the Pass 2
    /// finalist is pinned in front so a re-scored path can never be displaced by
    /// an untouched Pass 1 tail path.  The remaining entries are the unique
    /// surfaces of the other finalists in descending `total_score` order (a
    /// surface that appears in several paths keeps its highest-scoring one).
    pub fn decode_with_katakana_nbest(
        &self,
        reading: &str,
        boundaries: &[f32],
        katakana_probs: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
        max_paths: usize,
    ) -> Vec<DecodeOutput> {
        self.decode_with_katakana_nbest_with_hints(
            reading,
            boundaries,
            katakana_probs,
            params,
            left,
            max_paths,
            None,
            &DecodeHints::default(),
        )
    }

    /// [`Self::decode_with_katakana_nbest`] plus the learned overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_katakana_nbest_with_overlay(
        &self,
        reading: &str,
        boundaries: &[f32],
        katakana_probs: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
        max_paths: usize,
        overlay: Option<&DecodeOverlay>,
    ) -> Vec<DecodeOutput> {
        self.decode_with_katakana_nbest_with_hints(
            reading,
            boundaries,
            katakana_probs,
            params,
            left,
            max_paths,
            overlay,
            &DecodeHints::default(),
        )
    }

    /// [`Self::decode_with_katakana_nbest_with_overlay`] plus the Stage 1 hints
    /// (ピン留め制約・ソフト代替読み)。
    ///
    /// `hints.pinned_spans` は再変換時に読み区間の表記を固定し、
    /// `hints.soft_alts` は主読みの一部を差し替えた代替読みの候補を
    /// ペナルティ付きでラティスへ足す。空の [`DecodeHints::default`] を渡すと
    /// 従来の結果と完全に一致する。
    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_katakana_nbest_with_hints(
        &self,
        reading: &str,
        boundaries: &[f32],
        katakana_probs: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
        max_paths: usize,
        overlay: Option<&DecodeOverlay>,
        hints: &DecodeHints<'_>,
    ) -> Vec<DecodeOutput> {
        let run = self.decode_finalists(
            reading,
            boundaries,
            katakana_probs,
            params,
            left,
            overlay,
            hints,
        );
        self.rank_paths(&run, reading, max_paths)
            .into_iter()
            .map(|index| self.run_output(&run, reading, index))
            .collect()
    }

    /// Shared beam search + Pass 2 finalist construction of every `decode*`
    /// entry point, so a single search feeds both the Top-1 and the n-best API.
    #[allow(clippy::too_many_arguments)]
    fn decode_finalists(
        &self,
        reading: &str,
        boundaries: &[f32],
        katakana_probs: &[f32],
        params: &DecoderParams,
        left: &LeftContextInput<'_>,
        overlay: Option<&DecodeOverlay>,
        hints: &DecodeHints<'_>,
    ) -> DecodeRun {
        let started = std::time::Instant::now();
        let char_bytes: Vec<usize> = reading
            .char_indices()
            .map(|(b, _)| b)
            .chain(std::iter::once(reading.len()))
            .collect();
        let len = char_bytes.len() - 1;
        if len == 0 {
            return DecodeRun {
                char_bytes,
                arena: Vec::new(),
                finalists: Vec::new(),
                n_edges: 0,
                n_hypotheses: 0,
                reading_len: 0,
                started,
            };
        }

        let (buckets, arena, bucket_edge_ids) = self.build_lattice(
            reading,
            &char_bytes,
            params,
            boundaries,
            katakana_probs,
            overlay,
            hints,
        );
        let n_edges = arena.len();
        // The T3-1 residual reads the semantic rows directly, so it needs the
        // tables even when the semantic term itself is switched off.
        let residual_on = params.homophone_residual_scale > 0.0
            && self.homophone_residual.is_some();
        let use_tables = params.table_mode != TableMode::None
            && (params.semantic_scale != 0.0 || residual_on);
        let tables = if use_tables { self.tables.as_ref() } else { None };
        let colloc = if params.use_collocation && params.colloc_scale != 0.0 {
            self.collocation.as_ref()
        } else {
            None
        };

        let dim = tables.map(|t| t.dim).unwrap_or(0);
        let keep_hist = if let Some(t) = tables {
            params.context_k.max(t.max_k)
        } else {
            params.context_k
        };

        let mut raw_left = vec![0.0f32; dim];
        let mut ctx_left_norm = vec![0.0f32; dim];
        let mut ctx_i8 = vec![0i8; dim];
        let mut bucket_sem_ids = Vec::<i32>::new();
        let mut bucket_sims = Vec::<f32>::new();
        let mut bucket_mozc_raw = Vec::<f64>::new();
        let mut bucket_colloc_deltas = Vec::<f64>::new();
        let mut bucket_colloc_counts = Vec::<usize>::new();
        let mut bucket_sem_deltas = Vec::<f64>::new();
        let mut span_min_mozc = vec![f64::INFINITY; len + 1];
        let mut span_best_mozc = vec![f64::INFINITY; len + 1];
        let mut span_best_sem = vec![-1i32; len + 1];
        let mut span_best_is_func = vec![false; len + 1];
        let mut span_min_indexed_mozc = vec![f64::INFINITY; len + 1];
        let mut span_cost_min = vec![f64::INFINITY; len + 1];
        let mut span_cost_min_content = vec![false; len + 1];

        let mut beams: Vec<Vec<Hypothesis>> = vec![Vec::new(); len + 1];

        // Seed the beam with the caller's left context, truncated to the fixed
        // history window. `-1` slots stay in place so the distance weights of
        // the surviving words match the Python context build.
        let ctx_start = left.hist_ids.len().saturating_sub(keep_hist);
        let mut seed_ids: Vec<i32> = Vec::with_capacity(left.hist_ids.len() - ctx_start);
        let mut seed_func: Vec<bool> = Vec::with_capacity(left.hist_ids.len() - ctx_start);
        for slot in ctx_start..left.hist_ids.len() {
            seed_ids.push(left.hist_ids[slot]);
            seed_func.push(left.hist_func.get(slot).copied().unwrap_or(false));
        }

        // The first edge must connect from the last word of the left context,
        // not from BOS, when the caller knows that word's `right_id`.
        let bos_prev_right = if left.seed_right_id > 0 {
            left.seed_right_id
        } else {
            BOS_RIGHT_ID
        };

        beams[0].push(Hypothesis {
            score: 0.0,
            base: 0.0,
            semantic: 0.0,
            colloc: 0.0,
            prev_right_id: bos_prev_right,
            hist_ids: seed_ids.clone(),
            hist_func: seed_func.clone(),
            edge_indices: Vec::new(),
            last_content_surface_id: -1,
            init_content_surface: left.seed_surface.to_string(),
            init_content_lemma: left.seed_lemma.to_string(),
            pending_particle: left.seed_particle.to_string(),
            case_slots: if params.case_slot_collocation
                && !left.seed_surface.is_empty()
                && !left.seed_particle.is_empty()
                && !ends_adnominal(left.seed_particle)
            {
                // The left-context word is still waiting for its predicate.
                vec![CaseSlot {
                    particle: left.seed_particle.to_string(),
                    surface_id: -1,
                    init_surface: left.seed_surface.to_string(),
                    init_lemma: left.seed_lemma.to_string(),
                }]
            } else {
                Vec::new()
            },
            n_colloc: 0,
        });

        let mut n_hypotheses = 0usize;
        let mut boundary_logs: Vec<f64> = (0..=len)
            .map(|i| {
                let p = boundaries.get(i).copied().unwrap_or(1.0);
                safe_log(p)
            })
            .collect();
        if params.punct_hard_boundary {
            // Punctuation is a hard boundary: P=1.0 (`log = 0`) on both sides.
            for (i, ch) in reading.chars().enumerate() {
                if is_punct_char(ch) {
                    boundary_logs[i] = 0.0;
                    boundary_logs[i + 1] = 0.0;
                }
            }
        }

        for pos in 0..=len {
            if beams[pos].is_empty() {
                continue;
            }
            beams[pos].sort_by(|a, b| b.score.total_cmp(&a.score));
            beams[pos].truncate(params.beam_size);
            if pos == len {
                break;
            }

            let active = std::mem::take(&mut beams[pos]);
            let bucket = &buckets[pos];
            let edge_ids = &bucket_edge_ids[pos];
            bucket_sem_ids.clear();
            bucket_sem_ids.extend(bucket.iter().map(|e| e.sem_id));
            bucket_sims.resize(bucket.len(), 0.0);
            bucket_mozc_raw.resize(bucket.len(), 0.0);
            bucket_colloc_deltas.resize(bucket.len(), 0.0);
            bucket_colloc_counts.resize(bucket.len(), 0);
            bucket_sem_deltas.resize(bucket.len(), 0.0);

            for hyp in &active {
                n_hypotheses += 1;

                // 1. Build semantic context vector + confidence gate once per active beam.
                let mut has_ctx = false;
                let mut confidence = 1.0f64;
                let mut ctx_scale = 0.0f32;
                if let Some(t) = tables {
                    let start = hyp.hist_ids.len().saturating_sub(params.context_k);
                    let w_ids = &hyp.hist_ids[start..];
                    let w_func = &hyp.hist_func[start..];
                    if w_ids
                        .iter()
                        .any(|&sid| Self::sem_indexed(t, sid, overlay))
                    {
                        has_ctx = true;
                        let raw_norm = t.build_one_side(
                            w_ids,
                            w_func,
                            params.context_k,
                            params.distance_decay,
                            false,
                            &mut raw_left,
                            overlay,
                        );
                        normalize_into(&raw_left, raw_norm, &mut ctx_left_norm);
                        if params.use_confidence_gating {
                            confidence = ((raw_norm as f64) / params.conf_tau).tanh();
                        }
                        if params.table_mode == TableMode::Int8 || t.float_rows.is_none() {
                            ctx_scale = quantize_row_i8(&ctx_left_norm, &mut ctx_i8, 1e-12);
                        }
                        self.score_bucket_similarities(
                            t,
                            params.table_mode,
                            &ctx_left_norm,
                            &ctx_i8,
                            ctx_scale,
                            &bucket_sem_ids,
                            &mut bucket_sims,
                            overlay,
                        );
                    }
                }

                // 2. Compute raw Mozc costs + per-span minima for the optional
                //    Phase C margin gate and the P0 protection knobs.
                let margin_gate = params.prior_decay > 0.0;
                let p0_protect = params.protect_unindexed_margin > 0.0
                    || params.dominant_mozc_margin > 0.0;
                if margin_gate || p0_protect {
                    if margin_gate {
                        span_min_mozc[pos..=len].fill(f64::INFINITY);
                    }
                    if p0_protect {
                        span_best_mozc[pos..=len].fill(f64::INFINITY);
                        span_best_sem[pos..=len].fill(-1);
                        span_best_is_func[pos..=len].fill(false);
                        span_min_indexed_mozc[pos..=len].fill(f64::INFINITY);
                    }
                    for (idx, edge) in bucket.iter().enumerate() {
                        let c = self.edge_mozc_cost(params, edge, hyp.prev_right_id);
                        bucket_mozc_raw[idx] = c;
                        if margin_gate && c < span_min_mozc[edge.end] {
                            span_min_mozc[edge.end] = c;
                        }
                        if p0_protect {
                            if c < span_best_mozc[edge.end] {
                                span_best_mozc[edge.end] = c;
                                span_best_sem[edge.end] = edge.sem_id;
                                span_best_is_func[edge.end] = self.is_functional(edge);
                            }
                            if edge.sem_id >= 0 && c < span_min_indexed_mozc[edge.end] {
                                span_min_indexed_mozc[edge.end] = c;
                            }
                        }
                    }
                } else {
                    for (idx, edge) in bucket.iter().enumerate() {
                        bucket_mozc_raw[idx] = self.edge_mozc_cost(params, edge, hyp.prev_right_id);
                    }
                }

                // 2b. Span-local saturation: within one `(start, end)` span the
                //     gap above its cheapest candidate is compressed, so a
                //     homophone pair competes on semantics without losing the
                //     span minima that drive segmentation.
                if params.span_cost_saturate > 0.0 {
                    span_cost_min.fill(f64::INFINITY);
                    span_cost_min_content.fill(false);
                    for (idx, edge) in bucket.iter().enumerate() {
                        if bucket_mozc_raw[idx] < span_cost_min[edge.end] {
                            span_cost_min[edge.end] = bucket_mozc_raw[idx];
                            span_cost_min_content[edge.end] = self.is_content(edge);
                        }
                    }
                    let cap = params.span_cost_saturate;
                    let band = params.span_cost_deadband.max(0.0);
                    for (idx, edge) in bucket.iter().enumerate() {
                        let floor = span_cost_min[edge.end];
                        if !floor.is_finite() || !self.is_content(edge) || !span_cost_min_content[edge.end]
                        {
                            continue;
                        }
                        bucket_mozc_raw[idx] = Self::saturate_span_cost(bucket_mozc_raw[idx], floor, cap, band);
                    }
                }

                // 3. Collocation delta per candidate, then tie it across the
                //    orthographic variants of the same span so a kana spelling
                //    cannot lose to its kanji twin on collocation alone.
                for (idx, edge) in bucket.iter().enumerate() {
                    let edge_tracks_content = self.is_content(edge) && edge.surface_id >= 0;

                    let mut colloc_delta = 0.0f64;
                    let mut counted = 0usize;
                    if let Some(col) = colloc {
                        if params.case_slot_collocation {
                            if edge_tracks_content {
                                let (delta, n) = self.case_slot_edge_colloc(
                                    params,
                                    col,
                                    hyp,
                                    edge,
                                    reading,
                                    &char_bytes,
                                );
                                colloc_delta = delta;
                                counted = n;
                            }
                        } else if edge_tracks_content && !hyp.pending_particle.is_empty() {
                            let curr_surf = self.edge_surface(edge, reading, &char_bytes);
                            let curr_lemma = self.edge_lemma(edge);
                            let raw_lookup = if hyp.last_content_surface_id >= 0 {
                                let prev_surf = self.index.surface(hyp.last_content_surface_id as u32);
                                let prev_lemma = self.index.lemma(hyp.last_content_surface_id as u32);
                                col.score(
                                    prev_surf,
                                    &hyp.pending_particle,
                                    curr_surf,
                                    prev_lemma,
                                    curr_lemma,
                                )
                            } else if !hyp.init_content_surface.is_empty() {
                                col.score(
                                    &hyp.init_content_surface,
                                    &hyp.pending_particle,
                                    curr_surf,
                                    &hyp.init_content_lemma,
                                    curr_lemma,
                                )
                            } else {
                                0.0
                            } as f64;
                            let raw_c = transform_colloc_score(
                                raw_lookup,
                                params.colloc_transform,
                                params.colloc_cap,
                            );
                            if raw_c != 0.0 {
                                colloc_delta = params.colloc_scale * raw_c;
                            }
                            counted = 1;
                        }
                    }
                    bucket_colloc_deltas[idx] = colloc_delta;
                    bucket_colloc_counts[idx] = counted;
                }

                if params.tie_orthographic_variants && self.index.has_ortho_groups() {
                    for i in 0..bucket.len() {
                        let g = bucket[i].ortho_group;
                        if g < 0 {
                            continue;
                        }
                        let end = bucket[i].end;
                        let mut best_colloc = bucket_colloc_deltas[i];
                        for j in 0..bucket.len() {
                            if bucket[j].end == end
                                && bucket[j].ortho_group == g
                                && bucket_colloc_deltas[j] > best_colloc
                            {
                                best_colloc = bucket_colloc_deltas[j];
                            }
                        }
                        bucket_colloc_deltas[i] = best_colloc;
                    }
                }

                // 3b. Semantic delta per candidate.
                for (idx, edge) in bucket.iter().enumerate() {
                    let colloc_delta = bucket_colloc_deltas[idx];
                    let mut semantic_delta = 0.0f64;
                    if has_ctx && edge.sem_id >= 0 {
                        if let Some(t) = tables {
                            if Self::sem_indexed(t, edge.sem_id, overlay) {
                                let mut sim = bucket_sims[idx] as f64;
                                if Self::sem_clamps(params, bucket, edge.end) {
                                    sim = sim.max(0.0);
                                }
                                let edge_len = (edge.end - edge.start) as f64;
                                let scaled = if params.char_length_scaling {
                                    sim * scaled_edge_len(edge_len, params.len_scale_mode)
                                } else {
                                    sim
                                };
                                let pos_w = self.semantic_pos_weight(edge, params.apply_pos_weight);
                                let mut prior_gate = 1.0f64;
                                if params.prior_decay > 0.0 {
                                    let excess = (bucket_mozc_raw[idx] - span_min_mozc[edge.end]).max(0.0);
                                    if excess > params.prior_grace {
                                        prior_gate = (-(excess - params.prior_grace) / params.prior_decay).exp();
                                    }
                                }
                                semantic_delta =
                                    params.semantic_scale * pos_w * scaled * confidence * prior_gate;
                                if p0_protect
                                    && semantic_delta > 0.0
                                    && Self::span_protects(
                                        params,
                                        span_best_mozc[edge.end],
                                        span_best_sem[edge.end],
                                        span_min_indexed_mozc[edge.end],
                                        bucket_mozc_raw[idx],
                                        colloc_delta,
                                        false,
                                        false,
                                    )
                                {
                                    semantic_delta = 0.0;
                                }
                            }
                        }
                    }
                    bucket_sem_deltas[idx] = semantic_delta;
                }

                if params.tie_orthographic_variants
                    && has_ctx
                    && self.index.has_ortho_groups()
                {
                    for i in 0..bucket.len() {
                        let g = bucket[i].ortho_group;
                        if g < 0 || Self::is_virtual(&bucket[i], overlay) {
                            continue;
                        }
                        let end = bucket[i].end;
                        let mut best_sem = bucket_sem_deltas[i];
                        for j in 0..bucket.len() {
                            if bucket[j].end == end
                                && bucket[j].ortho_group == g
                                && !Self::is_virtual(&bucket[j], overlay)
                                && bucket_sem_deltas[j] > best_sem
                            {
                                best_sem = bucket_sem_deltas[j];
                            }
                        }
                        bucket_sem_deltas[i] = best_sem;
                    }
                }

                for (idx, edge) in bucket.iter().enumerate() {
                    let mut base_delta = -params.mozc_scale * bucket_mozc_raw[idx];
                    if params.use_boundary && params.boundary_weight != 0.0 {
                        base_delta += params.boundary_weight
                            * (boundary_logs[edge.start] + boundary_logs[edge.end]);
                    }
                    let edge_is_func = self.is_functional(edge);
                    let edge_is_particle = self.is_particle(edge);
                    let edge_is_content = self.is_content(edge);
                    let edge_tracks_content = edge_is_content && edge.surface_id >= 0;
                    let colloc_delta = bucket_colloc_deltas[idx];
                    let counted = bucket_colloc_counts[idx];
                    let semantic_delta = bucket_sem_deltas[idx];

                    let (mut next_surface_id, mut next_pending) = if edge_tracks_content {
                        (edge.surface_id, String::new())
                    } else if edge_is_particle {
                        let mut combined = hyp.pending_particle.clone();
                        combined.push_str(self.edge_surface(edge, reading, &char_bytes));
                        (hyp.last_content_surface_id, last_n_chars(&combined, 3))
                    } else if edge_is_content {
                        (hyp.last_content_surface_id, String::new())
                    } else {
                        (hyp.last_content_surface_id, hyp.pending_particle.clone())
                    };
                    let mut next_init_surface = hyp.init_content_surface.clone();
                    let mut next_init_lemma = hyp.init_content_lemma.clone();
                    if edge_is_content {
                        next_init_surface.clear();
                        next_init_lemma.clear();
                    }
                    let mut next_slots: Vec<CaseSlot> = if params.case_slot_collocation {
                        hyp.case_slots.clone()
                    } else {
                        Vec::new()
                    };
                    if params.case_slot_collocation && edge_tracks_content {
                        if self.is_predicate(edge) {
                            // The predicate spends every local case slot; the
                            // `が`/`は` theme survives a subordinate verb.
                            next_slots.retain(|slot| is_theme_particle(&slot.particle));
                        } else if !hyp.pending_particle.is_empty()
                            && !ends_adnominal(&hyp.pending_particle)
                        {
                            // `名詞 + 格助詞` followed by another noun opens an
                            // argument instead of pairing with that noun.
                            add_case_slot(
                                &mut next_slots,
                                CaseSlot {
                                    particle: hyp.pending_particle.clone(),
                                    surface_id: hyp.last_content_surface_id,
                                    init_surface: if hyp.last_content_surface_id >= 0 {
                                        String::new()
                                    } else {
                                        hyp.init_content_surface.clone()
                                    },
                                    init_lemma: if hyp.last_content_surface_id >= 0 {
                                        String::new()
                                    } else {
                                        hyp.init_content_lemma.clone()
                                    },
                                },
                            );
                        }
                    }
                    if edge.punct {
                        // `、`/`（`/…: nothing crosses a hard boundary.
                        next_surface_id = -1;
                        next_pending.clear();
                        next_init_surface.clear();
                        next_init_lemma.clear();
                        next_slots.clear();
                    }

                    let mut next_ids = Vec::with_capacity((hyp.hist_ids.len() + 1).min(keep_hist.max(1)));
                    let mut next_func = Vec::with_capacity((hyp.hist_func.len() + 1).min(keep_hist.max(1)));
                    if keep_hist > 0 {
                        let drop_n = (hyp.hist_ids.len() + 1).saturating_sub(keep_hist);
                        next_ids.extend_from_slice(&hyp.hist_ids[drop_n..]);
                        next_func.extend_from_slice(&hyp.hist_func[drop_n..]);
                    }
                    next_ids.push(edge.sem_id);
                    next_func.push(edge.unknown || edge_is_func);

                    let mut next_edges = Vec::with_capacity(hyp.edge_indices.len() + 1);
                    next_edges.extend_from_slice(&hyp.edge_indices);
                    next_edges.push(edge_ids[idx]);

                    beams[edge.end].push(Hypothesis {
                        score: hyp.score + base_delta + semantic_delta + colloc_delta,
                        base: hyp.base + base_delta,
                        semantic: hyp.semantic + semantic_delta,
                        colloc: hyp.colloc + colloc_delta,
                        prev_right_id: edge.right_id,
                        hist_ids: next_ids,
                        hist_func: next_func,
                        edge_indices: next_edges,
                        last_content_surface_id: next_surface_id,
                        init_content_surface: next_init_surface,
                        init_content_lemma: next_init_lemma,
                        pending_particle: next_pending,
                        case_slots: next_slots,
                        n_colloc: hyp.n_colloc + counted,
                    });
                }
            }
            beams[pos] = active;
        }

        let mut finalists: Vec<Hypothesis> = beams[len]
            .drain(..)
            .map(|mut h| {
                let mut eos_delta = -params.mozc_scale
                    * (self.connection_cost(h.prev_right_id, EOS_LEFT_ID) as f64);
                if params.use_boundary && params.boundary_weight != 0.0 {
                    eos_delta += params.boundary_weight * boundary_logs[len];
                }
                h.score += eos_delta;
                h.base += eos_delta;
                h
            })
            .collect();

        finalists.sort_by(|a, b| b.score.total_cmp(&a.score));

        if params.two_pass && params.two_pass_top_paths > 0 {
            let top_k = finalists.len().min(params.two_pass_top_paths);
            // The T3-1 residual is only evidence at a homophone span, but that
            // evidence still has to be allowed to re-order the span, so an
            // enabled residual runs the probe even without the reselect flags.
            let has_virtual_overlay = overlay.is_some_and(|ov| ov.virt_vocab() > 0);
            let want_reselect = params.pass2_reselect_pos0
                || params.pass2_reselect_all
                || residual_on
                || has_virtual_overlay;
            // One sweep per finalist.  `rescore_pass2_hyp` already re-orders a
            // span in place while sweeping and, when it did, keeps whichever of
            // the untouched and the re-ordered path scores higher, so the clean
            // `allow_reselect = false` sweep that used to run first - and then
            // ran twice more inside the probe - was the same work over again.
            for hyp in &mut finalists[..top_k] {
                self.rescore_pass2_hyp(
                    hyp,
                    params,
                    reading,
                    &char_bytes,
                    &buckets,
                    &arena,
                    &bucket_edge_ids,
                    &boundary_logs,
                    left,
                    &seed_ids,
                    &seed_func,
                    bos_prev_right,
                    tables,
                    colloc,
                    dim,
                    want_reselect,
                    overlay,
                );
            }
            finalists[..top_k].sort_by(|a, b| b.score.total_cmp(&a.score));
        }

        DecodeRun {
            char_bytes,
            arena,
            finalists,
            n_edges,
            n_hypotheses,
            reading_len: len,
            started,
        }
    }

    /// Turn finalist `index` of `run` into a [`DecodeOutput`].
    ///
    /// An empty reading decodes to the empty string and a search that produced no
    /// finalist echoes the reading, which is what the Top-1 entry point has
    /// always returned for those two degenerate cases.
    fn run_output(&self, run: &DecodeRun, reading: &str, index: usize) -> DecodeOutput {
        let Some(best) = run.finalists.get(index) else {
            return DecodeOutput {
                text: if run.reading_len == 0 {
                    String::new()
                } else {
                    reading.to_string()
                },
                path: Vec::new(),
                total_score: 0.0,
                base_score: 0.0,
                semantic_score: 0.0,
                colloc_score: 0.0,
                n_edges: run.n_edges,
                n_hypotheses: run.n_hypotheses,
                n_collocation_pairs: 0,
                latency_ms: run.started.elapsed().as_secs_f64() * 1000.0,
            };
        };
        let mut text = String::with_capacity(reading.len() * 2);
        let mut path = Vec::with_capacity(best.edge_indices.len());
        for &e_idx in &best.edge_indices {
            let edge = &run.arena[e_idx as usize];
            let surface = self.edge_surface(edge, reading, &run.char_bytes);
            text.push_str(surface);
            path.push(DecodedEdgeInfo {
                start: edge.start,
                end: edge.end,
                surface_id: edge.surface_id,
                left_id: edge.left_id,
                right_id: edge.right_id,
                word_cost: edge.word_cost,
                sem_id: edge.sem_id,
                unknown: edge.unknown,
                surface: surface.to_string(),
                matched_reading: edge.matched_reading.clone(),
            });
        }
        DecodeOutput {
            text,
            path,
            total_score: best.score,
            base_score: best.base,
            semantic_score: best.semantic,
            colloc_score: best.colloc,
            n_edges: run.n_edges,
            n_hypotheses: run.n_hypotheses,
            n_collocation_pairs: best.n_colloc,
            latency_ms: run.started.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Finalist indices to emit as the n-best list, best first.
    ///
    /// `[0]` is finalist `0` -- the Pass 2 winner `decode_with_katakana` reports
    /// -- and never anything else: Pass 2 re-scores only `finalists[..top_k]` and
    /// leaves the untouched Pass 1 tail in place, so a raw score sort could put a
    /// tail path in front of it.  The rest follow in descending `total_score`
    /// with one entry per distinct surface.
    fn rank_paths(&self, run: &DecodeRun, reading: &str, max_paths: usize) -> Vec<usize> {
        if run.finalists.is_empty() || max_paths == 0 || run.reading_len == 0 {
            return vec![0];
        }
        let texts: Vec<String> = (0..run.finalists.len())
            .map(|index| self.run_output(run, reading, index).text)
            .collect();
        let mut order: Vec<usize> = (0..run.finalists.len()).collect();
        // `sort_by` is stable, so equal scores keep the Pass 1/2 order.
        order.sort_by(|&a, &b| run.finalists[b].score.total_cmp(&run.finalists[a].score));
        // Keep the Top-1 entry point's answer at `[0]` verbatim.
        if let Some(position) = order.iter().position(|&index| index == 0) {
            order.swap(0, position);
        }
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut ranked: Vec<usize> = Vec::with_capacity(max_paths);
        for index in order {
            if ranked.len() >= max_paths {
                break;
            }
            if seen.insert(texts[index].as_str()) {
                ranked.push(index);
            }
        }
        ranked
    }

    #[allow(clippy::too_many_arguments)]
    fn rescore_pass2_hyp(
        &self,
        hyp: &mut Hypothesis,
        params: &DecoderParams,
        reading: &str,
        char_bytes: &[usize],
        buckets: &[Vec<LatticeEdge>],
        arena: &[LatticeEdge],
        bucket_edge_ids: &[Vec<u32>],
        boundary_logs: &[f64],
        left: &LeftContextInput,
        seed_ids: &[i32],
        seed_func: &[bool],
        bos_prev_right: u16,
        tables: Option<&SemanticTables>,
        colloc: Option<&SparseCollocation>,
        dim: usize,
        allow_reselect: bool,
        overlay: Option<&DecodeOverlay>,
    ) {
        let p0_protect =
            params.protect_unindexed_margin > 0.0 || params.dominant_mozc_margin > 0.0;
        // One entry of the span being re-opened, with every score term that does
        // not depend on the orthographic tie group already folded in.  Collected
        // once per position so a candidate's collocation pair is looked up once
        // instead of once per rival.
        struct SpanEntry {
            cand_idx: u32,
            cand_mag: f64,
            cand_colloc: f64,
            cand_delta: f64,
            cand_res: f64,
            group: i32,
        }
        let path_len = hyp.edge_indices.len();
        // A local reselection at `pos_i` must be visible to `pos_i + 1` (its
        // `prev_rid` and its incoming collocation pair), so Pass 2 walks a
        // working copy of the path.
        let mut edges: Vec<u32> = hyp.edge_indices.clone();
        let mut reselected = false;

        // Collocation, attributed to the *earlier* word of each scored pair: the
        // pair `(w_i, particle, w_{i+1})` is credited at `i`, so tying a position
        // covers exactly the pair that changes with that word.  Every pair is
        // still counted once, so the sum is the whole path's collocation score.
        let mut edge_colloc_in = vec![0.0f64; path_len];
        let mut edge_colloc_out = vec![0.0f64; path_len];
        let mut edge_colloc_deltas = vec![0.0f64; path_len];
        let mut slot_walk: Option<CaseSlotWalk> = None;
        if let Some(col) = colloc {
            if params.case_slot_collocation {
                let mut walk = self.case_slot_colloc_walk(
                    params,
                    col,
                    reading,
                    char_bytes,
                    arena,
                    &edges,
                    left,
                );
                hyp.colloc = walk.total;
                hyp.n_colloc = walk.pairs;
                edge_colloc_in = std::mem::take(&mut walk.edge_in);
                edge_colloc_out = std::mem::take(&mut walk.edge_out);
                slot_walk = Some(walk);
            } else {
                let mut pairs = 0usize;
                let mut prev_content: Option<(&str, &str, Option<usize>)> =
                    if left.seed_surface.is_empty() {
                        None
                    } else {
                        Some((left.seed_surface, left.seed_lemma, None))
                    };
                let mut pending = left.seed_particle.to_string();
                for (pos_i, &e_idx) in edges.iter().enumerate() {
                    let edge = &arena[e_idx as usize];
                    if self.is_content(edge) && edge.surface_id >= 0 {
                        if let Some((w1, w1_l, w1_pos)) = prev_content {
                            if !pending.is_empty() {
                                let w2 = self.edge_surface(edge, reading, char_bytes);
                                let w2_l = self.edge_lemma(edge);
                                let raw_lookup = col.score(w1, &pending, w2, w1_l, w2_l) as f64;
                                let delta = params.colloc_scale
                                    * transform_colloc_score(
                                        raw_lookup,
                                        params.colloc_transform,
                                        params.colloc_cap,
                                    );
                                edge_colloc_in[pos_i] = delta;
                                edge_colloc_deltas[w1_pos.unwrap_or(pos_i)] += delta;
                                pairs += 1;
                            }
                        }
                        prev_content = Some((
                            self.edge_surface(edge, reading, char_bytes),
                            self.edge_lemma(edge),
                            Some(pos_i),
                        ));
                        pending.clear();
                    } else if self.is_particle(edge) {
                        pending.push_str(self.edge_surface(edge, reading, char_bytes));
                        if pending.chars().count() > 3 {
                            pending = last_n_chars(&pending, 3);
                        }
                    } else if edge.punct {
                        prev_content = None;
                        pending.clear();
                    }
                }
                hyp.colloc = edge_colloc_deltas.iter().sum();
                hyp.n_colloc = pairs;
            }
        }

        // The left-seed pair has no earlier path position, so the first content
        // word hosts it, unless punctuation resets the pair before that word.
        // Under `case_slot_collocation` the seed is a pending slot instead and
        // the walk above already attributes its pairs.
        let mut seed_host_pos: Option<usize> = None;
        if colloc.is_some()
            && !params.case_slot_collocation
            && !left.seed_surface.is_empty()
            && !left.seed_particle.is_empty()
        {
            for (pos_i, &e_idx) in edges.iter().enumerate() {
                let edge = &arena[e_idx as usize];
                if edge.punct {
                    break;
                }
                if self.is_content(edge) && edge.surface_id >= 0 {
                    seed_host_pos = Some(pos_i);
                    break;
                }
            }
        }
        let mut colloc_tie_adj = 0.0f64;

        if let Some(t) = tables {
            let mut sem_total = 0.0f64;
            let mut l_ids = Vec::<i32>::with_capacity(params.context_k);
            let mut l_func = Vec::<bool>::with_capacity(params.context_k);
            let mut r_ids = Vec::<i32>::with_capacity(params.context_k);
            let mut r_func = Vec::<bool>::with_capacity(params.context_k);
            let mut raw_left = vec![0.0f32; dim];
            let mut raw_right = vec![0.0f32; dim];
            let mut ctx_left_norm = vec![0.0f32; dim];
            let mut ctx_right_norm = vec![0.0f32; dim];
            let mut ctx_both = vec![0.0f32; dim];
            let mut ctx_i8 = vec![0i8; dim];

            let mut tail_norm_vec = vec![0.0f32; dim];
            let mut tail_min_pos = path_len;
            let mut has_tail_vec = false;
            // T3-1 residual query, reused by every position of this sweep, and
            // the same-`(start, end)` entries of the span being re-opened plus
            // the per-orthographic-group maxima ties compete on.
            let mut q_res_buf = Vec::<f32>::new();
            let mut has_q_res;
            let mut span_entries: Vec<SpanEntry> = Vec::new();
            let mut group_max: Vec<(i32, f64, f64)> = Vec::new();
            if params.tail_pred_weight > 0.0 {
                let mut tail_edges: Vec<(usize, i32)> = Vec::with_capacity(2);
                for p_idx in (0..path_len).rev() {
                    let pe = &arena[edges[p_idx] as usize];
                    if pe.sem_id >= 0
                        && Self::sem_indexed(t, pe.sem_id, overlay)
                        && !pe.unknown
                        && !self.is_functional(pe)
                    {
                        tail_edges.push((p_idx, pe.sem_id));
                        if tail_edges.len() == 2 {
                            break;
                        }
                    }
                }
                if !tail_edges.is_empty() {
                    tail_min_pos = tail_edges.last().map(|&(idx, _)| idx).unwrap_or(path_len);
                    let mut raw_tail = vec![0.0f32; dim];
                    for (rank, &(_, sid)) in tail_edges.iter().enumerate() {
                        let w = if params.distance_decay {
                            1.0 / ((rank + 1) as f32)
                        } else {
                            1.0
                        };
                        t.add_scaled_projected_row(sid, 1, w, true, &mut raw_tail, overlay);
                    }
                    let tn = l2_norm(&raw_tail);
                    if tn > 0.0 {
                        normalize_into(&raw_tail, tn, &mut tail_norm_vec);
                        has_tail_vec = true;
                    }
                }
            }

            let n_left = seed_ids.len();
            let mut comb_ids = Vec::<i32>::with_capacity(n_left + path_len);
            let mut comb_func = Vec::<bool>::with_capacity(n_left + path_len);
            comb_ids.extend_from_slice(seed_ids);
            comb_func.extend_from_slice(seed_func);
            for &e_idx in &edges {
                let pe = &arena[e_idx as usize];
                comb_ids.push(pe.sem_id);
                comb_func.push(pe.unknown || self.is_functional(pe));
            }

            for pos_i in 0..path_len {
                let edge = &arena[edges[pos_i] as usize];
                let is_first = pos_i == 0;
                // `pass2_reselect_all` re-opens every content span of the path,
                // `pass2_reselect_pos0` only the first one.  A homophone span
                // with the T3-1 residual enabled is always re-openable, because
                // that is exactly where the residual carries evidence.
                // 学習で意味ベクトルを得た語を含むスパンは、T3-1 residual が
                // 無くても Pass 2 で開き直して右文脈込みで選び直す。
                let learned_span = buckets.get(edge.start).is_some_and(|span| {
                    span.iter()
                        .any(|cand| cand.end == edge.end && Self::is_virtual(cand, overlay))
                });
                let is_homophone_span = learned_span
                    || (params.homophone_residual_scale > 0.0
                        && self.homophone_residual.is_some()
                        && !edge.unknown
                        && !edge.punct
                        && self.is_content(edge)
                        && edge.sem_id >= 0
                        && Self::span_has_competing_homophones(&buckets[edge.start], edge.end));
                let allow_here = allow_reselect
                    && (params.pass2_reselect_all || is_first || is_homophone_span)
                    && !edge.unknown
                    && !edge.punct;
                let tie_group = params.tie_orthographic_variants
                    && edge.ortho_group >= 0
                    && self.index.has_ortho_groups();
                if !tie_group
                    && !Self::sem_indexed(t, edge.sem_id, overlay)
                    && !allow_here
                {
                    continue;
                }
                l_ids.clear();
                l_func.clear();
                let cur = n_left + pos_i;
                let l_start = cur.saturating_sub(params.context_k);
                l_ids.extend_from_slice(&comb_ids[l_start..cur]);
                l_func.extend_from_slice(&comb_func[l_start..cur]);
                r_ids.clear();
                r_func.clear();
                let mut r_consumed_end = pos_i + 1;
                if params.content_right_window {
                    for next_i in (pos_i + 1)..path_len {
                        let ne = &arena[edges[next_i] as usize];
                        let is_f = ne.unknown || self.is_functional(ne);
                        if !is_f && Self::sem_indexed(t, ne.sem_id, overlay) {
                            r_ids.push(ne.sem_id);
                            r_func.push(false);
                            r_consumed_end = next_i + 1;
                            if r_ids.len() >= params.context_k {
                                break;
                            }
                        }
                    }
                } else {
                    let r_end = path_len.min(pos_i + 1 + params.context_k);
                    r_consumed_end = r_end;
                    for next_i in (pos_i + 1)..r_end {
                        let ne = &arena[edges[next_i] as usize];
                        r_ids.push(ne.sem_id);
                        r_func.push(ne.unknown || self.is_functional(ne));
                    }
                }

                let use_tail = has_tail_vec && pos_i < tail_min_pos;
                let has_far = params.far_right_weight > 0.0 && r_consumed_end < path_len;
                let has_any = l_ids
                    .iter()
                    .any(|&x| Self::sem_indexed(t, x, overlay))
                    || r_ids
                        .iter()
                        .any(|&x| Self::sem_indexed(t, x, overlay))
                    || use_tail
                    || has_far;
                if !has_any {
                    continue;
                }

                // T3-1: one MLP evaluation per position at most, into this
                // sweep's own buffer. `false` means this position contributes
                // no residual at all (no competing homophones, an empty context
                // pair under the zero-context invariant, or a semantic
                // dimension the table cannot read).
                has_q_res = is_homophone_span
                    && match self.homophone_residual.as_ref() {
                        Some(tab) => tab.context_query_into(
                            t,
                            &l_ids,
                            &l_func,
                            &r_ids,
                            &r_func,
                            &mut q_res_buf,
                        ),
                        None => false,
                    };
                let residual_delta_of = |sem_id: i32| -> f64 {
                    match (self.homophone_residual.as_ref(), has_q_res) {
                        (Some(tab), true) => {
                            params.homophone_residual_scale * tab.delta(&q_res_buf, sem_id)
                        }
                        _ => 0.0,
                    }
                };

                let norm_l = t.build_one_side(
                    &l_ids,
                    &l_func,
                    params.context_k,
                    params.distance_decay,
                    false,
                    &mut raw_left,
                    overlay,
                );
                let mut norm_r = t.build_one_side(
                    &r_ids,
                    &r_func,
                    params.context_k,
                    params.distance_decay,
                    true,
                    &mut raw_right,
                    overlay,
                );
                if params.far_right_weight > 0.0 && r_consumed_end < path_len {
                    let fw = params.far_right_weight as f32;
                    for next_i in r_consumed_end..path_len {
                        let ne = &arena[edges[next_i] as usize];
                        if !ne.unknown
                            && !self.is_functional(ne)
                            && Self::sem_indexed(t, ne.sem_id, overlay)
                        {
                            let dist = next_i - pos_i;
                            let w = if params.distance_decay {
                                fw / (dist as f32)
                            } else {
                                fw
                            };
                            t.add_scaled_projected_row(
                                ne.sem_id,
                                dist,
                                w,
                                true,
                                &mut raw_right,
                                overlay,
                            );
                        }
                    }
                    norm_r = l2_norm(&raw_right);
                }
                normalize_into(&raw_left, norm_l, &mut ctx_left_norm);
                normalize_into(&raw_right, norm_r, &mut ctx_right_norm);
                if use_tail {
                    let tw = params.tail_pred_weight as f32;
                    for j in 0..dim {
                        ctx_right_norm[j] += tw * tail_norm_vec[j];
                    }
                    let rn_tail = l2_norm(&ctx_right_norm);
                    if rn_tail > 0.0 {
                        let inv = 1.0 / rn_tail;
                        for x in &mut ctx_right_norm {
                            *x *= inv;
                        }
                    }
                }

                for j in 0..dim {
                    ctx_both[j] = ctx_left_norm[j] + ctx_right_norm[j];
                }
                let both_norm = l2_norm(&ctx_both);
                if both_norm > 0.0 {
                    let inv = 1.0 / both_norm;
                    for x in &mut ctx_both {
                        *x *= inv;
                    }
                }

                let confidence = if params.use_confidence_gating {
                    let mut raw_sum_sq = 0.0f32;
                    for j in 0..dim {
                        let dval = raw_left[j] + raw_right[j];
                        raw_sum_sq += dval * dval;
                    }
                    let rn = raw_sum_sq.sqrt();
                    ((rn as f64) / params.conf_tau).tanh()
                } else {
                    1.0
                };

                let q_scale = if params.table_mode == TableMode::Int8 || t.float_rows.is_none() {
                    quantize_row_i8(&ctx_both, &mut ctx_i8, 1e-12)
                } else {
                    0.0
                };
                let prev_rid = if is_first {
                    bos_prev_right
                } else {
                    arena[edges[pos_i - 1] as usize].right_id
                };
                let next_lid = if pos_i + 1 == path_len {
                    EOS_LEFT_ID
                } else {
                    arena[edges[pos_i + 1] as usize].left_id
                };
                let needs_span_stats = params.prior_decay > 0.0 || p0_protect;
                let (min_mozc, best_sem, min_indexed_mozc, _) = if needs_span_stats {
                    self.span_mozc_stats(params, &buckets[edge.start], edge.end, prev_rid)
                } else {
                    (0.0, -1, 0.0, false)
                };
                // With `next_lid` known in Pass 2, a functional word whose
                // right-connection beats a content alternative (such as `いや`
                // + `相談` vs `嫌` + `相談`) can be detected without pruning
                // Pass 1 prematurely.
                let (path_min_mozc, path_best_is_func) = if p0_protect {
                    let mut p_best = f64::INFINITY;
                    let mut p_func = false;
                    for cand in buckets[edge.start].iter().filter(|c| c.end == edge.end) {
                        let c_path = self.edge_mozc_cost(params, cand, prev_rid)
                            + self.connection_cost(cand.right_id, next_lid) as f64;
                        if c_path < p_best {
                            p_best = c_path;
                            p_func = self.is_functional(cand);
                        }
                    }
                    (p_best, p_func)
                } else {
                    (0.0, false)
                };
                let left_zero_boost = if is_first && norm_l == 0.0 && (norm_r > 0.0 || use_tail) {
                    params.left_zero_sem_boost
                } else {
                    1.0
                };
                let compute_cand_delta = |cand: &LatticeEdge, c_colloc: f64| -> f64 {
                    if !Self::sem_indexed(t, cand.sem_id, overlay) {
                        return 0.0;
                    }
                    let mut sim = self.single_similarity(
                        t,
                        params.table_mode,
                        &ctx_both,
                        &ctx_i8,
                        q_scale,
                        cand.sem_id,
                        overlay,
                    ) as f64;
                    let clamp_sim = match params.sem_nonneg_mode {
                        1 => true,
                        2 => buckets
                            .get(cand.start)
                            .map(|span| Self::sem_clamps(params, span, cand.end))
                            .unwrap_or(false),
                        _ => params.sem_nonneg,
                    };
                    if clamp_sim {
                        sim = sim.max(0.0);
                    }
                    let edge_len = (cand.end - cand.start) as f64;
                    let scaled = if params.char_length_scaling {
                        sim * scaled_edge_len(edge_len, params.len_scale_mode)
                    } else {
                        sim
                    };
                    let pos_w = self.semantic_pos_weight(cand, params.apply_pos_weight);
                    let mut prior_gate = 1.0f64;
                    let edge_mozc = if needs_span_stats {
                        self.edge_mozc_cost(params, cand, prev_rid)
                    } else {
                        0.0
                    };
                    if params.prior_decay > 0.0 {
                        let excess = (edge_mozc - min_mozc).max(0.0);
                        if excess > params.prior_grace {
                            prior_gate =
                                (-(excess - params.prior_grace) / params.prior_decay).exp();
                        }
                    }
                    let mut delta = params.semantic_scale
                        * left_zero_boost
                        * pos_w
                        * scaled
                        * confidence
                        * prior_gate;
                    let cand_path_mozc = if p0_protect {
                        edge_mozc + self.connection_cost(cand.right_id, next_lid) as f64
                    } else {
                        0.0
                    };
                    if p0_protect
                        && delta > 0.0
                        && (Self::span_protects(
                            params,
                            min_mozc,
                            best_sem,
                            min_indexed_mozc,
                            edge_mozc,
                            c_colloc,
                            false,
                            false,
                        ) || Self::func_protects(
                            params,
                            path_min_mozc,
                            path_best_is_func,
                            cand_path_mozc,
                            self.is_functional(cand),
                            c_colloc,
                        ))
                    {
                        delta = 0.0;
                    }
                    delta
                };

                let cand_residual = |cand: &LatticeEdge, c_colloc: f64| -> f64 {
                    if !is_homophone_span || !self.is_content(cand) {
                        return 0.0;
                    }
                    let residual = residual_delta_of(cand.sem_id);
                    if p0_protect && residual > 0.0 {
                        let cand_path_mozc = self.edge_mozc_cost(params, cand, prev_rid)
                            + self.connection_cost(cand.right_id, next_lid) as f64;
                        if Self::func_protects(
                            params,
                            path_min_mozc,
                            path_best_is_func,
                            cand_path_mozc,
                            self.is_functional(cand),
                            c_colloc,
                        ) {
                            return 0.0;
                        }
                    }
                    residual
                };

                // Collocation pairs that touch this position: the pair ending at
                // it (the left seed or a real content word plus its particles)
                // and the pair starting at it.  Only tying and reselection need
                // them, so the plain rescoring path keeps its single lookup.
                let want_pairs = (tie_group || allow_here) && colloc.is_some();
                // Surfaces and lemmas borrow from the reading, the index and the
                // left context, so only the rebuilt particle needs an owner.
                let mut in_target: Option<(&str, String, &str)> = None;
                let mut out_target: Option<(String, &str, &str)> = None;
                if want_pairs {
                    let mut pending_in = String::new();
                    let mut walk = pos_i;
                    while walk > 0 {
                        let ne = &arena[edges[walk - 1] as usize];
                        if ne.punct {
                            break;
                        }
                        if self.is_content(ne) {
                            if ne.surface_id >= 0 {
                                if !pending_in.is_empty() {
                                    in_target = Some((
                                        self.edge_surface(ne, reading, char_bytes),
                                        std::mem::take(&mut pending_in),
                                        self.edge_lemma(ne),
                                    ));
                                }
                                break;
                            }
                        } else if self.is_particle(ne) {
                            let mut joined = self.edge_surface(ne, reading, char_bytes).to_string();
                            joined.push_str(&pending_in);
                            pending_in = last_n_chars(&joined, 3);
                        }
                        walk -= 1;
                    }
                    if walk == 0 && !left.seed_surface.is_empty() {
                        let mut joined = left.seed_particle.to_string();
                        joined.push_str(&pending_in);
                        let particle = last_n_chars(&joined, 3);
                        if !particle.is_empty() {
                            in_target =
                                Some((left.seed_surface, particle, left.seed_lemma));
                        }
                    }

                    let mut pending_out = String::new();
                    for next_i in (pos_i + 1)..path_len {
                        let ne = &arena[edges[next_i] as usize];
                        if ne.punct {
                            break;
                        }
                        if self.is_content(ne) {
                            if ne.surface_id >= 0 && !pending_out.is_empty() {
                                out_target = Some((
                                    std::mem::take(&mut pending_out),
                                    self.edge_surface(ne, reading, char_bytes),
                                    self.edge_lemma(ne),
                                ));
                            }
                            break;
                        } else if self.is_particle(ne) {
                            pending_out.push_str(self.edge_surface(ne, reading, char_bytes));
                            if pending_out.chars().count() > 3 {
                                pending_out = last_n_chars(&pending_out, 3);
                            }
                        }
                    }
                }

                // `(incoming pair, outgoing pair)` collocation deltas of `cand`.
                let cand_colloc = |cand: &LatticeEdge| -> (f64, f64) {
                    let col = match colloc {
                        Some(col) => col,
                        None => return (0.0, 0.0),
                    };
                    if !self.is_content(cand) || cand.surface_id < 0 {
                        return (0.0, 0.0);
                    }
                    let c_surf = self.edge_surface(cand, reading, char_bytes);
                    let c_lemma = self.edge_lemma(cand);
                    let cand_pred = self.is_predicate(cand);
                    let mut c_in = 0.0f64;
                    let mut c_out = 0.0f64;
                    let pair_delta = |w1: &str, particle: &str, w1_l: &str| -> f64 {
                        let raw = col.score(w1, particle, c_surf, w1_l, c_lemma) as f64;
                        params.colloc_scale
                            * transform_colloc_score(
                                raw,
                                params.colloc_transform,
                                params.colloc_cap,
                            )
                    };
                    if let Some((w1, particle, w1_l)) = in_target.as_ref() {
                        // Under `case_slot_collocation` a case particle followed by
                        // a noun is not a pair: it opens a slot instead.
                        if !params.case_slot_collocation
                            || cand_pred
                            || ends_adnominal(particle)
                        {
                            c_in = pair_delta(w1, particle, w1_l);
                        }
                    }
                    if params.case_slot_collocation && cand_pred {
                        if let Some(walk) = slot_walk.as_ref() {
                            if let Some(slots) = walk.slots_at.get(pos_i) {
                                for slot in slots {
                                    let (w1, w1_l) = self.case_slot_word(slot);
                                    if w1.is_empty() {
                                        continue;
                                    }
                                    let duplicate = in_target.as_ref().is_some_and(
                                        |(target_w1, target_particle, _)| {
                                            target_particle == &slot.particle
                                                && *target_w1 == w1
                                        },
                                    );
                                    if duplicate {
                                        continue;
                                    }
                                    c_in += pair_delta(w1, &slot.particle, w1_l);
                                }
                            }
                        }
                    }
                    if let Some((particle, w2, w2_l)) = out_target.as_ref() {
                        if !params.case_slot_collocation || ends_adnominal(particle) {
                            let raw = col.score(c_surf, particle, w2, c_lemma, w2_l) as f64;
                            c_out = params.colloc_scale
                                * transform_colloc_score(
                                    raw,
                                    params.colloc_transform,
                                    params.colloc_cap,
                                );
                        }
                    }
                    (c_in, c_out)
                };

                let hosts_seed = seed_host_pos == Some(pos_i);
                let mut exemption_colloc = edge_colloc_in[pos_i];
                let own_colloc = if params.case_slot_collocation {
                    edge_colloc_out[pos_i]
                } else {
                    edge_colloc_deltas[pos_i]
                };
                if tie_group {
                    let (edge_in, edge_out) = cand_colloc(edge);
                    let mut tied_out = edge_out;
                    let mut tied_seed_in = if hosts_seed { edge_in } else { 0.0 };
                    for cand in &buckets[edge.start] {
                        if cand.end == edge.end && cand.ortho_group == edge.ortho_group {
                            let (ci, co) = cand_colloc(cand);
                            if ci > exemption_colloc {
                                exemption_colloc = ci;
                            }
                            if co > tied_out {
                                tied_out = co;
                            }
                            if hosts_seed && ci > tied_seed_in {
                                tied_seed_in = ci;
                            }
                        }
                    }
                    colloc_tie_adj += (tied_out + tied_seed_in) - own_colloc;
                }

                if allow_here {
                    let span_bucket = &buckets[edge.start];
                    let span_ids = &bucket_edge_ids[edge.start];
                    let has_ortho_groups = params.tie_orthographic_variants
                        && self.index.has_ortho_groups();
                    // Only the entries that end where `edge` does can win this
                    // span, and `span_bucket` also holds every *longer* span
                    // starting here.  Gathering them once keeps the sweep
                    // linear: the tie groups used to re-run every candidate's
                    // collocation lookups for every candidate.  `ortho_group >=
                    // 0` implies a dictionary edge (OOV edges carry `-1`), so a
                    // group never holds an entry this list skipped.
                    span_entries.clear();
                    group_max.clear();
                    let mut span_floor = f64::INFINITY;
                    let want_floor = params.span_cost_saturate > 0.0;
                    for (b_idx, cand) in span_bucket.iter().enumerate() {
                        if cand.end != edge.end || cand.unknown {
                            continue;
                        }
                        let cand_mag = Self::shaped_word_cost(params, cand.word_cost)
                            + self.connection_cost(prev_rid, cand.left_id) as f64
                            + self.connection_cost(cand.right_id, next_lid) as f64;
                        if want_floor && self.is_content(cand) && cand_mag < span_floor {
                            span_floor = cand_mag;
                        }
                        let (c_in, c_out) = cand_colloc(cand);
                        let cand_colloc_total = c_in + c_out;
                        // A tie reads every group member with its *own*
                        // collocation total, so this - not the group maximum
                        // below - is the value a member bids with.
                        let cand_delta = compute_cand_delta(cand, cand_colloc_total);
                        let cand_res = cand_residual(cand, cand_colloc_total);
                        if has_ortho_groups && cand.ortho_group >= 0 {
                            // 仮想ベクトルは意味スコアの共有元・共有先の両方から外し、共起だけ共有する。
                            let sem_share = if Self::is_virtual(cand, overlay) {
                                f64::NEG_INFINITY
                            } else {
                                cand_delta
                            };
                            // A group is a handful of kana variants at most, so
                            // probing it linearly beats hashing and never
                            // allocates.
                            match group_max
                                .iter_mut()
                                .find(|(group, ..)| *group == cand.ortho_group)
                            {
                                Some(slot) => {
                                    if cand_colloc_total > slot.1 {
                                        slot.1 = cand_colloc_total;
                                    }
                                    if sem_share > slot.2 {
                                        slot.2 = sem_share;
                                    }
                                }
                                None => group_max.push((
                                    cand.ortho_group,
                                    cand_colloc_total,
                                    sem_share,
                                )),
                            }
                        }
                        span_entries.push(SpanEntry {
                            cand_idx: span_ids[b_idx],
                            cand_mag,
                            cand_colloc: cand_colloc_total,
                            cand_delta,
                            cand_res,
                            group: cand.ortho_group,
                        });
                    }
                    if span_entries.len() >= 2 {
                        let content_span = self.is_content(edge);
                        // Same span-local, content-only saturation as the main loop,
                        // so Pass 2 re-ranks the span on the same compressed costs.
                        let saturate_span = |mag: f64| -> f64 {
                            if !content_span {
                                return mag;
                            }
                            Self::saturate_span_cost(
                                mag,
                                span_floor,
                                params.span_cost_saturate,
                                params.span_cost_deadband.max(0.0),
                            )
                        };
                        let mut best_idx = edges[pos_i];
                        let mut best_total = f64::NEG_INFINITY;
                        for entry in &span_entries {
                            let cand_base = -params.mozc_scale * saturate_span(entry.cand_mag);
                            let mut cand_colloc_total = entry.cand_colloc;
                            let mut cand_sem = entry.cand_delta;
                            let cand_res = entry.cand_res;
                            if has_ortho_groups && entry.group >= 0 {
                                if let Some(&(_, group_colloc, group_delta)) = group_max
                                    .iter()
                                    .find(|(group, ..)| *group == entry.group)
                                {
                                    let cand = &arena[entry.cand_idx as usize];
                                    let cand_is_virt = Self::is_virtual(cand, overlay);
                                    if group_colloc != cand_colloc_total {
                                        // `span_protects` reads the collocation
                                        // total, so the delta has to be asked
                                        // again with the group's total.
                                        cand_colloc_total = group_colloc;
                                        cand_sem = compute_cand_delta(cand, group_colloc);
                                    }
                                    if !cand_is_virt && group_delta > cand_sem {
                                        cand_sem = group_delta;
                                    }
                                }
                            }
                            let total = cand_base + cand_sem + cand_res + cand_colloc_total;
                            if total > best_total {
                                best_total = total;
                                best_idx = entry.cand_idx;
                            }
                        }
                        if best_idx != edges[pos_i] {
                            edges[pos_i] = best_idx;
                            reselected = true;
                            // Later positions read this word through
                            // `comb_ids`, so keep the window in step.
                            let new_edge = &arena[best_idx as usize];
                            comb_ids[cur] = new_edge.sem_id;
                            comb_func[cur] = new_edge.unknown || self.is_functional(new_edge);
                        }
                    }
                }

                // A position that just changed is re-scored from scratch below
                // (`alt`), so its stale contribution here is never adopted.
                // The residual joins the same accumulator as the semantic
                // delta, so `hyp.score = base + semantic + colloc` still holds
                // and a fresh rescore never inherits a stale contribution.
                let mut edge_sem_delta = compute_cand_delta(edge, exemption_colloc);
                if tie_group && !Self::is_virtual(edge, overlay) {
                    for cand in &buckets[edge.start] {
                        if cand.end == edge.end
                            && cand.ortho_group == edge.ortho_group
                            && !Self::is_virtual(cand, overlay)
                        {
                            let cand_delta = compute_cand_delta(cand, exemption_colloc);
                            if cand_delta > edge_sem_delta {
                                edge_sem_delta = cand_delta;
                            }
                        }
                    }
                }
                sem_total += edge_sem_delta + cand_residual(edge, exemption_colloc);
            }
            hyp.semantic = sem_total;
        }
        hyp.colloc += colloc_tie_adj;
        hyp.score = hyp.base + hyp.semantic + hyp.colloc;

        if allow_reselect {
            // `edges` may have changed, so only the fresh Pass 2 rescore on `alt`
            // is valid; never return the mid-sweep mutated `hyp`.
            if reselected && edges != hyp.edge_indices {
                let mut orig = hyp.clone();
                self.rescore_pass2_hyp(
                    &mut orig,
                    params,
                    reading,
                    char_bytes,
                    buckets,
                    arena,
                    bucket_edge_ids,
                    boundary_logs,
                    left,
                    seed_ids,
                    seed_func,
                    bos_prev_right,
                    tables,
                    colloc,
                    dim,
                    false,
                    overlay,
                );
                let mut alt = hyp.clone();
                alt.edge_indices = edges;
                alt.base = self.path_base_score(
                    params,
                    boundary_logs,
                    buckets,
                    arena,
                    &alt.edge_indices,
                    bos_prev_right,
                );
                self.rescore_pass2_hyp(
                    &mut alt,
                    params,
                    reading,
                    char_bytes,
                    buckets,
                    arena,
                    bucket_edge_ids,
                    boundary_logs,
                    left,
                    seed_ids,
                    seed_func,
                    bos_prev_right,
                    tables,
                    colloc,
                    dim,
                    false,
                    overlay,
                );
                if alt.score > orig.score {
                    *hyp = alt;
                } else {
                    // `hyp` is mid-sweep at this point: its `semantic` and
                    // `colloc` mix the old word with the re-ordered path.  Keep
                    // the freshly rescored original instead of that leftover.
                    *hyp = orig;
                }
            }
        }
    }
}

#[cfg(test)]
mod numeral_tests {
    use super::numeral_value;

    #[test]
    fn parses_composed_readings() {
        assert_eq!(numeral_value("さんじゅう"), Some(30));
        assert_eq!(numeral_value("さんびゃく"), Some(300));
        assert_eq!(numeral_value("にせんご"), Some(2005));
        assert_eq!(numeral_value("にじゅうろく"), Some(26));
        assert_eq!(numeral_value("せんきゅうひゃくきゅうじゅういち"), Some(1991));
        assert_eq!(numeral_value("せんきゅうひゃくきゅうじゅう"), Some(1990));
        assert_eq!(numeral_value("せんきゅうひゃくきゅう"), Some(1909));
        assert_eq!(numeral_value("にひゃくごじゅうまん"), Some(2_500_000));
        assert_eq!(numeral_value("じゅっ"), Some(10));
    }

    #[test]
    fn rejects_partial_or_ordered_wrongly() {
        assert_eq!(numeral_value("さん"), Some(3));
        assert_eq!(numeral_value("ひゃくせん"), None);
        assert_eq!(numeral_value("さんじゅうごにち"), None);
        assert_eq!(numeral_value("こんにちは"), None);
        assert_eq!(numeral_value(""), None);
    }

    #[test]
    fn parses_digit_by_digit_readings() {
        assert_eq!(numeral_value("いちきゅうきゅうさん"), Some(1993));
        assert_eq!(numeral_value("いちれいれいれい"), Some(1000));
        assert_eq!(numeral_value("にぜろにろく"), Some(2026));
        assert_eq!(numeral_value("さんぜろきゅう"), Some(309));
    }

    #[test]
    fn parses_a_bare_zero() {
        assert_eq!(numeral_value("れい"), Some(0));
        assert_eq!(numeral_value("ぜろ"), Some(0));
        // A zero may not lead a `u64` digit run, and two-token runs stay words.
        assert_eq!(numeral_value("ぜろいちに"), None);
        assert_eq!(numeral_value("れいれい"), None);
    }

    #[test]
    fn short_digit_pairs_stay_ordinary_words() {
        // 西 / 国 / 四五 / 年に二パーセント must reach the dictionary, not the digit synthesis.
        assert_eq!(numeral_value("にし"), None);
        assert_eq!(numeral_value("くに"), None);
        assert_eq!(numeral_value("しご"), None);
        assert_eq!(super::digit_pair_value("にに"), None);
    }

    #[test]
    fn handles_sokuon_and_avoids_gozen_gogo_collisions() {
        assert_eq!(numeral_value("いちまんにせんはっぴゃく"), Some(12_800));
        assert_eq!(numeral_value("きゅうせんろっぴゃく"), Some(9_600));
        assert_eq!(numeral_value("さんぜん"), Some(3_000));
        assert_eq!(numeral_value("さんぜんはっぴゃく"), Some(3_800));
        assert_eq!(numeral_value("はっぴゃくひゃく"), None);
        assert_eq!(numeral_value("いちはっぴゃく"), None);
        // 午前九時 / 午後五時 / 午後一時 が数詞に化けないこと。
        assert_eq!(numeral_value("ごぜんく"), None);
        assert_eq!(numeral_value("ごごご"), None);
        assert_eq!(numeral_value("ごごいち"), None);
        assert_eq!(super::digit_pair_value("にしち"), None);
    }
}

#[cfg(test)]
mod word_cost_tests {
    use super::{DecoderParams, NayutaEngine};

    fn shaped(transform: u8, scale: f64, cost: i32) -> f64 {
        let params = DecoderParams {
            word_cost_transform: transform,
            word_cost_scale: scale,
            ..DecoderParams::default()
        };
        NayutaEngine::shaped_word_cost(&params, cost)
    }

    #[test]
    fn linear_transform_scales_the_raw_cost() {
        assert_eq!(shaped(0, 1.0, 2800), 2800.0);
        assert_eq!(shaped(0, 0.5, 2800), 1400.0);
        assert_eq!(shaped(0, 0.0, 2800), 0.0);
    }

    #[test]
    fn sqrt_and_log_compress_but_stay_on_the_mozc_scale() {
        let raw = 2800.0;
        let root = shaped(1, 1.0, 2800);
        let log = shaped(2, 1.0, 2800);
        assert!((root - 2800.0_f64.sqrt() * 30.0).abs() < 1e-9);
        assert!((log - (2801.0_f64).ln() * 150.0).abs() < 1e-9);
        // Both sit within an order of magnitude of the raw cost.
        assert!(root < raw && root > raw / 10.0);
        assert!(log < root);
        // The shape pivots at cost 900: cheaper words move up, dearer ones down.
        assert!(shaped(1, 1.0, 300) > 300.0);
        assert!(shaped(1, 1.0, 6400) < 6400.0);
        assert!((shaped(1, 1.0, 900) - 900.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod span_saturate_tests {
    use super::NayutaEngine;

    fn saturate_span_cost(cost: f64, floor: f64, cap: f64, band: f64) -> f64 {
        NayutaEngine::saturate_span_cost(cost, floor, cap, band)
    }

    #[test]
    fn below_the_floor_or_the_deadband_is_untouched() {
        // Never raise a candidate above (or push a cheaper one onto) the floor.
        assert_eq!(saturate_span_cost(900.0, 1000.0, 600.0, 800.0), 900.0);
        assert_eq!(saturate_span_cost(1000.0, 1000.0, 600.0, 800.0), 1000.0);
        // Small gaps survive verbatim, so spelling conventions keep their edge.
        assert_eq!(saturate_span_cost(1700.0, 1000.0, 600.0, 800.0), 1700.0);
        // Disabled cap is a no-op.
        assert_eq!(saturate_span_cost(9000.0, 1000.0, 0.0, 0.0), 9000.0);
    }

    #[test]
    fn large_gaps_are_capped_and_stay_monotone() {
        let floor = 1000.0;
        let (cap, band) = (600.0, 800.0);
        let big = saturate_span_cost(2900.0, floor, cap, band);
        assert!(big < 1000.0 + 800.0 + 600.0 + 1e-9);
        assert!(big > 1800.0);
        // Ordering is preserved across the whole range.
        let mut previous = f64::NEG_INFINITY;
        for step in 0..40 {
            let cost = 1000.0 + step as f64 * 250.0;
            let shaped = saturate_span_cost(cost, floor, cap, band);
            assert!(shaped >= previous);
            previous = shaped;
        }
    }
}

#[cfg(test)]
mod case_slot_tests {
    use super::{add_case_slot, ends_adnominal, CaseSlot, MAX_CASE_SLOTS};

    fn slot(particle: &str, surface: &str) -> CaseSlot {
        CaseSlot {
            particle: particle.to_string(),
            surface_id: 1,
            init_surface: surface.to_string(),
            init_lemma: String::new(),
        }
    }

    #[test]
    fn a_second_theme_replaces_the_first() {
        let mut slots = Vec::new();
        add_case_slot(&mut slots, slot("が", "a"));
        add_case_slot(&mut slots, slot("は", "b"));
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].particle, "は");
        assert_eq!(slots[0].init_surface, "b");
    }

    #[test]
    fn the_theme_survives_while_the_oldest_local_slot_is_evicted() {
        let mut slots = Vec::new();
        add_case_slot(&mut slots, slot("が", "subject"));
        for (idx, particle) in ["を", "に", "で"].iter().enumerate() {
            add_case_slot(&mut slots, slot(particle, &format!("local{idx}")));
        }
        assert_eq!(slots.len(), MAX_CASE_SLOTS);
        let particles: Vec<&str> = slots.iter().map(|s| s.particle.as_str()).collect();
        assert_eq!(particles, vec!["が", "に", "で"]);
    }

    #[test]
    fn a_repeated_local_slot_is_a_duplicate() {
        let mut slots = Vec::new();
        add_case_slot(&mut slots, slot("を", "book"));
        add_case_slot(&mut slots, slot("を", "book"));
        assert_eq!(slots.len(), 1);
        // A second object of the same particle is a different argument.
        add_case_slot(&mut slots, slot("を", "letter"));
        assert_eq!(slots.len(), 2);
    }

    #[test]
    fn only_adnominal_and_coordinating_bridges_pair_with_the_next_noun() {
        // の modifies the noun on its right, と between nouns coordinates them.
        assert!(ends_adnominal("の"));
        assert!(ends_adnominal("との"));
        assert!(ends_adnominal("と"));
        // が/を/に/で open a slot for a later predicate instead.
        for particle in ["が", "は", "を", "に", "で", "から", ""] {
            assert!(!ends_adnominal(particle), "{particle} must not be adnominal");
        }
    }
}

#[cfg(test)]
mod homophone_residual_tests {
    use super::{erf, gelu, HomophoneResidualTable, SemanticTables, Table};

    #[test]
    fn erf_matches_the_reference_values() {
        // Reference values from the `erf` implementation the Python twin uses.
        for (input, expected) in [
            (0.0_f64, 0.0_f64),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (-0.5, -0.520_499_877_813_046_5),
            (-1.5, -0.966_105_146_498_446_4),
        ] {
            assert!(
                (erf(input) - expected).abs() < 2e-7,
                "erf({input}) = {} != {expected}",
                erf(input)
            );
        }
    }

    #[test]
    fn gelu_is_the_exact_erf_formulation() {
        assert!((gelu(0.0) - 0.0).abs() < 1e-7);
        // 0.5 * x * (1 + erf(x / sqrt(2)))
        assert!((gelu(1.0) - 0.841_344_8).abs() < 1e-6);
        assert!((gelu(-1.0) + 0.158_655_25).abs() < 1e-6);
        // Large negative inputs go to zero, large positive ones stay linear.
        assert!(gelu(-8.0).abs() < 1e-6);
        assert!((gelu(8.0) - 8.0).abs() < 1e-4);
    }

    /// Rows: `sem 0 = [0, 1]`, `sem 1 = [1, 0]`, so a context of `sem 0`
    /// normalizes to exactly `[0, 1]` and `q_right[1] = 1`.
    fn semantic_tables() -> SemanticTables {
        SemanticTables {
            dim: 2,
            vocab: 2,
            max_k: 2,
            int8_rows: Table::owned(vec![0; 4]),
            int8_scales: Table::owned(vec![0.0; 2]),
            float_rows: Some(Table::owned(vec![0.0, 1.0, 1.0, 0.0])),
            m_left: None,
            m_right: None,
            m_left_k: 0,
            m_right_k: 0,
        }
    }

    /// `q_res[0] = gelu(6 + q_right[1]) - 6 ~= q_right[1]`, and entry `1` holds
    /// `1` at scale `1.0`, so `delta ~= max_delta * tanh(1 / max_delta)`.
    fn residual_table() -> HomophoneResidualTable {
        HomophoneResidualTable {
            sem_dim: 2,
            hidden_dim: 1,
            res_dim: 1,
            vocab: 2,
            max_delta: 100.0,
            zero_context_invariant: true,
            // `[q_left, q_right]` columns: only `q_right[1]` feeds the unit.
            w1: Table::owned(vec![0.0, 0.0, 0.0, 1.0]),
            b1: Table::owned(vec![6.0]),
            w2: Table::owned(vec![1.0]),
            b2: Table::owned(vec![-6.0]),
            entry_q: Table::owned(vec![0, 1]),
            entry_scales_f16: Table::owned(vec![0x0000, 0x3C00]), // 0.0, 1.0
            entry_bias_f16: Table::owned(vec![0x0000, 0x0000]),
        }
    }

    #[test]
    fn an_empty_context_pair_returns_no_query() {
        let tables = semantic_tables();
        let table = residual_table();
        assert!(table.context_query(&tables, &[], &[], &[], &[]).is_none());
        // An unresolved (`-1`) window is the same: nothing to encode.
        assert!(table
            .context_query(&tables, &[-1], &[false], &[-1], &[false])
            .is_none());
        // Functional slots are skipped by the content-only gather.
        assert!(table
            .context_query(&tables, &[0], &[true], &[0], &[true])
            .is_none());
    }

    #[test]
    fn the_query_reads_the_raw_rows_and_bounds_the_delta() {
        let tables = semantic_tables();
        let table = residual_table();
        let q_res = table
            .context_query(&tables, &[], &[], &[0], &[false])
            .expect("a non-empty context must produce a query");
        assert!((q_res[0] - 1.0).abs() < 1e-5, "q_res = {:?}", q_res);
        let delta = table.delta(&q_res, 1);
        assert!((delta - 1.0).abs() < 1e-3, "delta = {delta}");
        // Zero entries and out-of-range ids stay exactly zero.
        assert_eq!(table.delta(&q_res, 0), 0.0);
        assert_eq!(table.delta(&q_res, -1), 0.0);
        assert_eq!(table.delta(&q_res, 9), 0.0);
    }

    #[test]
    fn the_delta_never_exceeds_max_delta() {
        let tables = semantic_tables();
        let mut table = residual_table();
        table.max_delta = 3500.0;
        table.entry_q = Table::owned(vec![0, 127]);
        table.entry_scales_f16 = Table::owned(vec![0x0000, 0x5640]); // 100.0
        let q_res = table
            .context_query(&tables, &[], &[], &[0], &[false])
            .unwrap();
        let delta = table.delta(&q_res, 1);
        // 127 * 100 Mozc units of evidence, softly capped by the bound.
        assert!(delta > 3400.0 && delta < 3500.0, "delta = {delta}");
        // A disabled bound contributes nothing at all.
        table.max_delta = 0.0;
        assert_eq!(table.delta(&q_res, 1), 0.0);
    }

    #[test]
    fn the_table_stays_within_the_on_device_budget() {
        // `V = 300_000`, `res_dim = 24`: int8 rows + float16 scale/bias.
        let vocab = 300_000usize;
        let res_dim = 24usize;
        let table = HomophoneResidualTable {
            sem_dim: 128,
            hidden_dim: 64,
            res_dim,
            vocab,
            max_delta: 3500.0,
            zero_context_invariant: true,
            w1: Table::owned(vec![0.0; 64 * 2 * 128]),
            b1: Table::owned(vec![0.0; 64]),
            w2: Table::owned(vec![0.0; res_dim * 64]),
            b2: Table::owned(vec![0.0; res_dim]),
            entry_q: Table::owned(vec![0; vocab * res_dim]),
            entry_scales_f16: Table::owned(vec![0; vocab]),
            entry_bias_f16: Table::owned(vec![0; vocab]),
        };
        let mb = table.estimated_bytes() as f64 / (1024.0 * 1024.0);
        assert!(mb <= 8.5, "residual table is {mb} MiB");
    }
}

#[cfg(test)]
mod span_protect_tests {
    use super::{DecoderParams, NayutaEngine};

    fn params(margin: f64) -> DecoderParams {
        DecoderParams {
            protect_unindexed_margin: margin,
            ..DecoderParams::default()
        }
    }

    /// The three span statistics `span_protects` reads besides the candidate.
    #[derive(Clone, Copy)]
    struct Span {
        best_mozc: f64,
        best_sem: i32,
        min_indexed: f64,
    }

    fn protects(
        p: &DecoderParams,
        span: Span,
        cand_mozc: f64,
        colloc_delta: f64,
        best_is_func: bool,
        cand_is_func: bool,
    ) -> bool {
        NayutaEngine::span_protects(
            p,
            span.best_mozc,
            span.best_sem,
            span.min_indexed,
            cand_mozc,
            colloc_delta,
            best_is_func,
            cand_is_func,
        )
    }

    #[test]
    fn an_unindexed_span_winner_protects_against_margin_override() {
        // An unindexed span winner holding at least `protect_unindexed_margin`
        // over every indexed candidate protects the span from semantic override.
        let p = params(400.0);
        let span = Span {
            best_mozc: 2000.0,
            best_sem: -1,
            min_indexed: 2600.0, // 600 >= 400
        };
        assert!(protects(&p, span, 2900.0, 0.0, false, false));
        // Exactly the margin already protects.
        let at_margin = Span {
            min_indexed: 2400.0,
            ..span
        };
        assert!(protects(&p, at_margin, 2900.0, 0.0, false, false));
        // Below it the indexed homophone keeps its semantic chance.
        let below = Span {
            min_indexed: 2399.0,
            ..span
        };
        assert!(!protects(&p, below, 2900.0, 0.0, false, false));
        // An indexed winner leaves the rule inert.
        let indexed = Span {
            best_sem: 2148,
            ..span
        };
        assert!(!protects(&p, indexed, 2900.0, 0.0, false, false));
        // So does a disabled margin.
        assert!(!protects(&params(0.0), span, 2900.0, 0.0, false, false));
    }

    #[test]
    fn a_cheaper_functional_word_holds_its_span_against_a_content_override() {
        // `いや` (接続詞, 2455) over `嫌` (名詞, 2874): 419 Mozc points, just past
        // half the 400 margin, with no collocation pair either way.  The
        // indexed functional winner keeps the span, so semantics alone cannot
        // override it.
        let p = params(400.0);
        let span = Span {
            best_mozc: 2455.0,
            best_sem: 2148,
            min_indexed: 2455.0,
        };
        let cand_mozc = 2874.0;
        assert!(protects(&p, span, cand_mozc, 0.0, true, false));
        // A collocation pair in favour of the content word is real evidence.
        assert!(!protects(&p, span, cand_mozc, 25.0, true, false));
        // A functional candidate pays no such price.
        assert!(!protects(&p, span, cand_mozc, 0.0, true, true));
        // Nor is a content winner ever a functional edge case.
        assert!(!protects(&p, span, cand_mozc, 0.0, false, false));
        // Under half the margin the content word keeps its chance.
        assert!(!protects(&p, span, 2640.0, 0.0, true, false));
    }
}

#[cfg(test)]
mod left_context_tests {
    use super::{decoder_params_from_bundle, DecodedEdgeInfo, LeftContextEncoded, NayutaEngine};
    use crate::bundle::{
        param, Bundle, BUNDLE_ALIGN, BUNDLE_DIR_ENTRY_LEN, BUNDLE_HEADER_LEN, BUNDLE_MAGIC,
        BUNDLE_NAME_LEN, BUNDLE_PARAM_COUNT, BUNDLE_VERSION,
    };
    use crate::ffi::{cdparams_to_profile, CDecodeParams};

    /// 読みと、その読みのエントリ（表記 id, left_id, right_id, word_cost, sem_id）。
    type Bucket = (&'static str, (u32, u16, u16, i32, i32));
    /// テスト用辞書のエントリ（読み, 表記 id, left_id, right_id, word_cost, sem_id）。
    ///
    /// `left_id` は品詞 id（`0` 名詞 / `1` 助詞 / `2` 動詞）。 最後の 1 件は同じ
    /// 表記が別の読みで載る例で、表層表が最も安い 1 件だけを残すことを見る。
    const ENTRIES: [(&str, u32, u16, u16, i32, i32); 9] = [
        ("えき", 3, 0, 12, 3000, 8),
        ("きしゃ", 2, 0, 12, 4000, 7),
        ("てつどうはくぶつかん", 0, 0, 12, 5000, 42),
        ("で", 4, 1, 31, 800, -1),
        ("の", 1, 1, 31, 900, -1),
        ("はしった", 5, 2, 40, 6000, 11),
        ("こんにちは", 6, 0, 50, 4500, 15),
        ("にち", 7, 0, 12, 5500, 16),
        ("きしや", 2, 0, 12, 2000, 7),
    ];
    /// 表記 id 順の表層。
    const SURFACES: [&str; 8] = ["鉄道博物館", "の", "汽車", "駅", "で", "走った", "こんにちは", "にち"];
    /// 同じ並びの辞書形。
    const LEMMAS: [&str; 8] = ["鉄道博物館", "の", "汽車", "駅", "で", "走る", "こんにちは", "にち"];

    fn u32_bytes(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u64_bytes(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i16_bytes(values: &[i16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// セクション列から `NV2B` v2 のバイト列を組む。
    fn pack_sections(sections: &[(&str, Vec<u8>, u32)]) -> Vec<u8> {
        let mut dir = Vec::new();
        let mut body = Vec::new();
        let data_start = (BUNDLE_HEADER_LEN + sections.len() * BUNDLE_DIR_ENTRY_LEN)
            .div_ceil(BUNDLE_ALIGN)
            * BUNDLE_ALIGN;
        let mut offset = data_start;
        for (name, bytes, elem) in sections {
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
        out
    }

    /// テスト用の最小バンドル（`decode_profile` は任意）。
    fn bundle_bytes(profile: Option<Vec<u8>>) -> Vec<u8> {
        // `get_range` はバイト順の二分探索なので、読みはバイト順に並べる。
        let mut buckets: Vec<Bucket> = ENTRIES
            .iter()
            .map(|&(reading, sid, lid, rid, cost, sem)| (reading, (sid, lid, rid, cost, sem)))
            .collect();
        buckets.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));

        let mut r_bytes = Vec::new();
        let mut r_offs = vec![0u32];
        let mut bucket_offs = Vec::new();
        let mut entry_bytes = Vec::new();
        for (reading, (sid, lid, rid, cost, sem)) in &buckets {
            bucket_offs.push((entry_bytes.len() / 16) as u32);
            r_bytes.extend_from_slice(reading.as_bytes());
            r_offs.push(r_bytes.len() as u32);
            entry_bytes.extend_from_slice(&sid.to_le_bytes());
            entry_bytes.extend_from_slice(&lid.to_le_bytes());
            entry_bytes.extend_from_slice(&rid.to_le_bytes());
            entry_bytes.extend_from_slice(&cost.to_le_bytes());
            entry_bytes.extend_from_slice(&sem.to_le_bytes());
        }
        bucket_offs.push(buckets.len() as u32);

        let mut s_bytes = Vec::new();
        let mut s_offs = vec![0u32];
        let mut l_bytes = Vec::new();
        let mut l_offs = vec![0u32];
        for (surface, lemma) in SURFACES.iter().zip(LEMMAS.iter()) {
            s_bytes.extend_from_slice(surface.as_bytes());
            s_offs.push(s_bytes.len() as u32);
            l_bytes.extend_from_slice(lemma.as_bytes());
            l_offs.push(l_bytes.len() as u32);
        }

        let mut params = vec![0u64; BUNDLE_PARAM_COUNT];
        params[param::N_READINGS] = buckets.len() as u64;
        params[param::N_ENTRIES] = ENTRIES.len() as u64;
        params[param::N_SURFACES] = SURFACES.len() as u64;
        params[param::MAX_READING_CHARS] = 16;
        params[param::CONN_STRIDE] = 8;
        params[param::N_POS] = 3;

        let mut sections: Vec<(&str, Vec<u8>, u32)> = vec![
            ("params", u64_bytes(&params), 8),
            ("r_bytes", r_bytes, 1),
            ("r_offs", u32_bytes(&r_offs), 4),
            ("bucket_offs", u32_bytes(&bucket_offs), 4),
            ("entries", entry_bytes, 16),
            ("s_bytes", s_bytes, 1),
            ("s_offs", u32_bytes(&s_offs), 4),
            ("l_bytes", l_bytes, 1),
            ("l_offs", u32_bytes(&l_offs), 4),
            ("mozc_conn", i16_bytes(&[0; 64]), 2),
            ("pos_weights", f32_bytes(&[1.0, 0.2, 1.0]), 4),
            ("pos_is_func", vec![0, 1, 0], 1),
            ("pos_is_particle", vec![0, 1, 0], 1),
            ("pos_is_pred", vec![0, 0, 1], 1),
        ];
        if let Some(profile) = profile {
            sections.push(("decode_profile", profile, 8));
        }
        pack_sections(&sections)
    }

    fn engine() -> NayutaEngine {
        let bundle = Bundle::from_bytes(bundle_bytes(None)).expect("bundle");
        NayutaEngine::from_bundle(&bundle).expect("engine")
    }

    /// `decode_profile` の `f64` 並び（`CDecodeParams` の宣言順）。
    fn profile_bytes() -> Vec<u8> {
        let params = CDecodeParams {
            beam_size: 7,
            context_k: 3,
            ..CDecodeParams::default()
        };
        cdparams_to_profile(&params)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    }

    #[test]
    fn the_adopted_surface_rides_on_every_edge() {
        let engine = engine();
        let params = super::DecoderParams::default();
        let out = engine.decode("きしゃ", &[], &params);
        assert_eq!(out.text, "汽車");
        let edge: &DecodedEdgeInfo = &out.path[0];
        assert_eq!(edge.surface, "汽車");
        assert_eq!(edge.surface_id, 2);
        assert!(!edge.unknown);
        // 未知語は読みの切片がそのまま採用表記になる。
        let unknown = engine.decode("あ", &[], &params);
        assert_eq!(unknown.path[0].surface, "あ");
        assert_eq!(unknown.path[0].surface_id, -1);
        assert!(unknown.path[0].unknown);
        assert_eq!(unknown.text, "あ");
    }

    #[test]
    fn the_surface_table_keeps_the_cheapest_entry() {
        let engine = engine();
        let table = engine.surface_hash();
        let entry_idx = table.get(&engine.index, "汽車").expect("汽車");
        assert_eq!(engine.index.entry(entry_idx).word_cost, 2000);
        assert!(table.get(&engine.index, "存在しない語").is_none());
        assert!(table.get(&engine.index, "").is_none());
    }

    #[test]
    fn an_empty_context_has_no_seed() {
        let engine = engine();
        let encoded = engine.encode_left_context("");
        assert_eq!(encoded, LeftContextEncoded::default());
        assert_eq!(encoded.seed_right_id, 0);
        assert!(encoded.seed_surface.is_empty());
        // 借用ビューも同じ内容を指す。
        let input = encoded.as_input();
        assert!(input.hist_ids.is_empty());
        assert!(input.hist_func.is_empty());
        assert_eq!(input.seed_right_id, 0);
        assert_eq!(input.seed_surface, "");
        // 語数 0 の指定も空のデフォルトに落ちる。
        assert_eq!(
            engine.encode_left_context_slots("汽車", 0),
            LeftContextEncoded::default()
        );
    }

    #[test]
    fn a_content_word_becomes_the_seed() {
        let engine = engine();
        let encoded = engine.encode_left_context("汽車");
        assert_eq!(encoded.seed_surface, "汽車");
        assert_eq!(encoded.seed_lemma, "汽車");
        assert_eq!(encoded.seed_particle, "");
        assert_eq!(encoded.seed_right_id, 12);
        assert_eq!(encoded.hist_ids, vec![7]);
        assert_eq!(encoded.hist_func, vec![false]);
    }

    #[test]
    fn a_trailing_particle_moves_to_the_seed_particle() {
        let engine = engine();
        let encoded = engine.encode_left_context("鉄道博物館の");
        assert_eq!(encoded.seed_surface, "鉄道博物館");
        assert_eq!(encoded.seed_lemma, "鉄道博物館");
        assert_eq!(encoded.seed_particle, "の");
        // 直後の読みは「の」(right_id=31) から接続する。
        assert_eq!(encoded.seed_right_id, 31);
        // 助詞は seed 側に回るので履歴には残さない。
        assert_eq!(encoded.hist_ids, vec![42]);
        assert_eq!(encoded.hist_func, vec![false]);
    }

    #[test]
    fn the_history_covers_the_recent_words_oldest_first() {
        let engine = engine();
        let encoded = engine.encode_left_context("駅で汽車を");
        assert_eq!(encoded.seed_surface, "汽車");
        assert_eq!(encoded.seed_particle, "を");
        assert_eq!(encoded.seed_right_id, 12);
        // 駅（名詞）→ で（助詞）→ 汽車（名詞）の順。
        assert_eq!(encoded.hist_ids, vec![8, -1, 7]);
        assert_eq!(encoded.hist_func, vec![false, true, false]);
        // 語数を絞ると直近だけが残る。
        let short = engine.encode_left_context_slots("駅で汽車を", 2);
        assert_eq!(short.hist_ids, vec![-1, 7]);
        assert_eq!(short.seed_surface, "汽車");
        assert_eq!(short.seed_particle, "を");
    }

    #[test]
    fn unknown_words_are_skipped_without_losing_the_context() {
        let engine = engine();
        let encoded = engine.encode_left_context("未知語の汽車");
        assert_eq!(encoded.seed_surface, "汽車");
        assert_eq!(encoded.seed_particle, "");
        assert_eq!(encoded.hist_ids, vec![-1, 7]);
        assert_eq!(encoded.hist_func, vec![true, false]);
    }

    #[test]
    fn a_particle_only_context_keeps_the_connection_state() {
        let engine = engine();
        let encoded = engine.encode_left_context("の");
        // 直前が助詞なので表記は無いが、接続コストの状態だけは引き継ぐ。
        assert_eq!(encoded.seed_surface, "");
        assert_eq!(encoded.seed_particle, "");
        assert_eq!(encoded.seed_right_id, 31);
        assert_eq!(encoded.hist_ids, vec![-1]);
        assert_eq!(encoded.hist_func, vec![true]);
    }

    #[test]
    fn a_particle_split_without_a_host_word_falls_back_to_the_whole_context() {
        let engine = engine();
        // 「た」は助詞文字だが「走っ」は辞書に無いので、文脈全体で分割し直す。
        let encoded = engine.encode_left_context("走った");
        assert_eq!(encoded.seed_surface, "走った");
        assert_eq!(encoded.seed_lemma, "走る");
        assert_eq!(encoded.seed_particle, "");
        assert_eq!(encoded.seed_right_id, 40);
    }

    #[test]
    fn a_non_particle_word_ending_with_a_particle_char_is_not_split() {
        let engine = engine();
        // 「にち」が辞書に載っていても、「こんにちは」全体が 1 語なら末尾「は」を引き剥がさない。
        let encoded = engine.encode_left_context("こんにちは");
        assert_eq!(encoded.seed_surface, "こんにちは");
        assert_eq!(encoded.seed_particle, "");
        assert_eq!(encoded.seed_right_id, 50);
        assert_eq!(encoded.hist_ids, vec![15]);
        assert_eq!(encoded.hist_func, vec![false]);
    }

    #[test]
    fn an_entirely_unknown_context_has_no_seed() {
        let engine = engine();
        let encoded = engine.encode_left_context("ぬぬぬ");
        assert_eq!(encoded, LeftContextEncoded::default());
    }

    #[test]
    fn the_bundle_profile_restores_the_decoder_params() {
        let bundle =
            Bundle::from_bytes(bundle_bytes(Some(profile_bytes()))).expect("bundle with profile");
        let params = decoder_params_from_bundle(&bundle);
        assert_eq!(params.beam_size, 7);
        assert_eq!(params.context_k, 3);
        let (engine, same) = NayutaEngine::from_bundle_with_profile(&bundle).expect("engine");
        assert_eq!(same.beam_size, 7);
        assert_eq!(engine.index.n_entries(), ENTRIES.len());
        assert_eq!(engine.index.surface(2), "汽車");
    }

    #[test]
    fn a_bundle_without_a_usable_profile_falls_back_to_the_defaults() {
        let default_beam = super::DecoderParams::default().beam_size;
        let without = Bundle::from_bytes(bundle_bytes(None)).expect("bundle");
        assert_eq!(decoder_params_from_bundle(&without).beam_size, default_beam);
        // 途中で切れた（`f64` 48 個に満たない）プロファイルも既定値に落ちる。
        let truncated = Bundle::from_bytes(bundle_bytes(Some(vec![0u8; 8]))).expect("bundle");
        assert_eq!(decoder_params_from_bundle(&truncated).beam_size, default_beam);
    }

    #[test]
    fn overlay_preserves_static_left_context_metadata_and_uses_longest_right_match() {
        use crate::overlay::DecodeOverlay;

        // `新` (1 文字) と `新幹線` (3 文字) の両方を持ち、右文脈は最長一致を検証する。
        let surfaces = ["新", "新幹線", "鉄道", "走った", "あ"];
        let lemmas = ["新", "新幹線", "鉄道", "走る", "あ"];
        let entries: [(&str, u32, u16, u16, i32, i32); 5] = [
            ("あ", 4, 0, 10, 100, 0),
            ("しん", 0, 0, 20, 100, 0),          // vec [1, 0]
            ("しんかんせん", 1, 0, 30, 100, 1),  // vec [0, 1]
            ("てつどう", 2, 0, 40, 100, 0),      // vec [1, 0]
            ("はしった", 3, 0, 50, 100, 0),      // vec [1, 0]
        ];
        let mut buckets: Vec<Bucket> = entries
            .iter()
            .map(|&(r, sid, lid, rid, cost, sem)| (r, (sid, lid, rid, cost, sem)))
            .collect();
        buckets.sort_by(|l, r| l.0.as_bytes().cmp(r.0.as_bytes()));

        let mut r_bytes = Vec::new();
        let mut r_offs = vec![0u32];
        let mut bucket_offs = Vec::new();
        let mut entry_bytes = Vec::new();
        for (reading, (sid, lid, rid, cost, sem)) in &buckets {
            bucket_offs.push((entry_bytes.len() / 16) as u32);
            r_bytes.extend_from_slice(reading.as_bytes());
            r_offs.push(r_bytes.len() as u32);
            entry_bytes.extend_from_slice(&sid.to_le_bytes());
            entry_bytes.extend_from_slice(&lid.to_le_bytes());
            entry_bytes.extend_from_slice(&rid.to_le_bytes());
            entry_bytes.extend_from_slice(&cost.to_le_bytes());
            entry_bytes.extend_from_slice(&sem.to_le_bytes());
        }
        bucket_offs.push(buckets.len() as u32);

        let mut s_bytes = Vec::new();
        let mut s_offs = vec![0u32];
        let mut l_bytes = Vec::new();
        let mut l_offs = vec![0u32];
        for (surface, lemma) in surfaces.iter().zip(lemmas.iter()) {
            s_bytes.extend_from_slice(surface.as_bytes());
            s_offs.push(s_bytes.len() as u32);
            l_bytes.extend_from_slice(lemma.as_bytes());
            l_offs.push(l_bytes.len() as u32);
        }

        let mut params = vec![0u64; BUNDLE_PARAM_COUNT];
        params[param::N_READINGS] = buckets.len() as u64;
        params[param::N_ENTRIES] = entries.len() as u64;
        params[param::N_SURFACES] = surfaces.len() as u64;
        params[param::MAX_READING_CHARS] = 16;
        params[param::CONN_STRIDE] = 64;
        params[param::N_POS] = 3;
        params[param::SEM_VOCAB] = 2;
        params[param::SEM_DIM] = 2;
        params[param::SEM_MAX_K] = 4;

        let float_rows: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let int8_rows: [i8; 4] = [127, 0, 0, 127];
        let int8_scales: [f32; 2] = [1.0 / 127.0, 1.0 / 127.0];

        let sections: Vec<(&str, Vec<u8>, u32)> = vec![
            ("params", u64_bytes(&params), 8),
            ("r_bytes", r_bytes, 1),
            ("r_offs", u32_bytes(&r_offs), 4),
            ("bucket_offs", u32_bytes(&bucket_offs), 4),
            ("entries", entry_bytes, 16),
            ("s_bytes", s_bytes, 1),
            ("s_offs", u32_bytes(&s_offs), 4),
            ("l_bytes", l_bytes, 1),
            ("l_offs", u32_bytes(&l_offs), 4),
            ("mozc_conn", i16_bytes(&vec![0i16; 64 * 64]), 2),
            ("pos_weights", f32_bytes(&[1.0, 0.2, 1.0]), 4),
            ("pos_is_func", vec![0, 1, 0], 1),
            ("pos_is_particle", vec![0, 1, 0], 1),
            ("pos_is_pred", vec![0, 0, 1], 1),
            ("sem_int8_rows", int8_rows.iter().map(|&v| v as u8).collect(), 1),
            ("sem_int8_scales", f32_bytes(&int8_scales), 4),
            ("sem_float_rows", f32_bytes(&float_rows), 4),
        ];
        let bundle = Bundle::from_bytes(pack_sections(&sections)).expect("bundle");
        let engine = NayutaEngine::from_bundle(&bundle).expect("engine");

        let mut overlay = DecodeOverlay::new(2, 2);
        let virt = overlay.insert_prescaled("はしった", "走った", -100, false, 99, Some(&[0.0, 1.0]));
        let left = engine.encode_left_context_slots_with_overlay("走った", 4, Some(&overlay));
        // 既知語の `right_id`(50) と `lemma`("走る") は保持し、`sem_id` だけ仮想 ID に差し替える。
        assert_eq!(left.seed_right_id, 50);
        assert_eq!(left.seed_lemma, "走る");
        assert_eq!(left.hist_ids, vec![virt]);

        // 右文脈は `新`(vec [1,0]) ではなく最長一致の `新幹線`(vec [0,1]) を拾い、
        // 左 2 語（`鉄道鉄道`, raw_left=[1.5, 0]）と右 1 語（`新幹線`, raw_right=[0, 1]）は
        // 個別に正規化してから足すため、(0.7071, 0.7071) になる。
        let dparams = super::DecoderParams {
            table_mode: super::TableMode::Float,
            ..super::DecoderParams::default()
        };
        let (ctx, _gamma) = engine
            .build_context_vector("鉄道鉄道", "新幹線", &dparams, None)
            .expect("context vector");
        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert!(
            (ctx[0] - expected).abs() < 1e-4 && (ctx[1] - expected).abs() < 1e-4,
            "expected balanced normalized blend ({expected}, {expected}), got {ctx:?}"
        );
    }

    #[test]
    fn overlay_preserves_pos_dp_sem_id_priority_and_t13n_dedup() {
        use crate::overlay::DecodeOverlay;

        // `の` は終助詞(lid=0, cost=0, is_particle=0, sem=-1)と連体助詞(lid=1, cost=0, is_particle=1, sem=0)の2行。
        // 名詞(lid=2, rid=2) -> 終助詞(0) に強いペナルティ(+5000)、連体助詞(1) に 0 を設定する。
        // `相生` は先頭行 sem=-1、2行目 sem=1 で `sem_id_of` が 1 を優先するか検証する。
        let surfaces = ["汽車", "の", "鉄道", "相生"];
        let lemmas = ["汽車", "の", "鉄道", "相生"];
        let entries: [(&str, u32, u16, u16, i32, i32); 6] = [
            ("あいおい", 3, 2, 2, 100, -1),
            ("あいおい", 3, 2, 2, 200, 1),
            ("きしゃ", 0, 2, 2, 100, 0),
            ("てつどう", 2, 2, 2, 100, 1),
            ("の", 1, 0, 0, 0, -1), // 終助詞相当（is_particle=0, cost が同値で先頭に来る）
            ("の", 1, 1, 1, 0, 0),  // 連体助詞相当（is_particle=1）
        ];
        type EntryRow = (u32, u16, u16, i32, i32);
        let mut buckets: Vec<(&str, Vec<EntryRow>)> = Vec::new();
        for &(r, sid, lid, rid, cost, sem) in &entries {
            if let Some(last) = buckets.last_mut().filter(|b| b.0 == r) {
                last.1.push((sid, lid, rid, cost, sem));
            } else {
                buckets.push((r, vec![(sid, lid, rid, cost, sem)]));
            }
        }
        buckets.sort_by(|l, r| l.0.as_bytes().cmp(r.0.as_bytes()));

        let mut r_bytes = Vec::new();
        let mut r_offs = vec![0u32];
        let mut bucket_offs = Vec::new();
        let mut entry_bytes = Vec::new();
        for (reading, rows) in &buckets {
            bucket_offs.push((entry_bytes.len() / 16) as u32);
            r_bytes.extend_from_slice(reading.as_bytes());
            r_offs.push(r_bytes.len() as u32);
            for &(sid, lid, rid, cost, sem) in rows {
                entry_bytes.extend_from_slice(&sid.to_le_bytes());
                entry_bytes.extend_from_slice(&lid.to_le_bytes());
                entry_bytes.extend_from_slice(&rid.to_le_bytes());
                entry_bytes.extend_from_slice(&cost.to_le_bytes());
                entry_bytes.extend_from_slice(&sem.to_le_bytes());
            }
        }
        bucket_offs.push((entry_bytes.len() / 16) as u32);

        let mut s_bytes = Vec::new();
        let mut s_offs = vec![0u32];
        let mut l_bytes = Vec::new();
        let mut l_offs = vec![0u32];
        for (surface, lemma) in surfaces.iter().zip(lemmas.iter()) {
            s_bytes.extend_from_slice(surface.as_bytes());
            s_offs.push(s_bytes.len() as u32);
            l_bytes.extend_from_slice(lemma.as_bytes());
            l_offs.push(l_bytes.len() as u32);
        }

        let stride = 64usize;
        let mut conn = vec![0i16; stride * stride];
        conn[2 * stride] = 5000; // 名詞(2) -> 終助詞(0)
        conn[stride + 2] = 0; // 連体助詞(1) -> 名詞(2)
        conn[2] = 5000; // BOS(0) -> 終助詞(0)

        let mut params = vec![0u64; BUNDLE_PARAM_COUNT];
        params[param::N_READINGS] = buckets.len() as u64;
        params[param::N_ENTRIES] = entries.len() as u64;
        params[param::N_SURFACES] = surfaces.len() as u64;
        params[param::MAX_READING_CHARS] = 16;
        params[param::CONN_STRIDE] = stride as u64;
        params[param::N_POS] = 3;
        params[param::SEM_VOCAB] = 2;
        params[param::SEM_DIM] = 2;
        params[param::SEM_MAX_K] = 4;

        let float_rows: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let int8_rows: [i8; 4] = [127, 0, 0, 127];
        let int8_scales: [f32; 2] = [1.0 / 127.0, 1.0 / 127.0];

        let sections: Vec<(&str, Vec<u8>, u32)> = vec![
            ("params", u64_bytes(&params), 8),
            ("r_bytes", r_bytes, 1),
            ("r_offs", u32_bytes(&r_offs), 4),
            ("bucket_offs", u32_bytes(&bucket_offs), 4),
            ("entries", entry_bytes, 16),
            ("s_bytes", s_bytes, 1),
            ("s_offs", u32_bytes(&s_offs), 4),
            ("l_bytes", l_bytes, 1),
            ("l_offs", u32_bytes(&l_offs), 4),
            ("mozc_conn", i16_bytes(&conn), 2),
            ("pos_weights", f32_bytes(&[0.2, 0.2, 1.0]), 4),
            ("pos_is_func", vec![1, 1, 0], 1),
            ("pos_is_particle", vec![0, 1, 0], 1),
            ("pos_is_pred", vec![0, 0, 0], 1),
            ("sem_int8_rows", int8_rows.iter().map(|&v| v as u8).collect(), 1),
            ("sem_int8_scales", f32_bytes(&int8_scales), 4),
            ("sem_float_rows", f32_bytes(&float_rows), 4),
        ];
        let bundle = Bundle::from_bytes(pack_sections(&sections)).expect("bundle");
        let engine = NayutaEngine::from_bundle(&bundle).expect("engine");

        // 1. sem_id_of は先頭の -1 より後続の >= 0 を優先する。
        assert_eq!(engine.sem_id_of("あいおい", "相生"), Some(1));
        assert_eq!(engine.sem_id_of("の", "の"), Some(0));
        assert_eq!(engine.sem_id_of("なし", "無し"), None);

        // 2. by_surface が非空でも左文脈 DP が動き、`の` は連体助詞(right_id=1, particle="の")になる。
        let mut overlay = DecodeOverlay::new(2, 2);
        overlay.insert_prescaled("まくねーあ", "マクネーア", 2200, true, 2, None);
        overlay.insert_prescaled("さんじゅう", "30", 2200, true, 2, None);
        let left = engine.encode_left_context_slots_with_overlay("汽車の", 4, Some(&overlay));
        assert_eq!(left.seed_right_id, 1);
        assert_eq!(left.seed_surface, "汽車");
        assert_eq!(left.seed_particle, "の");

        // 3. 右文脈でも DP が `の` を機能語(is_func=1)と判定し、content_right_window で飛ばす。
        let dparams = super::DecoderParams {
            table_mode: super::TableMode::Float,
            content_right_window: true,
            katakana_t13n_cost: 3000,
            numeral_t13n_cost: 3000,
            katakana_noun_id: 2,
            numeral_noun_id: 2,
            ..super::DecoderParams::default()
        };
        let (ctx, _) = engine
            .build_context_vector("", "の鉄道", &dparams, Some(&overlay))
            .expect("right context vector");
        assert!(
            ctx[1] > 0.99 && ctx[0].abs() < 1e-4,
            "expected right context to skip particle `の` and keep `鉄道` [0,1], got {ctx:?}"
        );

        // 4. T13N 合成エッジがオーバーレイ動的エッジと重複しない。
        let kata_reading = "まくねーあ";
        let kata_bounds = super::char_bounds(kata_reading);
        let (kata_buckets, _, _) = engine.build_lattice(
            kata_reading,
            &kata_bounds,
            &dparams,
            &[],
            &[],
            Some(&overlay),
            &super::DecodeHints::default(),
        );
        let kata_count = kata_buckets[0]
            .iter()
            .filter(|e| e.end == 5 && e.synth_surface.as_deref() == Some("マクネーア"))
            .count();
        assert_eq!(kata_count, 1, "expected 1 katakana edge, got {kata_count}");

        let num_reading = "さんじゅう";
        let num_bounds = super::char_bounds(num_reading);
        let (num_buckets, _, _) = engine.build_lattice(
            num_reading,
            &num_bounds,
            &dparams,
            &[],
            &[],
            Some(&overlay),
            &super::DecodeHints::default(),
        );
        let num_count = num_buckets[0]
            .iter()
            .filter(|e| e.end == 5 && e.synth_surface.as_deref() == Some("30"))
            .count();
        assert_eq!(num_count, 1, "expected 1 numeral edge, got {num_count}");
    }
}

#[cfg(test)]
mod decode_hints_tests {
    use super::{
        char_bounds, DecodeHints, DecoderParams, LeftContextInput, NayutaEngine, PinnedSpan,
        SoftReadingAlt, SYNTH_SURFACE_ID,
    };
    use crate::bundle::{
        param, Bundle, BUNDLE_ALIGN, BUNDLE_DIR_ENTRY_LEN, BUNDLE_HEADER_LEN, BUNDLE_MAGIC,
        BUNDLE_NAME_LEN, BUNDLE_PARAM_COUNT, BUNDLE_VERSION,
    };

    /// テスト用辞書の 1 行（読み, 表記, left_id, right_id, word_cost, sem_id）。
    /// 品詞 id は 0=名詞 / 1=助詞 の 2 種類だけ使う。
    type Entry = (&'static str, &'static str, u16, u16, i32, i32);
    /// surface_id を振ったあとのエントリ行。
    type Row = (u32, u16, u16, i32, i32);

    fn u32_bytes(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u64_bytes(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i16_bytes(values: &[i16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// セクション列から `NV2B` v2 のバイト列を組む。
    fn pack_sections(sections: &[(&str, Vec<u8>, u32)]) -> Vec<u8> {
        let mut dir = Vec::new();
        let mut body = Vec::new();
        let data_start = (BUNDLE_HEADER_LEN + sections.len() * BUNDLE_DIR_ENTRY_LEN)
            .div_ceil(BUNDLE_ALIGN)
            * BUNDLE_ALIGN;
        let mut offset = data_start;
        for (name, bytes, elem) in sections {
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
        out
    }

    /// `entries` から最小バンドルを組んでエンジンを作る。連接コストは全て 0。
    fn engine(entries: &[Entry]) -> NayutaEngine {
        // 表記には出現順に surface_id を振る（辞書形は表記と同じものとして扱う）。
        let mut surfaces: Vec<&str> = Vec::new();
        let mut buckets: Vec<(&str, Vec<Row>)> = Vec::new();
        for &(reading, surface, lid, rid, cost, sem) in entries {
            let sid = match surfaces.iter().position(|s| *s == surface) {
                Some(i) => i as u32,
                None => {
                    surfaces.push(surface);
                    surfaces.len() as u32 - 1
                }
            };
            match buckets.iter_mut().find(|b| b.0 == reading) {
                Some(b) => b.1.push((sid, lid, rid, cost, sem)),
                None => buckets.push((reading, vec![(sid, lid, rid, cost, sem)])),
            }
        }
        // `get_range` はバイト順の二分探索なので、読みはバイト順に並べる。
        buckets.sort_by(|l, r| l.0.as_bytes().cmp(r.0.as_bytes()));

        let mut r_bytes = Vec::new();
        let mut r_offs = vec![0u32];
        let mut bucket_offs = Vec::new();
        let mut entry_bytes = Vec::new();
        for (reading, rows) in &buckets {
            bucket_offs.push((entry_bytes.len() / 16) as u32);
            r_bytes.extend_from_slice(reading.as_bytes());
            r_offs.push(r_bytes.len() as u32);
            for &(sid, lid, rid, cost, sem) in rows {
                entry_bytes.extend_from_slice(&sid.to_le_bytes());
                entry_bytes.extend_from_slice(&lid.to_le_bytes());
                entry_bytes.extend_from_slice(&rid.to_le_bytes());
                entry_bytes.extend_from_slice(&cost.to_le_bytes());
                entry_bytes.extend_from_slice(&sem.to_le_bytes());
            }
        }
        bucket_offs.push((entry_bytes.len() / 16) as u32);

        let mut s_bytes = Vec::new();
        let mut s_offs = vec![0u32];
        for surface in &surfaces {
            s_bytes.extend_from_slice(surface.as_bytes());
            s_offs.push(s_bytes.len() as u32);
        }

        let mut params = vec![0u64; BUNDLE_PARAM_COUNT];
        params[param::N_READINGS] = buckets.len() as u64;
        params[param::N_ENTRIES] = entries.len() as u64;
        params[param::N_SURFACES] = surfaces.len() as u64;
        params[param::MAX_READING_CHARS] = 16;
        params[param::CONN_STRIDE] = 8;
        params[param::N_POS] = 2;

        let sections: Vec<(&str, Vec<u8>, u32)> = vec![
            ("params", u64_bytes(&params), 8),
            ("r_bytes", r_bytes, 1),
            ("r_offs", u32_bytes(&r_offs), 4),
            ("bucket_offs", u32_bytes(&bucket_offs), 4),
            ("entries", entry_bytes, 16),
            ("s_bytes", s_bytes.clone(), 1),
            ("s_offs", u32_bytes(&s_offs), 4),
            ("l_bytes", s_bytes, 1),
            ("l_offs", u32_bytes(&s_offs), 4),
            ("mozc_conn", i16_bytes(&[0; 64]), 2),
            ("pos_weights", f32_bytes(&[1.0, 0.2]), 4),
            ("pos_is_func", vec![0, 1], 1),
            ("pos_is_particle", vec![0, 1], 1),
            ("pos_is_pred", vec![0, 0], 1),
        ];
        let bundle = Bundle::from_bytes(pack_sections(&sections)).expect("bundle");
        NayutaEngine::from_bundle(&bundle).expect("engine")
    }

    fn left() -> LeftContextInput<'static> {
        LeftContextInput::new(&[], &[])
    }

    fn nbest(
        engine: &NayutaEngine,
        reading: &str,
        params: &DecoderParams,
        hints: &DecodeHints<'_>,
    ) -> Vec<super::DecodeOutput> {
        engine.decode_with_katakana_nbest_with_hints(
            reading,
            &[],
            &[],
            params,
            &left(),
            8,
            None,
            hints,
        )
    }

    fn pin(start: usize, end: usize, surface: &str) -> PinnedSpan {
        PinnedSpan {
            start,
            end,
            surface: surface.to_string(),
        }
    }

    fn alt(start: usize, end: usize, alt: &str, penalty: i32) -> SoftReadingAlt {
        SoftReadingAlt {
            start,
            end,
            alt: alt.to_string(),
            penalty,
        }
    }

    /// ピン留めテスト共有の辞書。「きょうと」は通常「京都」(900) が最安で、
    /// 「今日」(1000/1200) + 「と」(100) は 1100/1300。
    fn kyoto_entries() -> Vec<Entry> {
        vec![
            ("きょう", "今日", 0, 0, 1000, 1),
            ("きょう", "京", 0, 0, 2000, 2),
            ("きょう", "今日", 1, 1, 1200, -1),
            ("と", "と", 1, 1, 100, -1),
            ("きょうと", "京都", 0, 0, 900, 4),
        ]
    }

    #[test]
    fn pinned_span_forces_the_surface_and_forbids_crossing_splits() {
        let engine = engine(&kyoto_entries());
        let params = DecoderParams::default();

        // ヒント無しでは「京都」が勝つ。
        let plain = nbest(&engine, "きょうと", &params, &DecodeHints::default());
        assert_eq!(plain[0].text, "京都");

        // ピン (0,3)="今日"：「京都」(0,4) はピンを跨ぐので消え、「今日」だけが残る。
        let pins = [pin(0, 3, "今日")];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &[],
        };
        let outs = nbest(&engine, "きょうと", &params, &hints);
        assert_eq!(outs[0].text, "今日と");
        assert!(outs
            .iter()
            .all(|o| o.path.iter().all(|e| e.surface != "京都")));

        // 完全一致スパンでは同表記・異品詞のエントリが両方残る（連接を自然に保つ）。
        let bounds = char_bounds("きょうと");
        let (buckets, _, _) = engine.build_lattice(
            "きょうと",
            &bounds,
            &params,
            &[],
            &[],
            None,
            &hints,
        );
        let kept: Vec<_> = buckets[0]
            .iter()
            .filter(|e| e.end == 3)
            .map(|e| (e.left_id, e.right_id, e.word_cost))
            .collect();
        assert_eq!(kept.len(), 2, "both 今日 rows must survive: {kept:?}");
        assert!(kept.contains(&(0, 0, 1000)));
        assert!(kept.contains(&(1, 1, 1200)));

        // 別の表記をピン留めすればそちらに固定される。
        let pins = [pin(0, 3, "京")];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &[],
        };
        assert_eq!(nbest(&engine, "きょうと", &params, &hints)[0].text, "京と");
    }

    #[test]
    fn invalid_and_overlapping_pins_are_skipped_safely() {
        let engine = engine(&kyoto_entries());
        let params = DecoderParams::default();
        // 無効なピン（start>=end / end>len / 表記が空）と、有効なピンに
        // 重複するピンはスキップされ、(0,3)="今日" だけが効く。
        let pins = [
            pin(3, 3, "x"),
            pin(0, 99, "y"),
            pin(0, 2, ""),
            pin(0, 3, "今日"),
            pin(2, 4, "Z"),
        ];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &[],
        };
        assert_eq!(nbest(&engine, "きょうと", &params, &hints)[0].text, "今日と");
    }

    #[test]
    fn an_out_of_dictionary_pin_goes_through_as_a_synthesized_edge() {
        // "ABC" は別の読み（えーびーしー）でだけ辞書に載っている表層。
        let engine = engine(&[("えーびーしー", "ABC", 0, 0, 700, 5)]);
        let params = DecoderParams::default();

        let pins = [pin(0, 3, "ABC")];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &[],
        };
        let outs = nbest(&engine, "あいう", &params, &hints);
        // ピン留めした表記が変換結果に必ず現れる。
        assert!(!outs.is_empty());
        assert!(outs.iter().all(|o| o.text == "ABC"));
        let edge = &outs[0].path[0];
        assert_eq!(edge.surface, "ABC");
        assert_eq!(edge.surface_id, SYNTH_SURFACE_ID);
        assert_eq!(outs[0].path.len(), 1);
        // 表層ハッシュに載っているので意味 ID・品詞 ID・コストを引き継ぐ。
        assert_eq!(edge.sem_id, 5);
        assert_eq!(edge.left_id, 0);
        assert_eq!(edge.right_id, 0);
        assert_eq!(edge.word_cost, 700);
        assert_eq!(edge.matched_reading, None);

        // どこにも載らない表記はフォールバック（カタカナ名詞 ID・コスト 1000）。
        let pins = [pin(0, 3, "ZZZ")];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &[],
        };
        let outs = nbest(&engine, "あいう", &params, &hints);
        assert_eq!(outs[0].text, "ZZZ");
        let edge = &outs[0].path[0];
        assert_eq!(edge.surface_id, SYNTH_SURFACE_ID);
        assert_eq!(edge.sem_id, -1);
        assert_eq!(edge.word_cost, 1000);
        assert_eq!(edge.left_id, params.katakana_noun_id);
        assert_eq!(edge.right_id, params.katakana_noun_id);
    }

    #[test]
    fn a_pinned_punctuation_span_survives_punct_hard_boundary() {
        let engine = engine(&[("あ", "あ", 0, 0, 100, 1)]);
        let params = DecoderParams {
            punct_hard_boundary: true,
            ..DecoderParams::default()
        };
        // 読みは「あ、」だが、ピンは全角カンマ「，」を要求する。
        let pins = [pin(1, 2, "，")];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &[],
        };
        let outs = nbest(&engine, "あ、", &params, &hints);
        assert_eq!(outs[0].text, "あ，");
        assert_eq!(outs[0].path.len(), 2);
        assert_eq!(outs[0].path[1].surface, "，");
        assert_eq!(outs[0].path[1].surface_id, SYNTH_SURFACE_ID);
    }

    #[test]
    fn soft_alt_injects_alt_reading_entries_with_a_penalty() {
        let engine = engine(&[
            ("きょう", "今日", 0, 0, 1000, 1),
            ("きょー", "強", 0, 0, 100, 3),
        ]);
        let params = DecoderParams::default();

        // ペナルティが小さければ代替読み「きょー」の「強」(100+50) が主読みの
        // 「今日」(1000) に勝つ。
        let alts = [alt(0, 3, "きょー", 50)];
        let hints = DecodeHints {
            pinned_spans: &[],
            soft_alts: &alts,
        };
        let outs = nbest(&engine, "きょう", &params, &hints);
        assert_eq!(outs[0].text, "強");
        let edge = &outs[0].path[0];
        assert_eq!(edge.surface, "強");
        assert_eq!(edge.word_cost, 150);
        assert_eq!(edge.matched_reading, Some("きょー".to_string()));

        // ペナルティが大きすぎれば主読みが勝ち、matched_reading は付かない。
        let alts = [alt(0, 3, "きょー", 5000)];
        let hints = DecodeHints {
            pinned_spans: &[],
            soft_alts: &alts,
        };
        let outs = nbest(&engine, "きょう", &params, &hints);
        assert_eq!(outs[0].text, "今日");
        assert!(outs[0].path.iter().all(|e| e.matched_reading.is_none()));
    }

    #[test]
    fn soft_alt_dedup_prefers_the_cheaper_main_reading_edge() {
        // 主読みにも代替読みにも同じ (表記, left_id, right_id) がある場合。
        let engine = engine(&[
            ("きょう", "今日", 0, 0, 1000, 1),
            ("きょー", "今日", 0, 0, 100, 9),
        ]);
        let params = DecoderParams::default();
        let bounds = char_bounds("きょう");

        // 代替読み側がより安い（100+50 < 1000）なら追加される。
        let alts = [alt(0, 3, "きょー", 50)];
        let hints = DecodeHints {
            pinned_spans: &[],
            soft_alts: &alts,
        };
        let (buckets, _, _) =
            engine.build_lattice("きょう", &bounds, &params, &[], &[], None, &hints);
        assert_eq!(
            buckets[0].iter().filter(|e| e.end == 3).count(),
            2,
            "the cheaper alt edge must be added"
        );

        // 主読み側がより安い（1000 < 100+2000）なら重複追加しない。
        let alts = [alt(0, 3, "きょー", 2000)];
        let hints = DecodeHints {
            pinned_spans: &[],
            soft_alts: &alts,
        };
        let (buckets, _, _) =
            engine.build_lattice("きょう", &bounds, &params, &[], &[], None, &hints);
        assert_eq!(
            buckets[0].iter().filter(|e| e.end == 3).count(),
            1,
            "the dearer alt edge must be deduplicated"
        );
    }

    #[test]
    fn soft_alt_replaces_at_most_one_spot_per_span() {
        let engine = engine(&[
            ("きょうと", "京都", 0, 0, 900, 4),
            ("きゃょうと", "A", 0, 0, 100, 1),
            ("きょどと", "B", 0, 0, 100, 2),
            ("きゃょどと", "C", 0, 0, 100, 3),
        ]);
        let params = DecoderParams::default();
        let bounds = char_bounds("きょうと");
        // 2 箇所の代替読みを同時に持つが、組み合わせ（「きゃょどと」→"C"）は
        // 展開されないはず。
        let alts = [alt(0, 1, "きゃ", 10), alt(2, 3, "ど", 10)];
        let hints = DecodeHints {
            pinned_spans: &[],
            soft_alts: &alts,
        };
        let (buckets, _, _) =
            engine.build_lattice("きょうと", &bounds, &params, &[], &[], None, &hints);
        let mut surfaces: Vec<&str> = buckets[0]
            .iter()
            .filter(|e| e.end == 4)
            .map(|e| engine.edge_surface(e, "きょうと", &bounds))
            .collect();
        surfaces.sort_unstable();
        assert_eq!(surfaces, vec!["A", "B", "京都"]);
        // 代替読みから作ったエッジには matched_reading が付く。
        assert!(buckets[0]
            .iter()
            .filter(|e| e.end == 4 && e.surface_id >= 0)
            .any(|e| e.matched_reading.as_deref() == Some("きゃょうと")));
        assert!(buckets[0]
            .iter()
            .filter(|e| e.end == 4 && e.surface_id >= 0)
            .any(|e| e.matched_reading.as_deref() == Some("きょどと")));
    }

    #[test]
    fn soft_alt_is_not_expanded_in_pinned_spans() {
        let engine = engine(&[
            ("きょうと", "京都", 0, 0, 900, 4),
            ("きゃょうと", "A", 0, 0, 100, 1),
        ]);
        let params = DecoderParams::default();
        let bounds = char_bounds("きょうと");

        // ピンと交わるスパンでは代替読みを展開しない。
        let pins = [pin(0, 4, "京都")];
        let alts = [alt(0, 1, "きゃ", 10)];
        let hints = DecodeHints {
            pinned_spans: &pins,
            soft_alts: &alts,
        };
        let (buckets, _, _) =
            engine.build_lattice("きょうと", &bounds, &params, &[], &[], None, &hints);
        assert!(buckets
            .iter()
            .flatten()
            .all(|e| e.matched_reading.is_none()));
        let outs = nbest(&engine, "きょうと", &params, &hints);
        assert_eq!(outs[0].text, "京都");

        // alt_reading が主読みと同一ならスキップされる。
        let alts = [alt(0, 4, "きょうと", 10)];
        let hints = DecodeHints {
            pinned_spans: &[],
            soft_alts: &alts,
        };
        let (buckets, _, _) =
            engine.build_lattice("きょうと", &bounds, &params, &[], &[], None, &hints);
        assert!(buckets
            .iter()
            .flatten()
            .all(|e| e.matched_reading.is_none()));
    }

    #[test]
    fn default_hints_match_the_legacy_results() {
        let engine = engine(&kyoto_entries());
        let params = DecoderParams::default();
        let reading = "きょうと";

        let legacy = engine.decode_with_katakana_nbest(reading, &[], &[], &params, &left(), 8);
        let hinted = nbest(&engine, reading, &params, &DecodeHints::default());
        assert_eq!(legacy.len(), hinted.len());
        for (a, b) in legacy.iter().zip(hinted.iter()) {
            assert_eq!(a.text, b.text);
            assert_eq!(a.path, b.path);
            assert_eq!(a.total_score, b.total_score);
            assert_eq!(a.base_score, b.base_score);
            assert_eq!(a.semantic_score, b.semantic_score);
            assert_eq!(a.colloc_score, b.colloc_score);
        }
        // Top-1 経路も従来と一致する。
        let top1 = engine.decode(reading, &[], &params);
        assert_eq!(top1.text, legacy[0].text);
        assert_eq!(top1.path, legacy[0].path);
    }
}
