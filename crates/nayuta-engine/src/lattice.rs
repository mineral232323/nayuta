//! v2 Hybrid の候補組み立て・経路融合・曖昧語判定に使う純粋ロジック。
//!
//! 旧 v1 のラティス・ビーム探索・bigram・`scorer.onnx` 向け再ランクは廃止し
//! （`docs/rust-unification.md` §3 方針 1）、ここには Stage 1（`nayuta-decoder`）と
//! Stage 2（`SurfaceRefiner`）の間で共有する型と関数だけを残している。 I/O も ONNX も
//! 持たないので単体テストで検証できる。

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;

use unicode_normalization::UnicodeNormalization;

use crate::numeral;

// ---------------------------------------------------------------------------
// 変換の動作点（Android v2 / オフライン校正済みの値）
// ---------------------------------------------------------------------------

/// Stage 1 から取る経路数（校正済み `cascade_paths`）。
pub const MAX_PATHS: usize = 4;
/// 上位 2 本のスコア差がこれ未満なら Stage 2 を起動する（校正済み `cascade_margin`）。
pub const CASCADE_MARGIN: f64 = 2000.0;
/// Stage 1 のコスト差を Refiner のスコア尺度へ写す除数（校正済み `path_cost_div`）。
pub const PATH_COST_DIV: f64 = 500.0;
/// 1 文節あたりに Stage 1 から引く候補数。
pub const CANDIDATES_PER_SPAN: usize = 8;
/// スパン差し替えで候補コストを Refiner のスコア尺度へ写す除数（校正済み `span_cost_div`）。
///
/// 小さいほど辞書コストが支配的になり、Stage 1 の文脈判断を打ち消しやすい。dev セットの
/// 掃引では `2000` 付近が最良で、`500`（= `PATH_COST_DIV` と同じ）は改悪だった。
pub const SPAN_COST_DIV: f64 = 2000.0;
/// スパン差し替えを検討する誤変換確率の下限（校正済み `span_tau_err`）。
pub const SPAN_TAU_ERR: f32 = 0.70;
/// スパン差し替えに要求する融合スコアの差（校正済み `span_tau_margin`）。
pub const SPAN_TAU_MARGIN: f32 = 1.00;
/// `candidates_for` が Stage 1 から引く候補数。
pub const CANDIDATES_FOR_READING: usize = 16;
/// 1 文節に返す候補数の上限（`BERT_MAX_CANDIDATES` と同値）。
pub const MAX_CANDIDATES: usize = 8;
/// 文節候補のうち末尾に必ず予約する枠（カタカナ・複合数詞・ひらがな読み）。
pub const RESERVED_TAIL_SLOTS: usize = 3;
/// `convert` が返す候補文の最大件数。
pub const MAX_SUGGESTIONS: usize = 9;

/// Stage 2 発火時に「曖昧」と判定する誤変換確率（設計書 §5.1）。
pub const AMBIGUOUS_ERR_PROB: f32 = 0.35;
/// Stage 2 無効時に「曖昧」と判定する上位 2 候補のコスト差（設計書 §5.1）。
pub const AMBIGUITY_COST_MARGIN: f32 = 150.0;

// ---------------------------------------------------------------------------
// 基本型
// ---------------------------------------------------------------------------

/// 経路の 1 文節（区間・表記・辞書コスト）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arc {
    /// 読み上の開始位置（文字）。
    pub start: usize,
    /// 読み上の終了位置（文字、排他）。
    pub end: usize,
    /// 採用表記。
    pub surface: String,
    /// 辞書コスト（1/100 nat）。
    pub cost: i32,
}

impl Arc {
    /// 文節を作る。
    pub fn new(start: usize, end: usize, surface: impl Into<String>, cost: i32) -> Self {
        Arc {
            start,
            end,
            surface: surface.into(),
            cost,
        }
    }
}

/// 1 文節分の候補（表記 + 辞書コスト）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArcCandidate {
    /// 候補表記。
    pub surface: String,
    /// 辞書コスト（1/100 nat）。
    pub cost: i32,
}

impl ArcCandidate {
    /// 候補を作る。
    pub fn new(surface: impl Into<String>, cost: i32) -> Self {
        ArcCandidate {
            surface: surface.into(),
            cost,
        }
    }
}

/// Numerically stable `log(sigmoid(x))`。
pub fn log_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        -((1.0 + (-(x as f64)).exp()).ln()) as f32
    } else {
        x - ((1.0 + (x as f64).exp()).ln()) as f32
    }
}

/// ひらがなをカタカナへ（`0x3041..=0x3096` → `+0x60`）。
pub fn hira2kata(s: &str) -> String {
    s.chars()
        .map(|ch| {
            let code = ch as u32;
            if (0x3041..=0x3096).contains(&code) {
                char::from_u32(code + 0x60).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect()
}

/// 入力読みに正規化対象の文字（全角・半角カタカナ、全角数字）が含まれるか。
#[inline]
fn needs_reading_normalization(ch: char) -> bool {
    let code = ch as u32;
    (0x30A1..=0x30F6).contains(&code)
        || (0xFF10..=0xFF19).contains(&code)
        || (0xFF61..=0xFF9F).contains(&code)
}

/// 全角カタカナ（`ァ..=ヶ`、`ヴ` 含む）をひらがなへ写す。
#[inline]
fn fullwidth_kata_to_hira(ch: char) -> Option<char> {
    let code = ch as u32;
    if (0x30A1..=0x30F6).contains(&code) {
        char::from_u32(code - 0x60)
    } else {
        None
    }
}

/// 変換入力の読みをひらがな・半角数字ベースへ正規化する（元の文字位置対応表付き）。
///
/// 対象は以下のみとし、全角括弧（`（` 等）や全角句読点・長音（`、。ー`）は壊さない:
/// - 全角カタカナ（`ァ`..=`ヶ`・`ヴ`）→ ひらがな（`ぁ`..=`ゖ`・`ゔ`）
/// - 半角カタカナ（`ｦ`..=`ﾝ` + 濁点/半濁点 `ﾞ`/`ﾟ` 結合、`ｰ`→`ー`、`｡｢｣､･`→`。「」、・`）→ ひらがな等
/// - 全角数字（`０`..=`９`）→ 半角数字（`'0'`..=`'9'`）
///
/// 変更不要な入力（通常のひらがな列）はヒープ確保なしで `(Cow::Borrowed(reading), None)` を返す。
/// 変更が発生した場合は `(Cow::Owned(normalized), Some(orig_pos))` を返し、`orig_pos[k]` が
/// 正規化後 `k` 文字目に対応する元文字列上の文字添字（末尾に元文字数）になる。
pub fn normalize_reading_with_map(reading: &str) -> (Cow<'_, str>, Option<Vec<usize>>) {
    if !reading.chars().any(needs_reading_normalization) {
        return (Cow::Borrowed(reading), None);
    }

    let chars: Vec<char> = reading.chars().collect();
    let mut out = String::with_capacity(reading.len());
    let mut orig_pos = Vec::with_capacity(chars.len() + 1);
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        let code = ch as u32;
        if let Some(hira) = fullwidth_kata_to_hira(ch) {
            orig_pos.push(i);
            out.push(hira);
            i += 1;
        } else if (0xFF10..=0xFF19).contains(&code) {
            orig_pos.push(i);
            out.push(char::from_u32(code - 0xFF10 + '0' as u32).unwrap_or(ch));
            i += 1;
        } else if (0xFF61..=0xFF9F).contains(&code) {
            // 半角カタカナ直後の濁点/半濁点（`ｶﾞ` / `ﾊﾟ` / `ｳﾞ` 等）は 1 文字に結合する。
            let combined = if i + 1 < chars.len() && matches!(chars[i + 1], '\u{FF9E}' | '\u{FF9F}')
            {
                let pair: String = [ch, chars[i + 1]].into_iter().collect();
                let mut norm = pair.nfkc();
                match (norm.next(), norm.next()) {
                    (Some(c), None) => fullwidth_kata_to_hira(c),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(hira) = combined {
                orig_pos.push(i);
                out.push(hira);
                i += 2;
            } else {
                let mapped = match ch {
                    '\u{FF61}' => '。',
                    '\u{FF62}' => '「',
                    '\u{FF63}' => '」',
                    '\u{FF64}' => '、',
                    '\u{FF65}' => '・',
                    '\u{FF70}' => 'ー',
                    _ => {
                        let single: String = ch.to_string().nfkc().collect();
                        let mut it = single.chars();
                        match (it.next(), it.next()) {
                            (Some(c), None) => fullwidth_kata_to_hira(c).unwrap_or(c),
                            _ => ch,
                        }
                    }
                };
                orig_pos.push(i);
                out.push(mapped);
                i += 1;
            }
        } else {
            orig_pos.push(i);
            out.push(ch);
            i += 1;
        }
    }
    orig_pos.push(chars.len());
    (Cow::Owned(out), Some(orig_pos))
}

/// 変換入力の読みをひらがな・半角数字ベースへ正規化する。
pub fn normalize_reading(reading: &str) -> Cow<'_, str> {
    normalize_reading_with_map(reading).0
}

/// Phase C の経路融合スコア（`surface_refiner.fuse_path_scores`）。
///
/// ```text
/// score = -w_cost * base_cost + w_head * path_logit
///       + w_err * Σ_w log σ(-err_logits[w])
///       + w_cand * Σ_{w: 有効候補 >= 2} log p(cand_pred[w])
/// ```
#[allow(clippy::too_many_arguments)]
pub fn fuse_path_score(
    path: &[Arc],
    span_cands: &[Vec<ArcCandidate>],
    err_logits: &[f32],
    cand_logits: &[Vec<f32>],
    base_cost: f32,
    path_logit: f32,
    w_cost: f32,
    w_head: f32,
    w_err: f32,
    w_cand: f32,
) -> f32 {
    let mut sum_err = 0.0_f64;
    let mut sum_cand = 0.0_f64;
    for (w, arc) in path.iter().enumerate() {
        if let Some(err) = err_logits.get(w) {
            sum_err += f64::from(log_sigmoid(-*err));
        }
        let cands: &[ArcCandidate] = span_cands.get(w).map(Vec::as_slice).unwrap_or(&[]);
        let Some(logits) = cand_logits.get(w) else {
            continue;
        };
        let valid: Vec<usize> = (0..cands.len().min(logits.len()))
            .filter(|j| !cands[*j].surface.trim().is_empty())
            .collect();
        if valid.len() < 2 {
            continue;
        }
        let Some(pred) = cands.iter().position(|c| c.surface == arc.surface) else {
            continue;
        };
        if !valid.contains(&pred) {
            continue;
        }
        let max_logit = valid
            .iter()
            .map(|j| f64::from(logits[*j]))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = valid
            .iter()
            .map(|j| (f64::from(logits[*j]) - max_logit).exp())
            .sum();
        let log_sum_exp = max_logit + sum_exp.ln();
        sum_cand += f64::from(logits[pred]) - log_sum_exp;
    }
    -w_cost * base_cost + w_head * path_logit + w_err * sum_err as f32 + w_cand * sum_cand as f32
}

// ---------------------------------------------------------------------------
// 文節単位の差し替え（Phase C の勝者に対する局所編集）
// ---------------------------------------------------------------------------

/// 1 文節の候補融合スコア（`s1_local + gamma_cand * cand_logits`）。
///
/// `chosen_cost` を基準にした相対コストへ正規化するので、値の大小は
/// 「その文節の中でどの候補が良いか」だけを表す（`docs/desktop/ENGINE_SPEC.md` §3.3）。
/// `candidates` と `logits` の短い方までの長さを返す。
pub fn fuse_span_scores(
    candidates: &[ArcCandidate],
    logits: &[f32],
    chosen_cost: i32,
    gamma_cand: f32,
    cost_div: f64,
) -> Vec<f32> {
    let div = if cost_div.is_finite() && cost_div > 0.0 {
        cost_div
    } else {
        SPAN_COST_DIV
    };
    let len = candidates.len().min(logits.len());
    (0..len)
        .map(|j| {
            let relative = -((candidates[j].cost - chosen_cost) as f64 / div) as f32;
            relative + gamma_cand * logits[j]
        })
        .collect()
}

/// 勝者経路の 1 文節を差し替えるかを判定し、差し替え先の候補添字を返す。
///
/// 空表記の候補（無効スロット）は対象外。有効候補が 2 件未満、または
/// 採用済み候補が候補列に無いときは差し替えない。最良候補が採用済み候補より
/// `tau_margin` 以上良いときだけ `Some(添字)` を返す。
#[allow(clippy::too_many_arguments)]
pub fn choose_span_replacement(
    candidates: &[ArcCandidate],
    logits: &[f32],
    chosen: usize,
    chosen_cost: i32,
    gamma_cand: f32,
    cost_div: f64,
    tau_margin: f32,
) -> Option<usize> {
    let fused = fuse_span_scores(candidates, logits, chosen_cost, gamma_cand, cost_div);
    let valid: Vec<usize> = (0..fused.len())
        .filter(|j| !candidates[*j].surface.trim().is_empty())
        .collect();
    if valid.len() < 2 || !valid.contains(&chosen) {
        return None;
    }
    let best = *valid
        .iter()
        .max_by(|a, b| fused[**a].total_cmp(&fused[**b]))?;
    if best == chosen {
        return None;
    }
    if fused[best] - fused[chosen] < tau_margin {
        return None;
    }
    Some(best)
}

// ---------------------------------------------------------------------------
// 文節候補の組み立て（#55 の予約枠共通化）
// ---------------------------------------------------------------------------

/// [`build_segment_candidates`] の入力。
pub struct SegmentCandidateInput<'a> {
    /// Stage 1 が採用した表記（必ず 0 番）。
    pub chosen: &'a str,
    /// 文節の読み。
    pub reading: &'a str,
    /// 先頭固定するユーザー辞書語（固有名詞系、または `user_dict_prefer_top` 有効時の全語）。
    pub user_leading: &'a [String],
    /// 文脈ランキングへ合流させるユーザー辞書語（名詞・その他）。
    pub user_contextual: &'a [String],
    /// 読み全体が英単語表記を持つ場合の候補。
    pub english: Option<&'a str>,
    /// Stage 1 の辞書候補（コスト昇順）。
    pub span_candidates: &'a [ArcCandidate],
    /// 確定履歴ボーナス（表記 → 加算点）。無い場合は `None`。
    pub bonus: Option<&'a dyn Fn(&str) -> f32>,
    /// 返す候補数の上限。
    pub limit: usize,
}

impl fmt::Debug for SegmentCandidateInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmentCandidateInput")
            .field("chosen", &self.chosen)
            .field("reading", &self.reading)
            .field("user_leading", &self.user_leading)
            .field("user_contextual", &self.user_contextual)
            .field("english", &self.english)
            .field("span_candidates", &self.span_candidates.len())
            .field("limit", &self.limit)
            .finish()
    }
}

/// 1 文節分の候補列を作る。
///
/// 並びは
/// `[0] 採用表記 → ユーザー辞書（先頭固定） → 英語 → Stage 1 スパン候補
/// → ユーザー辞書（文脈優先） → 括弧の別表記（[crate::brackets]） → カタカナ → 複合数詞
/// → ひらがな読み`
/// で、**末尾 3 枠は辞書候補が上限を埋めても必ず確保する**（設計書 §5.1 / #55）。
pub fn build_segment_candidates(input: &SegmentCandidateInput<'_>) -> Vec<String> {
    let limit = input.limit.max(1);
    let mut head: Vec<String> = Vec::with_capacity(limit + RESERVED_TAIL_SLOTS);
    push_unique(&mut head, input.chosen);
    for surface in input.user_leading {
        push_unique(&mut head, surface);
    }
    if let Some(english) = input.english {
        push_unique(&mut head, english);
    }

    let mut ordered: Vec<&ArcCandidate> = input
        .span_candidates
        .iter()
        .filter(|c| !c.surface.is_empty())
        .collect();
    match input.bonus {
        // 確定履歴ボーナスを優先し、同点はコスト昇順（安定ソート）。
        Some(bonus) => ordered.sort_by(|a, b| {
            desc(bonus(&a.surface), bonus(&b.surface)).then_with(|| a.cost.cmp(&b.cost))
        }),
        None => ordered.sort_by_key(|candidate| candidate.cost),
    }
    for candidate in ordered {
        push_unique(&mut head, &candidate.surface);
    }
    for surface in input.user_contextual {
        push_unique(&mut head, surface);
    }

    // 括弧だけの読みは、同じ種類の別表記を候補に並べる（（ → 「 『 【 …、#53）。
    for variant in crate::brackets::variants(input.reading) {
        push_unique(&mut head, &variant);
    }

    // 予約枠（カタカナ・複合数詞・ひらがな読み）。head に既にあるものは詰める。
    let mut tail: Vec<String> = Vec::with_capacity(RESERVED_TAIL_SLOTS);
    if !input.reading.is_empty() {
        push_unique_beyond(&mut tail, &head, &hira2kata(input.reading));
        if let Some(numeral) = numeral::parse_compound(input.reading) {
            push_unique_beyond(&mut tail, &head, &numeral);
        }
        push_unique_beyond(&mut tail, &head, input.reading);
    }
    let tail: Vec<String> = tail.into_iter().take(RESERVED_TAIL_SLOTS).collect();

    // 末尾枠を必ず残す: head は `limit - tail.len()` 件まで（最低 1 件＝採用表記）。
    let keep_head = limit.saturating_sub(tail.len()).max(1);
    let mut out: Vec<String> = head.into_iter().take(keep_head).collect();
    out.extend(tail);
    out.truncate(limit);
    if out.is_empty() {
        // 読みが空でも採用表記が空でも、呼び出し側が空候補を受け取らないようにする。
        out.push(input.reading.to_string());
    }
    out
}

fn push_unique(out: &mut Vec<String>, surface: &str) {
    if surface.is_empty() || out.iter().any(|s| s == surface) {
        return;
    }
    out.push(surface.to_string());
}

fn push_unique_beyond(out: &mut Vec<String>, head: &[String], surface: &str) {
    if surface.is_empty() || head.iter().any(|s| s == surface) {
        return;
    }
    push_unique(out, surface);
}

fn desc(a: f32, b: f32) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

// ---------------------------------------------------------------------------
// 曖昧語判定（設計書 §5.1）
// ---------------------------------------------------------------------------

/// 文節の曖昧判定モード。
#[derive(Debug)]
pub enum AmbiguityMode<'a> {
    /// Stage 2 が発火した。校正済みの `err_prob` で判定する。
    Refined(f32),
    /// Stage 2 は有効だが、上位 2 経路が十分に離れていたためカスケード省略した。
    Cascaded,
    /// Stage 2 が無効・未ロード。Stage 1 の候補コスト差で判定する。
    Unavailable {
        /// Stage 1 の辞書候補（コスト昇順）。
        span_candidates: &'a [ArcCandidate],
    },
}

/// 1 文節が「曖昧（誤変換疑い）」かを返す（`ambiguous`, `ambiguity_score`）。
///
/// * Stage 2 発火時: `err_prob >= 0.35`（1 文字ひらがな・ユーザー辞書確定語は除外）
/// * カスケード省略時: Stage 1 上位 2 経路が離れているので `false`
/// * Stage 2 無効時: 上位 2 候補のコスト差が `150` 未満なら `true`
pub fn evaluate_segment_ambiguity(
    chosen: &str,
    user_pinned: bool,
    mode: &AmbiguityMode<'_>,
) -> (bool, f32) {
    if user_pinned {
        return (false, 0.0);
    }
    let is_lone_hiragana = {
        let mut chars = chosen.chars();
        match (chars.next(), chars.next()) {
            (Some(ch), None) => (0x3041..=0x3096).contains(&(ch as u32)),
            _ => false,
        }
    };
    if is_lone_hiragana {
        return (false, 0.0);
    }

    match mode {
        AmbiguityMode::Refined(err_prob) => {
            let score = if err_prob.is_finite() {
                err_prob.max(0.0)
            } else {
                0.0
            };
            (score >= AMBIGUOUS_ERR_PROB, score)
        }
        // Stage 1 が十分に自信を持っている（カスケード条件を満たさなかった）。
        AmbiguityMode::Cascaded => (false, 0.0),
        AmbiguityMode::Unavailable { span_candidates } => {
            // コスト昇順の入力から、表記の異なる上位 2 件を取る。
            let mut picked: Vec<&ArcCandidate> = Vec::with_capacity(2);
            for candidate in span_candidates.iter().filter(|c| !c.surface.is_empty()) {
                if picked.iter().any(|p| p.surface == candidate.surface) {
                    continue;
                }
                picked.push(candidate);
                if picked.len() == 2 {
                    break;
                }
            }
            if picked.len() < 2 {
                return (false, 0.0);
            }
            let diff = picked[0].cost.abs_diff(picked[1].cost) as f32;
            if diff >= AMBIGUITY_COST_MARGIN {
                return (false, 0.0);
            }
            // 差が小さいほど曖昧度が高い（0..=1）。
            (true, (AMBIGUITY_COST_MARGIN - diff) / AMBIGUITY_COST_MARGIN)
        }
    }
}

// ---------------------------------------------------------------------------
// 文節フォーカス
// ---------------------------------------------------------------------------

/// 文節モードに入ったとき最初に選ぶ文節。
pub fn initial_segment_index(ambiguous: &[bool], scores: &[f32], ambiguous_focus: bool) -> usize {
    if !ambiguous_focus || ambiguous.is_empty() {
        return 0;
    }
    if let Some(first) = ambiguous.iter().position(|a| *a) {
        return first;
    }
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, score) in scores.iter().enumerate() {
        if i >= ambiguous.len() {
            break;
        }
        if *score > best_score {
            best_score = *score;
            best = i;
        }
    }
    best
}

/// `current` を確定した次に選ぶ文節。`None` は「残りなし＝全体確定」。
pub fn next_segment_index(current: usize, ambiguous: &[bool], ambiguous_focus: bool) -> Option<usize> {
    if !ambiguous_focus {
        return if current + 1 < ambiguous.len() {
            Some(current + 1)
        } else {
            None
        };
    }
    let mut i = current + 1;
    while i < ambiguous.len() {
        if ambiguous[i] {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(costs: &[(&str, i32)]) -> Vec<ArcCandidate> {
        costs
            .iter()
            .map(|(surface, cost)| ArcCandidate::new(*surface, *cost))
            .collect()
    }

    #[test]
    fn log_sigmoid_matches_the_reference_values() {
        assert!((log_sigmoid(0.0) + std::f32::consts::LN_2).abs() < 1e-6);
        assert!((log_sigmoid(2.0) - (-(1.0_f64 + (-2.0_f64).exp()).ln()) as f32).abs() < 1e-6);
        assert!((log_sigmoid(-2.0) - (-2.0 - (1.0_f64 + (-2.0_f64).exp()).ln()) as f32).abs() < 1e-6);
        assert!(log_sigmoid(-100.0).is_finite());
        assert!(log_sigmoid(100.0).is_finite());
        assert!(log_sigmoid(-100.0) < -99.0);
    }

    #[test]
    fn hira2kata_only_converts_hiragana() {
        assert_eq!(hira2kata("すいせい"), "スイセイ");
        assert_eq!(hira2kata("アイ"), "アイ");
        assert_eq!(hira2kata(""), "");
        assert_eq!(hira2kata("きょう1日"), "キョウ1日");
    }

    #[test]
    fn fuse_path_score_prefers_the_candidate_the_model_favours() {
        let path = vec![Arc::new(0, 2, "今日", 1200)];
        let cands = vec![span(&[("今日", 1200), ("京", 900)])];
        let base_cost = 0.0;
        // 今日 の候補ロジットが高い。
        let good = fuse_path_score(
            &path,
            &cands,
            &[0.0],
            &[vec![2.0, -2.0]],
            base_cost,
            0.0,
            1.0,
            1.0,
            0.5,
            0.5,
        );
        let bad = fuse_path_score(
            &path,
            &cands,
            &[0.0],
            &[vec![-2.0, 2.0]],
            base_cost,
            0.0,
            1.0,
            1.0,
            0.5,
            0.5,
        );
        assert!(good > bad, "good={good} bad={bad}");
    }

    #[test]
    fn fuse_span_scores_normalises_against_the_chosen_cost() {
        // 採用表記と同じコストの候補は、ロジット差だけで並ぶ。
        let cands = span(&[("瞳孔", 6000), ("同項", 6000), ("撞孔", 2600)]);
        let fused = fuse_span_scores(&cands, &[0.0, 1.0, -4.0], 6000, 1.0, 500.0);
        assert!((fused[0]).abs() < 1e-6);
        assert!((fused[1] - 1.0).abs() < 1e-6);
        // 3400 安い候補は +6.8 からロジット -4.0 で +2.8。
        assert!((fused[2] - 2.8).abs() < 1e-5);

        // 除数が 0 以下でも校正済みの既定値へ落ちて発散しない。
        let fallback = fuse_span_scores(&cands, &[0.0, 1.0, -4.0], 6000, 1.0, 0.0);
        assert_eq!(
            fallback,
            fuse_span_scores(&cands, &[0.0, 1.0, -4.0], 6000, 1.0, SPAN_COST_DIV)
        );
    }

    #[test]
    fn choose_span_replacement_needs_the_error_prob_and_a_margin() {
        let cands = span(&[("虹彩", 6000), ("交際", 5200), ("", 0)]);
        let chosen = 0usize;
        // 差し替え先は 交際（融合スコアで 1.4 上回る）。
        let fused = fuse_span_scores(&cands, &[0.0, 0.6, 0.0], 6000, 0.832, 500.0);
        assert!((fused[1] - ((800.0_f64 / 500.0) as f32 + 0.832 * 0.6)).abs() < 1e-5);
        assert_eq!(
            choose_span_replacement(&cands, &[0.0, 0.6, 0.0], chosen, 6000, 0.832, 500.0, 1.0),
            Some(1)
        );
        // マージンが足りなければ差し替えない。
        assert_eq!(
            choose_span_replacement(&cands, &[0.0, 0.6, 0.0], chosen, 6000, 0.832, 500.0, 3.0),
            None
        );
        // 採用表記より良い候補が無ければ差し替えない。
        assert_eq!(
            choose_span_replacement(&cands, &[3.0, -3.0, 0.0], chosen, 6000, 0.832, 500.0, 0.1),
            None
        );
        // 有効候補が 1 件（他は空表記）の文節は対象外。
        let single = span(&[("虹彩", 6000), ("", 0)]);
        assert_eq!(
            choose_span_replacement(&single, &[0.0, 9.0], chosen, 6000, 0.832, 500.0, 0.1),
            None
        );
        // 採用表記が候補列に無い（合成カタカナ等）ときも差し替えない。
        assert_eq!(
            choose_span_replacement(&cands, &[0.0, 0.6, 0.0], 7, 6000, 0.832, 500.0, 0.1),
            None
        );
    }

    #[test]
    fn segment_candidates_keep_the_reserved_tail() {
        let cands = span(&[
            ("今日", 1200),
            ("京", 900),
            ("教", 800),
            ("凶", 700),
            ("強", 600),
            ("興", 500),
            ("恭", 400),
            ("郷", 300),
        ]);
        let out = build_segment_candidates(&SegmentCandidateInput {
            chosen: "今日",
            reading: "きょう",
            user_leading: &[],
            user_contextual: &[],
            english: None,
            span_candidates: &cands,
            bonus: None,
            limit: MAX_CANDIDATES,
        });
        assert_eq!(out[0], "今日");
        assert_eq!(out.len(), MAX_CANDIDATES);
        // 辞書候補で埋まってもカタカナとひらがな読みは末尾に必ず残る。
        assert!(out.contains(&"キョウ".to_string()), "got {out:?}");
        assert!(out.contains(&"きょう".to_string()), "got {out:?}");
    }

    #[test]
    fn segment_candidates_offer_the_other_brackets() {
        // 括弧だけの読みは、辞書候補が無くても別表記が候補に並ぶ（#53）。
        let out = build_segment_candidates(&SegmentCandidateInput {
            chosen: "（",
            reading: "（",
            user_leading: &[],
            user_contextual: &[],
            english: None,
            span_candidates: &[],
            bonus: None,
            limit: MAX_CANDIDATES,
        });
        assert_eq!(out[0], "（");
        assert!(out.contains(&"「".to_string()), "got {out:?}");
        assert!(out.contains(&"【".to_string()), "got {out:?}");
        assert!(out.contains(&"(".to_string()), "got {out:?}");
        assert!(out.len() <= MAX_CANDIDATES, "got {out:?}");

        // 括弧でない読みには混ざらない。
        let plain = build_segment_candidates(&SegmentCandidateInput {
            chosen: "カッコ",
            reading: "かっこ",
            user_leading: &[],
            user_contextual: &[],
            english: None,
            span_candidates: &[],
            bonus: None,
            limit: MAX_CANDIDATES,
        });
        assert!(!plain.contains(&"「".to_string()), "got {plain:?}");
    }

    #[test]
    fn segment_candidates_add_the_numeral_and_user_entries() {
        let cands = span(&[("三百", 1000)]);
        let leading = vec!["サンビャク".to_string()];
        let contextual = vec!["算百".to_string()];
        let out = build_segment_candidates(&SegmentCandidateInput {
            chosen: "三百",
            reading: "さんびゃく",
            user_leading: &leading,
            user_contextual: &contextual,
            english: None,
            span_candidates: &cands,
            bonus: None,
            limit: MAX_CANDIDATES,
        });
        assert_eq!(out[0], "三百");
        assert_eq!(out[1], "サンビャク");
        assert!(out.contains(&"300".to_string()), "got {out:?}");
        assert!(out.contains(&"さんびゃく".to_string()));
        assert!(out.contains(&"算百".to_string()));
    }

    #[test]
    fn segment_candidates_apply_the_choice_bonus() {
        let cands = span(&[("京", 100), ("今日", 900)]);
        let bonus = |surface: &str| if surface == "今日" { 2.0 } else { 0.0 };
        let out = build_segment_candidates(&SegmentCandidateInput {
            chosen: "京",
            reading: "きょう",
            user_leading: &[],
            user_contextual: &[],
            english: None,
            span_candidates: &cands,
            bonus: Some(&bonus),
            limit: MAX_CANDIDATES,
        });
        assert_eq!(out[0], "京");
        assert_eq!(out[1], "今日", "bonus reorders the middle block");
    }

    #[test]
    fn segment_candidates_never_return_an_empty_list() {
        let out = build_segment_candidates(&SegmentCandidateInput {
            chosen: "",
            reading: "",
            user_leading: &[],
            user_contextual: &[],
            english: None,
            span_candidates: &[],
            bonus: None,
            limit: 0,
        });
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn ambiguity_follows_the_unified_thresholds() {
        let cands = span(&[("京", 900), ("今日", 1200)]);

        // Stage 2 発火時は 0.35 が境界。
        assert!(evaluate_segment_ambiguity("京", false, &AmbiguityMode::Refined(0.4)).0);
        assert!(!evaluate_segment_ambiguity("京", false, &AmbiguityMode::Refined(0.34)).0);
        let (ambiguous, score) =
            evaluate_segment_ambiguity("京", false, &AmbiguityMode::Refined(0.8));
        assert!(ambiguous);
        assert!((score - 0.8).abs() < 1e-6);

        // カスケード省略時は曖昧にしない。
        assert!(!evaluate_segment_ambiguity("京", false, &AmbiguityMode::Cascaded).0);

        // Stage 2 無効時は上位 2 候補のコスト差 150 未満で曖昧。
        let close = span(&[("京", 900), ("今日", 1000)]);
        assert!(evaluate_segment_ambiguity("京", false, &AmbiguityMode::Unavailable {
            span_candidates: &close
        })
        .0);
        assert!(!evaluate_segment_ambiguity("京", false, &AmbiguityMode::Unavailable {
            span_candidates: &cands
        })
        .0);

        // ユーザー辞書確定語・1 文字ひらがなは対象外。
        assert!(!evaluate_segment_ambiguity("京", true, &AmbiguityMode::Refined(0.9)).0);
        assert!(!evaluate_segment_ambiguity("は", false, &AmbiguityMode::Refined(0.9)).0);
        assert!(!evaluate_segment_ambiguity("は", false, &AmbiguityMode::Unavailable {
            span_candidates: &close
        })
        .0);
    }

    #[test]
    fn segment_focus_helpers() {
        // ambiguous_focus 無効時は先頭から順に。
        assert_eq!(initial_segment_index(&[false, true], &[0.0, 0.0], false), 0);
        assert_eq!(next_segment_index(0, &[false, true], false), Some(1));
        assert_eq!(next_segment_index(1, &[false, true], false), None);

        // 有効時は最初の曖昧文節から。
        assert_eq!(initial_segment_index(&[false, true, true], &[0.0; 3], true), 1);
        assert_eq!(next_segment_index(1, &[false, true, true], true), Some(2));
        assert_eq!(next_segment_index(2, &[false, true, true], true), None);
        // 曖昧が無ければ最もスコアの高い文節。
        assert_eq!(
            initial_segment_index(&[false, false], &[0.1, 0.9], true),
            1
        );
    }

    #[test]
    fn normalize_reading_handles_katakana_halfwidth_and_digits() {
        // 通常のひらがな・ASCII・全角括弧・句読点は借用のまま無変更。
        let (plain, map) = normalize_reading_with_map("きょうは（2026ねん）、いい天気。");
        assert!(matches!(plain, Cow::Borrowed(_)));
        assert_eq!(plain, "きょうは（2026ねん）、いい天気。");
        assert!(map.is_none());

        // 全角カタカナ（ヴ含む）・長音はひらがなへ。
        assert_eq!(normalize_reading("コウサイ"), "こうさい");
        assert_eq!(normalize_reading("ヴィーッキ"), "ゔぃーっき");

        // 半角カタカナ（濁点・半濁点結合、長音、句読点含む）。
        let (half, map) = normalize_reading_with_map("ｶﾞｯｺｳﾉﾊﾟｿｺﾝｰ");
        assert_eq!(half, "がっこうのぱそこんー");
        // 元: ｶ(0) ﾞ(1) ｯ(2) ｺ(3) ｳ(4) ﾉ(5) ﾊ(6) ﾟ(7) ｿ(8) ｺ(9) ﾝ(10) ｰ(11) -> len=12
        assert_eq!(map.as_deref(), Some(&[0, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12][..]));
        assert_eq!(normalize_reading("ｺｳｻｲ"), "こうさい");
        assert_eq!(normalize_reading("ｳﾞｧｲｵﾘﾝ"), "ゔぁいおりん");
        assert_eq!(normalize_reading("｢ﾃｽﾄ｣｡"), "「てすと」。");

        // 全角数字は半角数字へ、全角括弧はそのまま残す。
        assert_eq!(normalize_reading("２０２６ねん（１００）"), "2026ねん（100）");
    }
}
