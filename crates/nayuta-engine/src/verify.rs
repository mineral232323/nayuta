//! 候補差し替え型の確認フェーズ（方式 B）。
//!
//! 変換後（Stage 1 + Stage 2 Phase C）の上位経路に対して、誤変換確率が高い漢字文節の
//! 候補を 1 つずつ差し替えた文を既存の [`SurfaceRefiner`] へ 1 バッチで通し、
//! `err_logits` の改善幅から Stage 1 の単語コスト差ペナルティを引いたスコアが正になる
//! 候補だけを採用する。
//!
//! 方式 A（該当文節だけひらがな穴あけ）は現行 Refiner の入力分布から外れて
//! 大幅悪化したため採用しない。文脈なしでは `ja-ime-bench` で改善が出ず遅延だけ
//! 増えるため、左文脈または右文脈がある入力でのみ発火する。
//! 実行時フラグは `NAYUTA_VERIFY_SWAP`（`0` で無効）。

use nayuta_decoder::decoder::{DecodeOutput, NayutaEngine as Stage1Engine};
use nayuta_decoder::overlay::DecodeOverlay;

use crate::bert::{RefinerPathRequest, SurfaceRefiner};

/// 確認フェーズを実行する文節の誤変換確率しきい値。
pub const VERIFY_SWAP_MIN_ERR_PROB: f32 = 0.25;
/// 1 文節あたりに差し替えて試す候補の上限（採用表記を含む）。
pub const VERIFY_SWAP_MAX_CANDS: usize = 6;
/// Stage 1 の単語コスト差（Mozc コスト単位）に掛けるペナルティ係数。
pub const VERIFY_SWAP_COST_ALPHA: f32 = 0.0015;
/// 差し替えを採用するために必要な最小スコア改善。
pub const VERIFY_SWAP_THRESHOLD: f32 = 0.0;

/// 漢字を含むか（かな・英数のみの文節は確認対象から外す）。
pub fn has_kanji(text: &str) -> bool {
    text.chars()
        .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c) || c == '々' || c == '〆')
}

/// 候補差し替えの採点（大きいほど採用したい）。
///
/// `orig_err_logit - alt_err_logit` は誤変換ロジットの改善幅、
/// `cost_gap` は `(alt_word_cost - orig_word_cost).max(0.0)`。
#[inline]
pub fn swap_score(orig_err_logit: f32, alt_err_logit: f32, cost_gap: f32, alpha: f32) -> f32 {
    (orig_err_logit - alt_err_logit) - alpha * cost_gap.max(0.0)
}

/// 候補群から差し替え先を選ぶ。差し替えないなら `None`。
pub fn choose_best_swap(
    orig_err_logit: f32,
    alts: &[(usize, f32, f32)], // (cand_idx, alt_err_logit, cost_gap)
    alpha: f32,
    threshold: f32,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for &(cand_idx, alt_err_logit, cost_gap) in alts {
        let score = swap_score(orig_err_logit, alt_err_logit, cost_gap, alpha);
        if score > threshold && best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((cand_idx, score));
        }
    }
    best.map(|(cand_idx, _)| cand_idx)
}

/// 上位経路を候補差し替えで確認し、必要なら該当エッジを置き換える。
///
/// `cached_err` は Stage 2 Phase C 直後の `(err_probs, err_logits)`。
/// 揃っていなければベースラインを 1 回だけ評価する。
/// 戻り値は `(差し替えた文節数, 更新後の err_probs, 更新後の err_logits)`。
#[allow(clippy::too_many_arguments)]
pub fn verify_swap_top_path(
    refiner: &SurfaceRefiner,
    stage1: &Stage1Engine,
    overlay: Option<&DecodeOverlay>,
    reading: &str,
    context: &str,
    right_context: &str,
    path: &mut DecodeOutput,
    cached_err: Option<(&[f32], &[f32])>,
) -> Option<(usize, Vec<f32>, Vec<f32>)> {
    if path.path.is_empty() || (context.trim().is_empty() && right_context.trim().is_empty()) {
        return None;
    }
    let n = path.path.len();
    let chars: Vec<char> = reading.chars().collect();
    let k_max = refiner.max_candidates().max(1);

    let mut base_surfaces: Vec<String> = Vec::with_capacity(n);
    let mut span_readings: Vec<String> = Vec::with_capacity(n);
    let mut span_cands: Vec<Vec<String>> = Vec::with_capacity(n);
    let mut raw_cands: Vec<Vec<(String, i32)>> = Vec::with_capacity(n);

    for edge in &path.path {
        let start = edge.start.min(chars.len());
        let end = edge.end.clamp(start, chars.len());
        let span: String = match edge.matched_reading.as_deref() {
            Some(alt) => alt.to_string(),
            None => chars[start..end].iter().collect(),
        };
        let chosen = if edge.surface.is_empty() {
            span.clone()
        } else {
            edge.surface.clone()
        };
        let stage1_cands = stage1.candidates_for_with_overlay(&span, k_max.max(8), overlay);
        let mut menu: Vec<String> = Vec::with_capacity(k_max);
        if !chosen.is_empty() {
            menu.push(chosen.clone());
        }
        for (surface, _) in &stage1_cands {
            if menu.len() >= k_max {
                break;
            }
            if !surface.is_empty() && !menu.iter().any(|x| x == surface) {
                menu.push(surface.clone());
            }
        }
        base_surfaces.push(chosen);
        span_readings.push(span);
        span_cands.push(menu);
        raw_cands.push(stage1_cands);
    }

    let has_target = (0..n).any(|w| {
        path.path[w].matched_reading.is_none()
            && has_kanji(&base_surfaces[w])
            && raw_cands[w].len() >= 2
    });
    if !has_target {
        return None;
    }

    let (mut err_probs, mut err_logits) = match cached_err {
        Some((probs, logits)) if probs.len() == n && logits.len() == n => {
            (probs.to_vec(), logits.to_vec())
        }
        _ => {
            let base_req = RefinerPathRequest {
                surfaces: base_surfaces.clone(),
                span_readings: span_readings.clone(),
                candidates: span_cands.clone(),
            };
            let out = refiner
                .refine_batch(context, right_context, &[base_req])
                .ok()?
                .into_iter()
                .next()?;
            (out.err_probs, out.err_logits)
        }
    };
    if err_probs.len() != n || err_logits.len() != n {
        return None;
    }

    let mut reqs: Vec<RefinerPathRequest> = Vec::new();
    // (req_index, span_w, raw_cand_idx, cost_gap)
    let mut meta: Vec<(usize, usize, usize, f32)> = Vec::new();
    for w in 0..n {
        if path.path[w].matched_reading.is_some()
            || !has_kanji(&base_surfaces[w])
            || err_probs[w] < VERIFY_SWAP_MIN_ERR_PROB
        {
            continue;
        }
        let orig_cost = raw_cands[w]
            .iter()
            .find(|(s, _)| s == &base_surfaces[w])
            .map(|&(_, c)| c)
            .unwrap_or(path.path[w].word_cost);
        let mut tried = 0usize;
        for (cand_idx, (cand, cand_cost)) in raw_cands[w].iter().enumerate() {
            if cand == &base_surfaces[w] || cand.is_empty() {
                continue;
            }
            if tried + 1 >= VERIFY_SWAP_MAX_CANDS {
                break;
            }
            let cost_gap = (*cand_cost - orig_cost).max(0) as f32;
            let mut surf = base_surfaces.clone();
            surf[w] = cand.clone();
            meta.push((reqs.len(), w, cand_idx, cost_gap));
            reqs.push(RefinerPathRequest {
                surfaces: surf,
                span_readings: span_readings.clone(),
                candidates: span_cands.clone(),
            });
            tried += 1;
        }
    }
    if reqs.is_empty() {
        return None;
    }

    let outs = refiner.refine_batch(context, right_context, &reqs).ok()?;
    if outs.len() != reqs.len() {
        return None;
    }

    let mut by_span: Vec<Vec<(usize, f32, f32)>> = vec![Vec::new(); n];
    let mut req_idx_by_cand: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for &(ri, w, cand_idx, cost_gap) in &meta {
        if let Some(&alt_err) = outs[ri].err_logits.get(w) {
            by_span[w].push((cand_idx, alt_err, cost_gap));
            req_idx_by_cand[w].push((cand_idx, ri));
        }
    }

    let mut replaced = 0usize;
    let mut delta = 0.0f64;
    let mut new_text = String::new();
    for w in 0..n {
        let chosen = if !by_span[w].is_empty() {
            choose_best_swap(
                err_logits[w],
                &by_span[w],
                VERIFY_SWAP_COST_ALPHA,
                VERIFY_SWAP_THRESHOLD,
            )
        } else {
            None
        };
        if let Some(cand_idx) = chosen {
            let (cand_surface, cand_cost) = &raw_cands[w][cand_idx];
            let old_cost = path.path[w].word_cost;
            delta += f64::from(*cand_cost - old_cost);
            let arc = &mut path.path[w];
            arc.surface_id = -1;
            arc.surface = cand_surface.clone();
            arc.word_cost = *cand_cost;
            arc.sem_id = -1;
            if let Some(&(_, ri)) = req_idx_by_cand[w].iter().find(|&&(ci, _)| ci == cand_idx) {
                if let Some(&ep) = outs[ri].err_probs.get(w) {
                    err_probs[w] = ep;
                }
                if let Some(&el) = outs[ri].err_logits.get(w) {
                    err_logits[w] = el;
                }
            }
            replaced += 1;
        }
        new_text.push_str(&path.path[w].surface);
    }

    if replaced > 0 {
        path.text = new_text;
        path.total_score += delta;
    }
    Some((replaced, err_probs, err_logits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_kanji_filters_kana_and_ascii() {
        assert!(has_kanji("漢字"));
        assert!(has_kanji("移して"));
        assert!(has_kanji("人々"));
        assert!(!has_kanji("ひらがな"));
        assert!(!has_kanji("カタカナ"));
        assert!(!has_kanji("email"));
    }

    #[test]
    fn cost_penalty_blocks_noisy_swaps() {
        let alts = [(1usize, 0.2f32, 1000.0f32)];
        assert_eq!(choose_best_swap(1.0, &alts, 0.0015, 0.0), None);
    }

    #[test]
    fn picks_best_positive_swap() {
        let alts = [
            (1usize, 0.5f32, 100.0f32),  // 0.5 - 0.15 = +0.35
            (2usize, -0.2f32, 200.0f32), // 1.2 - 0.30 = +0.90
        ];
        assert_eq!(choose_best_swap(1.0, &alts, 0.0015, 0.0), Some(2));
    }

    #[test]
    fn threshold_keeps_original_when_margin_is_small() {
        let alts = [(1usize, 0.9f32, 0.0f32)]; // +0.10
        assert_eq!(choose_best_swap(1.0, &alts, 0.0015, 0.2), None);
        assert_eq!(choose_best_swap(1.0, &alts, 0.0015, 0.05), Some(1));
    }
}
