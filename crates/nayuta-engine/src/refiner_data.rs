//!
//! Stage 2（`SurfaceRefiner`）の学習データ生成（`docs/v2-longtail-improvement.md` §5.2）。
//!
//! Stage 1 の n-best 経路から「文節ごとの候補・局所スコア・正解ラベル」を作り、
//! `train/train_surface_refiner.py`（span レベル）と `train/train_refiner_paths.py`
//! （経路レベル）が読む JSONL のレコードへ整形する。I/O も ONNX も持たないので
//! 単体テストで検証できる。
//!
//! 正解の対応づけは v1 の `train/build_refiner_data.py` と同じ規則を使う:
//!
//! 1. 正解単語列（`words`）から `(読み開始, 読み終了) -> 正解表記` を作り、
//!    Stage 1 の文節境界がそのまま一致する場合は表記の当たり外れでラベルを付ける
//! 2. 候補列に正解表記が無い（辞書の天井外）ときは誤り検出だけを学習する（`gold_idx = -1`）
//! 3. 境界が一致しない（分割誤り）ときは、区間を覆う正解表記の連結が採用表記と
//!    同じなら「無害な分割差」として `is_err = 0` にする
//!
//! 局所スコア `s1_scores` は、実行時（[`crate::lattice::fuse_span_scores`]）と同じ
//! `-(cost - chosen_cost) / cost_div` で正規化する。v1 の学習時は連接コスト込みの
//! 生コストだったため尺度が違う点に注意（§5.2 の注記）。
//!
//! 経路レコードの `base_cost` も実行時（`engine.rs` の Phase C）と同じ
//! `(最良経路の total_score - その経路の total_score) / PATH_COST_DIV` にする。
//! 生の `-total_score` を入れると `train_refiner_paths.py` が学ぶコスト重みの尺度が
//! 実行時と 500 倍ずれ、経路選択が壊れる（§10.5）。

use std::collections::HashMap;

use serde::Serialize;

use crate::lattice::{fuse_span_scores, ArcCandidate, PATH_COST_DIV};

/// Stage 1 が返した 1 文節ぶんの候補。
#[derive(Clone, Debug)]
pub struct SpanCandidates {
    /// 読み上の開始位置（文字）。
    pub start: usize,
    /// 読み上の終了位置（文字、排他）。
    pub end: usize,
    /// 文節の読み。
    pub read: String,
    /// Stage 1 が採用した表記。
    pub chosen: String,
    /// 採用表記の辞書コスト。
    pub chosen_cost: i32,
    /// 候補列（0 番は採用表記）。
    pub candidates: Vec<ArcCandidate>,
}

/// Stage 1 の 1 経路。
#[derive(Clone, Debug)]
pub struct PathCandidates {
    /// 文節列。
    pub spans: Vec<SpanCandidates>,
    /// Stage 1 の全文スコア。
    pub total_score: f64,
}

impl PathCandidates {
    /// 経路の表記（重複判定・正解照合に使う）。
    pub fn text(&self) -> String {
        self.spans.iter().map(|s| s.chosen.clone()).collect()
    }
}

/// span レベル学習（`train_surface_refiner.py`）の 1 文節。
#[derive(Clone, Debug, Serialize)]
pub struct SpanRecord {
    /// 読み上の開始位置（`train_surface_refiner.py` の `rs`）。
    pub rs: usize,
    /// 読み上の終了位置（同 `re`）。
    pub re: usize,
    /// 文節の読み（読み埋め込み用）。
    pub read: String,
    /// Stage 1 の採用表記。
    pub pred: String,
    /// 候補表記（`k` 件）。
    pub cands: Vec<String>,
    /// 局所スコア（`cands` と同じ長さ）。
    pub s1_scores: Vec<f32>,
    /// 採用表記の候補内位置。
    pub pred_idx: i32,
    /// 正解表記の候補内位置（無ければ `-1`）。
    pub gold_idx: i32,
    /// 誤変換か（1/0）。
    pub is_err: i32,
    /// 誤り検出ヘッドの教師にするか。
    pub supervise_err: bool,
    /// 候補採点ヘッドの教師にするか。
    pub supervise_cand: bool,
}

/// span レベル学習の 1 文。
#[derive(Clone, Debug, Serialize)]
pub struct SpanSample {
    /// 左文脈（確定済みの文）。
    pub ctx: String,
    /// 読み全体。
    pub read: String,
    /// 正解表記。
    pub gold: String,
    /// この文に誤りが 1 つでもあるか（`train_surface_refiner.py` の学習統計用）。
    pub has_err: bool,
    /// 文節列。
    pub segments: Vec<SpanRecord>,
}

/// 経路レベル学習（`train_refiner_paths.py`）の 1 文。
///
/// タプルは JSON の配列として出る（`span_cands` は `[start, end, [候補...]]`、
/// `paths` は `[[start, end, 表記], ...]`）。
#[derive(Clone, Debug, Serialize)]
pub struct PathSample {
    /// 左文脈。
    pub ctx: String,
    /// 読み全体。
    pub read: String,
    /// 正解経路の `paths` 内 index。
    pub gold: usize,
    /// 文全体の辞書候補（経路をまたいだ `(start, end)` の和集合）。
    pub span_cands: Vec<(usize, usize, Vec<String>)>,
    /// 経路ごとの文節列。
    pub paths: Vec<Vec<(usize, usize, String)>>,
    /// 経路ごとの Stage 1 コスト（小さいほど良い）。
    pub base_cost: Vec<f64>,
    /// 先頭経路（Stage 1 の Top-1）が正解表記と違うか（学習統計用）。
    pub has_err: bool,
}

/// 正解単語列から `(読み開始, 読み終了) -> 正解表記` を作る。
///
/// 読みの連結がコーパスの `read` と一致していることは呼び出し側が保証する。
pub fn gold_word_map(words: &[(String, String)]) -> HashMap<(usize, usize), String> {
    let mut out = HashMap::with_capacity(words.len());
    let mut pos = 0usize;
    for (read, surface) in words {
        let end = pos + read.chars().count();
        out.insert((pos, end), surface.clone());
        pos = end;
    }
    out
}

/// 読み区間 `[rs, re)` に完全に収まる正解単語の表記を連結する。
///
/// 分割が正解と違うとき、その区間が「表記としては正しい」かの判定に使う。
pub fn gold_joined_surface(words: &[(String, String)], rs: usize, re: usize) -> String {
    let mut out = String::new();
    let mut pos = 0usize;
    for (read, surface) in words {
        let end = pos + read.chars().count();
        if pos >= rs && end <= re {
            out.push_str(surface);
        }
        pos = end;
    }
    out
}

/// 1 文節の局所スコア（実行時と同じ `-(cost - chosen_cost) / cost_div`）。
pub fn span_scores(span: &SpanCandidates, cost_div: f64) -> Vec<f32> {
    let zeros = vec![0.0_f32; span.candidates.len()];
    fuse_span_scores(&span.candidates, &zeros, span.chosen_cost, 1.0, cost_div)
}

/// span レベル学習の 1 文節を作る（`max_k` 件で打ち切る）。
pub fn span_record(
    span: &SpanCandidates,
    words: &[(String, String)],
    gold_map: &HashMap<(usize, usize), String>,
    cost_div: f64,
    max_k: usize,
) -> SpanRecord {
    let max_k = max_k.max(1);
    let cands: Vec<String> = span
        .candidates
        .iter()
        .take(max_k)
        .map(|c| c.surface.clone())
        .collect();
    let scores: Vec<f32> = span_scores(span, cost_div).into_iter().take(max_k).collect();
    let pred_idx = cands
        .iter()
        .position(|c| c == &span.chosen)
        .map(|i| i as i32)
        .unwrap_or(-1);
    let mut record = SpanRecord {
        rs: span.start,
        re: span.end,
        read: span.read.clone(),
        pred: span.chosen.clone(),
        cands,
        s1_scores: scores,
        pred_idx,
        gold_idx: -1,
        is_err: 0,
        supervise_err: true,
        supervise_cand: false,
    };
    match gold_map.get(&(span.start, span.end)) {
        Some(gold_surface) => match record.cands.iter().position(|c| c == gold_surface) {
            Some(index) => {
                record.gold_idx = index as i32;
                record.is_err = i32::from(&record.pred != gold_surface);
                record.supervise_cand = true;
            }
            None => {
                // 辞書の天井外（正解表記が候補に無い）。誤り検出だけを学習する。
                record.gold_idx = -1;
                record.is_err = 1;
                record.supervise_cand = false;
            }
        },
        None => {
            // 分割誤り。区間を覆う正解表記の連結と一致するなら無害な分割差として扱う。
            let joined = gold_joined_surface(words, span.start, span.end);
            record.is_err = i32::from(joined != record.pred);
            record.supervise_err = true;
            record.supervise_cand = false;
        }
    }
    record
}

/// 1 経路を span レベル学習のレコードにする。
pub fn span_sample(
    ctx: &str,
    reading: &str,
    gold: &str,
    path: &PathCandidates,
    words: &[(String, String)],
    cost_div: f64,
    max_k: usize,
) -> SpanSample {
    let gold_map = gold_word_map(words);
    let segments: Vec<SpanRecord> = path
        .spans
        .iter()
        .map(|span| span_record(span, words, &gold_map, cost_div, max_k))
        .collect();
    SpanSample {
        ctx: ctx.to_string(),
        read: reading.to_string(),
        gold: gold.to_string(),
        has_err: segments.iter().any(|segment| segment.is_err != 0),
        segments,
    }
}

/// 経路レベル学習のレコードを作る。
///
/// 正解表記と一致する経路が無い（＝Stage 1 の n-best に正解が無い）文は `None`。
pub fn path_sample(
    ctx: &str,
    reading: &str,
    gold: &str,
    paths: &[PathCandidates],
    max_k: usize,
) -> Option<PathSample> {
    if paths.len() < 2 {
        return None;
    }
    let gold_index = paths
        .iter()
        .position(|path| path.text() == gold)?;
    // 経路をまたいだ `(start, end)` の和集合。候補列は先着順で重複を除く。
    let mut span_cands: Vec<(usize, usize, Vec<String>)> = Vec::new();
    for path in paths {
        for span in &path.spans {
            let key = (span.start, span.end);
            let slot = match span_cands.iter().position(|(s, e, _)| (*s, *e) == key) {
                Some(index) => index,
                None => {
                    span_cands.push((span.start, span.end, Vec::new()));
                    span_cands.len() - 1
                }
            };
            let surfaces = &mut span_cands[slot].2;
            for candidate in &span.candidates {
                if surfaces.len() >= max_k.max(1) {
                    break;
                }
                if !surfaces.iter().any(|s| s == &candidate.surface) {
                    surfaces.push(candidate.surface.clone());
                }
            }
        }
    }
    // 実行時（`engine.rs` の Phase C）と同じ基準に揃える。学習側は
    // `-path_w_cost * base_cost` で評価するので、最良経路が 0 で他が正になる。
    let top_score = paths[0].total_score;
    Some(PathSample {
        ctx: ctx.to_string(),
        read: reading.to_string(),
        gold: gold_index,
        has_err: paths[0].text() != gold,
        span_cands,
        paths: paths
            .iter()
            .map(|path| {
                path.spans
                    .iter()
                    .map(|span| (span.start, span.end, span.chosen.clone()))
                    .collect()
            })
            .collect(),
        base_cost: paths
            .iter()
            .map(|path| (top_score - path.total_score) / PATH_COST_DIV)
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: usize, end: usize, read: &str, chosen: &str, cost: i32, cands: &[(&str, i32)]) -> SpanCandidates {
        SpanCandidates {
            start,
            end,
            read: read.to_string(),
            chosen: chosen.to_string(),
            chosen_cost: cost,
            candidates: cands
                .iter()
                .map(|(surface, c)| ArcCandidate::new(*surface, *c))
                .collect(),
        }
    }

    fn words(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(r, s)| ((*r).to_string(), (*s).to_string()))
            .collect()
    }

    #[test]
    fn gold_map_and_joined_use_character_offsets() {
        let w = words(&[("きょう", "今日"), ("は", "は"), ("いい", "良い")]);
        let map = gold_word_map(&w);
        assert_eq!(map.get(&(0, 3)).map(String::as_str), Some("今日"));
        assert_eq!(map.get(&(3, 4)).map(String::as_str), Some("は"));
        assert_eq!(gold_joined_surface(&w, 0, 4), "今日は");
        assert_eq!(gold_joined_surface(&w, 4, 6), "良い");
    }

    #[test]
    fn span_record_labels_an_exact_match() {
        let w = words(&[("どうこう", "瞳孔")]);
        let map = gold_word_map(&w);
        let s = span(0, 4, "どうこう", "瞳孔", 6000, &[("瞳孔", 6000), ("同項", 5800)]);
        let rec = span_record(&s, &w, &map, 2000.0, 8);
        assert_eq!(rec.gold_idx, 0);
        assert_eq!(rec.is_err, 0);
        assert!(rec.supervise_cand);
        assert_eq!(rec.pred_idx, 0);
        // 局所スコアは採用表記を基準にした相対コスト（同項は +0.1）。
        assert!((rec.s1_scores[0]).abs() < 1e-6);
        assert!((rec.s1_scores[1] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn span_record_marks_a_homophone_error() {
        let w = words(&[("どうこう", "瞳孔")]);
        let map = gold_word_map(&w);
        let s = span(0, 4, "どうこう", "同項", 5800, &[("同項", 5800), ("瞳孔", 6000)]);
        let rec = span_record(&s, &w, &map, 2000.0, 8);
        assert_eq!(rec.gold_idx, 1);
        assert_eq!(rec.is_err, 1);
        assert!(rec.supervise_cand);
    }

    #[test]
    fn span_record_handles_a_gold_surface_outside_the_dictionary() {
        let w = words(&[("ひがしぼう", "日東紡")]);
        let map = gold_word_map(&w);
        let s = span(0, 5, "ひがしぼう", "日逃亡", 7000, &[("日逃亡", 7000), ("日東", 6000)]);
        let rec = span_record(&s, &w, &map, 2000.0, 8);
        assert_eq!(rec.gold_idx, -1);
        assert_eq!(rec.is_err, 1);
        assert!(rec.supervise_err);
        assert!(!rec.supervise_cand);
    }

    #[test]
    fn span_record_accepts_a_harmless_split_difference() {
        // 正解は 兵学(0..2) と へ(2..3)。Stage 1 は へ(0..1)+医学(1..3) と分割した。
        let w = words(&[("へ", "へ"), ("がく", "学")]);
        let map = gold_word_map(&w);
        // 境界が正解とずれるので、覆う正解表記の連結と採用表記で判定する。
        let split = span(0, 2, "へが", "兵学", 3000, &[("兵学", 3000), ("へ", 2000)]);
        let rec = span_record(&split, &w, &map, 2000.0, 8);
        assert_eq!(rec.gold_idx, -1);
        // 「へ」+「学」= へ学 なので表記は一致しない → 誤り扱い。
        assert_eq!(rec.is_err, 1);
        assert!(!rec.supervise_cand);

        // 正解の単語が区間をちょうど覆っていれば、連結表記と一致するので無害な分割差。
        let w = words(&[("へ", "へ"), ("がく", "学")]);
        let harmless = span(0, 3, "へがく", "へ学", 3000, &[("へ学", 3000)]);
        let rec = span_record(&harmless, &w, &gold_word_map(&w), 2000.0, 8);
        assert_eq!(rec.is_err, 0);
        // 同じ区間で表記が違えば誤り。
        let wrong = span(0, 3, "へがく", "兵学", 3000, &[("兵学", 3000)]);
        let rec = span_record(&wrong, &w, &gold_word_map(&w), 2000.0, 8);
        assert_eq!(rec.is_err, 1);
    }

    #[test]
    fn path_sample_requires_the_gold_path_and_unions_spans() {
        let paths = vec![
            PathCandidates {
                spans: vec![
                    span(0, 2, "へい", "兵", 5000, &[("兵", 5000)]),
                    span(2, 4, "がく", "額", 5000, &[("額", 5000)]),
                ],
                total_score: -100.0,
            },
            PathCandidates {
                spans: vec![span(0, 4, "へいがく", "兵学", 5500, &[("兵学", 5500)])],
                total_score: -200.0,
            },
        ];
        let sample = path_sample("", "へいがく", "兵学", &paths, 8).expect("gold path exists");
        assert_eq!(sample.gold, 1);
        assert_eq!(sample.paths.len(), 2);
        assert_eq!(sample.base_cost, vec![0.0, 0.2]);
        // (0,4) の候補列は経路 1 の採用表記だけ、和集合として 2 件分の span がある。
        assert_eq!(sample.span_cands.len(), 3);
        assert!(sample
            .span_cands
            .iter()
            .any(|(s, e, c)| *s == 0 && *e == 4 && c == &vec!["兵学".to_string()]));

        // 正解と一致する経路が無ければ捨てる。
        assert!(path_sample("", "へいがく", "平岳", &paths, 8).is_none());
        // 経路が 1 本しか無ければ比較にならないので捨てる。
        assert!(path_sample("", "へいがく", "兵学", &paths[1..], 8).is_none());
    }
}
