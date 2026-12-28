//! 文節編集のヘルパー（Android `converter/dict/SegmentEditor.kt` の移植）。
//!
//! 文節の区切りを手で伸縮したとき、固定した先頭文節を文脈として末尾だけを再変換する
//! 一連の処理を、状態を持たない純粋関数としてまとめたもの。Android の
//! `NayutaImeService` と Desktop の `Shift + ←/→` が同じ規則を使う。
//!
//! 添字はすべて「読みの文字数（char）」で数える。Android は UTF-16 コード単位で
//! 数えていたが、Rust 側の読みは char 添字で扱っているためここでも char に合わせる。

use nayuta_engine::Segment as EngineSegment;

use crate::session::Segment;

/// 末尾再変換へ渡す直前文脈の最大文字数（`docs/desktop/ENGINE_SPEC.md` の 64 文字）。
pub const PREFIX_CONTEXT_MAX_LEN: usize = 64;

/// 末尾再変換へ渡す直前文脈を組み立てる。
///
/// エディタ上のカーソル直前テキスト `base_context` の後ろに、すでに固定されている
/// 先頭側の文節表記 `prefix_surfaces` を連結し、末尾 `max_len` 文字へ切り詰める。
/// `max_len` が 0 のときは空文字列（文脈なし）を返す。
pub fn build_prefix_context(
    base_context: &str,
    prefix_surfaces: &[String],
    max_len: usize,
) -> String {
    if max_len == 0 {
        return String::new();
    }
    let mut combined = String::from(base_context);
    for surface in prefix_surfaces {
        combined.push_str(surface);
    }
    let chars: Vec<char> = combined.chars().collect();
    if chars.len() <= max_len {
        return combined;
    }
    chars[chars.len() - max_len..].iter().collect()
}

/// 末尾の読みを再変換した結果 `tail_segments` を、全文の読み `full_reading` 上の
/// `[tail_start, full_reading の文字数)` 範囲へ安全にマージする。
///
/// - 変換器が返した各文節の `[start, end)` に `tail_start` を加算する
/// - 連続していない・空・範囲外の文節はスキップする
/// - 末尾まで覆えていない（または変換結果が空の）場合は `fallback_candidates` で
///   残り区間を補い、読みを必ずすべての文節で覆う
/// - `tail_start` が読みの末尾以降なら空を返す（呼び出し側は既存の文節をそのまま使う）
pub fn normalize_tail_segments(
    full_reading: &str,
    tail_start: usize,
    tail_segments: &[EngineSegment],
    fallback_candidates: impl Fn(&str) -> Vec<String>,
) -> Vec<Segment> {
    let chars: Vec<char> = full_reading.chars().collect();
    if tail_start >= chars.len() {
        return Vec::new();
    }
    let tail_length = chars.len() - tail_start;
    let mut result = Vec::with_capacity(tail_segments.len().max(1));
    let mut cursor = 0usize;

    for engine in tail_segments {
        if engine.start != cursor || engine.end <= engine.start || engine.end > tail_length {
            continue;
        }
        let start = tail_start + engine.start;
        let end = tail_start + engine.end;
        let reading_part: String = chars[start..end].iter().collect();
        let candidates = if engine.candidates.is_empty() {
            let fallback = fallback_candidates(&reading_part);
            if fallback.is_empty() {
                vec![reading_part]
            } else {
                fallback
            }
        } else {
            engine.candidates.clone()
        };
        result.push(Segment {
            start,
            end,
            candidates,
            ambiguous: engine.ambiguous,
            ambiguity_score: engine.ambiguity_score,
            matched_reading: engine.matched_reading.clone(),
        });
        cursor = engine.end;
    }

    if cursor < tail_length {
        let start = tail_start + cursor;
        let reading_part: String = chars[start..].iter().collect();
        let fallback = fallback_candidates(&reading_part);
        result.push(Segment {
            start,
            end: chars.len(),
            candidates: if fallback.is_empty() {
                vec![reading_part]
            } else {
                fallback
            },
            ambiguous: false,
            ambiguity_score: f32::NEG_INFINITY,
            matched_reading: None,
        });
    }

    result
}

/// 未確定テキスト内の相対カーソル位置 `offset` から、該当する文節の添字を逆引きする。
///
/// - 各文節 `i` は `[pos, pos + surfaces[i] の文字数)` を担当する
/// - `offset` が全体の末尾（＝すべての文節の文字数の合計）と一致する場合、
///   `include_trailing_end` が `true` のときだけ最後の非空文節を返し、`false` なら `None`
///   （Android が `setComposingText(..., 1)` の自前エコーと区別するための規則）
pub fn segment_index_for_surface_offset(
    surfaces: &[String],
    offset: usize,
    include_trailing_end: bool,
) -> Option<usize> {
    let mut pos = 0usize;
    let mut last_non_empty: Option<usize> = None;
    for (index, surface) in surfaces.iter().enumerate() {
        let len = surface.chars().count();
        if len == 0 {
            continue;
        }
        last_non_empty = Some(index);
        if offset < pos + len {
            return Some(index);
        }
        pos += len;
    }
    if include_trailing_end && offset == pos {
        return last_non_empty;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    fn engine_segment(
        start: usize,
        end: usize,
        candidates: Vec<String>,
        ambiguous: bool,
    ) -> EngineSegment {
        EngineSegment {
            start,
            end,
            candidates,
            ambiguous,
            ambiguity_score: if ambiguous { 1.0 } else { f32::NEG_INFINITY },
            matched_reading: None,
        }
    }

    #[test]
    fn prefix_context_joins_base_and_fixed_surfaces() {
        let prefix = strings(&["今日", "は"]);
        assert_eq!(build_prefix_context("これは", &prefix, 64), "これは今日は");
        assert_eq!(build_prefix_context("", &prefix, 64), "今日は");
        assert_eq!(build_prefix_context("これは", &[], 64), "これは");
        // max_len = 0 は文脈なし。
        assert_eq!(build_prefix_context("これは", &prefix, 0), "");
    }

    #[test]
    fn prefix_context_keeps_only_the_tail() {
        let prefix = strings(&["あいうえお"]);
        assert_eq!(build_prefix_context("かきくけこ", &prefix, 4), "いうえお");
    }

    #[test]
    fn tail_segments_are_shifted_and_clamped() {
        let tail = vec![
            engine_segment(0, 2, strings(&["今日"]), false),
            engine_segment(2, 5, vec![], true),
        ];
        let merged = normalize_tail_segments("きょうはあめ", 0, &tail, |_| Vec::new());
        // 変換器が末尾まで覆っていないので、残り 1 文字は読みのまま補われる。
        assert_eq!(merged.len(), 3);
        assert_eq!((merged[0].start, merged[0].end), (0, 2));
        assert_eq!(merged[0].candidates, strings(&["今日"]));
        assert_eq!((merged[1].start, merged[1].end), (2, 5));
        // 候補が空の文節は読みそのものが候補になる。
        assert_eq!(merged[1].candidates, strings(&["うはあ"]));
        assert!(merged[1].ambiguous);
        assert_eq!((merged[2].start, merged[2].end), (5, 6));
        assert_eq!(merged[2].candidates, strings(&["め"]));
        assert!(!merged[2].ambiguous);
    }

    #[test]
    fn gaps_and_overflow_are_skipped_then_filled() {
        // 先頭が 0 から始まらない文節と、末尾を超える文節は捨てる。
        let tail = vec![
            engine_segment(1, 2, strings(&["x"]), false),
            engine_segment(2, 99, strings(&["y"]), false),
        ];
        let merged = normalize_tail_segments("きょうは", 2, &tail, |_| Vec::new());
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].start, merged[0].end), (2, 4));
        assert_eq!(merged[0].candidates, strings(&["うは"]));
        assert!(!merged[0].ambiguous);
    }

    #[test]
    fn empty_engine_result_is_filled_with_the_whole_tail() {
        let merged = normalize_tail_segments("きょうは", 3, &[], |span| strings(&[span]));
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].start, merged[0].end), (3, 4));
        assert_eq!(merged[0].candidates, strings(&["は"]));
    }

    #[test]
    fn a_tail_start_at_or_past_the_end_returns_nothing() {
        assert!(normalize_tail_segments("きょう", 3, &[], |span| strings(&[span])).is_empty());
        assert!(normalize_tail_segments("", 0, &[], |span| strings(&[span])).is_empty());
    }

    #[test]
    fn surface_offset_maps_to_the_owning_segment() {
        let surfaces = strings(&["今日", "は", "雨"]);
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 0, false),
            Some(0)
        );
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 1, false),
            Some(0)
        );
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 2, false),
            Some(1)
        );
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 3, false),
            Some(2)
        );
    }

    #[test]
    fn trailing_end_only_matches_when_asked() {
        let surfaces = strings(&["今日", "は"]);
        assert_eq!(segment_index_for_surface_offset(&surfaces, 3, false), None);
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 3, true),
            Some(1)
        );
        // 範囲外のオフセットは常に None。
        assert_eq!(segment_index_for_surface_offset(&surfaces, 9, true), None);
    }

    #[test]
    fn empty_surfaces_are_ignored() {
        let surfaces = strings(&["", "は", ""]);
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 0, false),
            Some(1)
        );
        assert_eq!(
            segment_index_for_surface_offset(&surfaces, 1, true),
            Some(1)
        );
        assert_eq!(segment_index_for_surface_offset(&[], 0, true), None);
    }
}
