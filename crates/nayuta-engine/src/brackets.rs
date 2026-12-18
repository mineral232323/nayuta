//! 括弧の別表記（`（` を変換すると `「` `『` `【` … が出る）。
//!
//! 日本語の括弧は種類が多く、キーボードに全部を載せると配列が埋まってしまう。
//! そこで「よく使う 1 種類だけキーに置き、残りは変換候補で出す」方針を採る（#53）。
//! 読みが括弧だけで構成されているとき、同じ種類（開き / 閉じ / 組）の別表記を
//! 優先順に返す。

/// 開き括弧の優先順。全角を先に、半角は最後に置く。
const OPENINGS: &[&str] = &["（", "「", "『", "【", "〈", "《", "〔", "(", "[", "{"];

/// 閉じ括弧の優先順。`OPENINGS` と同じ並び。
const CLOSINGS: &[&str] = &["）", "」", "』", "】", "〉", "》", "〕", ")", "]", "}"];

/// 括弧の組の優先順。`OPENINGS` と `CLOSINGS` を連結したもの。
const PAIRS: &[&str] = &["（）", "「」", "『』", "【】", "〈〉", "《》", "〔〕", "()", "[]", "{}"];

/// 1 回の変換で返す別表記の上限（文節候補の上限 `MAX_CANDIDATES` に合わせる）。
const MAX_VARIANTS: usize = 8;

/// 括弧の読みに対して、同じ種類（開き / 閉じ / 組）の別表記を優先順で返す。
///
/// - 開き括弧（`（`）→ 他の開き括弧（`「` `『` `【` …、半角は末尾）
/// - 閉じ括弧（`）`）→ 他の閉じ括弧（`」` `』` `】` …）
/// - 組（`（）`）→ 他の組（`「」` `『』` `【】` …）
/// - 括弧以外・3 文字以上 → 空
pub fn variants(reading: &str) -> Vec<String> {
    let table = if PAIRS.contains(&reading) {
        PAIRS
    } else if OPENINGS.contains(&reading) {
        OPENINGS
    } else if CLOSINGS.contains(&reading) {
        CLOSINGS
    } else {
        return Vec::new();
    };
    table
        .iter()
        .filter(|surface| **surface != reading)
        .take(MAX_VARIANTS)
        .map(|surface| (*surface).to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_bracket_offers_other_openings_first() {
        let variants = variants("（");
        assert_eq!(
            variants.first().map(String::as_str),
            Some("「"),
            "全角の開き括弧を先に出す"
        );
        assert!(!variants.contains(&"（".to_string()), "自分自身は候補に入れない");
        assert!(
            variants.contains(&"(".to_string()),
            "半角の丸括弧も候補に含める"
        );
        // 半角は末尾側（全角を先に並べる）。
        let half = variants.iter().position(|s| s == "(").expect("半角が無い");
        let full = variants
            .iter()
            .position(|s| s == "「")
            .expect("全角が無い");
        assert!(full < half, "半角は全角より後ろに置く");
    }

    #[test]
    fn closing_bracket_offers_other_closings() {
        let variants = variants("）");
        assert_eq!(variants.first().map(String::as_str), Some("」"));
        assert!(variants.contains(&")".to_string()));
        assert!(!variants.contains(&"）".to_string()));
        assert!(!variants.contains(&"「".to_string()), "開き括弧は混ぜない");
    }

    #[test]
    fn bracket_pair_offers_other_pairs() {
        let variants = variants("（）");
        assert_eq!(variants.first().map(String::as_str), Some("「」"));
        assert!(variants.contains(&"()".to_string()));
        assert!(!variants.contains(&"（）".to_string()));
    }

    #[test]
    fn half_width_input_offers_full_width_brackets() {
        let variants = variants("(");
        assert_eq!(variants.first().map(String::as_str), Some("（"));
        assert!(variants.contains(&"「".to_string()));
        assert!(variants.contains(&"【".to_string()));
    }

    #[test]
    fn non_bracket_readings_have_no_variants() {
        assert!(variants("かっこ").is_empty());
        assert!(variants("あ").is_empty());
        assert!(variants("").is_empty());
        assert!(variants("（「").is_empty(), "3 文字以上は対象外");
    }

    #[test]
    fn variant_count_stays_within_the_candidate_limit() {
        assert!(variants("（").len() <= MAX_VARIANTS);
        assert!(variants("（").len() <= crate::lattice::MAX_CANDIDATES);
    }
}
