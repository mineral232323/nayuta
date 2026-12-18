//! 英字入力向けの軽量オフライン単語予測・簡易スペル補完（`EnglishWordPredictor`）。
//!
//! Android `EnglishWordPredictor.kt` の仕様を Rust に昇格させたもの
//! （`docs/rust-unification.md` §5.2）。 取り込む語彙は次の 4 系統:
//!
//! 1. 同梱の `data/en_common_words.txt`（Android の頻出英単語リスト）
//! 2. 同梱の `data/en_tech_words.txt`（PC / Linux / ソフトウェア / AI 用語）
//! 3. `dict/english.tsv` の 1 語表記（読み込み済みのとき）
//! 4. ユーザー追加語 `<data_dir>/en_words.txt`
//!
//! 検索は 2 段階:
//!
//! * **第 1 段階**: 先頭文字バケット内の前方一致（完全一致ボーナス + 長さペナルティ
//!   + セッション内採用ブースト）
//! * **第 2 段階**: 候補が足りず入力が 3 文字以上のとき、Damerau-Levenshtein 距離 1
//!   （置換・欠落・余分・隣接転置）による簡易スペル補完
//!
//! 大小文字パターンは引き継ぐ（`hel` → `hello`、`Hel` → `Hello`、`HEL` → `HELLO`、
//! `git` → `GitHub`）。 外部ライブラリ・ネットワーク通信は一切使わない。

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use crate::english::EnglishLexicon;

const BUNDLED_COMMON: &str = include_str!("../data/en_common_words.txt");
const BUNDLED_TECH: &str = include_str!("../data/en_tech_words.txt");

/// 1 語あたりの基本スコアの分子。
const BASE_SCORE: f32 = 10_000.0;
/// 頻度ランク 0 の語が発散しないためのオフセット。
const BASE_RANK_OFFSET: f32 = 20.0;
/// 完全一致（`the` に対する `the`）へのボーナス。
const EXACT_MATCH_BONUS: f32 = 5_000.0;
/// 補完 1 文字あたりの減点。
const LENGTH_PENALTY: f32 = 3.0;
/// スペル補完候補はプレフィックス一致より少し低い基準点で並べる。
const TYPO_SCORE_FACTOR: f32 = 0.7;
/// スペル補完を試す最小の入力長。
const MIN_TYPO_QUERY_LENGTH: usize = 3;
/// QWERTY 上で隣接するキーへの置換ミスへのボーナス。
const QWERTY_NEIGHBOR_BONUS: f32 = 80.0;
/// 同じ文字の押し込み・打ち漏らしへのボーナス。
const DUPLICATE_INSERTION_BONUS: f32 = 100.0;
/// 採用 1 回あたりの加点。
const ACCEPT_BOOST_PER_USE: f32 = 120.0;
/// 採用による加点の上限。
const ACCEPT_BOOST_MAX: f32 = 600.0;
/// 検索に受け付ける最大入力長。
const MAX_QUERY_LENGTH: usize = 32;
/// 辞書に載せる最大語長。
const MAX_WORD_LENGTH: usize = 32;

/// QWERTY の行（隣接判定用）。
const QWERTY_ROWS: [&str; 3] = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];

/// 辞書 1 語分。`text` は表示用の固有表記（`I` / `GitHub` 等）、`lower` は検索キー。
#[derive(Debug, Clone)]
struct Entry {
    text: String,
    lower: String,
    rank: usize,
}

/// スコア付き候補（並べ替えのためだけに使う）。
struct Scored {
    index: usize,
    score: f32,
}

/// 入力の大小文字パターン。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CasePattern {
    Lower,
    TitleCase,
    AllCaps,
}

impl CasePattern {
    /// 入力文字列からパターンを決める（2 文字以上の全大文字は `ALL CAPS`）。
    fn of(raw: &str) -> Self {
        let mut chars = raw.chars();
        let Some(first) = chars.next() else {
            return CasePattern::Lower;
        };
        let all_caps = raw.chars().count() >= 2
            && raw
                .chars()
                .all(|ch| !ch.is_alphabetic() || ch.is_uppercase());
        if all_caps {
            return CasePattern::AllCaps;
        }
        if first.is_uppercase() {
            CasePattern::TitleCase
        } else {
            CasePattern::Lower
        }
    }
}

/// 大小文字パターンを候補へ反映する。
fn apply_case_pattern(text: &str, pattern: CasePattern) -> String {
    match pattern {
        // ALL CAPS はすべて大文字化する。
        CasePattern::AllCaps => text.to_uppercase(),
        // Title Case は先頭だけ大文字化し、`GitHub` のような固有表記は残す。
        CasePattern::TitleCase => {
            let mut chars = text.chars();
            match chars.next() {
                Some(first) if first.is_lowercase() => {
                    first.to_uppercase().collect::<String>() + chars.as_str()
                }
                _ => text.to_string(),
            }
        }
        CasePattern::Lower => text.to_string(),
    }
}

/// 英単語の前方一致辞書 + 予測・スペル補完。
pub struct EnglishWordList {
    /// 登録順（＝頻度順）の全エントリ。
    entries: Vec<Entry>,
    /// 先頭文字ごとのエントリ添字（頻度順）。
    buckets: HashMap<char, Vec<usize>>,
    /// 小文字表記 → エントリ添字（重複防止と完全一致検索）。
    by_lower: HashMap<String, usize>,
    /// ユーザーが採用した回数（小文字キー）。セッション内のみの軽量学習。
    accepted: HashMap<String, u32>,
}

impl fmt::Debug for EnglishWordList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnglishWordList")
            .field("words", &self.entries.len())
            .finish()
    }
}

impl EnglishWordList {
    /// 同梱の頻出語 + 技術語、任意の [`EnglishLexicon`] 表記、任意のユーザーファイル
    /// （`<data_dir>/en_words.txt`）から組み立てる。
    pub fn build(lexicon: Option<&EnglishLexicon>, user_file: Option<&Path>) -> Self {
        let mut list = EnglishWordList::empty();
        // 読み込み順が頻度ランクと固有表記の優先順になる:
        // 頻出語（`the`, `Android`, `GitHub` 等の頻度順）→ 技術語 → english.tsv → ユーザー語。
        list.load_lines(BUNDLED_COMMON, false);
        list.load_lines(BUNDLED_TECH, false);
        if let Some(lex) = lexicon {
            for surface in lex.values() {
                list.insert(surface, false);
            }
        }
        if let Some(path) = user_file {
            if let Ok(text) = std::fs::read_to_string(path) {
                list.load_lines(&text, true);
            }
        }
        list
    }

    /// 生の単語列から組み立てる（単体テスト用）。
    pub fn from_words<I, S>(words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut list = EnglishWordList::empty();
        for word in words {
            list.insert(word.as_ref(), true);
        }
        list
    }

    fn empty() -> Self {
        EnglishWordList {
            entries: Vec::new(),
            buckets: HashMap::new(),
            by_lower: HashMap::new(),
            accepted: HashMap::new(),
        }
    }

    fn load_lines(&mut self, text: &str, overwrite: bool) {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            self.insert(trimmed, overwrite);
        }
    }

    fn insert(&mut self, raw: &str, overwrite: bool) {
        let text = raw.trim();
        if !is_suggestible(text) {
            return;
        }
        let lower = text.to_lowercase();
        if let Some(&index) = self.by_lower.get(&lower) {
            // 同じ小文字表記は、より頻度の高い（＝先に現れた）表記を残す。
            // ユーザー語だけは固有表記で上書きできる。
            if overwrite {
                self.entries[index].text = text.to_string();
            }
            return;
        }
        let rank = self.entries.len();
        let first = match lower.chars().next() {
            Some(first) => first,
            None => return,
        };
        self.by_lower.insert(lower.clone(), rank);
        self.buckets.entry(first).or_default().push(rank);
        self.entries.push(Entry {
            text: text.to_string(),
            lower,
            rank,
        });
    }

    /// 登録語数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 1 語も無いか。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 大小文字を無視した完全一致。固有表記を返す。
    pub fn lookup(&self, word: &str) -> Option<&str> {
        if word.is_empty() || !word.is_ascii() {
            return None;
        }
        let lower = word.to_lowercase();
        self.by_lower
            .get(&lower)
            .map(|&index| self.entries[index].text.as_str())
    }

    /// `prefix` で始まる語が 1 つでもあるか（大小文字を無視）。
    pub fn has_prefix(&self, prefix: &str) -> bool {
        if prefix.is_empty() || !prefix.is_ascii() {
            return false;
        }
        let lower = prefix.to_lowercase();
        let Some(first) = lower.chars().next() else {
            return false;
        };
        self.buckets.get(&first).is_some_and(|indices| {
            indices
                .iter()
                .any(|&index| self.entries[index].lower.starts_with(&lower))
        })
    }

    /// `prefix` に対する予測・補完候補を最大 `limit` 件返す。
    ///
    /// プレフィックス一致を常にスペル補完より前に置き、各段階の中ではスコア降順
    /// （同点は頻度順）に並べる。
    pub fn suggest(&self, prefix: &str, limit: usize) -> Vec<String> {
        if limit == 0 {
            return Vec::new();
        }
        let raw = prefix.trim();
        if raw.is_empty() || raw.chars().count() > MAX_QUERY_LENGTH {
            return Vec::new();
        }
        if !raw.chars().any(|ch| ch.is_ascii_alphabetic()) {
            return Vec::new();
        }

        let lower = raw.to_lowercase();
        let pattern = CasePattern::of(raw);
        let mut prefix_matches: Vec<Scored> = Vec::new();

        // 第 1 段階: 先頭文字バケット内の前方一致。
        if let Some(first) = lower.chars().next() {
            if let Some(indices) = self.buckets.get(&first) {
                for &index in indices {
                    let entry = &self.entries[index];
                    if !entry.lower.starts_with(&lower) {
                        continue;
                    }
                    let mut score = self.base_score(index) + self.accepted_boost(&entry.lower);
                    if entry.lower.len() == lower.len() {
                        score += EXACT_MATCH_BONUS;
                    } else {
                        score -= (entry.lower.len() - lower.len()) as f32 * LENGTH_PENALTY;
                    }
                    prefix_matches.push(Scored { index, score });
                }
            }
        }

        // 第 2 段階: 簡易スペル補完（距離 1）。
        let mut typo_matches: Vec<Scored> = Vec::new();
        if prefix_matches.len() < limit && lower.chars().count() >= MIN_TYPO_QUERY_LENGTH {
            for (index, entry) in self.entries.iter().enumerate() {
                if entry.lower == lower {
                    continue;
                }
                if entry.lower.len().abs_diff(lower.len()) > 1 {
                    continue;
                }
                if !is_edit_distance_one(&lower, &entry.lower) {
                    continue;
                }
                let mut score = self.base_score(index) * TYPO_SCORE_FACTOR
                    + self.accepted_boost(&entry.lower);
                score += typo_bonus(&lower, &entry.lower);
                typo_matches.push(Scored { index, score });
            }
        }

        if prefix_matches.is_empty() && typo_matches.is_empty() {
            return Vec::new();
        }
        // 安定ソート: 同点は頻度順（登録順）のまま。
        prefix_matches.sort_by(|a, b| b.score.total_cmp(&a.score));
        typo_matches.sort_by(|a, b| b.score.total_cmp(&a.score));

        let mut out = Vec::with_capacity(limit.min(prefix_matches.len() + typo_matches.len()));
        let mut seen: Vec<String> = Vec::with_capacity(limit);
        for item in prefix_matches.iter().chain(typo_matches.iter()) {
            let text = apply_case_pattern(&self.entries[item.index].text, pattern);
            if text.is_empty() || seen.contains(&text) {
                continue;
            }
            seen.push(text.clone());
            out.push(text);
            if out.len() >= limit {
                break;
            }
        }
        out
    }

    /// ユーザーが採用した語を加点する。辞書に無い語は辞書へ追加する。
    ///
    /// パスワード欄など候補を出さない入力欄では呼ばないこと。
    pub fn record_accepted(&mut self, word: &str) {
        let text = word.trim();
        if !is_suggestible(text) {
            return;
        }
        let lower = text.to_lowercase();
        *self.accepted.entry(lower.clone()).or_insert(0) += 1;
        if !self.by_lower.contains_key(&lower) {
            self.insert(text, true);
        }
    }

    /// 採用回数（テスト・デバッグ観測用）。
    pub fn accepted_count(&self, word: &str) -> u32 {
        self.accepted
            .get(&word.to_lowercase())
            .copied()
            .unwrap_or(0)
    }

    fn base_score(&self, index: usize) -> f32 {
        BASE_SCORE / (self.entries[index].rank as f32 + BASE_RANK_OFFSET)
    }

    fn accepted_boost(&self, lower: &str) -> f32 {
        match self.accepted.get(lower) {
            Some(&count) => (count as f32 * ACCEPT_BOOST_PER_USE).min(ACCEPT_BOOST_MAX),
            None => 0.0,
        }
    }
}

/// 辞書に載せてよい語か（英字・アポストロフィ・ハイフンだけの語）。
fn is_suggestible(text: &str) -> bool {
    if text.is_empty() || text.chars().count() > MAX_WORD_LENGTH {
        return false;
    }
    let mut has_letter = false;
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            has_letter = true;
        } else if !ch.is_ascii_digit() && ch != '\'' && ch != '-' {
            return false;
        }
    }
    has_letter
}

/// スペル補完候補への追加点。
///
/// * 置換誤りは QWERTY 上で隣接するキー同士なら打ち間違いの可能性が高い
/// * 文字の挿入・脱落は、余分な文字が直前と同じ（`helo` → `hello`）なら押し込み・連打
fn typo_bonus(query: &str, word: &str) -> f32 {
    let mut bonus = 0.0;
    if query.len() == word.len() {
        if let Some(index) = first_mismatch(query, word) {
            if is_single_substitution(query, word) {
                let a = query.as_bytes()[index] as char;
                let b = word.as_bytes()[index] as char;
                if is_qwerty_neighbor(a, b) {
                    bonus += QWERTY_NEIGHBOR_BONUS;
                }
            }
        }
    } else if is_duplicate_insertion(query, word) {
        bonus += DUPLICATE_INSERTION_BONUS;
    }
    bonus
}

fn first_mismatch(a: &str, b: &str) -> Option<usize> {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a.as_bytes()[i] != b.as_bytes()[i] {
            return Some(i);
        }
    }
    if a.len() != b.len() {
        Some(n)
    } else {
        None
    }
}

/// 同じ長さで、不一致がちょうど 1 文字か（＝置換）。転置は対象外。
fn is_single_substitution(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut mismatches = 0;
    for (x, y) in a.bytes().zip(b.bytes()) {
        if x != y {
            mismatches += 1;
            if mismatches > 1 {
                return false;
            }
        }
    }
    mismatches == 1
}

/// 長さ 1 違いで、長い側の余分な 1 文字が直前の文字と同じか。
fn is_duplicate_insertion(a: &str, b: &str) -> bool {
    if a.len().abs_diff(b.len()) != 1 {
        return false;
    }
    let (longer, shorter) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let longer = longer.as_bytes();
    let shorter = shorter.as_bytes();
    let mut i = 0;
    while i < shorter.len() && longer[i] == shorter[i] {
        i += 1;
    }
    i >= 1 && i < longer.len() && longer[i] == longer[i - 1]
}

/// QWERTY 配列上で `a` と `b` が隣接しているか（斜め隣も含む）。
pub fn is_qwerty_neighbor(a: char, b: char) -> bool {
    let lower_a = a.to_ascii_lowercase();
    let lower_b = b.to_ascii_lowercase();
    if lower_a == lower_b {
        return false;
    }
    let Some(pos_a) = qwerty_position(lower_a) else {
        return false;
    };
    let Some(pos_b) = qwerty_position(lower_b) else {
        return false;
    };
    pos_a.0.abs_diff(pos_b.0) <= 1 && pos_a.1.abs_diff(pos_b.1) <= 1
}

fn qwerty_position(ch: char) -> Option<(usize, usize)> {
    for (row, keys) in QWERTY_ROWS.iter().enumerate() {
        if let Some(column) = keys.chars().position(|key| key == ch) {
            return Some((row, column));
        }
    }
    None
}

/// Damerau-Levenshtein 距離がちょうど 1 かを、長さ比較だけで O(n) に判定する。
///
/// 対象は 1 文字置換・1 文字挿入・1 文字削除・隣接 2 文字の転置。
pub fn is_edit_distance_one(a: &str, b: &str) -> bool {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    if a.len() == b.len() {
        let mut i = 0;
        while i < a.len() && a[i] == b[i] {
            i += 1;
        }
        // 完全一致は距離 0。
        if i == a.len() {
            return false;
        }
        // 1 文字置換: 不一致がここだけか。
        if a[i + 1..] == b[i + 1..] {
            return true;
        }
        // 隣接転置: a[i] と b[i+1]、a[i+1] と b[i] が入れ替わり、以降は一致。
        if i + 1 < a.len() && a[i] == b[i + 1] && a[i + 1] == b[i] {
            return a[i + 2..] == b[i + 2..];
        }
        return false;
    }
    let (longer, shorter) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let mut i = 0;
    while i < shorter.len() && longer[i] == shorter[i] {
        i += 1;
    }
    // longer[i] を飛ばして残りが完全一致すれば、1 文字挿入／削除。
    while i < shorter.len() {
        if longer[i + 1] != shorter[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn predictor(words: &[&str]) -> EnglishWordList {
        EnglishWordList::from_words(words)
    }

    #[test]
    fn bundled_wordlist_covers_common_and_tech_terms() {
        let list = EnglishWordList::build(None, None);
        assert!(list.len() > 4_000, "expected >4000 words, got {}", list.len());
        for word in [
            "hello", "world", "rust", "cmake", "linux", "git", "github", "python", "docker",
            "cargo", "http", "json", "yaml", "sudo", "fcitx5", "ibus", "onnx", "bert",
        ] {
            assert!(list.lookup(word).is_some(), "missing {word}");
        }
        assert!(list.has_prefix("cmak"));
        assert!(list.has_prefix("fcit"));
        assert!(!list.has_prefix("zzzzxq"));
    }

    #[test]
    fn user_file_extends_and_overrides_canonical_spelling() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("en_words.txt");
        std::fs::write(&path, "# custom\nNayutaDesktop\nmytool\n").unwrap();

        let list = EnglishWordList::build(None, Some(&path));
        assert_eq!(list.lookup("nayutadesktop"), Some("NayutaDesktop"));
        assert_eq!(list.lookup("mytool"), Some("mytool"));
    }

    #[test]
    fn prefix_matches_rank_before_typo_matches() {
        let list = predictor(&["the", "hello", "help", "helm", "teh"]);
        let out = list.suggest("hel", 5);
        assert!(out.iter().any(|w| w == "hello"));
        assert!(out.iter().any(|w| w == "help"));
        // 前方一致が先頭に並ぶ。
        assert!(out[0].starts_with("hel"));
        assert!(list.suggest("hel", 0).is_empty());
        assert!(list.suggest("", 5).is_empty());
        assert!(list.suggest("123", 5).is_empty());
    }

    #[test]
    fn exact_match_comes_first() {
        let list = predictor(&["the", "theater", "theme"]);
        assert_eq!(list.suggest("the", 3)[0], "the");
    }

    #[test]
    fn case_patterns_are_inherited() {
        let list = predictor(&["hello", "GitHub", "api"]);
        assert_eq!(list.suggest("hel", 1), vec!["hello".to_string()]);
        assert_eq!(list.suggest("Hel", 1), vec!["Hello".to_string()]);
        assert_eq!(list.suggest("HEL", 1), vec!["HELLO".to_string()]);
        assert_eq!(list.suggest("git", 1), vec!["GitHub".to_string()]);
    }

    #[test]
    fn spelling_completion_covers_substitution_insertion_deletion_and_transposition() {
        let list = predictor(&["the", "hello", "world", "format"]);
        // 置換（`tge` → `the`）
        assert!(list.suggest("tge", 5).contains(&"the".to_string()));
        // 余分（`helllo` は 6 文字: `hello` との距離 1）
        assert!(list.suggest("helllo", 5).contains(&"hello".to_string()));
        // 欠落（`helo` → `hello`）
        assert!(list.suggest("helo", 5).contains(&"hello".to_string()));
        // 隣接転置（`wrold` → `world`）
        assert!(list.suggest("wrold", 5).contains(&"world".to_string()));
    }

    #[test]
    fn edit_distance_one_matches_damerau_levenshtein() {
        assert!(is_edit_distance_one("the", "tge"));
        assert!(is_edit_distance_one("hello", "helo"));
        assert!(is_edit_distance_one("hello", "helllo"));
        assert!(is_edit_distance_one("world", "wrold"));
        assert!(!is_edit_distance_one("hello", "hello"));
        assert!(is_edit_distance_one("hello", "hallo"));
        assert!(!is_edit_distance_one("hello", "hellOO"));
        assert!(!is_edit_distance_one("abc", "xyz"));
        assert!(!is_edit_distance_one("a", "abc"));
    }

    #[test]
    fn qwerty_neighbours_are_detected() {
        assert!(is_qwerty_neighbor('a', 's'));
        assert!(is_qwerty_neighbor('q', 'a'));
        assert!(is_qwerty_neighbor('G', 'f'));
        assert!(!is_qwerty_neighbor('a', 'a'));
        assert!(!is_qwerty_neighbor('a', 'p'));
        assert!(!is_qwerty_neighbor('あ', 'い'));
    }

    #[test]
    fn record_accepted_boosts_and_learns_new_words() {
        let mut list = predictor(&["hello", "help"]);
        assert_eq!(list.accepted_count("hello"), 0);
        for _ in 0..3 {
            list.record_accepted("hello");
        }
        assert_eq!(list.accepted_count("hello"), 3);
        assert_eq!(list.suggest("hel", 1)[0], "hello");

        // 辞書に無い語は追加され、次回から候補になる。
        list.record_accepted("NayutaIme");
        assert_eq!(list.lookup("nayutaime"), Some("NayutaIme"));
        assert!(list
            .suggest("Nayu", 3)
            .iter()
            .any(|w| w == "NayutaIme"));
        // 記号入り・長すぎる語は対象外。
        list.record_accepted("a b");
        list.record_accepted("");
        assert!(list.lookup("a b").is_none());
    }

    #[test]
    fn limit_zero_and_long_queries_return_nothing() {
        let list = predictor(&["hello"]);
        assert!(list.suggest("hello", 0).is_empty());
        let long = "a".repeat(MAX_QUERY_LENGTH + 1);
        assert!(list.suggest(&long, 3).is_empty());
    }
}
