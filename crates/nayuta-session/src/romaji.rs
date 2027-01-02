//! Romaji → hiragana state machine.
//!
//! A faithful port of `nayuta-linux/src/fcitx5/romaji.cpp`: pending romaji is converted to kana
//! greedily from the front, so the behaviour (including the `n` / `nn` / sokuon corners) is
//! identical to the fcitx5 frontend.
//!
//! Rules, in order:
//! 1. `n'` → ん
//! 2. `n` + consonant (not a vowel, not `y`) → ん; `nn` + (vowel | `y`) → ん followed by the
//!    rest of the syllable (`konnichiha` → こんにちは); bare `nn` waits for the next character.
//! 3. Doubled sokuon consonants (`kk`, `tt`, ...) → っ. `n x l y w` are excluded.
//! 4. Longest match (up to 4 chars) in the kana table.
//! 5. Still a prefix of a table entry → wait for more input.
//! 6. Otherwise the character cannot start any romaji sequence → pass one character through.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

/// Whether `c` is a character the romaji machine consumes (ASCII lowercase or a symbol key).
pub fn is_romaji_char(c: char) -> bool {
    if c.is_ascii_lowercase() {
        return true;
    }
    matches!(c, '\'' | '-' | '.' | ',' | '?' | '!' | '[' | ']' | '(' | ')' | '/' | '~')
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'i' | 'u' | 'e' | 'o')
}

/// 代替ひらがな候補として許容する文字か（ひらがな U+3041..=U+3096 または長音符「ー」）。
fn is_hiragana(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー'
}

/// Consonants that can produce っ when doubled. `n`, `x`, `l` have other roles; `y`/`w` doubling
/// (`yy`, `ww`) is not a sokuon.
fn is_sokuon_consonant(c: char) -> bool {
    if !c.is_ascii_lowercase() || is_vowel(c) {
        return false;
    }
    !matches!(c, 'n' | 'x' | 'l' | 'y' | 'w')
}

/// The kana table (maximum key length: 4).
fn kana_table() -> &'static HashMap<&'static str, &'static str> {
    static TABLE: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
        HashMap::from([
            // Vowels
            ("a", "あ"), ("i", "い"), ("u", "う"), ("e", "え"), ("o", "お"),
            // Symbols
            ("-", "ー"), (".", "。"), (",", "、"), ("?", "？"), ("!", "！"),
            ("[", "「"), ("]", "」"), ("(", "（"), (")", "）"), ("/", "・"), ("~", "〜"),
            // Vim-style arrows
            ("zh", "←"), ("zj", "↓"), ("zk", "↑"), ("zl", "→"),
            // か行 / が行
            ("ka", "か"), ("ki", "き"), ("ku", "く"), ("ke", "け"), ("ko", "こ"),
            ("ga", "が"), ("gi", "ぎ"), ("gu", "ぐ"), ("ge", "げ"), ("go", "ご"),
            // くぁ / ぐぁ
            ("kwa", "くぁ"), ("kwi", "くぃ"), ("kwe", "くぇ"), ("kwo", "くぉ"),
            ("gwa", "ぐぁ"), ("gwi", "ぐぃ"), ("gwe", "ぐぇ"), ("gwo", "ぐぉ"),
            // さ行 / ざ行
            ("sa", "さ"), ("si", "し"), ("shi", "し"), ("su", "す"), ("se", "せ"), ("so", "そ"),
            ("za", "ざ"), ("zi", "じ"), ("ji", "じ"), ("zu", "ず"), ("ze", "ぜ"), ("zo", "ぞ"),
            ("zya", "じゃ"), ("zyu", "じゅ"), ("zyo", "じょ"), ("zye", "じぇ"),
            // c 行 (MS-IME / Google 日本語入力 / Mozc 互換)
            ("ca", "か"), ("ci", "し"), ("cu", "く"), ("ce", "せ"), ("co", "こ"),
            // た行 / だ行
            ("ta", "た"), ("ti", "ち"), ("chi", "ち"), ("tu", "つ"), ("tsu", "つ"),
            ("te", "て"), ("to", "と"),
            ("da", "だ"), ("di", "ぢ"), ("du", "づ"), ("de", "で"), ("do", "ど"),
            // な行
            ("na", "な"), ("ni", "に"), ("nu", "ぬ"), ("ne", "ね"), ("no", "の"),
            // は行
            ("ha", "は"), ("hi", "ひ"), ("hu", "ふ"), ("fu", "ふ"), ("he", "へ"), ("ho", "ほ"),
            ("fa", "ふぁ"), ("fi", "ふぃ"), ("fe", "ふぇ"), ("fo", "ふぉ"),
            // ば行 / ぱ行
            ("ba", "ば"), ("bi", "び"), ("bu", "ぶ"), ("be", "べ"), ("bo", "ぼ"),
            ("pa", "ぱ"), ("pi", "ぴ"), ("pu", "ぷ"), ("pe", "ぺ"), ("po", "ぽ"),
            // ま行 / や行 / ら行 / わ行
            ("ma", "ま"), ("mi", "み"), ("mu", "む"), ("me", "め"), ("mo", "も"),
            ("ya", "や"), ("yu", "ゆ"), ("yo", "よ"), ("ye", "いぇ"),
            ("ra", "ら"), ("ri", "り"), ("ru", "る"), ("re", "れ"), ("ro", "ろ"),
            ("wa", "わ"), ("wi", "うぃ"), ("we", "うぇ"), ("wo", "を"),
            ("va", "ゔぁ"), ("vi", "ゔぃ"), ("vu", "ゔ"), ("ve", "ゔぇ"), ("vo", "ゔぉ"),
            // 小書き (x / l)
            ("xa", "ぁ"), ("xi", "ぃ"), ("xu", "ぅ"), ("xe", "ぇ"), ("xo", "ぉ"),
            ("la", "ぁ"), ("li", "ぃ"), ("lu", "ぅ"), ("le", "ぇ"), ("lo", "ぉ"),
            ("xya", "ゃ"), ("xyu", "ゅ"), ("xyo", "ょ"),
            ("lya", "ゃ"), ("lyu", "ゅ"), ("lyo", "ょ"),
            ("xwa", "ゎ"), ("lwa", "ゎ"), ("xka", "ゕ"), ("lka", "ゕ"),
            ("xke", "ゖ"), ("lke", "ゖ"),
            ("xtu", "っ"), ("xtsu", "っ"), ("ltu", "っ"), ("ltsu", "っ"),
            // 拗音
            ("kya", "きゃ"), ("kyu", "きゅ"), ("kyo", "きょ"), ("kye", "きぇ"), ("kyi", "きぃ"),
            ("gya", "ぎゃ"), ("gyu", "ぎゅ"), ("gyo", "ぎょ"), ("gye", "ぎぇ"), ("gyi", "ぎぃ"),
            ("sha", "しゃ"), ("shu", "しゅ"), ("sho", "しょ"), ("she", "しぇ"),
            ("sya", "しゃ"), ("syu", "しゅ"), ("syo", "しょ"), ("sye", "しぇ"),
            ("ja", "じゃ"), ("ju", "じゅ"), ("jo", "じょ"), ("je", "じぇ"),
            ("jya", "じゃ"), ("jyu", "じゅ"), ("jyo", "じょ"), ("jye", "じぇ"),
            ("cha", "ちゃ"), ("chu", "ちゅ"), ("cho", "ちょ"), ("che", "ちぇ"),
            ("cya", "ちゃ"), ("cyu", "ちゅ"), ("cyo", "ちょ"), ("cye", "ちぇ"),
            ("tya", "ちゃ"), ("tyu", "ちゅ"), ("tyo", "ちょ"), ("tye", "ちぇ"),
            ("dya", "ぢゃ"), ("dyu", "ぢゅ"), ("dyo", "ぢょ"),
            ("nya", "にゃ"), ("nyu", "にゅ"), ("nyo", "にょ"), ("nye", "にぇ"), ("nyi", "にぃ"),
            ("hya", "ひゃ"), ("hyu", "ひゅ"), ("hyo", "ひょ"), ("hye", "ひぇ"),
            ("bya", "びゃ"), ("byu", "びゅ"), ("byo", "びょ"), ("bye", "びぇ"),
            ("pya", "ぴゃ"), ("pyu", "ぴゅ"), ("pyo", "ぴょ"), ("pye", "ぴぇ"),
            ("mya", "みゃ"), ("myu", "みゅ"), ("myo", "みょ"), ("mye", "みぇ"),
            ("rya", "りゃ"), ("ryu", "りゅ"), ("ryo", "りょ"), ("rye", "りぇ"),
            // つぁ行 / すぃ / ずぃ / うぁ行 / ゐ / ゑ / てゃ行 / でゃ行
            ("tsa", "つぁ"), ("tsi", "つぃ"), ("tse", "つぇ"), ("tso", "つぉ"),
            ("swi", "すぃ"), ("zwi", "ずぃ"),
            ("wha", "うぁ"), ("whi", "うぃ"), ("whe", "うぇ"), ("who", "うぉ"),
            ("wyi", "ゐ"), ("wye", "ゑ"),
            ("tha", "てゃ"), ("thi", "てぃ"), ("thu", "てゅ"), ("the", "てぇ"), ("tho", "てょ"),
            ("dha", "でゃ"), ("dhi", "でぃ"), ("dhu", "でゅ"), ("dhe", "でぇ"), ("dho", "でょ"),
            // tch (matcha)
            ("tcha", "っちゃ"), ("tchi", "っち"), ("tchu", "っちゅ"),
            ("tche", "っちぇ"), ("tcho", "っちょ"),
        ])
    });
    &TABLE
}

/// Every prefix of a table key (plus the special `n` forms), used to detect "still typing".
fn prefix_set() -> &'static HashSet<&'static str> {
    static PREFIXES: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
        let mut set: HashSet<&'static str> = HashSet::from(["n", "nn", "n'"]);
        for key in kana_table().keys() {
            for len in 1..=key.len() {
                set.insert(&key[..len]);
            }
        }
        set
    });
    &PREFIXES
}

fn is_table_prefix(s: &str) -> bool {
    prefix_set().contains(s)
}

fn is_reabsorbable_prefix(s: &str) -> bool {
    // Only strict romaji prefixes that could have leaked into `reading` (not complete single-char
    // entries like `"a"`, and not `"nn"` which renders as `"ん"`).
    s != "nn" && is_table_prefix(s) && !kana_table().contains_key(s)
}

/// Pending (unconverted) romaji buffer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RomajiState {
    pending: String,
    /// `pending` の各文字に対応するタッチ代替キー候補（`(代替キー, 加算ペナルティ)` の列）。
    /// `pending` は ASCII のみで構成されるため、バイト長と文字数・エントリ数が常に一致する。
    pending_alts: Vec<Vec<(char, i32)>>,
}

/// ローマ字 1 音節確定時に得られる代替ひらがな候補。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomajiSoftAlt {
    /// 主出力かな内の開始文字位置（char 添字、0 始まり）。
    pub start: usize,
    /// 主出力かな内の終了文字位置（排他、char 添字）。
    pub end: usize,
    /// 代替ひらがな文字列。
    pub alt: String,
    /// 加算ペナルティ（Mozc コスト単位、正の値）。
    pub penalty: i32,
}

/// [`RomajiState::input_with_alts`] の出力。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RomajiOutput {
    pub kana: String,
    pub alts: Vec<RomajiSoftAlt>,
}

impl RomajiState {
    /// Empty buffer.
    pub fn new() -> Self {
        RomajiState::default()
    }

    /// Discards the pending buffer.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.pending_alts.clear();
    }

    /// Feeds one input character and returns the kana produced by it.
    ///
    /// Characters that cannot start a romaji sequence are returned unchanged so typing never
    /// stalls.
    pub fn input(&mut self, c: char) -> String {
        if !is_romaji_char(c) {
            return c.to_string();
        }
        self.pending.push(c);
        self.pending_alts.push(Vec::new());
        self.consume()
    }

    /// [`input`](Self::input) にタッチ代替キー候補を添える拡張版。
    ///
    /// `alts` はこのキー入力に対する代替キーと加算ペナルティの列。未確定のローマ字（`pending`）に
    /// 沿って追跡され、かなが出力されるステップで、消費した文字の 1 文字だけを代替キーへ差し替えた
    /// 場合の代替ひらがなを [`RomajiSoftAlt`] として返す。ローマ字以外の文字はバッファを汚さず
    /// そのまま返す。
    pub fn input_with_alts(&mut self, c: char, alts: &[(char, i32)]) -> RomajiOutput {
        if !is_romaji_char(c) {
            return RomajiOutput {
                kana: c.to_string(),
                alts: Vec::new(),
            };
        }
        self.pending.push(c);
        self.pending_alts.push(alts.to_vec());
        let (kana, candidates) = self.consume_inner(true);
        // (start, end, alt) の重複は最小ペナルティだけを残す。
        let mut best: HashMap<(usize, usize, String), i32> = HashMap::new();
        for cand in candidates {
            let key = (cand.start, cand.end, cand.alt.clone());
            best.entry(key)
                .and_modify(|p| *p = (*p).min(cand.penalty))
                .or_insert(cand.penalty);
        }
        let mut alts: Vec<RomajiSoftAlt> = best
            .into_iter()
            .map(|((start, end, alt), penalty)| RomajiSoftAlt {
                start,
                end,
                alt,
                penalty,
            })
            .collect();
        // ペナルティ昇順（同点は位置・文字列順で決定的）に並べ、1 回の入力あたり最大 3 件に絞る。
        alts.sort_by(|a, b| {
            a.penalty
                .cmp(&b.penalty)
                .then_with(|| a.start.cmp(&b.start))
                .then_with(|| a.end.cmp(&b.end))
                .then_with(|| a.alt.cmp(&b.alt))
        });
        alts.truncate(3);
        RomajiOutput { kana, alts }
    }

    fn consume(&mut self) -> String {
        self.consume_inner(false).0
    }

    /// `collect_alts` が真のときだけ、各ステップで消費した文字の代替キー候補から代替ひらがなを
    /// 収集する（[`input_with_alts`](Self::input_with_alts) 用）。偽のときは従来の `consume`
    /// とまったく同じ出力を返す。
    fn consume_inner(&mut self, collect_alts: bool) -> (String, Vec<RomajiSoftAlt>) {
        let mut out = String::new();
        let mut alts = Vec::new();
        loop {
            if self.pending.is_empty() {
                break;
            }

            // 1. "n'" is ん
            if self.pending.len() >= 2 && self.pending.starts_with("n'") {
                self.emit_step(2, "ん", &mut out, &mut alts, collect_alts);
                continue;
            }

            // 2. "n" handling (standard Japanese IME: "nn" immediately emits ん and consumes both)
            if self.pending.starts_with('n') && self.pending.len() >= 2 {
                let next = self.pending.as_bytes()[1] as char;
                if next == 'n' {
                    self.emit_step(2, "ん", &mut out, &mut alts, collect_alts);
                    continue;
                }
                if !is_vowel(next) && next != 'y' {
                    // ん + consonant (shinbun: n b)
                    self.emit_step(1, "ん", &mut out, &mut alts, collect_alts);
                    continue;
                }
                // "na" / "nya" ... fall through to the table
            }

            // 3. Sokuon: a doubled consonant becomes っ (consume one char, keep the syllable)
            if self.pending.len() >= 2 {
                let bytes = self.pending.as_bytes();
                if bytes[0] == bytes[1] && is_sokuon_consonant(bytes[0] as char) {
                    self.emit_step(1, "っ", &mut out, &mut alts, collect_alts);
                    continue;
                }
            }

            // 4. Longest table match (at most 4 characters)
            let limit = self.pending.len().min(4);
            let mut matched = 0;
            for len in (1..=limit).rev() {
                if let Some(kana) = kana_table().get(&self.pending[..len]) {
                    self.emit_step(len, kana, &mut out, &mut alts, collect_alts);
                    matched = len;
                    break;
                }
            }
            if matched != 0 {
                continue;
            }

            // 5. Still a prefix of a table entry: wait for more input
            if is_table_prefix(&self.pending) {
                break;
            }

            // 6. Not a romaji sequence: pass the first character through
            let first = self.pending.as_bytes()[0] as char;
            self.emit_step(1, &first.to_string(), &mut out, &mut alts, collect_alts);
        }
        (out, alts)
    }

    /// `consume` の 1 ステップ分: 先頭の `drained` バイト（ASCII なので文字数と一致）を消費し、
    /// `emitted` を出力へ追加する。
    ///
    /// `collect_alts` のときは、消費した文字群の代替キーを 1 文字だけ差し替えた raw 列を作り
    /// （差し替え対象は ASCII 小文字のみ）、一時 [`RomajiState`] に流して得られるかなが
    /// pending 空・非空・すべてひらがな・主出力と異なる場合だけ [`RomajiSoftAlt`] として集める。
    /// `start`/`end` はこの呼び出しの主出力かな内での位置（char 添字）。
    fn emit_step(
        &mut self,
        drained: usize,
        emitted: &str,
        out: &mut String,
        alts: &mut Vec<RomajiSoftAlt>,
        collect_alts: bool,
    ) {
        if !collect_alts {
            self.pending.drain(..drained);
            self.pending_alts.drain(..drained);
            out.push_str(emitted);
            return;
        }
        let start = out.chars().count();
        let drained_chars: Vec<char> = self.pending[..drained].chars().collect();
        let drained_alts: Vec<Vec<(char, i32)>> = self.pending_alts.drain(..drained).collect();
        self.pending.drain(..drained);
        out.push_str(emitted);
        let end = start + emitted.chars().count();
        // ひらがな（長音符含む）を出すステップだけが対象。ASCII のパススルーなどは除外する。
        if !emitted.chars().all(is_hiragana) {
            return;
        }
        if !drained_alts.iter().any(|entries| !entries.is_empty()) {
            return;
        }
        for (i, entries) in drained_alts.iter().enumerate() {
            if !drained_chars[i].is_ascii_lowercase() {
                continue;
            }
            for &(alt_ch, penalty) in entries {
                let mut raw_chars = drained_chars.clone();
                raw_chars[i] = alt_ch;
                let raw: String = raw_chars.into_iter().collect();
                let mut temp = RomajiState::new();
                let mut alt_kana = String::new();
                for ch in raw.chars() {
                    alt_kana.push_str(&temp.input(ch));
                }
                if !temp.is_empty() || alt_kana.is_empty() {
                    continue;
                }
                if !alt_kana.chars().all(is_hiragana) || alt_kana == emitted {
                    continue;
                }
                alts.push(RomajiSoftAlt {
                    start,
                    end,
                    alt: alt_kana,
                    penalty,
                });
            }
        }
    }

    /// Text to display for the pending buffer.
    ///
    /// A single `"n"` stays visible as `"n"` while waiting for a vowel/`y`/`n`; only `"nn"`
    /// renders as `"ん"`.
    pub fn pending_display(&self) -> String {
        if self.pending == "nn" {
            return "ん".to_string();
        }
        self.pending.clone()
    }

    /// Commits a trailing `"n"` / `"nn"` to ん and clears the buffer.
    pub fn flush(&mut self) -> String {
        let out = if self.pending == "n" || self.pending == "nn" {
            "ん".to_string()
        } else {
            String::new()
        };
        self.pending.clear();
        self.pending_alts.clear();
        out
    }

    /// Removes the pending buffer and returns it verbatim.
    pub fn take_pending(&mut self) -> String {
        self.pending_alts.clear();
        std::mem::take(&mut self.pending)
    }

    /// Deletes one visible unit of the pending buffer.
    ///
    /// `"nn"` is displayed as `"ん"` (one visible unit) and therefore disappears in one press.
    pub fn backspace(&mut self) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        if self.pending == "nn" {
            self.pending.clear();
            self.pending_alts.clear();
            return true;
        }
        self.pending.pop();
        self.pending_alts.pop();
        true
    }

    /// When the pending buffer is empty (for instance right after Backspace deleted an unintended
    /// consonant), pulls back the longest trailing ASCII romaji prefix stranded in `reading` so
    /// subsequent keystrokes combine with it naturally (`"たいp"` + `'i'` → `"たいぴ"`).
    pub fn reabsorb_suffix(&mut self, reading: &mut String) {
        if !self.pending.is_empty() || reading.is_empty() {
            return;
        }
        let bytes = reading.as_bytes();
        let mut ascii_start = bytes.len();
        while ascii_start > 0 && bytes[ascii_start - 1].is_ascii_lowercase() {
            ascii_start -= 1;
        }
        let ascii_tail = &reading[ascii_start..];
        if ascii_tail.is_empty() {
            return;
        }
        // Maximum table key length is 4, so the longest strict prefix is 3 chars (`tch`, `lts`, …).
        let max_len = ascii_tail.len().min(3);
        for len in (1..=max_len).rev() {
            let candidate = &ascii_tail[ascii_tail.len() - len..];
            if is_reabsorbable_prefix(candidate) {
                self.pending.push_str(candidate);
                // 取り込んだ文字には代替キー情報が無いので、空エントリで長さを合わせる。
                let synced_len = self.pending_alts.len() + candidate.len();
                self.pending_alts.resize(synced_len, Vec::new());
                reading.truncate(reading.len() - len);
                return;
            }
        }
    }

    /// The raw pending romaji.
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Whether there is no pending romaji.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Whether explicit conversion (`Space` / `Henkan`) can flush pending romaji cleanly.
    pub fn is_ready_to_convert(&self) -> bool {
        self.pending.is_empty() || self.pending == "n" || self.pending == "nn"
    }

    /// Whether automatic live conversion should fire.
    ///
    /// Unlike explicit `Space` conversion, a bare `"n"` stays composing so pausing mid-syllable
    /// (e.g. before typing `na`/`ni`) does not turn `"n"` into `"ん"`.
    pub fn is_ready_to_live_convert(&self) -> bool {
        self.pending.is_empty() || self.pending == "nn"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type_str(input: &str) -> (String, RomajiState) {
        let mut state = RomajiState::new();
        let mut out = String::new();
        for c in input.chars() {
            out.push_str(&state.input(c));
        }
        (out, state)
    }

    fn converted(input: &str) -> String {
        let (mut out, mut state) = type_str(input);
        out.push_str(&state.flush());
        out
    }

    #[test]
    fn basic_syllables() {
        assert_eq!(converted("ka"), "か");
        assert_eq!(converted("konnnichiha"), "こんにちは");
        assert_eq!(converted("nihongo"), "にほんご");
        assert_eq!(converted("kitte"), "きって");
        assert_eq!(converted("gakkou"), "がっこう");
    }

    #[test]
    fn apostrophe_n_is_n() {
        assert_eq!(converted("n'a"), "んあ");
        let (out, state) = type_str("n'");
        assert_eq!(out, "ん");
        assert!(state.is_empty());
    }

    #[test]
    fn bare_n_waits_for_the_next_character() {
        let (out, state) = type_str("n");
        assert_eq!(out, "");
        assert_eq!(state.pending_display(), "n");
        assert_eq!(state.pending(), "n");
        assert!(state.is_ready_to_convert());
        assert!(!state.is_ready_to_live_convert());

        let (out, state) = type_str("nn");
        assert_eq!(out, "ん");
        assert!(state.is_empty());
        assert!(state.is_ready_to_convert());
        assert!(state.is_ready_to_live_convert());
    }

    #[test]
    fn nn_immediately_emits_moraic_n_before_vowels_and_y() {
        // Standard Japanese IME rule: "nn" consumes both n's so ん + vowel/y works naturally.
        assert_eq!(converted("isshuukannijou"), "いっしゅうかんいじょう");
        assert_eq!(converted("gennin"), "げんいん");
        assert_eq!(converted("tanni"), "たんい");
        assert_eq!(converted("honnyaku"), "ほんやく");
        assert_eq!(converted("nna"), "んあ");
        assert_eq!(converted("nnya"), "んや");
        assert_eq!(converted("konnnichiha"), "こんにちは");
    }

    #[test]
    fn nn_followed_by_a_consonant_is_a_single_n() {
        assert_eq!(converted("nnka"), "んか");
        assert_eq!(converted("shinbun"), "しんぶん");
    }

    #[test]
    fn n_plus_consonant_is_n() {
        assert_eq!(converted("kanji"), "かんじ");
        assert_eq!(converted("tenki"), "てんき");
        assert_eq!(converted("nya"), "にゃ");
        assert_eq!(converted("nyan"), "にゃん");
    }

    #[test]
    fn sokuon_doubles() {
        assert_eq!(converted("kko"), "っこ");
        assert_eq!(converted("sshi"), "っし");
        assert_eq!(converted("ttsu"), "っつ");
        // y / w / n / x / l never produce っ by doubling
        assert_eq!(converted("yya"), "yや");
        assert_eq!(converted("wwa"), "wわ");
        assert_eq!(converted("xxa"), "xぁ");
    }

    #[test]
    fn tch_series_is_a_table_entry() {
        assert_eq!(converted("matcha"), "まっちゃ");
        assert_eq!(converted("tchi"), "っち");
        assert_eq!(converted("tcho"), "っちょ");
        // "tc" alone cannot become a match, but "tch" is a prefix
        let (out, state) = type_str("tch");
        assert_eq!(out, "");
        assert_eq!(state.pending(), "tch");
    }

    #[test]
    fn c_row_matches_a_general_japanese_ime() {
        assert_eq!(converted("ca"), "か");
        assert_eq!(converted("ci"), "し");
        assert_eq!(converted("cu"), "く");
        assert_eq!(converted("ce"), "せ");
        assert_eq!(converted("co"), "こ");
        // A lone "c" still waits as the prefix of cha / cya.
        let (out, state) = type_str("c");
        assert_eq!(out, "");
        assert_eq!(state.pending(), "c");
        // Doubling "c" is a sokuon, and the c row completes the syllable after it.
        assert_eq!(converted("cco"), "っこ");
        assert_eq!(converted("ccha"), "っちゃ");
        // The existing cha / cya rows keep winning over the new c row.
        assert_eq!(converted("cha"), "ちゃ");
        assert_eq!(converted("cya"), "ちゃ");
        assert_eq!(converted("chotto"), "ちょっと");
    }

    #[test]
    fn vim_arrow_symbols() {
        assert_eq!(converted("zh"), "←");
        assert_eq!(converted("zj"), "↓");
        assert_eq!(converted("zk"), "↑");
        assert_eq!(converted("zl"), "→");
    }

    #[test]
    fn symbol_keys() {
        assert_eq!(converted("-.,?!"), "ー。、？！");
        assert_eq!(converted("[]/~"), "「」・〜");
        assert_eq!(converted("()"), "（）");
    }

    #[test]
    fn small_kana_and_loanwords() {
        assert_eq!(converted("xya"), "ゃ");
        assert_eq!(converted("ltu"), "っ");
        assert_eq!(converted("fa"), "ふぁ");
        assert_eq!(converted("vu"), "ゔ");
        assert_eq!(converted("thi"), "てぃ");
        assert_eq!(converted("wha"), "うぁ");
        assert_eq!(converted("wi"), "うぃ");
        assert_eq!(converted("we"), "うぇ");
        assert_eq!(converted("wyi"), "ゐ");
        assert_eq!(converted("wye"), "ゑ");
    }

    #[test]
    fn backspace_removes_one_visible_unit() {
        let mut state = RomajiState::new();
        state.input('n');
        assert!(state.backspace());
        assert!(state.is_empty());

        let mut state = RomajiState::new();
        assert_eq!(state.input('n'), "");
        assert_eq!(state.input('n'), "ん");
        assert!(state.is_empty());

        let mut state = RomajiState::new();
        state.input('k');
        state.input('y');
        assert_eq!(state.pending(), "ky");
        assert!(state.backspace());
        assert_eq!(state.pending(), "k");
        assert!(state.backspace());
        assert!(!state.backspace());
    }

    #[test]
    fn flush_commits_a_trailing_n() {
        let mut state = RomajiState::new();
        state.input('k');
        state.input('a');
        state.input('n');
        assert_eq!(state.flush(), "ん");
        assert!(state.is_empty());
        assert_eq!(state.flush(), "");
    }

    #[test]
    fn invalid_sequences_pass_through_one_character_at_a_time() {
        let (out, state) = type_str("q");
        assert_eq!(out, "q");
        assert!(state.is_empty());

        // Uppercase and digits are not romaji characters.
        assert_eq!(RomajiState::new().input('A'), "A");
        assert_eq!(RomajiState::new().input('5'), "5");
    }

    #[test]
    fn pending_display_and_take_pending() {
        let mut state = RomajiState::new();
        state.input('k');
        assert_eq!(state.pending_display(), "k");
        assert_eq!(state.take_pending(), "k");
        assert!(state.is_empty());
    }

    // --- input_with_alts（タッチ代替キー候補の追跡と代替ひらがなの出力） ---

    #[test]
    fn soft_alt_single_syllable() {
        // k + e(alt: o, 900) → 主「け」、代替「こ」(0..1, 900)
        let mut state = RomajiState::new();
        let out = state.input_with_alts('k', &[]);
        assert_eq!(out.kana, "");
        assert!(out.alts.is_empty());

        let out = state.input_with_alts('e', &[('o', 900)]);
        assert_eq!(out.kana, "け");
        assert_eq!(
            out.alts,
            vec![RomajiSoftAlt {
                start: 0,
                end: 1,
                alt: "こ".to_string(),
                penalty: 900,
            }]
        );
    }

    #[test]
    fn soft_alt_tracks_earlier_keystroke() {
        // s(alt: d, 800) + a → 主「さ」、代替「だ」(0..1, 800)
        let mut state = RomajiState::new();
        let out = state.input_with_alts('s', &[('d', 800)]);
        assert_eq!(out.kana, "");
        assert!(out.alts.is_empty());

        let out = state.input_with_alts('a', &[]);
        assert_eq!(out.kana, "さ");
        assert_eq!(
            out.alts,
            vec![RomajiSoftAlt {
                start: 0,
                end: 1,
                alt: "だ".to_string(),
                penalty: 800,
            }]
        );
    }

    #[test]
    fn soft_alt_covers_multi_char_kana() {
        // k + y + a(alt: o, 900) → 主「きゃ」、代替「きょ」(0..2, 900)
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[]);
        state.input_with_alts('y', &[]);
        let out = state.input_with_alts('a', &[('o', 900)]);
        assert_eq!(out.kana, "きゃ");
        assert_eq!(
            out.alts,
            vec![RomajiSoftAlt {
                start: 0,
                end: 2,
                alt: "きょ".to_string(),
                penalty: 900,
            }]
        );
    }

    #[test]
    fn soft_alt_excludes_invalid_romaji() {
        // 代替キーが不正なローマ字になり ASCII が残るものは除外される。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('q', 100)]);
        let out = state.input_with_alts('e', &[]);
        assert_eq!(out.kana, "け");
        assert!(out.alts.is_empty());

        // 一時状態に pending が残るもの（促音の 1 文字消費など）も除外される。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('s', 100)]);
        let out = state.input_with_alts('k', &[]);
        assert_eq!(out.kana, "っ");
        assert!(out.alts.is_empty());
    }

    #[test]
    fn soft_alt_dedupes_and_caps_at_three() {
        // (start, end, alt) の重複は最小ペナルティだけが残る。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('s', 500), ('s', 300)]);
        let out = state.input_with_alts('a', &[]);
        assert_eq!(out.kana, "か");
        assert_eq!(
            out.alts,
            vec![RomajiSoftAlt {
                start: 0,
                end: 1,
                alt: "さ".to_string(),
                penalty: 300,
            }]
        );

        // 1 回の入力あたり最大 3 件（ペナルティ昇順）に絞られる。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('s', 100), ('t', 200), ('n', 300), ('h', 400), ('m', 500)]);
        let out = state.input_with_alts('a', &[]);
        assert_eq!(out.kana, "か");
        let summary: Vec<(usize, usize, &str, i32)> = out
            .alts
            .iter()
            .map(|a| (a.start, a.end, a.alt.as_str(), a.penalty))
            .collect();
        assert_eq!(
            summary,
            vec![(0, 1, "さ", 100), (0, 1, "た", 200), (0, 1, "な", 300)]
        );
    }

    #[test]
    fn pending_alts_stay_in_sync() {
        let mut state = RomajiState::new();
        state.input_with_alts('s', &[('d', 800)]);
        assert_eq!(state.pending_alts.len(), state.pending.len());

        // backspace 後に古い pending_alts が残らない。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('a', 500)]);
        assert!(state.backspace());
        assert!(state.pending.is_empty());
        assert!(state.pending_alts.is_empty());
        let out = state.input_with_alts('e', &[]);
        assert_eq!(out.kana, "え");
        assert!(out.alts.is_empty());

        // reset 後もクリアされる。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('a', 500)]);
        state.reset();
        assert!(state.pending.is_empty());
        assert!(state.pending_alts.is_empty());
        let out = state.input_with_alts('e', &[]);
        assert_eq!(out.kana, "え");
        assert!(out.alts.is_empty());

        // take_pending 後もクリアされる。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('a', 500)]);
        assert_eq!(state.take_pending(), "k");
        assert!(state.pending_alts.is_empty());
        let out = state.input_with_alts('e', &[]);
        assert_eq!(out.kana, "え");
        assert!(out.alts.is_empty());

        // flush 後もクリアされる。
        let mut state = RomajiState::new();
        state.input_with_alts('n', &[('m', 100)]);
        assert_eq!(state.flush(), "ん");
        assert!(state.pending_alts.is_empty());

        // reabsorb_suffix で取り込んだ文字にも空エントリが付き長さが一致する。
        let mut state = RomajiState::new();
        let mut reading = "たいp".to_string();
        state.reabsorb_suffix(&mut reading);
        assert_eq!(reading, "たい");
        assert_eq!(state.pending(), "p");
        assert_eq!(state.pending_alts.len(), state.pending.len());
        let out = state.input_with_alts('i', &[]);
        assert_eq!(out.kana, "ぴ");
        assert!(out.alts.is_empty());
    }

    #[test]
    fn input_with_alts_passes_through_non_romaji_chars() {
        // ローマ字以外の文字は pending／pending_alts を汚さずそのまま返る。
        let mut state = RomajiState::new();
        state.input_with_alts('k', &[('s', 100)]);
        let out = state.input_with_alts('Ａ', &[('a', 100)]);
        assert_eq!(out.kana, "Ａ");
        assert!(out.alts.is_empty());
        assert_eq!(state.pending(), "k");
        assert_eq!(state.pending_alts.len(), 1);

        // それまでに追跡していた代替キー候補は失われない。
        let out = state.input_with_alts('a', &[]);
        assert_eq!(out.kana, "か");
        assert_eq!(
            out.alts,
            vec![RomajiSoftAlt {
                start: 0,
                end: 1,
                alt: "さ".to_string(),
                penalty: 100,
            }]
        );
    }

    #[test]
    fn input_with_alts_without_alts_matches_input() {
        // input(c) と input_with_alts(c, &[]).kana は常に一致する。
        for text in [
            "ka",
            "konnnichiha",
            "nihongo",
            "kitte",
            "gakkou",
            "n'a",
            "nn",
            "nna",
            "nnka",
            "shinbun",
            "kanji",
            "tenki",
            "nya",
            "nyan",
            "kko",
            "sshi",
            "ttsu",
            "yya",
            "wwa",
            "xxa",
            "matcha",
            "tchi",
            "tcho",
            "tch",
            "ca",
            "ci",
            "cu",
            "ce",
            "co",
            "cha",
            "cya",
            "chotto",
            "cco",
            "ccha",
            "zh",
            "zj",
            "zk",
            "zl",
            "-.,?!",
            "[]/~",
            "xya",
            "ltu",
            "fa",
            "vu",
            "thi",
            "wha",
            "wi",
            "we",
            "wyi",
            "wye",
            "q",
            "kq",
            "nk",
            "n",
            "a",
            "isshuukannijou",
            "gennin",
            "tanni",
            "honnyaku",
            "nnya",
        ] {
            let mut via_input = RomajiState::new();
            let mut via_alts = RomajiState::new();
            let mut out_input = String::new();
            let mut out_alts = String::new();
            for c in text.chars() {
                out_input.push_str(&via_input.input(c));
                out_alts.push_str(&via_alts.input_with_alts(c, &[]).kana);
            }
            out_input.push_str(&via_input.flush());
            out_alts.push_str(&via_alts.flush());
            assert_eq!(out_input, out_alts, "kana mismatch for {text:?}");
            assert_eq!(
                via_input.pending(),
                via_alts.pending(),
                "pending mismatch for {text:?}"
            );
            assert_eq!(via_input, via_alts, "state mismatch for {text:?}");
        }
    }
}
