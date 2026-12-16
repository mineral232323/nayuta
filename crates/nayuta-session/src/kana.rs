//! かな 1 文字の文字種変換（濁点・半濁点・小文字・「゛゜小」巡回）。
//!
//! Android の [`NayutaImeService`] にある `applyMark` / `autoTransform` / `smallTarget` /
//! `dakutenTarget` / `handakutenTarget` と、その表（`DAKUTEN_MAP` / `HANDAKUTEN_MAP` /
//! `SMALL_MAP` と各逆引き）を純粋関数として移植したもの。状態を持たないので、
//! セッションの状態機械からも単体テストからも同じ規則で呼べる。
//!
//! [`NayutaImeService`]: https://github.com/Nayuta

/// 単独入力の濁点（`゛`）。直前の文字に濁点を付ける指示として使う。
pub const DAKUTEN: char = '\u{309B}';

/// 単独入力の半濁点（`゜`）。直前の文字に半濁点を付ける指示として使う。
pub const HANDAKUTEN: char = '\u{309C}';

/// 清音 → 濁音。Android の `DAKUTEN_MAP` にカタカナを足したもの。
const DAKUTEN_PAIRS: &[(char, char)] = &[
    ('か', 'が'),
    ('き', 'ぎ'),
    ('く', 'ぐ'),
    ('け', 'げ'),
    ('こ', 'ご'),
    ('さ', 'ざ'),
    ('し', 'じ'),
    ('す', 'ず'),
    ('せ', 'ぜ'),
    ('そ', 'ぞ'),
    ('た', 'だ'),
    ('ち', 'ぢ'),
    ('つ', 'づ'),
    ('て', 'で'),
    ('と', 'ど'),
    ('は', 'ば'),
    ('ひ', 'び'),
    ('ふ', 'ぶ'),
    ('へ', 'べ'),
    ('ほ', 'ぼ'),
    ('う', 'ゔ'),
    ('カ', 'ガ'),
    ('キ', 'ギ'),
    ('ク', 'グ'),
    ('ケ', 'ゲ'),
    ('コ', 'ゴ'),
    ('サ', 'ザ'),
    ('シ', 'ジ'),
    ('ス', 'ズ'),
    ('セ', 'ゼ'),
    ('ソ', 'ゾ'),
    ('タ', 'ダ'),
    ('チ', 'ヂ'),
    ('ツ', 'ヅ'),
    ('テ', 'デ'),
    ('ト', 'ド'),
    ('ハ', 'バ'),
    ('ヒ', 'ビ'),
    ('フ', 'ブ'),
    ('ヘ', 'ベ'),
    ('ホ', 'ボ'),
    ('ウ', 'ヴ'),
];

/// 清音 → 半濁音。Android の `HANDAKUTEN_MAP` にカタカナを足したもの。
const HANDAKUTEN_PAIRS: &[(char, char)] = &[
    ('は', 'ぱ'),
    ('ひ', 'ぴ'),
    ('ふ', 'ぷ'),
    ('へ', 'ぺ'),
    ('ほ', 'ぽ'),
    ('ハ', 'パ'),
    ('ヒ', 'ピ'),
    ('フ', 'プ'),
    ('ヘ', 'ペ'),
    ('ホ', 'ポ'),
];

/// 大書き → 小書き。Android の `SMALL_MAP` と同じ並び。
const SMALL_PAIRS: &[(char, char)] = &[
    ('あ', 'ぁ'),
    ('い', 'ぃ'),
    ('う', 'ぅ'),
    ('え', 'ぇ'),
    ('お', 'ぉ'),
    ('つ', 'っ'),
    ('や', 'ゃ'),
    ('ゆ', 'ゅ'),
    ('よ', 'ょ'),
    ('わ', 'ゎ'),
    ('ア', 'ァ'),
    ('イ', 'ィ'),
    ('ウ', 'ゥ'),
    ('エ', 'ェ'),
    ('オ', 'ォ'),
    ('ツ', 'ッ'),
    ('ヤ', 'ャ'),
    ('ユ', 'ュ'),
    ('ヨ', 'ョ'),
    ('ワ', 'ヮ'),
];

/// 表を左から右へ引く。
fn forward(pairs: &[(char, char)], ch: char) -> Option<char> {
    pairs
        .iter()
        .find(|(base, _)| *base == ch)
        .map(|(_, mapped)| *mapped)
}

/// 表を右から左へ引く。
fn inverse(pairs: &[(char, char)], ch: char) -> Option<char> {
    pairs
        .iter()
        .find(|(_, mapped)| *mapped == ch)
        .map(|(base, _)| *base)
}

/// 濁点を付けた文字を返す（か→が、は→ば、う→ゔ、カ→ガ など）。
///
/// 濁点を持たない文字（あ行・な行・ま行・や行・ら行・わ行など）では `None`。
pub fn apply_dakuten(ch: char) -> Option<char> {
    forward(DAKUTEN_PAIRS, ch)
}

/// 半濁点を付けた文字を返す（は→ぱ、ハ→パ）。
///
/// 濁音も受け付ける（ば→ぱ）のは Android の `handakutenTarget` と同じで、
/// 右フリックで ば から ぱ へ直接進めるようにするため。
pub fn apply_handakuten(ch: char) -> Option<char> {
    if let Some(base) = inverse(DAKUTEN_PAIRS, ch) {
        if let Some(semi) = forward(HANDAKUTEN_PAIRS, base) {
            return Some(semi);
        }
    }
    forward(HANDAKUTEN_PAIRS, ch)
}

/// 小書きにした文字を返す（あ→ぁ、つ→っ、や→ゃ、わ→ゎ、ア→ァ など）。
///
/// すでに小書きの文字では `None`。
pub fn apply_small(ch: char) -> Option<char> {
    forward(SMALL_PAIRS, ch)
}

/// 小書きを大書きへ戻す（ぁ→あ、っ→つ）。
pub fn undo_small(ch: char) -> Option<char> {
    inverse(SMALL_PAIRS, ch)
}

/// 濁点を外す（が→か、ば→は、ゔ→う）。
pub fn undo_dakuten(ch: char) -> Option<char> {
    inverse(DAKUTEN_PAIRS, ch)
}

/// 半濁点を外す（ぱ→は、パ→ハ）。
pub fn undo_handakuten(ch: char) -> Option<char> {
    inverse(HANDAKUTEN_PAIRS, ch)
}

/// 「゛゜小」キー 1 回分の循環変換。
///
/// 変換の順序は Android の `autoTransform` と同じで、次の優先順で 1 段だけ進める。
///
/// 1. `っ` → `づ`（`ッ` → `ヅ`）: 小文字を経てから濁点へ進む特別扱い。`つ` は
///    小書きを経由しないと `づ` に到達できないため、`っ` を先に拾う
/// 2. 小書き → 大書き（`ぁ` → `あ`、`ゃ` → `や`）
/// 3. 半濁音 → 清音（`ぱ` → `は`）
/// 4. 濁音 → 清音、ただしその清音が半濁点を持つなら半濁音（`ば` → `ぱ`、`が` → `か`）
/// 5. 大書き → 小書き（`あ` → `ぁ`、`や` → `ゃ`、`わ` → `ゎ`）
/// 6. 清音 → 濁音（`か` → `が`、`は` → `ば`、`ハ` → `バ`）
///
/// `う` / `ウ` だけは 6. の前に `ゔ` / `ヴ` へ進める。Android は小書き（`う`→`ぅ`）を
/// 優先するが、本クレートでは `docs/rust-unification.md` §5.3 の「う↔ゔ」に合わせて
/// 濁点を巡回させ、小書き（`ぅ`）へは [`apply_small`] で到達できるようにしている。
///
/// 変換できない文字（`ん`、漢字、記号など）では `None`。
pub fn cycle_kana_mark(ch: char) -> Option<char> {
    match ch {
        // つ は 小文字 → 濁点 の順に巡回する。っ をここで拾わないと
        // 小書きの逆引きが つ へ戻してしまい、づ に到達できない。
        'っ' => return Some('づ'),
        'ッ' => return Some('ヅ'),
        'う' => return Some('ゔ'),
        'ウ' => return Some('ヴ'),
        _ => {}
    }
    if let Some(base) = undo_small(ch) {
        return Some(base);
    }
    if let Some(base) = undo_handakuten(ch) {
        return Some(base);
    }
    if let Some(base) = undo_dakuten(ch) {
        return Some(forward(HANDAKUTEN_PAIRS, base).unwrap_or(base));
    }
    if let Some(small) = apply_small(ch) {
        return Some(small);
    }
    if ch != 'つ' && ch != 'ツ' {
        if let Some(voiced) = apply_dakuten(ch) {
            return Some(voiced);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dakuten_voices_the_expected_rows() {
        assert_eq!(apply_dakuten('か'), Some('が'));
        assert_eq!(apply_dakuten('し'), Some('じ'));
        assert_eq!(apply_dakuten('ち'), Some('ぢ'));
        assert_eq!(apply_dakuten('つ'), Some('づ'));
        assert_eq!(apply_dakuten('は'), Some('ば'));
        assert_eq!(apply_dakuten('う'), Some('ゔ'));
        assert_eq!(apply_dakuten('カ'), Some('ガ'));
        assert_eq!(apply_dakuten('ウ'), Some('ヴ'));
        // 濁点を持たない行は変化しない。
        assert_eq!(apply_dakuten('あ'), None);
        assert_eq!(apply_dakuten('な'), None);
        assert_eq!(apply_dakuten('ん'), None);
    }

    #[test]
    fn handakuten_only_touches_the_h_row() {
        assert_eq!(apply_handakuten('は'), Some('ぱ'));
        assert_eq!(apply_handakuten('ほ'), Some('ぽ'));
        assert_eq!(apply_handakuten('ハ'), Some('パ'));
        // 濁音からも半濁音へ進める（右フリック）。
        assert_eq!(apply_handakuten('ば'), Some('ぱ'));
        assert_eq!(apply_handakuten('バ'), Some('パ'));
        assert_eq!(apply_handakuten('か'), None);
        assert_eq!(apply_handakuten('ぱ'), None);
    }

    #[test]
    fn small_shrinks_the_writable_kana() {
        assert_eq!(apply_small('あ'), Some('ぁ'));
        assert_eq!(apply_small('つ'), Some('っ'));
        assert_eq!(apply_small('や'), Some('ゃ'));
        assert_eq!(apply_small('わ'), Some('ゎ'));
        assert_eq!(apply_small('ア'), Some('ァ'));
        assert_eq!(apply_small('ツ'), Some('ッ'));
        assert_eq!(apply_small('ぁ'), None);
        assert_eq!(apply_small('か'), None);
    }

    #[test]
    fn cycle_walks_the_requested_loops() {
        // か↔が
        assert_eq!(cycle_kana_mark('か'), Some('が'));
        assert_eq!(cycle_kana_mark('が'), Some('か'));
        // は→ば→ぱ→は
        assert_eq!(cycle_kana_mark('は'), Some('ば'));
        assert_eq!(cycle_kana_mark('ば'), Some('ぱ'));
        assert_eq!(cycle_kana_mark('ぱ'), Some('は'));
        // つ→っ→づ→つ
        assert_eq!(cycle_kana_mark('つ'), Some('っ'));
        assert_eq!(cycle_kana_mark('っ'), Some('づ'));
        assert_eq!(cycle_kana_mark('づ'), Some('つ'));
        // あ↔ぁ / や↔ゃ / わ↔ゎ
        assert_eq!(cycle_kana_mark('あ'), Some('ぁ'));
        assert_eq!(cycle_kana_mark('ぁ'), Some('あ'));
        assert_eq!(cycle_kana_mark('や'), Some('ゃ'));
        assert_eq!(cycle_kana_mark('ゃ'), Some('や'));
        assert_eq!(cycle_kana_mark('わ'), Some('ゎ'));
        assert_eq!(cycle_kana_mark('ゎ'), Some('わ'));
        // う↔ゔ（小書きの ぅ は apply_small 側で扱う）
        assert_eq!(cycle_kana_mark('う'), Some('ゔ'));
        assert_eq!(cycle_kana_mark('ゔ'), Some('う'));
        assert_eq!(apply_small('う'), Some('ぅ'));
    }

    #[test]
    fn cycle_handles_katakana_and_rejects_other_characters() {
        assert_eq!(cycle_kana_mark('カ'), Some('ガ'));
        assert_eq!(cycle_kana_mark('ハ'), Some('バ'));
        assert_eq!(cycle_kana_mark('バ'), Some('パ'));
        assert_eq!(cycle_kana_mark('パ'), Some('ハ'));
        assert_eq!(cycle_kana_mark('ツ'), Some('ッ'));
        assert_eq!(cycle_kana_mark('ッ'), Some('ヅ'));
        assert_eq!(cycle_kana_mark('ヅ'), Some('ツ'));
        assert_eq!(cycle_kana_mark('ん'), None);
        assert_eq!(cycle_kana_mark('漢'), None);
        assert_eq!(cycle_kana_mark(DAKUTEN), None);
        assert_eq!(cycle_kana_mark(HANDAKUTEN), None);
    }

    #[test]
    fn cycles_are_self_contained() {
        // どの巡回も 6 回以内に元の文字へ戻る（無限に文字種が増えない）。
        for ch in ['か', 'は', 'つ', 'あ', 'や', 'わ', 'う', 'カ', 'ハ', 'ツ'] {
            let mut current = ch;
            let mut steps = 0;
            while let Some(next) = cycle_kana_mark(current) {
                current = next;
                steps += 1;
                assert!(steps <= 6, "{ch} の巡回が閉じていない: {current}");
                if current == ch {
                    break;
                }
            }
            assert_eq!(current, ch, "{ch} の巡回が元の文字へ戻らない");
        }
    }
}
