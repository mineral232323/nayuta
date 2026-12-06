"""日本語の数詞読み（ひらがな）を算用数字表記に変換するトランスデューサ。

ラティス構築時に辞書に無い数詞スパン（例: `せんきゅうひゃくきゅうじゅういち` → `1991`,
`よんじゅうご` → `45`, `さんびゃく` → `300`）へ候補弧を補うために使う。

誤発火（例: 助詞 `に` → `2`、名詞 `せん` → `1000`）を防ぐため、
複数桁・複合数詞（`is_compound=True`）と単一数詞語（`1..9`, `10`, `1000`）を
区別して扱えるようにしている。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# 単一語（曖昧性が高いもの）を含む 1..9 の基本読み
_SINGLE_DIGITS: List[Tuple[str, int]] = [
    ("きゅう", 9),
    ("しち", 7),
    ("なな", 7),
    ("はち", 8),
    ("よん", 4),
    ("ろく", 6),
    ("いち", 1),
    ("さん", 3),
    ("ご", 5),
    ("く", 9),
    ("し", 4),
    ("に", 2),
]

# ゼロ
_ZERO_READINGS = ("ぜろ", "れい")

# 100 の位（Prefix + ひゃく/びゃく/ぴゃく）
_HUNDREDS: List[Tuple[str, int]] = [
    ("きゅうひゃく", 900),
    ("はっぴゃく", 800),
    ("ななひゃく", 700),
    ("ろっぴゃく", 600),
    ("さんびゃく", 300),
    ("よんひゃく", 400),
    ("にひゃく", 200),
    ("ごひゃく", 500),
    ("ひゃく", 100),
]

# 1000 の位
_THOUSANDS: List[Tuple[str, int]] = [
    ("きゅうせん", 9000),
    ("はっせん", 8000),
    ("ななせん", 7000),
    ("ろくせん", 6000),
    ("よんせん", 4000),
    ("さんぜん", 3000),
    ("いっせん", 1000),
    ("にせん", 2000),
    ("ごせん", 5000),
    ("せん", 1000),
]

# 10 の位の倍率（1 は付かない）
_TEN_MULTS: List[Tuple[str, int]] = [
    ("きゅう", 9),
    ("はち", 8),
    ("なな", 7),
    ("ろく", 6),
    ("よん", 4),
    ("さん", 3),
    ("ご", 5),
    ("に", 2),
]

# 1..9999 の内部パーサ: (値, 構成要素数, 曖昧な単一語のみか)
def _parse_under_10000(s: str, pos: int) -> Optional[Tuple[int, int, int, bool]]:
    """``s[pos:]`` から 1..9999 の数詞を 1 つ読む。

    Returns:
        ``(value, next_pos, parts_count, is_ambiguous_single)`` または ``None``
    """
    n = len(s)
    if pos >= n:
        return None
    val = 0
    parts = 0
    ambig_single = False
    cur = pos

    # 1) 千の位
    for rd, v in _THOUSANDS:
        if s.startswith(rd, cur):
            val += v
            cur += len(rd)
            parts += 1
            if rd == "せん":
                ambig_single = True
            break

    # 2) 百の位
    for rd, v in _HUNDREDS:
        if s.startswith(rd, cur):
            val += v
            cur += len(rd)
            parts += 1
            ambig_single = False
            break

    # 3) 十の位
    matched_ten = False
    for rd, mult in _TEN_MULTS:
        if s.startswith(rd + "じゅう", cur):
            val += mult * 10
            cur += len(rd) + 3  # len("じゅう") == 3
            parts += 1
            matched_ten = True
            ambig_single = False
            break
    if not matched_ten and s.startswith("じゅう", cur):
        val += 10
        cur += 3
        parts += 1
        if parts == 1:
            ambig_single = True

    # 4) 一の位
    for rd, d in _SINGLE_DIGITS:
        if s.startswith(rd, cur):
            val += d
            cur += len(rd)
            parts += 1
            if parts == 1:
                ambig_single = True
            else:
                ambig_single = False
            break

    if parts == 0:
        return None
    if parts > 1:
        ambig_single = False
    return val, cur, parts, ambig_single


def parse_japanese_numeral(reading: str) -> Optional[Tuple[str, bool]]:
    """ひらがな読み全体が日本語数詞なら ``(算用数字文字列, is_compound)`` を返す。

    ``is_compound`` は「複合数詞または 100 以上の曖昧でない数詞（例: ``ひゃく``, ``にじゅう``,
    ``さんびゃく``, ``せんきゅうひゃくきゅうじゅういち``）」のとき ``True``、
    「単一語で同音異義語が多い数詞（``に``, ``ご``, ``いち``, ``じゅう``, ``せん``, ``ぜろ`` 等）」のとき
    ``False``。
    """
    if not reading:
        return None
    if reading in _ZERO_READINGS:
        return "0", False

    n = len(reading)
    pos = 0
    total = 0
    total_parts = 0
    is_ambig_single = False

    # 億（おく）
    if "おく" in reading:
        p = _parse_under_10000(reading, pos)
        if p is not None:
            v, nxt, cnt, _ = p
            if reading.startswith("おく", nxt):
                total += v * 100_000_000
                pos = nxt + 2
                total_parts += cnt + 1

    # 万（まん）
    if "まん" in reading[pos:]:
        p = _parse_under_10000(reading, pos)
        if p is not None:
            v, nxt, cnt, _ = p
            if reading.startswith("まん", nxt):
                total += v * 10_000
                pos = nxt + 2
                total_parts += cnt + 1

    # 残りの 1..9999
    if pos < n:
        p = _parse_under_10000(reading, pos)
        if p is None or p[1] != n:
            return None
        v, nxt, cnt, amb = p
        total += v
        pos = nxt
        total_parts += cnt
        is_ambig_single = amb if total_parts == cnt else False
    elif total_parts == 0:
        return None

    if pos != n or total <= 0:
        return None
    is_compound = (total_parts >= 2) or (not is_ambig_single)
    return str(total), is_compound


def numeral_spans(
    reading: str,
    *,
    max_span_len: int = 24,
    include_single: bool = False,
) -> List[Tuple[int, int, str, bool]]:
    """``reading`` 内の全数詞スパン ``(start, end, digits_str, is_compound)`` を列挙する。"""
    n = len(reading)
    out: List[Tuple[int, int, str, bool]] = []
    for i in range(n):
        hi = min(n, i + max_span_len)
        for j in range(i + 1, hi + 1):
            parsed = parse_japanese_numeral(reading[i:j])
            if parsed is None:
                continue
            digits, is_comp = parsed
            if (not include_single) and (not is_comp):
                continue
            out.append((i, j, digits, is_comp))
    return out


# ------------------------------------------------------------ 助数詞・単位の読み
#
# `8月` / `1日` / `3人` のように「1 桁の算用数字 + 助数詞」を 1 トークンへ
# まとめるとき、助数詞の読みは数詞の読みと融合して不規則になる
# （`4月` -> `しがつ`, `1日` -> `ついたち`, `1本` -> `いっぽん`）。
# ここでは助数詞ごとに「不規則な値 -> 読み」の表と、既定の接尾辞を持たせる。

# 単独の数字と結合して 1 トークンにできる助数詞（表記は NFKC 正規化後）。
COUNTER_SURFACES = frozenset({
    "月", "日", "年", "時", "分", "秒", "歳", "才", "番", "位", "回", "階",
    "基", "人", "本", "個", "度", "倍", "割", "次", "％", "%",
    "cm", "mm", "km", "m", "g", "kg",
})

# 助数詞の既定の読み（数詞の読み + この接尾辞）
_COUNTER_SUFFIX: Dict[str, str] = {
    "月": "がつ",
    "日": "にち",
    "年": "ねん",
    "時": "じ",
    "分": "ふん",
    "秒": "びょう",
    "歳": "さい",
    "才": "さい",
    "番": "ばん",
    "位": "い",
    "回": "かい",
    "階": "かい",
    "基": "き",
    "人": "にん",
    "本": "ほん",
    "個": "こ",
    "度": "ど",
    "倍": "ばい",
    "割": "わり",
    "次": "じ",
    "％": "ぱーせんと",
    "%": "ぱーせんと",
    "cm": "せんちめーとる",
    "mm": "みりめーとる",
    "km": "きろめーとる",
    "m": "めーとる",
    "g": "ぐらむ",
    "kg": "きろぐらむ",
}

# 促音便・連濁・読み替えのある値（表に無い値は接尾辞で合成する）
_COUNTER_IRREGULAR: Dict[str, Dict[int, str]] = {
    "月": {
        1: "いちがつ", 2: "にがつ", 3: "さんがつ", 4: "しがつ", 5: "ごがつ",
        6: "ろくがつ", 7: "しちがつ", 8: "はちがつ", 9: "くがつ",
        10: "じゅうがつ", 11: "じゅういちがつ", 12: "じゅうにがつ",
    },
    "日": {
        1: "ついたち", 2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか",
        6: "むいか", 7: "なのか", 8: "ようか", 9: "ここのか", 10: "とおか",
        14: "じゅうよっか", 20: "はつか", 24: "にじゅうよっか",
    },
    "年": {4: "よねん", 7: "しちねん", 9: "くねん"},
    "時": {4: "よじ", 7: "しちじ", 9: "くじ"},
    "分": {
        1: "いっぷん", 3: "さんぷん", 4: "よんぷん", 6: "ろっぷん",
        8: "はっぷん", 10: "じゅっぷん",
    },
    "歳": {1: "いっさい", 8: "はっさい", 10: "じゅっさい"},
    "才": {1: "いっさい", 8: "はっさい", 10: "じゅっさい"},
    "人": {1: "ひとり", 2: "ふたり", 4: "よにん", 7: "しちにん"},
    "本": {
        1: "いっぽん", 3: "さんぼん", 6: "ろっぽん", 8: "はっぽん",
        10: "じゅっぽん",
    },
    "個": {1: "いっこ", 6: "ろっこ", 8: "はっこ", 10: "じゅっこ"},
    "回": {1: "いっかい", 6: "ろっかい", 8: "はっかい", 10: "じゅっかい"},
    "階": {
        1: "いっかい", 3: "さんがい", 6: "ろっかい", 8: "はっかい",
        10: "じゅっかい",
    },
    "基": {1: "いっき", 6: "ろっき", 8: "はっき", 10: "じゅっき"},
    "位": {1: "いちい"},
}

# 数詞の直後に置かれたときだけ残す ASCII 単位（表記 -> 読み）
UNIT_READINGS: Dict[str, str] = {
    "cm": "せんちめーとる",
    "mm": "みりめーとる",
    "km": "きろめーとる",
    "m": "めーとる",
    "g": "ぐらむ",
    "kg": "きろぐらむ",
    "%": "ぱーせんと",
    "％": "ぱーせんと",
}


def counter_reading(value: int, counter: str) -> Optional[str]:
    """``value`` + ``counter`` の読みを返す（``8月`` -> ``はちがつ``）。

    助数詞として扱わない表記や、読みを作れない値では ``None``。
    """
    if value <= 0 or counter not in COUNTER_SURFACES:
        return None
    irregular = _COUNTER_IRREGULAR.get(counter)
    if irregular and value in irregular:
        return irregular[value]
    base = int_to_japanese_reading(value)
    suffix = _COUNTER_SUFFIX.get(counter)
    if not base or suffix is None:
        return None
    return base + suffix


def merge_numeral_counter(value: int, counter: str) -> Optional[Tuple[str, str]]:
    """1 桁の算用数字 + 助数詞を 1 トークンへまとめる。

    Returns:
        ``(読み, 表記)``（例: ``(4, "月")`` -> ``("しがつ", "4月")``）。
        まとめられないときは ``None``。
    """
    rd = counter_reading(value, counter)
    if not rd:
        return None
    return rd, f"{value}{counter}"


def unit_reading(surface: str) -> Optional[str]:
    """ASCII 単位の読み（``cm`` -> ``せんちめーとる``）。単位でなければ ``None``。"""
    return UNIT_READINGS.get(surface)


def numeral_reading(value: int) -> Optional[str]:
    """算用数字を単独トークンとして残すときの読みを返す。

    読みがその数値へ戻ることを確かめてから返す（``10`` -> ``じゅう``,
    ``1000`` -> ``せん`` のような単独でも曖昧でない数詞を含む）。
    戻らない・範囲外のときは ``None``。
    """
    if not (1 <= value < 100_000_000):
        return None
    rd = int_to_japanese_reading(value)
    if not rd:
        return None
    parsed = parse_japanese_numeral(rd)
    if not parsed or parsed[0] != str(value):
        return None
    return rd


_DIGITS_R = ("", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう")
_HUNDREDS_R = (
    "",
    "ひゃく",
    "にひゃく",
    "さんびゃく",
    "よんひゃく",
    "ごひゃく",
    "ろっぴゃく",
    "ななひゃく",
    "はっぴゃく",
    "きゅうひゃく",
)
_THOUSANDS_R = (
    "",
    "せん",
    "にせん",
    "さんぜん",
    "よんせん",
    "ごせん",
    "ろくせん",
    "ななせん",
    "はっせん",
    "きゅうせん",
)


def _under_10000_to_reading(n: int) -> str:
    parts: List[str] = []
    th, rem = divmod(n, 1000)
    hu, rem = divmod(rem, 100)
    te, on = divmod(rem, 10)
    if th:
        parts.append(_THOUSANDS_R[th])
    if hu:
        parts.append(_HUNDREDS_R[hu])
    if te:
        parts.append("じゅう" if te == 1 else _DIGITS_R[te] + "じゅう")
    if on:
        parts.append(_DIGITS_R[on])
    return "".join(parts)


def int_to_japanese_reading(n: int) -> Optional[str]:
    """非負整数 ``0 <= n < 10^12`` を標準的な日本語ひらがな読みへ変換する。"""
    if n < 0 or n >= 1_000_000_000_000:
        return None
    if n == 0:
        return "ぜろ"
    parts: List[str] = []
    oku, rem = divmod(n, 100_000_000)
    man, rem = divmod(rem, 10_000)
    if oku:
        parts.append(_under_10000_to_reading(oku) + "おく")
    if man:
        parts.append(_under_10000_to_reading(man) + "まん")
    if rem:
        parts.append(_under_10000_to_reading(rem))
    return "".join(parts)
