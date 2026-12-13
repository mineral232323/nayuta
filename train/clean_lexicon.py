"""読み→表記辞書 v6 のクレンジング・復元・増強（現行辞書を正典として保持する）。

現行の端末辞書 `lexicon.ndict`（読み 50 万 / 読みあたり topk=8）には 3 つの歪みがある。

1. **混在表記ノイズが枠を食っている**: コーパス未観測の書き分け違い
   （`ほん塁だ` `アイ育` `相生セン` `細切リ` `仕置キ`）や括弧書きの注釈
   （`婀（ラミアー）` `巨人（アメリカ）`）が、同じ読みの正しい表記（`本塁打`
   `愛育` `相生線` `細切り`）と並んで topk=8 に入っている。
2. **コーパス観測済みの一般語が落ちている**: `data/lexicon_v3_frozen.tsv`
   と現行辞書を突き合わせると 17 万個の観測済み `(読み, 表記)` が欠けている。
   読みごと辞書に無い日常語（`こまぎり→細切り`）が含まれる。
3. **一般語・頭字語・四字熟語の取りこぼし**: `build_lex_v3.py` の採用順が
   「漢字を含む表記」を先に見るため、ASCII 頭字語（NEologd の `WOWOW`）が
   50 万読みの上限で全滅している。

## 現行辞書を正典にする（incumbent-preserving）

v6 の `lexicon.ndict` の**コストは `bigram.bin` / `scorer.onnx` と校正済み**で、
`data/lexicon_v3_frozen.tsv` のコストとは**別の空間**にある
（例: `せい→性` は v6 が 8.75、frozen が 8.35）。したがって frozen/corpus の
コストで現行エントリを上書きしてはならない。本モジュールは:

- 現行 `ndict` の全エントリとその `cost_c` を**そのまま**基底にする
  （出力時に 1 件も変わっていないことを `stats["incumbent_cost_changed"]` で自己検証する）
- frozen / corpus は「観測の証拠（頻度）」としてだけ使い、`cost_c` は触らない
- 復元・増強した候補は**空き枠（topk の残り）にだけ**入れ、コストは
  「その読みの incumbent 最大コスト + 段差」で末尾に置く
  （incumbent の順位・コスト・校正を一切動かさない）
- 読みが満杯（topk 埋まり）のときだけ、**未観測の stub**（コスト 17.60 以上）を
  最大 `--displace-max` 件だけ入れ替える。観測済みの incumbent は決して落とさない
  （`こ→戸` `がん→雁` `とう→頭` のような正当な単漢字を入れ替えると評価が落ちる）

## 処理段

(a) **ノイズ判定**（:func:`classify_noise`）
    - 括弧書きの注釈 → 削除（`婀（ラミアー）` `巨人（アメリカ）`）。ただし
      `(株)` `（株）` のような**法人格の 1 文字マーカー**は正当な表記なので残す
    - かな↔漢字の書き分けだけが違う混在表記 → 同じ読みに「きれいな twin」が
      あるときだけ削除（`ほん塁打`→`本塁打`、`相生セン`→`相生線`、`アイ育`→`愛育`）
    - カタカナだけがひらがなと違う表記ゆれ → twin（`細切リ`→`細切り`）があるとき
      だけ削除するが、**カタカナ区間が 1 文字の送りがなに限る**
      （`愛のムチ` `アイ子岳` のようなカタカナ語は残す）
    - **安全弁**: 観測済み（`count>0` または `cost_c < EVIDENCE_COST_C` = 17.60）、
      1 文字表記、3 文字以上のカタカナ区間を持つ借用語は絶対に削らない
(b) **復元**: frozen / corpus の観測済み `(読み, 表記)` のうち現行辞書に無いものを、
    既存読みの空き枠 → 新規読み の順に採用する。**読みそのもののカナ表記**
    （`いん→イン`）は端末が未知語として出せるので足さない（:func:`is_kana_dup`）
(c) **増強**（:func:`collect_enrichment`）
    - NEologd / Sudachi の ASCII 頭字語（`WOWOW`）を**語コスト順に上位だけ**新規読みとして追加
    - Sudachi の漢字熟語（`五十歩百歩`）を新規読みとして追加
    - `じっぽ↔じゅっぽ` `にほん↔にっぽん` など標準的な読みの揺れも展開
    - Sudachi の一般語は既存読みの空き枠にだけ入れる
(d) **選択**: 読みあたり topk=8、読み数 50 万（現行と同等のサイズ・メモリ）を
    守って書き出す。50 万は現行辞書で埋まっているので、増やす分だけ価値の低い
    未観測の末尾を落とす。読みの取捨は段（tier）順:

    0. 現行辞書にあり、観測済みの表記を持つ読み（無回帰。**必ず残す**）
    1. 増強で新設する読み（頭字語・漢字熟語。上限件数で頭打ち）
    2. 読みごと欠けていた語を新設する読み（`こまぎり→細切り`。件数は限られる）
    3. 現行辞書に無いが、コーパス観測済みの表記を持つ読み（**復元**）
    4. 現行辞書にあるが未観測だけの読み（価値が低い。ここから落ちる）
    5. どこにも無い未観測の読み（落とす）

使い方::

    .venv/bin/python -m train.clean_lexicon \\
        --out-dir logs/dict_v6_clean \\
        --out-json logs/dict_v6_clean/stats.json

    # 比較評価（現行 vs 改善版）
    .venv/bin/python -m train.eval_stage1_oracle \\
        --lexicon logs/dict_v6_clean/lexicon.ndict \\
        --out-json logs/stage1_oracle_step2_clean.json

注意: `uv run python` は CUDA 版 torch を CPU 版で上書きするため使わない。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import lzma
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.conv import kata2hira  # noqa: E402

# ------------------------------------------------------------------ 定数

#: 読みあたりの候補数（端末の `scorer.onnx` は cand 軸 8 固定）
TOPK = 8
#: 読み数の上限（端末の辞書ロード時間・メモリの支配要因）
MAX_READINGS = 500_000
#: 表記長の上限（これを超える固有名詞は誤変換・探索の濁りの元）
MAX_SURFACE_LEN = 24
#: 読み長の上限
MAX_READING_LEN = 24
#: コーパス未観測表記の既定コスト（`build_lex_v3.py` の --default-cost と同じ）
DEFAULT_COST = 18.0
#: 既定コストを centi-nat で表したもの
DEFAULT_COST_C = int(round(DEFAULT_COST * 100))
#: これ未満のコストなら「コーパスで観測された」とみなす。
#: v6 辞書の未観測コストは 17.60（13 万件）と 18.50（25 万件）に集中しており、
#: 17.60 未満はコーパス頻度から計算された実コストしか存在しない
#: （`あいのむち→愛のムチ` 16.91 のような正当な表記を取りこぼさないため 17.60 を境界にする）
EVIDENCE_COST_C = 1760
#: 復元候補を incumbent の末尾に置くときの段差（centi-nat）。校正を動かさないための最小限
RESTORE_TAIL_STEP_C = 10
#: 新規読み（incumbent が 1 件も無い読み）に足す控えめなオフセット（centi-nat）。
#: frozen/corpus のコストは v6 と別空間なので、v6 側を過剰に押しのけないよう少しだけ持ち上げる
RESTORE_COST_OFFSET_C = 40
#: 復元候補として採る frozen/corpus 側のコスト上限（`こまぎり→細切り` の 2068 を通す）
RESTORE_MAX_COST_C = 2100
#: 読みが満杯のときに入れ替えてよい incumbent の最大件数（0 なら入れ替えない）。
#: 2 件以上にすると、まだ価値のある incumbent（`せい→姓` 9.79）まで落ちるので 1 件に留める
MAX_DISPLACE = 1
#: 頭字語・四字熟語の増強候補に与える「外部辞書に存在する」証拠の頻度（1 件）。
#: これを 0 にすると観測済み扱いにならず、読みの採用順で未観測の末尾に沈む。
ENRICH_EVIDENCE_COUNT = 1

# 文字クラス
_HIRA = set(range(0x3041, 0x3097))
_KATA = set(range(0x30A1, 0x30FB)) | {0x30FC}
_KANJI = set(range(0x4E00, 0x9FFF)) | {0x3005, 0x3006}  # 漢字 + 々〆
_KANA = _HIRA | _KATA
_SURFACE_EXTRA = {0x30FB} | set(range(0x30, 0x3A)) | set(range(0x41, 0x5B)) | set(range(0x61, 0x7B))
_PARENS = set("（）()")

#: ノイズの理由（統計・レポート用）
NOISE_GLOSS = "paren_gloss"
NOISE_KANJI_TWIN = "mixed_script_kanji_twin"
NOISE_SCRIPT_TWIN = "katakana_script_variant"
#: 読みが満杯のときに末尾から落とした incumbent（ノイズではない）
REASON_DISPLACED = "tail_displaced"
NOISE_REASONS = (NOISE_GLOSS, NOISE_KANJI_TWIN, NOISE_SCRIPT_TWIN)

#: 補助的な読みの揺れ（`build_lex_v3.py` と同じ規則）
_VARIANT_RULES = (
    ("じっぽ", "じゅっぽ"),
    ("じゅっぽ", "じっぽ"),
)

#: 採用しない品詞（記号・数詞）
SKIP_POS = ("記号", "空白", "補助記号", "数詞")

#: ASCII 頭字語（`WOWOW` `NASA` `NHK` `007SH` など）
_RE_ACRONYM = re.compile(r"^[A-Z0-9]{2,10}$")
#: 連続長音は異常形（コーパスの読みに「ーー」は無い）
_RE_ELONG = re.compile(r"ー{2,}")
#: NEologd seed のうち変換辞書に入れると害になるもの
NEOLOGD_EXCLUDE = ("-exp-", "-std-", "ill-formed")
#: SudachiDict は語コストを持たないため、優先度計算では NEologd の典型的な語コストを代理にする
SUDACHI_WCOST = 5000
#: 増強（外部辞書）由来のソース名。読みの採用順で復元（frozen/corpus）より優先する
ENRICH_SOURCES = ("neologd", "sudachi")
#: 読みごと欠けていた語（`こまぎり→細切り`）のソース名。件数が限られるので優先して入れる
GAP_SOURCE = "gap"


# ------------------------------------------------------------------ 表記の性質


def has_kanji(s: str) -> bool:
    """漢字（々〆を含む）を 1 文字以上含むか。"""
    return any(ord(c) in _KANJI for c in s)


def _is_kana(c: str) -> bool:
    """ひらがな・カタカナ・長音か。"""
    return ord(c) in _KANA


def has_katakana(s: str) -> bool:
    """カタカナ（長音を含む）を 1 文字以上含むか。"""
    return any(ord(c) in _KATA for c in s)


def is_gloss_surface(surface: str) -> bool:
    """括弧書きの注釈（`婀（ラミアー）` `巨人（アメリカ）` `間（はざま）`）か。

    ただし `(株)` `（株）` `(有)` のような**法人格・登記の 1 文字マーカー**は
    正当な変換結果なので注釈扱いしない（括弧の中身が 1 文字なら注釈ではない）。
    """
    if not any(c in _PARENS for c in surface):
        return False
    inner = [c for c in surface if c not in _PARENS and not c.isspace()]
    kept = [c for c in surface if c not in _PARENS]
    if len(kept) == 1:
        # 括弧だけで囲まれた 1 文字（`(株)` `（株）`）は注釈ではなくマーカー
        return False
    if not inner:
        return True
    # 直前直後に漢字・かながある括弧のうち、中身が 1 文字のものは残す
    return True


def is_kana_dup(surface: str, reading: str) -> bool:
    """表記が読みそのもののカナ表記（`こ→こ` `いん→イン`）か。

    辞書に無くても端末は未知語として同じ表記を出せるので、候補枠を食うだけになる。
    """
    return surface == reading or kata2hira(surface) == reading


def is_ascii_acronym(surface: str) -> bool:
    """英大文字と数字だけの頭字語か（`WOWOW` `NASA` `007SH`）。

    英字が 2 文字以上あることを要求する（`0V` `1000K` のような単位・数値だけの
    表記を落とすため）。
    """
    if not _RE_ACRONYM.match(surface):
        return False
    return sum(1 for c in surface if c.isalpha()) >= 2


def script_runs(surface: str) -> List[Tuple[str, str]]:
    """表記を `(種別, 連続区間)` に分解する（種別は 'hira' / 'kata' / 'other'）。"""
    out: List[Tuple[str, str]] = []
    start = 0
    cur = None
    for i, c in enumerate(surface):
        kind = "hira" if ord(c) in _HIRA else ("kata" if ord(c) in _KATA else "other")
        if kind != cur:
            if cur is not None:
                out.append((cur, surface[start:i]))
            cur, start = kind, i
    if cur is not None:
        out.append((cur, surface[start:]))
    return out


def katakana_runs(surface: str) -> List[str]:
    """カタカナの連続区間の一覧（長音は直前の区間に含める）。"""
    return [r for kind, r in script_runs(surface) if kind == "kata"]


# ------------------------------------------------------------------ ノイズ判定


def is_kanji_twin(mixed: str, canon: str) -> bool:
    """`mixed` が `canon` の「かな→漢字」置換変種かどうか。

    かなの連続区間（1 文字以上）が `canon` の非かな連続区間（1 文字以上）に置換され、
    残りの文字は順序どおり一致することを要求する（置換先の長さは不問）。

    - `ほん塁打` ↔ `本塁打` / `本るいだ` ↔ `本塁打` / `アイ育` ↔ `愛育`: True
    - `相生セン` ↔ `相生線` / `あいおい線` ↔ `相生線`: True
    - `細切り` ↔ `駒切`（別語。前半が違う）: False
    - `細切り` ↔ `細切`（送りがな落ち。末尾が余る）: False
    - `細切り` ↔ `細切リ`（かな同士。漢字化ではない）: False
    """
    n, m = len(mixed), len(canon)
    memo: Dict[Tuple[int, int], bool] = {}

    def match(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == n:
            memo[key] = j == m
            return memo[key]
        if _is_kana(mixed[i]):
            k = i
            while k < n and _is_kana(mixed[k]):
                k += 1
            # `canon` 側で置換先になる非かな連続区間の終端候補を全部試す
            l = j
            while l < m and not _is_kana(canon[l]):
                l += 1
            ok = any(match(k, q) for q in range(j + 1, l + 1))
            memo[key] = ok
            return ok
        if j >= m or mixed[i] != canon[j]:
            memo[key] = False
            return False
        memo[key] = match(i + 1, j + 1)
        return memo[key]

    return match(0, 0)


def script_twin(surface: str, candidates: Iterable[str]) -> Optional[str]:
    """カタカナの送りがなをひらがなに直しただけの表記が同じ読みにあるか。

    `細切リ`→`細切り` `仕置キ`→`仕置き` は表記ゆれノイズだが、
    `愛のムチ`（←`愛のむち`）のようなカタカナ語は正当な表記なので落とさない。
    区別は「カタカナ区間がすべて 1 文字（＝送りがな）」で行う。
    """
    runs = katakana_runs(surface)
    if not runs:
        return None
    if any(len(r) != 1 for r in runs):
        # `愛のムチ` `アイ子岳` `藍イロ` のようなカタカナ語・借用語は対象外
        return None
    hira = kata2hira(surface)
    if hira == surface:
        return None
    return hira if hira in candidates else None


def classify_noise(
    surface: str,
    observed: bool,
    candidates: Sequence[str],
) -> Optional[str]:
    """1 候補がノイズか判定し、理由（:data:`NOISE_REASONS`）を返す（None なら正常）。

    安全弁を先に評価するので、正当な表記は決して落ちない:

    - 括弧書きの注釈は観測有無に関係なく削除（変換結果として無意味）
    - コーパス観測済み（頻度 > 0 またはコスト < :data:`EVIDENCE_COST_C`）は削らない
    - 1 文字表記（`あ` `ア` `ま` `マ`）・純かなは対象外
    - カタカナ区間が 3 文字以上ある表記は借用語のカタカナとみなして削らない
      （`アア溶岩` `ガラス窓` `アイアン郡` `ビタミン剤` `ミシシッピ州`）
    - twin（きれいな書き分け）が同じ読みに無ければ削らない
      （`繰り返す` `細切り` `仕置き` は観測済みでもあり、twin も無い）
    """
    if is_gloss_surface(surface):
        return NOISE_GLOSS
    if observed:
        return None
    if len(surface) <= 1:
        return None
    kinds = {kind for kind, _r in script_runs(surface)}
    if "other" not in kinds:
        return None  # 純かな・純カタカナは対象外（混在だけを見る）
    if any(len(r) >= 3 for r in katakana_runs(surface)):
        return None
    pool = [c for c in candidates if c != surface and has_kanji(c)]
    for canon in pool:
        if abs(len(canon) - len(surface)) > 6:
            continue
        if is_kanji_twin(surface, canon):
            return NOISE_KANJI_TWIN
    if script_twin(surface, candidates) is not None:
        return NOISE_SCRIPT_TWIN
    return None


# ------------------------------------------------------------------ エントリ


@dataclass(frozen=True)
class Entry:
    """辞書 1 エントリ（コストは端末と同じ ×100 の整数）。

    `incumbent` は現行 `lexicon.ndict` 由来（＝コストが校正済み）であることを示す。
    `rank` は現行辞書内での候補順（incumbent の順位をそのまま保つために使う）。
    """

    reading: str
    surface: str
    count: int
    cost_c: int
    source: str
    incumbent: bool = False
    rank: int = 0

    @property
    def observed(self) -> bool:
        """コーパス観測の証拠があるか。

        現行辞書（`lexicon.ndict`）は頻度を持たないが、コストが既定コスト
        （17.6 / 18.5）より十分小さければ「その辞書のコーパスで観測された」と
        みなせる。これを証拠として扱わないと、`2度` のような高頻度語が
        未観測扱いになって復元候補に押しのけられる。
        """
        return self.count > 0 or self.cost_c < EVIDENCE_COST_C

    def sort_key(self) -> Tuple[int, int, int, int, str]:
        """復元候補の採用順（小さいほど優先）。

        観測済みを先に、その中では頻度が多い順・コストの小さい順。
        """
        if self.observed:
            return (0, -self.count, self.cost_c, len(self.surface), self.surface)
        return (1, -self.count, self.cost_c, len(self.surface), self.surface)

    def evidence_key(self) -> Tuple[int, int, int, int, str]:
        """読みの採用順の材料（観測済み・頻度・コスト・表記長）。"""
        return (0 if self.observed else 1, -self.count, self.cost_c,
                len(self.surface), self.surface)


def better_entry(a: Optional[Entry], b: Entry) -> Entry:
    """同じ `(読み, 表記)` の 2 エントリから、証拠の強いほうを選ぶ。"""
    if a is None:
        return b
    if a.observed != b.observed:
        return a if a.observed else b
    if a.observed:
        if a.count != b.count:
            return a if a.count > b.count else b
    return a if a.cost_c <= b.cost_c else b


# ------------------------------------------------------------------ 読み込み


def _reading_ok(s: str) -> bool:
    """読みとして妥当か（かなのみ・長すぎない・異常な伸ばしが無い）。"""
    if not s or len(s) > MAX_READING_LEN:
        return False
    if not all(ord(c) in _KANA for c in s):
        return False
    return not _RE_ELONG.search(s)


def load_tsv(path: str) -> Tuple[Dict[Tuple[str, str], int], Dict[Tuple[str, str], int], int]:
    """`読み \\t 表記 \\t 頻度 [\\t コスト*100]` を読む。

    戻り値は `((読み, 表記) -> 頻度, (読み, 表記) -> コスト*100, 総トークン数)`。
    コスト列が無いファイル（`data/lexicon_v3corpus.tsv`）は空の dict を返し、
    呼び出し側で頻度から計算する。
    """
    counts: Dict[Tuple[str, str], int] = {}
    costs: Dict[Tuple[str, str], int] = {}
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            rd, surf = parts[0], parts[1]
            try:
                count = int(parts[2])
            except ValueError:
                continue
            key = (rd, surf)
            counts[key] = counts.get(key, 0) + count
            total += count
            if len(parts) >= 4:
                try:
                    costs[key] = int(parts[3])
                except ValueError:
                    pass
    return counts, costs, total


def load_tsv_entries(path: str, source: str) -> Dict[Tuple[str, str], Entry]:
    """TSV を `Entry`（証拠用）に変換する（コスト列が無い場合は頻度から計算）。"""
    counts, costs, total = load_tsv(path)
    total = max(total, 1)
    out: Dict[Tuple[str, str], Entry] = {}
    for key, count in counts.items():
        rd, surf = key
        if not _reading_ok(rd) or len(surf) > MAX_SURFACE_LEN:
            continue
        cost_c = costs.get(key)
        if cost_c is None:
            # コーパス観測の式（`build_lex_v3.py` と同じ）: -log(頻度 / 総トークン数)
            cost_c = int(round(-math.log(max(count, 1) / total) * 100))
        out[key] = Entry(rd, surf, count, cost_c, source)
    return out


def load_ndict_entries(path: str, source: str = "ndict") -> Dict[Tuple[str, str], Entry]:
    """端末辞書 `lexicon.ndict` を正典として読む（頻度は分からないので 0 扱い）。"""
    from train import lattice_v4

    lex = lattice_v4.NdictLexicon(path, TOPK)
    out: Dict[Tuple[str, str], Entry] = {}
    for rd, cands in lex.entries.items():
        for i, c in enumerate(cands):
            out[(rd, c.surface)] = Entry(
                rd, c.surface, 0, int(round(c.cost * 100)), source,
                incumbent=True, rank=i,
            )
    return out


# ------------------------------------------------------------------ ノイズ除去と選択


def detect_noise(
    triples: Iterable[Tuple[str, str, bool]],
) -> Dict[Tuple[str, str], str]:
    """`(読み, 表記, 観測済みか)` の列からノイズを検出する（`(読み, 表記) -> 理由`）。

    判定は同じ読みの候補集合に依存するので、いったん読みごとにまとめてから
    :func:`classify_noise` を当てる。`build_lex_v3.py` のフルビルドからも使う。
    """
    by_reading: Dict[str, List[Tuple[str, bool]]] = defaultdict(list)
    for rd, surf, observed in triples:
        by_reading[rd].append((surf, bool(observed)))
    out: Dict[Tuple[str, str], str] = {}
    for rd, lst in by_reading.items():
        surfaces = [s for s, _o in lst]
        for surf, observed in lst:
            reason = classify_noise(surf, observed, surfaces)
            if reason is not None:
                out[(rd, surf)] = reason
    return out


def _place_restores(
    incumbents: Sequence[Entry], restores: Sequence[Entry]
) -> List[Entry]:
    """incumbent の後ろに復元候補を並べ、コストを単調増加に振り直す。

    incumbent の `cost_c` は決して変えない（`bigram.bin` / `scorer.onnx` との
    校正を動かさないため）。復元候補は「incumbent の最大コスト + 段差」に置く。
    """
    out: List[Entry] = list(incumbents)
    if not restores:
        return out
    if incumbents:
        base = max(e.cost_c for e in incumbents)
        for i, e in enumerate(restores):
            out.append(dataclasses.replace(e, cost_c=base + RESTORE_TAIL_STEP_C * (i + 1)))
        return out
    # incumbent が 1 件も無い読み（＝復元・増強で新設する読み）
    prev = -1
    for e in restores:
        own = (e.cost_c if e.observed else DEFAULT_COST_C) + RESTORE_COST_OFFSET_C
        cost = max(own, prev + RESTORE_TAIL_STEP_C)
        out.append(dataclasses.replace(e, cost_c=cost))
        prev = cost
    return out


def clean_reading(
    reading: str,
    entries: Sequence[Entry],
    topk: int = TOPK,
    displace_max: int = MAX_DISPLACE,
) -> Tuple[List[Entry], List[Tuple[str, str]]]:
    """1 読み分の候補からノイズを落とし、incumbent 優先で topk 件を返す。

    - incumbent は現行辞書の順位（`rank`）とコストをそのまま保つ
    - 復元候補は空き枠にだけ入れる。満杯のときは最弱（コスト最大）の incumbent を
      最大 `displace_max` 件だけ入れ替える（最上位は決して落とさない）

    戻り値は `(残した候補, [(落とした表記, 理由)])`。
    """
    surfaces = [e.surface for e in entries]
    inc: List[Entry] = []
    res: List[Entry] = []
    removed: List[Tuple[str, str]] = []
    for e in entries:
        reason = classify_noise(e.surface, e.observed, surfaces)
        if reason is None:
            (inc if e.incumbent else res).append(e)
        else:
            removed.append((e.surface, reason))

    inc.sort(key=lambda e: (e.rank, e.cost_c, e.surface))
    res.sort(key=lambda e: e.sort_key())

    room = topk - len(inc)
    if room > 0:
        chosen = res[:room]
    else:
        # 満杯: 観測済みの復元候補だけ、**未観測の stub** と入れ替える。
        # 観測済みの incumbent は決して落とさない（`こ→戸` `がん→雁` のような
        # 正当な単漢字が消えて評価が落ちるのを避ける）
        pool = [e for e in res if e.observed][:max(displace_max, 0)]
        drop_pool = [i for i in range(1, len(inc)) if not inc[i].observed]
        k = min(len(pool), len(drop_pool))
        chosen = pool[:k]
        if k:
            drop = sorted(
                drop_pool,
                key=lambda i: (inc[i].cost_c, inc[i].rank, inc[i].surface),
                reverse=True,
            )[:k]
            drop_set = set(drop)
            for i in drop:
                removed.append((inc[i].surface, REASON_DISPLACED))
            inc = [e for i, e in enumerate(inc) if i not in drop_set]

    return _place_restores(inc, chosen), removed


def reading_key(
    reading: str,
    entries: Sequence[Entry],
    *,
    incumbent_readings: frozenset = frozenset(),
) -> Tuple:
    """読みの採用順（小さいほど優先）。50 万読みの上限で落とす順を決める。

    段（tier）の意味:

    - 0: 現行辞書にあり、観測済みの表記を持つ読み（無回帰。必ず残す）
    - 1: 増強（NEologd / Sudachi の頭字語・四字熟語）で新設する読み。件数は
      `max_acronym_readings` / `max_idiom_readings` で上限を切ってあるので、
      未観測の末尾より先に必ず入れる
    - 2: 読みごと欠けていた語（`こまぎり→細切り`）を新設する読み。件数は限られる
    - 3: 現行辞書に無いが、コーパス観測済みの表記を持つ読み（**復元**）
    - 4: 現行辞書にあるが未観測だけの読み（価値が低い。ここから落ちる）
    - 5: どこにも無い未観測の読み（落とす）
    """
    if not entries:
        return (6, 0, 0, len(reading), reading)
    best = min(entries, key=lambda e: e.evidence_key())
    in_ndict = reading in incumbent_readings
    if best.observed:
        if in_ndict:
            return (0, best.cost_c, -best.count, len(reading), reading)
        if any(e.source in ENRICH_SOURCES for e in entries):
            return (1, best.cost_c, -best.count, len(reading), reading)
        if any(e.source == GAP_SOURCE for e in entries):
            return (2, best.cost_c, -best.count, len(reading), reading)
        return (3, best.cost_c, -best.count, len(reading), reading)
    return (4 if in_ndict else 5, best.cost_c, 0, len(reading), reading)


def select_entries(
    by_reading: Dict[str, List[Entry]],
    *,
    topk: int = TOPK,
    max_readings: int = MAX_READINGS,
    incumbent_readings: frozenset = frozenset(),
    displace_max: int = MAX_DISPLACE,
) -> Tuple[Dict[str, List[Entry]], Dict[str, Any]]:
    """読みごとにノイズ除去 + topk を適用し、読み数上限まで採用する。"""
    cleaned: Dict[str, List[Entry]] = {}
    removed: Counter = Counter()
    removed_examples: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    n_before = 0
    for rd in sorted(by_reading):
        entries = by_reading[rd]
        n_before += len(entries)
        kept, dropped = clean_reading(rd, entries, topk, displace_max)
        for surf, reason in dropped:
            removed[reason] += 1
            if len(removed_examples[reason]) < 12:
                removed_examples[reason].append((rd, surf))
        if kept:
            cleaned[rd] = kept

    def key(rd: str, lst: Sequence[Entry]) -> Tuple:
        return reading_key(rd, lst, incumbent_readings=incumbent_readings)

    ranked = sorted(cleaned.items(), key=lambda kv: key(kv[0], kv[1]))
    admitted = dict(ranked[:max_readings])
    evicted = [rd for rd, _ in ranked[max_readings:]]
    tiers_all = Counter(key(rd, lst)[0] for rd, lst in cleaned.items())
    tiers_admitted = Counter(key(rd, lst)[0] for rd, lst in admitted.items())
    stats: Dict[str, Any] = {
        "reading_tiers_all": {str(k): v for k, v in sorted(tiers_all.items())},
        "reading_tiers_admitted": {str(k): v for k, v in sorted(tiers_admitted.items())},
        "entries_before_clean": n_before,
        "entries_after_clean": sum(len(v) for v in cleaned.values()),
        "readings_after_clean": len(cleaned),
        "noise_removed": dict(removed),
        "noise_removed_examples": dict(removed_examples),
        "readings_admitted": len(admitted),
        "readings_evicted": len(evicted),
        "readings_evicted_examples": sorted(evicted)[:20],
    }
    return admitted, stats


# ------------------------------------------------------------------ 増強


def variant_readings(rd: str, surf: str) -> Iterator[str]:
    """標準的な読みの揺れ（`じっぽ↔じゅっぽ` `にほん↔にっぽん`）を列挙する。

    `build_lex_v3.py` と同じ規則（向こうは本モジュールを import するので、
    ここでは循環 import を避けるため独立実装にしている）。
    """
    for src, dst in _VARIANT_RULES:
        if src in rd:
            yield rd.replace(src, dst)
    if surf.startswith("日本"):
        if "にほん" in rd:
            yield rd.replace("にほん", "にっぽん", 1)
        if "にっぽん" in rd:
            yield rd.replace("にっぽん", "にほん", 1)


def _surface_ok(surface: str, *, allow_ascii_acronym: bool = False) -> bool:
    """増強候補として妥当な表記か。"""
    if not surface or len(surface) > MAX_SURFACE_LEN:
        return False
    if is_gloss_surface(surface):
        return False
    if not (has_kanji(surface) or has_katakana(surface)
            or (allow_ascii_acronym and is_ascii_acronym(surface))):
        return False
    return all(ord(c) in _KANA or ord(c) in _KANJI or ord(c) in _SURFACE_EXTRA for c in surface)


def classify_enrichment(surface: str, pos1: str, pos2: str = "") -> Optional[str]:
    """増強候補の種別（'acronym' / 'idiom' / 'general'）を返す。

    - `acronym`: 名詞の ASCII 頭字語（`WOWOW` `NASA`）
    - `idiom`  : 名詞・普通名詞の漢字熟語（`五十歩百歩` のように 4〜6 文字すべて漢字）。
      固有名詞（`大阪市立` のような地名）は熟語ではないので除く
    - `general`: それ以外の一般語（既存の読みの空き枠だけを埋める）。
      固有名詞は NEologd / Wikipedia 側の担当なので除く
    """
    if pos1 in SKIP_POS or pos2 in SKIP_POS:
        return None
    if is_ascii_acronym(surface):
        if pos1 == "名詞" and _surface_ok(surface, allow_ascii_acronym=True):
            return "acronym"
        return None
    if not _surface_ok(surface):
        return None
    if (4 <= len(surface) <= 6 and pos1 == "名詞" and pos2 == "普通名詞"
            and all(ord(c) in _KANJI for c in surface)):
        # 四字熟語とその仲間（`五十歩百歩` は 5 字）。漢字だけの短い普通名詞は
        # 読みが辞書から落ちやすいので、新規読みとして拾う価値がある
        return "idiom"
    if pos2 == "固有名詞":
        return None
    return "general"


def iter_neologd(
    seed_dir: str, exclude: Sequence[str] = NEOLOGD_EXCLUDE
) -> Iterator[Tuple[str, str, str, str, int]]:
    """NEologd seed CSV から `(読み, 表記, 品詞1, 品詞2, MeCab 語コスト)` を列挙する。

    列は `表層形,左ID,右ID,コスト,品詞,品詞細分類1,2,3,活用型,活用形,原形,読み,発音`
    の 13 列。表層形にカンマが入り得るので右から 12 個で split する。
    """
    if not os.path.isdir(seed_dir):
        print(f"[warn] NEologd seed がありません: {seed_dir}", flush=True)
        return
    for name in sorted(os.listdir(seed_dir)):
        if not (name.endswith(".csv") or name.endswith(".csv.xz")):
            continue
        if any(p in name for p in exclude):
            continue
        path = os.path.join(seed_dir, name)
        opener = lzma.open(path, "rt", encoding="utf-8", errors="replace") if path.endswith(".xz") \
            else open(path, encoding="utf-8", errors="replace")
        with opener as f:
            for line in f:
                parts = line.rstrip("\n").rsplit(",", 12)
                if len(parts) != 13:
                    continue
                surf, pos1, pos2, yomi = parts[0], parts[4], parts[5], parts[11]
                if not yomi or yomi == "*":
                    continue
                rd = kata2hira(yomi)
                if not _reading_ok(rd):
                    continue
                try:
                    wcost = int(parts[3])
                except ValueError:
                    wcost = 99999
                yield rd, surf, pos1, pos2, wcost


def iter_sudachi(dict_type: str = "full") -> Iterator[Tuple[str, str, str, str]]:
    """SudachiDict の全エントリから `(読み, 表記, 品詞1, 品詞2)` を列挙する。"""
    try:
        from sudachipy import dictionary
    except ImportError:  # pragma: no cover - 環境依存
        print("[warn] sudachipy が無いので SudachiDict 増強を飛ばします", flush=True)
        return
    try:
        d = dictionary.Dictionary(dict=dict_type)
    except Exception as exc:  # pragma: no cover - 環境依存
        print(f"[warn] SudachiDict({dict_type}) を開けません ({exc})", flush=True)
        if dict_type == "full":
            d = dictionary.Dictionary(dict="core")
        else:
            return
    for m in d.entries():
        pos = m.part_of_speech()
        if pos[0] in SKIP_POS or (len(pos) > 1 and pos[1] == "数詞"):
            continue
        surf = m.surface()
        reading = m.reading_form()
        if not reading or reading == "*":
            continue
        rd = kata2hira(reading)
        if not _reading_ok(rd) or not surf:
            continue
        yield rd, surf, pos[0], (pos[1] if len(pos) > 1 else "")


def collect_enrichment(
    base: Dict[Tuple[str, str], Entry],
    *,
    sudachi_dict: str = "full",
    neologd_dir: str = "data/raw/neologd/seed",
    use_sudachi: bool = True,
    use_neologd: bool = True,
    enrich_budget: int = 60_000,
    enrich_per_reading: int = 3,
    max_acronym_readings: int = 5_000,
    max_idiom_readings: int = 8_000,
) -> Tuple[Dict[Tuple[str, str], Entry], Dict[str, Any]]:
    """一般語・頭字語・四字熟語を増強候補として集める。

    - `acronym` / `idiom` は **新規の読みも追加**する（`わうわう→WOWOW`）。
      追加する読みは MeCab 語コスト（＝出現の強さ）の小さい順に上位だけ
      （`max_acronym_readings` / `max_idiom_readings`）。
    - `general` は **既存の読みの空き枠を埋めるだけ**で、観測済みの候補を押しのけない
      （実際に空き枠があるかは :func:`clean_reading` が判定する）

    戻り値は `(追加候補, 統計)`。
    """
    # 読みごとの観測の強さ（最大頻度）。空き枠は強い読みから埋める
    obs_strength: Dict[str, int] = defaultdict(int)
    for (rd, _s), e in base.items():
        if e.observed and e.count > obs_strength[rd]:
            obs_strength[rd] = e.count
    # 既存の読み（空き枠を埋める対象）と新設してよい読み（頭字語・四字熟語）を分ける
    base_readings = {rd for rd, _s in base}
    out: Dict[Tuple[str, str], Entry] = {}
    # general は「読み -> 候補（質の良い順に最大 enrich_per_reading 件）」
    general: Dict[str, List[Tuple[Tuple, Entry]]] = defaultdict(list)
    # 頭字語・四字熟語は「読み -> [(質, 表記, ソース)]」（質の良い順に最大 enrich_per_reading 件）
    acronym: Dict[str, List[Tuple[Tuple, str, str]]] = defaultdict(list)
    idiom: Dict[str, List[Tuple[Tuple, str, str]]] = defaultdict(list)

    def quality_of(surf: str, pos1: str, wcost: int) -> Tuple:
        return (0 if has_kanji(surf) else 1, wcost, len(surf), surf, pos1)

    sources: List[Tuple[str, Iterator[Tuple[str, str, str, str, int]]]] = []
    if use_neologd:
        sources.append(("neologd", iter_neologd(neologd_dir)))
    if use_sudachi:
        sources.append(
            ("sudachi",
             ((rd, s, p1, p2, SUDACHI_WCOST)
              for rd, s, p1, p2 in iter_sudachi(sudachi_dict)))
        )

    def register(rd: str, surf: str, pos1: str, pos2: str, wcost: int,
                 source: str) -> None:
        kind = classify_enrichment(surf, pos1, pos2)
        if kind is None:
            return
        key = (rd, surf)
        if key in out:
            return
        q = quality_of(surf, pos1, wcost)
        if kind == "general":
            # 空き枠を埋めるのは既存の読みだけ（未観測の読みは増やさない）
            if is_kana_dup(surf, rd):
                return
            if rd in base_readings and key not in base:
                lst = general[rd]
                lst.append((q, Entry(rd, surf, 0, DEFAULT_COST_C, source)))
                if len(lst) > 64:
                    lst.sort(key=lambda t: t[0])
                    del lst[enrich_per_reading:]
            return
        # 現行辞書に既にある pair も登録する（読みの揺れ側 `/じゅっぽ/` を新設するため）
        table = acronym if kind == "acronym" else idiom
        lst = table[rd]
        if len(lst) >= enrich_per_reading:
            # 同じ読みに複数の表記があり得る（`WOWOW` と `WOWWOW`）。質の上位だけ残す
            lst.sort(key=lambda t: t[0])
            if q >= lst[-1][0]:
                return
            lst.pop()
        lst.append((q, surf, source))

    for source, it in sources:
        n_seen = 0
        for rd, surf, pos1, pos2, wcost in it:
            n_seen += 1
            register(rd, surf, pos1, pos2, wcost, source)
        print(f"[info] enrich[{source}]: seen={n_seen:,} acronym_rd={len(acronym):,} "
              f"idiom_rd={len(idiom):,} general_rd={len(general):,}", flush=True)

    # 頭字語・四字熟語: MeCab 語コストの小さい順に上位の読みだけを新規読みとして採用
    def admit(table: Dict[str, List[Tuple[Tuple, str, str]]], limit: int,
              kind: str) -> int:
        n = 0
        for rd, lst in sorted(table.items(), key=lambda kv: kv[1][0][0]):
            if n >= limit:
                break
            added = False
            for q, surf, source in sorted(lst, key=lambda t: t[0]):
                # 読みの揺れ（`じっぽ↔じゅっぽ`）も同じ候補として扱う
                for r in (rd, *variant_readings(rd, surf)):
                    key = (r, surf)
                    if not _reading_ok(r) or key in base or key in out:
                        continue
                    if r in base_readings:
                        # 既存の読みは空き枠を埋める一般語として扱う（順位は動かさない）
                        general[r].append((q, Entry(r, surf, 0, DEFAULT_COST_C, source)))
                        continue
                    out[key] = Entry(r, surf, ENRICH_EVIDENCE_COUNT, DEFAULT_COST_C,
                                     source)
                    base_readings.add(r)
                    added = True
            if added:
                n += 1
        print(f"[info] enrich[{kind}]: admitted_readings={n:,}", flush=True)
        return n

    n_acronym = admit(acronym, max_acronym_readings, "acronym")
    n_idiom = admit(idiom, max_idiom_readings, "idiom")

    # general: コーパス観測のある読みの空き枠だけを埋める（予算順）
    n_general = 0
    for rd in sorted(general, key=lambda r: (-obs_strength[r], r)):
        if n_general >= enrich_budget:
            break
        lst = sorted(general[rd], key=lambda t: t[0])[:enrich_per_reading]
        for _q, entry in lst:
            if n_general >= enrich_budget:
                break
            out[(rd, entry.surface)] = entry
            n_general += 1

    stats = {
        "enrichment_added": len(out),
        "enrichment_general": n_general,
        "enrichment_acronym_readings": n_acronym,
        "enrichment_idiom_readings": n_idiom,
    }
    return out, stats


# ------------------------------------------------------------------ 書き出し


def write_tsv(by_reading: Dict[str, List[Entry]], path: str) -> int:
    """`読み \\t 表記 \\t 頻度 \\t コスト*100` を書く（`build_lex_v3` と同形式）。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rd in sorted(by_reading):
            for e in by_reading[rd]:
                f.write(f"{rd}\t{e.surface}\t{e.count}\t{e.cost_c}\n")
                n += 1
    return n


def write_ndict(by_reading: Dict[str, List[Entry]], path: str) -> None:
    """端末辞書バイナリ（`NDX2`）を書く。`train.export_dict.write_bin` に委譲する。"""
    from train.export_dict import write_bin

    rows: List[Tuple[str, str, int]] = []
    for rd in sorted(by_reading):
        for e in by_reading[rd]:
            rows.append((rd, e.surface, e.cost_c))
    # `write_bin` は読みが連続していることを前提にする（UTF-16 コード単位順）
    rows.sort(key=lambda r: (r[0].encode("utf-16-be"), r[2], r[1].encode("utf-16-be")))
    write_bin(rows, path)


# ------------------------------------------------------------------ main


def build(args: argparse.Namespace) -> Tuple[Dict[str, List[Entry]], Dict[str, Any]]:
    """クレンジング → 復元 → 増強 → 選択 を回して `(読み -> 候補, 統計)` を返す。

    現行 `--ndict-in` を正典として先に読み、そのコスト・順位は決して書き換えない。
    `--frozen` / `--corpus` は観測の証拠（頻度）と、現行辞書に無い語の復元にだけ使う。
    """
    stats: Dict[str, Any] = {}
    displace_max = int(getattr(args, "displace_max", MAX_DISPLACE))
    restore_max_cost_c = int(getattr(args, "restore_max_cost_c", RESTORE_MAX_COST_C))

    # (1) 現行辞書を正典として読む
    nd: Dict[Tuple[str, str], Entry] = {}
    if args.ndict_in and os.path.exists(args.ndict_in):
        nd = load_ndict_entries(args.ndict_in)
    else:
        print(f"[warn] 現行辞書がありません: {args.ndict_in}", flush=True)
    incumbent_readings = {rd for rd, _s in nd}
    stats["ndict_pairs"] = len(nd)
    stats["ndict_readings"] = len(incumbent_readings)

    # (2) frozen / corpus は「観測の証拠」としてだけ読む
    evidence: Dict[Tuple[str, str], Entry] = {}
    for label, path in (("frozen", args.frozen), ("corpus", args.corpus)):
        if not path or not os.path.exists(path):
            print(f"[warn] {label} がありません: {path}", flush=True)
            continue
        ents = load_tsv_entries(path, label)
        n_new = n_up = 0
        for key, e in ents.items():
            cur = evidence.get(key)
            if cur is None:
                evidence[key] = e
                n_new += 1
            else:
                chosen = better_entry(cur, e)
                if chosen is not cur:
                    evidence[key] = chosen
                    n_up += 1
        print(f"[info] {label}: entries={len(ents):,} new={n_new:,} upgraded={n_up:,}",
              flush=True)
    stats["evidence_pairs"] = len(evidence)
    stats["evidence_observed_pairs"] = sum(1 for e in evidence.values() if e.observed)

    base: Dict[Tuple[str, str], Entry] = dict(nd)
    # incumbent には証拠の頻度だけを付ける（コストは v6 のまま）
    n_ev_attached = 0
    for key, e in nd.items():
        ev = evidence.get(key)
        if ev is not None and ev.count > 0:
            base[key] = dataclasses.replace(e, count=ev.count)
            n_ev_attached += 1
    stats["incumbent_with_evidence"] = n_ev_attached
    stats["incumbent_observed"] = sum(
        1 for e in base.values() if e.incumbent and e.observed
    )

    # (3) 復元候補（現行辞書に無い frozen / corpus の表記）
    #     コーパス観測済みはそのまま採用。未観測は「読みごと欠けていて、かつ
    #     ソース側にコーパス由来のコストがある」場合だけ拾う（`こまぎり→細切り`）。
    #     既定コスト（18.0）だけの未観測表記は、辞書サイズを食うだけなので拾わない。
    restored_pairs = 0
    restored_gap = 0
    for key, e in evidence.items():
        if key in base:
            continue
        if is_gloss_surface(e.surface) or is_kana_dup(e.surface, e.reading):
            continue
        if e.observed:
            base[key] = e
            restored_pairs += 1
        elif (e.reading not in incumbent_readings
              and e.cost_c != DEFAULT_COST_C
              and e.cost_c <= restore_max_cost_c):
            # 読みの穴を埋める 1 件。外部辞書に存在する証拠として頻度 1 を与える
            base[key] = dataclasses.replace(e, count=ENRICH_EVIDENCE_COUNT,
                                            source=GAP_SOURCE)
            restored_pairs += 1
            restored_gap += 1
    stats["candidates_restored"] = restored_pairs
    stats["candidates_restored_gap"] = restored_gap

    # (4) 増強（頭字語・四字熟語・一般語）
    enriched, enr_stats = collect_enrichment(
        base,
        sudachi_dict=args.sudachi_dict,
        neologd_dir=args.neologd_dir,
        use_sudachi=not args.no_sudachi,
        use_neologd=not args.no_neologd,
        enrich_budget=args.enrich_budget,
        enrich_per_reading=args.enrich_per_reading,
        max_acronym_readings=args.max_acronym_readings,
        max_idiom_readings=args.max_idiom_readings,
    )
    stats.update(enr_stats)
    for key, e in enriched.items():
        base.setdefault(key, e)
    stats["entries_after_enrich"] = len(base)

    by_reading: Dict[str, List[Entry]] = defaultdict(list)
    for e in base.values():
        by_reading[e.reading].append(e)

    admitted, sel_stats = select_entries(
        by_reading,
        topk=args.topk,
        max_readings=args.max_readings,
        incumbent_readings=frozenset(incumbent_readings),
        displace_max=displace_max,
    )
    stats.update(sel_stats)

    # 現行辞書との差分
    out_map = {(rd, e.surface): e for rd, lst in admitted.items() for e in lst}
    out_pairs = set(out_map)
    nd_pairs = set(nd)
    restored = sorted(p for p in out_pairs - nd_pairs if out_map[p].observed)
    lost = nd_pairs - out_pairs
    stats["pairs_out"] = len(out_pairs)
    stats["pairs_restored"] = len(out_pairs - nd_pairs)
    stats["pairs_restored_observed"] = len(restored)
    stats["pairs_lost"] = len(lost)
    stats["pairs_restored_observed_examples"] = [f"{r}\t{s}" for r, s in restored[:20]]
    stats["pairs_lost_examples"] = [f"{r}\t{s}" for r, s in sorted(lost)[:20]]
    # incumbent のコストが 1 件でも変わっていないことの自己検証
    n_cost_changed = sum(
        1 for (rd, s), e in nd.items()
        if (rd, s) in out_map and out_map[(rd, s)].cost_c != e.cost_c
    )
    stats["incumbent_cost_changed"] = n_cost_changed
    return admitted, stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="読み→表記辞書 v6 のクレンジング・復元・増強（現行辞書を正典にする）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--frozen", default="data/lexicon_v3_frozen.tsv")
    ap.add_argument("--corpus", default="data/lexicon_v3corpus.tsv")
    ap.add_argument("--ndict-in", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--out-dir", default="logs/dict_v6_clean")
    ap.add_argument("--sudachi-dict", default="full", choices=["full", "core"])
    ap.add_argument("--neologd-dir", default="data/raw/neologd/seed")
    ap.add_argument("--no-sudachi", action="store_true")
    ap.add_argument("--no-neologd", action="store_true")
    ap.add_argument("--topk", type=int, default=TOPK)
    ap.add_argument("--max-readings", type=int, default=MAX_READINGS)
    ap.add_argument("--displace-max", type=int, default=MAX_DISPLACE,
                    help="読みが満杯のときに入れ替える最弱 incumbent の最大件数（0 で無効）")
    ap.add_argument("--restore-max-cost-c", type=int, default=RESTORE_MAX_COST_C,
                    help="未観測の復元候補として採る frozen/corpus 側のコスト上限")
    ap.add_argument("--enrich-budget", type=int, default=60_000,
                    help="Sudachi 一般語で空き枠を埋める総数（端末サイズを保つため）")
    ap.add_argument("--enrich-per-reading", type=int, default=3,
                    help="1 読みあたりに足す一般語の上限")
    ap.add_argument("--max-acronym-readings", type=int, default=5_000,
                    help="頭字語で新設する読みの上限（NEologd コスト順）")
    ap.add_argument("--max-idiom-readings", type=int, default=8_000)
    ap.add_argument("--out-json", default="logs/dict_v6_clean/stats.json")
    args = ap.parse_args()

    by_reading, stats = build(args)
    tsv_path = os.path.join(args.out_dir, "lexicon_v6_clean.tsv")
    bin_path = os.path.join(args.out_dir, "lexicon.ndict")
    n_rows = write_tsv(by_reading, tsv_path)
    write_ndict(by_reading, bin_path)
    stats["tsv_rows"] = n_rows
    stats["tsv_path"] = tsv_path
    stats["ndict_path"] = bin_path
    stats["tsv_mb"] = round(os.path.getsize(tsv_path) / 1e6, 2)
    stats["ndict_mb"] = round(os.path.getsize(bin_path) / 1e6, 2)
    stats["readings"] = len(by_reading)
    stats["entries"] = n_rows

    print("\n=== dict_v6_clean ===", flush=True)
    for key in ("readings", "entries", "tsv_mb", "ndict_mb", "noise_removed",
                "pairs_restored", "pairs_restored_observed", "pairs_lost",
                "readings_evicted", "reading_tiers_admitted", "enrichment_added",
                "enrichment_general", "enrichment_acronym_readings",
                "incumbent_cost_changed"):
        print(f"  {key:26s}: {stats.get(key)}", flush=True)
    for reason, examples in (stats.get("noise_removed_examples") or {}).items():
        print(f"  - {reason}: {examples[:5]}", flush=True)

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
