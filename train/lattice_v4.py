"""変換エンジン v4: ラティス生成・全ラティス BERT 融合ビーム探索・端末アセット読み込み。

背景（`/tmp/nay/REPORT.md` の分析）で判明した 4 つの構造欠陥を、1 か所で切り替え
られるようにまとめたモジュール。`train/evaluate_v2.py` / `train/evaluate_bigram.py`
/ `train/cli.py` / `train/verify_improvements.py` から共用する。

* 重複する 1 文字未知語弧の抑止（`dedup_unk`）
  `bigram` 生成では `conn(prev, surface)` が弧コストを**置換**するため、辞書弧と
  未知語弧が完全同コストのクローンになり、ビームが重複仮説で埋まる。
* `MAX_SPAN_LEN`（既定 24。16 と比較できる）
* 英語弧の扱い（`english` / `english_mode`。既定は `off` = ラティスに入れない）
* 全ラティス BERT 融合探索（`score_lattice` + `fuse_extra` + `beam_search`）
  1 文 1 回の ONNX forward で全スパンの `log_softmax` を取り、`-β·logP` を弧コストに
  足したまま bigram ビーム探索する（N-best の外に正解が落ちる問題を解消）。

`Arc` / `Candidate` / `Lexicon` は `train.conv` のものを使う（互換のため）。
"""

from __future__ import annotations

import array
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from train.conv import Arc, Candidate, Lexicon
from train.numeral import numeral_spans

MAX_SPAN_LEN = 24
MAX_CANDIDATES = 8  # ONNX の cand 軸は 8 固定（scorer.onnx: cand_ids [B,W,8,12]）
UNK_COST = 25.0


# ---------------------------------------------------------------------------
# 端末同梱アセット（lexicon.ndict / bigram.bin）の読み込み
# ---------------------------------------------------------------------------


def _utf16(u: "array.array", a: int, b: int) -> str:
    return array.array("H", u[a:b]).tobytes().decode("utf-16-le", errors="replace")


class NdictLexicon:
    """`android/app/src/main/assets/dict/lexicon.ndict` のリーダ。

    `Lexicon` と同じ `.spans(reading)` / `.entries` / `.unk_cost` を持つ。
    コストは `cost_int / 100`（端末の `Dictionary.costOf` と同じ）。
    """

    def __init__(self, path: str, topk: int = MAX_CANDIDATES, unk_cost: float = UNK_COST):
        b = open(path, "rb").read()
        (magic, _ver, rc, ec, mrl, rchar, rclen, sch, schlen,
         roff, estart, ecnt, soff, coff) = struct.unpack("<4s13I", b[:56])
        if magic not in (b"NDIC", b"NDCT", b"NICT"):
            # マジックは版によって揺れるので致命的には扱わない（構造だけ検証）
            pass
        ro = array.array("I"); ro.frombytes(b[roff:roff + 4 * (rc + 1)])
        es = array.array("I"); es.frombytes(b[estart:estart + 4 * rc])
        en = array.array("H"); en.frombytes(b[ecnt:ecnt + 2 * rc])
        so = array.array("I"); so.frombytes(b[soff:soff + 4 * (ec + 1)])
        cs = array.array("h"); cs.frombytes(b[coff:coff + 2 * ec])
        ru = array.array("H"); ru.frombytes(b[rchar:rchar + 2 * rclen])
        su = array.array("H"); su.frombytes(b[sch:sch + 2 * schlen])

        self.entries: Dict[str, List[Candidate]] = {}
        for i in range(rc):
            r = _utf16(ru, ro[i], ro[i + 1])
            cands = [
                Candidate(_utf16(su, so[es[i] + k], so[es[i] + k + 1]), 0, cs[es[i] + k] / 100.0)
                for k in range(en[i])
            ]
            cands.sort(key=lambda c: c.cost)
            self.entries[r] = cands[:topk]
        self.unk_cost = unk_cost
        self.max_len = mrl
        self.topk = topk
        self.trie: Dict[str, Any] = {}
        for reading in self.entries:
            node = self.trie
            for ch in reading:
                node = node.setdefault(ch, {})
            node[""] = reading

    def candidates(self, reading: str) -> List[Candidate]:
        return self.entries.get(reading, [])

    def spans(self, reading: str) -> List[Tuple[int, int, List[Candidate]]]:
        n = len(reading)
        res: List[Tuple[int, int, List[Candidate]]] = []
        for i in range(n):
            node = self.trie
            j = i
            while j < n and reading[j] in node:
                node = node[reading[j]]
                j += 1
                r = node.get("")
                if r is not None:
                    res.append((i, j, self.entries[r]))
        return res


class BinBigramLM:
    """`android/app/src/main/assets/dict/bigram.bin` のリーダ（端末と同じ二分探索）。"""

    def __init__(self, path: str):
        b = open(path, "rb").read()
        magic, _ver, V, P = struct.unpack("<4i", b[:16])
        off = 16
        starts = array.array("i"); starts.frombytes(b[off:off + 4 * (V + 1)]); off += 4 * (V + 1)
        rights = array.array("i"); rights.frombytes(b[off:off + 4 * P]); off += 4 * P
        costs = array.array("h"); costs.frombytes(b[off:off + 2 * P]); off += 2 * P
        words = b[off:].decode("utf-8").split("\n")
        self.words = [w for w in words if w != ""][:V]
        self.word_id = {w: i for i, w in enumerate(self.words)}
        self.table_size = P
        self.magic = hex(magic)
        # 線形探索を避けるため、prev ごとの (rights, costs) を Python 側で持つ
        self._starts = starts
        self._rights = rights
        self._costs = costs

    def conn(self, prev: Optional[str], cur: str, backoff: float = 0.0) -> Optional[float]:
        if prev is None:
            return None
        p = self.word_id.get(prev)
        c = self.word_id.get(cur)
        if p is None or c is None:
            return None
        lo, hi = self._starts[p], self._starts[p + 1] - 1
        rights = self._rights
        while lo <= hi:
            mid = (lo + hi) >> 1
            r = rights[mid]
            if r < c:
                lo = mid + 1
            elif r > c:
                hi = mid - 1
            else:
                return self._costs[mid] / 100.0
        return None


class TSVBigramLM:
    """`BigramLM`（TSV）を `conn(prev, cur, backoff)` 互換にする薄いラッパ。"""

    def __init__(self, inner: Any):
        self.inner = inner
        self.words = inner.words
        self.word_id = inner.word_id
        self.table_size = len(inner.table)

    def conn(self, prev: Optional[str], cur: str, backoff: float = 0.0) -> Optional[float]:
        return self.inner.conn(prev, cur, backoff)


def load_english(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2:
                    out[p[0]] = p[1]
    except FileNotFoundError:
        return {}
    return out


# ---------------------------------------------------------------------------
# ラティス構築
# ---------------------------------------------------------------------------


def build_arcs(
    read: str,
    spans_iter: Iterable[Tuple[int, int, Sequence[Candidate]]],
    *,
    max_span_len: int = MAX_SPAN_LEN,
    max_candidates: int = MAX_CANDIDATES,
    unk_cost: float = UNK_COST,
    dedup_unk: bool = True,
    unk_extra: float = 0.0,
    english: Optional[Dict[str, str]] = None,
    english_cost: float = 4.0,
    english_mode: str = "off",
    numeral: bool = True,
    numeral_cost: float = 12.0,
) -> Tuple[int, Dict[int, List[Arc]]]:
    """開始位置 -> 弧リスト。`read` はひらがな読み。

    * `dedup_unk=True`: `(i, i+1)` に同じ表記の辞書弧があるとき未知語弧を足さない
      （現行端末のバグの修正。既定）。
    * `unk_extra`: 未知語弧の `Arc.extra`。`evaluate_v2.py` の二重計上を再現したい
      ときだけ `unk_cost` を渡す。
    * `english_mode`: `"off"` / `"fixed"`（`english_cost` 一定）/ `"len"`（`c·len`）。
      現行端末は `"fixed"`、4.00 nat。
    """
    n = len(read)
    by_start: Dict[int, List[Arc]] = {}
    seen_span: Dict[Tuple[int, int], set] = {}

    for i, j, cands in spans_iter:
        if j - i > max_span_len:
            continue
        lst = by_start.setdefault(i, [])
        seen = seen_span.setdefault((i, j), set())
        for c in cands[:max_candidates]:
            if c.surface in seen:  # 同一スパン内の同一表記は 1 本に潰す
                continue
            seen.add(c.surface)
            lst.append(Arc(i, j, c))

    if english and english_mode != "off":
        for i in range(n):
            hi = min(n, i + max_span_len)
            for j in range(i + 1, hi + 1):
                en = english.get(read[i:j])
                if en is None:
                    continue
                if english_mode == "len":
                    cost = min(6.0 * (j - i), 25.0)
                else:
                    cost = english_cost
                by_start.setdefault(i, []).append(
                    Arc(i, j, Candidate(en, 0, cost))
                )

    if numeral:
        for i, j, digits, _is_comp in numeral_spans(
            read, max_span_len=max_span_len, include_single=False
        ):
            seen = seen_span.setdefault((i, j), set())
            if len(seen) < max_candidates and digits not in seen:
                seen.add(digits)
                by_start.setdefault(i, []).append(
                    Arc(i, j, Candidate(digits, 0, numeral_cost))
                )

    for i in range(n):
        ch = read[i]
        if dedup_unk and ch in seen_span.get((i, i + 1), ()):  # 空集合なら False
            continue
        by_start.setdefault(i, []).append(
            Arc(i, i + 1, Candidate(ch, 1, unk_cost), unk_extra)
        )
    return n, by_start


def lattice_spans(
    by_start: Dict[int, List[Arc]], max_candidates: int = MAX_CANDIDATES
) -> Dict[Tuple[int, int], List[Candidate]]:
    """弧からスパンごとの候補リスト（表記の重複なし・出現順）を作る。"""
    spans: Dict[Tuple[int, int], List[Candidate]] = {}
    for i in sorted(by_start):
        for a in by_start[i]:
            key = (a.start, a.end)
            lst = spans.setdefault(key, [])
            if len(lst) >= max_candidates:
                continue
            if any(c.surface == a.cand.surface for c in lst):
                continue
            lst.append(a.cand)
    return spans


# ---------------------------------------------------------------------------
# BERT 全ラティス採点
# ---------------------------------------------------------------------------


def score_lattice_logits(
    scorer: Any,
    ctx: str,
    read: str,
    spans: Dict[Tuple[int, int], List[Candidate]],
    k: int = MAX_CANDIDATES,
    chunk: int = 256,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """ラティスの全スパンの生 logit を 1 回の forward 群で取る。

    `scorer` は `mode="logit"`（`evaluate_v2.OnnxScorer`）であること。生 logit を
    残しておけば、`logp_topk()` で K=8 / K=4 の `log_softmax` を**同じ forward から**
    何通りでも作り直せる（Stage C の派生設定で計算を共有するため）。
    """
    keys = list(spans.keys())
    if not keys:
        return {}
    req = [(s, e, list(spans[(s, e)][:k])) for s, e in keys]
    lps = scorer.span_logprobs(ctx, read, req, chunk=chunk)
    out: Dict[Tuple[int, int], Dict[str, float]] = {}
    for (s, e), lg in zip(keys, lps):
        cands = spans[(s, e)][:k]
        out[(s, e)] = {c.surface: float(lg[i]) for i, c in enumerate(cands)}
    return out


def logp_topk(
    logits: Dict[Tuple[int, int], Dict[str, float]], k: int = MAX_CANDIDATES
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """生 logit から、スパン内で上位 k 表記だけを使った `log_softmax` を作る。

    ONNX は候補軸が 8 固定で、`log_softmax` は有効候補だけで取る（`span_logprobs`
    が `cand_mask` で外す）。したがって上位 4 表記に絞った場合の `logP` は
    「8 候補の logit のうち上 4 つだけで正規化」と等しい。forward をやり直さずに
    K の比較ができる。
    """
    out: Dict[Tuple[int, int], Dict[str, float]] = {}
    for key, d in logits.items():
        items = list(d.items())[:k]
        if not items:
            continue
        vals = [v for _, v in items]
        m = max(vals)
        lse = m + math.log(sum(math.exp(v - m) for v in vals))
        out[key] = {s: v - lse for s, v in items}
    return out


def score_lattice(
    scorer: Any,
    ctx: str,
    read: str,
    spans: Dict[Tuple[int, int], List[Candidate]],
    k: int = MAX_CANDIDATES,
    chunk: int = 256,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """ラティスの全スパンを 1 回の forward 群で採点し、表記ごとの logP を返す。

    `log_softmax` はスパンの有効候補集合に対して取るので、候補が 1 個だけのスパンは
    `logP = 0.0` になる（モデル側の性質。N-best 限定採点でも同じなので、これは
    「採点範囲を広げれば直る」種類の問題ではない）。
    """
    return logp_topk(score_lattice_logits(scorer, ctx, read, spans, k, chunk), k)


def fuse_extra(
    logp: Dict[Tuple[int, int], Dict[str, float]],
    beta: float,
    center: str = "max",
) -> Dict[Tuple[int, int], Dict[str, float]]:
    """`-β·logP` を弧コストに足すための辞書にする。

    `center` はスパン内の基準値の取り方。**既定は `max`（有効候補の中で最良の
    `logP` を 0 にそろえる）**。理由: ONNX はスパンの候補集合に対して
    `log_softmax` を取るので、辞書候補が 1 個だけのスパンは必ず `logP=0.0` に
    なり、8 候補のスパンは `-1〜-3` になる。そのまま足すと「候補が多いスパンほど
    不利」という分割への偏り（複合語を好む）が生まれ、融合探索がベースラインより
    悪化する。候補集合をそろえて（スパン内の相対的な好みだけを見る）ことで、
    スパン間で比較可能な再ランク信号になる（実測でもこの変形が必須だった）。

    * `"max"`  : スパン内最良を 0（最良候補だけが無罰、ほかは差だけ罰）
    * `"mean"` : スパン内平均を 0
    * `"none"` : 生の `-β·logP`（旧来の素朴な足し算。比較用）
    """
    out: Dict[Tuple[int, int], Dict[str, float]] = {}
    for key, d in logp.items():
        if not d:
            continue
        if center == "max":
            ref = max(d.values())
        elif center == "mean":
            ref = sum(d.values()) / len(d)
        elif center == "none":
            ref = 0.0
        else:
            raise ValueError(f"unknown center: {center}")
        out[key] = {s: -beta * (lp - ref) for s, lp in d.items()}
    return out


# ---------------------------------------------------------------------------
# 後ろ向き Viterbi（Lookahead 用の残余コスト）
# ---------------------------------------------------------------------------


def backward_costs(n: int, by_start: Dict[int, List[Arc]]) -> List[float]:
    """h[i] = 位置 i から末尾までの最小弧コスト和（unigram）。"""
    INF = float("inf")
    h = [INF] * (n + 1)
    h[n] = 0.0
    for i in range(n - 1, -1, -1):
        best = INF
        for a in by_start.get(i, ()):
            c = a.cost + h[a.end]
            if c < best:
                best = c
        h[i] = best
    return h


# ---------------------------------------------------------------------------
# ビーム探索（unigram / bigram / BERT 融合）
# ---------------------------------------------------------------------------

State = Tuple[float, Optional[str], str, Tuple[Arc, ...]]


def beam_search(
    n: int,
    by_start: Dict[int, List[Arc]],
    *,
    beam: int = 32,
    want: int = 48,
    lm: Optional[Any] = None,
    delta: Optional[float] = None,
    extra: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None,
    dedup: bool = False,
    lookahead: bool = False,
    slack: float = 0.0,
    bucket_limit: Optional[int] = None,
    dedup_surfaces: Optional[bool] = None,
) -> List[List[Arc]]:
    """ビーム探索。

    * `lm is None` → unigram（弧コストのみ）
    * `lm is not None and delta is not None` → bigram 生成
      （観測済み連接は `conn` に**置換**、未観測は `arc.cost + delta`。端末と同じ式）
    * `extra` → 弧コストに足す追加コスト（`-β·logP`）。bigram 置換の後で足す。
    * `dedup` → `(直前の表記, 出力表記)` が同一の状態を 1 本に再結合する。
    * `lookahead` → 後ろ向き Viterbi `h[i]` を使い、`cost + 0.5·h[i]` が暫定最良を
      `slack` 以上に超える状態を捨てる（ヒューリスティック。到達率への影響を測る用）。
    * `bucket_limit` → 位置ごとのバケツを上位 N 本に絞る（None は絞らない = 厳密）。

    `dedup=False, extra=None, lookahead=False` のとき、従来の
    `evaluate_bigram.beam_search_bigram` と完全に同じ結果になる。
    """
    if n <= 0:
        return []
    if dedup_surfaces is None:
        dedup_surfaces = dedup
    # delta >= 1e8 は「bigram を使わない」の慣用表現（evaluate_bigram の旧 API）
    use_bigram = lm is not None and delta is not None and delta < 1e8
    h = backward_costs(n, by_start) if lookahead else None
    best_complete = float("inf")

    buckets: List[Any] = [None] * (n + 1)
    buckets[0] = {(None, ""): (0.0, None, "", ())} if dedup else [(0.0, None, "", ())]

    for i in range(n):
        cur = buckets[i]
        if not cur:
            continue
        states: List[State] = list(cur.values()) if isinstance(cur, dict) else cur
        states.sort(key=lambda s: s[0])
        if h is not None:
            hb = 0.5 * h[i]
            states = [s for s in states[:beam] if s[0] + hb <= best_complete + slack]
        else:
            states = states[:beam]

        for cost, prev, surf, path in states:
            rest_cost = cost
            for arc in by_start.get(i, ()):
                c = arc.cost
                if use_bigram:
                    conn = lm.conn(prev, arc.cand.surface, delta)
                    if conn is not None:
                        c = conn
                    elif prev is not None:
                        c = arc.cost + delta
                if extra is not None:
                    d = extra.get((arc.start, arc.end))
                    if d is not None:
                        c += d.get(arc.cand.surface, 0.0)
                ncost = cost + c
                nsurf = surf + arc.cand.surface
                npath = path + (arc,)
                b = buckets[arc.end]
                if b is None:
                    buckets[arc.end] = b = {} if dedup else []
                if dedup:
                    key = (arc.cand.surface, nsurf)
                    old = b.get(key)
                    if old is None or ncost < old[0]:
                        b[key] = (ncost, arc.cand.surface, nsurf, npath)
                else:
                    b.append((ncost, arc.cand.surface, nsurf, npath))
                if arc.end == n and ncost < best_complete:
                    best_complete = ncost

        # 次の位置のバケツが膨らみすぎたら絞る（メモリと速度のため）
        nxt = i + 1
        if bucket_limit and nxt <= n and buckets[nxt] is not None:
            b = buckets[nxt]
            size = len(b)
            if size > bucket_limit:
                vals = list(b.values()) if isinstance(b, dict) else b
                vals.sort(key=lambda s: s[0])
                if isinstance(b, dict):
                    buckets[nxt] = {(v[1], v[2]): v for v in vals[:bucket_limit]}
                else:
                    buckets[nxt] = vals[:bucket_limit]

    last = buckets[n]
    if not last:
        return []
    vals: List[State] = list(last.values()) if isinstance(last, dict) else last
    vals.sort(key=lambda s: s[0])
    paths: List[List[Arc]] = []
    seen: set = set()
    for _c, _p, surf, path in vals:
        if dedup_surfaces and surf in seen:
            continue
        seen.add(surf)
        paths.append(list(path))
        if len(paths) >= want:
            break
    return paths


def path_surface(path: Sequence[Arc]) -> str:
    return "".join(a.cand.surface for a in path)


def bias_arcs(
    by_start: Dict[int, List[Arc]],
    logp: Dict[Tuple[int, int], Dict[str, float]],
    bias: float,
    center: str = "max",
) -> Tuple[Dict[int, List[Arc]], Dict[Tuple[int, int, str], float]]:
    """探索専用の弧集合。`cost - bias·logP_centered` で並べ替え用のコピーを作る。

    返す 2 番目の辞書は `(start, end, 表記) -> 元の弧コスト`。生成に使った
    ソフトな重みを最終順位に二重適用しないため、採点時は元のコストに戻す
    （`rescore_paths`）。

    `bias` が負のときは `logP` を不利に働かせる（比較用）。
    """
    orig: Dict[Tuple[int, int, str], float] = {}
    refs: Dict[Tuple[int, int], float] = {}
    for key, d in logp.items():
        if not d:
            continue
        if center == "max":
            refs[key] = max(d.values())
        elif center == "mean":
            refs[key] = sum(d.values()) / len(d)
        else:
            refs[key] = 0.0
    out: Dict[int, List[Arc]] = {}
    for i, arcs in by_start.items():
        lst: List[Arc] = []
        for a in arcs:
            orig[(a.start, a.end, a.cand.surface)] = a.cost
            d = logp.get((a.start, a.end))
            if d is not None and a.cand.surface in d:
                delta_cost = -bias * (d[a.cand.surface] - refs[(a.start, a.end)])
            else:
                delta_cost = 0.0
            lst.append(Arc(a.start, a.end, a.cand, a.extra + delta_cost))
        out[i] = lst
    return out, orig


def rescore_paths(
    paths: Sequence[Sequence[Arc]],
    lm: Optional[Any],
    logp: Dict[Tuple[int, int], Dict[str, float]],
    beta: float,
    delta: Optional[float],
    orig_cost: Dict[Tuple[int, int, str], float],
    center: str = "max",
) -> List[List[Arc]]:
    """生成に使った弧（コスト改変済）ではなく、元のコストで最終順位を付ける。

    `c = (conn または 元の弧コスト(+delta)) - beta·logP_centered` を経路ごとに和算。
    """
    refs: Dict[Tuple[int, int], float] = {}
    for key, d in logp.items():
        if not d:
            continue
        if center == "max":
            refs[key] = max(d.values())
        elif center == "mean":
            refs[key] = sum(d.values()) / len(d)
        else:
            refs[key] = 0.0
    use_bigram = lm is not None and delta is not None and delta < 1e8
    scored: List[Tuple[float, List[Arc]]] = []
    for p in paths:
        c = 0.0
        prev: Optional[str] = None
        for a in p:
            base = orig_cost.get((a.start, a.end, a.cand.surface), a.cost)
            if use_bigram:
                conn = lm.conn(prev, a.cand.surface, delta)
                if conn is not None:
                    c += conn
                elif prev is not None:
                    c += base + delta
                else:
                    c += base
            else:
                c += base
            d = logp.get((a.start, a.end))
            if d is not None and a.cand.surface in d:
                c += -beta * (d[a.cand.surface] - refs[(a.start, a.end)])
            prev = a.cand.surface
        scored.append((c, list(p)))
    scored.sort(key=lambda x: x[0])
    return [p for _, p in scored]


def rerank_paths(
    paths: Sequence[Sequence[Arc]],
    lm: Optional[Any],
    logp: Dict[Tuple[int, int], Dict[str, float]],
    beta: float,
    default_logp: float = -6.0,
) -> List[List[Arc]]:
    """後段再ランク（`evaluate_v2.rank_paths` と同じ式）。"""
    scored: List[Tuple[float, List[Arc]]] = []
    for p in paths:
        c = 0.0
        prev: Optional[str] = None
        for a in p:
            conn = lm.conn(prev, a.cand.surface, 0.0) if lm is not None else None
            c += a.cost if conn is None else conn
            c += -beta * logp.get((a.start, a.end), {}).get(a.cand.surface, default_logp)
            prev = a.cand.surface
        scored.append((c, list(p)))
    scored.sort(key=lambda x: x[0])
    return [p for _, p in scored]


def head_word(path: Sequence[Arc]) -> str:
    return path[0].cand.surface if path else ""
