"""BOS（文頭）bigram の効果を厳密に測る（Stage B / Stage C × 100k / 200k）。

`train/lattice_v4.py` は**編集せず** import する。`lattice_v4.beam_search` は
文頭（`prev is None`）の弧コストを `lm.conn(None, surf, delta)` で引き、`None` が
返ると素の `arc.cost` をそのまま使う（`elif prev is not None` が成立しないため）。
この性質を使い、文頭だけ `-log P(w0|<BOS>)` を返す `HeadBOSLM` を差し込む。

測る Stage（`train/verify_improvements.py` と同じ定義）
--------------------------------------------------------
Stage B : Stage A + 「辞書全候補で log_softmax」したスパン評点を N-best に後段適用
Stage C : Stage A + 全ラティス BERT 融合探索（K=8, 生成バイアス bias, 最終重み beta）

文頭コストの式（dev で選ぶ）
----------------------------
従来の文頭コストは unigram（辞書の弧コスト, 実測 平均 9.55 nat）。BOS bigram は
`-log P(w0|<BOS>)`（実測 平均 8.29 nat）で**ほぼ同スケール**。次を比較する:

===============  =========================================================
`arc_only`       文頭も従来どおり `arc.cost`（BOS を無視 = 基準線）
`arc_delta`      文頭を常に `arc.cost + delta`（BOS 未観測時のフォールバック式）
`bos:f=arc`      観測時 `-log P(w0|BOS)`、未観測時 `arc.cost`
`bos:f=arc+delta` 観測時 `-log P(w0|BOS)`、未観測時 `arc.cost + delta`
`bos_pen`        `-log P(w0|BOS) + pen`（BOS を弱める）
`blend`          `0.5·(-log P(w0|BOS)) + 0.5·arc.cost`
===============  =========================================================

BOS を使う段: `none` / `gen`（探索のみ） / `rerank`（最終順位のみ） / `both`

使い方::

    python -m train.eval_bos_bigram --workers 2 --threads 1
    python -m train.eval_bos_bigram --quick
    python -m train.eval_bos_bigram --reuse-tuning logs/bos_bigram/tuning.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.conv import Arc  # noqa: E402
from train.evaluate_bigram import BigramLM  # noqa: E402
from train.evaluate_rerank import edit_distance  # noqa: E402
from train.evaluate_v2 import (  # noqa: E402
    OnnxScorer,
    _r,
    gold_info,
    path_boundaries,
    path_surface,
)
from train.train import load_lexicon  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(HERE, "logs/bos_bigram")
BOS_TOKEN = "<BOS>"

EVAL_SETS: List[Tuple[str, str]] = [
    ("wiki2000", "data/eval/wiki2000.jsonl"),
    ("sns2000", "data/eval/sns2000.jsonl"),
    ("head_prior_wrong", "data/eval/head_prior_wrong.jsonl"),
    ("suru_amb", "data/eval/suru_amb.jsonl"),
]
DEV_SOURCE = "data/valid_v3.jsonl"
DEV_SIZE = 500

STAGE_B = "b"
STAGE_C = "c"


# ---------------------------------------------------------------------------
# 文頭コスト付き bigram LM
# ---------------------------------------------------------------------------


class HeadBOSLM:
    """`prev is None` のときだけ文頭コストを返す bigram LM。

    `beam_search` は `conn` が `None` でなければ**弧コストを置換**する。したがって
    返り値は「文頭弧の**全**コスト」でなければならない（`arc.cost` との差分ではない）。

    `head_cost` は「文頭弧の表記 -> 素の弧コスト」の表（生成に使う弧集合から作る）。
    `mode` / `pen` / `fallback` で文頭コストの式を切り替える。
    """

    __slots__ = ("inner", "words", "word_id", "table_size", "bos_id",
                 "head_cost", "mode", "pen", "delta", "_cache")

    def __init__(
        self,
        inner: Any,
        head_cost: Dict[str, float],
        mode: str = "arc_only",
        pen: float = 0.0,
        delta: float = 2.0,
    ):
        self.inner = inner
        self.words = getattr(inner, "words", [])
        self.word_id = getattr(inner, "word_id", {})
        self.table_size = getattr(inner, "table_size", 0)
        self.bos_id = self.word_id.get(BOS_TOKEN)
        self.head_cost = head_cost
        self.mode = mode
        self.pen = pen
        self.delta = delta
        self._cache: Dict[str, Optional[float]] = {}

    def _bos(self, surf: str) -> Optional[float]:
        if self.bos_id is None:
            return None
        if surf in self._cache:
            return self._cache[surf]
        val = None
        if self.word_id.get(surf) is not None:
            val = self.inner.conn(BOS_TOKEN, surf, 0.0)
        self._cache[surf] = val
        return val

    def head_value(self, surf: str, arc_cost: float) -> Optional[float]:
        """文頭弧の全コスト。`None` は「素の arc.cost を使う」の意。"""
        mode = self.mode
        if mode == "arc_only":
            return None
        if mode == "arc_delta":
            return arc_cost + self.delta
        fallback_delta = mode.endswith("+delta")
        b = self._bos(surf)
        if b is None:
            return arc_cost + self.delta if fallback_delta else arc_cost
        if mode in ("bos", "bos+delta"):
            return b
        if mode == "bos_pen":
            return b + self.pen
        if mode == "blend":
            return 0.5 * b + 0.5 * arc_cost
        raise ValueError(f"unknown head mode: {mode}")

    def conn(self, prev: Optional[str], cur: str, backoff: float = 0.0) -> Optional[float]:
        if prev is not None:
            return self.inner.conn(prev, cur, backoff)
        arc_cost = self.head_cost.get(cur)
        if arc_cost is None:
            return None
        return self.head_value(cur, arc_cost)


class NoHeadLM:
    """文頭は常に未観測（= 素の `arc.cost`）にする薄いラッパ（BOS なし基準線用）。"""

    __slots__ = ("inner", "words", "word_id", "table_size", "bos_id")

    def __init__(self, inner: Any):
        self.inner = inner
        self.words = getattr(inner, "words", [])
        self.word_id = getattr(inner, "word_id", {})
        self.table_size = getattr(inner, "table_size", 0)
        self.bos_id = self.word_id.get(BOS_TOKEN)

    def conn(self, prev: Optional[str], cur: str, backoff: float = 0.0) -> Optional[float]:
        if prev is None:
            return None
        return self.inner.conn(prev, cur, backoff)


def head_cost_table(arcs: Dict[int, List[Arc]]) -> Dict[str, float]:
    """start==0 の弧の「表記 -> 最小の弧コスト」。"""
    out: Dict[str, float] = {}
    for a in arcs.get(0, ()):
        c = a.cand.cost + a.extra
        old = out.get(a.cand.surface)
        if old is None or c < old:
            out[a.cand.surface] = c
    return out


# ---------------------------------------------------------------------------
# bigram アセット
# ---------------------------------------------------------------------------


class BigramAsset:
    def __init__(self, key: str, kind: str, path: str, words_path: str = "", note: str = ""):
        self.key = key
        self.kind = kind
        self.path = path
        self.note = note
        self.path_ok = os.path.exists(path)
        if not self.path_ok:
            self.inner: Any = None
            self.stats = {"key": key, "kind": kind, "path": path, "words": 0,
                          "pairs": 0, "bytes": 0, "has_bos": False,
                          "note": note + " (MISSING)"}
            return
        if kind == "tsv":
            self.inner = BigramLM(path, words_path)
        elif kind == "bin":
            self.inner = lattice_v4.BinBigramLM(path)
        else:
            raise SystemExit(f"unknown bigram kind: {kind}")
        words = getattr(self.inner, "words", [])
        table = getattr(self.inner, "table", None)
        n_pairs = int(getattr(self.inner, "table_size", 0) or 0) if table is None else len(table)
        self.stats = {
            "key": key,
            "kind": kind,
            "path": os.path.relpath(path, HERE),
            "words": len(words),
            "pairs": n_pairs,
            "bytes": os.path.getsize(path),
            "has_bos": self.inner.word_id.get(BOS_TOKEN) is not None,
            "note": note,
        }


ASSETS_SPEC: Dict[str, Tuple[str, str, str, str]] = {
    "bigram_v3": (
        "tsv", "data/bigram_v3.tsv", "data/bigram_words_v3.tsv",
        "既存 100k TSV (BOS なし)",
    ),
    "nobos_100k": (
        "tsv", "logs/bos_bigram/bigram_nobos_100k.tsv",
        "logs/bos_bigram/bigram_words_nobos_100k.tsv",
        "新規 100k・同一条件 (BOS なし)",
    ),
    "bos_100k": (
        "tsv", "logs/bos_bigram/bigram_bos_100k.tsv",
        "logs/bos_bigram/bigram_words_bos_100k.tsv",
        "新規 100k + BOS",
    ),
    "bigram_bin": (
        "bin", "android/app/src/main/assets/dict/bigram.bin", "",
        "端末同梱 200k (BOS なし)",
    ),
    "nobos_200k": (
        "tsv", "logs/bos_bigram/bigram_nobos_200k.tsv",
        "logs/bos_bigram/bigram_words_nobos_200k.tsv",
        "新規 200k・同一条件 (BOS なし)",
    ),
    "bos_200k": (
        "tsv", "logs/bos_bigram/bigram_bos_200k.tsv",
        "logs/bos_bigram/bigram_words_bos_200k.tsv",
        "新規 200k + BOS",
    ),
}


class Assets:
    def __init__(self, key: str):
        kind, path, wpath, note = ASSETS_SPEC[key]
        self.key = key
        self.lex = load_lexicon(os.path.join(HERE, "data/lexicon_v3_frozen.tsv"), 8)
        self.unk_cost = self.lex.unk_cost
        self.bigram = BigramAsset(
            key, kind, os.path.join(HERE, path),
            os.path.join(HERE, wpath) if wpath else "", note,
        )
        self.note = note


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------


class Config:
    __slots__ = (
        "name", "bigram", "stage", "head_mode", "bos_stage", "pen",
        "delta", "beta", "k", "bias", "center", "max_span_len", "dedup_unk",
        "beam", "want",
    )

    def __init__(
        self,
        name: str,
        bigram: str,
        stage: str = STAGE_B,
        head_mode: str = "arc_only",
        bos_stage: str = "none",
        pen: float = 0.0,
        delta: float = 2.0,
        beta: float = 0.5,
        k: int = 8,
        bias: float = 0.0,
        center: str = "none",
        max_span_len: int = lattice_v4.MAX_SPAN_LEN,
        dedup_unk: bool = True,
        beam: int = 32,
        want: int = 48,
    ):
        self.name = name
        self.bigram = bigram
        self.stage = stage
        self.head_mode = head_mode
        self.bos_stage = bos_stage
        self.pen = pen
        self.delta = delta
        self.beta = beta
        self.k = k
        self.bias = bias
        self.center = center
        self.max_span_len = max_span_len
        self.dedup_unk = dedup_unk
        self.beam = beam
        self.want = want

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self.__slots__}


# ---------------------------------------------------------------------------
# 経路コスト（文頭 BOS と BERT を一貫して足す）
# ---------------------------------------------------------------------------


def score_paths(
    paths: Sequence[Sequence[Arc]],
    lm: Any,
    logp: Optional[Dict[Tuple[int, int], Dict[str, float]]],
    beta: float,
    *,
    orig_cost: Optional[Dict[Tuple[int, int, str], float]] = None,
    default_logp: float = -6.0,
) -> List[List[Arc]]:
    """`lm.conn` と `-beta·logP` で経路を採点して並べ替える。

    `lm` が `HeadBOSLM` なら文頭コストが入り、`NoHeadLM` なら従来どおり
    `arc.cost`。`lattice_v4.rescore_paths(center="none")` と同じ式 + 文頭 BOS。

    `orig_cost` は Stage C で `bias_arcs` が返す「バイアス前の弧コスト」表。
    これを渡さないと探索用のバイアスが最終順位に二重適用される。
    """
    scored: List[Tuple[float, List[Arc]]] = []
    for p in paths:
        c = 0.0
        prev: Optional[str] = None
        for a in p:
            conn = lm.conn(prev, a.cand.surface, 0.0)
            if conn is None:
                if orig_cost is not None:
                    c += orig_cost.get((a.start, a.end, a.cand.surface), a.cost)
                else:
                    c += a.cost
            else:
                c += conn
            if logp:
                d = logp.get((a.start, a.end))
                lp = d.get(a.cand.surface, default_logp) if d else default_logp
                c += -beta * lp
            prev = a.cand.surface
        scored.append((c, list(p)))
    scored.sort(key=lambda x: x[0])
    return [p for _, p in scored]


# ---------------------------------------------------------------------------
# 1 文の変換
# ---------------------------------------------------------------------------

# (hyp, gold, head_ok, sent_ok, edit, gold_len, tp, fp, fn,
#  oracle_gen, oracle_final, head_hyp, head_gold)
Row = Tuple[str, str, int, int, int, int, int, int, int, int, int, str, str]


def convert_one(
    rec: Dict[str, Any],
    assets: Assets,
    scorer: Optional[OnnxScorer],
    cfg: Config,
    lat_cache: Optional[Dict[Any, Any]] = None,
    fwd_cache: Optional[Dict[Any, Any]] = None,
) -> Row:
    read, gold, gold_b = gold_info(rec)
    ctx = rec.get("ctx", "")

    lat_key = (cfg.max_span_len, cfg.dedup_unk)
    cached = lat_cache.get(lat_key) if lat_cache is not None else None
    if cached is None:
        n, arcs = lattice_v4.build_arcs(
            read,
            assets.lex.spans(read),
            max_span_len=cfg.max_span_len,
            max_candidates=lattice_v4.MAX_CANDIDATES,
            unk_cost=assets.unk_cost,
            dedup_unk=cfg.dedup_unk,
        )
        if lat_cache is not None:
            lat_cache[lat_key] = (n, arcs)
    else:
        n, arcs = cached

    inner = assets.bigram.inner
    use_gen = cfg.bos_stage in ("gen", "both")
    use_rr = cfg.bos_stage in ("rerank", "both")

    logp: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None
    assert scorer is not None
    fkey = (ctx, read)
    logits = fwd_cache.get(fkey) if fwd_cache is not None else None
    if logits is None:
        logits = lattice_v4.score_lattice_logits(
            scorer, ctx, read, lattice_v4.lattice_spans(arcs),
            k=lattice_v4.MAX_CANDIDATES,
        )
        if fwd_cache is not None:
            fwd_cache[fkey] = logits
    logp = lattice_v4.logp_topk(
        logits, cfg.k if cfg.stage == STAGE_C else lattice_v4.MAX_CANDIDATES
    )

    if cfg.stage == STAGE_C and cfg.bias:
        # 探索専用の弧（`bias·logP` で並べ替え）。採点はバイアス前のコストに戻す。
        gen_arcs, orig_cost = lattice_v4.bias_arcs(arcs, logp, cfg.bias, cfg.center)
    else:
        gen_arcs, orig_cost = arcs, None

    use_gen = cfg.bos_stage in ("gen", "both")
    use_rr = cfg.bos_stage in ("rerank", "both")

    # 文頭コスト表は各段の弧集合から作る（Stage C の弧はコストが違うため）。
    gen_lm: Any = HeadBOSLM(
        inner, head_cost_table(gen_arcs) if use_gen else {},
        cfg.head_mode if use_gen else "arc_only", cfg.pen, cfg.delta,
    )
    paths = lattice_v4.beam_search(
        n, gen_arcs, beam=cfg.beam, want=cfg.want, lm=gen_lm, delta=cfg.delta,
    )
    final = paths
    if paths:
        rr_lm: Any = HeadBOSLM(
            inner, head_cost_table(arcs) if use_rr else {},
            cfg.head_mode if use_rr else "arc_only", cfg.pen, cfg.delta,
        )
        final = score_paths(paths, rr_lm, logp, cfg.beta, orig_cost=orig_cost)

    gen_surfaces = {path_surface(p) for p in paths}
    fin_surfaces = {path_surface(p) for p in final}
    hyp = path_surface(final[0]) if final else ""
    pred_b = path_boundaries(final[0], n) if final else set()
    head = final[0][0].cand.surface if final else ""
    gold_head = rec["words"][0][1] if rec.get("words") else ""
    tp = len(pred_b & gold_b)
    fp = len(pred_b - gold_b)
    fn = len(gold_b - pred_b)
    return (
        hyp, gold,
        int(head == gold_head),
        int(hyp == gold),
        edit_distance(hyp, gold),
        len(gold),
        tp, fp, fn,
        int(gold in gen_surfaces),
        int(gold in fin_surfaces),
        head, gold_head,
    )


# ---------------------------------------------------------------------------
# ワーカー
# ---------------------------------------------------------------------------

_W: Dict[str, Any] = {}


def _worker_run(
    task: Tuple[str, Sequence[Config], Sequence[Dict[str, Any]], int]
) -> Tuple[str, Dict[str, List[Row]]]:
    """1 つの asset について複数設定を回す。

    **メモリは同時に 1 asset だけ**保持する。TSV bigram は 200 万ペアを辞書に
    展開するので 1 つあたり数百 MB になり、複数 asset をキャッシュすると OOM する。
    asset が切り替わったら前のものを捨てて `gc.collect()` する。
    """
    asset_key, cfgs, rows, threads = task
    if _W.get("asset_key") != asset_key:
        _W.pop("assets", None)
        gc.collect()
        _W["asset_key"] = asset_key
        _W["assets"] = Assets(asset_key)
        gc.collect()
    assets = _W["assets"]
    scorer = _W.get("scorer")
    if scorer is None:
        base = os.path.join(HERE, "android/app/src/main/assets")
        scorer = OnnxScorer(
            os.path.join(base, "model/scorer.onnx"),
            os.path.join(base, "model/vocab.txt"),
            threads=threads,
            mode="logit",
        )
        _W["scorer"] = scorer

    out: Dict[str, List[Row]] = {c.name: [] for c in cfgs}
    for rec in rows:
        lat_cache: Dict[Any, Any] = {}
        fwd_cache: Dict[Any, Any] = {}
        for cfg in cfgs:
            out[cfg.name].append(
                convert_one(rec, assets, scorer, cfg, lat_cache, fwd_cache)
            )
    return asset_key, out


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------


def summarize(rows: Sequence[Row]) -> Dict[str, Any]:
    n = max(len(rows), 1)
    tp = sum(r[6] for r in rows)
    fp = sum(r[7] for r in rows)
    fn = sum(r[8] for r in rows)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "num_sentences": len(rows),
        "sent_acc": _r(sum(r[3] for r in rows) / n),
        "cer_micro": _r(sum(r[4] for r in rows) / max(sum(r[5] for r in rows), 1)),
        "head_acc": _r(sum(r[2] for r in rows) / n),
        "oracle": _r(sum(r[10] for r in rows) / n),
        "oracle_gen": _r(sum(r[9] for r in rows) / n),
        "boundary_f1": _r(2 * prec * rec / max(prec + rec, 1e-12)),
    }


def run_group(
    asset_key: str,
    rows: Sequence[Dict[str, Any]],
    cfgs: Sequence[Config],
    workers: int,
    threads: int,
) -> Dict[str, List[Row]]:
    """1 asset を専用のプロセスプールで回す（プール終了で RAM が完全に返る）。"""
    chunk = max(1, (len(rows) + workers - 1) // workers)
    tasks = [
        (asset_key, list(cfgs), rows[i: i + chunk], threads)
        for i in range(0, len(rows), chunk)
    ]
    out: Dict[str, List[Row]] = {c.name: [] for c in cfgs}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _k, part in pool.map(_worker_run, tasks):
            for name, rs in part.items():
                out[name].extend(rs)
    gc.collect()
    return out


def run_mixed(
    rows: Sequence[Dict[str, Any]],
    cfgs: Sequence[Config],
    workers: int,
    threads: int,
) -> Dict[str, List[Row]]:
    """asset ごとに**別々のプール**で実行する（同時に 1 asset しか RAM に載せない）。"""
    by_asset: Dict[str, List[Config]] = {}
    for c in cfgs:
        by_asset.setdefault(c.bigram, []).append(c)
    res: Dict[str, List[Row]] = {}
    for key, cs in by_asset.items():
        res.update(run_group(key, rows, cs, workers, threads))
    return res


def robust_pick(
    res: Dict[str, List[Row]], names: Sequence[str]
) -> Tuple[str, Dict[str, Any]]:
    """dev 前半・後半の文正解率の**悪い方**で選ぶ（選択バイアス対策）。"""
    table: Dict[str, Any] = {}
    for name in names:
        rows = res[name]
        half = len(rows) // 2
        a, b = rows[:half], rows[half:]
        accs = [
            summarize(a)["sent_acc"] if a else 0.0,
            summarize(b)["sent_acc"] if b else 0.0,
        ]
        table[name] = {"half_acc": [_r(x) for x in accs], "full": summarize(rows)}
    best = max(
        names,
        key=lambda n: (min(table[n]["half_acc"]), table[n]["full"]["sent_acc"],
                       -table[n]["full"]["cer_micro"]),
    )
    return best, table


# ---------------------------------------------------------------------------
# dev 校正
# ---------------------------------------------------------------------------


def _log(log: List[Dict[str, Any]], sweep: str, cfg: Config,
         tab: Dict[str, Any]) -> None:
    log.append({
        "sweep": sweep,
        "bigram": cfg.bigram,
        "stage": cfg.stage,
        "head_mode": cfg.head_mode,
        "bos_stage": cfg.bos_stage,
        "pen": cfg.pen,
        "delta": cfg.delta,
        "beta": cfg.beta,
        "bias": cfg.bias,
        "half_acc": tab[cfg.name]["half_acc"],
        "sent_acc": tab[cfg.name]["full"]["sent_acc"],
        "head_acc": tab[cfg.name]["full"]["head_acc"],
        "cer": tab[cfg.name]["full"]["cer_micro"],
    })


HEAD_MODES: List[Tuple[str, float, str]] = [
    # (head_mode, pen, label)
    ("arc_only", 0.0, "arc_only"),
    ("arc_delta", 0.0, "arc_delta"),
    ("bos", 0.0, "bos|f=arc"),
    ("bos+delta", 0.0, "bos|f=arc+delta"),
    ("bos_pen", 0.5, "bos+0.5"),
    ("bos_pen", 1.0, "bos+1.0"),
    ("bos_pen", 2.0, "bos+2.0"),
    ("blend", 0.0, "blend"),
]

# `arc_delta` は `<BOS>` を一切引かない（文頭に一律 delta を足すだけ）ので BOS モードではない。
BOS_MODES = {"bos", "bos+delta", "bos_pen", "blend"}
# 同点のときの優先順位（dev が同点なら「より BOS を使う / より強く効かせる」側を採る）。
BOS_STAGE_PREF = ["both", "rerank", "gen", "none"]


def robust_key(tab: Dict[str, Any], name: str) -> Tuple[float, float, float]:
    """`robust_pick` と同じ順序キー（大きいほど良い）。"""
    t = tab[name]
    return (min(t["half_acc"]), t["full"]["sent_acc"], -t["full"]["cer_micro"])


def pick_pref(
    tab: Dict[str, Any], names: Sequence[str], pref: Optional[Sequence[str]] = None
) -> str:
    """最良キーを取る。同点なら `pref` の順で優先する。"""
    best = max(robust_key(tab, n) for n in names)
    tied = [n for n in names if robust_key(tab, n) == best]
    if len(tied) == 1 or not pref:
        return tied[0]
    for p in pref:
        for n in tied:
            if n == p or n.endswith(f":{p}") or n.endswith(f"_{p}"):
                return n
    return tied[0]


def dev_tune(
    dev: Sequence[Dict[str, Any]],
    workers: int, threads: int,
) -> Dict[str, Any]:
    log: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {"dev_size": len(dev)}
    delta0 = 2.0  # verify_improvements の TSV 系 tuned 値

    # (1) 文頭コストの式（BOS 100k, Stage B, bos_stage=both で最大効果を見る）
    hcfgs = [
        Config(name=f"h:{label}", bigram="bos_100k", stage=STAGE_B,
               head_mode=mode, bos_stage="both", pen=pen, delta=delta0, beta=0.5)
        for mode, pen, label in HEAD_MODES
    ]
    hres = run_mixed(dev, hcfgs, workers, threads)
    bh, htab = robust_pick(hres, [c.name for c in hcfgs])
    for c in hcfgs:
        _log(log, "head_mode", c, htab)
    best_h = next(c for c in hcfgs if c.name == bh)
    out["head_mode"] = best_h.head_mode
    out["pen"] = best_h.pen
    out["head_mode_label"] = next(
        lb for m, pn, lb in HEAD_MODES if m == best_h.head_mode and pn == best_h.pen
    )
    out["head_mode_dev_acc"] = htab[bh]["full"]["sent_acc"]
    out["head_mode_dev_head"] = htab[bh]["full"]["head_acc"]
    out["head_mode_dev_cer"] = htab[bh]["full"]["cer_micro"]
    bos_mode, bos_pen = best_h.head_mode, best_h.pen

    # (2) 「BOS をどこで使うか」.
    #
    # 重要: `arc_delta` は `<BOS>` を引かないので BOS モードではない。(1) で
    # `arc_only` か `arc_delta` が勝った場合、(1) は「BOS を使わない」を選んだ
    # ことになる。しかし本タスクの目的は「BOS を入れる価値があるか / 入れるなら
    # どの段か」を測ることなので、**`<BOS>` を実際に引く最良の文頭式**でも同じ
    # 比較を行い、どちらを採るかは dev の文正解率で決める。
    head_on = [c for c in hcfgs if c.head_mode in BOS_MODES]
    bh_on, htab_on = robust_pick(hres, [c.name for c in head_on])
    best_h_on = next(c for c in head_on if c.name == bh_on)
    mode_on, pen_on = best_h_on.head_mode, best_h_on.pen
    out["head_mode_on"] = mode_on
    out["pen_on"] = pen_on
    out["head_mode_on_label"] = next(
        lb for m, pn, lb in HEAD_MODES if m == mode_on and pn == pen_on
    )
    out["head_mode_on_dev_acc"] = htab_on[bh_on]["full"]["sent_acc"]
    out["head_mode_on_dev_head"] = htab_on[bh_on]["full"]["head_acc"]
    out["head_mode_on_dev_cer"] = htab_on[bh_on]["full"]["cer_micro"]

    # BOS を有効にする文頭式で 4 段を比較する（BOS を引かない式だと 4 段が同値になる）。
    scfgs = [
        Config(name=f"s:{st}", bigram="bos_100k", stage=STAGE_B, head_mode=mode_on,
               bos_stage=st, pen=pen_on, delta=delta0, beta=0.5)
        for st in ("none", "gen", "rerank", "both")
    ]
    sres = run_mixed(dev, scfgs, workers, threads)
    # 実測の集計（`robust_pick` と同じ「前半・後半の悪い方」を鍵にする）
    stab = {}
    for c in scfgs:
        rows = sres[c.name]
        half = len(rows) // 2
        a, b = rows[:half], rows[half:]
        stab[c.name] = {
            "half_acc": [_r(summarize(a)["sent_acc"]), _r(summarize(b)["sent_acc"])],
            "full": summarize(rows),
        }
    bs = pick_pref(stab, [c.name for c in scfgs], BOS_STAGE_PREF)
    for c in scfgs:
        _log(log, "bos_stage", c, stab)
    best_s = next(c for c in scfgs if c.name == bs)
    out["bos_stage"] = best_s.bos_stage
    out["bos_stage_dev_acc"] = stab[bs]["full"]["sent_acc"]
    out["bos_stage_dev_head"] = stab[bs]["full"]["head_acc"]
    out["bos_stage_dev_cer"] = stab[bs]["full"]["cer_micro"]
    out["bos_stage_none_dev_acc"] = stab["s:none"]["full"]["sent_acc"]
    stage = best_s.bos_stage

    # 最終表の `_bos` 列は**常に**「BOS を引く最良の文頭式 + 選んだ段」で作る。
    # dev が BOS オフを好んだ場合はその事実を `bos_enabled=False` として記録するだけにし、
    # 表を同値の列で潰さない（比較を失わないため）。`_nobos` が同一条件の
    # BOS なしアセットなので、差はそのまま BOS の効果になる。
    bos_enabled = robust_key(htab_on, bh_on) >= robust_key(htab, bh)
    out["bos_enabled"] = bool(bos_enabled)
    out["bos_pref_off_label"] = best_h.label if hasattr(best_h, "label") else best_h.head_mode
    mode, pen = mode_on, pen_on
    out["head_mode"] = mode
    out["pen"] = pen
    out["head_mode_label"] = next(
        lb for m, pn, lb in HEAD_MODES if m == mode and pn == pen
    )

    # (3) 基準線（BOS なし・同一条件）と delta 掃き
    dcfgs = [
        Config(name=f"d={d}", bigram="bos_100k", stage=STAGE_B, head_mode=mode,
               bos_stage=stage, pen=pen, delta=d, beta=0.5)
        for d in (1.0, 1.5, 2.0, 3.0)
    ]
    dcfgs.append(Config(name="d:nobos", bigram="nobos_100k", stage=STAGE_B,
                        head_mode="arc_only", bos_stage="none", delta=delta0, beta=0.5))
    dres = run_mixed(dev, dcfgs, workers, threads)
    bd, dtab = robust_pick(dres, [c.name for c in dcfgs])
    for c in dcfgs:
        _log(log, "delta", c, dtab)
    best_d = next(c for c in dcfgs if c.name == bd)
    delta = best_d.delta
    out["delta"] = delta
    out["delta_dev_acc"] = dtab[bd]["full"]["sent_acc"]
    out["nobos_100k_dev_acc"] = dtab["d:nobos"]["full"]["sent_acc"]
    out["nobos_100k_dev_head"] = dtab["d:nobos"]["full"]["head_acc"]
    out["nobos_100k_dev_cer"] = dtab["d:nobos"]["full"]["cer_micro"]

    # (4) Stage B の beta（BOS あり / なし、同一条件 100k）
    bcfgs: List[Config] = []
    for bval in (0.3, 0.5, 0.7, 1.0):
        bcfgs.append(Config(name=f"nb:bos:{bval}", bigram="bos_100k",
                            stage=STAGE_B, head_mode=mode, bos_stage=stage,
                            pen=pen, delta=delta, beta=bval))
        bcfgs.append(Config(name=f"nb:nobos:{bval}", bigram="nobos_100k",
                            stage=STAGE_B, head_mode="arc_only", bos_stage="none",
                            delta=delta, beta=bval))
    bres = run_mixed(dev, bcfgs, workers, threads)
    bb, btab = robust_pick(bres, [c.name for c in bcfgs])
    for c in bcfgs:
        _log(log, "nbest_beta", c, btab)
    best_b = next(c for c in bcfgs if c.name == bb)
    out["nbest_beta"] = best_b.beta
    out["nbest_beta_dev_acc"] = btab[bb]["full"]["sent_acc"]

    # (5) Stage C の beta / bias（BOS あり / なし、同一条件 100k）
    ccfgs: List[Config] = []
    for bias in (0.0, 1.0):
        for fb in (0.3, 0.5, 1.0):
            for key, lb in (("bos_100k", "bos"), ("nobos_100k", "nobos")):
                ccfgs.append(Config(
                    name=f"c:{lb}:bias{bias}:fb{fb}", bigram=key, stage=STAGE_C,
                    head_mode=mode if lb == "bos" else "arc_only",
                    bos_stage=stage if lb == "bos" else "none",
                    pen=pen, delta=delta, beta=fb, k=8, bias=bias, center="none",
                ))
    cres = run_mixed(dev, ccfgs, workers, threads)
    bc, ctab = robust_pick(cres, [c.name for c in ccfgs])
    for c in ccfgs:
        _log(log, "stage_c_grid", c, ctab)
    best_c = next(c for c in ccfgs if c.name == bc)
    out["fused_k"] = best_c.k
    out["fused_beta"] = best_c.beta
    out["fused_bias"] = best_c.bias
    out["fused_dev_acc"] = ctab[bc]["full"]["sent_acc"]
    out["fused_dev_cer"] = ctab[bc]["full"]["cer_micro"]
    out["fused_dev_head"] = ctab[bc]["full"]["head_acc"]
    out["log"] = log
    return out


# ---------------------------------------------------------------------------
# 全評価セット用の設定
# ---------------------------------------------------------------------------

PAIRS: List[Tuple[str, str, str]] = [
    ("nobos_100k", "bos_100k", "100k"),
    ("nobos_200k", "bos_200k", "200k"),
]
EXTRA_KEYS: List[Tuple[str, str]] = [
    ("bigram_v3", "100k_v3_nobos"),
    ("bigram_bin", "200k_bin_nobos"),
]


def build_configs(tuned: Dict[str, Any]) -> List[Config]:
    mode, pen = tuned["head_mode"], tuned["pen"]
    delta, nb = tuned["delta"], tuned["nbest_beta"]
    fb, fk, fbias = tuned["fused_beta"], tuned["fused_k"], tuned["fused_bias"]
    # `_bos` 列は BOS を**実際に適用**していなければ意味がない。dev が段 `none` を
    # 選んだ（= BOS を入れても dev では差が出なかった）場合でも、効果の有無を測る
    # ため最終表では最大適用の `both` を使う。この事実はレポートに明記する。
    stage = tuned["bos_stage"]
    if stage == "none":
        stage = "both"
    out: List[Config] = []
    for nobos_key, bos_key, label in PAIRS:
        out.append(Config(name=f"B/{label}_nobos", bigram=nobos_key, stage=STAGE_B,
                          head_mode="arc_only", bos_stage="none", delta=delta, beta=nb))
        out.append(Config(name=f"B/{label}_bos", bigram=bos_key, stage=STAGE_B,
                          head_mode=mode, bos_stage=stage, pen=pen,
                          delta=delta, beta=nb))
        out.append(Config(name=f"C/{label}_nobos", bigram=nobos_key, stage=STAGE_C,
                          head_mode="arc_only", bos_stage="none", delta=delta,
                          beta=fb, k=fk, bias=fbias, center="none"))
        out.append(Config(name=f"C/{label}_bos", bigram=bos_key, stage=STAGE_C,
                          head_mode=mode, bos_stage=stage, pen=pen,
                          delta=delta, beta=fb, k=fk, bias=fbias, center="none"))
        if stage != "both":
            continue
        out.append(Config(name=f"C/{label}_bos_rerank", bigram=bos_key, stage=STAGE_C,
                          head_mode=mode, bos_stage="rerank", pen=pen,
                          delta=delta, beta=fb, k=fk, bias=fbias, center="none"))
    for key, label in EXTRA_KEYS:
        out.append(Config(name=f"B/{label}", bigram=key, stage=STAGE_B,
                          head_mode="arc_only", bos_stage="none", delta=delta, beta=nb))
        out.append(Config(name=f"C/{label}", bigram=key, stage=STAGE_C,
                          head_mode="arc_only", bos_stage="none", delta=delta,
                          beta=fb, k=fk, bias=fbias, center="none"))
    return out


def head_examples(
    rows_a: Sequence[Row], rows_b: Sequence[Row], limit: int = 4
) -> Dict[str, Any]:
    """文頭語が BOS で改善 / 悪化した例（文正解への影響も数える）。"""
    fixed: List[Dict[str, Any]] = []
    broke: List[Dict[str, Any]] = []
    ex: Dict[str, Any] = {
        "bos_fixed_head": [], "bos_broke_head": [],
        "n_fixed": 0, "n_broke": 0, "n_sent_fixed": 0, "n_sent_broke": 0,
        "head_acc_nobos": 0.0, "head_acc_bos": 0.0,
    }
    n = max(len(rows_a), 1)
    ex["head_acc_nobos"] = _r(sum(r[2] for r in rows_a) / n)
    ex["head_acc_bos"] = _r(sum(r[2] for r in rows_b) / n)
    for a, b in zip(rows_a, rows_b):
        head_a, head_b, gold_head = a[11], b[11], b[12]
        ex["n_sent_fixed"] += int(bool(b[3]) and not a[3])
        ex["n_sent_broke"] += int(bool(a[3]) and not b[3])
        if head_a == head_b:
            continue
        item = {
            "gold_head": gold_head, "nobos_head": head_a, "bos_head": head_b,
            "gold": b[1], "nobos_hyp": a[0], "bos_hyp": b[0],
            "sent_ok_nobos": int(a[3]), "sent_ok_bos": int(b[3]),
        }
        if head_b == gold_head and head_a != gold_head:
            fixed.append(item)
        elif head_a == gold_head and head_b != gold_head:
            broke.append(item)
    ex["n_fixed"] = len(fixed)
    ex["n_broke"] = len(broke)
    ex["bos_fixed_head"] = fixed[:limit]
    ex["bos_broke_head"] = broke[:limit]
    return ex


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _norm_key(rec: Dict[str, Any]) -> str:
    return rec["read"] + "\u0000" + "".join(w[1] for w in rec["words"])


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick_dev_rows(dev_size: int = DEV_SIZE) -> List[Dict[str, Any]]:
    used: set = set()
    for _name, path in EVAL_SETS:
        for rec in _read_jsonl(os.path.join(HERE, path)):
            used.add(_norm_key(rec))
    pool = [r for r in _read_jsonl(os.path.join(HERE, DEV_SOURCE))
            if _norm_key(r) not in used]
    if not pool:
        raise SystemExit("dev pool is empty")
    step = max(1, len(pool) // dev_size)
    return pool[::step][:dev_size]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2,
                    help="並列プロセス数。RAM 節約のため既定 2（最大 2 推奨）")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dev-size", type=int, default=DEV_SIZE)
    ap.add_argument("--limit", type=int, default=0, help="各評価セットの上限（0=全件）")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--reuse-tuning", default="")
    ap.add_argument("--tune-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.quick:
        args.dev_size = min(args.dev_size, 150)
        args.limit = 200

    dev = pick_dev_rows(args.dev_size)
    print(f"dev: {len(dev)} sentences (eval-overlap removed)", flush=True)

    asset_stats: Dict[str, Any] = {}
    for key in ASSETS_SPEC:
        kind, path, wpath, note = ASSETS_SPEC[key]
        st = BigramAsset(
            key, kind, os.path.join(HERE, path),
            os.path.join(HERE, wpath) if wpath else "", note,
        ).stats
        asset_stats[key] = st
        print(f"  {key}: words={st['words']} pairs={st['pairs']} "
              f"bos={st['has_bos']} {st['bytes']/1e6:.2f}MB", flush=True)

    meta = {
        "tool": "train/eval_bos_bigram.py",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dev_source": DEV_SOURCE,
        "dev_size": len(dev),
        "workers": args.workers,
        "threads": args.threads,
        "limit": args.limit,
        "quick": bool(args.quick),
    }
    t_start = time.time()

    if args.reuse_tuning:
        with open(args.reuse_tuning, encoding="utf-8") as f:
            tuned = json.load(f)
        print(f"reused tuning from {args.reuse_tuning}", flush=True)
    else:
        tuned = dev_tune(dev, args.workers, args.threads)
        with open(os.path.join(args.out_dir, "tuning.json"), "w", encoding="utf-8") as f:
            json.dump(tuned, f, ensure_ascii=False, indent=2)
        print(
            f"tuned: head={tuned['head_mode_label']} stage={tuned['bos_stage']} "
            f"delta={tuned['delta']} nb_beta={tuned['nbest_beta']} "
            f"fused(beta={tuned['fused_beta']},bias={tuned['fused_bias']}) "
            f"-> dev acc {tuned['head_mode_dev_acc']:.4f} "
            f"(nobos {tuned['nobos_100k_dev_acc']:.4f})",
            flush=True,
        )

    if args.tune_only:
        print(f"wrote {args.out_dir}/tuning.json")
        return

    cfgs = build_configs(tuned)
    results: Dict[str, Any] = {}
    for set_name, rel in EVAL_SETS:
            rows = _read_jsonl(os.path.join(HERE, rel))
            if args.limit:
                rows = rows[: args.limit]
            t0 = time.time()
            res = run_mixed(rows, cfgs, args.workers, args.threads)
            summ = {name: summarize(rs) for name, rs in res.items()}
            ex: Dict[str, Any] = {}
            for _nk, _bk, label in PAIRS:
                for st in ("B", "C"):
                    a, b = f"{st}/{label}_nobos", f"{st}/{label}_bos"
                    if a in res and b in res:
                        ex[f"stage{st}_{label}"] = head_examples(res[a], res[b])
            results[set_name] = {"num": len(rows), "summary": summ, "examples": ex}
            print(f"\n[{set_name}] n={len(rows)} {time.time()-t0:.0f}s", flush=True)
            for name in sorted(summ):
                sv = summ[name]
                print(
                    f"    {name:<20} acc={sv['sent_acc']*100:6.2f} "
                    f"cer={sv['cer_micro']*100:6.2f} head={sv['head_acc']*100:6.2f} "
                    f"oracle={sv['oracle']*100:6.2f}",
                    flush=True,
                )

    payload = {
        "meta": meta,
        "tuning": tuned,
        "bigram_assets": asset_stats,
        "configs": [c.as_dict() for c in cfgs],
        "results": results,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_report(os.path.join(args.out_dir, "report.md"), payload)
    print(f"\nwrote {args.out_dir}/report.md + results.json "
          f"({payload['elapsed_sec']}s)")


# ---------------------------------------------------------------------------
# レポート
# ---------------------------------------------------------------------------


def _d(sa: Dict[str, Any], sb: Dict[str, Any], key: str) -> str:
    v = (sb[key] - sa[key]) * 100.0
    return f"{'+' if v >= 0 else ''}{v:.2f}"


def write_report(path: str, payload: Dict[str, Any]) -> None:
    meta, tuned = payload["meta"], payload["tuning"]
    assets = payload["bigram_assets"]
    L: List[str] = []
    A = L.append

    A("# BOS（文頭）bigram の導入と語彙規模 100k / 200k の検証")
    A("")
    A(f"- 生成: `{meta['tool']}` / {meta['created']} / 実行 {payload['elapsed_sec']}s")
    A(f"- dev: `{meta['dev_source']}` から評価 4 セットと重複しない {meta['dev_size']} 文")
    A("  （前半・後半の文正解率の**悪い方**で設定を選ぶ = 片側だけ良い偶然を避ける）")
    A(f"- 本番: 4 評価セット（`--limit {meta['limit']}`）/ workers={meta['workers']}"
      f" + ONNX CPU threads={meta['threads']}（GPU 不使用）")
    A("")
    A("## bigram アセット")
    A("")
    A("| key | 語彙 | ペア | BOS | サイズ | 備考 |")
    A("|---|---:|---:|:--:|---:|---|")
    for key, s in assets.items():
        A(f"| `{key}` | {s['words']:,} | {s['pairs']:,} | "
          f"{'yes' if s['has_bos'] else 'no'} | {s['bytes']/1e6:.2f}MB | {s['note']} |")
    A("")
    A("構築条件はすべて `data/train_v3.jsonl` から `--min-count 3 --exclude-eval`"
      "（評価セットと読みが重複する 163 文を除外）。")
    A("")
    A("## dev で固定した設定")
    A("")
    A("| 項目 | 値 |")
    A("|---|---|")
    A(f"| 文頭コストの式 | `{tuned['head_mode_label']}` |")
    eff = tuned["bos_stage"] if tuned["bos_stage"] != "none" else "both（dev は none を選んだ）"
    A(f"| BOS を使う段 | `{eff}` |")
    A(f"| delta（未観測連接の罰則） | {tuned['delta']} |")
    A(f"| Stage B の beta | {tuned['nbest_beta']} |")
    A(f"| Stage C の beta / K / bias | {tuned['fused_beta']} / "
      f"{tuned['fused_k']} / {tuned['fused_bias']} |")
    A(f"| dev 文正解率（BOS 有効な最良式, 100k, Stage B） | "
      f"{tuned['head_mode_on_dev_acc']*100:.2f}% |")
    A(f"| dev 文頭正解率（BOS 有効な最良式 / BOS なし） | "
      f"{tuned['head_mode_on_dev_head']*100:.2f}% / "
      f"{tuned['nobos_100k_dev_head']*100:.2f}% |")
    A(f"| dev CER（BOS 有効な最良式 / BOS なし） | "
      f"{tuned['head_mode_on_dev_cer']*100:.2f}% / "
      f"{tuned['nobos_100k_dev_cer']*100:.2f}% |")
    A(f"| dev で BOS が勝ったか | {tuned['bos_enabled']} |")
    A(f"| dev 文正解率 BOS あり（100k, Stage B） | {tuned['head_mode_dev_acc']*100:.2f}% |")
    A(f"| dev 文正解率 BOS なし（100k, Stage B） | {tuned['nobos_100k_dev_acc']*100:.2f}% |")
    A(f"| dev 文頭正解率 BOS あり / なし | {tuned['head_mode_dev_head']*100:.2f}% / "
      f"{tuned['nobos_100k_dev_head']*100:.2f}% |")
    A(f"| dev CER BOS あり / なし | {tuned['head_mode_dev_cer']*100:.2f}% / "
      f"{tuned['nobos_100k_dev_cer']*100:.2f}% |")
    A("")
    # 全評価セット合計（文数で重み付け）
    allres = payload["results"]
    ntot = sum(v["num"] for v in allres.values()) or 1
    agg: Dict[str, Dict[str, float]] = {}
    for v in allres.values():
        n = v["num"]
        for k, sv in v["summary"].items():
            d = agg.setdefault(k, {"acc": 0.0, "cer": 0.0, "head": 0.0, "orac": 0.0})
            for src, dst in (("sent_acc", "acc"), ("cer_micro", "cer"),
                             ("head_acc", "head"), ("oracle", "orac")):
                d[dst] += sv[src] * n
    A(f"### 全評価セット合計 (n={ntot})")
    A("")
    A("| 設定 | sent_acc | CER | head_acc | oracle |")
    A("|---|---:|---:|---:|---:|")
    for k in sorted(agg):
        d = agg[k]
        A(f"| `{k}` | {d['acc']/ntot*100:.2f} | {d['cer']/ntot*100:.2f} | "
          f"{d['head']/ntot*100:.2f} | {d['orac']/ntot*100:.2f} |")
    A("")
    A("**BOS の差分（合計、+ が改善）**")
    A("")
    A("| 段 / 規模 | Δsent_acc | ΔCER | Δhead_acc | Δoracle |")
    A("|---|---:|---:|---:|---:|")
    for _nk, _bk, label in PAIRS:
        for st in ("B", "C"):
            a, b = f"{st}/{label}_nobos", f"{st}/{label}_bos"
            if a in agg and b in agg:
                da, db = agg[a], agg[b]
                A(f"| Stage {st} / {label} | "
                  f"{(db['acc']-da['acc'])/ntot*100:+.2f} | "
                  f"{(db['cer']-da['cer'])/ntot*100:+.2f} | "
                  f"{(db['head']-da['head'])/ntot*100:+.2f} | "
                  f"{(db['orac']-da['orac'])/ntot*100:+.2f} |")
    A("")
    A("## 結果（4 評価セット）")
    A("")
    A("`_bos` = BOS 文頭 bigram あり / `_nobos` = 同一条件で BOS なし / "
      "`_bos_rerank` = Stage C で再ランクのみ BOS を使う対照。")
    A("")
    for set_name, res in payload["results"].items():
        A(f"### {set_name} (n={res['num']})")
        A("")
        A("| 設定 | sent_acc | CER | head_acc | oracle | boundary F1 |")
        A("|---|---:|---:|---:|---:|---:|")
        for name in sorted(res["summary"]):
            s = res["summary"][name]
            A(f"| `{name}` | {s['sent_acc']*100:.2f} | {s['cer_micro']*100:.2f} | "
              f"{s['head_acc']*100:.2f} | {s['oracle']*100:.2f} | "
              f"{s['boundary_f1']:.4f} |")
        A("")
        A("**BOS の差分（`_bos` − `_nobos`、+ が改善）**")
        A("")
        A("| 段 / 規模 | Δsent_acc | ΔCER | Δhead_acc | Δoracle | 文頭 改善/悪化 |")
        A("|---|---:|---:|---:|---:|---|")
        for _nk, _bk, label in PAIRS:
            for st in ("B", "C"):
                a, b = f"{st}/{label}_nobos", f"{st}/{label}_bos"
                sa, sb = res["summary"].get(a), res["summary"].get(b)
                ex = res["examples"].get(f"stage{st}_{label}", {})
                if sa and sb:
                    A(f"| Stage {st} / {label} | {_d(sa, sb, 'sent_acc')} | "
                      f"{_d(sa, sb, 'cer_micro')} | {_d(sa, sb, 'head_acc')} | "
                      f"{_d(sa, sb, 'oracle')} | "
                      f"{ex.get('n_fixed', 0)} / {ex.get('n_broke', 0)} |")
        A("")
        shown = False
        for tag, ex in res["examples"].items():
            for kind, label in (("bos_fixed_head", "改善"), ("bos_broke_head", "悪化")):
                for e in ex.get(kind, [])[:2]:
                    if not shown:
                        A(f"#### 文頭語の具体例 ({set_name})")
                        A("")
                        shown = True
                    A(f"- **文頭{label}** ({tag}) 正解=`{e['gold_head']}` "
                      f"BOSなし=`{e['nobos_head']}` BOSあり=`{e['bos_head']}` "
                      f"(文正解 {e['sent_ok_nobos']}→{e['sent_ok_bos']})")
                    A(f"  - 正解  : {e['gold']}")
                    A(f"  - BOSなし: {e['nobos_hyp']}")
                    A(f"  - BOSあり: {e['bos_hyp']}")
        if shown:
            A("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
