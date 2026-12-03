"""変換精度改善の再現可能なベンチマーク（dev 校正 + 4 評価セット全件）。

背景
----
先行分析で、再学習せずに変換精度を上げられる構造欠陥が 4 つ特定された。

1. 辞書に同一表記の 1 文字弧があるのに未知語弧を無条件で足していた
   （bigram 生成では `conn()` が弧コストを置換するため完全同コストのクローンになり、
   ビームが重複仮説で埋まる）。
2. N-best を辞書ビームに絞った後で `log_softmax` するため、N-best の外に正解が
   落ちると原理的に拾えない（後段再ランクの天井）。
3. `MAX_SPAN_LEN=16` が 17〜24 文字の読みを切り捨てている。
4. 端末の英語弧（4.00 nat 固定）がラティス断片を誤って英語化する。

このスクリプトは、TSV 系（`data/lexicon_v3_frozen.tsv` + `data/bigram_v3.tsv`）と
端末同梱系（`assets/dict/lexicon.ndict` + `bigram.bin` + `english.tsv`）の両方で、
次の段階を**同一コードベース**で公平に測る。

============  ==============================================================
Baseline      現行再現。TSV 系は重複未知語弧 + `MAX_SPAN_LEN=16` + N-best 後段
              再ランク + β=0.5。端末系はこれに加えて unigram 生成・β=1.2・英語弧。
Stage A       探索バグ修正（重複未知語弧の除去 + `unk_cost` の二重計上修正）
              + bigram 生成 + 英語弧除去 + `MAX_SPAN_LEN=24`。BERT なし。
Stage B       Stage A + BERT 後段再ランク（辞書ビームの N-best に限定）。
Stage C       Stage A + 全ラティス BERT 融合探索。
============  ==============================================================

過学習防止のため、`delta` / `beta` / 融合の重みは `data/valid_v3.jsonl` から
評価 4 セットと重複しない 500 文（dev）で選び、その値を固定して 4 セット全件に
適用する。

計測は `--workers` プロセス並列（各プロセスはアセットを 1 回だけ読む）。

使い方::

    python -m train.verify_improvements                 # dev 校正 + 全 4 セット全件
    python -m train.verify_improvements --quick         # dev 200 文 + 各 200 文
    python -m train.verify_improvements --assets tsv
    python -m train.verify_improvements --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.conv import Arc  # noqa: E402
from train.evaluate_bigram import BigramLM  # noqa: E402
from train.evaluate_rerank import edit_distance  # noqa: E402
from train.evaluate_v2 import (  # noqa: E402
    OnnxScorer,
    _pct,
    _r,
    gold_info,
    path_boundaries,
    path_surface,
    rank_paths,
    score_spans,
)
from train.lattice_v4 import TSVBigramLM  # noqa: E402
from train.train import load_lexicon  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVAL_SETS: List[Tuple[str, str]] = [
    ("wiki2000", "data/eval/wiki2000.jsonl"),
    ("sns2000", "data/eval/sns2000.jsonl"),
    ("head_prior_wrong", "data/eval/head_prior_wrong.jsonl"),
    ("suru_amb", "data/eval/suru_amb.jsonl"),
]

DEV_SOURCE = "data/valid_v3.jsonl"
DEV_SIZE = 500


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """1 本の変換パイプライン設定。"""

    name: str
    # ラティス
    max_span_len: int = lattice_v4.MAX_SPAN_LEN
    dedup_unk: bool = True
    unk_extra: float = 0.0
    english_mode: str = "off"  # off / fixed
    english_cost: float = 4.0
    # 仮説生成
    gen: str = "bigram"  # unigram / bigram
    delta: float = 1.0
    beam: int = 32
    want: int = 48
    # BERT
    score: str = "none"  # none / nbest
    score_all: bool = False  # nbest の採点を「辞書全候補」で行う（Stage B）
    beta: float = 0.5
    k: int = 8
    fused: bool = False
    center: str = "max"  # max / none
    bias: float = 0.0  # 融合探索で生成を曲げる重み（0 なら final だけで並べる）
    final_beta: Optional[float] = None  # None なら beta を使う
    # 探索
    dedup: bool = False
    lookahead: bool = False
    slack: float = 0.0

    def gen_delta(self) -> float:
        return 1e9 if self.gen == "unigram" else self.delta


# ---------------------------------------------------------------------------
# アセット
# ---------------------------------------------------------------------------


@dataclass
class Assets:
    name: str
    lex: Any
    lm: Any
    english: Dict[str, str]
    unk_cost: float
    note: str = ""


def load_assets(kind: str) -> Assets:
    if kind == "tsv":
        lex = load_lexicon(os.path.join(HERE, "data/lexicon_v3_frozen.tsv"), 8)
        lm = TSVBigramLM(
            BigramLM(
                os.path.join(HERE, "data/bigram_v3.tsv"),
                os.path.join(HERE, "data/bigram_words_v3.tsv"),
            )
        )
        eng = lattice_v4.load_english(os.path.join(HERE, "data/english_lexicon.tsv"))
        return Assets("tsv", lex, lm, eng, lex.unk_cost,
                      "data/lexicon_v3_frozen.tsv + data/bigram_v3.tsv")
    if kind == "device":
        base = os.path.join(HERE, "android/app/src/main/assets")
        lex = lattice_v4.NdictLexicon(os.path.join(base, "dict/lexicon.ndict"), 8)
        lm = lattice_v4.BinBigramLM(os.path.join(base, "dict/bigram.bin"))
        eng = lattice_v4.load_english(os.path.join(base, "dict/english.tsv"))
        return Assets("device", lex, lm, eng, lex.unk_cost,
                      "assets/dict/lexicon.ndict + bigram.bin + english.tsv")
    raise SystemExit(f"unknown asset kind: {kind}")


# ---------------------------------------------------------------------------
# dev 校正セット（評価 4 セットと重複しない）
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
    """`valid_v3.jsonl` から評価セットに含まれない文を決定的に選ぶ。

    `wiki2000.jsonl` は旧 `valid.jsonl` 由来なので重複を厳密に除く
    （読み + 表記文の組で判定）。
    """
    used: set = set()
    for _name, path in EVAL_SETS:
        for rec in _read_jsonl(os.path.join(HERE, path)):
            used.add(_norm_key(rec))
    pool = [
        r for r in _read_jsonl(os.path.join(HERE, DEV_SOURCE))
        if _norm_key(r) not in used
    ]
    if not pool:
        raise SystemExit("dev pool is empty: valid_v3 overlaps every eval set")
    step = max(1, len(pool) // dev_size)
    return pool[::step][:dev_size]


# ---------------------------------------------------------------------------
# 1 文の変換
# ---------------------------------------------------------------------------

# (hyp, gold, head_ok, sent_ok, edit, gold_len, tp, fp, fn,
#  oracle_gen, oracle_final, lattice_ok, t_lat, t_beam, t_bert)
Row = Tuple[str, str, int, int, int, int, int, int, int, int, int, int, float, float, float]

_LATTICE_CACHE: Dict[Tuple[str, int, str], bool] = {}


def gold_spans_ok(rec: Dict[str, Any], assets: Assets, max_span_len: int) -> bool:
    """正解の全スパンがラティス（辞書 + 未知語弧）に存在するか = ラティス天井。"""
    read = rec["read"]
    key = (assets.name, max_span_len, read)
    cached = _LATTICE_CACHE.get(key)
    if cached is not None:
        return cached
    spans: Dict[Tuple[int, int], set] = {}
    for i, j, cands in assets.lex.spans(read):
        if j - i > max_span_len:
            continue
        spans.setdefault((i, j), set()).update(
            c.surface for c in cands[: lattice_v4.MAX_CANDIDATES]
        )
    ok = True
    pos = 0
    for rd, surf in rec["words"]:
        j = pos + len(rd)
        got = spans.get((pos, j))
        unk = (j - pos == 1 and surf == read[pos:j])
        if not unk and (got is None or surf not in got):
            ok = False
            break
        pos = j
    _LATTICE_CACHE[key] = ok
    return ok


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

    lat_key = (
        assets.name, cfg.max_span_len, cfg.dedup_unk, cfg.unk_extra, cfg.english_mode,
    )
    cached = lat_cache.get(lat_key) if lat_cache is not None else None
    t0 = time.perf_counter()
    if cached is None:
        n, arcs = lattice_v4.build_arcs(
            read,
            assets.lex.spans(read),
            max_span_len=cfg.max_span_len,
            max_candidates=lattice_v4.MAX_CANDIDATES,
            unk_cost=assets.unk_cost,
            dedup_unk=cfg.dedup_unk,
            unk_extra=cfg.unk_extra,
            english=assets.english,
            english_cost=cfg.english_cost,
            english_mode=cfg.english_mode,
        )
        lattice_ok = gold_spans_ok(rec, assets, cfg.max_span_len)
        if lat_cache is not None:
            lat_cache[lat_key] = (n, arcs, lattice_ok)
    else:
        n, arcs, lattice_ok = cached
    t1 = time.perf_counter()

    t_bert = 0.0
    paths: List[List[Arc]] = []
    final: List[List[Arc]] = []
    if cfg.fused or cfg.score == "nbest":
        assert scorer is not None

    if cfg.fused:
        tb0 = time.perf_counter()
        fkey = (ctx, read)
        logits = fwd_cache.get(fkey) if fwd_cache is not None else None
        if logits is None:
            spans = lattice_v4.lattice_spans(arcs)
            logits = lattice_v4.score_lattice_logits(scorer, ctx, read, spans, k=cfg.k)
            if fwd_cache is not None:
                fwd_cache[fkey] = logits
        logp = lattice_v4.logp_topk(logits, cfg.k)
        t_bert = time.perf_counter() - tb0
        # 融合探索: 生成を `-bias·logP_centered` で曲げ（bias>0 のとき）、
        # 最終順位は元の弧コスト + `final_beta·logP` で付け直す。
        tb1 = time.perf_counter()
        if cfg.bias:
            gen_arcs, orig_cost = lattice_v4.bias_arcs(arcs, logp, cfg.bias, cfg.center)
        else:
            gen_arcs, orig_cost = arcs, {}
        paths = lattice_v4.beam_search(
            n, gen_arcs, beam=cfg.beam, want=cfg.want, lm=assets.lm,
            delta=cfg.gen_delta(), dedup=cfg.dedup,
            lookahead=cfg.lookahead, slack=cfg.slack,
        )
        t_bert += time.perf_counter() - tb1
        final = paths
        fb = cfg.beta if cfg.final_beta is None else cfg.final_beta
        if paths and fb:
            final = lattice_v4.rescore_paths(
                paths, assets.lm, logp, fb, cfg.gen_delta(), orig_cost, cfg.center
            )
        t2 = time.perf_counter()
    else:
        paths = lattice_v4.beam_search(
            n, arcs, beam=cfg.beam, want=cfg.want, lm=assets.lm,
            delta=cfg.gen_delta(), dedup=cfg.dedup,
            lookahead=cfg.lookahead, slack=cfg.slack,
        )
        t2 = time.perf_counter()
        final = paths
        if cfg.score == "nbest" and scorer is not None:
            tb0 = time.perf_counter()
            if cfg.score_all:
                # 辞書 top-K 全候補で log_softmax したスパン評点（Stage B）
                fkey = (ctx, read)
                logits = fwd_cache.get(fkey) if fwd_cache is not None else None
                if logits is None:
                    logits = lattice_v4.score_lattice_logits(
                        scorer, ctx, read, lattice_v4.lattice_spans(arcs),
                        k=lattice_v4.MAX_CANDIDATES,
                    )
                    if fwd_cache is not None:
                        fwd_cache[fkey] = logits
                logp_nb = lattice_v4.logp_topk(logits, lattice_v4.MAX_CANDIDATES)
            else:
                logp_nb = score_spans(scorer, ctx, read, paths)
            final = rank_paths(paths, assets.lm, logp_nb, cfg.beta) or paths
            t_bert = time.perf_counter() - tb0

    # 生成段（探索直後）と最終段（再ランク後）の到達率を分けて数える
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
        hyp,
        gold,
        int(head == gold_head),
        int(hyp == gold),
        edit_distance(hyp, gold),
        len(gold),
        tp,
        fp,
        fn,
        int(gold in gen_surfaces),
        int(gold in fin_surfaces),
        int(lattice_ok),
        (t1 - t0) * 1000.0,
        (t2 - t1) * 1000.0 - t_bert,
        t_bert * 1000.0,
    )


# ---------------------------------------------------------------------------
# ワーカープロセス
# ---------------------------------------------------------------------------

_W: Dict[str, Any] = {}


def _worker_init(threads: int) -> None:
    _W.clear()
    _W["threads"] = threads


def _worker_run(
    task: Tuple[str, str, Sequence[Config], Sequence[Dict[str, Any]]]
) -> Tuple[int, Dict[str, List[Row]]]:
    """1 チャンクの文を、全設定ぶんまとめて変換する。

    * ラティスは 1 文 1 回（設定間で `(max_span_len, dedup_unk, unk_extra,
      english_mode)` ごとにキャッシュ）
    * BERT の全ラティス採点は 1 文 1 回の forward 群。生 logit を残して
      `logp_topk()` で K=8 / K=4 を作り直すので、Stage C の派生設定は推論を共有する。
    """
    kind, set_name, cfgs, rows = task
    assets = _W.get(f"assets:{kind}")
    if assets is None:
        assets = load_assets(kind)
        _W[f"assets:{kind}"] = assets
    need_bert = any(c.fused or c.score == "nbest" for c in cfgs)
    scorer = _W.get("scorer")
    if need_bert and scorer is None:
        base = os.path.join(HERE, "android/app/src/main/assets")
        scorer = OnnxScorer(
            os.path.join(base, "model/scorer.onnx"),
            os.path.join(base, "model/vocab.txt"),
            threads=_W["threads"],
            mode="logit",  # 生 logit を残して log_softmax を後から作り直せるように
        )
        _W["scorer"] = scorer

    out: Dict[str, List[Row]] = {c.name: [] for c in cfgs}
    for rec in rows:
        lat_cache: Dict[Tuple[Any, ...], Any] = {}
        fwd_cache: Dict[Tuple[Any, ...], Any] = {}
        for cfg in cfgs:
            out[cfg.name].append(
                convert_one(rec, assets, scorer, cfg, lat_cache, fwd_cache)
            )
    return id(rows), out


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
    lat = {
        "lattice": [r[12] for r in rows],
        "beam": [r[13] for r in rows],
        "bert": [r[14] for r in rows],
        "total": [r[12] + r[13] + r[14] for r in rows],
    }
    return {
        "num_sentences": len(rows),
        "sent_acc": _r(sum(r[3] for r in rows) / n),
        "cer_micro": _r(sum(r[4] for r in rows) / max(sum(r[5] for r in rows), 1)),
        "head_acc": _r(sum(r[2] for r in rows) / n),
        "oracle": _r(sum(r[9] for r in rows) / n),
        "oracle_final": _r(sum(r[10] for r in rows) / n),
        "lattice_ceiling": _r(sum(r[11] for r in rows) / n),
        "boundary_f1": _r(2 * prec * rec / max(prec + rec, 1e-12)),
        "latency_ms": {
            k: {
                "mean": _r(sum(v) / max(len(v), 1), 2),
                "p50": _r(_pct(v, 0.50) or 0.0, 2),
                "p95": _r(_pct(v, 0.95) or 0.0, 2),
            }
            for k, v in lat.items()
        },
    }


def run_parallel(
    pool: ProcessPoolExecutor,
    kind: str,
    rows: Sequence[Dict[str, Any]],
    cfgs: Sequence[Config],
    workers: int,
) -> Dict[str, List[Row]]:
    """(config, 行チャンク) を並列に回し、config ごとの Row 列を返す。"""
    chunk = max(1, (len(rows) + workers - 1) // workers)
    tasks = [
        (kind, "", list(cfgs), rows[i: i + chunk])
        for i in range(0, len(rows), chunk)
    ]
    out: Dict[str, List[Row]] = {name: [] for name in (c.name for c in cfgs)}
    for _cid, part in pool.map(_worker_run, tasks):
        for name, rows_ in part.items():
            out[name].extend(rows_)
    return out


def robust_pick(
    res: Dict[str, List[Row]], names: Sequence[str], halves: Sequence[Sequence[Any]]
) -> Tuple[str, Dict[str, Any]]:
    """dev の前半・後半それぞれの文正解率の**悪い方**で設定を選ぶ（選択バイアス対策）。

    片方の半分だけで良く見える設定（= 偶然）を選ばないための簡易な堅牢化。
    返り値は (選ばれた名前, {name: {"half_acc": [...], "full": summarize}})。
    """
    table: Dict[str, Any] = {}
    for name in names:
        rows = res[name]
        accs = []
        for idx in halves:
            sub = [rows[i] for i in idx]
            accs.append(summarize(sub)["sent_acc"] if sub else 0.0)
        table[name] = {"half_acc": [_r(a) for a in accs], "full": summarize(rows)}
    best = max(
        names,
        key=lambda n: (min(table[n]["half_acc"]), table[n]["full"]["sent_acc"],
                       -table[n]["full"]["cer_micro"]),
    )
    return best, table


def eval_configs(
    pool: ProcessPoolExecutor,
    kind: str,
    rows: Sequence[Dict[str, Any]],
    cfgs: Sequence[Config],
    workers: int,
) -> Dict[str, Dict[str, Any]]:
    res = run_parallel(pool, kind, rows, cfgs, workers)
    return {name: summarize(rows_) for name, rows_ in res.items()}


# ---------------------------------------------------------------------------
# dev 校正
# ---------------------------------------------------------------------------


def tune(
    pool: ProcessPoolExecutor,
    kind: str,
    dev: Sequence[Dict[str, Any]],
    workers: int,
) -> Dict[str, Any]:
    """dev で `delta` / `beta` / 融合の重みを選ぶ（評価セットは見ない）。"""
    log: List[Dict[str, Any]] = []

    half = len(dev) // 2
    halves = (list(range(0, half)), list(range(half, len(dev))))

    # (1) delta: BERT なしの bigram 生成（生成コストだけの効き方）
    dcfgs = [Config(name=f"d={d}", delta=d) for d in (0.5, 1.0, 1.5, 2.0, 3.0)]
    dres = run_parallel(pool, kind, dev, dcfgs, workers)
    best_d, dtab = robust_pick(dres, [c.name for c in dcfgs], halves)
    for cfg in dcfgs:
        log.append({"sweep": "delta", "value": cfg.delta,
                    "half_acc": dtab[cfg.name]["half_acc"],
                    "sent_acc": dtab[cfg.name]["full"]["sent_acc"],
                    "cer": dtab[cfg.name]["full"]["cer_micro"]})
    delta = float(next(c.delta for c in dcfgs if c.name == best_d))

    # (2) beta: N-best 後段再ランク（Stage B）
    bcfgs = [Config(name=f"nb={b}", delta=delta, score="nbest", beta=b)
             for b in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)]
    bres = run_parallel(pool, kind, dev, bcfgs, workers)
    best_b, btab = robust_pick(bres, [c.name for c in bcfgs], halves)
    for cfg in bcfgs:
        log.append({"sweep": "nbest_beta", "value": cfg.beta,
                    "half_acc": btab[cfg.name]["half_acc"],
                    "sent_acc": btab[cfg.name]["full"]["sent_acc"],
                    "cer": btab[cfg.name]["full"]["cer_micro"]})
    nbest_beta = float(next(c.beta for c in bcfgs if c.name == best_b))

    # (3) 融合探索: K / center / 最終重み（forward は K=8 で 1 回だけ回す）
    grid: List[Config] = []
    for k in (8, 4):
        for center in ("none", "max"):
            for fb in (0.5, 1.0, 1.5, 2.0):
                grid.append(
                    Config(
                        name=f"fused:k{k}:{center}:{fb}",
                        delta=delta,
                        fused=True,
                        center=center,
                        bias=0.0,
                        beta=fb,
                        k=k,
                    )
                )
    gres = run_parallel(pool, kind, dev, grid, workers)
    best_f_name, gtab = robust_pick(gres, [c.name for c in grid], halves)
    for cfg in grid:
        log.append({"sweep": "fused_grid", "k": cfg.k, "center": cfg.center,
                    "bias": cfg.bias, "final_beta": cfg.beta,
                    "half_acc": gtab[cfg.name]["half_acc"],
                    "sent_acc": gtab[cfg.name]["full"]["sent_acc"],
                    "cer": gtab[cfg.name]["full"]["cer_micro"]})
    best_f = next(c for c in grid if c.name == best_f_name)

    # (4) 融合探索の生成バイアス（選ばれた k / center / final_beta のままで比較）
    bias_cfgs = [
        Config(name=f"bias={b}", delta=delta, fused=True, k=best_f.k,
               center=best_f.center, bias=b, beta=best_f.beta)
        for b in (0.0, 0.5, 1.0)
    ]
    bres2 = run_parallel(pool, kind, dev, bias_cfgs, workers)
    best_bias_name, bias_tab = robust_pick(
        bres2, [c.name for c in bias_cfgs], halves
    )
    for cfg in bias_cfgs:
        log.append({"sweep": "fused_bias", "value": cfg.bias,
                    "half_acc": bias_tab[cfg.name]["half_acc"],
                    "sent_acc": bias_tab[cfg.name]["full"]["sent_acc"],
                    "cer": bias_tab[cfg.name]["full"]["cer_micro"]})
    best_bias = float(next(c.bias for c in bias_cfgs if c.name == best_bias_name))
    return {
        "dev_size": len(dev),
        "delta": delta,
        "delta_dev_acc": dtab[best_d]["full"]["sent_acc"],
        "nbest_beta": nbest_beta,
        "nbest_beta_dev_acc": btab[best_b]["full"]["sent_acc"],
        "fused_center": best_f.center,
        "fused_bias": best_bias,
        "fused_k": best_f.k,
        "fused_final_beta": best_f.beta,
        "fused_dev_acc": bias_tab[best_bias_name]["full"]["sent_acc"],
        "fused_dev_cer": bias_tab[best_bias_name]["full"]["cer_micro"],
        "fused_dev_oracle": bias_tab[best_bias_name]["full"]["oracle"],
        "best_fused_name": best_bias_name,
        "log": log,
    }


# ---------------------------------------------------------------------------
# 設定の一覧
# ---------------------------------------------------------------------------


def configs_for(assets: Assets, tuned: Dict[str, Any]) -> List[Config]:
    delta = tuned["delta"]
    nb = tuned["nbest_beta"]
    fb = tuned["fused_final_beta"]
    fcenter = tuned["fused_center"]
    fbias = tuned["fused_bias"]
    fk = tuned.get("fused_k", 8)

    def fused(name: str, **kw: Any) -> Config:
        kw.setdefault("k", fk)
        return Config(
            name=name, delta=delta, fused=True, center=fcenter,
            bias=fbias, beta=fb, **kw,
        )

    out = [
        # --- Baseline ---------------------------------------------------
        Config(
            name="baseline",
            max_span_len=16,
            dedup_unk=False,
            english_mode="fixed" if assets.name == "device" else "off",
            gen="unigram" if assets.name == "device" else "bigram",
            delta=1e9 if assets.name == "device" else 1.0,
            score="nbest",
            beta=1.2 if assets.name == "device" else 0.5,
        ),
        # --- Stage A ----------------------------------------------------
        Config(name="stage_a", delta=delta),
        # --- Stage B ----------------------------------------------------
        # Stage B: Stage A + 「辞書全候補で log_softmax」したスパン評点を N-best に
        # 後段適用する（1 候補スパンは定義上 logP=0.0 のままで、これは直らない）
        Config(name="stage_b", delta=delta, score="nbest", beta=nb, score_all=True),
        # --- Stage C ----------------------------------------------------
        fused("stage_c_k8", k=8),
        fused("stage_c_k4", k=4),
        fused("stage_c_k8_dedup", dedup=True),
        fused("stage_c_k8_dedup_la", dedup=True, lookahead=True),
    ]
    if assets.name == "device":
        out.insert(
            1,
            Config(
                name="baseline_no_english",
                max_span_len=16,
                dedup_unk=False,
                english_mode="off",
                gen="unigram",
                delta=1e9,
                score="nbest",
                beta=1.2,
            ),
        )
        out.insert(
            2,
            Config(
                name="baseline_unigram_fixed",
                max_span_len=24,
                dedup_unk=True,
                english_mode="off",
                gen="unigram",
                delta=1e9,
                score="nbest",
                beta=nb,
            ),
        )
    return out


# ---------------------------------------------------------------------------
# 診断: log_softmax は候補 1 個のとき必ず 0.0 になる
# ---------------------------------------------------------------------------


def diagnose(kind: str, rows: Sequence[Dict[str, Any]], threads: int) -> Dict[str, Any]:
    """「1 候補スパン = logP 0.0」が採点範囲に依存しないことを実測で示す。

    同じスパン集合を (a) N-best に出た表記だけ、(b) 辞書 top-8 全体、で採点し、
    候補数ごとの平均 logP を比べる。候補が 1 個なら log_softmax は定義上 0.0
    なので、(b) にしても 0.0 のままである（= Stage B はこの問題を直さない）。
    """
    assets = load_assets(kind)
    base = os.path.join(HERE, "android/app/src/main/assets")
    scorer = OnnxScorer(
        os.path.join(base, "model/scorer.onnx"),
        os.path.join(base, "model/vocab.txt"),
        threads=threads,
    )
    nspan = single = 0
    nb_buckets: Dict[int, List[float]] = {}
    lat_buckets: Dict[int, List[float]] = {}
    nb_zero = lat_zero = 0
    for rec in rows:
        read, _gold, _gb = gold_info(rec)
        ctx = rec.get("ctx", "")
        n, arcs = lattice_v4.build_arcs(
            read, assets.lex.spans(read), unk_cost=assets.unk_cost
        )
        spans = lattice_v4.lattice_spans(arcs)
        if not spans:
            continue
        paths = lattice_v4.beam_search(
            n, arcs, beam=32, want=48, lm=assets.lm, delta=1.0
        )
        lp_nb = score_spans(scorer, ctx, read, paths) if paths else {}
        lp_lat = lattice_v4.score_lattice(scorer, ctx, read, spans)
        for key, cands in spans.items():
            nspan += 1
            if len(cands) == 1:
                single += 1
            pool_nb = lp_nb.get(key, {})
            if pool_nb:
                for v in pool_nb.values():
                    nb_buckets.setdefault(len(pool_nb), []).append(v)
                    nb_zero += int(abs(v) < 1e-9)
            best_lat = max(lp_lat[key].values())
            lat_buckets.setdefault(len(cands), []).append(best_lat)
            lat_zero += int(abs(best_lat) < 1e-9)
    return {
        "spans": nspan,
        "single_candidate_spans": single,
        "single_candidate_frac": _r(single / max(nspan, 1)),
        "nbest_scored_logp_by_num_candidates": {
            str(k): {"mean": _r(sum(v) / len(v)), "n": len(v)}
            for k, v in sorted(nb_buckets.items())
        },
        "lattice_scored_best_logp_by_num_candidates": {
            str(k): {"mean": _r(sum(v) / len(v)), "n": len(v)}
            for k, v in sorted(lat_buckets.items())
        },
        "nbest_exact_zero_count": nb_zero,
        "lattice_exact_zero_count": lat_zero,
        "conclusion": (
            "1 候補スパンの logP は採点範囲を辞書全体に広げても 0.0 のまま"
            "（log_softmax の定義）。N-best 限定採点が悪いのではないので、"
            "Stage B はこの問題を直さない。差が出るのは 2 候補以上のスパンだけ。"
        ),
    }


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------


def _pct_str(x: Optional[float]) -> str:
    return "-" if x is None else f"{100.0 * x:.2f}"


def markdown_table(
    results: Dict[str, Dict[str, Dict[str, Any]]], notes: Dict[str, str]
) -> str:
    lines: List[str] = []
    for asset, per_set in results.items():
        lines.append(f"## {asset}  ({notes.get(asset, '')})")
        lines.append("")
        for set_name, per_cfg in per_set.items():
            n = next(iter(per_cfg.values()))["num_sentences"]
            lines.append(f"### {asset} / {set_name} (n={n})")
            lines.append("")
            lines.append(
                "| config | sent_acc | CER | head_acc | oracle | lattice | "
                "p50 ms | p95 ms |"
            )
            lines.append("|---|---|---|---|---|---|---|---|")
            for cfg_name, m in per_cfg.items():
                lat = m["latency_ms"]["total"]
                lines.append(
                    f"| {cfg_name} | {_pct_str(m['sent_acc'])} "
                    f"| {_pct_str(m['cer_micro'])} | {_pct_str(m['head_acc'])} "
                    f"| {_pct_str(m['oracle'])} | {_pct_str(m['lattice_ceiling'])} "
                    f"| {lat['p50']:.1f} | {lat['p95']:.1f} |"
                )
            lines.append("")
    return "\n".join(lines)


def render_md(obj: Dict[str, Any], notes: Optional[Dict[str, str]] = None) -> str:
    notes = notes or {}
    tuning = obj.get("tuning", {})
    head = ["# 変換精度改善の検証（Baseline / Stage A / B / C）", ""]
    if tuning:
        head += ["## dev 校正で決めたハイパーパラメータ（評価セットは見ていない）", ""]
        head += ["| assets | dev | delta | N-best beta | fused K | center | 生成バイアス "
                 "| 最終 beta | dev acc | dev CER |", "|---|---|---|---|---|---|---|---|---|---|"]
        for kind, t in tuning.items():
            head.append(
                f"| {kind} | {t['dev_size']} | {t['delta']} | {t['nbest_beta']} "
                f"| {t.get('fused_k', 8)} | {t['fused_center']} | {t['fused_bias']} "
                f"| {t['fused_final_beta']} | {100 * t['fused_dev_acc']:.2f} "
                f"| {100 * t['fused_dev_cer']:.2f} |"
            )
        head.append("")
    body = [markdown_table({k: v}, notes) for k, v in obj["results"].items()]
    return "\n".join(head + body + [diagnostics_md(obj.get("diagnostics", {})),
                                    examples_md(obj["examples"])])


def write_final(obj: Dict[str, Any], notes: Dict[str, str], args: Any) -> None:
    suffix = f"_{args.tag}" if args.tag else ""
    out_dir = os.path.join(HERE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, f"verify_improvements{suffix}.json")
    mp = os.path.join(out_dir, f"verify_improvements{suffix}.md")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(render_md(obj, notes).rstrip() + "\n")
    print(f"wrote {jp} / {mp}", flush=True)


def diagnostics_md(diag: Dict[str, Any]) -> str:
    if not diag:
        return ""
    parts = [
        "## 診断: 「1 候補スパン = logP 0.0」は採点範囲を広げても直らない", "",
        "同じ文の同じスパン集合を (a) N-best に出た表記だけ、(b) 辞書 top-8 全体、",
        "で採点し、候補数ごとの平均 logP を比べたもの（dev 文）。", "",
        "| assets | spans | 1候補スパンの割合 | (a) 1候補の平均 logP | (b) 1候補の平均 logP "
        "| (a) 2候補 | (b) 2候補 | (a) 8候補 | (b) 8候補 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for kind, d in diag.items():
        a = d["nbest_scored_logp_by_num_candidates"]
        b = d["lattice_scored_best_logp_by_num_candidates"]
        parts.append(
            f"| {kind} | {d['spans']} | {100 * d['single_candidate_frac']:.1f}% "
            f"| {a.get('1', {}).get('mean', 0):.2f} | {b.get('1', {}).get('mean', 0):.2f} "
            f"| {a.get('2', {}).get('mean', 0):.2f} | {b.get('2', {}).get('mean', 0):.2f} "
            f"| {a.get('8', {}).get('mean', 0):.2f} | {b.get('8', {}).get('mean', 0):.2f} |"
        )
    parts += ["", (next(iter(diag.values()))["conclusion"]
                   if diag else ""), "",
              "つまり Stage B の効き目は 2 候補以上のスパンの評点が変わることから来ていて、",
              "1 候補スパン（スパンの約 10%）は B でも 0.0 のまま。", ""]
    return "\n".join(parts)


def examples_md(examples: Dict[str, Any]) -> str:
    parts = ["## 具体例（Baseline → Stage C）", ""]
    for key, ex in examples.items():
        parts.append(
            f"### {key}  （改善 {ex['num_improved']} 文 / 悪化 {ex['num_worsened']} 文）"
        )
        parts.append("")
        for e in ex["improved"]:
            parts.append(f"- 改善: 正解 `{e['gold']}` / 旧 `{e['before']}` → 新 `{e['after']}`")
        for e in ex["worsened"]:
            parts.append(f"- 悪化: 正解 `{e['gold']}` / 旧 `{e['before']}` → 新 `{e['after']}`")
        parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="tsv,device")
    ap.add_argument("--sets", default=",".join(n for n, _ in EVAL_SETS))
    ap.add_argument("--dev-size", type=int, default=DEV_SIZE)
    ap.add_argument("--dev-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="評価セットの上限（0 で全件）")
    ap.add_argument("--threads", type=int, default=1, help="プロセスあたりの ORT スレッド")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="logs")
    ap.add_argument("--quick", action="store_true",
                    help="dev 200 文 + 各 200 文の動作確認モード")
    ap.add_argument("--tag", default="", help="出力ファイル名に付ける接尾辞")
    ap.add_argument("--tuned-from", default="",
                    help="既存 JSON の tuning を再利用する（dev 校正をやり直さない）")
    ap.add_argument("--no-diagnostics", action="store_true",
                    help="log_softmax の診断を省く（時間短縮）")
    ap.add_argument("--diagnose", action="store_true",
                    help="log_softmax の診断だけを回して終了する")
    ap.add_argument("--render-only", default="",
                    help="既存の JSON から Markdown を作り直す（再計測しない）")
    args = ap.parse_args()

    if args.render_only:
        with open(args.render_only, encoding="utf-8") as f:
            obj = json.load(f)
        md = render_md(obj, {k: v.get("note", "") for k, v in obj.get("notes", {}).items()})
        mp = os.path.splitext(args.render_only)[0] + ".md"
        with open(mp, "w", encoding="utf-8") as f:
            f.write(md.rstrip() + "\n")
        print(f"wrote {mp}", flush=True)
        return

    if args.quick:
        args.dev_size = min(args.dev_size, 200)
        if not args.limit:
            args.limit = 200

    dev_rows = pick_dev_rows(args.dev_size)
    wanted = [s for s in args.sets.split(",") if s]
    obj: Dict[str, Any] = {
        "meta": {
            "tool": "train/verify_improvements.py",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dev_source": DEV_SOURCE,
            "dev_size": len(dev_rows),
            "limit": args.limit,
            "workers": args.workers,
            "threads": args.threads,
            "beam": 32,
            "want": 48,
            "quick": bool(args.quick),
        },
        "tuning": {},
        "results": {},
        "examples": {},
        "notes": {},
    }
    notes: Dict[str, str] = {}

    if args.diagnose:
        for kind in [a for a in args.assets.split(",") if a]:
            obj["diagnostics"] = obj.get("diagnostics", {})
            t0 = time.perf_counter()
            obj["diagnostics"][kind] = diagnose(kind, dev_rows, args.threads)
            print(
                f"[{kind}] diagnose {len(dev_rows)} 文 {time.perf_counter() - t0:.0f}s: "
                f"1 候補スパン {100 * obj['diagnostics'][kind]['single_candidate_frac']:.1f}%",
                flush=True,
            )
        os.makedirs(os.path.join(HERE, args.out_dir), exist_ok=True)
        jp = os.path.join(HERE, args.out_dir, "verify_diagnostics.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        print(f"wrote {jp}", flush=True)
        return

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_worker_init, initargs=(args.threads,)
    ) as pool:
        for kind in [a for a in args.assets.split(",") if a]:
            assets = load_assets(kind)
            notes[kind] = assets.note
            obj["notes"][kind] = {"note": assets.note}
            print(f"[{kind}] assets: {assets.note}", flush=True)

            t0 = time.perf_counter()
            if args.tuned_from:
                with open(args.tuned_from, encoding="utf-8") as f:
                    tuned = json.load(f)["tuning"][kind]
                tuned["reused_from"] = os.path.basename(args.tuned_from)
            else:
                tuned = tune(pool, kind, dev_rows, args.workers)
            obj["tuning"][kind] = tuned
            print(
                f"[{kind}] dev({len(dev_rows)}) tuned in {time.perf_counter() - t0:.0f}s: "
                f"delta={tuned['delta']} nbest_beta={tuned['nbest_beta']} "
                f"fused(center={tuned['fused_center']}, bias={tuned['fused_bias']}, "
                f"final={tuned['fused_final_beta']}) "
                f"-> dev acc {100 * tuned['fused_dev_acc']:.2f}% "
                f"(nbest {100 * tuned['nbest_beta_dev_acc']:.2f}%)",
                flush=True,
            )
            if args.dev_only:
                continue

            if not args.no_diagnostics:
                td = time.perf_counter()
                obj.setdefault("diagnostics", {})[kind] = diagnose(
                    kind, dev_rows, args.threads
                )
                print(
                    f"[{kind}] diagnose {len(dev_rows)} 文 "
                    f"{time.perf_counter() - td:.0f}s",
                    flush=True,
                )
                write_final(obj, notes, args)

            cfgs = configs_for(assets, tuned)
            obj["results"][kind] = {}
            for set_name, path in EVAL_SETS:
                if set_name not in wanted:
                    continue
                rows = _read_jsonl(os.path.join(HERE, path))
                if args.limit:
                    rows = rows[: args.limit]
                t1 = time.perf_counter()
                res = run_parallel(pool, kind, rows, cfgs, args.workers)
                obj["results"][kind][set_name] = {
                    name: summarize(r) for name, r in res.items()
                }
                print(
                    f"[{kind}/{set_name}] n={len(rows)} 全設定 {time.perf_counter() - t1:.0f}s",
                    flush=True,
                )
                for name in [c.name for c in cfgs]:
                    m = obj["results"][kind][set_name][name]
                    print(
                        f"    {name:26s} acc={100 * m['sent_acc']:6.2f} "
                        f"cer={100 * m['cer_micro']:5.2f} head={100 * m['head_acc']:6.2f} "
                        f"oracle={100 * m['oracle']:6.2f} "
                        f"p50={m['latency_ms']['total']['p50']:6.1f}ms "
                        f"p95={m['latency_ms']['total']['p95']:6.1f}ms",
                        flush=True,
                    )
                base = res.get("baseline")
                best_name = "stage_c_k8"
                cand = res.get(best_name)
                if base and cand and len(base) == len(cand):
                    better = [(x, y) for x, y in zip(cand, base) if x[3] and not y[3]]
                    worse = [(x, y) for x, y in zip(cand, base) if y[3] and not x[3]]
                    obj["examples"][f"{kind}/{set_name}"] = {
                        "num_improved": len(better),
                        "num_worsened": len(worse),
                        "improved": [
                            {"gold": x[1], "before": y[0], "after": x[0]}
                            for x, y in better[:5]
                        ],
                        "worsened": [
                            {"gold": y[1], "before": y[0], "after": x[0]}
                            for x, y in worse[:5]
                        ],
                    }

            write_final(obj, notes, args)

    write_final(obj, notes, args)


if __name__ == "__main__":
    main()
