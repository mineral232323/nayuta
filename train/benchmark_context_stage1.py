"""Phase 2 の統合評価: Dual-Encoder 文脈付き Stage 1 の精度・アブレーション・レイテンシ。

`train/context_lattice_scorer.py`（Dual-Encoder）と学習済みアセット
（`logs/context_stage1/`）を使い、端末出荷構成との比較を 1 か所で行う。

比較する構成
------------
============================  ============================================================
名前                          中身
============================  ============================================================
``A_baseline``                現行 Stage 1。``lexicon.ndict`` + ``bigram.bin`` +
                              ``scorer.onnx``（beam=32, want=48, delta=1.0, beta=0.5）
``B1_dual_fp32``              Dual-Encoder（FP32 語ベクトル表）だけで Stage 1
``B2_dual_fp32_onnx``         Dual-Encoder で ``beam_search`` を誘導し、``scorer.onnx``
                              の Stage B スコアも全ラティスで融合
``B2_dual_guide_stageb``      ``B1`` で ``beam_search`` → 得られた ``WANT=48`` 経路の弧
                              だけを ``scorer.onnx`` で再採点（Stage B の軽量版）
``C1_dual_int8``              ``B1`` の INT8 量子化版
``C2_dual_int8_onnx``         ``B2`` の INT8 量子化版
``C2_dual_guide_stageb``      ``B2_dual_guide_stageb`` の INT8 量子化版
``B3_dual_rerank_fp32``       （追加診断）生成は ``A`` と同じで、N-best の並びだけ
                              Dual-Encoder で付け替える
============================  ============================================================

``(alpha, beta)``（局所/大域の重み）と ``scorer.onnx`` との融合重み ``w`` は
**開発セット（``valid_v3`` の先頭 ``--dev-limit`` 文）で較正し、全テストセットで固定**
する。テストセット（``wiki2000`` / ``sns2000`` / ``head_prior_wrong`` / ``suru_amb`` /
AJIMEE）はどれも較正に使わない（``train.train_context_scorer`` と同じリーク判定で
開発セットからも除外する）。

アブレーション
--------------
AJIMEE raw + ``head_prior_wrong`` + ``suru_amb`` で
``local`` のみ（``beta=0``）/ ``global`` のみ（``alpha=0``）/ ``local + global`` を比較する。

レイテンシ（CPU B=1, threads=2）
-------------------------------
* ``ContextEncoder`` ONNX forward
* 語ベクトル表の参照 + 内積（+ 追加コスト辞書の構築）
* ``beam_search``
* 参考: 現行 ``scorer.onnx`` の Stage 1 全体

使い方::

    .venv/bin/python -m train.benchmark_context_stage1 \\
        --out-json logs/context_stage1/benchmark_results.json

注意: ``uv run python`` は CUDA 版 torch を CPU 版で上書きするため使わない。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.analyze_errors_v4 import (  # noqa: E402
    BEAM,
    BETA,
    GEN_DELTA,
    MAX_CANDIDATES,
    WANT,
    dedup_scored_paths,
    stage1_convert_with_costs,
)
from train.context_lattice_scorer import (  # noqa: E402
    ContextLatticeScorer,
    OnnxContextEncoderRunner,
    WordEmbeddingTable,
)
from train.conv import kata2hira, normalize  # noqa: E402
from train.eval_ajimee import (  # noqa: E402
    DEFAULT_TAU_ERR_APPLY,
    DEFAULT_TAU_MARGIN,
    _run_refiner_on_paths,
    calc_min_cer,
)
from train.eval_surface_refiner import (  # noqa: E402
    DEFAULT_PATH_WEIGHTS,
    OnnxRefinerRunner,
    PathWeights,
    path_weights_from,
)
from train.evaluate_v2 import OnnxScorer, path_surface  # noqa: E402
from train.scorer import CharVocab  # noqa: E402
from train.train_context_scorer import (  # noqa: E402
    AJIMEE,
    EVAL_SETS,
    TrainConfig,
    build_ajimee_guard,
    build_models,
    load_eval_exclusions,
)

ALPHA_GRID: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
BETA_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
W_GRID: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
ORACLE_KS: Tuple[int, ...] = (4, 8, 48)

#: アブレーションの対象（`--ablate` で変更できる）。
ABLATION_SETS: Tuple[str, ...] = ("ajimee_raw", "head_prior_wrong", "suru_amb")


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------


@dataclass
class EvalItem:
    """評価 1 件（AJIMEE も Nayuta 評価セットもこの形にそろえる）。"""

    ctx: str
    read: str
    refs: Tuple[str, ...]
    words: Optional[Tuple[Tuple[str, str], ...]] = None


def load_nayuta_set(path: str, limit: int = 0) -> List[EvalItem]:
    """``data/eval/*.jsonl``（``ctx`` / ``read`` / ``words``）を読む。"""
    out: List[EvalItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            words = rec.get("words") or []
            if not words:
                continue
            out.append(
                EvalItem(
                    ctx=str(rec.get("ctx") or ""),
                    read=str(rec["read"]),
                    refs=("".join(str(w[1]) for w in words),),
                    words=tuple((str(w[0]), str(w[1])) for w in words),
                )
            )
            if limit and len(out) >= limit:
                break
    return out


def load_ajimee(path: str, mode: str = "raw", limit: int = 0) -> List[EvalItem]:
    """AJIMEE-Bench を ``mode=raw``（``eval_ajimee.py`` と同じ入力処理）で読む。"""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    out: List[EvalItem] = []
    for item in items:
        if mode != "raw":
            raise ValueError(f"未対応の mode: {mode}")
        out.append(
            EvalItem(
                ctx=str(item.get("context_text") or ""),
                read=kata2hira(normalize(str(item.get("input") or ""))),
                refs=tuple(str(x) for x in item.get("expected_output") or []),
            )
        )
        if limit and len(out) >= limit:
            break
    return out


def load_dev_slice(
    path: str, *, limit: int, offset: int, eval_keys: Dict[str, set], guard: Any
) -> List[EvalItem]:
    """較正用の開発セット（評価セット・AJIMEE と重なる文は除く）。"""
    from train.prep_data import crc32

    out: List[EvalItem] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            rec = json.loads(line)
            words = rec.get("words") or []
            read = str(rec.get("read") or "")
            if not words or not read:
                continue
            gold = "".join(str(w[1]) for w in words)
            key = crc32(read + "\t" + gold)
            if any(key in keys for keys in eval_keys.values()):
                continue
            if guard.blocked(read, gold):
                continue
            out.append(
                EvalItem(
                    ctx=str(rec.get("ctx") or ""),
                    read=read,
                    refs=(gold,),
                    words=tuple((str(w[0]), str(w[1])) for w in words),
                )
            )
            if len(out) >= limit:
                break
    return out


# ---------------------------------------------------------------------------
# Dual-Encoder の読み込み
# ---------------------------------------------------------------------------


@dataclass
class DualModel:
    """``logs/context_stage1`` の学習済みアセット一式。"""

    ctx_enc: torch.nn.Module
    word_enc: torch.nn.Module
    table: WordEmbeddingTable
    scorer: ContextLatticeScorer
    runner: OnnxContextEncoderRunner
    config: TrainConfig
    variant: str
    table_path: str


def load_dual_model(
    out_dir: str,
    *,
    variant: str,
    vocab: CharVocab,
    device: torch.device,
    threads: int = 2,
) -> DualModel:
    """チェックポイント・語ベクトル表・ONNX を読み、``ContextLatticeScorer`` を作る。"""
    ckpt = os.path.join(out_dir, "context_scorer.pt")
    onnx_path = os.path.join(out_dir, "context_encoder.onnx")
    table_path = os.path.join(out_dir, f"word_table_{variant}.npz")
    if not os.path.exists(ckpt):
        raise SystemExit(f"チェックポイントがありません: {ckpt}")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**state["train_config"])
    ctx_enc, word_enc = build_models(vocab.size, cfg)
    ctx_enc.load_state_dict(state["context_encoder"])
    word_enc.load_state_dict(state["word_encoder"])
    ctx_enc.to(device).eval()
    word_enc.to(device).eval()

    table = WordEmbeddingTable.load(table_path)
    word_id_map: Dict[Tuple[str, str], int] = {}
    ids_path = os.path.join(out_dir, "word_ids.tsv")
    if os.path.exists(ids_path):
        with open(ids_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    word_id_map[(parts[0], parts[1])] = int(parts[2])
    runner = OnnxContextEncoderRunner(onnx_path, threads=threads)
    scorer = ContextLatticeScorer(
        ctx_enc,
        word_enc,
        table,
        vocab=vocab,
        alpha=1.0,
        beta=1.0,
        device=device,
        word_id_map=word_id_map,
        onnx_runner=runner,
    )
    return DualModel(
        ctx_enc=ctx_enc,
        word_enc=word_enc,
        table=table,
        scorer=scorer,
        runner=runner,
        config=cfg,
        variant=variant,
        table_path=table_path,
    )


# ---------------------------------------------------------------------------
# 変換（構成ごと）
# ---------------------------------------------------------------------------


@dataclass
class ConvConfig:
    """1 つの評価構成。"""

    name: str
    label: str
    use_ctx: bool = False
    use_onnx: bool = False
    variant: str = "fp32"  # 語ベクトル表の種類（"fp32" / "int8"）
    rerank: bool = False  # 現行 Stage 1 の N-best を Dual-Encoder で並べ替えるだけ
    #: Dual-Encoder で ``beam_search`` を誘導し、得られた経路だけを ``scorer.onnx``
    #: で採点し直す（Stage B。全ラティス採点をしないので軽い）
    guide_onnx: bool = False
    alpha: float = 1.0
    beta: float = 1.0
    onnx_weight: float = 0.5
    beam: int = BEAM
    want: int = WANT
    delta: float = GEN_DELTA
    baseline_beta: float = BETA


@dataclass
class Paths:
    """変換結果（表記重複除去済み・上位から順）。"""

    items: List[Tuple[str, float, Sequence[Any]]] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def surfaces(self) -> List[str]:
        return [s for s, _c, _p in self.items]

    @property
    def top1(self) -> str:
        return self.items[0][0] if self.items else ""


def build_ctx_extra(scorer: ContextLatticeScorer, ctx: str, read: str, by_start: Any) -> Dict[Tuple[int, int], Dict[str, float]]:
    """`span_arc_dots` から ``-(alpha*local + beta*global)`` の ``extra`` を作る。"""
    dots, _stats = scorer.span_arc_dots(ctx, read, by_start)
    alpha, beta = scorer.alpha, scorer.beta
    return {
        key: {surf: -(alpha * dl + beta * dg) for surf, (dl, dg) in d.items()}
        for key, d in dots.items()
    }


def path_cost(
    path: Sequence[Any],
    extra: Mapping[Tuple[int, int], Mapping[str, float]],
    lm: Optional[Any] = None,
    delta: Optional[float] = None,
) -> float:
    """経路のコストを ``lattice_v4.beam_search`` と同じ式で計算する。

    * ``conn`` が取れる連接（``prev is not None``）は**置換**（``arc.cost`` は使わない）
    * 取れない連接は ``arc.cost + delta``
    * 先頭の弧は ``arc.cost``
    * 最後に ``extra``（Dual-Encoder / ``scorer.onnx`` の追加コスト）を足す

    ここを unigram の総和にすると、Stage 2（``SurfaceRefiner``）が受け取る Stage 1
    のコストが bigram と食い違う（経路の並びも Stage 1 と一致しない）。
    """
    use_bigram = lm is not None and delta is not None and delta < 1e8
    total = 0.0
    prev: Optional[str] = None
    for a in path:
        cost = a.cost
        if use_bigram:
            conn = lm.conn(prev, a.cand.surface, delta)
            if prev is not None and conn is not None:
                cost = conn
            elif prev is not None:
                cost = a.cost + delta
        total += cost + extra.get((a.start, a.end), {}).get(a.cand.surface, 0.0)
        prev = a.cand.surface
    return float(total)


def convert_paths(
    item: EvalItem,
    cfg: ConvConfig,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    onnx_scorer: OnnxScorer,
    dual: Optional[DualModel],
) -> Paths:
    """1 件を変換し、表記重複除去済みの N-best を返す（``timings`` 付き）。"""
    read = item.read
    out = Paths()
    if not read:
        return out
    t0 = time.perf_counter()
    n, by_start = lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=min(lex.max_len, 24),
        max_candidates=MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )
    out.timings["lattice"] = (time.perf_counter() - t0) * 1000.0

    if cfg.rerank:
        if dual is None:
            raise ValueError("rerank には DualModel が必要です")
        dual.scorer.alpha = cfg.alpha
        dual.scorer.beta = cfg.beta
        # 生成は現行 Stage 1 と同じ（候補集合 = A）。順位だけ文脈で付け替える。
        scored, _spans = stage1_convert_with_costs(
            item.ctx,
            read,
            lex,
            lm,
            onnx_scorer,
            beam=cfg.beam,
            want=cfg.want,
            delta=cfg.delta,
            beta=cfg.baseline_beta,
        )
        dedup = dedup_scored_paths(scored)
        t0 = time.perf_counter()
        dots, _stats = dual.scorer.span_arc_dots(item.ctx, read, by_start)
        out.timings["ctx_and_dot"] = (time.perf_counter() - t0) * 1000.0
        rescored: List[Tuple[str, float, Sequence[Any]]] = []
        for surf, cost, path in dedup:
            add = 0.0
            for a in path:
                dl, dg = dots.get((a.start, a.end), {}).get(a.cand.surface, (0.0, 0.0))
                add -= cfg.alpha * dl + cfg.beta * dg
            rescored.append((surf, float(cost) + add, path))
        rescored.sort(key=lambda t: t[1])
        out.items = rescored
        return out

    if not cfg.use_ctx and not cfg.use_onnx:
        # 現行 Stage 1（端末 LatticeConverter と同じ式）
        scored, _spans = stage1_convert_with_costs(
            item.ctx,
            read,
            lex,
            lm,
            onnx_scorer,
            beam=cfg.beam,
            want=cfg.want,
            delta=cfg.delta,
            beta=cfg.baseline_beta,
        )
        out.items = dedup_scored_paths(scored)
        return out

    extra: Dict[Tuple[int, int], Dict[str, float]] = {}
    if cfg.use_ctx:
        if dual is None:
            raise ValueError("use_ctx には DualModel が必要です")
        dual.scorer.alpha = cfg.alpha
        dual.scorer.beta = cfg.beta
        t0 = time.perf_counter()
        dots, stats = dual.scorer.span_arc_dots(item.ctx, read, by_start)
        # 文脈 forward + 語表参照 + 内積（内訳は profile_latency で測る）
        out.timings["ctx_and_dot"] = (time.perf_counter() - t0) * 1000.0
        out.timings["n_unique_spans"] = float(stats.get("n_unique_spans", 0))
        for key, d in dots.items():
            extra[key] = {
                surface: -(cfg.alpha * dl + cfg.beta * dg)
                for surface, (dl, dg) in d.items()
            }
    if cfg.use_onnx and not cfg.guide_onnx:
        t0 = time.perf_counter()
        spans = lattice_v4.lattice_spans(by_start, MAX_CANDIDATES)
        logp = lattice_v4.score_lattice(onnx_scorer, item.ctx, read, spans)
        fuse = lattice_v4.fuse_extra(logp, cfg.onnx_weight, center="max")
        out.timings["onnx_ms"] = (time.perf_counter() - t0) * 1000.0
        for key, d in fuse.items():
            dst = extra.setdefault(key, {})
            for surface, cost in d.items():
                dst[surface] = dst.get(surface, 0.0) + cost

    t0 = time.perf_counter()
    paths = lattice_v4.beam_search(
        n,
        by_start,
        beam=cfg.beam,
        want=cfg.want,
        lm=lm,
        delta=cfg.delta,
        extra=extra,
    )
    out.timings["beam_ms"] = (time.perf_counter() - t0) * 1000.0

    if cfg.guide_onnx:
        # Stage B: Dual-Encoder が生成した経路の弧だけを ``scorer.onnx`` で採点し直す。
        # 全ラティス採点（``use_onnx``）と同じ信号を、``want`` 本ぶんの計算で使う。
        t0 = time.perf_counter()
        stageb: Dict[Tuple[int, int], List[Any]] = {}
        for p in paths:
            for a in p:
                lst = stageb.setdefault((a.start, a.end), [])
                if len(lst) >= MAX_CANDIDATES:
                    continue
                if any(c.surface == a.cand.surface for c in lst):
                    continue
                lst.append(a.cand)
        logp = lattice_v4.score_lattice(onnx_scorer, item.ctx, read, stageb)
        fuse = lattice_v4.fuse_extra(logp, cfg.onnx_weight, center="max")
        out.timings["stageb_onnx_ms"] = (time.perf_counter() - t0) * 1000.0
        for key, d in fuse.items():
            dst = extra.setdefault(key, {})
            for surface, cost in d.items():
                dst[surface] = dst.get(surface, 0.0) + cost
        # 採点し直したら並びも付け替える（beam の順位は Dual-Encoder 単体のもの）
        paths = [
            p
            for _c, p in sorted(
                ((path_cost(p, extra, lm, cfg.delta), p) for p in paths),
                key=lambda t: t[0],
            )
        ]

    # 表記重複除去（beam の順位 = その構成のスコア順）。
    # 経路コストは「辞書コスト + 追加コスト」= その構成の Cost-Fused スコア。
    seen: set = set()
    items: List[Tuple[str, float, Sequence[Any]]] = []
    for p in paths:
        surf = path_surface(p)
        if surf in seen:
            continue
        seen.add(surf)
        cost = path_cost(p, extra, lm, cfg.delta)
        items.append((surf, cost, p))
    out.items = items
    return out


# ---------------------------------------------------------------------------
# 指標
# ---------------------------------------------------------------------------


def rate(n: int, d: int) -> float:
    return round(n / max(d, 1), 4)


def summarize(items: Sequence[EvalItem], results: Sequence[Paths]) -> Dict[str, Any]:
    """1 データセット × 1 構成の指標をまとめる。"""
    n = len(items)
    top1 = 0
    cers: List[float] = []
    eds = 0
    reflen = 0
    oracle = {k: 0 for k in ORACLE_KS}
    for item, res in zip(items, results):
        surf = res.top1
        if surf in item.refs:
            top1 += 1
        cer, ed, rlen = calc_min_cer(item.refs, surf)
        cers.append(cer)
        eds += ed
        reflen += rlen
        surfaces = res.surfaces
        for k in ORACLE_KS:
            if any(s in item.refs for s in surfaces[:k]):
                oracle[k] += 1
    out: Dict[str, Any] = {
        "n": n,
        "top1": rate(top1, n),
        "mean_min_cer": round(float(np.mean(cers)), 4) if cers else 0.0,
        "micro_cer": round(eds / max(reflen, 1), 4),
    }
    for k in ORACLE_KS:
        out[f"oracle@{k}"] = rate(oracle[k], n)
    return out


def summarize_stage2(
    items: Sequence[EvalItem], surfaces: Sequence[str]
) -> Dict[str, Any]:
    """Stage 2（SurfaceRefiner）適用後の Top-1 / MinCER。"""
    n = len(items)
    ok = 0
    cers: List[float] = []
    eds = 0
    reflen = 0
    for item, surf in zip(items, surfaces):
        if surf in item.refs:
            ok += 1
        cer, ed, rlen = calc_min_cer(item.refs, surf)
        cers.append(cer)
        eds += ed
        reflen += rlen
    return {
        "top1": rate(ok, n),
        "mean_min_cer": round(float(np.mean(cers)), 4) if cers else 0.0,
        "micro_cer": round(eds / max(reflen, 1), 4),
    }


# ---------------------------------------------------------------------------
# 開発セットでの較正
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class PreparedItem:
    """較正用に前計算したラティスと内積成分。"""

    item: EvalItem
    n: int
    by_start: Dict[int, List[Any]]
    dots: Dict[Tuple[int, int], Dict[str, Tuple[float, float]]]


def prepare_items(
    items: Sequence[EvalItem],
    lex: lattice_v4.NdictLexicon,
    dual: DualModel,
) -> List[PreparedItem]:
    """較正用に、文脈エンコーダの forward を 1 回だけ走らせて内積を保持する。"""
    out: List[PreparedItem] = []
    for item in items:
        if not item.read:
            continue
        n, by_start = lattice_v4.build_arcs(
            item.read,
            lex.spans(item.read),
            max_span_len=min(lex.max_len, 24),
            max_candidates=MAX_CANDIDATES,
            unk_cost=lex.unk_cost,
            dedup_unk=True,
        )
        dots, _stats = dual.scorer.span_arc_dots(item.ctx, item.read, by_start)
        out.append(PreparedItem(item=item, n=n, by_start=by_start, dots=dots))
    return out


def _extra_from_dots(
    dots: Mapping[Tuple[int, int], Mapping[str, Tuple[float, float]]],
    alpha: float,
    beta: float,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    return {
        key: {s: -(alpha * dl + beta * dg) for s, (dl, dg) in d.items()}
        for key, d in dots.items()
    }


def _beam_top1(
    prepared: Sequence[PreparedItem],
    extra_fn: Any,
    lm: lattice_v4.BinBigramLM,
    *,
    beam: int = BEAM,
    want: int = WANT,
    delta: float = GEN_DELTA,
) -> Tuple[int, int]:
    """``extra_fn(prepared) -> extra`` で変換し、文単位の完全一致率を数える。"""
    ok = 0
    total = 0
    for idx, prep in enumerate(prepared):
        extra = extra_fn(idx, prep)
        paths = lattice_v4.beam_search(
            prep.n,
            prep.by_start,
            beam=beam,
            want=want,
            lm=lm,
            delta=delta,
            extra=extra,
        )
        top = path_surface(paths[0]) if paths else ""
        if top in prep.item.refs:
            ok += 1
        total += 1
    return ok, total


def calibrate(
    dev: Sequence[EvalItem],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    onnx_scorer: OnnxScorer,
    dual: DualModel,
    *,
    beam: int = BEAM,
    want: int = WANT,
    delta: float = GEN_DELTA,
) -> Dict[str, Any]:
    """開発セットで ``(alpha, beta)`` と ``scorer.onnx`` 融合重み ``w`` を選ぶ。

    文単位の完全一致率（端末の Stage 1 Top-1 と同じ指標）を最大化する。
    同率なら小さい重みを選ぶ（過剰適合を避ける）。
    """
    prepared = prepare_items(dev, lex, dual)
    if not prepared:
        return {"alpha": 1.0, "beta": 1.0, "onnx_weight": 0.5, "dev_n": 0, "grid": []}

    grid: List[Dict[str, Any]] = []
    best: Optional[Tuple[float, float, float]] = None  # (acc, alpha, beta)
    for alpha in ALPHA_GRID:
        for beta in BETA_GRID:
            ok, total = _beam_top1(
                prepared,
                lambda _i, p, a=alpha, b=beta: _extra_from_dots(p.dots, a, b),
                lm,
                beam=beam,
                want=want,
                delta=delta,
            )
            acc = ok / max(total, 1)
            grid.append({"alpha": alpha, "beta": beta, "top1": round(acc, 4)})
            key = (acc, -alpha, -beta)
            if best is None or key > (best[0], -best[1], -best[2]):
                best = (acc, alpha, beta)
    assert best is not None
    alpha, beta = best[1], best[2]
    print(
        f"[calib] dev n={len(prepared)} alpha={alpha} beta={beta} "
        f"top1={best[0]:.4f}",
        flush=True,
    )

    # ``scorer.onnx`` との融合重み（Dual-Encoder で探索を誘導したうえで足す）
    logps: List[Dict[Tuple[int, int], Dict[str, float]]] = []
    for prep in prepared:
        spans = lattice_v4.lattice_spans(prep.by_start, MAX_CANDIDATES)
        logps.append(
            lattice_v4.score_lattice(onnx_scorer, prep.item.ctx, prep.item.read, spans)
        )

    def make_extra(w: float) -> Any:
        def _fn(idx: int, prep: PreparedItem) -> Dict[Tuple[int, int], Dict[str, float]]:
            extra = _extra_from_dots(prep.dots, alpha, beta)
            fuse = lattice_v4.fuse_extra(logps[idx], w, center="max")
            for key, d in fuse.items():
                dst = extra.setdefault(key, {})
                for surface, cost in d.items():
                    dst[surface] = dst.get(surface, 0.0) + cost
            return extra

        return _fn

    w_grid: List[Dict[str, Any]] = []
    best_w = (0.0, W_GRID[0])
    for w in W_GRID:
        ok, total = _beam_top1(prepared, make_extra(w), lm, beam=beam, want=want, delta=delta)
        acc = ok / max(total, 1)
        w_grid.append({"onnx_weight": w, "top1": round(acc, 4)})
        if acc > best_w[0]:
            best_w = (acc, w)
    print(f"[calib] onnx_weight={best_w[1]} top1={best_w[0]:.4f}", flush=True)
    return {
        "dev_n": len(prepared),
        "alpha": alpha,
        "beta": beta,
        "onnx_weight": best_w[1],
        "alpha_beta_grid": grid,
        "onnx_weight_grid": w_grid,
        "dev_top1_dual": best[0],
        "dev_top1_dual_onnx": best_w[0],
    }


# ---------------------------------------------------------------------------
# 評価本体
# ---------------------------------------------------------------------------


def run_stage2(
    item: EvalItem,
    res: Paths,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    onnx_scorer: OnnxScorer,
    refiner: OnnxRefinerRunner,
    path_weights: PathWeights,
) -> str:
    """Stage 2（ModernBERT-ja-70M SurfaceRefiner）で Stage 1 の N-best を補正する。

    Stage 1 が出した経路列をそのまま渡す（``eval_ajimee._run_refiner_on_paths`` と
    同じ手順）。Refiner の入力特徴には現行 ``scorer.onnx`` の logit も含まれるため、
    ``B1``/``C1``（Dual-Encoder 単体）でも Stage 2 側は同じ構成で動かす。
    """
    if not res.items:
        return res.top1
    surf, _details = _run_refiner_on_paths(
        item.ctx,
        item.read,
        res.items,
        lex,
        lm,
        onnx_scorer,
        refiner,
        beta=BETA,
        tau_err_apply=DEFAULT_TAU_ERR_APPLY,
        tau_margin=DEFAULT_TAU_MARGIN,
        use_mask=False,
        tau_mask=0.25,
        mask_rounds=1,
        topk_paths=1,
        path_weights=path_weights,
        use_base_cost=False,
    )
    return surf


def evaluate_config(
    items: Sequence[EvalItem],
    cfg: ConvConfig,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    onnx_scorer: OnnxScorer,
    dual: Optional[DualModel],
    *,
    refiner: Optional[OnnxRefinerRunner] = None,
    path_weights: PathWeights = DEFAULT_PATH_WEIGHTS,
    with_stage2: bool = False,
    progress: str = "",
) -> Dict[str, Any]:
    """1 データセット × 1 構成を評価する。"""
    t0 = time.time()
    results: List[Paths] = []
    for item in items:
        results.append(convert_paths(item, cfg, lex, lm, onnx_scorer, dual))
    out = summarize(items, results)
    if with_stage2 and refiner is not None:
        surfaces = [
            run_stage2(item, res, lex, lm, onnx_scorer, refiner, path_weights)
            for item, res in zip(items, results)
        ]
        out["stage2"] = summarize_stage2(items, surfaces)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out["config"] = cfg.name
    if progress:
        print(f"  [eval] {progress} {cfg.name} {out['elapsed_sec']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# レイテンシ・フットプリント
# ---------------------------------------------------------------------------


def profile_latency(
    items: Sequence[EvalItem],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    onnx_scorer: OnnxScorer,
    dual: DualModel | None,
    *,
    limit: int = 100,
    beam: int = BEAM,
    want: int = WANT,
    delta: float = GEN_DELTA,
) -> Dict[str, Any]:
    """CPU B=1（threads 固定）でのレイテンシ内訳を測る。

    ``ContextEncoder`` forward は ONNX（``OnnxContextEncoderRunner``）で測り、
    語表参照 + 内積は「``span_arc_dots`` 全体 - 文脈 forward - id 構築」の差として
    求める（同じ処理を 2 回走らせないため）。
    """
    from train.context_lattice_scorer import encode_context_input

    rows = [it for it in items[:limit] if it.read]
    if not rows:
        return {}
    acc: Dict[str, List[float]] = {
        "lattice": [],
        "encode_ids": [],
        "ctx_encoder": [],
        "ctx_and_dot": [],
        "dot_table": [],
        "beam_dual": [],
        "stageb_onnx": [],
        "stage1_baseline": [],
    }
    # GC が途中で走ると 20ms 級の揺れが出るので、計測区間だけ止める
    gc.collect()
    gc.disable()
    try:
      for item in rows:
        t0 = time.perf_counter()
        n, by_start = lattice_v4.build_arcs(
            item.read,
            lex.spans(item.read),
            max_span_len=min(lex.max_len, 24),
            max_candidates=MAX_CANDIDATES,
            unk_cost=lex.unk_cost,
            dedup_unk=True,
        )
        acc["lattice"].append((time.perf_counter() - t0) * 1000.0)

        if dual is not None:
            scorer = dual.scorer
            eff_max_read = min(scorer.max_read, max(1, scorer.context_encoder.max_seq_len - 3))
            eff_max_ctx = min(
                scorer.max_ctx,
                max(0, scorer.context_encoder.max_seq_len - min(len(item.read), eff_max_read) - 3),
            )
            t0 = time.perf_counter()
            ids, read_off, used = encode_context_input(
                scorer.vocab, item.ctx, item.read, max_ctx=eff_max_ctx, max_read=eff_max_read
            )
            valid = sorted(
                {(a.start, a.end) for i in sorted(by_start) for a in by_start[i] if a.end <= used}
            )
            acc["encode_ids"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            dual.runner.span_vectors(ids, valid, read_off)
            acc["ctx_encoder"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            dots, _stats = scorer.span_arc_dots(item.ctx, item.read, by_start)
            total_ms = (time.perf_counter() - t0) * 1000.0
            acc["ctx_and_dot"].append(total_ms)
            acc["dot_table"].append(
                max(0.0, total_ms - acc["encode_ids"][-1] - acc["ctx_encoder"][-1])
            )

            extra = {
                key: {s: -(1.0 * dl + 1.0 * dg) for s, (dl, dg) in d.items()}
                for key, d in dots.items()
            }
            t0 = time.perf_counter()
            paths = lattice_v4.beam_search(
                n, by_start, beam=beam, want=want, lm=lm, delta=delta, extra=extra
            )
            acc["beam_dual"].append((time.perf_counter() - t0) * 1000.0)

            # Stage B（経路だけを scorer.onnx で再採点）のコスト
            stageb: Dict[Tuple[int, int], List[Any]] = {}
            for p in paths:
                for a in p:
                    lst = stageb.setdefault((a.start, a.end), [])
                    if len(lst) >= MAX_CANDIDATES:
                        continue
                    if any(c.surface == a.cand.surface for c in lst):
                        continue
                    lst.append(a.cand)
            t0 = time.perf_counter()
            lattice_v4.score_lattice(onnx_scorer, item.ctx, item.read, stageb)
            acc["stageb_onnx"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        stage1_convert_with_costs(
            item.ctx, item.read, lex, lm, onnx_scorer, beam=beam, want=want, delta=delta, beta=BETA
        )
        acc["stage1_baseline"].append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.enable()

    out = {
        "n_sent": len(rows),
        "threads": 2,
        **{f"{k}_ms": round(float(statistics.median(v)), 3) for k, v in acc.items() if v},
        **{f"{k}_mean_ms": round(float(np.mean(v)), 3) for k, v in acc.items() if v},
    }
    if dual is not None and acc["ctx_encoder"] and acc["beam_dual"] and acc["dot_table"]:
        out["dual_total_ms"] = round(
            float(statistics.median(acc["lattice"]))
            + float(statistics.median(acc["ctx_and_dot"]))
            + float(statistics.median(acc["beam_dual"])),
            3,
        )
    return out


def footprint(
    out_dir: str,
    lex: lattice_v4.NdictLexicon,
    onnx_scorer_path: str,
    *,
    topk: int = MAX_CANDIDATES,
) -> Dict[str, Any]:
    """語ベクトル表と ONNX のサイズを実測して返す。"""
    n_entries = sum(len(cands[:topk]) for cands in lex.entries.values())
    d_local, d_global = 64, 64
    fp32_per_word = (d_local + d_global) * 4
    int8_per_word = (d_local + d_global) * 1 + 8  # 行スケール（local/global 各 float32）
    out: Dict[str, Any] = {
        "n_lexicon_entries": n_entries,
        "d_local": d_local,
        "d_global": d_global,
        "fp32_bytes_per_word": fp32_per_word,
        "int8_bytes_per_word": int8_per_word,
        "fp32_total_mb": round(n_entries * fp32_per_word / 1024 / 1024, 1),
        "int8_total_mb": round(n_entries * int8_per_word / 1024 / 1024, 1),
    }
    # 辞書候補の打ち切り（topk）を変えたときの表サイズ。端末に載るかはここで決まる。
    by_topk: Dict[str, Dict[str, Any]] = {}
    for k in (MAX_CANDIDATES, 4, 2):
        n_k = sum(len(cands[:k]) for cands in lex.entries.values())
        by_topk[str(k)] = {
            "n_entries": n_k,
            "int8_total_mb": round(n_k * int8_per_word / 1024 / 1024, 1),
            "fp32_total_mb": round(n_k * fp32_per_word / 1024 / 1024, 1),
        }
    out["by_topk"] = by_topk
    for key, name in (
        ("context_encoder_onnx_mb", "context_encoder.onnx"),
        ("scorer_onnx_mb", None),
        ("refiner_onnx_mb", "surface_refiner.onnx"),
    ):
        path = (
            onnx_scorer_path
            if name is None
            else os.path.join(out_dir, name)
            if key == "context_encoder_onnx_mb"
            else os.path.join("android/app/src/main/assets/model", name)
        )
        if os.path.exists(path):
            out[key] = round(os.path.getsize(path) / 1024 / 1024, 2)
    for key, name in (
        ("word_table_fp32_npz_mb", "word_table_fp32.npz"),
        ("word_table_int8_npz_mb", "word_table_int8.npz"),
    ):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            out[key] = round(os.path.getsize(path) / 1024 / 1024, 1)
    info_path = os.path.join(out_dir, "word_table_info.json")
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            out["word_table_info"] = json.load(f)
    return out


# ---------------------------------------------------------------------------
# 表示
# ---------------------------------------------------------------------------


def print_dataset_table(name: str, rows: Mapping[str, Mapping[str, Any]]) -> None:
    """データセットごとの比較表を表示する。"""
    has_s2 = any("stage2" in r for r in rows.values())
    header = f"{'config':22s} {'top1':>7s} {'minCER':>7s} {'o@4':>6s} {'o@8':>6s} {'o@48':>6s}"
    if has_s2:
        header += f" {'s2 top1':>8s} {'s2 minCER':>9s}"
    print(f"\n=== {name} ===", flush=True)
    print(header, flush=True)
    for cfg_name, m in rows.items():
        line = (
            f"{cfg_name:22s} {m['top1'] * 100:6.2f}% {m['mean_min_cer']:7.4f} "
            f"{m.get('oracle@4', 0) * 100:5.1f}% {m.get('oracle@8', 0) * 100:5.1f}% "
            f"{m.get('oracle@48', 0) * 100:5.1f}%"
        )
        if has_s2:
            s2 = m.get("stage2")
            if s2:
                line += f" {s2['top1'] * 100:7.2f}% {s2['mean_min_cer']:9.4f}"
            else:
                line += f" {'-':>8s} {'-':>9s}"
        print(line, flush=True)


def print_calibration(calib: Mapping[str, Any]) -> None:
    print("\n=== 開発セット較正（valid_v3, 評価セット除外） ===", flush=True)
    print(f"dev n={calib.get('dev_n')}  best alpha={calib.get('alpha')} "
          f"beta={calib.get('beta')}  onnx_weight={calib.get('onnx_weight')}", flush=True)
    grid = calib.get("alpha_beta_grid") or []
    if grid:
        betas = sorted({g["beta"] for g in grid})
        print(f"{'alpha\\\\beta':12s} " + " ".join(f"{b:>6.1f}" for b in betas), flush=True)
        for alpha in sorted({g["alpha"] for g in grid}):
            cells = [g for g in grid if g["alpha"] == alpha]
            line = f"{alpha:<12.1f} "
            for b in betas:
                cell = next((c for c in cells if c["beta"] == b), None)
                line += f"{cell['top1'] * 100:5.1f}% " if cell else "   -   "
            print(line, flush=True)
    for row in calib.get("onnx_weight_grid") or []:
        print(f"  w={row['onnx_weight']:<5} top1={row['top1'] * 100:.2f}%", flush=True)


def print_latency(lat: Mapping[str, Any]) -> None:
    print("\n=== CPU B=1 レイテンシ（threads=2） ===", flush=True)
    for key, value in lat.items():
        if key.endswith("_ms"):
            print(f"  {key[:-3]:20s} {value:8.3f} ms", flush=True)
    print(f"  {'n_sent':20s} {lat.get('n_sent'):8d}", flush=True)


def print_footprint(fp: Mapping[str, Any]) -> None:
    print("\n=== フットプリント ===", flush=True)
    print(f"  語彙エントリ数           {fp['n_lexicon_entries']}", flush=True)
    print(f"  bytes/word  FP32         {fp['fp32_bytes_per_word']} B", flush=True)
    print(f"  bytes/word  INT8         {fp['int8_bytes_per_word']} B", flush=True)
    print(f"    合計 FP32              {fp['fp32_total_mb']} MB", flush=True)
    print(f"    合計 INT8              {fp['int8_total_mb']} MB", flush=True)
    for k, row in (fp.get("by_topk") or {}).items():
        print(
            f"    topk={k} エントリ        {row['n_entries']} "
            f"（INT8 {row['int8_total_mb']} MB / FP32 {row['fp32_total_mb']} MB）",
            flush=True,
        )
    for key in (
        "context_encoder_onnx_mb",
        "scorer_onnx_mb",
        "refiner_onnx_mb",
        "word_table_fp32_npz_mb",
        "word_table_int8_npz_mb",
    ):
        if key in fp:
            print(f"  {key:24s} {fp[key]} MB", flush=True)


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------


def build_configs(calib: Mapping[str, Any]) -> Dict[str, List[ConvConfig]]:
    """較正値を固定した 5 構成を返す（``variant`` で表の種類を切り替える）。"""
    alpha = float(calib.get("alpha", 1.0))
    beta = float(calib.get("beta", 1.0))
    w = float(calib.get("onnx_weight", 0.5))
    cfg = {
        "baseline": [
            ConvConfig(name="A_baseline", label="現行 Stage 1（scorer.onnx）"),
        ],
        "dual": [
            ConvConfig(
                name="B1_dual_fp32",
                label="Dual-Encoder 単体（FP32 表）",
                use_ctx=True,
                alpha=alpha,
                beta=beta,
                variant="fp32",
            ),
            ConvConfig(
                name="B2_dual_fp32_onnx",
                label="Dual-Encoder 誘導 + scorer.onnx 融合（FP32 表）",
                use_ctx=True,
                use_onnx=True,
                alpha=alpha,
                beta=beta,
                onnx_weight=w,
                variant="fp32",
            ),
            ConvConfig(
                name="B2_dual_guide_stageb",
                label="Dual-Encoder 誘導 → 経路だけ scorer.onnx で再採点（FP32 表）",
                use_ctx=True,
                use_onnx=True,
                guide_onnx=True,
                alpha=alpha,
                beta=beta,
                onnx_weight=w,
                variant="fp32",
            ),
            ConvConfig(
                name="B3_dual_rerank_fp32",
                label="現行 Stage 1 の N-best を Dual-Encoder で並べ替え（FP32 表）",
                use_ctx=True,
                alpha=alpha,
                beta=beta,
                variant="fp32",
                rerank=True,
            ),
            ConvConfig(
                name="C1_dual_int8",
                label="Dual-Encoder 単体（INT8 表）",
                use_ctx=True,
                alpha=alpha,
                beta=beta,
                variant="int8",
            ),
            ConvConfig(
                name="C2_dual_int8_onnx",
                label="Dual-Encoder 誘導 + scorer.onnx 融合（INT8 表）",
                use_ctx=True,
                use_onnx=True,
                alpha=alpha,
                beta=beta,
                onnx_weight=w,
                variant="int8",
            ),
            ConvConfig(
                name="C2_dual_guide_stageb",
                label="Dual-Encoder 誘導 → 経路だけ scorer.onnx で再採点（INT8 表）",
                use_ctx=True,
                use_onnx=True,
                guide_onnx=True,
                alpha=alpha,
                beta=beta,
                onnx_weight=w,
                variant="int8",
            ),
        ],
    }
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Encoder Stage 1 の統合評価")
    ap.add_argument("--out-dir", default="logs/context_stage1")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument(
        "--refiner", default="android/app/src/main/assets/model/surface_refiner.onnx"
    )
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--ajimee", default=AJIMEE)
    ap.add_argument("--valid-jsonl", default="data/valid_v3.jsonl")
    ap.add_argument("--dev-limit", type=int, default=400)
    ap.add_argument("--dev-offset", type=int, default=0)
    ap.add_argument("--limit-nayuta", type=int, default=0, help="wiki/sns の上限（0=全部）")
    ap.add_argument("--limit-ajimee", type=int, default=0)
    ap.add_argument(
        "--datasets",
        default="ajimee_raw,head_prior_wrong,suru_amb,wiki2000,sns2000",
        help="評価するデータセット（カンマ区切り）",
    )
    ap.add_argument(
        "--stage2-sets",
        default="ajimee_raw,head_prior_wrong,suru_amb",
        help="Stage 2（SurfaceRefiner）も回すデータセット",
    )
    ap.add_argument("--stage2-max-items", type=int, default=800)
    ap.add_argument(
        "--ablate",
        default="ajimee_raw,head_prior_wrong,suru_amb",
        help="local/global アブレーションを行うデータセット",
    )
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--latency-n", type=int, default=100)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--out-json", default="logs/context_stage1/benchmark_results.json")
    args = ap.parse_args()

    device = torch.device("cpu")  # 端末 proxy。ONNX も CPU。
    vocab = CharVocab(args.vocab)
    t0 = time.time()
    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    print(f"[init] 辞書・bigram 読み込み {time.time() - t0:.1f}s", flush=True)
    onnx_scorer = OnnxScorer(args.onnx, args.vocab, threads=args.threads)
    refiner = OnnxRefinerRunner(args.refiner, args.vocab, threads=args.threads)
    path_weights = path_weights_from(refiner, args)

    duals: Dict[str, DualModel] = {}
    for variant in ("fp32", "int8"):
        t0 = time.time()
        try:
            duals[variant] = load_dual_model(
                args.out_dir, variant=variant, vocab=vocab, device=device, threads=args.threads
            )
            print(
                f"[init] dual({variant}) 読み込み {time.time() - t0:.1f}s "
                f"table={len(duals[variant].table)} 件",
                flush=True,
            )
        except (FileNotFoundError, KeyError) as exc:
            print(f"[warn] dual({variant}) を読み込めません: {exc}", flush=True)

    # --- データセット ---
    datasets: Dict[str, List[EvalItem]] = {}
    wanted = [s.strip() for s in args.datasets.split(",") if s.strip()]
    if "ajimee_raw" in wanted:
        datasets["ajimee_raw"] = load_ajimee(args.ajimee, "raw", args.limit_ajimee)
    for name, path in (
        ("head_prior_wrong", "data/eval/head_prior_wrong.jsonl"),
        ("suru_amb", "data/eval/suru_amb.jsonl"),
        ("wiki2000", "data/eval/wiki2000.jsonl"),
        ("sns2000", "data/eval/sns2000.jsonl"),
    ):
        if name in wanted and os.path.exists(path):
            limit = args.limit_nayuta if name in ("wiki2000", "sns2000") else 0
            datasets[name] = load_nayuta_set(path, limit)
    for name, items in datasets.items():
        print(f"[data] {name}: {len(items)} 件", flush=True)

    # --- 開発セットでの較正（テストセットは一切使わない） ---
    eval_keys, _union = load_eval_exclusions(EVAL_SETS)
    guard = build_ajimee_guard(args.ajimee)
    dev = load_dev_slice(
        args.valid_jsonl,
        limit=args.dev_limit,
        offset=args.dev_offset,
        eval_keys=eval_keys,
        guard=guard,
    )
    print(f"[calib] dev {len(dev)} 件（評価セット・AJIMEE と重なる文は除外）", flush=True)
    if "fp32" in duals:
        calib = calibrate(dev, lex, lm, onnx_scorer, duals["fp32"])
        print_calibration(calib)
    else:  # Dual-Encoder 未学習でもベースライン（A）だけは測れる
        calib = {
            "dev_n": len(dev),
            "alpha": 1.0,
            "beta": 1.0,
            "onnx_weight": 0.5,
            "alpha_beta_grid": [],
            "onnx_weight_grid": [],
        }
        print("[warn] Dual-Encoder が無いので較正をスキップ（既定値）", flush=True)

    configs = build_configs(calib)
    stage2_sets = {s.strip() for s in args.stage2_sets.split(",") if s.strip()}

    # --- 本評価 ---
    results: Dict[str, Dict[str, Any]] = {}
    for name, items in datasets.items():
        rows: Dict[str, Any] = {}
        do_s2 = name in stage2_sets and len(items) <= args.stage2_max_items
        if name in stage2_sets and not do_s2:
            print(
                f"[warn] {name} は n={len(items)} > {args.stage2_max_items} のため "
                f"Stage 2 をスキップ（--stage2-max-items で変更）",
                flush=True,
            )
        for cfg in configs["baseline"] + configs["dual"]:
            dual = duals.get(cfg.variant) if cfg.use_ctx else None
            if cfg.use_ctx and dual is None:
                continue
            rows[cfg.name] = evaluate_config(
                items,
                cfg,
                lex,
                lm,
                onnx_scorer,
                dual,
                refiner=refiner,
                path_weights=path_weights,
                with_stage2=do_s2,
                progress=name,
            )
        results[name] = rows
        print_dataset_table(name, rows)

    # --- アブレーション（local / global / 両方） ---
    alpha = float(calib.get("alpha", 1.0))
    beta = float(calib.get("beta", 1.0))
    ablations: Dict[str, Dict[str, Any]] = {}
    for name in [s.strip() for s in args.ablate.split(",") if s.strip()]:
        items = datasets.get(name)
        if not items:
            continue
        rows = {}
        # アブレーションは単位重みで固定する（較正値が 0 に寄っても比較が壊れない）
        for label, a, b in (
            ("local_only", 1.0, 0.0),
            ("global_only", 0.0, 1.0),
            ("local_global", 1.0, 1.0),
        ):
            cfg = ConvConfig(
                name=f"ablate_{label}",
                label=label,
                use_ctx=True,
                alpha=a,
                beta=b,
                variant="fp32",
            )
            rows[label] = evaluate_config(
                items, cfg, lex, lm, onnx_scorer, duals.get("fp32"), progress=f"ablate/{name}"
            )
        ablations[name] = rows
        print_dataset_table(f"{name}（アブレーション, FP32 単体）", rows)

    # --- レイテンシ・フットプリント ---
    latency: Dict[str, Any] = {}
    if not args.skip_latency:
        lat_items = dev or datasets.get("ajimee_raw") or []
        for variant in ("fp32", "int8"):
            if variant not in duals:
                continue
            latency[variant] = profile_latency(
                lat_items, lex, lm, onnx_scorer, duals[variant], limit=args.latency_n
            )
            print_latency(latency[variant])
    fp = footprint(args.out_dir, lex, args.onnx)
    print_footprint(fp)

    payload = {
        "config": {
            "lexicon": args.lexicon,
            "bigram": args.bigram,
            "onnx": args.onnx,
            "refiner": args.refiner,
            "vocab": args.vocab,
            "beam": BEAM,
            "want": WANT,
            "delta": GEN_DELTA,
            "baseline_beta": BETA,
            "threads": args.threads,
            "dev_limit": args.dev_limit,
            "dev_offset": args.dev_offset,
            "limit_nayuta": args.limit_nayuta,
            "datasets": {k: len(v) for k, v in datasets.items()},
            "stage2_sets": sorted(stage2_sets),
            "path_weights": list(path_weights),
            "scales": {
                "alpha": alpha,
                "beta": beta,
                "onnx_weight": calib.get("onnx_weight"),
            },
            "word_table": {
                "fp32": duals["fp32"].table_path if "fp32" in duals else None,
                "int8": duals["int8"].table_path if "int8" in duals else None,
            },
        },
        "calibration": calib,
        "datasets": results,
        "ablations": ablations,
        "latency": latency,
        "footprint": fp,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {args.out_json} ({payload['elapsed_sec']}s)", flush=True)

    # --- まとめ（ベースラインとの差分） ---
    print("\n=== ベースラインとの差分（Stage 1 Top-1） ===", flush=True)
    for name, rows in results.items():
        base = rows.get("A_baseline")
        if not base:
            continue
        parts = []
        for cfg_name, m in rows.items():
            if cfg_name == "A_baseline":
                continue
            parts.append(f"{cfg_name} {(m['top1'] - base['top1']) * 100:+.2f}pt")
        print(f"  {name:18s} base={base['top1'] * 100:.2f}%  " + "  ".join(parts), flush=True)


if __name__ == "__main__":
    main()
