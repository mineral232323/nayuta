"""Phase 2 Refiner の 4 評価セット＋Issue #14 定性例・6 条件比較評価。

比較する 6 条件（設計書 §5）:

1. ``stage1``: 現行 1 段目 v4a のみ
2. ``phase1``: Phase 1（``surface_reranker.onnx``）のみ（``--phase1-onnx`` 指定時）
3. ``phase2_pass1``: Stage 1 トップ 1 → Refiner Pass 1 のみ
4. ``phase2_mask``: Stage 1 トップ 1 → Refiner Pass 1 + 選択的 Mask-Predict
5. ``phase1+phase2_pass1``: Phase 1 → Refiner Pass 1 のみ（``--phase1-onnx`` 指定時）
6. ``phase1+phase2_mask``: Phase 1 → Refiner Pass 1 + 選択的 Mask-Predict（同）

出力は文完全一致率（Exact Match）と 1 段目比差分（pt）、自動修正の内訳
（``fixed`` / ``broken`` / ``changed``）、Mask 発火率、CPU ``B=1`` レイテンシ、
および UX 指標（スパン単位の ``p_err`` AUROC / AP と閾値ごとの Precision / Recall /
F1 / ハイライト率）。

使い方:
    uv run python -m train.eval_surface_refiner \\
        --refiner-onnx logs/refiner/refiner_int8.onnx \\
        --phase1-onnx android/app/src/main/assets/model/surface_reranker.onnx \\
        --limit 500 --out-json logs/refiner/eval.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.analyze_errors_v4 import (  # noqa: E402
    EVAL_SETS,
    MAX_CANDIDATES,
    dedup_scored_paths,
    stage1_convert_with_costs,
)
from train.build_refiner_data import align_segments  # noqa: E402
from train.eval_surface_reranker import QUALITATIVE_CASES  # noqa: E402
from train.evaluate_rerank import edit_distance  # noqa: E402
from train.evaluate_v2 import OnnxScorer, gold_info, load_rows  # noqa: E402
from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    REFINER_MAX_CTX,
    PRETRAINED_NAME,
    RefinerSample,
    RefinerVocab,
    average_precision,
    build_surface_refiner,
    encode_sample,
    fuse_scores_np,
    prf_at_threshold,
    roc_auc,
    segments_to_sample,
)
from train.surface_reranker import OnnxSurfaceReranker  # noqa: E402

# Mask 発動対象になるスパンの条件（複数候補を持つこと）
UX_TAUS: Tuple[float, ...] = (0.15, 0.25, 0.35, 0.50)


# ---------------------------------------------------------------------------
# Refiner 推論ランナー（ONNX / PyTorch）
# ---------------------------------------------------------------------------


class OnnxRefinerRunner:
    """int8/fp32 ONNX を CPU で回す（端末 proxy）。"""

    def __init__(self, onnx_path: str, vocab_path: str, threads: int = 2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.vocab = RefinerVocab(vocab_path)
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        self.gamma_cand = float(meta.get("gamma_cand", 1.0))
        self.max_ctx = int(meta["max_ctx"]) if str(meta.get("max_ctx", "")).isdigit() else REFINER_MAX_CTX
        self.k = int(meta["k"]) if str(meta.get("k", "")).isdigit() else MAX_K
        self.cand_len = (
            int(meta["cand_len"]) if str(meta.get("cand_len", "")).isdigit() else MAX_CAND_LEN
        )
        self.path = onnx_path

    def run(self, sample: RefinerSample) -> Tuple[np.ndarray, np.ndarray]:
        enc = encode_sample(
            self.vocab, sample, max_ctx=self.max_ctx, max_k=self.k, max_cand_len=self.cand_len
        )
        feed = {
            "input_ids": enc["input_ids"][None, :],
            "attention_mask": enc["attention_mask"][None, :],
            "starts": enc["starts"][None, :],
            "ends": enc["ends"][None, :],
            "cand_ids": enc["cand_ids"][None, :],
            "cand_mask": enc["cand_mask"][None, :],
        }
        out = self.sess.run(None, feed)
        W = len(enc["starts"])
        return (
            np.asarray(out[0], dtype=np.float32).reshape(-1)[:W],
            np.asarray(out[1], dtype=np.float32).reshape(-1, out[1].shape[-1])[:W],
        )


class TorchRefinerRunner:
    """PyTorch チェックポイント（教師 12L の上限測定用）。"""

    def __init__(self, ckpt_path: str, vocab_path: str, *, threads: int = 4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(max(int(threads), 1))
        self.vocab = RefinerVocab(vocab_path)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.gamma_cand = float(ck.get("gamma_cand", 1.0))
        self.max_ctx = int(ck.get("max_ctx", REFINER_MAX_CTX))
        self.k = int(ck.get("k", MAX_K))
        self.cand_len = int(ck.get("cand_len", MAX_CAND_LEN))
        self.model = build_surface_refiner(
            ck.get("arch", "teacher-12l"),
            vocab_size=int(ck.get("vocab_size", self.vocab.size)),
            model_name=ck.get("model_name", PRETRAINED_NAME),
            layer_select=ck.get("layer_select", "first"),
            max_cand_len=self.cand_len,
        )
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.path = ckpt_path

    @torch.no_grad()
    def run(self, sample: RefinerSample) -> Tuple[np.ndarray, np.ndarray]:
        enc = encode_sample(
            self.vocab, sample, max_ctx=self.max_ctx, max_k=self.k, max_cand_len=self.cand_len
        )

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(x)[None, :].to(self.device)

        err, cand = self.model(
            t(enc["input_ids"]),
            t(enc["attention_mask"]),
            t(enc["starts"]),
            t(enc["ends"]),
            t(enc["cand_ids"]),
            t(enc["cand_mask"]),
        )
        W = len(enc["starts"])
        return (
            err.float().cpu().numpy().reshape(-1)[:W],
            cand.float().cpu().numpy().reshape(-1, cand.shape[-1])[:W],
        )


# ---------------------------------------------------------------------------
# 1 経路分の Refiner キャッシュ
# ---------------------------------------------------------------------------


def _mask_target(
    sample: RefinerSample, p_err: np.ndarray, valid: np.ndarray
) -> Optional[int]:
    """Mask-Predict の対象スパン（複数候補を持つスパンのうち ``p_err`` 最大）。

    閾値判定はここではせず、掃引できるように常に「最有力 1 スパン」を返す。
    """
    multi = [w for w in range(sample.num_spans) if int(valid[w].sum()) >= 2]
    if not multi:
        return None
    return max(multi, key=lambda w: float(p_err[w]))


def build_path_cache(
    *,
    ctx: str,
    read: str,
    gold: str,
    words: Optional[Sequence[Sequence[Any]]],
    path: Sequence[Any],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    runner: Any,
    max_k: int,
    beta: float,
) -> Optional[Dict[str, Any]]:
    """1 経路ぶんの Refiner 推論結果（Pass 1 / Mask）をキャッシュする。"""
    segments = align_segments(
        ctx, read, path, lex, lm, stage1_scorer, words=words, beta=beta
    )
    if not segments:
        return None
    sample = segments_to_sample(ctx, segments, max_k=max_k, read=read, gold=gold)
    enc = encode_sample(
        runner.vocab, sample, max_ctx=runner.max_ctx, max_k=runner.k, max_cand_len=runner.cand_len
    )
    valid = enc["valid_cand_mask"]

    t0 = time.perf_counter()
    err, cand = runner.run(sample)
    ms = (time.perf_counter() - t0) * 1000.0

    p_err = 1.0 / (1.0 + np.exp(-err.astype(np.float64)))
    w_mask = _mask_target(sample, p_err, valid)
    mask_cand: Optional[np.ndarray] = None
    ms_mask = 0.0
    if w_mask is not None:
        mv = copy.deepcopy(sample)
        mv.mask_span = w_mask
        mv.supervise_err[w_mask] = False
        t1 = time.perf_counter()
        _err_m, cand_m = runner.run(mv)
        ms_mask = (time.perf_counter() - t1) * 1000.0
        mask_cand = cand_m

    return {
        "surfaces": list(sample.surfaces),
        "cands": [list(c) for c in sample.cands],
        "s1": np.asarray(enc["s1_scores"], dtype=np.float32),
        "valid": valid,
        "pred_idx": list(sample.pred_idx),
        "gold_idx": list(sample.gold_idx),
        "is_err": list(sample.is_err),
        "sup_err": list(sample.supervise_err),
        "err": err,
        "cand": cand,
        "p_err": p_err,
        "mask_w": w_mask,
        "mask_cand": mask_cand,
        "ms": ms,
        "ms_mask": ms_mask,
    }


# ---------------------------------------------------------------------------
# 条件適用（ゲート + 選択的 Mask-Predict）
# ---------------------------------------------------------------------------


def condition_surface(
    entry: Mapping[str, Any],
    *,
    gamma: float,
    use_mask: bool,
    tau_mask: float,
    tau_err_apply: float,
    tau_margin: float,
) -> Tuple[str, bool]:
    """1 経路に対してゲート付きで表記文を作る。

    Returns:
        ``(表記文, Mask が発火したか)``
    """
    valid = entry["valid"]
    fused = fuse_scores_np(entry["s1"], entry["cand"], valid, gamma)
    p_err = entry["p_err"]
    mask_fired = False

    if use_mask and entry["mask_cand"] is not None and entry["mask_w"] is not None:
        w = int(entry["mask_w"])
        if float(p_err[w]) >= tau_mask:
            fused[w] = fuse_scores_np(
                entry["s1"][w], entry["mask_cand"][w], valid[w], gamma
            )
            mask_fired = True

    surfaces = list(entry["surfaces"])
    for w in range(len(surfaces)):
        idx = [j for j in range(fused.shape[1]) if valid[w][j] > 0]
        if len(idx) < 2:
            continue
        if float(p_err[w]) < tau_err_apply:
            continue
        best = max(idx, key=lambda j: float(fused[w][j]))
        cur = int(entry["pred_idx"][w])
        if cur < 0 or cur >= fused.shape[1] or best == cur:
            continue
        if float(fused[w][best] - fused[w][cur]) < tau_margin:
            continue
        surfaces[w] = entry["cands"][w][best]
    return "".join(surfaces), mask_fired


COND_NAMES = [
    "stage1",
    "phase1",
    "phase2_pass1",
    "phase2_mask",
    "phase1+phase2_pass1",
    "phase1+phase2_mask",
]


def evaluate_dataset(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    runner: Any,
    gamma: float,
    phase1: Optional[OnnxSurfaceReranker],
    phase1_tau: float,
    top_k: int,
    max_k: int,
    beta: float,
    tau_mask: float,
    tau_err_apply: float,
    tau_margin: float,
    sweep: bool,
    sweep_taus_mask: Sequence[float],
    sweep_taus_err: Sequence[float],
    sweep_taus_margin: Sequence[float],
) -> Dict[str, Any]:
    """1 評価セットを 6 条件で比較する（モデルは文ごとに 1 回ずつだけ走らせる）。"""
    cache: List[Dict[str, Any]] = []
    for rec in rows:
        ctx = rec.get("ctx", "")
        read, gold, _ = gold_info(rec)
        words = rec.get("words") or None
        scored, _ = stage1_convert_with_costs(
            ctx, read, lex, lm, stage1_scorer, beta=beta
        )
        dedup = dedup_scored_paths(scored)
        if not dedup:
            continue
        top1_surf, _cost, top1_path = dedup[0]

        base = build_path_cache(
            ctx=ctx,
            read=read,
            gold=gold,
            words=words,
            path=top1_path,
            lex=lex,
            lm=lm,
            stage1_scorer=stage1_scorer,
            runner=runner,
            max_k=max_k,
            beta=beta,
        )
        if base is None:
            continue

        p1 = None
        p1_surf = ""
        if phase1 is not None:
            head = [(s, float(c)) for s, c, _ in dedup[:top_k]]
            chosen_idx = 0
            if len(head) >= 2:
                margin = head[1][1] - head[0][1]
                if phase1_tau <= 0.0 or margin < phase1_tau:
                    g = phase1.gamma
                    scores = phase1.score(ctx, [s for s, _ in head])
                    chosen_idx = int(
                        np.argmin([c - g * float(sc) for (s, c), sc in zip(head, scores)])
                    )
            chosen_surf = head[chosen_idx][0] if head else top1_surf
            chosen_path = top1_path
            for surf, _c, path in dedup[:top_k]:
                if surf == chosen_surf:
                    chosen_path = path
                    break
            p1_surf = chosen_surf
            # Phase 1 の 1 位が 1 段目と同じならキャッシュをそのまま再利用する
            if chosen_surf == top1_surf:
                p1 = base
            else:
                p1 = build_path_cache(
                    ctx=ctx,
                    read=read,
                    gold=gold,
                    words=words,
                    path=chosen_path,
                    lex=lex,
                    lm=lm,
                    stage1_scorer=stage1_scorer,
                    runner=runner,
                    max_k=max_k,
                    beta=beta,
                )

        cache.append(
            {
                "read": read,
                "gold": gold,
                "stage1": top1_surf,
                "ed1": edit_distance(top1_surf, gold),
                "base": base,
                "p1": p1,
                "p1_surf": p1_surf,
            }
        )

    n = max(len(cache), 1)

    def _stats(getter) -> Dict[str, Any]:
        ok = fixed = broken = changed = 0
        mask_fired = 0
        ed_sum = 0
        for item in cache:
            pred = getter(item)
            gold = item["gold"]
            if pred == gold:
                ok += 1
            if item["stage1"] != gold and pred == gold:
                fixed += 1
            elif item["stage1"] == gold and pred != gold:
                broken += 1
            elif item["stage1"] != gold and pred != gold and pred != item["stage1"]:
                changed += 1
            ed_sum += edit_distance(pred, gold)
        return {
            "em": round(ok / n, 4),
            "fixed": fixed,
            "broken": broken,
            "changed": changed,
            "cer": round(ed_sum / max(sum(len(i["gold"]) for i in cache), 1), 4),
        }

    conditions: Dict[str, Any] = {}
    s1_acc = sum(1 for i in cache if i["stage1"] == i["gold"]) / n
    conditions["stage1"] = dict(
        _stats(lambda it: it["stage1"]), gain_pt=0.0, mask_fire_rate=0.0
    )

    def _cond(
        key: str, use_mask: bool, entry_key: str, base_surface_key: str
    ) -> Optional[Dict[str, Any]]:
        # Phase 1 を指定していない場合（entry が無い）はその条件を出さない
        usable = [i for i in cache if i[entry_key] is not None]
        if not usable:
            return None
        ok = fixed = broken = changed = fired = 0
        ed_sum = 0
        for item in usable:
            pred, did_mask = condition_surface(
                item[entry_key],
                gamma=gamma,
                use_mask=use_mask,
                tau_mask=tau_mask,
                tau_err_apply=tau_err_apply,
                tau_margin=tau_margin,
            )
            gold = item["gold"]
            base_surf = item[base_surface_key]
            if pred == gold:
                ok += 1
            if base_surf != gold and pred == gold:
                fixed += 1
            elif base_surf == gold and pred != gold:
                broken += 1
            elif base_surf != gold and pred != gold and pred != base_surf:
                changed += 1
            ed_sum += edit_distance(pred, gold)
            fired += int(did_mask)
        denom = max(len(usable), 1)
        return {
            "em": round(ok / denom, 4),
            "gain_pt": round(100.0 * (ok / denom - s1_acc), 2),
            "fixed": fixed,
            "broken": broken,
            "changed": changed,
            "cer": round(ed_sum / max(sum(len(i["gold"]) for i in usable), 1), 4),
            "mask_fire_rate": round(fired / denom, 4),
        }

    conditions["phase2_pass1"] = _cond("phase2_pass1", False, "base", "stage1")
    conditions["phase2_mask"] = _cond("phase2_mask", True, "base", "stage1")
    if phase1 is not None:
        p1_stats = _stats(lambda it: it["p1_surf"] if it["p1"] else it["stage1"])
        conditions["phase1"] = dict(p1_stats, gain_pt=round(100.0 * (p1_stats["em"] - s1_acc), 2))
        conditions["phase1"]["mask_fire_rate"] = 0.0
        conditions["phase1+phase2_pass1"] = _cond(
            "phase1+phase2_pass1", False, "p1", "p1_surf"
        )
        conditions["phase1+phase2_mask"] = _cond("phase1+phase2_mask", True, "p1", "p1_surf")

    # --- レイテンシ（Pass 1 単発と Mask 込み実効平均） ---
    for cond, key in (
        ("phase2_pass1", "base"),
        ("phase2_mask", "base"),
        ("phase1+phase2_pass1", "p1"),
        ("phase1+phase2_mask", "p1"),
    ):
        if conditions.get(cond) is None:
            continue
        entries = [i[key] for i in cache if i[key] is not None]
        if not entries:
            continue
        ms_pass1 = float(np.mean([e["ms"] for e in entries]))
        ms_mask = float(np.mean([e["ms_mask"] for e in entries]))
        fired = conditions[cond]["mask_fire_rate"]
        conditions[cond]["pass1_ms"] = round(ms_pass1, 2)
        conditions[cond]["avg_ms"] = round(ms_pass1 + fired * ms_mask, 2)

    # --- UX 誤り検出指標（p_err） ---
    labels: List[int] = []
    probs: List[float] = []
    for item in cache:
        base = item["base"]
        for w in range(len(base["surfaces"])):
            if base["sup_err"][w]:
                labels.append(int(base["is_err"][w]))
                probs.append(float(base["p_err"][w]))
    ux = {
        "num_spans": len(labels),
        "num_err_spans": int(sum(labels)),
        "auroc": round(roc_auc(labels, probs), 4),
        "ap": round(average_precision(labels, probs), 4),
        "per_tau": [prf_at_threshold(labels, probs, t) for t in UX_TAUS],
    }

    result: Dict[str, Any] = {
        "dataset": name,
        "num_sentences": len(cache),
        "stage1_acc": round(s1_acc, 4),
        "conditions": {k: v for k, v in conditions.items() if v is not None},
        "ux": ux,
    }

    # --- ゲート掃引（キャッシュ済みのロジットから再計算するだけ） ---
    if sweep and cache:
        grid: List[Dict[str, Any]] = []
        for tm in sweep_taus_mask:
            for te in sweep_taus_err:
                for tg in sweep_taus_margin:
                    ok_p = ok_m = fired = 0
                    for item in cache:
                        pred_p, _f = condition_surface(
                            item["base"],
                            gamma=gamma,
                            use_mask=False,
                            tau_mask=tm,
                            tau_err_apply=te,
                            tau_margin=tg,
                        )
                        pred_m, f = condition_surface(
                            item["base"],
                            gamma=gamma,
                            use_mask=True,
                            tau_mask=tm,
                            tau_err_apply=te,
                            tau_margin=tg,
                        )
                        ok_p += int(pred_p == item["gold"])
                        ok_m += int(pred_m == item["gold"])
                        fired += int(f)
                    grid.append(
                        {
                            "tau_mask": tm,
                            "tau_err_apply": te,
                            "tau_margin": tg,
                            "em_pass1": round(ok_p / n, 4),
                            "em_mask": round(ok_m / n, 4),
                            "mask_fire_rate": round(fired / n, 4),
                        }
                    )
        result["gate_sweep"] = grid

    return result


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Refiner の 6 条件比較評価")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--refiner-onnx", default="", help="評価する Refiner ONNX（int8/fp32）")
    ap.add_argument("--refiner-ckpt", default="", help="評価する Refiner PyTorch .pt")
    ap.add_argument("--phase1-onnx", default="", help="Phase 1 表記文リランカー ONNX（任意）")
    ap.add_argument("--phase1-tau", type=float, default=3.0, help="Phase 1 の確信度ゲート tau")
    ap.add_argument("--gamma-cand", type=float, default=-1.0, help="gamma_cand の上書き（<0 でモデル値）")
    ap.add_argument("--tau-mask", type=float, default=0.25, help="Mask-Predict 発動閾値")
    ap.add_argument("--tau-err-apply", type=float, default=0.25, help="自動適用の p_err 閾値")
    ap.add_argument("--tau-margin", type=float, default=0.5, help="自動適用の fused マージン")
    ap.add_argument("--sweep-gates", action="store_true", help="ゲート閾値グリッドを掃引する")
    ap.add_argument("--sweep-taus-mask", default="0.15,0.25,0.35")
    ap.add_argument("--sweep-taus-err", default="0.15,0.25,0.35")
    ap.add_argument("--sweep-taus-margin", default="0.0,0.5,1.0")
    ap.add_argument("--top-k", type=int, default=8, help="Phase 1 で採点する上位候補数")
    ap.add_argument("--max-k", type=int, default=MAX_K, help="Refiner の候補本数")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=300, help="各評価セットの文数上限（0=全件）")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if not args.refiner_onnx and not args.refiner_ckpt:
        raise SystemExit("--refiner-onnx か --refiner-ckpt のどちらかを指定してください")

    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    stage1_scorer = OnnxScorer(args.onnx, args.vocab, threads=max(args.threads, 1))

    if args.refiner_onnx:
        runner: Any = OnnxRefinerRunner(args.refiner_onnx, args.vocab, threads=args.threads)
    else:
        runner = TorchRefinerRunner(args.refiner_ckpt, args.vocab, threads=args.threads)
    gamma = float(args.gamma_cand) if args.gamma_cand >= 0 else float(runner.gamma_cand)
    print(
        f"refiner: {runner.path} gamma_cand={gamma:.4f} "
        f"max_ctx={runner.max_ctx} k={runner.k} cand_len={runner.cand_len}",
        flush=True,
    )

    phase1: Optional[OnnxSurfaceReranker] = None
    if args.phase1_onnx:
        phase1 = OnnxSurfaceReranker(args.phase1_onnx, args.vocab, threads=max(args.threads, 1))
        print(f"phase1: {args.phase1_onnx} (tau={args.phase1_tau})", flush=True)

    sweep_taus_mask = [float(x) for x in args.sweep_taus_mask.split(",") if x.strip()]
    sweep_taus_err = [float(x) for x in args.sweep_taus_err.split(",") if x.strip()]
    sweep_taus_margin = [float(x) for x in args.sweep_taus_margin.split(",") if x.strip()]

    # --- Issue #14 定性例 ---
    qualitative: List[Dict[str, Any]] = []
    print("=== 定性チェック (Issue #14) ===", flush=True)
    for ctx, read, gold in QUALITATIVE_CASES:
        scored, _ = stage1_convert_with_costs(ctx, read, lex, lm, stage1_scorer, beta=args.beta)
        dedup = dedup_scored_paths(scored)
        if not dedup:
            continue
        top1_surf, _c, top1_path = dedup[0]
        base = build_path_cache(
            ctx=ctx,
            read=read,
            gold=gold,
            words=None,
            path=top1_path,
            lex=lex,
            lm=lm,
            stage1_scorer=stage1_scorer,
            runner=runner,
            max_k=args.max_k,
            beta=args.beta,
        )
        if base is None:
            continue
        pass1, _ = condition_surface(
            base,
            gamma=gamma,
            use_mask=False,
            tau_mask=args.tau_mask,
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
        )
        masked, fired = condition_surface(
            base,
            gamma=gamma,
            use_mask=True,
            tau_mask=args.tau_mask,
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
        )
        p_err = float(np.max(base["p_err"])) if len(base["p_err"]) else 0.0
        mark = "OK" if masked == gold else ("P1" if pass1 == gold else "NG")
        print(
            f"  [{mark}] {read}: 1段目={top1_surf} -> pass1={pass1} -> mask={masked} "
            f"(gold={gold}, mask_fired={fired}, max_p_err={p_err:.3f})",
            flush=True,
        )
        qualitative.append(
            {
                "read": read,
                "gold": gold,
                "stage1": top1_surf,
                "phase2_pass1": pass1,
                "phase2_mask": masked,
                "mask_fired": fired,
                "max_p_err": round(p_err, 4),
            }
        )

    results: Dict[str, Any] = {
        "settings": {
            "refiner": runner.path,
            "gamma_cand": gamma,
            "phase1": args.phase1_onnx or None,
            "phase1_tau": args.phase1_tau,
            "tau_mask": args.tau_mask,
            "tau_err_apply": args.tau_err_apply,
            "tau_margin": args.tau_margin,
            "limit": args.limit,
        },
        "qualitative": qualitative,
        "datasets": {},
    }

    for name, path in EVAL_SETS:
        if not os.path.exists(path):
            print(f"[skip] {path} がありません", flush=True)
            continue
        rows = load_rows(path, args.limit)
        res = evaluate_dataset(
            name,
            rows,
            lex=lex,
            lm=lm,
            stage1_scorer=stage1_scorer,
            runner=runner,
            gamma=gamma,
            phase1=phase1,
            phase1_tau=args.phase1_tau,
            top_k=args.top_k,
            max_k=args.max_k,
            beta=args.beta,
            tau_mask=args.tau_mask,
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
            sweep=args.sweep_gates,
            sweep_taus_mask=sweep_taus_mask,
            sweep_taus_err=sweep_taus_err,
            sweep_taus_margin=sweep_taus_margin,
        )
        results["datasets"][name] = res

        print(f"\n=== {name} (n={res['num_sentences']}) ===", flush=True)
        print(
            f"  {'条件':22s} {'EM':>7s} {'gain':>8s} {'CER':>7s} "
            f"{'+fix/-brk/chg':>14s} {'mask':>6s} {'pass1':>7s} {'avg':>7s}",
            flush=True,
        )
        for cond in COND_NAMES:
            row = res["conditions"].get(cond)
            if row is None:
                continue
            print(
                f"  {cond:22s} {row['em']*100:6.2f}% {row.get('gain_pt', 0.0):+7.2f}pt "
                f"{row.get('cer', 0.0):7.4f} "
                f"{('+' + str(row['fixed']) + '/-' + str(row['broken']) + '/' + str(row['changed'])):>14s} "
                f"{row.get('mask_fire_rate', 0.0)*100:5.1f}% "
                f"{row.get('pass1_ms', 0.0):6.2f}ms {row.get('avg_ms', 0.0):6.2f}ms",
                flush=True,
            )
        ux = res["ux"]
        print(
            f"  UX p_err: AUROC={ux['auroc']:.4f} AP={ux['ap']:.4f} "
            f"(spans={ux['num_spans']}, err_spans={ux['num_err_spans']})",
            flush=True,
        )
        for row in ux["per_tau"]:
            print(
                f"    tau={row['tau']:.2f}: P={row['precision']:.4f} R={row['recall']:.4f} "
                f"F1={row['f1']:.4f} highlight={row['highlight_rate']*100:.1f}%",
                flush=True,
            )
        if args.sweep_gates and res.get("gate_sweep"):
            best = sorted(res["gate_sweep"], key=lambda r: (-r["em_mask"], r["mask_fire_rate"]))[:5]
            print("  ゲート掃引ベスト5 (tau_mask, tau_err, tau_margin -> EM_mask):", flush=True)
            for row in best:
                print(
                    f"    {row['tau_mask']:.2f}/{row['tau_err_apply']:.2f}/{row['tau_margin']:.2f}"
                    f" -> pass1={row['em_pass1']*100:.2f}% mask={row['em_mask']*100:.2f}% "
                    f"fire={row['mask_fire_rate']*100:.1f}%",
                    flush=True,
                )

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
