"""Phase 1 表記文リランカーの 4 評価セット＋定性ケース総合評価スクリプト。

1 段目のみ（v4a Stage B）と、2 段目（PyTorch チェックポイントまたは int8 ONNX）を
組み合わせた場合の精度・CER・確信度ゲート発火率・レイテンシを比較する。

使い方:
    # ONNX int8 モデルの評価
    uv run python -m train.eval_surface_reranker \
        --surface-onnx android/app/src/main/assets/model/surface_reranker.onnx \
        --limit 0 --top-k 8 --taus 0,1.5,2.0,3.0,5.0

    # PyTorch チェックポイント（教師/生徒）の GPU/CPU 評価
    uv run python -m train.eval_surface_reranker \
        --surface-ckpt logs/surface/teacher_12l.pt --limit 500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
from train.evaluate_rerank import edit_distance  # noqa: E402
from train.evaluate_v2 import OnnxScorer, gold_info, load_rows  # noqa: E402
from train.scorer import CharVocab  # noqa: E402
from train.surface_reranker import (  # noqa: E402
    MAX_CTX_LEN,
    PRETRAINED_NAME,
    OnnxSurfaceReranker,
    build_surface_reranker,
    encode_surface_batch,
)

# Issue #14 で挙げられた実機確認ケース（定性チェック用）
QUALITATIVE_CASES: List[Tuple[str, str, str]] = [
    ("", "きしゃする", "帰社する"),
    ("", "にほんごのへんかんせいど", "日本語の変換精度"),
    ("", "どうきはくうこうにちゃくりくした", "同機は空港に着陸した"),
    ("", "みんいのそんちょう", "民意の尊重"),
    ("", "せんとうのもじのしっぱいりつたかくない", "先頭の文字の失敗率高くない"),
    ("", "ないぞうする", "内蔵する"),
]


class TorchSurfaceScorer:
    def __init__(self, ckpt_path: str, vocab_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab = CharVocab(vocab_path)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # 旧 v1 チェックポイントには pooling 等が無いので v1 互換値へフォールバックする
        self.max_ctx = int(ck.get("max_ctx", MAX_CTX_LEN))
        self.model = build_surface_reranker(
            ck.get("arch", "scratch-small"),
            vocab_size=int(ck.get("vocab_size", self.vocab.size)),
            model_name=ck.get("model_name", PRETRAINED_NAME),
            pooling=ck.get("pooling", "cls"),
            sep_id=int(ck.get("sep_id", 2)),
            layer_select=ck.get("layer_select", "first"),
        )
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.default_gamma = float(ck.get("gamma", self.model.gamma.item()))

    @torch.no_grad()
    def score(self, ctx: str, surfaces: Sequence[str]) -> np.ndarray:
        if not surfaces:
            return np.zeros((0,), dtype=np.float32)
        ids, mask = encode_surface_batch(
            ctx, surfaces, self.vocab, max_ctx=self.max_ctx
        )
        t_ids = torch.from_numpy(ids).to(self.device)
        t_mask = torch.from_numpy(mask).to(self.device)
        out = self.model(t_ids, t_mask).float().cpu().numpy()
        return np.asarray(out, dtype=np.float32).reshape(-1)


def eval_one_dataset(
    name: str,
    rows: Sequence[Dict[str, Any]],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    score_fn: Callable[[str, Sequence[str]], np.ndarray],
    *,
    top_k: int,
    gammas: Sequence[float],
    taus: Sequence[float],
) -> Dict[str, Any]:
    # 1 段目 + 2 段目生スコアを 1 回だけ計算し、複数 gamma / tau をゼロコストで掃引する
    cached: List[Dict[str, Any]] = []
    s1_ms_list: List[float] = []
    s2_ms_list: List[float] = []

    for rec in rows:
        ctx = rec.get("ctx", "")
        read, gold, _ = gold_info(rec)
        t0 = time.perf_counter()
        scored, _ = stage1_convert_with_costs(ctx, read, lex, lm, stage1_scorer)
        dedup = dedup_scored_paths(scored)
        s1_ms_list.append((time.perf_counter() - t0) * 1000.0)

        head = [(s, float(c)) for s, c, _ in dedup[:top_k]]
        if len(head) >= 2:
            t1 = time.perf_counter()
            s2 = score_fn(ctx, [s for s, _ in head]).tolist()
            s2_ms_list.append((time.perf_counter() - t1) * 1000.0)
        else:
            s2 = [0.0] * len(head)

        cached.append({"read": read, "gold": gold, "head": head, "s2": s2})

    n = max(len(cached), 1)
    s1_ok = sum(1 for x in cached if x["head"] and x["head"][0][0] == x["gold"])
    s1_ed = sum(
        edit_distance(x["head"][0][0] if x["head"] else "", x["gold"]) for x in cached
    )
    gold_chars = sum(len(x["gold"]) for x in cached)
    oracle = sum(
        1 for x in cached if any(s == x["gold"] for s, _ in x["head"])
    )

    grid: List[Dict[str, Any]] = []
    for g in gammas:
        for tau in taus:
            ok = fixed = broken = triggered = 0
            ed_sum = 0
            for x in cached:
                head = x["head"]
                gold = x["gold"]
                if not head:
                    ed_sum += len(gold)
                    continue
                pred1 = head[0][0]
                margin = (head[1][1] - head[0][1]) if len(head) >= 2 else float("inf")
                fire = len(head) >= 2 and (tau <= 0.0 or margin < tau)
                if fire:
                    triggered += 1
                    best_idx = min(
                        range(len(head)),
                        key=lambda i: head[i][1] - g * x["s2"][i],
                    )
                    pred2 = head[best_idx][0]
                else:
                    pred2 = pred1

                if pred2 == gold:
                    ok += 1
                if pred1 != gold and pred2 == gold:
                    fixed += 1
                elif pred1 == gold and pred2 != gold:
                    broken += 1
                ed_sum += edit_distance(pred2, gold)

            grid.append(
                {
                    "gamma": g,
                    "tau": tau,
                    "sent_acc": round(ok / n, 4),
                    "gain_pt": round(100.0 * (ok - s1_ok) / n, 2),
                    "cer": round(ed_sum / max(gold_chars, 1), 4),
                    "fixed": fixed,
                    "broken": broken,
                    "trigger_rate": round(triggered / n, 4),
                }
            )

    return {
        "dataset": name,
        "num_sentences": len(cached),
        "stage1_acc": round(s1_ok / n, 4),
        "stage1_cer": round(s1_ed / max(gold_chars, 1), 4),
        "oracle_topK": round(oracle / n, 4),
        "stage1_ms_mean": round(float(np.mean(s1_ms_list)) if s1_ms_list else 0.0, 2),
        "stage2_ms_mean": round(float(np.mean(s2_ms_list)) if s2_ms_list else 0.0, 2),
        "grid": grid,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 表記文リランカーの総合評価")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--surface-onnx", default="", help="評価する 2 段目 ONNX パス")
    ap.add_argument("--surface-ckpt", default="", help="評価する 2 段目 PyTorch .pt パス")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--gammas", default="", help="gamma 掃引リスト（省略時はモデル保存値を使用）")
    ap.add_argument("--taus", default="0,1.5,2.0,3.0,5.0", help="確信度ゲート tau 掃引リスト（0=ゲートなし）")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if not args.surface_onnx and not args.surface_ckpt:
        raise SystemExit("--surface-onnx か --surface-ckpt のどちらかを指定してください")

    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    stage1 = OnnxScorer(args.onnx, args.vocab)

    if args.surface_onnx:
        s2_runner = OnnxSurfaceReranker(args.surface_onnx, args.vocab)
        score_fn = s2_runner.score
        default_gamma = s2_runner.meta_gamma if s2_runner.meta_gamma is not None else 1.0
    else:
        s2_runner = TorchSurfaceScorer(args.surface_ckpt, args.vocab)
        score_fn = s2_runner.score
        default_gamma = s2_runner.default_gamma

    gammas = (
        [float(x) for x in args.gammas.split(",") if x.strip()]
        if args.gammas.strip()
        else [round(default_gamma, 4)]
    )
    taus = [float(x) for x in args.taus.split(",") if x.strip()]

    # 定性ケース（Issue #14 例）
    print("=== 定性チェック (Issue #14) ===", flush=True)
    g0 = gammas[0]
    for ctx, read, gold in QUALITATIVE_CASES:
        scored, _ = stage1_convert_with_costs(ctx, read, lex, lm, stage1)
        dedup = dedup_scored_paths(scored)[: args.top_k]
        if not dedup:
            continue
        surfs = [s for s, _, _ in dedup]
        costs = [float(c) for _, c, _ in dedup]
        s2 = score_fn(ctx, surfs)
        best2 = int(np.argmin([c - g0 * float(sc) for c, sc in zip(costs, s2)]))
        mark = "OK" if surfs[best2] == gold else "NG"
        in_k = gold in surfs
        print(
            f"  [{mark}] {read}: 1段目={surfs[0]} -> 2段目={surfs[best2]} "
            f"(gold={gold}, in_top{args.top_k}={in_k})",
            flush=True,
        )

    results: Dict[str, Any] = {}
    for name, path in EVAL_SETS:
        if not os.path.exists(path):
            print(f"[skip] {path} がありません", flush=True)
            continue
        rows = load_rows(path, args.limit)
        res = eval_one_dataset(
            name,
            rows,
            lex,
            lm,
            stage1,
            score_fn,
            top_k=args.top_k,
            gammas=gammas,
            taus=taus,
        )
        results[name] = res
        print(
            f"\n=== {name} (n={res['num_sentences']}) "
            f"stage1={res['stage1_acc']*100:.2f}% (CER={res['stage1_cer']:.4f}) "
            f"oracle={res['oracle_topK']*100:.2f}% "
            f"ms(s1={res['stage1_ms_mean']:.1f}, s2={res['stage2_ms_mean']:.1f}) ===",
            flush=True,
        )
        for row in res["grid"]:
            print(
                f"  gamma={row['gamma']:5.2f} tau={row['tau']:4.1f}: "
                f"acc={row['sent_acc']*100:5.2f}% ({row['gain_pt']:+5.2f}pt) "
                f"CER={row['cer']:.4f} +{row['fixed']}/-{row['broken']} "
                f"trigger={row['trigger_rate']*100:5.1f}%",
                flush=True,
            )

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
