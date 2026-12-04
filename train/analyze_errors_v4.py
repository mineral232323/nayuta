"""Step 0: 現行 v4a（端末 Stage B と同一構成）の誤り内訳・確信度マージン分布を分析する。

4 評価セット（wiki2000 / sns2000 / head_prior_wrong / suru_amb）の各文を
端末 `LatticeConverter` と同じ式（`lexicon.ndict` + `bigram.bin` + `scorer.onnx`,
beam=32, want=48, delta=1.0, beta=0.5）で変換し、次を集計する:

1. 誤りカテゴリの分解:
   - ``correct``                  : 1 位が正解
   - ``topK_same_seg``            : 正解が重複除去後 top-K にあり、1 位と同じ単語分割（案 1・案 2 どちらでも救済可）
   - ``topK_diff_seg``            : 正解が重複除去後 top-K にあり、1 位と異なる単語分割（案 1 で救済可）
   - ``nbest_rest``               : 正解が top-K 外だが N-best（want=48）内
   - ``lattice_only_same_seg``    : N-best 外だがラティス内に存在し、1 位と同じ単語分割（案 2 で救済可）
   - ``lattice_only_diff_seg``    : N-best 外だがラティス内に存在し、分割も異なる
   - ``out_of_lattice``           : 辞書天井外

2. 確信度ゲート（``margin = cost[1] - cost[0]``）の掃引:
   各閾値 ``tau`` ごとに、2 段目の発火率と「top-K 内で直せる誤りのカバー率」を表示する。

使い方:
    uv run python -m train.analyze_errors_v4 --limit 500 --top-k 8
    uv run python -m train.analyze_errors_v4 --limit 0 --out-json logs/step0_errors_v4a.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.conv import Arc, Candidate  # noqa: E402
from train.evaluate_bigram import beam_search_bigram  # noqa: E402
from train.evaluate_v2 import (  # noqa: E402
    OnnxScorer,
    gold_info,
    gold_path_in_lattice,
    load_rows,
    path_boundaries,
    path_surface,
)

EVAL_SETS: List[Tuple[str, str]] = [
    ("wiki2000", "data/eval/wiki2000.jsonl"),
    ("sns2000", "data/eval/sns2000.jsonl"),
    ("head_prior_wrong", "data/eval/head_prior_wrong.jsonl"),
    ("suru_amb", "data/eval/suru_amb.jsonl"),
]

# 端末 LatticeConverter.kt と同一のパラメータ
BEAM = 32
WANT = 48
GEN_DELTA = 1.0
BETA = 0.5
MAX_SPAN_LEN = 24
MAX_CANDIDATES = 8


def stage1_convert_with_costs(
    ctx: str,
    read: str,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beam: int = BEAM,
    want: int = WANT,
    delta: float = GEN_DELTA,
    beta: float = BETA,
) -> Tuple[List[Tuple[float, List[Arc]]], Dict[Tuple[int, int], List[Candidate]]]:
    """端末 LatticeConverter.kt の Stage B（v4a）と同じ手順で経路とスコアを返す。

    戻り値は ``(cost, path)`` の昇順リスト（小さいほど良い）とラティス全スパン辞書。
    """
    n, by_start = lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=min(lex.max_len, MAX_SPAN_LEN),
        max_candidates=MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )
    all_spans = lattice_v4.lattice_spans(by_start, MAX_CANDIDATES)
    paths = beam_search_bigram(n, by_start, beam=beam, want=want, lm=lm, delta=delta)
    if not paths:
        return [], all_spans

    # 端末と同じく、仮説に出現したスパンを「辞書 top-8 全候補」で採点し log_softmax する
    used_spans: Dict[Tuple[int, int], List[Candidate]] = {}
    for p in paths:
        for a in p:
            key = (a.start, a.end)
            if key not in used_spans:
                cands = list(all_spans.get(key, []))
                if not any(c.surface == a.cand.surface for c in cands):
                    cands.append(a.cand)
                used_spans[key] = cands[:MAX_CANDIDATES]

    keys = list(used_spans.keys())
    req = [(s, e, used_spans[(s, e)]) for s, e in keys]
    lps = scorer.span_logprobs(ctx, read, req)
    logp: Dict[Tuple[int, int], Dict[str, float]] = {}
    for (s, e), lp in zip(keys, lps):
        cands = used_spans[(s, e)]
        logp[(s, e)] = {c.surface: float(lp[i]) for i, c in enumerate(cands)}

    scored: List[Tuple[float, List[Arc]]] = []
    for p in paths:
        c = 0.0
        prev: Optional[str] = None
        for a in p:
            conn = lm.conn(prev, a.cand.surface, 0.0)
            c += a.cost if conn is None else conn
            c += -beta * logp[(a.start, a.end)].get(a.cand.surface, -6.0)
            prev = a.cand.surface
        scored.append((c, list(p)))
    scored.sort(key=lambda x: x[0])
    return scored, all_spans


def dedup_scored_paths(
    scored: Sequence[Tuple[float, List[Arc]]]
) -> List[Tuple[str, float, List[Arc]]]:
    """表記文字列で重複除去し、各表記の最小コスト経路を残す。"""
    seen: set[str] = set()
    out: List[Tuple[str, float, List[Arc]]] = []
    for cost, p in scored:
        surf = path_surface(p)
        if surf in seen:
            continue
        seen.add(surf)
        out.append((surf, cost, p))
    return out


def analyze_dataset(
    name: str,
    rows: Sequence[Dict[str, Any]],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    top_k: int,
    taus: Sequence[float],
) -> Dict[str, Any]:
    counts: Counter = Counter()
    margins_all: List[Tuple[float, str]] = []
    examples: Dict[str, List[Dict[str, Any]]] = {
        "topK_same_seg": [],
        "topK_diff_seg": [],
        "lattice_only_same_seg": [],
    }
    t0 = time.time()

    for rec in rows:
        ctx = rec.get("ctx", "")
        read, gold, gold_b = gold_info(rec)
        n = len(read)
        scored, all_spans = stage1_convert_with_costs(ctx, read, lex, lm, scorer)
        dedup = dedup_scored_paths(scored)

        top1_surf = dedup[0][0] if dedup else ""
        top1_b = path_boundaries(dedup[0][2], n) if dedup else set()
        margin = (dedup[1][1] - dedup[0][1]) if len(dedup) >= 2 else float("inf")

        gold_rank: Optional[int] = None
        for idx, (surf, _c, _p) in enumerate(dedup):
            if surf == gold:
                gold_rank = idx
                break

        in_lattice = gold_path_in_lattice(all_spans, rec["words"])
        same_seg = top1_b == gold_b

        if gold_rank == 0:
            cat = "correct"
        elif gold_rank is not None and gold_rank < top_k:
            cat = "topK_same_seg" if same_seg else "topK_diff_seg"
        elif gold_rank is not None:
            cat = "nbest_rest"
        elif in_lattice:
            cat = "lattice_only_same_seg" if same_seg else "lattice_only_diff_seg"
        else:
            cat = "out_of_lattice"

        counts[cat] += 1
        margins_all.append((margin, cat))
        if cat in examples and len(examples[cat]) < 8:
            examples[cat].append(
                {
                    "read": read,
                    "gold": gold,
                    "top1": top1_surf,
                    "rank": gold_rank,
                    "margin": round(margin, 3) if margin != float("inf") else None,
                    "topK": [s for s, _, _ in dedup[:top_k]],
                }
            )

    total = max(len(rows), 1)
    top_k_fixable = counts["topK_same_seg"] + counts["topK_diff_seg"]
    oracle_top_k = counts["correct"] + top_k_fixable
    oracle_nbest = oracle_top_k + counts["nbest_rest"]
    oracle_lattice = (
        oracle_nbest + counts["lattice_only_same_seg"] + counts["lattice_only_diff_seg"]
    )

    gate_sweep = []
    for tau in taus:
        triggered = sum(1 for m, _ in margins_all if m < tau)
        covered = sum(
            1
            for m, c in margins_all
            if m < tau and c in ("topK_same_seg", "topK_diff_seg")
        )
        gate_sweep.append(
            {
                "tau": tau,
                "trigger_rate": round(triggered / total, 4),
                "fixable_cover_rate": round(covered / max(top_k_fixable, 1), 4),
                "potential_gain_pt": round(100.0 * covered / total, 2),
            }
        )

    elapsed = time.time() - t0
    return {
        "dataset": name,
        "num_sentences": len(rows),
        "elapsed_sec": round(elapsed, 2),
        "sent_acc": round(counts["correct"] / total, 4),
        "oracle_topK": round(oracle_top_k / total, 4),
        "oracle_nbest": round(oracle_nbest / total, 4),
        "oracle_lattice": round(oracle_lattice / total, 4),
        "breakdown": {
            k: {"count": counts[k], "rate": round(counts[k] / total, 4)}
            for k in (
                "correct",
                "topK_same_seg",
                "topK_diff_seg",
                "nbest_rest",
                "lattice_only_same_seg",
                "lattice_only_diff_seg",
                "out_of_lattice",
            )
        },
        "phase1_headroom_pt": round(100.0 * top_k_fixable / total, 2),
        "phase2_extra_same_seg_pt": round(
            100.0 * counts["lattice_only_same_seg"] / total, 2
        ),
        "gate_sweep": gate_sweep,
        "examples": examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 0: 現行 v4a の誤り内訳・ゲート分析")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=500, help="各評価セットの文数上限（0=全件）")
    ap.add_argument("--taus", default="0.5,1.0,1.5,2.0,3.0,5.0,8.0")
    ap.add_argument("--out-json", default="logs/step0_errors_v4a.json")
    args = ap.parse_args()

    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    print("loading assets...", flush=True)
    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    scorer = OnnxScorer(args.onnx, args.vocab)

    results: Dict[str, Any] = {}
    for name, path in EVAL_SETS:
        if not os.path.exists(path):
            print(f"[skip] {path} がありません", flush=True)
            continue
        rows = load_rows(path, args.limit)
        res = analyze_dataset(name, rows, lex, lm, scorer, args.top_k, taus)
        results[name] = res
        bd = res["breakdown"]
        print(
            f"\n=== {name} (n={res['num_sentences']}, {res['elapsed_sec']}s) ===\n"
            f"  1段目正解率   : {res['sent_acc']*100:.2f}%\n"
            f"  top-{args.top_k} 上限  : {res['oracle_topK']*100:.2f}% "
            f"(Phase 1 伸びしろ +{res['phase1_headroom_pt']:.2f}pt)\n"
            f"    - 同分割・表記ミス : {bd['topK_same_seg']['count']} ({bd['topK_same_seg']['rate']*100:.2f}%)\n"
            f"    - 異分割・境界ミス : {bd['topK_diff_seg']['count']} ({bd['topK_diff_seg']['rate']*100:.2f}%)\n"
            f"  N-best 9..48位: {bd['nbest_rest']['count']} ({bd['nbest_rest']['rate']*100:.2f}%)\n"
            f"  ラティス内圏外:\n"
            f"    - 同分割(案2対象)  : {bd['lattice_only_same_seg']['count']} ({bd['lattice_only_same_seg']['rate']*100:.2f}%)\n"
            f"    - 異分割           : {bd['lattice_only_diff_seg']['count']} ({bd['lattice_only_diff_seg']['rate']*100:.2f}%)\n"
            f"  辞書天井外    : {bd['out_of_lattice']['count']} ({bd['out_of_lattice']['rate']*100:.2f}%)\n"
            f"  確信度ゲート掃引 (tau -> 発火率 / 修正可能カバー率 / 最大改善pt):",
            flush=True,
        )
        for g in res["gate_sweep"]:
            print(
                f"    tau={g['tau']:4.1f}: trigger={g['trigger_rate']*100:5.1f}%  "
                f"cover={g['fixable_cover_rate']*100:5.1f}%  max_gain=+{g['potential_gain_pt']:.2f}pt",
                flush=True,
            )

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
