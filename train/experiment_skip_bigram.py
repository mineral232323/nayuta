"""距離2 skip-bigram を再ランクに足す実験。

「列の先頭」vs「列の戦闘」のように、隣接 bigram（の→候補）では区別できない
文脈を、助詞を1つ挟んだ (w[i-2], w[i]) の共起で補う。

    python -m train.experiment_skip_bigram --limit 1000

baseline（現行: unigram + bigram + BERT）と、skip 項を γ で足した場合を比較する。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.evaluate_bigram import BackoffBigramLM, BigramLM, beam_search_bigram  # noqa: E402
from train.evaluate_v2 import (  # noqa: E402
    OnnxScorer,
    build_lattice,
    gold_info,
    path_surface,
    rank_paths,
    score_spans,
)
from train.train import load_lexicon  # noqa: E402

SETS = [
    ("wiki", "data/eval/wiki2000.jsonl", 0.5),
    ("sns", "data/eval/sns2000.jsonl", 2.0),
    ("suru", "data/eval/suru_amb.jsonl", 0.5),
]


def load_rows(path: str, limit: int) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def rank_with_skip(
    paths: Sequence[Sequence],
    lm: Optional[BigramLM],
    logp: Dict[Tuple[int, int], Dict[str, float]],
    beta: float,
    skip: Optional[BackoffBigramLM],
    gamma: float,
    observed_only: bool,
    clip: float = 0.0,
) -> List[Sequence]:
    def skip_cost(prev2: Optional[str], cur: str) -> Optional[float]:
        if skip is None or prev2 is None:
            return None
        pi = skip.word_id.get(prev2)
        ci = skip.word_id.get(cur)
        if pi is None or ci is None:
            return None
        c = skip.table.get((pi, ci))
        if c is not None:
            return c
        if observed_only:
            return None
        return skip.log_denom[pi] - skip.log_alpha - skip.log_uni[ci]

    scored: List[Tuple[float, Sequence]] = []
    for p in paths:
        c = 0.0
        prev: Optional[str] = None
        prev2: Optional[str] = None
        for a in p:
            surf = a.cand.surface
            conn = lm.conn(prev, surf, 0.0) if lm is not None else None
            c += a.cost if conn is None else conn
            lp = logp.get((a.start, a.end), {}).get(surf, -6.0)
            c += -beta * lp
            sc = skip_cost(prev2, surf)
            if sc is not None:
                # clip: 日常的な連接（sc が小さい）は無視し、珍しい連接だけ罰する
                c += gamma * max(0.0, sc - clip)
            prev2 = prev
            prev = surf
        scored.append((c, p))
    scored.sort(key=lambda x: x[0])
    return [p for _, p in scored]


def main() -> None:
    ap = argparse.ArgumentParser(description="skip-bigram 再ランク実験")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--gammas", default="0.1,0.2,0.4,0.8")
    ap.add_argument("--alpha", type=float, default=100.0)
    ap.add_argument("--clip", type=float, default=0.0,
                    help="skip コストがこの値以下の連接は無視（珍しい連接だけ罰する）")
    ap.add_argument("--lexicon", default="logs/lex_new_500k.tsv")
    ap.add_argument("--bigram", default="logs/bigram_bo200k/pairs_cost.tsv")
    ap.add_argument("--bigram-words", default="logs/bigram_bo200k/words.tsv")
    ap.add_argument("--skip-dir", default="logs/skip_bo200k")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    gammas = [float(x) for x in args.gammas.split(",")]
    lex = load_lexicon(args.lexicon, 8)
    lm = BigramLM(args.bigram, args.bigram_words)
    skip = BackoffBigramLM(
        os.path.join(args.skip_dir, "skip_pairs.tsv"),
        os.path.join(args.skip_dir, "words.tsv"),
        os.path.join(args.skip_dir, "meta.json"),
        alpha=args.alpha,
    )
    sc = OnnxScorer(args.onnx, args.vocab, threads=args.threads)

    print(f"\n{'data':6s} {'mode':22s} " + " ".join(f"g={g:<4}" for g in gammas))
    for name, path, beta in SETS:
        rows = load_rows(path, args.limit)
        base_ok = 0
        ok_obs = {g: 0 for g in gammas}
        ok_back = {g: 0 for g in gammas}
        t0 = time.time()
        for rec in rows:
            read, gold, _b = gold_info(rec)
            if not read:
                continue
            ctx = rec.get("ctx", "")
            nn, arcs, _spans = build_lattice(lex, read)
            paths = beam_search_bigram(nn, arcs, lm, 32, 48, 1.0)
            if not paths:
                continue
            logp = score_spans(sc, ctx, read, paths)
            base = rank_paths(paths, lm, logp, beta)
            base_ok += path_surface(base[0]) == gold
            for g in gammas:
                r1 = rank_with_skip(paths, lm, logp, beta, skip, g, True, args.clip)
                r2 = rank_with_skip(paths, lm, logp, beta, skip, g, False, args.clip)
                ok_obs[g] += path_surface(r1[0]) == gold
                ok_back[g] += path_surface(r2[0]) == gold
        n = len(rows)
        print(f"{name:6s} {'baseline':22s} {base_ok / n:.4f}")
        print(
            f"{'':6s} {'skip observed-only':22s} "
            + " ".join(f"{ok_obs[g] / n:.4f}" for g in gammas)
        )
        print(
            f"{'':6s} {'skip backoff':22s} "
            + " ".join(f"{ok_back[g] / n:.4f}" for g in gammas)
        )
        print(f"  ({time.time() - t0:.0f}s, n={n}, beta={beta})", flush=True)

    # 誤変換の代表例
    print("\n[case]")
    cases = ["れつのせんとう", "ぎょうれつのせんとう", "せんとうをはしる", "せんとうのひと",
             "せんとうをあるく", "せんとうにみえる", "せんとうにたつ"]
    for read in cases:
        nn, arcs, _spans = build_lattice(lex, read)
        paths = beam_search_bigram(nn, arcs, lm, 32, 48, 1.0)
        logp = score_spans(sc, "", read, paths)
        base = rank_paths(paths, lm, logp, 1.2)
        r = rank_with_skip(paths, lm, logp, 1.2, skip, 0.6, False, args.clip)
        print(
            f"  {read:14s} base={path_surface(base[0])}  "
            f"skip={path_surface(r[0])}"
        )


if __name__ == "__main__":
    main()
