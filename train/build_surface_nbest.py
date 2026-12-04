"""Phase 1 学習・検証用データセット（1 段目 N-best 表記候補 + コスト）を生成する。

現行 1 段目（``lexicon.ndict`` + ``bigram.bin`` + ``scorer.onnx`` v4a）で入力文を変換し、
重複除去済み上位 K 候補の ``(surface, stage1_cost)`` と正解インデックスを JSONL に書き出す。

特徴:
- 推論と 100% 同じ Stage B コストをそのまま保存する（Cost-Fused Listwise 学習用）
- 1 段目が 1 位を外した文（hard negative）は ``--hard-keep``（既定 1.0）で優先保持し、
  すでに 1 位正解の文は ``--easy-keep``（既定 0.35）で間引くことで学習効率を上げる
- 正解が top-K 外だが N-best（want=48）内にある場合、上位 ``K-1`` 本 + 正解の K 本に
  構成して「実コスト付きの難例」として学習に取り込める（``--include-nbest-gold``）
- 評価セット（``--exclude-jsonl``）との重複は CRC32 で完全除外する

使い方:
    uv run python -m train.build_surface_nbest \
        --input data/train_corpus.jsonl \
        --exclude-jsonl data/eval/wiki2000.jsonl,data/eval/sns2000.jsonl,data/eval/head_prior_wrong.jsonl,data/eval/suru_amb.jsonl \
        --out logs/surface/train_nbest.jsonl \
        --limit 80000 --top-k 8 --workers 4
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from train.evaluate_v2 import OnnxScorer, gold_info  # noqa: E402
from train.make_eval_set import load_excluded  # noqa: E402
from train.prep_data import crc32  # noqa: E402

# ワーカープロセス共有状態
_W_LEX: Optional[lattice_v4.NdictLexicon] = None
_W_LM: Optional[lattice_v4.BinBigramLM] = None
_W_SCORER: Optional[OnnxScorer] = None
_W_CFG: Dict[str, Any] = {}


def _init_worker(
    lex_path: str,
    bigram_path: str,
    onnx_path: str,
    vocab_path: str,
    cfg: Dict[str, Any],
) -> None:
    global _W_LEX, _W_LM, _W_SCORER, _W_CFG
    _W_LEX = lattice_v4.NdictLexicon(lex_path, MAX_CANDIDATES)
    _W_LM = lattice_v4.BinBigramLM(bigram_path)
    _W_SCORER = OnnxScorer(onnx_path, vocab_path, threads=int(cfg.get("threads", 1)))
    _W_CFG = cfg


def _process_chunk(chunk: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    assert _W_LEX is not None and _W_LM is not None and _W_SCORER is not None
    top_k = int(_W_CFG["top_k"])
    include_nbest_gold = bool(_W_CFG["include_nbest_gold"])
    hard_keep = float(_W_CFG["hard_keep"])
    easy_keep = float(_W_CFG["easy_keep"])
    rng = random.Random(int(_W_CFG["seed"]) + (hash(chunk[0]["read"]) if chunk else 0))

    out: List[Dict[str, Any]] = []
    st = {
        "total": 0,
        "gold_top1": 0,
        "gold_topK": 0,
        "gold_nbest": 0,
        "gold_miss": 0,
        "kept_hard": 0,
        "kept_easy": 0,
        "skipped_single": 0,
    }
    for rec in chunk:
        st["total"] += 1
        ctx = rec.get("ctx", "")
        read, gold, _ = gold_info(rec)
        if not read or not gold:
            continue
        scored, _ = stage1_convert_with_costs(
            ctx,
            read,
            _W_LEX,
            _W_LM,
            _W_SCORER,
            beam=int(_W_CFG["beam"]),
            want=int(_W_CFG["want"]),
            delta=float(_W_CFG["delta"]),
            beta=float(_W_CFG["beta"]),
        )
        dedup = dedup_scored_paths(scored)
        if len(dedup) < 2:
            st["skipped_single"] += 1
            continue

        gold_rank: Optional[int] = None
        for idx, (surf, _c, _p) in enumerate(dedup):
            if surf == gold:
                gold_rank = idx
                break

        if gold_rank is None:
            st["gold_miss"] += 1
            continue

        if gold_rank == 0:
            st["gold_top1"] += 1
            if easy_keep < 1.0 and rng.random() > easy_keep:
                continue
            cands = [(s, float(c)) for s, c, _ in dedup[:top_k]]
            gold_idx = 0
            st["kept_easy"] += 1
        elif gold_rank < top_k:
            st["gold_topK"] += 1
            if hard_keep < 1.0 and rng.random() > hard_keep:
                continue
            cands = [(s, float(c)) for s, c, _ in dedup[:top_k]]
            gold_idx = gold_rank
            st["kept_hard"] += 1
        else:
            st["gold_nbest"] += 1
            if not include_nbest_gold:
                continue
            if hard_keep < 1.0 and rng.random() > hard_keep:
                continue
            cands = [(s, float(c)) for s, c, _ in dedup[: top_k - 1]]
            cands.append((dedup[gold_rank][0], float(dedup[gold_rank][1])))
            gold_idx = len(cands) - 1
            st["kept_hard"] += 1

        out.append(
            {
                "ctx": ctx,
                "read": read,
                "gold": gold,
                "gold_idx": gold_idx,
                "surfaces": [s for s, _ in cands],
                "costs": [round(c, 5) for _, c in cands],
                "stage1_rank": gold_rank,
            }
        )
    return out, st


def iter_input_records(
    paths: Sequence[str],
    excluded: Set[int],
    limit: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_keys: Set[int] = set(excluded)
    for pat in paths:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    words = rec.get("words") or []
                    if not words:
                        continue
                    gold = "".join(w[1] for w in words)
                    read = rec.get("read") or "".join(w[0] for w in words)
                    key = crc32(read + "\t" + gold)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    rec["read"] = read
                    rows.append(rec)
                    if limit and len(rows) >= limit:
                        return rows
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="2 段目表記文リランカー用の N-best データ生成")
    ap.add_argument("--input", required=True, help="入力 jsonl（カンマ区切り・glob 可）")
    ap.add_argument("--exclude-jsonl", default="", help="重複除外する評価 jsonl（カンマ区切り）")
    ap.add_argument("--out", required=True, help="出力 jsonl パス")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--limit", type=int, default=0, help="読み込む入力文数上限（0=全件）")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--beam", type=int, default=BEAM)
    ap.add_argument("--want", type=int, default=WANT)
    ap.add_argument("--delta", type=float, default=GEN_DELTA)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--hard-keep", type=float, default=1.0, help="1段目誤り文の保持率")
    ap.add_argument("--easy-keep", type=float, default=0.35, help="1段目正解文の保持率")
    ap.add_argument("--include-nbest-gold", action="store_true", default=True)
    ap.add_argument("--no-include-nbest-gold", dest="include_nbest_gold", action="store_false")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    excluded = load_excluded([p.strip() for p in args.exclude_jsonl.split(",") if p.strip()])
    inputs = [p.strip() for p in args.input.split(",") if p.strip()]
    rows = iter_input_records(inputs, excluded, args.limit)
    print(f"loaded {len(rows)} input sentences (excluded={len(excluded)})", flush=True)
    if not rows:
        raise SystemExit("入力文が 0 件です")

    cfg = {
        "top_k": args.top_k,
        "include_nbest_gold": args.include_nbest_gold,
        "hard_keep": args.hard_keep,
        "easy_keep": args.easy_keep,
        "beam": args.beam,
        "want": args.want,
        "delta": args.delta,
        "beta": args.beta,
        "threads": args.threads,
        "seed": args.seed,
    }
    chunks = [rows[i : i + args.chunk_size] for i in range(0, len(rows), args.chunk_size)]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # 途中で中断しても壊れたファイルが残らないよう、まず .tmp に書き
    # 完了後に os.replace() で確定させる（Colab の冪等な再開判定のため）。
    tmp_out = args.out + ".tmp"
    totals: Dict[str, int] = {}
    written = 0
    t0 = time.time()

    try:
        with open(tmp_out, "w", encoding="utf-8") as fout:
            if args.workers <= 1:
                _init_worker(args.lexicon, args.bigram, args.onnx, args.vocab, cfg)
                for ci, ch in enumerate(chunks, 1):
                    recs, st = _process_chunk(ch)
                    for r in recs:
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    written += len(recs)
                    for k, v in st.items():
                        totals[k] = totals.get(k, 0) + v
                    if ci % 5 == 0 or ci == len(chunks):
                        print(
                            f"  [{ci}/{len(chunks)}] written={written} "
                            f"elapsed={time.time()-t0:.1f}s stats={totals}",
                            flush=True,
                        )
            else:
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    initializer=_init_worker,
                    initargs=(args.lexicon, args.bigram, args.onnx, args.vocab, cfg),
                ) as ex:
                    for ci, (recs, st) in enumerate(ex.map(_process_chunk, chunks), 1):
                        for r in recs:
                            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                        written += len(recs)
                        for k, v in st.items():
                            totals[k] = totals.get(k, 0) + v
                        if ci % 5 == 0 or ci == len(chunks):
                            print(
                                f"  [{ci}/{len(chunks)}] written={written} "
                                f"elapsed={time.time()-t0:.1f}s stats={totals}",
                                flush=True,
                            )
        os.replace(tmp_out, args.out)
    except BaseException:
        # 失敗時は中途半端な .tmp を片付ける（既存の本体ファイルは触らない）
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise

    print(f"done: wrote {written} records to {args.out} in {time.time()-t0:.1f}s", flush=True)
    print(f"stats: {totals}", flush=True)


if __name__ == "__main__":
    main()
