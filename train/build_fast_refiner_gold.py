"""ビーム探索なしで正解単語列から高速に Refiner 学習レコードを生成する。

``build_refiner_data.py`` が 1 段目ビーム探索（最も重い処理）で実誤りを作るのを補完し、
``train_corpus.jsonl`` の正解単語列 ``words`` に対して ``lexicon.ndict`` + ``bigram.bin`` +
``scorer.onnx`` の正確な ``s1_scores`` だけを付けて出力する（探索なしのため数倍高速）。

学習時の ``augment_corrupt``（ELECTRA 型置換）＋ ``augment_mask`` と組み合わせることで、
多様な日本語文脈・数詞・低頻度語の教師データを大量に供給できる。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.analyze_errors_v4 import BETA, MAX_CANDIDATES  # noqa: E402
from train.build_refiner_data import align_segments, iter_input_records  # noqa: E402
from train.conv import Arc, Candidate  # noqa: E402
from train.evaluate_v2 import OnnxScorer  # noqa: E402
from train.make_eval_set import load_excluded  # noqa: E402
from train.numeral import parse_japanese_numeral  # noqa: E402

_W_LEX: Optional[lattice_v4.NdictLexicon] = None
_W_LM: Optional[lattice_v4.BinBigramLM] = None
_W_SCORER: Optional[OnnxScorer] = None
_W_BETA: float = BETA


def _init_worker(lex_path: str, bigram_path: str, onnx_path: str, vocab_path: str, threads: int, beta: float) -> None:
    global _W_LEX, _W_LM, _W_SCORER, _W_BETA
    _W_LEX = lattice_v4.NdictLexicon(lex_path, MAX_CANDIDATES)
    _W_LM = lattice_v4.BinBigramLM(bigram_path)
    _W_SCORER = OnnxScorer(onnx_path, vocab_path, threads=threads)
    _W_BETA = beta


def _words_to_gold_path(words: Sequence[Sequence[Any]], lex: lattice_v4.NdictLexicon) -> List[Arc]:
    pos = 0
    path: List[Arc] = []
    for rd, surf in words:
        rd_s, sf_s = str(rd), str(surf)
        end = pos + len(rd_s)
        cost = next((float(c.cost) for c in lex.candidates(rd_s) if c.surface == sf_s), None)
        if cost is None:
            parsed = parse_japanese_numeral(rd_s) if len(rd_s) >= 2 else None
            if parsed and parsed[1] and parsed[0] == sf_s:
                cost = 12.0
            else:
                cost = 18.0
        path.append(Arc(pos, end, Candidate(sf_s, 0, cost)))
        pos = end
    return path


def _process_chunk(chunk: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    assert _W_LEX is not None and _W_LM is not None and _W_SCORER is not None
    out: List[Dict[str, Any]] = []
    for rec in chunk:
        words = rec.get("words") or []
        if not words:
            continue
        ctx = str(rec.get("ctx") or "")
        read = "".join(str(w[0]) for w in words)
        gold = "".join(str(w[1]) for w in words)
        if not read or not gold:
            continue
        path = _words_to_gold_path(words, _W_LEX)
        segments = align_segments(
            ctx, read, path, _W_LEX, _W_LM, _W_SCORER, words=words, beta=_W_BETA
        )
        if not segments:
            continue
        # 複数候補スパンが 1 つも無い文は Refiner の学習に寄与しないので省く
        if not any(s["supervise_cand"] and len(s["cands"]) >= 2 for s in segments):
            continue
        out.append(
            {
                "ctx": ctx,
                "read": read,
                "gold": gold,
                "has_err": False,
                "segments": segments,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="正解単語列から高速に Refiner 学習データを生成")
    ap.add_argument("--input", required=True)
    ap.add_argument("--exclude-jsonl", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--skip", type=int, default=0, help="先頭何文を飛ばすか")
    ap.add_argument("--limit", type=int, default=150000)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=500)
    args = ap.parse_args()

    excluded = load_excluded([p.strip() for p in args.exclude_jsonl.split(",") if p.strip()])
    rows = iter_input_records(
        [p.strip() for p in args.input.split(",") if p.strip()],
        excluded,
        args.skip + args.limit,
    )
    rows = rows[args.skip :]
    print(f"loaded {len(rows)} rows (skip={args.skip})", flush=True)

    chunks = [rows[i : i + args.chunk_size] for i in range(0, len(rows), args.chunk_size)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    written = 0
    t0 = time.time()
    with open(tmp, "w", encoding="utf-8") as fout:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.lexicon, args.bigram, args.onnx, args.vocab, args.threads, args.beta),
        ) as ex:
            for ci, recs in enumerate(ex.map(_process_chunk, chunks), 1):
                for r in recs:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                written += len(recs)
                if ci % 20 == 0 or ci == len(chunks):
                    print(f"  [{ci}/{len(chunks)}] written={written} elapsed={time.time()-t0:.1f}s", flush=True)
    os.replace(tmp, args.out)
    print(f"done: wrote {written} to {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
