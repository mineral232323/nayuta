"""コーパスから単語 bigram を作る（連接コスト用）。

  python -m train.build_bigram --top-words 60000 --min-count 3

出力:
  data/bigram.tsv   prev_id \t cur_id \t コスト(*100)
  data/bigram_words.tsv  word_id \t 表記

コストは -log P(w2|w1)。未観測の連接は「unigram コスト + バックオフ罰則」で近似する。

文頭（BOS）拡張
---------------
`--with-bos` を付けると語彙 ID 0（表記 `<BOS>`）を文頭トークンとして予約し、
各文の先頭で `(<BOS>, w_0)` の遷移も数える。`uni[bos_id]` は文数、
コストは `-log(c(<BOS>, w_0) / n_sentences)`。文頭の連接コストが unigram コストの
代わりに使えるので、`train/eval_bos_bigram.py` で効果を測る。

既定（フラグなし）は従来と完全に同じ出力・同じ ID になる（後方互換）。

`--exclude-eval` は `--eval-dir` 配下の `*.jsonl` と読みが一致する文を集計から
除外する（評価セットのリーク防止）。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BOS_TOKEN = "<BOS>"


def _eval_reads(eval_dir: str) -> Set[str]:
    """評価セットの `read`（読み）集合。1 文でも重なったら学習から除く。"""
    reads: Set[str] = set()
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.jsonl"))):
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rd = rec.get("read")
                if rd:
                    reads.add(rd)
                    n += 1
        print(f"  eval: {os.path.basename(path)} {n} sentences", flush=True)
    return reads


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", default="data/bigram.tsv")
    ap.add_argument("--words-out", default="data/bigram_words.tsv")
    ap.add_argument("--top-words", type=int, default=60000)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--with-bos", action="store_true",
                    help="語彙 ID 0 を <BOS> に予約し、文頭遷移 (BOS, w0) も数える")
    ap.add_argument("--bos-token", default=BOS_TOKEN,
                    help="BOS の表記（既定 <BOS>）")
    ap.add_argument("--exclude-eval", action="store_true",
                    help="評価セットと読みが重複する文を集計から除外する")
    ap.add_argument("--eval-dir", default="data/eval",
                    help="--exclude-eval で使う *.jsonl のディレクトリ")
    ap.add_argument("--meta-out", default="",
                    help="語彙数・ペア数・BOS カバレッジなどを JSON で書く（任意）")
    args = ap.parse_args()

    bos_id = 0 if args.with_bos else -1
    excluded_reads: Set[str] = set()
    if args.exclude_eval:
        print(f"excluding eval sentences from {args.eval_dir}", flush=True)
        excluded_reads = _eval_reads(args.eval_dir)
        print(f"  eval reads: {len(excluded_reads)}", flush=True)

    # 1) 表記の頻度
    surf: Counter = Counter()
    n_lines = 0
    n_excluded = 0
    with open(args.train, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if excluded_reads and rec.get("read") in excluded_reads:
                n_excluded += 1
                continue
            for _, s in rec["words"]:
                surf[s] += 1
            n_lines += 1
            if n_lines % 500000 == 0:
                print(f"  pass1 {n_lines}", flush=True)
    total = sum(surf.values())
    print(
        f"sentences={n_lines} tokens={total} distinct={len(surf)} "
        f"excluded={n_excluded}",
        flush=True,
    )

    words = [w for w, c in surf.most_common(args.top_words) if c >= 2]
    word_id: Dict[str, int] = {w: i for i, w in enumerate(words)}
    nobos_V = len(words)
    if args.with_bos:
        # ID 0 を <BOS> に予約し、本文語は 1..V にずらす
        word_id = {w: i + 1 for w, i in word_id.items()}
        words = [args.bos_token] + words
    V = len(words)
    print(f"bigram vocabulary: {V} (bos_id={bos_id})", flush=True)

    # 2) bigram の頻度
    bi: Counter = Counter()
    uni: Counter = Counter()
    n_lines = 0
    n_bos = 0  # (BOS, w0) を数えた文数
    n_bos_oov = 0  # 文頭語が語彙外だった文数
    with open(args.train, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if excluded_reads and rec.get("read") in excluded_reads:
                continue
            prev = bos_id
            is_head = True
            for _, s in rec["words"]:
                cur = word_id.get(s, -1)
                if cur >= 0:
                    uni[cur] += 1
                    if prev >= 0:
                        bi[prev * V + cur] += 1
                        if is_head:
                            n_bos += 1
                elif is_head:
                    n_bos_oov += 1
                prev = cur
                is_head = False
            n_lines += 1
            if n_lines % 500000 == 0:
                print(f"  pass2 {n_lines} bigrams={len(bi)}", flush=True)

    if args.with_bos:
        # 文頭の分母は「BOS 遷移を数えた文数」。仕様どおり文数でも置けるが、
        # 文頭語が語彙外の文を含めると P(w0|BOS) の総和が 1 を割るため、
        # 遷移を数えた文数を分母にする（meta に両方書く）。
        uni[bos_id] = n_bos

    print(f"bigram types: {len(bi)}", flush=True)
    kept = [(k, c) for k, c in bi.items() if c >= args.min_count]
    print(f"bigram types (>= {args.min_count}): {len(kept)}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.words_out, "w", encoding="utf-8") as f:
        for i, w in enumerate(words):
            # BOS 行の 3 列目は文数（表記頻度ではない旨を README 的に明示）
            f.write(f"{i}\t{w}\t{surf[w] if i != bos_id else n_bos}\n")
    with open(args.out, "w", encoding="utf-8") as f:
        for key, c in kept:
            prev, cur = divmod(key, V)
            cost = -math.log(c / uni[prev])
            f.write(f"{prev}\t{cur}\t{int(round(cost * 100))}\t{c}\n")
    print(f"-> {args.out} ({os.path.getsize(args.out)/1e6:.2f}MB)")
    print(f"-> {args.words_out}")

    # 参考: バックオフ率
    print(f"bigram coverage: {sum(c for _, c in kept) / max(sum(uni.values()), 1):.3f}")

    if args.meta_out:
        meta = {
            "train": args.train,
            "out": args.out,
            "words_out": args.words_out,
            "with_bos": bool(args.with_bos),
            "bos_id": bos_id if args.with_bos else None,
            "bos_token": args.bos_token if args.with_bos else None,
            "top_words_arg": args.top_words,
            "min_count": args.min_count,
            "vocabulary": V,
            "vocabulary_nobos": nobos_V,
            "pairs": len(kept),
            "pairs_all": len(bi),
            "sentences": n_lines,
            "excluded_sentences": n_excluded,
            "exclude_eval": bool(args.exclude_eval),
            "eval_dir": args.eval_dir if args.exclude_eval else None,
            "tokens": total,
            "bos_sentences": n_bos if args.with_bos else None,
            "bos_head_oov": n_bos_oov if args.with_bos else None,
            "bos_coverage_of_head": (
                round(n_bos / max(n_lines, 1), 6) if args.with_bos else None
            ),
            "bos_pairs": (
                sum(1 for k, _ in kept if k // V == bos_id) if args.with_bos else None
            ),
            "coverage": round(
                sum(c for _, c in kept) / max(sum(uni.values()), 1), 6
            ),
            "bytes": os.path.getsize(args.out),
        }
        with open(args.meta_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"-> {args.meta_out}")


if __name__ == "__main__":
    main()
