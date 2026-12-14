"""距離2の skip-bigram（w[i-2] → w[i]）を作る実験用スクリプト。

隣接 bigram だけでは「列の先頭」と「列の戦闘」を区別できない（どちらも の→候補）。
そこで助詞などを1つ挟んだ (w[i-2], w[i]) の共起を数え、再ランクの追加特徴にする。

  python -m train.build_skip_bigram \
      --words logs/bigram_bo200k/words.tsv --out-dir logs/skip_bo200k
  # => logs/skip_bo200k/{skip_pairs.tsv, words.tsv, meta.json}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser(description="距離2 skip-bigram のカウント")
    ap.add_argument("--train", default="data/train_v3.jsonl")
    ap.add_argument("--words", default="logs/bigram_bo200k/words.tsv")
    ap.add_argument("--out-dir", default="logs/skip_bo200k")
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-sentences", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    word_id = {}
    counts = {}
    with open(args.words, encoding="utf-8") as f:
        for line in f:
            i, w, c = line.rstrip("\n").split("\t")
            word_id[w] = int(i)
            counts[int(i)] = int(c)
    print(f"vocab={len(word_id):,}", flush=True)

    pairs: Counter = Counter()
    total = 0
    n_sent = 0
    with open(args.train, encoding="utf-8") as f:
        for line in f:
            if args.max_sentences and n_sent >= args.max_sentences:
                break
            rec = json.loads(line)
            ids = [word_id[s] for _, s in rec["words"] if s in word_id]
            total += len(rec["words"])
            n_sent += 1
            for i in range(2, len(ids)):
                pairs[(ids[i - 2], ids[i])] += 1
            if n_sent % 1_000_000 == 0:
                print(f"  {n_sent:,} sentences pairs={len(pairs):,}", flush=True)

    kept = {k: v for k, v in pairs.items() if v >= args.min_count}
    print(
        f"sentences={n_sent:,} tokens={total:,} pairs(all)={len(pairs):,} "
        f"pairs(kept>={args.min_count})={len(kept):,}",
        flush=True,
    )
    with open(os.path.join(args.out_dir, "skip_pairs.tsv"), "w", encoding="utf-8") as f:
        for (p, c), n in kept.items():
            f.write(f"{p}\t{c}\t{n}\n")
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_tokens": total,
                "sentences": n_sent,
                "pairs_all": len(pairs),
                "pairs_kept": len(kept),
                "min_count": args.min_count,
                "words": os.path.basename(args.words),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")
    # words.tsv をそのままコピー（同一語彙）
    with open(args.words, encoding="utf-8") as src, open(
        os.path.join(args.out_dir, "words.tsv"), "w", encoding="utf-8"
    ) as dst:
        dst.write(src.read())
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
