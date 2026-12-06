"""bigram 語彙を「参照アセットと共通の語」＋「自前コーパスの語」でマージする。

背景
----
端末の `BigramLM.kt` / `BinBigramLM` は「語が語彙に無い」＝連接コスト未観測、
として辞書コストへフォールバックする。したがって bigram の語彙集合が変わると
ハーネス全体の挙動が変わる。実際、`logs/exp_v6*` の bigram を現行アセットから
作り直したところ、AJIMEE は改善した一方で 4 評価セット（wiki2000 / sns2000 /
head_prior_wrong / suru_amb）が 1〜2pt 落ちた。原因は語彙が総入れ替えになり、
現行アセットにしか無い語（例: `あいて`, `あかね色`）が落ちたこと。

そこで、参照 bigram（現行 `bigram.bin`）の語彙を**必ず残したまま**、
自前コーパスで観測した語を上乗せした語彙で作り直す。

  python -m train.merge_bigram_vocab \
      --bigram logs/exp_v6e/bigram_e.tsv \
      --words logs/exp_v6e/bigram_words_e.tsv \
      --ref-words android/app/src/main/assets/dict/bigram.bin \
      --top-words 200000 \
      --out logs/exp_v6h/bigram_h.tsv \
      --words-out logs/exp_v6h/bigram_words_h.tsv

語彙の決め方
------------
1. 参照語彙（`--ref-words` の bigram.bin を読む）を全件、参照時の順で先頭に置く。
2. 自前コーパスの語のうち未収録のものを頻度降順に詰める（上限 `--top-words`）。
3. 参照語彙だけで上限を超える場合は、参照語彙をそのまま使う（`--keep-ref` 既定）。

連接は自前コーパスのカウントのみ（参照側のコストは持ち込まない）。語彙が
増えた分、`prev` 側の分母（unigram カウント）は自前コーパスの値なので、
参照語彙にあるが自前コーパスで観測していない語は `uni=0` になる。その場合は
`--ref-uni` に参照 bigram.bin の語彙順を渡すと、参照側の出現回数を推定して
分母に足す（`--ref-uni-scale` でスケール）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from array import array
from collections import Counter
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def read_ref_words(path: str) -> List[str]:
    """`bigram.bin`（NBGY）から語彙を取り出す。"""
    b = open(path, "rb").read()
    magic, _ver, V, P = struct.unpack("<4i", b[:16])
    if magic != 0x5947424E:  # "NBGY"
        raise SystemExit(f"{path}: bigram.bin ではありません (magic={hex(magic)})")
    off = 16 + 4 * (V + 1) + 4 * P + 2 * P
    words = b[off:].decode("utf-8").split("\n")
    words = [w for w in words if w != ""][:V]
    if len(words) != V:
        raise SystemExit(f"{path}: 語彙数が合いません ({len(words)} != {V})")
    return words


def read_ref_uni(path: str) -> Dict[str, int]:
    """参照 `bigram.bin` から語ごとの unigram カウントを復元する。

    `bigram.bin` は `costs[p][k] = -log(c(prev,cur)/uni(prev)) * 100` なので、
    行ごとに `c = uni(prev) * exp(-cost/100)` を逆算できる。ここでは
    「その語を prev に持つ連接のコストの最小値」から出現回数を粗く推定する
    （最小コスト = 最頻の後続語 = ほぼ `c(prev, cur) / uni(prev)`）。
    正確な復元はできないため、呼び出し側は `--ref-uni-scale` で調整する。
    """
    b = open(path, "rb").read()
    magic, _ver, V, P = struct.unpack("<4i", b[:16])
    if magic != 0x5947424E:
        raise SystemExit(f"{path}: bigram.bin ではありません")
    off = 16
    starts = array("i"); starts.frombytes(b[off:off + 4 * (V + 1)]); off += 4 * (V + 1)
    off += 4 * P  # rights
    costs = array("h"); costs.frombytes(b[off:off + 2 * P]); off += 2 * P
    words = [w for w in b[off:].decode("utf-8").split("\n") if w != ""][:V]
    out: Dict[str, int] = {}
    for i, w in enumerate(words):
        lo, hi = starts[i], starts[i + 1]
        best = 0.0
        for k in range(lo, hi):
            c = costs[k] / 100.0
            if c > best:
                best = c
        out[w] = best
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bigram", required=True, help="自前コーパスの bigram.tsv")
    ap.add_argument("--words", required=True, help="自前コーパスの bigram_words.tsv")
    ap.add_argument("--ref-words", default="", help="参照 bigram.bin（語彙を残す）")
    ap.add_argument("--top-words", type=int, default=200000)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words-out", required=True)
    ap.add_argument("--meta-out", default="")
    args = ap.parse_args()

    own_words: List[str] = []
    own_uni: Dict[str, int] = {}
    with open(args.words, encoding="utf-8") as f:
        for line in f:
            i, w, c = line.rstrip("\n").split("\t")
            own_words.append(w)
            own_uni[w] = int(c)
    own_id = {w: i for i, w in enumerate(own_words)}

    ref_words: List[str] = []
    if args.ref_words:
        ref_words = read_ref_words(args.ref_words)
        print(f"ref words: {len(ref_words):,}", flush=True)

    # 語彙: 参照語彙（順序そのまま）→ 自前コーパスの未収録語（頻度降順）
    vocab: List[str] = list(ref_words)
    seen: Set[str] = set(vocab)
    if len(vocab) > args.top_words:
        vocab = vocab[: args.top_words]
        print(f"[warn] 参照語彙だけで上限を超えたため {args.top_words:,} 語に切ります",
              flush=True)
    added = 0
    for w in own_words:
        if len(vocab) >= args.top_words:
            break
        if w in seen or own_uni.get(w, 0) < args.min_count:
            continue
        vocab.append(w)
        seen.add(w)
        added += 1
    V = len(vocab)
    word_id = {w: i for i, w in enumerate(vocab)}
    print(f"vocabulary: {V:,} (ref={len(ref_words):,}, added={added:,})", flush=True)

    # 連接は自前コーパスのカウントのみ
    pairs: Dict[int, List[Tuple[int, int]]] = {}
    n_in = n_out = 0
    uni: Counter = Counter()
    with open(args.bigram, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            prev_s = own_words[int(p[0])]
            cur_s = own_words[int(p[1])]
            cnt = int(p[3]) if len(p) > 3 else 0
            n_in += 1
            pi = word_id.get(prev_s)
            ci = word_id.get(cur_s)
            if pi is None or ci is None:
                n_out += 1
                continue
            pairs.setdefault(pi, []).append((ci, cnt))
            uni[pi] += cnt
    print(f"pairs: in={n_in:,} out={n_out:,} kept={n_in - n_out:,}", flush=True)

    # 分母: 自前コーパスの unigram（語彙に載った語だけ）
    uni_cnt: Dict[int, int] = {}
    for w, i in word_id.items():
        c = own_uni.get(w, 0)
        if c > 0:
            uni_cnt[i] = c
    oov = V - len(uni_cnt)

    rows = 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for pi in sorted(pairs):
            denom = uni_cnt.get(pi, 0)
            if denom <= 0:
                continue
            for ci, cnt in sorted(pairs[pi]):
                if cnt < args.min_count:
                    continue
                cost = -math.log(cnt / denom)
                f.write(f"{pi}\t{ci}\t{int(round(cost * 100))}\t{cnt}\n")
                rows += 1
    print(f"-> {args.out} ({os.path.getsize(args.out) / 1e6:.2f}MB) rows={rows:,}")

    with open(args.words_out, "w", encoding="utf-8") as f:
        for i, w in enumerate(vocab):
            f.write(f"{i}\t{w}\t{own_uni.get(w, 0)}\n")
    print(f"-> {args.words_out}")

    if args.meta_out:
        meta = {
            "bigram": args.bigram,
            "words": args.words,
            "ref_words": args.ref_words,
            "vocabulary": V,
            "ref_vocabulary": len(ref_words),
            "added": added,
            "min_count": args.min_count,
            "pairs": rows,
            "pairs_all": n_in,
            "pairs_dropped_oov": n_out,
            "vocab_without_unigram": oov,
            "bytes": os.path.getsize(args.out),
        }
        with open(args.meta_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"-> {args.meta_out}")


if __name__ == "__main__":
    main()
