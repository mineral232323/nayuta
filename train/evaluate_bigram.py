"""bigram 連接コストを入れた変換の精度を測る（BERT 再ランク込み）。

  python -m train.evaluate_bigram --limit 1500 --betas 2,6
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import lattice_v4  # noqa: E402
from train.conv import Arc, Candidate, Lexicon  # noqa: E402
from train.evaluate import ModelScorer  # noqa: E402
from train.evaluate_rerank import OnnxModelScorer, edit_distance  # noqa: E402
from train.train import load_lexicon  # noqa: E402

MAX_SPAN_LEN = lattice_v4.MAX_SPAN_LEN
MAX_CANDIDATES = lattice_v4.MAX_CANDIDATES


class BigramLM:
    def __init__(self, bi_path: str, words_path: str):
        self.word_id: Dict[str, int] = {}
        self.words: List[str] = []
        with open(words_path, encoding="utf-8") as f:
            for line in f:
                i, w, _c = line.rstrip("\n").split("\t")
                self.word_id[w] = int(i)
                self.words.append(w)
        self.table: Dict[Tuple[int, int], float] = {}
        with open(bi_path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                self.table[(int(p[0]), int(p[1]))] = int(p[2]) / 100.0
        print(f"bigram: words={len(self.words)} pairs={len(self.table)}", flush=True)

    def conn(self, prev: Optional[str], cur: str, backoff: float) -> Optional[float]:
        """観測済みの連接なら -log P(cur|prev)、未観測なら None。"""
        if prev is None:
            return None
        pi = self.word_id.get(prev)
        ci = self.word_id.get(cur)
        if pi is None or ci is None:
            return None
        return self.table.get((pi, ci))

class BackoffBigramLM:
    """補間バックオフ付き bigram（`train/build_bigram_backoff.py` の出力用）。

    P(cur|prev) = (c(prev,cur) + alpha * P_uni(cur)) / (c(prev) + alpha)

    * 観測済みの連接は保存済みのカウントから補間コストを作る
    * 未観測の連接もバックオフ式で返す（None にしない）
    * 語彙外の語は None（呼び出し側が辞書コストへフォールバック）
    """

    def __init__(
        self,
        pairs_path: str,
        words_path: str,
        meta_path: str,
        alpha: float = 100.0,
    ):
        self.word_id: Dict[str, int] = {}
        self.words: List[str] = []
        self.counts: List[int] = []
        with open(words_path, encoding="utf-8") as f:
            for line in f:
                i, w, c = line.rstrip("\n").split("\t")
                self.word_id[w] = int(i)
                self.words.append(w)
                self.counts.append(int(c))
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        self.total_tokens = max(int(meta["total_tokens"]), 1)
        self.alpha = float(alpha)
        self.log_alpha = math.log(self.alpha)
        self.log_denom = [math.log(c + self.alpha) for c in self.counts]
        self.log_uni = [
            math.log(max(c, 1) / self.total_tokens) for c in self.counts
        ]
        self.table: Dict[Tuple[int, int], float] = {}
        with open(pairs_path, encoding="utf-8") as f:
            for line in f:
                p, c, n = line.rstrip("\n").split("\t")
                pi, ci, cnt = int(p), int(c), int(n)
                prob = (cnt + self.alpha * math.exp(self.log_uni[ci])) / (
                    self.counts[pi] + self.alpha
                )
                self.table[(pi, ci)] = -math.log(prob)
        print(
            f"backoff-bigram: words={len(self.words)} pairs={len(self.table)} "
            f"alpha={self.alpha}",
            flush=True,
        )

    def conn(
        self, prev: Optional[str], cur: str, backoff: float
    ) -> Optional[float]:
        if prev is None:
            return None
        pi = self.word_id.get(prev)
        ci = self.word_id.get(cur)
        if pi is None or ci is None:
            return None
        cost = self.table.get((pi, ci))
        if cost is not None:
            return cost
        return self.log_denom[pi] - self.log_alpha - self.log_uni[ci]


class HybridBigramLM(BackoffBigramLM):
    """生成は現行と同じ（観測済み連接のみ、未観測は呼び出し側が unigram+δ）、
    再ランクだけ補間バックオフを使うハイブリッド。

    `beam_search_bigram` は第3引数に delta(>0)、`rank_paths` は 0.0 を渡すので、
    それをモード判定に使う（実験用）。
    """

    def __init__(
        self,
        pairs_path: str,
        words_path: str,
        meta_path: str,
        alpha: float = 100.0,
    ):
        super().__init__(pairs_path, words_path, meta_path, alpha)
        self.ml_table: Dict[Tuple[int, int], float] = {}
        with open(pairs_path, encoding="utf-8") as f:
            for line in f:
                p, c, n = line.rstrip("\n").split("\t")
                pi, ci, cnt = int(p), int(c), int(n)
                self.ml_table[(pi, ci)] = -math.log(cnt / max(self.counts[pi], 1))
        print(f"hybrid-bigram: ml_pairs={len(self.ml_table)}", flush=True)

    def conn(
        self, prev: Optional[str], cur: str, backoff: float
    ) -> Optional[float]:
        if prev is None:
            return None
        pi = self.word_id.get(prev)
        ci = self.word_id.get(cur)
        if pi is None or ci is None:
            return None
        if backoff > 0.5:  # 生成: 観測済みのみ（現行と同じ）
            return self.ml_table.get((pi, ci))
        return super().conn(prev, cur, backoff)


def arcs_of(
    read: str,
    lex: Lexicon,
    *,
    max_span_len: int = MAX_SPAN_LEN,
    max_candidates: int = MAX_CANDIDATES,
    dedup_unk: bool = True,
    unk_extra: float = 0.0,
) -> Tuple[int, Dict[int, List[Arc]]]:
    """読みからラティスの弧を作る（`evaluate_v2.build_lattice` と同じ規則）。

    既定は修正済み: `MAX_SPAN_LEN=24`、未知語弧の重複抑止、未知語コストの
    二重計上なし。現行再現は `dedup_unk=False, max_span_len=16`。
    """
    if not dedup_unk and unk_extra == 0.0:
        unk_extra = lex.unk_cost
    return lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=max_span_len,
        max_candidates=max_candidates,
        unk_cost=lex.unk_cost,
        dedup_unk=dedup_unk,
        unk_extra=unk_extra,
    )


def beam_search_fused(
    n: int,
    by_start: Dict[int, List[Arc]],
    lm: Optional[BigramLM] = None,
    beam: int = 32,
    want: int = 48,
    delta: Optional[float] = 1.0,
    extra: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None,
    dedup: bool = False,
    lookahead: bool = False,
    slack: float = 0.0,
) -> List[List[Arc]]:
    """`-β·logP`（`extra`）を探索コストに融合した bigram ビーム探索。

    `evaluate_v2.score_lattice_spans()` の結果を `lattice_v4.fuse_extra()` で
    変換して渡す。N-best を経由せずに BERT を探索へ入れるので、辞書ビームの
    外に正解が落ちる問題（N-best 後段再ランクの天井）が消える。

    `dedup=True` で `(直前の表記, 出力表記)` の重複状態を再結合する。
    `lookahead=True` で後ろ向き Viterbi を併用する。
    """
    return lattice_v4.beam_search(
        n,
        by_start,
        beam=beam,
        want=want,
        lm=lm,
        delta=delta,
        extra=extra,
        dedup=dedup,
        lookahead=lookahead,
        slack=slack,
    )


def beam_search_bigram(
    n: int,
    by_start: Dict[int, List[Arc]],
    lm: BigramLM,
    beam: int,
    want: int,
    delta: float,
    dedup: bool = False,
    lookahead: bool = False,
    extra: Optional[Dict[Tuple[int, int], Dict[str, float]]] = None,
) -> List[List[Arc]]:
    """bigram 生成のビーム探索（後方互換）。

    `delta >= 1e8` は「bigram なし（unigram 生成）」を表す従来の慣用。
    `dedup` / `lookahead` / `extra` は既定で無効なので、引数を足さない限り
    従来と同一の結果を返す。
    """
    return lattice_v4.beam_search(
        n,
        by_start,
        beam=beam,
        want=want,
        lm=lm,
        delta=delta,
        extra=extra,
        dedup=dedup,
        lookahead=lookahead,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/small_v3.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--lexicon", default="lexicon_v2.tsv")
    ap.add_argument("--bigram", default="data/bigram.tsv")
    ap.add_argument("--bigram-words", default="data/bigram_words.tsv")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--betas", default="2.0,6.0")
    ap.add_argument("--deltas", default="1.0,2.0,3.0")
    ap.add_argument("--gen", default="bigram", choices=["unigram", "bigram"],
                    help="仮説生成に使うコスト。採点は別途")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--want", type=int, default=48)
    ap.add_argument("--max-span-len", type=int, default=MAX_SPAN_LEN,
                    help="辞書スパンの上限（端末現行は 16、既定は 24）")
    ap.add_argument("--dup-unk", action="store_true",
                    help="未知語 1 文字弧を無条件に足す（端末の現行バグを再現）")
    args = ap.parse_args()

    lex: Lexicon = load_lexicon(os.path.join(args.data_dir, args.lexicon), MAX_CANDIDATES)
    lm = BigramLM(args.bigram, args.bigram_words)
    if args.onnx:
        scorer = OnnxModelScorer(args.onnx, args.vocab)
    else:
        scorer = ModelScorer(args.checkpoint, torch.device("cuda"))

    rows = []
    with open(os.path.join(args.data_dir, "valid.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.limit:
                break
            rows.append(json.loads(line))

    deltas = [float(x) for x in args.deltas.split(",")]
    betas = [float(x) for x in args.betas.split(",")]

    def arcs_of_read(read: str) -> Tuple[int, Dict[int, List[Arc]]]:
        return arcs_of(
            read,
            lex,
            max_span_len=args.max_span_len,
            dedup_unk=not args.dup_unk,
        )

    res: Dict[str, List[bool]] = {}
    per_len: Dict[int, List[Tuple[bool, bool]]] = {}

    for rec in rows:
        read, gold = rec["read"], "".join(w[1] for w in rec["words"])
        ctx = rec["ctx"]
        n, arcs = arcs_of_read(read)

        paths_u = beam_search_bigram(n, arcs, lm, args.beam, args.want, 1e9)
        if not paths_u:
            print(f"  (warn) no path: {read}", flush=True)
            continue
        uni_best = "".join(a.cand.surface for a in paths_u[0]) if paths_u else ""
        res.setdefault("unigram", []).append(uni_best == gold)
        res.setdefault("unigram_oracle", []).append(
            any("".join(a.cand.surface for a in p) == gold for p in paths_u)
        )

        best_for_len: Dict[str, bool] = {"unigram": uni_best == gold}
        for d in deltas:
            paths = (
                paths_u
                if args.gen == "unigram"
                else beam_search_bigram(n, arcs, lm, args.beam, args.want, d)
            )
            res.setdefault(f"{args.gen}_oracle(d={d})", []).append(
                any("".join(a.cand.surface for a in p) == gold for p in paths)
            )

            def surf(p):
                return "".join(a.cand.surface for a in p)

            bg_best = surf(paths[0])
            key = f"bigram(d={d})"
            res.setdefault(key, []).append(bg_best == gold)
            best_for_len[key] = bg_best == gold

            span_surfaces: Dict[Tuple[int, int], List[str]] = {}
            for p in paths:
                for a in p:
                    lst = span_surfaces.setdefault((a.start, a.end), [])
                    if len(lst) < MAX_CANDIDATES and a.cand.surface not in lst:
                        lst.append(a.cand.surface)
            keys = list(span_surfaces.keys())
            req = [(s, e, [Candidate(x, 1, 0.0) for x in span_surfaces[(s, e)]]) for s, e in keys]
            lps = scorer.span_logprobs(ctx, read, req)
            logp = {
                (s, e): {x: float(lp[k]) for k, x in enumerate(span_surfaces[(s, e)])}
                for (s, e), lp in zip(keys, lps)
            }
            for b in betas:
                scored = []
                for p in paths:
                    c, prev = 0.0, None
                    for a in p:
                        conn = lm.conn(prev, a.cand.surface, 0)
                        c += a.cost if conn is None else conn
                        c += -b * logp[(a.start, a.end)].get(a.cand.surface, -6.0)
                        prev = a.cand.surface
                    scored.append((c, p))
                scored.sort(key=lambda x: x[0])
                kk = f"{args.gen}+bigram+BERT(d={d},b={b})"
                ok = surf(scored[0][1]) == gold
                res.setdefault(kk, []).append(ok)
                best_for_len[kk] = ok

        per_len.setdefault(n, []).append((best_for_len["unigram"], best_for_len[f"bigram(d={deltas[0]})"]))

    print(f"\nsentences={len(rows)}")
    for k, v in res.items():
        print(f"  {k:<26} {sum(v)/len(v):.4f}")


if __name__ == "__main__":
    main()
