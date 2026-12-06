"""学習用 N-best を並列生成する（v4: ドメイン・難例バランス + 辞書全候補つき）。

現行版の問題点を直した版:

  1. 修正済みラティス（``train.lattice_v4.build_arcs``: 重複未知語弧の除去・
     ``unk_cost`` の二重計上なし・``MAX_SPAN_LEN=24``）で N-best を作る。
  2. 文頭 ``prior_wrong`` 偏重をやめ、wiki / websns の一般文と文頭難例を
     比率指定で混ぜる（既定 40% / 35% / 25%）。
  3. 各経路の ``base_cost``（``train.evaluate_v2.rank_paths`` と同一式
     ``sum(lm.conn(prev, surf) or arc.cost)``）と、出現スパンごとの
     **辞書 top-8 全候補**（``span_cands``）を保存する。
     これで学習側が「推論時と同じ辞書全候補 softmax」を再現できる。

評価 4 セット（+ legacy）と ``data/valid_v3.jsonl`` の読み・表記が一致する文は
**必ず除外**する。

  # 88k 文を 2 並列で生成（RAM 30GB 制限のため workers は 2 以下）
  python -m train.build_rerank_nbest --total 88000 --workers 2 --beam 20 \
      --out logs/retrain_v4/nbest_train.jsonl

``beam`` は既定 20。dev 300 文での gold 経路到達率は beam=16 で 99.0%、
beam=20/24/32 で 100%（このサンプルでは差なし）で、beam=32 は 2.2 倍遅い。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.evaluate_bigram import BigramLM  # noqa: E402
from train.train import load_lexicon  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVAL_PATHS = [
    "data/eval/wiki2000.jsonl",
    "data/eval/sns2000.jsonl",
    "data/eval/head_prior_wrong.jsonl",
    "data/eval/suru_amb.jsonl",
    "data/eval/wiki2000_legacy.jsonl",
    "data/eval/wiki_valid_legacy.jsonl",
]
VALID_PATH = "data/valid_v3.jsonl"
WIKI_PATH = "data/train_v3_wiki.jsonl"
SNS_PATH = "data/train_v3_websns.jsonl"


def norm_key(rec: Dict[str, Any]) -> str:
    return (rec.get("read") or "") + "\u0000" + "".join(w[1] for w in rec.get("words") or [])


def load_excluded(include_dev: bool = True) -> set:
    paths = EVAL_PATHS + ([VALID_PATH] if include_dev else [])
    used: set = set()
    for rel in paths:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    used.add(norm_key(json.loads(line)))
    return used


# ---------------------------------------------------------------------------
# ワーカープロセス
# ---------------------------------------------------------------------------

_W: Dict[str, Any] = {}


def _worker_init(
    lexicon: str, bigram: str, bigram_words: str,
    ndict: str, bigram_bin: str, excluded: set,
) -> None:
    if ndict and bigram_bin:
        lex = lattice_v4.NdictLexicon(
            os.path.join(HERE, ndict), lattice_v4.MAX_CANDIDATES
        )
        lm = lattice_v4.BinBigramLM(os.path.join(HERE, bigram_bin))
    else:
        lex = load_lexicon(os.path.join(HERE, lexicon), lattice_v4.MAX_CANDIDATES)
        lm = lattice_v4.TSVBigramLM(
            BigramLM(os.path.join(HERE, bigram), os.path.join(HERE, bigram_words))
        )
    _W.clear()
    _W.update(lex=lex, lm=lm, excluded=excluded)


def _prior_of(lex: Any, reading: str) -> Optional[str]:
    cands = lex.entries.get(reading) or []
    if len(cands) < 2:
        return None
    return cands[0].surface


def _scan_chunk(task: Tuple[str, int, int, int, int, int, float, int, int, int, int]) -> Dict[str, Any]:
    """1 つの行範囲を走査し、一般文と文頭難例を quota まで拾って N-best を作る。

    quota が十分たまったら走査を打ち切る（``max_lines`` は保険の上限）。
    """
    (rel, byte_start, byte_end, quota_general, quota_head,
     pick_every, seed, beam, want, delta, max_lines) = task
    # 難例の取りこぼし（gold が N-best に入らない・経路が 1 本以下）を埋めるための
    # 余裕だけを持たせる。以前は 2〜3 倍作ってから間引いていたため、最も重い
    # N-best 生成を無駄に 2〜3 倍回していた。
    general_need = max(quota_general * 115 // 100, quota_general + 8)
    head_need = max(quota_head * 115 // 100, quota_head + 4)
    path = os.path.join(HERE, rel)
    src = os.path.basename(rel).replace("train_v3_", "").replace(".jsonl", "")
    lex, lm, excluded = _W["lex"], _W["lm"], _W["excluded"]
    rng = random.Random(seed)

    general: List[Tuple[bool, dict]] = []  # (難例か, rec)
    head: List[dict] = []
    n_parse = 0
    with open(path, "rb") as f:
        f.seek(byte_start)
        if byte_start:
            f.readline()  # 途中の行（文字の途中で切れている可能性あり）を捨てる
        pos = f.tell()
        idx = 0
        while pos < byte_end:
            if max_lines and idx >= max_lines:
                break
            if len(general) >= general_need and len(head) >= head_need:
                break
            raw = f.readline()
            if not raw:
                break
            pos += len(raw)
            i = idx
            idx += 1
            if i % pick_every != 0:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            n_parse += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            words = rec.get("words") or []
            if len(words) < 2 or not rec.get("read"):
                continue
            if norm_key(rec) in excluded:
                continue
            rd0, gold0 = words[0]
            prior = _prior_of(lex, rd0)
            if prior is not None and prior != gold0:
                if len(head) < head_need:
                    head.append(rec)
                continue
            # 一般文: どこかの語で prior(=辞書 1 位) と正解が違うものを難例とみなす
            hard = False
            for rd, surf in words:
                p = _prior_of(lex, rd)
                if p is not None and p != surf:
                    hard = True
                    break
            general.append((hard, rec))

    # 一般文: 難例を優先しつつ quota まで
    hard_list = [r for h, r in general if h]
    easy_list = [r for h, r in general if not h]
    rng.shuffle(hard_list)
    rng.shuffle(easy_list)
    n_hard = min(len(hard_list), int(round(quota_general * 0.6)))
    picked = hard_list[:n_hard]
    need = quota_general - len(picked)
    if need > 0:
        picked += easy_list[:need]
    if len(picked) < quota_general:  # 足りなければ難例で埋める
        picked += hard_list[n_hard: n_hard + (quota_general - len(picked))]
    rng.shuffle(head)
    picked_head = head[:quota_head]

    rows: List[dict] = []
    stats = dict(general=0, head=0, no_gold=0, no_paths=0, lattice_small=0, n_parse=n_parse)
    for kind, recs in (("general", picked), ("head", picked_head)):
        for rec in recs:
            src_rec = rec.get("src") or src
            if src_rec == "sns":
                src_rec = "websns"
            out = _make_row(rec, lex, lm, src_rec, kind, beam, want, delta, stats)
            if out is not None:
                rows.append(out)
                stats[kind] += 1
    return {"rows": rows, "stats": stats}


def _src_bucket(src: str) -> str:
    """``src`` を間引き用の 2 バケット（wiki 系 / sns 系）に寄せる。

    コーパスのレコードは ``src`` に ``wiki`` / ``web`` / ``sns`` / ``websns`` のいずれかを持つ。
    間引きは「wiki 系 : sns 系」の比率だけを見たいので、名前の完全一致ではなく
    ``sns`` を含むかどうかで判定する（入力ファイル名に依存しない）。
    """
    return "sns" if "sns" in src else "wiki"


def _make_row(
    rec: dict, lex: Any, lm: Any, src: str, kind: str,
    beam: int, want: int, delta: float, stats: Dict[str, int],
) -> Optional[dict]:
    read = rec["read"]
    words = rec["words"]
    gold = "".join(w[1] for w in words)
    ctx = rec.get("ctx", "")

    n, arcs = lattice_v4.build_arcs(
        read, lex.spans(read), unk_cost=lex.unk_cost
    )
    paths = lattice_v4.beam_search(n, arcs, beam=beam, want=want, lm=lm, delta=delta)
    if not paths:
        stats["no_paths"] += 1
        return None
    gold_idx = None
    for i, p in enumerate(paths):
        if lattice_v4.path_surface(p) == gold:
            gold_idx = i
            break
    if gold_idx is None:
        stats["no_gold"] += 1
        return None
    if len(paths) < 2:
        stats["lattice_small"] += 1
        return None

    # 経路コスト（rank_paths と同一式）と出現スパン
    base_costs: List[float] = []
    use_delta = delta
    base_costs_gen: List[float] = []
    used_spans: Dict[Tuple[int, int], None] = {}
    for p in paths:
        c = 0.0
        cg = 0.0
        prev: Optional[str] = None
        for a in p:
            conn = lm.conn(prev, a.cand.surface, 0.0)
            c += a.cost if conn is None else conn
            conn_d = lm.conn(prev, a.cand.surface, use_delta)
            if conn_d is not None:
                cg += conn_d
            elif prev is not None:
                cg += a.cost + use_delta
            else:
                cg += a.cost
            prev = a.cand.surface
            used_spans[(a.start, a.end)] = None
        base_costs.append(round(c, 4))
        base_costs_gen.append(round(cg, 4))

    # 辞書 top-8 全候補（学習側の分母）。推論の `lattice_spans(arcs)` と同一。
    lat_spans = lattice_v4.lattice_spans(arcs)
    span_cands = []
    for (s, e) in sorted(used_spans):
        cands = lat_spans.get((s, e))
        if not cands:
            cands_lex = lex.entries.get(read[s:e]) or []
            names = [c.surface for c in cands_lex[: lattice_v4.MAX_CANDIDATES]]
            if not names:
                names = [read[s:e]]
            span_cands.append([s, e, names])
            continue
        span_cands.append(
            [s, e, [c.surface for c in cands[: lattice_v4.MAX_CANDIDATES]]]
        )
    span_cands.sort(key=lambda x: (x[0], x[1]))

    rd0, gold0 = words[0]
    prior = _prior_of(lex, rd0)
    return {
        "ctx": ctx,
        "read": read,
        "paths": [[[a.start, a.end, a.cand.surface] for a in p] for p in paths],
        "base_cost": base_costs,
        "base_cost_gen": base_costs_gen,
        "span_cands": span_cands,
        "gold": gold_idx,
        "head": {
            "reading": rd0,
            "gold": gold0,
            "prior": prior,
            "prior_wrong": bool(prior is not None and prior != gold0),
        },
        "src": src,
        "kind": kind,
    }


# ---------------------------------------------------------------------------
# 走査範囲の分割
# ---------------------------------------------------------------------------


def byte_ranges(path: str, n: int) -> List[Tuple[int, int]]:
    size = os.path.getsize(path)
    step = max(1, size // n)
    out = []
    for i in range(n):
        out.append((i * step, size if i == n - 1 else (i + 1) * step))
    return out


def build_dev(out_rel: str, n: int, lex: Any, lm: Any, excluded: set,
              beam: int, want: int, delta: float, seed: int = 0,
              valid_rel: str = VALID_PATH) -> int:
    """``data/valid_v3.jsonl``（または指定コーパス）から dev 用 N-best を作る（評価 4 セットとは重複しない）。"""
    path = os.path.join(HERE, valid_rel)
    stats: Dict[str, int] = dict(general=0, head=0, no_gold=0, no_paths=0, lattice_small=0)
    rows: List[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if len(rows) >= n:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if len(rec.get("words") or []) < 2 or not rec.get("read"):
                continue
            if norm_key(rec) in excluded:
                continue
            rd0, gold0 = rec["words"][0]
            prior = _prior_of(lex, rd0)
            kind = "head" if (prior is not None and prior != gold0) else "general"
            out = _make_row(rec, lex, lm, "valid", kind, beam, want, delta, stats)
            if out is not None:
                rows.append(out)
                stats[kind] += 1
    out_path = os.path.join(HERE, out_rel)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out_path}: {len(rows)} 文  stats={stats}", flush=True)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="学習用 N-best の並列生成（v4）")
    ap.add_argument("--lexicon", default="data/lexicon_v3_frozen.tsv")
    ap.add_argument("--bigram", default="data/bigram_v3.tsv")
    ap.add_argument("--bigram-words", default="data/bigram_words_v3.tsv")
    ap.add_argument("--ndict", default="", help="指定時は TSV の代わりに lexicon.ndict を使う")
    ap.add_argument("--bigram-bin", default="", help="指定時は TSV の代わりに bigram.bin を使う")
    ap.add_argument("--wiki-corpus", default=WIKI_PATH, help="wiki 用 JSONL")
    ap.add_argument("--sns-corpus", default=SNS_PATH, help="sns 用 JSONL")
    ap.add_argument("--valid", default=VALID_PATH, help="dev 用 JSONL")
    ap.add_argument("--out", default="logs/retrain_v4/nbest_train.jsonl")
    ap.add_argument("--total", type=int, default=88000, help="書き出す合計文数")
    ap.add_argument("--wiki-frac", type=float, default=0.40)
    ap.add_argument("--sns-frac", type=float, default=0.35)
    ap.add_argument("--head-frac", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=2,
                    help="プロセス数。RAM 30GB 制限のため 2 以下にする")
    ap.add_argument("--chunks-per-worker", type=int, default=3,
                    help="ワーカーあたりの分割数（走査範囲を細かくして quota を満たす）")
    ap.add_argument("--beam", type=int, default=20)
    ap.add_argument("--want", type=int, default=16)
    ap.add_argument("--delta", type=float, default=2.0)
    ap.add_argument("--pick-every", type=int, default=8,
                    help="行を何行おきに JSON 解析するか（走査コスト削減）")
    ap.add_argument("--max-scan-lines", type=int, default=1200000,
                    help="1 チャンクが走査する行数の上限（保険）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-out", default="", help="dev 用 N-best の出力先（valid_v3 から生成）")
    ap.add_argument("--dev-n", type=int, default=500)
    ap.add_argument("--dev-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    excluded = load_excluded(include_dev=not args.dev_out)
    print(f"excluded keys: {len(excluded)}", flush=True)

    if args.dev_out:
        excluded = load_excluded(include_dev=False)  # dev 自身は除外しない
        if args.ndict and args.bigram_bin:
            lex = lattice_v4.NdictLexicon(
                os.path.join(HERE, args.ndict), lattice_v4.MAX_CANDIDATES
            )
            lm = lattice_v4.BinBigramLM(os.path.join(HERE, args.bigram_bin))
        else:
            lex = load_lexicon(os.path.join(HERE, args.lexicon), lattice_v4.MAX_CANDIDATES)
            lm = lattice_v4.TSVBigramLM(BigramLM(
                os.path.join(HERE, args.bigram), os.path.join(HERE, args.bigram_words)))
        build_dev(args.dev_out, args.dev_n, lex, lm, excluded,
                  args.beam, args.want, args.delta, args.seed, valid_rel=args.valid)
        if args.dev_only:
            return

    n_wiki = int(round(args.total * args.wiki_frac))
    n_sns = int(round(args.total * args.sns_frac))
    n_head = args.total - n_wiki - n_sns
    print(f"target: total={args.total} wiki={n_wiki} sns={n_sns} head={n_head}", flush=True)

    tasks = []
    n_chunk = max(1, args.workers * args.chunks_per_worker)
    if False:
        pass
    else:
        sources = (
            (args.wiki_corpus, n_wiki, int(round(n_head * 0.5))),
            (args.sns_corpus, n_sns, n_head - int(round(n_head * 0.5))),
        )
    for rel, quota_general, quota_head in sources:
        for k, (b0, b1) in enumerate(byte_ranges(os.path.join(HERE, rel), n_chunk)):
            tasks.append((
                rel, b0, b1,
                (quota_general + n_chunk - 1) // n_chunk,
                (quota_head + n_chunk - 1) // n_chunk,
                args.pick_every, args.seed + k, args.beam, args.want, args.delta,
                args.max_scan_lines,
            ))

    rows: List[dict] = []
    stats: Dict[str, int] = {}
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(args.lexicon, args.bigram, args.bigram_words, args.ndict, args.bigram_bin, excluded),
    ) as pool:
        for done, res in enumerate(pool.map(_scan_chunk, tasks), 1):
            rows.extend(res["rows"])
            for k, v in res["stats"].items():
                stats[k] = stats.get(k, 0) + v
            print(
                f"  chunk {done}/{len(tasks)}: +{len(res['rows'])} 文 "
                f"(計 {len(rows)}) {time.time() - t0:.0f}s",
                flush=True,
            )

    # 目標数に揃える（種別ごとに均等に間引く）
    by_kind: Dict[str, List[dict]] = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
    want_by_kind = {"general": int(round(args.total * (args.wiki_frac + args.sns_frac))),
                    "head": n_head}
    keep: List[dict] = []
    rng = random.Random(args.seed)
    for kind, lst in by_kind.items():
        rng.shuffle(lst)
        by_src: Dict[str, List[dict]] = {}
        for r in lst:
            by_src.setdefault(_src_bucket(r["src"]), []).append(r)
        quota = want_by_kind.get(kind, len(lst))
        # wiki:websns の比率を保って間引く
        n_wiki_ = int(round(quota * (n_wiki / max(n_wiki + n_sns, 1))))
        n_sns_ = quota - n_wiki_
        for s, q in (("wiki", n_wiki_), ("sns", n_sns_)):
            part = by_src.get(s, [])
            rng.shuffle(part)
            keep.extend(part[:q])
    rng.shuffle(keep)

    os.makedirs(os.path.dirname(os.path.join(HERE, args.out)) or ".", exist_ok=True)
    out_path = os.path.join(HERE, args.out)
    n_head_rec = n_hard_gold = 0
    n_paths = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_head_rec += int(r["kind"] == "head")
            n_hard_gold += int(r["gold"] != 0)
            n_paths += len(r["paths"])
    size = os.path.getsize(out_path) / 1e6
    print(
        f"wrote {out_path}: {len(keep)} 文 ({size:.0f}MB) "
        f"head={n_head_rec} gold_not_rank1={n_hard_gold} "
        f"mean_paths={n_paths / max(len(keep), 1):.1f}",
        flush=True,
    )
    print(f"scan stats: {stats}", flush=True)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
