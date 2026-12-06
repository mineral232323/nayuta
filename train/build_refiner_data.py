"""Phase 2 Refiner 学習データ（1 段目アライメント + 局所スコア）を生成する。

1 段目 v4a（``lexicon.ndict`` + ``bigram.bin`` + ``scorer.onnx``）で入力文を変換し、
トップ 1 経路の各文節について ``docs/surface-refiner.md`` §4 のスキーマで JSONL に書き出す。

各行::

    {"ctx": ..., "read": ..., "gold": ..., "has_err": true,
     "segments": [{"rs", "re", "read", "pred", "cands", "s1_scores",
                   "pred_idx", "gold_idx", "is_err", "supervise_err", "supervise_cand"}]}

``s1_scores`` は隣接文節を固定した正確な Stage B 局所スコア（``-local_cost``、nat 単位）::

    local_cost(w, j) = conn(prev_surf, c_j) + conn(c_j, next_surf) - BETA * logp(w, c_j)

先頭文節は ``prev_surf = None``（BOS）、末尾文節は右接続項なし、``logp`` 未計算の候補は
``-6.0`` とする（1 段目本体の扱いと揃える）。

使い方:
    uv run python -m train.build_refiner_data \\
        --input data/train_corpus.jsonl \\
        --exclude-jsonl data/eval/wiki2000.jsonl,data/eval/sns2000.jsonl,data/eval/head_prior_wrong.jsonl,data/eval/suru_amb.jsonl \\
        --out logs/refiner/train_refiner.jsonl --limit 80000 --workers 4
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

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
from train.conv import Arc, Candidate  # noqa: E402
from train.evaluate_v2 import OnnxScorer, gold_info  # noqa: E402
from train.make_eval_set import load_excluded  # noqa: E402
from train.numeral import parse_japanese_numeral  # noqa: E402
from train.prep_data import crc32  # noqa: E402

# logp が未計算の候補に与える既定値（1 段目本体と同じ）
DEFAULT_LOGP = -6.0


# ---------------------------------------------------------------------------
# 正解との対応表
# ---------------------------------------------------------------------------


def gold_word_map(words: Sequence[Sequence[Any]]) -> Dict[Tuple[int, int], str]:
    """正解単語列から ``(読み開始, 読み終了) -> 正解表記`` を作る。"""
    out: Dict[Tuple[int, int], str] = {}
    pos = 0
    for rd, surf in words:
        end = pos + len(rd)
        out[(pos, end)] = str(surf)
        pos = end
    return out


def gold_joined_surface(
    words: Sequence[Sequence[Any]], rs: int, re: int
) -> str:
    """読み区間 ``[rs, re)`` に完全に収まる正解単語の表記を連結する。

    トップ 1 の分割が正解と違うとき（分割誤り）、その区間が「表記としては正しい」
    かどうかの判定に使う（設計書 §4 のアライメント規則 4）。
    """
    out: List[str] = []
    pos = 0
    for rd, surf in words:
        end = pos + len(rd)
        if pos >= rs and end <= re:
            out.append(str(surf))
        pos = end
    return "".join(out)


# ---------------------------------------------------------------------------
# 1 段目トップ 1 経路のアライメント + 局所スコア
# ---------------------------------------------------------------------------


def _span_candidates(
    lex: lattice_v4.NdictLexicon,
    span_read: str,
    pred: Candidate,
    max_candidates: int = MAX_CANDIDATES,
) -> Tuple[List[str], Dict[str, float]]:
    """辞書候補（コスト昇順・最大 ``max_candidates`` 件）に ``pred`` を必ず含める。

    Returns:
        ``(cands, cost_of)`` — ``cands`` は表記の並び、``cost_of`` は辞書単語コスト。
    """
    dict_cands = list(lex.candidates(span_read))[:max_candidates]
    surfaces = [c.surface for c in dict_cands]
    cost_of = {c.surface: float(c.cost) for c in dict_cands}
    parsed_num = parse_japanese_numeral(span_read) if len(span_read) >= 2 else None
    if parsed_num and parsed_num[1] and parsed_num[0] not in cost_of and len(surfaces) < max_candidates:
        surfaces.append(parsed_num[0])
        cost_of[parsed_num[0]] = 12.0
    if pred.surface not in cost_of:
        # 1 段目トップ 1 の表記が辞書上位に入っていない場合（未知語弧など）は末尾に足す
        cost_of[pred.surface] = float(pred.cost)
        if len(surfaces) >= max_candidates:
            surfaces = surfaces[: max_candidates - 1]
        surfaces.append(pred.surface)
    return surfaces, cost_of


def _conn_cost(
    lm: lattice_v4.BinBigramLM,
    prev_surf: Optional[str],
    cur_surf: str,
    cur_unigram: float,
) -> float:
    """``conn(prev, cur)``。``analyze_errors_v4.py`` と同じく、BOS（``prev=None``）や
    bigram 未登録時は後続語の unigram コスト（``cur_unigram``）にフォールバックする。"""
    v = lm.conn(prev_surf, cur_surf, 0.0)
    return cur_unigram if v is None else float(v)


def align_segments(
    ctx: str,
    read: str,
    path: Sequence[Arc],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    words: Optional[Sequence[Sequence[Any]]] = None,
    beta: float = BETA,
    max_candidates: int = MAX_CANDIDATES,
) -> List[Dict[str, Any]]:
    """1 段目トップ 1 経路の各文節を正解とアライメントし、``segments`` を作る。

    ``words``（正解単語列）を渡すと ``gold_idx`` / ``is_err`` / ``supervise_*`` まで
    埋める。評価時（``train/eval_surface_refiner.py``）も同じ関数を使う。
    """
    if not path:
        return []

    # 1) 各文節の候補列と辞書コスト
    spans: List[Dict[str, Any]] = []
    for a in path:
        span_read = read[a.start : a.end]
        surfaces, cost_of = _span_candidates(lex, span_read, a.cand, max_candidates)
        cand_objs = [Candidate(s, 0, float(cost_of.get(s, 0.0))) for s in surfaces]
        spans.append(
            {
                "rs": int(a.start),
                "re": int(a.end),
                "read": span_read,
                "pred": a.cand.surface,
                "cands": surfaces,
                "cost_of": cost_of,
                "cand_objs": cand_objs,
            }
        )

    # 2) 1 段目 SpanScorer の logP（文節ごとに候補全件を 1 回の forward で採点）
    req = [(s["rs"], s["re"], s["cand_objs"]) for s in spans]
    lps = scorer.span_logprobs(ctx, read, req)
    logp: List[Dict[str, float]] = []
    for s, lp in zip(spans, lps):
        arr = lp.tolist() if hasattr(lp, "tolist") else list(lp)
        logp.append({c.surface: float(arr[i]) for i, c in enumerate(s["cand_objs"])})

    # 3) 局所スコア s1_local(w, j) = -local_cost(w, j)
    gmap = gold_word_map(words) if words is not None else {}
    segments: List[Dict[str, Any]] = []
    for w, s in enumerate(spans):
        prev_surf = spans[w - 1]["pred"] if w > 0 else None
        next_surf = spans[w + 1]["pred"] if w + 1 < len(spans) else None
        next_cost_of = spans[w + 1]["cost_of"] if w + 1 < len(spans) else {}
        scores: List[float] = []
        for surface in s["cands"]:
            unigram = float(s["cost_of"].get(surface, 0.0))
            local = _conn_cost(lm, prev_surf, surface, unigram)
            if next_surf is not None:
                local += _conn_cost(
                    lm, surface, next_surf, float(next_cost_of.get(next_surf, 0.0))
                )
            local -= beta * float(logp[w].get(surface, DEFAULT_LOGP))
            scores.append(-local)

        pred_idx = s["cands"].index(s["pred"]) if s["pred"] in s["cands"] else -1
        seg: Dict[str, Any] = {
            "rs": s["rs"],
            "re": s["re"],
            "read": s["read"],
            "pred": s["pred"],
            "cands": s["cands"],
            "s1_scores": [round(float(x), 5) for x in scores],
            "pred_idx": int(pred_idx),
            "gold_idx": -1,
            "is_err": 0,
            "supervise_err": True,
            "supervise_cand": False,
        }

        if words is not None:
            key = (s["rs"], s["re"])
            if key in gmap:
                gold_surf = gmap[key]
                if gold_surf in s["cands"]:
                    seg["gold_idx"] = int(s["cands"].index(gold_surf))
                    seg["is_err"] = int(s["pred"] != gold_surf)
                    seg["supervise_err"] = True
                    seg["supervise_cand"] = True
                else:
                    # 辞書天井外（正解表記が候補に無い）。誤り検出だけを学習する
                    seg["gold_idx"] = -1
                    seg["is_err"] = 1
                    seg["supervise_err"] = True
                    seg["supervise_cand"] = False
            else:
                # 分割誤り。結合表記が一致するなら harmless な分割差として扱う
                joined = gold_joined_surface(words, s["rs"], s["re"])
                seg["is_err"] = 0 if joined == s["pred"] else 1
                seg["supervise_err"] = True
                seg["supervise_cand"] = False
        segments.append(seg)
    return segments


# ---------------------------------------------------------------------------
# マルチプロセス・データ生成
# ---------------------------------------------------------------------------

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


def _process_chunk(
    chunk: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    assert _W_LEX is not None and _W_LM is not None and _W_SCORER is not None
    hard_keep = float(_W_CFG["hard_keep"])
    easy_keep = float(_W_CFG["easy_keep"])
    rng = random.Random(int(_W_CFG["seed"]) + (crc32(chunk[0]["read"]) if chunk else 0))

    out: List[Dict[str, Any]] = []
    st = {
        "total": 0,
        "skipped_empty": 0,
        "kept_hard": 0,
        "kept_easy": 0,
        "skipped_sample": 0,
        "segments": 0,
        "err_segments": 0,
        "supervise_cand": 0,
    }
    for rec in chunk:
        st["total"] += 1
        ctx = rec.get("ctx", "")
        read, gold, _ = gold_info(rec)
        if not read or not gold:
            st["skipped_empty"] += 1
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
        if not dedup:
            st["skipped_empty"] += 1
            continue

        top1_surf, _cost, top1_path = dedup[0]
        segments = align_segments(
            ctx,
            read,
            top1_path,
            _W_LEX,
            _W_LM,
            _W_SCORER,
            words=rec.get("words") or None,
            beta=float(_W_CFG["beta"]),
        )
        if not segments:
            st["skipped_empty"] += 1
            continue

        has_err = any(int(s["is_err"]) for s in segments) or (top1_surf != gold)
        # 誤り文は hard_keep で全保持、全スパン正解の文は easy_keep で間引く
        keep_p = hard_keep if has_err else easy_keep
        if keep_p < 1.0 and rng.random() > keep_p:
            st["skipped_sample"] += 1
            continue

        st["kept_hard" if has_err else "kept_easy"] += 1
        st["segments"] += len(segments)
        st["err_segments"] += sum(int(s["is_err"]) for s in segments)
        st["supervise_cand"] += sum(1 for s in segments if s["supervise_cand"])
        out.append(
            {
                "ctx": ctx,
                "read": read,
                "gold": gold,
                "has_err": bool(has_err),
                "segments": segments,
            }
        )
    return out, st


def iter_input_records(
    paths: Sequence[str],
    excluded: Set[int],
    limit: int,
) -> List[Dict[str, Any]]:
    """入力 JSONL（glob 可）から ``words`` を持つ行を読む（評価セットは CRC32 で除外）。"""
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
                    gold = "".join(str(w[1]) for w in words)
                    read = rec.get("read") or "".join(str(w[0]) for w in words)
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
    ap = argparse.ArgumentParser(description="Phase 2 Refiner 用の学習データ生成")
    ap.add_argument("--input", required=True, help="入力 jsonl（カンマ区切り・glob 可）")
    ap.add_argument(
        "--exclude-jsonl",
        default="",
        help="重複除外する評価 jsonl（カンマ区切り。空文字なら除外なし）",
    )
    ap.add_argument("--out", required=True, help="出力 jsonl パス")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--limit", type=int, default=0, help="読み込む入力文数上限（0=全件）")
    ap.add_argument("--beam", type=int, default=BEAM)
    ap.add_argument("--want", type=int, default=WANT)
    ap.add_argument("--delta", type=float, default=GEN_DELTA)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--hard-keep", type=float, default=1.0, help="1段目誤り文の保持率")
    ap.add_argument("--easy-keep", type=float, default=0.5, help="1段目正解文の保持率")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    excluded = load_excluded(
        [p.strip() for p in args.exclude_jsonl.split(",") if p.strip()]
    )
    inputs = [p.strip() for p in args.input.split(",") if p.strip()]
    rows = iter_input_records(inputs, excluded, args.limit)
    print(f"loaded {len(rows)} input sentences (excluded={len(excluded)})", flush=True)
    if not rows:
        raise SystemExit("入力文が 0 件です")

    cfg = {
        "beam": args.beam,
        "want": args.want,
        "delta": args.delta,
        "beta": args.beta,
        "hard_keep": args.hard_keep,
        "easy_keep": args.easy_keep,
        "threads": args.threads,
        "seed": args.seed,
    }
    chunks = [rows[i : i + args.chunk_size] for i in range(0, len(rows), args.chunk_size)]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # 中断時に壊れたファイルを残さないよう .tmp に書き、完了後に os.replace で確定する
    tmp_out = args.out + ".tmp"
    totals: Dict[str, int] = {}
    written = 0
    t0 = time.time()

    def _write(recs: Sequence[Dict[str, Any]], fout: Any) -> int:
        for r in recs:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        return len(recs)

    try:
        with open(tmp_out, "w", encoding="utf-8") as fout:
            if args.workers <= 1:
                _init_worker(args.lexicon, args.bigram, args.onnx, args.vocab, cfg)
                for ci, ch in enumerate(chunks, 1):
                    recs, st = _process_chunk(ch)
                    written += _write(recs, fout)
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
                        written += _write(recs, fout)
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
