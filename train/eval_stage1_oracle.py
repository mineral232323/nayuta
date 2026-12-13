"""Stage 1（1 段目ラティス採点）のボトルネック診断と理論上限の測定。

Dual-Encoder 文脈付きラティス採点（`train/context_lattice_scorer.py`）を入れる前に、
**いま何が落ちているのか**を数字で固定しておくための診断スクリプト。測るもの:

1. 現行 Stage 1 の精度（端末 `LatticeConverter` と同じ式）
   `lexicon.ndict` + `bigram.bin` + `scorer.onnx`, beam=32, want=48, delta=1.0, beta=0.5。
   `bigram` のみ（BERT なし）も並べる。
2. 表記重複除去後の N-best 上限 `oracle@4` / `@8` / `@16` / `@48`
   （`train/eval_ajimee.py` / `train/analyze_errors_v4.py` と同じ重複除去）。
3. **ラティス天井**（統計的 pruning を外した理論上限）
   - `data/eval/*.jsonl` は正解 `words` があるので `gold_path_in_lattice` と
     `by_start` 上での厳密 DAG 到達性（正解文字列の連結一致）を両方見る
   - AJIMEE `raw` は `expected_output` の文字列だけなので、`by_start` 上で
     `(0 -> n)` を結ぶ弧の表記連結が参照文字列に一致するかを厳密 DP で判定する
   - 辞書弧のみ / 辞書弧 + 1 文字 `unk` 弧の 2 通りを出し、
     「語彙外（OOV）」と「ビームで落ちた（pruning）」を切り分ける

AJIMEE は 3 通りで測る（表記差と真の OOV を切り分けるため）:

- ``ajimee_raw``: `expected_output` との完全一致（従来どおり。後方比較のため不変）
- ``ajimee_raw_nfkc``: 同じ Stage 1 の raw 出力を `unicodedata.normalize("NFKC", ref)`
  と比較する。全角括弧・全角英数・半角カナの差（表記差）はここで吸収され、
  辞書に本当に無い語（真の OOV）だけが ``out_of_lattice`` に残る
- ``ajimee_punct``: `train/eval_ajimee.py` の ``mode=punct`` と同じ句読点分割と
  左文脈の引き継ぎで Stage 1 / bigram を測る（精度・CER）

使い方:
    .venv/bin/python -m train.eval_stage1_oracle --out-json logs/stage1_oracle_baseline.json

注意: `uv run python` は CUDA 版 torch を CPU 版で上書きするため使わない。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.analyze_errors_v4 import (  # noqa: E402
    BEAM,
    BETA,
    EVAL_SETS,
    GEN_DELTA,
    MAX_CANDIDATES,
    MAX_SPAN_LEN,
    WANT,
    dedup_scored_paths,
    stage1_convert_with_costs,
)
from train.conv import Arc, kata2hira, normalize  # noqa: E402
from train.evaluate_bigram import beam_search_bigram  # noqa: E402
from train.evaluate_v2 import (  # noqa: E402
    OnnxScorer,
    gold_info,
    gold_path_in_lattice,
    load_rows,
    path_surface,
)

ORACLE_KS: Tuple[int, ...] = (4, 8, 16, 48)
#: 1 文のボトルネック分類（`nbest` の順位 → ラティス到達性の順に決まる）
BREAKDOWN_KEYS: Tuple[str, ...] = (
    "top1_ok",
    "oracle@4",
    "oracle@8",
    "oracle@16",
    "oracle@48",
    "lattice_reachable_pruned",
    "out_of_lattice",
)
DEFAULT_AJIMEE = ".cache/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json"


# ---------------------------------------------------------------------------
# ラティス DAG の厳密到達性
# ---------------------------------------------------------------------------


def is_unk_arc(arc: Arc) -> bool:
    """`build_arcs` が足した 1 文字未知語弧か（辞書弧は `count=0` で作られる）。"""
    return int(arc.cand.count) == 1


def reachable_in_dag(
    n: int,
    by_start: Dict[int, List[Arc]],
    target: str,
    *,
    allow_unk: bool = True,
) -> bool:
    """`by_start` 上で `0 -> n` を結ぶ弧の表記連結が `target` に一致するか。

    読み位置 `i` と参照文字列位置 `p` の同時状態 `(i, p)` を進める厳密 DP。
    弧の表記が参照文字列の該当区間と完全一致するときだけ遷移するので、
    「正解の区切りが辞書に無い」ケースも正しく落ちる（統計的 pruning は無関係）。

    `allow_unk=False` では 1 文字未知語弧を使わない（= 辞書だけで到達できるか）。
    """
    if n <= 0:
        return target == ""
    reach: List[set] = [set() for _ in range(n + 1)]
    reach[0].add(0)
    L = len(target)
    for i in range(n):
        ps = reach[i]
        if not ps:
            continue
        for a in by_start.get(i, ()):
            if not allow_unk and is_unk_arc(a):
                continue
            surf = a.cand.surface
            ls = len(surf)
            if ls == 0:
                continue
            j = a.end
            dest = reach[j]
            for p in ps:
                if target[p : p + ls] == surf:
                    dest.add(p + ls)
    return L in reach[n]


def reachable_any(
    n: int, by_start: Dict[int, List[Arc]], targets: Iterable[str], *, allow_unk: bool = True
) -> bool:
    """参照文字列のどれか 1 つでも `0 -> n` で作れるか。"""
    return any(reachable_in_dag(n, by_start, t, allow_unk=allow_unk) for t in targets)


# ---------------------------------------------------------------------------
# 1 文の診断
# ---------------------------------------------------------------------------


def _category(rank: Optional[int], lattice_ok: bool) -> str:
    """N-best 順位とラティス到達性から 1 文のボトルネック分類を返す。"""
    if rank == 0:
        return "top1_ok"
    if rank is not None:
        if rank < 4:
            return "oracle@4"
        if rank < 8:
            return "oracle@8"
        if rank < 16:
            return "oracle@16"
        return "oracle@48"
    if lattice_ok:
        return "lattice_reachable_pruned"
    return "out_of_lattice"


def diagnose_sentence(
    ctx: str,
    read: str,
    refs: Sequence[str],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beam: int = BEAM,
    want: int = WANT,
    delta: float = GEN_DELTA,
    beta: float = BETA,
) -> Dict[str, Any]:
    """1 文を Stage 1 で変換し、N-best 順位・bigram 結果・ラティス到達性を返す。"""
    n, by_start = lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=min(lex.max_len, MAX_SPAN_LEN),
        max_candidates=MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )
    raw_paths = beam_search_bigram(
        n, by_start, beam=beam, want=want, lm=lm, delta=delta
    )
    bigram_surf = path_surface(raw_paths[0]) if raw_paths else ""
    bigram_rank: Optional[int] = None
    for idx, p in enumerate(raw_paths):
        if path_surface(p) in refs:
            bigram_rank = idx
            break

    scored, all_spans = stage1_convert_with_costs(
        ctx, read, lex, lm, scorer, beam=beam, want=want, delta=delta, beta=beta
    )
    nbest = dedup_scored_paths(scored)  # [(表記, コスト, 経路)]
    surfaces = [s for s, _c, _p in nbest]
    rank: Optional[int] = next(
        (i for i, s in enumerate(surfaces) if s in refs), None
    )

    # ラティス天井: 厳密 DAG 到達性（辞書+unk / 辞書のみ）と構造的な候補リスト
    lattice_ok_dag = reachable_any(n, by_start, refs, allow_unk=True)
    lattice_ok_dict = reachable_any(n, by_start, refs, allow_unk=False)

    return {
        "n": n,
        "by_start": by_start,
        "all_spans": all_spans,
        "bigram": bigram_surf,
        "bigram_rank": bigram_rank,
        "stage1_rank": rank,
        "nbest": surfaces,
        "nbest_costs": [round(float(c), 4) for _s, c, _p in nbest[:8]],
        "category": _category(rank, lattice_ok_dag),
        "lattice_reachable_dag": bool(lattice_ok_dag),
        "lattice_reachable_dict_only": bool(lattice_ok_dict),
    }


# ---------------------------------------------------------------------------
# AJIMEE（raw）評価
# ---------------------------------------------------------------------------


def evaluate_ajimee(
    items: Sequence[Dict[str, Any]],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beam: int,
    want: int,
    delta: float,
    beta: float,
    max_examples: int,
) -> Dict[str, Any]:
    """AJIMEE-Bench を `mode=raw` で評価する（`eval_ajimee.py` と同じ入力処理）。"""
    t0 = time.time()
    counts: Dict[str, int] = {}
    examples: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    n_bigram_ok = 0
    n_bigram_oracle = 0

    for item in items:
        read = kata2hira(normalize(str(item["input"])))
        refs = [str(x) for x in item["expected_output"]]
        diag = diagnose_sentence(
            str(item.get("context_text") or ""),
            read,
            refs,
            lex,
            lm,
            scorer,
            beam=beam,
            want=want,
            delta=delta,
            beta=beta,
        )
        cat = diag["category"]
        counts[cat] = counts.get(cat, 0) + 1
        if diag["bigram_rank"] == 0:
            n_bigram_ok += 1
        if diag["bigram_rank"] is not None:
            n_bigram_oracle += 1

        rec = {
            "index": item.get("index"),
            "input": item["input"],
            "read": read,
            "refs": refs,
            "top1": diag["nbest"][0] if diag["nbest"] else diag["bigram"],
            "stage1_rank": diag["stage1_rank"],
            "bigram_rank": diag["bigram_rank"],
            "category": cat,
            "lattice_reachable_dag": diag["lattice_reachable_dag"],
            "lattice_reachable_dict_only": diag["lattice_reachable_dict_only"],
            "nbest_top8": diag["nbest"][:8],
        }
        records.append(rec)

        if cat == "lattice_reachable_pruned" and len(examples) < max_examples:
            examples.append(
                {
                    "read": read,
                    "refs": refs,
                    "top1": rec["top1"],
                    "nbest_top8": rec["nbest_top8"],
                    "read_len": len(read),
                    "has_ctx": bool(item.get("context_text")),
                }
            )

    total = max(len(items), 1)

    def rate(k: str) -> float:
        return round(counts.get(k, 0) / total, 4)

    oracle_k: Dict[str, float] = {}
    for k in ORACLE_KS:
        hit = 0
        for rec in records:
            r = rec["stage1_rank"]
            if r is not None and r < k:
                hit += 1
        oracle_k[f"oracle@{k}"] = round(hit / total, 4)

    return {
        "dataset": "ajimee_raw",
        "num_sentences": len(items),
        "elapsed_sec": round(time.time() - t0, 2),
        "bigram_top1": round(n_bigram_ok / total, 4),
        "bigram_oracle": round(n_bigram_oracle / total, 4),
        "stage1_top1": rate("top1_ok"),
        **oracle_k,
        "breakdown": {
            "top1_ok": counts.get("top1_ok", 0),
            "oracle@4": counts.get("oracle@4", 0),
            "oracle@8": counts.get("oracle@8", 0),
            "oracle@16": counts.get("oracle@16", 0),
            "oracle@48": counts.get("oracle@48", 0),
            "lattice_reachable_pruned": counts.get("lattice_reachable_pruned", 0),
            "out_of_lattice": counts.get("out_of_lattice", 0),
        },
        # `breakdown` と同じ並びの率（レポートを読むとき用）
        "rates": {key: rate(key) for key in BREAKDOWN_KEYS},
        "lattice_ceiling": {
            "dag_dict_plus_unk": round(
                sum(1 for r in records if r["lattice_reachable_dag"]) / total, 4
            ),
            "dag_dict_only": round(
                sum(1 for r in records if r["lattice_reachable_dict_only"]) / total, 4
            ),
            "n_pruned": counts.get("lattice_reachable_pruned", 0),
            "n_out_of_lattice": counts.get("out_of_lattice", 0),
        },
        "examples_pruned": examples,
        "records": records,
    }


# ---------------------------------------------------------------------------
# AJIMEE（NFKC 参照）評価
# ---------------------------------------------------------------------------


def _nfkc(s: str) -> str:
    """NFKC 正規化。全角括弧・全角英数・半角カナの表記差を吸収する。"""
    return unicodedata.normalize("NFKC", s)


def _dedup(seq: Iterable[str]) -> List[str]:
    """順序を保って重複を落とす（NFKC 後に同値になる参照を 1 つにまとめる）。"""
    out: List[str] = []
    seen: set = set()
    for x in seq:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def evaluate_ajimee_nfkc(
    items: Sequence[Dict[str, Any]],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beam: int,
    want: int,
    delta: float,
    beta: float,
    max_examples: int,
) -> Dict[str, Any]:
    """AJIMEE を NFKC 正規化した参照で評価する（表記差と辞書 OOV の切り分け）。

    Stage 1 の raw 出力は `evaluate_ajimee` とまったく同じ（変換器は変えない）。
    比較だけ `unicodedata.normalize("NFKC", ref)` に対して行うので、全角括弧
    （`（` vs `(`）・全角英数・半角カナの差は一致に吸収され、辞書に本当に無い語
    （真の OOV）だけが `out_of_lattice` に残る。
    """
    t0 = time.time()
    counts: Dict[str, int] = {}
    examples: List[Dict[str, Any]] = []
    examples_oov: List[Dict[str, Any]] = []
    records: List[Dict[str, Any]] = []
    n_nfkc_changed = 0

    for item in items:
        read = kata2hira(normalize(str(item["input"])))
        refs = [str(x) for x in item["expected_output"]]
        nfkc_refs = _dedup(_nfkc(r) for r in refs)
        if nfkc_refs != refs:
            n_nfkc_changed += 1
        ref_set = set(nfkc_refs)
        diag = diagnose_sentence(
            str(item.get("context_text") or ""),
            read,
            nfkc_refs,
            lex,
            lm,
            scorer,
            beam=beam,
            want=want,
            delta=delta,
            beta=beta,
        )
        nbest = diag["nbest"]
        rank: Optional[int] = next(
            (i for i, s in enumerate(nbest) if _nfkc(s) in ref_set), None
        )
        lattice_dag = bool(diag["lattice_reachable_dag"])
        cat = _category(rank, lattice_dag)
        counts[cat] = counts.get(cat, 0) + 1

        rec = {
            "index": item.get("index"),
            "input": item["input"],
            "read": read,
            "refs": refs,
            "refs_nfkc": nfkc_refs,
            "top1": nbest[0] if nbest else diag["bigram"],
            "stage1_rank": rank,
            "category": cat,
            "lattice_reachable_dag": lattice_dag,
            "lattice_reachable_dict_only": bool(diag["lattice_reachable_dict_only"]),
            "nbest_top8": nbest[:8],
        }
        records.append(rec)

        if cat == "lattice_reachable_pruned" and len(examples) < max_examples:
            examples.append(
                {
                    "read": read,
                    "refs": nfkc_refs,
                    "top1": rec["top1"],
                    "nbest_top8": rec["nbest_top8"],
                    "read_len": len(read),
                    "has_ctx": bool(item.get("context_text")),
                }
            )
        if cat == "out_of_lattice" and len(examples_oov) < max_examples:
            examples_oov.append(
                {
                    "read": read,
                    "refs": nfkc_refs,
                    "refs_raw": refs,
                    "nfkc_changed": nfkc_refs != refs,
                    "top1": rec["top1"],
                    "nbest_top8": rec["nbest_top8"],
                }
            )

    total = max(len(items), 1)

    def rate(k: str) -> float:
        return round(counts.get(k, 0) / total, 4)

    oracle_k: Dict[str, float] = {}
    for k in ORACLE_KS:
        hit = sum(1 for r in records if r["stage1_rank"] is not None and r["stage1_rank"] < k)
        oracle_k[f"oracle@{k}"] = round(hit / total, 4)

    return {
        "dataset": "ajimee_raw_nfkc",
        "num_sentences": len(items),
        "elapsed_sec": round(time.time() - t0, 2),
        "normalization": "NFKC (references only; Stage 1 outputs untouched)",
        "n_refs_nfkc_changed": n_nfkc_changed,
        "stage1_top1": rate("top1_ok"),
        **oracle_k,
        "breakdown": {
            "top1_ok": counts.get("top1_ok", 0),
            "oracle@4": counts.get("oracle@4", 0),
            "oracle@8": counts.get("oracle@8", 0),
            "oracle@16": counts.get("oracle@16", 0),
            "oracle@48": counts.get("oracle@48", 0),
            "lattice_reachable_pruned": counts.get("lattice_reachable_pruned", 0),
            "out_of_lattice": counts.get("out_of_lattice", 0),
        },
        "rates": {key: rate(key) for key in BREAKDOWN_KEYS},
        "lattice_ceiling": {
            "dag_dict_plus_unk": round(
                sum(1 for r in records if r["lattice_reachable_dag"]) / total, 4
            ),
            "dag_dict_only": round(
                sum(1 for r in records if r["lattice_reachable_dict_only"]) / total, 4
            ),
            "n_pruned": counts.get("lattice_reachable_pruned", 0),
            "n_out_of_lattice": counts.get("out_of_lattice", 0),
        },
        "examples_pruned": examples,
        "examples_oov": examples_oov,
        "records": records,
    }


# ---------------------------------------------------------------------------
# AJIMEE（punct モード）評価
# ---------------------------------------------------------------------------


def _convert_span_stage1(
    ctx: str,
    raw_kana: str,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beta: float,
) -> Tuple[str, str]:
    """1 区間を bigram と Stage 1 で変換し、`(bigram, stage1)` を返す。

    `train/eval_ajimee.py` の `convert_span` から Refiner（2 段目）だけを外した
    もの。区間の分割・左文脈の扱いを揃えるために同じ設定（beam/want/delta）を使う。
    """
    read = kata2hira(normalize(raw_kana))
    if not read:
        return "", ""
    n, by_start = lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=min(lex.max_len, MAX_SPAN_LEN),
        max_candidates=MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )
    raw_paths = beam_search_bigram(
        n, by_start, beam=BEAM, want=WANT, lm=lm, delta=GEN_DELTA
    )
    bigram_surf = path_surface(raw_paths[0]) if raw_paths else read
    scored, _ = stage1_convert_with_costs(
        ctx, read, lex, lm, scorer, beam=BEAM, want=WANT, delta=GEN_DELTA, beta=beta
    )
    dedup = dedup_scored_paths(scored)
    stage1_surf = dedup[0][0] if dedup else bigram_surf
    return bigram_surf, stage1_surf


def evaluate_ajimee_punct(
    items: Sequence[Dict[str, Any]],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beta: float,
    max_examples: int,
) -> Dict[str, Any]:
    """AJIMEE を `mode=punct`（句読点分割 + 左文脈引き継ぎ）で評価する。

    分割規則と左文脈の積み上げは `train/eval_ajimee.py` の `PUNCT_RE` /
    `_split_chunks` と同じものを使い、各モデルの出力自身を次の左文脈に積む。
    ここでは 2 段目 Refiner を外した Stage 1 / bigram だけを測る。
    """
    from train.eval_ajimee import PUNCT_RE, _split_chunks, calc_min_cer  # 遅延 import

    t0 = time.time()
    records: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []
    ed_sum = {"bigram": 0, "stage1": 0}
    ref_sum = {"bigram": 0, "stage1": 0}
    n_ok = {"bigram": 0, "stage1": 0}
    cer_sum = {"bigram": 0.0, "stage1": 0.0}

    for item in items:
        refs = [str(x) for x in item["expected_output"]]
        ctx = {"bigram": str(item.get("context_text") or ""),
               "stage1": str(item.get("context_text") or "")}
        out = {"bigram": [], "stage1": []}
        for is_conv, text in _split_chunks(item, "punct"):
            if not is_conv:
                for key in ("bigram", "stage1"):
                    out[key].append(text)
                    ctx[key] += text
                continue
            bi, s1 = _convert_span_stage1(ctx["stage1"], text, lex, lm, scorer, beta=beta)
            out["bigram"].append(bi)
            out["stage1"].append(s1)
            ctx["bigram"] += bi
            ctx["stage1"] += s1

        rec: Dict[str, Any] = {
            "index": item.get("index"),
            "input": item["input"],
            "refs": refs,
        }
        for key in ("bigram", "stage1"):
            hyp = "".join(out[key])
            cer, ed, rlen = calc_min_cer(refs, hyp)
            rec[key] = hyp
            rec[f"{key}_ok"] = hyp in refs
            rec[f"{key}_cer"] = round(cer, 4)
            n_ok[key] += int(hyp in refs)
            cer_sum[key] += cer
            ed_sum[key] += ed
            ref_sum[key] += rlen
        records.append(rec)
        if not rec["stage1_ok"] and len(examples) < max_examples:
            examples.append(
                {
                    "read": kata2hira(normalize(str(item["input"]))),
                    "refs": refs,
                    "stage1": rec["stage1"],
                    "bigram": rec["bigram"],
                }
            )

    total = max(len(items), 1)

    def _agg(key: str) -> Dict[str, float]:
        return {
            "acc1": round(n_ok[key] / total, 4),
            "mean_min_cer": round(cer_sum[key] / total, 4),
            "micro_cer": round(ed_sum[key] / max(ref_sum[key], 1), 4),
        }

    return {
        "dataset": "ajimee_punct",
        "num_sentences": len(items),
        "elapsed_sec": round(time.time() - t0, 2),
        "chunking": PUNCT_RE.pattern,
        "bigram_top1": round(n_ok["bigram"] / total, 4),
        "stage1_top1": round(n_ok["stage1"] / total, 4),
        "mean_min_cer": round(cer_sum["stage1"] / total, 4),
        "micro_cer": round(ed_sum["stage1"] / max(ref_sum["stage1"], 1), 4),
        "models": {"bigram": _agg("bigram"), "stage1": _agg("stage1")},
        "examples": examples,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Nayuta 評価セット（`words` 付き）
# ---------------------------------------------------------------------------


def evaluate_nayuta_set(
    name: str,
    rows: Sequence[Dict[str, Any]],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    scorer: OnnxScorer,
    *,
    beam: int,
    want: int,
    delta: float,
    beta: float,
    max_examples: int,
) -> Dict[str, Any]:
    """`words` 付き評価セット（wiki2000 など）を診断する。"""
    t0 = time.time()
    counts: Dict[str, int] = {}
    examples: List[Dict[str, Any]] = []
    n_span_ok = 0
    n_dag_ok = 0
    n_dag_dict_ok = 0
    ranks: List[Optional[int]] = []

    for rec_row in rows:
        ctx = rec_row.get("ctx", "")
        read, gold, _gold_b = gold_info(rec_row)
        refs = [gold]
        diag = diagnose_sentence(
            ctx, read, refs, lex, lm, scorer, beam=beam, want=want, delta=delta, beta=beta
        )
        cat = diag["category"]
        counts[cat] = counts.get(cat, 0) + 1
        ranks.append(diag["stage1_rank"])
        span_ok = gold_path_in_lattice(
            diag["all_spans"], [tuple(w) for w in rec_row["words"]]
        )
        n_span_ok += int(bool(span_ok))
        n_dag_ok += int(diag["lattice_reachable_dag"])
        n_dag_dict_ok += int(diag["lattice_reachable_dict_only"])

        if cat == "lattice_reachable_pruned" and len(examples) < max_examples:
            examples.append(
                {
                    "read": read,
                    "gold": gold,
                    "top1": diag["nbest"][0] if diag["nbest"] else diag["bigram"],
                    "nbest_top8": diag["nbest"][:8],
                    "gold_words": [list(w) for w in rec_row["words"]],
                    "ctx": ctx,
                }
            )

    total = max(len(rows), 1)
    oracle_k: Dict[str, float] = {}
    for k in ORACLE_KS:
        oracle_k[f"oracle@{k}"] = round(
            sum(1 for r in ranks if r is not None and r < k) / total, 4
        )

    return {
        "dataset": name,
        "num_sentences": len(rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "stage1_top1": round(counts.get("top1_ok", 0) / total, 4),
        **oracle_k,
        "breakdown": {
            "top1_ok": counts.get("top1_ok", 0),
            "oracle@4": counts.get("oracle@4", 0),
            "oracle@8": counts.get("oracle@8", 0),
            "oracle@16": counts.get("oracle@16", 0),
            "oracle@48": counts.get("oracle@48", 0),
            "lattice_reachable_pruned": counts.get("lattice_reachable_pruned", 0),
            "out_of_lattice": counts.get("out_of_lattice", 0),
        },
        "rates": {
            key: round(counts.get(key, 0) / total, 4) for key in BREAKDOWN_KEYS
        },
        "lattice_ceiling": {
            "gold_path_in_lattice": round(n_span_ok / total, 4),
            "dag_dict_plus_unk": round(n_dag_ok / total, 4),
            "dag_dict_only": round(n_dag_dict_ok / total, 4),
            "n_pruned": counts.get("lattice_reachable_pruned", 0),
            "n_out_of_lattice": counts.get("out_of_lattice", 0),
        },
        "examples_pruned": examples,
    }


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------


def _fmt_set(label: str, res: Dict[str, Any]) -> str:
    bd = res["breakdown"]
    lat = res["lattice_ceiling"]
    lines = [
        f"\n=== {label} (n={res['num_sentences']}, {res['elapsed_sec']}s) ===",
        f"  Stage1 top1        : {res['stage1_top1'] * 100:6.2f}%",
        f"  oracle@4 / @8      : {res['oracle@4'] * 100:6.2f}% / {res['oracle@8'] * 100:6.2f}%",
        f"  oracle@16 / @48    : {res['oracle@16'] * 100:6.2f}% / {res['oracle@48'] * 100:6.2f}%",
        f"  ラティス天井 (辞書+unk): {lat['dag_dict_plus_unk'] * 100:6.2f}%"
        f"   （辞書のみ: {lat['dag_dict_only'] * 100:6.2f}%）",
        f"  N-best 落ち (pruned): {lat['n_pruned']:4d} 件",
        f"  ラティス外 (OOV)    : {lat['n_out_of_lattice']:4d} 件",
    ]
    if "gold_path_in_lattice" in lat:
        lines.append(f"  gold_path_in_lattice: {lat['gold_path_in_lattice'] * 100:6.2f}%")
    if "bigram_top1" in res and "bigram_oracle" in res:
        lines.append(
            f"  bigram top1 / oracle: {res['bigram_top1'] * 100:6.2f}% /"
            f" {res['bigram_oracle'] * 100:6.2f}%"
        )
    if "n_refs_nfkc_changed" in res:
        lines.append(
            f"  NFKC で参照が変化した文: {res['n_refs_nfkc_changed']} 件"
            f"（表記差として吸収）"
        )
    return "\n".join(lines)


def _fmt_punct(res: Dict[str, Any]) -> str:
    """`ajimee_punct` の集計を表示する（精度と CER）。"""
    s1 = res["models"]["stage1"]
    bi = res["models"]["bigram"]
    return "\n".join(
        [
            f"\n=== AJIMEE punct (n={res['num_sentences']}, {res['elapsed_sec']}s) ===",
            f"  Stage1 top1        : {s1['acc1'] * 100:6.2f}%"
            f"  (mean MinCER {s1['mean_min_cer']:.4f} / micro CER {s1['micro_cer']:.4f})",
            f"  bigram top1        : {bi['acc1'] * 100:6.2f}%"
            f"  (mean MinCER {bi['mean_min_cer']:.4f} / micro CER {bi['micro_cer']:.4f})",
        ]
    )


def _print_examples(examples: Sequence[Dict[str, Any]], title: str) -> None:
    if not examples:
        return
    print(f"\n--- {title}（ラティス内だが N-best 落ち）---", flush=True)
    for ex in examples:
        gold = ex.get("gold") or " / ".join(ex.get("refs") or [])
        print(f"  read  : {ex['read']}", flush=True)
        print(f"  gold  : {gold}", flush=True)
        print(f"  top1  : {ex['top1']}", flush=True)
        print(f"  top8  : {' | '.join(ex['nbest_top8'][:8])}", flush=True)


def _print_examples_oov(examples: Sequence[Dict[str, Any]], title: str) -> None:
    """ラティス外（辞書 OOV）の例を表示する。"""
    if not examples:
        return
    print(f"\n--- {title}（ラティス外 = 辞書 OOV）---", flush=True)
    for ex in examples:
        gold = " / ".join(ex.get("refs") or [])
        raw = " / ".join(ex.get("refs_raw") or [])
        print(f"  read  : {ex['read']}", flush=True)
        print(f"  gold  : {gold}", flush=True)
        if ex.get("nfkc_changed"):
            print(f"  ref原 : {raw}", flush=True)
        print(f"  top1  : {ex['top1']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 ボトルネック診断と理論上限")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--ajimee", default=DEFAULT_AJIMEE)
    ap.add_argument(
        "--sets",
        default="wiki2000,sns2000,head_prior_wrong,suru_amb",
        help="Nayuta 評価セット名（カンマ区切り）",
    )
    ap.add_argument("--limit-ajimee", type=int, default=0, help="AJIMEE の文数上限（0=全件）")
    ap.add_argument("--limit-nayuta", type=int, default=0, help="各セットの文数上限（0=全件）")
    ap.add_argument("--beam", type=int, default=BEAM)
    ap.add_argument("--want", type=int, default=WANT)
    ap.add_argument("--delta", type=float, default=GEN_DELTA)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--skip-ajimee", action="store_true")
    ap.add_argument("--skip-nayuta", action="store_true")
    ap.add_argument("--out-json", default="logs/stage1_oracle_baseline.json")
    args = ap.parse_args()

    print("loading assets...", flush=True)
    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    scorer = OnnxScorer(args.onnx, args.vocab, threads=args.threads)

    out: Dict[str, Any] = {
        "config": {
            "lexicon": args.lexicon,
            "bigram": args.bigram,
            "onnx": args.onnx,
            "vocab": args.vocab,
            "beam": args.beam,
            "want": args.want,
            "delta": args.delta,
            "beta": args.beta,
            "max_candidates": MAX_CANDIDATES,
            "max_span_len": MAX_SPAN_LEN,
            "oracle_ks": list(ORACLE_KS),
        },
        "ajimee_raw": None,
        "ajimee_raw_nfkc": None,
        "ajimee_punct": None,
        "nayuta": {},
    }

    if not args.skip_ajimee and os.path.exists(args.ajimee):
        with open(args.ajimee, encoding="utf-8") as f:
            items = json.load(f)
        if args.limit_ajimee > 0:
            items = items[: args.limit_ajimee]
        print(f"AJIMEE raw: {len(items)} items", flush=True)
        res = evaluate_ajimee(
            items,
            lex,
            lm,
            scorer,
            beam=args.beam,
            want=args.want,
            delta=args.delta,
            beta=args.beta,
            max_examples=args.examples,
        )
        out["ajimee_raw"] = res
        print(_fmt_set("AJIMEE raw", res), flush=True)
        rt = res["rates"]
        print(
            f"  内訳: top1={res['breakdown']['top1_ok']}, "
            f"oracle@4={res['breakdown']['oracle@4']}, "
            f"oracle@8={res['breakdown']['oracle@8']}, "
            f"oracle@16={res['breakdown']['oracle@16']}, "
            f"oracle@48={res['breakdown']['oracle@48']}, "
            f"pruned={res['breakdown']['lattice_reachable_pruned']}"
            f" ({rt['lattice_reachable_pruned'] * 100:.2f}%), "
            f"oov={res['breakdown']['out_of_lattice']}"
            f" ({rt['out_of_lattice'] * 100:.2f}%)",
            flush=True,
        )
        _print_examples(res["examples_pruned"], "AJIMEE raw")

        # NFKC 参照での比較（同じ Stage 1 出力。表記差を吸収して真の OOV を残す）
        print(f"AJIMEE raw (NFKC refs): {len(items)} items", flush=True)
        res_nfkc = evaluate_ajimee_nfkc(
            items,
            lex,
            lm,
            scorer,
            beam=args.beam,
            want=args.want,
            delta=args.delta,
            beta=args.beta,
            max_examples=args.examples,
        )
        out["ajimee_raw_nfkc"] = res_nfkc
        print(_fmt_set("AJIMEE raw (NFKC refs)", res_nfkc), flush=True)
        print(
            f"  内訳: top1={res_nfkc['breakdown']['top1_ok']}, "
            f"oracle@8={res_nfkc['breakdown']['oracle@8']}, "
            f"pruned={res_nfkc['breakdown']['lattice_reachable_pruned']}, "
            f"oov={res_nfkc['breakdown']['out_of_lattice']}",
            flush=True,
        )
        _print_examples(res_nfkc["examples_pruned"], "AJIMEE raw (NFKC refs)")
        _print_examples_oov(res_nfkc["examples_oov"], "AJIMEE raw (NFKC refs)")

        # 句読点分割（`eval_ajimee.py` の mode=punct と同じ分割・左文脈）
        print(f"AJIMEE punct: {len(items)} items", flush=True)
        res_punct = evaluate_ajimee_punct(
            items, lex, lm, scorer, beta=args.beta, max_examples=args.examples
        )
        out["ajimee_punct"] = res_punct
        print(_fmt_punct(res_punct), flush=True)

    if not args.skip_nayuta:
        wanted = [s.strip() for s in args.sets.split(",") if s.strip()]
        for name, path in EVAL_SETS:
            if name not in wanted:
                continue
            if not os.path.exists(path):
                print(f"[skip] {path} がありません", flush=True)
                continue
            rows = load_rows(path, args.limit_nayuta)
            print(f"{name}: {len(rows)} items", flush=True)
            res = evaluate_nayuta_set(
                name,
                rows,
                lex,
                lm,
                scorer,
                beam=args.beam,
                want=args.want,
                delta=args.delta,
                beta=args.beta,
                max_examples=args.examples,
            )
            out["nayuta"][name] = res
            print(_fmt_set(name, res), flush=True)
            _print_examples(res["examples_pruned"], name)

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        # AJIMEE の 1 文ずつの結果（`records`）も残す。後段の比較で
        # 「どの文が N-best 落ちか」を引き直せるようにするため。
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
