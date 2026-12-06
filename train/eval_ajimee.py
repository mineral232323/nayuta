"""AJIMEE-Bench（JWTD_v2）を使った現行 Nayuta の変換精度測定・失敗分析。

`azooKey/AJIMEE-Bench`（`evaluation_items.json`）に対し、端末出荷アセット
（`lexicon.ndict` + `bigram.bin` + `scorer.onnx` + `surface_refiner.onnx`）で
以下を横並び評価する。

- `bigram`: 探索 1 位（BERT なし）
- `stage1`: 1 段目 v4a（beam=32, want=48, delta=1.0, beta=0.5）
- `stage1+stage2`: 1 段目 + 2 段目 SurfaceRefiner（Pass 1, tau_err=0.15, tau_margin=0.0）
- `oracle_top8` / `oracle_top48`: N-best（重複除去後）内に許容解が入る上限

さらに、入力処理の違いによる影響を切り分けるため 3 モードを比較できる。
- `raw`: `input` 全文をそのまま 1 回で変換（句読点込み）
- `punct`: 句読点・括弧（`、。…「」『』（）`）を確定区切りとして分割し `ctx` を引き継ぐ
- `chunked`: `splitted_input_for_limited_input_length` がある文はそのチャンク＋句読点分離

使い方:
    uv run python -m train.eval_ajimee \
        --data .cache/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json \
        --out-json logs/ajimee_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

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
from train.conv import kata2hira, normalize  # noqa: E402
from train.eval_surface_refiner import OnnxRefinerRunner, condition_surface  # noqa: E402
from train.evaluate_rerank import edit_distance  # noqa: E402
from train.evaluate_v2 import OnnxScorer, path_surface  # noqa: E402
from train.surface_refiner import MAX_K  # noqa: E402

# 辞書・bigram に存在しない句読点・括弧類（実 IME では確定・リテラル入力されやすい）
PUNCT_RE = re.compile(r"([、。…「」『』（）]+)")

DEFAULT_TAU_ERR_APPLY = 0.15
DEFAULT_TAU_MARGIN = 0.0


def calc_min_cer(refs: Sequence[str], hyp: str) -> Tuple[float, int, int]:
    """AJIMEE-Bench `utils.py` と同じ MinCER と、最良参照との編集距離・参照長を返す。"""
    best_cer = float("inf")
    best_ed = 0
    best_len = 1
    for ref in refs:
        ed = edit_distance(ref, hyp)
        rlen = max(len(ref), 1)
        cer = ed / rlen
        if cer < best_cer:
            best_cer = cer
            best_ed = ed
            best_len = rlen
    return best_cer, best_ed, best_len


def _run_refiner_on_path(
    ctx: str,
    read: str,
    path: Sequence[Any],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    refiner: OnnxRefinerRunner,
    *,
    beta: float,
    tau_err_apply: float,
    tau_margin: float,
    use_mask: bool = False,
    tau_mask: float = 0.25,
    mask_rounds: int = 1,
) -> Tuple[str, List[Dict[str, Any]]]:
    """1 経路に SurfaceRefiner (Pass 1 / Mask-Predict) を適用し、結果文字列と各文節の詳細を返す。"""
    from train.build_refiner_data import align_segments
    from train.eval_surface_refiner import compute_mask_rounds
    from train.surface_refiner import encode_sample, segments_to_sample

    segments = align_segments(
        ctx, read, path, lex, lm, stage1_scorer, words=None, beta=beta
    )
    if not segments:
        return path_surface(path), []
    sample = segments_to_sample(ctx, segments, max_k=MAX_K, read=read, gold="")
    enc = encode_sample(
        refiner.vocab,
        sample,
        max_ctx=refiner.max_ctx,
        max_k=refiner.k,
        max_cand_len=refiner.cand_len,
    )
    valid = enc["valid_cand_mask"]
    s1 = np.asarray(enc["s1_scores"], dtype=np.float32)
    err, cand = refiner.run(sample)
    p_err = 1.0 / (1.0 + np.exp(-err.astype(np.float64)))
    # Mask-Predict は --mask-rounds / gamma / tau_* に依存するので遅延評価＋メモ化する
    memo: Dict[Any, Any] = {}

    def mask_fn(rounds, gamma, tm, te, tg):
        key = (int(rounds), float(gamma), float(tm), float(te), float(tg))
        if key not in memo:
            memo[key] = compute_mask_rounds(
                refiner,
                sample,
                base_p_err=p_err,
                s1=s1,
                valid=valid,
                gamma=float(gamma),
                tau_mask=float(tm),
                tau_err_apply=float(te),
                tau_margin=float(tg),
                rounds=int(rounds),
            )
        return memo[key]

    entry = {
        "surfaces": list(sample.surfaces),
        "cands": [list(c) for c in sample.cands],
        "s1": s1,
        "valid": valid,
        "pred_idx": list(sample.pred_idx),
        "cand": cand,
        "p_err": p_err,
        "mask_fn": mask_fn,
    }
    surf, _ = condition_surface(
        entry,
        gamma=refiner.gamma_cand,
        use_mask=use_mask,
        tau_mask=tau_mask,
        tau_err_apply=tau_err_apply,
        tau_margin=tau_margin,
        mask_rounds=mask_rounds,
    )
    details: List[Dict[str, Any]] = []
    for w, seg in enumerate(segments):
        details.append(
            {
                "read": seg["read"],
                "pred": seg["pred"],
                "p_err": round(float(p_err[w]), 4),
                "cands": seg["cands"][:4],
            }
        )
    return surf, details


def convert_span(
    ctx: str,
    raw_kana: str,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    refiner: OnnxRefinerRunner,
    *,
    beta: float,
    tau_err_apply: float,
    tau_margin: float,
    use_mask: bool = False,
    tau_mask: float = 0.25,
    mask_rounds: int = 1,
) -> Dict[str, Any]:
    """1 つの入力区間を変換し、bigram / stage1 / stage1+2 / nbest を返す。"""
    read = kata2hira(normalize(raw_kana))
    if not read:
        return {
            "bigram": "",
            "stage1": "",
            "stage2": "",
            "nbest": [],
            "segments": [],
        }
    n, by_start = lattice_v4.build_arcs(
        read,
        lex.spans(read),
        max_span_len=min(lex.max_len, 24),
        max_candidates=MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )
    from train.evaluate_bigram import beam_search_bigram

    raw_paths = beam_search_bigram(
        n, by_start, beam=BEAM, want=WANT, lm=lm, delta=GEN_DELTA
    )
    bigram_surf = path_surface(raw_paths[0]) if raw_paths else read

    scored, _ = stage1_convert_with_costs(
        ctx, read, lex, lm, stage1_scorer, beta=beta
    )
    dedup = dedup_scored_paths(scored)
    if not dedup:
        return {
            "bigram": bigram_surf,
            "stage1": bigram_surf,
            "stage2": bigram_surf,
            "nbest": [bigram_surf],
            "segments": [],
        }

    top1_surf, _c, top1_path = dedup[0]
    s2_surf, seg_details = _run_refiner_on_path(
        ctx,
        read,
        top1_path,
        lex,
        lm,
        stage1_scorer,
        refiner,
        beta=beta,
        tau_err_apply=tau_err_apply,
        tau_margin=tau_margin,
        use_mask=use_mask,
        tau_mask=tau_mask,
        mask_rounds=mask_rounds,
    )
    return {
        "bigram": bigram_surf,
        "stage1": top1_surf,
        "stage2": s2_surf,
        "nbest": [s for s, _, _ in dedup],
        "segments": seg_details,
    }


def _split_chunks(item: Mapping[str, Any], mode: str) -> List[Tuple[bool, str]]:
    """入力を `(変換対象か, 文字列)` の列に分ける。"""
    if mode == "raw":
        return [(True, str(item["input"]))]

    if mode == "chunked" and item.get("splitted_input_for_limited_input_length"):
        base_chunks = [str(c) for c in item["splitted_input_for_limited_input_length"] if c]
    else:
        base_chunks = [str(item["input"])]

    out: List[Tuple[bool, str]] = []
    for chunk in base_chunks:
        parts = PUNCT_RE.split(chunk)
        for p in parts:
            if not p:
                continue
            is_punct = bool(PUNCT_RE.fullmatch(p))
            out.append((not is_punct, p))
    return out


def convert_item(
    item: Mapping[str, Any],
    mode: str,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    refiner: OnnxRefinerRunner,
    *,
    beta: float,
    tau_err_apply: float,
    tau_margin: float,
    use_mask: bool = False,
    tau_mask: float = 0.25,
    mask_rounds: int = 1,
) -> Dict[str, Any]:
    """1 件の評価項目を `mode`（`raw` / `punct` / `chunked`）で変換する。"""
    ctx_init = str(item.get("context_text") or "")
    pieces = _split_chunks(item, mode)

    if mode == "raw":
        res = convert_span(
            ctx_init,
            pieces[0][1],
            lex,
            lm,
            stage1_scorer,
            refiner,
            beta=beta,
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
            use_mask=use_mask,
            tau_mask=tau_mask,
            mask_rounds=mask_rounds,
        )
        return {
            "bigram": res["bigram"],
            "stage1": res["stage1"],
            "stage2": res["stage2"],
            "nbest": res["nbest"],
            "segments": res["segments"],
        }

    # 句読点やチャンクを順番に確定し、各モデルの出力自身を次の左文脈へ積む
    ctx_bi = ctx_init
    ctx_s1 = ctx_init
    ctx_s2 = ctx_init
    out_bi: List[str] = []
    out_s1: List[str] = []
    out_s2: List[str] = []
    seg_all: List[Dict[str, Any]] = []

    for is_conv, text in pieces:
        if not is_conv:
            out_bi.append(text)
            out_s1.append(text)
            out_s2.append(text)
            ctx_bi += text
            ctx_s1 += text
            ctx_s2 += text
            continue

        # 公平性のため、各モデルの左文脈をそれぞれ引き継いで 1 回変換する
        r_s1 = convert_span(
            ctx_s1,
            text,
            lex,
            lm,
            stage1_scorer,
            refiner,
            beta=beta,
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
            use_mask=use_mask,
            tau_mask=tau_mask,
            mask_rounds=mask_rounds,
        )
        out_bi.append(r_s1["bigram"])
        out_s1.append(r_s1["stage1"])
        ctx_bi += r_s1["bigram"]
        ctx_s1 += r_s1["stage1"]

        if ctx_s2 == ctx_s1[:-len(r_s1["stage1"])]:
            s2_part = r_s1["stage2"]
            seg_all.extend(r_s1["segments"])
        else:
            r_s2 = convert_span(
                ctx_s2,
                text,
                lex,
                lm,
                stage1_scorer,
                refiner,
                beta=beta,
                tau_err_apply=tau_err_apply,
                tau_margin=tau_margin,
                use_mask=use_mask,
                tau_mask=tau_mask,
                mask_rounds=mask_rounds,
            )
            s2_part = r_s2["stage2"]
            seg_all.extend(r_s2["segments"])
        out_s2.append(s2_part)
        ctx_s2 += s2_part

    return {
        "bigram": "".join(out_bi),
        "stage1": "".join(out_s1),
        "stage2": "".join(out_s2),
        "nbest": [],  # チャンク分割時は単一 N-best リストにならない
        "segments": seg_all,
    }


def summarize_results(records: Sequence[Mapping[str, Any]], mode: str) -> Dict[str, Any]:
    """全体・文脈あり/なし・長さ別の集計を返す。"""
    def _agg(sub: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = max(len(sub), 1)
        out: Dict[str, Any] = {"n": len(sub)}
        for key in ("bigram", "stage1", "stage2"):
            acc = sum(1 for r in sub if r[f"{key}_ok"]) / n
            mean_cer = float(np.mean([r[f"{key}_cer"] for r in sub])) if sub else 0.0
            ed_sum = sum(r[f"{key}_ed"] for r in sub)
            ref_sum = max(sum(r[f"{key}_reflen"] for r in sub), 1)
            out[key] = {
                "acc1": round(acc, 4),
                "mean_min_cer": round(mean_cer, 4),
                "micro_cer": round(ed_sum / ref_sum, 4),
            }
        if mode == "raw":
            out["oracle_top8"] = round(sum(1 for r in sub if r["oracle_top8"]) / n, 4)
            out["oracle_top48"] = round(sum(1 for r in sub if r["oracle_top48"]) / n, 4)
        fixed = sum(1 for r in sub if (not r["stage1_ok"]) and r["stage2_ok"])
        broken = sum(1 for r in sub if r["stage1_ok"] and (not r["stage2_ok"]))
        changed = sum(
            1
            for r in sub
            if (not r["stage1_ok"])
            and (not r["stage2_ok"])
            and r["stage1"] != r["stage2"]
        )
        out["stage2_diff"] = {"fixed": fixed, "broken": broken, "changed": changed}
        return out

    return {
        "all": _agg(records),
        "with_ctx": _agg([r for r in records if r["has_ctx"]]),
        "no_ctx": _agg([r for r in records if not r["has_ctx"]]),
        "len_le_48": _agg([r for r in records if r["input_len"] <= 48]),
        "len_gt_48": _agg([r for r in records if r["input_len"] > 48]),
    }


def evaluate_mode(
    items: Sequence[Mapping[str, Any]],
    mode: str,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    refiner: OnnxRefinerRunner,
    *,
    beta: float,
    tau_err_apply: float,
    tau_margin: float,
    use_mask: bool = False,
    tau_mask: float = 0.25,
    mask_rounds: int = 1,
) -> Dict[str, Any]:
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    for item in items:
        refs = [str(x) for x in item["expected_output"]]
        res = convert_item(
            item,
            mode,
            lex,
            lm,
            stage1_scorer,
            refiner,
            beta=beta,
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
            use_mask=use_mask,
            tau_mask=tau_mask,
            mask_rounds=mask_rounds,
        )
        rec: Dict[str, Any] = {
            "index": item["index"],
            "has_ctx": bool(item.get("context_text")),
            "context_text": item.get("context_text", ""),
            "input": item["input"],
            "input_len": len(item["input"]),
            "expected_output": refs,
            "original_text": item.get("original_text", ""),
            "bigram": res["bigram"],
            "stage1": res["stage1"],
            "stage2": res["stage2"],
            "oracle_top8": any(s in refs for s in res["nbest"][:8]),
            "oracle_top48": any(s in refs for s in res["nbest"]),
            "segments": res["segments"],
        }
        for key in ("bigram", "stage1", "stage2"):
            hyp = res[key]
            cer, ed, rlen = calc_min_cer(refs, hyp)
            rec[f"{key}_ok"] = hyp in refs
            rec[f"{key}_cer"] = round(cer, 4)
            rec[f"{key}_ed"] = ed
            rec[f"{key}_reflen"] = rlen
        records.append(rec)

    summary = summarize_results(records, mode)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    return {"mode": mode, "summary": summary, "records": records}


def main() -> None:
    ap = argparse.ArgumentParser(description="AJIMEE-Bench による Nayuta 精度評価")
    ap.add_argument(
        "--data",
        default=".cache/AJIMEE-Bench/JWTD_v2/v1/evaluation_items.json",
    )
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--refiner", default="android/app/src/main/assets/model/surface_refiner.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--modes", default="raw,punct,chunked")
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--tau-err-apply", type=float, default=DEFAULT_TAU_ERR_APPLY)
    ap.add_argument("--tau-margin", type=float, default=DEFAULT_TAU_MARGIN)
    ap.add_argument("--use-mask", action="store_true", help="2-pass Mask-Predict を有効にする")
    ap.add_argument("--tau-mask", type=float, default=0.25)
    ap.add_argument(
        "--mask-rounds",
        type=int,
        default=1,
        choices=[1, 2],
        help="Mask-Predict の反復回数（2 で Round 1 の修正後テキストから別スパンも再マスク）",
    )
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-json", default="logs/ajimee_eval.json")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        items = json.load(f)
    if args.limit > 0:
        items = items[: args.limit]
    print(f"loaded {len(items)} items from {args.data}", flush=True)

    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    stage1_scorer = OnnxScorer(args.onnx, args.vocab, threads=args.threads)
    refiner = OnnxRefinerRunner(args.refiner, args.vocab, threads=args.threads)

    out: Dict[str, Any] = {
        "config": {
            "data": args.data,
            "n": len(items),
            "beta": args.beta,
            "tau_err_apply": args.tau_err_apply,
            "tau_margin": args.tau_margin,
            "gamma_cand": refiner.gamma_cand,
            "vocab_type": refiner.vocab_type or "char",
            "vocab": refiner.vocab_src,
            "use_mask": args.use_mask,
            "tau_mask": args.tau_mask,
            "mask_rounds": args.mask_rounds,
        },
        "modes": {},
    }

    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        res = evaluate_mode(
            items,
            mode,
            lex,
            lm,
            stage1_scorer,
            refiner,
            beta=args.beta,
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
            use_mask=args.use_mask,
            tau_mask=args.tau_mask,
            mask_rounds=args.mask_rounds,
        )
        out["modes"][mode] = res
        s = res["summary"]
        print(f"\n=== mode={mode} ({s['elapsed_sec']}s) ===", flush=True)
        for bucket in ("all", "with_ctx", "no_ctx", "len_le_48", "len_gt_48"):
            b = s[bucket]
            orc = (
                f" | oracle@8={b['oracle_top8']*100:.2f}% oracle@48={b['oracle_top48']*100:.2f}%"
                if mode == "raw"
                else ""
            )
            d = b["stage2_diff"]
            print(
                f"  [{bucket:9s} n={b['n']:3d}] "
                f"bigram={b['bigram']['acc1']*100:5.2f}% (CER {b['bigram']['mean_min_cer']:.4f}) | "
                f"stage1={b['stage1']['acc1']*100:5.2f}% (CER {b['stage1']['mean_min_cer']:.4f}) | "
                f"stage1+2={b['stage2']['acc1']*100:5.2f}% (CER {b['stage2']['mean_min_cer']:.4f}) "
                f"[+{d['fixed']}/-{d['broken']}/~{d['changed']}]{orc}",
                flush=True,
            )

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
