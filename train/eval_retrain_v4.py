"""v4 再学習モデルの厳密な全 4 評価セット比較（Stage B / Stage C）。

比較対象:

  1. ``baseline`` … 現行 ``android/.../model/scorer.onnx``（int8）
  2. ``v4a``      … Cost-Fused Full-Lexicon Listwise 再学習
  3. ``v4b``      … 上記 + 文字順認識 ``cand_pos``

Stage B = N-best を後段で並べ替える（辞書 top-8 全候補で log_softmax）。
Stage C = 融合探索（K=8, center=none）で生成を曲げてから最終順位を付ける。

ハイパーパラメータ（``delta`` / ``beta`` / ``bias``）は dev 500 文で選び、
全 4 セットで固定する（評価セットでの選択を避ける）。``--tune`` で校正だけ
実行できる。

速度と RAM のための設計:

* **Stage B のビーム探索はモデル非依存**（``lm`` と ``delta`` だけで決まる）なので、
  1 文につき 1 回だけ回して 3 モデルで共有する（支配的コストの 26ms/文を 1/3 に）。
* ワーカーは 1 アセット種別ずつ処理し、切り替え時に ``gc.collect()`` で解放する。
  ``--workers 4 --threads 1`` でピーク RAM 約 3GB（実測）。
* int8 の ONNX は 1 文あたりの呼び出しが小さく（W≈40）、CUDA はカーネル起動
  オーバーヘッドで CPU より遅い（実測 W=40 で CUDA 3.1ms / CPU 1.5ms）。
  そこで既定は CPU 並列にし、``--providers cuda`` で切り替えられるようにしてある。
* 全 4 セット × 2 アセット × Stage B/C の全件（4,637 文）が **531 秒**で終わる
  （workers=4/threads=1）。

  # 校正（dev 500 文）
  python -m train.eval_retrain_v4 --tune --workers 4 --quick
  # 全評価（校正済みの値を使う）
  python -m train.eval_retrain_v4 --workers 4 --out-json logs/retrain_v4/results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train import verify_improvements as vi  # noqa: E402
from train.evaluate_v2 import (  # noqa: E402
    OnnxScorer,
    _pct,
    _r,
    gold_info,
    path_boundaries,
    path_surface,
    rank_paths,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVAL_SETS: List[Tuple[str, str]] = [
    ("wiki2000", "data/eval/wiki2000.jsonl"),
    ("sns2000", "data/eval/sns2000.jsonl"),
    ("head_prior_wrong", "data/eval/head_prior_wrong.jsonl"),
    ("suru_amb", "data/eval/suru_amb.jsonl"),
]

MODELS: List[Tuple[str, str]] = [
    ("baseline", "android/app/src/main/assets/model/scorer.onnx"),
    ("v4a", "logs/retrain_v4/scorer_v4a_int8.onnx"),
    ("v4b", "logs/retrain_v4/scorer_v4b_int8.onnx"),
]

INT8 = "logs/retrain_v4/scorer_v4a_int8.onnx"
FP32 = "logs/retrain_v4/scorer_v4a_fp32.onnx"

VOCAB = "android/app/src/main/assets/model/vocab.txt"

# 文字順認識の効果を確かめる最小対（同訓異字・アナグラム・かな漢字）
ORDER_PAIRS: List[Tuple[str, str, str, str]] = [
    ("かいしゃ", "会社", "社会", "アナグラム"),
    ("にほん", "日本", "本日", "アナグラム"),
    ("および", "及び", "および", "かな/漢字"),
    ("とうきょう", "東京", "京東", "アナグラム"),
    ("きょうと", "京都", "都京", "アナグラム"),
    ("せかい", "世界", "界世", "アナグラム"),
    ("じんこう", "人口", "人工", "同訓異字"),
    ("たいしょう", "対象", "対称", "同訓異字"),
    ("かてい", "家庭", "過程", "同訓異字"),
    ("きかい", "機会", "機械", "同訓異字"),
    ("しじ", "支持", "指示", "同訓異字"),
    ("いし", "意思", "意志", "同訓異字"),
    ("こうえん", "公園", "講演", "同訓異字"),
    ("せいさん", "生産", "清算", "同訓異字"),
    ("かんけい", "関係", "係関", "アナグラム"),
    ("しんぶん", "新聞", "聞新", "アナグラム"),
]


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------


@dataclass
class Cfg:
    name: str
    model: str = "baseline"
    delta: float = 2.0
    beta: float = 0.5
    bias: float = 0.0
    k: int = 8
    center: str = "none"
    gen_beta: float = 0.0


Row = Tuple[Any, ...]

BEAM = 32
WANT = 16


# ---------------------------------------------------------------------------
# ワーカー（アセットとセッションはプロセスごとにキャッシュ）
# ---------------------------------------------------------------------------

_W: Dict[str, Any] = {}


def _init(threads: int, providers: Sequence[str]) -> None:
    _W.clear()
    _W.update(threads=int(threads), providers=list(providers), assets={}, scorers={})


def _assets(kind: str) -> Any:
    cache = _W["assets"]
    if kind not in cache:
        cache[kind] = vi.load_assets(kind)
    return cache[kind]


def _scorer(model: str) -> OnnxScorer:
    """モデル名（または ``file:<相対パス>``）-> ONNX セッション（使い回す）。"""
    cache = _W["scorers"]
    if model in cache:
        return cache[model]
    path = model[5:] if model.startswith("file:") else dict(MODELS)[model]
    sc = OnnxScorer(
        os.path.join(HERE, path),
        os.path.join(HERE, VOCAB),
        threads=_W["threads"],
        mode="logit",
    )
    provs = _W.get("providers") or []
    if provs:
        import onnxruntime as ort

        so = ort.SessionOptions()
        if _W["threads"] and _W["threads"] > 0:
            so.intra_op_num_threads = int(_W["threads"])
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        want = [p for p in provs if p in set(ort.get_available_providers())]
        if not want:
            want = ["CPUExecutionProvider"]
        if "CPUExecutionProvider" not in want:
            want.append("CPUExecutionProvider")
        sc.sess = ort.InferenceSession(path if os.path.isabs(path) else os.path.join(HERE, path),
                                       sess_options=so, providers=want)
        sc.meta["providers"] = sc.sess.get_providers()
    cache[model] = sc
    return sc


def _edit(a: str, b: str) -> int:
    from train.evaluate_rerank import edit_distance

    return edit_distance(a, b)


def _row(
    rec: Dict[str, Any], final: Sequence[Any], gen: Sequence[Any],
    n: int, gold: str, gold_b: set, lat_ms: float,
) -> Row:
    gen_surf = {path_surface(p) for p in gen}
    fin_surf = {path_surface(p) for p in final}
    hyp = path_surface(final[0]) if final else ""
    head = final[0][0].cand.surface if final else ""
    gold_head = rec["words"][0][1] if rec.get("words") else ""
    b = path_boundaries(final[0], n) if final else set()
    tp = len(b & gold_b)
    fp = len(b - gold_b)
    fn = len(gold_b - b)
    return (
        int(hyp == gold), int(head == gold_head), _edit(hyp, gold), len(gold),
        int(gold in gen_surf), int(gold in fin_surf), lat_ms,
        tp, fp, fn, hyp, gold, head, gold_head,
    )


def _run_chunk(
    task: Tuple[str, str, Sequence[Dict[str, Any]], Sequence[Cfg], bool]
) -> Dict[str, List[Row]]:
    """(stage, kind, rows, cfgs, share_beams)。

    ビーム探索は「モデルの logP をバイアス無しで使う」限りモデル非依存なので、
    ``share_beams`` のときは 1 文につき delta ごとに 1 回だけ回して全モデルで
    共有する（支配的コストの 26ms/文 を 1/3 に）。``bias != 0`` の Stage C は
    モデル依存なので共有できない。
    """
    stage, kind, recs, cfgs, share_beams = task
    assets = _assets(kind)
    out: Dict[str, List[Row]] = {c.name: [] for c in cfgs}
    for rec in recs:
        read, gold, gold_b = gold_info(rec)
        ctx = rec.get("ctx", "")
        t0 = time.perf_counter()
        n, arcs = lattice_v4.build_arcs(
            read, assets.lex.spans(read), unk_cost=assets.unk_cost
        )
        spans = lattice_v4.lattice_spans(arcs)

        logp: Dict[str, Dict[Tuple[int, int], Dict[str, float]]] = {}
        for c in cfgs:
            if c.name in logp:
                continue
            lg = lattice_v4.score_lattice_logits(
                _scorer(c.model), ctx, read, spans, k=c.k
            )
            logp[c.name] = lattice_v4.logp_topk(lg, c.k)
        t_score = time.perf_counter() - t0

        # ビームは (delta, bias, center, model) でキャッシュ。bias==0 なら
        # モデル非依存なのでキーのモデルを潰して 1 本を共有する。
        beams: Dict[Tuple[float, float, str, str], List[List[Any]]] = {}
        origs: Dict[Tuple[float, float, str, str], Dict[Tuple[int, int, str], float]] = {}
        for c in cfgs:
            bias = c.bias if stage == "C" else 0.0
            key = (c.delta, bias, c.center, "-" if bias == 0.0 else c.name)
            if key in beams:
                continue
            if bias:
                gen_arcs, orig = lattice_v4.bias_arcs(arcs, logp[key[3]], bias, c.center)
            else:
                gen_arcs, orig = arcs, {}
            beams[key] = lattice_v4.beam_search(
                n, gen_arcs, beam=BEAM, want=WANT, lm=assets.lm, delta=c.delta
            )
            origs[key] = orig
        t_all = time.perf_counter() - t0
        t_beam = max(t_all - t_score, 1e-9)
        n_shared = max(len(beams), 1)

        for c in cfgs:
            bias = c.bias if stage == "C" else 0.0
            key = (c.delta, bias, c.center, "-" if bias == 0.0 else c.name)
            paths = beams[key]
            if stage == "B":
                final = rank_paths(paths, assets.lm, logp[c.name], c.beta) or paths
            else:
                fb = c.gen_beta if c.gen_beta else c.beta
                final = paths
                if paths and bias and fb:
                    final = lattice_v4.rescore_paths(
                        paths, assets.lm, logp[c.name], fb, c.delta, origs[key], c.center
                    )
                elif paths and fb:
                    final = rank_paths(paths, assets.lm, logp[c.name], fb) or paths
            lat = (t_score + t_beam / n_shared) * 1000.0
            out[c.name].append(_row(rec, final, paths, n, gold, gold_b, lat))
    return out


def summarize(rows: Sequence[Row]) -> Dict[str, Any]:
    n = max(len(rows), 1)
    tp = sum(r[7] for r in rows)
    fp = sum(r[8] for r in rows)
    fn = sum(r[9] for r in rows)
    prec = tp / max(tp + fp, 1)
    rec_ = tp / max(tp + fn, 1)
    lat = [r[6] for r in rows]
    return {
        "num_sentences": len(rows),
        "sent_acc": _r(sum(r[0] for r in rows) / n),
        "head_acc": _r(sum(r[1] for r in rows) / n),
        "cer": _r(sum(r[2] for r in rows) / max(sum(r[3] for r in rows), 1)),
        "cer_sent_mean": _r(sum(r[2] / max(r[3], 1) for r in rows) / n),
        "oracle_gen": _r(sum(r[4] for r in rows) / n),
        "oracle_final": _r(sum(r[5] for r in rows) / n),
        "boundary_f1": _r(2 * prec * rec_ / max(prec + rec_, 1e-12)),
        "latency_ms": {
            "mean": _r(sum(lat) / n, 2),
            "p50": _r(_pct(lat, 0.50) or 0.0, 2),
            "p95": _r(_pct(lat, 0.95) or 0.0, 2),
        },
    }


def run(
    pool: ProcessPoolExecutor,
    kind: str,
    stage: str,
    rows: Sequence[Dict[str, Any]],
    cfgs: Sequence[Cfg],
    workers: int,
) -> Dict[str, List[Row]]:
    chunk = max(1, (len(rows) + workers - 1) // workers)
    tasks = [
        (stage, kind, rows[i: i + chunk], list(cfgs), True)
        for i in range(0, len(rows), chunk)
    ]
    out: Dict[str, List[Row]] = {c.name: [] for c in cfgs}
    for part in pool.map(_run_chunk, tasks):
        for name, rr in part.items():
            out[name].extend(rr)
    return out


# ---------------------------------------------------------------------------
# dev 校正
# ---------------------------------------------------------------------------


def load_jsonl(rel: str) -> List[Dict[str, Any]]:
    with open(os.path.join(HERE, rel), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def tune(
    pool: ProcessPoolExecutor, kind: str, workers: int, quick: bool, dev_n: int = 500
) -> Dict[str, Any]:
    dev = vi.pick_dev_rows(dev_n)
    print(f"[tune:{kind}] dev={len(dev)}", flush=True)
    deltas = [1.0, 2.0, 3.0] if quick else [0.5, 1.0, 2.0, 3.0, 4.0]
    betas = [0.15, 0.3, 0.5, 0.8] if quick else [0.1, 0.15, 0.3, 0.5, 0.8, 1.2]
    biases = [0.0, 0.5, 1.0] if quick else [0.0, 0.5, 1.0, 1.5]

    # delta は Stage B で選ぶ（ビームの生成に効く。3 モデル共通にする）
    cfgs = [Cfg(f"delta{d}", model="v4a", delta=d, beta=0.5) for d in deltas]
    res = run(pool, kind, "B", dev, cfgs, workers)
    tab = {c.name: summarize(res[c.name]) for c in cfgs}
    best_delta = max(deltas, key=lambda d: (tab[f"delta{d}"]["sent_acc"],
                                            -tab[f"delta{d}"]["cer"]))
    print(f"  delta -> {best_delta} "
          f"({ {k: v['sent_acc'] for k, v in tab.items()} })", flush=True)

    out: Dict[str, Any] = {"delta": best_delta, "models": {}}
    for mname, _ in MODELS[:2]:  # baseline, v4a（v4b は v4a の校正値を流用）
        bs = [Cfg(f"b{b}", model=mname, delta=best_delta, beta=b) for b in betas]
        rb = run(pool, kind, "B", dev, bs, workers)
        tb = {c.name: summarize(rb[c.name]) for c in bs}
        best_beta = max(betas, key=lambda b: (tb[f"b{b}"]["sent_acc"], -tb[f"b{b}"]["cer"]))
        print(f"  [{mname}] beta -> {best_beta} "
              f"({ {k: v['sent_acc'] for k, v in tb.items()} })", flush=True)

        cs = [Cfg(f"c{b}", model=mname, delta=best_delta, beta=best_beta, bias=b,
                  gen_beta=best_beta, center="none") for b in biases]
        rc = run(pool, kind, "C", dev, cs, workers)
        tc = {c.name: summarize(rc[c.name]) for c in cs}
        best_bias = max(biases, key=lambda b: (tc[f"c{b}"]["sent_acc"], -tc[f"c{b}"]["cer"]))
        print(f"  [{mname}] bias -> {best_bias} "
              f"({ {k: v['sent_acc'] for k, v in tc.items()} })", flush=True)
        out["models"][mname] = {
            "beta": best_beta, "bias": best_bias,
            "stage_b_dev": tb[f"b{best_beta}"], "stage_c_dev": tc[f"c{best_bias}"],
        }
    out["models"]["v4b"] = dict(out["models"]["v4a"])
    return out


# ---------------------------------------------------------------------------
# 文字順認識の効果
# ---------------------------------------------------------------------------


def order_probe(scorer_path: str, threads: int, providers: Sequence[str] = ()) -> Dict[str, Any]:
    """同訓異字・アナグラムの表記ペアでスコア差が出るか直接測る。"""
    from train.conv import Candidate
    from train.scorer import CharVocab

    vocab = CharVocab(os.path.join(HERE, VOCAB))
    sc = OnnxScorer(
        scorer_path if os.path.isabs(scorer_path) else os.path.join(HERE, scorer_path),
        os.path.join(HERE, VOCAB), threads=threads, mode="logit",
    )
    if providers:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        want = [p for p in providers if p in set(ort.get_available_providers())]
        sc.sess = ort.InferenceSession(
            scorer_path if os.path.isabs(scorer_path) else os.path.join(HERE, scorer_path),
            sess_options=so, providers=want or ["CPUExecutionProvider"],
        )
    items = []
    for read, a, b, note in ORDER_PAIRS:
        read_ids = vocab.encode(read)
        cands = [Candidate(a, 1, 0.0), Candidate(b, 1, 0.0)]
        spans = [(0, len(read_ids), cands)]
        lg = sc.span_logprobs("", read, spans)[0]
        items.append({
            "reading": read, "a": a, "b": b, "note": note,
            "logit_a": round(float(lg[0]), 4), "logit_b": round(float(lg[1]), 4),
            "diff": round(float(lg[0] - lg[1]), 4),
        })
    return {
        "pairs": items,
        "n_nonzero_diff": sum(1 for it in items if abs(it["diff"]) > 1e-3),
        "n_pairs": len(items),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="v4 モデルの全 4 評価セット比較")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--providers", default="cpu",
                    help="cpu | cuda | comma list（既定 cpu。1 文の呼び出しが小さいと CUDA は不利）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tune", action="store_true", help="dev 校正だけ実行")
    ap.add_argument("--quick", action="store_true", help="校正グリッドを小さく")
    ap.add_argument("--dev-n", type=int, default=500, help="校正に使う dev 文数")
    ap.add_argument("--tuned", default="logs/retrain_v4/tuned.json")
    ap.add_argument("--out-json", default="logs/retrain_v4/results.json")
    ap.add_argument("--out-md", default="logs/retrain_v4/report.md")
    ap.add_argument("--assets", default="tsv,device")
    ap.add_argument("--latency-n", type=int, default=200)
    ap.add_argument("--int8-check", type=int, default=200,
                    help="int8 と fp32 の sent_acc を何文で照合するか（0=省略）")
    ap.add_argument("--rerender", default="",
                    help="既存の結果 JSON を読み、レイテンシとレポートだけ作り直す")
    args = ap.parse_args()

    kits = [k for k in args.assets.split(",") if k]
    if args.providers == "cpu":
        provs: List[str] = ["CPUExecutionProvider"]
    elif args.providers == "cuda":
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        provs = [p for p in args.providers.split(",") if p]
    t0 = time.time()

    if args.rerender:
        with open(os.path.join(HERE, args.rerender), encoding="utf-8") as f:
            results = json.load(f)
        live = [m for m, pth in MODELS if os.path.exists(os.path.join(HERE, pth))]
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init,
            initargs=(args.threads, provs),
        ) as pool:
            lat_rows = load_jsonl(EVAL_SETS[0][1])[: args.latency_n]
            results["latency"] = {}
            for kind in kits:
                tk = tuned_kind = results["tuned"][kind]
                results["latency"][kind] = {}
                for m in live:
                    for stage in ("B", "C"):
                        c = Cfg(
                            m, model=m, delta=tk["delta"],
                            beta=tk["models"][m]["beta"],
                            bias=(tk["models"][m]["bias"] if stage == "C" else 0.0),
                            gen_beta=tk["models"][m]["beta"], center="none",
                        )
                        rl = run(pool, kind, stage, lat_rows, [c], 1)
                        lm_ = summarize(rl[m])["latency_ms"]
                        results["latency"][kind][f"{m}_{stage}"] = lm_
                        print(f"  latency {kind} {m}_{stage}: {lm_}", flush=True)
        with open(os.path.join(HERE, args.out_json), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        with open(os.path.join(HERE, args.out_md), "w", encoding="utf-8") as f:
            f.write(render_md(results))
        print(f"re-rendered {args.out_md} ({time.time() - t0:.0f}s)", flush=True)
        return

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init,
        initargs=(args.threads, provs),
    ) as pool:
        if args.tune:
            tuned: Dict[str, Any] = {}
            for kind in kits:
                tuned[kind] = tune(pool, kind, args.workers, args.quick, args.dev_n)
            os.makedirs(os.path.dirname(os.path.join(HERE, args.tuned)) or ".", exist_ok=True)
            with open(os.path.join(HERE, args.tuned), "w", encoding="utf-8") as f:
                json.dump(tuned, f, ensure_ascii=False, indent=2)
            print(f"wrote {args.tuned} ({time.time() - t0:.0f}s)", flush=True)
            return

        if not os.path.exists(os.path.join(HERE, args.tuned)):
            raise SystemExit(f"missing {args.tuned}: run with --tune first")
        with open(os.path.join(HERE, args.tuned), encoding="utf-8") as f:
            tuned = json.load(f)

        results: Dict[str, Any] = {
            "tuned": tuned, "sets": {}, "order_probe": {}, "latency": {},
            "config": {"workers": args.workers, "threads": args.threads,
                       "providers": provs, "beam": BEAM, "want": WANT},
        }
        live = [m for m, p in MODELS if os.path.exists(os.path.join(HERE, p))]
        print(f"models present: {live}", flush=True)

        for kind in kits:
            tk = tuned[kind]
            print(f"=== assets={kind} (delta={tk['delta']}) ===", flush=True)
            results["sets"][kind] = {}
            for set_name, rel in EVAL_SETS:
                rows = load_jsonl(rel)
                if args.limit:
                    rows = rows[: args.limit]
                entry: Dict[str, Any] = {"num": len(rows)}
                cfgs_b = [
                    Cfg(m, model=m, delta=tk["delta"], beta=tk["models"][m]["beta"])
                    for m in live
                ]
                rb = run(pool, kind, "B", rows, cfgs_b, args.workers)
                cfgs_c = [
                    Cfg(m, model=m, delta=tk["delta"], beta=tk["models"][m]["beta"],
                        bias=tk["models"][m]["bias"],
                        gen_beta=tk["models"][m]["beta"], center="none")
                    for m in live
                ]
                rc = run(pool, kind, "C", rows, cfgs_c, args.workers)
                for stage, rr in (("B", rb), ("C", rc)):
                    entry[stage] = {}
                    for m in live:
                        sm = summarize(rr[m])
                        entry[stage][m] = sm
                        print(
                            f"  {set_name:18s} {stage} {m:9s} "
                            f"acc={sm['sent_acc']:6.2f} cer={sm['cer']:5.2f} "
                            f"head={sm['head_acc']:6.2f} ({time.time() - t0:.0f}s)",
                            flush=True,
                        )
                results["sets"][kind][set_name] = entry

        # レイテンシ（CPU 参考値、200 文）
        lat_rows = load_jsonl(EVAL_SETS[0][1])[: args.latency_n]
        for kind in kits:
            tk = tuned[kind]
            results["latency"][kind] = {}
            # モデルごとに単独で回す（共有ビームの配賦値ではなく実測値にする）
            for m in live:
                for stage in ("B", "C"):
                    c = Cfg(
                        m, model=m, delta=tk["delta"], beta=tk["models"][m]["beta"],
                        bias=(tk["models"][m]["bias"] if stage == "C" else 0.0),
                        gen_beta=tk["models"][m]["beta"], center="none",
                    )
                    rl = run(pool, kind, stage, lat_rows, [c], 1)
                    results["latency"][kind][f"{m}_{stage}"] = summarize(rl[m])["latency_ms"]

        # 文字順認識の直接確認
        for mname, mpath in MODELS:
            if os.path.exists(os.path.join(HERE, mpath)):
                results["order_probe"][mname] = order_probe(mpath, args.threads, provs)
                pr = results["order_probe"][mname]
                print(f"  order_probe[{mname}]: diff!=0 {pr['n_nonzero_diff']}/{pr['n_pairs']}",
                      flush=True)

        # int8 の再現性: 同一チェックポイントの fp32 と sent_acc を照合（CPU）
        if args.int8_check:
            results["int8_check"] = int8_check(
                pool, kits, args.int8_check
            )
            print(f"  int8_check: {results['int8_check']}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.join(HERE, args.out_json)) or ".", exist_ok=True)
    with open(os.path.join(HERE, args.out_json), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"wrote {args.out_json} ({time.time() - t0:.0f}s)", flush=True)

    md = render_md(results)
    with open(os.path.join(HERE, args.out_md), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"wrote {args.out_md}", flush=True)


_ASSET_CACHE: Dict[str, Any] = {}


def _assets_standalone(kind: str) -> Any:
    if kind not in _ASSET_CACHE:
        _ASSET_CACHE[kind] = vi.load_assets(kind)
    return _ASSET_CACHE[kind]


def _int8_chunk(
    task: Tuple[str, Sequence[Dict[str, Any]], str, float, float]
) -> Dict[str, int]:
    """(kind, rows, delta, beta) -> {model: 正解数}。fp32 と int8 の照合用。"""
    kind, recs, delta, beta = task
    assets = _assets_standalone(kind)
    out: Dict[str, int] = {}
    for label, rel in (("int8", INT8), ("fp32", FP32)):
        sc = _scorer(f"file:{rel}")
        ok = 0
        for rec in recs:
            read, gold, _b = gold_info(rec)
            n, arcs = lattice_v4.build_arcs(
                read, assets.lex.spans(read), unk_cost=assets.unk_cost
            )
            spans = lattice_v4.lattice_spans(arcs)
            lg = lattice_v4.logp_topk(
                lattice_v4.score_lattice_logits(sc, rec.get("ctx", ""), read, spans, k=8), 8
            )
            paths = lattice_v4.beam_search(
                n, arcs, beam=BEAM, want=WANT, lm=assets.lm, delta=delta
            )
            final = rank_paths(paths, assets.lm, lg, beta)
            ok += int(path_surface(final[0]) == gold if final else False)
        out[label] = ok
    return out


def int8_check(
    pool: ProcessPoolExecutor, kits: Sequence[str], n: int
) -> Dict[str, Any]:
    """v4a の int8 と fp32 で wiki2000 先頭 n 文の sent_acc を比べる。"""
    rows = load_jsonl(EVAL_SETS[0][1])[:n]
    out: Dict[str, Any] = {"num": len(rows)}
    for kind in kits:
        with open(os.path.join(HERE, "logs/retrain_v4/tuned.json"), encoding="utf-8") as f:
            tk = json.load(f)[kind]
        beta = tk["models"]["v4a"]["beta"]
        workers = min(4, max(1, len(rows)))
        chunk = max(1, (len(rows) + workers - 1) // workers)
        tasks = [
            (kind, rows[i: i + chunk], tk["delta"], beta)
            for i in range(0, len(rows), chunk)
        ]
        acc: Dict[str, int] = {}
        for part in pool.map(_int8_chunk, tasks):
            for k, v in part.items():
                acc[k] = acc.get(k, 0) + v
        out[kind] = {
            k: {"sent_acc": _r(v / max(len(rows), 1)), "num": len(rows)}
            for k, v in acc.items()
        }
    return out


def _fmt(v: Any) -> str:
    return f"{v:.2f}" if isinstance(v, (int, float)) else "-"


def _table(
    rows: Dict[str, Dict[str, Any]], models: Sequence[str], stage: str
) -> List[str]:
    L = ["| セット | モデル | sent_acc | CER | head_acc | oracle_gen | boundary_f1 |",
         "|---|---|---|---|---|---|---|"]
    for set_name, entry in rows.items():
        for m in models:
            sm = entry.get(stage, {}).get(m, {})
            if not sm or "missing" in sm:
                continue
            L.append(
                f"| {set_name} | {m} | {_fmt(sm['sent_acc'])} | {_fmt(sm['cer'])} | "
                f"{_fmt(sm['head_acc'])} | {_fmt(sm['oracle_gen'])} | "
                f"{_fmt(sm['boundary_f1'])} |"
            )
    return L


DATA_FILES = [
    ("logs/retrain_v4/nbest_train.jsonl", "本体（wiki40%/sns35%/head25%）"),
    ("logs/retrain_v4/nbest_head_extra.jsonl", "文頭 prior_wrong 追加"),
    ("logs/retrain_v4/nbest_general_extra.jsonl", "一般文追加"),
]

HISTORY = [
    ("v4a", "logs/retrain_v4/scorer_v4a_history.json", "同一構造（cand_pos=False）"),
    ("v4b", "logs/retrain_v4/scorer_v4b_history.json", "文字順認識（cand_pos=True）"),
]


def _training_section() -> List[str]:
    """学習データ構成・学習時間・学習済み beta・dev 指標（履歴 JSON から）。"""
    L: List[str] = ["## 学習条件（v4a / v4b 共通のデータ、モデルのみ違う）\n"]
    total = 0
    comp: Dict[str, int] = {}
    srcs: Dict[str, int] = {}
    for rel, note in DATA_FILES:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            continue
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                n += 1
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                comp[r.get("kind", "?")] = comp.get(r.get("kind", "?"), 0) + 1
                srcs[r.get("src", "?")] = srcs.get(r.get("src", "?"), 0) + 1
        total += n
        L.append(f"- `{rel}`: {n} 文（{note}）")
    L.append(f"- 合計 **{total} 文**、内訳 kind={comp}、src={srcs}")
    L.append("- 生成: 修正済みラティス（重複未知語弧除去・unk_cost 二重計上修正・"
             "MAX_SPAN_LEN=24）+ bigram ビーム beam=20/want=16/delta=2.0、"
             "評価 4 セット + dev 500 文と重複する読み/正解は除外、`--workers 2`")
    L.append("- 学習: Cost-Fused Full-Lexicon Listwise（経路スコア = "
             "`-base_cost + beta*sum(logp_full_lex)`、分母は辞書 top-8 全候補）、"
             "AMP bf16 + AdamW lr=5e-5 + cosine/warmup、batch=8、2 epochs")
    L.append("")
    L.append("| モデル | 構成 | 学習時間 | 保存 epoch | 学習済み beta | dev path_acc "
             "| dev head | dev general |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, rel, note in HISTORY:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            h = json.load(f)
        best = h.get("best") or [None, None]
        recs = {r["epoch"]: r for r in h.get("history", [])}
        b = recs.get(best[1], {})
        L.append(
            f"| {name} | {note} | {b.get('seconds', 0):.0f}s | {best[1]} | "
            f"{b.get('beta', 0):.4f} | {b.get('dev_path_acc', 0):.4f} | "
            f"{b.get('dev_path_acc_head', 0):.4f} | "
            f"{b.get('dev_path_acc_general', 0):.4f} |"
        )
    L.append("")
    L.append("（dev = `data/valid_v3.jsonl` から評価 4 セット重複を除いた 500 文。"
             "`dev path_acc` は辞書 top-8 の log_softmax を使った融合スコアでの正解率。"
             "best checkpoint（dev 最良）を保存しているので、2 epochs 回しても"
             "保存 epoch が 0 になることがある。）\n")
    return L


def render_md(res: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append("# v4 再学習の評価（全 4 セット・全件）\n")
    cfg = res.get("config", {})
    L.append(f"- 実行時間: {res.get('elapsed_s', 0):.0f}s")
    L.append(f"- 実行構成: workers={cfg.get('workers')} threads={cfg.get('threads')} "
             f"providers={cfg.get('providers')} beam={cfg.get('beam')}")
    L.append("- 校正: `logs/retrain_v4/tuned.json`（dev 500 文 = `data/valid_v3.jsonl` "
             "から評価 4 セット重複除外、ハイパーパラメータは dev でのみ選択）\n")
    models = ["baseline", "v4a", "v4b"]
    L.extend(_training_section())

    for kind, sets in res["sets"].items():
        L.append(f"## アセット: `{kind}`\n")
        L.append(f"校正値: delta={res['tuned'][kind]['delta']}, "
                 + ", ".join(f"{m}: beta={v['beta']}/bias={v['bias']}"
                             for m, v in res["tuned"][kind]["models"].items()) + "\n")
        for stage in ("B", "C"):
            L.append(f"### Stage {stage}\n")
            L.extend(_table(sets, models, stage))
            L.append("")
        L.append("### Stage B/C の差分（v4a/v4b − baseline）\n")
        L.append("| セット | 段 | v4a Δacc | v4b Δacc | v4a Δcer | v4b Δcer |")
        L.append("|---|---|---|---|---|---|")
        for set_name, e in sets.items():
            for stage in ("B", "C"):
                base = e[stage].get("baseline", {})
                if not base or "sent_acc" not in base:
                    continue
                cells = [f"| {set_name} | {stage} "]
                for m in ("v4a", "v4b"):
                    sm = e[stage].get(m, {})
                    cells.append(f"| {sm['sent_acc'] - base['sent_acc']:+.2f} "
                                 if sm else "| - ")
                for m in ("v4a", "v4b"):
                    sm = e[stage].get(m, {})
                    cells.append(f"| {sm['cer'] - base['cer']:+.2f} " if sm else "| - ")
                L.append("".join(cells) + "|")
        L.append("")

    L.append("## レイテンシ（CPU 参考値, 200 文）\n")
    L.append("| アセット | 構成 | mean | p50 | p95 |")
    L.append("|---|---|---|---|---|")
    for kind, d in res.get("latency", {}).items():
        for name, lm in d.items():
            L.append(f"| {kind} | {name} | {lm['mean']} | {lm['p50']} | {lm['p95']} |")
    L.append("")
    L.append("（レイテンシは各モデルを単独で 1 プロセス実行したときの実測値。"
             "1 スレッド CPU なので端末実機より遅い絶対値になるが、モデル間の比較は有効。）\n")

    if res.get("int8_check"):
        chk = res["int8_check"]
        L.append(f"## int8 の再現性チェック（wiki2000 先頭 {chk.get('num')} 文, CPU）\n")
        L.append("| アセット | 精度 | sent_acc | 文数 |")
        L.append("|---|---|---|---|")
        for kind, d in chk.items():
            if not isinstance(d, dict):
                continue
            for label, v in d.items():
                L.append(f"| {kind} | {label} | {v['sent_acc']:.2f} | {v['num']} |")
        L.append("")

    L.append("## 文字順認識の確認（同訓異字・アナグラムの logit 差）\n")
    for mname, pr in res.get("order_probe", {}).items():
        L.append(f"### {mname}（|差|>0: {pr['n_nonzero_diff']}/{pr['n_pairs']}）\n")
        L.append("| 読み | A | B | 種別 | logit A | logit B | 差 |")
        L.append("|---|---|---|---|---|---|---|")
        for it in pr["pairs"]:
            L.append(
                f"| {it['reading']} | {it['a']} | {it['b']} | {it['note']} | "
                f"{it['logit_a']} | {it['logit_b']} | {it['diff']:+.4f} |"
            )
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
