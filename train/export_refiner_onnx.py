"""Phase 2 Refiner（SurfaceRefiner）を ONNX opset 17 へ書き出し、int8 量子化・検証する。

入出力契約（Android 実装と 100% 一致させる。設計書 §2.4）::

    inputs : input_ids      int64[batch, seq]
             attention_mask int64[batch, seq]
             starts         int64[batch, spans]
             ends           int64[batch, spans]
             cand_ids       int64[batch, spans, K, S]
             cand_mask      int64[batch, spans, K, S]
    outputs: err_logits     float32[batch, spans]
             cand_logits    float32[batch, spans, K]

``gamma_cand`` / ``max_ctx`` / ``sep_id`` / ``mask_id`` / ``arch`` / ``layer_select`` /
``k`` / ``cand_len`` は ``custom_metadata_map`` に埋め込む（Android 側はこれを読んで
Cost-Fused 統合と入力長を決める）。

異なる動的形状 2 パターンで PyTorch vs ONNX fp32 の数値一致（``max |diff| < 1e-4``）を
検証し、int8 の動作と ``B=1`` CPU 平均レイテンシも表示する。

使い方:
    uv run python -m train.export_refiner_onnx \\
        --checkpoint logs/refiner/student_pretrained-1l.pt \\
        --fp32-out logs/refiner/refiner_fp32.onnx \\
        --out logs/refiner/refiner_int8.onnx
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    REFINER_MAX_CTX,
    PRETRAINED_NAME,
    InferenceRefiner,
    build_surface_refiner,
)

# 数値一致の許容誤差（fp32 のみ。int8 は量子化誤差があるので別枠で表示）
TOL = 1e-4


def make_dummy_inputs(
    batch: int,
    seq: int,
    spans: int,
    k: int,
    cand_len: int,
    vocab_size: int,
    *,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """動的形状検証用のダミー入力（``starts < ends`` と区間の非重複を保証する）。"""
    rng = np.random.default_rng(seed)
    input_ids = rng.integers(5, vocab_size, size=(batch, seq), dtype=np.int64)
    attention_mask = np.ones((batch, seq), dtype=np.int64)

    # [2, seq-2] を spans+1 個の境界に等分割し、隣接境界を 1 スパンにする
    lo, hi = 2, seq - 2
    bounds = np.linspace(lo, hi, spans + 1).astype(np.int64)
    starts = np.repeat(bounds[:-1][None, :], batch, axis=0)
    ends = np.repeat(bounds[1:][None, :], batch, axis=0)
    # 念のため「区間が空」にならないように最低 1 トークンを保証する
    ends = np.maximum(ends, starts + 1)

    cand_ids = rng.integers(5, vocab_size, size=(batch, spans, k, cand_len), dtype=np.int64)
    cand_mask = np.ones((batch, spans, k, cand_len), dtype=np.int64)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "starts": starts,
        "ends": ends,
        "cand_ids": cand_ids,
        "cand_mask": cand_mask,
    }


def _torch_inputs(feed: Dict[str, np.ndarray]) -> Tuple[torch.Tensor, ...]:
    return tuple(torch.from_numpy(feed[name]) for name in _INPUT_NAMES)


_INPUT_NAMES = ["input_ids", "attention_mask", "starts", "ends", "cand_ids", "cand_mask"]
_DYNAMIC_AXES = {
    "input_ids": {0: "batch", 1: "seq"},
    "attention_mask": {0: "batch", 1: "seq"},
    "starts": {0: "batch", 1: "spans"},
    "ends": {0: "batch", 1: "spans"},
    "cand_ids": {0: "batch", 1: "spans"},
    "cand_mask": {0: "batch", 1: "spans"},
    "err_logits": {0: "batch", 1: "spans"},
    "cand_logits": {0: "batch", 1: "spans"},
}


def attach_metadata(onnx_path: str, meta: Dict[str, object]) -> None:
    """``custom_metadata_map`` に値を書き込む（既存キーは上書き）。"""
    model = onnx.load(onnx_path)
    existing = {p.key: p for p in model.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = str(v)
        else:
            prop = model.metadata_props.add()
            prop.key = str(k)
            prop.value = str(v)
    onnx.save(model, onnx_path)


def bench_b1(sess: ort.InferenceSession, feed: Dict[str, np.ndarray], runs: int = 30) -> float:
    """``B=1`` の CPU 平均レイテンシ（ms）を測る（ウォームアップ付き）。"""
    for _ in range(5):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, feed)
    return (time.perf_counter() - t0) * 1000.0 / runs


def main() -> None:
    ap = argparse.ArgumentParser(description="SurfaceRefiner の ONNX 書き出し・int8 量子化")
    ap.add_argument("--checkpoint", required=True, help="学習済み .pt（train_surface_refiner.py の出力）")
    ap.add_argument("--fp32-out", default="logs/refiner/refiner_fp32.onnx")
    ap.add_argument("--out", default="logs/refiner/refiner_int8.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quant", action="store_true", help="int8 量子化をスキップして fp32 のみ出力")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "scratch-tiny")
    vocab_size = int(ck.get("vocab_size", 7027))
    model_name = ck.get("model_name", PRETRAINED_NAME)
    layer_select = ck.get("layer_select", "first")
    max_ctx = int(ck.get("max_ctx", REFINER_MAX_CTX))
    sep_id = int(ck.get("sep_id", 3))
    mask_id = int(ck.get("mask_id", 4))
    k = int(ck.get("k", MAX_K))
    cand_len = int(ck.get("cand_len", MAX_CAND_LEN))
    gamma_cand = float(ck.get("gamma_cand", 1.0))

    model = build_surface_refiner(
        arch,
        vocab_size=vocab_size,
        model_name=model_name,
        layer_select=layer_select,
        max_cand_len=cand_len,
    )
    model.load_state_dict(ck["model"])
    model.eval()
    net = InferenceRefiner(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"checkpoint: {args.checkpoint} arch={arch} params={n_params/1e6:.2f}M "
        f"gamma_cand={gamma_cand:.4f} k={k} cand_len={cand_len} "
        f"sep_id={sep_id} mask_id={mask_id} max_ctx={max_ctx}",
        flush=True,
    )
    del ck

    # 動的形状パターン（1 つ目で書き出し、2 つ目で動的軸の健全性を確認する）
    shapes = [(1, 40, 6), (1, 64, 12)]
    feeds = [make_dummy_inputs(b, s, w, k, cand_len, vocab_size, seed=i) for i, (b, s, w) in enumerate(shapes)]

    os.makedirs(os.path.dirname(args.fp32_out) or ".", exist_ok=True)
    with torch.no_grad():
        refs = [net(*_torch_inputs(f)) for f in feeds]

    torch.onnx.export(
        net,
        _torch_inputs(feeds[0]),
        args.fp32_out,
        input_names=_INPUT_NAMES,
        output_names=["err_logits", "cand_logits"],
        dynamic_axes=_DYNAMIC_AXES,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    meta = {
        "arch": arch,
        "vocab_size": vocab_size,
        "gamma_cand": f"{gamma_cand:.6f}",
        "max_ctx": max_ctx,
        "sep_id": sep_id,
        "mask_id": mask_id,
        "layer_select": layer_select,
        "k": k,
        "cand_len": cand_len,
        "opset": args.opset,
    }
    attach_metadata(args.fp32_out, meta)
    fp_mb = os.path.getsize(args.fp32_out) / 1e6

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp = ort.InferenceSession(
        args.fp32_out, sess_options=opts, providers=["CPUExecutionProvider"]
    )

    worst = 0.0
    for (b, s, w), feed, ref in zip(shapes, feeds, refs):
        out = sess_fp.run(None, feed)
        err_diff = float(np.max(np.abs(ref[0].numpy() - out[0])))
        cand_diff = float(np.max(np.abs(ref[1].numpy() - out[1])))
        worst = max(worst, err_diff, cand_diff)
        print(
            f"  fp32 一致 (B={b},L={s},W={w}): err max|diff|={err_diff:.2e} "
            f"cand max|diff|={cand_diff:.2e}",
            flush=True,
        )
    status = "OK" if worst < TOL else "NG"
    print(f"fp32: {args.fp32_out} ({fp_mb:.1f}MB) 動的形状 2 パターン最大差 {worst:.2e} [{status}]", flush=True)

    if args.no_quant:
        print("int8 量子化はスキップしました（--no-quant）", flush=True)
        return

    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    quantize_dynamic(
        args.fp32_out,
        args.out,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    attach_metadata(args.out, meta)
    q_mb = os.path.getsize(args.out) / 1e6

    sess_q = ort.InferenceSession(
        args.out, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    for (b, s, w), feed, ref in zip(shapes, feeds, refs):
        out = sess_q.run(None, feed)
        err_diff = float(np.max(np.abs(ref[0].numpy() - out[0])))
        cand_diff = float(np.max(np.abs(ref[1].numpy() - out[1])))
        print(
            f"  int8 動作 (B={b},L={s},W={w}): err max|diff|={err_diff:.4f} "
            f"cand max|diff|={cand_diff:.4f}",
            flush=True,
        )

    # B=1 の実運用形状（文脈 32 + 表記 40 程度）でレイテンシを測る
    b1 = make_dummy_inputs(1, 48, 8, k, cand_len, vocab_size, seed=99)
    ms_fp = bench_b1(sess_fp, b1)
    ms_q = bench_b1(sess_q, b1)
    print(
        f"int8: {args.out} ({q_mb:.1f}MB, fp32 {fp_mb:.1f}MB) "
        f"cpu B=1 (L=48,W=8): fp32={ms_fp:.2f}ms int8={ms_q:.2f}ms",
        flush=True,
    )
    print("metadata:", meta, flush=True)


if __name__ == "__main__":
    main()
