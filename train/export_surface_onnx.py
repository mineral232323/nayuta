"""Phase 1 表記文リランカー（SurfaceReranker）を ONNX へ書き出し、int8 量子化・検証する。

入出力契約（Android `SurfaceReranker.kt` と 100% 一致）:
  inputs : input_ids      int64[batch, seq]
           attention_mask int64[batch, seq]
  outputs: scores         float32[batch]

学習済みの統合重み ``gamma`` は ONNX の ``custom_metadata_map["gamma"]`` にも埋め込む。

使い方:
    uv run python -m train.export_surface_onnx \
        --checkpoint logs/surface/student_6l.pt \
        --fp32-out logs/surface/surface_reranker_fp32.onnx \
        --out android/app/src/main/assets/model/surface_reranker.onnx
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_reranker import (  # noqa: E402
    MAX_CTX_LEN,
    PRETRAINED_NAME,
    SurfaceReranker,
    build_surface_reranker,
)


class ExportWrapper(nn.Module):
    """``SurfaceReranker`` をそのまま ONNX に載せるための薄いラッパー。

    プーリング（``cls`` / ``cls_surf_mean_max``）の違いを透過的に反映するため、
    ヘッドやプーリングをここで組み直さず [SurfaceReranker.forward] に委譲する。
    """

    def __init__(self, reranker: SurfaceReranker):
        super().__init__()
        self.reranker = reranker

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.reranker(input_ids, attention_mask)


def _attach_metadata(onnx_path: str, meta: dict) -> None:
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


def _bench_session(sess: ort.InferenceSession, batch: int, seq: int, vocab_size: int, runs: int = 30) -> float:
    ids = np.random.randint(0, vocab_size, size=(batch, seq), dtype=np.int64)
    mask = np.ones((batch, seq), dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": mask}
    for _ in range(5):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, feed)
    return (time.perf_counter() - t0) * 1000.0 / runs


def main() -> None:
    ap = argparse.ArgumentParser(description="SurfaceReranker の ONNX 書き出し・int8 量子化")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fp32-out", default="logs/surface/surface_reranker_fp32.onnx")
    ap.add_argument("--out", default="android/app/src/main/assets/model/surface_reranker.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quant", action="store_true", help="int8 量子化をスキップして fp32 のみ出力")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "scratch-small")
    vocab_size = int(ck.get("vocab_size", 7027))
    model_name = ck.get("model_name", PRETRAINED_NAME)
    gamma = float(ck.get("gamma", 1.0))
    # 旧 v1 チェックポイントには pooling 等が無いので、その場合は v1 互換の
    # "cls" プーリング・[SEP]=2・layer_select="first" として読み込む。
    pooling = ck.get("pooling", "cls")
    sep_id = int(ck.get("sep_id", 2))
    layer_select = ck.get("layer_select", "first")
    max_ctx = int(ck.get("max_ctx", MAX_CTX_LEN))

    model = build_surface_reranker(
        arch,
        vocab_size=vocab_size,
        model_name=model_name,
        pooling=pooling,
        sep_id=sep_id,
        layer_select=layer_select,
    )
    model.load_state_dict(ck["model"])
    model.eval()
    net = ExportWrapper(model).eval()

    dummy_ids = torch.randint(0, vocab_size, (6, 48), dtype=torch.long)
    dummy_mask = torch.ones((6, 48), dtype=torch.long)
    with torch.no_grad():
        ref = net(dummy_ids, dummy_mask).numpy()

    os.makedirs(os.path.dirname(args.fp32_out) or ".", exist_ok=True)
    torch.onnx.export(
        net,
        (dummy_ids, dummy_mask),
        args.fp32_out,
        input_names=["input_ids", "attention_mask"],
        output_names=["scores"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "scores": {0: "batch"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    meta = {
        "arch": arch,
        "hidden": model.hidden,
        "vocab_size": vocab_size,
        "gamma": f"{gamma:.6f}",
        "pooling": pooling,
        "max_ctx": max_ctx,
    }
    _attach_metadata(args.fp32_out, meta)
    fp_mb = os.path.getsize(args.fp32_out) / 1e6

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp = ort.InferenceSession(args.fp32_out, sess_options=opts, providers=["CPUExecutionProvider"])
    out_fp = sess_fp.run(
        None,
        {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()},
    )[0]
    fp_diff = float(np.max(np.abs(ref - out_fp)))
    print(f"fp32: {args.fp32_out} ({fp_mb:.1f}MB) max_diff={fp_diff:.2e} gamma={gamma:.4f}")

    if args.no_quant:
        return

    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    quantize_dynamic(args.fp32_out, args.out, weight_type=QuantType.QInt8)
    _attach_metadata(args.out, meta)

    sess_q = ort.InferenceSession(args.out, sess_options=opts, providers=["CPUExecutionProvider"])
    out_q = sess_q.run(
        None,
        {"input_ids": dummy_ids.numpy(), "attention_mask": dummy_mask.numpy()},
    )[0]
    q_diff = float(np.max(np.abs(ref - out_q)))
    q_mb = os.path.getsize(args.out) / 1e6
    ms_fp = _bench_session(sess_fp, batch=6, seq=48, vocab_size=vocab_size)
    ms_q = _bench_session(sess_q, batch=6, seq=48, vocab_size=vocab_size)
    print(
        f"int8: {args.out} ({q_mb:.1f}MB, fp32 {fp_mb:.1f}MB) "
        f"max_diff={q_diff:.4f} cpu(B=6,L=48): fp32={ms_fp:.1f}ms int8={ms_q:.1f}ms"
    )


if __name__ == "__main__":
    main()
