"""量子化済み ONNX から ``train_surface_refiner.py`` 用の ``.pt`` を復元する。

    python -m train.import_refiner_onnx --onnx <surface_refiner.onnx> --out <refiner.pt>

用途は FT の開始点づくり。出荷物は int8 の ``.onnx`` だけで学習用 ``.pt`` が残っていないため、
ONNX の初期化子から重みを逆算してチェックポイント形式に戻す。

逆算の根拠:

- ``torch.onnx.export`` はモジュール名をノード名に残す。量子化（``MatMulInteger``）された層は
  ``/encoder/layers.0/attn/Wqkv/MatMul_quant`` の形で名前が残り、重みは
  ``onnx::MatMul_<id>_quantized`` / ``_scale`` / ``_zero_point`` の 3 つ組で入っている。
  ``(q - zero_point) * scale`` で元の float 重みに戻せる（``q`` は ``[in, out]``）。
- 量子化から除外された層は fp32 の初期化子のまま残る。
- ``path_w_*`` と ``gamma_cand`` はメタデータに ``exp`` 後の値が入っているので ``log`` で戻す。

量子化誤差は残る（float16 ではなく int8 由来）ため、復元した重みは出荷物そのものではなく近似。
FT の開始点としては十分で、``--import-refiner-onnx`` 相当の用途を想定している。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import build_surface_refiner  # noqa: E402

#: ONNX のデータ型 -> numpy
_DTYPE = {1: "float32", 2: "uint8", 3: "int8", 10: "float16", 11: "float64"}


def _load_onnx(path: Path):
    import onnx

    return onnx.load(str(path), load_external_data=False)


def _array(tensor):
    import numpy as np
    from onnx import numpy_helper

    return np.asarray(numpy_helper.to_array(tensor))


def _semantic_weights(graph) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """名前が残っている初期化子を集める。

    戻り値は ``(直接使える重み, 量子化 3 つ組)``。3 つ組は ``(base, (q, scale, zero))``。
    """
    import numpy as np

    direct: Dict[str, Any] = {}
    groups: Dict[str, Dict[str, Any]] = {}
    for tensor in graph.initializer:
        name = tensor.name
        if name.startswith("onnx::"):
            continue
        for suffix in ("_quantized", "_scale", "_zero_point"):
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                groups.setdefault(base, {})[suffix[1:]] = tensor
                break
        else:
            if name.startswith("refiner."):
                direct[name[len("refiner.") :]] = _array(tensor)

    quantized: Dict[str, Any] = {}
    for base, parts in groups.items():
        if "quantized" not in parts or "scale" not in parts:
            continue
        if base.startswith("refiner.path_head."):
            # Linear 重みはノード名から復元する（``Gemm`` 名でも ``(in, out)`` で入る）
            continue
        q = _array(parts["quantized"]).astype(np.float32)
        scale = _array(parts["scale"]).astype(np.float32)
        zero = (
            _array(parts["zero_point"]).astype(np.float32)
            if "zero_point" in parts
            else np.zeros_like(scale)
        )
        if scale.ndim == 0:
            w = (q - float(zero)) * float(scale)
        else:
            # 重みは (in, out)。scale / zero_point は out 方向の 1 次元。
            w = (q - zero.reshape((1,) * (q.ndim - 1) + (-1,))) * scale.reshape(
                (1,) * (q.ndim - 1) + (-1,)
            )
        quantized[base[len("refiner.") :]] = w
    return direct, quantized


def _quantized_matmul_weights(graph) -> Dict[str, Any]:
    """``MatMulInteger`` の重みを ``(out, in)`` の float 重みへ戻す。"""
    import numpy as np

    init = {t.name: t for t in graph.initializer}
    out: Dict[str, Any] = {}
    for node in graph.node:
        if node.op_type != "MatMulInteger":
            continue
        q = init.get(node.input[1])
        scale = init.get(node.input[1].replace("_quantized", "_scale"))
        zero = init.get(node.input[1].replace("_quantized", "_zero_point"))
        if q is None or scale is None:
            continue
        weight = _array(q).astype(np.float32)
        s = _array(scale).astype(np.float32)
        z = _array(zero).astype(np.float32) if zero is not None else np.zeros_like(s)
        weight = (weight - z.reshape(1, -1)) * s.reshape(1, -1)
        name = _param_name(node.name)
        if name:
            out[name] = weight.T.copy()
    return out


def _fp32_matmul_weights(graph) -> Dict[str, Any]:
    """量子化されずに残った ``MatMul`` の重みを ``(out, in)`` へ戻す。"""
    init = {t.name: t for t in graph.initializer}
    out: Dict[str, Any] = {}
    for node in graph.node:
        if node.op_type != "MatMul":
            continue
        tensor = init.get(node.input[1])
        if tensor is None:
            continue
        if int(tensor.data_type) != 1:
            continue
        name = _param_name(node.name)
        if name:
            out[name] = _array(tensor).T.copy()
    return out


def _param_name(node_name: str) -> str | None:
    """ONNX のノード名から PyTorch のパラメータ名を作る。

    ``/encoder/layers.0/attn/Wqkv/MatMul_quant`` -> ``encoder.layers.0.attn.Wqkv.weight``
    ``/path_head/path_head.0/Gemm_MatMul_quant`` -> ``path_head.0.weight``
    ``/read_proj/MatMul`` -> ``read_proj.weight``
    重みを持たない MatMul（``attn/MatMul`` など）は ``None``。
    """
    name = node_name.strip("/").replace("/", ".")
    for tail in (".MatMul_quant", ".Gemm_MatMul_quant", ".MatMul"):
        if name.endswith(tail):
            name = name[: -len(tail)]
            break
    else:
        return None
    if name.endswith(".attn") or name in {"Mul", "MatMul"}:
        return None
    # ``/err_head/err_head.0/MatMul`` -> ``err_head.err_head.0`` の重複を畳む。
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == parts[1]:
        parts = parts[1:]
        name = ".".join(parts)
    return f"{name}.weight"


def _metadata(model) -> Dict[str, str]:
    return {str(p.key): str(p.value) for p in model.metadata_props}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", required=True, help="復元元の surface_refiner.onnx")
    ap.add_argument("--out", required=True, help="書き出す .pt")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    import torch

    model_proto = _load_onnx(Path(args.onnx))
    meta = _metadata(model_proto)
    graph = model_proto.graph

    arch = meta.get("arch", "modernbert-70m")
    model_name = meta.get("model_name", "")
    vocab_size = int(meta.get("vocab_size", 102400))
    k = int(meta.get("k", 8))
    cand_len = int(meta.get("cand_len", 12))
    max_ctx = int(meta.get("max_ctx", 32))
    max_read_len = int(meta.get("max_read_len", 16))
    max_right_ctx = int(meta.get("max_right_ctx", 16))
    mid_no_sep = meta.get("mid_no_sep", "0").strip() == "1"
    use_reading_emb = meta.get("has_reading_emb", "0").strip() == "1"
    layer_select = meta.get("layer_select", "first")
    span_dropout = float(meta.get("span_dropout", 0.0))
    cand_emb_norm = meta.get("cand_emb_norm", "0").strip() == "1"
    use_path_head = meta.get("has_path_head", "0").strip() == "1"

    model = build_surface_refiner(
        arch,
        vocab_size=vocab_size,
        model_name=model_name,
        layer_select=layer_select,
        max_cand_len=cand_len,
        span_dropout=span_dropout,
        cand_emb_norm=cand_emb_norm,
        mask_token_id=int(meta.get("mask_token_id", meta.get("mask_id", 5))),
        use_reading_emb=use_reading_emb,
        max_read_len=max_read_len,
        use_path_head=use_path_head,
    )

    state = model.state_dict()
    direct, quantized = _semantic_weights(graph)
    matmul_q = _quantized_matmul_weights(graph)
    matmul_f = _fp32_matmul_weights(graph)

    restored: Dict[str, Any] = {}
    for source in (direct, quantized, matmul_q, matmul_f):
        for name, value in source.items():
            if name in state:
                restored[name] = value

    missing = [name for name in state if name not in restored and name not in {"emb.weight"}]
    loaded: Dict[str, torch.Tensor] = {}
    for name, value in restored.items():
        tensor = torch.from_numpy(value).to(state[name].dtype)
        if tuple(tensor.shape) != tuple(state[name].shape):
            raise SystemExit(
                f"{name}: 形状が合いません model={tuple(state[name].shape)} onnx={tuple(tensor.shape)}"
            )
        loaded[name] = tensor
    for name in missing:
        if not name.startswith(("log_", "path_head.", "err_head.", "cand_head.")):
            raise SystemExit(f"{name}: ONNX から復元できませんでした")
    # 未復元（ONNX に存在しない）パラメータはそのまま。

    model.load_state_dict(loaded, strict=False)

    # 融合スカラーはメタデータ（exp 後）から log で戻す。
    def _scalar(key: str, attr: str) -> None:
        if key not in meta:
            return
        value = float(meta[key])
        if value <= 0:
            return
        with torch.no_grad():
            getattr(model, attr).fill_(math.log(value))

    _scalar("gamma_cand", "log_gamma_cand")
    if use_path_head:
        _scalar("path_w_cost", "log_path_w_cost")
        _scalar("path_w_head", "log_path_w_head")
        _scalar("path_w_err", "log_path_w_err")
        _scalar("path_w_cand", "log_path_w_cand")

    checkpoint = {
        "model": model.state_dict(),
        "arch": arch,
        "model_name": model_name,
        "vocab_type": meta.get("vocab_type", "subword"),
        "tokenizer": meta.get("tokenizer", model_name),
        "vocab_size": vocab_size,
        "k": k,
        "cand_len": cand_len,
        "max_ctx": max_ctx,
        "max_read_len": max_read_len,
        "max_right_ctx": max_right_ctx,
        "mid_no_sep": mid_no_sep,
        "use_reading_emb": use_reading_emb,
        "layer_select": layer_select,
        "span_dropout": span_dropout,
        "cand_emb_norm": cand_emb_norm,
        "mask_token_id": int(meta.get("mask_token_id", meta.get("mask_id", 5))),
        "use_path_head": use_path_head,
        "gamma_cand": float(meta.get("gamma_cand", 1.0)),
        "path_w_cost": float(meta.get("path_w_cost", 1.0)),
        "path_w_head": float(meta.get("path_w_head", 1.0)),
        "path_w_err": float(meta.get("path_w_err", 0.5)),
        "path_w_cand": float(meta.get("path_w_cand", 0.5)),
    }
    torch.save(checkpoint, args.out)

    if not args.quiet:
        print(f"restored {len(loaded)} tensors from {args.onnx}")
        if missing:
            print(f"kept default (not in ONNX): {', '.join(sorted(missing))}")
        print(f"wrote {args.out} arch={arch} path_head={use_path_head}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
