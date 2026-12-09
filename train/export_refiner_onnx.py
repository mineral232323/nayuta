"""Phase 2 Refiner（SurfaceRefiner）を ONNX opset 17 へ書き出し、int8 量子化・検証する。

入出力契約（Android 実装と 100% 一致させる。設計書 §2.4）::

    inputs : input_ids      int64[batch, seq]
             attention_mask int64[batch, seq]
             starts         int64[batch, spans]
             ends           int64[batch, spans]
             cand_ids       int64[batch, spans, K, S]
             cand_mask      int64[batch, spans, K, S]
             read_ids       int64[batch, spans, R]   # 読み埋め込みありのときだけ（8 入力）
             read_mask      int64[batch, spans, R]
    outputs: err_logits     float32[batch, spans]
             cand_logits    float32[batch, spans, K]
             path_logits    float32[batch]        # 経路スコアヘッドありのときだけ（3 出力）

``gamma_cand`` / ``max_ctx`` / ``cls_id`` / ``sep_id`` / ``mask_id`` / ``pad_id`` /
``unk_id`` / ``arch`` / ``model_name`` / ``vocab_type`` / ``layer_select`` / ``k`` /
``cand_len`` / ``span_dropout`` / ``mask_token_id`` / ``cand_emb_norm`` /
``has_reading_emb`` / ``max_read_len`` / ``mid_no_sep`` / ``max_right_ctx`` /
``has_path_head`` / ``path_w_cost`` / ``path_w_head`` / ``path_w_err`` / ``path_w_cand`` は
``custom_metadata_map`` に埋め込む（Android 側はこれを読んで Cost-Fused 統合・入力長・
トークナイザの有無・入力フォーマット・経路融合式を決める）。

異なる動的形状 3 パターン（うち 1 つはスパン内に ``<mask>`` を混ぜる）で
PyTorch vs ONNX fp32 の数値一致（``max |diff| < 1e-4``）を検証し、int8 は
「出力ヘッドのみ除外」と「出力ヘッド + 埋め込み（Gather）を除外」の 2 版を作って
誤差とサイズを実測し、``--cand-tol`` を満たす小さい方を ``--out`` に採用する。
head_only 版は ``*.headonly.onnx`` として常に残す（端末での比較用）。
最後に ``B=1`` CPU の平均レイテンシを表示する。

Phase C（``--exclude-mlp-wo`` 指定時のみ。既定は従来と完全に同一挙動）:

- ``mlp/Wo``（ModernBERT の出力射影）を量子化から除外した ``*.nomlpwo.onnx`` も
  作って検証し、採用候補に加える（``*.nomlpwo.onnx`` は比較用に必ず残す）
- 経路スコアヘッド（``use_path_head``）付きチェックポイントは
  ``output_names = ["err_logits", "cand_logits", "path_logits"]`` の 3 出力になり、
  メタデータに ``has_path_head`` / ``path_w_*`` を書き込む。fp32 一致検証・int8
  誤差計測も 3 出力すべてで行う

使い方:
    uv run python -m train.export_refiner_onnx \\
        --checkpoint logs/refiner/student_pretrained-1l.pt \\
        --fp32-out logs/refiner/refiner_fp32.onnx \\
        --out logs/refiner/refiner_int8.onnx
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    MAX_READ_LEN,
    REFINER_MAX_CTX,
    REFINER_MAX_RIGHT_CTX,
    PRETRAINED_NAME,
    InferenceRefiner,
    InferenceRefinerWithRead,
    build_surface_refiner,
    load_refiner_vocab,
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
    mask_token_id: int = 0,
    mask_span_prob: float = 0.0,
    read_len: int = 0,
) -> Dict[str, np.ndarray]:
    """動的形状検証用のダミー入力（``starts < ends`` と区間の非重複を保証する）。

    ``mask_token_id > 0`` かつ ``mask_span_prob > 0`` のときは、``mask_span_prob`` の
    確率で選んだスパンを丸ごと ``<mask>`` トークンで埋める（``surface_refiner`` の
    ``is_mask`` 分岐を ONNX でも通すため）。

    ``read_len > 0`` のときは読み埋め込み用の ``read_ids`` / ``read_mask``
    （``(batch, spans, read_len)``、末尾はパディングでマスク 0）も作る。
    """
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

    if mask_token_id > 0 and mask_span_prob > 0.0:
        pick = rng.random((batch, spans)) < float(mask_span_prob)
        for b in range(batch):
            for w in range(spans):
                if pick[b, w]:
                    input_ids[b, int(starts[b, w]) : int(ends[b, w])] = int(mask_token_id)

    cand_ids = rng.integers(5, vocab_size, size=(batch, spans, k, cand_len), dtype=np.int64)
    cand_mask = np.ones((batch, spans, k, cand_len), dtype=np.int64)
    feed = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "starts": starts,
        "ends": ends,
        "cand_ids": cand_ids,
        "cand_mask": cand_mask,
    }
    if read_len > 0:
        read_ids = rng.integers(5, vocab_size, size=(batch, spans, read_len), dtype=np.int64)
        read_mask = np.ones((batch, spans, read_len), dtype=np.int64)
        # スパンごとに有効長を 1〜read_len にしてパディング位置のマスクを 0 にする
        for b in range(batch):
            for w in range(spans):
                n = int(rng.integers(1, read_len + 1))
                read_mask[b, w, n:] = 0
                read_ids[b, w, n:] = 0
        feed["read_ids"] = read_ids
        feed["read_mask"] = read_mask
    return feed


def _torch_inputs(
    feed: Dict[str, np.ndarray], names: Optional[Sequence[str]] = None
) -> Tuple[torch.Tensor, ...]:
    """feed から ONNX 入力順にテンソルを取り出す（``names`` 省略時は 6 入力）。"""
    use = _INPUT_NAMES if names is None else list(names)
    return tuple(torch.from_numpy(feed[name]) for name in use)


def _as_output_list(x: object) -> list:
    """ラッパーの戻り値（2 出力 / 3 出力のタプル）を出力ごとのリストにする。"""
    return list(x) if isinstance(x, (tuple, list)) else [x]


def _max_diffs(ref: Sequence[object], out: Sequence[np.ndarray]) -> list:
    """出力ごとの ``max |ref - onnx|`` を並べる（2 出力 / 3 出力で共通）。"""
    return [
        float(np.max(np.abs(np.asarray(r, dtype=np.float32) - np.asarray(o, dtype=np.float32))))
        for r, o in zip(ref, out)
    ]



# 入力名の並びは Android 実装と 1:1 で対応させる（読み埋め込みありは 8 入力）
_INPUT_NAMES = ["input_ids", "attention_mask", "starts", "ends", "cand_ids", "cand_mask"]
_INPUT_NAMES_READ = _INPUT_NAMES + ["read_ids", "read_mask"]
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
# 読み埋め込みあり（8 入力）の動的軸。``read_ids`` / ``read_mask`` は (B, W, R) で
# 先頭 2 軸だけ動的（R は ``max_read_len`` 固定 = Android のバッファ長と一致）。
_DYNAMIC_AXES_READ = dict(_DYNAMIC_AXES)
_DYNAMIC_AXES_READ.update(
    {
        "read_ids": {0: "batch", 1: "spans"},
        "read_mask": {0: "batch", 1: "spans"},
    }
)

# 出力名（2 出力 = 従来 / 3 出力 = Phase C の経路スコアヘッド付き）
_OUTPUT_NAMES = ["err_logits", "cand_logits"]
_OUTPUT_NAMES_PATH = _OUTPUT_NAMES + ["path_logits"]
# Phase C の動的軸。``path_logits`` は ``(batch,)`` なので 0 軸だけ動的。
# 2 出力モデルの書き出しに ``path_logits`` を混ぜると「未知の名前」警告が出るため、
# 経路スコアヘッド付きのときだけ :func:`dynamic_axes_for` で合成する。
_DYNAMIC_AXES_PATH = dict(_DYNAMIC_AXES)
_DYNAMIC_AXES_PATH.update({"path_logits": {0: "batch"}})
_DYNAMIC_AXES_READ_PATH = dict(_DYNAMIC_AXES_READ)
_DYNAMIC_AXES_READ_PATH.update({"path_logits": {0: "batch"}})


def dynamic_axes_for(use_reading_emb: bool, has_path_head: bool) -> Dict[str, Dict[int, str]]:
    """入出力構成に応じた ``dynamic_axes`` を返す（既定は従来と同一の 2 出力版）。"""
    if use_reading_emb:
        return _DYNAMIC_AXES_READ_PATH if has_path_head else _DYNAMIC_AXES_READ
    return _DYNAMIC_AXES_PATH if has_path_head else _DYNAMIC_AXES


def output_names_for(has_path_head: bool) -> list:
    """出力名の並びを返す（Android 実装はこの順で読む）。"""
    return list(_OUTPUT_NAMES_PATH if has_path_head else _OUTPUT_NAMES)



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


def quantize_variant(
    src: str,
    dst: str,
    *,
    per_channel: bool = True,
    exclude_heads: bool = True,
    exclude_gather: bool = False,
    exclude_mlp_wo: bool = False,
) -> Tuple[int, int]:
    """``dst`` に int8 動的量子化し、除外した ``(ヘッド数, Gather 数)`` を返す。

    ``exclude_heads`` は ``cand_*`` / ``err_*`` / ``path_*`` / ``read_*`` の
    MatMul / Gemm（出力ヘッド）を、``exclude_gather`` は埋め込み（``Gather``）を
    量子化対象から外す。``exclude_mlp_wo``（Phase C・既定 False）を立てると
    ``mlp/Wo``（ModernBERT の出力射影）も除外する（既定では従来と同一挙動）。
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(src)
    heads = (
        [
            n.name
            for n in model.graph.node
            if n.op_type in ("MatMul", "Gemm")
            and (
                "cand_" in n.name
                or "err_" in n.name
                or "read_" in n.name
                or "path_" in n.name
            )
        ]
        if exclude_heads
        else []
    )
    gathers = [n.name for n in model.graph.node if n.op_type == "Gather"] if exclude_gather else []
    wo = (
        [
            n.name
            for n in model.graph.node
            if n.op_type in ("MatMul", "Gemm") and "/mlp/Wo/" in n.name
        ]
        if exclude_mlp_wo
        else []
    )
    del model
    quantize_dynamic(
        src,
        dst,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        nodes_to_exclude=(heads + gathers + wo) or None,
    )
    return len(heads), len(gathers)


def main() -> None:
    ap = argparse.ArgumentParser(description="SurfaceRefiner の ONNX 書き出し・int8 量子化")
    ap.add_argument("--checkpoint", required=True, help="学習済み .pt（train_surface_refiner.py の出力）")
    ap.add_argument("--fp32-out", default="logs/refiner/refiner_fp32.onnx")
    ap.add_argument("--out", default="logs/refiner/refiner_int8.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-quant", action="store_true", help="int8 量子化をスキップして fp32 のみ出力")
    ap.add_argument(
        "--cand-tol",
        type=float,
        default=0.15,
        help="量子化版を採用する cand_logits の許容誤差（これを超える版は誤差最小を優先）",
    )
    ap.add_argument(
        "--exclude-mlp-wo",
        action="store_true",
        help=(
            "mlp/Wo（ModernBERT の出力射影）も int8 量子化から除外した版を作る。"
            "``*.nomlpwo.onnx`` として保存し、採用候補にも加える（既定は従来と同一）"
        ),
    )
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "scratch-tiny")
    vocab_size = int(ck.get("vocab_size", 7027))
    model_name = ck.get("model_name", PRETRAINED_NAME)
    layer_select = ck.get("layer_select", "first")
    # 語彙種別（char / subword）はチェックポイントが持つ。Android 側はこのメタデータで
    # トークナイザの有無を判断するので、書き出し時にも必ず引き継ぐ。
    vocab_type = str(ck.get("vocab_type", "") or "char")
    tokenizer = str(ck.get("tokenizer", "") or "")
    span_dropout = float(ck.get("span_dropout", 0.0))
    cand_emb_norm = bool(ck.get("cand_emb_norm", False))
    mask_token_id = int(ck.get("mask_token_id", ck.get("mask_id", 4)))
    max_ctx = int(ck.get("max_ctx", REFINER_MAX_CTX))
    sep_id = int(ck.get("sep_id", 3))
    mask_id = int(ck.get("mask_id", 4))
    k = int(ck.get("k", MAX_K))
    cand_len = int(ck.get("cand_len", MAX_CAND_LEN))
    gamma_cand = float(ck.get("gamma_cand", 1.0))
    # Phase B の推論時フォーマット設定（学習側のチェックポイントが正）
    use_reading_emb = bool(ck.get("use_reading_emb", False))
    max_read_len = int(ck.get("max_read_len", MAX_READ_LEN))
    mid_no_sep = bool(ck.get("mid_no_sep", False))
    max_right_ctx = int(ck.get("max_right_ctx", REFINER_MAX_RIGHT_CTX))
    # Phase C: 経路スコアヘッドと融合重み（``exp`` 後）。無いチェックポイントは従来どおり
    use_path_head = bool(ck.get("use_path_head", False))
    path_w = {
        name: float(ck.get(name, default))
        for name, default in (
            ("path_w_cost", 1.0),
            ("path_w_head", 1.0),
            ("path_w_err", 0.5),
            ("path_w_cand", 0.5),
        )
    }

    model = build_surface_refiner(
        arch,
        vocab_size=vocab_size,
        model_name=model_name,
        layer_select=layer_select,
        max_cand_len=cand_len,
        span_dropout=span_dropout,
        cand_emb_norm=cand_emb_norm,
        mask_token_id=mask_token_id,
        use_reading_emb=use_reading_emb,
        max_read_len=max_read_len,
        use_path_head=use_path_head,
    )
    model.load_state_dict(ck["model"])
    model.eval()
    # 読み埋め込みありは 8 入力（read_ids / read_mask）、なしは従来の 6 入力
    input_names = list(_INPUT_NAMES_READ) if use_reading_emb else list(_INPUT_NAMES)
    # 経路スコアヘッドありなら 3 出力（path_logits 付き）で書き出す
    output_names = output_names_for(use_path_head)
    dynamic_axes = dynamic_axes_for(use_reading_emb, use_path_head)
    read_len = max_read_len if use_reading_emb else 0
    net: torch.nn.Module = (
        InferenceRefinerWithRead(model).eval()
        if use_reading_emb
        else InferenceRefiner(model).eval()
    )

    # 語彙（特殊トークン id）はチェックポイントのトークナイザから取り直してメタデータに載せる
    vocab = load_refiner_vocab(
        tokenizer or model_name, model_name=model_name, vocab_type=vocab_type
    )
    special = {
        "cls_id": int(vocab.cls),
        "sep_id": int(vocab.sep),
        "mask_id": int(vocab.mask),
        "pad_id": int(vocab.pad),
        "unk_id": int(vocab.unk),
    }
    sep_id = special["sep_id"]
    mask_id = special["mask_id"]
    if int(vocab.size) != vocab_size:
        raise SystemExit(
            f"語彙サイズが不一致です: checkpoint={vocab_size} tokenizer={vocab.size}"
        )
    # ``<mask>`` の id はトークナイザが正（span_dropout=1.0 の is_mask 判定に使う）
    mask_token_id = int(vocab.mask)
    model.mask_token_id = mask_token_id
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"checkpoint: {args.checkpoint} arch={arch} params={n_params/1e6:.2f}M "
        f"gamma_cand={gamma_cand:.4f} k={k} cand_len={cand_len} "
        f"sep_id={sep_id} mask_id={mask_id} max_ctx={max_ctx} "
        f"vocab_type={vocab_type} vocab_size={vocab_size} span_dropout={span_dropout} "
        f"cand_emb_norm={cand_emb_norm} mask_token_id={mask_token_id} "
        f"use_reading_emb={use_reading_emb} max_read_len={max_read_len} "
        f"mid_no_sep={mid_no_sep} max_right_ctx={max_right_ctx} "
        f"use_path_head={use_path_head} outputs={'/'.join(output_names)}",
        flush=True,
    )
    del ck

    # 動的形状パターン。2 つ目までで動的軸の健全性を確認し、3 つ目はスパン内に
    # ``<mask>`` を混ぜて ``is_mask`` 分岐（span_dropout=1.0）が ONNX でも一致するかを見る。
    shapes = [(1, 40, 6), (1, 64, 12), (2, 56, 10)]
    feeds = []
    for i, (b, s, w) in enumerate(shapes):
        feeds.append(
            make_dummy_inputs(
                b,
                s,
                w,
                k,
                cand_len,
                vocab_size,
                seed=i,
                # 3 パターン目だけ ``<mask>`` を混ぜる（mask_token_id=0 なら混ざらない）
                mask_token_id=mask_token_id if i == len(shapes) - 1 else 0,
                mask_span_prob=0.5 if i == len(shapes) - 1 else 0.0,
                read_len=read_len,
            )
        )

    os.makedirs(os.path.dirname(args.fp32_out) or ".", exist_ok=True)
    with torch.no_grad():
        refs = [
            _as_output_list(net(*_torch_inputs(f, input_names))) for f in feeds
        ]

    torch.onnx.export(
        net,
        _torch_inputs(feeds[0], input_names),
        args.fp32_out,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    meta = {
        "arch": arch,
        "model_name": model_name,
        "vocab_type": vocab_type,
        "tokenizer": tokenizer,
        "vocab_size": vocab_size,
        "gamma_cand": f"{gamma_cand:.6f}",
        "max_ctx": max_ctx,
        "cls_id": special["cls_id"],
        "sep_id": sep_id,
        "mask_id": mask_id,
        "pad_id": special["pad_id"],
        "unk_id": special["unk_id"],
        "layer_select": layer_select,
        "k": k,
        "cand_len": cand_len,
        "span_dropout": f"{span_dropout:.3f}",
        "mask_token_id": mask_token_id,
        "cand_emb_norm": int(bool(cand_emb_norm)),
        # Phase B: 読み埋め込みの有無・入力長・文途中 </s> 制御（Android 側が読む）
        "has_reading_emb": int(1 if use_reading_emb else 0),
        "max_read_len": max_read_len,
        "mid_no_sep": int(1 if mid_no_sep else 0),
        "max_right_ctx": max_right_ctx,
        # Phase C: 経路スコアヘッドの有無と融合重み（Android 側は 3 出力の有無を
        # ``has_path_head`` で判断し、``path_w_*`` で融合式を組み立てる）
        "has_path_head": int(1 if use_path_head else 0),
        "path_w_cost": f"{path_w['path_w_cost']:.6f}",
        "path_w_head": f"{path_w['path_w_head']:.6f}",
        "path_w_err": f"{path_w['path_w_err']:.6f}",
        "path_w_cand": f"{path_w['path_w_cand']:.6f}",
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
        ds = _max_diffs(ref, out)
        worst = max([worst] + ds)
        n_mask = int((feed["input_ids"] == mask_token_id).sum()) if mask_token_id else 0
        detail = " ".join(f"{n} max|diff|={d:.2e}" for n, d in zip(output_names, ds))
        print(
            f"  fp32 一致 (B={b},L={s},W={w}, mask_tokens={n_mask}): {detail}",
            flush=True,
        )
    status = "OK" if worst < TOL else "NG"
    print(
        f"fp32: {args.fp32_out} ({fp_mb:.1f}MB) "
        f"動的形状 {len(shapes)} パターン（<mask> 込み）最大差 {worst:.2e} [{status}]",
        flush=True,
    )

    if args.no_quant:
        print("int8 量子化はスキップしました（--no-quant）", flush=True)
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    # 候補ヘッド（cand_* / err_* / path_*）は量子化誤差がスコア逆転に直結するので常に除外する。
    # 埋め込み（Gather）は語彙 102400 x D で容量の大半を占めるため、量子化する版と
    # 除外する版の両方を作って誤差とサイズを実測し、良い方を採用する。
    # head_only 版は args.out とは別名（``*.headonly.onnx``）で必ず残し、nogather 版と
    # 端末（AJIMEE）で直接比較できるようにする。
    # ``--exclude-mlp-wo`` 指定時だけ ``mlp/Wo`` 除外版（``*.nomlpwo.onnx``）も作る。
    headonly_path = (
        args.out.replace(".onnx", ".headonly.onnx")
        if args.out.endswith(".onnx")
        else f"{stem}.headonly{ext}"
    )
    variant_specs = [
        ("head_only", headonly_path, False, False),
        ("head_nogather", f"{stem}.nogather{ext}", True, False),
    ]
    if args.exclude_mlp_wo:
        variant_specs.append(("head_nomlpwo", f"{stem}.nomlpwo{ext}", False, True))
    variants: Dict[str, Dict[str, object]] = {}
    for name, path, exclude_gather, exclude_mlp_wo in variant_specs:
        n_head, n_gather = quantize_variant(
            args.fp32_out,
            path,
            exclude_heads=True,
            exclude_gather=exclude_gather,
            exclude_mlp_wo=exclude_mlp_wo,
        )
        attach_metadata(path, meta)
        sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        diffs = []
        for (b, sq, w), feed, ref in zip(shapes, feeds, refs):
            out = sess.run(None, feed)
            diffs.append((_max_diffs(ref, out), b, sq, w))
        variants[name] = {
            "path": path,
            "mb": os.path.getsize(path) / 1e6,
            "head_excluded": n_head,
            "gather_excluded": n_gather,
            "mlp_wo_excluded": bool(exclude_mlp_wo),
            "diffs": diffs,
            "err_max": max(d[0][0] for d in diffs),
            "cand_max": max(d[0][1] for d in diffs),
            "path_max": max(d[0][2] for d in diffs) if len(diffs[0][0]) > 2 else 0.0,
            "sess": sess,
        }

    for name, v in variants.items():
        detail = " ".join(
            f"{n} max|diff|={d:.4f}"
            for n, d in zip(
                output_names,
                (v["err_max"], v["cand_max"], v["path_max"])[: len(output_names)],
            )
        )
        print(
            f"  int8 [{name}] {v['path']} ({v['mb']:.1f}MB) "
            f"heads_excluded={v['head_excluded']} gather_excluded={v['gather_excluded']} "
            f"mlp_wo_excluded={int(bool(v['mlp_wo_excluded']))} {detail}",
            flush=True,
        )
        for ds, b, sq, w in v["diffs"]:
            sub = " ".join(f"{n} max|diff|={d:.4f}" for n, d in zip(output_names, ds))
            print(f"    (B={b},L={sq},W={w}) {sub}", flush=True)

    # 量子化誤差がスコア判定を歪めない版を優先し、同水準なら小さいファイルを採る
    def _rank(item: Dict[str, object]) -> tuple:
        cand_max = float(item["cand_max"])  # type: ignore[arg-type]
        path_max = float(item["path_max"])  # type: ignore[arg-type]
        bad = cand_max >= args.cand_tol or path_max >= args.cand_tol
        return (0 if not bad else 1, cand_max, float(item["mb"]))  # type: ignore[arg-type]

    best_name = min(variants, key=lambda k: _rank(variants[k]))
    best = variants[best_name]
    for name, v in variants.items():
        path = str(v["path"])
        # head_only 版と nomlpwo 版（--exclude-mlp-wo 時）は採用可否にかかわらず残す。
        # それ以外の非採用版は消す。
        if (
            name in ("head_only", "head_nomlpwo")
            or name == best_name
            or os.path.abspath(path) == os.path.abspath(args.out)
        ):
            continue
        # 採用しなかった版は残さない（ログに実測値は出してある）
        if os.path.exists(path):
            os.remove(path)
    if os.path.abspath(str(best["path"])) != os.path.abspath(args.out):
        shutil.copyfile(str(best["path"]), args.out)
        attach_metadata(args.out, meta)

    q_mb = os.path.getsize(args.out) / 1e6
    sess_q = ort.InferenceSession(args.out, sess_options=opts, providers=["CPUExecutionProvider"])

    # B=1 の実運用形状（文脈 32 サブワード + 表記 40 程度）でレイテンシを測る
    b1 = make_dummy_inputs(1, 48, 8, k, cand_len, vocab_size, seed=99, read_len=read_len)
    ms_fp = bench_b1(sess_fp, b1)
    ms_q = bench_b1(sess_q, b1)
    print(
        f"int8: {args.out} ({q_mb:.1f}MB, fp32 {fp_mb:.1f}MB, 採用={best_name}) "
        f"cpu B=1 (L=48,W=8): fp32={ms_fp:.2f}ms int8={ms_q:.2f}ms",
        flush=True,
    )
    if os.path.exists(headonly_path) and os.path.abspath(headonly_path) != os.path.abspath(
        args.out
    ):
        sess_h = ort.InferenceSession(
            headonly_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        print(
            f"headonly: {headonly_path} ({os.path.getsize(headonly_path)/1e6:.1f}MB) "
            f"cpu B=1 int8={bench_b1(sess_h, b1):.2f}ms（AJIMEE 比較用に保持）",
            flush=True,
        )
    if args.exclude_mlp_wo:
        nomlpwo_path = f"{stem}.nomlpwo{ext}"
        if os.path.exists(nomlpwo_path) and os.path.abspath(nomlpwo_path) != os.path.abspath(
            args.out
        ):
            sess_n = ort.InferenceSession(
                nomlpwo_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            print(
                f"nomlpwo: {nomlpwo_path} ({os.path.getsize(nomlpwo_path)/1e6:.1f}MB) "
                f"cpu B=1 int8={bench_b1(sess_n, b1):.2f}ms（mlp/Wo 量子化除外版）",
                flush=True,
            )
    print("metadata:", meta, flush=True)


if __name__ == "__main__":
    main()
