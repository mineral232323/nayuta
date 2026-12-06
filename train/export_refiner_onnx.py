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

``gamma_cand`` / ``max_ctx`` / ``cls_id`` / ``sep_id`` / ``mask_id`` / ``pad_id`` /
``unk_id`` / ``arch`` / ``model_name`` / ``vocab_type`` / ``layer_select`` / ``k`` /
``cand_len`` / ``span_dropout`` / ``mask_token_id`` / ``cand_emb_norm`` は
``custom_metadata_map`` に埋め込む（Android 側はこれを読んで Cost-Fused 統合・入力長・
トークナイザの有無を決める）。

異なる動的形状 3 パターン（うち 1 つはスパン内に ``<mask>`` を混ぜる）で
PyTorch vs ONNX fp32 の数値一致（``max |diff| < 1e-4``）を検証し、int8 は
「出力ヘッドのみ除外」と「出力ヘッド + 埋め込み（Gather）を除外」の 2 版を作って
誤差とサイズを実測し、``--cand-tol`` を満たす小さい方を ``--out`` に採用する。
head_only 版は ``*.headonly.onnx`` として常に残す（端末での比較用）。
最後に ``B=1`` CPU の平均レイテンシを表示する。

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
) -> Dict[str, np.ndarray]:
    """動的形状検証用のダミー入力（``starts < ends`` と区間の非重複を保証する）。

    ``mask_token_id > 0`` かつ ``mask_span_prob > 0`` のときは、``mask_span_prob`` の
    確率で選んだスパンを丸ごと ``<mask>`` トークンで埋める（``surface_refiner`` の
    ``is_mask`` 分岐を ONNX でも通すため）。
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


def quantize_variant(
    src: str,
    dst: str,
    *,
    per_channel: bool = True,
    exclude_heads: bool = True,
    exclude_gather: bool = False,
) -> Tuple[int, int]:
    """``dst`` に int8 動的量子化し、除外した ``(ヘッド数, Gather 数)`` を返す。

    ``exclude_heads`` は ``cand_*`` / ``err_*`` の MatMul / Gemm（出力ヘッド）を、
    ``exclude_gather`` は埋め込み（``Gather``）を量子化対象から外す。
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(src)
    heads = (
        [
            n.name
            for n in model.graph.node
            if n.op_type in ("MatMul", "Gemm") and ("cand_" in n.name or "err_" in n.name)
        ]
        if exclude_heads
        else []
    )
    gathers = [n.name for n in model.graph.node if n.op_type == "Gather"] if exclude_gather else []
    del model
    quantize_dynamic(
        src,
        dst,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        nodes_to_exclude=(heads + gathers) or None,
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

    model = build_surface_refiner(
        arch,
        vocab_size=vocab_size,
        model_name=model_name,
        layer_select=layer_select,
        max_cand_len=cand_len,
        span_dropout=span_dropout,
        cand_emb_norm=cand_emb_norm,
        mask_token_id=mask_token_id,
    )
    model.load_state_dict(ck["model"])
    model.eval()
    net = InferenceRefiner(model).eval()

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
        f"cand_emb_norm={cand_emb_norm} mask_token_id={mask_token_id}",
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
            )
        )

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
        n_mask = int((feed["input_ids"] == mask_token_id).sum()) if mask_token_id else 0
        print(
            f"  fp32 一致 (B={b},L={s},W={w}, mask_tokens={n_mask}): "
            f"err max|diff|={err_diff:.2e} cand max|diff|={cand_diff:.2e}",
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
    # 候補ヘッド（cand_* / err_*）は量子化誤差がスコア逆転に直結するので常に除外する。
    # 埋め込み（Gather）は語彙 102400 x D で容量の大半を占めるため、量子化する版と
    # 除外する版の両方を作って誤差とサイズを実測し、良い方を採用する。
    # head_only 版は args.out とは別名（``*.headonly.onnx``）で必ず残し、nogather 版と
    # 端末（AJIMEE）で直接比較できるようにする。
    headonly_path = (
        args.out.replace(".onnx", ".headonly.onnx")
        if args.out.endswith(".onnx")
        else f"{stem}.headonly{ext}"
    )
    variants: Dict[str, Dict[str, object]] = {}
    for name, path, exclude_gather in (
        ("head_only", headonly_path, False),
        ("head_nogather", f"{stem}.nogather{ext}", True),
    ):
        n_head, n_gather = quantize_variant(
            args.fp32_out, path, exclude_heads=True, exclude_gather=exclude_gather
        )
        attach_metadata(path, meta)
        sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        diffs = []
        for (b, sq, w), feed, ref in zip(shapes, feeds, refs):
            out = sess.run(None, feed)
            err_diff = float(np.max(np.abs(ref[0].numpy() - out[0])))
            cand_diff = float(np.max(np.abs(ref[1].numpy() - out[1])))
            diffs.append((err_diff, cand_diff, b, sq, w))
        variants[name] = {
            "path": path,
            "mb": os.path.getsize(path) / 1e6,
            "head_excluded": n_head,
            "gather_excluded": n_gather,
            "diffs": diffs,
            "cand_max": max(d[1] for d in diffs),
            "err_max": max(d[0] for d in diffs),
            "sess": sess,
        }

    for name, v in variants.items():
        print(
            f"  int8 [{name}] {v['path']} ({v['mb']:.1f}MB) "
            f"heads_excluded={v['head_excluded']} gather_excluded={v['gather_excluded']} "
            f"err max|diff|={v['err_max']:.4f} cand max|diff|={v['cand_max']:.4f}",
            flush=True,
        )
        for err_diff, cand_diff, b, sq, w in v["diffs"]:
            print(
                f"    (B={b},L={sq},W={w}) err max|diff|={err_diff:.4f} "
                f"cand max|diff|={cand_diff:.4f}",
                flush=True,
            )

    # 量子化誤差がスコア判定を歪めない版を優先し、同水準なら小さいファイルを採る
    def _rank(item: Dict[str, object]) -> tuple:
        cand_max = float(item["cand_max"])  # type: ignore[arg-type]
        return (0 if cand_max < args.cand_tol else 1, cand_max, float(item["mb"]))  # type: ignore[arg-type]

    best_name = min(variants, key=lambda k: _rank(variants[k]))
    best = variants[best_name]
    for name, v in variants.items():
        path = str(v["path"])
        # head_only 版は採用可否にかかわらず残す（比較用）。それ以外の非採用版は消す。
        if (
            name == "head_only"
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
    b1 = make_dummy_inputs(1, 48, 8, k, cand_len, vocab_size, seed=99)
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
    print("metadata:", meta, flush=True)


if __name__ == "__main__":
    main()
