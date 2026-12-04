"""Phase 1: 表記文リランカー（Surface Cross-Encoder）の学習・蒸留スクリプト。

2 段階のワークフローを 1 本でこなす:

1. **教師モデル学習（12 層事前学習済み char-BERT）**:
   Cost-Fused Listwise CE（``z_k = -stage1_cost_k + gamma * s_k``）で fine-tune し、
   オプション ``--dump-teacher-out`` で学習データ全件に教師スコアを付与して書き出す。

2. **生徒モデル蒸留（6 層 / hidden 384 / int8 約 14MB）**:
   事前学習文字埋め込みの SVD 初期化（``--init-svd``）＋ 教師スコアからの KL 蒸留
   （``(1 - alpha) * CE + alpha * T^2 * KL``）で軽量モデルへ蒸留する。
   ``--arch pretrained-{1,2,3,4}l`` を選ぶと、事前学習済み 12 層の先頭 n 層を切り出した
   生徒になる（埋め込みが学習済みなので ``--init-svd`` は不要）。

例（教師）:
    uv run python -m train.train_surface_reranker \
        --arch pretrained --train logs/surface/train.jsonl --dev logs/surface/dev.jsonl \
        --out logs/surface/teacher_12l.pt --epochs 2 --lr 3e-5 --batch-sentences 16 \
        --dump-teacher-out logs/surface/train_with_teacher.jsonl

例（生徒・蒸留）:
    uv run python -m train.train_surface_reranker \
        --arch scratch-small --init-svd \
        --train logs/surface/train_with_teacher.jsonl --dev logs/surface/dev.jsonl \
        --out logs/surface/student_6l.pt --epochs 5 --lr 3e-4 --batch-sentences 32 \
        --distill-alpha 0.5 --distill-temp 2.0

例（事前学習済み層切り出し生徒・蒸留）:
    uv run python -m train.train_surface_reranker \
        --arch pretrained-2l \
        --train logs/surface/train_with_teacher.jsonl --dev logs/surface/dev_with_teacher.jsonl \
        --out logs/surface/student_pretrained-2l.pt --epochs 3 --lr 5e-5 \
        --batch-sentences 16 --grad-accum 2 --distill-alpha 0.5 --distill-temp 2.0

例（v2 生徒・表記スパンプーリング + 教師からの初期化 + 生スコア蒸留）:
    uv run python -m train.train_surface_reranker \
        --arch pretrained-2l --layer-select even \
        --pooling cls_surf_mean_max --init-from-teacher logs/surface/teacher_12l.pt \
        --train logs/surface/train_with_teacher.jsonl --dev logs/surface/dev_with_teacher.jsonl \
        --out logs/surface/student_pretrained-2l_v2.pt --epochs 4 --lr 5e-5 \
        --distill-alpha 0.3 --distill-raw-mse 0.5 --distill-raw-kl 0.5 --distill-temp 2.0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.scorer import CharVocab  # noqa: E402
from train.surface_reranker import (  # noqa: E402
    MAX_CTX_LEN,
    MAX_SURF_LEN,
    PRETRAINED_NAME,
    SurfaceReranker,
    build_surface_reranker,
    init_student_embeddings_svd,
    init_student_from_teacher,
)


def load_jsonl(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            surfs = rec.get("surfaces") or []
            costs = rec.get("costs") or []
            gi = rec.get("gold_idx", -1)
            if len(surfs) < 2 or len(surfs) != len(costs) or not (0 <= gi < len(surfs)):
                continue
            rows.append(rec)
            if limit and len(rows) >= limit:
                break
    return rows


def collate_sentences(
    batch: Sequence[Dict[str, Any]],
    vocab: CharVocab,
    max_k: int,
    max_ctx: int = MAX_CTX_LEN,
    max_surf: int = MAX_SURF_LEN,
) -> Dict[str, Any]:
    """複数文の全候補をフラットに束ねて 1 回の BERT forward 用テンソルを作る。"""
    flat_seqs: List[List[int]] = []
    sent_slices: List[Tuple[int, int]] = []
    costs_list: List[List[float]] = []
    gold_list: List[int] = []
    teacher_list: Optional[List[List[float]]] = (
        [] if all("teacher_scores" in r for r in batch) else None
    )
    teacher_gamma = float(batch[0].get("teacher_gamma", 1.0)) if teacher_list is not None else 1.0

    max_len = 1
    for rec in batch:
        ctx = rec.get("ctx", "")
        ctx_ids = vocab.encode(ctx[-max_ctx:]) if ctx else []
        surfs = rec["surfaces"][:max_k]
        costs = [float(c) for c in rec["costs"][:max_k]]
        gi = int(rec["gold_idx"])
        if gi >= len(surfs):
            # max_k より後ろに gold がある場合は末尾と入れ替える
            surfs = surfs[:-1] + [rec["surfaces"][gi]]
            costs = costs[:-1] + [float(rec["costs"][gi])]
            if teacher_list is not None:
                ts = [float(x) for x in rec["teacher_scores"][: max_k - 1]] + [
                    float(rec["teacher_scores"][gi])
                ]
            gi = len(surfs) - 1
        elif teacher_list is not None:
            ts = [float(x) for x in rec["teacher_scores"][: len(surfs)]]

        start = len(flat_seqs)
        for s in surfs:
            s_ids = vocab.encode(s[:max_surf])
            seq = [vocab.cls] + ctx_ids + [vocab.sep] + s_ids + [vocab.sep]
            flat_seqs.append(seq)
            if len(seq) > max_len:
                max_len = len(seq)
        sent_slices.append((start, len(flat_seqs)))
        costs_list.append(costs)
        gold_list.append(gi)
        if teacher_list is not None:
            teacher_list.append(ts)

    total_cands = len(flat_seqs)
    input_ids = torch.full((total_cands, max_len), vocab.pad, dtype=torch.long)
    attention_mask = torch.zeros((total_cands, max_len), dtype=torch.long)
    for i, seq in enumerate(flat_seqs):
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :n] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "slices": sent_slices,
        "costs": costs_list,
        "gold": gold_list,
        "teacher_scores": teacher_list,
        "teacher_gamma": teacher_gamma,
    }


def compute_batch_loss(
    model: SurfaceReranker,
    batch_tensors: Dict[str, Any],
    device: torch.device,
    *,
    fuse_cost: bool = True,
    distill_alpha: float = 0.0,
    distill_temp: float = 2.0,
    distill_raw_mse: float = 0.0,
    distill_raw_kl: float = 0.0,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, int, int, int]:
    """バッチの損失と (文数, 1段目正解数, 2段目正解数) を返す。

    教師スコアがあるときの損失は

    ``loss = (1 - alpha) * ce + alpha * kl_fused + mse_w * mse_raw + klraw_w * kl_raw``

    （``kl_fused`` / ``mse_raw`` / ``kl_raw`` は対応する重みが 0 より大きいときだけ加算）。
    ``mse_raw`` は文内で中心化した生スコアの SmoothL1、``kl_raw`` は ``stage1_cost`` を
    除いた純粋な「表記の自然さ」分布の KL で、教師の絶対水準と相対順序の両方を
    素直に転写するために併用する。
    """
    input_ids = batch_tensors["input_ids"].to(device, non_blocking=True)
    attention_mask = batch_tensors["attention_mask"].to(device, non_blocking=True)

    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            flat_scores = model(input_ids, attention_mask)
    else:
        flat_scores = model(input_ids, attention_mask)

    flat_scores = flat_scores.float()
    gamma = model.gamma.float()
    slices = batch_tensors["slices"]
    costs_list = batch_tensors["costs"]
    gold_list = batch_tensors["gold"]
    teacher_list = batch_tensors["teacher_scores"]
    t_gamma = float(batch_tensors["teacher_gamma"])
    has_teacher = teacher_list is not None
    temp = max(distill_temp, 1e-3)

    losses: List[torch.Tensor] = []
    n_sent = len(slices)
    n_s1_ok = 0
    n_s2_ok = 0

    for idx, ((a, b), costs, gi) in enumerate(zip(slices, costs_list, gold_list)):
        sc = flat_scores[a:b]  # (K_i,)
        c_t = torch.tensor(costs, dtype=torch.float32, device=device)
        z = (-c_t + gamma * sc) if fuse_cost else sc

        if int(torch.argmin(c_t).item()) == gi:
            n_s1_ok += 1
        if int(torch.argmax(z).item()) == gi:
            n_s2_ok += 1

        target = torch.tensor(gi, dtype=torch.long, device=device)
        ce = F.cross_entropy(z.unsqueeze(0), target.unsqueeze(0))
        loss = ce

        if has_teacher:
            t_sc = torch.tensor(teacher_list[idx], dtype=torch.float32, device=device)
            if distill_alpha > 0.0:
                z_t = (-c_t + t_gamma * t_sc) if fuse_cost else t_sc
                p_t = F.softmax(z_t / temp, dim=-1)
                log_p_s = F.log_softmax(z / temp, dim=-1)
                kl_fused = F.kl_div(log_p_s, p_t, reduction="sum") * (temp * temp)
                loss = (1.0 - distill_alpha) * ce + distill_alpha * kl_fused
            if distill_raw_mse > 0.0 and sc.numel() > 1:
                mse_raw = F.smooth_l1_loss(
                    sc - sc.mean(), t_sc - t_sc.mean()
                )
                loss = loss + distill_raw_mse * mse_raw
            if distill_raw_kl > 0.0:
                # stage1_cost を除いた「表記の自然さ」分布のみを蒸留する
                p_raw = F.softmax(t_sc / temp, dim=-1)
                log_p_raw = F.log_softmax(sc / temp, dim=-1)
                kl_raw = F.kl_div(log_p_raw, p_raw, reduction="sum") * (temp * temp)
                loss = loss + distill_raw_kl * kl_raw
        losses.append(loss)

    return torch.stack(losses).mean(), n_sent, n_s1_ok, n_s2_ok


@torch.no_grad()
def evaluate_dev(
    model: SurfaceReranker,
    rows: Sequence[Dict[str, Any]],
    vocab: CharVocab,
    device: torch.device,
    *,
    max_k: int,
    batch_sentences: int,
    fuse_cost: bool,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    total_s1 = 0
    total_s2 = 0
    for i in range(0, len(rows), batch_sentences):
        bt = collate_sentences(rows[i : i + batch_sentences], vocab, max_k)
        loss, n, s1, s2 = compute_batch_loss(
            model,
            bt,
            device,
            fuse_cost=fuse_cost,
            distill_alpha=0.0,
            amp_dtype=amp_dtype,
        )
        total_loss += float(loss.item()) * n
        total_n += n
        total_s1 += s1
        total_s2 += s2
    denom = max(total_n, 1)
    return {
        "n": total_n,
        "loss": total_loss / denom,
        "stage1_acc": total_s1 / denom,
        "stage2_acc": total_s2 / denom,
        "gain_pt": 100.0 * (total_s2 - total_s1) / denom,
        "gamma": float(model.gamma.item()),
    }


@torch.no_grad()
def dump_teacher_scores(
    model: SurfaceReranker,
    rows: Sequence[Dict[str, Any]],
    vocab: CharVocab,
    device: torch.device,
    out_path: str,
    *,
    max_k: int,
    batch_sentences: int,
    amp_dtype: Optional[torch.dtype],
) -> None:
    """教師モデルで全レコードの表記候補を採点し、``teacher_scores`` 付き JSONL を書く。"""
    model.eval()
    t_gamma = float(model.gamma.item())
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    t0 = time.time()
    n_done = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for i in range(0, len(rows), batch_sentences):
            chunk = rows[i : i + batch_sentences]
            bt = collate_sentences(chunk, vocab, max_k)
            input_ids = bt["input_ids"].to(device, non_blocking=True)
            attention_mask = bt["attention_mask"].to(device, non_blocking=True)
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    flat = model(input_ids, attention_mask).float().cpu().tolist()
            else:
                flat = model(input_ids, attention_mask).float().cpu().tolist()

            for rec, (a, b) in zip(chunk, bt["slices"]):
                out_rec = dict(rec)
                out_rec["surfaces"] = rec["surfaces"][: b - a]
                out_rec["costs"] = rec["costs"][: b - a]
                # max_k で gold が入れ替わった場合にも整合を取る
                gi = int(rec["gold_idx"])
                if gi >= len(out_rec["surfaces"]):
                    out_rec["surfaces"] = out_rec["surfaces"][:-1] + [rec["surfaces"][gi]]
                    out_rec["costs"] = out_rec["costs"][:-1] + [rec["costs"][gi]]
                    out_rec["gold_idx"] = len(out_rec["surfaces"]) - 1
                out_rec["teacher_scores"] = [round(float(x), 5) for x in flat[a:b]]
                out_rec["teacher_gamma"] = round(t_gamma, 5)
                fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_done += len(chunk)
            if n_done % 10000 < batch_sentences or n_done == len(rows):
                print(
                    f"  [dump_teacher] {n_done}/{len(rows)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
    print(f"wrote teacher scores -> {out_path} (gamma={t_gamma:.4f})", flush=True)


def save_checkpoint(
    path: str,
    model: SurfaceReranker,
    arch: str,
    vocab_size: int,
    model_name: str,
    metrics: Dict[str, Any],
    *,
    layer_select: str = "even",
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "arch": arch,
            "vocab_size": vocab_size,
            "hidden": model.hidden,
            "model_name": model_name,
            "gamma": float(model.gamma.item()),
            "metrics": metrics,
            # 推論側（ONNX / Kotlin）が入力契約を合わせるためのモデル設定
            "pooling": model.pooling,
            "sep_id": int(model.sep_id),
            "layer_select": layer_select,
            "max_ctx": MAX_CTX_LEN,
            "model": model.state_dict(),
        },
        path,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 表記文リランカーの学習・蒸留")
    ap.add_argument(
        "--arch",
        default="scratch-small",
        choices=[
            "pretrained",
            "pretrained-1l",
            "pretrained-2l",
            "pretrained-3l",
            "pretrained-4l",
            "scratch-small",
            "scratch-tiny",
        ],
        help="pretrained=教師(12層) / pretrained-Nl=事前学習の先頭N層を切り出した生徒 / scratch-*=ランダム初期化",
    )
    ap.add_argument("--model-name", default=PRETRAINED_NAME)
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--train", required=True, help="学習用 N-best JSONL")
    ap.add_argument("--dev", default="", help="検証用 N-best JSONL（省略時は train の末尾 5%% を分割。分割前にシャッフルする）")
    ap.add_argument("--out", required=True, help="最良チェックポイント保存先 .pt")
    ap.add_argument("--init-ckpt", default="", help="既存チェックポイントから再開")
    ap.add_argument("--init-svd", action="store_true", help="生徒の文字埋め込みを事前学習 BERT の SVD で初期化")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-sentences", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--init-gamma", type=float, default=1.0)
    ap.add_argument("--no-fuse-cost", dest="fuse_cost", action="store_false", default=True)
    ap.add_argument("--distill-alpha", type=float, default=0.0, help="蒸留 KL 重み (0=CEのみ)")
    ap.add_argument("--distill-temp", type=float, default=2.0, help="蒸留温度 T")
    ap.add_argument(
        "--distill-raw-mse",
        type=float,
        default=0.0,
        help="蒸留時の文内中心化生スコア SmoothL1 損失の重み（0=使わない）",
    )
    ap.add_argument(
        "--distill-raw-kl",
        type=float,
        default=0.0,
        help="蒸留時の表記自然さ分布（stage1_cost 抜き）KL 損失の重み（0=使わない）",
    )
    ap.add_argument(
        "--pooling",
        default="cls_surf_mean_max",
        choices=["cls_surf_mean_max", "cls"],
        help="ヘッド入力のプーリング（cls=旧 v1 互換 / cls_surf_mean_max=CLS+表記平均+表記最大）",
    )
    ap.add_argument(
        "--layer-select",
        default="even",
        choices=["even", "first"],
        help="pretrained-Nl の層抽出方法（even=等間隔 / first=先頭 N 層）",
    )
    ap.add_argument(
        "--init-from-teacher",
        default="",
        help="教師チェックポイント（teacher_12l.pt）から埋め込み・対応層をコピーして初期化",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--dump-teacher-out", default="", help="学習完了後に train へ教師スコアを付与して書き出すパス")
    ap.add_argument("--dump-teacher-dev-out", default="", help="dev にも教師スコアを付与するパス")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype: Optional[torch.dtype] = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"device={device} amp={amp_dtype} arch={args.arch}", flush=True)

    vocab = CharVocab(args.vocab)
    train_rows = load_jsonl(args.train, args.limit_train)
    if args.dev:
        dev_rows = load_jsonl(args.dev, args.limit_dev)
    else:
        # 自動分割では「末尾 N 件を dev」にすると、データが発生順（例: wiki を先に
        # 全部、sns を後に全部）に並んでいると dev が特定ドメインに偏り、
        # dev 精度が実運用と無関係になる。必ずシャッフルしてから分割する。
        random.Random(args.seed).shuffle(train_rows)
        n_dev = max(min(len(train_rows) // 20, 2000), min(200, len(train_rows) // 5))
        # 極端に小さいデータでは分割せず全件を学習に使う（0 件時の負のインデックス対策）
        if n_dev > 0:
            dev_rows = train_rows[-n_dev:]
            train_rows = train_rows[:-n_dev]
        else:
            dev_rows = []
    print(f"train={len(train_rows)} dev={len(dev_rows)}", flush=True)

    def _ctx_rate(rows: Sequence[Dict[str, Any]]) -> float:
        if not rows:
            return 0.0
        n = sum(1 for r in rows if (r.get("ctx") or "").strip())
        return n / len(rows)

    # 文脈付き率（ctx_rate）は dev 偏りの検出に効くので必ずログに出す
    print(
        f"ctx_rate: train={_ctx_rate(train_rows)*100:.1f}% "
        f"dev={_ctx_rate(dev_rows)*100:.1f}%",
        flush=True,
    )
    if not train_rows:
        raise SystemExit("学習データが 0 件です")

    model = build_surface_reranker(
        args.arch,
        vocab_size=vocab.size,
        model_name=args.model_name,
        dropout=args.dropout,
        init_gamma=args.init_gamma,
        pooling=args.pooling,
        # [SEP] の id は語彙ファイル由来（この語彙では 3）。モデル既定値に頼らず
        # 実際の語彙から渡し、チェックポイントにも保存する。
        sep_id=vocab.sep,
        layer_select=args.layer_select,
    )
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        print(f"loaded init checkpoint: {args.init_ckpt}", flush=True)
    elif args.init_from_teacher:
        copied = init_student_from_teacher(
            model, args.init_from_teacher, layer_select=args.layer_select
        )
        print(
            f"initialized student from teacher {args.init_from_teacher}: "
            f"embeddings={copied['embeddings']} layers={copied['layers']} "
            f"head={copied['head']} (layer_select={args.layer_select})",
            flush=True,
        )
    elif args.init_svd and args.arch.startswith("scratch-"):
        # 事前学習済み埋め込みを持つ pretrained-* は SVD 初期化を行わない
        print(f"initializing student embeddings via SVD from {args.model_name}...", flush=True)
        init_student_embeddings_svd(model, args.model_name)
    elif args.init_svd:
        print(
            f"--init-svd は scratch-* 専用のためスキップします (arch={args.arch})",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params={n_params/1e6:.2f}M hidden={model.hidden}", flush=True)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = max(
        math.ceil(len(train_rows) / max(args.batch_sentences * args.grad_accum, 1)), 1
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_acc = -1.0
    best_metrics: Dict[str, Any] = {}
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)

        ep_loss = 0.0
        ep_n = 0
        ep_s1 = 0
        ep_s2 = 0
        t0 = time.time()
        micro = 0

        for i in range(0, len(order), args.batch_sentences):
            chunk = [train_rows[idx] for idx in order[i : i + args.batch_sentences]]
            bt = collate_sentences(chunk, vocab, args.max_k)
            loss, n, s1, s2 = compute_batch_loss(
                model,
                bt,
                device,
                fuse_cost=args.fuse_cost,
                distill_alpha=args.distill_alpha,
                distill_temp=args.distill_temp,
                distill_raw_mse=args.distill_raw_mse,
                distill_raw_kl=args.distill_raw_kl,
                amp_dtype=amp_dtype,
            )
            scaled_loss = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            ep_loss += float(loss.item()) * n
            ep_n += n
            ep_s1 += s1
            ep_s2 += s2
            micro += 1

            if micro % args.grad_accum == 0 or (i + args.batch_sentences) >= len(order):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % args.log_every == 0:
                    print(
                        f"  ep={ep} step={global_step}/{total_steps} "
                        f"loss={ep_loss/max(ep_n,1):.4f} "
                        f"s1={ep_s1/max(ep_n,1)*100:.2f}% -> s2={ep_s2/max(ep_n,1)*100:.2f}% "
                        f"gamma={model.gamma.item():.3f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        dev_m = evaluate_dev(
            model,
            dev_rows,
            vocab,
            device,
            max_k=args.max_k,
            batch_sentences=args.batch_sentences * 2,
            fuse_cost=args.fuse_cost,
            amp_dtype=amp_dtype,
        )
        print(
            f"[epoch {ep}] train_loss={ep_loss/max(ep_n,1):.4f} "
            f"dev_loss={dev_m['loss']:.4f} "
            f"dev_s1={dev_m['stage1_acc']*100:.2f}% -> dev_s2={dev_m['stage2_acc']*100:.2f}% "
            f"({dev_m['gain_pt']:+.2f}pt) gamma={dev_m['gamma']:.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if dev_m["stage2_acc"] > best_acc:
            best_acc = dev_m["stage2_acc"]
            best_metrics = dict(dev_m, epoch=ep)
            save_checkpoint(
                args.out,
                model,
                args.arch,
                vocab.size,
                args.model_name,
                best_metrics,
                layer_select=args.layer_select,
            )
            print(f"  -> saved best checkpoint to {args.out}", flush=True)

    # 最良モデルをロードして教師ロジットダンプ（要求された場合）
    if args.dump_teacher_out or args.dump_teacher_dev_out:
        ck = torch.load(args.out, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model.to(device)
        if args.dump_teacher_out:
            dump_teacher_scores(
                model,
                train_rows,
                vocab,
                device,
                args.dump_teacher_out,
                max_k=args.max_k,
                batch_sentences=args.batch_sentences * 2,
                amp_dtype=amp_dtype,
            )
        if args.dump_teacher_dev_out and dev_rows:
            dump_teacher_scores(
                model,
                dev_rows,
                vocab,
                device,
                args.dump_teacher_dev_out,
                max_k=args.max_k,
                batch_sentences=args.batch_sentences * 2,
                amp_dtype=amp_dtype,
            )


if __name__ == "__main__":
    main()
