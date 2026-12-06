"""小型 384 次元表記 Refiner エンコーダ（student-4l-384 / student-6l-384）の軽量 MLM 事前学習。

``bert-base-japanese-char-v3`` の SVD 圧縮埋め込みで初期化した 4〜6 層 / 384 次元 BERT を、
日本語コーパス（``[CLS] ctx[:32] [SEP] surface [SEP]``）上の文字＋単語スパンマスク MLM で
事前学習し、続く ``train_surface_refiner.py``（オンライン蒸留）の土台を作る。

使い方:
    .venv/bin/python -m train.mlm_pretrain_refiner \
        --arch student-6l-384 --train logs/exp_v5/train_corpus.jsonl \
        --out logs/exp_v5/mlm_6l384.pt --epochs 2 --batch-size 128
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import (  # noqa: E402
    REFINER_MAX_CTX,
    REFINER_SMALL_ARCHS,
    RefinerVocab,
)
from train.surface_reranker import PRETRAINED_NAME  # noqa: E402


def _init_svd_embeddings(encoder: nn.Module, vocab_size: int, model_name: str) -> None:
    from transformers import AutoModel

    teacher = AutoModel.from_pretrained(model_name)
    with torch.no_grad():
        w = teacher.embeddings.word_embeddings.weight.detach().float()
        s_emb = encoder.embeddings.word_embeddings.weight
        v = min(vocab_size, w.shape[0], s_emb.shape[0])
        h_s = s_emb.shape[1]
        mean = w[:v].mean(dim=0, keepdim=True)
        wc = w[:v] - mean
        u, s, _ = torch.linalg.svd(wc, full_matrices=False)
        proj = u[:, :h_s] * s[:h_s].unsqueeze(0)
        scale = w[:v].std() / proj.std().clamp(min=1e-6)
        s_emb[:v].copy_(proj * scale)
        # 位置埋め込みも上位成分へ射影して揃える（全 512 行で SVD してから :p_n を転写）
        pe_t = teacher.embeddings.position_embeddings.weight.detach().float()
        pe_s = encoder.embeddings.position_embeddings.weight
        p_n = min(pe_t.shape[0], pe_s.shape[0])
        pm = pe_t.mean(dim=0, keepdim=True)
        pu, ps, _ = torch.linalg.svd(pe_t - pm, full_matrices=False)
        pproj = pu[:, :h_s] * ps[:h_s].unsqueeze(0)
        pscale = pe_t.std() / pproj.std().clamp(min=1e-6)
        pe_s[:p_n].copy_(pproj[:p_n] * pscale)
    del teacher


def load_corpus(path: str, limit: int = 0) -> List[Tuple[str, List[str]]]:
    rows: List[Tuple[str, List[str]]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            words = [str(w[1]) for w in (rec.get("words") or []) if str(w[1])]
            if not words:
                continue
            rows.append((str(rec.get("ctx") or ""), words))
            if limit and len(rows) >= limit:
                break
    return rows


def make_mlm_batch(
    batch: Sequence[Tuple[str, List[str]]],
    vocab: RefinerVocab,
    rng: random.Random,
    max_ctx: int = REFINER_MAX_CTX,
    mask_prob: float = 0.15,
) -> Dict[str, torch.Tensor]:
    seqs: List[List[int]] = []
    labs: List[List[int]] = []
    for ctx, words in batch:
        ctx_ids = vocab.encode(ctx[-max_ctx:]) if ctx else []
        seq = [vocab.cls] + ctx_ids + [vocab.sep]
        lab = [-100] * len(seq)
        # 単語単位スパンマスク（40%）＋ 文字単位ランダムマスク（60%）を混ぜる
        for w in words:
            w_ids = vocab.encode(w)
            if not w_ids:
                continue
            if len(w_ids) >= 2 and rng.random() < mask_prob * 0.4:
                for tid in w_ids:
                    seq.append(vocab.mask)
                    lab.append(tid)
            else:
                for tid in w_ids:
                    if rng.random() < mask_prob:
                        r = rng.random()
                        if r < 0.8:
                            seq.append(vocab.mask)
                        elif r < 0.9:
                            seq.append(rng.randint(5, vocab.size - 1))
                        else:
                            seq.append(tid)
                        lab.append(tid)
                    else:
                        seq.append(tid)
                        lab.append(-100)
        seq.append(vocab.sep)
        lab.append(-100)
        seqs.append(seq[:254])
        labs.append(lab[:254])

    B = len(seqs)
    L = max(len(s) for s in seqs)
    input_ids = torch.full((B, L), vocab.pad, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    for b, (s, lb) in enumerate(zip(seqs, labs)):
        n = len(s)
        input_ids[b, :n] = torch.tensor(s, dtype=torch.long)
        attention_mask[b, :n] = 1
        labels[b, :n] = torch.tensor(lb, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="小型 384 次元 Refiner 用 MLM 事前学習")
    ap.add_argument("--arch", default="student-6l-384", choices=sorted(REFINER_SMALL_ARCHS))
    ap.add_argument("--model-name", default=PRETRAINED_NAME)
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import BertConfig, BertForMaskedLM

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    vocab = RefinerVocab(args.vocab)
    rows = load_corpus(args.train, args.limit)
    print(f"mlm corpus={len(rows)} arch={args.arch} device={device}", flush=True)

    cfg = BertConfig(
        vocab_size=vocab.size,
        type_vocab_size=1,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        **REFINER_SMALL_ARCHS[args.arch],
    )
    mlm = BertForMaskedLM(cfg)
    _init_svd_embeddings(mlm.bert, vocab.size, args.model_name)
    mlm.to(device)

    opt = torch.optim.AdamW(mlm.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_ep = max(math.ceil(len(rows) / args.batch_size), 1)
    total_steps = steps_per_ep * args.epochs
    warmup = max(int(total_steps * 0.05), 1)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        p = (s - warmup) / max(total_steps - warmup, 1)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = random.Random(args.seed)
    step = 0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        mlm.train()
        order = list(range(len(rows)))
        rng.shuffle(order)
        loss_sum = 0.0
        n_steps = 0
        for i in range(0, len(order), args.batch_size):
            chunk = [rows[j] for j in order[i : i + args.batch_size]]
            bt = make_mlm_batch(chunk, vocab, rng)
            ids = bt["input_ids"].to(device, non_blocking=True)
            am = bt["attention_mask"].to(device, non_blocking=True)
            lb = bt["labels"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = mlm(input_ids=ids, attention_mask=am, labels=lb)
                    loss = out.loss
            else:
                loss = mlm(input_ids=ids, attention_mask=am, labels=lb).loss
            loss.backward()
            nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_steps += 1
            step += 1
            if step % 200 == 0:
                print(
                    f"  ep={ep} step={step}/{total_steps} loss={loss_sum/n_steps:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
        print(f"[epoch {ep}] mean_loss={loss_sum/max(n_steps,1):.4f} ({time.time()-t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(
        {
            "arch": args.arch,
            "vocab_size": vocab.size,
            "encoder": mlm.bert.state_dict(),
        },
        args.out,
    )
    print(f"saved pretrained encoder to {args.out}", flush=True)


if __name__ == "__main__":
    main()
