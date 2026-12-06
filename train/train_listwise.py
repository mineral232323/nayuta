"""推論式一致の Cost-Fused Listwise 再ランク学習（v4）。

現行版との違い:

* **推論と同じ式で経路を採点する**: ``score(p) = -base_cost(p) + beta * Σ logp``。
  ``base_cost`` は N-best 生成時に保存した ``sum(lm.conn(prev, surf) or arc.cost)``
  （``train.evaluate_v2.rank_paths`` と同一式）、``logp`` は**辞書 top-8 全候補**に
  対する ``log_softmax``（推論の Stage B / Stage C と 100% 一致）。
* ``beta`` は学習可能（``softplus(raw_beta)``、初期値 0.5）で、学習後の値を
  チェックポイントに記録する。
* AMP（bf16）+ cosine LR + 勾配クリップ + dev 500 文での epoch ごと検証。
* ``--cand-pos`` で `train.scorer.SpanScorer` の文字順認識（ゼロ初期化の位置
  埋め込み）を有効化できる。

  python -m train.train_listwise --data logs/retrain_v4/nbest_train.jsonl \
      --dev logs/retrain_v4/nbest_dev.jsonl --init models/scorer_v3.pt \
      --out logs/retrain_v4/scorer_v4a.pt --epochs 2 --fuse-cost --learn-beta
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

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.scorer import CharVocab, InferenceScorer, SpanScorer, build_encoder  # noqa: E402

MAX_K = 8
MAX_CTX = 64
MAX_SURF_LEN = 12
import numpy as np  # noqa: E402


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------


def load_records(path: str, limit: int = 0) -> List[dict]:
    out: List[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "base_cost" not in rec or "span_cands" not in rec:
                continue
            rec["_spans"] = [(int(s), int(e)) for s, e, _ in rec["span_cands"]]
            rec["_cands"] = [list(c) for _, _, c in rec["span_cands"]]
            out.append(rec)
            if limit and len(out) >= limit:
                break
    return out


def prepare(rec: dict, vocab: CharVocab, max_paths: int) -> Optional[dict]:
    """1 文を numpy 配列に変換してキャッシュする（collate を軽くするため）。"""
    if "_prep" in rec:
        return rec["_prep"]
    spans: List[Tuple[int, int]] = rec["_spans"]
    cands: List[List[str]] = rec["_cands"]
    span_id = {k: i for i, k in enumerate(spans)}
    paths = rec["paths"][:max_paths]
    gold = rec["gold"]
    if gold >= len(paths) or len(paths) < 2:
        rec["_prep"] = None
        return None
    pos: Dict[Tuple[int, int, str], int] = {}
    for w, lst in enumerate(cands):
        for j, s in enumerate(lst):
            pos[(spans[w][0], spans[w][1], s)] = j
    path_idx: List[List[Tuple[int, int]]] = []
    for p in paths:
        one: List[Tuple[int, int]] = []
        for s, e, surf in p:
            w = span_id.get((s, e))
            j = pos.get((s, e, surf)) if w is not None else None
            if j is None:
                rec["_prep"] = None
                return None
            one.append((w, j))
        path_idx.append(one)

    ctx_ids = vocab.encode(rec.get("ctx", "")[-MAX_CTX:])
    read_ids = vocab.encode(rec["read"])
    seq = [vocab.cls] + ctx_ids + [vocab.sep] + read_ids + [vocab.sep]
    off = 1 + len(ctx_ids) + 1
    W = len(spans)
    K = MAX_K
    S = MAX_SURF_LEN
    cids = np.zeros((W, K, S), dtype=np.int64)
    cmask = np.zeros((W, K, S), dtype=np.float32)
    for w, lst in enumerate(cands):
        for j, surf in enumerate(lst[:K]):
            ids = vocab.encode(surf)[:S]
            cids[w, j, : len(ids)] = ids
            if ids:
                cmask[w, j, : len(ids)] = 1.0
    T = max(len(q) for q in path_idx)
    P = len(path_idx)
    pidx = np.zeros((P, T, 2), dtype=np.int64)
    pmask = np.zeros((P, T), dtype=np.float32)
    for pi, path in enumerate(path_idx):
        for t, (w, j) in enumerate(path):
            pidx[pi, t, 0] = w
            pidx[pi, t, 1] = j
            pmask[pi, t] = 1.0
    prep = {
        "seq": np.asarray(seq, dtype=np.int64),
        "starts": np.asarray([off + s for s, _ in spans], dtype=np.int64),
        "ends": np.asarray([off + e for _, e in spans], dtype=np.int64),
        "cand_ids": cids,
        "cand_mask": cmask,
        "pidx": pidx,
        "pmask": pmask,
        "base_cost": np.asarray(
            rec.get("base_cost_gen") or rec["base_cost"], dtype=np.float32
        ),
        "w": W,
        "p": P,
        "t": T,
        "gold": gold,
        "kind": rec.get("kind", ""),
    }
    rec["_prep"] = prep
    return prep


def collate(
    preps: Sequence[dict], vocab: CharVocab, device: torch.device
) -> Dict[str, Any]:
    """numpy で pad して GPU へ（Python ループを最小化）。"""
    B = len(preps)
    P = max(p["p"] for p in preps)
    T = max(p["t"] for p in preps)
    W = max(p["w"] for p in preps)
    L = max(len(p["seq"]) for p in preps)
    K, S = MAX_K, MAX_SURF_LEN

    input_ids = np.zeros((B, L), dtype=np.int64)
    attn = np.zeros((B, L), dtype=np.int64)
    starts = np.zeros((B, W), dtype=np.int64)
    ends = np.zeros((B, W), dtype=np.int64)
    cidx = np.zeros((B, W, K, S), dtype=np.int64)
    cmask = np.zeros((B, W, K, S), dtype=np.float32)
    smask = np.zeros((B, W), dtype=np.float32)
    pidx = np.zeros((B, P, T, 2), dtype=np.int64)
    pmask = np.zeros((B, P, T), dtype=np.float32)
    base = np.zeros((B, P), dtype=np.float32)
    nmask = np.zeros((B, P), dtype=np.float32)
    gold = np.zeros((B,), dtype=np.int64)
    kinds: List[str] = []
    for b, p in enumerate(preps):
        l = len(p["seq"])
        input_ids[b, :l] = p["seq"]
        attn[b, :l] = 1
        w = p["w"]
        starts[b, :w] = p["starts"]
        ends[b, :w] = p["ends"]
        smask[b, :w] = 1.0
        cidx[b, :w] = p["cand_ids"]
        cmask[b, :w] = p["cand_mask"]
        pp, tt = p["p"], p["t"]
        pidx[b, :pp, :tt] = p["pidx"]
        pmask[b, :pp, :tt] = p["pmask"]
        base[b, :pp] = p["base_cost"][:pp]
        nmask[b, :pp] = 1.0
        gold[b] = p["gold"]
        kinds.append(p["kind"])

    t = lambda a, d=torch.long: torch.as_tensor(a, dtype=d).to(device, non_blocking=True)  # noqa: E731
    return {
        "input_ids": t(input_ids),
        "attention_mask": t(attn),
        "starts": t(starts),
        "ends": t(ends),
        "cand_index": t(cidx),
        "cand_mask": t(cmask, torch.float32),
        "span_mask": t(smask, torch.float32),
        "pidx": t(pidx),
        "pmask": t(pmask, torch.float32),
        "base_cost": t(base, torch.float32),
        "path_mask": t(nmask, torch.float32),
        "gold": t(gold),
        "kind": kinds,
    }


# ---------------------------------------------------------------------------
# 採点
# ---------------------------------------------------------------------------


def span_logp(model: InferenceScorer, batch: Dict[str, Any]) -> torch.Tensor:
    logits = model(
        batch["input_ids"],
        batch["attention_mask"],
        batch["starts"],
        batch["ends"],
        batch["cand_index"],
        batch["cand_mask"],
    )
    # 候補として存在しないスロット（cand_mask が全 0）を落とす
    valid = (batch["cand_mask"].sum(-1) > 0) & (batch["span_mask"].unsqueeze(-1) > 0)
    logits = logits.masked_fill(~valid, -1e4)
    return F.log_softmax(logits.float(), dim=-1)  # (B,W,K)


def path_logp(logp: torch.Tensor, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    B, P, T, _ = batch["pidx"].shape
    w = batch["pidx"][..., 0]
    j = batch["pidx"][..., 1]
    b_idx = torch.arange(B, device=logp.device).view(B, 1, 1).expand(B, P, T)
    vals = logp[b_idx, w, j] * batch["pmask"]  # (B,P,T)
    return vals.sum(-1), batch["pmask"].sum(-1)  # (B,P)


def fused_scores(
    logp: torch.Tensor, batch: Dict[str, Any], beta: torch.Tensor, fuse: bool
) -> torch.Tensor:
    sum_lp, _ = path_logp(logp, batch)
    if not fuse:
        return sum_lp
    return -batch["base_cost"] + beta * sum_lp


def loss_for(
    scores: torch.Tensor,
    batch: Dict[str, Any],
    margin: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """listwise CE（+ 任意で margin pairwise）。"""
    mask = batch["path_mask"]
    scores = scores.masked_fill(mask == 0, -1e4)
    gold = batch["gold"]
    ce = F.cross_entropy(scores, gold)
    acc = (scores.argmax(-1) == gold).float().mean()
    if margin <= 0:
        return ce, acc
    gold_s = scores.gather(1, gold.view(-1, 1)).squeeze(1)
    others = scores.clone()
    others.scatter_(1, gold.view(-1, 1), -1e4)
    pair = F.softplus(-(gold_s.unsqueeze(1) - others - margin))
    pair = (pair * mask).sum() / mask.sum().clamp(min=1.0)
    return ce + pair, acc


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(t, 1.0)))


@torch.no_grad()
def evaluate(model: SpanScorer, recs: Sequence[dict], vocab: CharVocab,
             device: torch.device, beta: torch.Tensor, fuse: bool,
             batch_size: int = 8) -> Dict[str, float]:
    model.eval()
    n = hit = hit_softmax = 0
    ce_sum = 0.0
    kinds: Dict[str, List[int]] = {}
    for i in range(0, len(recs), batch_size):
        preps = [prepare(r, vocab, 16) for r in recs[i: i + batch_size]]
        preps = [p for p in preps if p is not None]
        if not preps:
            continue
        batch = collate(preps, vocab, device)
        logp = span_logp(model, batch)
        scores = fused_scores(logp, batch, beta, fuse)
        _, acc = loss_for(scores, batch, 0.0)
        pred = scores.masked_fill(batch["path_mask"] == 0, -1e4).argmax(-1)
        ok = (pred == batch["gold"])
        lp = fused_scores(logp, batch, beta, False)
        ok2 = (lp.masked_fill(batch["path_mask"] == 0, -1e4).argmax(-1) == batch["gold"])
        n += ok.numel()
        hit += int(ok.sum())
        hit_softmax += int(ok2.sum())
        ce_sum += float(loss_for(scores, batch, 0.0)[0]) * ok.numel()
        for k, o in zip(batch["kind"], ok.tolist()):
            kinds.setdefault(k, []).append(int(o))
    model.train()
    out = {
        "n": n,
        "path_acc": hit / max(n, 1),
        "path_acc_softmax_only": hit_softmax / max(n, 1),
        "ce": ce_sum / max(n, 1),
    }
    for k, v in kinds.items():
        out[f"path_acc_{k}"] = sum(v) / max(len(v), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Cost-Fused Listwise 再ランク学習（v4）")
    ap.add_argument("--data", required=True)
    ap.add_argument("--dev", default="")
    ap.add_argument("--init", default="models/scorer_v3.pt")
    ap.add_argument("--out", default="logs/retrain_v4/scorer_v4.pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=8, help="1 step の文数")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-paths", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fuse-cost", action="store_true",
                    help="score = -base_cost + beta*Σlogp（推論式一致）")
    ap.add_argument("--learn-beta", action="store_true")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--cand-pos", action="store_true",
                    help="候補表記の文字順認識（ゼロ初期化の位置埋め込み）")
    ap.add_argument("--amp", choices=["off", "bf16", "fp16"], default="bf16")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--time-budget", type=float, default=0.0,
                    help="秒。超えたら epoch 途中でも打ち切る（0=無制限）")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "scratch-small")
    vocab_size = ck.get("vocab_size", 7027)
    vocab_path = ck.get("vocab_path") or "android/app/src/main/assets/model/vocab.txt"
    hidden = ck["hidden"]
    cand_pos = bool(args.cand_pos)
    print(
        f"init: {args.init} arch={arch} hidden={hidden} vocab={vocab_size} "
        f"cand_pos={cand_pos} fuse={args.fuse_cost} learn_beta={args.learn_beta}",
        flush=True,
    )

    encoder = build_encoder(arch, vocab_size, ck.get("model_name", ""))
    base = SpanScorer(encoder, hidden, cand_pos=cand_pos).to(device)
    missing, unexpected = base.load_state_dict(ck["model"], strict=False)
    if missing:
        print(f"  warm-start missing keys (expected for cand_pos): {missing}", flush=True)
    if unexpected:
        print(f"  warm-start unexpected keys: {unexpected}", flush=True)
    if cand_pos and "cand_pos_emb.weight" in missing:
        with torch.no_grad():
            base.cand_pos_emb.weight.zero_()
    model = InferenceScorer(base).to(device)
    model.train()

    vocab = CharVocab(vocab_path)
    recs = load_records(args.data, args.limit)
    recs = [r for r in recs if prepare(r, vocab, args.max_paths) is not None]
    dev = load_records(args.dev) if args.dev else []
    if dev:
        dev = [r for r in dev if prepare(r, vocab, args.max_paths) is not None]
    print(f"train records: {len(recs)}  dev: {len(dev)}", flush=True)
    if not recs:
        raise SystemExit("no trainable records")

    raw_beta = torch.tensor(
        math.log(math.exp(args.beta) - 1.0), dtype=torch.float, device=device,
        requires_grad=args.learn_beta,
    )
    params = list(model.parameters())
    if args.learn_beta:
        params.append(raw_beta)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, len(recs) // (args.batch * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup_frac))
    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype is torch.float16))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    t0 = time.time()
    step = 0
    best = None
    history: List[Dict[str, Any]] = []
    for epoch in range(args.epochs):
        order = list(range(len(recs)))
        random.shuffle(order)
        run_loss = run_acc = 0.0
        n_run = 0
        skipped = 0
        opt.zero_grad()
        for bi in range(0, len(order), args.batch):
            preps = [prepare(recs[i], vocab, args.max_paths) for i in order[bi: bi + args.batch]]
            preps = [p for p in preps if p is not None]
            if len(preps) < 2:
                skipped += 1
                continue
            batch = collate(preps, vocab, device)
            opt.param_groups[0]["lr"] = lr_at(step, total_steps, args.lr, warmup)
            beta = F.softplus(raw_beta)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logp = span_logp(model, batch)
                scores = fused_scores(logp, batch, beta, args.fuse_cost)
                loss, acc = loss_for(scores, batch, args.margin)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += float(loss.detach())
            run_acc += float(acc)
            n_run += 1
            if (bi // args.batch + 1) % args.grad_accum == 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad()
                step += 1
            if n_run % args.log_every == 0:
                print(
                    f"  ep{epoch} step={step}/{total_steps} "
                    f"loss={run_loss / n_run:.4f} acc={run_acc / n_run:.4f} "
                    f"beta={float(F.softplus(raw_beta).detach()):.3f} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
            if args.time_budget and time.time() - t0 > args.time_budget:
                print(f"  time budget hit at {time.time() - t0:.0f}s", flush=True)
                break
        # epoch 末の残り勾配
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        rec = {
            "epoch": epoch,
            "steps": step,
            "train_loss": run_loss / max(n_run, 1),
            "train_acc": run_acc / max(n_run, 1),
            "beta": float(F.softplus(raw_beta).detach()),
            "seconds": round(time.time() - t0, 1),
        }
        if dev:
            beta = F.softplus(raw_beta)
            m = evaluate(model, dev, vocab, device, beta, args.fuse_cost)
            rec.update({f"dev_{k}": v for k, v in m.items()})
            print(f"[epoch {epoch}] {rec}", flush=True)
            score = m["path_acc"]
            if best is None or score >= best[0]:
                best = (score, epoch)
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_name": ck.get("model_name", ""),
                        "arch": arch,
                        "vocab_path": vocab_path,
                        "hidden": hidden,
                        "surfaces": ck.get("surfaces", []),
                        "k": ck.get("k", MAX_K),
                        "vocab_size": vocab_size,
                        "cand_pos": cand_pos,
                        "beta": float(beta),
                        "fuse_cost": bool(args.fuse_cost),
                        "dev_metrics": m,
                        "train_meta": {
                            "data": args.data, "epochs_done": epoch + 1,
                            "records": len(recs), "lr": args.lr,
                            "batch": args.batch, "cand_pos": cand_pos,
                        },
                    },
                    args.out,
                )
                print(f"  best so far -> {args.out}", flush=True)
        else:
            print(f"[epoch {epoch}] {rec}", flush=True)
        history.append(rec)
        if args.time_budget and time.time() - t0 > args.time_budget:
            break

    if best is None or not dev:
        torch.save(
            {
                "model": model.state_dict(),
                "model_name": ck.get("model_name", ""),
                "arch": arch,
                "vocab_path": vocab_path,
                "hidden": hidden,
                "surfaces": ck.get("surfaces", []),
                "k": ck.get("k", MAX_K),
                "vocab_size": vocab_size,
                "cand_pos": cand_pos,
                "beta": float(F.softplus(raw_beta)),
                "fuse_cost": bool(args.fuse_cost),
                "dev_metrics": {},
                "train_meta": {
                    "data": args.data, "epochs_done": args.epochs,
                    "records": len(recs), "lr": args.lr,
                    "batch": args.batch, "cand_pos": cand_pos,
                },
            },
            args.out,
        )
    hist_path = os.path.splitext(args.out)[0] + "_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"history": history, "best": best, "args": vars(args)}, f,
                  ensure_ascii=False, indent=2)
    print(f"wrote {args.out} (+{hist_path})", flush=True)


if __name__ == "__main__":
    main()
