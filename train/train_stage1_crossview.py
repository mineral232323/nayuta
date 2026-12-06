"""Stage 1（読みベース SpanScorer）の Cross-View 蒸留学習。

表記 BERT（``SurfaceRefiner``。char 語彙の ``teacher-12l`` でもサブワード語彙の
``modernbert-70m`` でもよい）に「変換後の表記文」を読ませて得た候補分布
``cand_logits`` を教師として、6 層 / 384 次元の読みベース ``SpanScorer``
（``cand_pos=True`` + SVD 埋め込み初期化）へオンライン蒸留する。

教師と生徒で語彙が異なる場合（``t_vocab.is_subword``）は、教師の文脈・候補表記を
教師側の語彙（ModernBERT の Unigram）で、生徒の文脈・候補表記を生徒側の語彙
（``vocab.txt`` の char 語彙）で別々に符号化する。

推論時の Stage 1 入出力（``scorer.onnx``, 14MB）やレイテンシを一切増やさずに、
漢字文脈の自然さ・同音異義語弁別力を Stage 1 に移すためのスクリプト。

使い方:
    .venv/bin/python -m train.train_stage1_crossview \
        --corpus logs/exp_v5/train_corpus.jsonl \
        --teacher-ckpt logs/exp_v5/refiner_teacher_12l.pt \
        --out logs/exp_v5/scorer_v5_cv.pt \
        --epochs 2 --batch-size 32 --limit 200000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.build_refiner_data import _conn_cost  # noqa: E402
from train.numeral import parse_japanese_numeral  # noqa: E402
from train.prep_data import crc32, load_excluded  # noqa: E402
from train.scorer import CharVocab, SpanScorer, build_encoder  # noqa: E402
from train.surface_refiner import (  # noqa: E402
    INVALID_LOGIT,
    MAX_CAND_LEN,
    MAX_K,
    REFINER_MAX_CTX,
    RefinerVocab,
    apply_cand_mask,
    build_surface_refiner,
    load_refiner_vocab,
)
from train.surface_reranker import PRETRAINED_NAME  # noqa: E402

STAGE1_MAX_CTX = 64
STAGE1_MAX_READ = 48


def _init_scorer_svd(scorer: SpanScorer, vocab_size: int, model_name: str) -> None:
    """12 層 char-BERT の文字埋め込みを SVD 圧縮して Stage 1 生徒の初期値にする。"""
    from transformers import AutoModel

    teacher = AutoModel.from_pretrained(model_name)
    with torch.no_grad():
        w = teacher.embeddings.word_embeddings.weight.detach().float()
        s_emb = scorer.encoder.embeddings.word_embeddings.weight
        v = min(vocab_size, w.shape[0], s_emb.shape[0])
        h_s = s_emb.shape[1]
        mean = w[:v].mean(dim=0, keepdim=True)
        u, s, _ = torch.linalg.svd(w[:v] - mean, full_matrices=False)
        proj = u[:, :h_s] * s[:h_s].unsqueeze(0)
        scale = w[:v].std() / proj.std().clamp(min=1e-6)
        s_emb[:v].copy_(proj * scale)
    del teacher


def _span_cands_for_word(
    lex: lattice_v4.NdictLexicon,
    rd: str,
    gold_surf: str,
    max_k: int = MAX_K,
) -> Optional[Tuple[List[str], Dict[str, float], int]]:
    dict_cands = list(lex.candidates(rd))[:max_k]
    surfaces = [c.surface for c in dict_cands]
    cost_of = {c.surface: float(c.cost) for c in dict_cands}
    parsed = parse_japanese_numeral(rd) if len(rd) >= 2 else None
    if parsed and parsed[1] and parsed[0] not in cost_of and len(surfaces) < max_k:
        surfaces.append(parsed[0])
        cost_of[parsed[0]] = 12.0
    if len(surfaces) < 2 or gold_surf not in surfaces:
        return None
    return surfaces, cost_of, surfaces.index(gold_surf)


def build_training_records(
    corpus_path: str,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    *,
    limit: int = 0,
    max_k: int = MAX_K,
    exclude: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    """コーパスから Stage 1 + 教師表記の両入力を持つ学習レコードを作る。

    ``exclude`` に ``prep_data.load_excluded`` のキー集合（読みと正解表記の crc32）を
    渡すと、評価セットと完全一致する文を学習から除く（評価文のリークを防ぐ）。
    """
    rows: List[Dict[str, Any]] = []
    n_excluded = 0
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            words = rec.get("words") or []
            if not words:
                continue
            read = "".join(str(w[0]) for w in words)
            if not (2 <= len(read) <= STAGE1_MAX_READ):
                continue
            if exclude:
                gold = "".join(str(w[1]) for w in words)
                if crc32(read + "\t" + gold) in exclude:
                    n_excluded += 1
                    continue
            ctx = str(rec.get("ctx") or "")

            pos = 0
            spans_all: List[Tuple[int, int, str, str]] = []
            for rd, surf in words:
                rd_s, sf_s = str(rd), str(surf)
                spans_all.append((pos, pos + len(rd_s), rd_s, sf_s))
                pos += len(rd_s)

            # 複数候補スパンだけ教師ラベル対象にし、教師側には全単語表記を与える
            target_words: List[Dict[str, Any]] = []
            for wi, (rs, re, rd, surf) in enumerate(spans_all):
                sc = _span_cands_for_word(lex, rd, surf, max_k=max_k)
                if sc is None:
                    continue
                surfaces, cost_of, gold_idx = sc
                prev_surf = spans_all[wi - 1][3] if wi > 0 else None
                next_surf = spans_all[wi + 1][3] if wi + 1 < len(spans_all) else None
                next_uni = (
                    next((float(c.cost) for c in lex.candidates(spans_all[wi + 1][2]) if c.surface == next_surf), 0.0)
                    if next_surf is not None
                    else 0.0
                )
                local_neg_costs: List[float] = []
                for c_surf in surfaces:
                    uni = cost_of.get(c_surf, 0.0)
                    lc = _conn_cost(lm, prev_surf, c_surf, uni)
                    if next_surf is not None:
                        lc += _conn_cost(lm, c_surf, next_surf, next_uni)
                    local_neg_costs.append(-lc)
                target_words.append(
                    {
                        "wi": wi,
                        "rs": rs,
                        "re": re,
                        "cands": surfaces,
                        "local_neg": local_neg_costs,
                        "gold_idx": gold_idx,
                    }
                )
            if not target_words:
                continue
            rows.append(
                {
                    "ctx": ctx,
                    "read": read,
                    "gold_surfs": [s[3] for s in spans_all],
                    "targets": target_words,
                }
            )
            if limit and len(rows) >= limit:
                break
    if exclude:
        print(f"exclude: {n_excluded} 文を学習から除外", flush=True)
    return rows


def collate_crossview(
    batch: Sequence[Dict[str, Any]],
    s_vocab: CharVocab,
    t_vocab: RefinerVocab,
    *,
    max_k: int = MAX_K,
    max_cand_len: int = MAX_CAND_LEN,
) -> Dict[str, torch.Tensor]:
    """生徒（char 語彙）と教師（``t_vocab``）の入力を同時に組み立てる。

    候補表記の id は語彙ごとに別物になる（char 語彙は 1 文字 1 id、サブワード語彙は
    Unigram の id）。そのため生徒用の ``s_cand_ids`` と教師用の ``t_cand_ids`` を
    別々に作る。``t_vocab is s_vocab`` のときは両者が一致する。
    """
    B = len(batch)
    W = max(len(r["targets"]) for r in batch)

    s_seqs: List[List[int]] = []
    s_offs: List[int] = []
    t_seqs: List[List[int]] = []
    t_starts_all: List[List[int]] = []
    t_ends_all: List[List[int]] = []

    for r in batch:
        ctx_s = s_vocab.encode(r["ctx"][-STAGE1_MAX_CTX:]) if r["ctx"] else []
        rd_ids = s_vocab.encode(r["read"][:STAGE1_MAX_READ])
        s_offs.append(1 + len(ctx_s) + 1)
        s_seqs.append([s_vocab.cls] + ctx_s + [s_vocab.sep] + rd_ids + [s_vocab.sep])

        ctx_t = t_vocab.encode(r["ctx"][-REFINER_MAX_CTX:]) if r["ctx"] else []
        t_seq = [t_vocab.cls] + ctx_t + [t_vocab.sep]
        ws_st: List[int] = []
        ws_en: List[int] = []
        for sf in r["gold_surfs"]:
            ws_st.append(len(t_seq))
            ids = t_vocab.encode(sf) or [t_vocab.unk]
            t_seq.extend(ids)
            ws_en.append(len(t_seq))
        t_seq.append(t_vocab.sep)
        t_seqs.append(t_seq)
        t_starts_all.append([ws_st[t["wi"]] for t in r["targets"]])
        t_ends_all.append([ws_en[t["wi"]] for t in r["targets"]])

    L_s = max(len(x) for x in s_seqs)
    L_t = max(len(x) for x in t_seqs)

    s_ids = np.full((B, L_s), s_vocab.pad, dtype=np.int64)
    s_am = np.zeros((B, L_s), dtype=np.int64)
    s_st = np.zeros((B, W), dtype=np.int64)
    s_en = np.zeros((B, W), dtype=np.int64)

    t_ids = np.full((B, L_t), t_vocab.pad, dtype=np.int64)
    t_am = np.zeros((B, L_t), dtype=np.int64)
    t_st = np.zeros((B, W), dtype=np.int64)
    t_en = np.zeros((B, W), dtype=np.int64)

    s_cand_ids = np.full((B, W, max_k, max_cand_len), s_vocab.pad, dtype=np.int64)
    s_cand_mask = np.zeros((B, W, max_k, max_cand_len), dtype=np.int64)
    t_cand_ids = np.full((B, W, max_k, max_cand_len), t_vocab.pad, dtype=np.int64)
    t_cand_mask = np.zeros((B, W, max_k, max_cand_len), dtype=np.int64)
    valid = np.zeros((B, W, max_k), dtype=np.float32)
    local_neg = np.zeros((B, W, max_k), dtype=np.float32)
    gold = np.zeros((B, W), dtype=np.int64)
    wmask = np.zeros((B, W), dtype=np.float32)

    for b, r in enumerate(batch):
        ls = len(s_seqs[b])
        s_ids[b, :ls] = s_seqs[b]
        s_am[b, :ls] = 1
        lt = len(t_seqs[b])
        t_ids[b, :lt] = t_seqs[b]
        t_am[b, :lt] = 1

        off = s_offs[b]
        for w, tgt in enumerate(r["targets"]):
            s_st[b, w] = off + tgt["rs"]
            s_en[b, w] = off + tgt["re"]
            t_st[b, w] = t_starts_all[b][w]
            t_en[b, w] = t_ends_all[b][w]
            wmask[b, w] = 1.0
            gold[b, w] = tgt["gold_idx"]
            for j, c_surf in enumerate(tgt["cands"][:max_k]):
                enc = s_vocab.encode(c_surf)[:max_cand_len]
                if not enc:
                    continue
                s_cand_ids[b, w, j, : len(enc)] = enc
                s_cand_mask[b, w, j, : len(enc)] = 1
                enc_t = t_vocab.encode(c_surf)[:max_cand_len] or [t_vocab.unk]
                t_cand_ids[b, w, j, : len(enc_t)] = enc_t
                t_cand_mask[b, w, j, : len(enc_t)] = 1
                valid[b, w, j] = 1.0
                local_neg[b, w, j] = tgt["local_neg"][j]

    t = lambda a, d=torch.long: torch.as_tensor(a, dtype=d)  # noqa: E731
    return {
        "s_input_ids": t(s_ids),
        "s_attention_mask": t(s_am),
        "s_starts": t(s_st),
        "s_ends": t(s_en),
        "t_input_ids": t(t_ids),
        "t_attention_mask": t(t_am),
        "t_starts": t(t_st),
        "t_ends": t(t_en),
        "s_cand_ids": t(s_cand_ids),
        "s_cand_mask": t(s_cand_mask),
        "t_cand_ids": t(t_cand_ids),
        "t_cand_mask": t(t_cand_mask),
        "valid_cand_mask": t(valid, torch.float32),
        "local_neg": t(local_neg, torch.float32),
        "gold": t(gold),
        "wmask": t(wmask, torch.float32),
    }


def forward_student(
    scorer: SpanScorer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    cand_ids: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    hidden = scorer.encode_text(input_ids, attention_mask)
    h_span = scorer.pool_spans(hidden, starts, ends)
    B, W, H = h_span.shape
    K = cand_ids.shape[2]
    c = scorer.cand_embed(cand_ids, cand_mask)
    hs = h_span.unsqueeze(2).expand(-1, -1, K, -1)
    feats = torch.cat([hs, c, hs * c], dim=-1)
    return scorer.out(scorer.proj(feats)).squeeze(-1)


@torch.no_grad()
def eval_dev(
    scorer: SpanScorer,
    dev_rows: Sequence[Dict[str, Any]],
    s_vocab: CharVocab,
    t_vocab: RefinerVocab,
    device: torch.device,
    beta: float,
    batch_size: int = 64,
) -> Dict[str, float]:
    scorer.eval()
    ok_raw = ok_fused = tot = 0
    for i in range(0, len(dev_rows), batch_size):
        bt = collate_crossview(dev_rows[i : i + batch_size], s_vocab, t_vocab)
        logits = forward_student(
            scorer,
            bt["s_input_ids"].to(device),
            bt["s_attention_mask"].to(device),
            bt["s_starts"].to(device),
            bt["s_ends"].to(device),
            bt["s_cand_ids"].to(device),
            bt["s_cand_mask"].to(device),
        ).float()
        vm = bt["valid_cand_mask"].to(device)
        logits = logits * vm + (1.0 - vm) * INVALID_LOGIT
        logp = F.log_softmax(logits, dim=-1)
        fused = bt["local_neg"].to(device) + beta * logp
        fused = fused * vm + (1.0 - vm) * INVALID_LOGIT
        wmask = bt["wmask"].to(device) > 0
        gold = bt["gold"].to(device)
        ok_raw += int(((logits.argmax(-1) == gold) & wmask).sum())
        ok_fused += int(((fused.argmax(-1) == gold) & wmask).sum())
        tot += int(wmask.sum())
    return {
        "cand_acc_raw": round(ok_raw / max(tot, 1), 4),
        "cand_acc_fused": round(ok_fused / max(tot, 1), 4),
        "n_spans": tot,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 SpanScorer の Cross-View 蒸留")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--teacher-ckpt", required=True, help="教師 SurfaceRefiner のチェックポイント")
    ap.add_argument("--exclude-jsonl", default="",
                    help="学習から除く評価セットの JSONL（カンマ区切り）")
    ap.add_argument("--arch", default="scratch-small")
    ap.add_argument("--model-name", default=PRETRAINED_NAME)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--kl-alpha", type=float, default=0.7)
    ap.add_argument("--raw-weight", type=float, default=0.3)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    s_vocab = CharVocab(args.vocab)
    tck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    # 教師の語彙はチェックポイントに記録した tokenizer / 語彙種別から復元する
    # （char-BERT なら args.vocab、ModernBERT なら Unigram トークナイザ）
    t_vocab = load_refiner_vocab(
        tck.get("tokenizer") or tck.get("model_name") or args.vocab,
        model_name=tck.get("model_name", ""),
        vocab_type=tck.get("vocab_type", "char"),
    )
    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_K)
    lm = lattice_v4.BinBigramLM(args.bigram)

    exclude = load_excluded([p for p in args.exclude_jsonl.split(",") if p])
    print("building Stage 1 cross-view training records...", flush=True)
    rows = build_training_records(args.corpus, lex, lm, limit=args.limit, exclude=exclude)
    random.Random(args.seed).shuffle(rows)
    n_dev = min(max(len(rows) // 20, 500), 3000)
    dev_rows = rows[-n_dev:]
    train_rows = rows[:-n_dev]
    print(
        f"records: train={len(train_rows)} dev={len(dev_rows)} "
        f"s_vocab=char({s_vocab.size}) t_vocab={'subword' if t_vocab.is_subword else 'char'}({t_vocab.size})",
        flush=True,
    )

    teacher = build_surface_refiner(
        tck.get("arch", "teacher-12l"),
        vocab_size=int(tck.get("vocab_size", t_vocab.size)),
        model_name=tck.get("model_name", args.model_name),
        layer_select=tck.get("layer_select", "first"),
        max_cand_len=int(tck.get("cand_len", MAX_CAND_LEN)),
        span_dropout=float(tck.get("span_dropout", 0.0)),
        cand_emb_norm=bool(tck.get("cand_emb_norm", False)),
        mask_token_id=int(tck.get("mask_token_id", tck.get("mask_id", 4))),
    )
    teacher.load_state_dict(tck["model"])
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    del tck

    encoder = build_encoder(args.arch, s_vocab.size, args.model_name)
    hidden = int(encoder.config.hidden_size)
    scorer = SpanScorer(encoder, hidden, cand_pos=True)
    _init_scorer_svd(scorer, s_vocab.size, args.model_name)
    scorer.to(device)
    print(f"student params={sum(p.numel() for p in scorer.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_ep = max(math.ceil(len(train_rows) / args.batch_size), 1)
    total_steps = steps_per_ep * args.epochs
    warmup = max(int(total_steps * 0.05), 1)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        p = (s - warmup) / max(total_steps - warmup, 1)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_acc = -1.0
    step = 0
    t0 = time.time()
    T = max(args.temp, 1e-3)

    for ep in range(1, args.epochs + 1):
        scorer.train()
        order = list(range(len(train_rows)))
        random.shuffle(order)
        loss_sum = 0.0
        n_st = 0
        for i in range(0, len(order), args.batch_size):
            chunk = [train_rows[j] for j in order[i : i + args.batch_size]]
            bt = collate_crossview(chunk, s_vocab, t_vocab)
            s_ids = bt["s_input_ids"].to(device, non_blocking=True)
            s_am = bt["s_attention_mask"].to(device, non_blocking=True)
            s_st = bt["s_starts"].to(device, non_blocking=True)
            s_en = bt["s_ends"].to(device, non_blocking=True)
            t_ids = bt["t_input_ids"].to(device, non_blocking=True)
            t_am = bt["t_attention_mask"].to(device, non_blocking=True)
            t_st = bt["t_starts"].to(device, non_blocking=True)
            t_en = bt["t_ends"].to(device, non_blocking=True)
            t_cand_ids = bt["t_cand_ids"].to(device, non_blocking=True)
            t_cand_mask = bt["t_cand_mask"].to(device, non_blocking=True)
            s_cand_ids = bt["s_cand_ids"].to(device, non_blocking=True)
            s_cand_mask = bt["s_cand_mask"].to(device, non_blocking=True)
            vm = bt["valid_cand_mask"].to(device, non_blocking=True)
            lneg = bt["local_neg"].to(device, non_blocking=True)
            gold = bt["gold"].to(device, non_blocking=True)
            wmask = bt["wmask"].to(device, non_blocking=True)

            # 教師は教師語彙（サブワード可）、生徒は char 語彙で候補表記を符号化している
            with torch.no_grad():
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        _, t_cand = teacher(t_ids, t_am, t_st, t_en, t_cand_ids, t_cand_mask)
                else:
                    _, t_cand = teacher(t_ids, t_am, t_st, t_en, t_cand_ids, t_cand_mask)
                t_cand = apply_cand_mask(t_cand.float(), vm)

            opt.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    s_logits = forward_student(
                        scorer, s_ids, s_am, s_st, s_en, s_cand_ids, s_cand_mask
                    )
            else:
                s_logits = forward_student(
                    scorer, s_ids, s_am, s_st, s_en, s_cand_ids, s_cand_mask
                )

            s_masked = apply_cand_mask(s_logits.float(), vm)
            logp = F.log_softmax(s_masked, dim=-1)
            fused = apply_cand_mask(lneg + args.beta * logp, vm)

            denom = wmask.sum().clamp(min=1.0)
            ce_fused = F.cross_entropy(fused.reshape(-1, MAX_K), gold.reshape(-1), reduction="none").view_as(wmask)
            loss_fused = (ce_fused * wmask).sum() / denom

            ce_raw = F.cross_entropy(s_masked.reshape(-1, MAX_K), gold.reshape(-1), reduction="none").view_as(wmask)
            loss_raw = (ce_raw * wmask).sum() / denom

            p_t = F.softmax(t_cand / T, dim=-1)
            log_p_s = F.log_softmax(s_masked / T, dim=-1)
            kl = F.kl_div(log_p_s, p_t, reduction="none").sum(-1) * (T * T)
            loss_kl = (kl * wmask).sum() / denom

            loss = loss_fused + args.raw_weight * loss_raw + args.kl_alpha * loss_kl
            loss.backward()
            nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_st += 1
            step += 1
            if step % 300 == 0:
                print(
                    f"  ep={ep} step={step}/{total_steps} loss={loss_sum/n_st:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        dm = eval_dev(scorer, dev_rows, s_vocab, t_vocab, device, args.beta)
        print(f"[epoch {ep}] loss={loss_sum/max(n_st,1):.4f} dev={dm} ({time.time()-t0:.1f}s)", flush=True)
        if dm["cand_acc_fused"] >= best_acc:
            best_acc = dm["cand_acc_fused"]
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            torch.save(
                {
                    "model": scorer.state_dict(),
                    "arch": args.arch,
                    "hidden": hidden,
                    "vocab_size": s_vocab.size,
                    "vocab_path": args.vocab,
                    "k": MAX_K,
                    "cand_pos": True,
                    "dev_metrics": dm,
                },
                args.out,
            )
            print(f"  -> saved best {args.out}", flush=True)


if __name__ == "__main__":
    main()
