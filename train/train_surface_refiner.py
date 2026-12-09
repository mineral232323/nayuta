"""Phase 2 Refiner（``B=1`` 非自己回帰・表記ベース BERT）の学習・オンライン蒸留。

``train/build_refiner_data.py`` が書き出した JSONL を読み、次を行う。

1. **教師学習（``teacher-12l``）**: 12 層事前学習 char-BERT を 2 ヘッド（誤り検出 +
   局所候補再採点）で fine-tune し、Phase 2 の精度上限を測る。
2. **生徒学習（``pretrained-1l`` / ``pretrained-2l``）**: ``--teacher-ckpt`` を渡すと
   教師を ``eval()`` + ``torch.no_grad()`` + AMP で同一バッチに走らせ、温度付き KL /
   MSE でオンライン蒸留する。``--init-from-teacher`` で埋め込み・先頭層・ヘッドを
   warm-start できる。

データ拡張は学習時のみ動的に適用する（合成誤り置換 + 選択的 Mask-Predict）。
dev は Pass 1 そのままに加えて、決定的な 1-span Mask ビューも別途評価する。

Phase B のフラグ（既定値は従来挙動のまま）:

- ``--p-ctx-slice``: 前後文脈 3 分割拡張の確率（``--p-drop-left`` / ``--p-keep-right``）
- ``--p-cmlm``: CMLM 可変マスクの確率（``--cmlm-min-ratio`` / ``--cmlm-max-ratio``）
- ``--mid-no-sep`` / ``--max-right-ctx``: 文途中の ``</s>`` 制御と右文脈長
- ``--use-reading-emb`` / ``--max-read-len``: スパン単位 ReadingSpanEmb
- ``--margin-weight`` / ``--margin``: 対照マージン損失

シャッフルと分割は **必ず ``random.Random(seed)`` で行う**（Phase 1 v1 では末尾 N 件を
dev にしたため、データが発生順に並んでいると dev が特定ドメインに偏った）。

例（教師）:
    uv run python -m train.train_surface_refiner --arch teacher-12l \\
        --train logs/refiner/train.jsonl --out logs/refiner/teacher_12l.pt --epochs 2

例（生徒・オンライン蒸留）:
    uv run python -m train.train_surface_refiner --arch pretrained-1l \\
        --layer-select first --init-from-teacher logs/refiner/teacher_12l.pt \\
        --teacher-ckpt logs/refiner/teacher_12l.pt \\
        --train logs/refiner/train.jsonl --out logs/refiner/student_1l.pt --epochs 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    MAX_READ_LEN,
    MODERNBERT_ARCHS,
    REFINER_MAX_CTX,
    REFINER_MAX_RIGHT_CTX,
    RefinerSample,
    RefinerVocabLike,
    apply_cand_mask,
    apply_teacher_init,
    augment_cmlm_masks,
    augment_context_slice,
    augment_corrupt,
    augment_mask,
    build_surface_refiner,
    collate_samples,
    deterministic_mask_sample,
    fuse_scores_np,
    load_refiner_vocab,
    refiner_losses,
    resolve_model_name,
    roc_auc,
    segments_to_sample,
)

# char 語彙（android の変換器と同じ vocab.txt）の既定パス。modernbert-* では使わない。
DEFAULT_CHAR_VOCAB = "android/app/src/main/assets/model/vocab.txt"


# ---------------------------------------------------------------------------
# データ読み込み
# ---------------------------------------------------------------------------


def load_jsonl(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    """Refiner 学習 JSONL を読む（``segments`` が空の行は捨てる）。"""
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("segments"):
                continue
            rows.append(rec)
            if limit and len(rows) >= limit:
                break
    return rows


def record_to_sample(rec: Mapping[str, Any], max_k: int = MAX_K) -> Optional[RefinerSample]:
    """1 レコードを :class:`RefinerSample` にする（文節 0 件なら ``None``）。"""
    segments = rec.get("segments") or []
    if not segments:
        return None
    return segments_to_sample(
        rec.get("ctx", ""),
        segments,
        max_k=max_k,
        read=rec.get("read", ""),
        gold=rec.get("gold", ""),
    )


# ---------------------------------------------------------------------------
# dev 評価
# ---------------------------------------------------------------------------


def _apply_gate(
    sample: RefinerSample,
    fused: np.ndarray,
    valid: np.ndarray,
    p_err: np.ndarray,
    *,
    tau_err_apply: float,
    tau_margin: float,
) -> List[str]:
    """自動適用ゲートを適用した表記列を返す（高信頼の正解文を壊さない安全弁）。"""
    surfaces = list(sample.surfaces)
    for w in range(sample.num_spans):
        idx = [j for j in range(valid.shape[1]) if valid[w][j] > 0]
        if len(idx) < 2:
            continue
        if float(p_err[w]) < tau_err_apply:
            continue
        best = max(idx, key=lambda j: float(fused[w][j]))
        cur = sample.pred_idx[w]
        if cur < 0 or cur >= fused.shape[1] or best == cur:
            continue
        if float(fused[w][best] - fused[w][cur]) < tau_margin:
            continue
        surfaces[w] = sample.cands[w][best]
    return surfaces


def _model_forward(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``collate_samples`` のバッチをモデルへ流す（読み埋め込みの有無を自動判定）。

    ``model.use_reading_emb`` が True なら末尾に ``read_ids`` / ``read_mask`` を足した
    8 引数で呼ぶ。False（既定）なら従来どおり 6 引数なので、既存チェックポイント・
    既存テストの挙動は一切変わらない。
    """
    args = [
        batch["input_ids"].to(device, non_blocking=True),
        batch["attention_mask"].to(device, non_blocking=True),
        batch["starts"].to(device, non_blocking=True),
        batch["ends"].to(device, non_blocking=True),
        batch["cand_ids"].to(device, non_blocking=True),
        batch["cand_mask"].to(device, non_blocking=True),
    ]
    if bool(getattr(model, "use_reading_emb", False)):
        args += [
            batch["read_ids"].to(device, non_blocking=True),
            batch["read_mask"].to(device, non_blocking=True),
        ]
    if amp_dtype is not None and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            return model(*args)
    return model(*args)


@torch.no_grad()
def _forward_samples(
    model: nn.Module,
    samples: Sequence[RefinerSample],
    vocab: RefinerVocabLike,
    device: torch.device,
    *,
    max_ctx: int,
    max_k: int,
    max_cand_len: int,
    batch_sentences: int,
    amp_dtype: Optional[torch.dtype],
    mid_no_sep: bool = False,
    max_right_ctx: int = REFINER_MAX_RIGHT_CTX,
    max_read_len: int = MAX_READ_LEN,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """サンプル列を推論し ``(err_logits, cand_logits, valid_cand_mask)`` を返す。"""
    errs: List[np.ndarray] = []
    cands: List[np.ndarray] = []
    valids: List[np.ndarray] = []
    for i in range(0, len(samples), batch_sentences):
        chunk = samples[i : i + batch_sentences]
        if not chunk:
            continue
        bt = collate_samples(
            chunk,
            vocab,
            max_ctx=max_ctx,
            max_k=max_k,
            max_cand_len=max_cand_len,
            max_right_ctx=max_right_ctx,
            mid_no_sep=mid_no_sep,
            max_read_len=max_read_len,
        )
        err, cand = _model_forward(model, bt, device, amp_dtype)
        err = err.float().cpu().numpy()
        cand = cand.float().cpu().numpy()
        valid = bt["valid_cand_mask"].numpy()
        for b, s in enumerate(chunk):
            n = s.num_spans
            errs.append(err[b, :n])
            cands.append(cand[b, :n])
            valids.append(valid[b, :n])
    return errs, cands, valids


@torch.no_grad()
def evaluate_dev(
    model: nn.Module,
    samples: Sequence[RefinerSample],
    vocab: RefinerVocabLike,
    device: torch.device,
    *,
    max_ctx: int,
    max_k: int,
    max_cand_len: int,
    batch_sentences: int,
    gamma_cand: float,
    tau_err_apply: float,
    tau_margin: float,
    amp_dtype: Optional[torch.dtype],
    mid_no_sep: bool = False,
    max_right_ctx: int = REFINER_MAX_RIGHT_CTX,
    max_read_len: int = MAX_READ_LEN,
) -> Dict[str, float]:
    """dev の ``err_auroc`` / ``err_f1`` / ``cand_acc_pass1`` / ``cand_acc_mask`` / ``fused_em``。"""
    if not samples:
        return {
            "n": 0.0,
            "err_auroc": float("nan"),
            "err_f1": 0.0,
            "cand_acc_pass1": 0.0,
            "cand_acc_mask": 0.0,
            "fused_em": 0.0,
        }
    model.eval()
    errs, cands, valids = _forward_samples(
        model,
        samples,
        vocab,
        device,
        max_ctx=max_ctx,
        max_k=max_k,
        max_cand_len=max_cand_len,
        batch_sentences=batch_sentences,
        amp_dtype=amp_dtype,
        mid_no_sep=mid_no_sep,
        max_right_ctx=max_right_ctx,
        max_read_len=max_read_len,
    )

    # Mask ビュー（決定的に 1 文節だけ [MASK] 化）は対象がある文だけで評価する
    mask_samples: List[RefinerSample] = []
    mask_owner: List[Tuple[int, int]] = []  # (サンプル index, マスクした文節)
    for i, s in enumerate(samples):
        mv = deterministic_mask_sample(s, max_k=max_k)
        if mv is not None:
            mask_samples.append(mv)
            mask_owner.append((i, int(mv.mask_span)))  # type: ignore[arg-type]
    # サンプル index -> (マスクした文節, その文節の Mask ビュー候補ロジット)
    mask_logits: Dict[int, Tuple[int, np.ndarray]] = {}
    if mask_samples:
        _me, mc, _mv = _forward_samples(
            model,
            mask_samples,
            vocab,
            device,
            max_ctx=max_ctx,
            max_k=max_k,
            max_cand_len=max_cand_len,
            batch_sentences=batch_sentences,
            amp_dtype=amp_dtype,
            mid_no_sep=mid_no_sep,
            max_right_ctx=max_right_ctx,
            max_read_len=max_read_len,
        )
        for (src, w_target), cand in zip(mask_owner, mc):
            mask_logits[src] = (w_target, cand[w_target])

    y_all: List[int] = []
    p_all: List[float] = []
    pred_err_all: List[int] = []
    cand_ok = cand_tot = 0
    cand_ok_mask = cand_tot_mask = 0
    em = 0
    for i, s in enumerate(samples):
        fused = fuse_scores_np(s.s1_scores, cands[i], valids[i], gamma_cand)
        p_err = 1.0 / (1.0 + np.exp(-errs[i].astype(np.float64)))
        for w in range(s.num_spans):
            if s.supervise_err[w]:
                y_all.append(int(s.is_err[w]))
                p_all.append(float(p_err[w]))
                pred_err_all.append(int(p_err[w] >= 0.5))
            if s.supervise_cand[w] and s.gold_idx[w] >= 0:
                cand_tot += 1
                if int(np.argmax(fused[w])) == s.gold_idx[w]:
                    cand_ok += 1
        # Mask ビューはマスクした文節 1 つだけを Pass 2 の候補精度として数える
        mi = mask_logits.get(i)
        if mi is not None:
            w_target, cand_logits_masked = mi
            if s.supervise_cand[w_target] and s.gold_idx[w_target] >= 0:
                fused_m = fuse_scores_np(
                    s.s1_scores[w_target], cand_logits_masked, valids[i][w_target], gamma_cand
                )
                cand_tot_mask += 1
                if int(np.argmax(fused_m)) == s.gold_idx[w_target]:
                    cand_ok_mask += 1
        surfaces = _apply_gate(
            s,
            fused,
            valids[i],
            p_err,
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
        )
        if "".join(surfaces) == s.gold:
            em += 1

    f1 = 0.0
    if y_all:
        tp = sum(1 for y, p in zip(y_all, pred_err_all) if y == 1 and p == 1)
        fp = sum(1 for y, p in zip(y_all, pred_err_all) if y == 0 and p == 1)
        fn = sum(1 for y, p in zip(y_all, pred_err_all) if y == 1 and p == 0)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    n = max(len(samples), 1)
    return {
        "n": float(len(samples)),
        "err_auroc": roc_auc(y_all, p_all),
        "err_f1": round(float(f1), 4),
        "cand_acc_pass1": round(cand_ok / max(cand_tot, 1), 4),
        "cand_acc_mask": round(cand_ok_mask / max(cand_tot_mask, 1), 4),
        "fused_em": round(em / n, 4),
        "gamma_cand": round(float(gamma_cand), 4),
    }


# ---------------------------------------------------------------------------
# チェックポイント
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: str,
    model: nn.Module,
    *,
    arch: str,
    vocab_size: int,
    model_name: str,
    layer_select: str,
    max_ctx: int,
    sep_id: int,
    mask_id: int,
    k: int,
    cand_len: int,
    vocab_type: str = "char",
    tokenizer: str = "",
    mask_token_id: int = 4,
    cand_emb_norm: bool = False,
    mid_no_sep: bool = False,
    use_reading_emb: bool = False,
    max_read_len: int = MAX_READ_LEN,
    max_right_ctx: int = REFINER_MAX_RIGHT_CTX,
    use_path_head: bool = False,
    metrics: Mapping[str, Any],
) -> None:
    """最良チェックポイントを ``.tmp`` 経由で原子的に保存する。

    Phase B の推論時フォーマットに関わる設定（``mid_no_sep`` / ``use_reading_emb`` /
    ``max_read_len`` / ``max_right_ctx``）も忘れずに残す。書き出し・評価はこれを読む。

    Phase C の ``use_path_head`` が True のときは、経路融合重み
    ``path_w_cost`` / ``path_w_head`` / ``path_w_err`` / ``path_w_cand``（``exp`` 後）も
    保存する。評価・書き出しはこの値から融合式を組み立てる。
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    ck: Dict[str, Any] = {
        "arch": arch,
        "vocab_size": int(vocab_size),
        "model_name": model_name,
        "layer_select": layer_select,
        "max_ctx": int(max_ctx),
        "sep_id": int(sep_id),
        "mask_id": int(mask_id),
        "k": int(k),
        "cand_len": int(cand_len),
        "vocab_type": vocab_type,
        "tokenizer": tokenizer,
        "span_dropout": float(getattr(model, "span_dropout", 0.0)),
        "mask_token_id": int(mask_token_id),
        "cand_emb_norm": bool(cand_emb_norm),
        "mid_no_sep": bool(mid_no_sep),
        "use_reading_emb": bool(use_reading_emb),
        "max_read_len": int(max_read_len),
        "max_right_ctx": int(max_right_ctx),
        "use_path_head": bool(use_path_head),
        "gamma_cand": float(model.gamma_cand.item()),  # type: ignore[attr-defined]
        "metrics": dict(metrics),
        "model": model.state_dict(),
    }
    if bool(use_path_head):
        # 経路融合重み（``exp`` 後の実数。Android 側と評価スクリプトが直接使う）
        for name in ("path_w_cost", "path_w_head", "path_w_err", "path_w_cand"):
            ck[name] = float(getattr(model, name).item())
    torch.save(ck, tmp)
    os.replace(tmp, path)



# ---------------------------------------------------------------------------
# 蒸留損失
# ---------------------------------------------------------------------------


def distill_losses(
    student_err: torch.Tensor,
    student_cand: torch.Tensor,
    teacher_err: torch.Tensor,
    teacher_cand: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    temp: float = 2.0,
    w_cand_kl: float = 0.5,
    w_cand_mse: float = 0.3,
    w_err: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """オンライン教師蒸留の損失（``cand`` の KL + MSE、``err`` の MSE + ソフト BCE）。"""
    valid = batch["valid_cand_mask"]
    span_mask = batch["span_mask"]
    t = max(float(temp), 1e-3)

    s_cand = apply_cand_mask(student_cand, valid)
    t_cand = apply_cand_mask(teacher_cand, valid)

    p_t = F.softmax(t_cand / t, dim=-1)
    log_p_s = F.log_softmax(s_cand / t, dim=-1)
    kl = F.kl_div(log_p_s, p_t, reduction="none").sum(-1) * (t * t)  # (B, W)
    loss_cand_kl = (kl * span_mask).sum() / span_mask.sum().clamp(min=1.0)

    mse_c = ((student_cand - teacher_cand) ** 2) * valid.to(student_cand.dtype)
    mse_c = mse_c.sum(-1) / valid.to(student_cand.dtype).sum(-1).clamp(min=1.0)
    loss_cand_mse = (mse_c * span_mask).sum() / span_mask.sum().clamp(min=1.0)

    err_weight = batch["err_weight"]
    mse_e = (student_err - teacher_err) ** 2
    loss_err_mse = (mse_e * err_weight).sum() / err_weight.sum().clamp(min=1.0)
    soft_bce = F.binary_cross_entropy_with_logits(
        student_err, torch.sigmoid(teacher_err), reduction="none"
    )
    loss_err_bce = (soft_bce * err_weight).sum() / err_weight.sum().clamp(min=1.0)

    total = (
        float(w_cand_kl) * loss_cand_kl
        + float(w_cand_mse) * loss_cand_mse
        + float(w_err) * (loss_err_mse + loss_err_bce)
    )
    return {
        "total": total,
        "cand_kl": loss_cand_kl,
        "cand_mse": loss_cand_mse,
        "err_mse": loss_err_mse,
        "err_bce": loss_err_bce,
    }


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Refiner の学習・オンライン蒸留")
    ap.add_argument(
        "--arch",
        default="teacher-12l",
        choices=[
            "teacher-12l",
            "pretrained-1l",
            "pretrained-2l",
            "pretrained-4l",
            "pretrained-6l",
            "student-4l-384",
            "student-6l-384",
            "modernbert-30m",
            "modernbert-70m",
            "scratch-tiny",
        ],
        help=(
            "teacher-12l=精度上限+蒸留教師 / pretrained-Nl=事前学習N層の生徒 / "
            "student-Nl-384=軽量生徒 / modernbert-30m・70m=ModernBERT-ja（サブワード語彙）"
        ),
    )
    # 既定のモデル名は arch から解決する（modernbert-* は sbintuitions/modernbert-ja-*）
    ap.add_argument("--model-name", default="", help="HF モデル名（省略時は arch から解決）")
    ap.add_argument(
        "--vocab",
        default="",
        help=(
            "語彙ファイル or トークナイザ名・ディレクトリ（省略時は char なら "
            f"{DEFAULT_CHAR_VOCAB}、subword なら --model-name）"
        ),
    )
    ap.add_argument(
        "--vocab-type",
        default="",
        choices=["", "char", "subword"],
        help="語彙の種類（省略時は arch から推定：modernbert-* は subword）",
    )
    ap.add_argument("--train", required=True, help="学習用 JSONL（build_refiner_data.py の出力）")
    ap.add_argument("--dev", default="", help="検証用 JSONL（省略時は train をシャッフルして 5%% 分割）")
    ap.add_argument("--out", required=True, help="最良チェックポイント保存先 .pt")
    ap.add_argument("--init-ckpt", default="", help="既存チェックポイントから再開")
    ap.add_argument("--init-encoder", default="", help="MLM 事前学習済み encoder 重み .pt を読み込む")
    ap.add_argument(
        "--init-from-teacher",
        default="",
        help="教師チェックポイントから埋め込み・先頭層・ヘッドをコピーして warm-start",
    )
    ap.add_argument("--teacher-ckpt", default="", help="オンライン蒸留の教師チェックポイント")
    ap.add_argument("--distill-cand-kl", type=float, default=0.5, help="候補 KL 蒸留の重み")
    ap.add_argument("--distill-cand-mse", type=float, default=0.3, help="候補生スコア MSE の重み")
    ap.add_argument("--distill-err-weight", type=float, default=0.5, help="誤り検出蒸留の重み")
    ap.add_argument("--distill-temp", type=float, default=2.0, help="蒸留温度 T")
    ap.add_argument("--cand-raw-weight", type=float, default=0.3, help="L_cand_raw の重み")
    ap.add_argument("--err-pos-weight", type=float, default=3.0, help="BCE の pos_weight")
    ap.add_argument("--p-corrupt", type=float, default=0.25, help="合成誤り置換のスパン確率")
    ap.add_argument("--p-mask", type=float, default=0.35, help="Mask-Predict ビューの確率")
    ap.add_argument("--tau-mask", type=float, default=0.25, help="dev 指標の Mask 発動閾値")
    ap.add_argument("--tau-err-apply", type=float, default=0.25, help="dev 指標の自動適用閾値")
    ap.add_argument("--tau-margin", type=float, default=0.5, help="dev 指標の適用マージン")
    ap.add_argument("--layer-select", default="first", choices=["first", "even"])
    ap.add_argument("--max-k", type=int, default=MAX_K)
    ap.add_argument("--max-ctx", type=int, default=REFINER_MAX_CTX)
    ap.add_argument("--cand-len", type=int, default=MAX_CAND_LEN)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument(
        "--batch-sentences",
        "--batch-size",
        dest="batch_sentences",
        type=int,
        default=16,
        help="1 バッチの文数（--batch-size でも指定できる）",
    )
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--span-dropout", type=float, default=0.0, help="cand_head 内の h_span ドロップ率")
    ap.add_argument(
        "--cand-emb-norm",
        action="store_true",
        help="候補表記の埋め込みを LayerNorm して h_ctx とスケールを揃える（ModernBERT 向け）",
    )
    ap.add_argument("--init-svd", action="store_true", help="384 次元生徒の埋め込みを SVD で初期化する")
    ap.add_argument("--init-gamma", type=float, default=1.0)
    # --- Phase B（前後文脈 3 分割 / 文途中 </s> 制御 / CMLM / 読み埋め込み / マージン損失） ---
    ap.add_argument(
        "--mid-no-sep",
        action="store_true",
        help="文途中の左文脈のときに [SEP] を挟まず直結する（文末文字なら [SEP] を残す）",
    )
    ap.add_argument(
        "--use-reading-emb",
        action="store_true",
        help="スパン単位の読み埋め込み（ReadingSpanEmb）を使う。ONNX は 8 入力になる",
    )
    ap.add_argument("--max-read-len", type=int, default=MAX_READ_LEN, help="読みの最大トークン数")
    ap.add_argument(
        "--max-right-ctx",
        type=int,
        default=REFINER_MAX_RIGHT_CTX,
        help="右文脈の最大トークン数（左と違い先頭を残す）",
    )
    ap.add_argument(
        "--p-ctx-slice",
        type=float,
        default=0.0,
        help="前後文脈 3 分割拡張の確率（0 で無効・既定）",
    )
    ap.add_argument("--p-drop-left", type=float, default=0.25, help="3 分割時に左文脈を捨てる確率")
    ap.add_argument("--p-keep-right", type=float, default=0.25, help="3 分割時に右文脈を残す確率")
    ap.add_argument("--p-cmlm", type=float, default=0.0, help="CMLM 可変マスクの確率（0 で無効・既定）")
    ap.add_argument("--cmlm-min-ratio", type=float, default=0.15, help="CMLM マスク率の下限")
    ap.add_argument("--cmlm-max-ratio", type=float, default=0.80, help="CMLM マスク率の上限")
    ap.add_argument("--margin-weight", type=float, default=0.0, help="対照マージン損失の重み（0 で無効）")
    ap.add_argument("--margin", type=float, default=1.0, help="マージン損失の margin")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype: Optional[torch.dtype] = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"device={device} amp={amp_dtype} arch={args.arch}", flush=True)

    # arch から HF モデル名と語彙種別を解決する（modernbert-* は subword トークナイザ）
    model_name = resolve_model_name(args.arch, args.model_name)
    vocab_type = args.vocab_type or ("subword" if args.arch in MODERNBERT_ARCHS else "char")
    vocab_src = args.vocab or (model_name if vocab_type == "subword" else DEFAULT_CHAR_VOCAB)
    vocab = load_refiner_vocab(vocab_src, model_name=model_name, vocab_type=vocab_type)
    print(
        f"vocab: type={vocab_type} src={vocab_src} size={vocab.size} pad={vocab.pad} "
        f"unk={vocab.unk} cls={vocab.cls} sep={vocab.sep} mask={vocab.mask}",
        flush=True,
    )

    train_rows = load_jsonl(args.train, args.limit_train)
    if args.dev:
        dev_rows = load_jsonl(args.dev, args.limit_dev)
    else:
        # 「末尾 N 件を dev」はデータの並び順に偏るので必ずシャッフルしてから分割する
        random.Random(args.seed).shuffle(train_rows)
        n_dev = max(min(len(train_rows) // 20, 2000), min(200, len(train_rows) // 5))
        if n_dev > 0:
            dev_rows = train_rows[-n_dev:]
            train_rows = train_rows[:-n_dev]
        else:
            dev_rows = []
    print(f"train={len(train_rows)} dev={len(dev_rows)}", flush=True)
    if not train_rows:
        raise SystemExit("学習データが 0 件です")

    def _rate(rows: Sequence[Mapping[str, Any]], pred) -> float:
        if not rows:
            return 0.0
        return sum(1 for r in rows if pred(r)) / len(rows)

    def _has_err_span(r: Mapping[str, Any]) -> bool:
        return any(int(s["is_err"]) for s in r.get("segments") or [])

    def _has_sup_cand(r: Mapping[str, Any]) -> bool:
        return any(bool(s["supervise_cand"]) for s in r.get("segments") or [])

    # 分割後の偏り（文脈付き率・誤り率・候補教師率）は必ずログに出す
    print(
        f"dev stats: n={len(dev_rows)} "
        f"ctx_rate={_rate(dev_rows, lambda r: bool((r.get('ctx') or '').strip()))*100:.1f}% "
        f"has_err_rate={_rate(dev_rows, lambda r: bool(r.get('has_err')))*100:.1f}% "
        f"err_span_rate={_rate(dev_rows, _has_err_span)*100:.1f}% "
        f"supervise_cand_rate={_rate(dev_rows, _has_sup_cand)*100:.1f}%",
        flush=True,
    )
    print(
        f"train stats: n={len(train_rows)} "
        f"ctx_rate={_rate(train_rows, lambda r: bool((r.get('ctx') or '').strip()))*100:.1f}% "
        f"has_err_rate={_rate(train_rows, lambda r: bool(r.get('has_err')))*100:.1f}%",
        flush=True,
    )

    model = build_surface_refiner(
        args.arch,
        vocab_size=vocab.size,
        model_name=model_name,
        dropout=args.dropout,
        init_gamma=args.init_gamma,
        layer_select=args.layer_select,
        max_cand_len=args.cand_len,
        span_dropout=args.span_dropout,
        cand_emb_norm=bool(args.cand_emb_norm),
        mask_token_id=int(vocab.mask),
        use_reading_emb=bool(args.use_reading_emb),
        max_read_len=args.max_read_len,
    )
    if args.init_svd:
        from train.surface_reranker import init_student_embeddings_svd

        init_student_embeddings_svd(model, model_name)
        print(f"initialized embeddings via SVD from {model_name}", flush=True)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        print(f"loaded init checkpoint: {args.init_ckpt}", flush=True)
    elif args.init_encoder:
        eck = torch.load(args.init_encoder, map_location="cpu", weights_only=False)
        res = model.encoder.load_state_dict(eck["encoder"], strict=False)
        non_pooler_missing = [k for k in res.missing_keys if not k.startswith("pooler.")]
        if res.unexpected_keys or non_pooler_missing:
            raise RuntimeError(
                f"init_encoder key mismatch: missing={non_pooler_missing} unexpected={res.unexpected_keys}"
            )
        print(f"loaded pretrained encoder: {args.init_encoder} (ignored pooler={res.missing_keys})", flush=True)
    elif args.init_from_teacher:
        copied = apply_teacher_init(model, args.init_from_teacher, layer_select=args.layer_select)
        print(
            f"initialized student from teacher {args.init_from_teacher}: "
            f"embeddings={copied['embeddings']} layers={copied['layers']} "
            f"heads={copied['heads']} (layer_select={args.layer_select})",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params={n_params/1e6:.2f}M hidden={model.hidden}", flush=True)
    model.to(device)

    teacher: Optional[nn.Module] = None
    if args.teacher_ckpt:
        tck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        tarch = tck.get("arch", "teacher-12l")
        teacher = build_surface_refiner(
            tarch,
            vocab_size=int(tck.get("vocab_size", vocab.size)),
            model_name=tck.get("model_name", args.model_name),
            dropout=args.dropout,
            layer_select=tck.get("layer_select", "first"),
            max_cand_len=int(tck.get("cand_len", args.cand_len)),
            span_dropout=float(tck.get("span_dropout", 0.0)),
            cand_emb_norm=bool(tck.get("cand_emb_norm", False)),
            mask_token_id=int(tck.get("mask_token_id", tck.get("mask_id", 4))),
            use_reading_emb=bool(tck.get("use_reading_emb", False)),
            max_read_len=int(tck.get("max_read_len", args.max_read_len)),
        )
        teacher.load_state_dict(tck["model"])
        teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(
            f"teacher loaded: {args.teacher_ckpt} arch={tarch} "
            f"gamma_cand={float(tck.get('gamma_cand', 1.0)):.4f}",
            flush=True,
        )
        del tck

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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

    # dev は拡張せず Pass 1 のまま固定する（拡張は train のみ）
    dev_samples: List[RefinerSample] = []
    for rec in dev_rows:
        s = record_to_sample(rec, max_k=args.max_k)
        if s is not None:
            dev_samples.append(s)

    rng = random.Random(args.seed)
    best_key = (-1.0, -1.0)
    best_metrics: Dict[str, Any] = {}
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)

        ep_loss = ep_total = 0.0
        ep_err = ep_fused = ep_raw = ep_distill = ep_margin = 0.0
        n_micro = 0
        corpus_applied = 0
        mask_applied = 0
        slice_applied = 0
        t0 = time.time()

        for i in range(0, len(order), args.batch_sentences):
            chunk = [train_rows[j] for j in order[i : i + args.batch_sentences]]
            samples: List[RefinerSample] = []
            for rec in chunk:
                s = record_to_sample(rec, max_k=args.max_k)
                if s is None:
                    continue
                # Phase B: 前後文脈 3 分割（対象区間だけを 1 サンプルにする）
                if args.p_ctx_slice > 0 and augment_context_slice(
                    s,
                    rng,
                    p_slice=args.p_ctx_slice,
                    p_drop_left=args.p_drop_left,
                    p_keep_right=args.p_keep_right,
                ):
                    slice_applied += 1
                # 合成誤り置換（ELECTRA 型ハード負例）
                if augment_corrupt(s, rng, p_corrupt=args.p_corrupt, max_k=args.max_k):
                    corpus_applied += 1
                # Phase B: CMLM 可変マスク（有効時のみ）／従来の 1-span Mask-Predict
                if args.p_cmlm > 0:
                    if augment_cmlm_masks(
                        s,
                        rng,
                        p_cmlm=args.p_cmlm,
                        min_ratio=args.cmlm_min_ratio,
                        max_ratio=args.cmlm_max_ratio,
                        max_k=args.max_k,
                    ):
                        mask_applied += 1
                elif augment_mask(s, rng, p_mask=args.p_mask, max_k=args.max_k) is not None:
                    mask_applied += 1
                samples.append(s)
            if not samples:
                continue

            bt = collate_samples(
                samples,
                vocab,
                max_ctx=args.max_ctx,
                max_k=args.max_k,
                max_cand_len=args.cand_len,
                max_right_ctx=args.max_right_ctx,
                mid_no_sep=bool(args.mid_no_sep),
                max_read_len=args.max_read_len,
            )
            err_logits, cand_logits = _model_forward(model, bt, device, amp_dtype)
            err_logits = err_logits.float()
            cand_logits = cand_logits.float()

            losses = refiner_losses(
                err_logits,
                cand_logits,
                {k: v.to(device) for k, v in bt.items() if isinstance(v, torch.Tensor)},
                err_pos_weight=args.err_pos_weight,
                # Tensor のまま渡して log_gamma_cand に勾配を通す
                gamma_cand=model.gamma_cand,
                cand_raw_weight=args.cand_raw_weight,
                margin_weight=args.margin_weight,
                margin=args.margin,
            )
            loss = losses["total"]

            distill_total = 0.0
            if teacher is not None:
                with torch.no_grad():
                    t_err, t_cand = _model_forward(teacher, bt, device, amp_dtype)
                d = distill_losses(
                    err_logits,
                    cand_logits,
                    t_err.float(),
                    t_cand.float(),
                    {k: v.to(device) for k, v in bt.items() if isinstance(v, torch.Tensor)},
                    temp=args.distill_temp,
                    w_cand_kl=args.distill_cand_kl,
                    w_cand_mse=args.distill_cand_mse,
                    w_err=args.distill_err_weight,
                )
                loss = loss + d["total"]
                distill_total = float(d["total"].item())

            scaled = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            ep_loss += float(loss.item())
            ep_err += float(losses["err"].item())
            ep_fused += float(losses["cand_fused"].item())
            ep_raw += float(losses["cand_raw"].item())
            ep_margin += float(losses["margin"].item())
            ep_distill += distill_total
            n_micro += 1

            last = (i + args.batch_sentences) >= len(order)
            if (i // max(args.batch_sentences, 1) + 1) % args.grad_accum == 0 or last:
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
                        f"loss={ep_loss/max(n_micro,1):.4f} err={ep_err/max(n_micro,1):.4f} "
                        f"fused={ep_fused/max(n_micro,1):.4f} raw={ep_raw/max(n_micro,1):.4f} "
                        f"margin={ep_margin/max(n_micro,1):.4f} "
                        f"distill={ep_distill/max(n_micro,1):.4f} "
                        f"gamma={float(model.gamma_cand.item()):.3f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )

        ep_total = n_micro
        dev_m = evaluate_dev(
            model,
            dev_samples,
            vocab,
            device,
            max_ctx=args.max_ctx,
            max_k=args.max_k,
            max_cand_len=args.cand_len,
            batch_sentences=max(args.batch_sentences * 2, 1),
            gamma_cand=float(model.gamma_cand.item()),
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
            amp_dtype=amp_dtype,
            mid_no_sep=bool(args.mid_no_sep),
            max_right_ctx=args.max_right_ctx,
            max_read_len=args.max_read_len,
        )
        print(
            f"[epoch {ep}] micro={ep_total} loss={ep_loss/max(ep_total,1):.4f} "
            f"aug(corrupt={corpus_applied}, mask={mask_applied}, slice={slice_applied}) "
            f"dev: auroc={dev_m['err_auroc']:.4f} f1={dev_m['err_f1']:.4f} "
            f"cand@pass1={dev_m['cand_acc_pass1']*100:.2f}% "
            f"cand@mask={dev_m['cand_acc_mask']*100:.2f}% "
            f"fused_em={dev_m['fused_em']*100:.2f}% "
            f"gamma={dev_m['gamma_cand']:.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        # 変換 EM・Mask 候補精度・誤り検出 AUROC の総合スコアで最良エポックを選ぶ
        auroc = dev_m["err_auroc"]
        auroc = 0.0 if auroc != auroc else auroc  # NaN 対策
        composite = 0.5 * dev_m["fused_em"] + 0.3 * dev_m["cand_acc_mask"] + 0.2 * auroc
        key = (round(composite, 5), round(dev_m["fused_em"], 4))
        if key > best_key:
            best_key = key
            best_metrics = dict(dev_m, epoch=ep)
            save_checkpoint(
                args.out,
                model,
                arch=args.arch,
                vocab_size=vocab.size,
                model_name=model_name,
                vocab_type=vocab_type,
                tokenizer=vocab_src if vocab_type == "subword" else "",
                layer_select=args.layer_select,
                max_ctx=args.max_ctx,
                sep_id=vocab.sep,
                mask_id=vocab.mask,
                k=args.max_k,
                cand_len=args.cand_len,
                mask_token_id=int(vocab.mask),
                cand_emb_norm=bool(args.cand_emb_norm),
                mid_no_sep=bool(args.mid_no_sep),
                use_reading_emb=bool(args.use_reading_emb),
                max_read_len=args.max_read_len,
                max_right_ctx=args.max_right_ctx,
                metrics=best_metrics,
            )
            print(f"  -> saved best checkpoint to {args.out}", flush=True)

    if not best_metrics:
        # dev が 1 件も無い場合でも最終モデルは残す（呼び出し側が冪等に再開できるように）
        save_checkpoint(
            args.out,
            model,
            arch=args.arch,
            vocab_size=vocab.size,
            model_name=model_name,
            vocab_type=vocab_type,
            tokenizer=vocab_src if vocab_type == "subword" else "",
            layer_select=args.layer_select,
            max_ctx=args.max_ctx,
            sep_id=vocab.sep,
            mask_id=vocab.mask,
            k=args.max_k,
            cand_len=args.cand_len,
            mask_token_id=int(vocab.mask),
            cand_emb_norm=bool(args.cand_emb_norm),
            mid_no_sep=bool(args.mid_no_sep),
            use_reading_emb=bool(args.use_reading_emb),
            max_read_len=args.max_read_len,
            max_right_ctx=args.max_right_ctx,
            metrics={"note": "dev empty"},
        )
        print(f"saved final checkpoint to {args.out}", flush=True)

    print(f"done: {args.out} best={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
