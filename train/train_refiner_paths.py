"""Phase C: 多分割パス比較（Listwise）で Refiner の経路スコアを学習する。

1 段目の N-best（``logs/exp_v6_stage1/nbest_train.jsonl``）から 1 文につき最大
``--max-paths`` 本の経路を選び、**経路ごとに Refiner を 1 回通して** 融合スコア

    score[p] = -path_w_cost * base_cost[p]
               + path_w_head * path_logits[p]
               + path_w_err  * Σ_w log σ(-err_logits[p, w])
               + path_w_cand * Σ_w log p(cand_logits[p, w], pred_idx[p, w])

を作り、Listwise ``CrossEntropyLoss``（正解 = ``gold``）で学習する。Stage 1 が
1 位を外した文でも、**分割の異なる経路**を含めて比較できるようになるのが狙い。

同時に ``err_head`` / ``cand_head`` が壊れないよう、補助損失
（``--aux-refiner-weight``、既定 0.3）として

- ``gold`` 経路: 全スパン ``is_err = 0`` の BCE + 複数候補スパンの正解候補当て
- 先頭誤り経路（``gold`` の ``(s, e, surf)`` 集合に含まれないスパンに ``is_err = 1``、
  含まれるスパンは ``0``）: 同上

を加える。``path_head`` の最終層はゼロ初期化してあるので、ステップ 0 の
``path_logits`` は 0（= 従来の融合式から差分だけを学ぶ）。

``--freeze-backbone`` を付けると、``path_head.`` と ``log_path_w_`` 以外のパラメータ
（ModernBERT エンコーダ・``err_head``・``cand_head``）をすべて凍結し、経路スコア用の
``path_head``（295k）と融合重み ``log_path_w_*`` だけを学ぶ。v3 本体の性能を無劣化の
まま経路選択だけを上乗せしたいときに使う。このとき補助損失は凍結済みの 2 ヘッドを
対象にするだけなので ``aux_weight = 0.0`` 相当（補助 2 行の forward / loss をスキップ）
にして無駄な計算を落とす。

使い方:
    uv run python -m train.train_refiner_paths \\
        --init-ckpt logs/exp_v6_refiner/modernbert_70m_v3.pt \\
        --out logs/exp_v6_refiner/modernbert_70m_path.pt

    # v3 本体を固定して経路スコアだけ学習する
    uv run python -m train.train_refiner_paths --freeze-backbone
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    MAX_READ_LEN,
    REFINER_MAX_CTX,
    REFINER_MAX_RIGHT_CTX,
    RefinerSample,
    apply_cand_mask,
    build_surface_refiner,
    collate_samples,
    fuse_path_scores,
    load_refiner_vocab,
    valid_cand_indices,
)
from train.train_surface_refiner import save_checkpoint  # noqa: E402

DEFAULT_DATA = "logs/exp_v6_stage1/nbest_train.jsonl"
DEFAULT_DEV = "logs/exp_v6_stage1/nbest_dev.jsonl"
DEFAULT_INIT = "logs/exp_v6_refiner/modernbert_70m_v3.pt"


# ---------------------------------------------------------------------------
# データ読み込み
# ---------------------------------------------------------------------------


def load_records(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    """N-best JSONL を読む（``base_cost`` / ``span_cands`` が無い行は捨てる）。

    ``span_cands`` は ``[[start, end, [候補...]], ...]``（文全体の辞書候補）、
    ``paths`` は ``[[[start, end, surf], ...], ...]``（経路 = 文節列）で、
    ``paths[i]`` のコストが ``base_cost[i]`` に入っている。
    """
    out: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "base_cost" not in rec or "span_cands" not in rec or "paths" not in rec:
                continue
            out.append(rec)
            if limit and len(out) >= limit:
                break
    return out


def _path_surfs(path: Sequence[Sequence[Any]]) -> str:
    """経路の表記文字列（重複経路の判定に使う）。"""
    return "".join(str(w[2]) for w in path)


def select_paths(rec: Dict[str, Any], max_paths: int) -> Optional[Tuple[List[int], int]]:
    """1 レコードから学習に使う経路を選び、``(経路 index 列, gold の位置)`` を返す。

    - ``gold`` は必ず含める
    - 分割（``(start, end)`` 列）が異なる経路を先に数本入れる（多分割比較の本体）
    - 残りは ``base_cost`` 昇順のハード負例で埋める
    - 表記列が同じ経路・``span_cands`` に載っていない表記を含む経路は捨てる
    - 有効な経路が 2 本未満、または ``gold`` が使えないレコードは ``None``
    """
    spans: List[Tuple[int, int]] = [(int(s), int(e)) for s, e, _ in rec["span_cands"]]
    cands: List[List[str]] = [list(c) for _, _, c in rec["span_cands"]]
    span_id = {k: i for i, k in enumerate(spans)}
    pos: Dict[Tuple[int, int, str], int] = {}
    for w, lst in enumerate(cands):
        for j, surf in enumerate(lst[:MAX_K]):
            pos[(spans[w][0], spans[w][1], surf)] = j

    paths: List[List[List[Any]]] = rec["paths"]
    gold = int(rec.get("gold", 0))
    if gold < 0 or gold >= len(paths):
        return None
    costs = rec.get("base_cost_gen") or rec["base_cost"]
    if len(costs) < len(paths):
        costs = rec["base_cost"]
    if len(costs) < len(paths):
        return None

    def _build(p: int) -> Optional[List[int]]:
        """経路 ``p`` を ``span_cands`` の候補 index 列に変換する（不可なら None）。"""
        idx: List[int] = []
        for s, e, surf in paths[p]:
            w = span_id.get((int(s), int(e)))
            j = pos.get((int(s), int(e), str(surf))) if w is not None else None
            if w is None or j is None:
                return None
            idx.append(j)
        return idx if idx else None

    built: Dict[int, List[int]] = {}
    for p in range(len(paths)):
        one = _build(p)
        if one is not None:
            built[p] = one
    if gold not in built:
        return None

    order = sorted(built.keys(), key=lambda p: float(costs[p]))
    gold_sig = tuple((int(s), int(e)) for s, e, _ in paths[gold])
    seen_surf = {_path_surfs(paths[gold])}
    seen_sig = {gold_sig}
    picked: List[int] = [gold]

    # (1) 分割が異なる経路を先に 2 本まで入れる（多分割比較の信号源）
    for p in order:
        if len(picked) >= min(max_paths, 3):
            break
        if p == gold:
            continue
        sig = tuple((int(s), int(e)) for s, e, _ in paths[p])
        if sig in seen_sig:
            continue
        if _path_surfs(paths[p]) in seen_surf:
            continue
        seen_sig.add(sig)
        seen_surf.add(_path_surfs(paths[p]))
        picked.append(p)

    # (2) 残りは base_cost 上位のハード負例で埋める
    for p in order:
        if len(picked) >= max_paths:
            break
        if p in picked:
            continue
        surf = _path_surfs(paths[p])
        if surf in seen_surf:
            continue
        seen_surf.add(surf)
        picked.append(p)

    if len(picked) < 2:
        return None
    picked = picked[:max_paths]
    # gold 位置（Listwise CE の正解 index）を確定する
    return picked, picked.index(gold)


def build_batch(
    rec: Dict[str, Any],
    vocab: Any,
    *,
    max_paths: int,
    max_ctx: int,
    max_k: int,
    cand_len: int,
    max_read_len: int,
    max_right_ctx: int,
) -> Optional[Dict[str, Any]]:
    """1 文を ``[経路 P 本 + gold/誤り経路 2 本]`` のバッチに変換する。

    戻り値は ``collate_samples`` の dict に次を足したもの:

    - ``num_paths``: 経路サンプル数 ``P``（先頭 ``P`` 行がスコア用）
    - ``gold_pos``: Listwise CE の正解 index
    - ``base_cost``: ``(P,)`` の 1 段目コスト
    - ``gold_text``: 正解表記（ログ用）
    """
    sel = select_paths(rec, max_paths)
    if sel is None:
        return None
    picked, gold_pos = sel
    read = str(rec.get("read", ""))
    ctx = str(rec.get("ctx", ""))
    paths = rec["paths"]
    costs = rec.get("base_cost_gen") or rec["base_cost"]
    if len(costs) < len(paths):
        costs = rec["base_cost"]
    # (start, end) -> 辞書候補列（``span_cands`` の線形探索を避ける）
    cand_by_span: Dict[Tuple[int, int], List[str]] = {
        (int(cs), int(ce)): list(clist) for cs, ce, clist in rec["span_cands"]
    }

    def _spans_cands(path: Sequence[Sequence[Any]]) -> Tuple[List[str], List[List[str]]]:
        """経路の表記列と、同名スパンの候補列（``span_cands`` 由来）を返す。"""
        surf: List[str] = []
        cd: List[List[str]] = []
        for s, e, sp in path:
            surf.append(str(sp))
            hit = cand_by_span.get((int(s), int(e)))
            cd.append(list(hit) if hit is not None else [str(sp)])
        return surf, cd

    def _make(path: Sequence[Sequence[Any]], *, is_err_all0: bool, gold_set: set) -> RefinerSample:
        surf, cd = _spans_cands(path)
        pred = [cd[w].index(surf[w]) if surf[w] in cd[w] else 0 for w in range(len(surf))]
        is_err = [0 if (is_err_all0 or (int(s), int(e), str(sp)) in gold_set) else 1
                  for s, e, sp in path]
        W = len(surf)
        reads = [read[int(s) : int(e)] for s, e, _ in path]
        s1 = np.zeros((W, max_k), dtype=np.float32)
        # スコア用サンプルは ``gold_idx = pred_idx`` にしておく（``cand_labels`` に
        # 経路が選んだ候補 index がそのまま入る = 経路スコアの cand 項が作れる）
        return RefinerSample(
            ctx=ctx,
            surfaces=surf,
            cands=cd,
            s1_scores=s1,
            pred_idx=pred,
            gold_idx=list(pred),
            is_err=is_err,
            supervise_err=[False] * W,
            supervise_cand=[False] * W,
            read=read,
            gold="",
            span_reads=reads,
        )

    gold_path = paths[picked[gold_pos]]
    gold_text = _path_surfs(gold_path)
    gold_set = {(int(s), int(e), str(sp)) for s, e, sp in gold_path}

    samples: List[RefinerSample] = []
    base_cost: List[float] = []
    # スコア用の経路サンプル（``gold_idx = pred_idx`` だけを使い、補助損失には出さない）
    for p in picked:
        samples.append(_make(paths[p], is_err_all0=False, gold_set=gold_set))
        base_cost.append(float(costs[p]))

    # 補助損失用: gold 経路（全スパン is_err = 0）と先頭誤り経路
    aux_gold = _make(gold_path, is_err_all0=True, gold_set=gold_set)
    for w in range(aux_gold.num_spans):
        aux_gold.supervise_err[w] = True
        aux_gold.supervise_cand[w] = len(valid_cand_indices(aux_gold, w, max_k)) >= 2
    samples.append(aux_gold)

    aux_err = None
    aux_err_path: Optional[Sequence[Sequence[Any]]] = None
    for p in sorted(picked, key=lambda q: float(costs[q])):
        if p == picked[gold_pos]:
            continue
        if _path_surfs(paths[p]) == gold_text:
            continue
        # 先頭誤り経路 = コスト最小の非 gold 経路（gold と同じ表記なら次点）
        aux_err = _make(paths[p], is_err_all0=False, gold_set=gold_set)
        aux_err_path = paths[p]
        break
    if aux_err is not None and aux_err_path is not None:
        for w, (s, e, sp) in enumerate(aux_err_path):
            aux_err.supervise_err[w] = True
            # 正解表記と一致するスパンだけ候補当てを監督する（誤りスパンには正解候補が無い）
            in_gold = (int(s), int(e), str(sp)) in gold_set
            aux_err.supervise_cand[w] = in_gold and (
                len(valid_cand_indices(aux_err, w, max_k)) >= 2
            )
        samples.append(aux_err)

    batch = collate_samples(
        samples,
        vocab,
        max_ctx=max_ctx,
        max_k=max_k,
        max_cand_len=cand_len,
        right_ctx="",
        max_right_ctx=max_right_ctx,
        # Phase B の文途中 </s> 制御（本学習は文末ではなく文脈直結で入れる）
        mid_no_sep=True,
        max_read_len=max_read_len,
    )
    batch["num_paths"] = len(picked)
    batch["gold_pos"] = int(gold_pos)
    batch["base_cost"] = torch.tensor(base_cost, dtype=torch.float32)
    batch["gold_text"] = gold_text
    return batch


# ---------------------------------------------------------------------------
# 損失
# ---------------------------------------------------------------------------


def _take(batch: Dict[str, Any], rows: slice) -> Dict[str, Any]:
    """``batch`` の先頭軸（= 行）だけを ``rows`` で切り出す（テンソル以外はそのまま）。"""
    n = int(batch["input_ids"].shape[0])
    return {
        k: (v[rows] if torch.is_tensor(v) and v.dim() > 0 and int(v.shape[0]) == n else v)
        for k, v in batch.items()
    }


def _forward_paths(model: Any, batch: Dict[str, Any], rows: slice) -> Tuple[Any, Any, Any]:
    """``collate_samples`` の dict から ``forward_with_path`` を回す（``rows`` 行だけ）。"""
    sub = _take(batch, rows)
    args: List[torch.Tensor] = [
        sub["input_ids"],
        sub["attention_mask"],
        sub["starts"],
        sub["ends"],
        sub["cand_ids"],
        sub["cand_mask"],
    ]
    if bool(getattr(model, "use_reading_emb", False)):
        args += [sub["read_ids"], sub["read_mask"]]
    return model.forward_with_path(*args)


def aux_refiner_loss(
    err_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    batch: Dict[str, Any],
    *,
    err_pos_weight: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """補助損失（BCE + 候補 CE）を ``(err 項, cand 項)`` で返す。

    ``batch`` は補助用 2 行だけに切り出したもの（``err_labels`` / ``err_weight`` /
    ``cand_labels`` / ``cand_weight`` / ``span_mask`` を使う）。
    """
    span_mask = batch["span_mask"]
    w_err = batch["err_weight"] * span_mask
    bce = F.binary_cross_entropy_with_logits(
        err_logits,
        batch["err_labels"],
        reduction="none",
        pos_weight=torch.tensor(max(float(err_pos_weight), 1e-6), device=err_logits.device),
    )
    l_err = (bce * w_err).sum() / w_err.sum().clamp(min=1.0)

    masked = apply_cand_mask(cand_logits, batch["valid_cand_mask"])
    # ``--max-k`` を詰めた場合に備えて候補 index を候補数へ丸める（経路の pred は
    # ``span_cands`` 由来で ``MAX_K`` までありうる）
    labels = batch["cand_labels"].clamp(min=0, max=max(int(masked.shape[-1]) - 1, 0))
    ce = F.cross_entropy(
        masked.reshape(-1, masked.shape[-1]), labels.reshape(-1), reduction="none"
    ).view_as(batch["cand_weight"])
    w_cand = batch["cand_weight"] * span_mask
    l_cand = (ce * w_cand).sum() / w_cand.sum().clamp(min=1.0)
    return l_err, l_cand


def record_loss(
    model: Any,
    batch: Dict[str, Any],
    *,
    aux_weight: float,
    err_pos_weight: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """1 文の損失（Listwise CE + 補助損失）とログ用スカラーを返す。

    ``aux_weight <= 0`` のとき（``--freeze-backbone`` で ``err_head`` / ``cand_head`` を
    凍結した場合など）は補助 2 行の forward と loss を丸ごと省き、Listwise 項だけを返す。
    """
    P = int(batch["num_paths"])
    err, cand, path_logits = _forward_paths(model, batch, slice(0, P))
    scores = fuse_path_scores(
        err,
        cand,
        batch["cand_labels"][:P],
        batch["valid_cand_mask"][:P],
        batch["span_mask"][:P],
        batch["base_cost"][:P].to(err.device),
        path_logits=path_logits,
        w_cost=model.path_w_cost,
        w_head=model.path_w_head,
        w_err=model.path_w_err,
        w_cand=model.path_w_cand,
    )
    loss_list = F.cross_entropy(scores, torch.tensor(
        int(batch["gold_pos"]), dtype=torch.long, device=scores.device
    ))

    aux_rows = _take(batch, slice(P, None))
    if float(aux_weight) > 0.0 and int(aux_rows["input_ids"].shape[0]) > 0:
        err_a, cand_a, _pl = _forward_paths(model, batch, slice(P, None))
        l_err, l_cand = aux_refiner_loss(
            err_a, cand_a, aux_rows, err_pos_weight=err_pos_weight
        )
        loss_aux = l_err + l_cand
    else:
        l_err = torch.zeros((), device=scores.device)
        l_cand = torch.zeros((), device=scores.device)
        loss_aux = torch.zeros((), device=scores.device)

    total = loss_list + float(aux_weight) * loss_aux
    with torch.no_grad():
        acc = float((scores.argmax() == int(batch["gold_pos"])).item())
        base_acc = float(
            (batch["base_cost"][:P].argmin() == int(batch["gold_pos"])).item()
        )
    return total, {
        "loss": float(total.detach()),
        "list": float(loss_list.detach()),
        "aux_err": float(l_err.detach()),
        "aux_cand": float(l_cand.detach()),
        "acc": acc,
        "base_acc": base_acc,
    }


# ---------------------------------------------------------------------------
# 学習・検証
# ---------------------------------------------------------------------------


def lr_at(step: int, total: int, base_lr: float, warmup: int) -> float:
    """線形ウォームアップ + cosine 減衰。"""
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(t, 1.0)))


@torch.no_grad()
def evaluate(
    model: Any,
    records: Sequence[Dict[str, Any]],
    vocab: Any,
    device: torch.device,
    cfg: Dict[str, Any],
) -> Dict[str, float]:
    """dev の経路正解率（``dev_path_acc``）と ``base_cost`` のみのベースラインを返す。"""
    model.eval()
    n = hit = hit_base = 0
    for rec in records:
        batch = build_batch(rec, vocab, **cfg)
        if batch is None:
            continue
        dbatch = _to_device(batch, device)
        P = int(batch["num_paths"])
        err, cand, path_logits = _forward_paths(model, dbatch, slice(0, P))
        scores = fuse_path_scores(
            err,
            cand,
            dbatch["cand_labels"][:P],
            dbatch["valid_cand_mask"][:P],
            dbatch["span_mask"][:P],
            dbatch["base_cost"][:P],
            path_logits=path_logits,
            w_cost=model.path_w_cost,
            w_head=model.path_w_head,
            w_err=model.path_w_err,
            w_cand=model.path_w_cand,
        )
        g = int(batch["gold_pos"])
        n += 1
        hit += int(int(scores.argmax()) == g)
        hit_base += int(int(batch["base_cost"][:P].argmin()) == g)
    model.train()
    return {
        "n": n,
        "path_acc": hit / max(n, 1),
        "path_acc_base_cost": hit_base / max(n, 1),
    }


def freeze_backbone(model: Any) -> List[str]:
    """``path_head`` と ``log_path_w_*`` 以外のパラメータを凍結する（``--freeze-backbone``）。

    ``v3`` 本体（ModernBERT エンコーダ・``err_head``・``cand_head``）は 1 bit も更新せず、
    経路スコア用の ``path_head`` と融合重み ``log_path_w_*`` だけを Listwise 学習する。
    戻り値は凍結したパラメータ名のリスト（ログ用）。
    """
    frozen: List[str] = []
    for name, param in model.named_parameters():
        keep = name.startswith("path_head.") or name.startswith("log_path_w_")
        param.requires_grad_(bool(keep))
        if not keep:
            frozen.append(name)
    return frozen


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """バッチ内のテンソルをデバイスへ移す（テンソル以外はそのまま）。"""
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase C: 多分割パス比較（Refiner 経路スコア学習）")
    ap.add_argument("--train", default=DEFAULT_DATA)
    ap.add_argument("--dev", default=DEFAULT_DEV)
    ap.add_argument("--init-ckpt", default=DEFAULT_INIT, help="``use_path_head=True`` で warm-start する .pt")
    ap.add_argument("--out", default="logs/exp_v6_refiner/modernbert_70m_path.pt")
    ap.add_argument("--max-paths", type=int, default=8, help="1 文あたりに比較する経路数")
    ap.add_argument("--batch-sentences", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--aux-refiner-weight", type=float, default=0.3)
    ap.add_argument(
        "--freeze-backbone",
        action="store_true",
        help=(
            "``path_head.`` と ``log_path_w_`` 以外（エンコーダ・err_head・cand_head）を凍結し、"
            "経路スコアだけを学習する（補助損失は自動で 0 になる）"
        ),
    )
    ap.add_argument("--err-pos-weight", type=float, default=3.0)
    ap.add_argument("--amp", choices=["auto", "off", "bf16"], default="auto")
    ap.add_argument("--limit", type=int, default=0, help="学習に使う文数上限（0=全件）")
    ap.add_argument("--dev-limit", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--time-budget", type=float, default=0.0, help="秒（0=無制限）")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    arch = str(ck.get("arch", "scratch-tiny"))
    vocab_size = int(ck.get("vocab_size", 7027))
    model_name = str(ck.get("model_name", "") or "")
    layer_select = str(ck.get("layer_select", "first"))
    vocab_type = str(ck.get("vocab_type", "") or "char")
    tokenizer = str(ck.get("tokenizer", "") or "")
    max_ctx = int(ck.get("max_ctx", REFINER_MAX_CTX))
    max_k = int(ck.get("k", MAX_K))
    cand_len = int(ck.get("cand_len", MAX_CAND_LEN))
    use_reading_emb = bool(ck.get("use_reading_emb", False))
    max_read_len = int(ck.get("max_read_len", MAX_READ_LEN))
    max_right_ctx = int(ck.get("max_right_ctx", REFINER_MAX_RIGHT_CTX))
    mid_no_sep = bool(ck.get("mid_no_sep", False))

    vocab = load_refiner_vocab(
        tokenizer or model_name, model_name=model_name, vocab_type=vocab_type
    )
    model = build_surface_refiner(
        arch,
        vocab_size=vocab_size,
        model_name=model_name,
        layer_select=layer_select,
        max_cand_len=cand_len,
        span_dropout=float(ck.get("span_dropout", 0.0)),
        cand_emb_norm=bool(ck.get("cand_emb_norm", False)),
        mask_token_id=int(ck.get("mask_token_id", ck.get("mask_id", 4))),
        use_reading_emb=use_reading_emb,
        max_read_len=max_read_len,
        use_path_head=True,
    )
    # 経路スコアヘッドは新規パラメータなので ``strict=False`` で warm-start する
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    missing = [k for k in missing if not k.startswith("log_path_w_")]
    print(
        f"init: {args.init_ckpt} arch={arch} params="
        f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M "
        f"missing={missing[:4]}{'...' if len(missing) > 4 else ''} "
        f"unexpected={list(unexpected)[:4]}",
        flush=True,
    )
    model.to(device).train()

    # ``--freeze-backbone``: v3 本体（エンコーダ / err_head / cand_head）を凍結し、
    # path_head と log_path_w_* だけを学習対象にする（v3 の出力は無劣化のまま）。
    aux_weight = float(args.aux_refiner_weight)
    if args.freeze_backbone:
        frozen = freeze_backbone(model)
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"freeze-backbone: frozen={len(frozen)} params "
            f"trainable={n_train/1e3:.1f}k ({len(trainable_names)} tensors) "
            f"-> {trainable_names[:6]}{'...' if len(trainable_names) > 6 else ''}",
            flush=True,
        )
        if aux_weight > 0.0:
            # 補助損失は err_head / cand_head を鍛えるためのもの。凍結済みなら勾配が
            # 出ないので、補助 2 行の forward / loss を丸ごと省いて学習を速くする。
            print(
                f"  aux_refiner_weight={aux_weight} は凍結により無意味なので "
                f"aux_weight=0.0 相当（補助 2 行の forward/loss をスキップ）",
                flush=True,
            )
            aux_weight = 0.0

    cfg = dict(
        max_paths=args.max_paths,
        max_ctx=max_ctx,
        max_k=max_k,
        cand_len=cand_len,
        max_read_len=max_read_len,
        max_right_ctx=max_right_ctx,
    )
    train_recs = load_records(args.train, args.limit)
    dev_recs = load_records(args.dev, args.dev_limit) if args.dev else []
    print(f"train records: {len(train_recs)}  dev records: {len(dev_recs)}", flush=True)
    if not train_recs:
        raise SystemExit("学習データが空です")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_recs) / max(args.batch_sentences, 1)))
    total_steps = max(1, steps_per_epoch // max(args.grad_accum, 1)) * args.epochs
    warmup = max(1, int(total_steps * args.warmup_frac))
    use_amp = device.type == "cuda" and (
        args.amp == "bf16" or (args.amp == "auto")
    )
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    t0 = time.time()
    step = 0
    best: Optional[Tuple[float, int]] = None
    history: List[Dict[str, Any]] = []

    for epoch in range(args.epochs):
        order = list(range(len(train_recs)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run: Dict[str, float] = {}
        n_run = skipped = 0
        for bi in range(0, len(order), max(args.batch_sentences, 1)):
            chunk = order[bi : bi + max(args.batch_sentences, 1)]
            loss_sum = 0.0
            used = 0
            for i in chunk:
                batch = build_batch(train_recs[i], vocab, **cfg)
                if batch is None:
                    skipped += 1
                    continue
                batch = _to_device(batch, device)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, stats = record_loss(
                        model,
                        batch,
                        aux_weight=aux_weight,
                        err_pos_weight=args.err_pos_weight,
                    )
                loss_sum = loss_sum + loss
                used += 1
                for k, v in stats.items():
                    run[k] = run.get(k, 0.0) + float(v)
                n_run += 1
            if not used:
                continue
            (loss_sum / used).backward()
            if (bi // max(args.batch_sentences, 1) + 1) % max(args.grad_accum, 1) == 0:
                opt.param_groups[0]["lr"] = lr_at(step, total_steps, args.lr, warmup)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            if n_run % max(args.log_every, 1) == 0:
                print(
                    f"  ep{epoch} step={step}/{total_steps} "
                    + " ".join(f"{k}={v / max(n_run, 1):.4f}" for k, v in sorted(run.items()))
                    + f" ({time.time() - t0:.0f}s)",
                    flush=True,
                )
            if args.time_budget and time.time() - t0 > args.time_budget:
                print(f"  time budget hit at {time.time() - t0:.0f}s", flush=True)
                break

        if step * max(args.grad_accum, 1) < steps_per_epoch * (epoch + 1):
            # 端数ぶんの勾配を落とさない
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

        rec_log: Dict[str, Any] = {
            "epoch": epoch,
            "steps": step,
            "skipped": skipped,
            "seconds": round(time.time() - t0, 1),
            **{f"train_{k}": round(v / max(n_run, 1), 4) for k, v in run.items()},
        }
        metrics = evaluate(model, dev_recs, vocab, device, cfg) if dev_recs else {}
        if metrics:
            rec_log.update({f"dev_{k}": v for k, v in metrics.items()})
            print(
                f"[epoch {epoch}] dev_path_acc={metrics['path_acc']:.4f} "
                f"(base_cost のみ={metrics['path_acc_base_cost']:.4f}, n={metrics['n']}) "
                f"train_loss={rec_log.get('train_loss', 0.0):.4f} "
                f"({rec_log['seconds']}s)",
                flush=True,
            )
            score = float(metrics["path_acc"])
            if best is None or score >= best[0]:
                best = (score, epoch)
                save_checkpoint(
                    args.out,
                    model,
                    arch=arch,
                    vocab_size=vocab_size,
                    model_name=model_name,
                    layer_select=layer_select,
                    max_ctx=max_ctx,
                    sep_id=int(ck.get("sep_id", 3)),
                    mask_id=int(ck.get("mask_id", 4)),
                    k=max_k,
                    cand_len=cand_len,
                    vocab_type=vocab_type,
                    tokenizer=tokenizer,
                    mask_token_id=int(ck.get("mask_token_id", ck.get("mask_id", 4))),
                    cand_emb_norm=bool(ck.get("cand_emb_norm", False)),
                    mid_no_sep=mid_no_sep,
                    use_reading_emb=use_reading_emb,
                    max_read_len=max_read_len,
                    max_right_ctx=max_right_ctx,
                    use_path_head=True,
                    metrics={
                        **{k: float(v) for k, v in metrics.items()},
                        "epoch": float(epoch),
                        "max_paths": float(args.max_paths),
                        "aux_refiner_weight": float(aux_weight),
                        "freeze_backbone": float(bool(args.freeze_backbone)),
                    },
                )
                print(f"  best so far -> {args.out}", flush=True)
        else:
            print(f"[epoch {epoch}] {rec_log}", flush=True)
        history.append(rec_log)
        if args.time_budget and time.time() - t0 > args.time_budget:
            break

    if best is None:
        # dev が無い / 改善が無い場合も最終状態は残す（評価スクリプトが読めるように）
        save_checkpoint(
            args.out,
            model,
            arch=arch,
            vocab_size=vocab_size,
            model_name=model_name,
            layer_select=layer_select,
            max_ctx=max_ctx,
            sep_id=int(ck.get("sep_id", 3)),
            mask_id=int(ck.get("mask_id", 4)),
            k=max_k,
            cand_len=cand_len,
            vocab_type=vocab_type,
            tokenizer=tokenizer,
            mask_token_id=int(ck.get("mask_token_id", ck.get("mask_id", 4))),
            cand_emb_norm=bool(ck.get("cand_emb_norm", False)),
            mid_no_sep=mid_no_sep,
            use_reading_emb=use_reading_emb,
            max_read_len=max_read_len,
            max_right_ctx=max_right_ctx,
            use_path_head=True,
            metrics={"epochs_done": float(args.epochs)},
        )
    hist_path = os.path.splitext(args.out)[0] + "_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {"history": history, "best": best, "args": vars(args)},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"wrote {args.out} (+{hist_path})", flush=True)


if __name__ == "__main__":
    main()
