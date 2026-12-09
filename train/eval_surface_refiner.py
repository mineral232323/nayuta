"""Phase 2 Refiner の 4 評価セット＋Issue #14 定性例・6 条件比較評価。

比較する 6 条件（設計書 §5）:

1. ``stage1``: 現行 1 段目 v4a のみ
2. ``phase1``: Phase 1（``surface_reranker.onnx``）のみ（``--phase1-onnx`` 指定時）
3. ``phase2_pass1``: Stage 1 トップ 1 → Refiner Pass 1 のみ
4. ``phase2_mask``: Stage 1 トップ 1 → Refiner Pass 1 + 選択的 Mask-Predict
5. ``phase1+phase2_pass1``: Phase 1 → Refiner Pass 1 のみ（``--phase1-onnx`` 指定時）
6. ``phase1+phase2_mask``: Phase 1 → Refiner Pass 1 + 選択的 Mask-Predict（同）

``--mask-rounds 2`` を渡すと Mask-Predict を 2 ラウンド回す（Round 1 の修正後テキストで
Refiner を通し直し、まだ ``p_err >= tau_mask`` の別スパンを再度マスクする）。Mask の再推論は
``tau_*`` ごとにメモ化するので Pass 1 のコストは文あたり 1 回のまま。

出力は文完全一致率（Exact Match）と 1 段目比差分（pt）、自動修正の内訳
（``fixed`` / ``broken`` / ``changed``）、Mask 発火率、CPU ``B=1`` レイテンシ、
および UX 指標（スパン単位の ``p_err`` AUROC / AP と閾値ごとの Precision / Recall /
F1 / ハイライト率）。

使い方:
    uv run python -m train.eval_surface_refiner \\
        --refiner-onnx logs/refiner/refiner_int8.onnx \\
        --phase1-onnx android/app/src/main/assets/model/surface_reranker.onnx \\
        --limit 500 --out-json logs/refiner/eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.analyze_errors_v4 import (  # noqa: E402
    EVAL_SETS,
    MAX_CANDIDATES,
    dedup_scored_paths,
    stage1_convert_with_costs,
)
from train.build_refiner_data import align_segments  # noqa: E402
from train.eval_surface_reranker import QUALITATIVE_CASES  # noqa: E402
from train.evaluate_rerank import edit_distance  # noqa: E402
from train.evaluate_v2 import OnnxScorer, gold_info, load_rows  # noqa: E402
from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    MAX_READ_LEN,
    REFINER_MAX_CTX,
    REFINER_MAX_RIGHT_CTX,
    PRETRAINED_NAME,
    RefinerSample,
    RefinerVocabLike,
    average_precision,
    build_surface_refiner,
    collate_samples,
    encode_sample,
    fuse_path_scores,
    fuse_scores_np,
    load_refiner_vocab,
    prf_at_threshold,
    roc_auc,
    segments_to_sample,
)
from train.surface_reranker import OnnxSurfaceReranker  # noqa: E402

# Mask 発動対象になるスパンの条件（複数候補を持つこと）
UX_TAUS: Tuple[float, ...] = (0.15, 0.25, 0.35, 0.50)

# Mask-Predict の最大ラウンド数（Round 2 は Round 1 の修正後テキストで再探索する）
MAX_MASK_ROUNDS = 2


def resolve_vocab_source(
    vocab_type: str, model_name: str, tokenizer: str, vocab_path: str
) -> str:
    """チェックポイント / ONNX メタデータから語彙の読み込み元を決める。

    ``vocab_type == "subword"``（ModernBERT-ja）のときは ``--vocab`` の
    char 語彙パス（``vocab.txt``）ではなくトークナイザ（``tokenizer`` か
    ``model_name``）を使う。char 語彙のときは従来どおり ``--vocab`` を優先し、
    無ければメタデータの ``tokenizer`` にフォールバックする。
    """
    if vocab_type == "subword":
        return tokenizer or model_name or vocab_path
    return vocab_path or tokenizer or model_name


def _apply_surface_idx(
    fused_w: np.ndarray,
    p_err_w: float,
    cur_idx: int,
    valid_w: np.ndarray,
    *,
    tau_err_apply: float,
    tau_margin: float,
) -> int:
    """1 文節ぶんの自動適用ゲート（``p_err`` 閾値 + ``fused`` マージン）を通した候補 index。

    ``condition_surface`` の適用ループと同じ規則を 1 文節だけに適用する。Mask Round 2 で
    「Round 1 の修正後テキスト」を組み立てるために同じ判断が要るので関数に切り出す。
    """
    idx = [j for j in range(len(valid_w)) if valid_w[j] > 0]
    if len(idx) < 2:
        return cur_idx
    if float(p_err_w) < tau_err_apply:
        return cur_idx
    best = max(idx, key=lambda j: float(fused_w[j]))
    if best == cur_idx:
        return cur_idx
    if cur_idx < 0 or cur_idx >= len(valid_w):
        return cur_idx
    if float(fused_w[best] - fused_w[cur_idx]) < tau_margin:
        return cur_idx
    return best


def compute_mask_rounds(
    runner: Any,
    sample: RefinerSample,
    *,
    base_p_err: np.ndarray,
    s1: np.ndarray,
    valid: np.ndarray,
    gamma: float,
    tau_mask: float,
    tau_err_apply: float,
    tau_margin: float,
    rounds: int = 1,
) -> Tuple[List[Tuple[int, np.ndarray]], float]:
    """Mask-Predict を ``rounds`` 回まで反復し、各ラウンドの ``(文節, マスク時の cand_logits)`` を返す。

    Round 1 は Pass 1 の ``p_err`` 最大の複数候補スパン（``p_err >= tau_mask``）を単一
    ``[MASK]`` に置換して再推論する。Round 2 以降は、適用ゲートを通した Round 1 の
    修正後テキストで Refiner をもう一度通し直し（``p_err`` を作り直し）、まだ
    ``p_err >= tau_mask`` の別スパンを同様にマスクする。

    Returns:
        ``[(文節 index, マスク時の cand_logits (K,)), ...]`` と、追加で消費した実測時間 (ms)。
        1 ラウンドも発動しなければ ``([], 0.0)``。
    """
    import copy as _copy

    out: List[Tuple[int, np.ndarray]] = []
    total_ms = 0.0
    if rounds <= 0:
        return out, total_ms

    surfaces = list(sample.surfaces)
    pred_idx = list(sample.pred_idx)
    p_err = np.asarray(base_p_err, dtype=np.float64).copy()
    used: set = set()

    for _r in range(int(rounds)):
        # 現時点のテキストで対象スパンを選ぶ（複数候補 + p_err 最大 + 未使用）
        multi = [w for w in range(len(surfaces)) if int(valid[w].sum()) >= 2 and w not in used]
        if not multi:
            break
        w = max(multi, key=lambda k: float(p_err[k]))
        if float(p_err[w]) < tau_mask:
            break

        view = _copy.deepcopy(sample)
        view.surfaces = list(surfaces)
        view.pred_idx = list(pred_idx)
        view.mask_span = w
        view.supervise_err[w] = False
        t0 = time.perf_counter()
        _err_m, cand_m = runner.run(view)
        total_ms += (time.perf_counter() - t0) * 1000.0
        # 1 文節ぶんの候補ロジットだけを保持する（呼び出し側は fused にそのまま足す）
        out.append((w, np.asarray(cand_m[w], dtype=np.float32)))
        used.add(w)

        # 適用ゲートを通した修正後テキストを次のラウンドの入力にする
        fused_w = fuse_scores_np(s1[w], cand_m[w], valid[w], gamma)
        new_idx = _apply_surface_idx(
            fused_w,
            float(p_err[w]),
            int(pred_idx[w]),
            valid[w],
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
        )
        if new_idx != pred_idx[w] and 0 <= new_idx < len(sample.cands[w]):
            surfaces[w] = sample.cands[w][new_idx]
            pred_idx[w] = new_idx

        if _r + 1 >= int(rounds):
            break
        # Round 2 以降は修正後テキストで Pass 1 相当を通し直して p_err を作り直す
        if surfaces == list(sample.surfaces):
            continue  # テキストが変わっていなければ p_err も同じでスキップ
        refresh = _copy.deepcopy(sample)
        refresh.surfaces = list(surfaces)
        refresh.pred_idx = list(pred_idx)
        refresh.mask_span = None
        t1 = time.perf_counter()
        err2, _cand2 = runner.run(refresh)
        total_ms += (time.perf_counter() - t1) * 1000.0
        p_err = 1.0 / (1.0 + np.exp(-np.asarray(err2, dtype=np.float64)))

    return out, total_ms



# ---------------------------------------------------------------------------
# Refiner 推論ランナー（ONNX / PyTorch）
# ---------------------------------------------------------------------------


def _meta_float(meta: Mapping[str, Any], key: str, default: float) -> float:
    """メタデータ（文字列）から float を読む。無い / 壊れている場合は ``default``。"""
    try:
        return float(meta[key])
    except (KeyError, TypeError, ValueError):
        return float(default)


class OnnxRefinerRunner:
    """int8/fp32 ONNX を CPU で回す（端末 proxy）。

    ONNX メタデータから推論フォーマットを復元する（Phase B）:

    - ``has_reading_emb``（``1``/``0``）: 読み埋め込みありなら 8 入力で推論する
    - ``max_read_len``: ``read_ids`` / ``read_mask`` の ``R``
    - ``mid_no_sep``（``1``/``0``）: 文途中の ``[SEP]`` を省くエンコード
    - ``max_right_ctx``: 右文脈の最大トークン数

    Phase C（多分割パス比較）:

    - ``has_path_head``（``1``/``0``）: 3 出力（``path_logits`` 付き）かどうか
    - ``path_w_cost`` / ``path_w_head`` / ``path_w_err`` / ``path_w_cand``: 融合重み。
      無い ONNX（従来モデル）では既定式（1.0 / 1.0 / 0.5 / 0.5）を使う
    - :meth:`run_batch` で複数経路を 1 回の推論でまとめて処理できる

    ``mid_no_sep`` を明示指定するとメタデータより優先する（``--mid-no-sep`` の上書き用）。
    ``None``（既定）ならメタデータに従うので、既存の ONNX はそのまま従来動作になる。
    """

    def __init__(
        self,
        onnx_path: str,
        vocab_path: str,
        threads: int = 2,
        *,
        mid_no_sep: Optional[bool] = None,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        # 語彙種別は ONNX メタデータから解決する（char 語彙 / ModernBERT サブワード）
        self.vocab_type = str(meta.get("vocab_type", "") or "")
        self.model_name = str(meta.get("model_name", "") or "")
        self.vocab_src = resolve_vocab_source(
            self.vocab_type, self.model_name, str(meta.get("tokenizer", "") or ""), vocab_path
        )
        self.vocab = load_refiner_vocab(
            self.vocab_src, model_name=self.model_name, vocab_type=self.vocab_type
        )
        self.gamma_cand = float(meta.get("gamma_cand", 1.0))
        self.max_ctx = int(meta["max_ctx"]) if str(meta.get("max_ctx", "")).isdigit() else REFINER_MAX_CTX
        self.k = int(meta["k"]) if str(meta.get("k", "")).isdigit() else MAX_K
        self.cand_len = (
            int(meta["cand_len"]) if str(meta.get("cand_len", "")).isdigit() else MAX_CAND_LEN
        )
        # Phase B: 推論時フォーマット（読み埋め込み / 文途中 </s> 制御 / 右文脈長）
        self.has_reading_emb = str(meta.get("has_reading_emb", "0")).strip() == "1"
        self.max_read_len = (
            int(meta["max_read_len"])
            if str(meta.get("max_read_len", "")).isdigit()
            else MAX_READ_LEN
        )
        meta_mid_no_sep = str(meta.get("mid_no_sep", "0")).strip() == "1"
        self.mid_no_sep = meta_mid_no_sep if mid_no_sep is None else bool(mid_no_sep)
        self.max_right_ctx = (
            int(meta["max_right_ctx"])
            if str(meta.get("max_right_ctx", "")).isdigit()
            else REFINER_MAX_RIGHT_CTX
        )
        # Phase C: 経路スコアヘッドの有無と融合重み（無ければ既定式）
        self.has_path_head = str(meta.get("has_path_head", "0")).strip() == "1"
        self.path_w_cost = _meta_float(meta, "path_w_cost", 1.0)
        self.path_w_head = _meta_float(meta, "path_w_head", 1.0)
        self.path_w_err = _meta_float(meta, "path_w_err", 0.5)
        self.path_w_cand = _meta_float(meta, "path_w_cand", 0.5)
        self.path = onnx_path

    def run_batch(
        self, samples: Sequence[RefinerSample]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        """複数経路を 1 回で推論し ``(err_list, cand_list, path_logits)`` を返す。

        ``err_list`` / ``cand_list`` はサンプルごとの ``(W,)`` / ``(W, K)``（パディングは
        切り落とす）。``path_logits`` は ``(B,)`` で、2 出力の既存モデルでは ``zeros(B)``。
        """
        bt = collate_samples(
            samples,
            self.vocab,
            max_ctx=self.max_ctx,
            max_k=self.k,
            max_cand_len=self.cand_len,
            max_right_ctx=self.max_right_ctx,
            mid_no_sep=self.mid_no_sep,
            max_read_len=self.max_read_len,
        )
        feed = {
            "input_ids": bt["input_ids"].numpy(),
            "attention_mask": bt["attention_mask"].numpy(),
            "starts": bt["starts"].numpy(),
            "ends": bt["ends"].numpy(),
            "cand_ids": bt["cand_ids"].numpy(),
            "cand_mask": bt["cand_mask"].numpy(),
        }
        if self.has_reading_emb:
            # 読み埋め込みありの ONNX（8 入力）。R は ``max_read_len`` 固定
            feed["read_ids"] = bt["read_ids"].numpy()
            feed["read_mask"] = bt["read_mask"].numpy()
        out = self.sess.run(None, feed)
        n = len(samples)
        err_all = np.asarray(out[0], dtype=np.float32)
        cand_all = np.asarray(out[1], dtype=np.float32)
        widths = [int(s.num_spans) for s in samples]
        err_list = [err_all[i, : widths[i]] for i in range(n)]
        cand_list = [cand_all[i, : widths[i]] for i in range(n)]
        path_logits = (
            np.asarray(out[2], dtype=np.float32).reshape(-1)
            if len(out) > 2
            else np.zeros((n,), dtype=np.float32)
        )
        return err_list, cand_list, path_logits

    def run(self, sample: RefinerSample) -> Tuple[np.ndarray, np.ndarray]:
        """1 経路ぶんの ``(err_logits (W,), cand_logits (W, K))`` を返す。"""
        errs, cands, _path_logits = self.run_batch([sample])
        return errs[0], cands[0]


class TorchRefinerRunner:
    """PyTorch チェックポイント（教師 12L の上限測定用）。

    Phase B の設定（``use_reading_emb`` / ``max_read_len`` / ``mid_no_sep`` /
    ``max_right_ctx``）はチェックポイントから読み、ONNX ランナーと同じフォーマットで
    推論する（``mid_no_sep`` を明示指定するとチェックポイントより優先）。

    Phase C の ``use_path_head`` / ``path_w_*`` もチェックポイントから復元し、
    :meth:`run_batch` で複数経路を 1 回の forward で処理できる（2 出力モデルは
    ``path_logits = zeros``）。
    """

    def __init__(
        self,
        ckpt_path: str,
        vocab_path: str,
        *,
        threads: int = 4,
        mid_no_sep: Optional[bool] = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(max(int(threads), 1))
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # 語彙種別はチェックポイントのメタデータから解決する
        self.vocab_type = str(ck.get("vocab_type", "") or "")
        self.model_name = str(ck.get("model_name", "") or "")
        self.vocab_src = resolve_vocab_source(
            self.vocab_type, self.model_name, str(ck.get("tokenizer", "") or ""), vocab_path
        )
        self.vocab = load_refiner_vocab(
            self.vocab_src, model_name=self.model_name, vocab_type=self.vocab_type
        )
        self.gamma_cand = float(ck.get("gamma_cand", 1.0))
        self.max_ctx = int(ck.get("max_ctx", REFINER_MAX_CTX))
        self.k = int(ck.get("k", MAX_K))
        self.cand_len = int(ck.get("cand_len", MAX_CAND_LEN))
        self.has_reading_emb = bool(ck.get("use_reading_emb", False))
        self.max_read_len = int(ck.get("max_read_len", MAX_READ_LEN))
        meta_mid_no_sep = bool(ck.get("mid_no_sep", False))
        self.mid_no_sep = meta_mid_no_sep if mid_no_sep is None else bool(mid_no_sep)
        self.max_right_ctx = int(ck.get("max_right_ctx", REFINER_MAX_RIGHT_CTX))
        # Phase C: 経路スコアヘッドと融合重み（無ければ既定式）
        self.has_path_head = bool(ck.get("use_path_head", False))
        self.path_w_cost = float(ck.get("path_w_cost", 1.0))
        self.path_w_head = float(ck.get("path_w_head", 1.0))
        self.path_w_err = float(ck.get("path_w_err", 0.5))
        self.path_w_cand = float(ck.get("path_w_cand", 0.5))
        self.model = build_surface_refiner(
            ck.get("arch", "teacher-12l"),
            vocab_size=int(ck.get("vocab_size", self.vocab.size)),
            model_name=self.model_name or PRETRAINED_NAME,
            layer_select=ck.get("layer_select", "first"),
            max_cand_len=self.cand_len,
            span_dropout=float(ck.get("span_dropout", 0.0)),
            cand_emb_norm=bool(ck.get("cand_emb_norm", False)),
            mask_token_id=int(ck.get("mask_token_id", ck.get("mask_id", 4))),
            use_reading_emb=self.has_reading_emb,
            max_read_len=self.max_read_len,
            use_path_head=self.has_path_head,
        )
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.path = ckpt_path

    @torch.no_grad()
    def run_batch(
        self, samples: Sequence[RefinerSample]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        """複数経路を 1 回の forward で処理し ``(err_list, cand_list, path_logits)`` を返す。"""
        bt = collate_samples(
            samples,
            self.vocab,
            max_ctx=self.max_ctx,
            max_k=self.k,
            max_cand_len=self.cand_len,
            max_right_ctx=self.max_right_ctx,
            mid_no_sep=self.mid_no_sep,
            max_read_len=self.max_read_len,
        )
        args = [
            bt[name].to(self.device)
            for name in ("input_ids", "attention_mask", "starts", "ends", "cand_ids", "cand_mask")
        ]
        if self.has_reading_emb:
            args += [bt["read_ids"].to(self.device), bt["read_mask"].to(self.device)]
        out = self.model.forward_with_path(*args) if self.has_path_head else self.model(*args)
        err_all = np.asarray(out[0].float().cpu())
        cand_all = np.asarray(out[1].float().cpu())
        n = len(samples)
        widths = [int(s.num_spans) for s in samples]
        err_list = [err_all[i, : widths[i]] for i in range(n)]
        cand_list = [cand_all[i, : widths[i]] for i in range(n)]
        path_logits = (
            np.asarray(out[2].float().cpu()).reshape(-1)
            if len(out) > 2
            else np.zeros((n,), dtype=np.float32)
        )
        return err_list, cand_list, path_logits

    @torch.no_grad()
    def run(self, sample: RefinerSample) -> Tuple[np.ndarray, np.ndarray]:
        """1 経路ぶんの ``(err_logits (W,), cand_logits (W, K))`` を返す。"""
        errs, cands, _path_logits = self.run_batch([sample])
        return errs[0], cands[0]


# ---------------------------------------------------------------------------
# 1 経路分の Refiner キャッシュ
# ---------------------------------------------------------------------------


def path_base_cost(path: Sequence[Any], lm: lattice_v4.BinBigramLM) -> float:
    """経路の 1 段目ベースコスト（bigram + 辞書。Stage B/C の採点項を含まない）。

    ``stage1_convert_with_costs`` が返す ``s1_cost`` は ``-beta * logp`` を含む
    Cost-Fused スコアなので、``--use-base-cost`` で「素の言語モデルコスト」に
    切り替えたいときにこの関数を使う。
    """
    total = 0.0
    prev: Optional[str] = None
    for a in path:
        conn = lm.conn(prev, a.cand.surface, 0.0)
        total += a.cost if conn is None else conn
        prev = a.cand.surface
    return float(total)


def build_path_entry(
    *,
    ctx: str,
    read: str,
    gold: str,
    words: Optional[Sequence[Sequence[Any]]],
    path: Sequence[Any],
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    runner: Any,
    max_k: int,
    beta: float,
) -> Optional[Dict[str, Any]]:
    """1 経路ぶんの入力を組み立てる（Refiner 推論はまだ走らせない）。

    :func:`run_entries` で複数経路をまとめて 1 回推論し、:func:`fill_entry` で
    ``err`` / ``cand`` / ``path_logits`` を埋める（Phase C の多分割パス比較用）。
    """
    segments = align_segments(
        ctx, read, path, lex, lm, stage1_scorer, words=words, beta=beta
    )
    if not segments:
        return None
    sample = segments_to_sample(ctx, segments, max_k=max_k, read=read, gold=gold)
    enc = encode_sample(
        runner.vocab,
        sample,
        max_ctx=runner.max_ctx,
        max_k=runner.k,
        max_cand_len=runner.cand_len,
        # Phase B の推論フォーマットはランナー（ONNX メタデータ / チェックポイント）に合わせる
        max_right_ctx=int(getattr(runner, "max_right_ctx", REFINER_MAX_RIGHT_CTX)),
        mid_no_sep=bool(getattr(runner, "mid_no_sep", False)),
        max_read_len=int(getattr(runner, "max_read_len", MAX_READ_LEN)),
    )
    W = len(enc["starts"])
    return {
        "segments": segments,
        "sample": sample,
        "surfaces": list(sample.surfaces),
        "cands": [list(c) for c in sample.cands],
        "s1": np.asarray(enc["s1_scores"], dtype=np.float32),
        "valid": np.asarray(enc["valid_cand_mask"]),
        "pred_idx": list(sample.pred_idx),
        "gold_idx": list(sample.gold_idx),
        "is_err": list(sample.is_err),
        "sup_err": list(sample.supervise_err),
        "err": np.zeros((W,), dtype=np.float32),
        "cand": np.zeros((W, int(getattr(runner, "k", MAX_K))), dtype=np.float32),
        "p_err": np.zeros((W,), dtype=np.float64),
        "path_logit": 0.0,
        "ms": 0.0,
        "mask_fn": None,
    }


def fill_entry(
    entry: Dict[str, Any],
    err: np.ndarray,
    cand: np.ndarray,
    path_logit: float,
    runner: Any,
) -> None:
    """1 経路の推論結果を ``entry`` に書き込む（Mask-Predict の遅延評価も用意する）。"""
    entry["err"] = np.asarray(err, dtype=np.float32).reshape(-1)
    W = entry["err"].shape[0]
    entry["cand"] = np.asarray(cand, dtype=np.float32).reshape(W, -1)
    entry["path_logit"] = float(path_logit)
    p_err = 1.0 / (1.0 + np.exp(-entry["err"].astype(np.float64)))
    entry["p_err"] = p_err

    sample = entry["sample"]
    valid = entry["valid"]
    s1 = entry["s1"]
    memo: Dict[Tuple[int, float, float, float, float], Tuple[List[Tuple[int, np.ndarray]], float]] = {}

    def mask_fn(
        rounds: int, gamma: float, tau_mask: float, tau_err_apply: float, tau_margin: float
    ) -> Tuple[List[Tuple[int, np.ndarray]], float]:
        key = (int(rounds), float(gamma), float(tau_mask), float(tau_err_apply), float(tau_margin))
        if key not in memo:
            memo[key] = compute_mask_rounds(
                runner,
                sample,
                base_p_err=p_err,
                s1=s1,
                valid=valid,
                gamma=float(gamma),
                tau_mask=float(tau_mask),
                tau_err_apply=float(tau_err_apply),
                tau_margin=float(tau_margin),
                rounds=int(rounds),
            )
        return memo[key]

    entry["mask_fn"] = mask_fn


def run_entries(runner: Any, entries: Sequence[Optional[Dict[str, Any]]]) -> None:
    """複数経路の ``entry`` を ``run_batch`` でまとめて 1 回推論し、in-place で埋める。

    推論時間は先頭の entry にだけ記録する（1 文あたりの Pass 1 コストは経路数に
    よらず「1 回のバッチ推論」なので、平均を取ると過小評価になるため）。
    """
    live = [e for e in entries if e is not None]
    if not live:
        return
    t0 = time.perf_counter()
    errs, cands, path_logits = runner.run_batch([e["sample"] for e in live])
    ms = (time.perf_counter() - t0) * 1000.0
    for i, e in enumerate(live):
        pl = float(path_logits[i]) if i < len(path_logits) else 0.0
        fill_entry(e, errs[i], cands[i], pl, runner)
        e["ms"] = ms if i == 0 else 0.0


# ---------------------------------------------------------------------------
# 多分割パス比較（Phase C）
# ---------------------------------------------------------------------------

# 経路融合重み ``(cost, head, err, cand)``
PathWeights = Tuple[float, float, float, float]
DEFAULT_PATH_WEIGHTS: PathWeights = (1.0, 1.0, 0.5, 0.5)


def path_weights_from(runner: Any, args: Any) -> PathWeights:
    """モデルの融合重み（無ければ既定式）に CLI の上書きを適用した重みを返す。

    ``--path-w-*`` が未指定（``None``）ならモデル側の値（ONNX メタデータ /
    チェックポイント。どちらも無ければ 1.0 / 1.0 / 0.5 / 0.5）を使う。
    """
    base = (
        float(getattr(runner, "path_w_cost", DEFAULT_PATH_WEIGHTS[0])),
        float(getattr(runner, "path_w_head", DEFAULT_PATH_WEIGHTS[1])),
        float(getattr(runner, "path_w_err", DEFAULT_PATH_WEIGHTS[2])),
        float(getattr(runner, "path_w_cand", DEFAULT_PATH_WEIGHTS[3])),
    )
    override = (
        getattr(args, "path_w_cost", None),
        getattr(args, "path_w_head", None),
        getattr(args, "path_w_err", None),
        getattr(args, "path_w_cand", None),
    )
    return tuple(
        float(o) if o is not None else b for o, b in zip(override, base)
    )  # type: ignore[return-value]


def score_entry(entry: Mapping[str, Any], base_cost: float, weights: PathWeights) -> float:
    """1 経路の融合スコア（学習側 :func:`fuse_path_scores` と同じ式）。"""
    err = torch.as_tensor(np.asarray(entry["err"], dtype=np.float32)[None, :])
    cand = torch.as_tensor(np.asarray(entry["cand"], dtype=np.float32)[None, :, :])
    W = int(err.shape[1])
    pred = torch.as_tensor(np.asarray(entry["pred_idx"], dtype=np.int64)[None, :W])
    valid = torch.as_tensor(np.asarray(entry["valid"], dtype=np.int64)[None, :W, :])
    span = torch.ones((1, W), dtype=torch.float32)
    path_logits = torch.tensor([float(entry.get("path_logit", 0.0))], dtype=torch.float32)
    w_cost, w_head, w_err, w_cand = weights
    score = fuse_path_scores(
        err,
        cand,
        pred,
        valid,
        span,
        torch.tensor([float(base_cost)], dtype=torch.float32),
        path_logits=path_logits,
        w_cost=w_cost,
        w_head=w_head,
        w_err=w_err,
        w_cand=w_cand,
    )
    return float(score[0])


def condition_surface_topk(
    entries: Sequence[Mapping[str, Any]],
    costs: Sequence[float],
    weights: PathWeights,
    *,
    gamma: float,
    use_mask: bool,
    tau_mask: float,
    tau_err_apply: float,
    tau_margin: float,
    mask_rounds: int = 1,
) -> Tuple[str, bool, int]:
    """複数経路に :func:`condition_surface` を適用し、融合スコア最良の 1 本を選ぶ。

    Returns:
        ``(選んだ経路の表記文, Mask が発火したか, 選んだ経路の index)``。
        ``entries`` が空なら ``("", False, -1)``。
    """
    best: Optional[Tuple[float, str, bool, int]] = None
    for i, entry in enumerate(entries):
        surf, fired = condition_surface(
            entry,
            gamma=gamma,
            use_mask=use_mask,
            tau_mask=tau_mask,
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
            mask_rounds=mask_rounds,
        )
        sc = score_entry(entry, float(costs[i]) if i < len(costs) else 0.0, weights)
        if best is None or sc > best[0]:
            best = (sc, surf, fired, i)
    if best is None:
        return "", False, -1
    return best[1], best[2], best[3]


# ---------------------------------------------------------------------------
# 条件適用（ゲート + 選択的 Mask-Predict）
# ---------------------------------------------------------------------------


def condition_surface(
    entry: Mapping[str, Any],
    *,
    gamma: float,
    use_mask: bool,
    tau_mask: float,
    tau_err_apply: float,
    tau_margin: float,
    mask_rounds: int = 1,
) -> Tuple[str, bool]:
    """1 経路に対してゲート付きで表記文を作る。

    ``mask_rounds`` が 2 以上なら Mask-Predict を複数ラウンド回す（Round 2 は Round 1 の
    修正後テキストで別スパンを再度マスクする）。Mask の再推論は ``entry["mask_fn"]``
    経由の遅延評価なので、条件とパラメータが同じなら 1 回しか走らない。

    Returns:
        ``(表記文, Mask が発火したか)``
    """
    valid = entry["valid"]
    fused = fuse_scores_np(entry["s1"], entry["cand"], valid, gamma)
    p_err = entry["p_err"]
    mask_fired = False

    mask_fn = entry.get("mask_fn")
    if use_mask and mask_fn is not None:
        rounds_info, _ms = mask_fn(
            int(mask_rounds), float(gamma), float(tau_mask), float(tau_err_apply), float(tau_margin)
        )
        for w, cand_masked in rounds_info:
            fused[w] = fuse_scores_np(entry["s1"][w], cand_masked, valid[w], gamma)
        mask_fired = bool(rounds_info)

    surfaces = list(entry["surfaces"])
    for w in range(len(surfaces)):
        cur = int(entry["pred_idx"][w])
        best = _apply_surface_idx(
            fused[w],
            float(p_err[w]),
            cur,
            valid[w],
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
        )
        if best != cur:
            surfaces[w] = entry["cands"][w][best]
    return "".join(surfaces), mask_fired


COND_NAMES = [
    "stage1",
    "phase1",
    "phase2_pass1",
    "phase2_mask",
    "phase1+phase2_pass1",
    "phase1+phase2_mask",
]


def evaluate_dataset(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    lex: lattice_v4.NdictLexicon,
    lm: lattice_v4.BinBigramLM,
    stage1_scorer: OnnxScorer,
    runner: Any,
    gamma: float,
    phase1: Optional[OnnxSurfaceReranker],
    phase1_tau: float,
    top_k: int,
    max_k: int,
    beta: float,
    tau_mask: float,
    tau_err_apply: float,
    tau_margin: float,
    sweep: bool,
    sweep_taus_mask: Sequence[float],
    sweep_taus_err: Sequence[float],
    sweep_taus_margin: Sequence[float],
    mask_rounds: int = 1,
    topk_paths: int = 1,
    path_weights: PathWeights = DEFAULT_PATH_WEIGHTS,
    use_base_cost: bool = False,
) -> Dict[str, Any]:
    """1 評価セットを 6 条件で比較する（Pass 1 は文ごとに 1 回だけ走らせる）。

    ``topk_paths > 1`` のときは Stage 1 の表層重複除去後 top-K 経路を
    :func:`run_entries` で 1 回の推論にまとめ、各経路を条件付けしたうえで
    :func:`score_entry`（学習した融合重み）で最良経路を選ぶ。``topk_paths == 1``
    （既定）は従来どおり top-1 経路だけを使う。
    """
    cache: List[Dict[str, Any]] = []
    for rec in rows:
        ctx = rec.get("ctx", "")
        read, gold, _ = gold_info(rec)
        words = rec.get("words") or None
        scored, _ = stage1_convert_with_costs(
            ctx, read, lex, lm, stage1_scorer, beta=beta
        )
        dedup = dedup_scored_paths(scored)
        if not dedup:
            continue
        top1_surf = dedup[0][0]

        # 同じ表記の経路を二度推論しないよう、表記文字列で entry をメモ化する
        memo: Dict[str, Optional[Dict[str, Any]]] = {}

        def _entries_for(
            items: Sequence[Tuple[str, float, Sequence[Any]]]
        ) -> Tuple[List[Dict[str, Any]], List[float]]:
            """``(表記, コスト, 経路)`` 列の entry を作り、まとめて 1 回で推論する。"""
            fresh = [it for it in items if it[0] not in memo]
            if fresh:
                built = [
                    build_path_entry(
                        ctx=ctx,
                        read=read,
                        gold=gold,
                        words=words,
                        path=path,
                        lex=lex,
                        lm=lm,
                        stage1_scorer=stage1_scorer,
                        runner=runner,
                        max_k=max_k,
                        beta=beta,
                    )
                    for _surf, _cost, path in fresh
                ]
                run_entries(runner, built)
                for (surf, _cost, _path), entry in zip(fresh, built):
                    memo[surf] = entry
            out_e: List[Dict[str, Any]] = []
            out_c: List[float] = []
            for surf, cost, path in items:
                entry = memo.get(surf)
                if entry is None:
                    continue
                out_e.append(entry)
                out_c.append(float(path_base_cost(path, lm)) if use_base_cost else float(cost))
            return out_e, out_c

        k = max(1, int(topk_paths))
        base_entries, base_costs = _entries_for(
            [(surf, float(cost), path) for surf, cost, path in dedup[:k]]
        )
        if not base_entries:
            continue

        p1_entries: Optional[List[Dict[str, Any]]] = None
        p1_costs: List[float] = []
        p1_surf = ""
        if phase1 is not None:
            head = [(s, float(c)) for s, c, _ in dedup[:top_k]]
            chosen_idx = 0
            if len(head) >= 2:
                margin = head[1][1] - head[0][1]
                if phase1_tau <= 0.0 or margin < phase1_tau:
                    g = phase1.gamma
                    scores = phase1.score(ctx, [s for s, _ in head])
                    chosen_idx = int(
                        np.argmin([c - g * float(sc) for (s, c), sc in zip(head, scores)])
                    )
            chosen_surf = head[chosen_idx][0] if head else top1_surf
            chosen_cost = head[chosen_idx][1] if head else float(dedup[0][1])
            chosen_path = dedup[0][2]
            for surf, _c, path in dedup[:top_k]:
                if surf == chosen_surf:
                    chosen_path = path
                    break
            p1_surf = chosen_surf
            # Phase 1 の 1 位が既に推論済み（同じ表記）ならメモ化で再利用される
            p1_entries, p1_costs = _entries_for([(chosen_surf, chosen_cost, chosen_path)])
            if not p1_entries:
                p1_entries = None

        cache.append(
            {
                "read": read,
                "gold": gold,
                "stage1": top1_surf,
                "ed1": edit_distance(top1_surf, gold),
                "base_paths": base_entries,
                "base_costs": base_costs,
                "p1_paths": p1_entries,
                "p1_costs": p1_costs,
                "p1_surf": p1_surf,
            }
        )

    n = max(len(cache), 1)

    def _stats(getter) -> Dict[str, Any]:
        ok = fixed = broken = changed = 0
        mask_fired = 0
        ed_sum = 0
        for item in cache:
            pred = getter(item)
            gold = item["gold"]
            if pred == gold:
                ok += 1
            if item["stage1"] != gold and pred == gold:
                fixed += 1
            elif item["stage1"] == gold and pred != gold:
                broken += 1
            elif item["stage1"] != gold and pred != gold and pred != item["stage1"]:
                changed += 1
            ed_sum += edit_distance(pred, gold)
        return {
            "em": round(ok / n, 4),
            "fixed": fixed,
            "broken": broken,
            "changed": changed,
            "cer": round(ed_sum / max(sum(len(i["gold"]) for i in cache), 1), 4),
        }

    conditions: Dict[str, Any] = {}
    s1_acc = sum(1 for i in cache if i["stage1"] == i["gold"]) / n
    conditions["stage1"] = dict(
        _stats(lambda it: it["stage1"]), gain_pt=0.0, mask_fire_rate=0.0
    )

    def _pick_surface(
        item: Mapping[str, Any],
        entry_key: str,
        cost_key: str,
        use_mask: bool,
        tau_mask_v: Optional[float] = None,
        tau_err_v: Optional[float] = None,
        tau_margin_v: Optional[float] = None,
    ) -> Tuple[str, bool, float]:
        """条件適用後の表記文と Mask 発火、Pass 1 の実測時間 (ms) を返す。

        ``topk_paths > 1`` では全経路を条件付けして融合式で最良を選ぶ。
        1 本だけなら従来どおりその経路の結果をそのまま使う。
        ``tau_*`` を渡すとゲート掃引用に閾値だけ差し替える。
        """
        entries = item[entry_key] or []
        costs = item[cost_key] or []
        if not entries:
            return item["stage1"], False, 0.0
        ms_pass1 = float(entries[0]["ms"])
        kw: Dict[str, Any] = dict(
            gamma=gamma,
            use_mask=use_mask,
            tau_mask=tau_mask if tau_mask_v is None else float(tau_mask_v),
            tau_err_apply=tau_err_apply if tau_err_v is None else float(tau_err_v),
            tau_margin=tau_margin if tau_margin_v is None else float(tau_margin_v),
            mask_rounds=mask_rounds,
        )
        if len(entries) == 1:
            pred, fired = condition_surface(entries[0], **kw)
            return pred, fired, ms_pass1
        pred, fired, _idx = condition_surface_topk(entries, costs, path_weights, **kw)
        return pred, fired, ms_pass1

    def _cond(
        key: str, use_mask: bool, entry_key: str, cost_key: str, base_surface_key: str
    ) -> Optional[Dict[str, Any]]:
        # Phase 1 を指定していない場合（entry が無い）はその条件を出さない
        usable = [i for i in cache if i[entry_key] is not None]
        if not usable:
            return None
        ok = fixed = broken = changed = fired = 0
        ed_sum = 0
        ms_pass1: List[float] = []
        ms_extra: List[float] = []
        topk_hits = 0
        for item in usable:
            pred, did_mask, pass1 = _pick_surface(item, entry_key, cost_key, use_mask)
            ms_pass1.append(pass1)
            if len(item[entry_key] or []) > 1:
                # 選ばれた経路が Stage 1 の top-1 以外だった回数（多分割比較の効き目）
                topk_hits += int(pred != item["stage1"])
            extra = 0.0
            entries = item[entry_key] or []
            if use_mask and entries and entries[0].get("mask_fn") is not None:
                # 遅延評価済み（メモ化）なのでここでの再呼び出しは実測値の取り出しだけ
                _info, extra = entries[0]["mask_fn"](
                    int(mask_rounds),
                    float(gamma),
                    float(tau_mask),
                    float(tau_err_apply),
                    float(tau_margin),
                )
            ms_extra.append(float(extra))
            gold = item["gold"]
            base_surf = item[base_surface_key]
            if pred == gold:
                ok += 1
            if base_surf != gold and pred == gold:
                fixed += 1
            elif base_surf == gold and pred != gold:
                broken += 1
            elif base_surf != gold and pred != gold and pred != base_surf:
                changed += 1
            ed_sum += edit_distance(pred, gold)
            fired += int(did_mask)
        denom = max(len(usable), 1)
        pass1_ms = float(np.mean(ms_pass1)) if ms_pass1 else 0.0
        total_ms = float(np.mean([a + b for a, b in zip(ms_pass1, ms_extra)])) if ms_pass1 else 0.0
        return {
            "em": round(ok / denom, 4),
            "gain_pt": round(100.0 * (ok / denom - s1_acc), 2),
            "fixed": fixed,
            "broken": broken,
            "changed": changed,
            "cer": round(ed_sum / max(sum(len(i["gold"]) for i in usable), 1), 4),
            "mask_fire_rate": round(fired / denom, 4),
            "pass1_ms": round(pass1_ms, 2),
            "avg_ms": round(total_ms, 2),
            "topk_paths": int(topk_paths),
            "topk_changed_rate": round(topk_hits / denom, 4),
        }

    conditions["phase2_pass1"] = _cond(
        "phase2_pass1", False, "base_paths", "base_costs", "stage1"
    )
    conditions["phase2_mask"] = _cond(
        "phase2_mask", True, "base_paths", "base_costs", "stage1"
    )
    if phase1 is not None:
        p1_stats = _stats(lambda it: it["p1_surf"] if it["p1_paths"] else it["stage1"])
        conditions["phase1"] = dict(p1_stats, gain_pt=round(100.0 * (p1_stats["em"] - s1_acc), 2))
        conditions["phase1"]["mask_fire_rate"] = 0.0
        conditions["phase1+phase2_pass1"] = _cond(
            "phase1+phase2_pass1", False, "p1_paths", "p1_costs", "p1_surf"
        )
        conditions["phase1+phase2_mask"] = _cond(
            "phase1+phase2_mask", True, "p1_paths", "p1_costs", "p1_surf"
        )

    # --- UX 誤り検出指標（p_err） ---
    labels: List[int] = []
    probs: List[float] = []
    for item in cache:
        base = (item["base_paths"] or [None])[0]
        if base is None:
            continue
        for w in range(len(base["surfaces"])):
            if base["sup_err"][w]:
                labels.append(int(base["is_err"][w]))
                probs.append(float(base["p_err"][w]))
    ux = {
        "num_spans": len(labels),
        "num_err_spans": int(sum(labels)),
        "auroc": round(roc_auc(labels, probs), 4),
        "ap": round(average_precision(labels, probs), 4),
        "per_tau": [prf_at_threshold(labels, probs, t) for t in UX_TAUS],
    }

    result: Dict[str, Any] = {
        "dataset": name,
        "num_sentences": len(cache),
        "mask_rounds": int(mask_rounds),
        "topk_paths": int(topk_paths),
        "path_weights": {
            "cost": float(path_weights[0]),
            "head": float(path_weights[1]),
            "err": float(path_weights[2]),
            "cand": float(path_weights[3]),
        },
        "use_base_cost": bool(use_base_cost),
        "stage1_acc": round(s1_acc, 4),
        "conditions": {k: v for k, v in conditions.items() if v is not None},
        "ux": ux,
    }

    # --- ゲート掃引（キャッシュ済みのロジットから再計算するだけ） ---
    if sweep and cache:
        grid: List[Dict[str, Any]] = []
        for tm in sweep_taus_mask:
            for te in sweep_taus_err:
                for tg in sweep_taus_margin:
                    ok_p = ok_m = fired = 0
                    for item in cache:
                        pred_p, _f, _ms = _pick_surface(
                            item, "base_paths", "base_costs", False, tm, te, tg
                        )
                        pred_m, f, _ms2 = _pick_surface(
                            item, "base_paths", "base_costs", True, tm, te, tg
                        )
                        ok_p += int(pred_p == item["gold"])
                        ok_m += int(pred_m == item["gold"])
                        fired += int(f)
                    grid.append(
                        {
                            "tau_mask": tm,
                            "tau_err_apply": te,
                            "tau_margin": tg,
                            "em_pass1": round(ok_p / n, 4),
                            "em_mask": round(ok_m / n, 4),
                            "mask_fire_rate": round(fired / n, 4),
                        }
                    )
        result["gate_sweep"] = grid

    return result


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Refiner の 6 条件比較評価")
    ap.add_argument("--lexicon", default="android/app/src/main/assets/dict/lexicon.ndict")
    ap.add_argument("--bigram", default="android/app/src/main/assets/dict/bigram.bin")
    ap.add_argument("--onnx", default="android/app/src/main/assets/model/scorer.onnx")
    ap.add_argument("--vocab", default="android/app/src/main/assets/model/vocab.txt")
    ap.add_argument("--refiner-onnx", default="", help="評価する Refiner ONNX（int8/fp32）")
    ap.add_argument("--refiner-ckpt", default="", help="評価する Refiner PyTorch .pt")
    ap.add_argument("--phase1-onnx", default="", help="Phase 1 表記文リランカー ONNX（任意）")
    ap.add_argument("--phase1-tau", type=float, default=3.0, help="Phase 1 の確信度ゲート tau")
    ap.add_argument("--gamma-cand", type=float, default=-1.0, help="gamma_cand の上書き（<0 でモデル値）")
    ap.add_argument("--tau-mask", type=float, default=0.25, help="Mask-Predict 発動閾値")
    ap.add_argument(
        "--mask-rounds",
        type=int,
        default=1,
        choices=[1, 2],
        help="Mask-Predict の反復回数（2 で Round 1 の修正後テキストから別スパンも再マスク）",
    )
    ap.add_argument("--tau-err-apply", type=float, default=0.25, help="自動適用の p_err 閾値")
    ap.add_argument("--tau-margin", type=float, default=0.5, help="自動適用の fused マージン")
    ap.add_argument("--sweep-gates", action="store_true", help="ゲート閾値グリッドを掃引する")
    ap.add_argument("--sweep-taus-mask", default="0.15,0.25,0.35")
    ap.add_argument("--sweep-taus-err", default="0.15,0.25,0.35")
    ap.add_argument("--sweep-taus-margin", default="0.0,0.5,1.0")
    ap.add_argument("--top-k", type=int, default=8, help="Phase 1 で採点する上位候補数")
    ap.add_argument("--max-k", type=int, default=MAX_K, help="Refiner の候補本数")
    ap.add_argument(
        "--topk-paths",
        type=int,
        default=1,
        help=(
            "Stage 1 表層重複除去後の上位 K 経路を Refiner で比較する（既定 1 = 従来動作）。"
            "2 以上で多分割パス比較（Phase C）"
        ),
    )
    ap.add_argument(
        "--use-base-cost",
        action="store_true",
        help=(
            "経路スコアのコスト項に Stage 1 のベースコスト（bigram + 辞書）を使う。"
            "省略時は Stage 1 の Cost-Fused コスト（s1_cost）を使う"
        ),
    )
    ap.add_argument(
        "--path-w-cost",
        type=float,
        default=None,
        help="経路スコアの base_cost 重み（省略時はモデル値 / 既定 1.0）",
    )
    ap.add_argument(
        "--path-w-head",
        type=float,
        default=None,
        help="経路スコアの path_logits 重み（省略時はモデル値 / 既定 1.0）",
    )
    ap.add_argument(
        "--path-w-err",
        type=float,
        default=None,
        help="経路スコアの誤り確率項の重み（省略時はモデル値 / 既定 0.5）",
    )
    ap.add_argument(
        "--path-w-cand",
        type=float,
        default=None,
        help="経路スコアの候補対数確率項の重み（省略時はモデル値 / 既定 0.5）",
    )
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=300, help="各評価セットの文数上限（0=全件）")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument(
        "--mid-no-sep",
        action="store_true",
        default=None,
        help=(
            "文途中の [SEP] を省くエンコードを強制する（省略時は ONNX メタデータ / "
            "チェックポイントの mid_no_sep に従う）"
        ),
    )
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if not args.refiner_onnx and not args.refiner_ckpt:
        raise SystemExit("--refiner-onnx か --refiner-ckpt のどちらかを指定してください")

    lex = lattice_v4.NdictLexicon(args.lexicon, MAX_CANDIDATES)
    lm = lattice_v4.BinBigramLM(args.bigram)
    stage1_scorer = OnnxScorer(args.onnx, args.vocab, threads=max(args.threads, 1))

    if args.refiner_onnx:
        runner: Any = OnnxRefinerRunner(
            args.refiner_onnx, args.vocab, threads=args.threads, mid_no_sep=args.mid_no_sep
        )
    else:
        runner = TorchRefinerRunner(
            args.refiner_ckpt, args.vocab, threads=args.threads, mid_no_sep=args.mid_no_sep
        )
    gamma = float(args.gamma_cand) if args.gamma_cand >= 0 else float(runner.gamma_cand)
    path_weights = path_weights_from(runner, args)
    print(
        f"refiner: {runner.path} gamma_cand={gamma:.4f} "
        f"max_ctx={runner.max_ctx} k={runner.k} cand_len={runner.cand_len} "
        f"vocab_type={runner.vocab_type or 'char'} vocab={runner.vocab_src} "
        f"mid_no_sep={runner.mid_no_sep} has_reading_emb={runner.has_reading_emb} "
        f"max_read_len={runner.max_read_len} max_right_ctx={runner.max_right_ctx} "
        f"mask_rounds={args.mask_rounds} has_path_head={runner.has_path_head} "
        f"topk_paths={args.topk_paths} "
        f"path_w=(cost={path_weights[0]:.4f}, head={path_weights[1]:.4f}, "
        f"err={path_weights[2]:.4f}, cand={path_weights[3]:.4f}) "
        f"use_base_cost={bool(args.use_base_cost)}",
        flush=True,
    )

    phase1: Optional[OnnxSurfaceReranker] = None
    if args.phase1_onnx:
        phase1 = OnnxSurfaceReranker(args.phase1_onnx, args.vocab, threads=max(args.threads, 1))
        print(f"phase1: {args.phase1_onnx} (tau={args.phase1_tau})", flush=True)

    sweep_taus_mask = [float(x) for x in args.sweep_taus_mask.split(",") if x.strip()]
    sweep_taus_err = [float(x) for x in args.sweep_taus_err.split(",") if x.strip()]
    sweep_taus_margin = [float(x) for x in args.sweep_taus_margin.split(",") if x.strip()]

    # --- Issue #14 定性例 ---
    qualitative: List[Dict[str, Any]] = []
    print("=== 定性チェック (Issue #14) ===", flush=True)
    for ctx, read, gold in QUALITATIVE_CASES:
        scored, _ = stage1_convert_with_costs(ctx, read, lex, lm, stage1_scorer, beta=args.beta)
        dedup = dedup_scored_paths(scored)
        if not dedup:
            continue
        top1_surf = dedup[0][0]
        # 定性例も --topk-paths に従う（既定 1 は従来どおり top-1 経路だけ）
        kq = max(1, int(args.topk_paths))
        entries = [
            build_path_entry(
                ctx=ctx,
                read=read,
                gold=gold,
                words=None,
                path=path,
                lex=lex,
                lm=lm,
                stage1_scorer=stage1_scorer,
                runner=runner,
                max_k=args.max_k,
                beta=args.beta,
            )
            for _surf, _cost, path in dedup[:kq]
        ]
        run_entries(runner, entries)
        picked_entries = [e for e in entries if e is not None]
        costs_q = [
            float(path_base_cost(path, lm)) if args.use_base_cost else float(cost)
            for (_surf, cost, path), e in zip(dedup[:kq], entries)
            if e is not None
        ]
        if not picked_entries:
            continue
        base = picked_entries[0]
        kw: Dict[str, Any] = dict(
            gamma=gamma,
            tau_mask=args.tau_mask,
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
            mask_rounds=args.mask_rounds,
        )
        if len(picked_entries) == 1:
            pass1, _ = condition_surface(base, use_mask=False, **kw)
            masked, fired = condition_surface(base, use_mask=True, **kw)
        else:
            pass1, _, _ip = condition_surface_topk(
                picked_entries, costs_q, path_weights, use_mask=False, **kw
            )
            masked, fired, _im = condition_surface_topk(
                picked_entries, costs_q, path_weights, use_mask=True, **kw
            )
        p_err = float(np.max(base["p_err"])) if len(base["p_err"]) else 0.0
        mark = "OK" if masked == gold else ("P1" if pass1 == gold else "NG")
        print(
            f"  [{mark}] {read}: 1段目={top1_surf} -> pass1={pass1} -> mask={masked} "
            f"(gold={gold}, mask_fired={fired}, max_p_err={p_err:.3f}, "
            f"paths={len(picked_entries)})",
            flush=True,
        )
        qualitative.append(
            {
                "read": read,
                "gold": gold,
                "stage1": top1_surf,
                "phase2_pass1": pass1,
                "phase2_mask": masked,
                "mask_fired": fired,
                "max_p_err": round(p_err, 4),
                "paths": len(picked_entries),
            }
        )

    results: Dict[str, Any] = {
        "settings": {
            "refiner": runner.path,
            "gamma_cand": gamma,
            "phase1": args.phase1_onnx or None,
            "phase1_tau": args.phase1_tau,
            "tau_mask": args.tau_mask,
            "tau_err_apply": args.tau_err_apply,
            "tau_margin": args.tau_margin,
            "mask_rounds": args.mask_rounds,
            "limit": args.limit,
            "has_path_head": bool(runner.has_path_head),
            "topk_paths": int(args.topk_paths),
            "use_base_cost": bool(args.use_base_cost),
            "path_weights": {
                "cost": float(path_weights[0]),
                "head": float(path_weights[1]),
                "err": float(path_weights[2]),
                "cand": float(path_weights[3]),
            },
        },
        "qualitative": qualitative,
        "datasets": {},
    }

    for name, path in EVAL_SETS:
        if not os.path.exists(path):
            print(f"[skip] {path} がありません", flush=True)
            continue
        rows = load_rows(path, args.limit)
        res = evaluate_dataset(
            name,
            rows,
            lex=lex,
            lm=lm,
            stage1_scorer=stage1_scorer,
            runner=runner,
            gamma=gamma,
            phase1=phase1,
            phase1_tau=args.phase1_tau,
            top_k=args.top_k,
            max_k=args.max_k,
            beta=args.beta,
            tau_mask=args.tau_mask,
            tau_err_apply=args.tau_err_apply,
            tau_margin=args.tau_margin,
            sweep=args.sweep_gates,
            sweep_taus_mask=sweep_taus_mask,
            sweep_taus_err=sweep_taus_err,
            sweep_taus_margin=sweep_taus_margin,
            mask_rounds=args.mask_rounds,
            topk_paths=args.topk_paths,
            path_weights=path_weights,
            use_base_cost=bool(args.use_base_cost),
        )
        results["datasets"][name] = res

        print(f"\n=== {name} (n={res['num_sentences']}) ===", flush=True)
        print(
            f"  {'条件':22s} {'EM':>7s} {'gain':>8s} {'CER':>7s} "
            f"{'+fix/-brk/chg':>14s} {'mask':>6s} {'pass1':>7s} {'avg':>7s}",
            flush=True,
        )
        for cond in COND_NAMES:
            row = res["conditions"].get(cond)
            if row is None:
                continue
            topk_note = (
                f" paths={int(row.get('topk_paths', 1))}"
                f" changed={row.get('topk_changed_rate', 0.0)*100:5.1f}%"
                if int(row.get("topk_paths", 1)) > 1
                else ""
            )
            print(
                f"  {cond:22s} {row['em']*100:6.2f}% {row.get('gain_pt', 0.0):+7.2f}pt "
                f"{row.get('cer', 0.0):7.4f} "
                f"{('+' + str(row['fixed']) + '/-' + str(row['broken']) + '/' + str(row['changed'])):>14s} "
                f"{row.get('mask_fire_rate', 0.0)*100:5.1f}% "
                f"{row.get('pass1_ms', 0.0):6.2f}ms {row.get('avg_ms', 0.0):6.2f}ms"
                f"{topk_note}",
                flush=True,
            )
        ux = res["ux"]
        print(
            f"  UX p_err: AUROC={ux['auroc']:.4f} AP={ux['ap']:.4f} "
            f"(spans={ux['num_spans']}, err_spans={ux['num_err_spans']})",
            flush=True,
        )
        for row in ux["per_tau"]:
            print(
                f"    tau={row['tau']:.2f}: P={row['precision']:.4f} R={row['recall']:.4f} "
                f"F1={row['f1']:.4f} highlight={row['highlight_rate']*100:.1f}%",
                flush=True,
            )
        if args.sweep_gates and res.get("gate_sweep"):
            best = sorted(res["gate_sweep"], key=lambda r: (-r["em_mask"], r["mask_fire_rate"]))[:5]
            print("  ゲート掃引ベスト5 (tau_mask, tau_err, tau_margin -> EM_mask):", flush=True)
            for row in best:
                print(
                    f"    {row['tau_mask']:.2f}/{row['tau_err_apply']:.2f}/{row['tau_margin']:.2f}"
                    f" -> pass1={row['em_pass1']*100:.2f}% mask={row['em_mask']*100:.2f}% "
                    f"fire={row['mask_fire_rate']*100:.1f}%",
                    flush=True,
                )

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
