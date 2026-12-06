"""Phase 2: `B=1` 非自己回帰・表記ベース Refiner BERT（SurfaceRefiner）。

1 段目（または Phase 1）のトップ 1 変換結果（漢字まじり表記）を **1 文 1 回（`B=1`）**
通すだけで、次の 2 つを同時に出すモデル。

- 誤り検出ヘッド ``err_logits`` (ELECTRA 型): 各文節が誤変換である確率 ``p_err``
- 局所候補再採点ヘッド ``cand_logits``: 各文節の辞書候補（``<= 8`` 件）の再スコア

入力（1 文字 = 1 トークン）::

    [CLS] 確定済み文脈（末尾最大 32 文字） [SEP] s_0 ... s_{W-1} [SEP]

設計書は ``docs/surface-refiner.md``。学習・評価・書き出しは
``train/train_surface_refiner.py`` / ``train/eval_surface_refiner.py`` /
``train/export_refiner_onnx.py`` から使う。

ONNX opset 17 の制約（Phase 1 の教訓）を守るため、``bool`` 型テンソルの
``torch.where`` は一切使わず、比較結果を ``.to(dtype)`` して積・和で表現する。
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.scorer import CharVocab, build_encoder
from train.surface_reranker import (
    PRETRAINED_NAME,
    select_encoder_layers,
    student_layer_indices,
)

# 文脈の最大文字数（設計書 §2.1。ONNX メタデータにも保存する）
REFINER_MAX_CTX = 32
# 候補の本数と 1 候補あたりの文字数（scorer.onnx の cand 軸と同一）
MAX_K = 8
MAX_CAND_LEN = 12
# 量子化前後で使う「無効候補」の潰し値（softmax で確率 0 になる十分大きな負値）
INVALID_LOGIT = -1e4

# 事前学習済み層切り出し（Phase 1 と同じく先頭 N 層を残す）
REFINER_PRETRAINED_LAYERS = {
    "pretrained-1l": 1,
    "pretrained-2l": 2,
    "pretrained-4l": 4,
    "pretrained-6l": 6,
}

# ModernBERT-ja（語彙 102400 の BPE サブワード）を使う arch -> HF モデル名。
# char-BERT は 1 文字 = 1 トークンなので語彙的な部分表記（`開館` / `会館` のような形態素の
# 内部構造）を持たないが、ModernBERT はサブワードで語を表現できるため文脈判断が変わる。
MODERNBERT_30M_NAME = "sbintuitions/modernbert-ja-30m"
MODERNBERT_70M_NAME = "sbintuitions/modernbert-ja-70m"
MODERNBERT_ARCHS = {
    "modernbert-30m": MODERNBERT_30M_NAME,
    "modernbert-70m": MODERNBERT_70M_NAME,
}

# ModernBERT-ja の特殊トークン名（事前学習時の BOS/CLS は `<s>`、EOS/SEP は `</s>`）。
# `[CLS]`(=6) / `[SEP]`(=4) はこのモデルの事前学習で使われていないため流用しない。
MODERNBERT_TOKEN_NAMES = {
    "cls": "<s>",
    "sep": "</s>",
    "pad": "<pad>",
    "mask": "<mask>",
    "unk": "<unk>",
}

# 小型 384 次元 Refiner（SVD 埋め込み転写 + オンライン蒸留向け）
REFINER_SMALL_ARCHS = {
    "student-4l-384": dict(
        hidden_size=384,
        num_hidden_layers=4,
        num_attention_heads=6,
        intermediate_size=1536,
        max_position_embeddings=256,
    ),
    "student-6l-384": dict(
        hidden_size=384,
        num_hidden_layers=6,
        num_attention_heads=6,
        intermediate_size=1536,
        max_position_embeddings=256,
    ),
}

# ローカル CPU テスト・スモーク用の超軽量ランダム初期化 BERT（ネット接続不要）
SCRATCH_TINY_CFG = dict(
    hidden_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=256,
    max_position_embeddings=256,
)


# ---------------------------------------------------------------------------
# 語彙と入力符号化
# ---------------------------------------------------------------------------


class RefinerVocab(CharVocab):
    """``vocab.txt`` から文字 -> id と特殊トークン id を読む（ハードコードしない）。

    特殊トークン（``[PAD] [UNK] [CLS] [SEP] [MASK]``）の ID は語彙ファイルの並びに
    依存するため、必ずファイルから動的に解決する（この語彙では ``[SEP]=3``,
    ``[MASK]=4`` になるが、値は決め打ちしない）。
    """

    def __init__(self, vocab_path: str):
        super().__init__(vocab_path)
        # 特殊トークンが欠けている語彙は設計上ありえないので、明示的に落とす
        missing = [t for t in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]") if t not in self.chars]
        if missing:
            raise ValueError(f"vocab.txt に特殊トークンがありません: {missing}")
        self.mask = self.chars["[MASK]"]

    # 1 文字 = 1 トークンの char 語彙であることを示すフラグ（サブワード語彙と区別する）
    is_subword = False

    def encode_ctx(self, ctx: str, max_ctx: int) -> List[int]:
        """文脈を末尾 ``max_ctx`` 文字ぶんだけ符号化する（char 語彙は 1 文字 = 1 トークン）。"""
        return self.encode(ctx[-max_ctx:]) if ctx else []


class SubwordRefinerVocab:
    """ModernBERT-ja のトークナイザを ``RefinerVocab`` と同じインタフェースで包む。

    char 語彙との違いは次の 2 点だけで、呼び出し側（``encode_refiner_input`` /
    ``encode_candidates`` / 学習・評価・書き出し）は語彙の種類を意識しなくてよい。

    - ``encode`` はサブワード列を返す（1 文字 = 1 トークンではない）
    - 特殊トークンは ``[PAD]`` 系ではなく ModernBERT-ja の事前学習に合った
      ``<s>``(1) / ``</s>``(2) / ``<pad>``(3) / ``<mask>``(5) / ``<unk>``(0)
    """

    is_subword = True

    def __init__(self, name_or_dir: str):
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(name_or_dir, local_files_only=True)
        except Exception:  # ローカルに無いときだけ取りに行く
            tok = AutoTokenizer.from_pretrained(name_or_dir)
        self.tok = tok
        self.name = name_or_dir
        ids = {k: int(tok.convert_tokens_to_ids(t)) for k, t in MODERNBERT_TOKEN_NAMES.items()}
        # 特殊トークンが語彙に無いトークナイザは設計上ありえないので明示的に落とす
        for k, v in ids.items():
            if v is None or v < 0:
                raise ValueError(f"トークナイザ {name_or_dir!r} に {MODERNBERT_TOKEN_NAMES[k]} がありません")
        self.cls = ids["cls"]
        self.sep = ids["sep"]
        self.pad = ids["pad"]
        self.mask = ids["mask"]
        self.unk = ids["unk"]
        self.size = int(tok.vocab_size)

    def encode(self, text: str) -> List[int]:
        """サブワード列を返す（特殊トークンは付けない。空文字は ``[]``）。"""
        if not text:
            return []
        return list(self.tok.encode(text, add_special_tokens=False))

    def encode_ctx(self, ctx: str, max_ctx: int) -> List[int]:
        """文脈の末尾 ``max_ctx`` サブワードだけを残す。

        日本語は 1 サブワードあたり 1.5〜2 文字程度なので、``max_ctx=32`` でも
        50〜64 文字ぶんの左文脈が入る。文字数ではなくトークン数で切るのは、
        系列長（= CPU 推論コスト）を上限で固定するため。
        """
        if not ctx:
            return []
        # 文字で多めに切ってからトークンで切り直す（BPE の端切れを避ける）
        return self.encode(ctx[-max(2 * max_ctx, max_ctx) :])[-max_ctx:]


# char 語彙とサブワード語彙のどちらでも受け取れる関数の型
RefinerVocabLike = Union[RefinerVocab, SubwordRefinerVocab]


def load_refiner_vocab(
    path_or_name: str = "", model_name: str = "", vocab_type: str = ""
) -> RefinerVocabLike:
    """語彙ファイル / トークナイザ名・ディレクトリのどちらからでも語彙を作る。

    ``vocab_type``（``"char"`` / ``"subword"``）はチェックポイントや ONNX メタデータに
    保存した値をそのまま渡す。省略時はパスの実体から推定する（ファイルなら char 語彙、
    ディレクトリか存在しない名前なら HF トークナイザ）。
    """
    src = path_or_name or model_name
    if not src:
        raise ValueError("語彙のパスかモデル名のどちらかを指定してください")
    if vocab_type == "subword":
        return SubwordRefinerVocab(src)
    if vocab_type == "char":
        return RefinerVocab(src)
    if os.path.isdir(src) or not os.path.exists(src):
        return SubwordRefinerVocab(src)
    return RefinerVocab(src)


def encode_refiner_input(
    vocab: RefinerVocabLike,
    ctx: str,
    seg_surfaces: Sequence[str],
    mask_span_idx: Optional[int] = None,
    max_ctx: int = REFINER_MAX_CTX,
) -> Tuple[List[int], List[int], List[int]]:
    """1 文の入力を組み立て ``(input_ids, starts, ends)`` を返す。

    ``[CLS] ctx[-max_ctx:] [SEP] s_0 ... s_{W-1} [SEP]`` を作る。
    ``mask_span_idx`` を指定すると、その文節だけを **単一の ``[MASK]`` トークン
    （長さ 1）** に置換し、以降の ``starts`` / ``ends`` をシフトする。

    ``[MASK]`` を長さ 1 に統一するのは、誤表記の文字長（例: ``同機`` 2 文字 vs
    ``動機`` 2 文字など）がリークするのを防ぐため（設計書 §2.3）。

    Returns:
        ``input_ids``: 長さ ``L`` の id 列。``starts`` / ``ends``: 各文節の
        半開区間 ``[starts[w], ends[w])``（``1 <= starts[w] < ends[w] <= L-1``）。
    """
    # char 語彙は末尾 max_ctx 文字、サブワード語彙は末尾 max_ctx トークンに切り詰める
    ctx_ids = vocab.encode_ctx(ctx, max_ctx) if ctx else []
    seq: List[int] = [vocab.cls] + list(ctx_ids) + [vocab.sep]
    starts: List[int] = []
    ends: List[int] = []
    for w, surf in enumerate(seg_surfaces):
        starts.append(len(seq))
        if mask_span_idx is not None and w == mask_span_idx:
            seq.append(vocab.mask)
        else:
            ids = vocab.encode(surf or "")
            if not ids:
                # 空表記（辞書外の空候補など）でも位置を必ず 1 トークン以上確保する
                ids = [vocab.unk]
            seq.extend(ids)
        ends.append(len(seq))
    seq.append(vocab.sep)
    return seq, starts, ends


def encode_candidates(
    vocab: RefinerVocabLike,
    seg_cands: Sequence[Sequence[str]],
    max_k: int = MAX_K,
    max_cand_len: int = MAX_CAND_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """各文節の候補表記を ``(cand_ids, cand_mask, valid_cand_mask)`` にする。

    Returns:
        ``cand_ids``: ``(W, max_k, max_cand_len)`` int64（パディングは ``[PAD]``）
        ``cand_mask``: 同形状の文字有効マスク（``1/0``）
        ``valid_cand_mask``: ``(W, max_k)`` の候補有効マスク（``1/0``）
    """
    W = len(seg_cands)
    cand_ids = np.full((W, max_k, max_cand_len), vocab.pad, dtype=np.int64)
    cand_mask = np.zeros((W, max_k, max_cand_len), dtype=np.int64)
    valid = np.zeros((W, max_k), dtype=np.int64)
    for w, cands in enumerate(seg_cands):
        for j, surf in enumerate(cands[:max_k]):
            enc = vocab.encode(surf or "")[:max_cand_len]
            if not enc:
                continue
            cand_ids[w, j, : len(enc)] = enc
            cand_mask[w, j, : len(enc)] = 1
            valid[w, j] = 1
    return cand_ids, cand_mask, valid


# ---------------------------------------------------------------------------
# 1 文分のサンプル表現（学習・評価・テストで共用）
# ---------------------------------------------------------------------------


@dataclass
class RefinerSample:
    """1 文分の Refiner 入力と教師ラベル。

    ``surfaces`` は実際にモデルへ入れる表記（合成誤り置換で書き換わる）,
    ``cands`` は各文節の辞書候補（``<= MAX_K`` 件）, ``s1_scores`` は 1 段目の
    局所スコア ``s1_local``（``(W, MAX_K)``、無効スロットは 0 埋め）。
    """

    ctx: str
    surfaces: List[str]
    cands: List[List[str]]
    s1_scores: np.ndarray
    pred_idx: List[int]
    gold_idx: List[int]
    is_err: List[int]
    supervise_err: List[bool]
    supervise_cand: List[bool]
    mask_span: Optional[int] = None
    read: str = ""
    gold: str = ""

    @property
    def num_spans(self) -> int:
        return len(self.surfaces)


def valid_cand_indices(sample: RefinerSample, w: int, max_k: int = MAX_K) -> List[int]:
    """文節 ``w`` の有効な候補 index（空表記・``max_k`` 超過を除く）。"""
    return [j for j, s in enumerate(sample.cands[w][:max_k]) if (s or "").strip()]


def segments_to_sample(
    ctx: str,
    segments: Sequence[Mapping[str, Any]],
    *,
    max_k: int = MAX_K,
    read: str = "",
    gold: str = "",
) -> RefinerSample:
    """``build_refiner_data.py`` のセグメント列を :class:`RefinerSample` にする。"""
    W = len(segments)
    s1 = np.zeros((W, max_k), dtype=np.float32)
    surfaces: List[str] = []
    cands: List[List[str]] = []
    pred_idx: List[int] = []
    gold_idx: List[int] = []
    is_err: List[int] = []
    sup_err: List[bool] = []
    sup_cand: List[bool] = []
    for w, seg in enumerate(segments):
        surfaces.append(str(seg["pred"]))
        cands.append([str(c) for c in seg["cands"]])
        scores = [float(x) for x in seg["s1_scores"]]
        s1[w, : min(len(scores), max_k)] = scores[:max_k]
        pred_idx.append(int(seg["pred_idx"]))
        gold_idx.append(int(seg["gold_idx"]))
        is_err.append(int(seg["is_err"]))
        sup_err.append(bool(seg["supervise_err"]))
        sup_cand.append(bool(seg["supervise_cand"]))
    return RefinerSample(
        ctx=ctx,
        surfaces=surfaces,
        cands=cands,
        s1_scores=s1,
        pred_idx=pred_idx,
        gold_idx=gold_idx,
        is_err=is_err,
        supervise_err=sup_err,
        supervise_cand=sup_cand,
        read=read,
        gold=gold,
    )


def encode_sample(
    vocab: RefinerVocabLike,
    sample: RefinerSample,
    *,
    max_ctx: int = REFINER_MAX_CTX,
    max_k: int = MAX_K,
    max_cand_len: int = MAX_CAND_LEN,
) -> Dict[str, np.ndarray]:
    """1 文分のサンプルをテンソル化前の dict にする（``(W, ...)`` 形状）。"""
    input_ids, starts, ends = encode_refiner_input(
        vocab, sample.ctx, sample.surfaces, mask_span_idx=sample.mask_span, max_ctx=max_ctx
    )
    cand_ids, cand_mask, valid = encode_candidates(
        vocab, sample.cands, max_k=max_k, max_cand_len=max_cand_len
    )
    W = sample.num_spans
    s1 = np.zeros((W, max_k), dtype=np.float32)
    src = np.asarray(sample.s1_scores, dtype=np.float32)
    if src.size and src.ndim == 2:
        n = min(src.shape[1], max_k)
        s1[:, :n] = src[:, :n]
    return {
        "input_ids": np.asarray(input_ids, dtype=np.int64),
        "attention_mask": np.ones(len(input_ids), dtype=np.int64),
        "starts": np.asarray(starts, dtype=np.int64),
        "ends": np.asarray(ends, dtype=np.int64),
        "cand_ids": cand_ids,
        "cand_mask": cand_mask,
        "valid_cand_mask": valid,
        "s1_scores": s1,
        "err_labels": np.asarray(sample.is_err, dtype=np.float32),
        "err_weight": np.asarray([1.0 if s else 0.0 for s in sample.supervise_err], dtype=np.float32),
        "cand_labels": np.asarray(sample.gold_idx, dtype=np.int64),
        "cand_weight": np.asarray(
            [
                1.0 if (s and g >= 0) else 0.0
                for s, g in zip(sample.supervise_cand, sample.gold_idx)
            ],
            dtype=np.float32,
        ),
    }


def collate_samples(
    samples: Sequence[RefinerSample],
    vocab: RefinerVocabLike,
    *,
    max_ctx: int = REFINER_MAX_CTX,
    max_k: int = MAX_K,
    max_cand_len: int = MAX_CAND_LEN,
) -> Dict[str, torch.Tensor]:
    """複数文をパディングして 1 バッチの Tensor dict にする。

    戻り値のキーは :func:`encode_sample` と同じに ``span_mask``（``W`` 方向の有効
    マスク）を加えたもの。``starts`` / ``ends`` のパディングは 0 で埋めるが、
    ``span_mask`` で損失・指標から除外するので値そのものは使われない。
    """
    encoded = [
        encode_sample(vocab, s, max_ctx=max_ctx, max_k=max_k, max_cand_len=max_cand_len)
        for s in samples
    ]
    B = len(encoded)
    L = max((len(e["input_ids"]) for e in encoded), default=1)
    W = max((len(e["starts"]) for e in encoded), default=1)

    input_ids = np.full((B, L), vocab.pad, dtype=np.int64)
    attention_mask = np.zeros((B, L), dtype=np.int64)
    starts = np.zeros((B, W), dtype=np.int64)
    ends = np.zeros((B, W), dtype=np.int64)
    cand_ids = np.full((B, W, max_k, max_cand_len), vocab.pad, dtype=np.int64)
    cand_mask = np.zeros((B, W, max_k, max_cand_len), dtype=np.int64)
    valid = np.zeros((B, W, max_k), dtype=np.int64)
    s1 = np.zeros((B, W, max_k), dtype=np.float32)
    err_labels = np.zeros((B, W), dtype=np.float32)
    err_weight = np.zeros((B, W), dtype=np.float32)
    cand_labels = np.zeros((B, W), dtype=np.int64)
    cand_weight = np.zeros((B, W), dtype=np.float32)
    span_mask = np.zeros((B, W), dtype=np.float32)

    for b, e in enumerate(encoded):
        n = len(e["input_ids"])
        input_ids[b, :n] = e["input_ids"]
        attention_mask[b, :n] = e["attention_mask"]
        w = len(e["starts"])
        starts[b, :w] = e["starts"]
        ends[b, :w] = e["ends"]
        cand_ids[b, :w] = e["cand_ids"]
        cand_mask[b, :w] = e["cand_mask"]
        valid[b, :w] = e["valid_cand_mask"]
        s1[b, :w] = e["s1_scores"]
        err_labels[b, :w] = e["err_labels"]
        err_weight[b, :w] = e["err_weight"]
        cand_labels[b, :w] = e["cand_labels"]
        cand_weight[b, :w] = e["cand_weight"]
        span_mask[b, :w] = 1.0

    def t(x: np.ndarray, dtype: torch.dtype = torch.long) -> torch.Tensor:
        return torch.as_tensor(x, dtype=dtype)

    return {
        "input_ids": t(input_ids),
        "attention_mask": t(attention_mask),
        "starts": t(starts),
        "ends": t(ends),
        "cand_ids": t(cand_ids),
        "cand_mask": t(cand_mask),
        "valid_cand_mask": t(valid),
        "s1_scores": t(s1, torch.float32),
        "err_labels": t(err_labels, torch.float32),
        "err_weight": t(err_weight, torch.float32),
        "cand_labels": t(cand_labels),
        "cand_weight": t(cand_weight, torch.float32),
        "span_mask": t(span_mask, torch.float32),
    }


# ---------------------------------------------------------------------------
# 動的データ拡張（学習時のみ。ELECTRA 型の合成誤り置換と Mask-Predict ビュー）
# ---------------------------------------------------------------------------


def augment_corrupt(
    sample: RefinerSample,
    rng: random.Random,
    *,
    p_corrupt: float = 0.25,
    max_spans: int = 2,
    max_k: int = MAX_K,
) -> int:
    """合成誤り置換ビュー（ELECTRA 型）を適用し、置換したスパン数を返す。

    複数候補を持ち正解が候補内にあるスパンについて、``p_corrupt`` の確率で
    ``softmax(s1_local)`` 比例（正解候補を除く）の **現実的なハード負例** へ
    表記を差し替え、``is_err = 1`` にする（1 文あたり最大 ``max_spans`` 個）。
    周辺の文脈は正解のまま保たれるので、文脈と矛盾する誤変換の検出を密に学べる。

    ``sample`` は破壊的に更新される（``surfaces`` / ``pred_idx`` / ``is_err`` /
    ``supervise_err``）。``starts`` / ``ends`` は符号化時に再計算されるので
    ここでは触らない。
    """
    eligible: List[int] = []
    for w in range(sample.num_spans):
        if not sample.supervise_cand[w] or sample.gold_idx[w] < 0:
            continue
        if len(valid_cand_indices(sample, w, max_k)) < 2:
            continue
        eligible.append(w)
    rng.shuffle(eligible)

    applied = 0
    for w in eligible:
        if applied >= max_spans:
            break
        if rng.random() >= p_corrupt:
            continue
        # 正解候補と現在の予測のどちらとも違う候補へ差し替える（= 実際に誤りになる）
        skip = {sample.gold_idx[w], sample.pred_idx[w]}
        idx = [j for j in valid_cand_indices(sample, w, max_k) if j not in skip]
        if not idx:
            continue
        scores = np.asarray([sample.s1_scores[w][j] for j in idx], dtype=np.float64)
        p = np.exp(scores - scores.max())
        total = p.sum()
        p = p / total if total > 0 else np.full(len(idx), 1.0 / len(idx))
        j = int(rng.choices(idx, weights=p.tolist(), k=1)[0])
        sample.surfaces[w] = sample.cands[w][j]
        sample.pred_idx[w] = j
        sample.is_err[w] = 1
        sample.supervise_err[w] = True
        applied += 1
    return applied


def augment_mask(
    sample: RefinerSample,
    rng: random.Random,
    *,
    p_mask: float = 0.30,
    max_k: int = MAX_K,
) -> Optional[int]:
    """Mask-Predict ビュー（1 文節だけ単一 ``[MASK]`` 化）を適用する。

    ``p_mask`` の確率で、誤り文節があればそれを優先し、無ければ複数候補を持つ
    文節からランダムに 1 つ選んで ``mask_span`` にする。``[MASK]`` 化したスパンは
    ``supervise_err = False`` にして ``err_loss`` をマスクアウトし（``[MASK]`` は
    推論時の問い合わせトークンなので真偽ラベルを持たない）、``cand_loss`` だけを
    計算させる。

    Returns:
        マスクした文節 index（適用しなかった場合は ``None``）
    """
    if rng.random() >= p_mask:
        return None
    err_spans = [
        w
        for w in range(sample.num_spans)
        if sample.is_err[w] and len(valid_cand_indices(sample, w, max_k)) >= 2
    ]
    multi = [
        w for w in range(sample.num_spans) if len(valid_cand_indices(sample, w, max_k)) >= 2
    ]
    pool = err_spans or multi
    if not pool:
        return None
    w = rng.choice(pool)
    sample.mask_span = w
    sample.supervise_err[w] = False
    return w


def deterministic_mask_sample(
    sample: RefinerSample, max_k: int = MAX_K
) -> Optional[RefinerSample]:
    """dev 用の決定的な 1-span Mask ビューを作る（乱数を使わない）。

    誤り文節があればその先頭、無ければ複数候補を持つ先頭の文節を ``[MASK]`` 化した
    複製を返す。対象が無ければ ``None``。
    """
    import copy as _copy

    err_spans = [
        w
        for w in range(sample.num_spans)
        if sample.is_err[w] and len(valid_cand_indices(sample, w, max_k)) >= 2
    ]
    if not err_spans:
        err_spans = [
            w for w in range(sample.num_spans) if len(valid_cand_indices(sample, w, max_k)) >= 2
        ]
    if not err_spans:
        return None
    out = _copy.deepcopy(sample)
    w = err_spans[0]
    out.mask_span = w
    out.supervise_err[w] = False
    return out


# ---------------------------------------------------------------------------
# モデル本体
# ---------------------------------------------------------------------------


class SurfaceRefiner(nn.Module):
    """境界認識プーリング + 2 ヘッド（誤り検出 / 局所候補再採点）の Refiner。

    設計書 §2.2 のとおり、エンコーダ出力 ``H (B, L, D)`` から各文節について

    - ``h_span``: ``[starts, ends)`` の平均プーリング
    - ``h_left``:  ``H[:, starts - 1, :]``（先頭文節なら ``[SEP]``）
    - ``h_right``: ``H[:, ends, :]``（末尾文節なら ``[SEP]``）

    を取り、誤り検出ヘッドと候補再採点ヘッドへ渡す。``cand_embed`` は
    ``SpanScorer`` と同じ **非可換・位置重み付き文字埋め込み** なので、
    ``会社`` と ``社会`` のようなアナグラムも区別できる。
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden: int,
        dropout: float = 0.1,
        init_gamma: float = 1.0,
        max_cand_len: int = MAX_CAND_LEN,
        span_dropout: float = 0.0,
        mask_token_id: int = 4,
        cand_emb_norm: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.emb = encoder.get_input_embeddings()
        self.hidden = int(hidden)
        self.max_cand_len = int(max_cand_len)
        self.span_dropout = float(span_dropout)
        # Mask-Predict の問い合わせトークン id（span_dropout=1.0 のとき h_mask を残す判定に使う）
        self.mask_token_id = int(mask_token_id)
        # 候補埋め込みのスケールを h_ctx と揃える（ModernBERT の tok_embeddings は norm≈0.28 で
        # そのままだと cand_head([hs, c, hs*c]) で hs が c を ~70 倍圧倒してしまう）
        self.cand_emb_norm: Optional[nn.LayerNorm] = (
            nn.LayerNorm(self.hidden) if cand_emb_norm else None
        )

        # (1) 誤り検出ヘッド: [h_span, h_left, h_right, h_span - 0.5*(h_left+h_right)]
        self.err_head = nn.Sequential(
            nn.Linear(4 * self.hidden, self.hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden, 1),
        )

        # (2) 候補再採点ヘッド: h_ctx = LayerNorm(GELU(Linear(3D -> D)([h_left, h_right, h_span])))
        self.cand_proj = nn.Linear(3 * self.hidden, self.hidden)
        self.cand_norm = nn.LayerNorm(self.hidden)
        self.cand_head = nn.Sequential(
            nn.Linear(3 * self.hidden, self.hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden, 1),
        )
        # 候補表記の位置埋め込み・位置重みはゼロ初期化（初期出力は単純平均と一致）
        self.cand_pos_emb = nn.Embedding(self.max_cand_len, self.hidden)
        nn.init.zeros_(self.cand_pos_emb.weight)
        self.cand_pos_gate = nn.Embedding(self.max_cand_len, 1)
        nn.init.zeros_(self.cand_pos_gate.weight)

        # Cost-Fused の重み gamma_cand = exp(log_gamma_cand)（初期値 1.0）
        self.log_gamma_cand = nn.Parameter(
            torch.tensor(float(np.log(max(init_gamma, 1e-6))), dtype=torch.float32)
        )

    @property
    def gamma_cand(self) -> torch.Tensor:
        return torch.exp(self.log_gamma_cand)

    # -- プーリング ---------------------------------------------------------

    @staticmethod
    def pool_spans(
        hidden: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        """``[starts, ends)`` の平均プーリング ``(B, W, D)``。

        ORT の opset 17 は bool の ``Where`` を実装していないため、比較結果を
        ``.to(dtype)`` して積・和で表現する（float マスクの乗算・除算のみ）。
        """
        B, L, D = hidden.shape
        pos = torch.arange(L, device=hidden.device).view(1, 1, L)
        m = ((pos >= starts.unsqueeze(-1)) & (pos < ends.unsqueeze(-1))).to(hidden.dtype)
        denom = m.sum(-1).clamp(min=1.0).unsqueeze(-1)
        return torch.bmm(m, hidden) / denom

    @staticmethod
    def boundary_hidden(
        hidden: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """左境界 ``H[:, starts-1, :]`` と右境界 ``H[:, ends, :]`` を gather する。"""
        B, L, D = hidden.shape
        left_idx = (starts - 1).clamp(min=0).unsqueeze(-1).expand(B, -1, D)
        right_idx = ends.clamp(max=L - 1).unsqueeze(-1).expand(B, -1, D)
        h_left = torch.gather(hidden, 1, left_idx)
        h_right = torch.gather(hidden, 1, right_idx)
        return h_left, h_right

    # -- 候補埋め込み -------------------------------------------------------

    def cand_embed(self, cand_ids: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        """``(…, S)`` の候補文字 id から候補表記の埋め込み ``(…, D)`` を作る。

        ``SpanScorer.cand_embed(cand_pos=True)`` と同じで、位置埋め込みを足し、
        位置重み（``sigmoid``）を掛けてから平均する。単純平均だと和が可換になり
        順序情報（``会社`` / ``社会``）が消えるため、位置重みで非可換にする。

        ``cand_emb_norm`` を有効にすると、平均後の埋め込みを LayerNorm で
        スケール・中心化してから返す（``cand_head`` 内で ``h_ctx`` と同程度の
        ノルムになり、候補表記側の信号が潰れない）。
        """
        ce = self.emb(cand_ids)
        m = cand_mask.unsqueeze(-1).to(ce.dtype)
        S = cand_ids.shape[-1]
        pos = torch.arange(S, device=cand_ids.device)
        ce = ce + self.cand_pos_emb(pos).to(ce.dtype)
        w = torch.sigmoid(self.cand_pos_gate(pos).to(ce.dtype)).view(
            *([1] * (ce.dim() - 2)), S, 1
        )
        m = m * w
        pooled = (ce * m).sum(-2) / m.sum(-2).clamp(min=1.0)
        if self.cand_emb_norm is not None:
            return self.cand_emb_norm(pooled)
        return pooled

    # -- forward ------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(err_logits (B, W), cand_logits (B, W, K))`` を返す。"""
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        h_span = self.pool_spans(hidden, starts, ends)  # (B, W, D)
        h_left, h_right = self.boundary_hidden(hidden, starts, ends)  # (B, W, D) x2

        # (1) 誤り検出: スパン内部と周辺文脈の不整合を見る
        h_mid = 0.5 * (h_left + h_right)
        err_feat = torch.cat([h_span, h_left, h_right, h_span - h_mid], dim=-1)
        err_logits = self.err_head(err_feat).squeeze(-1)  # (B, W)

        # (2) 候補再採点: 周辺漢字文脈と候補表記の文字埋め込みを相互作用させる
        # span_dropout >= 1.0 のときは推論時も含めて h_span を「<mask> を含むスパン以外は」
        # ゼロ化し、1 位表記の自己追認バイアス（cand_head が h_span をコピーする問題）を防ぐ。
        # <mask> を含むスパンでは ModernBERT の文脈化された MLM 表現 h_mask がそのまま
        # 残るため、Mask-Predict の問い合わせは捨てずに使える。
        if self.span_dropout >= 1.0:
            # bool の Where を使わず、比較 -> float -> pool_spans（積和）だけで判定する
            mask_tok = (input_ids == self.mask_token_id).to(hidden.dtype).unsqueeze(-1)
            is_mask = self.pool_spans(mask_tok, starts, ends)  # (B, W, 1)
            h_span_ctx = h_span * is_mask
        elif self.training and self.span_dropout > 0.0:
            keep = 1.0 - self.span_dropout
            drop_mask = (
                torch.rand((h_span.shape[0], h_span.shape[1], 1), device=h_span.device) < keep
            ).to(h_span.dtype) / max(keep, 1e-6)
            h_span_ctx = h_span * drop_mask
        else:
            h_span_ctx = h_span
        h_ctx = self.cand_norm(
            F.gelu(self.cand_proj(torch.cat([h_left, h_right, h_span_ctx], dim=-1)))
        )  # (B, W, D)
        c = self.cand_embed(cand_ids, cand_mask)  # (B, W, K, D)
        K = cand_ids.shape[2]
        # 有効候補が 1 件も無いスロットは -1e4 で潰す（bool の Where は使わない）
        valid = (cand_mask.sum(dim=-1) > 0).to(c.dtype).unsqueeze(-1)  # (B, W, K, 1)
        hs = h_ctx.unsqueeze(2).expand(-1, -1, K, -1)
        cand_feat = torch.cat([hs, c, hs * c], dim=-1)
        cand_logits = self.cand_head(cand_feat).squeeze(-1)  # (B, W, K)
        # べき等マスク（複数回マスクしても -1e4 が加算重複しない。bool の Where は使わない）
        vm = valid.squeeze(-1)
        cand_logits = cand_logits * vm + (1.0 - vm) * INVALID_LOGIT
        return err_logits, cand_logits


class InferenceRefiner(nn.Module):
    """ONNX 書き出し用の薄いラッパー（入出力契約を固定する）。

    ``(input_ids, attention_mask, starts, ends, cand_ids, cand_mask) ->
    (err_logits, cand_logits)`` をそのまま :class:`SurfaceRefiner` に委譲する。
    """

    def __init__(self, refiner: SurfaceRefiner):
        super().__init__()
        self.refiner = refiner

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.refiner(input_ids, attention_mask, starts, ends, cand_ids, cand_mask)


def resolve_model_name(arch: str, model_name: str = "") -> str:
    """``arch`` に対応する HF モデル名を決める。

    ``modernbert-30m`` / ``modernbert-70m`` は ``--model-name`` 省略時にそれぞれ
    ``sbintuitions/modernbert-ja-30m`` / ``-70m`` を自動で選ぶ（char-BERT の既定名が
    紛れ込むと 102400 語彙の ModernBERT に 7027 語彙の重みを読もうとして落ちる）。
    """
    if arch in MODERNBERT_ARCHS:
        if not model_name or model_name == PRETRAINED_NAME:
            return MODERNBERT_ARCHS[arch]
        return model_name
    return model_name or PRETRAINED_NAME


def build_surface_refiner(
    arch: str,
    vocab_size: int = 7027,
    model_name: str = PRETRAINED_NAME,
    dropout: float = 0.1,
    init_gamma: float = 1.0,
    layer_select: str = "first",
    max_cand_len: int = MAX_CAND_LEN,
    span_dropout: float = 0.0,
    cand_emb_norm: bool = False,
    mask_token_id: Optional[int] = None,
) -> SurfaceRefiner:
    """``arch`` からモデルを構築する。

    - ``teacher-12l``: 事前学習済み 12 層 char-BERT をそのまま使う（精度上限）
    - ``pretrained-1l`` / ``pretrained-2l`` / ``pretrained-4l``: 事前学習済みの N 層を切り出した生徒
    - ``student-4l-384`` / ``student-6l-384``: 384 次元の軽量生徒（SVD 初期化＋蒸留向け）
    - ``modernbert-30m`` / ``modernbert-70m``: ModernBERT-ja（サブワード語彙 102400）
    - ``scratch-tiny``: ローカル CPU テスト・スモーク用のランダム初期化 BERT

    ``mask_token_id`` は Mask-Predict の ``<mask>`` id。省略時は ModernBERT-ja なら
    ``5``（``<mask>``）、char-BERT なら ``4``（``[MASK]``）を使う。
    """
    if arch == "scratch-tiny":
        from transformers import BertConfig, BertModel

        cfg = BertConfig(
            vocab_size=vocab_size,
            type_vocab_size=1,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            **SCRATCH_TINY_CFG,
        )
        encoder = BertModel(cfg)
    elif arch in REFINER_SMALL_ARCHS:
        from transformers import BertConfig, BertModel

        cfg = BertConfig(
            vocab_size=vocab_size,
            type_vocab_size=1,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            **REFINER_SMALL_ARCHS[arch],
        )
        encoder = BertModel(cfg)
    elif arch in REFINER_PRETRAINED_LAYERS or arch in ("teacher-12l", "pretrained"):
        encoder = build_encoder("pretrained", vocab_size, model_name)
        if arch in REFINER_PRETRAINED_LAYERS:
            total = len(encoder.encoder.layer)
            keep = student_layer_indices(
                REFINER_PRETRAINED_LAYERS[arch], total, layer_select
            )
            select_encoder_layers(encoder, keep)
    elif arch in MODERNBERT_ARCHS:
        from transformers import AutoModel

        # ModernBERT は SDPA/flash を選ぶと ONNX に書き出せないので eager 固定にする
        encoder = AutoModel.from_pretrained(
            resolve_model_name(arch, model_name), attn_implementation="eager"
        )
    else:
        raise ValueError(
            f"未対応の arch={arch!r} です"
        )
    hidden = int(encoder.config.hidden_size)
    if mask_token_id is None:
        mask_token_id = 5 if arch in MODERNBERT_ARCHS else 4
    return SurfaceRefiner(
        encoder,
        hidden,
        dropout=dropout,
        init_gamma=init_gamma,
        max_cand_len=max_cand_len,
        span_dropout=span_dropout,
        mask_token_id=mask_token_id,
        cand_emb_norm=cand_emb_norm,
    )


# 層リストの接頭辞。BERT 系（``BertModel``）と ModernBERT（``ModernBertModel``）で異なる
_LAYER_PREFIXES = ("encoder.encoder.layer.", "encoder.layers.")


def _layer_prefix(state_dict: Mapping[str, Any]) -> str:
    """``state_dict`` のキー並びから層リストの接頭辞を決める（BERT 系 / ModernBERT 系）。"""
    for p in _LAYER_PREFIXES:
        if any(k.startswith(p) for k in state_dict):
            return p
    return _LAYER_PREFIXES[0]


def encoder_layers(encoder: nn.Module) -> nn.ModuleList:
    """エンコーダの層リストを返す（BERT 系は ``encoder.layer``、ModernBERT は ``layers``）。"""
    layers = getattr(encoder, "layers", None)
    if isinstance(layers, nn.ModuleList):
        return layers
    inner = getattr(encoder, "encoder", None)
    if inner is not None and isinstance(getattr(inner, "layer", None), nn.ModuleList):
        return inner.layer
    raise ValueError(f"層リストが見つかりません: {type(encoder).__name__}")


def _encoder_layer_count(state_dict: Mapping[str, Any]) -> int:
    prefix = _layer_prefix(state_dict)
    idx = set()
    for k in state_dict:
        if k.startswith(prefix):
            idx.add(int(k[len(prefix) :].split(".", 1)[0]))
    return (max(idx) + 1) if idx else 0


def apply_teacher_init(
    student: SurfaceRefiner,
    teacher_state_dict: Union[Mapping[str, Any], str],
    layer_select: str = "first",
) -> Dict[str, int]:
    """教師チェックポイントから埋め込み・指定層・ヘッドを安全に転写する。

    次元が一致するパラメータだけをコピーする（``hidden`` が違う教師・生徒の
    組み合わせでも壊れない）。転写対象は

    - ``encoder.embeddings.*``（文字埋め込みほか）
    - ``encoder.encoder.layer.{src}.* -> encoder.encoder.layer.{dst}.*``
      （``layer_select="first"`` なら連続層 ``[0..N-1]``、``"even"`` なら等間隔）
    - ``err_head.*`` / ``cand_proj.*`` / ``cand_norm.*`` / ``cand_head.*`` /
      ``cand_pos_emb.*`` / ``cand_pos_gate.*`` / ``log_gamma_cand``

    Args:
        student: 初期化対象のモデル（in-place 更新）
        teacher_state_dict: 教師の ``state_dict``（``.pt`` パスも受け付ける）
        layer_select: ``"first"``（先頭 N 層）または ``"even"``（等間隔）

    Returns:
        コピーしたパラメータ数の内訳 ``{"embeddings": n, "layers": n, "heads": n}``
    """
    if isinstance(teacher_state_dict, str):
        ck = torch.load(teacher_state_dict, map_location="cpu", weights_only=False)
        t_state: Mapping[str, Any] = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    else:
        ck = None
        t_state = teacher_state_dict

    s_state = student.state_dict()
    new_state = dict(s_state)
    copied = {"embeddings": 0, "layers": 0, "heads": 0}

    emb_prefix = "encoder.embeddings."
    for k, v in s_state.items():
        if not k.startswith(emb_prefix):
            continue
        if k in t_state and tuple(t_state[k].shape) == tuple(v.shape):
            new_state[k] = t_state[k].clone()
            copied["embeddings"] += 1

    n_src = _encoder_layer_count(t_state)
    n_dst = len(encoder_layers(student.encoder))
    if n_src > 0 and n_dst > 0:
        keep = student_layer_indices(n_dst, n_src, layer_select)
        # 教師と生徒で層の接頭辞が違っても（BERT 系 <-> ModernBERT）対応づくようにする
        src_prefix = _layer_prefix(t_state)
        dst_prefix = _layer_prefix(s_state)
        for dst_i, src_i in enumerate(keep):
            dst_base = f"{dst_prefix}{dst_i}."
            src_base = f"{src_prefix}{src_i}."
            for k, v in s_state.items():
                if not k.startswith(dst_base):
                    continue
                tk = src_base + k[len(dst_base) :]
                if tk in t_state and tuple(t_state[tk].shape) == tuple(v.shape):
                    new_state[k] = t_state[tk].clone()
                    copied["layers"] += 1

    head_prefixes = (
        "err_head.",
        "cand_proj.",
        "cand_norm.",
        "cand_head.",
        "cand_pos_emb.",
        "cand_pos_gate.",
        "cand_emb_norm.",
    )
    for k, v in s_state.items():
        if not (k.startswith(head_prefixes) or k == "log_gamma_cand"):
            continue
        if k in t_state and tuple(t_state[k].shape) == tuple(v.shape):
            new_state[k] = t_state[k].clone()
            copied["heads"] += 1

    student.load_state_dict(new_state)
    if ck is not None:
        del ck
    return copied


# ---------------------------------------------------------------------------
# 損失・指標（学習・評価で共用する純関数）
# ---------------------------------------------------------------------------


def apply_cand_mask(cand_logits: torch.Tensor, valid_cand_mask: torch.Tensor) -> torch.Tensor:
    """無効候補スロットを ``-1e4`` でべき等に潰す（bool の Where は使わない）。"""
    m = valid_cand_mask.to(cand_logits.dtype)
    return cand_logits * m + (1.0 - m) * INVALID_LOGIT


def fuse_scores_np(
    s1_scores: np.ndarray,
    cand_logits: np.ndarray,
    valid_cand_mask: np.ndarray,
    gamma_cand: float = 1.0,
) -> np.ndarray:
    """``s1_scores + gamma_cand * cand_logits`` を numpy で計算し無効候補をべき等に潰す。

    ``(W, K)`` / ``(B, W, K)`` のどちらでも動く（評価・学習の dev 指標で共用）。
    """
    fused = np.asarray(s1_scores, dtype=np.float32) + float(gamma_cand) * np.asarray(
        cand_logits, dtype=np.float32
    )
    valid = np.asarray(valid_cand_mask, dtype=np.float32)
    return fused * valid + (1.0 - valid) * INVALID_LOGIT


def refiner_losses(
    err_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    err_pos_weight: float = 3.0,
    gamma_cand: Union[float, torch.Tensor] = 1.0,
    cand_raw_weight: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """基本損失（``L_err`` / ``L_cand_fused`` / ``L_cand_raw``）を計算する。

    - ``L_err``: 有効スパンの ``BCEWithLogitsLoss(pos_weight=err_pos_weight)``
    - ``L_cand_fused``: ``s1_scores + gamma_cand * cand_logits`` 上の ``CrossEntropyLoss``
      （無効候補は ``-1e4`` マスク、``supervise_cand`` スパンのみ）
    - ``L_cand_raw``: ``cand_logits`` 単体の ``CrossEntropyLoss``（重み ``cand_raw_weight``）
    """
    err_labels = batch["err_labels"]
    err_weight = batch["err_weight"]
    bce = F.binary_cross_entropy_with_logits(
        err_logits,
        err_labels,
        reduction="none",
        pos_weight=torch.tensor(max(err_pos_weight, 1e-6), device=err_logits.device),
    )
    err_denom = err_weight.sum().clamp(min=1.0)
    loss_err = (bce * err_weight).sum() / err_denom

    valid = batch["valid_cand_mask"].to(cand_logits.dtype)
    cand_weight = batch["cand_weight"]
    labels = batch["cand_labels"].clamp(min=0)
    masked = apply_cand_mask(cand_logits, batch["valid_cand_mask"])
    # gamma_cand は学習可能スカラー（Tensor を渡すと勾配が log_gamma_cand まで流れる）
    gamma = (
        gamma_cand.to(cand_logits.dtype)
        if isinstance(gamma_cand, torch.Tensor)
        else float(gamma_cand)
    )
    fused = batch["s1_scores"].to(cand_logits.dtype) + gamma * masked
    fused = apply_cand_mask(fused, batch["valid_cand_mask"])

    ce_fused = F.cross_entropy(fused.reshape(-1, fused.shape[-1]), labels.reshape(-1), reduction="none")
    ce_fused = ce_fused.view_as(cand_weight)
    loss_fused = (ce_fused * cand_weight).sum() / cand_weight.sum().clamp(min=1.0)

    ce_raw = F.cross_entropy(masked.reshape(-1, masked.shape[-1]), labels.reshape(-1), reduction="none")
    ce_raw = ce_raw.view_as(cand_weight)
    loss_raw = (ce_raw * cand_weight).sum() / cand_weight.sum().clamp(min=1.0)

    total = loss_err + loss_fused + float(cand_raw_weight) * loss_raw
    return {
        "total": total,
        "err": loss_err,
        "cand_fused": loss_fused,
        "cand_raw": loss_raw,
    }


def _rankdata(x: np.ndarray) -> np.ndarray:
    """同順位を平均順位にした 1 始まりの順位（numpy のみ・scipy 不要）。"""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """スパン単位の AUROC（同順位は平均順位で補正）。片クラスしか無ければ nan。"""
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0:
        return float("nan")
    n_pos = float((y > 0.5).sum())
    n_neg = float(len(y) - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")
    ranks = _rankdata(s)
    auc = (ranks[y > 0.5].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(auc)


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """スパン単位の AP（average precision, 階段近似）。"""
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0:
        return float("nan")
    n_pos = float((y > 0.5).sum())
    if n_pos <= 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    ks = np.arange(1, len(y) + 1, dtype=np.float64)
    precision = tp / ks
    ap = float((precision * y).sum() / n_pos)
    return ap


def prf_at_threshold(
    labels: Sequence[int], probs: Sequence[float], tau: float
) -> Dict[str, float]:
    """``p_err >= tau`` を陽性とした Precision / Recall / F1 とハイライト率。"""
    y = np.asarray(labels, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if y.size == 0:
        return {"tau": tau, "precision": 0.0, "recall": 0.0, "f1": 0.0, "highlight_rate": 0.0}
    pred = p >= tau
    tp = float(((pred) & (y > 0.5)).sum())
    fp = float(((pred) & (y <= 0.5)).sum())
    fn = float((~pred & (y > 0.5)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "tau": float(tau),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "highlight_rate": round(float(pred.mean()), 4),
    }
