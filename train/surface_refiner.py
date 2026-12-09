"""Phase 2: `B=1` 非自己回帰・表記ベース Refiner BERT（SurfaceRefiner）。

1 段目（または Phase 1）のトップ 1 変換結果（漢字まじり表記）を **1 文 1 回（`B=1`）**
通すだけで、次の 2 つを同時に出すモデル。

- 誤り検出ヘッド ``err_logits`` (ELECTRA 型): 各文節が誤変換である確率 ``p_err``
- 局所候補再採点ヘッド ``cand_logits``: 各文節の辞書候補（``<= 8`` 件）の再スコア

入力（1 文字 = 1 トークン）::

    [CLS] 確定済み文脈（末尾最大 32 文字） [SEP] s_0 ... s_{W-1} [SEP]

Phase B（既定はすべて従来挙動）:

- 文途中の ``</s>`` 制御（``mid_no_sep``）と右文脈（``right_ctx``）: 文を
  「左文脈 / 対象 / 右文脈」に分けて入れられるようにする
- 前後文脈 3 分割拡張（``augment_context_slice``）と CMLM 可変マスク
  （``augment_cmlm_masks``・マスク率 15〜80%）
- スパン単位 ReadingSpanEmb（``use_reading_emb``。``read_ids`` / ``read_mask`` を
  追加入力に取る。ONNX は 6 入力 → 8 入力になる）
- 対照マージン損失（``refiner_losses(margin_weight=..., margin=...)``）

Phase C（多分割パス比較。既定はすべて従来挙動）:

- 経路スコア用の ``PathHead``（``use_path_head``）。``[CLS]`` 表現と有効スパン平均を
  結合して経路 1 本につき 1 スカラー ``path_logits`` を出す。最終層はゼロ初期化
  するので、学習ステップ 0 では ``path_logits = 0``（= 従来の融合式と一致）
- 学習可能な融合重み ``log_path_w_cost`` / ``log_path_w_head`` / ``log_path_w_err`` /
  ``log_path_w_cand``（``path_w_*`` プロパティは ``torch.exp``）
- ``forward_with_path`` は ``(err_logits, cand_logits, path_logits)`` の 3 値を返す
  （``forward`` は従来どおり 2 値なので後方互換）
- 経路の融合スコアは :func:`fuse_path_scores` に閉じる（学習・評価で共用）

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
# 文末とみなす文字（``mid_no_sep`` のときに ``[SEP]`` を戻す判定に使う）
SENT_END_CHARS = frozenset("。！？!?…\n」』）】")
# 読み（``span_reads``）の最大トークン数（スパンあたり）
MAX_READ_LEN = 16
# 右文脈（``right_ctx``）の最大トークン数。左文脈と違い **先頭** を残す
REFINER_MAX_RIGHT_CTX = 16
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


def encode_right_ctx(
    vocab: RefinerVocabLike, right_ctx: str, max_right_ctx: int = REFINER_MAX_RIGHT_CTX
) -> List[int]:
    """右文脈を **先頭** ``max_right_ctx`` トークンぶんだけ符号化する。

    左文脈（``encode_ctx``）は末尾を残すが、右文脈は文の続きなので先頭を残す。
    サブワード語彙では端切れを避けるため、文字側で多めに切ってからトークンで切り直す。
    """
    if not right_ctx or max_right_ctx <= 0:
        return []
    if getattr(vocab, "is_subword", False):
        head = right_ctx[: max(2 * max_right_ctx, max_right_ctx)]
        return list(vocab.encode(head)[:max_right_ctx])
    return list(vocab.encode(right_ctx)[:max_right_ctx])


def encode_refiner_input(
    vocab: RefinerVocabLike,
    ctx: str,
    seg_surfaces: Sequence[str],
    mask_span_idx: Optional[int] = None,
    max_ctx: int = REFINER_MAX_CTX,
    *,
    mask_spans: Optional[Sequence[int]] = None,
    right_ctx: str = "",
    max_right_ctx: int = REFINER_MAX_RIGHT_CTX,
    mid_no_sep: bool = False,
) -> Tuple[List[int], List[int], List[int]]:
    """1 文の入力を組み立て ``(input_ids, starts, ends)`` を返す。

    ``[CLS] ctx[-max_ctx:] [SEP] s_0 ... s_{W-1} [SEP]`` を作る。
    ``mask_span_idx`` を指定すると、その文節だけを **単一の ``[MASK]`` トークン
    （長さ 1）** に置換し、以降の ``starts`` / ``ends`` をシフトする。

    ``[MASK]`` を長さ 1 に統一するのは、誤表記の文字長（例: ``同機`` 2 文字 vs
    ``動機`` 2 文字など）がリークするのを防ぐため（設計書 §2.3）。

    Phase B の拡張（すべて既定値は従来挙動）:

    - ``mask_spans``: 複数文節をまとめて ``[MASK]`` 化する（CMLM ビュー）。
      指定時は ``mask_span_idx`` より優先する。``starts`` / ``ends`` は常に
      対象スパン列（マスクした文節も長さ 1 の区間として）を指す。
    - ``right_ctx``: 表記列の後ろに置く右文脈（文の続き）。先頭 ``max_right_ctx``
      トークンだけを使う。
    - ``mid_no_sep``: 文途中の左文脈のとき ``[SEP]`` を挟まず直結する
      （``</s>`` を文途中に置かず、事前学習の BOS/EOS の使い方に寄せる）。
      左文脈が空、または左文脈が文末文字で終わる場合は ``[SEP]`` を残す。
      右文脈側も同じ規則で ``[SEP]`` を挟むか決める。

    Returns:
        ``input_ids``: 長さ ``L`` の id 列。``starts`` / ``ends``: 各文節の
        半開区間 ``[starts[w], ends[w])``（``1 <= starts[w] < ends[w] <= L-1``）。
    """
    # マスク対象の文節集合（``mask_spans`` があればそちらを優先する）
    if mask_spans is not None:
        mask_set = {int(w) for w in mask_spans}
    elif mask_span_idx is not None:
        mask_set = {int(mask_span_idx)}
    else:
        mask_set = set()

    # char 語彙は末尾 max_ctx 文字、サブワード語彙は末尾 max_ctx トークンに切り詰める
    left_ids = vocab.encode_ctx(ctx, max_ctx) if ctx else []
    seq: List[int] = [vocab.cls] + list(left_ids)
    left_tail = ctx.rstrip()
    left_is_sent_end = bool(left_tail) and left_tail[-1] in SENT_END_CHARS
    if (not mid_no_sep) or (not left_ids) or left_is_sent_end:
        seq.append(vocab.sep)

    starts: List[int] = []
    ends: List[int] = []
    for w, surf in enumerate(seg_surfaces):
        starts.append(len(seq))
        if w in mask_set:
            seq.append(vocab.mask)
        else:
            ids = vocab.encode(surf or "")
            if not ids:
                # 空表記（辞書外の空候補など）でも位置を必ず 1 トークン以上確保する
                ids = [vocab.unk]
            seq.extend(ids)
        ends.append(len(seq))

    if right_ctx:
        right_ids = encode_right_ctx(vocab, right_ctx, max_right_ctx)
        right_head = right_ctx.lstrip()
        if (not mid_no_sep) or (bool(right_head) and right_head[0] in SENT_END_CHARS):
            seq.append(vocab.sep)
        seq.extend(right_ids)
    seq.append(vocab.sep)
    return seq, starts, ends


def encode_span_reads(
    vocab: RefinerVocabLike,
    span_reads: Optional[Sequence[str]],
    max_read_len: int = MAX_READ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """各文節の読みを ``(read_ids (W, R), read_mask (W, R))`` にする。

    ``span_reads`` が ``None`` のときは ``W=0`` の空配列を返す（読み埋め込みを
    使わないサンプル）。``""`` の要素はパディング扱い（マスク 0）にする。
    """
    R = int(max_read_len)
    if span_reads is None:
        return (
            np.zeros((0, R), dtype=np.int64),
            np.zeros((0, R), dtype=np.int64),
        )
    W = len(span_reads)
    read_ids = np.zeros((W, R), dtype=np.int64)
    read_mask = np.zeros((W, R), dtype=np.int64)
    for w, read in enumerate(span_reads):
        ids = list(vocab.encode(read or ""))[:R]
        if not ids:
            continue
        read_ids[w, : len(ids)] = ids
        read_mask[w, : len(ids)] = 1
    return read_ids, read_mask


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
    # Phase B: 文節ごとの読み（読み埋め込み用・``max_read_len`` で切る）
    span_reads: Optional[List[str]] = None
    # Phase B: 右文脈（表記列の後ろに続く文。先頭 ``max_right_ctx`` トークンを使う）
    right_ctx: str = ""
    # Phase B: CMLM ビューでまとめて ``[MASK]`` 化する文節 index（``mask_span`` より優先）
    mask_spans: Optional[List[int]] = None

    @property
    def num_spans(self) -> int:
        return len(self.surfaces)

    @property
    def mask_span_indices(self) -> List[int]:
        """実際に ``[MASK]`` 化する文節 index の列（``mask_spans`` 優先・後方互換）。"""
        if self.mask_spans:
            return [int(w) for w in self.mask_spans]
        if self.mask_span is not None:
            return [int(self.mask_span)]
        return []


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
    span_reads: List[str] = []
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
        # 読み（CMLM / 読み埋め込み用）。無いレコードでも空文字で埋めて W を揃える
        span_reads.append(str(seg.get("read", "") or ""))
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
        span_reads=span_reads,
    )


def encode_sample(
    vocab: RefinerVocabLike,
    sample: RefinerSample,
    *,
    max_ctx: int = REFINER_MAX_CTX,
    max_k: int = MAX_K,
    max_cand_len: int = MAX_CAND_LEN,
    right_ctx: Optional[str] = None,
    max_right_ctx: int = REFINER_MAX_RIGHT_CTX,
    mid_no_sep: bool = False,
    max_read_len: int = MAX_READ_LEN,
) -> Dict[str, np.ndarray]:
    """1 文分のサンプルをテンソル化前の dict にする（``(W, ...)`` 形状）。

    ``right_ctx`` を省略すると ``sample.right_ctx`` を使う（``""`` なら右文脈なし）。
    ``read_ids`` / ``read_mask`` は ``sample.span_reads`` から作り、
    ``span_reads`` が ``None`` のときは ``(0, max_read_len)`` の空配列になる。
    """
    input_ids, starts, ends = encode_refiner_input(
        vocab,
        sample.ctx,
        sample.surfaces,
        mask_span_idx=sample.mask_span,
        max_ctx=max_ctx,
        mask_spans=sample.mask_spans,
        right_ctx=sample.right_ctx if right_ctx is None else right_ctx,
        max_right_ctx=max_right_ctx,
        mid_no_sep=mid_no_sep,
    )
    cand_ids, cand_mask, valid = encode_candidates(
        vocab, sample.cands, max_k=max_k, max_cand_len=max_cand_len
    )
    read_ids, read_mask = encode_span_reads(vocab, sample.span_reads, max_read_len=max_read_len)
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
        "read_ids": read_ids,
        "read_mask": read_mask,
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
    right_ctx: Optional[str] = None,
    max_right_ctx: int = REFINER_MAX_RIGHT_CTX,
    mid_no_sep: bool = False,
    max_read_len: int = MAX_READ_LEN,
) -> Dict[str, torch.Tensor]:
    """複数文をパディングして 1 バッチの Tensor dict にする。

    戻り値のキーは :func:`encode_sample` と同じに ``span_mask``（``W`` 方向の有効
    マスク）を加えたもの。``starts`` / ``ends`` のパディングは 0 で埋めるが、
    ``span_mask`` で損失・指標から除外するので値そのものは使われない。
    ``read_ids`` / ``read_mask`` は ``(B, W, max_read_len)`` で 0 埋めする。
    """
    encoded = [
        encode_sample(
            vocab,
            s,
            max_ctx=max_ctx,
            max_k=max_k,
            max_cand_len=max_cand_len,
            right_ctx=right_ctx,
            max_right_ctx=max_right_ctx,
            mid_no_sep=mid_no_sep,
            max_read_len=max_read_len,
        )
        for s in samples
    ]
    B = len(encoded)
    L = max((len(e["input_ids"]) for e in encoded), default=1)
    W = max((len(e["starts"]) for e in encoded), default=1)
    R = int(max_read_len)

    input_ids = np.full((B, L), vocab.pad, dtype=np.int64)
    attention_mask = np.zeros((B, L), dtype=np.int64)
    starts = np.zeros((B, W), dtype=np.int64)
    ends = np.zeros((B, W), dtype=np.int64)
    cand_ids = np.full((B, W, max_k, max_cand_len), vocab.pad, dtype=np.int64)
    cand_mask = np.zeros((B, W, max_k, max_cand_len), dtype=np.int64)
    valid = np.zeros((B, W, max_k), dtype=np.int64)
    read_ids = np.zeros((B, W, R), dtype=np.int64)
    read_mask = np.zeros((B, W, R), dtype=np.int64)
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
        nr = min(len(e["read_ids"]), W, R)
        if nr:
            read_ids[b, :nr, :] = e["read_ids"][:nr]
            read_mask[b, :nr, :] = e["read_mask"][:nr]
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
        "read_ids": t(read_ids),
        "read_mask": t(read_mask),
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


def gold_surface(sample: RefinerSample, w: int) -> str:
    """文節 ``w`` の正解表記（``gold_idx`` が無効なら現在の表記）を返す。"""
    g = int(sample.gold_idx[w]) if w < len(sample.gold_idx) else -1
    if 0 <= g < len(sample.cands[w]):
        return sample.cands[w][g]
    return sample.surfaces[w]


def augment_context_slice(
    sample: RefinerSample,
    rng: random.Random,
    *,
    p_slice: float = 0.40,
    p_drop_left: float = 0.25,
    p_keep_right: float = 0.25,
    min_spans: int = 4,
) -> bool:
    """文を文節境界で 3 分割し、真ん中だけを対象にした学習ビューを作る（Phase B）。

    長い文をそのまま入れると「左文脈なし・右文脈なし」の形しか学べないので、
    文を ``[0, a)``（左文脈）/ ``[a, b)``（対象）/ ``[b, W)``（右文脈）に切り、
    対象区間だけを 1 サンプルとして扱う。左文脈は正解表記を連結して ``ctx`` の
    末尾に足す（誤り表記を文脈に入れると文脈側から誤りが漏れるため正解を使う）。
    ``p_drop_left`` で左文脈を落とし（文頭）、``p_keep_right`` で右文脈を残す。
    これにより「文頭/文途中 × 右文脈あり/なし」の 4 通りが自然に混ざる。

    対象区間は **複数候補を持つ文節を 1 つ以上含む** ように選ぶ（候補再採点の
    教師が消えると学習信号が無くなるため）。``sample`` は破壊的に更新される。

    Returns:
        適用したら ``True``（``num_spans < min_spans`` や確率で外れたら ``False``）。
    """
    W = sample.num_spans
    if W < max(int(min_spans), 3):
        return False
    if rng.random() >= float(p_slice):
        return False

    # (a, b) の候補列挙（b - a >= 2 かつ複数候補スパンを 1 つ以上含む）
    choices: List[Tuple[int, int]] = []
    for a in range(0, W - 1):
        for b in range(a + 2, W + 1):
            if any(len(valid_cand_indices(sample, w)) >= 2 for w in range(a, b)):
                choices.append((a, b))
    if not choices:
        return False
    a, b = rng.choice(choices)

    # 左文脈は正解表記を連結する（末尾に足す = 直前の文脈になる）
    left_text = "".join(gold_surface(sample, w) for w in range(0, a))
    right_text = "".join(gold_surface(sample, w) for w in range(b, W))

    src_s1 = np.asarray(sample.s1_scores, dtype=np.float32)
    sample.surfaces = list(sample.surfaces[a:b])
    sample.cands = [list(c) for c in sample.cands[a:b]]
    sample.s1_scores = src_s1[a:b].copy()
    sample.pred_idx = list(sample.pred_idx[a:b])
    sample.gold_idx = list(sample.gold_idx[a:b])
    sample.is_err = list(sample.is_err[a:b])
    sample.supervise_err = list(sample.supervise_err[a:b])
    sample.supervise_cand = list(sample.supervise_cand[a:b])
    if sample.span_reads:
        sample.span_reads = [str(x) for x in sample.span_reads[a:b]]
    # 文節 index が変わるのでマスク指定は必ず捨てる
    sample.mask_span = None
    sample.mask_spans = None
    # 読み・正解文は対象区間に合わせる（``span_reads`` が無ければ元のまま残す）
    sample.gold = "".join(gold_surface(sample, w) for w in range(sample.num_spans))
    if sample.span_reads:
        sample.read = "".join(sample.span_reads)

    sample.ctx = (sample.ctx or "") + left_text
    if rng.random() < float(p_drop_left):
        sample.ctx = ""
    sample.right_ctx = right_text if rng.random() < float(p_keep_right) else ""
    return True


def augment_cmlm_masks(
    sample: RefinerSample,
    rng: random.Random,
    *,
    p_cmlm: float = 0.60,
    min_ratio: float = 0.15,
    max_ratio: float = 0.80,
    max_k: int = MAX_K,
) -> List[int]:
    """CMLM ビュー（可変マスク率 15〜80%）を適用し、マスクした文節 index を返す。

    複数候補を持つ文節群から ``Uniform(min_ratio, max_ratio)`` の割合をランダムに
    選んで ``sample.mask_spans`` に設定し、選ばれた文節は ``supervise_err = False``
    にする（``[MASK]`` は推論時の問い合わせトークンなので真偽ラベルを持たない）。
    ``span_dropout >= 1.0`` の :meth:`SurfaceRefiner.forward` は ``<mask>`` を含む
    スパンの ``h_mask`` だけを残すので、複数マスクでも問い合わせ表現がそのまま
    使われる（``cand_loss`` だけを計算させる）。

    Returns:
        マスクした文節 index（昇順）。適用しなかった場合は ``[]``。
    """
    multi = [
        w for w in range(sample.num_spans) if len(valid_cand_indices(sample, w, max_k)) >= 2
    ]
    if not multi:
        return []
    if rng.random() >= float(p_cmlm):
        return []
    ratio = rng.uniform(float(min_ratio), float(max_ratio))
    k = int(round(ratio * len(multi)))
    k = max(1, min(len(multi), k))
    chosen = sorted(rng.sample(multi, k))
    sample.mask_spans = chosen
    sample.mask_span = None
    for w in chosen:
        sample.supervise_err[w] = False
    return chosen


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
        use_reading_emb: bool = False,
        max_read_len: int = MAX_READ_LEN,
        use_path_head: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.emb = encoder.get_input_embeddings()
        self.hidden = int(hidden)
        self.max_cand_len = int(max_cand_len)
        self.span_dropout = float(span_dropout)
        # Mask-Predict の問い合わせトークン id（span_dropout=1.0 のとき h_mask を残す判定に使う）
        self.mask_token_id = int(mask_token_id)
        # 読み埋め込み（スパン単位 ReadingSpanEmb）を使うか。False ならパラメータを作らない
        # ので、既存チェックポイントの state_dict と完全に互換のまま。
        self.use_reading_emb = bool(use_reading_emb)
        self.max_read_len = int(max_read_len)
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

        # (3) スパン単位 ReadingSpanEmb: 読み（かな）の埋め込みをプーリングして
        # h_ctx に加算する。位置埋め込み・ゲート・射影はすべてゼロ初期化するので、
        # 学習開始直後の出力はベースラインと厳密に一致する（後方互換）。
        if self.use_reading_emb:
            self.read_pos_emb = nn.Embedding(self.max_read_len, self.hidden)
            nn.init.zeros_(self.read_pos_emb.weight)
            self.read_pos_gate = nn.Embedding(self.max_read_len, 1)
            nn.init.zeros_(self.read_pos_gate.weight)
            self.read_proj = nn.Linear(self.hidden, self.hidden)
            nn.init.zeros_(self.read_proj.weight)
            nn.init.zeros_(self.read_proj.bias)

        # (4) 経路スコアヘッド（Phase C）: [CLS] 表現と有効スパン平均から経路 1 本の
        # 良し悪しを 1 スカラーで出す。``use_path_head=False``（既定）ならパラメータを
        # 作らないので、既存チェックポイントの state_dict と完全に互換のまま。
        self.use_path_head = bool(use_path_head)
        if self.use_path_head:
            self.path_head = nn.Sequential(
                nn.Linear(2 * self.hidden, self.hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden, 1),
            )
            # 最終層をゼロ初期化するので、学習ステップ 0 では path_logits = 0 になる
            # （= 従来の Cost-Fused 融合式と厳密に一致し、そこから差分だけを学ぶ）。
            nn.init.zeros_(self.path_head[3].weight)
            nn.init.zeros_(self.path_head[3].bias)
            # 融合重みは log 空間で持ち、exp で正値にする（初期値 cost=1.0 / head=1.0 /
            # err=0.5 / cand=0.5。『経路スコアの形』を学習で微調整できるようにする）。
            self.log_path_w_cost = nn.Parameter(
                torch.tensor(float(np.log(1.0)), dtype=torch.float32)
            )
            self.log_path_w_head = nn.Parameter(
                torch.tensor(float(np.log(1.0)), dtype=torch.float32)
            )
            self.log_path_w_err = nn.Parameter(
                torch.tensor(float(np.log(0.5)), dtype=torch.float32)
            )
            self.log_path_w_cand = nn.Parameter(
                torch.tensor(float(np.log(0.5)), dtype=torch.float32)
            )

    @property
    def gamma_cand(self) -> torch.Tensor:
        return torch.exp(self.log_gamma_cand)

    # -- 経路融合重み（``use_path_head=True`` のときだけ実体がある） -----------

    @property
    def path_w_cost(self) -> torch.Tensor:
        """``base_cost`` 項の重み（``exp(log_path_w_cost)``、初期値 1.0）。"""
        return torch.exp(self.log_path_w_cost)

    @property
    def path_w_head(self) -> torch.Tensor:
        """``path_logits`` 項の重み（初期値 1.0）。"""
        return torch.exp(self.log_path_w_head)

    @property
    def path_w_err(self) -> torch.Tensor:
        """スパン誤り確率項の重み（初期値 0.5）。"""
        return torch.exp(self.log_path_w_err)

    @property
    def path_w_cand(self) -> torch.Tensor:
        """スパン候補対数確率項の重み（初期値 0.5）。"""
        return torch.exp(self.log_path_w_cand)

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

    def read_embed(self, read_ids: torch.Tensor, read_mask: torch.Tensor) -> torch.Tensor:
        """``(B, W, R)`` の読み id からスパン単位の読み埋め込み ``(B, W, D)`` を作る。

        ``cand_embed`` と同じく位置埋め込みと位置重み（``sigmoid``）で非可換に
        プーリングする（``しゅうこう`` と ``こうしゅう`` を区別する）。
        ``cand_emb_norm`` が有効なら同じ LayerNorm を通し、``h_ctx`` とスケールを揃える。
        パディング位置だけのスパンはマスク和が 0 になるので ``clamp(min=1.0)`` で
        ゼロベクトルになる（``read_proj`` はゼロ初期化なので出力に影響しない）。
        """
        re = self.emb(read_ids)
        m = read_mask.unsqueeze(-1).to(re.dtype)
        R = read_ids.shape[-1]
        pos = torch.arange(R, device=read_ids.device)
        re = re + self.read_pos_emb(pos).to(re.dtype)
        w = torch.sigmoid(self.read_pos_gate(pos).to(re.dtype)).view(
            *([1] * (re.dim() - 2)), R, 1
        )
        m = m * w
        pooled = (re * m).sum(-2) / m.sum(-2).clamp(min=1.0)
        if self.cand_emb_norm is not None:
            return self.cand_emb_norm(pooled)
        return pooled

    # -- forward ------------------------------------------------------------

    def _encode_and_score(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        read_ids: Optional[torch.Tensor] = None,
        read_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(err_logits, cand_logits, hidden)`` を返す（forward 系の共通本体）。

        ``hidden`` を返すのは Phase C の ``forward_with_path`` が ``[CLS]`` 表現と
        有効スパン平均を使うため。``forward`` は 2 値だけ返して後方互換を保つ。
        """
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
        h_ctx = F.gelu(self.cand_proj(torch.cat([h_left, h_right, h_span_ctx], dim=-1)))
        # スパン単位の読み埋め込みを加算してから LayerNorm する（read_proj はゼロ初期化）
        if self.use_reading_emb and read_ids is not None and read_mask is not None:
            h_ctx = h_ctx + self.read_proj(self.read_embed(read_ids, read_mask))
        h_ctx = self.cand_norm(h_ctx)  # (B, W, D)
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
        return err_logits, cand_logits, hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        read_ids: Optional[torch.Tensor] = None,
        read_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(err_logits (B, W), cand_logits (B, W, K))`` を返す。

        ``use_reading_emb=True`` のときだけ ``read_ids`` / ``read_mask``
        （``(B, W, R)``）を使う。``None`` を渡した場合は読み埋め込みを足さない
        （学習の無効化や後方互換のための逃げ道）。

        戻り値は従来どおり 2 値に固定する（既存の学習・評価・ONNX 書き出しの
        契約を壊さないため）。経路スコアも要るときは ``forward_with_path`` を使う。
        """
        err_logits, cand_logits, _hidden = self._encode_and_score(
            input_ids, attention_mask, starts, ends, cand_ids, cand_mask, read_ids, read_mask
        )
        return err_logits, cand_logits

    def forward_with_path(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        read_ids: Optional[torch.Tensor] = None,
        read_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(err_logits (B, W), cand_logits (B, W, K), path_logits (B,))`` を返す。

        ``path_logits`` は経路 1 本（= 1 サンプル）の良し悪しを表す 1 スカラー。

        - 有効スパン（``cand_mask`` に 1 文字でも入っているスパン）だけで
          ``h_span`` を平均し、``[CLS]`` 表現 ``hidden[:, 0, :]`` と結合して
          ``path_head`` に通す。パディングスパンは平均に入らないので、
          バッチ内の他サンプルのスパン数に汚染されない
        - ``use_path_head=False`` のモデルでは ``zeros((B,))`` を返す（呼び出し側を
          分岐させないための互換パス）

        opset 17 の制約に合わせ、bool の ``Where`` は使わず比較結果を
        ``.to(dtype)`` した積和だけで書く。
        """
        err_logits, cand_logits, hidden = self._encode_and_score(
            input_ids, attention_mask, starts, ends, cand_ids, cand_mask, read_ids, read_mask
        )
        if not self.use_path_head:
            return err_logits, cand_logits, hidden.new_zeros((hidden.shape[0],))

        # 有効スパン判定（bool の Where を使わないので float マスクの積和で平均する）
        span_valid = (cand_mask.sum(dim=(-1, -2)) > 0).to(hidden.dtype)  # (B, W)
        h_span = self.pool_spans(hidden, starts, ends)  # (B, W, D)
        denom = span_valid.sum(dim=-1).clamp(min=1.0).unsqueeze(-1)  # (B, 1)
        h_mean = (h_span * span_valid.unsqueeze(-1)).sum(dim=1) / denom  # (B, D)
        h_cls = hidden[:, 0, :]  # (B, D)
        path_logits = self.path_head(torch.cat([h_cls, h_mean], dim=-1)).squeeze(-1)  # (B,)
        return err_logits, cand_logits, path_logits


class InferenceRefiner(nn.Module):
    """ONNX 書き出し用の薄いラッパー（入出力契約を固定する）。

    ``(input_ids, attention_mask, starts, ends, cand_ids, cand_mask) ->
    (err_logits, cand_logits)`` をそのまま :class:`SurfaceRefiner` に委譲する。

    ``use_reading_emb=True`` のモデルでは末尾に ``read_ids`` / ``read_mask`` を
    足した 8 引数で呼ぶ（:class:`InferenceRefinerWithRead` と同じ）。既定は
    ラッパー先の ``refiner.use_reading_emb`` に従うので、従来どおり
    ``InferenceRefiner(model)`` の 6 引数のままで後方互換。

    ``use_path_head=True`` のモデル（Phase C）では ``path_logits`` を足した
    **3 出力**を返す。2 出力の既存モデルはそのまま 2 出力なので、既存の
    書き出し・テストの契約は変わらない。
    """

    def __init__(self, refiner: SurfaceRefiner, use_reading_emb: Optional[bool] = None):
        super().__init__()
        self.refiner = refiner
        self.use_reading_emb = (
            bool(getattr(refiner, "use_reading_emb", False))
            if use_reading_emb is None
            else bool(use_reading_emb)
        )
        # 経路スコアヘッドの有無（3 出力にするかどうかの判定に使う）
        self.use_path_head = bool(getattr(refiner, "use_path_head", False))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        read_ids: Optional[torch.Tensor] = None,
        read_mask: Optional[torch.Tensor] = None,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        args: Tuple[torch.Tensor, ...] = (
            (input_ids, attention_mask, starts, ends, cand_ids, cand_mask, read_ids, read_mask)
            if self.use_reading_emb
            else (input_ids, attention_mask, starts, ends, cand_ids, cand_mask)
        )
        if self.use_path_head:
            return self.refiner.forward_with_path(*args)  # type: ignore[arg-type]
        return self.refiner(*args)  # type: ignore[arg-type]


class InferenceRefinerWithRead(InferenceRefiner):
    """読み埋め込み付きモデル専用の 8 入力ラッパー（ONNX の入力を固定する）。

    ONNX では入力名と個数を固定したいので、``read_ids`` / ``read_mask`` を
    必須引数として明示する。opset 17 の制約（bool の ``Where`` を使わない）は
    :class:`SurfaceRefiner` 側で守っているので、ここでは素通しするだけ。

    ``use_path_head=True`` のモデルでは :class:`InferenceRefiner` と同じく
    3 出力（``path_logits`` 付き）になる。
    """

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        read_ids: torch.Tensor,
        read_mask: torch.Tensor,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.use_path_head:
            return self.refiner.forward_with_path(
                input_ids,
                attention_mask,
                starts,
                ends,
                cand_ids,
                cand_mask,
                read_ids,
                read_mask,
            )
        return self.refiner(
            input_ids,
            attention_mask,
            starts,
            ends,
            cand_ids,
            cand_mask,
            read_ids,
            read_mask,
        )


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
    use_reading_emb: bool = False,
    max_read_len: int = MAX_READ_LEN,
    use_path_head: bool = False,
) -> SurfaceRefiner:
    """``arch`` からモデルを構築する。

    - ``teacher-12l``: 事前学習済み 12 層 char-BERT をそのまま使う（精度上限）
    - ``pretrained-1l`` / ``pretrained-2l`` / ``pretrained-4l``: 事前学習済みの N 層を切り出した生徒
    - ``student-4l-384`` / ``student-6l-384``: 384 次元の軽量生徒（SVD 初期化＋蒸留向け）
    - ``modernbert-30m`` / ``modernbert-70m``: ModernBERT-ja（サブワード語彙 102400）
    - ``scratch-tiny``: ローカル CPU テスト・スモーク用のランダム初期化 BERT

    ``mask_token_id`` は Mask-Predict の ``<mask>`` id。省略時は ModernBERT-ja なら
    ``5``（``<mask>``）、char-BERT なら ``4``（``[MASK]``）を使う。
    ``use_reading_emb=True`` のときはスパン単位の読み埋め込み（``read_ids`` /
    ``read_mask`` 入力）を持つ。``False``（既定）ならパラメータが増えないので
    既存チェックポイントと完全に互換。
    ``use_path_head=True`` のときは Phase C の経路スコアヘッド（``path_head`` と
    ``log_path_w_*``）を持つ。``False``（既定）ならパラメータが増えない。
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
        use_reading_emb=use_reading_emb,
        max_read_len=max_read_len,
        use_path_head=use_path_head,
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
        "read_pos_emb.",
        "read_pos_gate.",
        "read_proj.",
        "path_head.",
    )
    for k, v in s_state.items():
        if not (
            k.startswith(head_prefixes)
            or k == "log_gamma_cand"
            # Phase C の融合重み（``use_path_head=True`` のときだけ存在する）
            or k.startswith("log_path_w_")
        ):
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


def fuse_path_scores(
    err_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    cand_pred: torch.Tensor,
    valid_cand_mask: torch.Tensor,
    span_mask: torch.Tensor,
    base_cost: torch.Tensor,
    *,
    path_logits: Optional[torch.Tensor] = None,
    w_cost: Union[float, torch.Tensor] = 1.0,
    w_head: Union[float, torch.Tensor] = 1.0,
    w_err: Union[float, torch.Tensor] = 0.5,
    w_cand: Union[float, torch.Tensor] = 0.5,
) -> torch.Tensor:
    """経路の融合スコア ``(P,)`` を計算する（Phase C。学習・評価で共用）。

    ``score[p] = -w_cost * base_cost[p] + w_head * path_logits[p]
                 + w_err * Σ_w log σ(-err_logits[p, w])
                 + w_cand * Σ_w log p(cand_pred[p, w])``

    - ``err`` 項: 経路の全スパンの「誤りでない確率」の対数和（大きいほど良い）
    - ``cand`` 項: 経路が選んだ候補の ``log_softmax(cand_logits)``。
      ``valid_cand_mask`` の有効候補が 2 件以上あるスパンだけを対象にする
      （候補が 1 件しかないスパンは情報量ゼロなので除く）
    - ``span_mask`` でパディングスパンを除外する
    - ``path_logits`` を省略すると経路スコアヘッド項を落とす（2 出力モデル用）

    重みは ``float`` / ``torch.Tensor``（学習可能パラメータ）のどちらでもよい。
    """

    def _w(x: Union[float, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        return x.to(dtype) if isinstance(x, torch.Tensor) else torch.tensor(float(x), dtype=dtype)

    dtype = err_logits.dtype
    sm = span_mask.to(dtype)
    # 誤りでない確率の対数和（学習側の listwise 目的関数と式を 1:1 で一致させる）
    s_err = (F.logsigmoid(-err_logits) * sm).sum(dim=-1)  # (P,)

    logp = F.log_softmax(apply_cand_mask(cand_logits, valid_cand_mask), dim=-1)
    K = logp.shape[-1]
    pred = cand_pred.clamp(min=0, max=max(K - 1, 0)).unsqueeze(-1)
    lp = torch.gather(logp, -1, pred).squeeze(-1)  # (P, W)
    num_valid = valid_cand_mask.to(dtype).sum(dim=-1)  # (P, W)
    cand_w = (num_valid >= 2.0).to(dtype) * sm
    s_cand = (lp * cand_w).sum(dim=-1)  # (P,)

    score = -_w(w_cost, dtype) * base_cost.to(dtype) + _w(w_err, dtype) * s_err
    score = score + _w(w_cand, dtype) * s_cand
    if path_logits is not None:
        score = score + _w(w_head, dtype) * path_logits.to(dtype)
    return score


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
    margin_weight: float = 0.0,
    margin: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """基本損失（``L_err`` / ``L_cand_fused`` / ``L_cand_raw`` / ``L_margin``）を計算する。

    - ``L_err``: 有効スパンの ``BCEWithLogitsLoss(pos_weight=err_pos_weight)``
    - ``L_cand_fused``: ``s1_scores + gamma_cand * cand_logits`` 上の ``CrossEntropyLoss``
      （無効候補は ``-1e4`` マスク、``supervise_cand`` スパンのみ）
    - ``L_cand_raw``: ``cand_logits`` 単体の ``CrossEntropyLoss``（重み ``cand_raw_weight``）
    - ``L_margin``: 対照マージン損失（``margin_weight`` 倍して ``total`` に加算）。
      ``fused`` ロジット上で「正解ロジット − 正解以外の最大（最難負例）ロジット」が
      ``margin`` 以上になるよう ``relu(margin - (z_gold - z_hard_neg))`` を課す。
      有効候補が 2 件以上あり ``cand_weight > 0`` のスパンだけを対象にする。

    戻り値の ``"margin"`` は重みを掛ける前の ``L_margin`` そのもの（ログ用）。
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

    # --- 対照マージン損失（正解 vs 最難負例） ---
    # bool の Where を使わないため、正解位置を one-hot で潰して最大値を取る
    gold_logit = torch.gather(fused, -1, labels.unsqueeze(-1)).squeeze(-1)  # (B, W)
    gold_onehot = torch.zeros_like(fused).scatter_(-1, labels.unsqueeze(-1), 1.0)
    hard_neg = (fused - gold_onehot * 1e4).max(dim=-1).values  # (B, W)
    num_valid = valid.sum(-1)  # (B, W) の有効候補数
    # 正解スロット自体が有効な候補であることも要求する（辞書外の正解を除外）
    gold_valid = torch.gather(valid, -1, labels.unsqueeze(-1)).squeeze(-1)
    m_weight = (
        cand_weight
        * (num_valid >= 2.0).to(cand_weight.dtype)
        * gold_valid.to(cand_weight.dtype)
    )
    hinge = F.relu(float(margin) - (gold_logit - hard_neg))
    loss_margin = (hinge * m_weight).sum() / m_weight.sum().clamp(min=1.0)

    total = (
        loss_err
        + loss_fused
        + float(cand_raw_weight) * loss_raw
        + float(margin_weight) * loss_margin
    )
    return {
        "total": total,
        "err": loss_err,
        "cand_fused": loss_fused,
        "cand_raw": loss_raw,
        "margin": loss_margin,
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
