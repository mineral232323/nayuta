"""Phase 1: Dual-Encoder による文脈付き Stage 1 ラティス採点。

現行 Stage 1（`scorer.onnx`）は「読みスパン × 候補表記」だけを見るため、
文脈が語の選択に効かない。ここでは **文脈側** と **語側** を別エンコーダで
ベクトル化し、その内積だけでラティスの弧を加点/減点する（Dual Encoder）。

絶対ルール
----------
1. **辞書ラティスの保持**: 採点対象は `lattice_v4.build_arcs` / `NdictLexicon` が
   作った弧だけ。ラティス外の自由分割は一切生成しない（`UserDictionary` 注入も
   `by_start` に弧を足すだけ）。
2. **ContextEncoder は 1 文 1 回・内積のみ**: 文脈エンコーダの forward は 1 文に
   つき厳密に 1 回。スパンごとの再実行・候補ごとのクロスアテンションは行わない。
   スパン文脈ベクトルはラティスのユニークな `(s, e)` について**まとめて**取り、
   候補側は静的な `WordEncoder` / `WordEmbeddingTable` の参照で済ませる。

構成
----
* :class:`ContextEncoder` — `[CLS] ctx[-max_ctx:] [SEP] read[:max_read] [SEP]` を
  1 回だけ通し、読み位置の隠れ状態から `v_ctx_local`（局所: 境界の品詞遷移タイミング）
  と `v_ctx_global`（大域: 文全体・話題との整合）を作る。
* :class:`WordEncoder` — `(読み, 表記, 品詞, 事前コスト, 任意の word_id)` から
  `v_word_local` / `v_word_global` を作る。表記と読みは位置感度付きゲート付き
  プーリング（`SpanScorer.cand_embed` と同じ考え方）で、アナグラム（会社/社会）が
  別ベクトルになる。`word_id` は学習時に dropout でき、`word_id=0`（UNK）で
  ユーザー辞書の未知語も表記・読み・品詞・事前コストだけで採点できる。
* :class:`WordEmbeddingTable` — 辞書全エントリの語ベクトルを事前計算する。FP32 と
  対称 INT8（1 エントリ約 128 バイト + スケール）の両対応。未知語は
  `WordEncoder(word_id=0)` にフォールバックする。
* :func:`score_lattice_with_context` / :func:`convert_with_context` —
  `lattice_v4.beam_search(..., extra=extra)` に `-dot_score` を足して探索する。

注意: `uv run python` は CUDA 版 torch を CPU 版で上書きするため使わない。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train import lattice_v4
from train.conv import Arc
from train.scorer import CharVocab

D_LOCAL = 64
D_GLOBAL = 64

#: 辞書・ユーザー辞書に依存しない品詞カテゴリ（0 は UNK）。
POS_UNK = 0
POS_CATEGORIES: Tuple[str, ...] = (
    "UNK",  # 0: 未知語・ユーザー辞書
    "名詞",
    "動詞",
    "形容詞",
    "形状詞",  # 形容動詞
    "副詞",
    "連体詞",
    "接続詞",
    "感動詞",
    "接頭辞",
    "接尾辞",
    "助詞",
    "助動詞",
    "記号",
    "英字",
    "数字",
)
POS_ID: Dict[str, int] = {name: i for i, name in enumerate(POS_CATEGORIES)}


# ---------------------------------------------------------------------------
# 語の入力（読み・表記・品詞・事前コスト・word_id）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WordEntry:
    """語側エンコーダへの 1 エントリ分の入力。"""

    reading: str
    surface: str
    pos_id: int = POS_UNK
    prior_cost: float = 0.0
    word_id: int = 0  # 0 は UNK（未知語・ユーザー辞書）

    @property
    def key(self) -> Tuple[str, str]:
        return (self.reading, self.surface)


class PosIdHelper:
    """表記から品詞カテゴリ id を引く。SudachiPy が無ければ簡易判定に落ちる。

    品詞は語側の「文法的な役割」を表す特徴で、`助詞` の直後・`動詞` の直前など
    局所文脈の予測に効く。SudachiPy の辞書は同梱の core 辞書を使うのでオフラインで動く。
    """

    def __init__(self, use_sudachi: bool = True) -> None:
        self._tokenizer = None
        self._cache: Dict[str, int] = {}
        if use_sudachi:
            try:
                from sudachipy import dictionary

                dic = dictionary.Dictionary()
                # 0.7 系は `create()`、新しい版は `tokenizer()`。
                if hasattr(dic, "tokenizer"):
                    self._tokenizer = dic.tokenizer()
                else:  # pragma: no cover - 古い版向け
                    self._tokenizer = dic.create()
            except Exception:
                self._tokenizer = None

    @staticmethod
    def _heuristic(surface: str) -> int:
        """SudachiPy が使えないときの簡易判定。"""
        if not surface:
            return POS_UNK
        if all(ch.isdigit() or ch in "０１２３４５６７８９" for ch in surface):
            return POS_ID["数字"]
        if all(ch.isascii() and ch.isalnum() for ch in surface):
            return POS_ID["英字"]
        if all(0x4E00 <= ord(ch) <= 0x9FFF or ch in "々〆" for ch in surface):
            return POS_ID["名詞"]
        return POS_UNK

    def id_of(self, surface: str) -> int:
        """1 語の品詞カテゴリ id。判定不能なら 0（UNK）。"""
        if not surface:
            return POS_UNK
        cached = self._cache.get(surface)
        if cached is not None:
            return cached
        if self._tokenizer is None:
            res = self._heuristic(surface)
            self._cache[surface] = res
            return res
        try:
            from sudachipy import SplitMode

            morphemes = self._tokenizer.tokenize(surface, SplitMode.A)
            if not morphemes:
                res = self._heuristic(surface)
                self._cache[surface] = res
                return res
            # 複合語は最後の内容語（助詞などを除いたもの）の品詞を採る。
            picked = morphemes[-1].part_of_speech()[0]
            for m in morphemes:
                if m.part_of_speech()[0] not in ("助詞", "助動詞", "補助記号", "空白"):
                    picked = m.part_of_speech()[0]
                    break
            res = POS_ID.get(picked, self._heuristic(surface))
            self._cache[surface] = res
            return res
        except Exception:
            res = self._heuristic(surface)
            self._cache[surface] = res
            return res

    def ids_of(self, surfaces: Iterable[str]) -> List[int]:
        return [self.id_of(s) for s in surfaces]


def lexicon_entries(
    lex: Any,
    *,
    topk: int = 1,
    pos_helper: Optional[PosIdHelper] = None,
    word_id_map: Optional[Dict[Tuple[str, str], int]] = None,
    limit: int = 0,
) -> List[WordEntry]:
    """`NdictLexicon`（または TSV 辞書）から語エントリ列を作る。

    `lex.entries` は `読み -> [Candidate]`（コスト昇順）。`topk` 本ずつ取り出す。
    `limit > 0` で先頭から件数を制限できる（テスト・段階的な事前計算用）。
    """
    helper = pos_helper or PosIdHelper(use_sudachi=True)
    out: List[WordEntry] = []
    for reading, cands in lex.entries.items():
        for cand in cands[: max(1, int(topk))]:
            key = (reading, cand.surface)
            out.append(
                WordEntry(
                    reading=reading,
                    surface=cand.surface,
                    pos_id=helper.id_of(cand.surface),
                    prior_cost=float(cand.cost),
                    word_id=(word_id_map or {}).get(key, 0),
                )
            )
            if limit and len(out) >= limit:
                return out
    return out


def build_word_id_map(
    entries: Sequence[WordEntry], n_word_ids: int
) -> Dict[Tuple[str, str], int]:
    """出現順に `1..n_word_ids-1` の word_id を振る（0 は UNK 固定）。"""
    if n_word_ids <= 1:
        return {}
    out: Dict[Tuple[str, str], int] = {}
    for i, e in enumerate(entries):
        wid = i + 1
        if wid >= n_word_ids:
            break
        out.setdefault(e.key, wid)
    return out


class WordInputBuilder:
    """`WordEntry` 列を `WordEncoder` の入力テンソルへまとめる。"""

    def __init__(
        self,
        vocab: CharVocab,
        *,
        max_surface_len: int = 16,
        max_reading_len: int = 32,
        n_word_ids: int = 0,
    ) -> None:
        self.vocab = vocab
        self.max_surface_len = int(max_surface_len)
        self.max_reading_len = int(max_reading_len)
        self.n_word_ids = int(n_word_ids)

    def _ids_matrix(
        self, texts: Sequence[str], max_len: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        ids = np.full((len(texts), max_len), self.vocab.pad, dtype=np.int64)
        mask = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            enc = self.vocab.encode(t)[:max_len]
            if not enc:
                continue
            ids[i, : len(enc)] = enc
            mask[i, : len(enc)] = 1
        return ids, mask

    def encode(
        self, entries: Sequence[WordEntry], device: Optional[torch.device] = None
    ) -> Dict[str, torch.Tensor]:
        dev = device or torch.device("cpu")
        sid, smask = self._ids_matrix([e.surface for e in entries], self.max_surface_len)
        rid, rmask = self._ids_matrix([e.reading for e in entries], self.max_reading_len)
        pos = np.array([int(e.pos_id) for e in entries], dtype=np.int64)
        prior = np.array([float(e.prior_cost) for e in entries], dtype=np.float32)
        wid = np.array(
            [min(max(int(e.word_id), 0), max(self.n_word_ids - 1, 0)) for e in entries],
            dtype=np.int64,
        )
        to = lambda a, t=torch.int64: torch.as_tensor(a, dtype=t, device=dev)  # noqa: E731
        return {
            "surface_ids": to(sid),
            "surface_mask": to(smask),
            "reading_ids": to(rid),
            "reading_mask": to(rmask),
            "pos_ids": to(pos),
            "prior_costs": to(prior, torch.float32),
            "word_ids": to(wid),
        }


# ---------------------------------------------------------------------------
# 対称 INT8 量子化
# ---------------------------------------------------------------------------


def quantize_int8(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """行ごとの対称 INT8 量子化。`(int8 行列, 行ごとのスケール)` を返す。

    スケールは `max(|v|, 1e-8) / 127`。全ゼロ行でもスケールが 0 にならないので
    0 除算しない。量子化値は `[-127, 127]` にクリップし、`int8` の下限 `-128` を
    使わないことで「対称」を保つ（復元誤差が上下で対称になる）。
    """
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError("matrix は 2 次元である必要があります")
    if m.shape[0] == 0:
        return np.zeros(m.shape, dtype=np.int8), np.zeros((0, 1), dtype=np.float32)
    amax = np.max(np.abs(m), axis=1, keepdims=True)
    scale = np.maximum(amax, 1e-8) / 127.0
    q = np.clip(np.rint(m / scale), -127.0, 127.0).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantize_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """`quantize_int8` の逆変換（float32 に戻す）。"""
    return np.asarray(q, dtype=np.float32) * np.asarray(scale, dtype=np.float32)


# ---------------------------------------------------------------------------
# 文脈エンコーダ（1 文 1 回）
# ---------------------------------------------------------------------------


def encode_context_input(
    vocab: CharVocab,
    ctx: str,
    read: str,
    *,
    max_ctx: int = 128,
    max_read: int = 128,
) -> Tuple[List[int], int, int]:
    """`[CLS] ctx[-max_ctx:] [SEP] read[:max_read] [SEP]` の id 列を作る。

    戻り値は `(ids, 読み開始オフセット, 使った読みの長さ)`。読みは先頭から
    `max_read` 文字までを使い、スパン座標はこの範囲に収まる前提で扱う。
    """
    ctx_ids = vocab.encode(ctx)[-max_ctx:] if max_ctx > 0 else []
    read_ids = vocab.encode(read)[:max_read] if max_read > 0 else []
    ids = [vocab.cls] + ctx_ids + [vocab.sep] + read_ids + [vocab.sep]
    # [CLS] (1) + ctx_ids + [SEP] (1) の直後が読み先頭
    return ids, 2 + len(ctx_ids), len(read_ids)


def _positions(mask: torch.Tensor) -> torch.Tensor:
    """(B, L) から `0..L-1` の位置 id を作る。

    `torch.arange(L)` は `L` を Python の定数として焼き込むため、ONNX に
    動的な系列長で書き出すと固定長になってしまう。`cumsum` で作れば
    グラフ上でも入力長に追従する。
    """
    return torch.cumsum(torch.ones_like(mask, dtype=torch.long), dim=1) - 1


class _SelfAttnBlock(nn.Module):
    """ONNX で動的形状を保つための自前 Transformer ブロック（pre-LN）。

    `nn.TransformerEncoderLayer` は TorchScript 経路の ONNX 書き出しで
    `aten::_transformer_encoder_layer_fwd` に畳まれてしまい、さらに
    `nn.MultiheadAttention` の reshape がダミー入力の系列長で固定される。
    ここでは self-attention を素直に行列積 + softmax で書いて、系列長・スパン数を
    動的に書き出せるようにする（実装も軽く、CPU B=1 で十分速い）。
    """

    def __init__(
        self, d_model: int, *, nhead: int, dim_feedforward: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model は nhead で割り切れる必要があります")
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out = nn.Linear(self.d_model, self.d_model)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff = nn.Sequential(
            nn.Linear(self.d_model, int(dim_feedforward)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim_feedforward), self.d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """`x`: (B, L, D)、`pad_mask`: (B, L) の True が padding。"""
        B, L, _D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        # -inf ではなく十分小さい値を使う（全マスク行でも NaN にしない）
        att = att.masked_fill(pad_mask[:, None, None, :], -1e9)
        att = torch.softmax(att, dim=-1)
        att = self.drop(att)
        ctx = torch.matmul(att, v).transpose(1, 2).reshape(B, L, self.d_model)
        x = x + self.drop(self.out(ctx))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class ContextEncoder(nn.Module):
    """軽量な文字レベル Transformer。1 文 1 回だけ通す前提の文脈エンコーダ。

    出力は文脈側の 2 種類のベクトル:

    * `v_ctx_local` (D_local): `h_read[s]` / `h_read[e-1]` / `h_left`（`s-1`、`s=0`
      なら `[SEP]`）を連結して射影。語の**境界**と直前の文脈だけを見るので、
      助詞→動詞のような局所的な連接の timing を表現する。
    * `v_ctx_global` (D_global): `[CLS]` と系列平均を混ぜた文全体ベクトル +
      スパン平均 `mean(h_read[s:e])`（累積和ではなくマスク付き行列積で一括計算）を
      加算して射影。文全体・話題との整合を見る。

    どちらも L2 正規化する（`normalize=True`）。内積が `[-1, 1]` に収まるので
    `alpha` / `beta` がそのまま重みとして読める。
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 192,
        nhead: int = 4,
        dim_feedforward: int = 384,
        num_layers: int = 3,
        max_seq_len: int = 256,
        max_ctx: int = 128,
        max_read: int = 128,
        d_local: int = D_LOCAL,
        d_global: int = D_GLOBAL,
        dropout: float = 0.1,
        pad_id: int = 0,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_ctx = int(max_ctx)
        self.max_read = int(max_read)
        # [CLS] + ctx + [SEP] + read + [SEP] が必ず収まるよう下限を保証する
        self.max_seq_len = max(int(max_seq_len), self.max_ctx + self.max_read + 3)
        self.d_local = int(d_local)
        self.d_global = int(d_global)
        self.pad_id = int(pad_id)
        self.normalize = bool(normalize)

        self.emb = nn.Embedding(vocab_size, self.d_model, padding_idx=self.pad_id)
        self.pos_emb = nn.Embedding(self.max_seq_len, self.d_model)
        self.encoder = nn.ModuleList(
            [
                _SelfAttnBlock(
                    self.d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)

        # 出力の直前に LayerNorm を置かない: LayerNorm はサンプルごとに平均 0・
        # 分散 1 に正規化するため、直後の `F.normalize` と組み合わさると
        # **方向がほぼ学習済みバイアスで決まってしまう**（文脈を変えても
        # cos 0.9998 になる退化を実測）。ここでは線形射影 + 正規化だけにする。
        self.local_proj = nn.Sequential(
            nn.Linear(3 * self.d_model, self.d_local),
            nn.GELU(),
        )
        self.fuse_ctx = nn.Linear(2 * self.d_model, self.d_model)
        # 大域側は「文全体ベクトル + スパン平均」を加算で混ぜる（expand + concat だと
        # ONNX にスパン数が定数として焼き込まれてしまうため）。
        self.global_span = nn.Linear(self.d_model, self.d_global)
        self.global_ctx = nn.Linear(self.d_model, self.d_global)

    def _gather(self, hidden: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """(B,L,D) から (B,S) の位置を集める。"""
        idx = index.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        return torch.gather(hidden, 1, idx)

    def encode_hidden(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """文字レベルの隠れ状態 `(B, L, D)` を返す（採点経路の前段）。

        スパン文脈の切り出しは :meth:`forward` が行う。テストや可視化で
        位置合わせを検証できるよう、前段だけを独立して呼べるようにしている。
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids は (B, L) である必要があります")
        _B, L = input_ids.shape
        if L > self.max_seq_len:
            raise ValueError(
                f"系列長 {L} が max_seq_len={self.max_seq_len} を超えています"
            )
        dtype = self.emb.weight.dtype
        mask = attention_mask.to(dtype)
        pos = _positions(input_ids)
        hidden = self.emb(input_ids) * mask.unsqueeze(-1)
        hidden = hidden + self.pos_emb(pos)
        pad_mask = ~attention_mask.bool()
        for block in self.encoder:
            hidden = block(hidden, pad_mask)
        return self.norm(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        read_offsets: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """1 回の forward で `(v_ctx_local, v_ctx_global)` を返す。

        `input_ids` / `attention_mask`: (B, L)。`read_offsets`: (B,)。`starts` /
        `ends`: (B, S) の読み座標（`0 <= s < e <= 読み長`）。S = 0 のときは
        `(B, 0, D)` の空テンソルを返す。
        """
        B = input_ids.shape[0]
        L = input_ids.shape[1]
        dtype = self.emb.weight.dtype
        hidden = self.encode_hidden(input_ids, attention_mask)

        S = int(starts.shape[1]) if starts.dim() == 2 else 0
        if S == 0:
            empty = hidden.new_zeros((B, 0, self.d_local))
            empty_g = hidden.new_zeros((B, 0, self.d_global))
            return empty, empty_g

        off = read_offsets.view(B, 1)
        idx_s = (off + starts).clamp(0, L - 1)
        idx_e = (off + ends - 1).clamp(0, L - 1)
        idx_left = (off + starts - 1).clamp(0, L - 1)  # s=0 のときは [SEP] を指す
        h_s = self._gather(hidden, idx_s)
        h_e = self._gather(hidden, idx_e)
        h_left = self._gather(hidden, idx_left)

        # スパン平均（マスク付き行列積でまとめて計算。スパンごとのループはしない）
        pos_idx = _positions(attention_mask).unsqueeze(1)  # (B, 1, L)
        lo = (off + starts).unsqueeze(-1)  # (B,S,1)
        hi = (off + ends).unsqueeze(-1)
        span_mask = (pos_idx >= lo) & (pos_idx < hi)
        span_mask = span_mask & attention_mask.unsqueeze(1).bool()
        w = span_mask.to(dtype)
        span_mean = torch.bmm(w, hidden) / w.sum(-1, keepdim=True).clamp(min=1.0)

        v_local = self.local_proj(torch.cat([h_s, h_e, h_left], dim=-1))

        amask = attention_mask.to(dtype)
        seq_mean = (hidden * amask.unsqueeze(-1)).sum(1) / amask.sum(1, keepdim=True).clamp(
            min=1.0
        )
        g_ctx = self.fuse_ctx(torch.cat([hidden[:, 0, :], seq_mean], dim=-1))  # (B,D)
        v_global = self.global_span(span_mean) + self.global_ctx(g_ctx).unsqueeze(1)

        if self.normalize:
            v_local = F.normalize(v_local, dim=-1)
            v_global = F.normalize(v_global, dim=-1)
        return v_local, v_global


# ---------------------------------------------------------------------------
# 語エンコーダ（静的なので事前計算できる）
# ---------------------------------------------------------------------------


class WordEncoder(nn.Module):
    """`(読み, 表記, 品詞, 事前コスト, word_id)` から語ベクトルを作る。

    表記・読みは **位置感度付きゲート付きプーリング**で 1 ベクトルにする。
    位置埋め込みを足して単純平均すると和が可換になり順序情報が消える
    （`会社` と `社会` が同一ベクトルになる）ため、位置ごとの `sigmoid` 重みを
    掛けて和を非可換にする（`SpanScorer.cand_embed` と同じ手法）。

    `word_id` は既定で無効（`n_word_ids=0`）。有効にすると頻出語だけに id を振り、
    それ以外とユーザー辞書の未知語は `0`（UNK）になる。学習時 `word_id_dropout` で
    id を落とすことで、未知語（`word_id=0`）でも表記・読み・品詞・事前コストだけで
    妥当なベクトルになるよう正則化する。
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 128,
        d_local: int = D_LOCAL,
        d_global: int = D_GLOBAL,
        n_pos: int = len(POS_CATEGORIES),
        n_word_ids: int = 0,
        word_id_dim: int = 32,
        prior_dim: int = 16,
        max_surface_len: int = 16,
        max_reading_len: int = 32,
        dropout: float = 0.1,
        pad_id: int = 0,
        word_id_dropout: float = 0.0,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_local = int(d_local)
        self.d_global = int(d_global)
        self.n_pos = int(n_pos)
        self.n_word_ids = int(n_word_ids)
        self.word_id_dim = int(word_id_dim)
        self.prior_dim = int(prior_dim)
        self.max_surface_len = int(max_surface_len)
        self.max_reading_len = int(max_reading_len)
        self.word_id_dropout = float(word_id_dropout)
        self.normalize = bool(normalize)
        self.pad_id = int(pad_id)

        self.surf_emb = nn.Embedding(vocab_size, self.d_model, padding_idx=self.pad_id)
        self.surf_pos = nn.Embedding(self.max_surface_len, self.d_model)
        self.surf_gate = nn.Embedding(self.max_surface_len, 1)
        self.read_emb = nn.Embedding(vocab_size, self.d_model, padding_idx=self.pad_id)
        self.read_pos = nn.Embedding(self.max_reading_len, self.d_model)
        self.read_gate = nn.Embedding(self.max_reading_len, 1)
        # 位置ゲートは ramp で初期化する。一様（= 平均プーリング）だと和が可換に
        # なって語順の情報が消えるため、初期状態から位置ごとに重みを変えておく。
        with torch.no_grad():
            self.surf_gate.weight.copy_(
                torch.linspace(-1.0, 1.0, self.max_surface_len).unsqueeze(-1)
            )
            self.read_gate.weight.copy_(
                torch.linspace(-1.0, 1.0, self.max_reading_len).unsqueeze(-1)
            )
        self.pos_emb = nn.Embedding(self.n_pos, self.d_model)
        self.prior_mlp = nn.Sequential(
            nn.Linear(4, self.prior_dim), nn.GELU(), nn.Linear(self.prior_dim, self.d_model)
        )
        if self.n_word_ids > 0:
            # index 0 は UNK。未知語・ユーザー辞書はここに落ちる。
            self.word_emb = nn.Embedding(self.n_word_ids, self.word_id_dim)
            nn.init.zeros_(self.word_emb.weight[0])
        else:
            self.word_emb = None

        fused = (
            3 * self.d_model
            + self.d_model
            + (self.word_id_dim if self.word_emb is not None else 0)
        )
        self.fuse = nn.Sequential(
            nn.Linear(fused, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.d_model),
        )
        self.local_head = nn.Linear(self.d_model, self.d_local)
        self.global_head = nn.Linear(self.d_model, self.d_global)

    @staticmethod
    def _gated_pool(
        ids: torch.Tensor,
        mask: torch.Tensor,
        emb: nn.Embedding,
        pos_emb: nn.Embedding,
        pos_gate: nn.Embedding,
    ) -> torch.Tensor:
        """(B,S) の文字 id を、位置埋め込み + 位置ゲート付きで 1 ベクトルにする。"""
        e = emb(ids)
        S = ids.shape[-1]
        pos = torch.arange(S, device=ids.device)
        e = e + pos_emb(pos).to(e.dtype).unsqueeze(0)
        w = torch.sigmoid(pos_gate(pos)).to(e.dtype).unsqueeze(0)
        m = mask.unsqueeze(-1).to(e.dtype) * w
        return (e * m).sum(1) / m.sum(1).clamp(min=1.0)

    @staticmethod
    def prior_features(prior_costs: torch.Tensor) -> torch.Tensor:
        """事前コスト（辞書コスト）を有界な特徴に変換する。"""
        c = prior_costs.float()
        return torch.stack(
            [
                (c / 25.0).clamp(-1.0, 2.0),
                torch.log1p(c.abs().clamp(max=100.0)),
                ((c - 10.0) / 10.0).clamp(-2.0, 2.0),
                (c.clamp(min=0.0, max=10.0) / 10.0),
            ],
            dim=-1,
        )

    def _apply_word_id_dropout(self, word_ids: torch.Tensor) -> torch.Tensor:
        """学習時だけ word_id を確率 `word_id_dropout` で UNK(0) に落とす。"""
        if not self.training or self.word_id_dropout <= 0.0:
            return word_ids
        drop = torch.rand(word_ids.shape, device=word_ids.device) < self.word_id_dropout
        return torch.where(drop, torch.zeros_like(word_ids), word_ids)

    def forward(
        self,
        surface_ids: torch.Tensor,
        surface_mask: torch.Tensor,
        reading_ids: torch.Tensor,
        reading_mask: torch.Tensor,
        pos_ids: torch.Tensor,
        prior_costs: torch.Tensor,
        word_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(B, D_local) と (B, D_global) の語ベクトルを返す。"""
        surf = self._gated_pool(
            surface_ids, surface_mask, self.surf_emb, self.surf_pos, self.surf_gate
        )
        read = self._gated_pool(
            reading_ids, reading_mask, self.read_emb, self.read_pos, self.read_gate
        )
        pos = self.pos_emb(pos_ids.clamp(0, self.n_pos - 1))
        prior = self.prior_mlp(self.prior_features(prior_costs))
        feats = [surf, read, pos, prior]
        if self.word_emb is not None:
            if word_ids is None:
                word_ids = torch.zeros(
                    surface_ids.shape[0], dtype=torch.long, device=surface_ids.device
                )
            wid = self._apply_word_id_dropout(word_ids).clamp(0, self.n_word_ids - 1)
            feats.append(self.word_emb(wid))
        h = self.fuse(torch.cat(feats, dim=-1))
        v_local = self.local_head(h)
        v_global = self.global_head(h)
        if self.normalize:
            v_local = F.normalize(v_local, dim=-1)
            v_global = F.normalize(v_global, dim=-1)
        return v_local, v_global


# ---------------------------------------------------------------------------
# 語ベクトルテーブル（辞書全エントリの事前計算 + INT8）
# ---------------------------------------------------------------------------


@dataclass
class WordEmbeddingTable:
    """辞書エントリの語ベクトルを事前計算して保持する。

    `quantized=True` のとき `local` / `glob` は `int8` で、行ごとのスケール
    （`local_scale` / `glob_scale`）で復元する。1 エントリあたり
    `64 + 64 = 128` バイト + スケール 8 バイト。
    """

    entries: List[WordEntry] = field(default_factory=list)
    local: np.ndarray = field(default_factory=lambda: np.zeros((0, D_LOCAL), np.float32))
    glob: np.ndarray = field(default_factory=lambda: np.zeros((0, D_GLOBAL), np.float32))
    local_scale: Optional[np.ndarray] = None
    glob_scale: Optional[np.ndarray] = None
    quantized: bool = False
    _key_index: Dict[Tuple[str, str], int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._key_index = {e.key: i for i, e in enumerate(self.entries)}

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def bytes_per_word(self) -> int:
        return (self.d_local_bytes + self.d_global_bytes) + (
            8 if self.quantized else 0
        )

    @property
    def d_local_bytes(self) -> int:
        return int(self.local.shape[1]) * (1 if self.quantized else 4)

    @property
    def d_global_bytes(self) -> int:
        return int(self.glob.shape[1]) * (1 if self.quantized else 4)

    def has(self, key: Tuple[str, str]) -> bool:
        return key in self._key_index

    def index(self, key: Tuple[str, str]) -> int:
        return self._key_index.get(key, -1)

    # -- 構築 ---------------------------------------------------------------

    @classmethod
    def build(
        cls,
        encoder: WordEncoder,
        builder: WordInputBuilder,
        entries: Sequence[WordEntry],
        *,
        batch_size: int = 4096,
        quantize: bool = False,
        device: Optional[torch.device] = None,
    ) -> "WordEmbeddingTable":
        """`WordEncoder` で全エントリのベクトルを事前計算する。"""
        dev = device or torch.device("cpu")
        was_training = encoder.training
        encoder.eval()
        loc: List[np.ndarray] = []
        glo: List[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(entries), max(1, int(batch_size))):
                chunk = list(entries[s : s + batch_size])
                if not chunk:
                    continue
                feats = builder.encode(chunk, device=dev)
                v_l, v_g = encoder(**feats)
                loc.append(v_l.detach().cpu().numpy().astype(np.float32))
                glo.append(v_g.detach().cpu().numpy().astype(np.float32))
        encoder.train(was_training)
        local = (
            np.concatenate(loc, axis=0)
            if loc
            else np.zeros((0, encoder.d_local), np.float32)
        )
        glob = (
            np.concatenate(glo, axis=0)
            if glo
            else np.zeros((0, encoder.d_global), np.float32)
        )
        table = cls(entries=list(entries), local=local, glob=glob)
        if quantize:
            table.quantize_()
        return table

    def quantize_(self) -> "WordEmbeddingTable":
        """保持ベクトルを対称 INT8 に落とす（その場で書き換え）。"""
        if self.quantized:
            return self
        q, s = quantize_int8(self.local)
        g, gs = quantize_int8(self.glob)
        self.local, self.local_scale = q, s
        self.glob, self.glob_scale = g, gs
        self.quantized = True
        return self

    def dequantize_(self) -> "WordEmbeddingTable":
        """INT8 から FP32 に戻す（その場で書き換え）。"""
        if not self.quantized:
            return self
        self.local = dequantize_int8(self.local, self.local_scale)
        self.glob = dequantize_int8(self.glob, self.glob_scale)
        self.local_scale, self.glob_scale = None, None
        self.quantized = False
        return self

    # -- 参照 ---------------------------------------------------------------

    def vectors(self, indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """行 index 列の `(local, global)` を float32 で返す。"""
        idx = np.asarray(list(indices), dtype=np.int64)
        if idx.size == 0:
            return (
                np.zeros((0, self.local.shape[1]), np.float32),
                np.zeros((0, self.glob.shape[1]), np.float32),
            )
        lo = self.local[idx]
        gl = self.glob[idx]
        if self.quantized:
            lo = lo.astype(np.float32) * self.local_scale[idx]
            gl = gl.astype(np.float32) * self.glob_scale[idx]
        return lo.astype(np.float32), gl.astype(np.float32)

    # -- 保存・読み込み -----------------------------------------------------

    def save(self, path: str) -> str:
        """npz に保存する（`entries` は TSV で別に持つ）。"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        base, _ = os.path.splitext(path)
        arrays: Dict[str, Any] = {
            "local": self.local,
            "glob": self.glob,
            "quantized": np.array([1 if self.quantized else 0], dtype=np.int8),
        }
        if self.local_scale is not None:
            arrays["local_scale"] = self.local_scale
        if self.glob_scale is not None:
            arrays["glob_scale"] = self.glob_scale
        np.savez_compressed(base + ".npz", **arrays)
        with open(base + ".tsv", "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(f"{e.reading}\t{e.surface}\t{e.pos_id}\t{e.prior_cost}\t{e.word_id}\n")
        return base + ".npz"

    @classmethod
    def load(cls, path: str) -> "WordEmbeddingTable":
        base, _ = os.path.splitext(path)
        z = np.load(base + ".npz")
        entries: List[WordEntry] = []
        with open(base + ".tsv", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                entries.append(
                    WordEntry(
                        reading=parts[0],
                        surface=parts[1],
                        pos_id=int(parts[2]),
                        prior_cost=float(parts[3]),
                        word_id=int(parts[4]),
                    )
                )
        return cls(
            entries=entries,
            local=z["local"],
            glob=z["glob"],
            local_scale=z["local_scale"] if "local_scale" in z else None,
            glob_scale=z["glob_scale"] if "glob_scale" in z else None,
            quantized=bool(int(z["quantized"][0])),
        )


# ---------------------------------------------------------------------------
# ラティス統合
# ---------------------------------------------------------------------------


#: `(start, end) -> {表記: (dot_local, dot_global)}`。`alpha` / `beta` を掛ける前の成分。
LatticeContextDots = Dict[Tuple[int, int], Dict[str, Tuple[float, float]]]


@dataclass
class LatticeContextScore:
    """`score_lattice_with_context` の戻り値。"""

    extra: Dict[Tuple[int, int], Dict[str, float]]
    stats: Dict[str, Any] = field(default_factory=dict)

    def as_list(self) -> List[Dict[str, Any]]:
        """JSON 化しやすい形（スパンごとの点数表）に落とす。"""
        return [
            {"start": s, "end": e, "scores": dict(sorted(d.items()))}
            for (s, e), d in sorted(self.extra.items())
        ]


class ContextLatticeScorer:
    """文脈エンコーダ + 語ベクトルで、辞書ラティスの弧に内積スコアを足す。"""

    def __init__(
        self,
        context_encoder: ContextEncoder,
        word_encoder: WordEncoder,
        table: Optional[WordEmbeddingTable] = None,
        *,
        vocab: Optional[CharVocab] = None,
        builder: Optional[WordInputBuilder] = None,
        alpha: float = 1.0,
        beta: float = 1.0,
        device: Optional[torch.device] = None,
        max_ctx: Optional[int] = None,
        max_read: Optional[int] = None,
        pos_helper: Optional[PosIdHelper] = None,
        word_id_map: Optional[Dict[Tuple[str, str], int]] = None,
        onnx_runner: Optional["OnnxContextEncoderRunner"] = None,
    ) -> None:
        self.context_encoder = context_encoder
        self.word_encoder = word_encoder
        self.table = table
        self.vocab = vocab
        self.device = device or torch.device("cpu")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.max_ctx = int(max_ctx if max_ctx is not None else context_encoder.max_ctx)
        self.max_read = int(max_read if max_read is not None else context_encoder.max_read)
        self.pos_helper = pos_helper or PosIdHelper()
        self.word_id_map = dict(word_id_map or {})
        self.onnx_runner = onnx_runner
        # 品詞判定（SudachiPy）は表記ごとに 1 回で足りるのでキャッシュする
        self._pos_cache: Dict[str, int] = {}
        if builder is None and vocab is not None:
            builder = WordInputBuilder(
                vocab,
                max_surface_len=word_encoder.max_surface_len,
                max_reading_len=word_encoder.max_reading_len,
                n_word_ids=word_encoder.n_word_ids,
            )
        self.builder = builder
        self.context_encoder.to(self.device).eval()
        self.word_encoder.to(self.device).eval()

    # -- 語ベクトルの取得（表 → 未知語フォールバック） ---------------------

    def _word_vectors(
        self, words: Sequence[WordEntry]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`WordEntry` 列の `(v_word_local, v_word_global)` を返す（互換・テスト用）。"""
        n = len(words)
        v_l = torch.zeros(n, self.word_encoder.d_local, device=self.device)
        v_g = torch.zeros(n, self.word_encoder.d_global, device=self.device)
        if n == 0:
            return v_l, v_g
        if self.table is not None:
            idx = np.array([self.table.index(w.key) for w in words], dtype=np.int64)
            known = np.nonzero(idx >= 0)[0]
            if known.size:
                lo, gl = self.table.vectors(idx[known])
                kt = torch.as_tensor(known, dtype=torch.long, device=self.device)
                v_l[kt] = torch.as_tensor(lo, device=self.device)
                v_g[kt] = torch.as_tensor(gl, device=self.device)
            unknown = np.nonzero(idx < 0)[0].tolist()
        else:
            unknown = list(range(n))
        if unknown:
            if self.builder is None:
                raise ValueError(
                    "未知語をエンコードするには builder（または vocab）が必要です"
                )
            feats = self.builder.encode([words[i] for i in unknown], device=self.device)
            with torch.no_grad():
                lo, gl = self.word_encoder(**feats)
            v_l[unknown] = lo
            v_g[unknown] = gl
        return v_l, v_g

    def _word_vectors_np(
        self, read: str, arcs: Sequence[Arc]
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """全弧の `(v_word_local, v_word_global, n_unknown)` を float32 NumPy で返す。

        テーブルに存在する語はインデックス参照だけで完結し、SudachiPy 品詞判定や
        `WordEncoder` 呼び出しを一切走らせない。未知語（`UserDictionary` 注入や
        OOV）のみ `WordEncoder(word_id=0)` を 1 回だけバッチ実行する。
        """
        n = len(arcs)
        v_l = np.zeros((n, self.word_encoder.d_local), dtype=np.float32)
        v_g = np.zeros((n, self.word_encoder.d_global), dtype=np.float32)
        if n == 0:
            return v_l, v_g, 0

        if self.table is not None:
            idx = np.array(
                [self.table.index((read[a.start : a.end], a.cand.surface)) for a in arcs],
                dtype=np.int64,
            )
            known = np.nonzero(idx >= 0)[0]
            if known.size:
                lo, gl = self.table.vectors(idx[known])
                v_l[known] = lo
                v_g[known] = gl
            unknown = np.nonzero(idx < 0)[0].tolist()
        else:
            unknown = list(range(n))

        if unknown:
            if self.builder is None:
                raise ValueError(
                    "未知語をエンコードするには builder（または vocab）が必要です"
                )
            unk_entries = self._arc_entries(read, [arcs[i] for i in unknown])
            feats = self.builder.encode(unk_entries, device=self.device)
            with torch.no_grad():
                lo_t, gl_t = self.word_encoder(**feats)
            v_l[unknown] = lo_t.detach().cpu().numpy().astype(np.float32)
            v_g[unknown] = gl_t.detach().cpu().numpy().astype(np.float32)
        return v_l, v_g, len(unknown)

    # -- 弧の語エントリ -----------------------------------------------------

    def _pos_id(self, surface: str) -> int:
        """表記の品詞 id（SudachiPy の呼び出しを表記ごとに 1 回へ抑える）。"""
        cached = self._pos_cache.get(surface)
        if cached is None:
            cached = self.pos_helper.id_of(surface)
            self._pos_cache[surface] = cached
        return cached

    def _arc_entries(self, read: str, arcs: Sequence[Arc]) -> List[WordEntry]:
        out: List[WordEntry] = []
        for a in arcs:
            reading = read[a.start : a.end]
            key = (reading, a.cand.surface)
            out.append(
                WordEntry(
                    reading=reading,
                    surface=a.cand.surface,
                    pos_id=self._pos_id(a.cand.surface),
                    prior_cost=float(a.cost),
                    word_id=self.word_id_map.get(key, 0),
                )
            )
        return out

    # -- 本処理 -------------------------------------------------------------

    def span_arc_dots(
        self, ctx: str, read: str, by_start: Dict[int, List[Arc]]
    ) -> Tuple[LatticeContextDots, Dict[str, Any]]:
        """ラティス全弧の `(dot_local, dot_global)` と統計を返す。

        `alpha` / `beta` を掛ける**前**の成分を返す。呼び出し側は重みを変えながら
        文脈エンコーダを再実行せずにスコアを組み替えられる（開発セットでの較正・
        レイテンシ分解用）。文脈エンコーダの forward は 1 回だけ。
        """
        if self.vocab is None:
            raise ValueError("span_arc_dots には vocab が必要です")
        all_arcs = [(i, a) for i in sorted(by_start) for a in by_start[i]]
        stats: Dict[str, Any] = {
            "n_arcs": len(all_arcs),
            "n_context_forward": 0,
            "n_unique_spans": 0,
            "n_arcs_unscored": 0,
            "n_words_unknown": 0,
        }
        if not all_arcs:
            return {}, stats

        # max_seq_len を超えないよう max_ctx を安全に制限する
        eff_max_read = min(self.max_read, max(1, self.context_encoder.max_seq_len - 3))
        eff_max_ctx = min(self.max_ctx, max(0, self.context_encoder.max_seq_len - min(len(read), eff_max_read) - 3))
        ids, read_off, used_read = encode_context_input(
            self.vocab, ctx, read, max_ctx=eff_max_ctx, max_read=eff_max_read
        )
        # 読みが max_read で打ち切られた場合、範囲外の弧は採点しない（コスト 0 のまま）。
        arcs = [
            (i, a) for i, a in all_arcs if 0 <= a.start < a.end <= used_read
        ]
        stats["n_arcs_unscored"] = len(all_arcs) - len(arcs)
        if not arcs:
            return {}, stats

        # スパン文脈はユニークな (s, e) について 1 回だけ取る。
        valid = sorted({(a.start, a.end) for _i, a in arcs})
        stats["n_unique_spans"] = len(valid)

        span_row = {k: r for r, k in enumerate(valid)}
        if self.onnx_runner is not None:
            v_ctx_l_np, v_ctx_g_np = self.onnx_runner.span_vectors(ids, valid, read_off)
            stats["n_context_forward"] = 1
        else:
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            attn = torch.ones_like(input_ids)
            read_offsets = torch.tensor([read_off], dtype=torch.long, device=self.device)
            starts = torch.tensor(
                [[k[0] for k in valid]], dtype=torch.long, device=self.device
            )
            ends = torch.tensor([[k[1] for k in valid]], dtype=torch.long, device=self.device)

            with torch.no_grad():
                # --- 文脈エンコーダはここ 1 回だけ ---
                v_ctx_l, v_ctx_g = self.context_encoder(
                    input_ids, attn, read_offsets, starts, ends
                )
                stats["n_context_forward"] = 1
                v_ctx_l_np = v_ctx_l[0].detach().cpu().numpy().astype(np.float32)
                v_ctx_g_np = v_ctx_g[0].detach().cpu().numpy().astype(np.float32)

        arc_objs = [a for _i, a in arcs]
        v_word_l_np, v_word_g_np, n_unk = self._word_vectors_np(read, arc_objs)
        stats["n_words_unknown"] = n_unk

        rows_idx = np.array([span_row[(a.start, a.end)] for a in arc_objs], dtype=np.int64)
        local_dot = (v_ctx_l_np[rows_idx] * v_word_l_np).sum(axis=-1)
        global_dot = (v_ctx_g_np[rows_idx] * v_word_g_np).sum(axis=-1)

        dots: LatticeContextDots = {}
        for (_i, a), dl, dg in zip(arcs, local_dot.tolist(), global_dot.tolist()):
            dots.setdefault((a.start, a.end), {})[a.cand.surface] = (
                float(dl),
                float(dg),
            )
        return dots, stats

    def score_arcs(
        self, ctx: str, read: str, by_start: Dict[int, List[Arc]]
    ) -> LatticeContextScore:
        """ラティスの全弧を内積で採点し、`extra`（追加コスト）を返す。

        文脈エンコーダの forward は **この関数の中で 1 回だけ**。スパン文脈は
        ユニークな `(s, e)` について一括で取り、語側は静的な参照で済ませる。
        """
        dots, stats = self.span_arc_dots(ctx, read, by_start)
        extra: Dict[Tuple[int, int], Dict[str, float]] = {}
        for key, d in dots.items():
            # コストは小さいほど良いので、スコアの符号を反転して足す
            extra[key] = {
                surf: -(self.alpha * dl + self.beta * dg) for surf, (dl, dg) in d.items()
            }
        return LatticeContextScore(extra=extra, stats=stats)

    def convert(
        self,
        ctx: str,
        read: str,
        by_start: Dict[int, List[Arc]],
        *,
        n: Optional[int] = None,
        beam: int = 32,
        want: int = 48,
        lm: Any = None,
        delta: Optional[float] = None,
        onnx_scorer: Any = None,
        onnx_weight: float = 0.5,
        scored: Optional[LatticeContextScore] = None,
    ) -> Tuple[List[List[Arc]], LatticeContextScore]:
        """文脈スコアを足したまま `lattice_v4.beam_search` で探索する。"""
        result = scored or self.score_arcs(ctx, read, by_start)
        extra = {k: dict(v) for k, v in result.extra.items()}
        if onnx_scorer is not None:
            spans = lattice_v4.lattice_spans(by_start, lattice_v4.MAX_CANDIDATES)
            logp = lattice_v4.score_lattice(onnx_scorer, ctx, read, spans)
            fuse = lattice_v4.fuse_extra(logp, onnx_weight, center="max")
            for key, d in fuse.items():
                dst = extra.setdefault(key, {})
                for surface, cost in d.items():
                    dst[surface] = dst.get(surface, 0.0) + cost
        paths = lattice_v4.beam_search(
            n if n is not None else len(read),
            by_start,
            beam=beam,
            want=want,
            lm=lm,
            delta=delta,
            extra=extra,
        )
        return paths, result


def score_lattice_with_context(
    ctx: str,
    read: str,
    by_start: Dict[int, List[Arc]],
    scorer: ContextLatticeScorer,
) -> LatticeContextScore:
    """辞書ラティスの弧に文脈スコア（`-dot_score`）を付けた `extra` を作る。

    ラティスの構造（`by_start`）は一切変更しない。
    """
    return scorer.score_arcs(ctx, read, by_start)


def convert_with_context(
    ctx: str,
    read: str,
    by_start: Dict[int, List[Arc]],
    scorer: ContextLatticeScorer,
    *,
    n: Optional[int] = None,
    beam: int = 32,
    want: int = 48,
    lm: Any = None,
    delta: Optional[float] = None,
    onnx_scorer: Any = None,
    onnx_weight: float = 0.5,
) -> List[List[Arc]]:
    """文脈付き Stage 1 変換（N-best 経路を返す）。"""
    paths, _ = scorer.convert(
        ctx,
        read,
        by_start,
        n=n,
        beam=beam,
        want=want,
        lm=lm,
        delta=delta,
        onnx_scorer=onnx_scorer,
        onnx_weight=onnx_weight,
    )
    return paths


# ---------------------------------------------------------------------------
# ONNX（端末 CPU B=1 用）
# ---------------------------------------------------------------------------


class _ContextEncoderExport(nn.Module):
    """ONNX 書き出し用ラッパ（出力をタプルのまま返す）。"""

    def __init__(self, encoder: ContextEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        read_offsets: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(input_ids, attention_mask, read_offsets, starts, ends)


def export_context_encoder_onnx(
    path: str,
    encoder: ContextEncoder,
    *,
    opset: int = 17,
    seq_len: int = 128,
    n_spans: int = 16,
) -> str:
    """`ContextEncoder` を ONNX に書き出す（動的形状: batch / seq / span）。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    was_training = encoder.training
    encoder.eval()
    wrapper = _ContextEncoderExport(encoder).eval()
    vocab_size = int(encoder.emb.num_embeddings)
    input_ids = torch.zeros((1, seq_len), dtype=torch.long)
    input_ids[0, 0] = min(1, vocab_size - 1)
    attn = torch.ones_like(input_ids)
    read_offsets = torch.tensor([2], dtype=torch.long)
    starts = torch.zeros((1, n_spans), dtype=torch.long)
    ends = torch.ones((1, n_spans), dtype=torch.long)
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (input_ids, attn, read_offsets, starts, ends),
                path,
                input_names=[
                    "input_ids",
                    "attention_mask",
                    "read_offsets",
                    "starts",
                    "ends",
                ],
                output_names=["v_ctx_local", "v_ctx_global"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "read_offsets": {0: "batch"},
                    "starts": {0: "batch", 1: "spans"},
                    "ends": {0: "batch", 1: "spans"},
                    "v_ctx_local": {0: "batch", 1: "spans"},
                    "v_ctx_global": {0: "batch", 1: "spans"},
                },
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )
    finally:
        encoder.train(was_training)
    return path


class OnnxContextEncoderRunner:
    """書き出した `ContextEncoder` ONNX を CPU で回すラッパ（torch 非依存の推論経路）。"""

    def __init__(self, path: str, *, threads: int = 2) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads and threads > 0:
            so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            path, sess_options=so, providers=["CPUExecutionProvider"]
        )

    def span_vectors(
        self,
        ids: Sequence[int],
        spans: Sequence[Tuple[int, int]],
        read_offset: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """`(v_ctx_local, v_ctx_global)` を numpy で返す（形状 `(S, 64)`）。"""
        if not spans:
            return np.zeros((0, D_LOCAL), np.float32), np.zeros((0, D_GLOBAL), np.float32)
        feed = {
            "input_ids": np.array([list(ids)], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "read_offsets": np.array([read_offset], dtype=np.int64),
            "starts": np.array([[s for s, _ in spans]], dtype=np.int64),
            "ends": np.array([[e for _, e in spans]], dtype=np.int64),
        }
        out = self.sess.run(None, feed)
        return out[0][0], out[1][0]
