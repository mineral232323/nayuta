"""文字レベル BERT による「読みスパン → 表記候補」の採点器。

設計の要点:
- 入力は [CLS] 文脈文字列 [SEP] 読み文字列 [SEP]。文字単位なので読みのスパン位置と
  モデルの位置が 1:1 で対応する。
- 各スパンの表現をプーリングし、候補表記の文字埋め込み平均との相互作用でスコアを出す。
- 候補表記の埋め込み表は持たない（文字埋め込みから構成）ので、辞書が大きくても軽い。
"""

from __future__ import annotations

import unicodedata
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharVocab:
    """BERT の vocab.txt から文字 -> id を作る。1 文字 = 1 id を保証する。"""

    def __init__(self, vocab_path: str):
        self.chars: Dict[str, int] = {}
        with open(vocab_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                self.chars[line.rstrip("\n")] = i
        self.unk = self.chars["[UNK]"]
        self.cls = self.chars["[CLS]"]
        self.sep = self.chars["[SEP]"]
        self.pad = self.chars["[PAD]"]
        self.size = len(self.chars)

    def encode(self, text: str) -> List[int]:
        """NFKC 正規化しつつ、元の文字数と 1:1 の id 列を返す。"""
        out: List[int] = []
        for ch in text:
            n = unicodedata.normalize("NFKC", ch)
            key = n if len(n) == 1 else ch
            out.append(self.chars.get(key, self.unk))
        return out


class SpanScorer(nn.Module):
    """スパン文脈と候補表記の相互作用でスコアを出す。

    `cand_pos=True` のとき、候補表記の文字埋め込みに**学習可能な位置埋め込み**を
    足し、さらに**位置ごとの重み**を掛けてからプールする（文字順を認識する。
    `会社` と `社会`、`日本` と `本日` が別ベクトルになる）。

    位置埋め込みだけを足して単純平均すると ``sum_i (e_i + p_i) = sum_i e_i + sum_i p_i``
    となり**和が可換**なので順序情報が消える（実測でアナグラム対の差が厳密に 0）。
    そのため和を非可換にする位置重み `cand_pos_gate` を掛ける。

    両方ともゼロ初期化する（埋め込みは 0、ゲートは ``sigmoid(0)=0.5`` の一様重み）
    ので、`cand_pos=True` で `scorer_v3.pt` から warm-start しても初期出力は
    完全に従来の平均プーリングに一致する（既存チェックポイントとも
    `strict=False` で互換）。
    """

    MAX_CAND_LEN = 12  # ONNX の cand 軸 S と同じ（vocab 12 文字上限）

    def __init__(
        self,
        encoder: nn.Module,
        hidden: int,
        dropout: float = 0.1,
        cand_pos: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.emb = encoder.get_input_embeddings()
        self.drop = nn.Dropout(dropout)
        self.cand_pos = cand_pos
        self.proj = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden, 1)
        if cand_pos:
            self.cand_pos_emb = nn.Embedding(self.MAX_CAND_LEN, hidden)
            nn.init.zeros_(self.cand_pos_emb.weight)
            # 順序に敏感な重み。ゼロ初期化 -> sigmoid(0)=0.5 で一様（= 平均と同じ）
            self.cand_pos_gate = nn.Embedding(self.MAX_CAND_LEN, 1)
            nn.init.zeros_(self.cand_pos_gate.weight)

    def cand_embed(
        self, cand_ids: torch.Tensor, cand_mask: torch.Tensor
    ) -> torch.Tensor:
        """(…,S) の文字 id と mask から候補表記の埋め込み (…,H) を作る。

        `cand_pos=False` では従来どおり文字埋め込みの平均。`cand_pos=True` では
        位置埋め込みを足し、位置重みを掛けてから平均する（和が可換だと順序が
        消えるため、重みで非可換にする）。ONNX でも同じ計算になるよう、
        `arange` による位置 id だけで構成する（動的形状でも安全）。
        """
        ce = self.emb(cand_ids)
        m = cand_mask.unsqueeze(-1).to(ce.dtype)
        if self.cand_pos:
            S = cand_ids.shape[-1]
            pos = torch.arange(S, device=cand_ids.device)
            ce = ce + self.cand_pos_emb(pos).to(ce.dtype)
            w = torch.sigmoid(
                self.cand_pos_gate(pos).to(ce.dtype)
            ).view(*([1] * (ce.dim() - 2)), S, 1)
            m = m * w
        return (ce * m).sum(-2) / m.sum(-2).clamp(min=1.0)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

    @staticmethod
    def pool_spans(
        hidden: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
    ) -> torch.Tensor:
        """hidden (B,L,H), starts/ends (B,W) -> (B,W,H) の平均プーリング。"""
        B, L, H = hidden.shape
        W = starts.shape[1]
        pos = torch.arange(L, device=hidden.device).view(1, 1, L)
        m = (pos >= starts.unsqueeze(-1)) & (pos < ends.unsqueeze(-1))  # (B,W,L)
        m = m.to(hidden.dtype)
        denom = m.sum(-1).clamp(min=1.0)
        return torch.bmm(m, hidden) / denom.unsqueeze(-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        cand_index: torch.Tensor,  # (B,W,K) -> 候補テーブルの index
        table_char_ids: torch.Tensor,  # (V,S)
        table_char_mask: torch.Tensor,  # (V,S)
        table_len: torch.Tensor,  # (V,)
    ) -> torch.Tensor:
        hidden = self.encode_text(input_ids, attention_mask)
        h_span = self.pool_spans(hidden, starts, ends)  # (B,W,H)
        B, W, H = h_span.shape
        K = cand_index.shape[-1]

        uid, inv = torch.unique(cand_index.reshape(-1), return_inverse=True)
        ce = self.cand_embed(table_char_ids[uid], table_char_mask[uid])
        c = ce[inv].view(B, W, K, H)

        hs = h_span.unsqueeze(2).expand(-1, -1, K, -1)
        feats = torch.cat([hs, c, hs * c], dim=-1)
        return self.out(self.proj(feats)).squeeze(-1)  # (B,W,K)


def build_candidate_table(
    surfaces: Sequence[str], vocab: CharVocab, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """候補表記の文字 id 行列を作る。"""
    max_len = min(max((len(s) for s in surfaces), default=1), 12)
    ids = torch.full((len(surfaces), max_len), vocab.pad, dtype=torch.long)
    mask = torch.zeros((len(surfaces), max_len), dtype=torch.long)
    lens = torch.ones(len(surfaces), dtype=torch.long)
    for i, s in enumerate(surfaces):
        enc = vocab.encode(s)[:max_len]
        ids[i, : len(enc)] = torch.tensor(enc, dtype=torch.long)
        mask[i, : len(enc)] = 1
        lens[i] = max(len(enc), 1)
    return ids.to(device), mask.to(device), lens.to(device), max_len


class InferenceScorer(nn.Module):
    """ONNX 書き出し用の推論グラフ。

    学習時は候補テーブルを index で引く（重複を潰すため）が、ONNX では
    torch.unique が使えないので、候補の文字 id を直接受け取る。
    """

    def __init__(self, scorer: SpanScorer):
        super().__init__()
        self.encoder = scorer.encoder
        self.emb = scorer.emb
        self.proj = scorer.proj
        self.out = scorer.out
        self.cand_pos = scorer.cand_pos
        if self.cand_pos:
            self.cand_pos_emb = scorer.cand_pos_emb
            self.cand_pos_gate = scorer.cand_pos_gate

    def forward(
        self,
        input_ids: torch.Tensor,      # (B,L)
        attention_mask: torch.Tensor,  # (B,L)
        starts: torch.Tensor,          # (B,W)
        ends: torch.Tensor,            # (B,W)
        cand_ids: torch.Tensor,        # (B,W,K,S)
        cand_mask: torch.Tensor,       # (B,W,K,S)
    ) -> torch.Tensor:
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        h_span = SpanScorer.pool_spans(hidden, starts, ends)  # (B,W,H)
        B, W, H = h_span.shape
        K = cand_ids.shape[2]
        ce = self.emb(cand_ids)  # (B,W,K,S,H)
        m = cand_mask.unsqueeze(-1).to(ce.dtype)
        if self.cand_pos:
            S = cand_ids.shape[-1]
            pos = torch.arange(S, device=cand_ids.device)
            ce = ce + self.cand_pos_emb(pos).to(ce.dtype).view(1, 1, 1, S, H)
            # 位置ごとの重み（平均の可換性を壊す。ゼロ初期化 -> 0.5 一様）
            w = torch.sigmoid(self.cand_pos_gate(pos).to(ce.dtype)).view(1, 1, 1, S, 1)
            m = m * w
        ce = (ce * m).sum(3) / m.sum(3).clamp(min=1.0)
        hs = h_span.unsqueeze(2).expand(-1, -1, K, -1)
        feats = torch.cat([hs, ce, hs * ce], dim=-1)
        return self.out(self.proj(feats)).squeeze(-1)


SCRATCH_ARCHS = {
    # 実機用（現行）
    "scratch-small": dict(
        hidden_size=384, num_hidden_layers=6, num_attention_heads=6,
        intermediate_size=1536,
    ),
    # Phase 4 の上限モデル（幅は同じで層だけ 2 倍）
    "scratch-12l": dict(
        hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
        intermediate_size=1536,
    ),
    # 幅を 2 倍にした比較用（レイテンシ予算が許せば実機候補）
    "scratch-6l768": dict(
        hidden_size=768, num_hidden_layers=6, num_attention_heads=12,
        intermediate_size=3072,
    ),
}


def build_encoder(arch: str, vocab_size: int, model_name: str = ""):
    """arch からエンコーダを組み立てる（学習・評価・書き出しで共用）。"""
    if arch in SCRATCH_ARCHS:
        from transformers import BertConfig, BertModel

        cfg = BertConfig(
            vocab_size=vocab_size,
            max_position_embeddings=192,
            type_vocab_size=1,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
            **SCRATCH_ARCHS[arch],
        )
        return BertModel(cfg)
    from transformers import AutoModel

    return AutoModel.from_pretrained(model_name)
