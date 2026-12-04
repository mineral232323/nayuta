"""Phase 1: 非自己回帰（1 パス / BERT 系）表記文リランカー（Surface Cross-Encoder）。

1 段目（単語ラティス + bigram + 読みベース SpanScorer）が生成した上位 K 候補の
「変換済み表記文（漢字列）」を、小型の文字レベル BERT で 1 回のバッチ forward で採点する。

入力:
  ``[CLS] <直前の確定済み文脈（末尾最大 64 文字）> [SEP] <候補表記文（先頭最大 64 文字）> [SEP]``
出力:
  ``scores: (B,)`` — 各候補の自然さスコア（大きいほど自然）

推論時のスコア統合式（学習時と 100% 一致させる）:
  ``final_cost(k) = stage1_cost(k) - gamma * scores[k]``
  （最小コストの候補を 1 位にする）

将来の Phase 2（表記ベース Refiner / B=1 局所修正）では、このバックボーン
``self.encoder`` の全トークン出力 ``last_hidden_state`` にスパン採点ヘッドを
追加することで、1 モデル 2 ヘッドへ拡張できる構造にしている。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.scorer import CharVocab, build_encoder

MAX_CTX_LEN = 64
MAX_SURF_LEN = 64
PRETRAINED_NAME = "tohoku-nlp/bert-base-japanese-char-v3"

# 事前学習済み層切り出し生徒（先頭 n 層だけ残す）。
# 埋め込みと先頭層の重みは事前学習のまま使えるので、SVD 初期化なしで蒸留を始められる。
PRETRAINED_LAYER_ARCHS = {
    "pretrained-1l": 1,
    "pretrained-2l": 2,
    "pretrained-3l": 3,
    "pretrained-4l": 4,
}


def encode_surface_batch(
    ctx: str,
    surfaces: Sequence[str],
    vocab: CharVocab,
    *,
    max_ctx: int = MAX_CTX_LEN,
    max_surf: int = MAX_SURF_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """1 文の候補表記群を ``(K, L)`` の ``input_ids`` / ``attention_mask`` に変換する。"""
    ctx_ids = vocab.encode(ctx[-max_ctx:]) if ctx else []
    seqs: List[List[int]] = []
    max_len = 1
    for surf in surfaces:
        surf_ids = vocab.encode(surf[:max_surf])
        seq = [vocab.cls] + ctx_ids + [vocab.sep] + surf_ids + [vocab.sep]
        seqs.append(seq)
        if len(seq) > max_len:
            max_len = len(seq)

    k = len(seqs)
    input_ids = np.full((k, max_len), vocab.pad, dtype=np.int64)
    attention_mask = np.zeros((k, max_len), dtype=np.int64)
    for i, seq in enumerate(seqs):
        n = len(seq)
        input_ids[i, :n] = seq
        attention_mask[i, :n] = 1
    return input_ids, attention_mask


class SurfaceReranker(nn.Module):
    """表記文全体を読んで自然さスコア（スカラー）を返す文字レベル BERT リランカー。"""

    def __init__(
        self,
        encoder: nn.Module,
        hidden: int,
        dropout: float = 0.1,
        init_gamma: float = 1.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.hidden = hidden
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # 推論統合重み gamma = softplus(raw_gamma) > 0
        inv = float(np.log(np.expm1(max(init_gamma, 1e-3))))
        self.raw_gamma = nn.Parameter(torch.tensor(inv, dtype=torch.float32))

    @property
    def gamma(self) -> torch.Tensor:
        return F.softplus(self.raw_gamma)

    def encode_hidden(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """全トークンの隠れ状態 (B, L, H) を返す（Phase 2 の Refiner ヘッドでも共用）。"""
        return self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """各表記文の自然さスコア (B,) を返す。"""
        h = self.encode_hidden(input_ids, attention_mask)
        cls = h[:, 0, :]  # (B, H)
        return self.head(cls).squeeze(-1)  # (B,)


def init_student_embeddings_svd(
    student: SurfaceReranker,
    teacher_model_name: str = PRETRAINED_NAME,
) -> None:
    """事前学習済み 12 層文字 BERT の単語埋め込み（7027×768）を SVD で圧縮し、
    生徒（hidden=384）の初期文字埋め込みへ転写する。

    ランダム初期化のまま少量データで学習すると低頻度漢字の表現が育ちにくいため、
    漢字の意味空間を初期値として与える。
    """
    from transformers import AutoModel

    teacher = AutoModel.from_pretrained(teacher_model_name)
    with torch.no_grad():
        w = teacher.embeddings.word_embeddings.weight.detach().float()  # (V, 768)
        s_emb = student.encoder.embeddings.word_embeddings.weight
        v_s, h_s = s_emb.shape
        v = min(v_s, w.shape[0])
        if w.shape[1] == h_s:
            s_emb[:v].copy_(w[:v])
        else:
            # 中心化後に上位 h_s 主成分へ射影（ノルムスケールを揃える）
            mean = w[:v].mean(dim=0, keepdim=True)
            wc = w[:v] - mean
            u, s, _vt = torch.linalg.svd(wc, full_matrices=False)
            proj = u[:, :h_s] * s[:h_s].unsqueeze(0)
            # 元の標準偏差に合わせる
            scale = w[:v].std() / proj.std().clamp(min=1e-6)
            s_emb[:v].copy_(proj * scale)
    del teacher


def truncate_encoder_layers(encoder: nn.Module, n_layers: int) -> nn.Module:
    """事前学習済み ``BertModel`` の先頭 ``n_layers`` 層だけを残す（in-place）。"""
    layers = list(encoder.encoder.layer)
    if n_layers <= 0 or n_layers > len(layers):
        raise ValueError(f"n_layers={n_layers} が層数 {len(layers)} の範囲外です")
    # 残す層より後ろを捨てる。config も合わせないと ONNX 書き出し時の
    # 位置埋め込み利用長などが食い違う（transformers は config を見て forward する）。
    encoder.encoder.layer = nn.ModuleList(layers[:n_layers])
    encoder.config.num_hidden_layers = n_layers
    return encoder


def build_surface_reranker(
    arch: str,
    vocab_size: int = 7027,
    model_name: str = PRETRAINED_NAME,
    dropout: float = 0.1,
    init_gamma: float = 1.0,
) -> SurfaceReranker:
    """``arch`` からモデルを構築する。

    - ``pretrained``: 12 層事前学習済み char-BERT をそのまま使う（教師モデル）
    - ``pretrained-{1,2,3,4}l``: 事前学習済みの先頭 n 層だけを切り出した生徒
    - ``scratch-small`` / ``scratch-tiny``: ランダム初期化の生徒
    """
    if arch == "scratch-tiny":
        from transformers import BertConfig, BertModel

        cfg = BertConfig(
            vocab_size=vocab_size,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=1024,
            max_position_embeddings=256,
        )
        encoder = BertModel(cfg)
    elif arch in PRETRAINED_LAYER_ARCHS:
        # 事前学習済み重みをロードしてから先頭 n 層へ切り詰める。
        # 埋め込み・先頭層は学習済みのまま使うので --init-svd は不要。
        encoder = build_encoder("pretrained", vocab_size, model_name)
        truncate_encoder_layers(encoder, PRETRAINED_LAYER_ARCHS[arch])
    else:
        encoder = build_encoder(arch, vocab_size, model_name)
    hidden = int(encoder.config.hidden_size)
    return SurfaceReranker(encoder, hidden, dropout=dropout, init_gamma=init_gamma)


class OnnxSurfaceReranker:
    """ONNX Runtime で ``surface_reranker.onnx`` を実行する推論ラッパー。"""

    def __init__(
        self,
        onnx_path: str,
        vocab_path: str,
        *,
        threads: int = 2,
        gamma: float = 1.0,
        providers: Optional[Sequence[str]] = None,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            onnx_path,
            sess_options=opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )
        self.vocab = CharVocab(vocab_path)
        self.gamma = float(gamma)

        # ONNX メタデータに gamma が保存されていれば読み取る（明示引数より低優先の基準用）
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        self.meta_gamma: Optional[float] = (
            float(meta["gamma"]) if "gamma" in meta else None
        )

    def score(self, ctx: str, surfaces: Sequence[str]) -> np.ndarray:
        """候補表記リストの自然さスコア ``(K,)`` を返す。"""
        if not surfaces:
            return np.zeros((0,), dtype=np.float32)
        input_ids, attention_mask = encode_surface_batch(ctx, surfaces, self.vocab)
        out = self.sess.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def rerank(
        self,
        ctx: str,
        candidates: Sequence[Tuple[str, float]],
        *,
        top_k: int = 8,
        margin_threshold: float = 0.0,
        gamma: Optional[float] = None,
    ) -> Tuple[List[Tuple[str, float]], bool]:
        """確信度ゲート付き 2 段目再ランク。

        Args:
            ctx: 直前の確定済み文脈文字列
            candidates: 1 段目の重複除去済み ``(surface, stage1_cost)`` 昇順リスト
            top_k: 2 段目で採点する上位候補数
            margin_threshold: ``cost[1] - cost[0] >= threshold`` ならスキップ（<=0 で常時実行）
            gamma: 2 段目スコアの重み（None なら ``self.gamma``）

        Returns:
            ``(再ランク後の (surface, final_cost) リスト, 2段目が発火したか)``
        """
        if len(candidates) <= 1:
            return list(candidates), False

        if margin_threshold > 0.0:
            margin = candidates[1][1] - candidates[0][1]
            if margin >= margin_threshold:
                return list(candidates), False

        g = self.gamma if gamma is None else float(gamma)
        head = list(candidates[:top_k])
        tail = list(candidates[top_k:])
        scores = self.score(ctx, [s for s, _ in head])
        rescored = [
            (surf, float(cost) - g * float(sc))
            for (surf, cost), sc in zip(head, scores)
        ]
        rescored.sort(key=lambda x: x[1])
        return rescored + tail, True
