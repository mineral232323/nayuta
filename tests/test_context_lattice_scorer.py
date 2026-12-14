"""Dual-Encoder 文脈付きラティス採点（``train/context_lattice_scorer.py``）の単体テスト。

``unittest`` だけで完結させる（外部テストフレームワーク不要）。検証内容:

- **辞書ラティスの保持**: 出力経路の弧がすべて ``by_start`` の弧と一致し、
  自由分割が混ざらないこと
- **ContextEncoder は 1 文 1 回**: forward フックで回数が厳密に 1 であること
  （候補数・スパン数を変えても変わらない）
- **オフセットとスパンの整合**: `0 <= s < e <= len(read)`、`h_read[s]` /
  `h_read[e-1]` / `h_left` の切り出し位置がずれないこと、空入力・1 文字・
  長い入力（> 48 文字）・1 文字 ``unk`` 弧の扱い
- **対称 INT8 量子化**: 全ゼロベクトル（0 除算しない）・大きな値（クリップ）・
  FP32 と INT8 の内積の再現性
- **``UserDictionary`` のゼロショット注入**: 未知の `(読み, 表記)` を
  ``by_start`` に足しても分割が壊れず、``WordEncoder(word_id=0)`` の
  フォールバックで採点されること
- **ONNX 書き出し**が torch と数値一致すること（動的形状のまま）

実行:
    .venv/bin/python -m unittest tests/test_context_lattice_scorer.py -v
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import lattice_v4  # noqa: E402
from train.context_lattice_scorer import (  # noqa: E402
    ContextEncoder,
    ContextLatticeScorer,
    PosIdHelper,
    WordEmbeddingTable,
    WordEncoder,
    WordEntry,
    WordInputBuilder,
    convert_with_context,
    dequantize_int8,
    encode_context_input,
    export_context_encoder_onnx,
    lexicon_entries,
    quantize_int8,
    score_lattice_with_context,
)
from train.conv import Candidate  # noqa: E402
from train.scorer import CharVocab  # noqa: E402

VOCAB_PATH = "android/app/src/main/assets/model/vocab.txt"

# テスト用の小さい辞書（読み -> 表記候補）。実辞書を読むと重いので合成する。
TINY_LEXICON: dict = {
    "きょう": [("今日", 3.0), ("京", 8.0)],
    "は": [("は", 1.0)],
    "かいしゃ": [("会社", 3.5), ("社会", 4.0), ("貝社", 9.0)],
    "に": [("に", 1.2)],
    "いく": [("行く", 3.2), ("逝く", 9.5)],
    "がっこう": [("学校", 3.1)],
    "え": [("絵", 2.5)],
    "かく": [("書く", 3.3), ("描く", 4.1)],
}


class FakeLexicon:
    """`NdictLexicon` と同じ `entries` / `max_len` / `unk_cost` を持つ最小の辞書。"""

    def __init__(self, table: dict, unk_cost: float = 25.0) -> None:
        self.entries = {
            reading: [Candidate(s, 0, c) for s, c in cands]
            for reading, cands in table.items()
        }
        self.max_len = max(len(r) for r in table)
        self.unk_cost = unk_cost


def build_by_start(read: str, lex: FakeLexicon):
    """読みからラティスを作る（`lattice_v4.build_arcs` を使う）。"""
    spans = []
    for i in range(len(read)):
        for j in range(i + 1, min(len(read), i + lex.max_len) + 1):
            cands = lex.entries.get(read[i:j])
            if cands:
                spans.append((i, j, cands))
    return lattice_v4.build_arcs(
        read,
        spans,
        max_span_len=min(lex.max_len, lattice_v4.MAX_SPAN_LEN),
        max_candidates=lattice_v4.MAX_CANDIDATES,
        unk_cost=lex.unk_cost,
        dedup_unk=True,
    )


def build_scorer(
    *,
    table: WordEmbeddingTable | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    quantize_table: bool = False,
    max_ctx: int = 64,
    max_read: int = 128,
    num_layers: int = 2,
    n_word_ids: int = 0,
) -> ContextLatticeScorer:
    """小さいモデル一式を組み立てる（乱数固定）。"""
    torch.manual_seed(0)
    vocab = CharVocab(VOCAB_PATH)
    ctx_enc = ContextEncoder(
        vocab.size,
        d_model=64,
        nhead=4,
        dim_feedforward=128,
        num_layers=num_layers,
        max_ctx=max_ctx,
        max_read=max_read,
        max_seq_len=256,
        d_local=32,
        d_global=32,
    )
    word_enc = WordEncoder(
        vocab.size,
        d_model=48,
        d_local=32,
        d_global=32,
        n_word_ids=n_word_ids,
        max_surface_len=16,
        max_reading_len=32,
    )
    if table is None:
        table = WordEmbeddingTable.build(
            word_enc,
            WordInputBuilder(vocab, max_surface_len=16, max_reading_len=32),
            lexicon_entries(FakeLexicon(TINY_LEXICON)),
            quantize=quantize_table,
        )
    return ContextLatticeScorer(
        ctx_enc,
        word_enc,
        table,
        vocab=vocab,
        alpha=alpha,
        beta=beta,
        pos_helper=PosIdHelper(use_sudachi=False),
    )


class Counter:
    """`nn.Module` の forward 呼び出し回数を数えるフック。"""

    def __init__(self, module: torch.nn.Module) -> None:
        self.count = 0
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, *_args: object) -> None:
        self.count += 1

    def close(self) -> None:
        self.handle.remove()


# ---------------------------------------------------------------------------
# 1. ラティスの保持
# ---------------------------------------------------------------------------


class TestLatticePreservation(unittest.TestCase):
    """辞書ラティスの構造が採点で変わらないこと。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lex = FakeLexicon(TINY_LEXICON)
        cls.scorer = build_scorer()
        cls.read = "きょうはかいしゃにいく"

    def test_paths_are_subset_of_lattice(self) -> None:
        """出力経路の全弧が `by_start` に存在し、0 -> n を隙間なく覆うこと。"""
        n, by_start = build_by_start(self.read, self.lex)
        paths = convert_with_context("あしたは", self.read, by_start, self.scorer, n=n)
        self.assertTrue(paths)
        allowed = {
            (a.start, a.end, a.cand.surface)
            for arcs in by_start.values()
            for a in arcs
        }
        for path in paths:
            pos = 0
            for a in path:
                self.assertEqual(a.start, pos, "経路に隙間がある")
                self.assertIn((a.start, a.end, a.cand.surface), allowed)
                self.assertLess(a.start, a.end)
                pos = a.end
            self.assertEqual(pos, n, "経路が末尾に届いていない")

    def test_extra_only_targets_lattice_arcs(self) -> None:
        """`extra` のキー・表記がラティスの弧に限定されること（自由分割なし）。"""
        n, by_start = build_by_start(self.read, self.lex)
        res = score_lattice_with_context("あしたは", self.read, by_start, self.scorer)
        spans = {(a.start, a.end) for arcs in by_start.values() for a in arcs}
        for (s, e), scores in res.extra.items():
            self.assertIn((s, e), spans)
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(e, n)
        # 経路を変えないこと（構造は不変）
        self.assertEqual(len(by_start), len(build_by_start(self.read, self.lex)[1]))

    def test_alpha_beta_zero_gives_zero_cost(self) -> None:
        """`alpha=beta=0` なら追加コストが全弧 0（= 従来の Stage 1 と同じ探索）。"""
        scorer = build_scorer(alpha=0.0, beta=0.0)
        _n, by_start = build_by_start(self.read, self.lex)
        res = score_lattice_with_context("", self.read, by_start, scorer)
        self.assertTrue(res.extra)
        for scores in res.extra.values():
            for value in scores.values():
                self.assertAlmostEqual(value, 0.0, places=6)


# ---------------------------------------------------------------------------
# 2. ContextEncoder は 1 文 1 回
# ---------------------------------------------------------------------------


class TestContextEncoderCalledOnce(unittest.TestCase):
    """文脈エンコーダの forward が 1 文につき厳密に 1 回であること。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lex = FakeLexicon(TINY_LEXICON)
        cls.scorer = build_scorer()

    def _count(self, read: str, ctx: str = "") -> int:
        counter = Counter(self.scorer.context_encoder)
        try:
            _n, by_start = build_by_start(read, self.lex)
            res = score_lattice_with_context(ctx, read, by_start, self.scorer)
            self.assertEqual(res.stats["n_context_forward"], 1)
        finally:
            counter.close()
        return counter.count

    def test_single_forward_for_short_sentence(self) -> None:
        self.assertEqual(self._count("きょうは"), 1)

    def test_single_forward_regardless_of_candidate_count(self) -> None:
        """候補数・スパン数が増えても forward は 1 回だけ。"""
        counts = [
            self._count("きょうはかいしゃにいく"),
            self._count("きょうはかいしゃにいくがっこうえかく"),
        ]
        self.assertEqual(counts, [1, 1])

    def test_convert_does_not_call_encoder_twice(self) -> None:
        counter = Counter(self.scorer.context_encoder)
        try:
            n, by_start = build_by_start("きょうはかいしゃにいく", self.lex)
            convert_with_context("", "きょうはかいしゃにいく", by_start, self.scorer, n=n)
        finally:
            counter.close()
        self.assertEqual(counter.count, 1)


# ---------------------------------------------------------------------------
# 3. オフセットとスパンの整合
# ---------------------------------------------------------------------------


class TestSpanAlignment(unittest.TestCase):
    """`h_read[s]` / `h_read[e-1]` / `h_left` の切り出し位置の検証。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lex = FakeLexicon(TINY_LEXICON)
        cls.scorer = build_scorer()
        cls.read = "きょうはかいしゃにいく"
        cls.ctx = "あしたは"

    def test_local_vector_matches_manual_gather(self) -> None:
        """`v_ctx_local` が `h_read[s]`/`h_read[e-1]`/`h_left` から作られること。"""
        enc = self.scorer.context_encoder
        _n, by_start = build_by_start(self.read, self.lex)
        res = score_lattice_with_context(self.ctx, self.read, by_start, self.scorer)
        spans = sorted(res.extra.keys())
        ids, off, _used = encode_context_input(
            self.scorer.vocab, self.ctx, self.read, max_ctx=64, max_read=128
        )
        # オフセットが [SEP] ではなく読み先頭文字を正しく指していることを検証
        self.assertEqual(ids[off - 1], self.scorer.vocab.sep)
        self.assertEqual(ids[off], self.scorer.vocab.encode(self.read[0])[0])
        input_ids = torch.tensor([ids], dtype=torch.long)
        attn = torch.ones_like(input_ids)
        with torch.no_grad():
            hidden = enc.encode_hidden(input_ids, attn)[0]
            expected = torch.cat(
                [
                    torch.stack([hidden[off + s] for s, _e in spans]),
                    torch.stack([hidden[off + e - 1] for _s, e in spans]),
                    torch.stack([hidden[off + s - 1] for s, _e in spans]),
                ],
                dim=-1,
            )
            expected = torch.nn.functional.normalize(enc.local_proj(expected), dim=-1)
            got, _g = enc(
                input_ids,
                attn,
                torch.tensor([off]),
                torch.tensor([[s for s, _e in spans]]),
                torch.tensor([[e for _s, e in spans]]),
            )
        self.assertEqual(got.shape[1], len(spans))
        self.assertEqual(got.shape[-1], enc.d_local)
        self.assertLess(float((got[0] - expected).abs().max()), 1e-5)

    def test_span_bounds(self) -> None:
        """すべてのスパンが `0 <= s < e <= len(read)` を満たすこと。"""
        _n, by_start = build_by_start(self.read, self.lex)
        res = score_lattice_with_context(self.ctx, self.read, by_start, self.scorer)
        for s, e in res.extra:
            self.assertGreaterEqual(s, 0)
            self.assertLess(s, e)
            self.assertLessEqual(e, len(self.read))

    def test_empty_input(self) -> None:
        """空の読み・空ラティスでは forward を呼ばず空の `extra` を返す。"""
        res = score_lattice_with_context("", "", {}, self.scorer)
        self.assertEqual(res.extra, {})
        self.assertEqual(res.stats["n_context_forward"], 0)

    def test_single_char_input(self) -> None:
        """1 文字の読みでも 1 スパンとして採点できること。"""
        _n, by_start = build_by_start("え", self.lex)
        res = score_lattice_with_context("", "え", by_start, self.scorer)
        self.assertIn((0, 1), res.extra)
        self.assertEqual(res.stats["n_context_forward"], 1)

    def test_long_input(self) -> None:
        """> 48 文字の長い読みでも全スパンを採点できること（max_read=128）。"""
        read = "きょうはかいしゃにいく" * 5
        self.assertGreater(len(read), 48)
        _n, by_start = build_by_start(read, self.lex)
        res = score_lattice_with_context("", read, by_start, self.scorer)
        self.assertEqual(res.stats["n_arcs_unscored"], 0)
        self.assertGreater(res.stats["n_unique_spans"], 0)
        for _s, e in res.extra:
            self.assertLessEqual(e, len(read))

    def test_long_input_truncated_by_max_read(self) -> None:
        """`max_read` を超えた弧は採点対象から外れ、コストは付かないこと。"""
        scorer = build_scorer(max_read=8)
        read = "きょうはかいしゃにいく" * 3
        _n, by_start = build_by_start(read, self.lex)
        res = score_lattice_with_context("", read, by_start, scorer)
        self.assertGreater(res.stats["n_arcs_unscored"], 0)
        for _s, e in res.extra:
            self.assertLessEqual(e, 8)

    def test_oov_unk_arc_is_scored(self) -> None:
        """辞書に無い 1 文字（`unk` 弧）もフォールバックで採点されること。"""
        read = "ゔ"
        n, by_start = lattice_v4.build_arcs(
            read,
            [],
            max_span_len=24,
            max_candidates=8,
            unk_cost=25.0,
            dedup_unk=True,
        )
        self.assertEqual(n, 1)
        self.assertTrue(by_start[0])
        res = score_lattice_with_context("", read, by_start, self.scorer)
        self.assertIn((0, 1), res.extra)
        self.assertIn(read, res.extra[(0, 1)])
        self.assertGreaterEqual(res.stats["n_words_unknown"], 1)


# ---------------------------------------------------------------------------
# 4. 対称 INT8 量子化
# ---------------------------------------------------------------------------


class TestInt8Quantization(unittest.TestCase):
    """`quantize_int8` / `dequantize_int8` の境界条件。"""

    def test_all_zero_vector(self) -> None:
        """全ゼロ行でもスケールが 0 にならず、NaN/Inf を出さないこと。"""
        m = np.zeros((3, 8), dtype=np.float32)
        q, scale = quantize_int8(m)
        self.assertTrue(np.all(scale > 0))
        self.assertEqual(q.dtype, np.int8)
        self.assertTrue(np.all(q == 0))
        back = dequantize_int8(q, scale)
        self.assertFalse(np.isnan(back).any())
        self.assertFalse(np.isinf(back).any())
        self.assertTrue(np.allclose(back, 0.0))

    def test_large_values_are_clipped(self) -> None:
        """極端に大きな値でも int8 の範囲に収まり、誤差がスケール以内に収まること。"""
        m = np.array([[1e6, -1e6, 0.0, 3.0]], dtype=np.float32)
        q, scale = quantize_int8(m)
        self.assertLessEqual(int(q.max()), 127)
        self.assertGreaterEqual(int(q.min()), -127)
        back = dequantize_int8(q, scale)
        self.assertLessEqual(float(np.abs(back - m).max()), float(scale.max()) + 1e-6)

    def test_dot_product_fidelity(self) -> None:
        """FP32 の内積と INT8 復元後の内積がほぼ一致すること。"""
        rng = np.random.default_rng(0)
        m = rng.standard_normal((128, 64)).astype(np.float32)
        ctx = rng.standard_normal(64).astype(np.float32)
        q, scale = quantize_int8(m)
        approx = dequantize_int8(q, scale) @ ctx
        exact = m @ ctx
        rel = np.abs(approx - exact) / np.maximum(np.abs(exact), 1e-6)
        self.assertLess(float(np.median(rel)), 1e-2)
        cos = float(
            np.dot(approx, exact) / (np.linalg.norm(approx) * np.linalg.norm(exact))
        )
        self.assertGreater(cos, 0.999)

    def test_table_fp32_and_int8_agree(self) -> None:
        """同じ重みから作った FP32 / INT8 テーブルの参照値がほぼ一致すること。"""
        vocab = CharVocab(VOCAB_PATH)
        torch.manual_seed(0)
        enc = WordEncoder(vocab.size, d_model=48, d_local=32, d_global=32)
        builder = WordInputBuilder(vocab)
        entries = lexicon_entries(FakeLexicon(TINY_LEXICON))
        fp32 = WordEmbeddingTable.build(enc, builder, entries)
        int8 = WordEmbeddingTable.build(enc, builder, entries, quantize=True)
        self.assertTrue(int8.quantized)
        self.assertEqual(int8.local.dtype, np.int8)
        self.assertEqual(int8.bytes_per_word, 32 + 32 + 8)
        lo32, gl32 = fp32.vectors(range(len(entries)))
        lo8, gl8 = int8.vectors(range(len(entries)))
        self.assertLess(float(np.abs(lo32 - lo8).max()), 2e-2)
        self.assertLess(float(np.abs(gl32 - gl8).max()), 2e-2)


# ---------------------------------------------------------------------------
# 5. UserDictionary のゼロショット注入
# ---------------------------------------------------------------------------


class TestUserDictionaryZeroShot(unittest.TestCase):
    """辞書に無い語を注入しても分割が壊れず、`word_id=0` で採点されること。"""

    def setUp(self) -> None:
        self.lex = FakeLexicon(TINY_LEXICON)
        self.scorer = build_scorer()
        self.read = "きょうはかいしゃにいく"
        self.new_reading = "かいしゃ"
        self.new_surface = "海社"  # 辞書に無い表記

    def test_table_misses_novel_word(self) -> None:
        """新語はテーブルに無い（= フォールバック経路に入る）。"""
        self.assertFalse(self.scorer.table.has((self.new_reading, self.new_surface)))

    def test_injected_arc_is_scored_via_fallback(self) -> None:
        """注入した弧が `WordEncoder(word_id=0)` で採点されること。"""
        _n, by_start = build_by_start(self.read, self.lex)
        # ユーザー辞書の注入（`by_start` に弧を足すだけ。自由分割はしない）
        start = self.read.index(self.new_reading)
        end = start + len(self.new_reading)
        user_arc = lattice_v4.Arc(
            start, end, Candidate(self.new_surface, 0, 2.0), 0.0
        )
        by_start[start].append(user_arc)

        res = score_lattice_with_context("", self.read, by_start, self.scorer)
        self.assertIn((start, end), res.extra)
        self.assertIn(self.new_surface, res.extra[(start, end)])
        self.assertGreaterEqual(res.stats["n_words_unknown"], 1)

        # フォールバックのベクトルが `word_id=0` の WordEncoder 出力と一致すること
        vocab = self.scorer.vocab
        builder = WordInputBuilder(vocab, max_surface_len=16, max_reading_len=32)
        entry = WordEntry(
            reading=self.new_reading,
            surface=self.new_surface,
            pos_id=self.scorer.pos_helper.id_of(self.new_surface),
            prior_cost=2.0,
            word_id=0,
        )
        feats = builder.encode([entry])
        with torch.no_grad():
            v_l, _v_g = self.scorer.word_encoder(**feats)
        got_l, _got_g = self.scorer._word_vectors([entry])
        self.assertLess(float((got_l[0] - v_l[0]).abs().max()), 1e-6)

    def test_segmentation_preserved_with_user_dictionary(self) -> None:
        """注入しても経路が `by_start` の弧だけで構成されること。"""
        _n, by_start = build_by_start(self.read, self.lex)
        start = self.read.index(self.new_reading)
        end = start + len(self.new_reading)
        by_start[start].append(
            lattice_v4.Arc(start, end, Candidate(self.new_surface, 0, 2.0), 0.0)
        )
        allowed = {
            (a.start, a.end, a.cand.surface)
            for arcs in by_start.values()
            for a in arcs
        }
        paths = convert_with_context("", self.read, by_start, self.scorer)
        self.assertTrue(paths)
        for path in paths:
            pos = 0
            for a in path:
                self.assertEqual(a.start, pos)
                self.assertIn((a.start, a.end, a.cand.surface), allowed)
                pos = a.end
            self.assertEqual(pos, len(self.read))

    def test_novel_word_can_win(self) -> None:
        """人為的に強く加点すれば新語が 1 位になり得ること（採点が効いている証拠）。"""
        _n, by_start = build_by_start(self.read, self.lex)
        start = self.read.index(self.new_reading)
        end = start + len(self.new_reading)
        by_start[start].append(
            lattice_v4.Arc(start, end, Candidate(self.new_surface, 0, 100.0), 0.0)
        )
        res = score_lattice_with_context("", self.read, by_start, self.scorer)
        # 新語の追加コストだけを大量に下げる（= 加点）して探索する
        extra = {k: dict(v) for k, v in res.extra.items()}
        extra[(start, end)][self.new_surface] = -1e6
        paths = lattice_v4.beam_search(
            len(self.read), by_start, beam=32, want=4, extra=extra
        )
        top = "".join(a.cand.surface for a in paths[0])
        self.assertIn(self.new_surface, top)


# ---------------------------------------------------------------------------
# 6. 語エンコーダの性質
# ---------------------------------------------------------------------------


class TestWordEncoder(unittest.TestCase):
    """位置感度・word_id dropout・事前計算の一貫性。"""

    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(0)
        cls.vocab = CharVocab(VOCAB_PATH)
        cls.enc = WordEncoder(
            cls.vocab.size, d_model=48, d_local=32, d_global=32, n_word_ids=16,
            word_id_dropout=0.5,
        )
        cls.builder = WordInputBuilder(cls.vocab, n_word_ids=16)
        cls.enc.eval()

    def _vec(self, surface: str, reading: str, word_id: int = 0):
        entry = WordEntry(reading=reading, surface=surface, word_id=word_id)
        with torch.no_grad():
            return self.enc(**self.builder.encode([entry]))

    def test_anagrams_differ(self) -> None:
        """`会社` と `社会` は同じ読みでも別ベクトルになること。"""
        a_l, a_g = self._vec("会社", "かいしゃ")
        b_l, b_g = self._vec("社会", "かいしゃ")
        self.assertGreater(float((a_l - b_l).abs().max()), 1e-3)
        self.assertGreater(float((a_g - b_g).abs().max()), 1e-3)

    def test_same_word_is_stable(self) -> None:
        """同じ入力なら同じ出力（決定論的であること）。"""
        a_l, a_g = self._vec("会社", "かいしゃ")
        b_l, b_g = self._vec("会社", "かいしゃ")
        self.assertLess(float((a_l - b_l).abs().max()), 1e-7)
        self.assertLess(float((a_g - b_g).abs().max()), 1e-7)

    def test_normalized_outputs(self) -> None:
        """出力が L2 正規化されていること（内積が [-1, 1] に収まる）。"""
        v_l, v_g = self._vec("会社", "かいしゃ")
        self.assertAlmostEqual(float(v_l.norm()), 1.0, places=5)
        self.assertAlmostEqual(float(v_g.norm()), 1.0, places=5)

    def test_word_id_dropout_keeps_shape(self) -> None:
        """word_id dropout（学習時）でも形状と有限性が保たれること。"""
        self.enc.train()
        try:
            entry = WordEntry(reading="かいしゃ", surface="会社", word_id=5)
            feats = self.builder.encode([entry])
            out_l, out_g = self.enc(**feats)
        finally:
            self.enc.eval()
        self.assertEqual(tuple(out_l.shape), (1, 32))
        self.assertTrue(torch.isfinite(out_l).all())
        self.assertTrue(torch.isfinite(out_g).all())

    def test_unknown_word_id_maps_to_unk(self) -> None:
        """`word_id` が範囲外でも UNK(0) に落ちて動くこと。"""
        entry = WordEntry(reading="かいしゃ", surface="海社", word_id=9999)
        with torch.no_grad():
            out_l, _out_g = self.enc(**self.builder.encode([entry]))
        self.assertTrue(torch.isfinite(out_l).all())


# ---------------------------------------------------------------------------
# 7. テーブルとスコアラの統合
# ---------------------------------------------------------------------------


class TestTableAndScorer(unittest.TestCase):
    """事前計算テーブルの整合性とスコアラの基本性質。"""

    def test_build_matches_direct_encoder(self) -> None:
        """テーブルの行がエンコーダの直接出力と一致すること。"""
        vocab = CharVocab(VOCAB_PATH)
        torch.manual_seed(0)
        enc = WordEncoder(vocab.size, d_model=48, d_local=32, d_global=32)
        builder = WordInputBuilder(vocab)
        entries = lexicon_entries(FakeLexicon(TINY_LEXICON))
        table = WordEmbeddingTable.build(enc, builder, entries)
        self.assertEqual(len(table), len(entries))
        enc.eval()  # 事前計算は eval 固定なので、比較側も eval にそろえる
        with torch.no_grad():
            v_l, v_g = enc(**builder.encode(entries))
        lo, gl = table.vectors(range(len(entries)))
        self.assertLess(float(np.abs(lo - v_l.numpy()).max()), 1e-6)
        self.assertLess(float(np.abs(gl - v_g.numpy()).max()), 1e-6)

    def test_save_and_load_roundtrip(self) -> None:
        """`save` / `load` で INT8 のスケールまで復元できること。"""
        vocab = CharVocab(VOCAB_PATH)
        torch.manual_seed(0)
        enc = WordEncoder(vocab.size, d_model=48, d_local=32, d_global=32)
        builder = WordInputBuilder(vocab)
        entries = lexicon_entries(FakeLexicon(TINY_LEXICON))
        table = WordEmbeddingTable.build(enc, builder, entries, quantize=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "words.npz")
            table.save(path)
            loaded = WordEmbeddingTable.load(path)
        self.assertTrue(loaded.quantized)
        self.assertEqual(len(loaded), len(table))
        lo_a, gl_a = table.vectors([0, 1, 2])
        lo_b, gl_b = loaded.vectors([0, 1, 2])
        self.assertTrue(np.allclose(lo_a, lo_b))
        self.assertTrue(np.allclose(gl_a, gl_b))

    def test_lexicon_entries_carry_prior_and_pos(self) -> None:
        """辞書エントリに事前コストと品詞 id が入ること。"""
        entries = lexicon_entries(
            FakeLexicon(TINY_LEXICON), pos_helper=PosIdHelper(use_sudachi=False)
        )
        self.assertTrue(entries)
        by_key = {e.key: e for e in entries}
        self.assertAlmostEqual(by_key[("かいしゃ", "会社")].prior_cost, 3.5)
        for e in entries:
            self.assertGreaterEqual(e.pos_id, 0)
            self.assertLess(e.pos_id, 16)

    def test_quantized_table_is_used_in_scoring(self) -> None:
        """INT8 テーブルでも採点が成立し、有限値が返ること。"""
        scorer = build_scorer(quantize_table=True)
        self.assertTrue(scorer.table.quantized)
        _n, by_start = build_by_start("きょうはかいしゃにいく", FakeLexicon(TINY_LEXICON))
        res = score_lattice_with_context(
            "", "きょうはかいしゃにいく", by_start, scorer
        )
        self.assertTrue(res.extra)
        for scores in res.extra.values():
            for value in scores.values():
                self.assertTrue(np.isfinite(value))


# ---------------------------------------------------------------------------
# 8. ONNX 書き出し（端末 CPU B=1）
# ---------------------------------------------------------------------------


class TestOnnxExport(unittest.TestCase):
    """`ContextEncoder` の ONNX 書き出しが torch と数値一致すること。"""

    def test_export_matches_torch(self) -> None:
        try:
            import onnxruntime  # noqa: F401
        except Exception:  # pragma: no cover - onnxruntime 未導入環境
            self.skipTest("onnxruntime がありません")
        from train.context_lattice_scorer import OnnxContextEncoderRunner

        vocab = CharVocab(VOCAB_PATH)
        torch.manual_seed(0)
        enc = ContextEncoder(
            vocab.size,
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            num_layers=1,
            max_ctx=32,
            max_read=64,
            d_local=32,
            d_global=32,
        ).eval()
        read = "きょうはかいしゃにいく"
        for n_spans in (3, 7):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "ctx.onnx")
                export_context_encoder_onnx(path, enc, seq_len=32, n_spans=8)
                runner = OnnxContextEncoderRunner(path)
                ids, off, _used = encode_context_input(
                    vocab, "あしたは", read, max_ctx=32, max_read=64
                )
                spans = [(i, i + 2) for i in range(n_spans)]
                got_l, got_g = runner.span_vectors(ids, spans, off)
            input_ids = torch.tensor([ids], dtype=torch.long)
            with torch.no_grad():
                ref_l, ref_g = enc(
                    input_ids,
                    torch.ones_like(input_ids),
                    torch.tensor([off]),
                    torch.tensor([[s for s, _e in spans]]),
                    torch.tensor([[e for _s, e in spans]]),
                )
            self.assertEqual(got_l.shape, (n_spans, 32))
            self.assertLess(float(np.abs(got_l - ref_l[0].numpy()).max()), 1e-4)
            self.assertLess(float(np.abs(got_g - ref_g[0].numpy()).max()), 1e-4)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# 8. 学習パイプライン（リーク防止・ハード負例・バッチ・損失）
# ---------------------------------------------------------------------------

from train.train_context_scorer import (  # noqa: E402
    AjimeeGuard,
    Batch,
    CacheConfig,
    FusionScales,
    LossConfig,
    PairCache,
    TrainConfig,
    _pack_sentence,
    assemble_batch,
    build_ajimee_guard,
    build_word_id_map,
    dual_encoder_loss,
    groups_of_sentences,
    inbatch_infonce,
    load_eval_exclusions,
    merge_shards,
    sentence_example,
    segment_logsumexp,
    top1_hits,
    warm_start_embedding,
)


class SpanLexicon(FakeLexicon):
    """`spans()` を持つ辞書（`sentence_example` はこちらを使う）。"""

    def spans(self, read: str):
        out = []
        for i in range(len(read)):
            for j in range(i + 1, min(len(read), i + self.max_len) + 1):
                cands = self.entries.get(read[i : j])
                if cands:
                    out.append((i, j, cands))
        return out


class FlatBigram:
    """連接コストを持たない bigram（`conn` は常に None）。"""

    def conn(self, prev, cur, backoff: float = 0.0):  # noqa: D401
        return None


class TestLeakGuard(unittest.TestCase):
    """評価セット / AJIMEE との重なりを確実に落とすこと。"""

    def test_ajimee_exact_and_substring(self):
        item = {
            "index": "0",
            "context_text": "",
            "input": "セイネンシデカクコトノリユウ",
            "expected_output": ["青年誌で描くことの理由"],
            "original_text": "青年誌で描くことの理由として、男性青年誌における優位の性意識を改めたい。",
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "items.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([item], f, ensure_ascii=False)
            guard = build_ajimee_guard(path)
            self.assertEqual(guard.n_items, 1)
            # 完全一致（読み + 表記）
            self.assertEqual(
                guard.blocked("せいねんしでかくことのりゆう", "青年誌で描くことの理由"),
                "ajimee_exact",
            )
            # 原文の一部（12 文字以上の部分文字列）も落ちる
            self.assertIsNotNone(
                guard.blocked("せいねんしでかくことのりゆう", "男性青年誌における優位の性意識")
            )
            # 無関係な文は通る
            self.assertIsNone(guard.blocked("きょうはいいてんき", "今日はいい天気"))

    def test_eval_set_keys(self):
        rec = {
            "ctx": "",
            "read": "せんとうのもじ",
            "words": [["せんとう", "先頭"], ["の", "の"], ["もじ", "文字"]],
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "eval.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            per_set, union = load_eval_exclusions([path])
            self.assertEqual(len(per_set[path]), 1)
            guard = AjimeeGuard()
            self.assertEqual(guard.blocked("せんとうのもじ", "先頭の文字"), None)
            from train.prep_data import crc32

            self.assertIn(crc32("せんとうのもじ\t先頭の文字"), union)

    def test_word_id_map_frequency_order(self):
        lex = SpanLexicon(TINY_LEXICON)
        with tempfile.TemporaryDirectory() as td:
            freq = os.path.join(td, "freq.tsv")
            with open(freq, "w", encoding="utf-8") as f:
                f.write("かいしゃ\t会社\t100\n")
                f.write("きょう\t今日\t50\n")
                f.write("かいしゃ\t社会\t10\n")
                f.write("でたらめ\t存在しない\t999\n")
            mapping = build_word_id_map(lex, freq, 8)
            self.assertEqual(mapping[("かいしゃ", "会社")], 1)
            self.assertEqual(mapping[("きょう", "今日")], 2)
            self.assertEqual(mapping[("かいしゃ", "社会")], 3)
            self.assertNotIn(("でたらめ", "存在しない"), mapping)  # 辞書に無い語は対象外
            self.assertNotIn(0, mapping.values())  # 0 は UNK 予約


class TestHardNegatives(unittest.TestCase):
    """ラティスのハード負例（同音異義語・重なり誤分割）が取れること。"""

    def setUp(self):
        self.lex = SpanLexicon(TINY_LEXICON)
        self.lm = FlatBigram()
        self.rec = {
            "ctx": "これはテストの文脈です。",
            "read": "きょうかいしゃにいく",
            "words": [
                ["きょう", "今日"],
                ["かいしゃ", "会社"],
                ["に", "に"],
                ["いく", "行く"],
            ],
        }

    def test_groups_have_gold_first(self):
        got = sentence_example(self.rec, self.lex, self.lm)
        self.assertIsNotNone(got)
        self.assertIn("groups", got)
        groups = got["groups"]
        self.assertEqual(got["stats"]["missing"], 0)
        self.assertTrue(groups)
        golds = {g[2] for g in groups}
        for start, end, gold, cands in groups:
            self.assertEqual(cands[0][0], start)
            self.assertEqual(cands[0][1], end)
            self.assertEqual(cands[0][2], gold)
            self.assertGreater(len(cands), 1)  # 負例が 1 件以上
            self.assertEqual(len({(c[0], c[1], c[2]) for c in cands}), len(cands))
        self.assertIn("会社", golds)

    def test_same_span_homophone_negative(self):
        got = sentence_example(self.rec, self.lex, self.lm)
        group = next(g for g in got["groups"] if g[2] == "会社")
        start, end = group[0], group[1]
        alts = [c[2] for c in group[3][1:] if (c[0], c[1]) == (start, end)]
        self.assertIn("社会", alts)
        self.assertIn("貝社", alts)

    def test_overlap_negative_present(self):
        got = sentence_example(self.rec, self.lex, self.lm)
        found = False
        for start, end, _gold, cands in got["groups"]:
            for s2, e2, _surf, _prior, _stat in cands[1:]:
                if (s2, e2) != (start, end) and s2 < end and start < e2:
                    found = True
        self.assertTrue(found, "重なり誤分割の負例が 1 件も無い")

    def test_negative_costs_are_finite(self):
        got = sentence_example(self.rec, self.lex, self.lm)
        for _s, _e, _g, cands in got["groups"]:
            for _s2, _e2, _surf, prior, stat in cands:
                self.assertTrue(math.isfinite(prior))
                self.assertTrue(math.isfinite(stat))

    def test_read_mismatch_is_skipped(self):
        bad = dict(self.rec)
        bad["words"] = [["きょう", "今日"]]
        self.assertEqual(sentence_example(bad, self.lex, self.lm), {"skip": "read_mismatch"})


def _write_shard(path: str, packed: list, surfaces: list) -> None:
    """テスト用に `_shard_task` と同じ形式でシャードを書く。"""
    g_sent, g_start, g_end = [], [], []
    g_ptr = [0]
    c_surf, c_start, c_end, c_prior, c_stat, c_wid = [], [], [], [], [], []
    ctx_ids, read_ids, ctx_len, read_len = [], [], [], []
    for i, row in enumerate(packed):
        ctx_ids.append(row["ctx"])
        read_ids.append(row["read"])
        ctx_len.append(int(row["ctx_len"]))
        read_len.append(int(row["read_len"]))
        n_group = len(row["g_start"])
        g_sent.extend([i] * n_group)
        g_start.extend(row["g_start"].tolist())
        g_end.extend(row["g_end"].tolist())
        base = g_ptr[-1]
        g_ptr.extend((row["ptr"][1:] + base).tolist())
        c_surf.extend(row["c_surf"].tolist())
        c_start.extend(row["c_start"].tolist())
        c_end.extend(row["c_end"].tolist())
        c_prior.extend(row["c_prior"].tolist())
        c_stat.extend(row["c_stat"].tolist())
        c_wid.extend(row["c_wid"].tolist())
    np.savez(
        path,
        ctx_ids=np.stack(ctx_ids),
        ctx_len=np.asarray(ctx_len, dtype=np.int16),
        read_ids=np.stack(read_ids),
        read_len=np.asarray(read_len, dtype=np.int16),
        g_sent=np.asarray(g_sent, dtype=np.int32),
        g_start=np.asarray(g_start, dtype=np.int16),
        g_end=np.asarray(g_end, dtype=np.int16),
        g_ptr=np.asarray(g_ptr, dtype=np.int64),
        c_surf=np.asarray(c_surf, dtype=np.int32),
        c_start=np.asarray(c_start, dtype=np.int16),
        c_end=np.asarray(c_end, dtype=np.int16),
        c_prior=np.asarray(c_prior, dtype=np.float32),
        c_stat=np.asarray(c_stat, dtype=np.float32),
        c_wid=np.asarray(c_wid, dtype=np.int32),
    )
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump({"surfaces": surfaces, "stats": {}}, f, ensure_ascii=False)


def build_pair_cache(recs, vocab, cfg=None):
    """テスト用の `PairCache` を作る（`sentence_example` → `_pack_sentence` → merge）。"""
    lex = SpanLexicon(TINY_LEXICON)
    lm = FlatBigram()
    cfg = cfg or CacheConfig()
    surf_vocab: dict = {}
    surf_rows: list = []
    packed: list = []
    for rec in recs:
        got = sentence_example(rec, lex, lm)
        if not got or "groups" not in got:
            continue
        packed.append(
            _pack_sentence(
                rec["ctx"],
                got["read"],
                got["groups"],
                vocab=vocab,
                cfg=cfg,
                surf_vocab=surf_vocab,
                surf_rows=surf_rows,
                word_id_map={},
            )
        )
    tmp = tempfile.mkdtemp()
    shard = os.path.join(tmp, "shard_00000.npz")
    _write_shard(shard, packed, surf_rows)
    npz = os.path.join(tmp, "pairs.npz")
    meta = os.path.join(tmp, "pairs.json")
    merge_shards([shard], npz, meta, pos_cache={}, vocab=vocab)
    return PairCache(npz, meta, vocab), tmp


class TestBatchReadingIds(unittest.TestCase):
    """`Batch.reading_ids` が「その候補の文の、その区間の読み」であること。

    `assemble_batch` で `sent_of_cand`（候補ごとの文 id）を `group_of_cand` で
    さらに引くと、読みだけが別の文のものになる。表記は正しいままなので気づきにくく、
    語エンコーダは「読みが壊れた語」を学んでしまう。
    """

    @classmethod
    def setUpClass(cls):
        cls.vocab = CharVocab(VOCAB_PATH)
        cls.recs = [
            {
                "ctx": "これはテストの文脈です。",
                "read": "きょうかいしゃにいく",
                "words": [
                    ["きょう", "今日"],
                    ["かいしゃ", "会社"],
                    ["に", "に"],
                    ["いく", "行く"],
                ],
            },
            {
                "ctx": "",
                "read": "がっこうにいく",
                "words": [
                    ["がっこう", "学校"],
                    ["に", "に"],
                    ["いく", "行く"],
                ],
            },
            {
                "ctx": "せんぱいの話では",
                "read": "かいしゃにえかく",
                "words": [
                    ["かいしゃ", "社会"],
                    ["に", "に"],
                    ["え", "絵"],
                    ["かく", "描く"],
                ],
            },
        ]
        cls.cache, cls.tmp = build_pair_cache(cls.recs, cls.vocab)
        if cls.cache.n_sent < 3:
            raise unittest.SkipTest(f"文が 3 件そろわない（{cls.cache.n_sent}）")

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_reading_ids_match_vocab_for_every_candidate(self):
        cache = self.cache
        cfg = CacheConfig()
        gids = groups_of_sentences(cache, np.arange(cache.n_sent))
        batch = assemble_batch(
            cache, gids, torch.device("cpu"), max_ctx=cfg.max_ctx, max_read=cfg.max_read
        )
        pos = [int(x) for x in batch.pos_idx.tolist()]
        checked = 0
        for g in range(int(gids.size)):
            gid = int(gids[g])
            lo, hi = int(cache.g_ptr[gid]), int(cache.g_ptr[gid + 1])
            sent = int(cache.g_sent[gid])
            for j in range(hi - lo):
                # バッチ内の候補位置（グループ順に連結されている）
                b = pos[g] + j
                cs = int(cache.c_start[lo + j])
                ce = int(cache.c_end[lo + j])
                want = [int(x) for x in cache.read_ids[sent][cs:ce]]
                got = batch.reading_ids[b][batch.reading_mask[b] > 0].tolist()
                self.assertEqual(got, want, f"group={gid} cand={j} sent={sent}")
                checked += 1
        self.assertGreaterEqual(checked, 10)
        self.assertGreaterEqual(len({int(s) for s in cache.g_sent}), 3)

    def test_reading_ids_differ_across_sentences(self):
        """同じ位置の候補でも、文が違えば読みも違う（二重索引なら同じになる）。"""
        cache = self.cache
        cfg = CacheConfig()
        gids = groups_of_sentences(cache, np.arange(cache.n_sent))
        batch = assemble_batch(
            cache, gids, torch.device("cpu"), max_ctx=cfg.max_ctx, max_read=cfg.max_read
        )
        pos = [int(x) for x in batch.pos_idx.tolist()]
        first_per_sent: dict = {}
        for g in range(int(gids.size)):
            gid = int(gids[g])
            sent = int(cache.g_sent[gid])
            if sent in first_per_sent:
                continue
            mask = batch.reading_mask[pos[g]] > 0
            first_per_sent[sent] = tuple(batch.reading_ids[pos[g]][mask].tolist())
        readings = list(first_per_sent.values())
        self.assertEqual(len(set(readings)), len(readings), readings)


class TestPairCacheBatch(unittest.TestCase):
    """シャード統合 → ミニバッチ組み立ての不変条件。"""

    @classmethod
    def setUpClass(cls):
        cls.vocab = CharVocab(VOCAB_PATH)
        lex = SpanLexicon(TINY_LEXICON)
        lm = FlatBigram()
        recs = [
            {
                "ctx": "これはテストの文脈です。",
                "read": "きょうかいしゃにいく",
                "words": [["きょう", "今日"], ["かいしゃ", "会社"], ["に", "に"], ["いく", "行く"]],
            },
            {
                "ctx": "",
                "read": "がっこうでえをかく",
                "words": [["がっこう", "学校"], ["で", "で"], ["え", "絵"], ["を", "を"], ["かく", "書く"]],
            },
        ]
        cfg = CacheConfig()
        surf_vocab: dict = {}
        surf_rows: list = []
        packed = []
        for rec in recs:
            got = sentence_example(rec, lex, lm)
            cls.assertIsNotNone(cls, got)
            packed.append(
                _pack_sentence(
                    rec["ctx"],
                    got["read"],
                    got["groups"],
                    vocab=cls.vocab,
                    cfg=cfg,
                    surf_vocab=surf_vocab,
                    surf_rows=surf_rows,
                    word_id_map={},
                )
            )
        cls.tmp = tempfile.mkdtemp()
        shard = os.path.join(cls.tmp, "shard_00000.npz")
        _write_shard(shard, packed, surf_rows)
        cls.npz = os.path.join(cls.tmp, "pairs.npz")
        cls.meta = os.path.join(cls.tmp, "pairs.json")
        cls.info = merge_shards([shard], cls.npz, cls.meta, pos_cache={}, vocab=cls.vocab)
        cls.cache = PairCache(cls.npz, cls.meta, cls.vocab)

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_merge_info(self):
        self.assertEqual(self.info["n_sent"], 2)
        self.assertEqual(self.info["n_group"], self.cache.n_group)
        self.assertGreater(self.info["n_cand"], self.info["n_group"])
        self.assertEqual(self.info["n_surface"], len(self.cache.surfaces))

    def test_groups_of_sentences(self):
        gids = groups_of_sentences(self.cache, np.arange(2))
        self.assertEqual(gids.size, self.cache.n_group)
        self.assertTrue(np.all(np.diff(gids) > 0))
        only0 = groups_of_sentences(self.cache, np.array([0]))
        self.assertEqual(only0.size, int(self.cache.sent_group_ptr[1]))

    def test_batch_invariants(self):
        gids = groups_of_sentences(self.cache, np.array([0, 1]))
        batch = assemble_batch(
            self.cache, gids, torch.device("cpu"), max_ctx=CacheConfig().max_ctx, max_read=CacheConfig().max_read
        )
        total_cand = int(batch.group_of_cand.numel())
        n_sent = int(batch.input_ids.shape[0])
        smax = int(batch.starts.shape[1])
        self.assertEqual(batch.n_group, gids.size)
        self.assertLess(int(batch.pos_idx.max()), total_cand)
        self.assertLess(int(batch.span_row.max()), n_sent * smax)
        self.assertLess(int(batch.span_row[batch.group_of_cand].max()), n_sent * smax)
        self.assertEqual(int(batch.surface_ids.max()) < self.vocab.size, True)
        self.assertEqual(int(batch.reading_ids.max()) < self.vocab.size, True)
        # 文脈系列: 先頭は [CLS]、読み開始位置は 2 + 文脈長
        self.assertEqual(int(batch.input_ids[0, 0]), int(self.vocab.cls))
        for r in range(n_sent):
            off = int(batch.read_offsets[r])
            self.assertEqual(int(batch.attention_mask[r, :off].min()), 1)
        # 正解候補の読みは「読みの部分列」になっている
        first = int(batch.pos_idx[0])
        reading = batch.reading_ids[first][batch.reading_mask[first] > 0]
        group = gids[0]
        cs = int(self.cache.c_start[int(self.cache.g_ptr[group])])
        ce = int(self.cache.c_end[int(self.cache.g_ptr[group])])
        sent = int(self.cache.g_sent[group])
        expected = self.cache.read_ids[sent][cs:ce]
        self.assertEqual(reading.tolist(), [int(x) for x in expected])

    def test_surface_mask_lengths(self):
        gids = groups_of_sentences(self.cache, np.array([0]))
        batch = assemble_batch(self.cache, gids, torch.device("cpu"), max_ctx=64, max_read=64)
        lengths = batch.surface_mask.sum(-1)
        self.assertTrue(torch.all(lengths >= 1))
        self.assertLessEqual(int(lengths.max()), batch.surface_ids.shape[1])


class TestLoss(unittest.TestCase):
    """Cost-Fused InfoNCE + Margin + 補助 InfoNCE。"""

    @staticmethod
    def _batch(group_of_cand, pos_idx, n_group, stat_cost):
        n = int(group_of_cand.numel())
        zeros = torch.zeros(n, 1, dtype=torch.long)
        return Batch(
            input_ids=zeros,
            attention_mask=zeros,
            read_offsets=torch.zeros(n_group, dtype=torch.long),
            starts=zeros,
            ends=zeros,
            span_mask=zeros,
            span_row=torch.zeros(n, dtype=torch.long),
            group_of_cand=group_of_cand,
            pos_idx=pos_idx,
            n_group=n_group,
            surface_ids=zeros,
            surface_mask=zeros,
            reading_ids=zeros,
            reading_mask=zeros,
            pos_ids=torch.zeros(n, dtype=torch.long),
            prior_costs=torch.zeros(n),
            word_ids=torch.zeros(n, dtype=torch.long),
            stat_cost=stat_cost,
            group_weight=torch.ones(n_group),
            group_key=torch.zeros(n, dtype=torch.long),
            pos_surf=torch.arange(n_group, dtype=torch.long),
        )

    def setUp(self):
        # 2 グループ（3 候補ずつ）。正解は各グループの先頭。
        self.group = torch.tensor([0, 0, 0, 1, 1, 1])
        self.pos = torch.tensor([0, 3])
        self.batch = self._batch(self.group, self.pos, 2, torch.zeros(6))
        self.cfg = LossConfig()

    def test_segment_logsumexp_matches_manual(self):
        x = torch.tensor([1.0, 2.0, 3.0, -1.0, 0.0, 0.5])
        got = segment_logsumexp(x, self.group, 2)
        want0 = math.log(sum(math.exp(v) for v in (1.0, 2.0, 3.0)))
        want1 = math.log(sum(math.exp(v) for v in (-1.0, 0.0, 0.5)))
        self.assertAlmostEqual(float(got[0]), want0, places=5)
        self.assertAlmostEqual(float(got[1]), want1, places=5)

    def test_positive_scores_lower_loss(self):
        good = torch.tensor([5.0, 0.0, 0.0, 5.0, 0.0, 0.0])
        bad = torch.tensor([0.0, 5.0, 0.0, 0.0, 5.0, 0.0])
        dots = torch.zeros(6)
        loss_good, parts_good = dual_encoder_loss(good, dots, dots, self.batch, self.cfg)
        loss_bad, _ = dual_encoder_loss(bad, dots, dots, self.batch, self.cfg)
        self.assertLess(float(loss_good), float(loss_bad))
        self.assertAlmostEqual(parts_good["margin"], 0.0, places=6)

    def test_prior_term_helps_and_top1(self):
        # 統計コストが正解で最小なら、内積が同じでも正解が 1 位になる
        stat = torch.tensor([0.0, 5.0, 5.0, 0.0, 5.0, 5.0])
        batch = self._batch(self.group, self.pos, 2, stat)
        scales = FusionScales()
        dots = torch.zeros(6)
        score = scales(dots, dots, batch.stat_cost)
        hits, total = top1_hits(score.detach(), batch)
        self.assertEqual(total, 2)
        self.assertEqual(hits, 2)
        flipped = scales(dots, dots, -batch.stat_cost)
        self.assertEqual(top1_hits(flipped.detach(), batch)[0], 0)

    def test_fusion_scales_positive(self):
        summary = FusionScales().summary()
        self.assertGreater(summary["logit_scale"], 0)
        self.assertGreater(summary["prior_scale"], 0)
        self.assertAlmostEqual(summary["w_local"], 1.0, places=4)


class TestInbatchInfonce(unittest.TestCase):
    """バッチ内 InfoNCE の負例マスク（同じ読み・違う正解表記だけを負例にする）。"""

    @staticmethod
    def _expected(scales, c_l, c_g, w_l, w_g, same):
        label = torch.arange(c_l.shape[0])
        sim = scales.ib_scale() * scales.mix_raw(c_l @ w_l.t(), c_g @ w_g.t())
        left = torch.nn.functional.cross_entropy(
            sim.masked_fill(~same, -1e4), label
        )
        right = torch.nn.functional.cross_entropy(
            sim.t().masked_fill(~same.t(), -1e4), label
        )
        return float((0.5 * (left + right)).detach())

    def _vectors(self, n, d=6, seed=0):
        torch.manual_seed(seed)
        c_l = torch.nn.functional.normalize(torch.randn(n, d), dim=-1)
        c_g = torch.nn.functional.normalize(torch.randn(n, d), dim=-1)
        return c_l, c_g

    def test_same_surface_pairs_are_not_negatives(self):
        """同じ読み・同じ正解表記（の -> の など）は互いを負例にしないこと。"""
        scales = FusionScales()
        c_l, c_g = self._vectors(3)
        w_l, w_g = c_l.clone(), c_g.clone()
        w_l[1], w_g[1] = w_l[0], w_g[0]  # 0 と 1 は同じ語（同一ベクトル）
        group_key = torch.zeros(3, dtype=torch.long)
        pos_surf = torch.tensor([7, 7, 9])

        got = inbatch_infonce(scales, c_l, c_g, w_l, w_g, group_key, pos_surf, chunk=8)
        same = group_key[:, None] == group_key[None, :]
        same = same & (pos_surf[:, None] != pos_surf[None, :])
        same.fill_diagonal_(True)
        self.assertAlmostEqual(
            float(got.detach()),
            self._expected(scales, c_l, c_g, w_l, w_g, same),
            places=5,
        )

        # 旧実装（読みだけでマスク）だと「同じ語を弾け」になり損失が大きい
        naive = group_key[:, None] == group_key[None, :]
        naive.fill_diagonal_(True)
        bigger = self._expected(scales, c_l, c_g, w_l, w_g, naive)
        self.assertGreater(bigger, float(got.detach()) + 0.1)

    def test_different_surface_pairs_act_as_negatives(self):
        """同じ読み・違う正解表記は負例として効くこと（損失 > 0）。"""
        scales = FusionScales()
        # 全行同じベクトルにすると (c_i, w_j) がすべて等しくなり、負例が効けば ln2 になる
        u = torch.nn.functional.normalize(torch.ones(2, 6), dim=-1)
        group_key = torch.zeros(2, dtype=torch.long)
        got = inbatch_infonce(
            scales, u, u.clone(), u.clone(), u.clone(), group_key, torch.tensor([1, 2])
        )
        self.assertAlmostEqual(float(got.detach()), math.log(2.0), places=5)
        # 同じ表記どうしなら比較相手が居ないので 0 になる（差はマスクだけ）
        zero = inbatch_infonce(
            scales, u, u.clone(), u.clone(), u.clone(), group_key, torch.tensor([1, 1])
        )
        self.assertEqual(float(zero.detach()), 0.0)

    def test_no_possible_negative_returns_zero(self):
        """全グループが同じ読み・同じ表記なら比較相手が居ないので損失 0。"""
        scales = FusionScales()
        c_l, c_g = self._vectors(4, seed=5)
        group_key = torch.zeros(4, dtype=torch.long)
        pos_surf = torch.full((4,), 3, dtype=torch.long)
        got = inbatch_infonce(scales, c_l, c_g, c_l.clone(), c_g.clone(), group_key, pos_surf)
        self.assertEqual(float(got.detach()), 0.0)

    def test_chunking_matches_full_batch(self):
        """`chunk` を変えても値が変わらないこと。"""
        scales = FusionScales()
        c_l, c_g = self._vectors(5, seed=7)
        w_l, w_g = c_l.clone(), c_g.clone()
        group_key = torch.tensor([0, 0, 0, 1, 1])
        pos_surf = torch.tensor([1, 2, 3, 4, 5])
        full = inbatch_infonce(scales, c_l, c_g, w_l, w_g, group_key, pos_surf, chunk=64)
        part = inbatch_infonce(scales, c_l, c_g, w_l, w_g, group_key, pos_surf, chunk=2)
        self.assertAlmostEqual(float(full.detach()), float(part.detach()), places=5)


class TestCollapsePenalty(unittest.TestCase):
    """文脈ベクトルの一様性ペナルティ（`v_ctx` の退化を崩す項）。"""

    def _loss(self, pos_ctx, cfg):
        n = 6
        zeros = torch.zeros(n)
        group = torch.tensor([0, 0, 0, 1, 1, 1])
        pos = torch.tensor([0, 3])
        batch = Batch(
            input_ids=torch.zeros(n, 1, dtype=torch.long),
            attention_mask=torch.zeros(n, 1, dtype=torch.long),
            read_offsets=torch.zeros(2, dtype=torch.long),
            starts=torch.zeros(n, 1, dtype=torch.long),
            ends=torch.zeros(n, 1, dtype=torch.long),
            span_mask=torch.zeros(n, 1, dtype=torch.long),
            span_row=torch.zeros(n, dtype=torch.long),
            group_of_cand=group,
            pos_idx=pos,
            n_group=2,
            surface_ids=torch.zeros(n, 1, dtype=torch.long),
            surface_mask=torch.zeros(n, 1, dtype=torch.long),
            reading_ids=torch.zeros(n, 1, dtype=torch.long),
            reading_mask=torch.zeros(n, 1, dtype=torch.long),
            pos_ids=torch.zeros(n, dtype=torch.long),
            prior_costs=zeros,
            word_ids=torch.zeros(n, dtype=torch.long),
            stat_cost=zeros,
            group_weight=torch.ones(2),
            group_key=torch.zeros(n, dtype=torch.long),
            pos_surf=torch.tensor([1, 2]),
        )
        return dual_encoder_loss(zeros, zeros, zeros, batch, cfg, pos_ctx=pos_ctx)

    def test_constant_context_is_penalised(self):
        v = torch.nn.functional.normalize(torch.ones(4, 8), dim=-1)
        loss_same, parts_same = self._loss((v, v), LossConfig())
        # 全ペアで cos^2 = 1 -> 1 本あたり 0.5、local/global の 2 本で 1.0
        self.assertAlmostEqual(parts_same["collapse"], 1.0, places=5)

        torch.manual_seed(0)
        diverse = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
        loss_div, parts_div = self._loss((diverse, diverse), LossConfig())
        self.assertLess(parts_div["collapse"], 0.2)
        self.assertGreater(float(loss_same), float(loss_div))

    def test_penalty_can_be_disabled(self):
        v = torch.nn.functional.normalize(torch.ones(4, 8), dim=-1)
        _loss, parts = self._loss((v, v), LossConfig(w_collapse=0.0))
        self.assertEqual(parts["collapse"], 0.0)


class TestWarmStartEmbedding(unittest.TestCase):
    """`warm_start_embedding`（既存モデルの文字埋め込みの SVD 打ち切り移行）。"""

    @staticmethod
    def _encoder(vocab: int = 32, d_model: int = 8) -> ContextEncoder:
        return ContextEncoder(
            vocab,
            d_model=d_model,
            nhead=2,
            dim_feedforward=16,
            num_layers=1,
            max_seq_len=32,
            max_ctx=8,
            max_read=8,
            d_local=4,
            d_global=4,
        )

    def test_projects_source_embedding(self):
        enc = self._encoder()
        before = enc.emb.weight.detach().clone()
        torch.manual_seed(0)
        src = torch.randn(32, 16)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "scorer.pt")
            torch.save(
                {"model": {"encoder.embeddings.word_embeddings.weight": src}}, path
            )
            info = warm_start_embedding(enc, path)
        self.assertTrue(info["applied"])
        self.assertEqual((info["src_dim"], info["dst_dim"]), (16, 8))
        got = enc.emb.weight.detach()
        self.assertEqual(tuple(got.shape), (32, 8))
        self.assertFalse(torch.allclose(before, got))
        # padding_idx（= 0）はゼロのまま
        self.assertEqual(float(got[0].abs().sum()), 0.0)
        # 右特異ベクトルの上位 8 本への射影になっている（向きはそのまま）
        _u, _s, vh = torch.linalg.svd(src, full_matrices=False)
        want = src @ vh[:8].t()
        for i in range(1, 32):
            cosine = torch.nn.functional.cosine_similarity(got[i], want[i], dim=0)
            self.assertAlmostEqual(float(cosine), 1.0, places=4)
        # ただしスケールは nn.Embedding の既定初期化（std=1）に戻す
        self.assertAlmostEqual(float(got[1:].std()), 1.0, places=3)

    def test_missing_file_keeps_random_init(self):
        enc = self._encoder()
        before = enc.emb.weight.detach().clone()
        with tempfile.TemporaryDirectory() as td:
            info = warm_start_embedding(enc, os.path.join(td, "nope.pt"))
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "missing")
        self.assertTrue(torch.allclose(before, enc.emb.weight.detach()))

    def test_vocab_mismatch_is_skipped(self):
        enc = self._encoder(vocab=32)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "scorer.pt")
            torch.save({"encoder.embeddings.word_embeddings.weight": torch.randn(30, 16)}, path)
            info = warm_start_embedding(enc, path)
        self.assertFalse(info["applied"])
        self.assertIn("vocab_mismatch", info["reason"])

    def test_disabled_by_empty_path(self):
        enc = self._encoder()
        info = warm_start_embedding(enc, "")
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "disabled")


# ---------------------------------------------------------------------------
# 9. ベンチマーク側のヘルパー（較正・指標・構成）
# ---------------------------------------------------------------------------

from train.benchmark_context_stage1 import (  # noqa: E402
    ConvConfig,
    EvalItem,
    Paths,
    _extra_from_dots,
    build_configs,
    footprint,
    path_cost,
    summarize,
)


class TestBenchmarkHelpers(unittest.TestCase):
    """評価スクリプトの純関数（追加コスト・指標・構成）。"""

    def test_extra_from_dots_local_global(self):
        dots = {(0, 2): {"今日": (0.5, -0.2), "京": (0.1, 0.4)}}
        # local のみ / global のみ / 両方（符号が反転して「コスト」になる）
        self.assertAlmostEqual(_extra_from_dots(dots, 1.0, 0.0)[(0, 2)]["今日"], -0.5)
        self.assertAlmostEqual(_extra_from_dots(dots, 0.0, 1.0)[(0, 2)]["今日"], 0.2)
        self.assertAlmostEqual(_extra_from_dots(dots, 2.0, 4.0)[(0, 2)]["今日"], -0.2)
        self.assertAlmostEqual(_extra_from_dots(dots, 1.0, 1.0)[(0, 2)]["京"], -0.5)
        # alpha=beta=0 なら追加コストは 0（現行 Stage 1 と同条件）
        self.assertAlmostEqual(_extra_from_dots(dots, 0.0, 0.0)[(0, 2)]["今日"], 0.0)

    def test_summarize_metrics(self):
        items = [
            EvalItem(ctx="", read="せんとう", refs=("先頭",)),
            EvalItem(ctx="", read="きしゃ", refs=("帰社",)),
        ]
        paths = [
            Paths(items=[("先頭", 1.0, ()), ("戦闘", 2.0, ())]),
            Paths(items=[("記者", 1.0, ()), ("帰社", 2.0, ())]),
        ]
        m = summarize(items, paths)
        self.assertEqual(m["n"], 2)
        self.assertAlmostEqual(m["top1"], 0.5)
        self.assertAlmostEqual(m["oracle@4"], 1.0)  # 2 件目は 2 位に正解
        self.assertAlmostEqual(m["oracle@8"], 1.0)
        # 1 件目の先頭→先頭 は完全一致（CER 0）、2 件目は 記者 vs 帰社（CER > 0）
        self.assertGreater(m["mean_min_cer"], 0.0)
        self.assertLess(m["mean_min_cer"], 1.0)

    def test_build_configs_locks_calibration(self):
        calib = {"alpha": 0.75, "beta": 1.5, "onnx_weight": 0.25}
        cfg = build_configs(calib)
        names = [c.name for c in cfg["baseline"] + cfg["dual"]]
        self.assertIn("A_baseline", names)
        self.assertIn("B1_dual_fp32", names)
        self.assertIn("B2_dual_fp32_onnx", names)
        self.assertIn("B2_dual_guide_stageb", names)
        self.assertIn("C1_dual_int8", names)
        self.assertIn("C2_dual_int8_onnx", names)
        self.assertIn("C2_dual_guide_stageb", names)
        for c in cfg["dual"]:
            self.assertAlmostEqual(c.alpha, 0.75)
            self.assertAlmostEqual(c.beta, 1.5)
            if c.use_onnx:
                self.assertAlmostEqual(c.onnx_weight, 0.25)
        # 表の種類が構成ごとに正しく割り当たっている
        by_name = {c.name: c for c in cfg["dual"]}
        self.assertEqual(by_name["B1_dual_fp32"].variant, "fp32")
        self.assertEqual(by_name["C1_dual_int8"].variant, "int8")
        # Stage B（経路だけ scorer.onnx で再採点）は guide_onnx で切り替える
        self.assertTrue(by_name["B2_dual_guide_stageb"].guide_onnx)
        self.assertTrue(by_name["C2_dual_guide_stageb"].guide_onnx)
        self.assertFalse(by_name["B2_dual_fp32_onnx"].guide_onnx)
        self.assertEqual(by_name["C2_dual_guide_stageb"].variant, "int8")
        self.assertAlmostEqual(by_name["B2_dual_guide_stageb"].onnx_weight, 0.25)
        self.assertFalse(by_name["A_baseline"].use_ctx if "A_baseline" in by_name else False)
        self.assertFalse(cfg["baseline"][0].use_ctx)

    def test_group_weights_reflect_prior(self):
        """prior が外れるグループは重み 1.0、prior どおりは easy_weight。"""
        from train.train_context_scorer import group_weights

        class _Cache:
            group_hard = np.array([True, False, True, False])

        w = group_weights(_Cache(), 0.3)
        for got, want in zip(w.tolist(), [1.0, 0.3, 1.0, 0.3]):
            self.assertAlmostEqual(got, want, places=6)
        w2 = group_weights(_Cache(), 0.5)
        for got, want in zip(w2.tolist(), [1.0, 0.5, 1.0, 0.5]):
            self.assertAlmostEqual(got, want, places=6)


class SpanBigram:
    """`conn` を明示的に返す bigram（`path_cost` の検証用）。"""

    def __init__(self, table):
        self.table = table

    def conn(self, prev, cur, backoff: float = 0.0):
        return self.table.get((prev, cur))


class TestPathCost(unittest.TestCase):
    """`path_cost` が `lattice_v4.beam_search` と同じコスト式であること。"""

    @staticmethod
    def _path():
        return [
            lattice_v4.Arc(0, 2, Candidate("今日", 0, 3.0)),
            lattice_v4.Arc(2, 3, Candidate("は", 0, 1.0), extra=0.5),
        ]

    def test_unigram_sum_without_lm(self):
        self.assertAlmostEqual(path_cost(self._path(), {}), 4.5, places=6)

    def test_first_arc_ignores_conn(self):
        # 先頭（prev=None）は conn があっても弧コストのまま
        lm = SpanBigram({(None, "今日"): 99.0, ("今日", "は"): 2.0})
        self.assertAlmostEqual(path_cost(self._path(), {}, lm, 1.0), 5.0, places=6)

    def test_observed_bigram_replaces_arc_cost(self):
        # conn は「置換」: 1.5（弧コスト + extra）ではなく 2.0 を使う
        lm = SpanBigram({("今日", "は"): 2.0})
        self.assertAlmostEqual(path_cost(self._path(), {}, lm, 1.0), 5.0, places=6)

    def test_unobserved_bigram_adds_delta(self):
        lm = SpanBigram({})
        self.assertAlmostEqual(path_cost(self._path(), {}, lm, 1.0), 5.5, places=6)

    def test_extra_is_added_last(self):
        lm = SpanBigram({("今日", "は"): 2.0})
        extra = {(2, 3): {"は": -0.25}, (0, 2): {"今日": 0.5}}
        self.assertAlmostEqual(path_cost(self._path(), extra, lm, 1.0), 5.25, places=6)

    def test_delta_none_means_no_bigram(self):
        lm = SpanBigram({("今日", "は"): 2.0})
        self.assertAlmostEqual(path_cost(self._path(), {}, lm, None), 4.5, places=6)


class TestFootprintTopk(unittest.TestCase):
    """`footprint` の INT8 表サイズ見積り（topk 別）。"""

    def test_topk_estimates(self):
        lex = FakeLexicon(TINY_LEXICON)
        with tempfile.TemporaryDirectory() as td:
            fp = footprint(td, lex, os.path.join(td, "missing.onnx"))
        by_topk = fp["by_topk"]
        self.assertEqual(sorted(by_topk, key=int), ["2", "4", "8"])
        self.assertEqual(by_topk["8"]["n_entries"], fp["n_lexicon_entries"])
        self.assertLessEqual(by_topk["2"]["n_entries"], by_topk["4"]["n_entries"])
        self.assertLessEqual(by_topk["4"]["n_entries"], by_topk["8"]["n_entries"])
        self.assertLessEqual(by_topk["2"]["int8_total_mb"], by_topk["8"]["int8_total_mb"])
        # bytes/word は fp32 の 4 倍 + 行スケール
        self.assertEqual(fp["int8_bytes_per_word"], (64 + 64) * 1 + 8)
