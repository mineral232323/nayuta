"""Phase 2 Refiner（``train/surface_refiner.py``）の単体テスト。

``unittest`` だけで完結させる（外部テストフレームワーク不要）。検証内容:

- ``RefinerVocab`` が特殊トークン ID を ``vocab.txt`` から動的に読むこと
- ``encode_refiner_input`` の Pass 1 / 1-span ``[MASK]`` 置換 / ``max_ctx`` 切り詰め
- ``SurfaceRefiner`` の forward 形状・``cand_pos`` 非可換性・``apply_teacher_init``
- 動的データ拡張（合成誤り置換・Mask-Predict）の整合性
- ``scratch-tiny`` の ONNX opset 17 書き出し・int8 量子化・動的形状 2 パターンの数値一致
- ``SubwordRefinerVocab``（ModernBERT-ja のサブワード語彙）の特殊トークン ID と
  ``encode_ctx`` の切り詰め・``encode_refiner_input`` の ``starts < ends`` 不変条件
- Mask-Predict の 2 ラウンド化（``compute_mask_rounds`` / ``condition_surface``）
- 小型 ``ModernBertConfig`` の ``SurfaceRefiner`` forward と opset 17 の数値一致
- Phase B（``mid_no_sep`` エンコード / 右文脈 / 複数マスク CMLM / 3 分割拡張 /
  読み埋め込みの forward と opset 17 / 対照マージン損失）

ModernBERT-ja のトークナイザがローカルに無い環境では、その部分だけ skip する
（``local_files_only=True`` で見つからない場合はスキップ）。

実行:
    uv run python -m unittest tests/test_surface_refiner.py -v
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest
import zlib

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.scorer import SpanScorer  # noqa: E402
from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    MAX_READ_LEN,
    InferenceRefiner,
    InferenceRefinerWithRead,
    RefinerSample,
    RefinerVocab,
    SubwordRefinerVocab,
    SurfaceRefiner,
    apply_teacher_init,
    augment_cmlm_masks,
    augment_context_slice,
    augment_corrupt,
    augment_mask,
    build_surface_refiner,
    encode_candidates,
    encode_refiner_input,
    encode_sample,
    encode_span_reads,
    fuse_scores_np,
    load_refiner_vocab,
    refiner_losses,
)

# テスト用の文字集合（この語彙には [PAD] [UNK] [CLS] [SEP] [MASK] + 下記が並ぶ）
TEST_CHARS = [
    "会", "社", "動", "機", "同", "は", "空", "港", "着", "陸", "に", "し", "た",
    "道", "義", "う", "く", "う", "き", "ち", "ゃ", "私", "は", "行", "っ",
]


def write_vocab(path: str, specials=("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"),
                chars=TEST_CHARS) -> None:
    """テスト用 ``vocab.txt`` を書く（特殊トークンの並びを差し替えられる）。"""
    with open(path, "w", encoding="utf-8") as f:
        for t in specials:
            f.write(t + "\n")
        for c in chars:
            f.write(c + "\n")


def make_sample(
    surfaces=("動機", "は", "空港", "に", "着陸", "し", "た"),
    cands=(("動機", "同機", "同期"), ("は",), ("空港",), ("に",), ("着陸",), ("し",), ("た",)),
    gold_idx=(1, 0, 0, 0, 0, 0, 0),
    is_err=(1, 0, 0, 0, 0, 0, 0),
    supervise_cand=(True, False, False, False, False, False, False),
) -> RefinerSample:
    """合成誤り（``動機`` / 正解 ``同機``）を持つテスト用サンプル。"""
    W = len(surfaces)
    s1 = np.zeros((W, MAX_K), dtype=np.float32)
    for w in range(W):
        n = min(len(cands[w]), MAX_K)
        s1[w, :n] = np.arange(n, dtype=np.float32) * -1.0
    pred_idx = [0] * W
    for w in range(W):
        if gold_idx[w] >= 0 and gold_idx[w] < len(cands[w]):
            pred_idx[w] = 0
    return RefinerSample(
        ctx="",
        surfaces=list(surfaces),
        cands=[list(c) for c in cands],
        s1_scores=s1,
        pred_idx=pred_idx,
        gold_idx=list(gold_idx),
        is_err=list(is_err),
        supervise_err=[True] * W,
        supervise_cand=list(supervise_cand),
        read="どうきはくうこうにちゃくりくした",
        gold="同機は空港に着陸した",
    )


class TestRefinerVocab(unittest.TestCase):
    def test_special_ids_are_read_dynamically(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "vocab.txt")
            write_vocab(p)
            v = RefinerVocab(p)
            self.assertEqual(v.sep, 3)
            self.assertEqual(v.mask, 4)
            self.assertEqual(v.pad, 0)
            self.assertEqual(v.unk, 1)
            self.assertEqual(v.cls, 2)
            self.assertEqual(v.size, 5 + len(dict.fromkeys(TEST_CHARS)))

    def test_special_ids_follow_file_order(self) -> None:
        # [MASK] を [SEP] より前に置いた語彙でも同じコードが動くこと
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "vocab.txt")
            write_vocab(p, specials=("[PAD]", "[UNK]", "[CLS]", "[MASK]", "[SEP]"))
            v = RefinerVocab(p)
            self.assertEqual(v.mask, 3)
            self.assertEqual(v.sep, 4)

    def test_missing_special_token_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "vocab.txt")
            write_vocab(p, specials=("[PAD]", "[UNK]", "[CLS]", "[SEP]"))
            with self.assertRaises(ValueError):
                RefinerVocab(p)


class TestEncodeInput(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vocab_path = os.path.join(self.tmp.name, "vocab.txt")
        write_vocab(self.vocab_path)
        self.vocab = RefinerVocab(self.vocab_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pass1(self) -> None:
        segs = ["動機", "は", "空港"]
        ids, starts, ends = encode_refiner_input(self.vocab, "", segs)
        self.assertEqual(ids[0], self.vocab.cls)
        self.assertEqual(ids[1], self.vocab.sep)
        self.assertEqual(ids[-1], self.vocab.sep)
        self.assertEqual(len(ids), 1 + 1 + sum(len(s) for s in segs) + 1)
        # 1 文字 = 1 トークンで各文節が 1:1 に対応する
        self.assertEqual(starts, [2, 4, 5])
        self.assertEqual(ends, [4, 5, 7])
        for w, s in enumerate(segs):
            self.assertEqual(ids[starts[w] : ends[w]], self.vocab.encode(s))
        # 左境界・右境界が必ず有効インデックスになる
        self.assertGreaterEqual(starts[0] - 1, 0)
        self.assertLessEqual(ends[-1], len(ids) - 1)

    def test_mask_replacement_shifts_spans(self) -> None:
        segs = ["動機", "は", "空港", "に"]
        ids_p, s_p, e_p = encode_refiner_input(self.vocab, "", segs)
        ids_m, s_m, e_m = encode_refiner_input(self.vocab, "", segs, mask_span_idx=1)
        # [MASK] 化したスパンは必ず長さ 1
        self.assertEqual(e_m[1] - s_m[1], 1)
        self.assertEqual(ids_m[s_m[1]], self.vocab.mask)
        # 以降のスパンは 1 トークンぶん手前へシフトする（"は" は 1 文字なので差は出ない）
        self.assertEqual(s_m[2], e_m[1])
        self.assertEqual(e_m[2] - s_m[2], e_p[2] - s_p[2])
        self.assertEqual(ids_m[s_m[2] : e_m[2]], ids_p[s_p[2] : e_p[2]])
        # 長さの違う表記をマスクしたときはシフト幅が変わる
        segs2 = ["どうき", "は", "空港"]
        _, s_p2, e_p2 = encode_refiner_input(self.vocab, "", segs2)
        _, s_m2, e_m2 = encode_refiner_input(self.vocab, "", segs2, mask_span_idx=0)
        self.assertEqual(e_m2[0] - s_m2[0], 1)
        self.assertLess(s_m2[1], s_p2[1])  # 3 文字 -> 1 文字なので前に詰まる
        self.assertEqual(e_m2[1] - s_m2[1], e_p2[1] - s_p2[1])

    def test_max_ctx_truncation(self) -> None:
        ctx = "あ" * 0 + "".join(TEST_CHARS) * 10  # 長い文脈
        ids, starts, _ = encode_refiner_input(self.vocab, ctx, ["会"], max_ctx=32)
        # [CLS] + 32 + [SEP] + 1 + [SEP]
        self.assertEqual(len(ids), 1 + 32 + 1 + 1 + 1)
        self.assertEqual(starts[0], 34)
        # 末尾 32 文字が使われる（先頭は切り捨て）
        expected = self.vocab.encode(ctx[-32:])
        self.assertEqual(ids[1:33], expected)

    def test_encode_candidates(self) -> None:
        segs = [["動機", "同機"], ["は"]]
        ids, mask, valid = encode_candidates(self.vocab, segs, max_k=MAX_K, max_cand_len=MAX_CAND_LEN)
        self.assertEqual(ids.shape, (2, MAX_K, MAX_CAND_LEN))
        self.assertEqual(valid.tolist()[0][:3], [1, 1, 0])
        self.assertEqual(int(mask[0, 0].sum()), 2)
        self.assertEqual(int(mask[0, 2].sum()), 0)
        self.assertEqual(ids[0, 0, :2].tolist(), self.vocab.encode("動機"))


class TestSurfaceRefiner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)
        torch.manual_seed(0)
        cls.model = build_surface_refiner("scratch-tiny", vocab_size=cls.vocab.size)
        cls.model.eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _batch(self, samples):
        from train.surface_refiner import collate_samples

        return collate_samples(samples, self.vocab)

    def test_forward_shapes(self) -> None:
        bt = self._batch([make_sample(), make_sample()])
        with torch.no_grad():
            err, cand = self.model(
                bt["input_ids"],
                bt["attention_mask"],
                bt["starts"],
                bt["ends"],
                bt["cand_ids"],
                bt["cand_mask"],
            )
        W = bt["starts"].shape[1]
        self.assertEqual(tuple(err.shape), (2, W))
        self.assertEqual(tuple(cand.shape), (2, W, MAX_K))
        # 無効候補は -1e4 で潰されている
        self.assertLess(float(cand[0, 1, 1]), -1000.0)

    def test_cand_pos_is_not_commutative(self) -> None:
        """``会社`` と ``社会`` がゼロ初期化後は一致し、重み更新後に別出力になる。"""
        sample = make_sample(
            surfaces=("会社",),
            cands=(("会社", "社会"),),
            gold_idx=(0,),
            is_err=(0,),
            supervise_cand=(True,),
        )
        bt = self._batch([sample])
        with torch.no_grad():
            _, cand = self.model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
        # ゼロ初期化（位置重み = sigmoid(0) = 0.5 一様）では順序情報が無い = 一致する
        self.assertAlmostEqual(
            float(cand[0, 0, 0] - cand[0, 0, 1]), 0.0, places=5
        )
        # 位置重みを学習（= 0 以外）にすると 会社 と 社会 が別スコアになる
        with torch.no_grad():
            self.model.cand_pos_gate.weight.copy_(
                torch.linspace(-1.0, 1.0, self.model.cand_pos_gate.weight.shape[0]).view(-1, 1)
            )
        with torch.no_grad():
            _, cand2 = self.model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
        self.assertGreater(float((cand2[0, 0, 0] - cand2[0, 0, 1]).abs()), 1e-4)
        # 後片付け（後続テストへ影響させない）
        with torch.no_grad():
            self.model.cand_pos_gate.weight.zero_()

    def test_log_gamma_cand_is_trainable(self) -> None:
        """``gamma_cand`` は学習可能スカラーで、損失から勾配が流れること。"""
        from train.surface_refiner import collate_samples, refiner_losses

        sample = make_sample()
        bt = collate_samples([sample], self.vocab)
        err, cand = self.model(
            bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
            bt["cand_ids"], bt["cand_mask"],
        )
        losses = refiner_losses(
            err, cand, bt, err_pos_weight=3.0, gamma_cand=self.model.gamma_cand, cand_raw_weight=0.3
        )
        losses["total"].backward()
        self.assertIsNotNone(self.model.log_gamma_cand.grad)
        self.assertNotEqual(float(self.model.log_gamma_cand.grad.abs().sum()), 0.0)
        self.model.zero_grad(set_to_none=True)

    def test_span_dropout_one_zeros_h_span_in_eval(self) -> None:
        """``span_dropout >= 1.0`` なら推論時も ``h_span`` 由来重みの影響を完全に遮断する。"""
        torch.manual_seed(7)
        m = build_surface_refiner("scratch-tiny", vocab_size=self.vocab.size, span_dropout=1.0)
        m.eval()
        bt = self._batch([make_sample()])
        with torch.no_grad():
            _, cand_a = m(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
            # cand_proj の後半 D 列（h_span 入力部）だけ極端に書き換えても出力が変わらないこと
            d = m.hidden
            m.cand_proj.weight[:, 2 * d : 3 * d].add_(100.0)
            _, cand_b = m(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
        self.assertLess(float((cand_a - cand_b).abs().max()), 1e-6)

    def test_cand_emb_norm_makes_scale_unit_variance(self) -> None:
        """``cand_emb_norm=True`` なら埋め込みスケールに依らず候補埋め込みが分散 1 になる。"""
        torch.manual_seed(11)
        m_norm = build_surface_refiner(
            "scratch-tiny",
            vocab_size=self.vocab.size,
            cand_emb_norm=True,
            mask_token_id=self.vocab.mask,
        ).eval()
        m_raw = build_surface_refiner(
            "scratch-tiny",
            vocab_size=self.vocab.size,
            cand_emb_norm=False,
            mask_token_id=self.vocab.mask,
        ).eval()
        # ModernBERT-ja の tok_embeddings は norm≈0.28 と極端に小さい。同じ状況を作る。
        with torch.no_grad():
            w = torch.randn_like(m_norm.emb.weight) * 0.01
            m_norm.emb.weight.copy_(w)
            m_raw.emb.weight.copy_(w)
        bt = self._batch([make_sample()])
        with torch.no_grad():
            c_norm = m_norm.cand_embed(bt["cand_ids"], bt["cand_mask"])
            c_raw = m_raw.cand_embed(bt["cand_ids"], bt["cand_mask"])
        valid = bt["cand_mask"].sum(-1) > 0
        std_norm = float(c_norm[valid].std(-1).mean())
        std_raw = float(c_raw[valid].std(-1).mean())
        # LayerNorm の eps ぶん 1.0 をわずかに下回る（2 文字候補の平均で分散が半減する）
        self.assertGreater(std_norm, 0.8)
        self.assertLess(std_norm, 1.05)
        self.assertLess(std_raw, 0.05)
        self.assertGreater(std_norm / max(std_raw, 1e-12), 20.0)

    def test_span_dropout_one_preserves_h_mask_only(self) -> None:
        """``span_dropout=1.0`` でも ``<mask>`` を含むスパンだけ ``h_span`` が残る。"""
        torch.manual_seed(13)
        m = build_surface_refiner(
            "scratch-tiny",
            vocab_size=self.vocab.size,
            span_dropout=1.0,
            mask_token_id=self.vocab.mask,
        ).eval()
        sample = make_sample()
        sample.mask_span = 0  # 先頭文節だけ [MASK]（長さ 1）に置換する
        bt = self._batch([sample])
        self.assertGreater(int((bt["input_ids"] == self.vocab.mask).sum()), 0)

        # cand_proj （入力 = [h_left, h_right, h_span_ctx]）の入力を覗いて検証する
        seen = []

        def hook(_module, inputs, _output):
            seen.append(inputs[0].detach().clone())

        h = m.cand_proj.register_forward_hook(hook)
        try:
            with torch.no_grad():
                _, cand_a = m(
                    bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                    bt["cand_ids"], bt["cand_mask"],
                )
                d = m.hidden
                # cand_proj の h_span 入力部（後半 D 列）を極端に書き換える
                m.cand_proj.weight[:, 2 * d : 3 * d].add_(100.0)
                _, cand_b = m(
                    bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                    bt["cand_ids"], bt["cand_mask"],
                )
        finally:
            h.remove()

        span_ctx = seen[0][0, :, 2 * m.hidden :]  # (W, D)
        self.assertGreater(float(span_ctx[0].abs().max()), 1e-3)  # [MASK] スパンは h_mask が残る
        self.assertLess(float(span_ctx[1:].abs().max()), 1e-8)  # 他はゼロ化
        span_diff = (cand_a - cand_b).abs()[0].max(-1).values  # (W,)
        # [MASK] スパンだけ h_span に感度がある（非 [MASK] スパンは完全不感）
        self.assertGreater(float(span_diff[0]), 0.0)
        self.assertLess(float(span_diff[1:].max()), 1e-6)

    def test_apply_teacher_init(self) -> None:
        torch.manual_seed(1)
        teacher = build_surface_refiner("scratch-tiny", vocab_size=self.vocab.size)
        # 層ごとに違う値にして、どの層がコピーされたかを判別できるようにする
        with torch.no_grad():
            for i, layer in enumerate(teacher.encoder.encoder.layer):
                for p in layer.parameters():
                    p.add_(float(i) * 0.01)
        student = build_surface_refiner("scratch-tiny", vocab_size=self.vocab.size)
        # 生徒は 1 層に切り詰める（layer_select="first" で教師の層 0 が来る）
        from train.surface_reranker import select_encoder_layers

        select_encoder_layers(student.encoder, [0])
        copied = apply_teacher_init(student, teacher.state_dict(), layer_select="first")
        self.assertGreater(copied["embeddings"], 0)
        self.assertGreater(copied["layers"], 0)
        self.assertGreater(copied["heads"], 0)
        t0 = teacher.encoder.encoder.layer[0].attention.self.query.weight
        s0 = student.encoder.encoder.layer[0].attention.self.query.weight
        self.assertTrue(torch.allclose(t0, s0))
        te = teacher.encoder.embeddings.word_embeddings.weight
        se = student.encoder.embeddings.word_embeddings.weight
        self.assertTrue(torch.allclose(te, se))
        # ヘッド（cand_pos_* と log_gamma_cand）も転写される
        self.assertTrue(
            torch.allclose(teacher.cand_pos_emb.weight, student.cand_pos_emb.weight)
        )
        self.assertAlmostEqual(
            teacher.log_gamma_cand.item(), student.log_gamma_cand.item(), places=6
        )
        # 教師と次元が違う生徒（hidden 128 vs 64 相当）でもコピーで壊れない
        self.assertIsInstance(copied["layers"], int)


class TestAugmentation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vocab_path = os.path.join(self.tmp.name, "vocab.txt")
        write_vocab(self.vocab_path)
        self.vocab = RefinerVocab(self.vocab_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_corrupt_replaces_surface_and_flags_error(self) -> None:
        sample = make_sample()
        rng = random.Random(0)
        applied = augment_corrupt(sample, rng, p_corrupt=1.0, max_spans=2)
        self.assertEqual(applied, 1)  # 複数候補を持つスパンは 1 つだけ
        self.assertNotEqual(sample.surfaces[0], "動機")
        self.assertIn(sample.surfaces[0], sample.cands[0])
        self.assertNotEqual(sample.surfaces[0], sample.cands[0][sample.gold_idx[0]])
        self.assertEqual(sample.is_err[0], 1)
        self.assertTrue(sample.supervise_err[0])
        # 置換後の表記長に合わせて starts/ends が再計算される
        enc = encode_sample(self.vocab, sample)
        self.assertEqual(
            enc["ends"][0] - enc["starts"][0], len(self.vocab.encode(sample.surfaces[0]))
        )
        self.assertEqual(enc["starts"][1], enc["ends"][0])

    def test_mask_view_has_single_token_and_no_err_label(self) -> None:
        sample = make_sample()
        rng = random.Random(0)
        w = augment_mask(sample, rng, p_mask=1.0)
        self.assertEqual(w, 0)  # 誤り文節が優先される
        sample.mask_span = w
        enc = encode_sample(self.vocab, sample)
        self.assertEqual(int(enc["ends"][w] - enc["starts"][w]), 1)
        self.assertEqual(int(enc["input_ids"][enc["starts"][w]]), self.vocab.mask)
        # [MASK] 化したスパンは err 損失から外れ、cand 損失だけが残る
        self.assertEqual(float(enc["err_weight"][w]), 0.0)
        self.assertEqual(float(enc["cand_weight"][w]), 1.0)
        # 後続スパンはシフトしても 1:1 対応が保たれる
        for i in range(1, sample.num_spans):
            self.assertEqual(enc["starts"][i], enc["ends"][i - 1])

    def test_mask_not_applied_when_probability_zero(self) -> None:
        sample = make_sample()
        self.assertIsNone(augment_mask(sample, random.Random(0), p_mask=0.0))
        self.assertIsNone(sample.mask_span)

    def test_fuse_scores_masks_invalid_candidates(self) -> None:
        s1 = np.zeros((1, 3), dtype=np.float32)
        cand = np.zeros((1, 3), dtype=np.float32)
        valid = np.array([[1, 1, 0]], dtype=np.int64)
        fused = fuse_scores_np(s1, cand, valid, gamma_cand=1.0)
        self.assertLess(float(fused[0, 2]), -1000.0)
        self.assertEqual(float(fused[0, 0]), 0.0)


class TestOnnxExport(unittest.TestCase):
    """``scratch-tiny`` の ONNX opset 17 互換性・int8 量子化・動的形状の数値一致。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)
        torch.manual_seed(0)
        cls.model = build_surface_refiner("scratch-tiny", vocab_size=cls.vocab.size).eval()
        cls.net = InferenceRefiner(cls.model).eval()
        cls.shapes = [(1, 40, 6), (1, 64, 12)]
        from train.export_refiner_onnx import make_dummy_inputs

        cls.feeds = [
            make_dummy_inputs(b, s, w, MAX_K, MAX_CAND_LEN, cls.vocab.size, seed=i)
            for i, (b, s, w) in enumerate(cls.shapes)
        ]
        cls.fp32_path = os.path.join(cls.tmp.name, "refiner_fp32.onnx")
        with torch.no_grad():
            cls.refs = [
                cls.net(
                    torch.from_numpy(f["input_ids"]),
                    torch.from_numpy(f["attention_mask"]),
                    torch.from_numpy(f["starts"]),
                    torch.from_numpy(f["ends"]),
                    torch.from_numpy(f["cand_ids"]),
                    torch.from_numpy(f["cand_mask"]),
                )
                for f in cls.feeds
            ]
            torch.onnx.export(
                cls.net,
                tuple(torch.from_numpy(cls.feeds[0][n]) for n in (
                    "input_ids", "attention_mask", "starts", "ends", "cand_ids", "cand_mask"
                )),
                cls.fp32_path,
                input_names=["input_ids", "attention_mask", "starts", "ends", "cand_ids", "cand_mask"],
                output_names=["err_logits", "cand_logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "starts": {0: "batch", 1: "spans"},
                    "ends": {0: "batch", 1: "spans"},
                    "cand_ids": {0: "batch", 1: "spans"},
                    "cand_mask": {0: "batch", 1: "spans"},
                    "err_logits": {0: "batch", 1: "spans"},
                    "cand_logits": {0: "batch", 1: "spans"},
                },
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_opset_is_17(self) -> None:
        import onnx

        model = onnx.load(self.fp32_path)
        self.assertEqual(model.opset_import[0].version, 17)
        names = [i.name for i in model.graph.input]
        self.assertEqual(
            names,
            ["input_ids", "attention_mask", "starts", "ends", "cand_ids", "cand_mask"],
        )

    def test_fp32_matches_torch_on_two_shapes(self) -> None:
        import onnxruntime as ort

        sess = ort.InferenceSession(self.fp32_path, providers=["CPUExecutionProvider"])
        for (b, seq, w), feed, ref in zip(self.shapes, self.feeds, self.refs):
            out = sess.run(None, feed)
            self.assertEqual(tuple(out[0].shape), (b, w))
            self.assertEqual(tuple(out[1].shape), (b, w, MAX_K))
            self.assertLess(float(np.max(np.abs(ref[0].numpy() - out[0]))), 1e-4)
            self.assertLess(float(np.max(np.abs(ref[1].numpy() - out[1]))), 1e-4)

    def test_int8_quantization_runs(self) -> None:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = os.path.join(self.tmp.name, "refiner_int8.onnx")
        quantize_dynamic(
            self.fp32_path, q_path, weight_type=QuantType.QInt8, per_channel=False
        )
        self.assertTrue(os.path.exists(q_path))
        self.assertLess(os.path.getsize(q_path), os.path.getsize(self.fp32_path))
        sess = ort.InferenceSession(q_path, providers=["CPUExecutionProvider"])
        # 動的形状 2 パターンで動作し、fp32 と概ね一致する（量子化誤差は許容）
        for (b, seq, w), feed, ref in zip(self.shapes, self.feeds, self.refs):
            out = sess.run(None, feed)
            self.assertEqual(tuple(out[0].shape), (b, w))
            self.assertLess(float(np.max(np.abs(ref[0].numpy() - out[0]))), 0.2)


# ---------------------------------------------------------------------------
# ModernBERT-ja（サブワード語彙）
# ---------------------------------------------------------------------------


def _modernbert_available(name: str = "sbintuitions/modernbert-ja-30m") -> bool:
    """ModernBERT-ja のトークナイザがローカルに揃っているか（無ければテストを skip する）。"""
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(name, local_files_only=True)
        return True
    except Exception:
        return False


MODERNBERT_OK = _modernbert_available()


@unittest.skipUnless(MODERNBERT_OK, "ModernBERT-ja のトークナイザがローカルにありません")
class TestSubwordRefinerVocab(unittest.TestCase):
    """``SubwordRefinerVocab`` が ``RefinerVocab`` と同じ契約を満たすこと。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = SubwordRefinerVocab("sbintuitions/modernbert-ja-30m")

    def test_special_ids_match_pretraining(self) -> None:
        # <s>(1) / </s>(2) / <pad>(3) / <mask>(5) / <unk>(0) はこのモデルの事前学習に合わせる
        self.assertEqual(self.vocab.cls, 1)
        self.assertEqual(self.vocab.sep, 2)
        self.assertEqual(self.vocab.pad, 3)
        self.assertEqual(self.vocab.mask, 5)
        self.assertEqual(self.vocab.unk, 0)
        self.assertEqual(self.vocab.size, 102400)
        self.assertTrue(self.vocab.is_subword)
        # char 語彙（RefinerVocab）とは別物であること
        self.assertFalse(RefinerVocab.is_subword)

    def test_encode_empty_and_subword_length(self) -> None:
        self.assertEqual(self.vocab.encode(""), [])
        # サブワードなので 1 文字 = 1 トークンにはならない
        ids = self.vocab.encode("開館の予定を代表して")
        self.assertGreater(len(ids), 0)
        self.assertLess(len(ids), len("開館の予定を代表して"))
        for i in ids:
            self.assertLess(i, self.vocab.size)

    def test_encode_ctx_keeps_tail_tokens(self) -> None:
        ctx = "".join(["阿寒湖畔の宿に泊まった"]) * 8
        ids = self.vocab.encode_ctx(ctx, 16)
        self.assertLessEqual(len(ids), 16)
        full = self.vocab.encode(ctx)
        # 末尾 16 サブワードと一致する（端切れを避けて文字側で多めに切っている）
        self.assertEqual(ids[-8:], full[-8:])
        self.assertEqual(self.vocab.encode_ctx("", 16), [])

    def test_encode_refiner_input_span_invariants(self) -> None:
        """多トークン文節でも ``1 <= starts[w] < ends[w] < L`` と ``[MASK]`` 単一化が成り立つ。"""
        segs = ["阿寒湖畔", "の", "宿", "に", "泊まった"]
        ids, starts, ends = encode_refiner_input(self.vocab, "文脈です。", segs)
        L = len(ids)
        self.assertEqual(ids[0], self.vocab.cls)
        self.assertEqual(ids[-1], self.vocab.sep)
        for w in range(len(segs)):
            self.assertGreaterEqual(starts[w], 1)
            self.assertLess(starts[w], ends[w])
            self.assertLess(ends[w], L)
            # 文節は連結・非重複（文節ごとに tokenize しているので必ず詰まる）
            self.assertEqual(starts[w], ends[w - 1] if w else starts[0])
            self.assertEqual(ids[starts[w] : ends[w]], self.vocab.encode(segs[w]))
        # 多トークン文節が実際に複数トークンになっていること（char 語彙との違い）
        self.assertGreater(ends[0] - starts[0], 1)

        # 1-span Mask は必ず長さ 1 の <mask> になり、以降はシフトする
        ids_m, s_m, e_m = encode_refiner_input(self.vocab, "文脈です。", segs, mask_span_idx=0)
        self.assertEqual(e_m[0] - s_m[0], 1)
        self.assertEqual(ids_m[s_m[0]], self.vocab.mask)
        self.assertEqual(s_m[1], e_m[0])
        self.assertLess(len(ids_m), len(ids))
        # 以降の文節はトークン列が変わらず、位置だけ手前へシフトする
        for w in range(1, len(segs)):
            self.assertEqual(ids_m[s_m[w] : e_m[w]], ids[starts[w] : ends[w]])
        self.assertEqual(ids_m[-1], self.vocab.sep)

    def test_load_refiner_vocab_dispatch(self) -> None:
        v = load_refiner_vocab("sbintuitions/modernbert-ja-30m", vocab_type="subword")
        self.assertIsInstance(v, SubwordRefinerVocab)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "vocab.txt")
            write_vocab(p)
            c = load_refiner_vocab(p, vocab_type="char")
            self.assertIsInstance(c, RefinerVocab)


@unittest.skipUnless(_modernbert_available("sbintuitions/modernbert-ja-70m"), "ModernBERT-ja-70m がローカルにありません")
class TestUnigramVocabExport(unittest.TestCase):
    """``train/export_unigram_vocab.py`` の書き出しと照合。

    Android 側 ``UnigramVocab.kt`` はこのスクリプトの参照実装
    （``encode_reference`` / ``encode_ctx_reference``）と同じ手順を Kotlin に移植したもの。
    ここでは TSV への往復と ``AutoTokenizer`` との分割一致を確かめる。
    """

    MODEL = "sbintuitions/modernbert-ja-70m"

    @classmethod
    def setUpClass(cls) -> None:
        from train.export_unigram_vocab import load_unigram_model

        cls.pieces, cls.scores, cls.unk_id, cls.byte_fallback = load_unigram_model(cls.MODEL)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "unigram_vocab.tsv")
        from train.export_unigram_vocab import write_tsv

        write_tsv(cls.pieces, cls.scores, cls.path)
        from train.export_unigram_vocab import _byte_ids, build_trie, read_tsv

        cls.r_pieces, cls.r_scores = read_tsv(cls.path)
        cls.root = build_trie(cls.r_pieces, cls.r_scores)
        cls.byte_ids = _byte_ids(cls.r_pieces)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _encode(self, text: str):
        from train.export_unigram_vocab import encode_reference

        return encode_reference(self.root, self.r_scores, self.byte_ids, self.unk_id, text)

    def test_tsv_roundtrip_keeps_pieces_and_float32_scores(self) -> None:
        self.assertEqual(len(self.r_pieces), len(self.pieces))
        self.assertEqual(self.r_pieces, self.pieces)
        for a, b in zip(self.r_scores, self.scores):
            self.assertEqual(np.float32(a), np.float32(b))
        # 行番号 = トークン ID なので、特殊トークンの位置も保たれる
        self.assertEqual(self.r_pieces.index("<s>"), 1)
        self.assertEqual(self.r_pieces.index("</s>"), 2)
        self.assertTrue(self.byte_fallback)

    def test_split_matches_auto_tokenizer(self) -> None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.MODEL, local_files_only=True)
        for text in (
            "",
            "日本語の変換精度",
            "ニューギャラリーの開館",
            "4月1日 50cm",
            " abc ABC 123",
            "民意の村長",
            "🎉",
            "🫠",
            "Nayuta は Android 用の日本語 IME です。",
        ):
            self.assertEqual(tok.encode(text, add_special_tokens=False), self._encode(text), msg=text)

    def test_unknown_character_falls_back_to_bytes(self) -> None:
        from train.export_unigram_vocab import encode_ctx_reference

        ids = self._encode("🫠")
        # UTF-8 の 4 バイトが <0xF0><0x9F><0xAB><0xA0> になる
        self.assertEqual(ids, [self.byte_ids[b] for b in "🫠".encode("utf-8")])
        # 文脈は末尾 max_ctx トークンに切り詰める（絵文字は 1 文字 = 4 トークン）
        ctx = "🫠" * 20
        self.assertEqual(len(encode_ctx_reference(self.root, self.r_scores, self.byte_ids, 0, ctx, 32)), 32)
        self.assertEqual(encode_ctx_reference(self.root, self.r_scores, self.byte_ids, 0, ctx, 32), ids * 8)


class _ScriptedRunner:
    """テスト用の決定的 Refiner（``mask_span`` の有無で出力を切り替える）。

    ``runner.gamma_cand`` / ``vocab`` / ``max_ctx`` / ``k`` / ``cand_len`` を持つ点だけ
    ``OnnxRefinerRunner`` と同じ。``calls`` に呼ばれたときの入力を記録する。
    """

    def __init__(self, vocab, p_err, *, cand_len: int = MAX_CAND_LEN, boost: float = 50.0):
        self.vocab = vocab
        self.p_err = list(p_err)
        self.gamma_cand = 1.0
        self.max_ctx = 32
        self.k = MAX_K
        self.cand_len = cand_len
        self.boost = float(boost)
        self.calls = []

    def run(self, sample):
        import math

        self.calls.append((list(sample.surfaces), sample.mask_span))
        W = sample.num_spans
        err = np.asarray(
            [math.log(p / (1.0 - p)) for p in self.p_err[:W]], dtype=np.float32
        )
        cand = np.zeros((W, self.k), dtype=np.float32)
        for w in range(W):
            n = min(len(sample.cands[w]), self.k)
            for j in range(n):
                cand[w, j] = -float(j)
            if sample.mask_span == w:
                # マスクした文節は候補 1 を強く押し上げる（= 修正が発動する）
                cand[w, 1] = self.boost
        return err, cand


class TestMaskRounds(unittest.TestCase):
    """Mask-Predict の 1 / 2 ラウンド制御（``compute_mask_rounds`` と ``condition_surface``）。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vocab_path = os.path.join(self.tmp.name, "vocab.txt")
        write_vocab(self.vocab_path)
        self.vocab = RefinerVocab(self.vocab_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _sample(self) -> RefinerSample:
        return make_sample(
            surfaces=("動機", "は", "空港", "に", "着陸", "し", "た"),
            cands=(
                ("動機", "同機", "同期"),
                ("は",),
                ("空港", "空港駅"),
                ("に",),
                ("着陸", "着陸地"),
                ("し",),
                ("た",),
            ),
            gold_idx=(1, 0, 0, 0, 0, 0, 0),
            is_err=(0, 0, 0, 0, 0, 0, 0),
            supervise_cand=(True,) * 7,
        )

    def _rounds(self, runner, sample, *, rounds, tau_mask, tau_err_apply=0.25, tau_margin=0.5):
        from train.eval_surface_refiner import compute_mask_rounds

        enc = encode_sample(self.vocab, sample)
        return compute_mask_rounds(
            runner,
            sample,
            base_p_err=np.asarray(
                [p for p in runner.p_err[: sample.num_spans]], dtype=np.float64
            ),
            s1=enc["s1_scores"],
            valid=enc["valid_cand_mask"],
            gamma=1.0,
            tau_mask=tau_mask,
            tau_err_apply=tau_err_apply,
            tau_margin=tau_margin,
            rounds=rounds,
        )

    def test_round1_picks_highest_p_err_multi_cand_span(self) -> None:
        sample = self._sample()
        runner = _ScriptedRunner(self.vocab, [0.2, 0.1, 0.9, 0.1, 0.3, 0.1, 0.1])
        info, ms = self._rounds(runner, sample, rounds=1, tau_mask=0.5)
        self.assertEqual([w for w, _ in info], [2])
        self.assertGreaterEqual(ms, 0.0)
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(runner.calls[0][1], 2)  # mask_span == 2

    def test_below_tau_mask_does_not_fire(self) -> None:
        sample = self._sample()
        runner = _ScriptedRunner(self.vocab, [0.2, 0.1, 0.4, 0.1, 0.3, 0.1, 0.1])
        info, ms = self._rounds(runner, sample, rounds=1, tau_mask=0.5)
        self.assertEqual(info, [])
        self.assertEqual(ms, 0.0)
        self.assertEqual(runner.calls, [])

    def test_round2_uses_updated_text_and_another_span(self) -> None:
        sample = self._sample()
        # 0.9 -> w2, 0.6 -> w0。Round 1 で w2 が修正され、Round 2 は別スパン w0 を狙う
        runner = _ScriptedRunner(self.vocab, [0.6, 0.1, 0.9, 0.1, 0.3, 0.1, 0.1])
        info, _ms = self._rounds(runner, sample, rounds=2, tau_mask=0.5)
        self.assertEqual([w for w, _ in info], [2, 0])
        # 1 回目: 元テキストを w2 マスク / 2 回目: 更新後テキストを w0 マスク
        self.assertEqual(runner.calls[0][1], 2)
        self.assertEqual(runner.calls[0][0], list(sample.surfaces))
        # 2 回目以降は「更新後テキスト」（w2 が候補 1 = 空港駅 になっている）
        refreshed = [c[0] for c in runner.calls[1:]]
        self.assertTrue(any("空港駅" in c for c in refreshed))
        masked_w0 = [c for c in runner.calls if c[1] == 0]
        self.assertTrue(masked_w0)
        self.assertIn("空港駅", masked_w0[0][0])

    def test_condition_surface_applies_both_rounds(self) -> None:
        from train.eval_surface_refiner import condition_surface

        sample = self._sample()
        runner = _ScriptedRunner(self.vocab, [0.6, 0.1, 0.9, 0.1, 0.3, 0.1, 0.1])
        enc = encode_sample(self.vocab, sample)
        p_err = np.asarray([0.6, 0.1, 0.9, 0.1, 0.3, 0.1, 0.1], dtype=np.float64)
        memo = {}

        def mask_fn(rounds, gamma, tm, te, tg):
            key = (rounds, gamma, tm, te, tg)
            if key not in memo:
                from train.eval_surface_refiner import compute_mask_rounds

                memo[key] = compute_mask_rounds(
                    runner,
                    sample,
                    base_p_err=p_err,
                    s1=enc["s1_scores"],
                    valid=enc["valid_cand_mask"],
                    gamma=gamma,
                    tau_mask=tm,
                    tau_err_apply=te,
                    tau_margin=tg,
                    rounds=rounds,
                )
            return memo[key]

        entry = {
            "surfaces": list(sample.surfaces),
            "cands": [list(c) for c in sample.cands],
            "s1": enc["s1_scores"],
            "valid": enc["valid_cand_mask"],
            "pred_idx": list(sample.pred_idx),
            "cand": np.zeros((sample.num_spans, MAX_K), dtype=np.float32),
            "p_err": p_err,
            "mask_fn": mask_fn,
        }
        surf1, fired1 = condition_surface(
            entry, gamma=1.0, use_mask=True, tau_mask=0.5, tau_err_apply=0.25, tau_margin=0.5,
            mask_rounds=1,
        )
        surf2, fired2 = condition_surface(
            entry, gamma=1.0, use_mask=True, tau_mask=0.5, tau_err_apply=0.25, tau_margin=0.5,
            mask_rounds=2,
        )
        self.assertTrue(fired1 and fired2)
        self.assertIn("空港駅", surf1)  # Round 1 だけで w2 が直る
        self.assertIn("同機", surf2)   # Round 2 で w0 も直る
        self.assertEqual(surf1.count("空港駅"), 1)
        # Pass 1 無し（use_mask=False）では何も変わらない
        surf0, fired0 = condition_surface(
            entry, gamma=1.0, use_mask=False, tau_mask=0.5, tau_err_apply=0.25, tau_margin=0.5,
            mask_rounds=2,
        )
        self.assertFalse(fired0)
        self.assertEqual(surf0, "".join(sample.surfaces))


class TestModernBertTiny(unittest.TestCase):
    """小型ランダム初期化 ModernBERT で forward と opset 17 書き出しの数値一致を確認する。"""

    @classmethod
    def setUpClass(cls) -> None:
        from transformers import ModernBertConfig, ModernBertModel

        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)
        torch.manual_seed(0)
        cfg = ModernBertConfig(
            vocab_size=cls.vocab.size,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=128,
            pad_token_id=3,
            eos_token_id=2,
            bos_token_id=1,
            cls_token_id=1,
            sep_token_id=2,
        )
        cls.model = SurfaceRefiner(
            ModernBertModel(cfg), 64, dropout=0.0, span_dropout=1.0
        ).eval()
        cls.net = InferenceRefiner(cls.model).eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _batch(self):
        from train.surface_refiner import collate_samples

        return collate_samples([make_sample(), make_sample()], self.vocab)

    def test_forward_shapes(self) -> None:
        bt = self._batch()
        with torch.no_grad():
            err, cand = self.model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
        W = bt["starts"].shape[1]
        self.assertEqual(tuple(err.shape), (2, W))
        self.assertEqual(tuple(cand.shape), (2, W, MAX_K))
        self.assertLess(float(cand[0, 1, 1]), -1000.0)

    def test_opset17_export_matches_torch_with_mask_tokens(self) -> None:
        """スパン内に ``<mask>`` を混ぜても opset 17 書き出しが数値一致する。"""
        import onnxruntime as ort

        from train.export_refiner_onnx import _DYNAMIC_AXES, _INPUT_NAMES, make_dummy_inputs

        shapes = [(1, 48, 8), (2, 64, 10)]
        feeds = [
            make_dummy_inputs(
                b, s, w, MAX_K, MAX_CAND_LEN, self.vocab.size,
                seed=10 + i,
                mask_token_id=self.vocab.mask,
                mask_span_prob=0.5,
            )
            for i, (b, s, w) in enumerate(shapes)
        ]
        for feed in feeds:
            self.assertGreater(int((feed["input_ids"] == self.vocab.mask).sum()), 0)
        with torch.no_grad():
            refs = [self.net(*[torch.from_numpy(f[n]) for n in _INPUT_NAMES]) for f in feeds]
        path = os.path.join(self.tmp.name, "tiny_modernbert_mask.onnx")
        with torch.no_grad():
            torch.onnx.export(
                self.net,
                tuple(torch.from_numpy(feeds[0][n]) for n in _INPUT_NAMES),
                path,
                input_names=_INPUT_NAMES,
                output_names=["err_logits", "cand_logits"],
                dynamic_axes=_DYNAMIC_AXES,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        for (b, seq, w), feed, ref in zip(shapes, feeds, refs):
            out = sess.run(None, feed)
            self.assertLess(float(np.max(np.abs(ref[0].numpy() - out[0]))), 1e-4)
            self.assertLess(float(np.max(np.abs(ref[1].numpy() - out[1]))), 1e-4)

    def test_opset17_export_matches_torch(self) -> None:
        import onnxruntime as ort

        from train.export_refiner_onnx import _DYNAMIC_AXES, _INPUT_NAMES, make_dummy_inputs

        shapes = [(1, 40, 6), (2, 56, 10)]
        feeds = [
            make_dummy_inputs(b, s, w, MAX_K, MAX_CAND_LEN, self.vocab.size, seed=i)
            for i, (b, s, w) in enumerate(shapes)
        ]
        with torch.no_grad():
            refs = [
                self.net(*[torch.from_numpy(f[n]) for n in _INPUT_NAMES]) for f in feeds
            ]
        path = os.path.join(self.tmp.name, "tiny_modernbert.onnx")
        with torch.no_grad():
            torch.onnx.export(
                self.net,
                tuple(torch.from_numpy(feeds[0][n]) for n in _INPUT_NAMES),
                path,
                input_names=_INPUT_NAMES,
                output_names=["err_logits", "cand_logits"],
                dynamic_axes=_DYNAMIC_AXES,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        import onnx

        model = onnx.load(path)
        self.assertEqual(model.opset_import[0].version, 17)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        for (b, seq, w), feed, ref in zip(shapes, feeds, refs):
            out = sess.run(None, feed)
            self.assertEqual(tuple(out[0].shape), (b, w))
            self.assertEqual(tuple(out[1].shape), (b, w, MAX_K))
            self.assertLess(float(np.max(np.abs(ref[0].numpy() - out[0]))), 1e-4)
            self.assertLess(float(np.max(np.abs(ref[1].numpy() - out[1]))), 1e-4)


class _FakeSubwordVocab:
    """``SubwordRefinerVocab`` と同じ契約の最小フェイク（1 語 = 1 サブワード）。

    ModernBERT-ja のトークナイザが無い環境でも Cross-View 蒸留の配線を検証できる
    よう、文字列全体を 1 トークンに潰す（char 語彙との差がはっきり出る）。
    """

    is_subword = True
    cls, sep, pad, mask, unk = 1, 2, 3, 5, 0
    size = 2000

    def encode(self, text: str) -> list:
        if not text:
            return []
        return [100 + (zlib.crc32(text.encode("utf-8")) % 1000)]

    def encode_ctx(self, ctx: str, max_ctx: int) -> list:
        return self.encode(ctx)[-max_ctx:] if ctx else []


def _cv_records() -> list:
    """``build_training_records`` が返す形の最小レコード（2 スパン）。"""
    return [
        {
            "ctx": "文脈",
            "read": "どうきはくうこうに",
            "gold_surfs": ["動機", "は", "空港", "に"],
            "targets": [
                {"wi": 0, "rs": 0, "re": 3, "cands": ["動機", "同機"],
                 "local_neg": [-1.0, -2.0], "gold_idx": 1},
                {"wi": 2, "rs": 6, "re": 8, "cands": ["空港", "港"],
                 "local_neg": [-0.5, -3.0], "gold_idx": 0},
            ],
        },
        {
            "ctx": "",
            "read": "うくきにしった",
            "gold_surfs": ["空港", "に", "し", "た"],
            "targets": [
                {"wi": 0, "rs": 0, "re": 2, "cands": ["空港", "空"],
                 "local_neg": [-0.2, -0.4], "gold_idx": 1},
            ],
        },
    ]


class TestCrossViewSubword(unittest.TestCase):
    """教師サブワード語彙 + 生徒 char 語彙の Cross-View 蒸留が配線として正しいこと。

    実データ・実 ModernBERT を使わずに、``collate_crossview`` が語彙ごとに別の候補
    id を作ること、教師と生徒がそれぞれ自分の語彙の id を受け取ること、生徒まで
    勾配が流れることを確認する（GPU 学習を回す前の安全網）。
    """

    def setUp(self) -> None:
        import train.train_stage1_crossview as cv

        self.cv = cv
        self.tmp = tempfile.TemporaryDirectory()
        self.vocab_path = os.path.join(self.tmp.name, "vocab.txt")
        write_vocab(self.vocab_path)
        self.s_vocab = RefinerVocab(self.vocab_path)
        self.t_vocab = _FakeSubwordVocab()
        torch.manual_seed(0)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cand_ids_use_each_vocab(self) -> None:
        bt = self.cv.collate_crossview(_cv_records(), self.s_vocab, self.t_vocab)
        for key in ("s_cand_ids", "s_cand_mask", "t_cand_ids", "t_cand_mask"):
            self.assertIn(key, bt)
            self.assertEqual(tuple(bt[key].shape), (2, 2, MAX_K, MAX_CAND_LEN))
        # char 語彙は 2 文字 -> 2 id、サブワード語彙は 1 語 -> 1 id
        self.assertEqual(int(bt["s_cand_mask"][0, 0, 0].sum()), 2)
        self.assertEqual(int(bt["t_cand_mask"][0, 0, 0].sum()), 1)
        self.assertFalse(torch.equal(bt["s_cand_ids"], bt["t_cand_ids"]))
        # 教師系列はサブワード語彙の id 空間（char 語彙の size を超えてよい）
        self.assertGreater(int(bt["t_input_ids"].max()), 5)

    def test_teacher_and_student_forward_backward(self) -> None:
        cv = self.cv
        bt = cv.collate_crossview(_cv_records(), self.s_vocab, self.t_vocab)
        # テスト語彙は同じ文字を複数行に持つので、実 id の最大値から語彙サイズを決める
        s_size = max(int(bt[k].max()) for k in ("s_input_ids", "s_cand_ids")) + 1
        teacher = build_surface_refiner(
            "scratch-tiny", vocab_size=self.t_vocab.size, dropout=0.0,
            mask_token_id=self.t_vocab.mask, cand_emb_norm=True,
        ).eval()
        scorer = SpanScorer(
            build_surface_refiner("scratch-tiny", vocab_size=s_size, dropout=0.0).encoder,
            128,
            cand_pos=True,
        )

        with torch.no_grad():
            _, t_cand = teacher(
                bt["t_input_ids"], bt["t_attention_mask"], bt["t_starts"], bt["t_ends"],
                bt["t_cand_ids"], bt["t_cand_mask"],
            )
        self.assertEqual(tuple(t_cand.shape), (2, 2, MAX_K))
        self.assertLess(float(t_cand[0, 1, 3]), -1000.0)

        logits = cv.forward_student(
            scorer,
            bt["s_input_ids"], bt["s_attention_mask"], bt["s_starts"], bt["s_ends"],
            bt["s_cand_ids"], bt["s_cand_mask"],
        )
        self.assertEqual(tuple(logits.shape), (2, 2, MAX_K))
        loss = (
            F.cross_entropy(logits[0, 0].unsqueeze(0), bt["gold"][0, 0].unsqueeze(0))
            + F.cross_entropy(logits[1, 0].unsqueeze(0), bt["gold"][1, 0].unsqueeze(0))
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in scorer.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertIsNotNone(scorer.cand_pos_emb.weight.grad)


# ---------------------------------------------------------------------------
# Phase B（前後文脈 3 分割 / 文途中 </s> 制御 / CMLM 可変マスク /
#          スパン単位 ReadingSpanEmb / 対照マージン損失）
# ---------------------------------------------------------------------------


def make_multi_sample() -> RefinerSample:
    """Phase B の拡張テスト用（6 文節・複数候補を 3 文節持つサンプル）。"""
    s = make_sample(
        surfaces=("動機", "は", "空港", "に", "着陸", "し"),
        cands=(
            ("動機", "同機"),
            ("は",),
            ("空港", "空", "港"),
            ("に",),
            ("着陸", "着陸地"),
            ("し",),
        ),
        gold_idx=(1, 0, 0, 0, 0, 0),
        is_err=(0, 0, 0, 0, 0, 0),
        supervise_cand=(True, False, True, False, True, False),
    )
    s.span_reads = ["どうき", "は", "くうこう", "に", "ちゃくりく", "し"]
    return s


def _gold_text(sample: RefinerSample) -> str:
    """``gold_surface`` と同じ規則で対象区間の正解表記を連結する（テスト側の期待値）。"""
    out = []
    for w in range(sample.num_spans):
        g = sample.gold_idx[w]
        out.append(sample.cands[w][g] if 0 <= g < len(sample.cands[w]) else sample.surfaces[w])
    return "".join(out)


class TestPhaseBEncode(unittest.TestCase):
    """``mid_no_sep`` / 右文脈 / 複数マスクの符号化。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.vocab_path = os.path.join(self.tmp.name, "vocab.txt")
        write_vocab(self.vocab_path)
        self.vocab = RefinerVocab(self.vocab_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_mid_no_sep_drops_sep_in_mid_sentence(self) -> None:
        """文途中の左文脈では ``[SEP]`` を挟まず直結する（トークンが 1 個減る）。"""
        ctx = "私は"
        segs = ["空港", "に"]
        ids_p, s_p, _ = encode_refiner_input(self.vocab, ctx, segs)
        ids_m, s_m, _ = encode_refiner_input(self.vocab, ctx, segs, mid_no_sep=True)
        n = len(self.vocab.encode(ctx))
        # 従来: [CLS] ctx... [SEP] 空港 ...
        self.assertEqual(ids_p[1 + n], self.vocab.sep)
        self.assertEqual(s_p[0], 2 + n)
        # mid_no_sep: [CLS] ctx... 空港 ...（1 トークン減、starts も手前へ）
        self.assertEqual(len(ids_m), len(ids_p) - 1)
        self.assertEqual(s_m[0], 1 + n)
        self.assertEqual(ids_m[s_m[0]], self.vocab.encode("空港")[0])
        self.assertEqual(ids_m[-1], self.vocab.sep)

    def test_mid_no_sep_keeps_sep_at_sentence_end(self) -> None:
        """左文脈が文末文字で終わるなら ``mid_no_sep`` でも ``[SEP]`` を残す。"""
        ctx = "私は。"
        segs = ["空港"]
        ids_p, s_p, _ = encode_refiner_input(self.vocab, ctx, segs)
        ids_m, s_m, _ = encode_refiner_input(self.vocab, ctx, segs, mid_no_sep=True)
        self.assertEqual(ids_m, ids_p)
        self.assertEqual(s_m, s_p)

    def test_mid_no_sep_keeps_sep_when_ctx_is_empty(self) -> None:
        """左文脈が無いときは ``[SEP]`` を残す（``[CLS]`` の直後に置く）。"""
        ids_p, s_p, _ = encode_refiner_input(self.vocab, "", ["空港"])
        ids_m, s_m, _ = encode_refiner_input(self.vocab, "", ["空港"], mid_no_sep=True)
        self.assertEqual(ids_m, ids_p)
        self.assertEqual(ids_m[1], self.vocab.sep)
        self.assertEqual(s_m, s_p)

    def test_right_ctx_appends_head_tokens(self) -> None:
        """右文脈は表記列の後ろに付き、``mid_no_sep`` なら ``[SEP]`` を挟まない。"""
        right = "着陸した"
        right_ids = self.vocab.encode(right)
        ids_m, _s, e_m = encode_refiner_input(
            self.vocab, "私は", ["空港"], mid_no_sep=True, right_ctx=right
        )
        self.assertEqual(ids_m[-1], self.vocab.sep)
        self.assertEqual(ids_m[-1 - len(right_ids) : -1], right_ids)
        # 表記列の直後（[SEP] 無し）に右文脈が続く
        self.assertEqual(ids_m[e_m[0]], right_ids[0])
        # mid_no_sep=False なら表記列と右文脈の間に [SEP] が入る
        ids_p, _sp, e_p = encode_refiner_input(self.vocab, "私は", ["空港"], right_ctx=right)
        self.assertEqual(ids_p[e_p[0]], self.vocab.sep)
        self.assertEqual(ids_p[e_p[0] + 1], right_ids[0])

    def test_right_ctx_keeps_head_and_truncates(self) -> None:
        """右文脈は左と逆で **先頭** ``max_right_ctx`` トークンを残す。"""
        right = "着陸した着陸した"
        full = self.vocab.encode(right)
        ids, _s, _e = encode_refiner_input(
            self.vocab, "", ["空港"], right_ctx=right, max_right_ctx=3
        )
        self.assertEqual(ids[-4:-1], full[:3])
        self.assertEqual(ids[-1], self.vocab.sep)

    def test_right_ctx_keeps_sep_when_starting_with_sentence_end(self) -> None:
        """右文脈が文末文字で始まるなら ``mid_no_sep`` でも ``[SEP]`` を挟む。"""
        right = "。着陸"
        ids, _s, e = encode_refiner_input(
            self.vocab, "私は", ["空港"], mid_no_sep=True, right_ctx=right
        )
        self.assertEqual(ids[e[0]], self.vocab.sep)

    def test_multi_mask_spans(self) -> None:
        """``mask_spans`` で複数文節をまとめて ``[MASK]`` 化しても区間は整合する。"""
        segs = ["動機", "は", "空港", "に"]
        ids, starts, ends = encode_refiner_input(self.vocab, "", segs, mask_spans=[0, 2])
        for w in (0, 2):
            self.assertEqual(ends[w] - starts[w], 1)
            self.assertEqual(ids[starts[w]], self.vocab.mask)
        for w in (1, 3):
            self.assertEqual(ids[starts[w] : ends[w]], self.vocab.encode(segs[w]))
        # 文節は連結・非重複
        for w in range(1, len(segs)):
            self.assertEqual(starts[w], ends[w - 1])
        self.assertEqual(ids[-1], self.vocab.sep)

    def test_mask_spans_takes_priority_over_mask_span_idx(self) -> None:
        """``mask_spans`` 指定時は ``mask_span_idx``（後方互換引数）より優先する。"""
        segs = ["動機", "は", "空港"]
        ids, starts, ends = encode_refiner_input(
            self.vocab, "", segs, mask_span_idx=1, mask_spans=[0]
        )
        self.assertEqual(ids[starts[0]], self.vocab.mask)
        self.assertEqual(ids[starts[1] : ends[1]], self.vocab.encode("は"))
        self.assertEqual(ids[starts[2] : ends[2]], self.vocab.encode("空港"))

    def test_encode_span_reads_shapes_and_truncation(self) -> None:
        reads = ["どうき", "", "あ" * (MAX_READ_LEN + 5)]
        read_ids, read_mask = encode_span_reads(self.vocab, reads)
        self.assertEqual(read_ids.shape, (3, MAX_READ_LEN))
        self.assertEqual(read_mask.shape, (3, MAX_READ_LEN))
        self.assertEqual(int(read_mask[0].sum()), len(self.vocab.encode("どうき")))
        # 空文字はマスク 0（パディング扱い）
        self.assertEqual(int(read_mask[1].sum()), 0)
        # 長すぎる読みは先頭 MAX_READ_LEN トークンで切る
        self.assertEqual(int(read_mask[2].sum()), MAX_READ_LEN)
        # 読みが無いサンプルは W=0 の空配列
        empty_ids, empty_mask = encode_span_reads(self.vocab, None)
        self.assertEqual(empty_ids.shape, (0, MAX_READ_LEN))
        self.assertEqual(empty_mask.shape, (0, MAX_READ_LEN))

    def test_encode_sample_and_collate_include_reads(self) -> None:
        """``encode_sample`` / ``collate_samples`` が ``read_ids`` / ``read_mask`` を返す。"""
        from train.surface_refiner import collate_samples

        sample = make_sample()
        sample.span_reads = ["どうき"] * sample.num_spans
        enc = encode_sample(self.vocab, sample)
        self.assertIn("read_ids", enc)
        self.assertIn("read_mask", enc)
        self.assertEqual(enc["read_ids"].shape, (sample.num_spans, MAX_READ_LEN))
        bt = collate_samples([sample, sample], self.vocab)
        self.assertEqual(tuple(bt["read_ids"].shape), (2, sample.num_spans, MAX_READ_LEN))
        self.assertEqual(tuple(bt["read_mask"].shape), (2, sample.num_spans, MAX_READ_LEN))
        # span_reads が None でも 0 埋めで形状が揃う
        bt2 = collate_samples([make_sample()], self.vocab)
        self.assertEqual(tuple(bt2["read_ids"].shape), (1, 7, MAX_READ_LEN))
        self.assertEqual(int(bt2["read_mask"].sum()), 0)


class TestPhaseBAugment(unittest.TestCase):
    """``augment_context_slice``（3 分割）と ``augment_cmlm_masks``（可変マスク）。"""

    def test_context_slice_keeps_target_window(self) -> None:
        """対象区間だけが残り、左文脈・右文脈・読み・正解が整合する。"""
        orig = make_multi_sample()
        sample = make_multi_sample()
        ok = augment_context_slice(
            sample,
            random.Random(0),
            p_slice=1.0,
            p_drop_left=0.0,
            p_keep_right=1.0,
        )
        self.assertTrue(ok)
        self.assertGreaterEqual(sample.num_spans, 2)
        self.assertLess(sample.num_spans, orig.num_spans)
        # 各フィールドの長さが揃っている
        W = sample.num_spans
        self.assertEqual(len(sample.cands), W)
        self.assertEqual(len(sample.pred_idx), W)
        self.assertEqual(len(sample.gold_idx), W)
        self.assertEqual(len(sample.is_err), W)
        self.assertEqual(len(sample.supervise_err), W)
        self.assertEqual(len(sample.supervise_cand), W)
        self.assertEqual(len(sample.span_reads or []), W)
        self.assertEqual(sample.s1_scores.shape[0], W)
        # 残った表記列が元サンプルのどこかに一致する = 連続区間の切り出しになっている
        found = None
        for a in range(orig.num_spans):
            for b in range(a + 2, orig.num_spans + 1):
                if orig.surfaces[a:b] == sample.surfaces:
                    found = (a, b)
                    break
            if found:
                break
        self.assertIsNotNone(found)
        a, b = found
        # 左文脈 = 前置きの正解表記、右文脈 = 後置きの正解表記
        left = "".join(
            orig.cands[w][orig.gold_idx[w]]
            if 0 <= orig.gold_idx[w] < len(orig.cands[w])
            else orig.surfaces[w]
            for w in range(a)
        )
        right = "".join(
            orig.cands[w][orig.gold_idx[w]]
            if 0 <= orig.gold_idx[w] < len(orig.cands[w])
            else orig.surfaces[w]
            for w in range(b, orig.num_spans)
        )
        self.assertEqual(sample.ctx, left)
        self.assertEqual(sample.right_ctx, right)
        # 対象区間は複数候補スパンを 1 つ以上含む（候補再採点の教師が残る）
        self.assertTrue(
            any(len([c for c in sample.cands[w] if c.strip()]) >= 2 for w in range(W))
        )
        # gold は対象区間の正解表記、read は対象区間の読み
        self.assertEqual(sample.gold, _gold_text(sample))
        self.assertEqual(sample.read, "".join(sample.span_reads or []))
        # 文節 index が変わるのでマスク指定は捨てる
        self.assertIsNone(sample.mask_span)
        self.assertIsNone(sample.mask_spans)

    def test_context_slice_probability_zero_is_noop(self) -> None:
        sample = make_multi_sample()
        before = (list(sample.surfaces), sample.ctx, sample.right_ctx)
        self.assertFalse(augment_context_slice(sample, random.Random(0), p_slice=0.0))
        self.assertEqual((list(sample.surfaces), sample.ctx, sample.right_ctx), before)

    def test_context_slice_requires_min_spans(self) -> None:
        """``num_spans < min_spans`` なら何もしない。"""
        sample = make_sample()  # 7 文節
        self.assertFalse(
            augment_context_slice(sample, random.Random(0), p_slice=1.0, min_spans=10)
        )
        self.assertEqual(sample.num_spans, 7)

    def test_context_slice_drop_left_clears_ctx(self) -> None:
        sample = make_multi_sample()
        ok = augment_context_slice(
            sample, random.Random(1), p_slice=1.0, p_drop_left=1.0, p_keep_right=0.0
        )
        self.assertTrue(ok)
        self.assertEqual(sample.ctx, "")
        self.assertEqual(sample.right_ctx, "")

    def test_cmlm_masks_select_multi_cand_spans(self) -> None:
        """CMLM は複数候補スパンから選び、``supervise_err`` を落とす。"""
        sample = make_multi_sample()
        chosen = augment_cmlm_masks(
            sample, random.Random(0), p_cmlm=1.0, min_ratio=0.5, max_ratio=0.5
        )
        self.assertTrue(chosen)
        self.assertEqual(sample.mask_spans, chosen)
        self.assertIsNone(sample.mask_span)
        multi = {0, 2, 4}
        for w in chosen:
            self.assertIn(w, multi)
            self.assertFalse(sample.supervise_err[w])
        # 選ばれなかった複数候補スパンは err 教師が残る
        for w in multi - set(chosen):
            self.assertTrue(sample.supervise_err[w])
        self.assertEqual(len(chosen), 2)  # round(0.5 * 3)

    def test_cmlm_masks_disabled_returns_empty(self) -> None:
        sample = make_multi_sample()
        self.assertEqual(augment_cmlm_masks(sample, random.Random(0), p_cmlm=0.0), [])
        self.assertIsNone(sample.mask_spans)

    def test_cmlm_masks_ratio_within_bounds(self) -> None:
        """マスク率は ``Uniform(min_ratio, max_ratio)`` の範囲に収まる。"""
        n_multi = 3
        for seed in range(20):
            sample = make_multi_sample()
            chosen = augment_cmlm_masks(
                sample,
                random.Random(seed),
                p_cmlm=1.0,
                min_ratio=0.30,
                max_ratio=0.60,
            )
            self.assertGreaterEqual(len(chosen), max(1, int(round(0.30 * n_multi))))
            self.assertLessEqual(len(chosen), max(1, int(round(0.60 * n_multi))))

    def test_cmlm_masks_no_multi_cand_returns_empty(self) -> None:
        """複数候補スパンが無ければマスクしない（学習信号が無いため）。"""
        sample = make_sample(
            surfaces=("は", "に"),
            cands=(("は",), ("に",)),
            gold_idx=(0, 0),
            is_err=(0, 0),
            supervise_cand=(False, False),
        )
        self.assertEqual(augment_cmlm_masks(sample, random.Random(0), p_cmlm=1.0), [])


class TestPhaseBModel(unittest.TestCase):
    """``span_dropout=1.0`` で複数マスク時も ``h_mask`` が残ること・読み埋め込み。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)
        torch.manual_seed(0)
        cls.model = build_surface_refiner(
            "scratch-tiny",
            vocab_size=cls.vocab.size,
            span_dropout=1.0,
            mask_token_id=cls.vocab.mask,
            use_reading_emb=True,
        )
        cls.model.eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _batch(self, samples):
        from train.surface_refiner import collate_samples

        return collate_samples(samples, self.vocab)

    def test_multiple_mask_spans_keep_h_mask(self) -> None:
        """CMLM で複数文節をマスクしても、その全箇所で ``h_mask`` が残る。"""
        sample = make_multi_sample()
        sample.mask_spans = [0, 2]
        for w in sample.mask_spans:
            sample.supervise_err[w] = False
        bt = self._batch([sample])
        self.assertEqual(int((bt["input_ids"] == self.vocab.mask).sum()), 2)

        seen = []

        def hook(_module, inputs, _output):
            seen.append(inputs[0].detach().clone())

        h = self.model.cand_proj.register_forward_hook(hook)
        try:
            with torch.no_grad():
                self.model(
                    bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                    bt["cand_ids"], bt["cand_mask"],
                )
        finally:
            h.remove()

        span_ctx = seen[0][0, :, 2 * self.model.hidden :]  # (W, D)
        self.assertGreater(float(span_ctx[0].abs().max()), 1e-3)
        self.assertGreater(float(span_ctx[2].abs().max()), 1e-3)
        others = [w for w in range(span_ctx.shape[0]) if w not in (0, 2)]
        self.assertLess(float(span_ctx[others].abs().max()), 1e-8)

    def _read_model(self) -> SurfaceRefiner:
        """読み埋め込みありのテスト用モデル（テストごとに独立に作る）。"""
        torch.manual_seed(0)
        return build_surface_refiner(
            "scratch-tiny",
            vocab_size=self.vocab.size,
            span_dropout=1.0,
            mask_token_id=self.vocab.mask,
            use_reading_emb=True,
        ).eval()

    def test_reading_emb_zero_init_matches_baseline(self) -> None:
        """``read_proj`` / 位置埋め込みはゼロ初期化なので、初期出力はベースラインと一致する。"""
        model = self._read_model()
        sample = make_multi_sample()
        bt = self._batch([sample])
        self.assertTrue(model.use_reading_emb)
        self.assertEqual(float(model.read_proj.weight.detach().abs().sum()), 0.0)
        self.assertEqual(float(model.read_proj.bias.detach().abs().sum()), 0.0)
        self.assertEqual(float(model.read_pos_emb.weight.detach().abs().sum()), 0.0)
        self.assertGreater(int(bt["read_mask"].sum()), 0)
        with torch.no_grad():
            err_a, cand_a = model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
            err_b, cand_b = model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"], bt["read_ids"], bt["read_mask"],
            )
        self.assertLess(float((err_a - err_b).abs().max()), 1e-6)
        self.assertLess(float((cand_a - cand_b).abs().max()), 1e-6)

    def test_reading_emb_changes_outputs_after_update(self) -> None:
        """``read_proj`` に値を入れれば読みで出力が変わる（勾配が通る経路であること）。"""
        model = self._read_model()
        bt = self._batch([make_multi_sample()])
        with torch.no_grad():
            _e, cand_base = model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"],
            )
            _e2, cand_read = model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"], bt["read_ids"], bt["read_mask"],
            )
            # ゼロ初期化なので読みを渡しても出力は変わらない
            self.assertLess(float((cand_base - cand_read).abs().max()), 1e-6)
            g = torch.Generator().manual_seed(3)
            for p_ in (model.read_proj.weight, model.read_proj.bias):
                p_.copy_(torch.randn(p_.shape, generator=g) * 0.1)
            _e3, cand_after = model(
                bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
                bt["cand_ids"], bt["cand_mask"], bt["read_ids"], bt["read_mask"],
            )
        self.assertGreater(float((cand_read - cand_after).abs().max()), 1e-4)

    def test_reading_emb_backward_reaches_read_proj(self) -> None:
        """読み埋め込みを使った forward の損失から ``read_proj`` へ勾配が流れる。"""
        model = self._read_model()
        bt = self._batch([make_multi_sample()])
        with torch.no_grad():
            model.read_proj.weight.copy_(torch.full(model.read_proj.weight.shape, 0.01))
        err, cand = model(
            bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
            bt["cand_ids"], bt["cand_mask"], bt["read_ids"], bt["read_mask"],
        )
        losses = refiner_losses(err, cand, bt)
        losses["total"].backward()
        self.assertIsNotNone(model.read_proj.weight.grad)
        self.assertGreater(float(model.read_proj.weight.grad.abs().sum()), 0.0)
        model.zero_grad(set_to_none=True)

    def test_opset17_eight_inputs_matches_torch(self) -> None:
        """読み埋め込みありの 8 入力 ONNX（opset 17）が PyTorch と一致する。"""
        import onnx
        import onnxruntime as ort

        from train.export_refiner_onnx import (
            _DYNAMIC_AXES_READ,
            _INPUT_NAMES_READ,
            make_dummy_inputs,
        )

        torch.manual_seed(5)
        model = build_surface_refiner(
            "scratch-tiny",
            vocab_size=self.vocab.size,
            span_dropout=1.0,
            mask_token_id=self.vocab.mask,
            use_reading_emb=True,
        ).eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(11)
            model.read_proj.weight.copy_(
                torch.randn(model.read_proj.weight.shape, generator=g) * 0.2
            )
            model.read_proj.bias.copy_(
                torch.randn(model.read_proj.bias.shape, generator=g) * 0.2
            )
            model.read_pos_emb.weight.copy_(
                torch.randn(model.read_pos_emb.weight.shape, generator=g) * 0.1
            )
            model.read_pos_gate.weight.copy_(
                torch.randn(model.read_pos_gate.weight.shape, generator=g) * 0.1
            )
        net = InferenceRefinerWithRead(model).eval()
        read_len = 8
        shapes = [(1, 40, 6), (2, 56, 10)]
        feeds = [
            make_dummy_inputs(
                b, s, w, MAX_K, MAX_CAND_LEN, self.vocab.size, seed=i, read_len=read_len
            )
            for i, (b, s, w) in enumerate(shapes)
        ]
        for feed in feeds:
            self.assertEqual(feed["read_ids"].shape[-1], read_len)
            self.assertGreater(int((feed["read_mask"] == 0).sum()), 0)
        with torch.no_grad():
            refs = [net(*[torch.from_numpy(f[n]) for n in _INPUT_NAMES_READ]) for f in feeds]
            path = os.path.join(self.tmp.name, "phaseb_read.onnx")
            torch.onnx.export(
                net,
                tuple(torch.from_numpy(feeds[0][n]) for n in _INPUT_NAMES_READ),
                path,
                input_names=_INPUT_NAMES_READ,
                output_names=["err_logits", "cand_logits"],
                dynamic_axes=_DYNAMIC_AXES_READ,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        model_onnx = onnx.load(path)
        self.assertEqual(model_onnx.opset_import[0].version, 17)
        self.assertEqual([i.name for i in model_onnx.graph.input], _INPUT_NAMES_READ)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        for (b, seq, w), feed, ref in zip(shapes, feeds, refs):
            out = sess.run(None, feed)
            self.assertEqual(tuple(out[0].shape), (b, w))
            self.assertEqual(tuple(out[1].shape), (b, w, MAX_K))
            self.assertLess(float(np.max(np.abs(ref[0].numpy() - out[0]))), 1e-4)
            self.assertLess(float(np.max(np.abs(ref[1].numpy() - out[1]))), 1e-4)


class TestMarginLoss(unittest.TestCase):
    """``refiner_losses`` の対照マージン損失（``margin_weight`` / ``margin``）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)
        torch.manual_seed(0)
        cls.model = build_surface_refiner("scratch-tiny", vocab_size=cls.vocab.size)
        cls.model.eval()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _batch(self, samples):
        from train.surface_refiner import collate_samples

        return collate_samples(samples, self.vocab)

    def _forward(self, samples):
        bt = self._batch(samples)
        err, cand = self.model(
            bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
            bt["cand_ids"], bt["cand_mask"],
        )
        return bt, err, cand

    def test_default_keeps_previous_total(self) -> None:
        """``margin_weight=0``（既定）では従来と同じ総損失になる。"""
        bt, err, cand = self._forward([make_sample()])
        losses = refiner_losses(err, cand, bt, err_pos_weight=3.0, cand_raw_weight=0.3)
        expected = losses["err"] + losses["cand_fused"] + 0.3 * losses["cand_raw"]
        self.assertAlmostEqual(float(losses["total"]), float(expected), places=6)
        # ``"margin"`` は常に実測用に返すが、重み 0 なので総損失には効かない
        with_m = refiner_losses(err, cand, bt, margin_weight=0.0, margin=1000.0)
        self.assertAlmostEqual(float(with_m["total"]), float(expected), places=6)

    def test_margin_is_added_with_weight(self) -> None:
        """``margin_weight`` 倍した ``L_margin`` が ``total`` に加算される。"""
        bt, err, cand = self._forward([make_multi_sample()])
        base = refiner_losses(err, cand, bt, err_pos_weight=3.0, cand_raw_weight=0.3)
        with_m = refiner_losses(
            err,
            cand,
            bt,
            err_pos_weight=3.0,
            cand_raw_weight=0.3,
            margin_weight=2.0,
            margin=1000.0,
        )
        self.assertGreater(float(with_m["margin"]), 0.0)
        diff = float(with_m["total"] - base["total"])
        self.assertAlmostEqual(diff, 2.0 * float(with_m["margin"]), places=5)

    def test_margin_grows_with_larger_margin(self) -> None:
        """``margin`` を大きくすると ``relu`` が効いて損失が増える（単調）。"""
        bt, err, cand = self._forward([make_multi_sample()])
        small = refiner_losses(err, cand, bt, margin_weight=1.0, margin=0.0)
        large = refiner_losses(err, cand, bt, margin_weight=1.0, margin=1000.0)
        self.assertGreater(float(large["margin"]), float(small["margin"]))

    def test_margin_gradient_flows_to_cand_logits(self) -> None:
        """マージン損失だけで ``cand_logits`` に勾配が流れる。"""
        bt, err, cand = self._forward([make_multi_sample()])
        cand = cand.detach().clone().requires_grad_(True)
        losses = refiner_losses(
            err.detach(), cand, bt, margin_weight=1.0, margin=1000.0, cand_raw_weight=0.0
        )
        losses["margin"].backward()
        self.assertIsNotNone(cand.grad)
        self.assertGreater(float(cand.grad.abs().sum()), 0.0)
        # 正解と最難負例の両方に勾配が乗る（hinge が有効な行）
        gold = bt["cand_labels"].clamp(min=0)
        grad_gold = torch.gather(cand.grad, -1, gold.unsqueeze(-1))
        self.assertGreater(float(grad_gold.abs().sum()), 0.0)

    def test_margin_zero_when_single_valid_candidate(self) -> None:
        """有効候補が 1 件だけのスパンはマージン損失の対象外。"""
        sample = make_sample(
            surfaces=("は", "に"),
            cands=(("は",), ("に",)),
            gold_idx=(0, 0),
            is_err=(0, 0),
            supervise_cand=(True, True),
        )
        bt = self._batch([sample])
        err, cand = self.model(
            bt["input_ids"], bt["attention_mask"], bt["starts"], bt["ends"],
            bt["cand_ids"], bt["cand_mask"],
        )
        losses = refiner_losses(err, cand, bt, margin_weight=1.0, margin=1000.0)
        self.assertEqual(float(losses["margin"]), 0.0)


class TestRunnerMetadata(unittest.TestCase):
    """``OnnxRefinerRunner`` が ONNX メタデータから Phase B の推論形式を復元すること。"""

    @classmethod
    def setUpClass(cls) -> None:
        import onnx

        from train.export_refiner_onnx import (
            _DYNAMIC_AXES_READ,
            _INPUT_NAMES_READ,
            attach_metadata,
            make_dummy_inputs,
        )

        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)
        torch.manual_seed(0)
        model = build_surface_refiner(
            "scratch-tiny",
            vocab_size=cls.vocab.size,
            span_dropout=1.0,
            mask_token_id=cls.vocab.mask,
            use_reading_emb=True,
            max_read_len=6,
        ).eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(7)
            model.read_proj.weight.copy_(
                torch.randn(model.read_proj.weight.shape, generator=g) * 0.1
            )
        net = InferenceRefinerWithRead(model).eval()
        feed = make_dummy_inputs(
            1, 40, 4, MAX_K, MAX_CAND_LEN, cls.vocab.size, seed=0, read_len=6
        )
        cls.path = os.path.join(cls.tmp.name, "runner.onnx")
        with torch.no_grad():
            torch.onnx.export(
                net,
                tuple(torch.from_numpy(feed[n]) for n in _INPUT_NAMES_READ),
                cls.path,
                input_names=_INPUT_NAMES_READ,
                output_names=["err_logits", "cand_logits"],
                dynamic_axes=_DYNAMIC_AXES_READ,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        attach_metadata(
            cls.path,
            {
                "acc_type": "char",
                "vocab_type": "char",
                "tokenizer": cls.vocab_path,
                "max_ctx": 32,
                "k": MAX_K,
                "cand_len": MAX_CAND_LEN,
                "gamma_cand": "1.0",
                "has_reading_emb": 1,
                "max_read_len": 6,
                "mid_no_sep": 1,
                "max_right_ctx": 4,
            },
        )
        onnx.load(cls.path)  # 読み直せること（メタデータ書き込みの健全性）

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_runner_reads_phase_b_metadata(self) -> None:
        from train.eval_surface_refiner import OnnxRefinerRunner

        runner = OnnxRefinerRunner(self.path, self.vocab_path, threads=1)
        self.assertTrue(runner.has_reading_emb)
        self.assertEqual(runner.max_read_len, 6)
        self.assertTrue(runner.mid_no_sep)
        self.assertEqual(runner.max_right_ctx, 4)
        # 読み埋め込みありの ONNX は read_ids / read_mask を渡さないと実行できない
        # （= runner が自動で渡していることの証明）
        sample = make_multi_sample()
        err, cand = runner.run(sample)
        self.assertEqual(err.shape, (sample.num_spans,))
        self.assertEqual(cand.shape, (sample.num_spans, MAX_K))

    def test_runner_mid_no_sep_override(self) -> None:
        from train.eval_surface_refiner import OnnxRefinerRunner

        runner = OnnxRefinerRunner(self.path, self.vocab_path, threads=1, mid_no_sep=False)
        self.assertFalse(runner.mid_no_sep)
        # 既定（None）はメタデータに従う = 既存挙動と互換
        self.assertTrue(OnnxRefinerRunner(self.path, self.vocab_path, threads=1).mid_no_sep)



# ---------------------------------------------------------------------------
# Phase C（PathHead / 3 出力 ONNX / 多分割パス学習のスモーク）
# ---------------------------------------------------------------------------

# テスト用語彙の最大 id より大きい埋め込みサイズ（vocab.txt は重複文字を含むので
# ``RefinerVocab.size`` より実際の id が 1 大きくなることがある）
PHASE_C_VOCAB_SIZE = 32


def make_nbest_record() -> dict:
    """``train_refiner_paths`` 用の合成 N-best レコード（``span_cands`` 付き）。

    ``read`` は各経路の読みを連結した 15 文字で、経路の ``(start, end)`` と一致する。
    ``gold = 0``（``同機`` の経路）で、``paths[2]`` だけ分割が異なる。
    """
    span_cands = [
        [0, 2, ["同機", "動機", "道義"]],
        [2, 3, ["は"]],
        [3, 5, ["空", "空港"]],
        [3, 7, ["空港", "空", "港"]],
        [5, 7, ["港"]],
        [7, 8, ["に"]],
        [8, 13, ["着陸"]],
        [13, 15, ["した"]],
    ]
    paths = [
        [[0, 2, "同機"], [2, 3, "は"], [3, 7, "空港"], [7, 8, "に"], [8, 13, "着陸"], [13, 15, "した"]],
        [[0, 2, "動機"], [2, 3, "は"], [3, 7, "空港"], [7, 8, "に"], [8, 13, "着陸"], [13, 15, "した"]],
        [[0, 2, "道義"], [2, 3, "は"], [3, 5, "空"], [5, 7, "港"], [7, 8, "に"], [8, 13, "着陸"], [13, 15, "した"]],
        [[0, 2, "動機"], [2, 3, "は"], [3, 7, "港"], [7, 8, "に"], [8, 13, "着陸"], [13, 15, "した"]],
    ]
    return {
        "ctx": "私は",
        "read": "どうきはくうこうにちゃくりくした",
        "paths": paths,
        "base_cost": [10.0, 11.0, 12.0, 13.0],
        "base_cost_gen": [11.0, 12.0, 13.0, 14.0],
        "span_cands": span_cands,
        "gold": 0,
        "head": {"reading": "どうき", "gold": "同機", "prior": None, "prior_wrong": False},
        "src": "test",
        "kind": "general",
    }


class TestPathHead(unittest.TestCase):
    """``use_path_head`` の出力形状・ゼロ初期化・パディングスパン非汚染。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _model(self, use_path_head: bool = True, use_reading_emb: bool = True) -> SurfaceRefiner:
        torch.manual_seed(0)
        return build_surface_refiner(
            "scratch-tiny",
            vocab_size=PHASE_C_VOCAB_SIZE,
            mask_token_id=self.vocab.mask,
            use_reading_emb=use_reading_emb,
            max_read_len=6,
            use_path_head=use_path_head,
        ).eval()

    def _batch(self, samples):
        from train.surface_refiner import collate_samples

        return collate_samples(samples, self.vocab, max_read_len=6)

    def _args(self, bt):
        return (
            bt["input_ids"],
            bt["attention_mask"],
            bt["starts"],
            bt["ends"],
            bt["cand_ids"],
            bt["cand_mask"],
            bt["read_ids"],
            bt["read_mask"],
        )

    def test_forward_with_path_shapes_and_zero_init(self) -> None:
        """3 出力の形状・最終層ゼロ初期化（ステップ 0 で path_logits = 0）・2 出力互換。"""
        model = self._model()
        self.assertTrue(model.use_path_head)
        self.assertEqual(float(model.path_head[3].weight.detach().abs().sum()), 0.0)
        self.assertEqual(float(model.path_head[3].bias.detach().abs().sum()), 0.0)
        self.assertAlmostEqual(float(model.path_w_cost.detach()), 1.0, places=6)
        self.assertAlmostEqual(float(model.path_w_head.detach()), 1.0, places=6)
        self.assertAlmostEqual(float(model.path_w_err.detach()), 0.5, places=6)
        self.assertAlmostEqual(float(model.path_w_cand.detach()), 0.5, places=6)

        bt = self._batch([make_sample(), make_multi_sample()])
        B, W = bt["starts"].shape
        with torch.no_grad():
            err, cand, path_logits = model.forward_with_path(*self._args(bt))
            err2, cand2 = model(*self._args(bt))
        self.assertEqual(tuple(err.shape), (B, W))
        self.assertEqual(tuple(cand.shape), (B, W, MAX_K))
        self.assertEqual(tuple(path_logits.shape), (B,))
        # ゼロ初期化なので初期の path_logits は厳密に 0
        self.assertLess(float(path_logits.abs().max()), 1e-7)
        # ``forward`` は従来どおり 2 値（後方互換）
        self.assertLess(float((err - err2).abs().max()), 1e-7)
        self.assertLess(float((cand - cand2).abs().max()), 1e-7)

    def test_path_logits_become_nonzero_after_learning(self) -> None:
        """最終層に値を入れれば path_logits が動く（= 学習可能な経路）こと。"""
        model = self._model()
        bt = self._batch([make_sample(), make_multi_sample()])
        with torch.no_grad():
            g = torch.Generator().manual_seed(3)
            model.path_head[3].weight.copy_(torch.randn(model.path_head[3].weight.shape, generator=g))
            _e, _c, path_logits = model.forward_with_path(*self._args(bt))
        self.assertGreater(float(path_logits.abs().max()), 1e-3)
        # バッチ内で経路ごとに違う値になる（同じ値の使い回しではない）
        self.assertGreater(float((path_logits[0] - path_logits[1]).abs()), 1e-6)

    def test_padded_spans_do_not_pollute_path_logits(self) -> None:
        """短いサンプルを長いサンプルと混ぜても path_logits が変わらない。"""
        model = self._model()
        with torch.no_grad():
            g = torch.Generator().manual_seed(5)
            model.path_head[3].weight.copy_(torch.randn(model.path_head[3].weight.shape, generator=g))
            model.path_head[3].bias.copy_(torch.randn(model.path_head[3].bias.shape, generator=g) * 0.1)

        short = make_multi_sample()  # 6 文節
        long = make_sample()  # 7 文節
        self.assertLess(short.num_spans, long.num_spans)
        with torch.no_grad():
            alone = self._batch([short])
            _e, _c, pl_alone = model.forward_with_path(*self._args(alone))
            mixed = self._batch([short, long])
            _e2, _c2, pl_mixed = model.forward_with_path(*self._args(mixed))
        self.assertEqual(int(mixed["starts"].shape[1]), long.num_spans)
        # パディングスパンは有効スパン平均から除外されるので値は一致する
        self.assertLess(float((pl_alone[0] - pl_mixed[0]).abs()), 1e-6)

    def test_without_path_head_returns_zeros(self) -> None:
        """``use_path_head=False`` のモデルは ``use_path_head`` の属性が無く、0 を返す。"""
        model = self._model(use_path_head=False)
        self.assertFalse(model.use_path_head)
        self.assertFalse(hasattr(model, "path_head"))
        bt = self._batch([make_sample()])
        with torch.no_grad():
            err, cand, path_logits = model.forward_with_path(*self._args(bt))
        self.assertEqual(tuple(path_logits.shape), (int(err.shape[0]),))
        self.assertEqual(float(path_logits.abs().max()), 0.0)

    def test_inference_wrapper_three_outputs(self) -> None:
        """ONNX 用ラッパーが ``use_path_head`` に応じて 2 / 3 出力を返す。"""
        bt = self._batch([make_sample()])
        with torch.no_grad():
            out2 = InferenceRefinerWithRead(self._model(use_path_head=False))(*self._args(bt))
            out3 = InferenceRefinerWithRead(self._model(use_path_head=True))(*self._args(bt))
        self.assertEqual(len(out2), 2)
        self.assertEqual(len(out3), 3)

    def test_apply_teacher_init_copies_path_head(self) -> None:
        """``apply_teacher_init`` が ``path_head`` と ``log_path_w_*`` も転写する。"""
        teacher = self._model()
        with torch.no_grad():
            teacher.path_head[3].weight.fill_(0.5)
            teacher.path_head[3].bias.fill_(0.25)
        student = self._model()
        copied = apply_teacher_init(student, teacher.state_dict())
        self.assertEqual(
            float(student.path_head[3].weight.detach().sum()),
            float(teacher.path_head[3].weight.detach().sum()),
        )
        self.assertEqual(float(student.path_head[3].bias.detach().max()), 0.25)
        self.assertGreater(copied["heads"], 0)


class TestPhaseCPathOnnx(unittest.TestCase):
    """読み埋め込み + 経路スコアヘッドの 3 出力 opset 17 一致と ``exclude_mlp_wo``。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_opset17_three_outputs_match_torch(self) -> None:
        """8 入力 3 出力（path_logits 付き）の ONNX が PyTorch と一致する。"""
        import onnx
        import onnxruntime as ort

        from train.export_refiner_onnx import (
            _INPUT_NAMES_READ,
            dynamic_axes_for,
            make_dummy_inputs,
            output_names_for,
        )

        torch.manual_seed(5)
        model = build_surface_refiner(
            "scratch-tiny",
            vocab_size=PHASE_C_VOCAB_SIZE,
            mask_token_id=self.vocab.mask,
            use_reading_emb=True,
            max_read_len=8,
            use_path_head=True,
        ).eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(13)
            # ゼロ初期化のままだと path_logits が 0 になり検証にならないので値を入れる
            for p_ in (model.path_head[0].weight, model.path_head[0].bias,
                       model.path_head[3].weight, model.path_head[3].bias):
                p_.copy_(torch.randn(p_.shape, generator=g) * 0.2)
        net = InferenceRefinerWithRead(model).eval()
        shapes = [(1, 40, 6), (2, 56, 10)]
        feeds = [
            make_dummy_inputs(
                b, s, w, MAX_K, MAX_CAND_LEN, PHASE_C_VOCAB_SIZE, seed=i, read_len=8
            )
            for i, (b, s, w) in enumerate(shapes)
        ]
        out_names = output_names_for(True)
        axes = dynamic_axes_for(True, True)
        self.assertEqual(out_names, ["err_logits", "cand_logits", "path_logits"])
        self.assertEqual(axes["path_logits"], {0: "batch"})
        with torch.no_grad():
            refs = [
                net(*[torch.from_numpy(f[n]) for n in _INPUT_NAMES_READ]) for f in feeds
            ]
            path = os.path.join(self.tmp.name, "phasec_path.onnx")
            torch.onnx.export(
                net,
                tuple(torch.from_numpy(feeds[0][n]) for n in _INPUT_NAMES_READ),
                path,
                input_names=_INPUT_NAMES_READ,
                output_names=out_names,
                dynamic_axes=axes,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        model_onnx = onnx.load(path)
        self.assertEqual(model_onnx.opset_import[0].version, 17)
        self.assertEqual([o.name for o in model_onnx.graph.output], out_names)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        for (b, seq, w), feed, ref in zip(shapes, feeds, refs):
            out = sess.run(None, feed)
            self.assertEqual(len(out), 3)
            self.assertEqual(tuple(out[2].shape), (b,))
            # ゼロ初期化ではないので path_logits も比較対象として意味がある
            self.assertGreater(float(np.max(np.abs(out[2]))), 1e-3)
            for i in range(3):
                self.assertLess(float(np.max(np.abs(ref[i].numpy() - out[i]))), 1e-4)

    def test_exclude_mlp_wo_excludes_modernbert_wo(self) -> None:
        """``exclude_mlp_wo`` が ModernBERT の ``/mlp/Wo/`` を量子化から除外する。"""
        import onnxruntime as ort
        from transformers import ModernBertConfig, ModernBertModel

        from train.export_refiner_onnx import (
            _INPUT_NAMES,
            make_dummy_inputs,
            quantize_variant,
        )

        torch.manual_seed(3)
        cfg = ModernBertConfig(
            vocab_size=PHASE_C_VOCAB_SIZE,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=128,
            pad_token_id=3,
            eos_token_id=2,
            bos_token_id=1,
            cls_token_id=1,
            sep_token_id=2,
        )
        model = SurfaceRefiner(
            ModernBertModel(cfg), 64, dropout=0.0, span_dropout=1.0,
            mask_token_id=self.vocab.mask, use_path_head=True,
        ).eval()
        feed = make_dummy_inputs(
            1, 32, 3, MAX_K, MAX_CAND_LEN, PHASE_C_VOCAB_SIZE, seed=0
        )
        fp32_path = os.path.join(self.tmp.name, "mb_path_fp32.onnx")
        with torch.no_grad():
            torch.onnx.export(
                InferenceRefiner(model).eval(),
                tuple(torch.from_numpy(feed[n]) for n in _INPUT_NAMES),
                fp32_path,
                input_names=_INPUT_NAMES,
                output_names=["err_logits", "cand_logits", "path_logits"],
                dynamic_axes={"input_ids": {0: "batch"}, "path_logits": {0: "batch"}},
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        # ``exclude_mlp_wo`` の判定に使う名前がグラフに実在すること
        import onnx

        graph = onnx.load(fp32_path).graph
        wo_nodes = [n.name for n in graph.node if n.op_type in ("MatMul", "Gemm") and "/mlp/Wo/" in n.name]
        self.assertTrue(wo_nodes, "ModernBERT の /mlp/Wo/ ノードが見つかりません")

        int8_path = os.path.join(self.tmp.name, "mb_path_nomlpwo.onnx")
        n_head, n_gather = quantize_variant(
            fp32_path, int8_path, exclude_heads=True, exclude_mlp_wo=True
        )
        self.assertGreater(n_head, 0)  # path_* を含む出力ヘッドは常に除外される
        self.assertEqual(n_gather, 0)
        # 量子化後も同じ形で推論でき、fp32 とほぼ一致する（除外が効いていることの確認）
        ref = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"]).run(None, feed)
        out = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"]).run(None, feed)
        self.assertEqual(len(out), 3)
        for i in range(3):
            self.assertLess(float(np.max(np.abs(ref[i] - out[i]))), 0.2)


class TestTrainRefinerPaths(unittest.TestCase):
    """``train/train_refiner_paths.py`` のバッチ構築・forward・勾配逆伝播スモーク。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vocab_path = os.path.join(cls.tmp.name, "vocab.txt")
        write_vocab(cls.vocab_path)
        cls.vocab = RefinerVocab(cls.vocab_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _cfg(self) -> dict:
        return dict(
            max_paths=8,
            max_ctx=32,
            max_k=MAX_K,
            cand_len=MAX_CAND_LEN,
            max_read_len=6,
            max_right_ctx=4,
        )

    def _model(self) -> SurfaceRefiner:
        torch.manual_seed(0)
        return build_surface_refiner(
            "scratch-tiny",
            vocab_size=PHASE_C_VOCAB_SIZE,
            mask_token_id=self.vocab.mask,
            use_reading_emb=True,
            max_read_len=6,
            use_path_head=True,
        )

    def test_select_paths_keeps_gold_and_other_segmentation(self) -> None:
        """経路選択が gold と分割の異なる経路を必ず含む。"""
        from train.train_refiner_paths import select_paths

        sel = select_paths(make_nbest_record(), 8)
        self.assertIsNotNone(sel)
        picked, gold_pos = sel
        self.assertIn(0, picked)
        self.assertEqual(picked[gold_pos], 0)
        # 分割の異なる経路（``paths[2]`` は 6 文節、``paths[0]`` は 5 文節）を含む
        sigs = {
            tuple((s, e) for s, e, _ in make_nbest_record()["paths"][p]) for p in picked
        }
        self.assertGreaterEqual(len(sigs), 2)
        self.assertIn(2, picked)

    def test_build_batch_shapes_and_labels(self) -> None:
        """``build_batch`` が P 行 + 補助 2 行のバッチと正解位置を作る。"""
        from train.train_refiner_paths import build_batch

        batch = build_batch(make_nbest_record(), self.vocab, **self._cfg())
        self.assertIsNotNone(batch)
        P = int(batch["num_paths"])
        self.assertEqual(P, 4)
        self.assertEqual(int(batch["gold_pos"]), 0)
        self.assertEqual(tuple(batch["base_cost"].shape), (P,))
        # 経路 P 本 + 補助（gold / 先頭誤り経路）
        self.assertEqual(int(batch["input_ids"].shape[0]), P + 2)
        self.assertEqual(tuple(batch["cand_labels"].shape[:2]), (P + 2, batch["starts"].shape[1]))
        # 補助行の誤りラベルは「gold の (s, e, surf) 集合に無いスパン」だけ 1
        self.assertGreater(float(batch["err_labels"][P + 1].sum()), 0.0)
        self.assertEqual(float(batch["err_labels"][P].sum()), 0.0)  # gold 経路
        self.assertGreater(float(batch["cand_weight"][P].sum()), 0.0)
        # 読み（``span_reads = read[s:e]``）が入っている
        self.assertGreater(int(batch["read_mask"].sum()), 0)

    def test_record_loss_backward_reaches_heads(self) -> None:
        """``record_loss`` が有限値を返し、path_head / 両ヘッドへ勾配が流れる。"""
        from train.train_refiner_paths import build_batch, record_loss

        model = self._model()
        batch = build_batch(make_nbest_record(), self.vocab, **self._cfg())
        loss, stats = record_loss(model, batch, aux_weight=0.3)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("list", stats)
        self.assertIn("aux_err", stats)
        loss.backward()
        self.assertIsNotNone(model.path_head[3].weight.grad)
        self.assertGreater(float(model.path_head[3].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.err_head[3].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.cand_head[3].weight.grad.abs().sum()), 0.0)
        model.zero_grad(set_to_none=True)

    def test_freeze_backbone_updates_only_path_params(self) -> None:
        """``--freeze-backbone`` 相当の凍結で v3 本体が 1 bit も変わらない。

        ``freeze_backbone`` の後は ``path_head`` と ``log_path_w_*`` だけが学習対象に
        なり、ステップを 1 回進めてもエンコーダ / ``err_head`` / ``cand_head`` の重みは
        ビット一致のまま（= v3 の性能が無劣化）であることを確認する。
        """
        from train.train_refiner_paths import build_batch, freeze_backbone, record_loss

        model = self._model()
        model.train()
        frozen = freeze_backbone(model)
        self.assertGreater(len(frozen), 0)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(all(
            n.startswith("path_head.") or n.startswith("log_path_w_") for n in trainable
        ))
        self.assertIn("path_head.0.weight", trainable)
        self.assertIn("path_head.3.weight", trainable)
        self.assertIn("log_path_w_head", trainable)
        self.assertNotIn("err_head.0.weight", trainable)
        self.assertNotIn("cand_head.0.weight", trainable)
        self.assertFalse(any(n.startswith("encoder") for n in trainable))

        # 最終層はゼロ初期化されているので、そのままだと path_head の手前へ勾配が
        # 出ない。学習が進んだ状態を模して小さな値を入れてから 1 ステップ回す。
        with torch.no_grad():
            g = torch.Generator().manual_seed(7)
            model.path_head[3].weight.copy_(
                torch.randn(model.path_head[3].weight.shape, generator=g) * 0.05
            )
        before = {n: p.detach().clone() for n, p in model.named_parameters()}

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01)
        batch = build_batch(make_nbest_record(), self.vocab, **self._cfg())
        # 凍結時は補助損失を回さない（main が aux_weight=0.0 に落とすのと同じ経路）
        loss, stats = record_loss(model, batch, aux_weight=0.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats["aux_err"]), 0.0)
        self.assertEqual(float(stats["aux_cand"]), 0.0)
        loss.backward()
        self.assertIsNone(model.err_head[3].weight.grad)
        self.assertIsNone(model.cand_head[3].weight.grad)
        opt.step()
        opt.zero_grad(set_to_none=True)

        # 凍結した重みは 1 bit も動かない
        for name, param in model.named_parameters():
            if name in trainable:
                continue
            self.assertTrue(torch.equal(before[name], param.detach()), name)
        # path_head / log_path_w_* だけが更新される
        self.assertGreater(
            float((model.path_head[0].weight.detach() - before["path_head.0.weight"]).abs().sum()),
            0.0,
        )
        self.assertGreater(
            float((model.path_head[3].weight.detach() - before["path_head.3.weight"]).abs().sum()),
            0.0,
        )
        self.assertGreater(
            float((model.log_path_w_cost.detach() - before["log_path_w_cost"]).abs()), 0.0,
        )

    def test_load_records_reads_jsonl(self) -> None:
        """``load_records`` が N-best JSONL を読み、必須キー欠落行を捨てる。"""
        import json

        from train.train_refiner_paths import load_records

        path = os.path.join(self.tmp.name, "nbest.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(make_nbest_record(), ensure_ascii=False) + "\n")
            f.write(json.dumps({"ctx": "", "read": ""}, ensure_ascii=False) + "\n")
            f.write(json.dumps(make_nbest_record(), ensure_ascii=False) + "\n")
        recs = load_records(path)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["gold"], 0)

    def test_fuse_path_scores_prefers_low_cost_path(self) -> None:
        """``fuse_path_scores`` が同じ尤度なら base_cost の小さい経路を高く評価する。"""
        from train.surface_refiner import fuse_path_scores

        err = torch.zeros((2, 3))
        cand = torch.zeros((2, 3, 4))
        pred = torch.zeros((2, 3), dtype=torch.long)
        valid = torch.ones((2, 3, 4), dtype=torch.long)
        span = torch.ones((2, 3))
        base_cost = torch.tensor([1.0, 2.0])
        scores = fuse_path_scores(err, cand, pred, valid, span, base_cost)
        self.assertEqual(tuple(scores.shape), (2,))
        self.assertGreater(float(scores[0]), float(scores[1]))


if __name__ == "__main__":
    unittest.main()
