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
    InferenceRefiner,
    RefinerSample,
    RefinerVocab,
    SubwordRefinerVocab,
    SurfaceRefiner,
    apply_teacher_init,
    augment_corrupt,
    augment_mask,
    build_surface_refiner,
    encode_candidates,
    encode_refiner_input,
    encode_sample,
    fuse_scores_np,
    load_refiner_vocab,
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


if __name__ == "__main__":
    unittest.main()
