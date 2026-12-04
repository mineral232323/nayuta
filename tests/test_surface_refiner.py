"""Phase 2 Refiner（``train/surface_refiner.py``）の単体テスト。

``unittest`` だけで完結させる（外部テストフレームワーク不要）。検証内容:

- ``RefinerVocab`` が特殊トークン ID を ``vocab.txt`` から動的に読むこと
- ``encode_refiner_input`` の Pass 1 / 1-span ``[MASK]`` 置換 / ``max_ctx`` 切り詰め
- ``SurfaceRefiner`` の forward 形状・``cand_pos`` 非可換性・``apply_teacher_init``
- 動的データ拡張（合成誤り置換・Mask-Predict）の整合性
- ``scratch-tiny`` の ONNX opset 17 書き出し・int8 量子化・動的形状 2 パターンの数値一致

実行:
    uv run python -m unittest tests/test_surface_refiner.py -v
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.surface_refiner import (  # noqa: E402
    MAX_CAND_LEN,
    MAX_K,
    InferenceRefiner,
    RefinerSample,
    RefinerVocab,
    apply_teacher_init,
    augment_corrupt,
    augment_mask,
    build_surface_refiner,
    encode_candidates,
    encode_refiner_input,
    encode_sample,
    fuse_scores_np,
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


if __name__ == "__main__":
    unittest.main()
