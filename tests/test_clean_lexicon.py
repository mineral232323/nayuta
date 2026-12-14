"""辞書クレンジング（``train/clean_lexicon.py``）と評価正規化（``train/eval_stage1_oracle.py``）の単体テスト。

``unittest`` だけで完結させる（外部テストフレームワーク不要）。検証内容:

- **混在表記ノイズの検出**: `ほん塁だ` `アイ育` `愛イク` `相生セン` `細切リ` `仕置キ`
  `婀（ラミアー）` `巨人（アメリカ）` を、同じ読みのきれいな表記があるときに落とす
- **誤削除しないこと**: `アア溶岩` `アイアン郡` `ガラス窓` `ビタミン剤` `ミシシッピ州`
  `繰り返す` `細切り` `仕置き` と 1 文字表記（`あ` `ア` `ま` `マ`）は残す
- **復元**: `data/lexicon_v3_frozen.tsv` 相当の観測済み `(読み, 表記)` が、
  現行辞書に無くても改善版で復活すること（`train.clean_lexicon.build`）
- **NDX2 往復**: 書き出した `lexicon.ndict` を ``NdictLexicon`` で読み戻せること
- **評価正規化**: `ajimee_raw` / `ajimee_raw_nfkc` / `ajimee_punct` の指標計算
  （全角括弧の差が NFKC で吸収され、`out_of_lattice` が減ること）

実行:
    .venv/bin/python -m unittest tests/test_clean_lexicon.py -v
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import clean_lexicon as cl  # noqa: E402
from train import eval_stage1_oracle as ev  # noqa: E402
from train import lattice_v4  # noqa: E402
from train.conv import Arc, Candidate  # noqa: E402

# 現行辞書（比較対象）
CURRENT_NDICT = "android/app/src/main/assets/dict/lexicon.ndict"
# 改善版辞書（`train.clean_lexicon` の出力）
CLEAN_NDICT = "logs/dict_v6_clean/lexicon.ndict"


def _entry(reading: str, surface: str, count: int = 0, cost_c: int = 1800) -> cl.Entry:
    return cl.Entry(reading, surface, count, cost_c, "test")


# ---------------------------------------------------------------------------
# ノイズ判定（真陽性）
# ---------------------------------------------------------------------------


class TestNoiseDetection(unittest.TestCase):
    """混在表記・括弧書きのノイズを検出できること。"""

    def test_kanji_twin_mixed_kana(self) -> None:
        cands = ["本塁打", "ほん塁だ", "ほん塁打", "ホン塁ダ", "ホン塁打",
                 "本るいだ", "本塁だ", "本塁ダ"]
        for surf in ("ほん塁だ", "ほん塁打", "ホン塁ダ", "ホン塁打",
                     "本るいだ", "本塁だ", "本塁ダ"):
            self.assertEqual(
                cl.classify_noise(surf, 0, cands), cl.NOISE_KANJI_TWIN,
                f"{surf} は 本塁打 の書き分けノイズとして落とすべき",
            )

    def test_kanji_twin_katakana_okurigana(self) -> None:
        self.assertEqual(
            cl.classify_noise("アイ育", 0, ["愛育", "あい育", "アイ育", "愛いく", "愛イク"]),
            cl.NOISE_KANJI_TWIN,
        )
        self.assertEqual(
            cl.classify_noise("愛イク", 0, ["愛育", "あい育", "アイ育", "愛いく", "愛イク"]),
            cl.NOISE_KANJI_TWIN,
        )
        self.assertEqual(
            cl.classify_noise("相生セン", 0, ["相生線", "あいおい線", "相生セン", "相生せん"]),
            cl.NOISE_KANJI_TWIN,
        )

    def test_script_variant(self) -> None:
        self.assertEqual(
            cl.classify_noise("細切リ", 0, ["細切リ", "駒切", "細切り"]),
            cl.NOISE_SCRIPT_TWIN,
        )
        self.assertEqual(
            cl.classify_noise("仕置キ", 0, ["仕置き", "仕置", "しおき", "仕置キ"]),
            cl.NOISE_SCRIPT_TWIN,
        )

    def test_paren_gloss(self) -> None:
        self.assertEqual(
            cl.classify_noise("婀（ラミアー）", 0, ["婀", "婀（ラミアー）"]),
            cl.NOISE_GLOSS,
        )
        # 括弧書きはコーパス観測済みでも落とす（変換結果として無意味）
        self.assertEqual(
            cl.classify_noise("巨人（アメリカ）", 30, ["巨人", "巨人（アメリカ）"]),
            cl.NOISE_GLOSS,
        )


# ---------------------------------------------------------------------------
# ノイズ判定（真陰性 = 誤削除しないこと）
# ---------------------------------------------------------------------------


class TestNoisePreservation(unittest.TestCase):
    """正当な表記を誤って落とさないこと。"""

    def test_katakana_loanword_compounds(self) -> None:
        # 3 文字以上のカタカナ区間を持つ借用語は、漢字ツインがあっても残す
        self.assertIsNone(cl.classify_noise("アア溶岩", 0, ["アア溶岩"]))
        self.assertIsNone(cl.classify_noise("ガラス窓", 0, ["硝子窓", "ガラス窓"]))
        self.assertIsNone(cl.classify_noise("アイアン郡", 0, ["アイアン郡"]))
        self.assertIsNone(cl.classify_noise("ビタミン剤", 2, ["ビタミン剤"]))
        self.assertIsNone(cl.classify_noise("ミシシッピ州", 57, ["ミシシッピ州"]))

    def test_legitimate_okurigana(self) -> None:
        # 送りがな付きの正しい表記（twin が無い / 観測済み）
        self.assertIsNone(cl.classify_noise("繰り返す", 385, ["繰り返す", "繰返す", "くり返す"]))
        self.assertIsNone(cl.classify_noise("細切り", 0, ["細切リ", "駒切", "細切り"]))
        self.assertIsNone(cl.classify_noise("仕置き", 37, ["仕置き", "仕置", "しおき", "仕置キ"]))

    def test_single_char_and_kana(self) -> None:
        self.assertIsNone(cl.classify_noise("あ", 1596, ["あ", "亜", "ア"]))
        self.assertIsNone(cl.classify_noise("ア", 92, ["あ", "ア"]))
        self.assertIsNone(cl.classify_noise("ま", 3179, ["ま", "間", "魔", "真", "マ"]))
        self.assertIsNone(cl.classify_noise("マ", 49, ["ま", "マ"]))

    def test_observed_entries_never_removed(self) -> None:
        # コーパス観測済みは（括弧書きを除き）絶対に落とさない
        self.assertIsNone(cl.classify_noise("相生セン", 3, ["相生線", "相生セン"]))

    def test_kanji_twin_rejects_different_words(self) -> None:
        self.assertFalse(cl.is_kanji_twin("細切り", "駒切"))
        self.assertFalse(cl.is_kanji_twin("細切り", "細切"))
        self.assertFalse(cl.is_kanji_twin("繰り返す", "繰返す"))
        self.assertTrue(cl.is_kanji_twin("ほん塁打", "本塁打"))
        self.assertTrue(cl.is_kanji_twin("あいおい線", "相生線"))

    def test_katakana_phrase_not_script_noise(self) -> None:
        # `愛のムチ` はカタカナ語として正当。ひらがな twin があっても落とさない
        # （カタカナ区間が 2 文字以上のものは送りがなではない）
        cands = ["愛のムチ", "愛のむち"]
        self.assertIsNone(cl.script_twin("愛のムチ", cands))
        self.assertIsNone(cl.classify_noise("愛のムチ", 0, cands))
        self.assertIsNone(cl.classify_noise("アイ子岳", 0, ["アイ子岳", "あい子岳"]))


# ---------------------------------------------------------------------------
# 現行辞書を正典にすること（incumbent-preserving）
# ---------------------------------------------------------------------------


class TestIncumbentPreserved(unittest.TestCase):
    """現行辞書のコスト・順位を動かさずに、空き枠だけ復元候補で埋めること。"""

    def test_cost_and_order_preserved_and_tail_filled(self) -> None:
        inc = [
            cl.Entry("せい", "性", 5585, 875, "ndict", incumbent=True, rank=0),
            cl.Entry("せい", "生", 5245, 916, "ndict", incumbent=True, rank=1),
            cl.Entry("せい", "せい", 0, 950, "ndict", incumbent=True, rank=2),
        ]
        # frozen 側のコスト（806）は v6 空間とは別物なので、そのまま使ってはならない
        res = [cl.Entry("せい", "世", 7464, 806, "frozen")]
        kept, removed = cl.clean_reading("せい", inc + res)
        self.assertEqual([e.surface for e in kept], ["性", "生", "せい", "世"])
        self.assertEqual([e.cost_c for e in kept[:3]], [875, 916, 950])
        self.assertEqual(kept[3].cost_c, 950 + cl.RESTORE_TAIL_STEP_C)
        self.assertEqual(removed, [])

    def test_full_reading_displaces_only_unobserved_stub(self) -> None:
        # 8 枠が埋まっていて、末尾が未観測（17.60 以上）の stub のときだけ入れ替える
        surfaces = ["日", "非", "火", "ひ", "比", "妃", "費", "誹"]
        inc = [
            cl.Entry("ひ", s, 0, 800 + i * 100, "ndict", incumbent=True, rank=i)
            for i, s in enumerate(surfaces[:-1])
        ] + [cl.Entry("ひ", "誹", 0, cl.EVIDENCE_COST_C, "ndict", incumbent=True, rank=7)]
        res = [cl.Entry("ひ", "被", 452, 1087, "frozen")]
        kept, removed = cl.clean_reading("ひ", inc + res)
        got = [e.surface for e in kept]
        self.assertEqual(got[0], "日", "最上位の incumbent は決して落とさない")
        self.assertIn("被", got)
        self.assertNotIn("誹", got, "入れ替えてよいのは未観測の stub だけ")
        self.assertEqual(removed, [("誹", cl.REASON_DISPLACED)])
        # incumbent のコストは動かない
        self.assertEqual([e.cost_c for e in kept[:7]], [800, 900, 1000, 1100, 1200, 1300, 1400])

    def test_observed_incumbent_never_displaced(self) -> None:
        # 8 枠すべてが観測済みなら、復元候補は入らない（現行辞書を守る）
        surfaces = ["日", "非", "火", "ひ", "比", "妃", "費", "陽"]
        inc = [
            cl.Entry("ひ", s, 0, 800 + i * 100, "ndict", incumbent=True, rank=i)
            for i, s in enumerate(surfaces)
        ]
        res = [cl.Entry("ひ", "被", 452, 1087, "frozen")]
        kept, removed = cl.clean_reading("ひ", inc + res)
        self.assertEqual([e.surface for e in kept], surfaces)
        self.assertEqual(removed, [])

    def test_displace_max_zero_keeps_full_reading(self) -> None:
        surfaces = ["日", "非", "火", "ひ", "比", "妃", "費", "陽"]
        inc = [
            cl.Entry("ひ", s, 0, 800 + i * 100, "ndict", incumbent=True, rank=i)
            for i, s in enumerate(surfaces)
        ]
        res = [cl.Entry("ひ", "被", 452, 1087, "frozen")]
        kept, _removed = cl.clean_reading("ひ", inc + res, displace_max=0)
        self.assertEqual([e.surface for e in kept], surfaces)  # 現行辞書のまま

    def test_unobserved_restore_does_not_displace(self) -> None:
        surfaces = ["日", "非", "火", "ひ", "比", "妃", "費", "陽"]
        inc = [
            cl.Entry("ひ", s, 0, 800 + i * 100, "ndict", incumbent=True, rank=i)
            for i, s in enumerate(surfaces)
        ]
        res = [cl.Entry("ひ", "誹", 0, 2400, "frozen")]  # 未観測
        kept, removed = cl.clean_reading("ひ", inc + res)
        self.assertEqual([e.surface for e in kept], surfaces)
        self.assertEqual(removed, [])


# ---------------------------------------------------------------------------
# 読み単位のクリーニングと選択
# ---------------------------------------------------------------------------


class TestCleanReading(unittest.TestCase):
    def test_noise_removed_and_clean_kept(self) -> None:
        cands = ["本塁打", "ほん塁だ", "ほん塁打", "ホン塁ダ", "ホン塁打",
                 "本るいだ", "本塁だ", "本塁ダ"]
        entries = [_entry("ほんるいだ", s, 517 if s == "本塁打" else 0) for s in cands]
        kept, removed = cl.clean_reading("ほんるいだ", entries)
        self.assertEqual([e.surface for e in kept], ["本塁打"])
        self.assertEqual(len(removed), 7)

    def test_restored_word_survives(self) -> None:
        # `こまぎり`: ノイズ `細切リ` を落とし、`細切り` を残す
        entries = [_entry("こまぎり", s) for s in ("細切リ", "駒切", "細切り")]
        kept, removed = cl.clean_reading("こまぎり", entries)
        self.assertIn("細切り", [e.surface for e in kept])
        self.assertEqual(removed, [("細切リ", cl.NOISE_SCRIPT_TWIN)])


class TestSelectEntries(unittest.TestCase):
    def test_topk_and_observed_priority(self) -> None:
        # 未観測のノイズ的な候補が観測済みの単漢字を押しのけないこと
        entries = [_entry("せい", "世", count=7464, cost_c=806)]
        entries += [_entry("せい", s, count=0, cost_c=1700 + i)
                    for i, s in enumerate(["性", "生", "制", "製", "聖", "星", "姓", "正"])]
        admitted, stats = cl.select_entries({"せい": entries}, topk=8, max_readings=10)
        surfaces = [e.surface for e in admitted["せい"]]
        self.assertEqual(len(surfaces), 8)
        self.assertIn("世", surfaces)
        self.assertEqual(stats["noise_removed"], {})

    def test_noise_only_reading_dropped(self) -> None:
        entries = [_entry("ああ", "唖々"), _entry("ああ", "噫")]
        # 単独では twin が無いので残る（安全弁）
        admitted, _ = cl.select_entries({"ああ": entries}, topk=8, max_readings=10)
        self.assertEqual(len(admitted["ああ"]), 2)
        # 括弧だけの読みは落ちる
        admitted, stats = cl.select_entries(
            {"え": [_entry("え", "絵（え）")]}, topk=8, max_readings=10
        )
        self.assertNotIn("え", admitted)
        self.assertEqual(stats["noise_removed"], {cl.NOISE_GLOSS: 1})

    def test_reading_budget_prefers_observed(self) -> None:
        by = {
            "あさ": [_entry("あさ", "朝", count=10, cost_c=900)],
            "いせじしょてん": [_entry("いせじしょてん", "伊勢辞書店")],
        }
        admitted, stats = cl.select_entries(by, topk=8, max_readings=1)
        self.assertEqual(list(admitted), ["あさ"])
        self.assertEqual(stats["readings_evicted"], 1)


# ---------------------------------------------------------------------------
# 復元と NDX2 往復
# ---------------------------------------------------------------------------


def _build_namespace(tmp: str, **over: object) -> argparse.Namespace:
    """``train.clean_lexicon.build`` 用の引数（増強なし・小さい辞書）。"""
    base = dict(
        frozen=os.path.join(tmp, "frozen.tsv"),
        corpus=os.path.join(tmp, "corpus.tsv"),
        ndict_in=os.path.join(tmp, "in.ndict"),
        sudachi_dict="full",
        neologd_dir=os.path.join(tmp, "none"),
        no_sudachi=True,
        no_neologd=True,
        topk=8,
        max_readings=10,
        enrich_budget=0,
        enrich_per_reading=0,
        max_acronym_readings=0,
        max_idiom_readings=0,
        displace_max=cl.MAX_DISPLACE,
        restore_max_cost_c=cl.RESTORE_MAX_COST_C,
    )
    base.update(over)
    return argparse.Namespace(**base)


class TestRestoreAndRoundTrip(unittest.TestCase):
    """`lexicon_v3_frozen` からの復元と NDX2 の読み書き。"""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="nayuta_clean_")
        # 現行辞書には あい→愛 しか無い（藍・逢い が欠けている想定）
        cl.write_ndict(
            {"あい": [_entry("あい", "愛", count=0, cost_c=891)]},
            os.path.join(self.tmp, "in.ndict"),
        )
        # frozen には観測済みの 藍 / 逢い がある
        with open(os.path.join(self.tmp, "frozen.tsv"), "w", encoding="utf-8") as f:
            f.write("あい\t愛\t3185\t891\n")
            f.write("あい\t藍\t198\t1169\n")
            f.write("あい\t逢い\t141\t1203\n")
            f.write("あい\tあい育\t0\t1800\n")
        # corpus は 3 列（コスト列なし）
        with open(os.path.join(self.tmp, "corpus.tsv"), "w", encoding="utf-8") as f:
            f.write("あい\t藍\t500\n")

    def test_restore_missing_observed_pairs(self) -> None:
        by_reading, stats = cl.build(_build_namespace(self.tmp))
        surfaces = [e.surface for e in by_reading["あい"]]
        self.assertIn("藍", surfaces)
        self.assertIn("逢い", surfaces)
        self.assertIn("愛", surfaces)
        self.assertGreaterEqual(stats["pairs_restored_observed"], 2)
        # 現行辞書のコストは正典（frozen のコストで上書きしない）
        self.assertEqual(by_reading["あい"][0].surface, "愛")
        self.assertEqual(by_reading["あい"][0].cost_c, 891)
        self.assertEqual(stats["incumbent_cost_changed"], 0)

    def test_ndx2_round_trip(self) -> None:
        by_reading, _ = cl.build(_build_namespace(self.tmp))
        path = os.path.join(self.tmp, "out.ndict")
        cl.write_ndict(by_reading, path)
        lex = lattice_v4.NdictLexicon(path, cl.TOPK)
        self.assertEqual(sorted(lex.entries), sorted(by_reading))
        for rd, entries in by_reading.items():
            got = [(c.surface, int(round(c.cost * 100))) for c in lex.entries[rd]]
            want = [(e.surface, e.cost_c) for e in
                    sorted(entries, key=lambda e: e.cost_c)]
            self.assertEqual(got, want, f"{rd} の往復が一致しない")

    def test_tsv_round_trip(self) -> None:
        by_reading, _ = cl.build(_build_namespace(self.tmp))
        path = os.path.join(self.tmp, "out.tsv")
        n = cl.write_tsv(by_reading, path)
        self.assertEqual(n, sum(len(v) for v in by_reading.values()))
        counts, costs, _total = cl.load_tsv(path)
        self.assertEqual(set(counts), set(costs))


# ---------------------------------------------------------------------------
# 評価正規化（NFKC / punct）
# ---------------------------------------------------------------------------


class _FakeLexicon:
    """辞書の代わり（読み -> 候補）。"""

    def __init__(self, entries: Dict[str, Sequence[Tuple[str, float]]]):
        self.entries = {
            rd: [Candidate(s, 0, cost) for s, cost in cands]
            for rd, cands in entries.items()
        }
        self.max_len = max((len(rd) for rd in entries), default=1)
        self.unk_cost = 25.0

    def spans(self, reading: str) -> List[Tuple[int, int, Sequence[Candidate]]]:
        out: List[Tuple[int, int, Sequence[Candidate]]] = []
        n = len(reading)
        for i in range(n):
            for j in range(i + 1, min(n, i + self.max_len) + 1):
                r = reading[i:j]
                if r in self.entries:
                    out.append((i, j, self.entries[r]))
        return out


class _FakeLM:
    """bigram 連接コストなし（未観測を返す）。"""

    def conn(self, prev: Optional[str], cur: str, backoff: float = 0.0) -> Optional[float]:
        return None


class _FakeScorer:
    """全候補を等確率で採点する（Stage 1 の log_softmax 相当）。"""

    def span_logprobs(
        self, ctx: str, read: str, req: Sequence[Tuple[int, int, Sequence[Candidate]]]
    ) -> List[List[float]]:
        return [[0.0 for _ in cands] for _s, _e, cands in req]


class TestEvalNormalization(unittest.TestCase):
    """`ajimee_raw` / `ajimee_raw_nfkc` / `ajimee_punct` の指標計算。"""

    def _assert_common(self, res: Dict[str, object]) -> None:
        for key in ("stage1_top1", "oracle@4", "oracle@8", "oracle@16", "oracle@48"):
            self.assertIn(key, res)
        for key in ("dag_dict_plus_unk", "dag_dict_only", "n_pruned", "n_out_of_lattice"):
            self.assertIn(key, res["lattice_ceiling"])  # type: ignore[index]

    def test_nfkc_absorbs_fullwidth_paren(self) -> None:
        # 読みは `(あい`（半角括弧は入力由来でそのまま残る）→ 出力も `(`
        lex = _FakeLexicon({"あい": [("愛", 5.0)]})
        items = [{
            "index": 0,
            "input": "あい(あい",
            "expected_output": ["愛（愛"],  # 参照は全角括弧
        }]
        raw = ev.evaluate_ajimee(
            items, lex, _FakeLM(), _FakeScorer(),
            beam=4, want=4, delta=1.0, beta=0.5, max_examples=2,
        )
        nfkc = ev.evaluate_ajimee_nfkc(
            items, lex, _FakeLM(), _FakeScorer(),
            beam=4, want=4, delta=1.0, beta=0.5, max_examples=2,
        )
        self._assert_common(raw)
        self._assert_common(nfkc)
        # raw は完全一致しない（括弧の全角/半角差）→ 辞書 OOV 扱い
        self.assertEqual(raw["stage1_top1"], 0.0)
        self.assertEqual(raw["lattice_ceiling"]["n_out_of_lattice"], 1)  # type: ignore[index]
        # NFKC 参照なら同じ Stage 1 出力が一致する
        self.assertEqual(nfkc["n_refs_nfkc_changed"], 1)
        self.assertEqual(nfkc["stage1_top1"], 1.0)
        self.assertEqual(nfkc["lattice_ceiling"]["n_out_of_lattice"], 0)  # type: ignore[index]
        self.assertEqual(nfkc["examples_oov"], [])

    def test_punct_chunking_and_metrics(self) -> None:
        lex = _FakeLexicon({
            "あい": [("愛", 5.0), ("藍", 9.0)],
            "かい": [("貝", 5.0)],
        })
        items = [
            {"index": 0, "input": "あい、あい", "expected_output": ["愛、愛"]},
            {"index": 1, "input": "あい、かい", "expected_output": ["愛、貝"]},
            {"index": 2, "input": "あい、かい", "expected_output": ["藍、貝"]},
        ]
        res = ev.evaluate_ajimee_punct(
            items, lex, _FakeLM(), _FakeScorer(), beta=0.5, max_examples=5
        )
        self.assertEqual(res["dataset"], "ajimee_punct")
        self.assertEqual(res["num_sentences"], 3)
        # 句読点は分割されてそのまま連結される（3 文のうち 2 文が完全一致）
        self.assertAlmostEqual(res["stage1_top1"], 0.6667, places=4)
        self.assertGreater(res["mean_min_cer"], 0.0)
        self.assertGreater(res["micro_cer"], 0.0)
        # 予測文字列は句読点込みで組み立てられている
        self.assertEqual(res["records"][0]["stage1"], "愛、愛")
        self.assertEqual(res["records"][2]["stage1"], "愛、貝")


class TestEvalHelpers(unittest.TestCase):
    def test_nfkc_and_dedup(self) -> None:
        self.assertEqual(ev._nfkc("（あい）"), "(あい)")
        self.assertEqual(ev._nfkc("１作"), "1作")
        self.assertEqual(ev._dedup(["（あ", "(あ", "い"]), ["（あ", "(あ", "い"])
        self.assertEqual(ev._dedup([ev._nfkc(x) for x in ["（あ", "(あ", "い"]]), ["(あ", "い"])

    def test_reachable_any_with_nfkc_refs(self) -> None:
        # `あい(` を 愛 + 未知語弧 `(` で作れるとき、全角括弧の参照は到達不能
        lex = _FakeLexicon({"あい": [("愛", 5.0)]})
        read = "あい("
        n, by_start = lattice_v4.build_arcs(
            read, lex.spans(read), max_span_len=lex.max_len,
            max_candidates=8, unk_cost=lex.unk_cost, dedup_unk=True,
        )
        self.assertEqual(n, 3)
        self.assertFalse(ev.reachable_any(n, by_start, ["愛（"]))
        self.assertTrue(ev.reachable_any(n, by_start, ["愛("]))
        # 辞書弧だけでは括弧に到達できない
        self.assertFalse(ev.reachable_any(n, by_start, ["愛("], allow_unk=False))
        self.assertTrue(ev.reachable_any(n, by_start, ["愛("], allow_unk=True))

    def test_category_order(self) -> None:
        self.assertEqual(ev._category(0, False), "top1_ok")
        self.assertEqual(ev._category(3, True), "oracle@4")
        self.assertEqual(ev._category(5, True), "oracle@8")
        self.assertEqual(ev._category(20, True), "oracle@48")
        self.assertEqual(ev._category(None, True), "lattice_reachable_pruned")
        self.assertEqual(ev._category(None, False), "out_of_lattice")


# ---------------------------------------------------------------------------
# 生成済みの改善版辞書（あれば）の健全性
# ---------------------------------------------------------------------------


@unittest.skipUnless(os.path.exists(CLEAN_NDICT), "logs/dict_v6_clean/lexicon.ndict が無い")
class TestBuiltDictionary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lex = lattice_v4.NdictLexicon(CLEAN_NDICT, cl.TOPK)

    def test_budget(self) -> None:
        self.assertLessEqual(len(self.lex.entries), cl.MAX_READINGS)
        self.assertLessEqual(max(len(v) for v in self.lex.entries.values()), cl.TOPK)

    def test_noise_gone(self) -> None:
        cands = [c.surface for c in self.lex.entries.get("ほんるいだ", [])]
        self.assertIn("本塁打", cands)
        self.assertNotIn("ほん塁だ", cands)
        self.assertNotIn("ホン塁ダ", cands)
        for rd in ("あいいく", "こまぎり", "きょじん", "ま"):
            for c in self.lex.entries.get(rd, []):
                self.assertNotIn("（", c.surface, f"{rd} に括弧書きノイズが残る")

    def test_restored_words(self) -> None:
        # 読みごと欠けていた日常語の復元（空き枠・新規読み）
        self.assertIn("細切り", [c.surface for c in self.lex.entries.get("こまぎり", [])])
        # 頭字語・四字熟語の増強（読みの揺れも展開する）
        self.assertIn("WOWOW", [c.surface for c in self.lex.entries.get("わうわう", [])])
        self.assertIn(
            "五十歩百歩",
            [c.surface for c in self.lex.entries.get("ごじっぽひゃっぽ", [])],
        )
        self.assertIn(
            "五十歩百歩",
            [c.surface for c in self.lex.entries.get("ごじゅっぽひゃっぽ", [])],
        )

    def test_incumbent_topk_not_displaced(self) -> None:
        # 観測済みで埋まっている読みの top-8 は現行辞書のまま（無回帰）
        current = lattice_v4.NdictLexicon(CURRENT_NDICT, cl.TOPK)
        for rd in ("せい", "こ", "とう", "がん", "いん", "そう", "かん", "きき", "りょう"):
            want = [c.surface for c in current.entries.get(rd, [])]
            got = [c.surface for c in self.lex.entries.get(rd, [])]
            self.assertEqual(got, want, f"{rd} の候補が現行辞書から変わっている")

    def test_corporate_marker_survives(self) -> None:
        # `(株)` `（株）` は括弧書き注釈ではない（変換結果として正当）
        cands = [c.surface for c in self.lex.entries.get("かぶしきがいしゃ", [])]
        self.assertIn("株式会社", cands)
        self.assertIn("（株）", cands)
        self.assertIn("(株)", cands)

    def test_no_kana_dup_additions(self) -> None:
        # 読みそのもののカナ表記は復元・増強では足さない（現行辞書の既存分は残す）
        current = lattice_v4.NdictLexicon(CURRENT_NDICT, cl.TOPK)
        for rd in ("いん", "きき", "ひでゆき", "とう"):
            have = {c.surface for c in current.entries.get(rd, [])}
            for c in self.lex.entries.get(rd, []):
                if c.surface in have:
                    continue
                self.assertFalse(
                    cl.is_kana_dup(c.surface, rd),
                    f"{rd} にカナ重複 {c.surface} を足している",
                )


if __name__ == "__main__":
    unittest.main()
