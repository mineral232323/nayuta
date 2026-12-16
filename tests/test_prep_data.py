"""`train/prep_data.py` と `train/build_lex_v3.py` の補助関数の単体テスト。

``unittest`` だけで完結させる（Sudachi のトークナイザを使う箇所は
``make_tokenizer()`` が失敗したら skip する）。検証内容:

- `train/numeral.py` の助数詞読み（`4月` -> しがつ、`1日` -> ついたち など）
- `tokenize_sentence_words()` の 1 桁+助数詞マージ（`4月` を `がつ`+`月` に
  二重出力しないこと）、10 以上の数詞の単独トークン化、助数詞の無い 1 桁と
  先頭 0 付き数字（`02`）の除去、数詞直後の ASCII 単位（`cm`）の保持
- `title_readings_from_intro` が複数読み（にほん / にっぽん）を返すこと
- `variant_readings` が じっぽ/じゅっぽ・にほん/にっぽん の揺れを出すこと

実行:
    .venv/bin/python -m unittest tests/test_prep_data.py -v
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.build_lex_v3 import (  # noqa: E402
    title_readings_from_intro,
    variant_readings,
)
from train.numeral import (  # noqa: E402
    counter_reading,
    merge_numeral_counter,
    numeral_reading,
    unit_reading,
)


class NumeralCounterTest(unittest.TestCase):
    """助数詞付きの数詞読み。"""

    def test_irregular_months(self) -> None:
        self.assertEqual(counter_reading(4, "月"), "しがつ")
        self.assertEqual(counter_reading(7, "月"), "しちがつ")
        self.assertEqual(counter_reading(9, "月"), "くがつ")
        self.assertEqual(counter_reading(8, "月"), "はちがつ")

    def test_month_days(self) -> None:
        self.assertEqual(counter_reading(1, "日"), "ついたち")
        self.assertEqual(counter_reading(20, "日"), "はつか")
        # 表に無い値は数詞の読み + 接尾辞で合成する
        self.assertEqual(counter_reading(15, "日"), "じゅうごにち")

    def test_sokuon_and_rendaku(self) -> None:
        self.assertEqual(counter_reading(1, "本"), "いっぽん")
        self.assertEqual(counter_reading(3, "本"), "さんぼん")
        self.assertEqual(counter_reading(10, "本"), "じゅっぽん")
        self.assertEqual(counter_reading(1, "人"), "ひとり")
        self.assertEqual(counter_reading(2, "基"), "にき")

    def test_merge_returns_surface(self) -> None:
        self.assertEqual(merge_numeral_counter(4, "月"), ("しがつ", "4月"))
        self.assertEqual(merge_numeral_counter(1, "日"), ("ついたち", "1日"))
        self.assertIsNone(merge_numeral_counter(4, "猫"))

    def test_numeral_reading_round_trips(self) -> None:
        for n in (10, 13, 15, 50, 1000, 12000):
            rd = numeral_reading(n)
            self.assertIsNotNone(rd, n)
        self.assertEqual(numeral_reading(50), "ごじゅう")
        self.assertIsNone(numeral_reading(0))
        self.assertIsNone(numeral_reading(100_000_000))

    def test_unit_reading_is_limited(self) -> None:
        self.assertEqual(unit_reading("cm"), "せんちめーとる")
        self.assertEqual(unit_reading("km"), "きろめーとる")
        self.assertIsNone(unit_reading("abc"))


class TitleReadingTest(unittest.TestCase):
    """Wikipedia 記事冒頭の読み取得と読みの揺れ。"""

    def test_multiple_readings(self) -> None:
        text = "'''日本'''（にほん、にっぽん）は、東アジアの島国。"
        self.assertEqual(title_readings_from_intro("日本", text), ["にほん", "にっぽん"])

    def test_single_reading(self) -> None:
        text = "'''五十歩百歩'''（ごじっぽひゃっぽ）は、故事成語。"
        self.assertEqual(
            title_readings_from_intro("五十歩百歩", text), ["ごじっぽひゃっぽ"]
        )

    def test_no_intro(self) -> None:
        self.assertEqual(title_readings_from_intro("日本", "本文だけ"), [])

    def test_variant_juppo(self) -> None:
        self.assertIn(
            "ごじゅっぽひゃっぽ", list(variant_readings("ごじっぽひゃっぽ", "五十歩百歩"))
        )
        self.assertIn(
            "ごじっぽひゃっぽ", list(variant_readings("ごじゅっぽひゃっぽ", "五十歩百歩"))
        )

    def test_variant_nippon(self) -> None:
        self.assertIn("にっぽんじん", list(variant_readings("にほんじん", "日本人")))
        self.assertIn("にほんじん", list(variant_readings("にっぽんじん", "日本人")))
        # 日本で始まらない語には にほん/にっぽん の揺れを足さない
        self.assertEqual(list(variant_readings("きょう", "今日")), [])


class TokenizeNumeralsTest(unittest.TestCase):
    """`prep_data.tokenize_sentence_words` の数詞処理（Sudachi で実トークン化）。"""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            from train.prep_data import make_tokenizer

            cls.tok = make_tokenizer()
        except Exception as exc:  # pragma: no cover - 環境依存
            raise unittest.SkipTest(f"SudachiDict を初期化できません: {exc}")

    def _words(self, sent: str):
        from train.prep_data import tokenize_sentence_words

        return tokenize_sentence_words(self.tok, sent, keep_numerals=True)

    def test_single_digit_plus_counter_not_duplicated(self) -> None:
        w = self._words("4月に3人で会った。")
        self.assertEqual(w[:4], [["しがつ", "4月"], ["に", "に"], ["さんにん", "3人"], ["で", "で"]])
        surfs = [s for _, s in w]
        # 助数詞が単独トークンとして二重に出ていないこと
        self.assertNotIn("月", surfs)
        self.assertNotIn("人", surfs)

    def test_bare_single_digit_dropped(self) -> None:
        # 助数詞の付かない 1 桁は文ごと落とす（に -> 2 を作らない）
        self.assertIsNone(self._words("しろに近い色でも6"))
        # 先頭 0 付きの数字も落とす
        self.assertIsNone(self._words("02月のこと"))
        self.assertIsNone(self._words("レベル5だ。"))

    def test_compound_numeral_kept(self) -> None:
        w = self._words("15日と13歳の子ども。")
        self.assertIn(["じゅうご", "15"], w)
        self.assertIn(["にち", "日"], w)
        self.assertIn(["じゅうさん", "13"], w)
        self.assertIn(["さい", "歳"], w)

    def test_day_reading_context(self) -> None:
        # 「1月1日」-> いちがつ / ついたち、「1日だけ」-> いちにち
        a = self._words("1月1日に会う。")
        self.assertIn(["いちがつ", "1月"], a)
        self.assertIn(["ついたち", "1日"], a)
        b = self._words("1日だけ休む。")
        self.assertIn(["いちにち", "1日"], b)
        self.assertNotIn(["ついたちにち", "1日日"], a + b)

    def test_ascii_unit_after_numeral(self) -> None:
        w = self._words("50cmのロープ。")
        self.assertIn(["ごじゅう", "50"], w)
        self.assertIn(["せんちめーとる", "cm"], w)

    def test_ascii_unit_without_numeral_dropped(self) -> None:
        w = self._words("cmという単位。")
        self.assertNotIn("cm", [s for _, s in w])

    def test_keep_numerals_off(self) -> None:
        from train.prep_data import tokenize_sentence_words

        w = tokenize_sentence_words(self.tok, "4月に3人で会った。", keep_numerals=False)
        surfs = [s for _, s in w]
        self.assertNotIn("4", surfs)
        self.assertIn("月", surfs)


class CorpusLexiconGlossTest(unittest.TestCase):
    """コーパス辞書からルビ付き見出し語を落とす（#54）。"""

    def _write(self, rows: list) -> str:
        import tempfile

        fh = tempfile.NamedTemporaryFile(
            "w", suffix=".tsv", delete=False, encoding="utf-8"
        )
        with fh:
            for rd, surf, c in rows:
                fh.write(f"{rd}\t{surf}\t{c}\n")
        self.addCleanup(os.unlink, fh.name)
        return fh.name

    def test_drops_ruby_surfaces(self) -> None:
        from train.build_lex_v3 import load_corpus

        path = self._write([
            ("しくう", "司空", 8),
            ("しくう", "司空（しくう）", 8),
            ("と", "都（バーンズ）", 2),
            ("じょうず", "上手（うわて）", 3),
        ])
        counts, total, surf_total = load_corpus(path, min_freq=1)

        self.assertEqual({("しくう", "司空")}, set(counts))
        self.assertEqual(8, total)
        self.assertNotIn("司空（しくう）", surf_total)
        self.assertNotIn("都（バーンズ）", surf_total)

    def test_keeps_legal_marker_and_kana(self) -> None:
        from train.build_lex_v3 import load_corpus

        path = self._write([
            ("かぶしきがいしゃ", "（株）", 5),
            ("て", "て", 100),
        ])
        counts, _total, _surf_total = load_corpus(path, min_freq=1)

        self.assertEqual({("かぶしきがいしゃ", "（株）"), ("て", "て")}, set(counts))

    def test_min_freq_still_applies(self) -> None:
        from train.build_lex_v3 import load_corpus

        path = self._write([("しくう", "司空", 1), ("しくう", "司空（しくう）", 5)])
        counts, _total, _surf_total = load_corpus(path, min_freq=2)

        self.assertEqual(set(), set(counts))


if __name__ == "__main__":
    unittest.main()
