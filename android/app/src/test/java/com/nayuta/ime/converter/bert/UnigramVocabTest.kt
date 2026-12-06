package com.nayuta.ime.converter.bert

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File

/**
 * `assets/model/unigram_vocab.tsv`（ModernBERT-ja の Unigram 語彙）を読み、
 * 分割結果が Python 側（`transformers` の `AutoTokenizer`）と完全一致することを確かめる。
 *
 * 期待値（golden）は `train/export_unigram_vocab.py` が照合に使うのと同じ手順で
 * `.venv/bin/python` から生成した固定値。Robolectric も Android `Context` も使わないので、
 * 語彙アセットが無い環境では [assumeTrue] でスキップする。
 */
class UnigramVocabTest {

    companion object {
        private lateinit var vocab: UnigramVocab

        /** リポジトリ内のアセットを探す（Gradle のテスト作業ディレクトリは android/app）。 */
        private fun findAsset(name: String): File? {
            var dir: File? = File("").absoluteFile
            repeat(5) {
                val d = dir ?: return@repeat
                for (rel in listOf(
                    "src/main/assets/model/$name",
                    "app/src/main/assets/model/$name",
                    "android/app/src/main/assets/model/$name",
                )) {
                    val f = File(d, rel)
                    if (f.isFile) return f
                }
                dir = d.parentFile
            }
            return null
        }

        @BeforeClass
        @JvmStatic
        fun setUp() {
            val file = findAsset("unigram_vocab.tsv")
            assumeTrue(
                "unigram_vocab.tsv が無いためスキップ（train/export_unigram_vocab.py で生成）",
                file != null,
            )
            vocab = UnigramVocab.fromLines(file!!.readLines(Charsets.UTF_8).asSequence())
        }

        /**
         * Python `SubwordRefinerVocab.encode` の期待値。
         *
         * `AutoTokenizer("sbintuitions/modernbert-ja-70m").encode(text, add_special_tokens=False)`
         * と一致する（ASCII・空白・漢字交じり・絵文字のバイトフォールバックを含む）。
         */
        private val GOLDEN: List<Pair<String, LongArray>> = listOf(
            "" to longArrayOf(),
            "日本語" to longArrayOf(3861L),
            "日本語の変換精度" to longArrayOf(45429L, 10112L, 23243L),
            "ニューギャラリーの開館" to longArrayOf(6416L, 13496L, 291L, 42098L),
            "4月1日 50cm" to longArrayOf(294L, 373L, 277L, 380L, 271L, 292L, 274L, 817L),
            " abc ABC 123" to longArrayOf(271L, 20864L, 18367L, 271L, 277L, 279L, 289L),
            "民意の村長" to longArrayOf(4879L, 9349L, 291L, 1963L, 1466L),
            "🎉" to longArrayOf(55111L),
            "🫠" to longArrayOf(255L, 174L, 186L, 175L),
            "🤖🫠" to longArrayOf(255L, 174L, 179L, 165L, 255L, 174L, 186L, 175L),
            "a🫠b" to longArrayOf(351L, 255L, 174L, 186L, 175L, 456L),
        )

        /** `encodeContext(..., 32)` の期待値（末尾 64 文字 → 末尾 32 トークン）。 */
        private const val LONG_CTX =
            "Nayuta IME の変換精度を上げるために、辞書と bigram を更新した。次は表記 Refiner の量子化を試す。きょうは いい 天気ですね。"

        private val LONG_CTX_GOLDEN = longArrayOf(
            10112L, 23243L, 80249L, 275L, 25211L, 317L, 1262L, 7695L, 271L, 24309L, 455L, 278L,
            8598L, 12473L, 271L, 75056L, 468L, 271L, 291L, 40109L, 1171L, 58778L, 278L, 71393L,
            271L, 1567L, 271L, 8601L, 875L, 278L,
        )
    }

    @Test
    fun `語彙サイズと特殊トークン ID は ModernBERT-ja の事前学習と一致する`() {
        assertEquals("TSV の行数 = 語彙サイズ", 102400, vocab.size)
        assertEquals("文頭 <s>", 1L, vocab.cls)
        assertEquals("文末 </s>", 2L, vocab.sep)
        assertEquals("パディング <pad>", 3L, vocab.pad)
        assertEquals("マスク <mask>", 5L, vocab.mask)
        assertEquals("未知語 <unk>", 0L, vocab.unk)
    }

    @Test
    fun `分割結果は Python の AutoTokenizer と完全一致する`() {
        for ((text, expected) in GOLDEN) {
            assertArrayEquals("encode(\"$text\")", expected, vocab.encode(text))
        }
    }

    @Test
    fun `空文字は空配列になり 1 文字でも分割できる`() {
        assertArrayEquals(longArrayOf(), vocab.encode(""))
        assertEquals("複数文字は 1 トークン", 1, vocab.encode("日本語").size)
        assertTrue("長い文字列は必ずしも文字数と一致しない", vocab.encode("日本語の変換精度").size != "日本語の変換精度".length)
    }

    @Test
    fun `半角スペースは metaspace に置き換えて分割する`() {
        assertArrayEquals(
            "スペースと ▁ は同じ扱い",
            vocab.encode("日本\u2581語"),
            vocab.encode("日本 語"),
        )
        val ids = vocab.encode(" abc ABC 123")
        assertArrayEquals(GOLDEN.first { it.first == " abc ABC 123" }.second, ids)
        assertTrue("先頭の空白は単独の ▁ トークンになる", ids.first() == 271L)
    }

    @Test
    fun `語彙に無い文字はバイトフォールバックで展開する`() {
        // サロゲートペア 1 文字 = UTF-8 4 バイト = <0xF0><0x9F><0xAB><0xA0>
        assertArrayEquals(longArrayOf(255L, 174L, 186L, 175L), vocab.encode("🫠"))
        assertEquals("サロゲートペアを分割しない", 4, vocab.encode("🫠").size)
        assertArrayEquals(
            "前後の既知文字はそのまま",
            longArrayOf(351L, 255L, 174L, 186L, 175L, 456L),
            vocab.encode("a🫠b"),
        )
        assertArrayEquals(
            "連続する未知文字はそれぞれ展開する",
            longArrayOf(255L, 174L, 179L, 165L, 255L, 174L, 186L, 175L),
            vocab.encode("🤖🫠"),
        )
    }

    @Test
    fun `文脈は末尾 32 トークンに切り詰める`() {
        val ids = vocab.encodeContext(LONG_CTX, 32)
        assertArrayEquals("encodeContext の期待値", LONG_CTX_GOLDEN, ids)
        assertEquals(30, ids.size)
        assertTrue("切り詰めても末尾は文脈の末尾と一致する", ids.last() == vocab.encode(LONG_CTX).last())
    }

    @Test
    fun `文脈が上限以内なら切り詰めない`() {
        assertArrayEquals(vocab.encode("日本語"), vocab.encodeContext("日本語", 32))
        assertArrayEquals(longArrayOf(), vocab.encodeContext("", 32))
    }

    @Test
    fun `絵文字だけの文脈はトークン数で切り詰める`() {
        // 20 文字（コードポイント）= 80 バイトトークン → 末尾 32 トークン（8 文字ぶん）に切る
        val ctx = "🫠".repeat(20)
        val ids = vocab.encodeContext(ctx, 32)
        assertEquals("トークン数で切る", 32, ids.size)
        val expected = LongArray(32) { longArrayOf(255L, 174L, 186L, 175L)[it % 4] }
        assertArrayEquals(expected, ids)
        assertEquals("文字数では切られない", 80, vocab.encode(ctx).size)
    }

    @Test
    fun `特殊トークン ID はメタデータの値で差し替えられる`() {
        val overridden = vocab.withSpecialTokens(cls = 10L, sep = 11L, pad = 12L, mask = 13L, unk = 14L)
        assertEquals(10L, overridden.cls)
        assertEquals(11L, overridden.sep)
        assertEquals(12L, overridden.pad)
        assertEquals(13L, overridden.mask)
        assertEquals(14L, overridden.unk)
        assertArrayEquals("分割は変わらない", vocab.encode("日本語の変換精度"), overridden.encode("日本語の変換精度"))
        assertEquals("語彙サイズも変わらない", vocab.size, overridden.size)
    }

    @Test
    fun `Refiner 用の語彙アダプタは文脈をトークン数で切る`() {
        val adapter = SubwordRefinerVocab(vocab)
        assertEquals(1L, adapter.cls)
        assertEquals(2L, adapter.sep)
        assertEquals(3L, adapter.pad)
        assertEquals(0L, adapter.unk)
        assertArrayEquals(vocab.encode("日本語"), adapter.encode("日本語"))
        assertArrayEquals(LONG_CTX_GOLDEN, adapter.encodeCtx(LONG_CTX, 32))
    }
}
