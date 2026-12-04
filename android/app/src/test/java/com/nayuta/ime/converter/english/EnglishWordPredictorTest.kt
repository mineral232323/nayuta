package com.nayuta.ime.converter.english

import android.content.Context
import com.nayuta.ime.R
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * オフライン英単語予測・簡易スペル補完の回帰テスト。
 *
 * 予測結果は辞書の頻度順に依存するため、順位を検証するケースでは
 * 期待順を明示した小さな辞書（[WORDS]）を使う。実リソースの語数と
 * 代表的な語の扱いだけは別途検証する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class EnglishWordPredictorTest {

    private val predictor = EnglishWordPredictor(WORDS)

    @Test
    fun `プレフィックス一致は頻度順に返る`() {
        val result = predictor.suggest("hel")
        assertTrue(result.size >= 2)
        assertEquals("hello", result[0])
        assertTrue(result.indexOf("help") > result.indexOf("hello"))
    }

    @Test
    fun `完全一致は先頭に来る`() {
        assertEquals("the", predictor.suggest("the").first())
    }

    @Test
    fun `大文字パターンを候補へ引き継ぐ`() {
        assertEquals("Hello", predictor.suggest("Hel").first())
        assertEquals("HELLO", predictor.suggest("HEL").first())
        assertEquals("I", predictor.suggest("i").first())
    }

    @Test
    fun `転置のタイポを補完する`() {
        assertEquals("the", predictor.suggest("teh").first())
        assertEquals("and", predictor.suggest("adn").first())
    }

    @Test
    fun `置換と文字の過不足のタイポを補完する`() {
        assertEquals("hello", predictor.suggest("hellp").first())
        assertEquals("hello", predictor.suggest("helo").first())
        assertEquals("hello", predictor.suggest("helllo").first())
    }

    @Test
    fun `採用した語は順位が上がり辞書外の語も候補になる`() {
        assertEquals("cat", predictor.suggest("ca").first())

        val boosted = EnglishWordPredictor(WORDS)
        repeat(5) { boosted.recordAccepted("cabin") }
        assertEquals("cabin", boosted.suggest("ca").first())

        val learned = EnglishWordPredictor(WORDS)
        learned.recordAccepted("customword")
        assertEquals("customword", learned.suggest("custom").first())
    }

    @Test
    fun `空文字や記号のみ極端に長い入力では例外なく空を返す`() {
        assertTrue(predictor.suggest("").isEmpty())
        assertTrue(predictor.suggest("   ").isEmpty())
        assertTrue(predictor.suggest("!!!@#\$%").isEmpty())
        assertTrue(predictor.suggest("a".repeat(100)).isEmpty())
        assertTrue(predictor.suggest("hello", limit = 0).isEmpty())
    }

    @Test
    fun `5000 語の辞書でも 100 回のクエリが十分高速`() {
        val large = EnglishWordPredictor(syntheticWords(5000))
        val queries = (0 until 100).map { "ab" + encode(it) }

        // JIT の暖機を除いてから測る
        large.suggest(queries.first())

        val startedAt = System.nanoTime()
        for (query in queries) large.suggest(query)
        val elapsedMs = (System.nanoTime() - startedAt) / 1_000_000

        assertTrue("100 クエリに ${elapsedMs}ms かかった", elapsedMs < 500)
    }

    @Test
    fun `同梱の語彙リソースが読み込める`() {
        val context: Context = RuntimeEnvironment.getApplication()
        val words = readRawWords(context)
        assertTrue("語数が ${words.size} しかない", words.size >= 3000)

        val fromResource = EnglishWordPredictor(words)
        assertEquals("the", fromResource.suggest("the").first())
        assertEquals("I", fromResource.suggest("i").first())
        assertTrue(fromResource.suggest("andro").contains("Android"))
        // 頻出の短縮形・IT 用語が固有表記のまま候補に残る
        assertTrue(fromResource.suggest("don't").contains("don't"))
        assertTrue(fromResource.suggest("git").contains("GitHub"))
    }

    private fun readRawWords(context: Context): List<String> =
        context.resources.openRawResource(R.raw.en_common_words).use { input ->
            input.bufferedReader().readLines()
                .map { it.trim() }
                .filter { it.isNotEmpty() && !it.startsWith("#") }
        }

    /** `ab` + 10 進 4 桁を a-j に置き換えた 6 文字の語を [count] 個作る。 */
    private fun syntheticWords(count: Int): List<String> =
        (0 until count).map { "ab" + encode(it) }

    private fun encode(index: Int): String {
        val letters = "abcdefghij"
        var rest = index
        val out = StringBuilder()
        repeat(4) {
            out.append(letters[rest % 10])
            rest /= 10
        }
        return out.toString()
    }

    private companion object {
        /**
         * 期待順を固定した小さな辞書（頻度降順）。
         * 「hello が help より頻出」「cat / car / cabin / carbon の順」など、
         * テストの前提になる順序をここで明示している。
         */
        val WORDS = listOf(
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
            "it", "for", "not", "on", "hello", "with", "he", "as", "you", "do",
            "at", "this", "but", "cat", "car", "cabin", "carbon", "add", "ads", "ten",
            "receive", "help", "helped", "held", "Android", "API", "java",
        )
    }
}
