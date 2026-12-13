package com.nayuta.ime.converter.v2

import org.junit.AfterClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File

/**
 * 実際の `assets/model/boundary_katakana.onnx` を ONNX Runtime の JVM セッションで
 * 読み込み、メタデータ・入出力契約・実推論を検証する。
 *
 * Robolectric も Android `Context` も使わない。アセットが配置されていない環境では
 * [assumeTrue] でスキップするので、アセットを同梱しない CI でもビルドを落とさない。
 */
class BoundaryKatakanaModelTest {

    companion object {
        private var model: BoundaryKatakanaModel? = null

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
            val file = findAsset("boundary_katakana.onnx") ?: return
            model = BoundaryKatakanaModel.loadOrNull(file.readBytes())
        }

        @AfterClass
        @JvmStatic
        fun tearDown() {
            model?.close()
        }
    }

    private fun modelOrSkip(): BoundaryKatakanaModel {
        val m = model
        assumeTrue("assets/model/boundary_katakana.onnx が無いためスキップ", m != null)
        return m!!
    }

    // ------------------------------------------------------------------
    // メタデータ
    // ------------------------------------------------------------------

    @Test
    fun `メタデータから語彙と特殊 id を読む`() {
        val m = modelOrSkip()
        assertEquals("unk_id", 1, m.unkId)
        assertEquals("pad_id", 0, m.padId)
        assertTrue("カタカナ補助ヘッドがある前提", m.hasKatakanaHead)
        assertTrue("語彙が空", m.vocabSize > 50)
        assertEquals(0, m.vocab["<pad>"])
        assertEquals(1, m.vocab["<unk>"])
        assertEquals(3, m.vocab["あ"])
    }

    @Test
    fun `語彙 JSON を行単位で読める`() {
        val vocab = BoundaryKatakanaModel.loadVocab(
            """{"<pad>": 0, "<unk>": 1, "あ": 12, "ば": 34}""",
        )
        assertEquals(4, vocab.size)
        assertEquals(12, vocab["あ"])
        assertEquals(34, vocab["ば"])
        assertTrue(BoundaryKatakanaModel.loadVocab(null).isEmpty())
        assertTrue(BoundaryKatakanaModel.loadVocab("not json").isEmpty())
    }

    @Test
    fun `未知文字は unk id に落ちる`() {
        val m = modelOrSkip()
        val ids = BoundaryKatakanaModel.encodeChars("あX", m.vocab, m.unkId)
        assertEquals(2, ids.size)
        assertEquals(m.vocab["あ"]!!.toLong(), ids[0])
        assertEquals("語彙に無い文字は unk_id", m.unkId.toLong(), ids[1])
    }

    // ------------------------------------------------------------------
    // 推論
    // ------------------------------------------------------------------

    @Test
    fun `境界とカタカナの確率を返す`() {
        val m = modelOrSkip()
        val reading = "きょうはいいてんきですね"
        val (boundary, katakana) = m.predict(reading)

        assertEquals("境界は読み長 + 1", reading.length + 1, boundary.size)
        assertEquals("カタカナは読み長", reading.length, katakana!!.size)
        for (p in boundary) {
            assertTrue("境界確率が 0..1 の外: $p", p >= 0f && p <= 1f)
        }
        for (p in katakana) {
            assertTrue("カタカナ確率が 0..1 の外: $p", p >= 0f && p <= 1f)
        }
        // sigmoid が両端に張り付いていないこと（学習済みモデルが生きている確認）。
        assertTrue("境界確率がすべて 0/1 に飽和している", boundary.any { it > 0f && it < 1f })
        assertTrue("カタカナ確率がすべて 0/1 に飽和している", katakana.any { it > 0f && it < 1f })
    }

    @Test
    fun `未知文字を含む読みでも推論できる`() {
        val m = modelOrSkip()
        val reading = "てすとXです"
        val (boundary, katakana) = m.predict(reading)
        assertEquals(reading.length + 1, boundary.size)
        assertEquals(reading.length, katakana!!.size)
        assertTrue(boundary.all { it >= 0f && it <= 1f })
        assertTrue(katakana.all { it >= 0f && it <= 1f })
    }

    @Test
    fun `空文字は文全体 1 境界を返す`() {
        val m = modelOrSkip()
        val (boundary, katakana) = m.predict("")
        assertEquals(1, boundary.size)
        assertEquals(1f, boundary[0], 0f)
        assertTrue("カタカナは空配列", katakana!!.isEmpty())
    }

    @Test
    fun `長い読みでも形が崩れない`() {
        val m = modelOrSkip()
        val reading = "あ".repeat(40)
        val (boundary, katakana) = m.predict(reading)
        assertEquals(41, boundary.size)
        assertEquals(40, katakana!!.size)
    }

    @Test
    fun `空のバイト列は読み込まない`() {
        assertTrue(BoundaryKatakanaModel.loadOrNull(ByteArray(0)) == null)
    }
}
