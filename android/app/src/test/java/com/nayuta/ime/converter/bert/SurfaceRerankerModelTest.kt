package com.nayuta.ime.converter.bert

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.junit.AfterClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File
import java.nio.LongBuffer
import java.text.Normalizer

/**
 * 実際の `assets/model/surface_reranker.onnx` を ONNX Runtime の JVM セッションで
 * 読み込み、入力契約・メタデータ・長文脈の切り詰めを検証する単体テスト。
 *
 * Robolectric も Android `Context` も使わない。アセット（`surface_reranker.onnx` と
 * `vocab.txt`）が配置されていない環境では [assumeTrue] でスキップするので、
 * アセットを同梱しない CI でもビルドを落とさない。
 */
class SurfaceRerankerModelTest {

    companion object {
        /** 採用モデル（v2 生徒 pretrained-1l）の学習設定。 */
        private const val EXPECTED_MAX_CTX = 32

        private lateinit var env: OrtEnvironment
        private lateinit var session: OrtSession
        private lateinit var vocab: TestVocab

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
            val model = findAsset("surface_reranker.onnx")
            val vocabFile = findAsset("vocab.txt")
            assumeTrue(
                "surface_reranker.onnx が無いためスキップ（scripts/android/fetch_assets.sh で取得）",
                model != null,
            )
            assumeTrue("vocab.txt が無いためスキップ", vocabFile != null)

            vocab = TestVocab.load(vocabFile!!)
            env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(1)
            }
            session = env.createSession(model!!.readBytes(), opts)
        }

        @AfterClass
        @JvmStatic
        fun tearDown() {
            if (this::session.isInitialized) session.close()
        }
    }

    /** `input_ids` / `attention_mask` を流して `scores` を float 配列で返す。 */
    private fun runScores(context: String, surfaces: List<String>, maxCtx: Int = EXPECTED_MAX_CTX): FloatArray {
        val batch = encodeSurfaceBatch(
            context = context,
            surfaces = surfaces,
            maxCtx = maxCtx,
            maxSurf = SurfaceReranker.MAX_SURF,
            cls = vocab.cls,
            sep = vocab.sep,
            pad = vocab.pad,
            encodeText = vocab::encode,
        )
        val shape = longArrayOf(batch.batch.toLong(), batch.seqLen.toLong())
        val ids = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.inputIds), shape)
        val mask = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.attentionMask), shape)
        try {
            session.run(mapOf("input_ids" to ids, "attention_mask" to mask), setOf("scores")).use { out ->
                val raw = out.get("scores").get().value
                val scores = when (raw) {
                    is FloatArray -> raw.copyOf()
                    is Array<*> -> FloatArray(batch.batch) { i -> (raw[i] as? FloatArray)?.firstOrNull() ?: 0f }
                    else -> fail("scores の型が想定外: ${raw::class.java}")
                }
                assertEquals("スコア数はバッチサイズと一致する", batch.batch, scores.size)
                for ((i, s) in scores.withIndex()) {
                    assertTrue("scores[$i]=$s が有限値でない", s.isFinite())
                }
                return scores
            }
        } finally {
            ids.close()
            mask.close()
        }
    }

    private fun fail(message: String): Nothing = throw AssertionError(message)

    /** ONNX メタデータ（`gamma` / `max_ctx`）が Android 側 [SurfaceReranker] の読み取り契約どおりであること。 */
    @Test
    fun metadataHasGammaAndMaxCtx() {
        val meta = session.metadata.customMetadata
        val gamma = meta["gamma"]?.toFloatOrNull()
        assertTrue("gamma がメタデータに無い/不正: ${meta["gamma"]}", gamma != null && gamma.isFinite() && gamma > 0f)
        assertEquals("max_ctx は学習設定 32 と一致する", EXPECTED_MAX_CTX.toString(), meta["max_ctx"])
    }

    /** 文脈あり・なしの両方でバッチ 3 のスコアが返ること。 */
    @Test
    fun scoresBatchOfThreeWithAndWithoutContext() {
        val surfaces = listOf("日本語の変換精度", "日本語の変換制度", "日本語の返還精度")

        val withCtx = runScores("きょうはにほんごのへんかんせいどの", surfaces)
        assertEquals(3, withCtx.size)
        // 行ごとに別の表記を入れているので、全行が同じスコアになるのはバッチ組み立ての不具合
        assertTrue("全行が同一スコア（バッチ入力が共有されている疑い）", withCtx.distinct().size > 1)

        val noCtx = runScores("", surfaces)
        assertEquals(3, noCtx.size)
    }

    /** `max_ctx=32` を超える長い文脈（64 文字）でも切り詰めて推論できること。 */
    @Test
    fun longContextIsTruncatedAndStillRuns() {
        val context = "あ".repeat(64)
        // エンコード側で末尾 32 文字に切り詰められる
        val surfaces = listOf("変換", "返還")
        val batch = encodeSurfaceBatch(
            context = context,
            surfaces = surfaces,
            maxCtx = EXPECTED_MAX_CTX,
            maxSurf = SurfaceReranker.MAX_SURF,
            cls = vocab.cls,
            sep = vocab.sep,
            pad = vocab.pad,
            encodeText = vocab::encode,
        )
        // [CLS] + 32 文字 + [SEP] + 表記 2 文字 + [SEP]
        val longest = 1 + EXPECTED_MAX_CTX + 1 + surfaces.maxOf { it.length } + 1
        assertEquals("長文脈は max_ctx で切り詰める", longest, batch.seqLen)
        assertEquals("切り詰め後もバッチは 2 行", 2, batch.batch)

        val scores = runScores(context, surfaces)
        assertEquals(2, scores.size)
        assertTrue(scores.all { it.isFinite() })
    }

    /**
     * テスト用の最小語彙（[CharVocab] と同じ規則: 1 文字ずつ NFKC 正規化して引く）。
     * `Context` を使わないので JVM テストでも本番と同じ id 列を作れる。
     */
    private class TestVocab(private val map: Map<String, Int>) {
        val cls: Long = (map["[CLS]"] ?: 0).toLong()
        val sep: Long = (map["[SEP]"] ?: 0).toLong()
        val pad: Long = (map["[PAD]"] ?: 0).toLong()
        private val unk: Int = map["[UNK]"] ?: 0

        fun encode(text: String): LongArray {
            val out = LongArray(text.length)
            for (i in text.indices) {
                val ch = text[i]
                val n = Normalizer.normalize(ch.toString(), Normalizer.Form.NFKC)
                val key = if (n.length == 1) n else ch.toString()
                out[i] = (map[key] ?: unk).toLong()
            }
            return out
        }

        companion object {
            fun load(file: File): TestVocab {
                val map = HashMap<String, Int>(8192)
                file.bufferedReader(Charsets.UTF_8).useLines { lines ->
                    lines.forEachIndexed { i, line -> map[line] = i }
                }
                return TestVocab(map)
            }
        }
    }
}
