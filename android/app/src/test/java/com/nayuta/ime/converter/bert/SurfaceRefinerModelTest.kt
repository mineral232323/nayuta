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
 * 実際の `assets/model/surface_refiner.onnx`（Phase 2 `pretrained-2l` int8）を
 * ONNX Runtime の JVM セッションで読み込み、メタデータ・入力契約・実推論を検証する。
 *
 * Robolectric も Android `Context` も使わない。アセットが配置されていない環境では
 * [assumeTrue] でスキップするので、アセットを同梱しない CI でもビルドを落とさない。
 */
class SurfaceRefinerModelTest {

    companion object {
        /** 採用モデルの学習設定（`train/export_refiner_onnx.py` が埋め込むメタデータ）。 */
        private const val EXPECTED_MAX_CTX = 32
        private const val EXPECTED_K = 8
        private const val EXPECTED_CAND_LEN = 12

        private lateinit var env: OrtEnvironment
        private lateinit var session: OrtSession
        private lateinit var vocab: RefinerVocabLike
        private var hasReadingEmb = false
        private var maxReadLen = SurfaceRefiner.DEFAULT_MAX_READ_LEN
        private var midNoSep = false
        private var maxRightCtx = SurfaceRefiner.DEFAULT_MAX_RIGHT_CTX
        private var hasPathHead = false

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
            val model = findAsset("surface_refiner.onnx")
            assumeTrue(
                "surface_refiner.onnx が無いためスキップ（scripts/android/fetch_assets.sh で取得）",
                model != null,
            )
            env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(1)
            }
            session = env.createSession(model!!.readBytes(), opts)
            val meta = session.metadata.customMetadata
            vocab = loadVocab(meta)
            hasReadingEmb = meta["has_reading_emb"]?.trim() == "1" ||
                ("read_ids" in session.inputNames && "read_mask" in session.inputNames)
            maxReadLen = meta["max_read_len"]?.toIntOrNull()?.takeIf { it > 0 }
                ?: SurfaceRefiner.DEFAULT_MAX_READ_LEN
            midNoSep = meta["mid_no_sep"]?.trim() == "1"
            maxRightCtx = meta["max_right_ctx"]?.toIntOrNull()?.takeIf { it > 0 }
                ?: SurfaceRefiner.DEFAULT_MAX_RIGHT_CTX
            hasPathHead = meta["has_path_head"]?.trim() == "1" ||
                ("path_logits" in session.outputNames)
        }

        /**
         * メタデータ `vocab_type` に応じた語彙を読む（本番 [SurfaceRefiner.loadOrNull] と同じ規則）。
         *
         * - `"subword"`: `unigram_vocab.tsv` から [UnigramVocab] を作り、`cls_id` などを上書き
         * - それ以外: `vocab.txt` から文字語彙を作る
         */
        private fun loadVocab(meta: Map<String, String>): RefinerVocabLike {
            fun metaId(key: String, fallback: Long): Long =
                meta[key]?.toLongOrNull()?.takeIf { it >= 0 } ?: fallback

            if (meta["vocab_type"] == SurfaceRefiner.VOCAB_TYPE_SUBWORD) {
                val file = findAsset("unigram_vocab.tsv")
                assumeTrue("unigram_vocab.tsv が無いためスキップ", file != null)
                val unigram = UnigramVocab.fromLines(file!!.readLines(Charsets.UTF_8).asSequence())
                return SubwordRefinerVocab(
                    unigram.withSpecialTokens(
                        cls = metaId("cls_id", unigram.cls),
                        sep = metaId("sep_id", unigram.sep),
                        pad = metaId("pad_id", unigram.pad),
                        mask = metaId("mask_id", unigram.mask),
                        unk = metaId("unk_id", unigram.unk),
                    ),
                )
            }
            val file = findAsset("vocab.txt")
            assumeTrue("vocab.txt が無いためスキップ", file != null)
            return TestCharVocab.load(file!!)
        }

        @AfterClass
        @JvmStatic
        fun tearDown() {
            if (this::session.isInitialized) session.close()
        }
    }

    /**
     * `B=1` で 1 回推論し、`p_err` と候補ロジットを返す。
     *
     * 入力は本番と同じ [encodeRefinerInput] で組む。
     */
    private fun runRefiner(
        context: String,
        surfaces: List<String>,
        candidates: List<List<String>>,
        maxCtx: Int = EXPECTED_MAX_CTX,
        spanReadings: List<String> = emptyList(),
        rightContext: String = "",
    ): Pair<FloatArray, Array<FloatArray>> {
        val readLen = if (hasReadingEmb) maxReadLen else 0
        val enc = encodeRefinerInput(
            context = context,
            surfaces = surfaces,
            candidates = candidates,
            maxCtx = maxCtx,
            maxCandidates = EXPECTED_K,
            maxCandLen = EXPECTED_CAND_LEN,
            cls = vocab.cls,
            sep = vocab.sep,
            unk = vocab.unk,
            pad = vocab.pad,
            encodeCtx = vocab::encodeCtx,
            encodeText = vocab::encode,
            rightContext = rightContext,
            maxRightCtx = maxRightCtx,
            midNoSep = midNoSep,
            spanReadings = if (hasReadingEmb) spanReadings else emptyList(),
            maxReadLen = readLen,
            encodeRightCtx = vocab::encodeRightCtx,
        )
        val seqShape = longArrayOf(1L, enc.seqLen.toLong())
        val spanShape = longArrayOf(1L, enc.spanCount.toLong())
        val candShape = longArrayOf(1L, enc.spanCount.toLong(), EXPECTED_K.toLong(), EXPECTED_CAND_LEN.toLong())

        val ids = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.inputIds), seqShape)
        val mask = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.attentionMask), seqShape)
        val starts = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.starts), spanShape)
        val ends = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.ends), spanShape)
        val candIds = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.candIds), candShape)
        val candMask = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.candMask), candShape)
        val inputs = HashMap<String, OnnxTensor>(8)
        inputs["input_ids"] = ids
        inputs["attention_mask"] = mask
        inputs["starts"] = starts
        inputs["ends"] = ends
        inputs["cand_ids"] = candIds
        inputs["cand_mask"] = candMask
        var readIds: OnnxTensor? = null
        var readMask: OnnxTensor? = null
        if (hasReadingEmb) {
            val readShape = longArrayOf(1L, enc.spanCount.toLong(), readLen.toLong())
            readIds = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.readIds), readShape)
            readMask = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.readMask), readShape)
            inputs["read_ids"] = readIds
            inputs["read_mask"] = readMask
        }
        val reqOut = if (hasPathHead) {
            setOf("err_logits", "cand_logits", "path_logits")
        } else {
            setOf("err_logits", "cand_logits")
        }
        try {
            session.run(inputs, reqOut).use { out ->
                val err = (out.get("err_logits").get() as OnnxTensor).floatBuffer
                val cand = (out.get("cand_logits").get() as OnnxTensor).floatBuffer
                assertEquals("err_logits の要素数は文節数と一致する", enc.spanCount, err.limit())
                assertEquals(
                    "cand_logits の要素数は 文節数 × K と一致する",
                    enc.spanCount * EXPECTED_K,
                    cand.limit(),
                )
                if (hasPathHead) {
                    val pathBuf = (out.get("path_logits").get() as OnnxTensor).floatBuffer
                    assertEquals("path_logits はバッチ数 B=1", 1, pathBuf.limit())
                    assertTrue("path_logits が有限値でない", pathBuf.get(0).isFinite())
                }
                val errLogits = FloatArray(enc.spanCount) { err.get(it) }
                val probs = FloatArray(errLogits.size) { sigmoid(errLogits[it]) }
                val logits = Array(enc.spanCount) { w ->
                    FloatArray(EXPECTED_K) { j -> cand.get(w * EXPECTED_K + j) }
                }
                return probs to logits
            }
        } finally {
            ids.close()
            mask.close()
            starts.close()
            ends.close()
            candIds.close()
            candMask.close()
            readIds?.close()
            readMask?.close()
        }
    }

    private fun sigmoid(x: Float): Float = 1f / (1f + Math.exp(-x.toDouble()).toFloat())

    /** ONNX メタデータが Android 側 [SurfaceRefiner] の読み取り契約どおりであること。 */
    @Test
    fun metadataMatchesAndroidContract() {
        val meta = session.metadata.customMetadata
        val vocabType = meta["vocab_type"]
        assertTrue(
            "vocab_type が char / subword 以外: $vocabType",
            vocabType == null || vocabType == SurfaceRefiner.VOCAB_TYPE_CHAR ||
                vocabType == SurfaceRefiner.VOCAB_TYPE_SUBWORD,
        )
        if (vocabType == SurfaceRefiner.VOCAB_TYPE_SUBWORD) {
            // サブワード語彙は特殊トークン ID をメタデータから読む（Android 側の前提）
            for (key in listOf("cls_id", "sep_id", "pad_id", "unk_id", "mask_id")) {
                val id = meta[key]?.toIntOrNull()
                assertTrue("$key が無い/不正: ${meta[key]}", id != null && id >= 0)
            }
        }
        val gamma = meta["gamma_cand"]?.toFloatOrNull()
        assertTrue(
            "gamma_cand が無い/不正: ${meta["gamma_cand"]}",
            gamma != null && gamma.isFinite() && gamma > 0f,
        )
        assertEquals("max_ctx は学習設定と一致する", EXPECTED_MAX_CTX.toString(), meta["max_ctx"])
        assertEquals("k は学習設定と一致する", EXPECTED_K.toString(), meta["k"])
        assertEquals("cand_len は学習設定と一致する", EXPECTED_CAND_LEN.toString(), meta["cand_len"])
    }

    /** 文脈あり・なしの両方で、`p_err` が確率であり候補ロジットが有限であること。 */
    @Test
    fun probabilityAndLogitsAreValidWithAndWithoutContext() {
        val surfaces = listOf("日本語", "の", "変換精度")
        val candidates = listOf(
            listOf("日本語", "二本語"),
            listOf("の"),
            listOf("変換精度", "返還精度", "変換制度"),
        )

        for (context in listOf("", "きょうは")) {
            val (probs, logits) = runRefiner(context, surfaces, candidates)
            assertEquals("文節数と p_err の数が一致する", surfaces.size, probs.size)
            for ((w, p) in probs.withIndex()) {
                assertTrue("p_err[$w]=$p が (0,1) の外", p > 0f && p < 1f)
            }
            assertEquals("cand_logits は文節数分ある", surfaces.size, logits.size)
            for ((w, row) in logits.withIndex()) {
                assertEquals("cand_logits[$w] は K 件", EXPECTED_K, row.size)
                for ((j, v) in row.withIndex()) {
                    assertTrue("cand_logits[$w][$j]=$v が有限値でない", v.isFinite())
                }
            }
            assertTrue(
                "全文節が同じ確率（文脈が入力されていない疑い）",
                probs.distinct().size > 1,
            )
        }
    }

    /** `max_ctx=32` を超える 64 文字の文脈でも末尾 32 文字に切り詰めて推論できること。 */
    @Test
    fun longContextIsTruncatedAndStillRuns() {
        val context = "あ".repeat(64)
        val surfaces = listOf("変換", "の")
        val candidates = listOf(listOf("変換", "返還"), listOf("の"))
        val readLen = if (hasReadingEmb) maxReadLen else 0
        val enc = encodeRefinerInput(
            context = context,
            surfaces = surfaces,
            candidates = candidates,
            maxCtx = EXPECTED_MAX_CTX,
            maxCandidates = EXPECTED_K,
            maxCandLen = EXPECTED_CAND_LEN,
            cls = vocab.cls,
            sep = vocab.sep,
            unk = vocab.unk,
            pad = vocab.pad,
            encodeCtx = vocab::encodeCtx,
            encodeText = vocab::encode,
            midNoSep = midNoSep,
            maxRightCtx = maxRightCtx,
            maxReadLen = readLen,
            encodeRightCtx = vocab::encodeRightCtx,
        )
        // 契約: [CLS](1) + 文脈 id 列 (+ mid_sep) + 全文節の id 列 + [SEP](1)
        val ctxIds = vocab.encodeCtx(context, EXPECTED_MAX_CTX)
        val segLen = surfaces.sumOf { vocab.encode(it).size }
        val midSepCount = if (midNoSep) 0 else 1
        assertEquals(
            "[CLS] + 文脈 (+ [SEP]) + 文節 + [SEP]",
            1 + ctxIds.size + midSepCount + segLen + 1,
            enc.seqLen,
        )
        assertEquals("文節の開始位置", 1 + ctxIds.size + midSepCount, enc.starts[0].toInt())

        val (probs, logits) = runRefiner(context, surfaces, candidates, spanReadings = listOf("へんかん", "の"))
        assertEquals(surfaces.size, probs.size)
        assertTrue(probs.all { it > 0f && it < 1f })
        assertTrue(logits.all { row -> row.all { it.isFinite() } })
    }

    /** Phase C バッチ推論（B=2）で正しい表記の方が `path_logits` が高いこと。 */
    @Test
    fun phaseCBatchScoresCorrectSentenceHigherThanErroneous() {
        assumeTrue("Phase C path_head モデルでないためスキップ", hasPathHead)
        val readLen = if (hasReadingEmb) maxReadLen else 0
        val encGood = encodeRefinerInput(
            context = "",
            surfaces = listOf("民意", "の", "尊重"),
            candidates = listOf(listOf("民意"), listOf("の"), listOf("尊重", "村長")),
            maxCtx = EXPECTED_MAX_CTX,
            maxCandidates = EXPECTED_K,
            maxCandLen = EXPECTED_CAND_LEN,
            cls = vocab.cls,
            sep = vocab.sep,
            unk = vocab.unk,
            pad = vocab.pad,
            encodeCtx = vocab::encodeCtx,
            encodeText = vocab::encode,
            midNoSep = midNoSep,
            maxRightCtx = maxRightCtx,
            spanReadings = listOf("みんい", "の", "そんちょう"),
            maxReadLen = readLen,
            encodeRightCtx = vocab::encodeRightCtx,
        )
        val encBad = encodeRefinerInput(
            context = "",
            surfaces = listOf("民意", "の", "村長"),
            candidates = listOf(listOf("民意"), listOf("の"), listOf("村長", "尊重")),
            maxCtx = EXPECTED_MAX_CTX,
            maxCandidates = EXPECTED_K,
            maxCandLen = EXPECTED_CAND_LEN,
            cls = vocab.cls,
            sep = vocab.sep,
            unk = vocab.unk,
            pad = vocab.pad,
            encodeCtx = vocab::encodeCtx,
            encodeText = vocab::encode,
            midNoSep = midNoSep,
            maxRightCtx = maxRightCtx,
            spanReadings = listOf("みんい", "の", "そんちょう"),
            maxReadLen = readLen,
            encodeRightCtx = vocab::encodeRightCtx,
        )
        val batch = com.nayuta.ime.converter.bert.collateRefinerBatch(
            entries = listOf(encGood, encBad),
            maxCandidates = EXPECTED_K,
            maxCandLen = EXPECTED_CAND_LEN,
            maxReadLen = readLen,
            pad = vocab.pad,
        )
        val b = batch.batchSize.toLong()
        val seqShape = longArrayOf(b, batch.maxSeqLen.toLong())
        val spanShape = longArrayOf(b, batch.maxSpans.toLong())
        val candShape = longArrayOf(b, batch.maxSpans.toLong(), EXPECTED_K.toLong(), EXPECTED_CAND_LEN.toLong())
        val ids = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.inputIds), seqShape)
        val mask = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.attentionMask), seqShape)
        val starts = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.starts), spanShape)
        val ends = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.ends), spanShape)
        val candIds = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.candIds), candShape)
        val candMask = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.candMask), candShape)
        val inputs = HashMap<String, OnnxTensor>(8)
        inputs["input_ids"] = ids
        inputs["attention_mask"] = mask
        inputs["starts"] = starts
        inputs["ends"] = ends
        inputs["cand_ids"] = candIds
        inputs["cand_mask"] = candMask
        var readIds: OnnxTensor? = null
        var readMask: OnnxTensor? = null
        if (hasReadingEmb) {
            val readShape = longArrayOf(b, batch.maxSpans.toLong(), batch.maxReadLen.toLong())
            readIds = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.readIds), readShape)
            readMask = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.readMask), readShape)
            inputs["read_ids"] = readIds
            inputs["read_mask"] = readMask
        }
        try {
            session.run(inputs, setOf("err_logits", "cand_logits", "path_logits")).use { out ->
                val pathBuf = (out.get("path_logits").get() as OnnxTensor).floatBuffer
                assertEquals(2, pathBuf.limit())
                val goodScore = pathBuf.get(0)
                val badScore = pathBuf.get(1)
                assertTrue(
                    "正解経路 ($goodScore) > 誤り経路 ($badScore)",
                    goodScore > badScore,
                )
            }
        } finally {
            ids.close()
            mask.close()
            starts.close()
            ends.close()
            candIds.close()
            candMask.close()
            readIds?.close()
            readMask?.close()
        }
    }

    /**
     * 実際の誤変換文で、誤っている語の `p_err` が助詞より明確に高いこと。
     *
     * `民意の村長` は「民意の」＋誤変換（正解は別の語）という並びで、モデルは
     * 内容語 `村長` を高リスク、助詞 `の` を低リスクと判定する必要がある。
     * Step 2-A の曖昧語フォーカス（ベータ）はこの `p_err` をそのまま使う。
     */
    @Test
    fun erroneousContentWordHasHigherErrorProbabilityThanParticle() {
        val surfaces = listOf("民意", "の", "村長")
        val candidates = listOf(
            listOf("民意"),
            listOf("の"),
            listOf("村長", "村鳥", "村庁"),
        )
        val (probs, _) = runRefiner("", surfaces, candidates)
        assertEquals(surfaces.size, probs.size)

        val particle = probs[1]
        val content = probs[2]
        assertTrue(
            "誤り語 村長 の p_err=$content が助詞 の の p_err=$particle より高い必要がある",
            content > particle + 0.2f,
        )
        assertTrue("誤り語は閾値 0.25 を超える", content >= 0.25f)
        assertTrue("助詞は閾値 0.25 未満", particle < 0.25f)
    }

    /** テスト用の文字語彙（[CharVocab] と同じ規則: 1 文字ずつ NFKC 正規化して引く）。 */
    private class TestCharVocab(private val map: Map<String, Int>) : RefinerVocabLike {
        override val cls: Long = (map["[CLS]"] ?: 0).toLong()
        override val sep: Long = (map["[SEP]"] ?: 0).toLong()
        override val pad: Long = (map["[PAD]"] ?: 0).toLong()
        override val unk: Long = (map["[UNK]"] ?: 0).toLong()
        private val unkId: Int = map["[UNK]"] ?: 0

        override fun encode(text: String): LongArray {
            val out = LongArray(text.length)
            for (i in text.indices) {
                val ch = text[i]
                val n = Normalizer.normalize(ch.toString(), Normalizer.Form.NFKC)
                val key = if (n.length == 1) n else ch.toString()
                out[i] = (map[key] ?: unkId).toLong()
            }
            return out
        }

        /** 文字語彙は末尾 [maxCtx] 文字で切る（[CharVocab] と同じ）。 */
        override fun encodeCtx(ctx: String, maxCtx: Int): LongArray =
            if (ctx.isEmpty()) LongArray(0) else encode(ctx.takeLast(maxCtx))

        companion object {
            fun load(file: File): TestCharVocab {
                val map = HashMap<String, Int>(8192)
                file.bufferedReader(Charsets.UTF_8).useLines { lines ->
                    lines.forEachIndexed { i, line -> map[line] = i }
                }
                return TestCharVocab(map)
            }
        }
    }
}
