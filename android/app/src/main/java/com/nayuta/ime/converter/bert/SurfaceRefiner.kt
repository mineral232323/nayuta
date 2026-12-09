package com.nayuta.ime.converter.bert

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.FileNotFoundException
import java.nio.LongBuffer

/**
 * 1 文分の Refiner 入力を詰めたもの（`B=1` 固定）。
 *
 * [inputIds] / [attentionMask] は `[1, seqLen]`、[starts] / [ends] は `[1, spanCount]`、
 * [candIds] / [candMask] は `[1, spanCount, maxCandidates, maxCandLen]`。
 *
 * Android の `Context` を触らない純 Kotlin なので、JVM 単体テストからも直接組める。
 */
internal class EncodedRefinerInput(
    val inputIds: LongArray,
    val attentionMask: LongArray,
    val starts: LongArray,
    val ends: LongArray,
    val candIds: LongArray,
    val candMask: LongArray,
    val spanCount: Int,
    val seqLen: Int,
    val readIds: LongArray = LongArray(0),
    val readMask: LongArray = LongArray(0),
    val maxReadLen: Int = 0,
)

/** 文境界の終端文字（Python `surface_refiner.SENT_END_CHARS` と同一）。 */
private val SENT_END_CHARS = setOf('。', '．', '.', '！', '!', '？', '?', '…', '\n')

/**
 * 1 文分の Refiner 入力を組み立てる（Phase B/C の右文脈・`midNoSep`・読み埋め込み対応版）。
 *
 * Python `train/surface_refiner.encode_refiner_input` / `encode_span_reads` と 100% 同一の規則:
 * - `midNoSep == false` または文脈が空・文末終端文字のとき `[SEP]` を挟み、文途中は直結する
 * - `rightContext` が空でなければ同様に末尾側へ配置し、最後に `[SEP]` で閉じる
 * - 各文節の読み（[spanReadings]）は先頭 [maxReadLen] トークンを `readIds` / `readMask` へ詰める
 */
internal fun encodeRefinerInput(
    context: String,
    surfaces: List<String>,
    candidates: List<List<String>>,
    maxCtx: Int,
    maxCandidates: Int,
    maxCandLen: Int,
    cls: Long,
    sep: Long,
    unk: Long,
    pad: Long,
    encodeCtx: (String, Int) -> LongArray,
    encodeText: (String) -> LongArray,
    rightContext: String = "",
    maxRightCtx: Int = SurfaceRefiner.DEFAULT_MAX_RIGHT_CTX,
    midNoSep: Boolean = false,
    spanReadings: List<String> = emptyList(),
    maxReadLen: Int = SurfaceRefiner.DEFAULT_MAX_READ_LEN,
    encodeRightCtx: (String, Int) -> LongArray = { rc, lim ->
        if (rc.isEmpty() || lim <= 0) LongArray(0) else encodeText(rc.take(lim))
    },
): EncodedRefinerInput {
    val ctxIds = if (context.isEmpty()) LongArray(0) else encodeCtx(context, maxCtx)

    val seq = ArrayList<Long>(ctxIds.size + 32)
    seq.add(cls)
    for (id in ctxIds) seq.add(id)
    val leftTail = context.trimEnd()
    val leftIsSentEnd = leftTail.isNotEmpty() && leftTail.last() in SENT_END_CHARS
    if (!midNoSep || ctxIds.isEmpty() || leftIsSentEnd) {
        seq.add(sep)
    }

    val spanCount = surfaces.size
    val starts = LongArray(spanCount)
    val ends = LongArray(spanCount)
    for (w in 0 until spanCount) {
        starts[w] = seq.size.toLong()
        val ids = encodeText(surfaces[w])
        if (ids.isEmpty()) {
            // 空表記でも位置を必ず 1 トークン以上確保する（境界プーリングが壊れないように）
            seq.add(unk)
        } else {
            for (id in ids) seq.add(id)
        }
        ends[w] = seq.size.toLong()
    }
    if (rightContext.isNotEmpty()) {
        val rightIds = encodeRightCtx(rightContext, maxRightCtx)
        val rightHead = rightContext.trimStart()
        if (!midNoSep || (rightHead.isNotEmpty() && rightHead.first() in SENT_END_CHARS)) {
            seq.add(sep)
        }
        for (id in rightIds) seq.add(id)
    }
    seq.add(sep)

    val candIds = LongArray(spanCount * maxCandidates * maxCandLen) { pad }
    val candMask = LongArray(candIds.size)
    for (w in 0 until spanCount) {
        val cands = candidates.getOrElse(w) { emptyList() }
        for (j in cands.indices) {
            if (j >= maxCandidates) break
            val ids = encodeText(cands[j])
            if (ids.isEmpty()) continue
            val n = minOf(ids.size, maxCandLen)
            val base = (w * maxCandidates + j) * maxCandLen
            for (t in 0 until n) {
                candIds[base + t] = ids[t]
                candMask[base + t] = 1L
            }
        }
    }

    val readLen = if (maxReadLen > 0) maxReadLen else 0
    val readIds = LongArray(spanCount * readLen)
    val readMask = LongArray(spanCount * readLen)
    if (readLen > 0 && spanReadings.isNotEmpty()) {
        for (w in 0 until minOf(spanCount, spanReadings.size)) {
            val r = spanReadings[w]
            if (r.isEmpty()) continue
            val rIds = encodeText(r)
            val n = minOf(rIds.size, readLen)
            val base = w * readLen
            for (t in 0 until n) {
                readIds[base + t] = rIds[t]
                readMask[base + t] = 1L
            }
        }
    }

    val inputIds = LongArray(seq.size) { seq[it] }
    return EncodedRefinerInput(
        inputIds = inputIds,
        attentionMask = LongArray(seq.size) { 1L },
        starts = starts,
        ends = ends,
        candIds = candIds,
        candMask = candMask,
        spanCount = spanCount,
        seqLen = seq.size,
        readIds = readIds,
        readMask = readMask,
        maxReadLen = readLen,
    )
}

/**
 * 文字語彙（[CharVocab]）向けの従来 API。文脈は末尾 [maxCtx] **文字**で切ってから id 化する。
 *
 * 既存の呼び出し側（単体テストを含む）を壊さないためのオーバーロード。
 */
internal fun encodeRefinerInput(
    context: String,
    surfaces: List<String>,
    candidates: List<List<String>>,
    maxCtx: Int,
    maxCandidates: Int,
    maxCandLen: Int,
    cls: Long,
    sep: Long,
    unk: Long,
    pad: Long,
    encodeText: (String) -> LongArray,
): EncodedRefinerInput = encodeRefinerInput(
    context = context,
    surfaces = surfaces,
    candidates = candidates,
    maxCtx = maxCtx,
    maxCandidates = maxCandidates,
    maxCandLen = maxCandLen,
    cls = cls,
    sep = sep,
    unk = unk,
    pad = pad,
    encodeCtx = { ctx, limit -> if (ctx.isEmpty()) LongArray(0) else encodeText(ctx.takeLast(limit)) },
    encodeText = encodeText,
)

/** Refiner が使う語彙の最小契約（文字語彙とサブワード語彙を同じ扱いにする）。 */
internal interface RefinerVocabLike {
    /** 文頭トークン。 */
    val cls: Long

    /** 文末トークン。 */
    val sep: Long

    /** パディング。 */
    val pad: Long

    /** 未知語。 */
    val unk: Long

    /** 表記をそのまま id 列にする（特殊トークンは付けない）。 */
    fun encode(text: String): LongArray

    /** 文脈の末尾を [maxCtx] トークン（文字語彙は文字）に切り詰めて id 列にする。 */
    fun encodeCtx(ctx: String, maxCtx: Int): LongArray

    /** 右文脈の先頭を [maxRightCtx] トークン（文字語彙は文字）に切り詰めて id 列にする。 */
    fun encodeRightCtx(rightCtx: String, maxRightCtx: Int): LongArray =
        if (rightCtx.isEmpty() || maxRightCtx <= 0) LongArray(0) else encode(rightCtx.take(maxRightCtx))
}

/** [CharVocab]（1 文字 = 1 id）を [RefinerVocabLike] として扱う。 */
internal class CharRefinerVocab(private val vocab: CharVocab) : RefinerVocabLike {
    override val cls: Long get() = vocab.cls
    override val sep: Long get() = vocab.sep
    override val pad: Long get() = vocab.pad
    override val unk: Long get() = vocab.unk

    override fun encode(text: String): LongArray = vocab.encode(text)

    /** 文字語彙は「末尾 [maxCtx] 文字」で切る（[CharVocab.encode] が 1 文字 1 id のため）。 */
    override fun encodeCtx(ctx: String, maxCtx: Int): LongArray =
        if (ctx.isEmpty()) LongArray(0) else vocab.encode(ctx.takeLast(maxCtx))
}

/** [UnigramVocab]（サブワード）を [RefinerVocabLike] として扱う。 */
internal class SubwordRefinerVocab(private val vocab: UnigramVocab) : RefinerVocabLike {
    override val cls: Long get() = vocab.cls
    override val sep: Long get() = vocab.sep
    override val pad: Long get() = vocab.pad
    override val unk: Long get() = vocab.unk

    override fun encode(text: String): LongArray = vocab.encode(text)

    override fun encodeCtx(ctx: String, maxCtx: Int): LongArray = vocab.encodeContext(ctx, maxCtx)

    override fun encodeRightCtx(rightCtx: String, maxRightCtx: Int): LongArray =
        vocab.encodeRightContext(rightCtx, maxRightCtx)
}

/** バッチ化した 1 回分の Refiner 入力テンソル群。 */
internal class CollatedRefinerBatch(
    val batchSize: Int,
    val maxSeqLen: Int,
    val maxSpans: Int,
    val maxCandidates: Int,
    val maxCandLen: Int,
    val maxReadLen: Int,
    val inputIds: LongArray,
    val attentionMask: LongArray,
    val starts: LongArray,
    val ends: LongArray,
    val candIds: LongArray,
    val candMask: LongArray,
    val readIds: LongArray,
    val readMask: LongArray,
)

/**
 * 複数経路の [EncodedRefinerInput] を Python `collate_samples` と同じ規則でパディング結合する。
 */
internal fun collateRefinerBatch(
    entries: List<EncodedRefinerInput>,
    maxCandidates: Int,
    maxCandLen: Int,
    maxReadLen: Int,
    pad: Long,
): CollatedRefinerBatch {
    val b = entries.size
    val l = (entries.maxOfOrNull { it.seqLen } ?: 1).coerceAtLeast(1)
    val w = (entries.maxOfOrNull { it.spanCount } ?: 1).coerceAtLeast(1)
    val k = maxCandidates
    val s = maxCandLen
    val r = maxReadLen.coerceAtLeast(0)

    val inputIds = LongArray(b * l) { pad }
    val attentionMask = LongArray(b * l)
    val starts = LongArray(b * w)
    val ends = LongArray(b * w)
    val candIds = LongArray(b * w * k * s) { pad }
    val candMask = LongArray(b * w * k * s)
    val readIds = LongArray(b * w * r)
    val readMask = LongArray(b * w * r)

    for (bi in 0 until b) {
        val e = entries[bi]
        e.inputIds.copyInto(inputIds, bi * l, 0, minOf(l, e.inputIds.size))
        e.attentionMask.copyInto(attentionMask, bi * l, 0, minOf(l, e.attentionMask.size))
        val wc = minOf(w, e.spanCount)
        e.starts.copyInto(starts, bi * w, 0, wc)
        e.ends.copyInto(ends, bi * w, 0, wc)
        val candStride = k * s
        if (wc > 0 && e.candIds.isNotEmpty()) {
            val nCand = minOf(wc * candStride, e.candIds.size)
            e.candIds.copyInto(candIds, bi * w * candStride, 0, nCand)
            e.candMask.copyInto(candMask, bi * w * candStride, 0, nCand)
        }
        if (r > 0 && wc > 0 && e.readIds.isNotEmpty() && e.maxReadLen > 0) {
            val copyR = minOf(r, e.maxReadLen)
            for (wi in 0 until wc) {
                val srcBase = wi * e.maxReadLen
                val dstBase = (bi * w + wi) * r
                if (srcBase + copyR <= e.readIds.size) {
                    e.readIds.copyInto(readIds, dstBase, srcBase, srcBase + copyR)
                    e.readMask.copyInto(readMask, dstBase, srcBase, srcBase + copyR)
                }
            }
        }
    }

    return CollatedRefinerBatch(
        batchSize = b,
        maxSeqLen = l,
        maxSpans = w,
        maxCandidates = k,
        maxCandLen = s,
        maxReadLen = r,
        inputIds = inputIds,
        attentionMask = attentionMask,
        starts = starts,
        ends = ends,
        candIds = candIds,
        candMask = candMask,
        readIds = readIds,
        readMask = readMask,
    )
}

/** 複数経路バッチ推論用の 1 経路分の入力リクエスト。 */
class RefinerPathRequest(
    val surfaces: List<String>,
    val spanReadings: List<String>,
    val candidates: List<List<String>>,
)

/** Refiner の出力。`p_err(w)`、候補ロジット、経路ロジット、および生の `err_logits`（Phase C）。 */
class RefinerOutput(
    /** 各文節の誤変換確率（`sigmoid(err_logits)`、`0..1`）。 */
    val errProbs: FloatArray,
    /** 各文節の候補ロジット（長さ `K`）。無効候補はモデル側で潰れていないので呼び出し側で有効判定する。 */
    val candLogits: Array<FloatArray>,
    /** 経路全体の妥当性ロジット（Phase C `path_head`。未搭載時は `0f`）。 */
    val pathLogit: Float = 0f,
    /** 生の誤りロジット `err_logits`（`fusePathScore` で高精度に `logSigmoid(-err)` を取る用）。 */
    val errLogits: FloatArray = FloatArray(errProbs.size),
)

/**
 * 2 段目: 非自己回帰 `B=1` 表記 Refiner（Phase 2）の端末推論。
 *
 * 1 段目（または Phase 1）が採用した**表記文**をそのまま 1 回の `B=1` forward に通し、
 * 「どの文節が誤変換か」と「各文節の辞書候補の相対スコア」を同時に得る。
 * 実装は設計書 [docs/surface-refiner.md] §2.4 の入出力契約、および
 * `train/surface_refiner.py` のエンコード規則と 100% 一致させる。
 *
 * 語彙は ONNX メタデータ `vocab_type` で切り替わる（[VOCAB_TYPE_CHAR] = [CharVocab] /
 * [VOCAB_TYPE_SUBWORD] = [UnigramVocab]）。入力の組み立ては共通で、文脈の切り詰め方
 * （文字数 / トークン数）だけが語彙側の [RefinerVocabLike.encodeCtx] で変わる。
 *
 * モデルアセット（`assets/model/surface_refiner.onnx`）が未配置の環境では
 * [loadOrNull] が `null` を返し、1 段目のみで安全に動作する。
 */
class SurfaceRefiner private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val vocab: RefinerVocabLike,
    /** 語彙の種類（メタデータ `vocab_type`。`"char"` か `"subword"`）。 */
    val vocabType: String,
    /** 候補ロジットの統合重み（ONNX メタデータ `gamma_cand`。未設定時は [DEFAULT_GAMMA_CAND]）。 */
    val gammaCand: Float,
    /** 入力に含める直前文脈の最大文字数（メタデータ `max_ctx`）。 */
    val maxCtx: Int,
    /** 1 文節あたりの候補数（メタデータ `k`）。 */
    val maxCandidates: Int,
    /** 候補表記の最大文字数（メタデータ `cand_len`）。 */
    val maxCandLen: Int,
    /** 読み埋め込み（`read_ids` / `read_mask`）を入力に要求するモデルか（Phase B）。 */
    val hasReadingEmb: Boolean = false,
    /** 読み埋め込みの最大トークン長（メタデータ `max_read_len`）。 */
    val maxReadLen: Int = DEFAULT_MAX_READ_LEN,
    /** 文途中の左/右文脈で `[SEP]` を省くか（メタデータ `mid_no_sep`）。 */
    val midNoSep: Boolean = false,
    /** 右文脈の最大トークン長（メタデータ `max_right_ctx`）。 */
    val maxRightCtx: Int = DEFAULT_MAX_RIGHT_CTX,
    /** 経路妥当性ヘッド（`path_logits` 出力）を持つモデルか（Phase C）。 */
    val hasPathHead: Boolean = false,
    /** 経路融合スコア重み `(w_cost, w_head, w_err, w_cand)`（Phase C）。 */
    val pathWCost: Float = DEFAULT_PATH_W_COST,
    val pathWHead: Float = DEFAULT_PATH_W_HEAD,
    val pathWErr: Float = DEFAULT_PATH_W_ERR,
    val pathWCand: Float = DEFAULT_PATH_W_CAND,
) {

    /**
     * [context]（確定済み文脈）と [surfaces]（採用表記の文節列）、
     * [candidates]（各文節の辞書候補列）で 1 回だけ `B=1` 推論する。
     *
     * @return [RefinerOutput]。`surfaces` が空なら空の出力を返す。
     */
    fun refine(
        context: String,
        surfaces: List<String>,
        candidates: List<List<String>>,
    ): RefinerOutput {
        if (surfaces.isEmpty()) return RefinerOutput(FloatArray(0), emptyArray())
        return refineBatch(
            context = context,
            rightContext = "",
            paths = listOf(RefinerPathRequest(surfaces, emptyList(), candidates)),
        ).first()
    }

    /**
     * 複数経路（`B = paths.size`）を 1 回の forward でまとめて推論する（Phase C）。
     * 1 経路だけのときも共通の契約で動き、`hasReadingEmb` / `hasPathHead` の有無に
     * 応じて入出力テンソルを自動で切り替える。
     */
    fun refineBatch(
        context: String,
        rightContext: String,
        paths: List<RefinerPathRequest>,
    ): List<RefinerOutput> {
        if (paths.isEmpty()) return emptyList()
        if (paths.all { it.surfaces.isEmpty() }) {
            return paths.map { RefinerOutput(FloatArray(0), emptyArray(), 0f) }
        }

        val readLen = if (hasReadingEmb) maxReadLen else 0
        val encoded = paths.map { req ->
            encodeRefinerInput(
                context = context,
                surfaces = req.surfaces,
                candidates = req.candidates,
                maxCtx = maxCtx,
                maxCandidates = maxCandidates,
                maxCandLen = maxCandLen,
                cls = vocab.cls,
                sep = vocab.sep,
                unk = vocab.unk,
                pad = vocab.pad,
                encodeCtx = vocab::encodeCtx,
                encodeText = vocab::encode,
                rightContext = rightContext,
                maxRightCtx = maxRightCtx,
                midNoSep = midNoSep,
                spanReadings = if (hasReadingEmb) req.spanReadings else emptyList(),
                maxReadLen = readLen,
                encodeRightCtx = vocab::encodeRightCtx,
            )
        }
        val batch = collateRefinerBatch(
            entries = encoded,
            maxCandidates = maxCandidates,
            maxCandLen = maxCandLen,
            maxReadLen = readLen,
            pad = vocab.pad,
        )

        val bLong = batch.batchSize.toLong()
        val seqShape = longArrayOf(bLong, batch.maxSeqLen.toLong())
        val spanShape = longArrayOf(bLong, batch.maxSpans.toLong())
        val candShape = longArrayOf(bLong, batch.maxSpans.toLong(), maxCandidates.toLong(), maxCandLen.toLong())

        val idsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.inputIds), seqShape)
        val maskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.attentionMask), seqShape)
        val startsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.starts), spanShape)
        val endsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.ends), spanShape)
        val candIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.candIds), candShape)
        val candMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.candMask), candShape)
        val inputs = HashMap<String, OnnxTensor>(8)
        inputs["input_ids"] = idsTensor
        inputs["attention_mask"] = maskTensor
        inputs["starts"] = startsTensor
        inputs["ends"] = endsTensor
        inputs["cand_ids"] = candIdsTensor
        inputs["cand_mask"] = candMaskTensor

        var readIdsTensor: OnnxTensor? = null
        var readMaskTensor: OnnxTensor? = null
        if (hasReadingEmb) {
            val readShape = longArrayOf(bLong, batch.maxSpans.toLong(), batch.maxReadLen.toLong())
            readIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.readIds), readShape)
            readMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(batch.readMask), readShape)
            inputs["read_ids"] = readIdsTensor
            inputs["read_mask"] = readMaskTensor
        }

        val reqOutputs = if (hasPathHead) {
            setOf("err_logits", "cand_logits", "path_logits")
        } else {
            setOf("err_logits", "cand_logits")
        }

        try {
            session.run(inputs, reqOutputs).use { out ->
                val rawErr = out.get("err_logits").get().value
                val rawCand = out.get("cand_logits").get().value
                val pathLogits = if (hasPathHead) {
                    val opt = out.get("path_logits")
                    if (opt.isPresent) flattenPathLogits(opt.get().value, batch.batchSize) else FloatArray(batch.batchSize)
                } else {
                    FloatArray(batch.batchSize)
                }
                return paths.indices.map { bi ->
                    val spanCount = encoded[bi].spanCount
                    val errRow = flattenErrLogitsAt(rawErr, bi, batch.batchSize, batch.maxSpans, spanCount)
                    val candRow = flattenCandLogitsAt(rawCand, bi, batch.maxSpans, spanCount, maxCandidates)
                    val probs = FloatArray(spanCount) { sigmoid(errRow[it]) }
                    RefinerOutput(probs, candRow, pathLogits.getOrElse(bi) { 0f }, errRow)
                }
            }
        } finally {
            idsTensor.close()
            maskTensor.close()
            startsTensor.close()
            endsTensor.close()
            candIdsTensor.close()
            candMaskTensor.close()
            readIdsTensor?.close()
            readMaskTensor?.close()
        }
    }

    companion object {
        const val ASSET = "model/surface_refiner.onnx"

        /** 文字語彙（[CharVocab]、1 文字 = 1 id）。メタデータ未設定時の既定。 */
        const val VOCAB_TYPE_CHAR = "char"

        /** サブワード語彙（[UnigramVocab]、SentencePiece Unigram）。 */
        const val VOCAB_TYPE_SUBWORD = "subword"

        /** メタデータに `gamma_cand` が無い場合の既定値（学習初期値）。 */
        const val DEFAULT_GAMMA_CAND = 1.0f
        const val DEFAULT_MAX_CTX = 32
        const val DEFAULT_MAX_CANDIDATES = 8
        const val DEFAULT_MAX_CAND_LEN = 12
        const val DEFAULT_MAX_READ_LEN = 16
        const val DEFAULT_MAX_RIGHT_CTX = 16
        const val DEFAULT_PATH_W_COST = 1.0f
        const val DEFAULT_PATH_W_HEAD = 1.0f
        const val DEFAULT_PATH_W_ERR = 0.5f
        const val DEFAULT_PATH_W_CAND = 0.5f

        /**
         * アセットから 2 段目 Refiner を読み込む。モデルが無い／読めないときは `null`。
         */
        fun loadOrNull(context: Context): SurfaceRefiner? {
            val bytes = try {
                context.assets.open(ASSET).use { it.readBytes() }
            } catch (_: FileNotFoundException) {
                Log.d("NayutaSurface", "asset not bundled: $ASSET (stage 2 disabled)")
                return null
            } catch (e: Throwable) {
                Log.e("NayutaSurface", "failed to open $ASSET", e)
                return null
            }

            return try {
                val env = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(2)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val session = env.createSession(bytes, opts)
                val meta = session.metadata?.customMetadata
                val gammaCand = metaFloat(meta, "gamma_cand", DEFAULT_GAMMA_CAND, positiveOnly = true)
                val maxCtx = meta?.get("max_ctx")
                    ?.toIntOrNull()
                    ?.takeIf { it > 0 }
                    ?: DEFAULT_MAX_CTX
                val maxCandidates = meta?.get("k")
                    ?.toIntOrNull()
                    ?.takeIf { it > 0 }
                    ?: DEFAULT_MAX_CANDIDATES
                val maxCandLen = meta?.get("cand_len")
                    ?.toIntOrNull()
                    ?.takeIf { it > 0 }
                    ?: DEFAULT_MAX_CAND_LEN
                val vocabType = meta?.get("vocab_type")?.takeIf { it.isNotBlank() } ?: VOCAB_TYPE_CHAR
                val hasReadingEmb = metaBool(meta, "has_reading_emb") ||
                    ("read_ids" in session.inputNames && "read_mask" in session.inputNames)
                val maxReadLen = meta?.get("max_read_len")
                    ?.toIntOrNull()
                    ?.takeIf { it > 0 }
                    ?: DEFAULT_MAX_READ_LEN
                val midNoSep = metaBool(meta, "mid_no_sep")
                val maxRightCtx = meta?.get("max_right_ctx")
                    ?.toIntOrNull()
                    ?.takeIf { it > 0 }
                    ?: DEFAULT_MAX_RIGHT_CTX
                val hasPathHead = metaBool(meta, "has_path_head") ||
                    ("path_logits" in session.outputNames)
                val pathWCost = metaFloat(meta, "path_w_cost", DEFAULT_PATH_W_COST)
                val pathWHead = metaFloat(meta, "path_w_head", DEFAULT_PATH_W_HEAD)
                val pathWErr = metaFloat(meta, "path_w_err", DEFAULT_PATH_W_ERR)
                val pathWCand = metaFloat(meta, "path_w_cand", DEFAULT_PATH_W_CAND)
                val vocab = loadVocab(context, vocabType, meta)
                Log.d(
                    "NayutaSurface",
                    "loaded $ASSET (${bytes.size} bytes, vocab_type=$vocabType, gamma_cand=$gammaCand, " +
                        "max_ctx=$maxCtx, k=$maxCandidates, cand_len=$maxCandLen, readEmb=$hasReadingEmb, " +
                        "midNoSep=$midNoSep, maxRight=$maxRightCtx, pathHead=$hasPathHead)",
                )
                SurfaceRefiner(
                    env = env,
                    session = session,
                    vocab = vocab,
                    vocabType = vocabType,
                    gammaCand = gammaCand,
                    maxCtx = maxCtx,
                    maxCandidates = maxCandidates,
                    maxCandLen = maxCandLen,
                    hasReadingEmb = hasReadingEmb,
                    maxReadLen = maxReadLen,
                    midNoSep = midNoSep,
                    maxRightCtx = maxRightCtx,
                    hasPathHead = hasPathHead,
                    pathWCost = pathWCost,
                    pathWHead = pathWHead,
                    pathWErr = pathWErr,
                    pathWCand = pathWCand,
                )
            } catch (e: Throwable) {
                Log.e("NayutaSurface", "failed to create ONNX session", e)
                null
            }
        }

        private fun metaBool(meta: Map<String, String>?, key: String): Boolean =
            meta?.get(key)?.trim() == "1"

        private fun metaFloat(
            meta: Map<String, String>?,
            key: String,
            fallback: Float,
            positiveOnly: Boolean = false,
        ): Float = meta?.get(key)
            ?.toFloatOrNull()
            ?.takeIf { it.isFinite() && (!positiveOnly || it > 0f) }
            ?: fallback

        /**
         * メタデータ `vocab_type` に応じて語彙を読む。
         *
         * `"subword"` なら [UnigramVocab]（サブワード）、それ以外（`"char"` / 未設定）は
         * 従来の [CharVocab]。特殊トークン ID はメタデータの `cls_id` などの値を優先し、
         * 無い場合だけ語彙ファイル側の値を使う。
         */
        private fun loadVocab(
            context: Context,
            vocabType: String,
            meta: Map<String, String>?,
        ): RefinerVocabLike {
            if (vocabType != VOCAB_TYPE_SUBWORD) return CharRefinerVocab(CharVocab.get(context))
            val unigram = UnigramVocab.get(context)
            return SubwordRefinerVocab(
                unigram.withSpecialTokens(
                    cls = metaId(meta, "cls_id", unigram.cls),
                    sep = metaId(meta, "sep_id", unigram.sep),
                    pad = metaId(meta, "pad_id", unigram.pad),
                    mask = metaId(meta, "mask_id", unigram.mask),
                    unk = metaId(meta, "unk_id", unigram.unk),
                ),
            )
        }

        /** メタデータの特殊トークン ID（未設定・不正なら [fallback]）。 */
        private fun metaId(meta: Map<String, String>?, key: String, fallback: Long): Long =
            meta?.get(key)?.toLongOrNull()?.takeIf { it >= 0 } ?: fallback
    }
}

/** `sigmoid`。`err_logits` → `p_err`。 */
private fun sigmoid(x: Float): Float = 1f / (1f + Math.exp(-x.toDouble()).toFloat())

/**
 * `err_logits` の指定バッチ行 [batchIdx] を長さ [spans] の `FloatArray` として取り出す。
 */
private fun flattenErrLogitsAt(
    raw: Any?,
    batchIdx: Int,
    batchSize: Int,
    maxSpans: Int,
    spans: Int,
): FloatArray {
    val out = FloatArray(spans)
    when (raw) {
        is FloatArray -> {
            val offset = if (raw.size >= batchSize * maxSpans) batchIdx * maxSpans else 0
            for (w in 0 until spans) {
                if (offset + w < raw.size) out[w] = raw[offset + w]
            }
        }
        is Array<*> -> {
            val rows = raw.getOrNull(batchIdx) ?: return out
            when (rows) {
                // [batch, spans]
                is FloatArray -> rows.copyInto(out, 0, 0, minOf(spans, rows.size))
                // [batch, spans, 1]
                is Array<*> -> for (w in 0 until minOf(spans, rows.size)) {
                    out[w] = (rows[w] as? FloatArray)?.firstOrNull() ?: 0f
                }
                else -> Unit
            }
        }
        else -> Unit
    }
    return out
}

/**
 * `cand_logits` の指定バッチ行 [batchIdx] を `[spans][K]` として取り出す。
 */
private fun flattenCandLogitsAt(
    raw: Any?,
    batchIdx: Int,
    maxSpans: Int,
    spans: Int,
    k: Int,
): Array<FloatArray> {
    val out = Array(spans) { FloatArray(k) }
    when (raw) {
        is FloatArray -> {
            val baseOffset = batchIdx * maxSpans * k
            for (w in 0 until spans) {
                for (j in 0 until k) {
                    val idx = baseOffset + w * k + j
                    if (idx < raw.size) out[w][j] = raw[idx]
                }
            }
        }
        is Array<*> -> {
            val first = raw.getOrNull(batchIdx) ?: return out
            when (first) {
                // [batch, spans, K]（3 次元）
                is Array<*> -> {
                    for (w in 0 until minOf(spans, first.size)) {
                        val row = first[w]
                        if (row is FloatArray) {
                            row.copyInto(out[w], 0, 0, minOf(k, row.size))
                        } else if (row is Array<*>) {
                            for (j in 0 until minOf(k, row.size)) {
                                out[w][j] = (row[j] as? Float) ?: 0f
                            }
                        }
                    }
                }
                // [batch == 1 時に spans, K が畳まれた場合] or flat per-batch
                is FloatArray -> {
                    for (w in 0 until spans) {
                        val base = w * k
                        for (j in 0 until k) if (base + j < first.size) out[w][j] = first[base + j]
                    }
                }
                else -> Unit
            }
        }
        else -> Unit
    }
    return out
}

/** `path_logits`（`(B,)` / `(B, 1)`）を長さ [batchSize] の `FloatArray` に均す。 */
private fun flattenPathLogits(raw: Any?, batchSize: Int): FloatArray {
    val out = FloatArray(batchSize)
    when (raw) {
        is FloatArray -> raw.copyInto(out, 0, 0, minOf(batchSize, raw.size))
        is Array<*> -> {
            for (b in 0 until minOf(batchSize, raw.size)) {
                val item = raw[b]
                out[b] = when (item) {
                    is Float -> item
                    is FloatArray -> item.firstOrNull() ?: 0f
                    is Array<*> -> (item.firstOrNull() as? Float) ?: 0f
                    else -> 0f
                }
            }
        }
        else -> Unit
    }
    return out
}
