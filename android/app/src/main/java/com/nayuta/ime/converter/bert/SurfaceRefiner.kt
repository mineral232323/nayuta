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
)

/**
 * 1 文分の Refiner 入力を組み立てる。
 *
 * 形式は `train/surface_refiner.encode_refiner_input` / `encode_candidates` と同一:
 * `[CLS] context(末尾最大 [maxCtx]) [SEP] s_0 ... s_{W-1} [SEP]`。
 *
 * - 各文節 `w` の `[starts[w], ends[w])` はトークン単位 1:1 で対応する
 * - 空表記は `[UNK]` 1 トークンに置き換え、必ず `1 <= starts[w] < ends[w] <= seqLen - 1` を保つ
 * - 候補文字は先頭最大 [maxCandLen] トークンだけを詰め、パディングは [pad]・マスク `0`
 *
 * 文脈の切り詰め方は語彙によって変わる（文字語彙は文字数、サブワード語彙は
 * トークン数）ので、[encodeCtx] として差し替えられるようにしてある。
 *
 * @param encodeCtx 文脈文字列と [maxCtx] から id 列を作る変換（サブワード語彙向け）。
 * @param encodeText 表記文字列 → id 列の変換（本番は [CharVocab.encode] / [UnigramVocab.encode]）。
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
): EncodedRefinerInput {
    val ctxIds = if (context.isEmpty()) LongArray(0) else encodeCtx(context, maxCtx)

    val seq = ArrayList<Long>(ctxIds.size + 16)
    seq.add(cls)
    for (id in ctxIds) seq.add(id)
    seq.add(sep)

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
}

/** Refiner の出力。`p_err(w)` と候補ロジット。 */
class RefinerOutput(
    /** 各文節の誤変換確率（`sigmoid(err_logits)`、`0..1`）。 */
    val errProbs: FloatArray,
    /** 各文節の候補ロジット（長さ `K`）。無効候補はモデル側で潰れていないので呼び出し側で有効判定する。 */
    val candLogits: Array<FloatArray>,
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

        val enc = encodeRefinerInput(
            context = context,
            surfaces = surfaces,
            candidates = candidates,
            maxCtx = maxCtx,
            maxCandidates = maxCandidates,
            maxCandLen = maxCandLen,
            cls = vocab.cls,
            sep = vocab.sep,
            unk = vocab.unk,
            pad = vocab.pad,
            encodeCtx = vocab::encodeCtx,
            encodeText = vocab::encode,
        )
        val w = enc.spanCount

        val seqShape = longArrayOf(1L, enc.seqLen.toLong())
        val spanShape = longArrayOf(1L, w.toLong())
        val candShape = longArrayOf(1L, w.toLong(), maxCandidates.toLong(), maxCandLen.toLong())

        val idsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.inputIds), seqShape)
        val maskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.attentionMask), seqShape)
        val startsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.starts), spanShape)
        val endsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.ends), spanShape)
        val candIdsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.candIds), candShape)
        val candMaskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(enc.candMask), candShape)
        val inputs = mapOf(
            "input_ids" to idsTensor,
            "attention_mask" to maskTensor,
            "starts" to startsTensor,
            "ends" to endsTensor,
            "cand_ids" to candIdsTensor,
            "cand_mask" to candMaskTensor,
        )
        try {
            session.run(inputs, setOf("err_logits", "cand_logits")).use { out ->
                val errLogits = flattenErrLogits(out.get("err_logits").get().value, w)
                val candLogits = flattenCandLogits(out.get("cand_logits").get().value, w, maxCandidates)
                val probs = FloatArray(w) { sigmoid(errLogits[it]) }
                return RefinerOutput(probs, candLogits)
            }
        } finally {
            idsTensor.close()
            maskTensor.close()
            startsTensor.close()
            endsTensor.close()
            candIdsTensor.close()
            candMaskTensor.close()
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
                val gammaCand = meta?.get("gamma_cand")
                    ?.toFloatOrNull()
                    ?.takeIf { it.isFinite() && it > 0f }
                    ?: DEFAULT_GAMMA_CAND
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
                val vocab = loadVocab(context, vocabType, meta)
                Log.d(
                    "NayutaSurface",
                    "loaded $ASSET (${bytes.size} bytes, vocab_type=$vocabType, gamma_cand=$gammaCand, " +
                        "max_ctx=$maxCtx, k=$maxCandidates, cand_len=$maxCandLen)",
                )
                SurfaceRefiner(env, session, vocab, vocabType, gammaCand, maxCtx, maxCandidates, maxCandLen)
            } catch (e: Throwable) {
                Log.e("NayutaSurface", "failed to create ONNX session", e)
                null
            }
        }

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
 * `err_logits` の値を長さ [spans] の `FloatArray` に均す。
 *
 * ORT の Java バインディングは形状によって `FloatArray`（1 次元）/ `Array<FloatArray>`
 * （2 次元）/ `Array<Array<FloatArray>>`（3 次元以上）を返すので、すべて受け付ける。
 */
private fun flattenErrLogits(raw: Any?, spans: Int): FloatArray {
    val out = FloatArray(spans)
    when (raw) {
        is FloatArray -> raw.copyInto(out, 0, 0, minOf(spans, raw.size))
        is Array<*> -> {
            val rows = raw.firstOrNull() ?: return out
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
 * `cand_logits` を `[spans][K]` に均す。想定外の形でも長さ `K` の配列を必ず返す。
 */
private fun flattenCandLogits(raw: Any?, spans: Int, k: Int): Array<FloatArray> {
    val out = Array(spans) { FloatArray(k) }
    when (raw) {
        // 全要素が平坦な 1 次元で返る場合
        is FloatArray -> {
            for (w in 0 until spans) {
                for (j in 0 until k) {
                    val i = w * k + j
                    if (i < raw.size) out[w][j] = raw[i]
                }
            }
        }
        is Array<*> -> {
            val first = raw.firstOrNull() ?: return out
            when (first) {
                // [batch, spans, K]（3 次元）: 先頭バッチの spans 行を読む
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
                // [spans, K]（バッチ次元が畳まれた 2 次元）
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
