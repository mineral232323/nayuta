package com.nayuta.ime.converter.bert

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.io.FileNotFoundException
import java.nio.LongBuffer

/**
 * バッチ入力に詰めた `input_ids` / `attention_mask`（行数・系列長は共通の矩形）。
 *
 * Android の `Context` を触らない純 Kotlin なので、JVM 単体テストからも直接組める。
 */
internal class EncodedSurfaceBatch(
    val inputIds: LongArray,
    val attentionMask: LongArray,
    val batch: Int,
    val seqLen: Int,
)

/**
 * 候補表記列 [surfaces] を 1 回のバッチ入力へエンコードする。
 *
 * 1 行の形式は `[CLS] context(末尾最大 [maxCtx] 文字) [SEP] surface(先頭最大 [maxSurf] 文字) [SEP]`。
 * 系列長は最長行に合わせ、短い行は [pad] で埋めて `attention_mask` を 0 にする。
 *
 * @param encodeText 文字列 → id 列の変換（本番は [CharVocab.encode]）。
 */
internal fun encodeSurfaceBatch(
    context: String,
    surfaces: List<String>,
    maxCtx: Int,
    maxSurf: Int,
    cls: Long,
    sep: Long,
    pad: Long,
    encodeText: (String) -> LongArray,
): EncodedSurfaceBatch {
    val ctxIds = if (context.isEmpty()) LongArray(0) else encodeText(context.takeLast(maxCtx))
    val encoded = ArrayList<LongArray>(surfaces.size)
    var maxLen = 1
    for (surf in surfaces) {
        val surfIds = encodeText(surf.take(maxSurf))
        val seq = LongArray(1 + ctxIds.size + 1 + surfIds.size + 1)
        var p = 0
        seq[p++] = cls
        ctxIds.copyInto(seq, p)
        p += ctxIds.size
        seq[p++] = sep
        surfIds.copyInto(seq, p)
        p += surfIds.size
        seq[p] = sep
        encoded.add(seq)
        if (seq.size > maxLen) maxLen = seq.size
    }

    val batch = encoded.size
    val inputIds = LongArray(batch * maxLen) { pad }
    val attentionMask = LongArray(batch * maxLen)
    for (i in 0 until batch) {
        val seq = encoded[i]
        val base = i * maxLen
        seq.copyInto(inputIds, base)
        for (t in seq.indices) {
            attentionMask[base + t] = 1L
        }
    }
    return EncodedSurfaceBatch(inputIds, attentionMask, batch, maxLen)
}

/**
 * Phase 1: 非自己回帰（1 パス / BERT 系）表記文リランカーの端末推論。
 *
 * 1 段目（単語ラティス + bigram + 読みベース [BertScorer]）が出した上位候補の
 * 「変換済み表記文（漢字列）」を 1 回のバッチ forward で採点し、文全体の自然さスコアを返す。
 *
 * モデルの入出力契約（`train/export_surface_onnx.py` と 100% 一致）:
 * - inputs : `input_ids` `int64[batch, seq]`, `attention_mask` `int64[batch, seq]`
 * - outputs: `scores` `float32[batch]`
 *
 * モデルアセット（`assets/model/surface_reranker.onnx`）が未配置の環境では
 * [loadOrNull] が `null` を返し、1 段目のみで安全に動作する。
 */
class SurfaceReranker private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val vocab: CharVocab,
    /** 学習済みの統合重み（ONNX メタデータから読み取り。未設定時は [DEFAULT_GAMMA]）。 */
    val gamma: Float,
    /**
     * 入力に含める直前文脈の最大文字数（ONNX メタデータ `max_ctx` から読み取り。
     * 未設定時は [DEFAULT_MAX_CTX]）。モデル側の学習設定と必ず一致させる。
     */
    val maxCtx: Int,
) {

    /**
     * 候補表記列 [surfaces] を 1 回のバッチ forward で採点し、自然さスコア配列を返す。
     *
     * 入力形式: `[CLS] context(末尾最大 [maxCtx] 文字) [SEP] surface(先頭最大 [MAX_SURF] 文字) [SEP]`
     */
    fun score(context: String, surfaces: List<String>): FloatArray {
        if (surfaces.isEmpty()) return FloatArray(0)

        val batchIn = encodeSurfaceBatch(
            context = context,
            surfaces = surfaces,
            maxCtx = maxCtx,
            maxSurf = MAX_SURF,
            cls = vocab.cls,
            sep = vocab.sep,
            pad = vocab.pad,
            encodeText = vocab::encode,
        )
        val batch = batchIn.batch
        val inputIds = batchIn.inputIds
        val attentionMask = batchIn.attentionMask

        val shape = longArrayOf(batch.toLong(), batchIn.seqLen.toLong())
        val idsTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), shape)
        val maskTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(attentionMask), shape)
        val inputs = mapOf(
            "input_ids" to idsTensor,
            "attention_mask" to maskTensor,
        )
        try {
            session.run(inputs, setOf("scores")).use { out ->
                val raw = out.get("scores").get().value
                return when (raw) {
                    is FloatArray -> raw.copyOf()
                    is Array<*> -> FloatArray(batch) { i -> (raw[i] as? FloatArray)?.firstOrNull() ?: 0f }
                    else -> FloatArray(batch)
                }
            }
        } finally {
            idsTensor.close()
            maskTensor.close()
        }
    }

    companion object {
        const val ASSET = "model/surface_reranker.onnx"

        /** ONNX メタデータに `max_ctx` が無い場合の既定値（v2 の学習設定と同じ 32）。 */
        const val DEFAULT_MAX_CTX = 32
        const val MAX_SURF = 64
        const val DEFAULT_GAMMA = 1.0f

        /**
         * アセットから 2 段目リランカーを読み込む。モデルが無い／読めないときは `null`。
         */
        fun loadOrNull(context: Context): SurfaceReranker? {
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
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val session = env.createSession(bytes, opts)
                val meta = session.metadata?.customMetadata
                val gamma = meta?.get("gamma")
                    ?.toFloatOrNull()
                    ?.takeIf { it.isFinite() && it > 0f }
                    ?: DEFAULT_GAMMA
                // 文脈長もモデル側の学習設定に合わせる（将来 64 文字モデルに戻しても安全）
                val maxCtx = meta?.get("max_ctx")
                    ?.toIntOrNull()
                    ?.takeIf { it > 0 }
                    ?: DEFAULT_MAX_CTX
                val vocab = CharVocab.get(context)
                Log.d(
                    "NayutaSurface",
                    "loaded $ASSET (${bytes.size} bytes, gamma=$gamma, max_ctx=$maxCtx)",
                )
                SurfaceReranker(env, session, vocab, gamma, maxCtx)
            } catch (e: Throwable) {
                Log.e("NayutaSurface", "failed to create ONNX session", e)
                null
            }
        }
    }
}
