package com.nayuta.ime.converter.v2

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.FileNotFoundException
import java.nio.LongBuffer

/**
 * 文字レベルの境界・カタカナ予測（`assets/model/boundary_katakana.onnx`）。
 *
 * v2 Stage 1 のデコーダは「どこで文節が切れるか」と「どの文字が外来語（カタカナ）
 * か」を外部入力として受け取る。このクラスは学習済みの ByteGRU 系モデルを
 * ONNX Runtime で 1 回 forward し、その 2 つを確率で返す。
 *
 * 入出力（エクスポート側 `export_android.export_boundary_onnx` と一致）:
 * - inputs : `char_ids` `[B, L]` int64 / `lengths` `[B]` int64
 * - outputs: `boundary_logits` `[B, L+1]` float / `katakana_logits` `[B, L]` float
 *
 * 語彙・ID は ONNX のカスタムメタデータ（`vocab` / `unk_id` / `pad_id` /
 * `has_katakana_head`）から読む。モデルが無い環境では [loadOrNull] が null を
 * 返し、変換側は境界・カタカナ入力なしでそのまま動く。
 */
class BoundaryKatakanaModel private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    /** 文字 → id の語彙（メタデータ `vocab`）。 */
    val vocab: Map<String, Int>,
    /** 未知文字の id（メタデータ `unk_id`）。 */
    val unkId: Int,
    /** パディングの id（メタデータ `pad_id`）。 */
    val padId: Int,
    /** カタカナ補助ヘッドを持つモデルか（メタデータ `has_katakana_head`）。 */
    val hasKatakanaHead: Boolean,
) : V2BoundaryPredictor {

    /** 語彙サイズ（学習済みモデルの文字種数）。 */
    val vocabSize: Int get() = vocab.size

    /**
     * 読みを 1 回 forward し、`(境界確率 [L+1], カタカナ確率 [L]?)` を返す。
     *
     * どちらも sigmoid 済み（`0..1`）。カタカナヘッドが無いモデルでは第 2 要素が
     * null になる。[reading] が空のときは境界 1 件（= 文全体が 1 境界）を返す。
     */
    override fun predict(reading: String): Pair<FloatArray, FloatArray?> {
        val length = reading.length
        if (length == 0) return floatArrayOf(1f) to emptyKatakana()

        val ids = encodeChars(reading, vocab, unkId)
        val idsTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(ids),
            longArrayOf(1L, length.toLong()),
        )
        val lenTensor = OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(longArrayOf(length.toLong())),
            longArrayOf(1L),
        )
        try {
            val inputs = HashMap<String, OnnxTensor>(2)
            inputs["char_ids"] = idsTensor
            inputs["lengths"] = lenTensor
            session.run(inputs, OUTPUT_NAMES).use { out ->
                val boundaryRow = outputRow(out, "boundary_logits")
                    ?: return floatArrayOf(1f) to emptyKatakana()
                val boundary = FloatArray(length + 1) { sigmoid(boundaryRow.getOrElse(it) { 0f }) }
                val katakana = if (!hasKatakanaHead) {
                    null
                } else {
                    val row = outputRow(out, "katakana_logits")
                    FloatArray(length) { sigmoid(row?.getOrNull(it) ?: 0f) }
                }
                return boundary to katakana
            }
        } finally {
            idsTensor.close()
            lenTensor.close()
        }
    }

    /** ONNX セッションを閉じる。 */
    fun close() {
        runCatching { session.close() }
    }

    private fun emptyKatakana(): FloatArray? = if (hasKatakanaHead) FloatArray(0) else null

    companion object {
        /** 同梱するモデルのアセットパス。 */
        const val ASSET = "model/boundary_katakana.onnx"

        /** メタデータ未設定時の未知文字 id。 */
        const val DEFAULT_UNK_ID = 1

        /** メタデータ未設定時のパディング id。 */
        const val DEFAULT_PAD_ID = 0

        private const val TAG = "NayutaV2Boundary"

        private val OUTPUT_NAMES = setOf("boundary_logits", "katakana_logits")

        /** アセットから読み込む。モデルが無い／壊れている場合は null。 */
        fun loadOrNull(context: Context): BoundaryKatakanaModel? {
            val bytes = try {
                context.assets.open(ASSET).use { it.readBytes() }
            } catch (_: FileNotFoundException) {
                V2Log.d(TAG, "アセット未同梱: $ASSET (境界・カタカナ入力なしで動作)")
                return null
            } catch (e: Throwable) {
                V2Log.e(TAG, "$ASSET を開けませんでした", e)
                return null
            }
            return loadOrNull(bytes)
        }

        /**
         * 生の ONNX バイト列から読み込む（テストやアセット差し替え用）。
         * 読み込みに失敗した場合は null。
         */
        fun loadOrNull(bytes: ByteArray): BoundaryKatakanaModel? {
            if (bytes.isEmpty()) return null
            return try {
                val env = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(1)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val session = env.createSession(bytes, opts)
                val meta = session.metadata?.customMetadata
                val vocab = loadVocab(meta?.get("vocab"))
                if (vocab.isEmpty()) {
                    V2Log.e(TAG, "$ASSET の vocab メタデータを読めませんでした")
                    session.close()
                    return null
                }
                val hasKatakanaHead = metaBool(meta, "has_katakana_head") ||
                    ("katakana_logits" in session.outputNames)
                BoundaryKatakanaModel(
                    env = env,
                    session = session,
                    vocab = vocab,
                    unkId = metaId(meta, "unk_id", DEFAULT_UNK_ID),
                    padId = metaId(meta, "pad_id", DEFAULT_PAD_ID),
                    hasKatakanaHead = hasKatakanaHead,
                ).also {
                    V2Log.d(
                        TAG,
                        "loaded $ASSET (${bytes.size} bytes, vocab=${it.vocabSize}, " +
                            "unk=${it.unkId}, pad=${it.padId}, katakanaHead=$hasKatakanaHead)",
                    )
                }
            } catch (e: Throwable) {
                V2Log.e(TAG, "$ASSET のセッションを作れませんでした", e)
                null
            }
        }

        /**
         * ONNX メタデータ `vocab`（`{"<pad>":0,"あ":3,...}`）を `文字 → id` にする。
         *
         * 端末側で `org.json` に依存しないよう、`"キー": 整数` の組だけを拾う
         * 最小限のスキャナで読む（キーはひらがな 1 文字 or 特殊トークン）。
         */
        fun loadVocab(json: String?): Map<String, Int> {
            if (json.isNullOrBlank()) return emptyMap()
            val pair = Regex("\"((?:[^\"\\\\]|\\\\.)+)\"\\s*:\\s*(\\d+)")
            val out = HashMap<String, Int>(1 shl 11)
            for (m in pair.findAll(json)) {
                val key = unescapeJson(m.groupValues[1])
                val id = m.groupValues[2].toIntOrNull() ?: continue
                if (key.isNotEmpty()) out[key] = id
            }
            return out
        }

        /**
         * 読み文字列を id 列にする。語彙に無い文字は [unkId] にする
         * （未知文字を含んでも推論は止めない）。
         */
        fun encodeChars(reading: String, vocab: Map<String, Int>, unkId: Int): LongArray {
            val ids = LongArray(reading.length)
            for (i in reading.indices) {
                ids[i] = (vocab[reading[i].toString()] ?: unkId).toLong()
            }
            return ids
        }

        /** バッチ 1 の出力（`[1, N]`）から先頭行を取り出す。 */
        private fun outputRow(out: OrtSession.Result, name: String): FloatArray? {
            val opt = out.get(name)
            if (!opt.isPresent) return null
            @Suppress("UNCHECKED_CAST")
            val value = opt.get().value as? Array<FloatArray> ?: return null
            return value.firstOrNull()
        }

        private fun sigmoid(x: Float): Float =
            (1.0 / (1.0 + Math.exp(-x.toDouble()))).toFloat()

        private fun metaBool(meta: Map<String, String>?, key: String): Boolean =
            meta?.get(key)?.trim() == "1"

        private fun metaId(meta: Map<String, String>?, key: String, fallback: Int): Int =
            meta?.get(key)?.trim()?.toIntOrNull() ?: fallback

        /** `\uXXXX` などの最小限の JSON アンエスケープ。 */
        private fun unescapeJson(raw: String): String {
            if ('\\' !in raw) return raw
            val sb = StringBuilder(raw.length)
            var i = 0
            while (i < raw.length) {
                val c = raw[i]
                if (c != '\\' || i + 1 >= raw.length) {
                    sb.append(c)
                    i++
                    continue
                }
                when (val esc = raw[i + 1]) {
                    'u' -> {
                        val hex = raw.substring(i + 2, minOf(i + 6, raw.length))
                        hex.toIntOrNull(16)?.let { sb.append(it.toChar()) }
                        i += 6
                    }
                    'n' -> { sb.append('\n'); i += 2 }
                    't' -> { sb.append('\t'); i += 2 }
                    'r' -> { sb.append('\r'); i += 2 }
                    'b' -> { sb.append('\b'); i += 2 }
                    'f' -> { sb.append('\u000C'); i += 2 }
                    else -> { sb.append(esc); i += 2 }
                }
            }
            return sb.toString()
        }
    }
}
