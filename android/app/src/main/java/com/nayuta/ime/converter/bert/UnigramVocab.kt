package com.nayuta.ime.converter.bert

import android.content.Context
import android.util.Log
import java.io.FileNotFoundException

/**
 * ModernBERT-ja の **サブワード（Unigram）語彙**。SentencePiece と同じ Viterbi 分割を行う。
 *
 * 語彙は `assets/model/unigram_vocab.tsv`（`train/export_unigram_vocab.py` が書き出す
 * `<piece>\t<score>` の TSV、行番号 = トークン ID）から読み込む。文字語彙
 * （[CharVocab]: 1 文字 = 1 id）と違い、1 文字が複数トークンになったり、複数文字が
 * 1 トークンになったりする。
 *
 * 分割規則は `tokenizers` の `Unigram` 実装と同一:
 *
 * - 半角スペースは `▁`（U+2581）に置き換える（Metaspace 前処理）
 * - 全 piece の和が最大になる経路を Viterbi で選ぶ（スコアは対数確率の加算）
 * - どの piece も始まらない文字は `minScore - 10.0` の unk として 1 文字ぶん通し、
 *   書き出すときは UTF-8 のバイト列 `<0xXX>` に展開する（byte_fallback）
 *
 * 文字単位ではなく **Unicode コードポイント単位**で走査するので、絵文字などの
 * サロゲートペアも 1 文字として扱う。
 */
class UnigramVocab private constructor(
    /** ノード `i` の子は `[childOff[i], childOff[i + 1])` の区間にある。 */
    private val childOff: IntArray,
    /** 子のラベル（Unicode コードポイント、ノード内で昇順）。 */
    private val childCp: IntArray,
    /** 子のノード番号。 */
    private val childNode: IntArray,
    /** ノードが表す piece のトークン ID（piece の終端でなければ `-1`）。 */
    private val tokenId: IntArray,
    /** ノードが表す piece の対数確率。 */
    private val tokenScore: FloatArray,
    /** UTF-8 のバイト値 -> `<0xXX>` のトークン ID（無ければ `-1`）。 */
    private val byteIds: IntArray,
    /** unk 1 文字に与えるスコア（`minScore - 10.0`）。 */
    private val unkScore: Double,
    /** 語彙に含まれるトークン数（TSV の行数）。 */
    val size: Int,
    /** 文頭トークン（`<s>`）。 */
    val cls: Long,
    /** 文末トークン（`</s>`）。 */
    val sep: Long,
    /** パディング（`<pad>`）。 */
    val pad: Long,
    /** マスク（`<mask>`）。 */
    val mask: Long,
    /** 未知語（`<unk>`）。 */
    val unk: Long,
) {

    /**
     * テキストをサブワード ID 列にする（特殊トークンは付けない、空文字は空配列）。
     *
     * 文字語彙と違い、返る配列の長さは文字数と一致しない。
     */
    fun encode(text: String): LongArray {
        if (text.isEmpty()) return LongArray(0)
        return encodeCodepoints(toCodepoints(text))
    }

    /**
     * 文脈の末尾を **トークン数** で `maxCtx` 個に切り詰めて id 化する。
     *
     * `train/surface_refiner.SubwordRefinerVocab.encode_ctx` と同じ規則:
     * まず文字数で `max(2 * maxCtx, maxCtx)` 文字ぶんに切り、次にトークン数で
     * 末尾 `maxCtx` 個に切り直す（系列長 = CPU 推論コストの上限を固定するため）。
     */
    fun encodeContext(ctx: String, maxCtx: Int): LongArray {
        if (ctx.isEmpty() || maxCtx <= 0) return LongArray(0)
        // 文字（コードポイント）で多めに切ってからトークンで切り直す
        val keep = maxOf(2 * maxCtx, maxCtx)
        val cps = toCodepoints(ctx)
        val tail = if (cps.size > keep) cps.copyOfRange(cps.size - keep, cps.size) else cps
        val ids = encodeCodepoints(tail)
        return if (ids.size > maxCtx) ids.copyOfRange(ids.size - maxCtx, ids.size) else ids
    }

    /**
     * 右文脈の先頭を **トークン数** で [maxRightCtx] 個に切り詰めて id 化する。
     * `train/surface_refiner.encode_right_ctx` と同じ規則。
     */
    fun encodeRightContext(rightCtx: String, maxRightCtx: Int): LongArray {
        if (rightCtx.isEmpty() || maxRightCtx <= 0) return LongArray(0)
        val keep = maxOf(2 * maxRightCtx, maxRightCtx)
        val cps = toCodepoints(rightCtx)
        val head = if (cps.size > keep) cps.copyOf(keep) else cps
        val ids = encodeCodepoints(head)
        return if (ids.size > maxRightCtx) ids.copyOf(maxRightCtx) else ids
    }

    /**
     * 特殊トークン ID を差し替えた複製を返す（ONNX メタデータの値を優先するため）。
     *
     * トライなどの重い配列は共有するので、追加のメモリはほぼ無い。
     */
    fun withSpecialTokens(
        cls: Long = this.cls,
        sep: Long = this.sep,
        pad: Long = this.pad,
        mask: Long = this.mask,
        unk: Long = this.unk,
    ): UnigramVocab = UnigramVocab(
        childOff, childCp, childNode, tokenId, tokenScore, byteIds, unkScore, size, cls, sep, pad, mask, unk,
    )

    /** スペースを `▁` に置き換えてコードポイント列にする。 */
    private fun toCodepoints(text: String): IntArray {
        val out = IntArray(text.codePointCount(0, text.length))
        var k = 0
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            out[k++] = if (cp == ' '.code) METASPACE else cp
            i += Character.charCount(cp)
        }
        return out
    }

    /** SentencePiece Unigram の Viterbi 分割（[encode] / [encodeContext] の共通本体）。 */
    private fun encodeCodepoints(cps: IntArray): LongArray {
        val n = cps.size
        if (n == 0) return LongArray(0)

        val best = DoubleArray(n + 1) { NEG_INF }
        val back = IntArray(n + 1) { -1 }
        val bestId = IntArray(n + 1) { -1 }
        best[0] = 0.0
        for (i in 0 until n) {
            if (best[i] == NEG_INF) continue
            var node = 0
            var matched = false
            for (j in i until n) {
                node = childAt(node, cps[j])
                if (node < 0) break
                val id = tokenId[node]
                if (id < 0) continue
                matched = true
                val score = best[i] + tokenScore[node]
                if (score > best[j + 1]) {
                    best[j + 1] = score
                    back[j + 1] = i
                    bestId[j + 1] = id
                }
            }
            if (!matched) {
                // どの piece も始まらない 1 文字は unk として必ず通す
                val score = best[i] + unkScore
                if (score > best[i + 1]) {
                    best[i + 1] = score
                    back[i + 1] = i
                    bestId[i + 1] = -1
                }
            }
        }

        // 後退（末尾から積むので、最後に順序を反転する）
        val chunks = ArrayList<LongArray>(n)
        var pos = n
        while (pos > 0) {
            val start = back[pos]
            if (start < 0) break
            val id = bestId[pos]
            chunks.add(if (id >= 0) longArrayOf(id.toLong()) else byteChunk(cps[start]))
            pos = start
        }
        var total = 0
        for (c in chunks) total += c.size
        val out = LongArray(total)
        var at = 0
        for (k in chunks.indices.reversed()) {
            val c = chunks[k]
            for (v in c) out[at++] = v
        }
        return out
    }

    /** 未知の 1 コードポイントを `<0xXX>` の並びにする（byte_fallback）。 */
    private fun byteChunk(cp: Int): LongArray {
        val bytes = ByteArray(4)
        val count = encodeUtf8(cp, bytes)
        val out = LongArray(count)
        for (i in 0 until count) {
            val id = byteIds[bytes[i].toInt() and 0xFF]
            out[i] = if (id >= 0) id.toLong() else unk
        }
        return out
    }

    /** ノード [node] から codepoint [cp] で辿れる子ノード番号（無ければ `-1`）。 */
    private fun childAt(node: Int, cp: Int): Int {
        var lo = childOff[node]
        var hi = childOff[node + 1] - 1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            val c = childCp[mid]
            when {
                c < cp -> lo = mid + 1
                c > cp -> hi = mid - 1
                else -> return childNode[mid]
            }
        }
        return -1
    }

    companion object {
        private const val ASSET = "model/unigram_vocab.tsv"

        /** 前処理でスペースを置き換える `▁`（Metaspace）。 */
        private const val METASPACE = 0x2581

        /** unk に与えるペナルティ（`minScore - 10.0`）。SentencePiece と同じ。 */
        private const val UNK_PENALTY = 10.0

        private const val NEG_INF = Double.NEGATIVE_INFINITY

        /** 語彙から拾う特殊トークン（見つからなければ既定 ID を使う）。 */
        private val SPECIAL_NAMES = setOf("<s>", "</s>", "<pad>", "<mask>", "<unk>")

        @Volatile
        private var cached: UnigramVocab? = null

        /** 端末のアセットから読み込む（プロセス内で 1 度だけ読む）。 */
        fun get(context: Context): UnigramVocab =
            cached ?: synchronized(this) {
                cached ?: load(context).also { cached = it }
            }

        /**
         * アセットから読み込む。アセット未同梱の環境では例外を投げるので、
         * 呼び出し側（[SurfaceRefiner.loadOrNull]）が握って 2 段目を無効化する。
         */
        fun load(context: Context): UnigramVocab {
            val lines = try {
                context.assets.open(ASSET).bufferedReader(Charsets.UTF_8).use { it.readLines() }
            } catch (e: FileNotFoundException) {
                Log.d("NayutaSurface", "asset not bundled: $ASSET")
                throw e
            }
            return fromLines(lines.asSequence())
        }

        /**
         * TSV の行列（`<piece>\t<score>`、行番号 = トークン ID）から語彙を組み立てる。
         *
         * テストやツールから直接組み立てられるよう、`Context` には依存させない。
         */
        fun fromLines(lines: Sequence<String>): UnigramVocab {
            val pieces = ArrayList<IntArray>(102400)
            val scores = ArrayList<Float>(102400)
            val specials = HashMap<String, Int>(8)
            for (line in lines) {
                if (line.isEmpty()) continue
                val tab = line.lastIndexOf('\t')
                require(tab > 0 && tab < line.length - 1) { "unigram_vocab.tsv の行が壊れています: $line" }
                val piece = line.substring(0, tab)
                val id = pieces.size
                pieces.add(piece.codePoints().toArray())
                scores.add(line.substring(tab + 1).toFloat())
                if (piece in SPECIAL_NAMES) specials[piece] = id
            }
            require(pieces.isNotEmpty()) { "unigram_vocab.tsv が空です" }
            return build(pieces, scores, specials)
        }

        /** コードポイント列を昇順に並べた上でトライを組み、配列に平坦化する。 */
        private fun build(
            pieces: ArrayList<IntArray>,
            scores: ArrayList<Float>,
            specials: Map<String, Int>,
        ): UnigramVocab {
            val n = pieces.size
            // piece は「コードポイント列の辞書順」で挿入すると、各ノードの子が昇順に並ぶ
            val order = (0 until n).sortedWith { a, b -> compareCodepoints(pieces[a], pieces[b]) }

            val maxNodes = 1 + pieces.sumOf { it.size }
            val edgeParent = IntArray(maxNodes)
            val edgeCp = IntArray(maxNodes)
            val edgeChild = IntArray(maxNodes)
            val nodeToken = IntArray(maxNodes) { -1 }
            val nodeScore = FloatArray(maxNodes)
            var maxPieceLen = 0
            for (p in pieces) if (p.size > maxPieceLen) maxPieceLen = p.size
            // `stack[d]` は「深さ d のノード」。直前に挿入した piece の経路を覚えておく
            val stack = IntArray(maxPieceLen + 1)
            var edgeCount = 0
            var nodeCount = 1

            var prev = IntArray(0)
            for (idx in order) {
                val cps = pieces[idx]
                val limit = minOf(prev.size, cps.size)
                var l = 0
                while (l < limit && prev[l] == cps[l]) l++
                var node = stack[l]
                for (d in l until cps.size) {
                    val child = nodeCount++
                    edgeParent[edgeCount] = node
                    edgeCp[edgeCount] = cps[d]
                    edgeChild[edgeCount] = child
                    edgeCount++
                    stack[d + 1] = child
                    node = child
                }
                nodeToken[node] = idx
                nodeScore[node] = scores[idx]
                prev = cps
            }

            // 親ごとに子を数え上げて CSR に詰める（辺は親ごとに cp 昇順で積んである）
            val childOff = IntArray(nodeCount + 1)
            for (e in 0 until edgeCount) childOff[edgeParent[e] + 1]++
            for (i in 1..nodeCount) childOff[i] += childOff[i - 1]
            val cursor = childOff.copyOf()
            val childCp = IntArray(edgeCount)
            val childNode = IntArray(edgeCount)
            for (e in 0 until edgeCount) {
                val p = edgeParent[e]
                val at = cursor[p]++
                childCp[at] = edgeCp[e]
                childNode[at] = edgeChild[e]
            }

            val byteIds = IntArray(256) { -1 }
            for (i in 0 until n) {
                val piece = pieces[i]
                if (piece.size == 6 && piece[0] == '<'.code && piece[1] == '0'.code && piece[2] == 'x'.code &&
                    piece[5] == '>'.code
                ) {
                    val b = hexValue(piece[3], piece[4])
                    if (b >= 0) byteIds[b] = i
                }
            }

            var minScore = Float.MAX_VALUE
            for (s in scores) if (s < minScore) minScore = s

            return UnigramVocab(
                childOff = childOff,
                childCp = childCp,
                childNode = childNode,
                tokenId = nodeToken.copyOf(nodeCount),
                tokenScore = nodeScore.copyOf(nodeCount),
                byteIds = byteIds,
                unkScore = minScore - UNK_PENALTY,
                size = n,
                cls = (specials["<s>"] ?: 1).toLong(),
                sep = (specials["</s>"] ?: 2).toLong(),
                pad = (specials["<pad>"] ?: 3).toLong(),
                mask = (specials["<mask>"] ?: 5).toLong(),
                unk = (specials["<unk>"] ?: 0).toLong(),
            )
        }

        /** コードポイント列の辞書順比較（接頭辞は短い方が先）。 */
        private fun compareCodepoints(a: IntArray, b: IntArray): Int {
            val limit = minOf(a.size, b.size)
            for (i in 0 until limit) {
                if (a[i] != b[i]) return a[i].compareTo(b[i])
            }
            return a.size.compareTo(b.size)
        }

        /** `<0xXX>` の 2 桁をバイト値に直す（16 進でなければ `-1`）。 */
        private fun hexValue(hi: Int, lo: Int): Int {
            val h = Character.digit(hi, 16)
            val l = Character.digit(lo, 16)
            return if (h < 0 || l < 0) -1 else (h shl 4) or l
        }
    }
}

/**
 * コードポイント [cp] を UTF-8 に符号化して [out] に書き、バイト数を返す。
 *
 * 未知文字のバイトフォールバックに使う。`String` を経由しないので、
 * 単独サロゲートでも壊れない。
 */
private fun encodeUtf8(cp: Int, out: ByteArray): Int = when {
    cp < 0x80 -> {
        out[0] = cp.toByte()
        1
    }
    cp < 0x800 -> {
        out[0] = (0xC0 or (cp shr 6)).toByte()
        out[1] = (0x80 or (cp and 0x3F)).toByte()
        2
    }
    cp < 0x10000 -> {
        out[0] = (0xE0 or (cp shr 12)).toByte()
        out[1] = (0x80 or ((cp shr 6) and 0x3F)).toByte()
        out[2] = (0x80 or (cp and 0x3F)).toByte()
        3
    }
    else -> {
        out[0] = (0xF0 or (cp shr 18)).toByte()
        out[1] = (0x80 or ((cp shr 12) and 0x3F)).toByte()
        out[2] = (0x80 or ((cp shr 6) and 0x3F)).toByte()
        out[3] = (0x80 or (cp and 0x3F)).toByte()
        4
    }
}
