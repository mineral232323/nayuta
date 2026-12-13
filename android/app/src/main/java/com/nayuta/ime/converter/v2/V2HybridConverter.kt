package com.nayuta.ime.converter.v2

import android.content.Context
import com.nayuta.ime.converter.Converter
import com.nayuta.ime.converter.Segment
import com.nayuta.ime.converter.bert.RefinerOutput
import com.nayuta.ime.converter.bert.RefinerPathRequest
import com.nayuta.ime.converter.bert.SurfaceRefiner
import com.nayuta.ime.converter.dict.Arc
import com.nayuta.ime.converter.dict.ArcCandidate
import com.nayuta.ime.converter.dict.EnglishLexicon
import com.nayuta.ime.converter.dict.Numeral
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.converter.dict.fusePathScore
import com.nayuta.ime.converter.dict.hira2kata

/** 読みに対するユーザー辞書の表記リスト（テストで差し替えられるようにする）。 */
fun interface UserEntrySource {
    fun entries(reading: String): List<String>
}

/** 読み全体が 1 語として英単語表記を持つかの引き当て（テストで差し替えられるようにする）。 */
fun interface EnglishSource {
    fun lookup(reading: String): String?
}

/**
 * 境界・カタカナ予測の抽象。[BoundaryKatakanaModel] が実装する。
 *
 * ONNX セッションを内包する具体クラスをテストから差し替えられるよう、この 1 枚を挟む。
 */
internal interface V2BoundaryPredictor {
    /** `(境界確率 [L+1], カタカナ確率 [L]?)` を返す。 */
    fun predict(reading: String): Pair<FloatArray, FloatArray?>
}

/**
 * v1 Stage 2（表記 Refiner）のうち、経路比較に必要な部分だけを切り出したもの。
 *
 * [SurfaceRefiner] は ONNX セッションを内包する具体クラスでテストから差し替えられない
 * ため、この 1 枚を挟んで [V2HybridConverter] のゲート判定を JVM 単体テストで
 * 検証できるようにしている。本番実装は [SurfaceRefinerAdapter]。
 */
internal interface V2PathRefiner {
    /** 1 文節あたりの候補数（ONNX の `k`）。 */
    val maxCandidates: Int
    val pathWCost: Float
    val pathWHead: Float
    val pathWErr: Float
    val pathWCand: Float

    /** 複数経路を 1 回のバッチ forward で採点する。 */
    fun refineBatch(
        context: String,
        rightContext: String,
        paths: List<RefinerPathRequest>,
    ): List<RefinerOutput>
}

/** [SurfaceRefiner] を [V2PathRefiner] として使う薄い包み。 */
internal class SurfaceRefinerAdapter(
    private val refiner: SurfaceRefiner,
) : V2PathRefiner {
    override val maxCandidates: Int get() = refiner.maxCandidates
    override val pathWCost: Float get() = refiner.pathWCost
    override val pathWHead: Float get() = refiner.pathWHead
    override val pathWErr: Float get() = refiner.pathWErr
    override val pathWCand: Float get() = refiner.pathWCand

    override fun refineBatch(
        context: String,
        rightContext: String,
        paths: List<RefinerPathRequest>,
    ): List<RefinerOutput> = refiner.refineBatch(context, rightContext, paths)
}

/**
 * v2 Stage 1（ネイティブ）+ v1 Stage 2（表記 Refiner）のハイブリッド変換器。
 *
 * パイプラインは校正済みのオフライン評価（`hybrid_gated` → `hybrid_nbest_phase_c`）
 * と同じ:
 *
 * 1. 境界・カタカナ予測（[V2BoundaryPredictor]）を 1 回走らせる
 * 2. v2 Stage 1 の n-best（最大 [MAX_PATHS] 本）を取る
 * 3. 上位 2 本のスコア差が [CASCADE_MARGIN] 未満のとき**だけ** Stage 2 を起動し、
 *    経路融合スコア（`fusePathScore`）で比較して勝者を先頭に置く
 * 4. 十分に離れている（自信あり）ときは Stage 2 を省き、Stage 1 の順序を返す
 *
 * Stage 2 の表記差し替え（span edits）は行わない。校正ベンチマークでは利得の
 * ほぼすべてが「経路の選び直し（path head）」で得られており、文節単位の差し替えは
 * 逆効果だったため、ここでは経路の並べ替えだけを行う。
 *
 * ## フォールバック
 * `libnayuta_decoder.so` が無い／バンドルが読めない端末では [backend] が null になり、
 * 変換は「ユーザー辞書 → 英単語 → 読みそのまま」に落ちる（例外は投げない）。
 */
class V2HybridConverter internal constructor(
    private val backendProvider: () -> V2Backend?,
    private val boundaryProvider: () -> V2BoundaryPredictor?,
    private val refinerProvider: () -> V2PathRefiner?,
    private val userEntryProvider: () -> UserEntrySource,
    private val englishProvider: () -> EnglishSource?,
) : Converter {

    /** 本番用: アセット・`.so`・設定値から依存を組む。 */
    constructor(context: Context) : this(
        backendProvider = { NativeV2Backend.openOrNull(context) },
        boundaryProvider = { BoundaryKatakanaModel.loadOrNull(context) },
        refinerProvider = { loadRefinerOrNull(context) },
        userEntryProvider = {
            val dict = UserDictionary.get(context)
            UserEntrySource { reading -> dict.entries(reading) }
        },
        englishProvider = { loadEnglishOrNull(context) },
    )

    /** ネイティブ Stage 1。初回変換時に開く。 */
    private val backend: V2Backend? by lazy(LazyThreadSafetyMode.SYNCHRONIZED) { backendProvider() }

    /** 境界・カタカナ予測。モデル未配置なら null。 */
    private val boundary: V2BoundaryPredictor? by lazy(LazyThreadSafetyMode.SYNCHRONIZED) {
        boundaryProvider()
    }

    /** v1 Stage 2 表記 Refiner。設定オフ・モデル未配置なら null。 */
    private val refiner: V2PathRefiner? by lazy(LazyThreadSafetyMode.SYNCHRONIZED) {
        refinerProvider()
    }

    /** ユーザー辞書（読み → 表記）。 */
    private val userEntries: UserEntrySource by lazy(LazyThreadSafetyMode.SYNCHRONIZED) {
        userEntryProvider()
    }

    /** 英単語辞書（読み全体一致のときだけ使う）。 */
    private val english: EnglishSource? by lazy(LazyThreadSafetyMode.SYNCHRONIZED) {
        englishProvider()
    }

    // ------------------------------------------------------------------
    // Converter
    // ------------------------------------------------------------------

    override fun convert(reading: String, context: String): List<String> =
        convert(reading, context, "")

    override fun convert(reading: String, context: String, rightContext: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val t0 = System.currentTimeMillis()
        val result = hybridPaths(reading, context, rightContext)

        val out = LinkedHashSet<String>()
        // ユーザー辞書の読み全体一致は最優先（v1 のユーザー辞書弧と同じ扱い）。
        userEntries.entries(reading).forEach { out.add(it) }
        for (p in result.paths) {
            if (out.size >= MAX_SUGGESTIONS) break
            if (p.surface.isNotEmpty()) out.add(p.surface)
        }
        // ネイティブが無い・経路が 0 本でも読みへ落とせるようにする。
        if (result.paths.isEmpty()) out.add(reading)
        english?.lookup(reading)?.let { en ->
            if (out.size < MAX_SUGGESTIONS) out.add(en)
        }
        if (out.isEmpty()) out.add(reading)
        V2Log.d(
            TAG,
            "reading=$reading best=${out.firstOrNull()} paths=${result.paths.size} " +
                "total=${System.currentTimeMillis() - t0}ms",
        )
        return out.toList()
    }

    override fun segments(reading: String, context: String): List<Segment> =
        segments(reading, context, "")

    override fun segments(reading: String, context: String, rightContext: String): List<Segment> {
        if (reading.isEmpty()) return emptyList()
        val result = hybridPaths(reading, context, rightContext)
        val best = result.paths.firstOrNull() ?: return emptyList()
        if (best.edges.isEmpty()) return emptyList()
        // 採用表記を文節ごとに切り分ける（経路全体の表記と一致させる）。
        val pieces = alignPath(best, reading) ?: return listOf(
            // 復元できない（辞書候補から再構成できない）ときは、誤った文節表記を
            // 出さないよう採用表記そのものを 1 文節として返す。
            Segment(
                start = 0,
                end = reading.length,
                candidates = spanCandidates(reading, best.surface, MAX_SEGMENT_CANDIDATES),
            ),
        )
        return best.edges.mapIndexed { i, edge ->
            val span = spanReading(reading, edge)
            val chosen = pieces.getOrElse(i) { span }
            val errProb = result.winnerErrProbs?.getOrNull(i)
            Segment(
                start = edge.start.coerceIn(0, reading.length),
                end = edge.end.coerceIn(0, reading.length),
                // 0 番目は必ずライブ変換が採用した表記になる。
                candidates = spanCandidates(span, chosen, MAX_SEGMENT_CANDIDATES),
                ambiguous = errProb != null && errProb >= AMBIGUOUS_ERR_PROB,
                ambiguityScore = errProb ?: 0f,
            )
        }
    }

    /**
     * 読み 1 語分の候補。
     * ユーザー辞書 → 英単語 → ネイティブ候補（コスト昇順）→ カタカナ → 数詞 → 読み。
     */
    override fun candidatesFor(reading: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val out = LinkedHashSet<String>()
        userEntries.entries(reading).forEach { out.add(it) }
        english?.lookup(reading)?.let { out.add(it) }
        backend?.candidatesFor(reading, CANDIDATES_FOR_LIMIT)?.forEach { out.add(it.surface) }
        out.add(hira2kata(reading))
        Numeral.parseCompound(reading)?.let { out.add(it) }
        out.add(reading)
        return out.toList()
    }

    /**
     * 手動選択した表記をユーザー辞書へ自動登録してよいか。
     *
     * 読みそのまま・数詞・英単語・バンドル内の辞書に既にある語は一般語なので
     * false（同音異義語の固定化を防ぐ）。辞書に無い語（固有名詞など）だけ true。
     * ネイティブが読めない端末では判定できないため false を返す。
     */
    override fun shouldAutoLearnUserWord(reading: String, surface: String): Boolean {
        if (reading.isEmpty() || surface.isEmpty()) return false
        if (surface == reading) return false
        if (Numeral.parseCompound(reading) == surface) return false
        if (english?.lookup(reading) == surface) return false
        val be = backend ?: return false
        return try {
            !be.containsPair(reading, surface)
        } catch (e: Throwable) {
            V2Log.e(TAG, "containsPair に失敗しました", e)
            false
        }
    }

    // ------------------------------------------------------------------
    // hybrid_gated / hybrid_nbest_phase_c
    // ------------------------------------------------------------------

    /** 変換結果（並べ替え済み経路と、勝者経路の文節ごとの誤変換確率）。 */
    private class HybridResult(
        val paths: List<V2DecodedPath>,
        /** Stage 2 を起動したときだけ入る（`errProbs`）。 */
        val winnerErrProbs: FloatArray? = null,
    )

    /** 文節表記まで復元できた経路（Stage 2 の入力になる）。 */
    private class AlignedPath(
        val path: V2DecodedPath,
        /** 文節表記（`path.surface` を切り分けたもの）。 */
        val pieces: List<String>,
        /** 文節の読み。 */
        val spans: List<String>,
        /** 文節ごとの候補（0 番は [pieces] の表記）。 */
        val candidates: List<List<ArcCandidate>>,
    )

    /**
     * `hybrid_gated` 本体。カスケード条件を満たしたときだけ
     * `hybrid_nbest_phase_c`（[phaseC]）を走らせる。
     */
    private fun hybridPaths(
        reading: String,
        context: String,
        rightContext: String,
    ): HybridResult {
        val be = backend ?: return HybridResult(emptyList())
        val prediction = boundary?.predict(reading)
        val paths = try {
            be.decodeNbest(
                reading = reading,
                boundaryProbs = prediction?.first,
                katakanaProbs = prediction?.second,
                leftSemIds = null,
                leftIsFunc = null,
                leftRightId = 0,
                seedSurface = null,
                seedLemma = null,
                seedParticle = null,
                maxPaths = MAX_PATHS,
            )
        } catch (e: Throwable) {
            V2Log.e(TAG, "decodeNbest に失敗しました", e)
            return HybridResult(emptyList())
        }
        if (paths.isEmpty()) return HybridResult(emptyList())
        val stage2 = refiner ?: return HybridResult(paths)
        if (paths.size < 2) return HybridResult(paths)
        // 上位 2 本が十分に離れていれば Stage 2 は不要（校正済み cascade_margin）。
        if (paths[0].totalScore - paths[1].totalScore >= CASCADE_MARGIN) return HybridResult(paths)
        if (paths.any { it.edges.isEmpty() }) return HybridResult(paths)
        return try {
            phaseC(reading, context, rightContext, paths, stage2)
        } catch (e: Throwable) {
            V2Log.e(TAG, "Stage 2 に失敗しました; Stage 1 のまま返します", e)
            HybridResult(paths)
        }
    }

    /**
     * `hybrid_nbest_phase_c`: 経路ごとに文節候補を組み、1 回のバッチ forward で
     * 誤り確率・候補ロジット・経路ロジットを取り、融合経路スコアで 1 本選ぶ。
     *
     * `baseCost` は Stage 1 のスコア差を Refiner の尺度へ写したもの
     * （校正済み `path_cost_div = 500`）。勝者を先頭に置き、同一表記の経路は潰す。
     */
    private fun phaseC(
        reading: String,
        context: String,
        rightContext: String,
        paths: List<V2DecodedPath>,
        stage2: V2PathRefiner,
    ): HybridResult {
        val aligned = ArrayList<AlignedPath>(paths.size)
        for (path in paths) {
            val pieces = alignPath(path, reading) ?: continue
            val spans = path.edges.map { spanReading(reading, it) }
            val rows = ArrayList<List<ArcCandidate>>(pieces.size)
            for (i in pieces.indices) {
                rows.add(
                    spanCandidates(spans[i], pieces[i], stage2.maxCandidates)
                        .map { ArcCandidate(it, 0) },
                )
            }
            aligned.add(AlignedPath(path, pieces, spans, rows))
        }
        // 文節表記を復元できた経路が 2 本未満なら比較にならないので Stage 1 のまま返す。
        if (aligned.size < 2) {
            V2Log.d(TAG, "Stage 2 を省略（表記を復元できた経路が ${aligned.size} 本）")
            return HybridResult(paths)
        }

        val requests = aligned.map { a ->
            RefinerPathRequest(
                surfaces = a.pieces,
                spanReadings = a.spans,
                candidates = a.candidates.map { row -> row.map { it.surface } },
            )
        }

        val t0 = System.currentTimeMillis()
        val outs = stage2.refineBatch(context = context, rightContext = rightContext, paths = requests)
        if (outs.size != aligned.size) {
            V2Log.w(TAG, "Refiner の出力数が経路数と一致しません: ${outs.size} != ${aligned.size}")
            return HybridResult(paths)
        }

        // Stage 1 のスコア差（大きいほど Stage 1 が自信あり）をコストへ写す。
        val top = aligned.first().path.totalScore
        var bestIdx = 0
        var bestScore = Float.NEGATIVE_INFINITY
        for (idx in aligned.indices) {
            val out = outs[idx]
            val baseCost = ((top - aligned[idx].path.totalScore) / PATH_COST_DIV).toFloat()
            val score = fusePathScore(
                path = aligned[idx].pieces.mapIndexed { i, piece ->
                    val edge = aligned[idx].path.edges[i]
                    Arc(edge.start, edge.end, piece, edge.wordCost)
                },
                spanCands = aligned[idx].candidates,
                errLogits = out.errLogits,
                candLogits = out.candLogits,
                baseCost = baseCost,
                pathLogit = out.pathLogit,
                wCost = stage2.pathWCost,
                wHead = stage2.pathWHead,
                wErr = stage2.pathWErr,
                wCand = stage2.pathWCand,
            )
            if (score > bestScore) {
                bestScore = score
                bestIdx = idx
            }
        }

        val winnerErrProbs = outs[bestIdx].errProbs
        val winner = aligned[bestIdx].path
        // 勝者を先頭に。表記が同じ経路は重複させない。
        val merged = ArrayList<V2DecodedPath>(paths.size)
        val seen = HashSet<String>(paths.size * 2)
        if (seen.add(winner.surface)) merged.add(winner)
        for (p in paths) {
            if (seen.add(p.surface)) merged.add(p)
        }
        if (merged.firstOrNull() !== winner) {
            V2Log.d(
                TAG,
                "refiner winner=${aligned[bestIdx].pieces.joinToString("/")} " +
                    "(${bestIdx + 1}/${aligned.size}) reading=$reading " +
                    "elapsed=${System.currentTimeMillis() - t0}ms",
            )
        }
        return HybridResult(merged, winnerErrProbs)
    }

    // ------------------------------------------------------------------
    // 補助
    // ------------------------------------------------------------------

    /** 弧の読み（`[start, end)`）。範囲外でも落とさず空文字へ丸める。 */
    private fun spanReading(reading: String, edge: V2DecodedEdge): String {
        val start = edge.start.coerceIn(0, reading.length)
        val end = edge.end.coerceIn(start, reading.length)
        return if (end <= start) "" else reading.substring(start, end)
    }

    /**
     * 1 文節分の候補列。Stage 1 の採用表記を 0 番に固定し、そのあと
     * ネイティブ候補 → カタカナ表記 → 数詞を重複なく足して [limit] 件に切る。
     */
    private fun spanCandidates(span: String, chosen: String, limit: Int): List<String> {
        if (limit <= 0) return listOf(chosen)
        val out = LinkedHashSet<String>(limit * 2)
        if (chosen.isNotEmpty()) out.add(chosen)
        if (span.isNotEmpty()) {
            backend?.candidatesFor(span, CANDIDATES_PER_SPAN)?.forEach { out.add(it.surface) }
            out.add(hira2kata(span))
            Numeral.parseCompound(span)?.let { out.add(it) }
        }
        if (out.isEmpty()) out.add(span)
        return if (out.size <= limit) out.toList() else out.toList().subList(0, limit)
    }

    /**
     * 経路全体の表記を、文節ごとの表記へ切り分ける。
     *
     * JNI の n-best ペイロードは弧ごとの表記を持たない（`start` / `end` /
     * `word_cost` のみ）ため、「各弧の読み候補を連結したものが経路全体の表記と
     * 一致する」という条件で復元する。単語コストが一致する候補を先に試すので、
     * 通常は一意に定まる。
     *
     * @return 文節表記の列。復元できなければ null（その経路は Stage 2 の対象外）。
     */
    private fun alignPath(path: V2DecodedPath, reading: String): List<String>? {
        val n = path.edges.size
        if (n == 0 || path.surface.isEmpty()) return null
        val target = path.surface
        val pools = ArrayList<List<String>>(n)
        for (edge in path.edges) {
            val span = spanReading(reading, edge)
            val pool = alignmentPool(span, edge.wordCost)
            if (pool.isEmpty()) return null
            pools.add(pool)
        }

        val chosen = arrayOfNulls<String>(n)
        val memo = HashMap<Long, Boolean>()
        fun solve(w: Int, pos: Int): Boolean {
            if (w == n) return pos == target.length
            val key = w.toLong() * (target.length + 1) + pos
            memo[key]?.let { return it }
            var ok = false
            for (piece in pools[w]) {
                val next = pos + piece.length
                if (next > target.length) continue
                if (!target.startsWith(piece, pos)) continue
                if (solve(w + 1, next)) {
                    chosen[w] = piece
                    ok = true
                    break
                }
            }
            memo[key] = ok
            return ok
        }
        if (!solve(0, 0)) return null
        return chosen.map { it ?: return null }
    }

    /**
     * 文節表記の復元用候補プール。単語コストが弧と一致する候補を先頭に置き、
     * そのあと残りの辞書候補・カタカナ・数詞・読みそのものを続ける。
     */
    private fun alignmentPool(span: String, wordCost: Int): List<String> {
        val out = LinkedHashSet<String>(ALIGN_CANDIDATES + 4)
        val native = backend?.candidatesFor(span, ALIGN_CANDIDATES).orEmpty()
        native.filter { it.wordCost == wordCost }.forEach { out.add(it.surface) }
        native.forEach { out.add(it.surface) }
        if (span.isNotEmpty()) {
            out.add(span)
            out.add(hira2kata(span))
            Numeral.parseCompound(span)?.let { out.add(it) }
        }
        out.remove("")
        return out.toList()
    }

    companion object {
        private const val TAG = "NayutaV2"

        /** 変換候補の最大件数（v1 と同じ 9 件）。 */
        const val MAX_SUGGESTIONS = 9

        /** Stage 1 から取る経路数（校正済み `cascade_paths` と同じ 4）。 */
        const val MAX_PATHS = 4

        /**
         * 上位 2 本のスコア差がこれ未満なら Stage 2 を起動する
         * （校正済み `cascade_margin = 2000.0`）。
         */
        const val CASCADE_MARGIN = 2000.0

        /** Stage 1 のコスト差を Refiner のスコア尺度へ写す除数（校正済み `path_cost_div`）。 */
        const val PATH_COST_DIV = 500.0

        /** 1 文節あたりにネイティブから引く候補数。 */
        const val CANDIDATES_PER_SPAN = 8

        /** [candidatesFor] がネイティブから引く候補数。 */
        const val CANDIDATES_FOR_LIMIT = 16

        /** 文節表記の復元に使う候補プールの大きさ。 */
        const val ALIGN_CANDIDATES = 64

        /** [segments] が 1 文節に返す候補数の上限。 */
        const val MAX_SEGMENT_CANDIDATES = 8

        /** 文節を「曖昧」と判定する誤変換確率のしきい値（校正済み `tau_err_apply`）。 */
        const val AMBIGUOUS_ERR_PROB = 0.5f

        /** 設定（表記リランク ON/OFF）とアセットから Stage 2 を組む。 */
        private fun loadRefinerOrNull(context: Context): V2PathRefiner? {
            if (!com.nayuta.ime.NayutaSettings.surfaceRerankEnabled) return null
            return SurfaceRefiner.loadOrNull(context)?.let { SurfaceRefinerAdapter(it) }
        }

        /** 設定（英字変換 ON/OFF）とアセットから英単語辞書を組む。 */
        private fun loadEnglishOrNull(context: Context): EnglishSource? {
            if (!com.nayuta.ime.NayutaSettings.englishEnabled) return null
            val lex = EnglishLexicon.getOrNull(context) ?: return null
            return EnglishSource { reading -> lex.lookup(reading) }
        }
    }
}
