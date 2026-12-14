package com.nayuta.ime.converter.dict

import android.content.Context
import android.util.Log
import com.nayuta.ime.converter.Converter
import com.nayuta.ime.converter.Segment
import com.nayuta.ime.converter.bert.BertScorer
import com.nayuta.ime.converter.bert.OnlineLearner
import com.nayuta.ime.Logging
import com.nayuta.ime.converter.bert.RefinerPathRequest
import com.nayuta.ime.converter.bert.SurfaceRefiner

/**
 * 単語ラティス + bigram 誘導ビーム + BERT 再ランクによるかな漢字変換。
 *
 * 2 段構え:
 *   1. 辞書 unigram + bigram 連接コストでビーム探索し、上位 [WANT] 本の変換仮説を作る
 *   2. それらの仮説に出てくるスパンを BERT で採点し、`辞書コスト + β·(−log P)` で並べ直す
 *
 * 設計は Python 側の `train/lattice_v4.py` + `train/eval_retrain_v4.py`（Stage B）を
 * そのまま端末向けに落としたもの。中核ロジック（ラティス構築・ビーム探索・候補集合・
 * `log_softmax`）は [Lattice.kt] の純 Kotlin 関数に置いてあり、この クラスは
 * アセット読み込み（`.ndict` / `bigram.bin` / ONNX）と結果の整形だけを担う。
 *
 * ## 実装の要点（v4a 移植）
 * * 重複する未知語 1 文字弧を足さない（bigram 生成でのクローン増殖を防ぐ）
 * * bigram 誘導ビーム: 文頭は `arc.total`、観測ペアは `conn`、未観測は `arc.total + GEN_DELTA`
 * * ラティスには英語弧を入れない（`うぃんどうず → windowず` のような断片英語化を防ぐ）。
 *   英語候補は候補欄・`convert()` の読み全体一致のときだけ足す
 * * `MAX_SPAN_LEN = 24`（`lexicon.ndict` の `maxReadingLength = 24` と一致）
 * * 再ランクは辞書 top-8 全候補で `log_softmax` した `logP` を使う（学習分布と一致）
 * 全スパンを採点すると端末では重いので、探索で絞った（仮説に出現した）スパンだけを
 * 1 回の forward で見る。文脈（直前の確定済みテキスト）は BERT の入力にだけ使う。
 */
class LatticeConverter(
    private val appContext: Context,
) : Converter {

    @Volatile
    private var dict: Dictionary? = null

    @Volatile
    private var scorer: BertScorer? = null

    @Volatile
    private var scorerFailed = false

    @Volatile
    private var userDict: UserDictionary? = null

    @Volatile
    private var english: EnglishLexicon? = null

    @Volatile
    private var englishTried = false

    @Volatile
    private var learner: OnlineLearner? = null

    @Volatile
    private var bigram: BigramLM? = null

    @Volatile
    private var bigramTried = false

    @Volatile
    private var surfaceRefiner: SurfaceRefiner? = null

    @Volatile
    private var surfaceTried = false

    private fun dictionary(): Dictionary {
        dict?.let { return it }
        synchronized(this) {
            dict?.let { return it }
            val t0 = System.currentTimeMillis()
            val d = Dictionary.get(appContext)
            Log.d(
                "NayutaDict",
                "loaded readings=${d.readingCount} entries=${d.entryTotal} in ${System.currentTimeMillis() - t0}ms",
            )
            // 旧バージョンの自動丸暗記でユーザー辞書に入り込んだ既存辞書語を一度だけ掃除する
            userDictionary().pruneOnceIf(USER_DICT_PRUNED_V1) { r, s -> isKnownSystemWord(d, r, s) }
            dict = d
            return d
        }
    }

    /** BERT が無い/壊れている場合は辞書のみで動かす（品質は落ちるが止まらない）。 */
    private fun scorerOrNull(): BertScorer? {
        if (scorerFailed) return null
        scorer?.let { return it }
        synchronized(this) {
            scorer?.let { return it }
            if (scorerFailed) return null
            return try {
                val t0 = System.currentTimeMillis()
                val s = BertScorer(appContext)
                Log.d("NayutaBert", "loaded in ${System.currentTimeMillis() - t0}ms")
                scorer = s
                s
            } catch (e: Throwable) {
                Log.e("NayutaBert", "failed to load scorer; falling back to unigram", e)
                scorerFailed = true
                null
            }
        }
    }

    /** 端末内オンライン学習の重み。モデル更新時は古い重みを自動リセットする。 */
    private fun learner(s: BertScorer): OnlineLearner =
        (learner ?: synchronized(this) {
            learner ?: OnlineLearner.get(appContext, s.hidden).also { learner = it }
        }).also { it.syncModelSignature(s.modelSignature) }

    /** カタカナ外来語 → 英単語（あんどろいど → Android）。 */
    private fun englishLexicon(): EnglishLexicon? {
        if (!com.nayuta.ime.NayutaSettings.englishEnabled) return null
        if (englishTried) return english
        synchronized(this) {
            if (englishTried) return english
            english = EnglishLexicon.getOrNull(appContext)
            englishTried = true
            return english
        }
    }

    /** 訂正パネルで登録したユーザー辞書。 */
    private fun userDictionary(): UserDictionary =
        userDict ?: synchronized(this) {
            userDict ?: UserDictionary.get(appContext).also { userDict = it }
        }

    /** 登録語を候補の先頭に固定するか（設定）。既定はオン。 */
    private val preferUserTop: Boolean
        get() = com.nayuta.ime.NayutaSettings.userDictPreferTopEnabled

    /**
     * 候補欄の先頭に出す登録語。
     *
     * 先頭固定がオンなら全件を品詞の優先順（固有名詞 → 人名 → 地名 → 名詞 → その他）で、
     * オフなら読みから推測できない固有名詞系だけを返す。
     */
    private fun userCandidatesFor(reading: String): List<String> {
        val ud = userDictionary()
        return if (preferUserTop) {
            ud.entriesByPos(reading).map { it.surface }
        } else {
            ud.properEntries(reading)
        }
    }

    /** 先頭固定がオフのとき、辞書候補より後ろへ回す登録語。 */
    private fun deferredUserCandidatesFor(reading: String): List<String> =
        if (preferUserTop) emptyList() else userDictionary().contextualEntries(reading)

    /** 連接コスト。無くても動く（unigram のみに戻る）。 */
    private fun bigramOrNull(): BigramLM? {
        if (bigramTried) return bigram
        synchronized(this) {
            if (bigramTried) return bigram
            bigram = BigramLM.getOrNull(appContext)
            bigramTried = true
            return bigram
        }
    }

    /** 2 段目: 表記 Refiner（設定オフまたはモデル未配置なら null）。 */
    private fun surfaceRefinerOrNull(): SurfaceRefiner? {
        if (!com.nayuta.ime.NayutaSettings.surfaceRerankEnabled) return null
        if (surfaceTried) return surfaceRefiner
        synchronized(this) {
            if (surfaceTried) return surfaceRefiner
            surfaceRefiner = SurfaceRefiner.loadOrNull(appContext)
            surfaceTried = true
            return surfaceRefiner
        }
    }

    /** 探索 + BERT 再ランク。変換と単語分割の両方で使う共通処理。 */
    private fun rankedPaths(reading: String, context: String, rightContext: String = ""): List<List<Arc>> =
        rankedPathsWithLogp(reading, context, rightContext).paths

    /** 探索の結果（並べ替え済み経路 + 各スパンの `logP`）。 */
    private class RankedPaths(
        val paths: List<List<Arc>>,
        /** 1 段目 BERT の `logP`（スパンキー → 表記 → 値）。BERT 無しなら null。 */
        val logp: Map<Long, Map<String, Float>>?,
        /** 2 段目 Refiner の結果（`p_err` / `fused`）。未実行なら null。 */
        val refiner: RefinerApplyResult? = null,
    )

    /**
     * 探索 + 1 段目 BERT 再ランク + 2 段目表記文リランク。
     *
     * [convert] と [segments] で同じ並びを得るために 1 本化してある。
     * `logP` も返すので、単語モードの候補列はライブ変換と完全に同じスコアで並ぶ。
     */
    private fun rankedPathsWithLogp(
        reading: String,
        context: String,
        rightContext: String = "",
    ): RankedPaths {
        val d = dictionary()
        val lattice = buildLattice(
            read = reading,
            source = dictionarySource(d, MAX_CANDIDATES),
            maxSpanLen = minOf(d.maxReadingLength, MAX_SPAN_LEN),
            maxCandidates = MAX_CANDIDATES,
            unknownCost = d.unknownCost,
            // 先頭固定オフでは文脈判定に任せる。固有名詞系だけは読みから推測できないので残す。
            userEntries = { span ->
                val ud = userDictionary()
                if (preferUserTop) ud.entries(span) else ud.properEntries(span)
            },
            userCost = USER_COST,
        )

        val paths = nbest(
            lattice.n,
            lattice.byStart,
            beam = BEAM,
            want = WANT,
            lm = bigramOrNull()?.let { bigramCost(it) },
            delta = GEN_DELTA,
            userCost = USER_COST,
        )
        if (paths.isEmpty()) return RankedPaths(emptyList(), null)
        val s = scorerOrNull() ?: return RankedPaths(paths, null)
        return try {
            rerankPaths(s, context, rightContext, reading, paths)
        } catch (e: Throwable) {
            Log.e("NayutaBert", "rerank failed", e)
            RankedPaths(paths, null)
        }
    }

    override fun convert(reading: String, context: String): List<String> =
        convert(reading, context, "")

    override fun convert(reading: String, context: String, rightContext: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val t0 = System.currentTimeMillis()
        val ranked = rankedPaths(reading, context, rightContext)

        val out = LinkedHashSet<String>()
        for (p in ranked) {
            out.add(buildString { for (a in p) append(a.surface) })
            if (out.size >= MAX_SUGGESTIONS) break
        }
        // 読み全体が 1 語として英語表記を持つときだけ候補欄に足す。
        // ラティスに入れないので「うぃんどうず → windowず」の断片化は起きない。
        // 1 位は上書きせず、重複もしない。
        englishLexicon()?.lookup(reading)?.let { en ->
            if (out.isNotEmpty() && out.size < MAX_SUGGESTIONS) out.add(en)
        }
        if (out.isEmpty()) out.add(reading)
        Log.d(
            "NayutaConv",
            "reading=$reading best=${out.firstOrNull()} total=${System.currentTimeMillis() - t0}ms",
        )
        return out.toList()
    }

    override fun segments(reading: String, context: String): List<Segment> =
        segments(reading, context, "")

    override fun segments(reading: String, context: String, rightContext: String): List<Segment> {
        if (reading.isEmpty()) return emptyList()
        val ranked = rankedPathsWithLogp(reading, context, rightContext)
        val best = ranked.paths.firstOrNull() ?: return emptyList()
        if (best.isEmpty()) return emptyList()
        val source = dictionarySource(dictionary(), MAX_CANDIDATES)
        return best.mapIndexed { i, a ->
            val span = reading.substring(a.start, a.end)
            val logp = ranked.logp?.get(spanKey(a.start, a.end))
            val spanCands = source.candidates(reading, a.start, a.end).orEmpty()
            val refinerErrProb = ranked.refiner?.errProbs?.getOrNull(i)
            val (ambiguous, ambiguityScore) = evaluateSegmentAmbiguity(
                chosenSurface = a.surface,
                chosenCost = a.cost,
                userCost = USER_COST,
                spanCandidates = spanCands,
                logp = logp,
                beta = BETA,
                refinerErrProb = refinerErrProb,
            )
            Segment(
                start = a.start,
                end = a.end,
                // 0 番目は必ずライブ変換の採用表記（a.surface）になる。
                candidates = buildSegmentCandidates(
                    chosenSurface = a.surface,
                    userCandidates = userCandidatesFor(span),
                    englishCandidate = englishLexicon()?.lookup(span),
                    spanCandidates = spanCands,
                    logp = logp,
                    reading = span,
                    refinerScores = ranked.refiner?.fusedScores?.getOrNull(i),
                    deferredUserCandidates = deferredUserCandidatesFor(span),
                ),
                ambiguous = ambiguous,
                ambiguityScore = ambiguityScore,
            )
        }
    }

    /**
     * 読み 1 語分の候補。ユーザー辞書 → 英語 → 辞書（**コスト昇順**）→ カタカナ → ひらがな。
     * 単語モードで「区切りを変えた」ときに引き直すのにも使う。
     *
     * 候補の先頭固定がオフのときは、固有名詞系以外の登録語を辞書候補の後ろへ回す。
     */
    override fun candidatesFor(reading: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val d = dictionary()
        val out = LinkedHashSet<String>()
        userCandidatesFor(reading).forEach { out.add(it) }
        englishLexicon()?.lookup(reading)?.let { out.add(it) }
        val idx = d.indexOfReading(reading, 0, reading.length)
        if (idx >= 0) {
            val cnt = minOf(d.surfaceCountOf(idx), MAX_CANDIDATES)
            val entries = ArrayList<ArcCandidate>(cnt)
            for (k in 0 until cnt) entries.add(ArcCandidate(d.surfaceOf(idx, k), d.costOf(idx, k)))
            // `.ndict` は同一読み内を Unicode 順で持つ（コスト順ではない）ので必ず並べ直す。
            for (c in sortCandidatesByCost(entries)) out.add(c.surface)
        }
        deferredUserCandidatesFor(reading).forEach { out.add(it) }
        out.add(hira2kata(reading))
        Numeral.parseCompound(reading)?.let { out.add(it) }
        out.add(reading)
        return out.toList()
    }

    // ------------------------------------------------------------------

    /**
     * 探索で得た仮説のスパンを BERT で採点して並べ直す。
     *
     * 採点対象は [buildSpanSurfaces]（仮説の表記優先 + 辞書 top-8 埋め）。
     * これで学習時の分布（辞書 top-8 全候補での `log_softmax`）と揃う。
     */
    private fun isKnownSystemWord(d: Dictionary, reading: String, surface: String): Boolean {
        if (reading.isEmpty() || surface.isEmpty() || surface == reading) return true
        if (Numeral.parseCompound(reading) == surface) return true
        if (englishLexicon()?.lookup(reading) == surface) return true
        val idx = d.indexOfReading(reading, 0, reading.length)
        if (idx >= 0) {
            val cnt = d.surfaceCountOf(idx)
            for (k in 0 until cnt) {
                if (d.surfaceOf(idx, k) == surface) return true
            }
        }
        return false
    }

    override fun shouldAutoLearnUserWord(reading: String, surface: String): Boolean {
        if (reading.isEmpty() || surface.isEmpty()) return false
        return !isKnownSystemWord(dictionary(), reading, surface)
    }

    private fun rerankPaths(
        s: BertScorer,
        context: String,
        rightContext: String,
        reading: String,
        paths: List<List<Arc>>,
    ): RankedPaths {
        val d = dictionary()
        val spans = buildSpanSurfaces(paths, reading, dictionarySource(d, MAX_CANDIDATES), MAX_CANDIDATES)
        val keys = spans.keys.toList()
        val reqs = keys.map { key ->
            BertScorer.SpanRequest(
                (key / KEY_STRIDE).toInt(),
                (key % KEY_STRIDE).toInt(),
                spans[key]!!,
            )
        }
        // オンライン学習が有効なときだけ薄い層の補正を足す
        val onlineW = if (com.nayuta.ime.NayutaSettings.onlineLearningEnabled) {
            learner(s).w
        } else {
            FloatArray(s.hidden)
        }
        val raw = s.score(context, reading, reqs, MAX_CANDIDATES, onlineW)
        val logp = HashMap<Long, HashMap<String, Float>>(keys.size)
        for ((i, key) in keys.withIndex()) {
            val surfaces = spans[key]!!
            val lps = logSoftmax(raw[i], surfaces.size)
            val m = HashMap<String, Float>(surfaces.size * 2)
            for (j in surfaces.indices) m[surfaces[j]] = lps[j]
            logp[key] = m
        }
        val lm = bigramOrNull()?.let { bigramCost(it) }
        val stage1 = rerankScored(
            paths = paths,
            logp = logp,
            lm = lm,
            beta = BETA,
            userCost = USER_COST,
        )
        val refiner = surfaceRefinerOrNull() ?: return RankedPaths(stage1.map { it.second }, logp)
        return try {
            val t0 = System.currentTimeMillis()
            val topPaths = stage1.take(TOPK_PATHS).filter { it.second.isNotEmpty() }
            if (topPaths.isEmpty()) return RankedPaths(stage1.map { it.second }, logp)

            val source = dictionarySource(d, MAX_CANDIDATES)
            val pathSpanCands = ArrayList<List<List<ArcCandidate>>>(topPaths.size)
            val pathS1Scores = ArrayList<List<FloatArray>>(topPaths.size)
            val pathReqs = ArrayList<RefinerPathRequest>(topPaths.size)

            for ((_, candPath) in topPaths) {
                val spanCands = candPath.map { a ->
                    val spanRead = reading.substring(a.start, a.end)
                    val baseCands = source.candidates(reading, a.start, a.end).orEmpty()
                    val numSurf = if (spanRead.length >= 2) Numeral.parseCompound(spanRead) else null
                    val withNum = if (
                        numSurf != null &&
                        baseCands.size < refiner.maxCandidates &&
                        baseCands.none { it.surface == numSurf }
                    ) {
                        baseCands + ArcCandidate(numSurf, Numeral.DEFAULT_NUMERAL_COST)
                    } else {
                        baseCands
                    }
                    buildRefinerSpanCandidates(
                        chosen = a,
                        dictCandidates = withNum,
                        maxCandidates = refiner.maxCandidates,
                    )
                }
                val s1 = computeSpanLocalScores(
                    path = candPath,
                    spanCands = spanCands,
                    lm = lm,
                    logp = logp,
                    beta = BETA,
                )
                pathSpanCands.add(spanCands)
                pathS1Scores.add(s1)
                pathReqs.add(
                    RefinerPathRequest(
                        surfaces = candPath.map { it.surface },
                        spanReadings = candPath.map { reading.substring(it.start, it.end) },
                        candidates = spanCands.map { c -> c.map { it.surface } },
                    ),
                )
            }

            // Phase C: 上位経路を 1 回のバッチ forward で評価する
            val outs = refiner.refineBatch(
                context = context,
                rightContext = rightContext,
                paths = pathReqs,
            )

            var bestIdx = 0
            var bestScore = Float.NEGATIVE_INFINITY
            var bestApplied: RefinerApplyResult? = null
            for (idx in topPaths.indices) {
                val (costCenti, candPath) = topPaths[idx]
                val out = outs[idx]
                val applied = applySurfaceRefiner(
                    path = candPath,
                    spanCands = pathSpanCands[idx],
                    s1Scores = pathS1Scores[idx],
                    errProbs = out.errProbs,
                    candLogits = out.candLogits,
                    gammaCand = refiner.gammaCand,
                    userCost = USER_COST,
                )
                val sc = fusePathScore(
                    path = candPath,
                    spanCands = pathSpanCands[idx],
                    errLogits = out.errLogits,
                    candLogits = out.candLogits,
                    baseCost = costCenti / 100f,
                    pathLogit = out.pathLogit,
                    wCost = refiner.pathWCost,
                    wHead = refiner.pathWHead,
                    wErr = refiner.pathWErr,
                    wCand = refiner.pathWCand,
                )
                if (bestApplied == null || sc > bestScore) {
                    bestScore = sc
                    bestIdx = idx
                    bestApplied = applied
                }
            }
            val winner = bestApplied!!

            // 最良経路（修正反映済み）を先頭に置き、同一表記の経路は重複させない
            val merged = ArrayList<List<Arc>>(stage1.size + 1)
            val seen = HashSet<String>(stage1.size * 2)
            fun add(p: List<Arc>) {
                val key = buildString { for (a in p) append(a.surface) }
                if (seen.add(key)) merged.add(p)
            }
            if (bestIdx > 0 || winner.repairedCount > 0) add(winner.path)
            for ((_, p) in stage1) add(p)

            if (bestIdx > 0 || winner.repairedCount > 0) {
                Log.d(
                    "NayutaSurface",
                    "refiner winner=$bestIdx/${topPaths.size} repaired=${winner.repairedCount} reading=$reading " +
                        "best=${buildString { for (a in winner.path) append(a.surface) }} " +
                        "elapsed=${System.currentTimeMillis() - t0}ms",
                )
            }
            RankedPaths(merged, logp, winner)
        } catch (e: Throwable) {
            Log.e("NayutaSurface", "stage 2 refiner failed; using stage 1", e)
            RankedPaths(stage1.map { it.second }, logp)
        }
    }

    /**
     * 確定した語から薄い層を更新する。
     * 1 回の forward（W=1）で phi を取り、softmax 確率との差で w を SGD 更新する。
     */
    override fun learn(context: String, reading: String, candidates: List<String>, chosen: Int) {
        if (!com.nayuta.ime.NayutaSettings.onlineLearningEnabled) return
        if (reading.isEmpty() || candidates.size < 2 || chosen !in candidates.indices) return
        if (candidates.size > MAX_CANDIDATES) return
        val s = scorerOrNull() ?: return
        val l = learner(s)
        val span = BertScorer.SpanRequest(0, reading.length, candidates)
        val res = try {
            s.phiForSpan(context, reading, span, MAX_CANDIDATES, l.w)
        } catch (e: Throwable) {
            Log.e("NayutaOnline", "phi failed", e)
            null
        } ?: return

        val n = candidates.size
        var maxv = -1e9f
        for (k in 0 until n) {
            val v = res.logits[k] + res.extra[k]
            if (v > maxv) maxv = v
        }
        var sum = 0.0
        for (k in 0 until n) sum += Math.exp((res.logits[k] + res.extra[k] - maxv).toDouble())
        val probs = FloatArray(n) { k ->
            (Math.exp((res.logits[k] + res.extra[k] - maxv).toDouble()) / sum).toFloat()
        }
        val before = probs[chosen]
        val best = probs.indices.maxByOrNull { probs[it] } ?: 0
        l.update(res.phi, probs, chosen)
        // 学習前後の手応え（p が上がっていくか、上位との差が縮むか）を出す
        // 読みと変換結果そのものなので debug ビルドだけに出す
        Logging.d("NayutaOnline") {
            "learn reading=$reading chosen=${candidates[chosen]} p=%.4f top=${candidates[best]}"
                .format(before) +
                " gap=%.3f updates=%d".format(
                    (res.logits[best] + res.extra[best]) - (res.logits[chosen] + res.extra[chosen]),
                    l.updateCount,
                )
        }
    }

    companion object {
        /** ビーム幅（Python `eval_retrain_v4.BEAM` と同じ）。 */
        private const val BEAM = 32

        /**
         * 残す仮説数。端末は 1 回の forward で見るスパン数に直結するので、
         * dev 500 文で 48 が精度とレイテンシのバランス最良だった値。
         */
        private const val WANT = 48

        /**
         * スパン長上限。`lexicon.ndict` の `maxReadingLength`（= 24）と一致させる。
         * 16 だと 17〜24 文字の読みが原理的に変換できなかった（v4 の構造欠陥）。
         */
        private const val MAX_SPAN_LEN = 24

        private const val MAX_CANDIDATES = BertScorer.MAX_CANDIDATES

        /** 候補欄に返す最大件数（1 位 + 最大 8 件）。 */
        private const val MAX_SUGGESTIONS = 9

        /**
         * bigram 未観測ペアのペナルティ（1/100 nat 単位 = 1.0 nat）。
         *
         * dev 7387 文（`data/valid_v3.jsonl` から評価 4 セット重複除外）で
         * delta ∈ {1.0, 1.5} nat × beta ∈ {0.3, 0.4, 0.5} を総当たりした結果、
         * 1.0 nat が最良クラス（beta=0.5 で sent_acc 0.6135 / CER 0.0561、
         * 1.5 nat は 0.6131 / 0.0561）。差は 1〜2 文で McNemar p>0.4 のノイズ圏だが、
         * 500 文サブセットでも 1.0 nat が最良で、`logs/retrain_v4/tuned.json` の
         * device 行（delta=1.0）とも一致するためこれを採用する。
         */
        private const val GEN_DELTA = 100

        /**
         * BERT `logP` の重み。辞書コストは 1/100 nat 単位なので
         * `(-β·logP·100).toInt()` を足す。
         *
         * dev 7387 文では beta=0.5 が sent_acc 0.6135 / CER 0.0561 で、
         * beta=0.3（0.6116 / 0.0569）より精度・CER とも上。500 文サブセットでも
         * 0.5 が最良（0.6180）。beta=0.4 が更に微小に良い（0.6146 / 0.0564）が
         * 差は 2 文で McNemar p=0.48 のノイズ圏、かつ指定の探索範囲
         * {0.3, 0.5} 外なので 0.5 を採用する。
         */
        private const val BETA = 0.5f

        /** 2 段目 Phase C で 1 バッチ比較する上位経路数。 */
        private const val TOPK_PATHS = 4

        /** 旧自動丸暗記で混入した辞書内一般語を 1 回だけ掃除するフラグ。 */
        private const val USER_DICT_PRUNED_V1 = "pruned_auto_homophones_v1"

        /**
         * ユーザー辞書の候補コスト。0 なので通常の辞書より必ず優先され、
         * 再ランクでも bigram 連接コストに負けない（`rerank` が特別扱いする）。
         */
        private const val USER_COST = 0

        /**
         * 2 段目 Refiner の自動修正ゲート（`p_err >= 0.15` かつ `fused` 逆転）は
         * [REFINER_TAU_ERR_APPLY] / [REFINER_TAU_MARGIN] をそのまま使う。
         * モデルは Phase 2 `pretrained-2l` int8（`B=1` 1 パス）に置き換えたので、
         * Phase 1 の確信度ゲート（候補数・1 位 2 位マージン）は持たない。
         */
    }
}
