package com.nayuta.ime.converter.dict

/**
 * 変換の中核ロジック（Android 非依存の純 Kotlin）。
 *
 * [LatticeConverter] はここに書かれた処理を「アセットの読み込み」と「ONNX 推論」から
 * 切り離して呼ぶだけにしてある。こうしておくと JVM 単体テストで
 * `Context` も `.ndict` も ONNX も無しに、ラティス構築・ビーム探索・候補集合の構築・
 * `log_softmax` の振る舞いをそのまま検証できる。
 *
 * Python 側の `train/lattice_v4.py`（`build_arcs` / `beam_search` / `rerank_paths`）と
 * 同じ式・同じ定数を使うことを意図している。片方を直すときはもう片方も直すこと。
 */

/** ラティスの弧。[cost] は 1/100 nat 単位の i16 相当（辞書由来）。 */
internal class Arc(
    val start: Int,
    val end: Int,
    val surface: String,
    val cost: Int,
    val extra: Int = 0,
) {
    val total: Int get() = cost + extra

    override fun toString(): String = "Arc($start,$end,$surface,$cost+$extra)"
}

/** 辞書 1 スパン分の候補（表記と辞書コスト）。 */
internal class ArcCandidate(val surface: String, val cost: Int)

/**
 * ラティスを組むのに必要な最小限の辞書インターフェース。
 *
 * 実装は [Dictionary]（`.ndict` を mmap）と、テスト用の Map ベースの偽物の 2 つ。
 */
internal interface CandidateSource {
    /** `read[from, to)` の候補を**辞書コスト昇順**で返す。未登録なら null。 */
    fun candidates(read: String, from: Int, to: Int): List<ArcCandidate>?
}

/** bigram 連接コスト（1/100 nat）。未観測なら null。 */
internal interface BigramCost {
    fun cost(prev: String?, cur: String): Int?
}

/** スパンごとの BERT スコア供給元（`log_softmax` 済みの logP を返す）。 */
internal interface SpanScorer {
    /**
     * `[spans]` の各スパンについて、[surfaces] と同じ並びの logP を返す。
     * 行数は `spans.size`、各行の長さはそのスパンの候補数。
     */
    fun logProbs(context: String, reading: String, spans: List<SpanCandidates>): List<FloatArray>
}

/**
 * [Dictionary] を [CandidateSource] にする（`.ndict` は public、こちらは internal）。
 * [limit] は 1 スパンあたりに返す候補の上限（BERT の K=8 に合わせる）。
 */
internal fun dictionarySource(dictionary: Dictionary, limit: Int): CandidateSource =
    object : CandidateSource {
        override fun candidates(read: String, from: Int, to: Int): List<ArcCandidate>? {
            val idx = dictionary.indexOfReading(read, from, to)
            if (idx < 0) return null
            val cnt = minOf(dictionary.surfaceCountOf(idx), limit)
            if (cnt <= 0) return null
            return ArrayList<ArcCandidate>(cnt).apply {
                for (k in 0 until cnt) add(ArcCandidate(dictionary.surfaceOf(idx, k), dictionary.costOf(idx, k)))
            }
        }
    }

/** [BigramLM] を [BigramCost] にする。 */
internal fun bigramCost(lm: BigramLM): BigramCost = object : BigramCost {
    override fun cost(prev: String?, cur: String): Int? = lm.cost(prev, cur)
}

/** 1 スパン分の採点対象。[start] / [end] は読みの添字。 */
internal class SpanCandidates(
    val start: Int,
    val end: Int,
    val surfaces: List<String>,
)

/** ラティス構築の結果（開始位置 → 弧リスト）。 */
internal class Lattice(val n: Int, val byStart: Array<ArrayList<Arc>>) {
    fun arcsAt(i: Int): List<Arc> = byStart[i]
}

/**
 * ラティスを組む。
 *
 * * 辞書候補は 1 スパンあたり最大 [maxCandidates] 個（同一表記は 1 本に潰す）。
 * * ユーザー辞書の表記は [userCost]（既定 0）で必ず載せる。
 * * **重複する未知語 1 文字弧は足さない**: `(i, i+1)` に既に同じ表記（= ひらがな本人）の
 *   弧がある場合、未知語弧を足すと bigram 生成で連接コストが弧コストを置換して
 *   完全同コストのクローンになり、ビームが重複仮説で埋まる。
 *   辞書に 1 文字読みのエントリがあっても、その表記にひらがな本人が含まれない場合
 *   （例: `あ` → `亜`）は到達不能を避けるため未知語弧を足す。
 * * 英語弧はここでは作らない（候補欄側で読み全体一致のときだけ足す）。
 */
internal fun buildLattice(
    read: String,
    source: CandidateSource,
    maxSpanLen: Int,
    maxCandidates: Int,
    unknownCost: Int,
    userEntries: (String) -> List<String> = { emptyList() },
    userCost: Int = 0,
): Lattice {
    val n = read.length
    val byStart = Array(n) { ArrayList<Arc>() }

    for (i in 0 until n) {
        val limit = minOf(n, i + maxSpanLen)
        val spanSeen = HashMap<Int, HashSet<String>>()
        var j = i + 1
        while (j <= limit) {
            val seen = spanSeen.getOrPut(j) { HashSet() }
            val cands = source.candidates(read, i, j)
            if (cands != null) {
                var added = 0
                for (c in cands) {
                    if (added >= maxCandidates) break
                    if (!seen.add(c.surface)) continue
                    byStart[i].add(Arc(i, j, c.surface, c.cost))
                    added++
                }
            }
            if (j - i >= 2) {
                val numSurf = Numeral.parseCompound(read.substring(i, j))
                if (numSurf != null && seen.size < maxCandidates && seen.add(numSurf)) {
                    byStart[i].add(Arc(i, j, numSurf, Numeral.DEFAULT_NUMERAL_COST))
                }
            }
            for (u in userEntries(read.substring(i, j))) {
                // 同じ表記が辞書側にもあるときは、弧を 2 本にするのではなく
                // 既存の弧のコストをユーザー辞書のコストに差し替える（最優先を保証）。
                val existing = byStart[i].indexOfFirst { it.end == j && it.surface == u }
                if (existing >= 0) {
                    byStart[i][existing] = Arc(i, j, u, userCost)
                } else {
                    byStart[i].add(Arc(i, j, u, userCost))
                }
            }
            j++
        }

        // 未知語 1 文字弧。同じ表記（= ひらがな本人）が既に (i, i+1) にあれば足さない。
        val ch = read.substring(i, i + 1)
        val hasSame1Char = byStart[i].any { it.end == i + 1 && it.surface == ch }
        if (!hasSame1Char) byStart[i].add(Arc(i, i + 1, ch, unknownCost))
    }
    return Lattice(n, byStart)
}

/** ビーム探索の 1 状態。 */
internal class Hyp(
    val cost: Int,
    val surface: String,
    val arcs: List<Arc>,
)

/**
 * 辞書コスト + bigram 連接コストのビーム探索。
 *
 * 遷移コストは Python `beam_search`（`dedup=False, extra=None`）と一致させる:
 * * 文頭（`prev == null`）: `arc.total`（`+delta` しない）
 * * `lm != null`: 観測ペアは `lm.cost(prev, cur)` に**置換**、未観測は `arc.total + delta`
 * * `lm == null`: `arc.total`（unigram）
 *
 * ただしユーザー辞書弧（`arc.cost == userCost`）は bigram で上書きしない。
 * 登録した表記が連接コストで負けると「ユーザー辞書は最優先」の仕様が壊れるため。
 *
 * 各位置のバケツは `beam` 本に絞る。絞るときは出力文字列が一致する仮説を 1 本に
 * まとめるので、同コストのクローンでビームが埋まって別候補が落ちることはない。
 */
internal fun nbest(
    n: Int,
    byStart: Array<ArrayList<Arc>>,
    beam: Int,
    want: Int,
    lm: BigramCost? = null,
    delta: Int = 0,
    userCost: Int = 0,
): List<List<Arc>> {
    if (n <= 0) return emptyList()
    val beams = Array(n + 1) { ArrayList<Hyp>() }
    beams[0].add(Hyp(0, "", emptyList()))

    for (i in 0 until n) {
        val cur = beams[i]
        if (cur.isEmpty()) continue
        for (h in trimBeam(cur, beam)) {
            val prev = h.arcs.lastOrNull()?.surface
            for (arc in byStart[i]) {
                val step = when {
                    arc.cost == userCost -> arc.total
                    prev == null -> arc.total
                    lm != null -> lm.cost(prev, arc.surface) ?: (arc.total + delta)
                    else -> arc.total
                }
                beams[arc.end].add(Hyp(h.cost + step, h.surface + arc.surface, h.arcs + arc))
            }
        }
    }

    val last = beams[n]
    if (last.isEmpty()) return emptyList()
    last.sortBy { it.cost }
    val out = ArrayList<List<Arc>>(want)
    val seen = HashSet<String>()
    for (h in last) {
        if (!seen.add(h.surface)) continue
        out.add(h.arcs)
        if (out.size >= want) break
    }
    return out
}

/**
 * バケツを `beam` 本に絞る。
 *
 * 最終的な出力文字列が同じになる仮説は、どの分割でそうなったかに係わらず
 * 変換結果として区別できないので、安い方を残して 1 本にまとめる。
 * これで、連接コストが弧コストを置換して完全同コストになったクローンで
 * ビームが埋まり、別の表記の候補が落ちる事故を防ぐ。
 */
private fun trimBeam(states: MutableList<Hyp>, beam: Int): List<Hyp> {
    val sorted = states.sortedBy { it.cost }
    val out = ArrayList<Hyp>(minOf(beam, sorted.size))
    val seen = HashSet<String>()
    for (h in sorted) {
        if (out.size >= beam) break
        if (seen.add(h.surface)) out.add(h)
    }
    return out
}

/**
 * 採点対象のスパン集合を作る。
 *
 * 1. `paths` に出現した表記を優先して入れる
 *    （ユーザー辞書語や未知語 1 文字が必ず採点され、`WORST_LOGPROB` に落ちないように）
 * 2. 残りの枠を辞書の top-[maxCandidates] 候補で埋める（重複除去）
 *
 * これで v4a の学習分布（辞書 top-8 全候補での `log_softmax`）と揃う。
 * ONNX の候補軸は 8 固定なので、テンソル形状は変わらず計算コストも増えない。
 */
internal fun buildSpanSurfaces(
    paths: List<List<Arc>>,
    read: String,
    source: CandidateSource,
    maxCandidates: Int,
): LinkedHashMap<Long, ArrayList<String>> {
    val spans = LinkedHashMap<Long, ArrayList<String>>()
    for (path in paths) {
        for (a in path) {
            val key = spanKey(a.start, a.end)
            val list = spans.getOrPut(key) { ArrayList(maxCandidates) }
            if (list.size < maxCandidates && !list.contains(a.surface)) list.add(a.surface)
        }
    }
    for ((key, list) in spans) {
        val st = (key / KEY_STRIDE).toInt()
        val en = (key % KEY_STRIDE).toInt()
        val cands = source.candidates(read, st, en) ?: continue
        for (c in cands) {
            if (list.size >= maxCandidates) break
            if (list.contains(c.surface)) continue
            list.add(c.surface)
        }
    }
    return spans
}

/** スパンキー（`start * 1000 + end`）。読みは 1000 文字未満を前提にする。 */
internal const val KEY_STRIDE = 1000L

internal fun spanKey(start: Int, end: Int): Long = start.toLong() * KEY_STRIDE + end

/** 行の有効部分（先頭 [n] 個）だけの log softmax。 */
internal fun logSoftmax(row: FloatArray, n: Int): FloatArray {
    if (n <= 0) return row
    var maxv = -1e9f
    for (j in 0 until n) if (row[j] > maxv) maxv = row[j]
    var sum = 0.0
    for (j in 0 until n) sum += Math.exp((row[j] - maxv).toDouble())
    val lse = maxv + Math.log(sum).toFloat()
    return FloatArray(row.size) { j -> if (j < n) row[j] - lse else WORST_LOGPROB_RAW }
}

/** 再ランクの発散防止用。仮説に候補が無かったときの代替 logP。 */
internal const val WORST_LOGPROB_RAW = -6.0f

/**
 * 後段再ランク。`bigram 連接コスト + (-beta · logP · 100)` の和で並べ替える。
 *
 * * ユーザー辞書弧は連接コストにも BERT 罰則にも負けない（[userCost] 固定）。
 * * `logP` が採点対象に無い表記は [worstLogProb] に落とす（従来挙動）。
 *
 * @param beta 実測で決めた校正値（`logs/retrain_v4/tuned.json` の device 行）。
 */
internal fun rerank(
    paths: List<List<Arc>>,
    logp: Map<Long, Map<String, Float>>,
    lm: BigramCost?,
    beta: Float,
    userCost: Int = 0,
    worstLogProb: Float = WORST_LOGPROB_RAW,
): List<List<Arc>> =
    rerankScored(paths, logp, lm, beta, userCost, worstLogProb).map { it.second }

/**
 * 後段再ランクのコスト付き版。`Pair(stage1CostInCentiNat, path)` の昇順リストを返す。
 * 2 段目の確信度ゲート（1 位と 2 位のコスト差）とスコア統合に使う。
 */
internal fun rerankScored(
    paths: List<List<Arc>>,
    logp: Map<Long, Map<String, Float>>,
    lm: BigramCost?,
    beta: Float,
    userCost: Int = 0,
    worstLogProb: Float = WORST_LOGPROB_RAW,
): List<Pair<Int, List<Arc>>> {
    val scored = ArrayList<Pair<Int, List<Arc>>>(paths.size)
    for (path in paths) {
        var c = 0
        var prev: String? = null
        for (a in path) {
            if (a.cost == userCost) {
                // ユーザー辞書は最優先: 連接コストでも BERT 罰則でも負けさせない。
                c += userCost
                prev = a.surface
                continue
            }
            c += lm?.cost(prev, a.surface) ?: a.cost
            val lp = logp[spanKey(a.start, a.end)]?.get(a.surface) ?: worstLogProb
            c += (-beta * lp * 100f).toInt()
            prev = a.surface
        }
        scored.add(Pair(c, path))
    }
    scored.sortBy { it.first }
    return scored
}

/** 2 段目表記文リランクの結果。 */
internal data class SurfaceRerankResult(
    val paths: List<List<Arc>>,
    /** 確信度ゲートを通過して 2 段目モデルを実行したか。 */
    val triggered: Boolean,
)

/**
 * 確信度ゲート付きの 2 段目表記文リランク（純 Kotlin・テスト容易）。
 *
 * 1. 表記文字列ごとに最小コストの経路だけ残す（重複除去）
 * 2. 候補数 <= 1、または 1 位がユーザー辞書語を含む場合は 2 段目をスキップ
 * 3. `marginThreshold > 0` かつ `cost[1] - cost[0] >= marginThreshold`（1 段目が十分確信）
 *    の場合も 2 段目をスキップして省電力を保つ
 * 4. 接戦時のみ上位 [topK] 候補を [scorer] で採点し、`stage1Cost - (gamma * score * 100)` で並べ替える
 */
internal fun rerankBySurface(
    scoredPaths: List<Pair<Int, List<Arc>>>,
    topK: Int,
    marginThreshold: Int,
    gamma: Float,
    userCost: Int = 0,
    scorer: (List<String>) -> FloatArray,
): SurfaceRerankResult {
    if (scoredPaths.isEmpty()) return SurfaceRerankResult(emptyList(), triggered = false)

    // 呼び出し側の並びに依存しないよう、1 段目コストの昇順に直してから重複除去する。
    // これで「同じ表記の分割違いは最小コストの 1 件だけ残る」ことが保証される。
    val ordered = scoredPaths.sortedBy { it.first }

    // 表記文字列で重複除去（最小コストの経路を残す）
    val unique = ArrayList<Triple<String, Int, List<Arc>>>(ordered.size)
    val seen = HashSet<String>(ordered.size * 2)
    for ((cost, path) in ordered) {
        val surface = buildString { for (a in path) append(a.surface) }
        if (seen.add(surface)) {
            unique.add(Triple(surface, cost, path))
        }
    }

    if (unique.size <= 1) {
        return SurfaceRerankResult(unique.map { it.third }, triggered = false)
    }

    // 1 位経路にユーザー辞書語が含まれる場合は最優先仕様を守るため 2 段目をスキップ
    if (unique[0].third.any { it.cost == userCost }) {
        return SurfaceRerankResult(unique.map { it.third }, triggered = false)
    }

    // 確信度ゲート: 1 位と 2 位のコスト差が閾値以上ならスキップして省電力を保つ。
    // `marginThreshold <= 0` は「常に 2 段目を走らせる」指定として扱う。
    val margin = unique[1].second - unique[0].second
    if (marginThreshold > 0 && margin >= marginThreshold) {
        return SurfaceRerankResult(unique.map { it.third }, triggered = false)
    }

    val k = minOf(topK.coerceAtLeast(2), unique.size)
    val head = unique.subList(0, k)
    val scores = scorer(head.map { it.first })
    if (scores.size < k) {
        return SurfaceRerankResult(unique.map { it.third }, triggered = false)
    }

    val rescored = ArrayList<Pair<Int, List<Arc>>>(k)
    for (i in 0 until k) {
        val (_, stage1Cost, path) = head[i]
        val finalCost = if (path.any { it.cost == userCost }) {
            stage1Cost
        } else {
            stage1Cost - (gamma * scores[i] * 100f).toInt()
        }
        rescored.add(Pair(finalCost, path))
    }
    rescored.sortBy { it.first }

    val out = ArrayList<List<Arc>>(unique.size)
    for (p in rescored) out.add(p.second)
    for (i in k until unique.size) out.add(unique[i].third)
    return SurfaceRerankResult(out, triggered = true)
}

// ----------------------------------------------------------------------
// 2 段目 表記 Refiner（Phase 2・B=1）の統合ロジック
// ----------------------------------------------------------------------
//
// Python 側の `train/build_refiner_data.py`（局所スコア `s1_local` の組み立て）と
// `train/eval_surface_refiner.py`（自動修正ゲート）を、端末の純 Kotlin に写したもの。
// 片方を直すときはもう片方も直すこと。

/** 自動修正を発火させる `p_err` の下限（`tau_err_apply`）。 */
internal const val REFINER_TAU_ERR_APPLY = 0.15f

/** 自動修正に必要な `fused` の逆転幅（`tau_margin`）。0 は「上回れば適用」。 */
internal const val REFINER_TAU_MARGIN = 0.0f

/** Step 2-A 曖昧語フォーカス（ベータ）で「誤り候補」とみなす `p_err` の閾値（`tau_ux`）。 */
internal const val REFINER_AMBIGUITY_ERR_THRESHOLD = 0.25f

/** `logP` が採点対象に無い候補へ与える既定値（nat）。1 段目本体と同じ。 */
internal const val REFINER_DEFAULT_LOGP = -6.0f

/**
 * 1 文節分の Refiner 候補列を組む（`build_refiner_data._span_candidates` と同一）。
 *
 * 辞書候補をコスト昇順で最大 [maxCandidates] 件取り、[chosen] の表記が含まれなければ
 * 末尾に足す（上限を超えるときは末尾と置き換える）。
 */
internal fun buildRefinerSpanCandidates(
    chosen: Arc,
    dictCandidates: List<ArcCandidate>,
    maxCandidates: Int,
): List<ArcCandidate> {
    if (maxCandidates <= 0) return emptyList()
    val out = ArrayList<ArcCandidate>(maxCandidates)
    val seen = HashSet<String>()
    for (c in dictCandidates.sortedBy { it.cost }) {
        if (out.size >= maxCandidates) break
        if (!seen.add(c.surface)) continue
        out.add(c)
    }
    if (chosen.surface !in seen) {
        if (out.size >= maxCandidates) out.removeAt(out.size - 1)
        out.add(ArcCandidate(chosen.surface, chosen.cost))
    }
    return out
}

/**
 * `conn(prev, cur)`。bigram 未登録（および BOS）は**後続語の unigram コスト**へ
 * フォールバックする。戻り値は nat 単位（辞書は 1/100 nat なので 100 で割る）。
 */
private fun connCost(lm: BigramCost?, prev: String?, cur: String, curUnigram: Int): Float {
    val v = if (prev == null) null else lm?.cost(prev, cur)
    return (v ?: curUnigram) / 100f
}

/**
 * 各候補の局所スコア `s1_local(w, j)` を計算する（nat 単位・大きいほど良い）。
 *
 * ```
 * local_cost(w, j) = conn(prev, c_j) + conn(c_j, next) - beta * logp(w, c_j)
 * s1_local(w, j)   = -local_cost(w, j)
 * ```
 *
 * 隣接文節は [path] の採用表記で固定する（先頭は左項なし、末尾は右項なし）。
 */
internal fun computeSpanLocalScores(
    path: List<Arc>,
    spanCands: List<List<ArcCandidate>>,
    lm: BigramCost?,
    logp: Map<Long, Map<String, Float>>?,
    beta: Float,
    keyStride: Long = KEY_STRIDE,
): List<FloatArray> {
    val out = ArrayList<FloatArray>(path.size)
    for (w in path.indices) {
        val cands = spanCands.getOrElse(w) { emptyList() }
        val prev = if (w > 0) path[w - 1].surface else null
        val next = if (w + 1 < path.size) path[w + 1].surface else null
        // 右接続項は「次文節の採用表記」の辞書コストを unigram フォールバックに使う
        val nextUnigram = if (next == null) 0 else {
            spanCands.getOrNull(w + 1)?.firstOrNull { it.surface == next }?.cost ?: 0
        }
        val lp = logp?.get(path[w].start.toLong() * keyStride + path[w].end)

        val scores = FloatArray(cands.size)
        for (j in cands.indices) {
            val c = cands[j]
            var local = connCost(lm, prev, c.surface, c.cost)
            if (next != null) local += connCost(lm, c.surface, next, nextUnigram)
            local -= beta * (lp?.get(c.surface) ?: REFINER_DEFAULT_LOGP)
            scores[j] = -local
        }
        out.add(scores)
    }
    return out
}

/** 2 段目 Refiner を適用した結果。 */
internal class RefinerApplyResult(
    /** 自動修正を反映した経路（修正が無ければ入力と同じ）。 */
    val path: List<Arc>,
    /** 各文節の誤変換確率 `p_err(w)`。 */
    val errProbs: FloatArray,
    /** 各文節の統合スコア `fused(w, j)`（表記 → 値）。単語モードの候補順に使う。 */
    val fusedScores: List<Map<String, Float>>,
    /** 自動修正した文節数。 */
    val repairedCount: Int,
)

/**
 * Refiner の出力を経路へ反映する（`eval_surface_refiner.condition_surface` の Pass 1 側と同一）。
 *
 * 各文節で `fused(w, j) = s1_scores[w][j] + gamma_cand * cand_logits[w][j]` を作り、
 *
 * * ユーザー辞書弧（`cost == userCost`）は絶対に書き換えない
 * * 有効候補が 2 件未満ならスキップ
 * * `p_err(w) < tauErrApply` ならスキップ
 * * `fused` 最大の候補が現在の表記より `tauMargin` 以上良ければ差し替える
 *
 * @param candLogits モデルの `cand_logits`（各文節 `K` 件、[spanCands] と同じ添字）
 */
internal fun applySurfaceRefiner(
    path: List<Arc>,
    spanCands: List<List<ArcCandidate>>,
    s1Scores: List<FloatArray>,
    errProbs: FloatArray,
    candLogits: Array<FloatArray>,
    gammaCand: Float,
    tauErrApply: Float = REFINER_TAU_ERR_APPLY,
    tauMargin: Float = REFINER_TAU_MARGIN,
    userCost: Int = 0,
): RefinerApplyResult {
    val fusedScores = ArrayList<Map<String, Float>>(path.size)
    // 修正しない文節は元の弧をそのまま残す（文節数・並びを変えない）
    val out = ArrayList<Arc>(path)
    var repaired = 0

    for (w in path.indices) {
        val arc = path[w]
        val cands = spanCands.getOrElse(w) { emptyList() }
        val s1 = s1Scores.getOrNull(w) ?: FloatArray(0)
        val logits = candLogits.getOrNull(w) ?: FloatArray(0)

        // 有効候補（表記が空でなく、スコアが揃っている添字だけ）
        val valid = ArrayList<Int>(cands.size)
        val fused = FloatArray(cands.size)
        for (j in cands.indices) {
            if (cands[j].surface.isBlank()) continue
            if (j >= s1.size || j >= logits.size) continue
            fused[j] = s1[j] + gammaCand * logits[j]
            valid.add(j)
        }
        fusedScores.add(
            LinkedHashMap<String, Float>(valid.size * 2).apply {
                for (j in valid) put(cands[j].surface, fused[j])
            },
        )

        val p = errProbs.getOrNull(w) ?: continue
        if (arc.cost == userCost) continue
        if (valid.size < 2) continue
        if (p < tauErrApply) continue

        var bestJ = valid[0]
        for (j in valid) if (fused[j] > fused[bestJ]) bestJ = j
        val curJ = cands.indexOfFirst { it.surface == arc.surface }
        if (curJ < 0 || bestJ == curJ) continue
        // 現在の表記が有効候補から外れている（空表記など）場合は比べようがないので触らない
        if (curJ !in valid) continue
        if (fused[bestJ] - fused[curJ] < tauMargin) continue

        out[w] = Arc(arc.start, arc.end, cands[bestJ].surface, cands[bestJ].cost)
        repaired++
    }

    return RefinerApplyResult(
        path = if (repaired == 0) path else out,
        errProbs = errProbs,
        fusedScores = fusedScores,
        repairedCount = repaired,
    )
}

/** `log(sigmoid(x))` を数値安定に計算する（Python `F.logsigmoid` と同一）。 */
internal fun logSigmoid(x: Float): Float =
    if (x >= 0f) {
        -kotlin.math.ln(1.0 + kotlin.math.exp(-x.toDouble())).toFloat()
    } else {
        x - kotlin.math.ln(1.0 + kotlin.math.exp(x.toDouble())).toFloat()
    }

/**
 * 1 経路の Phase C 融合スコアを計算する（Python `surface_refiner.fuse_path_scores` と同一）。
 *
 * ```
 * score = -wCost * baseCost + wHead * pathLogit
 *       + wErr * Σ_w log σ(-errLogits[w])
 *       + wCand * Σ_{w: validCount>=2} log p(candPred[w])
 * ```
 */
internal fun fusePathScore(
    path: List<Arc>,
    spanCands: List<List<ArcCandidate>>,
    errLogits: FloatArray,
    candLogits: Array<FloatArray>,
    baseCost: Float,
    pathLogit: Float = 0f,
    wCost: Float = 1.0f,
    wHead: Float = 1.0f,
    wErr: Float = 0.5f,
    wCand: Float = 0.5f,
): Float {
    var sErr = 0.0
    var sCand = 0.0
    for (w in path.indices) {
        if (w < errLogits.size) {
            sErr += logSigmoid(-errLogits[w]).toDouble()
        }
        val cands = spanCands.getOrElse(w) { emptyList() }
        val logits = candLogits.getOrNull(w) ?: continue
        val k = logits.size
        val validIdx = ArrayList<Int>(k)
        for (j in 0 until minOf(cands.size, k)) {
            if (cands[j].surface.isNotBlank()) validIdx.add(j)
        }
        if (validIdx.size < 2) continue
        val predIdx = cands.indexOfFirst { it.surface == path[w].surface }
        if (predIdx !in validIdx) continue

        var maxLogit = Double.NEGATIVE_INFINITY
        for (j in validIdx) {
            val v = logits[j].toDouble()
            if (v > maxLogit) maxLogit = v
        }
        var sumExp = 0.0
        for (j in validIdx) {
            sumExp += kotlin.math.exp(logits[j].toDouble() - maxLogit)
        }
        val logSumExp = maxLogit + kotlin.math.ln(sumExp)
        sCand += logits[predIdx].toDouble() - logSumExp
    }
    return -wCost * baseCost + wHead * pathLogit + wErr * sErr.toFloat() + wCand * sCand.toFloat()
}

// ----------------------------------------------------------------------
// 単語ごとの変換モード（候補列の組み立て・曖昧さの評価・巡回ナビゲーション）
// ----------------------------------------------------------------------

/**
 * 辞書候補を**辞書コスト昇順**に並べ直す。
 *
 * `lexicon.ndict` は同一読み内のエントリを Unicode 順で持っており、コスト順ではない
 * （例: `くうこう` の 0 番目が `空孔`、`ちゃくりく` の 0 番目が `ちゃく陸`）。
 * 並べ直さずに候補欄へ出すと「変換」を押した瞬間に誤変換へ飛ぶので、必ず通す。
 *
 * 同コストのときは安定ソートなので `.ndict` の並び（Unicode 順）が保たれる。
 */
internal fun sortCandidatesByCost(cands: List<ArcCandidate>): List<ArcCandidate> =
    cands.sortedBy { it.cost }

/** ひらがなをカタカナにする（長音などはそのまま）。 */
internal fun hira2kata(s: String): String = buildString {
    for (ch in s) {
        val o = ch.code
        append(if (o in 0x3041..0x3096) (o + 0x60).toChar() else ch)
    }
}

/**
 * 単語 1 語分の表記候補を組む（[LatticeConverter.segments] と [LatticeConverter.candidatesFor] 用）。
 *
 * **0 番目は必ず [chosenSurface]**（＝ライブ変換が採用した表記）。これが単語モードで
 * 「変換を押した瞬間に文が崩れる」バグの根本対策になる。
 *
 * 2 番目以降は ユーザー辞書 → 英語 → スパン候補（BERT `logP` 降順、スコア無しは
 * 辞書コスト昇順） → カタカナ → ひらがな の順で、重複は除く。
 *
 * @param spanCandidates 同一スパンの辞書候補（未ソートでよい。ここで並べ直す）
 * @param logp 1 段目 BERT の `log_softmax` 済み対数確率（候補が採点対象に無ければ null）
 * @param refinerScores 2 段目 Refiner の統合スコア `fused`（あれば表記 → 値の降順で並べる）
 * @param deferredUserCandidates 先頭固定しないユーザー辞書の語（スパン候補の後ろに置く）
 */
internal fun buildSegmentCandidates(
    chosenSurface: String,
    userCandidates: List<String>,
    englishCandidate: String?,
    spanCandidates: List<ArcCandidate>,
    logp: Map<String, Float>?,
    reading: String,
    refinerScores: Map<String, Float>? = null,
    deferredUserCandidates: List<String> = emptyList(),
): List<String> {
    val out = LinkedHashSet<String>()
    if (chosenSurface.isNotEmpty()) out.add(chosenSurface)
    for (u in userCandidates) if (u.isNotEmpty()) out.add(u)
    englishCandidate?.let { if (it.isNotEmpty()) out.add(it) }

    // 2 段目 Refiner の統合スコアがあるときはそれを最優先にし、次に BERT の logP、
    // 最後に辞書コスト昇順で並べる。スコア無しは最も低い扱い。
    val ordered = if (refinerScores != null) {
        spanCandidates
            .filter { it.surface.isNotEmpty() }
            .sortedWith(
                compareByDescending<ArcCandidate> {
                    refinerScores[it.surface] ?: Float.NEGATIVE_INFINITY
                }
                    .thenByDescending { logp?.get(it.surface) ?: Float.NEGATIVE_INFINITY }
                    .thenBy { it.cost },
            )
    } else {
        // BERT の logP が高い順。採点対象外（スコア無し）は最も低い扱いにして、
        // 同じ「スコア無し」同士は辞書コストの安い順に並べる。
        spanCandidates
            .filter { it.surface.isNotEmpty() }
            .sortedWith(
                compareByDescending<ArcCandidate> { logp?.get(it.surface) ?: Float.NEGATIVE_INFINITY }
                    .thenBy { it.cost },
            )
    }
    for (c in ordered) out.add(c.surface)

    // 先頭固定をやめたユーザー辞書の語は、文脈判定の結果より後ろに置く（#37）。
    for (u in deferredUserCandidates) if (u.isNotEmpty()) out.add(u)

    out.add(hira2kata(reading))
    out.add(reading)
    return out.toList()
}

/** 曖昧とみなす統合スコア差の閾値（nat）。 */
internal const val AMBIGUITY_MARGIN = 2.5f

/**
 * 1 語が「曖昧（誤変換の可能性がある）」かを判定する。
 *
 * 統合スコアは `score(c) = -(c.cost / 100) + beta * logp(c)`（`logp` が無ければ辞書コストのみ）。
 * `chosen`（採用表記）と「それ以外の最良候補」の差 `margin` が [marginThreshold] 未満なら
 * 接戦とみなして曖昧とする。
 *
 * 戻り値は `(ambiguous, ambiguityScore)` で、`ambiguityScore = -margin`
 * （接戦・逆転に近いほど大きい）。除外条件に当てはまる語は
 * `ambiguous = false`, `ambiguityScore = -Infinity`（フォールバック先比較で絶対に選ばれない）。
 *
 * 除外条件:
 * * ユーザー辞書弧（`chosenCost == userCost`）— 利用者の登録は常に正
 * * 同一スパンの候補が 1 個以下 — 迷いようがない
 * * 1 文字のひらがな（助詞 `は/の/に/を/が` 等）— 候補を出しても邪魔なだけ
 *
 * @param refinerErrProb 2 段目 Refiner の `p_err(w)`。指定すると上の除外条件だけを
 *   先に判定したうえで、1 段目マージン方式の代わりに `p_err >= [refinerErrThreshold]`
 *   を使う（変換後の漢字文脈を踏まえた誤り検出）。`null` なら従来のマージン判定。
 */
internal fun evaluateSegmentAmbiguity(
    chosenSurface: String,
    chosenCost: Int,
    userCost: Int,
    spanCandidates: List<ArcCandidate>,
    logp: Map<String, Float>?,
    beta: Float,
    marginThreshold: Float = AMBIGUITY_MARGIN,
    refinerErrProb: Float? = null,
    refinerErrThreshold: Float = REFINER_AMBIGUITY_ERR_THRESHOLD,
): Pair<Boolean, Float> {
    if (chosenCost == userCost) return false to Float.NEGATIVE_INFINITY

    val distinct = ArrayList<String>(spanCandidates.size)
    for (c in spanCandidates) if (c.surface !in distinct) distinct.add(c.surface)
    if (distinct.size <= 1) return false to Float.NEGATIVE_INFINITY

    if (chosenSurface.length == 1 && chosenSurface[0] in '\u3041'..'\u3096') {
        return false to Float.NEGATIVE_INFINITY
    }

    // 2 段目 Refiner があれば、その誤り確率をそのまま曖昧度として使う
    if (refinerErrProb != null) {
        return (refinerErrProb >= refinerErrThreshold) to refinerErrProb
    }

    fun score(surface: String): Float {
        val cost = spanCandidates.firstOrNull { it.surface == surface }?.cost ?: chosenCost
        val base = -(cost / 100f)
        val lp = logp?.get(surface) ?: return base
        return base + beta * lp
    }

    val chosenScore = score(chosenSurface)
    var altScore = Float.NEGATIVE_INFINITY
    for (s in distinct) {
        if (s == chosenSurface) continue
        val sc = score(s)
        if (sc > altScore) altScore = sc
    }
    if (altScore == Float.NEGATIVE_INFINITY) return false to Float.NEGATIVE_INFINITY

    val margin = chosenScore - altScore
    return (margin < marginThreshold) to -margin
}

/**
 * 単語モードに入ったときの最初の選択位置。
 *
 * ベータ OFF は従来どおり先頭（0）。ベータ ON は**最初の曖昧な語**へ飛び、
 * 曖昧な語が 1 つも無ければ [scores] が最大の語（すべて `-Infinity` なら 0）に置く。
 */
internal fun initialSegmentIndex(
    ambiguous: List<Boolean>,
    scores: List<Float>,
    betaEnabled: Boolean,
): Int {
    if (!betaEnabled || ambiguous.isEmpty()) return 0
    val first = ambiguous.indexOfFirst { it }
    if (first >= 0) return first
    var best = 0
    var bestScore = Float.NEGATIVE_INFINITY
    for (i in scores.indices) {
        if (i >= ambiguous.size) break
        if (scores[i] > bestScore) {
            bestScore = scores[i]
            best = i
        }
    }
    return best
}

/**
 * 確定したときの次の選択位置。`null` は「もう後ろに曖昧な語が無い＝全文確定」。
 *
 * ベータ OFF は従来どおり 1 語ずつ後ろへ進む。ベータ ON は次の曖昧な語だけを巡回する
 * （自信のある語は飛ばすので、確定キーだけで曖昧な語だけを直していける）。
 */
internal fun nextSegmentIndex(
    current: Int,
    ambiguous: List<Boolean>,
    betaEnabled: Boolean,
): Int? {
    if (!betaEnabled) return if (current < ambiguous.size - 1) current + 1 else null
    var i = current + 1
    while (i < ambiguous.size) {
        if (ambiguous[i]) return i
        i++
    }
    return null
}
