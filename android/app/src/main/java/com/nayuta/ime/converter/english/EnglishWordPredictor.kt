package com.nayuta.ime.converter.english

import android.content.Context
import android.util.Log
import com.nayuta.ime.R
import java.io.BufferedReader
import java.io.InputStreamReader
import java.util.Locale
import kotlin.math.abs
import kotlin.math.min

/**
 * 英字入力向けの軽量オフライン単語予測・簡易スペル補完エンジン。
 *
 * - 頻度順の頻出英単語リストを先頭文字バケットに保持し、プレフィックス一致を高速検索する
 * - 一致数が足りない場合は Damerau-Levenshtein 距離 1（1 文字誤り・抜け・余分・隣接転置）
 *   による簡易スペル補完を行う
 * - 入力文字列の大文字/小文字パターン（Title Case / ALL CAPS）を候補へ引き継ぐ
 * - プライバシー保護のため、パスワード欄等では呼び出し側が実行・学習をスキップする
 *
 * 外部ライブラリ・ネットワーク通信は一切使わない。[suggest] は辞書全体（数千語）を
 * 走査しても 1 クエリ 3ms 未満で返るため、キー入力のたびに呼んでよい。
 */
class EnglishWordPredictor(
    wordsByFrequency: List<String>,
) {

    /** 辞書 1 語分。`text` は表示用の固有表記（`I` / `GitHub` 等）、`lower` は検索キー。 */
    private class Entry(
        val text: String,
        val lower: String,
        var rank: Int,
    )

    /** スコア付きの候補。並べ替えのためだけに使う。 */
    private class Scored(
        val entry: Entry,
        val score: Float,
    )

    /** 先頭文字ごとの頻度順エントリ。プレフィックス一致はここだけ見ればよい。 */
    private val buckets: MutableMap<Char, MutableList<Entry>> = HashMap()

    /** 全エントリ（簡易スペル補完の走査用）。 */
    private val entries: MutableList<Entry> = ArrayList()

    /** 小文字表記 → エントリ。重複登録の防止と採用語の加点に使う。 */
    private val byLower: MutableMap<String, Entry> = HashMap()

    /** ユーザーが採用した回数（小文字キー）。セッション内のみの軽量学習。 */
    private val acceptedCounts: MutableMap<String, Int> = HashMap()

    private var nextRank: Int = 0

    init {
        for (word in wordsByFrequency) addWord(word)
    }

    /**
     * [prefix] に対する予測・補完候補を最大 [limit] 件返す。
     *
     * @param prefix 現在の入力中単語（例: "hel", "Hel", "teh"）
     * @param limit 最大返却件数（既定 5）
     */
    fun suggest(prefix: String, limit: Int = 5): List<String> {
        if (limit <= 0) return emptyList()
        val raw = prefix.trim()
        // 空・長すぎる入力・英字を含まない入力は候補を出さない
        if (raw.isEmpty() || raw.length > MAX_QUERY_LENGTH) return emptyList()
        if (raw.none { it.isAsciiLetter() }) return emptyList()

        val lower = raw.lowercase(Locale.ROOT)
        val pattern = CasePattern.of(raw)

        val prefixMatches = ArrayList<Scored>()

        // 第 1 段階: 先頭文字バケット内のプレフィックス一致
        val bucket = buckets[lower[0]]
        if (bucket != null) {
            for (entry in bucket) {
                if (!entry.lower.startsWith(lower)) continue
                var score = baseScore(entry) + acceptedBoost(entry.lower)
                if (entry.lower.length == lower.length) {
                    // 完全一致は最優先（"the" → "the"）
                    score += EXACT_MATCH_BONUS
                } else {
                    // 短い自然な補完をわずかに優遇する
                    score -= (entry.lower.length - lower.length) * LENGTH_PENALTY
                }
                prefixMatches.add(Scored(entry, score))
            }
        }

        // 第 2 段階: 簡易スペル補完（距離 1）
        val typoMatches = ArrayList<Scored>()
        if (prefixMatches.size < limit && lower.length >= MIN_TYPO_QUERY_LENGTH) {
            for (entry in entries) {
                if (entry.lower == lower) continue
                if (abs(entry.lower.length - lower.length) > 1) continue
                if (!isEditDistanceOne(lower, entry.lower)) continue
                var score = baseScore(entry) * TYPO_SCORE_FACTOR + acceptedBoost(entry.lower)
                score += typoBonus(lower, entry.lower)
                typoMatches.add(Scored(entry, score))
            }
        }

        if (prefixMatches.isEmpty() && typoMatches.isEmpty()) return emptyList()

        // 入力途中の語の続き（プレフィックス一致）は、打ち間違いの訂正より常に前に出す。
        // そのうえで各段階の中ではスコア降順（同点は頻度順＝登録順のまま）に並べる。
        prefixMatches.sortWith(compareByDescending { it.score })
        typoMatches.sortWith(compareByDescending { it.score })
        val ordered = prefixMatches + typoMatches

        // 大小文字パターンを引き継ぎつつ重複を除いて上位 limit 件を返す
        val results = ArrayList<String>(min(limit, ordered.size))
        val seen = HashSet<String>()
        for (item in ordered) {
            val text = applyCasePattern(item.entry.text, pattern)
            if (!seen.add(text)) continue
            results.add(text)
            if (results.size >= limit) break
        }
        return results
    }

    /**
     * ユーザーが採用した語をセッション内（または軽量永続領域）で加点する。
     * パスワード欄や NO_SUGGESTIONS 欄では絶対に呼ばないこと。
     *
     * 辞書に無い語（ユーザーの造語・固有名詞）は辞書へ追加するので、次回以降の
     * 入力で予測候補として現れる。
     */
    fun recordAccepted(word: String) {
        val text = word.trim()
        if (!isSuggestible(text)) return
        val lower = text.lowercase(Locale.ROOT)
        acceptedCounts[lower] = (acceptedCounts[lower] ?: 0) + 1
        if (byLower[lower] == null) addWord(text)
    }

    /** 表示中の辞書語数（テスト・デバッグ観測用）。 */
    val size: Int get() = entries.size

    // ---- 辞書構築 ----

    private fun addWord(word: String): Entry? {
        val text = word.trim()
        if (!isSuggestible(text)) return null
        val lower = text.lowercase(Locale.ROOT)
        // 同じ小文字表記は最初に現れた（＝より頻度が高い）表記だけを残す
        if (byLower.containsKey(lower)) return null
        val entry = Entry(text, lower, nextRank++)
        entries.add(entry)
        byLower[lower] = entry
        buckets.getOrPut(lower[0]) { ArrayList() }.add(entry)
        return entry
    }

    /**
     * 辞書に載せてよい語か。英字・アポストロフィ・ハイフンだけの語を対象にし、
     * 記号入りの断片や異常に長い語は除外する。
     */
    private fun isSuggestible(text: String): Boolean {
        if (text.isEmpty() || text.length > MAX_WORD_LENGTH) return false
        var hasLetter = false
        for (ch in text) {
            when {
                ch.isAsciiLetter() -> hasLetter = true
                ch == '\'' || ch == '-' -> Unit
                else -> return false
            }
        }
        return hasLetter
    }

    // ---- スコア ----

    private fun baseScore(entry: Entry): Float = BASE_SCORE / (entry.rank + BASE_RANK_OFFSET)

    private fun acceptedBoost(lower: String): Float {
        val count = acceptedCounts[lower] ?: return 0f
        return min(count * ACCEPT_BOOST_PER_USE, ACCEPT_BOOST_MAX)
    }

    /**
     * スペル補完候補への追加点。
     *
     * - 置換誤りは QWERTY 配列上で隣接するキー同士なら打ち間違いの可能性が高い
     * - 文字の挿入・脱落は、余分な文字が直前の文字と同じ（`helo` → `hello` のような
     *   押し込み・連打）なら誤入力の可能性が高い
     */
    private fun typoBonus(query: String, word: String): Float {
        var bonus = 0f
        if (query.length == word.length) {
            val mismatch = firstMismatch(query, word)
            if (mismatch >= 0 && isSingleSubstitution(query, word)) {
                if (isQwertyNeighbor(query[mismatch], word[mismatch])) bonus += QWERTY_NEIGHBOR_BONUS
            }
        } else if (isDuplicateInsertion(query, word)) {
            bonus += DUPLICATE_INSERTION_BONUS
        }
        return bonus
    }

    private fun firstMismatch(a: String, b: String): Int {
        val n = min(a.length, b.length)
        for (i in 0 until n) if (a[i] != b[i]) return i
        return if (a.length != b.length) n else -1
    }

    /** 同じ長さで、不一致がちょうど 1 文字か（＝置換）。転置は対象外。 */
    private fun isSingleSubstitution(a: String, b: String): Boolean {
        if (a.length != b.length) return false
        var mismatches = 0
        for (i in a.indices) {
            if (a[i] != b[i]) {
                mismatches++
                if (mismatches > 1) return false
            }
        }
        return mismatches == 1
    }

    /** 長さ 1 違いで、長い側の余分な 1 文字が直前の文字と同じか。 */
    private fun isDuplicateInsertion(a: String, b: String): Boolean {
        if (abs(a.length - b.length) != 1) return false
        val longer = if (a.length > b.length) a else b
        val shorter = if (a.length > b.length) b else a
        var i = 0
        while (i < shorter.length && longer[i] == shorter[i]) i++
        return i in 1 until longer.length && longer[i] == longer[i - 1]
    }

    // ---- 大小文字 ----

    /** 入力の大文字・小文字のパターン。 */
    private enum class CasePattern {
        LOWER,
        TITLE_CASE,
        ALL_CAPS,
        ;

        companion object {
            fun of(raw: String): CasePattern {
                val allCaps = raw.length >= 2 && raw.all { !it.isLetter() || it.isUpperCase() }
                if (allCaps) return ALL_CAPS
                if (raw.first().isUpperCase()) return TITLE_CASE
                return LOWER
            }
        }
    }

    private fun applyCasePattern(text: String, pattern: CasePattern): String = when (pattern) {
        // ALL CAPS はすべて大文字化する
        CasePattern.ALL_CAPS -> text.uppercase(Locale.ROOT)
        // Title Case は先頭だけ大文字化し、`GitHub` のような固有表記の途中の大文字は残す
        CasePattern.TITLE_CASE -> {
            if (text.isEmpty() || text.first().isUpperCase()) {
                text
            } else {
                text[0].uppercase(Locale.ROOT) + text.substring(1)
            }
        }
        CasePattern.LOWER -> text
    }

    companion object {
        private const val TAG = "NayutaEnglishPredict"

        /** 1 語あたりの基本スコアの分子。 */
        private const val BASE_SCORE = 10_000f

        /** 頻度ランク 0 の語が発散しないためのオフセット。 */
        private const val BASE_RANK_OFFSET = 20f

        /** 完全一致（"the" に対する "the"）へのボーナス。 */
        private const val EXACT_MATCH_BONUS = 5_000f

        /** 補完 1 文字あたりの減点。短い補完をわずかに優遇する。 */
        private const val LENGTH_PENALTY = 3f

        /** スペル補完候補はプレフィックス一致より少し低い基準点で並べる。 */
        private const val TYPO_SCORE_FACTOR = 0.7f

        /** スペル補完を試す最小の入力長。 */
        private const val MIN_TYPO_QUERY_LENGTH = 3

        /** QWERTY 上で隣接するキーへの置換ミスへのボーナス。 */
        private const val QWERTY_NEIGHBOR_BONUS = 80f

        /** 同じ文字の押し込み・打ち漏らしへのボーナス。 */
        private const val DUPLICATE_INSERTION_BONUS = 100f

        /** 採用 1 回あたりの加点。 */
        private const val ACCEPT_BOOST_PER_USE = 120f

        /** 採用による加点の上限。 */
        private const val ACCEPT_BOOST_MAX = 600f

        /** 検索に受け付ける最大入力長。これを超える入力には候補を出さない。 */
        private const val MAX_QUERY_LENGTH = 32

        /** 辞書に載せる最大語長。 */
        private const val MAX_WORD_LENGTH = 32

        /** 簡易スペル補完で見送る文字（数字・記号入りの入力は補完しない）。 */
        private val QWERTY_ROWS = arrayOf(
            "qwertyuiop",
            "asdfghjkl",
            "zxcvbnm",
        )

        @Volatile
        private var cached: EnglishWordPredictor? = null

        /** `res/raw/en_common_words.txt` からシングルトンを読み込む。 */
        fun get(context: Context): EnglishWordPredictor {
            cached?.let { return it }
            synchronized(this) {
                cached?.let { return it }
                val t0 = System.currentTimeMillis()
                val words = loadWords(context)
                val predictor = EnglishWordPredictor(words)
                Log.d(
                    TAG,
                    "loaded words=${predictor.size} in ${System.currentTimeMillis() - t0}ms",
                )
                cached = predictor
                return predictor
            }
        }

        /** テキスト行から組み立てる。空行と `#` 開始行は無視する（テスト用）。 */
        fun fromLines(lines: List<String>): EnglishWordPredictor = EnglishWordPredictor(
            lines.map { it.trim() }.filter { it.isNotEmpty() && !it.startsWith("#") },
        )

        private fun loadWords(context: Context): List<String> {
            val words = ArrayList<String>()
            context.applicationContext.resources.openRawResource(R.raw.en_common_words)
                .use { input ->
                    BufferedReader(InputStreamReader(input, Charsets.UTF_8)).forEachLine { line ->
                        val word = line.trim()
                        if (word.isNotEmpty() && !word.startsWith("#")) words.add(word)
                    }
                }
            return words
        }

        /** ASCII 英字か（`Char.isLetter()` は全角やキリル文字も拾うため自前で判定する）。 */
        private fun Char.isAsciiLetter(): Boolean = this in 'a'..'z' || this in 'A'..'Z'

        /**
         * QWERTY 配列上で [a] と [b] が隣接しているか（斜め隣も含む）。
         */
        internal fun isQwertyNeighbor(a: Char, b: Char): Boolean {
            val lowerA = a.lowercase(Locale.ROOT)[0]
            val lowerB = b.lowercase(Locale.ROOT)[0]
            if (lowerA == lowerB) return false
            val posA = qwertyPosition(lowerA) ?: return false
            val posB = qwertyPosition(lowerB) ?: return false
            return abs(posA.first - posB.first) <= 1 && abs(posA.second - posB.second) <= 1
        }

        private fun qwertyPosition(ch: Char): Pair<Int, Int>? {
            QWERTY_ROWS.forEachIndexed { row, keys ->
                val column = keys.indexOf(ch)
                if (column >= 0) return row to column
            }
            return null
        }

        /**
         * Damerau-Levenshtein 距離がちょうど 1 かどうかを、長さ比較だけの O(n)・
         * 追加アロケーションなしで判定する。
         *
         * 対象は 1 文字置換・1 文字挿入・1 文字削除・隣接 2 文字の転置。
         */
        internal fun isEditDistanceOne(a: String, b: String): Boolean {
            val la = a.length
            val lb = b.length
            if (abs(la - lb) > 1) return false
            if (la == lb) {
                var i = 0
                while (i < la && a[i] == b[i]) i++
                // 完全一致は距離 0
                if (i == la) return false
                // 1 文字置換: 不一致がここだけか
                var onlyThis = true
                for (j in i + 1 until la) {
                    if (a[j] != b[j]) {
                        onlyThis = false
                        break
                    }
                }
                if (onlyThis) return true
                // 隣接転置: a[i] と b[i+1]、a[i+1] と b[i] が入れ替わり、以降は一致
                if (i + 1 < la && a[i] == b[i + 1] && a[i + 1] == b[i]) {
                    for (j in i + 2 until la) {
                        if (a[j] != b[j]) return false
                    }
                    return true
                }
                return false
            }
            val longer = if (la > lb) a else b
            val shorter = if (la > lb) b else a
            var i = 0
            while (i < shorter.length && longer[i] == shorter[i]) i++
            // longer[i] を飛ばして残りが完全一致すれば、1 文字挿入／削除
            while (i < shorter.length) {
                if (longer[i + 1] != shorter[i]) return false
                i++
            }
            return true
        }
    }
}
