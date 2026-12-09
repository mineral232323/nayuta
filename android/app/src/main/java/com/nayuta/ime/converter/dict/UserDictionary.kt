package com.nayuta.ime.converter.dict

import android.content.Context
import android.content.SharedPreferences
import java.util.concurrent.ConcurrentHashMap

/**
 * ユーザー辞書。訂正パネルで登録した (読み, 表記) を端末内に保存する。
 *
 * 変換時はこの辞書が**最優先**で候補に載る（コスト 0）。
 * 「いーろんますく → イーロンマスク」のように、辞書に無い固有名詞を
 * 一度登録すれば次回から先頭に出るようにするためのもの。
 *
 * 保存先は SharedPreferences のみ。外部送信は一切しない。
 */
class UserDictionary private constructor(
    private val prefs: SharedPreferences,
) {

    private val cache = ConcurrentHashMap<String, MutableList<String>>()

    init {
        load()
    }

    private fun load() {
        val raw = prefs.getString(KEY, "").orEmpty()
        if (raw.isEmpty()) return
        for (line in raw.split('\n')) {
            if (line.isEmpty()) continue
            val i = line.indexOf('\t')
            if (i <= 0) continue
            val reading = line.substring(0, i)
            val surface = line.substring(i + 1)
            cache.getOrPut(reading) { mutableListOf() }.add(surface)
        }
    }

    /** 同じ読みに同じ表記を二重登録しない。 */
    fun add(reading: String, surface: String) {
        if (reading.isEmpty() || surface.isEmpty()) return
        val list = cache.getOrPut(reading) { mutableListOf() }
        if (list.contains(surface)) return
        list.add(0, surface)
        persist()
    }

    fun entries(reading: String): List<String> = cache[reading] ?: emptyList()

    fun remove(reading: String, surface: String) {
        val list = cache[reading] ?: return
        list.remove(surface)
        if (list.isEmpty()) cache.remove(reading)
        persist()
    }

    val size: Int get() = cache.values.sumOf { it.size }

    /** エクスポート用に全 (reading, surface) ペアを読み順で返す。 */
    fun allEntries(): List<Pair<String, String>> {
        val out = ArrayList<Pair<String, String>>(size)
        for ((reading, surfaces) in cache) {
            for (s in surfaces) out.add(reading to s)
        }
        out.sortBy { it.first }
        return out
    }

    /**
     * エクスポートした TSV（reading\tsurface の改行区切り）を読み込む。
     * 既存と重複するものは追加しない。ファイルを逆順で処理してエクスポート時の
     * 候補順序（新しいものが先頭）を復元する。
     *
     * @return 新たに追加した件数
     */
    fun importTsv(text: String): Int {
        var added = 0
        for (line in text.lines().asReversed()) {
            if (line.isEmpty() || line[0] == '#') continue
            val i = line.indexOf('\t')
            if (i <= 0) continue
            val reading = line.substring(0, i)
            val surface = line.substring(i + 1)
            if (surface.isEmpty()) continue
            val list = cache.getOrPut(reading) { mutableListOf() }
            if (!list.contains(surface)) {
                list.add(0, surface)
                added++
            }
        }
        if (added > 0) persist()
        return added
    }

    /** 全件削除。 */
    fun clear() {
        cache.clear()
        persist()
    }

    /**
     * アップグレード時に 1 回だけ条件に合うエントリを整理する。
     * 過去に誤って自動登録されたシステム辞書内の一般語（同音異義語）だけを除き、
     * 未知語・固有名詞などの独自登録は残す用途に使う。
     */
    fun pruneOnceIf(flagKey: String, shouldRemove: (String, String) -> Boolean): Int {
        if (prefs.getBoolean(flagKey, false)) return 0
        var removed = 0
        val iter = cache.entries.iterator()
        while (iter.hasNext()) {
            val (reading, surfaces) = iter.next()
            val surfIter = surfaces.iterator()
            while (surfIter.hasNext()) {
                val s = surfIter.next()
                if (shouldRemove(reading, s)) {
                    surfIter.remove()
                    removed++
                }
            }
            if (surfaces.isEmpty()) iter.remove()
        }
        prefs.edit().putBoolean(flagKey, true).apply()
        if (removed > 0) persist()
        return removed
    }

    private fun persist() {
        val sb = StringBuilder()
        for ((reading, surfaces) in cache) {
            for (s in surfaces) {
                sb.append(reading).append('\t').append(s).append('\n')
            }
        }
        prefs.edit().putString(KEY, sb.toString()).apply()
    }

    companion object {
        private const val PREFS = "nayuta_user_dict"
        private const val KEY = "entries"

        @Volatile
        private var cached: UserDictionary? = null

        fun get(context: Context): UserDictionary =
            cached ?: synchronized(this) {
                cached ?: UserDictionary(
                    context.applicationContext.getSharedPreferences(PREFS, Context.MODE_PRIVATE),
                ).also { cached = it }
            }
    }
}
