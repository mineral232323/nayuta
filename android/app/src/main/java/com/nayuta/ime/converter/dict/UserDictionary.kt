package com.nayuta.ime.converter.dict

import android.content.Context
import android.content.SharedPreferences
import java.util.concurrent.ConcurrentHashMap

/**
 * ユーザー辞書の 1 語。
 *
 * [pos] は登録時に選んだ品詞。既定は [UserPos.DEFAULT]（名詞）。
 */
data class UserDictEntry(
    val reading: String,
    val surface: String,
    val pos: UserPos = UserPos.DEFAULT,
)

/**
 * ユーザー辞書。訂正パネルで登録した (読み, 表記, 品詞) を端末内に保存する。
 *
 * 変換時はこの辞書が**最優先**で候補に載る（コスト 0）。
 * 「いーろんますく → イーロンマスク」のように、辞書に無い固有名詞を
 * 一度登録すれば次回から先頭に出るようにするためのもの。
 *
 * 候補の先頭固定をやめる設定（`user_dict_prefer_top`）がオフのときは、
 * 固有名詞・人名・地名だけを先頭に残し、それ以外は文脈判定に任せる。
 *
 * 保存先は SharedPreferences のみ。外部送信は一切しない。
 */
class UserDictionary private constructor(
    private val prefs: SharedPreferences,
) {

    private val cache = ConcurrentHashMap<String, MutableList<UserDictEntry>>()

    init {
        load()
    }

    private fun load() {
        val raw = prefs.getString(KEY, "").orEmpty()
        if (raw.isEmpty()) return
        for (line in raw.split('\n')) {
            val entry = parseLine(line) ?: continue
            cache.getOrPut(entry.reading) { mutableListOf() }.add(entry)
        }
    }

    /**
     * `読み\t表記` または `読み\t表記\t品詞` の 1 行を読む。
     * 品詞の列が無い（旧バージョンで保存された）行は既定の品詞にする。
     */
    private fun parseLine(line: String): UserDictEntry? {
        if (line.isEmpty() || line[0] == '#') return null
        val first = line.indexOf('\t')
        if (first <= 0) return null
        val reading = line.substring(0, first)
        val rest = line.substring(first + 1)
        val second = rest.indexOf('\t')
        val surface = if (second >= 0) rest.substring(0, second) else rest
        if (surface.isEmpty()) return null
        val posId = if (second >= 0) rest.substring(second + 1) else null
        return UserDictEntry(reading, surface, UserPos.ofId(posId))
    }

    /**
     * 同じ読みに同じ表記を二重登録しない。
     * 既に登録済みの表記は、渡された品詞へ更新する。
     */
    fun add(reading: String, surface: String, pos: UserPos = UserPos.DEFAULT) {
        if (reading.isEmpty() || surface.isEmpty()) return
        val list = cache.getOrPut(reading) { mutableListOf() }
        val index = list.indexOfFirst { it.surface == surface }
        if (index >= 0) {
            if (list[index].pos != pos) {
                list[index] = list[index].copy(pos = pos)
                persist()
            }
            return
        }
        list.add(0, UserDictEntry(reading, surface, pos))
        persist()
    }

    /** 変換・候補用の表記一覧（登録順。新しいものが先頭）。 */
    fun entries(reading: String): List<String> = cache[reading]?.map { it.surface } ?: emptyList()

    /** 品詞込みの登録内容（登録順）。 */
    fun entriesWithPos(reading: String): List<UserDictEntry> = cache[reading]?.toList() ?: emptyList()

    /**
     * 品詞の優先順（固有名詞 → 人名 → 地名 → 名詞 → その他）に並べた登録内容。
     * 同じ品詞の中では登録順を保つ。
     */
    fun entriesByPos(reading: String): List<UserDictEntry> =
        entriesWithPos(reading).sortedBy { it.pos.ordinal }

    /** 読みから推測できない語（固有名詞・人名・地名）の表記。 */
    fun properEntries(reading: String): List<String> =
        entriesWithPos(reading).filter { it.pos.isProper }.map { it.surface }

    /** 固有名詞系以外の表記（文脈任せのときに候補の後ろへ回す）。 */
    fun contextualEntries(reading: String): List<String> =
        entriesWithPos(reading).filterNot { it.pos.isProper }.map { it.surface }

    fun remove(reading: String, surface: String) {
        val list = cache[reading] ?: return
        list.removeAll { it.surface == surface }
        if (list.isEmpty()) cache.remove(reading)
        persist()
    }

    /** 登録済みの語の品詞を変える。未登録なら何もしない。 */
    fun setPos(reading: String, surface: String, pos: UserPos) {
        val list = cache[reading] ?: return
        val index = list.indexOfFirst { it.surface == surface }
        if (index < 0 || list[index].pos == pos) return
        list[index] = list[index].copy(pos = pos)
        persist()
    }

    val size: Int get() = cache.values.sumOf { it.size }

    /** エクスポート用に全件を読み順で返す。 */
    fun allEntries(): List<UserDictEntry> {
        val out = ArrayList<UserDictEntry>(size)
        for (entries in cache.values) out.addAll(entries)
        out.sortBy { it.reading }
        return out
    }

    /**
     * エクスポートした TSV（`読み\t表記[\t品詞]` の改行区切り）を読み込む。
     * 既存と重複するものは追加しない（品詞だけ更新する）。ファイルを逆順で処理して
     * エクスポート時の候補順序（新しいものが先頭）を復元する。
     *
     * @return 新たに追加した件数
     */
    fun importTsv(text: String): Int {
        var added = 0
        for (line in text.lines().asReversed()) {
            val entry = parseLine(line) ?: continue
            val list = cache.getOrPut(entry.reading) { mutableListOf() }
            val index = list.indexOfFirst { it.surface == entry.surface }
            if (index >= 0) {
                if (list[index].pos != entry.pos) {
                    list[index] = list[index].copy(pos = entry.pos)
                }
            } else {
                list.add(0, entry)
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
            val (_, entries) = iter.next()
            val before = entries.size
            entries.removeAll { shouldRemove(it.reading, it.surface) }
            removed += before - entries.size
            if (entries.isEmpty()) iter.remove()
        }
        prefs.edit().putBoolean(flagKey, true).apply()
        if (removed > 0) persist()
        return removed
    }

    /** TSV 形式（`読み\t表記[\t品詞]` の改行区切り）。保存とエクスポートで同じ形式を使う。 */
    fun exportTsv(): String {
        val sb = StringBuilder()
        for (entries in cache.values) {
            for (e in entries) {
                sb.append(e.reading).append('\t').append(e.surface)
                // 既定の品詞は列ごと省く（品詞を知らない旧バージョンでも読めるように）
                if (e.pos != UserPos.DEFAULT) sb.append('\t').append(e.pos.id)
                sb.append('\n')
            }
        }
        return sb.toString()
    }

    private fun persist() {
        prefs.edit().putString(KEY, exportTsv()).apply()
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
