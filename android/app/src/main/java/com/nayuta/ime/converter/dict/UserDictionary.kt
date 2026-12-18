package com.nayuta.ime.converter.dict

import android.content.Context
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge
import java.util.concurrent.atomic.AtomicReference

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
 * ユーザー辞書（Rust `user_dict.tsv` への薄いファサード）。
 *
 * 保存と検索の実体は `libnayuta_android.so` の
 * `userDictList` / `userDictAdd` / `userDictSetPos` / `userDictRemove` /
 * `userDictClear` / `userDictExportTsv` / `userDictImportTsv` にあり、Kotlin
 * 側は「読み → 品詞込みの登録内容」をメモリに写して返すだけ
 * （`docs/rust-unification.md` §5.2）。
 *
 * 変換時の優先順位（`user_dict_prefer_top`）は Rust 側が
 * `NayutaConfig` を見て決めるので、ここでは何もしない。
 *
 * 変更のたびに Rust の内容を読み直すため、画面・IME のどちらから書いても
 * 同じ内容が見える。外部送信は一切しない。
 */
class UserDictionary private constructor() {

    /** Rust から読み直したスナップショット（読み順）。 */
    private val snapshot = AtomicReference<List<UserDictEntry>>(emptyList())

    @Volatile
    private var loaded = false

    /** 変換・候補用の表記一覧（登録順。新しいものが先頭）。 */
    fun entries(reading: String): List<String> =
        current().filter { it.reading == reading }.map { it.surface }

    /** 品詞込みの登録内容（登録順）。 */
    fun entriesWithPos(reading: String): List<UserDictEntry> =
        current().filter { it.reading == reading }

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

    /**
     * 登録する。同じ読みに同じ表記があれば品詞だけ更新する（候補順は変えない）。
     */
    fun add(reading: String, surface: String, pos: UserPos = UserPos.DEFAULT) {
        if (reading.isEmpty() || surface.isEmpty()) return
        call { handle -> NayutaRustBridge.backend().userDictAdd(handle, reading, surface, pos.id) }
    }

    fun remove(reading: String, surface: String) {
        call { handle -> NayutaRustBridge.backend().userDictRemove(handle, reading, surface) }
    }

    /** 登録済みの語の品詞を変える。未登録なら何もしない。 */
    fun setPos(reading: String, surface: String, pos: UserPos) {
        call { handle -> NayutaRustBridge.backend().userDictSetPos(handle, reading, surface, pos.id) }
    }

    /** 登録件数。 */
    val size: Int get() = current().size

    /** エクスポート用に全件を読み順で返す。 */
    fun allEntries(): List<UserDictEntry> = current()

    /**
     * `読み\t表記[\t品詞]` の TSV を読み込む。
     *
     * @return 新たに追加した件数（既存は品詞だけ更新する）
     */
    fun importTsv(text: String): Int =
        mutate { handle -> NayutaRustBridge.backend().userDictImportTsv(handle, text) }

    /** TSV 形式（`読み\t表記[\t品詞]` の改行区切り）。エクスポートに使う。 */
    fun exportTsv(): String = read { handle ->
        NayutaRustBridge.backend().userDictExportTsv(handle)
    }.orEmpty()

    /** 全件削除。 */
    fun clear() {
        call { handle -> NayutaRustBridge.backend().userDictClear(handle) }
    }

    // ---- 内部 ----

    private fun current(): List<UserDictEntry> {
        if (loaded) return snapshot.get()
        synchronized(this) {
            if (!loaded) reload()
        }
        return snapshot.get()
    }

    private fun reload() {
        val handle = NayutaRustBridge.handle()
        val entries = if (handle == NayutaRustBridge.INVALID_HANDLE) {
            emptyList()
        } else {
            parse(NayutaRustBridge.backend().userDictListJson(handle))
        }
        snapshot.set(entries)
        loaded = true
    }

    /** 書き込み系。Rust の返り値は使わず、内容を読み直してから戻る。 */
    private fun call(block: (Long) -> Unit) {
        mutate { handle -> block(handle); true }
    }

    private fun <T> mutate(block: (Long) -> T): T {
        val handle = NayutaRustBridge.handle()
        if (handle == NayutaRustBridge.INVALID_HANDLE) {
            throw IllegalStateException("NayutaRustBridge が初期化されていません")
        }
        return try {
            block(handle)
        } finally {
            synchronized(this) { reload() }
        }
    }

    private fun <T> read(block: (Long) -> T): T? {
        val handle = NayutaRustBridge.handle()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return null
        return block(handle)
    }

    private fun parse(json: String): List<UserDictEntry> {
        val items = MiniJson.parseArray(json)
        val out = ArrayList<UserDictEntry>(items.size)
        for (item in items) {
            val entry = MiniJson.asObject(item)
            val reading = MiniJson.string(entry["reading"]) ?: continue
            val surface = MiniJson.string(entry["surface"]) ?: continue
            out.add(UserDictEntry(reading, surface, UserPos.ofId(MiniJson.string(entry["pos"]))))
        }
        // Rust は読み順で返すが、並びを Kotlin 側でも固定しておく。
        out.sortBy { it.reading }
        return out
    }

    companion object {
        @Volatile
        private var cached: UserDictionary? = null

        fun get(context: Context): UserDictionary {
            // ランタイム（と旧データの移行）を先に済ませておく。
            NayutaRustBridge.initialize(context)
            return cached ?: synchronized(this) {
                cached ?: UserDictionary().also { cached = it }
            }
        }

        /** テスト用に作り直す。 */
        internal fun resetForTest() {
            synchronized(this) {
                cached = null
            }
        }
    }
}
