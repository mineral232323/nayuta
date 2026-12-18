package com.nayuta.ime.converter.english

import android.content.Context
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge

/**
 * 英字入力向けの単語予測・スペル補完（Rust への薄いファサード）。
 *
 * 実体は `nayuta-engine::english_words` にあり、`libnayuta_android.so` の
 * `suggestEnglish` / `recordAcceptedEnglish` を通して呼ぶ
 * （`docs/rust-unification.md` §5.2）。組み込み頻出語・技術語・`dict/english.tsv`・
 * ユーザー追加語（`en_words.txt`）の統合、前方一致、Damerau-Levenshtein 距離 1 の
 * スペル補完、大小文字パターンの継承はすべて Rust 側の 1 実装だけを持つ。
 *
 * プライバシー保護のため、パスワード欄等では呼び出し側が実行・学習をスキップする。
 * 外部ライブラリ・ネットワーク通信は一切使わない。
 */
class EnglishWordPredictor internal constructor(
    private val handleProvider: () -> Long,
) {

    /**
     * 入力途中の単語 [prefix] に対する予測・補完候補を最大 [limit] 件返す。
     *
     * ネイティブが使えない環境（テストのメモリ内実装など）では空リスト。
     */
    fun suggest(prefix: String, limit: Int = 5): List<String> {
        val raw = prefix.trim()
        if (limit <= 0 || raw.isEmpty()) return emptyList()
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return emptyList()
        val json = NayutaRustBridge.backend().suggestEnglishJson(handle, raw, limit)
        return MiniJson.parseArray(json).mapNotNull { MiniJson.string(it) }
    }

    /**
     * ユーザーが採用した語を記録する。
     *
     * 辞書に無い語（ユーザーの造語・固有名詞）は `en_words.txt` 相当へ追加されるので、
     * 次回以降の入力で予測候補として現れる。パスワード欄や NO_SUGGESTIONS 欄では
     * 絶対に呼ばないこと。
     */
    fun recordAccepted(word: String) {
        val text = word.trim()
        if (text.isEmpty()) return
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return
        NayutaRustBridge.backend().recordAcceptedEnglish(handle, text)
    }

    /** ユーザー追加語（`en_words.txt`）の中身。 */
    fun customWords(): String {
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return ""
        return NayutaRustBridge.backend().getEnglishWords(handle)
    }

    /** ユーザー追加語（`en_words.txt`）を保存する。 */
    fun setCustomWords(content: String): Boolean {
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return false
        return NayutaRustBridge.backend().setEnglishWords(handle, content)
    }

    companion object {
        @Volatile
        private var cached: EnglishWordPredictor? = null

        /** プロセス内で 1 個だけ作る（辞書の読み込みは Rust 側で 1 回だけ）。 */
        fun get(context: Context): EnglishWordPredictor {
            cached?.let { return it }
            synchronized(this) {
                cached?.let { return it }
                NayutaRustBridge.initialize(context)
                // ハンドルは毎回引き直す（テストで実装を差し替えても追随できるように）。
                return EnglishWordPredictor { NayutaRustBridge.handle() }.also { cached = it }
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
