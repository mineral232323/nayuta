package com.nayuta.ime.converter.v2

/**
 * v2 変換系のログ出力。
 *
 * 端末では `android.util.Log` に流し、JVM 単体テスト（Android のスタブしか無い環境）では
 * 何もしない。`V2HybridConverter` は `.so` も `Context` も無しで単体テストするため、
 * `Log.d` を直接呼ぶと「not mocked」例外でテストが落ちてしまう。ここで 1 段挟んで
 * 本番のログはそのまま残す。
 */
internal object V2Log {

    private const val TAG = "NayutaV2"

    /** `android.util.Log` が実際に使えるか（初回だけ確認する）。 */
    private val available: Boolean = try {
        android.util.Log.d(TAG, "logging enabled")
        true
    } catch (_: Throwable) {
        false
    }

    fun d(tag: String, message: String) {
        if (available) android.util.Log.d(tag, message)
    }

    fun w(tag: String, message: String) {
        if (available) android.util.Log.w(tag, message)
    }

    fun e(tag: String, message: String, error: Throwable? = null) {
        if (!available) return
        if (error == null) {
            android.util.Log.e(tag, message)
        } else {
            android.util.Log.e(tag, message, error)
        }
    }
}
