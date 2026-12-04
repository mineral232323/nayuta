package com.nayuta.ime.debug

import android.util.Log

/**
 * 直近のデバッグ操作の履歴。
 *
 * `adb logcat` を見に行かなくても「さっき何をしたか」を
 * `GET /v1/log` で取り戻せるようにする。プロセス内リングバッファ。
 */
object DebugLog {

    private const val TAG = "NayutaDebug"
    private const val CAPACITY = 200

    private val entries = ArrayDeque<String>()

    fun add(message: String) {
        synchronized(entries) {
            if (entries.size >= CAPACITY) entries.removeFirst()
            entries.addLast(message)
        }
        Log.d(TAG, message)
    }

    fun error(message: String, throwable: Throwable? = null) {
        synchronized(entries) {
            if (entries.size >= CAPACITY) entries.removeFirst()
            entries.addLast("ERROR $message")
        }
        Log.e(TAG, message, throwable)
    }

    fun snapshot(): List<String> = synchronized(entries) { entries.toList() }

    fun clear() = synchronized(entries) { entries.clear() }
}
