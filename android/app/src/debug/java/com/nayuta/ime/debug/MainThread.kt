package com.nayuta.ime.debug

import android.os.Handler
import android.os.Looper
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/**
 * IME の状態はすべてメインスレッドで触る必要がある。
 * HTTP のワーカースレッドから、メインスレッドに処理を移して結果を待つ。
 */
object MainThread {

    private val handler = Handler(Looper.getMainLooper())

    fun post(delayMs: Long = 0L, block: () -> Unit) {
        if (delayMs <= 0L) handler.post(block) else handler.postDelayed(block, delayMs)
    }

    fun <T> run(timeoutMs: Long = 8000L, block: () -> T): T {
        if (Looper.myLooper() == Looper.getMainLooper()) return block()
        val latch = CountDownLatch(1)
        var result: T? = null
        var error: Throwable? = null
        handler.post {
            try {
                result = block()
            } catch (t: Throwable) {
                error = t
            } finally {
                latch.countDown()
            }
        }
        if (!latch.await(timeoutMs, TimeUnit.MILLISECONDS)) {
            throw DebugToolException("main thread timeout (${timeoutMs}ms)")
        }
        error?.let { throw it }
        @Suppress("UNCHECKED_CAST")
        return result as T
    }
}

class DebugToolException(
    message: String,
    val code: String = "tool_error",
    val hint: String? = null,
    val fix: List<String> = emptyList(),
) : RuntimeException(message)
