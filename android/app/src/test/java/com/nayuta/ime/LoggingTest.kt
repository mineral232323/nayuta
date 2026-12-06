package com.nayuta.ime

import android.content.pm.ApplicationInfo
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * 入力内容を含むログは debug ビルドだけに出す。
 *
 * release では `adb logcat` に読みや変換結果が流れてしまうため、
 * [Logging.d] はメッセージ自体を評価しない（null を受け取っても落ちない）。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class LoggingTest {

    @Test
    fun `debug ビルドではメッセージを評価する`() {
        val context = RuntimeEnvironment.getApplication()
        context.applicationInfo.flags =
            context.applicationInfo.flags or ApplicationInfo.FLAG_DEBUGGABLE
        Logging.init(context)

        assertTrue(Logging.isVerbose)
        var evaluated = false
        Logging.d("Test") {
            evaluated = true
            "message"
        }
        assertTrue(evaluated)
    }

    @Test
    fun `release ビルドではメッセージを評価しない`() {
        val context = RuntimeEnvironment.getApplication()
        context.applicationInfo.flags =
            context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE.inv()
        Logging.init(context)

        assertFalse(Logging.isVerbose)
        var evaluated = false
        Logging.d("Test") {
            evaluated = true
            "message"
        }
        assertFalse("release では文字列を組み立てない", evaluated)
    }

    @Test
    fun `何度 init しても最後の値になる`() {
        // IME サービスと設定画面の両方から呼ばれるので、上書きが効くこと。
        val context = RuntimeEnvironment.getApplication()
        context.applicationInfo.flags =
            context.applicationInfo.flags or ApplicationInfo.FLAG_DEBUGGABLE
        Logging.init(context)
        assertTrue(Logging.isVerbose)

        context.applicationInfo.flags =
            context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE.inv()
        Logging.init(context)
        assertFalse(Logging.isVerbose)
    }
}
