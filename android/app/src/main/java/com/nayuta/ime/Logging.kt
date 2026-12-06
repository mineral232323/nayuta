package com.nayuta.ime

import android.content.Context
import android.content.pm.ApplicationInfo
import android.util.Log

/**
 * 入力内容を含むログを debug ビルドだけに出すための口。
 *
 * `adb logcat` には読みや変換結果がそのまま流れるため、release ビルドでは
 * 一切出さない（issue: パスワード欄・シークレットモードの学習とログ）。
 * 判定は `ApplicationInfo.FLAG_DEBUGGABLE` で行う。このプロジェクトは
 * `buildConfig = false` なので `BuildConfig.DEBUG` は使えない。
 *
 * [init] を呼ぶまでは「出さない」側に倒れる（release で誤って出さないため）。
 */
object Logging {

    @Volatile
    private var verbose: Boolean = false

    /** アプリ起動時に一度呼ぶ。debug ビルドなら true になる。 */
    fun init(context: Context) {
        verbose = context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0
    }

    /** 入力内容を含むログを出してよいか。 */
    val isVerbose: Boolean get() = verbose

    /**
     * 入力内容を含むデバッグログ。
     *
     * [message] は debug ビルドのときだけ評価されるので、文字列連結のコストも
     * release では払わない。
     */
    inline fun d(tag: String, message: () -> String) {
        if (!isVerbose) return
        Log.d(tag, message())
    }
}
