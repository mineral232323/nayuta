package com.nayuta.ime.debug

import android.app.Application
import android.content.pm.ApplicationInfo

/**
 * debug ビルド専用の Application。
 *
 * `app/src/debug/AndroidManifest.xml` で `android:name` を差し替えているため、
 * release ビルドには入らない。デバッグサーバの起動はここ 1 箇所だけ。
 */
class NayutaDebugApplication : Application() {

    override fun onCreate() {
        super.onCreate()
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        DebugServer(this).start()
    }
}
