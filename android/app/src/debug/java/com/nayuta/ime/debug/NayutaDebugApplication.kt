package com.nayuta.ime.debug

import android.content.pm.ApplicationInfo
import com.nayuta.ime.NayutaApplication

/**
 * debug ビルド専用の Application。
 *
 * `app/src/debug/AndroidManifest.xml` で `android:name` を差し替えているため、
 * release ビルドには入らない。デバッグサーバの起動はここ 1 箇所だけ。
 *
 * [NayutaApplication] を継承しているので、アップデート確認ジョブの登録など
 * release と同じ初期化もそのまま行われる。
 */
class NayutaDebugApplication : NayutaApplication() {

    override fun onCreate() {
        super.onCreate()
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE == 0) return
        DebugServer(this).start()
    }
}
