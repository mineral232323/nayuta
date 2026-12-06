package com.nayuta.ime

import android.app.Application
import com.nayuta.ime.update.UpdateScheduler

/**
 * release ビルドの Application。
 *
 * プロセス起動時に 24 時間ごとのアップデート確認ジョブを登録する。ジョブは
 * `setPersisted(true)` を使わない（`RECEIVE_BOOT_COMPLETED` を宣言しない）ため、
 * 端末再起動後はこの `onCreate`（IME の起動・設定画面の表示などでプロセスが
 * 立ち上がったとき）で登録し直される。docs/in-app-update.md §2。
 *
 * debug ビルドでは `app/src/debug/AndroidManifest.xml` が
 * `.debug.NayutaDebugApplication` に差し替える。こちらは本クラスを継承しているので、
 * デバッグサーバの起動とジョブ登録の両方が行われる。
 */
open class NayutaApplication : Application() {

    override fun onCreate() {
        super.onCreate()
        NayutaSettings.init(this)
        UpdateScheduler.sync(this)
    }
}
