package com.nayuta.ime.update

import android.content.Context
import android.os.Handler
import android.os.Looper
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.rust.NayutaRustBridge
import java.util.concurrent.CopyOnWriteArrayList

/**
 * アップデート確認の状態を 1 か所に持つシングルトン。
 *
 * 通信するのは「設定画面を開いたときの最新リリース確認（GET 1 回）」だけで、
 * APK のダウンロード・インストール起動・バックグラウンドの定期確認は行わない
 * （docs/in-app-update.md）。リスナーへの通知は必ずメインスレッドで行う。
 *
 * IME 本体（NayutaImeService）からは参照されない。
 */
object UpdateManager {

    sealed class UpdateState {
        data class Idle(val lastCheckedMs: Long) : UpdateState()
        object Checking : UpdateState()
        data class UpToDate(val currentVersion: String) : UpdateState()
        data class Available(val release: ReleaseInfo) : UpdateState()
        data class Error(val message: String, val release: ReleaseInfo? = null) : UpdateState()
    }


    private val mainHandler = Handler(Looper.getMainLooper())
    private val listeners = CopyOnWriteArrayList<(UpdateState) -> Unit>()

    @Volatile
    private var current: UpdateState = UpdateState.Idle(0L)

    @Volatile
    private var checking = false

    fun state(): UpdateState = current

    /** 状態購読を登録する。登録直後に現在の状態が 1 回届く。 */
    fun addListener(listener: (UpdateState) -> Unit) {
        listeners.add(listener)
        mainHandler.post { listener(current) }
    }

    fun removeListener(listener: (UpdateState) -> Unit) {
        listeners.remove(listener)
    }

    /**
     * 最新リリースを確認する。
     *
     * @param force false なら前回成功から 6 時間以内はスキップする
     *   （クールダウン判定は Rust の `shouldCheckUpdates` と同じ規則）
     */
    fun checkNow(context: Context, force: Boolean = true) {
        val appContext = context.applicationContext
        NayutaSettings.init(appContext)
        val now = System.currentTimeMillis()
        if (!force &&
            !NayutaRustBridge.backend().shouldCheckUpdates(NayutaSettings.lastUpdateCheckMs, now)
        ) {
            return
        }

        synchronized(this) {
            if (checking) return
            checking = true
            publish(UpdateState.Checking)
        }

        Thread({
            try {
                val versionName = currentVersionName(appContext)
                // 新旧判定と再ビルド検知は Rust（`nayuta-updater`）が行う。
                val release = UpdateClient().fetchLatestRelease(
                    versionName,
                    LocalApkDigest.of(appContext),
                )
                NayutaSettings.lastUpdateCheckMs = System.currentTimeMillis()
                if (release == null || !release.available) {
                    publish(UpdateState.UpToDate(versionName))
                } else {
                    publish(UpdateState.Available(release))
                }
            } catch (e: Exception) {
                publish(
                    UpdateState.Error(e.message ?: "アップデートの確認に失敗しました"),
                )
            } finally {
                checking = false
            }
        }, "nayuta-update-check").start()
    }

    private fun publish(state: UpdateState) {
        current = state
        val snapshot = listeners.toList()
        mainHandler.post { snapshot.forEach { it(state) } }
    }

    private fun currentVersionName(context: Context): String = try {
        context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "-"
    } catch (e: Exception) {
        "-"
    }
}
