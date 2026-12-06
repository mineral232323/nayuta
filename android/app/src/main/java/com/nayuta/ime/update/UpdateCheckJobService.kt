package com.nayuta.ime.update

import android.app.job.JobParameters
import android.app.job.JobService
import com.nayuta.ime.NayutaSettings
import java.util.concurrent.atomic.AtomicBoolean

/**
 * バックグラウンドの定期アップデート確認。
 *
 * 取得に成功したら新バージョン通知を出す。通信は [UpdateClient] の GET だけで、
 * APK のダウンロードは行わない。IME 本体や入力内容には一切触れない。
 */
class UpdateCheckJobService : JobService() {

    private val cancelled = AtomicBoolean(false)

    override fun onStartJob(params: JobParameters): Boolean {
        cancelled.set(false)
        val thread = Thread({
            var retry = false
            try {
                NayutaSettings.init(applicationContext)
                val versionName = currentVersionName()
                val release = UpdateClient().fetchLatestRelease(versionName)
                NayutaSettings.lastUpdateCheckMs = System.currentTimeMillis()
                if (release != null &&
                    UpdateDecision.isUpdateAvailable(
                        versionName,
                        LocalApkDigest.of(applicationContext),
                        release,
                    )
                ) {
                    UpdateNotifier.notifyIfNeeded(applicationContext, release)
                }
            } catch (e: Exception) {
                // 一時的なネットワーク失敗は OS に再試行させる。
                retry = true
            }
            if (!cancelled.get()) {
                jobFinished(params, retry)
            }
        }, "nayuta-update-check")
        thread.start()
        return true
    }

    override fun onStopJob(params: JobParameters): Boolean {
        cancelled.set(true)
        // 中断されたジョブは再試行する。
        return true
    }

    private fun currentVersionName(): String = try {
        packageManager.getPackageInfo(packageName, 0).versionName ?: "-"
    } catch (e: Exception) {
        "-"
    }
}
