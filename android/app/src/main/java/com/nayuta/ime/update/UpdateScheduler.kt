package com.nayuta.ime.update

import android.app.job.JobInfo
import android.app.job.JobScheduler
import android.content.ComponentName
import android.content.Context
import com.nayuta.ime.NayutaSettings

/**
 * アップデート確認を 24 時間ごとに実行するジョブの登録・解除。
 *
 * `setPersisted(true)` により端末再起動後も OS がジョブを維持する
 * （そのため `RECEIVE_BOOT_COMPLETED` を宣言している）。
 * Application クラスを追加しない方針なので、登録は設定画面の起動・切替時に行う。
 */
object UpdateScheduler {

    const val JOB_ID = 1001
    private const val INTERVAL_MS = 24L * 60 * 60 * 1000

    /** 設定値とジョブの登録状態を一致させる。 */
    fun sync(context: Context) {
        NayutaSettings.init(context)
        if (NayutaSettings.autoUpdateCheckEnabled) {
            if (!isScheduled(context)) schedule(context)
        } else {
            cancel(context)
        }
    }

    fun schedule(context: Context) {
        val scheduler = context.getSystemService(JobScheduler::class.java) ?: return
        val component = ComponentName(context, UpdateCheckJobService::class.java)
        val job = JobInfo.Builder(JOB_ID, component)
            .setRequiredNetworkType(JobInfo.NETWORK_TYPE_ANY)
            .setPeriodic(INTERVAL_MS)
            .setPersisted(true)
            .build()
        try {
            scheduler.schedule(job)
        } catch (e: Exception) {
            // 端末側のジョブ枠不足など。次回起動時の sync で再試行する。
        }
    }

    fun cancel(context: Context) {
        context.getSystemService(JobScheduler::class.java)?.cancel(JOB_ID)
    }

    fun isScheduled(context: Context): Boolean =
        context.getSystemService(JobScheduler::class.java)?.getPendingJob(JOB_ID) != null
}
