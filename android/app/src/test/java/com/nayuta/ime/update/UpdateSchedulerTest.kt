package com.nayuta.ime.update

import android.app.job.JobInfo
import android.app.job.JobScheduler
import com.nayuta.ime.NayutaSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowJobScheduler

/**
 * 定期確認ジョブの登録内容の検証。
 *
 * `setPersisted(true)` を使うと `RECEIVE_BOOT_COMPLETED` が必要になり、
 * 「再起動後も残る常駐通信」として Play Protect の危険判定要因になる
 * （docs/in-app-update.md §7）。ここでは永続化していないことと、
 * 設定をオフにしたら解除されることを確かめる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class UpdateSchedulerTest {

    private val context get() = RuntimeEnvironment.getApplication()

    private fun scheduler(): JobScheduler =
        context.getSystemService(JobScheduler::class.java)

    private fun scheduledJob(): JobInfo? =
        shadowOf(scheduler()).getPendingJob(UpdateScheduler.JOB_ID)

    @Test
    fun `登録するジョブはネットワーク必須で永続化しない`() {
        NayutaSettings.init(context)
        NayutaSettings.autoUpdateCheckEnabled = true
        UpdateScheduler.cancel(context)

        UpdateScheduler.sync(context)

        val job = scheduledJob()
        assertNotNull("ジョブが登録されていない", job)
        assertFalse("setPersisted が有効（再起動後も残る常駐通信になっている）", job!!.isPersisted)
        assertEquals(JobInfo.NETWORK_TYPE_ANY, job.networkType)
        assertTrue("24 時間周期になっていない", job.intervalMillis > 0)
    }

    @Test
    fun `自動確認をオフにすると解除する`() {
        NayutaSettings.init(context)
        NayutaSettings.autoUpdateCheckEnabled = true
        UpdateScheduler.sync(context)
        assertNotNull(scheduledJob())

        NayutaSettings.autoUpdateCheckEnabled = false
        UpdateScheduler.sync(context)

        assertNull("自動確認オフでもジョブが残っている", scheduledJob())
    }
}
