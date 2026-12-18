package com.nayuta.ime.update

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.R
import com.nayuta.ime.SettingsActivity

/**
 * 新バージョン通知。
 *
 * 同じタグ・同じ APK では 1 回しか通知しない。Android 13+ で通知権限が無い場合は
 * 例外を出さずに何もしない（設定画面からはいつでも確認できる）。
 *
 * タップすると設定画面の「アップデート」を開く。更新版の入手はそこから
 * GitHub Releases をブラウザで開いて行う（アプリは APK を取得しない）。
 */
object UpdateNotifier {

    const val CHANNEL_ID = "nayuta_updates"
    const val EXTRA_OPEN_UPDATE = "com.nayuta.ime.extra.OPEN_UPDATE"
    private const val CHANNEL_NAME = "アップデート通知"
    private const val NOTIFICATION_ID = 1001

    /** 通知チャネルを作る（既にあれば何もしない）。 */
    fun ensureChannel(context: Context) {
        val manager = context.getSystemService(NotificationManager::class.java) ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            CHANNEL_NAME,
            NotificationManager.IMPORTANCE_DEFAULT,
        ).apply {
            description = "Nayuta の新しいバージョンを知らせます"
        }
        manager.createNotificationChannel(channel)
    }

    /**
     * 新バージョンがあれば通知する。送信したら true。
     *
     * [NayutaSettings.lastNotifiedTag] と同じ識別子なら重複通知しない。識別子は
     * Rust が `notifyKey`（`tag@sha256`）として返したもので、同じタグでもビルドが
     * 変われば通知し直せる。
     */
    fun notifyIfNeeded(context: Context, release: ReleaseInfo): Boolean {
        if (!release.available) return false
        NayutaSettings.init(context)
        val key = release.notifyKey.ifBlank { release.tagName }
        if (NayutaSettings.lastNotifiedTag == key) return false
        if (!canPostNotifications(context)) return false

        ensureChannel(context)

        val openIntent = Intent(context, SettingsActivity::class.java).apply {
            putExtra(EXTRA_OPEN_UPDATE, true)
            addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
        }
        val pendingIntent = PendingIntent.getActivity(
            context,
            NOTIFICATION_ID,
            openIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )

        val versionLabel = release.tagName.ifBlank { release.displayVersion }
        val notification = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_update_notification)
            .setContentTitle("Nayuta の新しいバージョン $versionLabel があります")
            .setContentText("タップして更新内容を確認できます")
            .setStyle(
                NotificationCompat.BigTextStyle().bigText(
                    release.notes.take(500).ifBlank { "タップして更新内容を確認できます" },
                ),
            )
            .setContentIntent(pendingIntent)
            .setAutoCancel(true)
            .setOnlyAlertOnce(true)
            .build()

        return try {
            NotificationManagerCompat.from(context).notify(NOTIFICATION_ID, notification)
            NayutaSettings.lastNotifiedTag = key
            true
        } catch (e: SecurityException) {
            // 権限が取り消された直後など。通知できなくても致命的ではない。
            false
        }
    }

    /** 最新だったときに通知を消す。 */
    fun cancelNotification(context: Context) {
        try {
            NotificationManagerCompat.from(context).cancel(NOTIFICATION_ID)
        } catch (e: SecurityException) {
            // 通知権限が無いだけなので無視する。
        }
    }

    private fun canPostNotifications(context: Context): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return true
        return ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.POST_NOTIFICATIONS,
        ) == PackageManager.PERMISSION_GRANTED
    }
}
