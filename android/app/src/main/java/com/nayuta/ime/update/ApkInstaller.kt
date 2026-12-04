package com.nayuta.ime.update

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.core.content.FileProvider
import java.io.File

/**
 * ダウンロード済み APK のインストール起動とキャッシュ管理。
 *
 * APK は約 85MB あるため、`cacheDir/updates/` に残った不要ファイルは早めに消す。
 */
object ApkInstaller {

    /** `cacheDir/updates`。無ければ作る。 */
    fun updatesDir(context: Context): File =
        File(context.cacheDir, "updates").apply { if (!isDirectory) mkdirs() }

    /** 提供元不明アプリのインストールを許可済みか（Android 8.0+）。 */
    fun canRequestPackageInstalls(context: Context): Boolean =
        context.packageManager.canRequestPackageInstalls()

    /** 提供元不明アプリの許可画面。 */
    fun buildUnknownSourcesIntent(context: Context): Intent =
        Intent(
            Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
            Uri.parse("package:${context.packageName}"),
        )

    /**
     * インストール画面を開く。
     *
     * FileProvider の URI に読み取り許可を付けて渡す（file:// は Android 7+ で禁止）。
     */
    fun launchInstall(context: Context, apkFile: File) {
        if (!apkFile.isFile) throw UpdateException("インストールする APK が見つかりません")
        val uri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.fileprovider",
            apkFile,
        )
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    }

    /**
     * `cacheDir/updates/` の不要ファイルを削除する。
     *
     * @param keepFileName 残すファイル名（ダウンロード中・検証済みの APK）。null なら全部消す。
     */
    fun cleanupOldApks(context: Context, keepFileName: String? = null) {
        val dir = File(context.cacheDir, "updates")
        if (!dir.isDirectory) return
        for (file in dir.listFiles() ?: return) {
            if (!file.isFile) continue
            val keep = keepFileName != null &&
                (file.name == keepFileName || file.name == "$keepFileName.tmp")
            if (keep) continue
            file.delete()
        }
    }
}
