package com.nayuta.ime.update

import android.content.Context
import android.content.pm.PackageManager
import java.io.File
import java.security.MessageDigest

/**
 * 端末に入っている APK の中身（SHA-256）を求める。
 *
 * GitHub Releases のアセットには `digest`（`sha256:...`）が入っているので、
 * 自分の APK のハッシュと比べれば「バージョン番号は同じでも中身が違う」
 * 再ビルドを更新として検出できる（issue #31）。
 *
 * 約 100MB を読むため、必ずバックグラウンドスレッドから呼ぶこと。
 */
object LocalApkDigest {

    /**
     * このアプリの APK の SHA-256（小文字 16 進）。
     *
     * 読めない・分割 APK などで単一ファイルが取れない場合は null
     * （呼び出し側はバージョン番号だけの判定に戻す）。
     */
    fun of(context: Context): String? {
        val path = try {
            context.packageManager.getApplicationInfo(context.packageName, 0).sourceDir
        } catch (e: PackageManager.NameNotFoundException) {
            null
        } ?: return null
        return try {
            of(File(path))
        } catch (e: Exception) {
            null
        }
    }

    /** [file] の SHA-256。読めなければ例外を投げる。 */
    fun of(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(BUFFER_BYTES)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    /**
     * GitHub が返すハッシュと自分の APK が違うか。
     *
     * どちらかが不明なら「同じ」とみなす（誤って再インストールを勧めない）。
     */
    fun differsFrom(current: String?, remote: String?): Boolean =
        !current.isNullOrEmpty() && !remote.isNullOrEmpty() &&
            !current.equals(remote, ignoreCase = true)

    private const val BUFFER_BYTES = 64 * 1024
}
