package com.nayuta.ime.update

import android.content.Context
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.os.Build
import java.io.File
import java.security.MessageDigest

/**
 * インストール画面を開く前の APK 検証。
 *
 * ダウンロードしたファイルが「Nayuta 本人が署名した、同じか新しいバージョン」で
 * あることを確認する。ここを通らない APK はインストールに回さない。
 */
object ApkVerifier {

    /**
     * [apkFile] を検証する。問題があれば [UpdateException] を投げる。
     *
     * 1. APK のパッケージ名が自分と一致する
     * 2. 署名証明書（SHA-256）の集合が現在のアプリと一致する
     * 3. バージョンコードが現在以上（ダウングレード防止）
     */
    fun verify(context: Context, apkFile: File) {
        val pm = context.packageManager
        val archive = try {
            pm.getPackageArchiveInfo(apkFile.absolutePath, signatureFlags())
        } catch (e: Exception) {
            null
        } ?: throw UpdateException("ダウンロードした APK を読み込めませんでした")

        if (archive.packageName != context.packageName) {
            throw UpdateException(
                "ダウンロードした APK のパッケージ名が一致しません" +
                    "（${archive.packageName} / 期待 ${context.packageName}）",
            )
        }

        val archiveDigests = signingDigests(archive)
        if (archiveDigests.isEmpty()) {
            throw UpdateException("ダウンロードした APK の署名を読み取れませんでした")
        }
        val currentDigests = signingDigests(
            try {
                pm.getPackageInfo(context.packageName, signatureFlags())
            } catch (e: Exception) {
                throw UpdateException("現在のアプリの署名を読み取れませんでした", e)
            },
        )
        if (currentDigests.isEmpty() || archiveDigests != currentDigests) {
            throw UpdateException(
                "署名が現在のアプリと一致しません（debug ビルドから release 版への直接更新はできません）",
            )
        }

        if (versionCode(archive) < versionCode(context)) {
            throw UpdateException(
                "ダウンロードした APK が現在のバージョンより古いためインストールできません",
            )
        }
    }

    /** API 28+ は署名証明書、API 26–27 は旧 signatures を使う。 */
    private fun signatureFlags(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            PackageManager.GET_SIGNING_CERTIFICATES
        } else {
            @Suppress("DEPRECATION")
            PackageManager.GET_SIGNATURES
        }

    private fun signingDigests(info: PackageInfo): Set<String> {
        val signatures = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val signingInfo = info.signingInfo ?: return emptySet()
            if (signingInfo.hasMultipleSigners()) {
                signingInfo.apkContentsSigners
            } else {
                signingInfo.signingCertificateHistory
            }
        } else {
            @Suppress("DEPRECATION")
            info.signatures ?: return emptySet()
        }
        return signatures
            .filterNotNull()
            .map { sha256(it.toByteArray()) }
            .toSet()
    }

    private fun versionCode(context: Context): Long = try {
        versionCode(context.packageManager.getPackageInfo(context.packageName, 0))
    } catch (e: Exception) {
        0L
    }

    private fun versionCode(info: PackageInfo): Long =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            info.longVersionCode
        } else {
            @Suppress("DEPRECATION")
            info.versionCode.toLong()
        }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
}
