package com.nayuta.ime.update

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean

/** 更新確認・ダウンロードの失敗。メッセージはそのまま UI に出せる日本語にする。 */
class UpdateException(message: String, cause: Throwable? = null) : Exception(message, cause)

/** ユーザー操作によるダウンロードの中止。 */
class UpdateDownloadCancelled : Exception("ダウンロードをキャンセルしました")

/**
 * GitHub Releases からの最新リリース取得と APK ダウンロード。
 *
 * - 外部ライブラリは使わず [HttpURLConnection] のみ。
 * - リダイレクトは自動追跡せず、遷移先 URL を毎回 [UpdateUrls] で検証する。
 */
class UpdateClient {

    /** 最新リリースを取得する。APK 付きリリースが無ければ null。 */
    fun fetchLatestRelease(currentVersionName: String): ReleaseInfo? {
        val conn = openConnection(UpdateUrls.RELEASES_API_URL)
        try {
            conn.setRequestProperty("Accept", "application/vnd.github+json")
            conn.setRequestProperty("User-Agent", "Nayuta-IME/$currentVersionName")
            val code = conn.responseCode
            if (code != HttpURLConnection.HTTP_OK) {
                val message = when (code) {
                    HttpURLConnection.HTTP_FORBIDDEN,
                    HTTP_TOO_MANY_REQUESTS,
                    -> "GitHub の API レート制限に達しました。しばらく待ってから再確認してください。"
                    else -> "更新情報の取得に失敗しました (HTTP $code)"
                }
                throw UpdateException(message)
            }
            val body = conn.inputStream.use { readLimited(it, MAX_RELEASE_JSON_BYTES) }
            return GitHubReleaseParser.selectLatest(body)
        } catch (e: UpdateException) {
            throw e
        } catch (e: Exception) {
            throw UpdateException("更新情報の取得に失敗しました: ${e.message}", e)
        } finally {
            conn.disconnect()
        }
    }

    /**
     * APK を `destDir` へダウンロードする。
     *
     * `.tmp` に書き出してから本ファイルへリネームする。途中で失敗・キャンセルした
     * 場合は `.tmp` を残さない。
     *
     * @param cancelFlag 真になったら中断する
     * @param onProgress (ダウンロード済みバイト, 全体バイト)。全体が不明なら 0
     */
    fun downloadApk(
        release: ReleaseInfo,
        destDir: File,
        cancelFlag: AtomicBoolean,
        onProgress: (downloaded: Long, total: Long) -> Unit,
    ): File {
        if (cancelFlag.get()) throw UpdateDownloadCancelled()
        if (!destDir.isDirectory && !destDir.mkdirs()) {
            throw UpdateException("ダウンロード用フォルダを作成できません: ${destDir.absolutePath}")
        }

        val fileName = apkFileName(release)
        val tmpFile = File(destDir, "$fileName.tmp")
        val targetFile = File(destDir, fileName)

        val conn = try {
            openFollowingRedirects(release.apkDownloadUrl)
        } catch (e: Exception) {
            tmpFile.delete()
            throw e
        }

        try {
            val contentLength = conn.contentLengthLong
            val totalBytes = if (contentLength > 0) contentLength else release.apkSizeBytes
            var downloaded = 0L

            conn.inputStream.use { input ->
                tmpFile.outputStream().use { output ->
                    val buffer = ByteArray(DOWNLOAD_BUFFER_BYTES)
                    while (true) {
                        if (cancelFlag.get()) throw UpdateDownloadCancelled()
                        val read = input.read(buffer)
                        if (read < 0) break
                        downloaded += read
                        if (downloaded > MAX_APK_BYTES) {
                            throw UpdateException("APK がサイズ上限（300MB）を超えたため中止しました")
                        }
                        output.write(buffer, 0, read)
                        onProgress(downloaded, totalBytes)
                    }
                    output.flush()
                }
            }

            if (cancelFlag.get()) throw UpdateDownloadCancelled()

            // Content-Length が無いレスポンスもあるため、API が返すサイズで補う。
            val expected = if (contentLength > 0) contentLength else release.apkSizeBytes
            if (expected > 0 && tmpFile.length() != expected) {
                throw UpdateException(
                    "ダウンロードした APK のサイズが一致しません" +
                        "（期待 $expected バイト / 実際 ${tmpFile.length()} バイト）",
                )
            }

            if (targetFile.exists() && !targetFile.delete()) {
                throw UpdateException("古い APK を削除できません: ${targetFile.name}")
            }
            if (!tmpFile.renameTo(targetFile)) {
                throw UpdateException("ダウンロードした APK を保存できません")
            }
            return targetFile
        } catch (e: Throwable) {
            tmpFile.delete()
            if (cancelFlag.get() && e !is UpdateDownloadCancelled) {
                throw UpdateDownloadCancelled()
            }
            throw e
        } finally {
            conn.disconnect()
        }
    }

    /**
     * リダイレクトを最大 [MAX_REDIRECTS] 回まで手動で追跡する。
     * 各遷移先 URL は必ずダウンロード許可ホストか検証する。
     */
    private fun openFollowingRedirects(startUrl: String): HttpURLConnection {
        var currentUrl = startUrl
        var redirects = 0
        while (true) {
            if (!UpdateUrls.isAllowedDownloadUrl(currentUrl)) {
                throw UpdateException("許可されていないダウンロード URL です: $currentUrl")
            }
            val conn = openConnection(currentUrl)
            val code = try {
                conn.responseCode
            } catch (e: Exception) {
                conn.disconnect()
                throw UpdateException("APK のダウンロードに失敗しました: ${e.message}", e)
            }

            if (code in REDIRECT_CODES) {
                val location = conn.getHeaderField("Location")
                conn.disconnect()
                if (location.isNullOrBlank()) {
                    throw UpdateException("リダイレクト先が指定されていません (HTTP $code)")
                }
                if (redirects >= MAX_REDIRECTS) {
                    throw UpdateException("リダイレクトが多すぎます")
                }
                currentUrl = try {
                    URI(currentUrl).resolve(location).toString()
                } catch (e: Exception) {
                    throw UpdateException("リダイレクト先 URL を解釈できません", e)
                }
                redirects++
                continue
            }

            if (code !in 200..299) {
                conn.disconnect()
                throw UpdateException("APK のダウンロードに失敗しました (HTTP $code)")
            }
            return conn
        }
    }

    private fun openConnection(url: String): HttpURLConnection =
        (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = CONNECT_TIMEOUT_MS
            readTimeout = READ_TIMEOUT_MS
            instanceFollowRedirects = false
            useCaches = false
            setRequestProperty("User-Agent", "Nayuta-IME")
        }

    private fun readLimited(input: InputStream, limit: Int): String {
        val out = ByteArrayOutputStream()
        val buffer = ByteArray(16 * 1024)
        var total = 0
        while (true) {
            val read = input.read(buffer)
            if (read < 0) break
            total += read
            if (total > limit) throw UpdateException("更新情報が大きすぎます")
            out.write(buffer, 0, read)
        }
        return String(out.toByteArray(), Charsets.UTF_8)
    }

    /** 保存に使う APK ファイル名（キャッシュ再利用の判定にも使う）。 */
    fun apkFileName(release: ReleaseInfo): String = sanitizeFileName(release.apkName)

    /** ファイル名からディレクトリ要素・危険な文字を落とす。 */
    private fun sanitizeFileName(raw: String): String {
        val base = raw.substringAfterLast('/')
            .substringAfterLast('\\')
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
            .trim('.')
        return if (base.length > 4 && base.endsWith(".apk")) base else "nayuta-update.apk"
    }

    companion object {
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 20_000
        private const val MAX_REDIRECTS = 5
        private const val MAX_RELEASE_JSON_BYTES = 2 * 1024 * 1024
        private const val DOWNLOAD_BUFFER_BYTES = 64 * 1024
        private const val HTTP_TOO_MANY_REQUESTS = 429
        private const val MAX_APK_BYTES = 300L * 1024 * 1024
        private val REDIRECT_CODES = setOf(301, 302, 303, 307, 308)
    }
}
