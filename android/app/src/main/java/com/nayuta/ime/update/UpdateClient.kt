package com.nayuta.ime.update

import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL

/** 更新確認の失敗。メッセージはそのまま UI に出せる日本語にする。 */
class UpdateException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * GitHub Releases から最新リリースを取得する。
 *
 * - 外部ライブラリは使わず [HttpURLConnection] のみ。
 * - 取得するのはリリース一覧の JSON だけで、APK のダウンロードは行わない
 *   （更新版はブラウザで Releases を開いて入手してもらう。docs/in-app-update.md）。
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

    companion object {
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 20_000
        private const val MAX_RELEASE_JSON_BYTES = 2 * 1024 * 1024
        private const val HTTP_TOO_MANY_REQUESTS = 429
    }
}
