package com.nayuta.ime.update

import java.net.URI

/**
 * アップデート確認で使う URL と、ダウンロード先として許可するホストの検証。
 *
 * 通信はこのパッケージ内に閉じる。URL は必ずここを通してから開く
 * （GitHub Releases の API が返す URL をそのまま信頼しない）。
 */
object UpdateUrls {

    /** リポジトリ（表示用）。 */
    const val REPOSITORY_URL = "https://github.com/mineral232323/nayuta"

    /** Releases ページ（ブラウザで開く用）。 */
    const val RELEASES_PAGE_URL = "$REPOSITORY_URL/releases"

    /**
     * 最新リリース一覧。
     *
     * `/releases/latest` は prerelease を返さないため使わない。
     * 本リポジトリは `v<version>-pre` の prerelease で配布している。
     *
     * 統合リポジトリには Desktop 配布物のみのリリースも並ぶため、`per_page` を広げて
     * APK を持つリリースまで遡れるようにする。
     */
    const val RELEASES_API_URL =
        "https://api.github.com/repos/mineral232323/nayuta/releases?per_page=30"

    /**
     * APK のダウンロード先として許可する URL か。
     *
     * - `https` のみ（`http` は不可）
     * - ホストは `github.com` / `api.github.com` / `*.githubusercontent.com`
     */
    fun isAllowedDownloadUrl(url: String): Boolean {
        val uri = parseHttps(url) ?: return false
        val host = uri.host?.lowercase() ?: return false
        return host == "github.com" ||
            host == "api.github.com" ||
            host.endsWith(".githubusercontent.com")
    }

    /** ブラウザで開いてよいリリースページか（`https` + `github.com` のみ）。 */
    fun isAllowedReleasePageUrl(url: String): Boolean {
        val uri = parseHttps(url) ?: return false
        return uri.host?.lowercase() == "github.com"
    }

    /** `https` でホストを持つ URI だけを返す。 */
    private fun parseHttps(url: String): URI? {
        if (url.isBlank()) return null
        val uri = try {
            URI(url)
        } catch (e: Exception) {
            return null
        }
        if (!uri.scheme.equals("https", ignoreCase = true)) return null
        if (uri.host.isNullOrBlank()) return null
        return uri
    }
}
