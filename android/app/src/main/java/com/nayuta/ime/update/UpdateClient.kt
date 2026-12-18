package com.nayuta.ime.update

import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL

/** 更新確認の失敗。メッセージはそのまま UI に出せる日本語にする。 */
class UpdateException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * GitHub Releases の 1 件分と、その評価結果。
 *
 * `libnayuta_android.so` の `evaluateReleaseUpdate` が返す JSON をそのまま写したもの。
 * 新旧判定（SemVer 比較・同じ番号でも APK の SHA-256 が違えば再ビルド扱い）と
 * 二重通知の抑止キーは Rust 側が決めるので、ここは値の入れ物でしかない
 * （`docs/rust-unification.md` §5.5）。
 */
data class ReleaseInfo(
    val tagName: String,
    /** このリリースを受け取るべきか（Rust の判定結果）。 */
    val available: Boolean = false,
    /** Rust が正規化したバージョン表記（例 `0.3.5-pre`）。 */
    val version: String,
    val name: String,
    /** リリースノート本文。 */
    val notes: String,
    val htmlUrl: String,
    /** APK アセットのファイル名（無いリリースでは null）。 */
    val apkName: String? = null,
    /** APK のダウンロード URL（無いリリースでは null）。 */
    val apkDownloadUrl: String? = null,
    val apkSizeBytes: Long = 0L,
    /** GitHub が返す APK の SHA-256（不明なら null）。 */
    val apkSha256: String? = null,
    /** `last_notified_tag` に保存する識別子（`tag@sha256`）。 */
    val notifyKey: String = "",
    /** バージョン番号が同じで APK だけ差し替わったリリースか。 */
    val isSameVersionRebuild: Boolean = false,
    /** プレリリースか（表示用。判定は Rust 側が済ませている）。 */
    val isPrerelease: Boolean = false,
) {
    /** 表示用のバージョン表記（`version` が空ならタグ）。 */
    val displayVersion: String get() = version.ifBlank { tagName }
}

/**
 * GitHub Releases からリリース一覧を取得し、Rust の判定コアへ渡す。
 *
 * - 通信は [HttpURLConnection] だけ（外部ライブラリなし）。取得するのは
 *   リリース一覧の JSON だけで、APK のダウンロードは行わない
 *   （更新版はブラウザで Releases を開いて入手してもらう。docs/in-app-update.md）。
 * - 判定（SemVer 比較・再ビルド検知・二重通知の抑止キー）は
 *   `nayuta-updater` の純粋コアを JNI 越しに使う。ネイティブ層は
 *   HTTP / TLS クライアントを一切持たない。
 */
class UpdateClient {

    /**
     * 最新リリースを取得する。リリースが 1 件も無ければ null。
     *
     * @param currentVersionName 端末に入っている `versionName`（例 `0.3.4`）
     * @param currentApkSha256 端末の APK の SHA-256（不明なら null）
     */
    fun fetchLatestRelease(
        currentVersionName: String,
        currentApkSha256: String? = null,
        includePrereleases: Boolean = com.nayuta.ime.NayutaSettings.includePrereleasesEnabled,
    ): ReleaseInfo? {
        val conn = openConnection(RELEASES_API_URL)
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
            return evaluate(body, currentVersionName, currentApkSha256, includePrereleases)
        } catch (e: UpdateException) {
            throw e
        } catch (e: Exception) {
            throw UpdateException("更新情報の取得に失敗しました: ${e.message}", e)
        } finally {
            conn.disconnect()
        }
    }

    /**
     * 取得済みの GitHub Releases JSON を Rust の判定コアへ渡す。
     *
     * 通信を挟まないので、単体テストはここへ固定の JSON を流す。
     * 配列（`/releases`）と単一オブジェクト（`/releases/latest`）のどちらでもよい。
     */
    fun evaluate(
        releasesJson: String,
        currentVersionName: String,
        currentApkSha256: String? = null,
        includePrereleases: Boolean = com.nayuta.ime.NayutaSettings.includePrereleasesEnabled,
    ): ReleaseInfo? {
        val handle = NayutaRustBridge.handle()
        val json = if (handle == NayutaRustBridge.INVALID_HANDLE) {
            return null
        } else {
            NayutaRustBridge.backend().evaluateReleaseUpdateJson(
                releasesJson,
                currentVersionName,
                currentApkSha256,
                includePrereleases,
            )
        }
        val result = MiniJson.parseObject(json)
        MiniJson.string(result["error"])?.let { error ->
            if (error.isNotEmpty()) throw UpdateException("更新情報の解析に失敗しました: $error")
        }
        val tag = MiniJson.string(result["tag_name"]).orEmpty()
        if (tag.isEmpty()) return null
        val version = MiniJson.string(result["version"]).orEmpty()
        return ReleaseInfo(
            tagName = tag,
            available = MiniJson.bool(result["available"]) ?: false,
            version = version.ifBlank { tag },
            name = MiniJson.string(result["name"]).orEmpty().ifBlank { tag },
            notes = MiniJson.string(result["body"]).orEmpty(),
            htmlUrl = MiniJson.string(result["html_url"]).orEmpty(),
            apkName = MiniJson.string(result["apk_name"]),
            apkDownloadUrl = MiniJson.string(result["apk_download_url"]),
            apkSizeBytes = MiniJson.long(result["apk_size_bytes"]) ?: 0L,
            apkSha256 = MiniJson.string(result["apk_sha256"]),
            notifyKey = MiniJson.string(result["notify_key"]).orEmpty(),
            isSameVersionRebuild = MiniJson.bool(result["is_same_version_rebuild"]) ?: false,
            isPrerelease = version.contains('-'),
        )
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
        /** リポジトリ（表示用）。 */
        const val REPOSITORY_URL = "https://github.com/mineral232323/nayuta"

        /** Releases ページ（ブラウザで開く用）。 */
        const val RELEASES_PAGE_URL = "$REPOSITORY_URL/releases"

        /**
         * 最新リリース一覧。
         *
         * `/releases/latest` は prerelease を返さないため使わない。本リポジトリは
         * `v<version>-pre` の prerelease で配布している。統合リポジトリには Desktop
         * 配布物のみのリリースも並ぶため、`per_page` を広げて APK を持つリリースまで
         * 遡れるようにする。
         */
        const val RELEASES_API_URL =
            "https://api.github.com/repos/mineral232323/nayuta/releases?per_page=30"

        /** プレリリースも更新候補に含める（本リポジトリの配布形態に合わせる）。 */
        const val INCLUDE_PRERELEASES = true

        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 20_000
        private const val MAX_RELEASE_JSON_BYTES = 2 * 1024 * 1024
        private const val HTTP_TOO_MANY_REQUESTS = 429
    }
}
