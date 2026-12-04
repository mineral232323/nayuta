package com.nayuta.ime.update

import org.json.JSONArray
import org.json.JSONObject

/**
 * GitHub Releases API の JSON から、配布用 APK を持つ最新リリースを選ぶ。
 *
 * 端末内の通信・更新処理にだけ使う。入力内容は一切送らない。
 */
data class ReleaseInfo(
    val tagName: String,
    val version: SemVer,
    val name: String,
    val notes: String,
    val htmlUrl: String,
    val apkName: String,
    val apkDownloadUrl: String,
    val apkSizeBytes: Long,
    val isPrerelease: Boolean,
)

object GitHubReleaseParser {

    /** 配列 JSON をパースし、APK を持つリリースだけを返す。 */
    fun parseReleases(json: String): List<ReleaseInfo> {
        val array = try {
            JSONArray(json)
        } catch (e: Exception) {
            return emptyList()
        }
        val result = ArrayList<ReleaseInfo>(array.length())
        for (i in 0 until array.length()) {
            val obj = array.optJSONObject(i) ?: continue
            parseRelease(obj)?.let { result.add(it) }
        }
        return result
    }

    /**
     * 最新リリースを 1 件返す。無ければ null。
     *
     * 同一数値のバージョンが並ぶ場合は [SemVer.compareTo] により正式版が優先される。
     */
    fun selectLatest(json: String): ReleaseInfo? =
        parseReleases(json).maxWithOrNull(compareBy { it.version })

    /** 1 リリース分の JSON をパースする。選定対象外なら null。 */
    fun parseRelease(obj: JSONObject): ReleaseInfo? {
        // 下書きは公開前なので除外する。
        if (obj.optBoolean("draft", false)) return null

        val tagName = obj.optString("tag_name", "")
        val version = SemVer.parse(tagName) ?: return null

        val asset = selectApkAsset(obj.optJSONArray("assets")) ?: return null

        return ReleaseInfo(
            tagName = tagName,
            version = version,
            name = obj.optString("name", tagName).ifBlank { tagName },
            notes = obj.optString("body", ""),
            htmlUrl = obj.optString("html_url", ""),
            apkName = asset.name,
            apkDownloadUrl = asset.url,
            apkSizeBytes = asset.size,
            isPrerelease = obj.optBoolean("prerelease", version.isPrerelease),
        )
    }

    private data class ApkAsset(val name: String, val url: String, val size: Long)

    /**
     * `assets` から APK を選ぶ。
     *
     * 1. `-release.apk` を最優先
     * 2. 無ければ `.apk`
     *
     * いずれも `browser_download_url` が許可ホスト（HTTPS）のものだけを対象にする。
     */
    private fun selectApkAsset(assets: JSONArray?): ApkAsset? {
        if (assets == null) return null
        val candidates = ArrayList<ApkAsset>(assets.length())
        for (i in 0 until assets.length()) {
            val asset = assets.optJSONObject(i) ?: continue
            val name = asset.optString("name", "")
            if (!name.endsWith(".apk")) continue
            val url = asset.optString("browser_download_url", "")
            if (!UpdateUrls.isAllowedDownloadUrl(url)) continue
            candidates.add(ApkAsset(name, url, asset.optLong("size", 0L)))
        }
        if (candidates.isEmpty()) return null
        return candidates.firstOrNull { it.name.endsWith("-release.apk") } ?: candidates.first()
    }
}
