package com.nayuta.ime.update

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * GitHub Releases API 互換 JSON からの最新リリース選定（設計書 3.3）。
 * `org.json` を使うため Robolectric 上で実行する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class GitHubReleaseParserTest {

    private fun release(
        tag: String,
        draft: Boolean = false,
        prerelease: Boolean = false,
        assets: List<Pair<String, String>> = listOf(
            "nayuta-v0.0.0-release.apk" to
                "https://github.com/mineral232323/nayuta/releases/download/$tag/nayuta-release.apk",
        ),
        digest: String = "sha256:${"a".repeat(64)}",
): JSONObject {
        val array = JSONArray()
        for ((name, url) in assets) {
            array.put(
                JSONObject()
                    .put("name", name)
                    .put("browser_download_url", url)
                    .put("size", 12345L)
                    .put("digest", digest),
            )
        }
        return JSONObject()
            .put("tag_name", tag)
            .put("name", "Nayuta $tag")
            .put("body", "リリースノート $tag")
            .put("html_url", "https://github.com/mineral232323/nayuta/releases/tag/$tag")
            .put("draft", draft)
            .put("prerelease", prerelease)
            .put("assets", array)
    }

    private fun releases(vararg items: JSONObject): String =
        JSONArray().apply { items.forEach { put(it) } }.toString()

    @Test
    fun `selects newest release with an allowed apk`() {
        val json = releases(
            release("v0.2.11-pre", prerelease = true),
            release("v0.2.12-pre", prerelease = true),
            release("v0.2.10-pre", prerelease = true),
            release("v0.3.0-pre", draft = true, prerelease = true),
            release("v0.4.0-pre", assets = emptyList()),
            release(
                "v0.5.0-pre",
                assets = listOf("evil.apk" to "https://evil.example.com/evil.apk"),
            ),
            release("not-a-version"),
        )
        val latest = GitHubReleaseParser.selectLatest(json)
        assertEquals("v0.2.12-pre", latest?.tagName)
        assertEquals(SemVer(0, 2, 12, true), latest?.version)
    }

    @Test
    fun `prefers release apk asset`() {
        val json = releases(
            release(
                "v0.2.11-pre",
                assets = listOf(
                    "nayuta-v0.2.11.apk" to
                        "https://github.com/mineral232323/nayuta/releases/download/v0.2.11-pre/nayuta.apk",
                    "nayuta-v0.2.11-release.apk" to
                        "https://github.com/mineral232323/nayuta/releases/download/v0.2.11-pre/nayuta-release.apk",
                ),
            ),
        )
        val release = GitHubReleaseParser.selectLatest(json)!!
        assertEquals("nayuta-v0.2.11-release.apk", release.apkName)
        assertTrue(release.apkDownloadUrl.endsWith("nayuta-release.apk"))
    }

    @Test
    fun `skips disallowed urls and falls back to a valid apk`() {
        val json = releases(
            release(
                "v0.2.11-pre",
                assets = listOf(
                    "nayuta-v0.2.11-release.apk" to "https://evil.example.com/nayuta-release.apk",
                    "nayuta-v0.2.11.apk" to
                        "https://objects.githubusercontent.com/nayuta-v0.2.11.apk",
                ),
            ),
        )
        val release = GitHubReleaseParser.selectLatest(json)!!
        assertEquals("nayuta-v0.2.11.apk", release.apkName)
        assertEquals("https://objects.githubusercontent.com/nayuta-v0.2.11.apk", release.apkDownloadUrl)
    }

    @Test
    fun `excludes release when every apk url is disallowed`() {
        val json = releases(
            release(
                "v0.2.11-pre",
                assets = listOf(
                    "nayuta-v0.2.11-release.apk" to "http://github.com/nayuta-release.apk",
                    "nayuta-v0.2.11.apk" to "https://github.com.evil.com/nayuta.apk",
                ),
            ),
        )
        assertNull(GitHubReleaseParser.selectLatest(json))
    }

    @Test
    fun `stable release wins over prerelease with the same numbers`() {
        val json = releases(
            release("v0.2.11-pre", prerelease = true),
            release("v0.2.11", prerelease = false),
        )
        val release = GitHubReleaseParser.selectLatest(json)!!
        assertEquals("v0.2.11", release.tagName)
        assertFalse(release.isPrerelease)
    }

    @Test
    fun `parses release fields`() {
        val json = releases(release("v0.2.11-pre", prerelease = true))
        val release = GitHubReleaseParser.selectLatest(json)!!
        assertEquals("Nayuta v0.2.11-pre", release.name)
        assertEquals("リリースノート v0.2.11-pre", release.notes)
        assertEquals(
            "https://github.com/mineral232323/nayuta/releases/tag/v0.2.11-pre",
            release.htmlUrl,
        )
        assertEquals(12345L, release.apkSizeBytes)
        assertTrue(release.isPrerelease)
        assertTrue(GitHubReleaseParser.parseReleases("[]").isEmpty())
        assertNull(GitHubReleaseParser.selectLatest("not json"))
    }

    @Test
    fun `apk アセットの sha256 を読み取る`() {
        val hash = "0123456789abcdef".repeat(4)
        val json = releases(release("v0.2.18-pre", digest = "sha256:$hash"))
        assertEquals(hash, GitHubReleaseParser.selectLatest(json)?.apkSha256)
    }

    @Test
    fun `大文字や sha512 の digest は扱いを分ける`() {
        val hash = "ABCDEF0123456789".repeat(4)
        val upper = releases(release("v0.2.18-pre", digest = "SHA256:$hash"))
        assertEquals(hash.lowercase(), GitHubReleaseParser.selectLatest(upper)?.apkSha256)

        // sha256 以外・長さ違いは「不明」として空文字にする（判定はバージョン番号だけに戻る）
        val sha512 = releases(release("v0.2.18-pre", digest = "sha512:${"a".repeat(128)}"))
        assertEquals("", GitHubReleaseParser.selectLatest(sha512)?.apkSha256)
        val broken = releases(release("v0.2.18-pre", digest = "sha256:short"))
        assertEquals("", GitHubReleaseParser.selectLatest(broken)?.apkSha256)
        val empty = releases(release("v0.2.18-pre", digest = ""))
        assertEquals("", GitHubReleaseParser.selectLatest(empty)?.apkSha256)
    }
}
