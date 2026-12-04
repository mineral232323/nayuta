package com.nayuta.ime.update

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** ダウンロード URL の HTTPS / ホスト検証（設計書 3.2）。 */
class UpdateUrlsTest {

    @Test
    fun `allows github and release asset hosts over https`() {
        assertTrue(
            UpdateUrls.isAllowedDownloadUrl(
                "https://github.com/mineral232323/nayuta/releases/download/v0.2.11-pre/nayuta-v0.2.11-release.apk",
            ),
        )
        assertTrue(
            UpdateUrls.isAllowedDownloadUrl(
                "https://api.github.com/repos/mineral232323/nayuta/releases/assets/1",
            ),
        )
        assertTrue(UpdateUrls.isAllowedDownloadUrl("https://objects.githubusercontent.com/a/b.apk"))
        assertTrue(
            UpdateUrls.isAllowedDownloadUrl(
                "https://release-assets.githubusercontent.com/github-production-release-asset/a.apk",
            ),
        )
    }

    @Test
    fun `rejects http and lookalike hosts`() {
        assertFalse(UpdateUrls.isAllowedDownloadUrl("http://github.com/a/b.apk"))
        assertFalse(UpdateUrls.isAllowedDownloadUrl("https://github.com.evil.com/a/b.apk"))
        assertFalse(UpdateUrls.isAllowedDownloadUrl("https://evilgithubusercontent.com/a/b.apk"))
        assertFalse(UpdateUrls.isAllowedDownloadUrl("https://github.com@evil.com/a/b.apk"))
        assertFalse(UpdateUrls.isAllowedDownloadUrl("https://example.com/a/b.apk"))
        assertFalse(UpdateUrls.isAllowedDownloadUrl(""))
        assertFalse(UpdateUrls.isAllowedDownloadUrl("not a url"))
    }

    @Test
    fun `release page must be https github dot com`() {
        assertTrue(
            UpdateUrls.isAllowedReleasePageUrl(
                "https://github.com/mineral232323/nayuta/releases/tag/v0.2.11-pre",
            ),
        )
        assertFalse(
            UpdateUrls.isAllowedReleasePageUrl(
                "https://api.github.com/repos/mineral232323/nayuta/releases",
            ),
        )
        assertFalse(
            UpdateUrls.isAllowedReleasePageUrl(
                "http://github.com/mineral232323/nayuta/releases",
            ),
        )
        assertFalse(UpdateUrls.isAllowedReleasePageUrl("https://github.com.evil.com/a"))
        assertFalse(UpdateUrls.isAllowedReleasePageUrl(""))
    }
}
