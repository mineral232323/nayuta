package com.nayuta.ime.update

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 「同じバージョンでも中身が違えば更新」の判定（issue #31）。
 *
 * master にマージするたび `release.yml` が同じ `vX.Y.Z-pre` の APK を差し替えるため、
 * バージョン番号だけ見ていると再ビルドを取りこぼす。
 */
class UpdateDecisionTest {

    private val current = "0.2.18"
    private val currentHash = "a".repeat(64)

    private fun release(
        tag: String = "v0.2.18-pre",
        sha256: String = "",
    ) = ReleaseInfo(
        tagName = tag,
        version = SemVer.parse(tag)!!,
        name = tag,
        notes = "",
        htmlUrl = "https://github.com/mineral232323/nayuta/releases/tag/$tag",
        apkName = "nayuta-v0.2.18-release.apk",
        apkDownloadUrl = "https://github.com/mineral232323/nayuta/releases/download/$tag/a.apk",
        apkSizeBytes = 100L,
        isPrerelease = true,
        apkSha256 = sha256,
    )

    @Test
    fun `バージョンが上がっていれば更新`() {
        assertTrue(
            UpdateDecision.isUpdateAvailable(
                current,
                currentHash,
                release(tag = "v0.2.19-pre", sha256 = "b".repeat(64)),
            ),
        )
    }

    @Test
    fun `同じバージョンでハッシュが同じなら更新ではない`() {
        assertFalse(
            UpdateDecision.isUpdateAvailable(current, currentHash, release(sha256 = currentHash)),
        )
    }

    @Test
    fun `同じバージョンでもハッシュが違えば更新`() {
        assertTrue(
            UpdateDecision.isUpdateAvailable(
                current,
                currentHash,
                release(sha256 = "b".repeat(64)),
            ),
        )
    }

    @Test
    fun `大文字のハッシュも同じものとして扱う`() {
        assertFalse(
            UpdateDecision.isUpdateAvailable(
                current,
                currentHash.uppercase(),
                release(sha256 = currentHash),
            ),
        )
    }

    @Test
    fun `ハッシュが不明ならバージョン番号だけで判定する`() {
        // 古いリリースは digest を持たない。この場合は誤って再インストールを勧めない。
        assertFalse(UpdateDecision.isUpdateAvailable(current, currentHash, release(sha256 = "")))
        assertFalse(UpdateDecision.isUpdateAvailable(current, null, release(sha256 = "b".repeat(64))))
        // 番号が上がっていれば、ハッシュが無くても更新。
        assertTrue(
            UpdateDecision.isUpdateAvailable(
                current,
                null,
                release(tag = "v0.2.19-pre", sha256 = ""),
            ),
        )
    }

    @Test
    fun `新しい番号なら再ビルド扱いにしない`() {
        val newer = release(tag = "v0.2.19-pre", sha256 = "b".repeat(64))
        assertFalse(UpdateDecision.isSameVersionRebuild(current, newer))
        assertTrue(
            UpdateDecision.isSameVersionRebuild(
                current,
                release(sha256 = "b".repeat(64)),
            ),
        )
    }

    @Test
    fun `通知の重複抑止キーはハッシュを含む`() {
        assertEquals(
            "v0.2.18-pre@${"a".repeat(64)}",
            UpdateDecision.notifyKey(release(sha256 = "a".repeat(64))),
        )
        // ハッシュが無いリリースは従来どおりタグだけ。
        assertEquals("v0.2.18-pre", UpdateDecision.notifyKey(release(sha256 = "")))
    }
}
