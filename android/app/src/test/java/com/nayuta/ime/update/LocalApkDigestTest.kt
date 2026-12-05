package com.nayuta.ime.update

import java.io.File
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/**
 * 端末内 APK の SHA-256（issue #31）。
 *
 * [LocalApkDigest.of] の Android 依存は `sourceDir` の取得だけなので、
 * ファイル版は素の JVM テストで検証する。
 */
class LocalApkDigestTest {

    @get:Rule
    val folder = TemporaryFolder()

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    @Test
    fun `ファイルの sha256 を小文字 16 進で返す`() {
        val bytes = ByteArray(200_000) { (it % 251).toByte() }
        val file = folder.newFile("app.apk").apply { writeBytes(bytes) }
        assertEquals(sha256(bytes), LocalApkDigest.of(file))
    }

    @Test
    fun `ハッシュが一致すれば差分なし`() {
        val hash = "a".repeat(64)
        assertFalse(LocalApkDigest.differsFrom(hash, hash))
        assertTrue(LocalApkDigest.differsFrom(hash, "b".repeat(64)))
    }

    @Test
    fun `どちらかが不明なら差分なしとして扱う`() {
        // 古いリリース（digest 無し）や APK を読めない端末で、誤って再インストールを
        // 勧めないようにする。
        assertFalse(LocalApkDigest.differsFrom(null, "b".repeat(64)))
        assertFalse(LocalApkDigest.differsFrom("a".repeat(64), ""))
        assertFalse(LocalApkDigest.differsFrom(null, null))
    }

    @Test
    fun `空ファイルも扱える`() {
        val file = File(folder.root, "empty.apk").apply { writeBytes(ByteArray(0)) }
        assertEquals(sha256(ByteArray(0)), LocalApkDigest.of(file))
    }
}
