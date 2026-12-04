package com.nayuta.ime.update

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** タグと versionName の比較ルール（設計書 3.1）。 */
class SemVerTest {

    @Test
    fun `parses prerelease tag and plain version`() {
        assertEquals(SemVer(0, 2, 11, isPrerelease = true), SemVer.parse("v0.2.11-pre"))
        assertEquals(SemVer(0, 2, 11, isPrerelease = false), SemVer.parse("0.2.11"))
        assertEquals(SemVer(1, 2, 3, isPrerelease = false), SemVer.parse("v1.2.3"))
        assertEquals(SemVer(1, 0, 0, isPrerelease = true), SemVer.parse("v1.0.0-rc1"))
    }

    @Test
    fun `rejects malformed versions`() {
        assertNull(SemVer.parse(""))
        assertNull(SemVer.parse("abc"))
        assertNull(SemVer.parse("1.2"))
        assertNull(SemVer.parse("1.2.3.4"))
        assertNull(SemVer.parse("v1.2.x"))
        assertNull(SemVer.parse("-pre"))
        assertNull(SemVer.parse("v-1.2.3"))
    }

    @Test
    fun `newer comparison ignores prerelease suffix`() {
        val current = SemVer.parse("0.2.11")!!
        assertFalse(SemVer.parse("v0.2.11-pre")!!.isNewerThan(current))
        assertTrue(SemVer.parse("v0.2.12-pre")!!.isNewerThan(current))
        assertFalse(SemVer.parse("v0.2.10-pre")!!.isNewerThan(current))
        assertTrue(SemVer.parse("v0.10.0-pre")!!.isNewerThan(current))
        // 同じ数値ならプレリリースでも「新しくない」。
        assertFalse(SemVer.parse("v0.2.11")!!.isNewerThan(current))
    }

    @Test
    fun `compareTo puts stable release above prerelease with same numbers`() {
        val stable = SemVer.parse("0.2.11")!!
        val pre = SemVer.parse("v0.2.11-pre")!!
        assertTrue(stable > pre)
        assertTrue(pre < stable)
        assertEquals(0, SemVer(0, 2, 11, false).compareTo(SemVer(0, 2, 11, false)))
    }

    @Test
    fun `compareTo orders numeric parts first`() {
        assertTrue(SemVer.parse("0.3.0-pre")!! > SemVer.parse("0.2.99")!!)
        assertTrue(SemVer.parse("1.0.0")!! > SemVer.parse("0.99.99")!!)
        assertTrue(SemVer.parse("0.2.10")!! < SemVer.parse("0.2.11")!!)
    }
}
