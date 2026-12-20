package com.nayuta.ime

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * かな入力での 変換 / スペースキーの挙動。
 *
 * - 未確定が無いときは半角スペースを入れる（Gboard と同じ。Rust の `Convert` は
 *   `Idle` で `handled=false` を返すので、アプリ側で空白を補う）
 * - 未確定があるときは変換を始める（スペースは入れない）
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeSpaceTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
        ime.startInput()
    }

    @After
    fun tearDown() = ime.tearDown()

    @Test
    fun `未確定が無いときの変換キーは半角スペースを入れる`() {
        ime.service.onConvert()
        ime.drain()

        assertEquals("半角スペース 1 つ", " ", ime.committed.toString())
        assertEquals("エディタにも入る", " ", ime.text())
    }

    @Test
    fun `未確定が無いときのスペースキーも半角スペースを入れる`() {
        ime.service.onSpace()
        ime.drain()

        assertEquals("半角スペース 1 つ", " ", ime.committed.toString())
    }

    @Test
    fun `未確定があるときの変換キーは変換を始めてスペースを入れない`() {
        ime.service.onText("か")
        ime.drain()
        assertEquals("か", ime.reading())

        ime.service.onConvert()
        ime.drain()

        assertFalse("スペースは入れない（実際: ${ime.committed}）", ime.committed.contains(" "))
        assertEquals("変換中のまま", "か", ime.reading())
    }
}
