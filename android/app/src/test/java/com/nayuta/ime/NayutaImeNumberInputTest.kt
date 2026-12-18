package com.nayuta.ime

import android.text.InputType
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * 数値入力欄での二重入力（issue #35）の回帰テスト。
 *
 * 金額欄のような数値入力欄で数字を未確定読みに積むと、プリエディットを更新するたびに
 * アプリ側が同じ数字を確定し直し、複数回入力されたように見えることがある。
 * 数値欄では自動でテンキーへ切り替わり、数字は直接確定して未確定の読みを作らない。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeNumberInputTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
    }

    @After
    fun tearDown() = ime.tearDown()

    @Test
    fun `数値入力欄ではテンキーになり 数字は未確定読みを作らない`() {
        ime.startInput(InputType.TYPE_CLASS_NUMBER)
        assertEquals("数値欄では自動でテンキーになる", "NUMBER", ime.mode())

        ime.service.onText("1")
        ime.service.onText("5")
        ime.service.onText("00")
        ime.drain()

        assertTrue(
            "数字をプリエディットに入れない（実際: ${ime.composingCalls}）",
            ime.composingCalls.isEmpty(),
        )
        assertEquals("打鍵のたびに確定する", "1500", ime.text())
        assertEquals("未確定の読みは残らない", "", ime.reading())
        assertEquals("IDLE のまま", "IDLE", ime.state())
    }

    @Test
    fun `数値入力欄では数字の削除も直接 1 文字消す`() {
        ime.startInput(InputType.TYPE_CLASS_NUMBER)
        ime.service.onText("1")
        ime.service.onText("5")
        ime.drain()

        ime.service.onDelete()
        ime.drain()

        assertEquals("15 から 1 文字消える", "1", ime.text())
        assertEquals("", ime.reading())
        assertTrue(ime.composingCalls.isEmpty())
    }

    @Test
    fun `かな入力欄では従来どおり未確定読みに積む`() {
        ime.startInput(InputType.TYPE_CLASS_TEXT)
        assertEquals("テキスト欄の既定はかな", "KANA", ime.mode())

        ime.service.onText("か")
        ime.drain()

        assertEquals("かなは未確定読みに入る", "か", ime.reading())
        assertTrue(
            "かなはプリエディットで渡す（実際: ${ime.composingCalls}）",
            ime.composingCalls.isNotEmpty(),
        )
        assertEquals("か", ime.text())
    }
}
