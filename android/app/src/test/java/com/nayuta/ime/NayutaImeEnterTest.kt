package com.nayuta.ime

import android.view.inputmethod.EditorInfo
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * Enter（✓ / ↵）がアプリ側で何になるかのテスト。
 *
 * Discord のように「複数行の入力欄に送信アクションを宣言する」アプリでは、
 * エディタアクションを実行すると改行できず送信になってしまう（#72）。
 * そのため、複数行の欄では改行を文字として差し込み、単一行の欄だけアクションを実行する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeEnterTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
    }

    @After
    fun tearDown() = ime.tearDown()

    @Test
    fun `複数行の欄では Enter が改行になり送信されない`() {
        ime.startInput(
            inputType = NayutaImeTestHarness.TYPE_TEXT_MULTILINE,
            imeOptions = EditorInfo.IME_ACTION_SEND,
        )

        ime.service.onEnter()
        ime.drain()

        assertEquals("送信アクションを実行しない", emptyList<Int>(), ime.editorActions)
        assertEquals("改行が本文に入る", "\n", ime.text())
    }

    @Test
    fun `単一行の欄では Enter がエディタアクションになる`() {
        ime.startInput(
            inputType = NayutaImeTestHarness.TYPE_TEXT,
            imeOptions = EditorInfo.IME_ACTION_SEND,
        )

        ime.service.onEnter()
        ime.drain()

        assertEquals(listOf(EditorInfo.IME_ACTION_SEND), ime.editorActions)
        assertEquals("本文は変わらない", "", ime.text())
    }

    @Test
    fun `複数行の欄でも未確定があるときは確定だけ行う`() {
        ime.startInput(
            inputType = NayutaImeTestHarness.TYPE_TEXT_MULTILINE,
            imeOptions = EditorInfo.IME_ACTION_SEND,
        )
        ime.service.onText("あい")
        ime.drain()

        ime.service.onEnter()
        ime.drain()

        assertEquals("送信アクションを実行しない", emptyList<Int>(), ime.editorActions)
        assertEquals("確定だけで改行は入らない", "あい", ime.text())
    }

    @Test
    fun `アクションの無い複数行の欄では従来どおり改行だけ入る`() {
        ime.startInput(inputType = NayutaImeTestHarness.TYPE_TEXT_MULTILINE)

        ime.service.onEnter()
        ime.drain()

        assertEquals(emptyList<Int>(), ime.editorActions)
        assertEquals("\n", ime.text())
    }
}
