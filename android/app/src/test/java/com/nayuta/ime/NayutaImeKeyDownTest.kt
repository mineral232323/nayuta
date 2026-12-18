package com.nayuta.ime

import android.view.KeyEvent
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
 * 物理キーボード（Bluetooth / USB / 折りたたみ端末）の写像のテスト。
 *
 * `docs/rust-unification.md` Phase 4 で、`onKeyDown` は Android のキーコードを
 * `nayuta-proto::KeyCode` + `Modifiers` へ写して `InputAction::Key` として
 * Rust のセッションへ流すだけになった。ここでは
 * 「どのキーがどの `InputAction` になるか」「セッションが握ったときだけ消費するか」を見る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeKeyDownTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
        ime.startInput()
    }

    @After
    fun tearDown() = ime.tearDown()

    private fun down(keyCode: Int, metaState: Int = 0): Boolean =
        ime.service.onKeyDown(keyCode, KeyEvent(0L, 0L, KeyEvent.ACTION_DOWN, keyCode, 0, metaState))

    @Test
    fun `文字キーは KeyCode_Char として流れる`() {
        assertTrue("セッションが握るので消費する", down(KeyEvent.KEYCODE_A))
        ime.drain()

        assertTrue(
            "英字は Char として写す（実際: ${ime.bridge.actions}）",
            ime.bridge.actions.any { it.contains("\"Char\":\"a\"") },
        )
        assertEquals("かな入力として読みに積む", "a", ime.reading())
    }

    @Test
    fun `Shift 付きの文字キーは shift 修飾として流れる`() {
        down(KeyEvent.KEYCODE_A, KeyEvent.META_SHIFT_ON)
        ime.drain()

        assertTrue(
            "modifiers.shift を立てる（実際: ${ime.bridge.actions}）",
            ime.bridge.actions.any { it.contains("\"Char\":\"a\"") && it.contains("\"shift\":true") },
        )
    }

    @Test
    fun `編集キーは対応する KeyCode へ写す`() {
        down(KeyEvent.KEYCODE_DEL)
        assertEquals("{\"Key\":{\"code\":\"Backspace\",\"modifiers\":{\"shift\":false," +
            "\"ctrl\":false,\"alt\":false,\"super_key\":false}}}", ime.bridge.actions.last())

        down(KeyEvent.KEYCODE_DPAD_LEFT)
        assertTrue(ime.bridge.actions.last().contains("\"code\":\"Left\""))

        down(KeyEvent.KEYCODE_DPAD_RIGHT)
        assertTrue(ime.bridge.actions.last().contains("\"code\":\"Right\""))

        down(KeyEvent.KEYCODE_ENTER)
        assertTrue(ime.bridge.actions.last().contains("\"code\":\"Enter\""))

        down(KeyEvent.KEYCODE_SPACE)
        assertTrue(ime.bridge.actions.last().contains("\"code\":\"Space\""))

        down(KeyEvent.KEYCODE_ESCAPE)
        assertTrue(ime.bridge.actions.last().contains("\"code\":\"Escape\""))
    }

    @Test
    fun `Ctrl 付きのキーはアプリへ渡す`() {
        val before = ime.bridge.actions.size

        val handled = down(KeyEvent.KEYCODE_A, KeyEvent.META_CTRL_ON)

        assertFalse("ショートカットは奪わない", handled)
        assertEquals("セッションへ流さない", before, ime.bridge.actions.size)
    }

    @Test
    fun `必ず処理されるキー以外はアプリへ渡す`() {
        val before = ime.bridge.actions.size

        val handled = down(KeyEvent.KEYCODE_VOLUME_UP)

        assertFalse(handled)
        assertEquals("写像できないキーは流さない", before, ime.bridge.actions.size)
    }

    @Test
    fun `戻るキーは未確定があるときだけ消費する`() {
        assertFalse("未確定が無ければ IME を閉じる", down(KeyEvent.KEYCODE_BACK))

        ime.service.onText("あ")
        ime.drain()
        assertEquals("COMPOSING", ime.state())

        assertTrue("未確定があるときは捨てる", down(KeyEvent.KEYCODE_BACK))
        ime.drain()
        assertEquals("IDLE", ime.state())
        assertEquals("", ime.text())
    }

    @Test
    fun `英数字モードでは文字キーをアプリへ渡す`() {
        ime.service.onAlphabetToggle()
        ime.drain()
        assertEquals("ALPHABET", ime.mode())
        val before = ime.bridge.actions.size

        val handled = down(KeyEvent.KEYCODE_A)
        ime.drain()

        assertFalse("英数モードでは Rust が素通しする", handled)
        assertEquals("セッションは握らない", before + 1, ime.bridge.actions.size)
        assertEquals("プリエディットも作らない", "", ime.text())
        assertEquals("読みにも積まない", "", ime.reading())
    }

    @Test
    fun `Enter は文節を確定してアプリへ Enter を送らない`() {
        ime.service.onText("あい")
        ime.drain()

        down(KeyEvent.KEYCODE_ENTER)
        ime.drain()

        assertEquals("確定だけ行う", "あい", ime.text())
        assertEquals("IDLE", ime.state())
    }

}
