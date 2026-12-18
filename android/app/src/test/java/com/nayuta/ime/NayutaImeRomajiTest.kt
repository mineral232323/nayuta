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
 * 英字配列（QWERTY / Dvorak）でのローマ字入力（#58）のテスト。
 *
 * ローマ字からかなへの変換そのものは Rust のローマ字テーブル
 * （`crates/nayuta-session/src/romaji.rs`）が行うので、ここでは「英字ページの文字キーが
 * 直接入力ではなく `InputAction::Key(KeyChar)` としてセッションへ流れるか」だけを見る。
 *
 * セッションは [com.nayuta.ime.rust.FakeRustBridge] なので、`Key` の 1 文字は
 * 読みに積まれる（本物のローマ字テーブルは通らない）。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeRomajiTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
        ime.startInput()
    }

    @After
    fun tearDown() = ime.tearDown()

    /** 英字ページを開く（自動切り替えで開いていれば何もしない）。 */
    private fun alphabetPage() {
        if (ime.mode() != "ALPHABET") {
            ime.service.onAlphabetToggle()
            ime.drain()
        }
        assertEquals("英字ページを開けていない", "ALPHABET", ime.mode())
    }

    /** セッションへ流した `Key` のアクション（JSON）だけを取り出す。 */
    private fun keyActions(): List<String> = ime.bridge.actions.filter { it.contains("\"Key\"") }

    @Test
    fun `ローマ字入力では英字キーを Key として流す`() {
        NayutaSettings.alphabetRomajiEnabled = true
        alphabetPage()

        ime.service.onText("k")
        ime.drain()

        assertTrue(
            "英字は Char のキーとして流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"k\"") },
        )
        assertEquals("読みに積まれる", "k", ime.reading())
        assertFalse("確定はしない（実際: ${ime.committed}）", ime.committed.contains("k"))
    }

    @Test
    fun `ローマ字入力がオフなら従来どおり英字を直接入力する`() {
        NayutaSettings.alphabetRomajiEnabled = false
        alphabetPage()

        ime.service.onText("k")
        ime.drain()

        assertTrue("そのまま確定する（実際: ${ime.committed}）", ime.committed.contains("k"))
        assertTrue("セッションへは流さない（実際: ${ime.bridge.actions}）", keyActions().isEmpty())
    }

    @Test
    fun `Dvorak でも同じ経路でセッションへ流す`() {
        NayutaSettings.alphabetRomajiEnabled = true
        NayutaSettings.alphabetLayoutMode = NayutaSettings.ALPHABET_LAYOUT_DVORAK
        alphabetPage()

        // キーの位置ではなく「そのキーが出す文字」が流れるので、配列が違っても同じ経路になる。
        ime.service.onText("t")
        ime.drain()

        assertTrue(
            "配列が違っても Char として流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"t\"") },
        )
        assertEquals("読みに積まれる", "t", ime.reading())
    }

    @Test
    fun `URL 欄ではローマ字にせず直接入力する`() {
        NayutaSettings.alphabetRomajiEnabled = true
        ime.startInput(inputType = NayutaImeTestHarness.TYPE_TEXT_URI)
        alphabetPage()

        ime.service.onText("k")
        ime.drain()

        assertTrue("URL はそのまま確定する（実際: ${ime.committed}）", ime.committed.contains("k"))
        assertEquals("読みには積まない", "", ime.reading())
    }

    @Test
    fun `ユーザーが押した Shift は修飾として渡す`() {
        // 自動大文字化を切って、Shift の状態をユーザー操作だけで決める。
        NayutaSettings.autoCapitalizeEnabled = false
        NayutaSettings.alphabetRomajiEnabled = true
        alphabetPage()

        ime.service.onShift()
        ime.drain()
        assertEquals("Shift 単押しで ON", "ON", ime.snapshot()["shiftState"])

        ime.service.onText("k")
        ime.drain()

        assertTrue(
            "Shift 付きのキーとして流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"k\"") && it.contains("\"shift\":true") },
        )
    }
}
