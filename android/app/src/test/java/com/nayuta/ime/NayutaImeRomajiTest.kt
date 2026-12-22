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
 * かな入力の配列を QWERTY / Dvorak にしたときのローマ字入力（#58）のテスト。
 *
 * かなへの変換そのものは Rust のローマ字テーブル（`crates/nayuta-session/src/romaji.rs`）が
 * 行うので、ここでは「かなページの文字キーが `InsertKana` ではなく
 * `InputAction::Key(KeyChar)` として流れるか」だけを見る。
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

    /** かなページを開く（すでに開いていれば何もしない）。 */
    private fun kanaPage() {
        if (ime.mode() != "KANA") {
            ime.service.onKanaToggle()
            ime.drain()
        }
        assertEquals("かなページを開けていない", "KANA", ime.mode())
    }

    /** セッションへ流した `Key` のアクション（JSON）だけを取り出す。 */
    private fun keyActions(): List<String> = ime.bridge.actions.filter { it.contains("\"Key\"") }

    @Test
    fun `かな QWERTY では英字キーを Key として流す`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        kanaPage()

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
    fun `フリックなら従来どおりかなを直接積む`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_FLICK
        kanaPage()

        ime.service.onText("か")
        ime.drain()

        assertEquals("読みに積まれる", "か", ime.reading())
        assertTrue("セッションへは Key を流さない（実際: ${ime.bridge.actions}）", keyActions().isEmpty())
    }

    @Test
    fun `かな Dvorak でも同じ経路でセッションへ流す`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_DVORAK
        kanaPage()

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
    fun `かな QWERTY の長音キーはローマ字を通さず ー を積む`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        kanaPage()

        ime.service.onText("ー")
        ime.drain()

        assertTrue(
            "ー は Char のキーとして流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"ー\"") },
        )
        assertEquals("読みに積まれる", "ー", ime.reading())
        assertFalse("確定はしない（実際: ${ime.committed}）", ime.committed.contains("ー"))
    }

    @Test
    fun `かなローマ字のスペーススワイプは読みの中のカーソルを動かす`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        kanaPage()

        ime.service.onText("k")
        ime.service.onText("a")
        ime.drain()
        // フェイクのセッションはローマ字変換をしないので、打った文字がそのまま読みに積まれる
        assertEquals("ka", ime.reading())

        ime.service.onSpaceSwipeCursor(-1)
        ime.drain()

        assertTrue(
            "読みの中のカーソル移動として流れる（実際: ${ime.bridge.actions}）",
            ime.bridge.actions.any { it.contains("MoveComposingCursor") },
        )
    }

    @Test
    fun `かな入力中の 削除スワイプは未確定をまとめて捨てる`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_FLICK
        kanaPage()

        ime.service.onText("か")
        ime.service.onText("ん")
        ime.drain()
        assertEquals("かん", ime.reading())

        ime.service.onDeleteWord()
        ime.drain()

        assertEquals("未確定をまとめて捨てる", "", ime.reading())
        assertFalse("アプリへは何も確定しない（実際: ${ime.committed}）", ime.committed.contains("かん"))
    }

    @Test
    fun `英字ページはローマ字にしない`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        ime.service.onAlphabetToggle()
        ime.drain()
        assertEquals("ALPHABET", ime.mode())

        ime.service.onText("k")
        ime.drain()

        assertTrue("英字ページはそのまま確定する（実際: ${ime.committed}）", ime.committed.contains("k"))
        assertTrue("セッションへは流さない（実際: ${ime.bridge.actions}）", keyActions().isEmpty())
    }

    @Test
    fun `ユーザーが押した Shift は修飾として渡す`() {
        // 自動大文字化を切って、Shift の状態をユーザー操作だけで決める。
        NayutaSettings.autoCapitalizeEnabled = false
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        kanaPage()

        ime.service.onShift()
        ime.drain()
        assertEquals("Shift 単押しで ON", "ON", ime.snapshot()["shiftState"])

        ime.service.onText("k")
        ime.drain()

        assertTrue(
            "Shift 付きのキーとして流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"k\"") && it.contains("\"shift\":true") },
        )
        assertEquals("1 文字で Shift は解除される", "OFF", ime.snapshot()["shiftState"])
    }

    @Test
    fun `floating_kana_flick がオンならフローティング時だけフリック入力になり戻すと規定に従う`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        NayutaSettings.floatingKanaFlickEnabled = true
        kanaPage()

        // ドッキング時は規定（QWERTY）に従い、英字はローマ字として流れる。
        ime.service.onText("k")
        ime.drain()
        assertTrue(
            "ドッキング時は Key として流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"k\"") },
        )

        // フローティング時はフリック入力に切り替わり、かなを直接積む。
        ime.bridge.actions.clear()
        ime.service.setFloatingMode(true)
        ime.service.onText("か")
        ime.drain()
        assertTrue(
            "フローティング時は Key を流さない（実際: ${ime.bridge.actions}）",
            keyActions().isEmpty(),
        )
        assertTrue("読みにかが積まれる（実際: ${ime.reading()}）", ime.reading().contains("か"))

        // ドッキングへ戻すと規定（QWERTY）に戻る。
        ime.bridge.actions.clear()
        ime.service.setFloatingMode(false)
        ime.service.onText("a")
        ime.drain()
        assertTrue(
            "ドッキング復帰後は Key として流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"a\"") },
        )
    }

    @Test
    fun `floating_kana_flick がオフならフローティング時も規定のかな配列に従う`() {
        NayutaSettings.kanaLayoutMode = NayutaSettings.KANA_LAYOUT_QWERTY
        NayutaSettings.floatingKanaFlickEnabled = false
        kanaPage()

        ime.service.setFloatingMode(true)
        ime.service.onText("k")
        ime.drain()
        assertTrue(
            "オプションオフならフローティング時も Key として流れる（実際: ${ime.bridge.actions}）",
            keyActions().any { it.contains("\"Char\":\"k\"") },
        )
        ime.service.setFloatingMode(false)
    }
}
