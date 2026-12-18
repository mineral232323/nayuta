package com.nayuta.ime

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * 「1 文字だけ入力して ⌫ を押すと 1 発で消えない」不具合（issue #28）の回帰テスト。
 *
 * 未確定の削除は Rust の `InputAction::Backspace` が行い、サービスは返ってきた
 * `UiUpdate`（空の未確定）を `InputConnection` へ適用するだけになった。
 * ここでは「読みが 1 文字ずつ減り、空になったらエディタからも消える」ことを見る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeDeleteTest {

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
    fun `1 文字入力して削除するとエディタからも消える`() {
        ime.service.onText("あ")
        ime.drain()
        assertEquals("あ", ime.text())
        assertEquals("COMPOSING", ime.state())
        assertEquals("あ", ime.reading())

        ime.service.onDelete()
        ime.drain()

        assertEquals("空の未確定を書かずに確定すると「あ」が残る", "", ime.text())
        assertEquals("IDLE", ime.state())
        assertEquals("", ime.reading())
    }

    @Test
    fun `複数文字は 1 文字ずつ削除され、最後の 1 文字で消える`() {
        ime.service.onText("こんにちは")
        ime.drain()
        assertEquals("こんにちは", ime.reading())

        ime.service.onDelete()
        ime.drain()
        assertEquals("こんにち", ime.reading())
        assertEquals("こんにち", ime.text())

        repeat(3) { ime.service.onDelete() }
        ime.drain()
        assertEquals("こ", ime.reading())

        ime.service.onDelete()
        ime.drain()
        assertEquals("", ime.text())
        assertEquals("IDLE", ime.state())
    }

    @Test
    fun `変換中に削除すると読みの編集に戻る`() {
        ime.service.onText("あい")
        ime.drain()
        // 変換キーは文節モードに入る（候補バーが出る状態 = CONVERTING）
        ime.service.debugStartConversion()
        ime.drain()
        assertEquals("CONVERTING", ime.state())

        // 変換中の ⌫ は「読みの編集に戻る」だけで、まだ 1 文字は消さない（従来どおり）
        ime.service.onDelete()
        ime.drain()
        assertEquals("COMPOSING", ime.state())
        assertEquals("あい", ime.reading())

        ime.service.onDelete()
        ime.drain()
        assertEquals("あ", ime.reading())
        assertEquals("あ", ime.text())

        repeat(2) { ime.service.onDelete() }
        ime.drain()
        assertEquals("IDLE", ime.state())
        assertEquals("", ime.text())
    }

    @Test
    fun `確定済みの文字は次のタップで消える`() {
        ime.service.onText("あ")
        ime.drain()
        ime.service.onDelete()
        ime.drain()
        assertEquals("", ime.text())

        ime.service.onText("い")
        ime.drain()
        assertEquals("い", ime.text())
        ime.service.onDelete()
        ime.drain()
        assertEquals("", ime.text())
    }

    @Test
    fun `削除は Rust へ Backspace として流れる`() {
        ime.service.onText("あ")
        ime.drain()
        ime.service.onDelete()
        ime.drain()
        assertEquals(
            "アダプタは削除を自前で処理しない",
            "\"Backspace\"",
            ime.bridge.actions.last(),
        )
    }

    @Test
    fun `未確定が無いときの削除はエディタへ委譲する`() {
        ime.editor.append("確定済み")
        android.text.Selection.setSelection(ime.editor, ime.editor.length)
        ime.drain()

        ime.service.onDelete()
        ime.drain()

        assertEquals("確定済", ime.text())
    }
}
