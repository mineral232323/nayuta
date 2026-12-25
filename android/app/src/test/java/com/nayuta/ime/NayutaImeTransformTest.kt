package com.nayuta.ime

import android.os.Looper
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config
import java.time.Duration

/**
 * 「゛゜小」キー（[NayutaImeService.onTransformPrevious] など）の回帰テスト。
 *
 * - 未確定の読みがあるときは `CycleKanaMark` / `ApplySmall` / `InsertKana(゛ ゜)` を
 *   Rust へ流し、戻ってきた未確定テキストを描画する
 * - 確定済みテキストしか無いときは `nativeTransformKanaChar` で直前 1 文字を置き換える
 *   （これで確定済みの文字も連打で巡回する。issue #38）
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeTransformTest {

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
    fun `つ は小゛の連打で っ づ つ と巡回する`() {
        ime.service.onText("つ")
        ime.drain()

        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("1 回目は小文字", "っ", ime.reading())

        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("2 回目で濁点（#38）", "づ", ime.reading())

        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("3 回目で元に戻る", "つ", ime.reading())
    }

    @Test
    fun `確定済みの つ も連打で巡回する`() {
        ime.editor.append("つ")
        android.text.Selection.setSelection(ime.editor, ime.editor.length)
        ime.drain()
        assertEquals("IDLE", ime.state())

        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("っ", ime.text())

        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("づ", ime.text())

        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("つ", ime.text())
    }

    @Test
    fun `つ 以外のかなの巡回は変わらない`() {
        // か行: 濁点 → 元
        ime.service.onText("か")
        ime.drain()
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("が", ime.reading())
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("か", ime.reading())

        // は行: 濁点 → 半濁点 → 元
        ime.service.debugClear()
        ime.drain()
        ime.service.onText("は")
        ime.drain()
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("ば", ime.reading())
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("ぱ", ime.reading())
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("は", ime.reading())

        // あ行: 小文字 → 元
        ime.service.debugClear()
        ime.drain()
        ime.service.onText("あ")
        ime.drain()
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("ぁ", ime.reading())
        ime.service.onTransformPrevious()
        ime.drain()
        assertEquals("あ", ime.reading())
    }

    @Test
    fun `左フリックの濁点は つ から直接 づ にする`() {
        ime.service.onText("つ")
        ime.drain()

        ime.service.onDakutenPrevious()
        ime.drain()

        assertEquals("連打を経由しなくても濁点にできる", "づ", ime.reading())
        assertEquals(
            "゛ の単独挿入として Rust へ流す",
            "{\"InsertKana\":\"゛\"}",
            ime.bridge.actions.last(),
        )
    }

    @Test
    fun `上フリックの小文字は ApplySmall として流れる`() {
        ime.service.onText("や")
        ime.drain()

        ime.service.onSmallPrevious()
        ime.drain()

        assertEquals("ゃ", ime.reading())
        assertEquals("\"ApplySmall\"", ime.bridge.actions.last())
    }

    @Test
    fun `右フリックの半濁点は ゜ の単独挿入として流れる`() {
        ime.service.onText("は")
        ime.drain()

        ime.service.onHandakutenPrevious()
        ime.drain()

        assertEquals("ぱ", ime.reading())
        assertEquals("{\"InsertKana\":\"゜\"}", ime.bridge.actions.last())
    }

    @Test
    fun `未確定が無いときの巡回は Rust の 1 文字変換を使う`() {
        ime.editor.append("か")
        android.text.Selection.setSelection(ime.editor, ime.editor.length)
        ime.drain()

        ime.service.onTransformPrevious()
        ime.drain()

        assertEquals("が", ime.text())
        assertEquals(
            "確定済みテキストではセッションにアクションを流さない",
            emptyList<String>(),
            ime.bridge.actions,
        )
    }

    @Test
    fun `ライブ変換タイマー発火直前の濁点フリックはタイマーをキャンセルして濁点を入れる`() {
        ime.bridge.liveDelayMs = 300
        val liveBefore = ime.bridge.liveConvertCount

        ime.service.onText("か")
        ime.drain()
        // 発火直前（250ms）で濁点フリックを送る
        val looper = Shadows.shadowOf(Looper.getMainLooper())
        looper.idleFor(Duration.ofMillis(250))
        ime.service.onDakutenPrevious()
        // 元のタイマー時刻（+50ms）を過ぎても、予定中のライブ変換が割り込まない
        looper.idleFor(Duration.ofMillis(100))
        ime.drain()

        assertEquals("が", ime.reading())
        assertEquals("COMPOSING", ime.state())
        assertEquals("予定中のライブ変換が割り込まない", liveBefore, ime.bridge.liveConvertCount)
        assertTrue(ime.bridge.actions.last() == "{\"InsertKana\":\"゛\"}")
    }

    @Test
    fun `ライブ変換発火とほぼ同時に濁点フリックしても変換結果に上書きされず濁点が入る`() {
        ime.bridge.liveDelayMs = 300
        ime.bridge.sessionSegmenter = { reading ->
            if (reading == "はし") {
                listOf(com.nayuta.ime.rust.FakeRustBridge.FakeSegment(0, 2, listOf("橋")))
            } else {
                emptyList()
            }
        }
        ime.service.onText("はし")
        ime.drain()

        // ライブ変換タイマーが発火した直後（ワーカー完了・UI 適用前）に濁点フリックする
        Shadows.shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(300))
        ime.service.onDakutenPrevious()
        ime.drain()

        assertEquals("はじ", ime.reading())
        assertEquals("COMPOSING", ime.state())
        assertEquals("", ime.committed.toString())
        assertEquals("はじ", ime.composingCalls.last())
    }

    @Test
    fun `ライブ変換後の遅延 onUpdateSelection エコーでも文節モードにならず濁点が入る`() {
        ime.bridge.liveDelayMs = 300
        ime.bridge.sessionSegmenter = { reading ->
            if (reading == "はし") {
                listOf(com.nayuta.ime.rust.FakeRustBridge.FakeSegment(0, 2, listOf("橋")))
            } else {
                emptyList()
            }
        }
        ime.service.onText("は")
        ime.drain()
        ime.service.onText("し")
        ime.drain()
        // ライブ変換を発火（preedit が "はし"(2) -> "橋"(1) に縮む）
        Shadows.shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(400))
        ime.drain()
        assertEquals("COMPOSING", ime.state())
        assertEquals("橋", ime.snapshot()["livePreview"])

        // 旧 preedit（長さ 2）の遅延エコーが来ても無視する
        ime.service.onUpdateSelection(
            oldSelStart = 1,
            oldSelEnd = 1,
            newSelStart = 2,
            newSelEnd = 2,
            candidatesStart = 0,
            candidatesEnd = 2,
        )
        // ライブ変換（長さ 1）自体の末尾エコーが後から届いても文節モードへ落ちない
        ime.service.onUpdateSelection(
            oldSelStart = 2,
            oldSelEnd = 2,
            newSelStart = 1,
            newSelEnd = 1,
            candidatesStart = 0,
            candidatesEnd = 1,
        )
        ime.drain()
        assertEquals("COMPOSING", ime.state())

        ime.service.onDakutenPrevious()
        ime.drain()
        assertEquals("はじ", ime.reading())
        assertEquals("COMPOSING", ime.state())
        assertEquals("", ime.committed.toString())
    }

    @Test
    fun `文節変換中でも濁点フリックは確定せず直前の読みを濁音にする`() {
        ime.bridge.sessionSegmenter = { reading ->
            if (reading == "はし") {
                listOf(com.nayuta.ime.rust.FakeRustBridge.FakeSegment(0, 2, listOf("橋")))
            } else {
                emptyList()
            }
        }
        ime.service.onText("はし")
        ime.drain()
        ime.service.debugStartConversion()
        ime.drain()
        assertEquals("CONVERTING", ime.state())

        ime.service.onDakutenPrevious()
        ime.drain()
        assertEquals("はじ", ime.reading())
        assertEquals("COMPOSING", ime.state())
        assertEquals("", ime.committed.toString())
    }
}
