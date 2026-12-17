package com.nayuta.ime

import android.os.Looper
import com.nayuta.ime.keyboard.FlickDirection
import com.nayuta.ime.rust.FakeRustBridge
import java.time.Duration
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config

/**
 * 文節編集（タップ位置からの文節選択・区切りの伸縮・注目文節の移動）のテスト。
 *
 * `docs/rust-unification.md` Phase 4 で、`SegmentEditor.kt` にあった
 * 「未確定テキストのオフセット → 文節の逆引き」「末尾の再変換」は
 * `crates/nayuta-session` へ移った。サービスはタップ位置を
 * `InputAction::SelectSegmentAtSurfaceOffset` として流し、返ってきた
 * `UiUpdate`（`PreeditSpan::Selected` 付き）を描くだけになる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeSegmentTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
        ime.startInput()
        // 「あい」を 2 文節（亜 / 愛・藍）に変換するフェイク
        ime.bridge.sessionSegmenter = { reading ->
            if (reading.length < 2) {
                listOf(FakeRustBridge.FakeSegment(0, reading.length, listOf(reading)))
            } else {
                listOf(
                    FakeRustBridge.FakeSegment(0, 1, listOf("亜")),
                    FakeRustBridge.FakeSegment(1, reading.length, listOf("愛", "藍")),
                )
            }
        }
    }

    @After
    fun tearDown() = ime.tearDown()

    private fun segmentIndex(): Int = ime.segment()["index"] as Int

    private fun segmentCount(): Int = (ime.segment()["candidates"] as List<*>).size

    @Test
    fun `変換キーで文節モードに入り 上下で注目文節が動く`() {
        ime.service.onText("あい")
        ime.drain()
        ime.service.onConvert()
        ime.drain()

        assertEquals("CONVERTING", ime.state())
        assertEquals(true, ime.segment()["active"])
        assertEquals(2, segmentCount())
        assertEquals(0, segmentIndex())

        ime.service.onCursorMove(FlickDirection.DOWN)
        ime.drain()
        assertEquals(1, segmentIndex())
        assertEquals("{\"FocusSegment\":1}", ime.bridge.actions.last())

        ime.service.onCursorMove(FlickDirection.UP)
        ime.drain()
        assertEquals(0, segmentIndex())
        assertEquals("{\"FocusSegment\":-1}", ime.bridge.actions.last())
    }

    @Test
    fun `左右は区切りの伸縮として流れる`() {
        ime.service.onText("あい")
        ime.drain()
        ime.service.onConvert()
        ime.drain()
        assertEquals(2, segmentCount())

        ime.service.onCursorMove(FlickDirection.RIGHT)
        ime.drain()

        assertEquals("{\"ResizeSegment\":1}", ime.bridge.actions.last())
        assertEquals("後ろの文節を飲み込んで 1 文節になる", 1, segmentCount())

        ime.service.onCursorMove(FlickDirection.LEFT)
        ime.drain()
        assertEquals("{\"ResizeSegment\":-1}", ime.bridge.actions.last())
        assertEquals("はみ出した分は新しい文節になる", 2, segmentCount())
    }

    @Test
    fun `読み入力中の左右は読みの中のカーソル移動になる`() {
        ime.service.onText("あい")
        ime.drain()

        ime.service.onCursorMove(FlickDirection.LEFT)
        ime.drain()

        assertEquals("{\"MoveComposingCursor\":-1}", ime.bridge.actions.last())
        assertEquals("確定はしない", "COMPOSING", ime.state())
        assertEquals(1, ime.snapshot()["cursor"])
    }

    @Test
    fun `ライブ変換のプレビューをタップするとその文節が選ばれる`() {
        ime.bridge.liveDelayMs = 300
        ime.service.onText("あい")
        ime.drain()
        // ライブ変換のタイマーを発火させる
        Shadows.shadowOf(Looper.getMainLooper()).idleFor(Duration.ofMillis(400))
        ime.drain()

        assertEquals("COMPOSING", ime.state())
        assertEquals("亜愛", ime.snapshot()["livePreview"])
        assertEquals(2, ime.snapshot()["liveSegmentCount"])

        // 未確定テキスト（0..2）の 2 文字目をタップ
        ime.service.onUpdateSelection(
            oldSelStart = 2,
            oldSelEnd = 2,
            newSelStart = 1,
            newSelEnd = 1,
            candidatesStart = 0,
            candidatesEnd = 2,
        )
        ime.drain()

        assertEquals(
            "タップ位置はアクションとして流す",
            "{\"SelectSegmentAtSurfaceOffset\":{\"offset\":1,\"include_trailing_end\":true}}",
            ime.bridge.actions.last(),
        )
        assertEquals("CONVERTING", ime.state())
        assertEquals(1, segmentIndex())
    }

    @Test
    fun `タップ位置は未確定テキストの先頭からの相対オフセットで渡す`() {
        ime.service.onText("あい")
        ime.drain()
        ime.service.debugStartConversion()
        ime.drain()

        // 未確定テキストが 10..12 にある（前に確定済みの文字がある）想定
        ime.service.onUpdateSelection(
            oldSelStart = 12,
            oldSelEnd = 12,
            newSelStart = 11,
            newSelEnd = 11,
            candidatesStart = 10,
            candidatesEnd = 12,
        )
        ime.drain()

        assertEquals(
            "{\"SelectSegmentAtSurfaceOffset\":{\"offset\":1,\"include_trailing_end\":true}}",
            ime.bridge.actions.last(),
        )
    }

    @Test
    fun `setComposingText によるカーソル移動のエコーは無視する`() {
        ime.service.onText("あい")
        ime.drain()
        ime.service.debugStartConversion()
        ime.drain()
        val count = ime.bridge.actions.size

        // 直前の描画でカーソルが末尾へ置かれただけの通知
        ime.service.onUpdateSelection(
            oldSelStart = 2,
            oldSelEnd = 2,
            newSelStart = 2,
            newSelEnd = 2,
            candidatesStart = 0,
            candidatesEnd = 2,
        )
        ime.drain()

        assertEquals("自分の描画のエコーでは文節を動かさない", count, ime.bridge.actions.size)
    }

    @Test
    fun `文節モードでないときのタップは何もしない`() {
        ime.service.onText("あい")
        ime.drain()
        val count = ime.bridge.actions.size

        ime.service.onUpdateSelection(2, 2, 1, 1, 0, 2)
        ime.drain()

        assertEquals(count, ime.bridge.actions.size)
    }

    @Test
    fun `デバッグのタップ再現も同じアクションを通る`() {
        ime.service.onText("あい")
        ime.drain()
        ime.service.debugStartConversion()
        ime.drain()

        ime.service.debugTapComposingOffset(1)
        ime.drain()

        assertEquals(
            "{\"SelectSegmentAtSurfaceOffset\":{\"offset\":1,\"include_trailing_end\":true}}",
            ime.bridge.actions.last(),
        )
        assertEquals(1, segmentIndex())
    }

    @Test
    fun `ダブルタップは Backspace と挿入の連続実行になる`() {
        ime.service.onText("あい")
        ime.drain()
        val before = ime.bridge.actions.size

        ime.service.onDoubleTapText("い", "う")
        ime.drain()

        assertEquals("あう", ime.reading())
        assertEquals(
            listOf("\"Backspace\"", "{\"InsertKana\":\"う\"}"),
            ime.bridge.actions.drop(before),
        )
    }

    @Test
    fun `一致しないダブルタップは何もしない`() {
        ime.service.onText("あい")
        ime.drain()
        val before = ime.bridge.actions.size

        ime.service.onDoubleTapText("か", "う")
        ime.drain()

        assertEquals(before, ime.bridge.actions.size)
        assertEquals("あい", ime.reading())
    }

    @Test
    fun `Enter は文節をまとめて確定する`() {
        ime.service.onText("あい")
        ime.drain()
        ime.service.onConvert()
        ime.drain()

        ime.service.onEnter()
        ime.drain()

        assertEquals("亜愛", ime.text())
        assertEquals("IDLE", ime.state())
        assertEquals("確定したので候補は消える", emptyList<String>(), ime.snapshot()["candidates"])
    }
}
