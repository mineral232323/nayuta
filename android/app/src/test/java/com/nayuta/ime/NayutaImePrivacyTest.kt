package com.nayuta.ime

import android.view.inputmethod.EditorInfo
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * パスワード欄・シークレットモードで個人情報を外へ出さないことの回帰テスト。
 *
 * Phase 4 で予測・学習は Rust へ移ったので、サービスの責務は
 * 「機密欄では周辺文脈を渡さない」「英単語予測を投げない」「日本語入力を持ち込まない」
 * の 3 つになった。翻字・学習の可否そのものは `cargo test -p nayuta-session` が見る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImePrivacyTest {

    private lateinit var ime: NayutaImeTestHarness

    @Before
    fun setUp() {
        ime = NayutaImeTestHarness()
        ime.setUp()
    }

    @After
    fun tearDown() = ime.tearDown()

    private fun startPassword() {
        ime.startInput(
            inputType = NayutaImeTestHarness.TYPE_TEXT or NayutaImeTestHarness.TYPE_TEXT_PASSWORD,
        )
    }

    private fun startSecret() {
        ime.startInput(imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING)
    }

    @Test
    fun `パスワード欄では英数字モードで始まる`() {
        startPassword()

        assertEquals("ALPHABET", ime.mode())
    }

    @Test
    fun `パスワード欄では周辺文脈を Rust へ渡さない`() {
        startPassword()
        // ユーザーが明示的にかなへ切り替えても、機密欄であることは変わらない
        ime.service.onKanaToggle()
        ime.drain()
        assertEquals("KANA", ime.mode())

        ime.editor.append("ひみつのまえのぶん")
        android.text.Selection.setSelection(ime.editor, ime.editor.length)
        ime.drain()

        ime.service.onText("あ")
        ime.drain()

        assertEquals("あ", ime.reading())
        assertNull("パスワード欄では左文脈を渡さない", ime.bridge.lastLeftContext)
        assertNull("パスワード欄では右文脈を渡さない", ime.bridge.lastRightContext)
    }

    @Test
    fun `シークレットモードでも周辺文脈を渡さない`() {
        startSecret()
        assertEquals("シークレット欄は英数字モードで始まる", "ALPHABET", ime.mode())
        // かなへ切り替えても文脈は渡さない
        ime.service.onKanaToggle()
        ime.drain()
        ime.editor.append("ないしょ")
        android.text.Selection.setSelection(ime.editor, ime.editor.length)
        ime.drain()

        ime.service.onText("あ")
        ime.drain()

        assertNull(ime.bridge.lastLeftContext)
        assertNull(ime.bridge.lastRightContext)
    }

    @Test
    fun `パスワード欄では英単語予測を投げない`() {
        ime.bridge.englishWords = listOf("hello")
        startPassword()
        ime.service.onText("h")
        ime.drain()

        assertTrue(
            "機密欄では SuggestEnglish を流さない（実際: ${ime.bridge.actions}）",
            ime.bridge.actions.none { it.contains("SuggestEnglish") },
        )
        assertTrue(
            "予測候補も出さない",
            (ime.snapshot()["englishCandidates"] as List<*>).isEmpty(),
        )
    }

    @Test
    fun `パスワード欄では学習もユーザー辞書も呼ばない`() {
        ime.bridge.englishWords = listOf("hello")
        startPassword()
        ime.service.onText("h")
        ime.drain()
        ime.service.debugSelectCandidate(0)
        ime.drain()

        assertEquals("採用記録も送らない", emptyList<String>(), ime.bridge.acceptedEnglish)
        assertEquals("学習は Rust 側で止まるので Kotlin からは呼ばない", 0, ime.bridge.learnCalls.size)
    }

    @Test
    fun `通常の入力欄では周辺文脈と英単語予測を渡す`() {
        ime.bridge.englishWords = listOf("hello", "help")
        ime.startInput()
        ime.editor.append("きのうの")
        android.text.Selection.setSelection(ime.editor, ime.editor.length)
        ime.drain()

        ime.service.onText("あ")
        ime.drain()
        assertEquals("通常の欄では左文脈を渡す", "きのうの", ime.bridge.lastLeftContext)

        ime.service.onAlphabetToggle()
        ime.drain()
        ime.service.onText("h")
        ime.drain()

        assertTrue(
            "英字では予測候補を Rust に問い合わせる",
            ime.bridge.actions.any { it.contains("SuggestEnglish") },
        )
        assertEquals(
            listOf("hello", "help"),
            ime.snapshot()["englishCandidates"],
        )
    }

    @Test
    fun `英語予測候補のタップは確定して採用を記録する`() {
        ime.bridge.englishWords = listOf("hello")
        ime.startInput()
        ime.service.onAlphabetToggle()
        ime.drain()
        ime.service.onText("h")
        ime.drain()

        ime.service.debugSelectCandidate(0)
        ime.drain()

        assertEquals(listOf("hello"), ime.bridge.acceptedEnglish)
        assertEquals("hello ", ime.text())
    }
}
