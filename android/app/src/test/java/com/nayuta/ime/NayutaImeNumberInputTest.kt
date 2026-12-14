package com.nayuta.ime

import android.os.Looper
import android.text.Editable
import android.text.InputType
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows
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

    private lateinit var service: NayutaImeService
    private lateinit var editor: Editable

    /** プリエディット（[BaseInputConnection.setComposingText]）で渡された文字列。 */
    private val composingCalls = ArrayList<String>()

    /** 確定（[BaseInputConnection.commitText]）で渡された文字列。 */
    private val committedText = StringBuilder()

    @Before
    fun setUp() {
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        NayutaSettings.liveDelayMs = 0
        composingCalls.clear()
        committedText.clear()

        service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        val view = EditText(RuntimeEnvironment.getApplication())
        editor = view.text
        val connection = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = editor

            override fun setComposingText(text: CharSequence, newCursorPosition: Int): Boolean {
                composingCalls.add(text.toString())
                return super.setComposingText(text, newCursorPosition)
            }

            override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean {
                committedText.append(text)
                return super.commitText(text, newCursorPosition)
            }
        }
        android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
            .apply { isAccessible = true; set(service, connection) }
    }

    @Test
    fun `数値入力欄ではテンキーになり 数字は未確定読みを作らない`() {
        startInput(InputType.TYPE_CLASS_NUMBER)
        assertEquals("数値欄では自動でテンキーになる", "NUMBER", modeName())

        service.onText("1")
        service.onText("5")
        service.onText("00")

        assertTrue("数字をプリエディットに入れない（実際: $composingCalls）", composingCalls.isEmpty())
        assertEquals("打鍵のたびに確定する", "1500", committedText.toString())
        assertEquals("エディタにもそのまま入る", "1500", editor.toString())
        assertEquals("未確定の読みは残らない", "", reading())
        assertEquals("IDLE のまま", "IDLE", stateName())
    }

    @Test
    fun `数値入力欄では数字の削除も直接 1 文字消す`() {
        startInput(InputType.TYPE_CLASS_NUMBER)
        service.onText("1")
        service.onText("5")

        service.onDelete()

        assertEquals("15 から 1 文字消える", "1", editor.toString())
        assertEquals("", reading())
        assertTrue(composingCalls.isEmpty())
    }

    @Test
    fun `かな入力欄では従来どおり未確定読みに積む`() {
        startInput(InputType.TYPE_CLASS_TEXT)
        assertEquals("テキスト欄の既定はかな", "KANA", modeName())

        service.onText("か")

        assertEquals("かなは未確定読みに入る", "か", reading())
        assertTrue("かなはプリエディットで渡す（実際: $composingCalls）", composingCalls.isNotEmpty())
    }

    private fun startInput(inputType: Int) {
        service.onStartInputView(EditorInfo().apply { this.inputType = inputType }, false)
        Shadows.shadowOf(Looper.getMainLooper()).idle()
    }

    private fun modeName(): String = service.debugSnapshot()["mode"] as String

    private fun stateName(): String = service.debugSnapshot()["state"] as String

    private fun reading(): String = service.debugSnapshot()["reading"] as String
}
