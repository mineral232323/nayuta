package com.nayuta.ime

import android.os.Looper
import android.text.Editable
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import org.junit.Assert.assertEquals
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config

/**
 * 「1 文字だけ入力して ⌫ を押すと 1 発で消えない」不具合（issue #28）の回帰テスト。
 *
 * 実機の入力欄を模した [BaseInputConnection]（対象は [SpannableStringBuilder]）を
 * サービスへ掴ませ、キーボードのイベント（[NayutaImeService.onText] /
 * [NayutaImeService.onDelete]）だけを直接呼ぶ。未確定テキストの置き換え・確定は
 * `BaseInputConnection` が Android 実機と同じく処理するので、エディタ側に文字が
 * 残るかどうかをそのまま検証できる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeDeleteTest {

    private lateinit var service: NayutaImeService
    private lateinit var view: EditText
    private lateinit var editor: Editable
    private lateinit var connection: BaseInputConnection

    @Before
    fun setUp() {
        // ライブ変換の遅延を切って、削除の直後にエディタの状態を確定させる
        NayutaSettings.init(org.robolectric.RuntimeEnvironment.getApplication())
        NayutaSettings.liveDelayMs = 0

        service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        view = EditText(org.robolectric.RuntimeEnvironment.getApplication())
        editor = view.text
        // [BaseInputConnection] は組み立て時に掴んだ Editable（= ビューの本文）を
        // 使うので、未確定はスパンとして同じ本文に入り、確定と同じように残る。
        connection = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = editor
        }
        // InputMethodService.getCurrentInputConnection() は mInputConnection を返す
        val field = android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
        field.isAccessible = true
        field.set(service, connection)

        service.onStartInputView(EditorInfo().apply { inputType = 0x00000001 }, false)
    }

    /** エディタの全文（未確定・確定を問わない）。 */
    private fun text(): String = editor.toString()

    @Test
    fun `1 文字入力して削除するとエディタからも消える`() {
        service.onText("あ")
        assertEquals("あ", text())

        service.onDelete()

        assertEquals("空の未確定を書かずに確定すると「あ」が残る", "", text())
        assertEquals("IDLE", stateName())
        assertEquals("", reading())
    }

    @Test
    fun `複数文字は 1 文字ずつ削除され、最後の 1 文字で消える`() {
        service.onText("こんにちは")
        service.onDelete()
        service.onDelete()
        assertEquals("こんに", text())

        repeat(2) { service.onDelete() }
        assertEquals("こ", text())

        service.onDelete()
        assertEquals("", text())
        assertEquals("IDLE", stateName())
    }

    @Test
    fun `変換中に削除すると読みの編集に戻る`() {
        service.onText("あい")
        // 変換キーは単語モードに入るので、候補表示（CONVERTING）はテスト用 API で作る。
        // 変換は別スレッド → メインスレッドへ結果を返すので、届くまで looper を回す。
        service.debugStartConversion()
        val deadline = System.currentTimeMillis() + 5_000
        while (stateName() != "CONVERTING" && System.currentTimeMillis() < deadline) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(5)
        }
        assertEquals("CONVERTING", stateName())

        // 変換中の ⌫ は「読みの編集に戻る」だけで、まだ 1 文字は消さない（従来どおり）
        service.onDelete()
        assertEquals("COMPOSING", stateName())
        assertEquals("あい", reading())

        service.onDelete()
        assertEquals("あ", reading())
        assertEquals("あ", text())

        repeat(2) { service.onDelete() }
        assertEquals("IDLE", stateName())
        assertEquals("", text())
    }

    @Test
    fun `確定済みの文字は次のタップで消える`() {
        service.onText("あ")
        service.onDelete()
        assertEquals("", text())

        service.onText("い")
        assertEquals("い", text())
        service.onDelete()
        assertEquals("", text())
    }

    private fun stateName(): String = service.debugSnapshot()["state"] as String

    private fun reading(): String = service.debugSnapshot()["reading"] as String
}
