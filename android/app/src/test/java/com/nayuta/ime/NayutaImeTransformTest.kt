package com.nayuta.ime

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
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * `小゛` キー（[NayutaImeService.onTransformPrevious] など）の回帰テスト。
 *
 * issue #38: `つ` の濁点（づ）が連打で打てず、左フリック専用になっていた。
 * 中央フリックが `つ → っ → づ → つ` と巡回することを、未確定入力中と
 * 確定済みテキストの両方で確かめる。他の行の巡回が変わっていないことも見る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImeTransformTest {

    private lateinit var service: NayutaImeService
    private lateinit var editor: Editable
    private lateinit var connection: BaseInputConnection

    @Before
    fun setUp() {
        // ライブ変換の遅延を切って、変換が勝手に走らないようにする
        // （Looper を idle しない限り発火しない）
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        NayutaSettings.liveDelayMs = 0

        service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        val view = EditText(RuntimeEnvironment.getApplication())
        editor = view.text
        connection = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = editor
        }
        val field = android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
        field.isAccessible = true
        field.set(service, connection)

        service.onStartInputView(EditorInfo().apply { inputType = 0x00000001 }, false)
    }

    @Test
    fun `つ は小゛の連打で っ づ つ と巡回する`() {
        service.onText("つ")

        service.onTransformPrevious()
        assertEquals("1 回目は小文字", "っ", reading())

        service.onTransformPrevious()
        assertEquals("2 回目で濁点（#38）", "づ", reading())

        service.onTransformPrevious()
        assertEquals("3 回目で元に戻る", "つ", reading())
    }

    @Test
    fun `確定済みの つ も連打で巡回する`() {
        editor.append("つ")

        service.onTransformPrevious()
        assertEquals("っ", editor.toString())
        service.onTransformPrevious()
        assertEquals("づ", editor.toString())
        service.onTransformPrevious()
        assertEquals("つ", editor.toString())
    }

    @Test
    fun `つ 以外のかなの巡回は変わらない`() {
        // か行: 濁点 → 元
        service.onText("か")
        service.onTransformPrevious()
        assertEquals("が", reading())
        service.onTransformPrevious()
        assertEquals("か", reading())

        // は行: 濁点 → 半濁点 → 元
        service.debugClear()
        service.onText("は")
        service.onTransformPrevious()
        assertEquals("ば", reading())
        service.onTransformPrevious()
        assertEquals("ぱ", reading())
        service.onTransformPrevious()
        assertEquals("は", reading())

        // あ行: 小文字 → 元
        service.debugClear()
        service.onText("あ")
        service.onTransformPrevious()
        assertEquals("ぁ", reading())
        service.onTransformPrevious()
        assertEquals("あ", reading())
    }

    @Test
    fun `左フリックの濁点は つ から直接 づ にする`() {
        service.onText("つ")

        service.onDakutenPrevious()

        assertEquals("連打を経由しなくても濁点にできる", "づ", reading())
    }

    private fun reading(): String = service.debugSnapshot()["reading"] as String
}
