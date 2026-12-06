package com.nayuta.ime

import android.os.Looper
import android.text.Editable
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import com.nayuta.ime.converter.Converter
import com.nayuta.ime.converter.Segment
import com.nayuta.ime.converter.dict.UserDictionary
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
 * パスワード欄・シークレットモードでは学習しないことの回帰テスト。
 *
 * - 英字側は予測も学習もしない（従来から）
 * - 日本語側は `commitSegments()` がユーザー辞書とオンライン学習の両方に書いていた
 * - Chrome のシークレットモード等は `IME_FLAG_NO_PERSONALIZED_LEARNING` で来る
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaImePrivacyTest {

    /** `learn()` の呼び出しを記録するだけの変換器。 */
    private class RecordingConverter : Converter {
        val learned = ArrayList<String>()

        override fun convert(reading: String, context: String): List<String> = listOf(reading)

        override fun segments(reading: String, context: String): List<Segment> =
            reading.indices.map { i ->
                Segment(i, i + 1, listOf(SURFACES[i % SURFACES.size]))
            }

        override fun candidatesFor(reading: String): List<String> = listOf(reading)

        override fun learn(context: String, reading: String, candidates: List<String>, chosen: Int) {
            learned.add(reading)
        }
    }

    private lateinit var service: NayutaImeService
    private lateinit var view: EditText
    private lateinit var editor: Editable
    private lateinit var converter: RecordingConverter
    private lateinit var userDictionary: UserDictionary

    @Before
    fun setUp() {
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        NayutaSettings.liveDelayMs = 0
        userDictionary = UserDictionary.get(RuntimeEnvironment.getApplication())
        userDictionary.clear()

        service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        view = EditText(RuntimeEnvironment.getApplication())
        editor = view.text
        val connection = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = editor
        }
        val field = android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
        field.isAccessible = true
        field.set(service, connection)

        converter = RecordingConverter()
        val converterField = NayutaImeService::class.java.getDeclaredField("converter")
        converterField.isAccessible = true
        converterField.set(service, converter)
    }

    private fun startInput(imeOptions: Int = 0, password: Boolean = false) {
        service.onStartInputView(
            EditorInfo().apply {
                inputType = if (password) {
                    InputTypeText or TYPE_TEXT_VARIATION_PASSWORD
                } else {
                    InputTypeText
                }
                this.imeOptions = imeOptions
            },
            false,
        )
    }

    /** 読みを入れて単語モードへ入り、確定する（学習が走る一連の流れ）。 */
    private fun typeAndCommit(text: String) {
        service.debugSetReading(text)
        service.onConvert()
        val deadline = System.currentTimeMillis() + 5_000
        while (true) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            val segment = service.debugSnapshot()["segment"] as Map<*, *>
            if (segment["active"] == true) break
            if (System.currentTimeMillis() > deadline) break
            Thread.sleep(5)
        }
        assertTrue(
            "単語モードに入れていない（テストの前提が壊れている）",
            (service.debugSnapshot()["segment"] as Map<*, *>)["active"] == true,
        )
        service.debugCommitSegments()
        // learn() は別スレッドで走るので、届くまで looper を回す
        val end = System.currentTimeMillis() + 5_000
        while (System.currentTimeMillis() < end) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(5)
            if (converter.learned.isNotEmpty()) break
        }
    }

    @Test
    fun `パスワード欄では日本語の確定で学習しない`() {
        startInput(password = true)
        typeAndCommit("あい")

        assertEquals("オンライン学習を呼んではいけない", emptyList<String>(), converter.learned)
        assertEquals("ユーザー辞書にも書いてはいけない", 0, userDictionary.size)
    }

    @Test
    fun `シークレットモードでは日本語の確定で学習しない`() {
        startInput(imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING)
        typeAndCommit("あい")

        assertEquals(emptyList<String>(), converter.learned)
        assertEquals(0, userDictionary.size)
    }

    @Test
    fun `通常の入力欄では学習する（ガードで止まりすぎていないこと）`() {
        startInput()
        typeAndCommit("あい")

        assertEquals(listOf("あ", "い"), converter.learned)
    }

    private companion object {
        /** `InputType.TYPE_CLASS_TEXT`。 */
        const val InputTypeText = 0x00000001

        /** `InputType.TYPE_TEXT_VARIATION_PASSWORD`。 */
        const val TYPE_TEXT_VARIATION_PASSWORD = 0x00000080

        val SURFACES = listOf("愛", "相", "会")
    }
}
