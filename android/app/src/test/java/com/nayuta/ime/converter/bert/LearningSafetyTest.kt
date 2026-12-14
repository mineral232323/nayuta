package com.nayuta.ime.converter.bert

import android.content.Context
import android.text.Editable
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import com.nayuta.ime.NayutaImeService
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.converter.Converter
import com.nayuta.ime.converter.Segment
import com.nayuta.ime.converter.dict.UserDictionary
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows
import android.os.Looper

/**
 * 端末内学習（[OnlineLearner] / [UserDictionary]）の暴走・誤学習防止の検証。
 */
@RunWith(RobolectricTestRunner::class)
class LearningSafetyTest {

    @Test
    fun `onlineLearningEnabled の既定値は false`() {
        val app = RuntimeEnvironment.getApplication()
        NayutaSettings.init(app)
        assertFalse(NayutaSettings.onlineLearningEnabled)
    }

    @Test
    fun `旧世代の重い OnlineLearner 重みは起動時にリセットされ モデル変更時も初期化される`() {
        val app = RuntimeEnvironment.getApplication()
        val prefs = app.getSharedPreferences("nayuta_online", Context.MODE_PRIVATE)
        prefs.edit().clear()
            .putString("w", "5.0,-4.5,3.2")
            .putInt("count", 42)
            .commit()

        // テスト環境キャッシュを避けるため、いったん reflect で cached をクリアしてロードを再現
        clearLearnerCache()
        val learner = OnlineLearner.get(app, 4)
        assertEquals("旧世代からの移行時は updateCount が 0 にリセットされる", 0, learner.updateCount)
        assertTrue("重みも 0 に戻る", learner.w.all { it == 0f })

        // 新世代（ALGO_VERSION=2）で 1 回更新した状態を作る
        val phi = arrayOf(FloatArray(4) { 1f }, FloatArray(4) { 0f })
        learner.update(phi, floatArrayOf(0.2f, 0.8f), chosen = 0)
        assertEquals(1, learner.updateCount)
        assertTrue("重みの絶対値は上限 1.0f 以下に収まる", learner.w.all { kotlin.math.abs(it) <= 1.0f })

        // 同じ署名なら保持され、別モデル署名に変わるとリセットされる
        learner.syncModelSignature("scorer-v6-1000")
        assertEquals(1, learner.updateCount)
        learner.syncModelSignature("scorer-v7-2000")
        assertEquals("モデル差し替え時はリセットされる", 0, learner.updateCount)
        assertTrue(learner.w.all { it == 0f })
    }

    @Test
    fun `UserDictionary_pruneOnceIf は既存辞書語だけ 1 回限り整理し独自語を残す`() {
        val app = RuntimeEnvironment.getApplication()
        val ud = UserDictionary.get(app)
        ud.clear()
        val prefs = app.getSharedPreferences("nayuta_user_dict", Context.MODE_PRIVATE)
        prefs.edit().remove("test_prune_flag").commit()

        ud.add("かえる", "変える") // システム辞書にある想定
        ud.add("いーろんますく", "イーロンマスク") // 独自未知語

        val removed1 = ud.pruneOnceIf("test_prune_flag") { r, s -> r == "かえる" && s == "変える" }
        assertEquals(1, removed1)
        assertEquals(emptyList<String>(), ud.entries("かえる"))
        assertEquals(listOf("イーロンマスク"), ud.entries("いーろんますく"))

        // 2 回目はフラグ済みなので何もしない
        ud.add("かえる", "変える")
        val removed2 = ud.pruneOnceIf("test_prune_flag") { r, s -> r == "かえる" && s == "変える" }
        assertEquals(0, removed2)
        assertEquals(listOf("変える"), ud.entries("かえる"))
    }

    @Test
    fun `手動修正時にシステム辞書内の同音異義語は UserDictionary へ自動登録しない`() {
        val app = RuntimeEnvironment.getApplication()
        NayutaSettings.init(app)
        NayutaSettings.liveDelayMs = 0
        val ud = UserDictionary.get(app)
        ud.clear()

        val fake = object : Converter {
            override fun convert(reading: String, context: String): List<String> = listOf("帰社", "記者")
            override fun segments(reading: String, context: String): List<Segment> =
                listOf(Segment(0, reading.length, listOf("記者", "帰社")))
            override fun candidatesFor(reading: String): List<String> = listOf("記者", "帰社")
            override fun shouldAutoLearnUserWord(reading: String, surface: String): Boolean =
                surface == "未知固有語"
        }

        val service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        val view = EditText(app)
        val conn = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = view.text
        }
        android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
            .apply { isAccessible = true; set(service, conn) }
        NayutaImeService::class.java
            .getDeclaredField("converter")
            .apply { isAccessible = true; set(service, fake) }

        service.onStartInputView(EditorInfo().apply { inputType = 1 }, false)
        service.debugSetReading("きしゃ")
        service.onConvert()
        val deadline = System.currentTimeMillis() + 5_000
        while (System.currentTimeMillis() < deadline) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            if ((service.debugSnapshot()["segment"] as Map<*, *>)["active"] == true) break
            Thread.sleep(5)
        }
        // 2 番目の候補 "帰社" を手動選択して確定（segTouched = true）
        service.debugSelectCandidate(1)
        service.debugCommitSegments()

        assertEquals("既存同音異義語はユーザー辞書へ書かれない", 0, ud.size)
    }

    @Test
    fun `ユーザー辞書の既定は自動登録オンで候補の先頭固定もオン`() {
        val app = RuntimeEnvironment.getApplication()
        NayutaSettings.init(app)

        assertTrue(NayutaSettings.userDictAutoLearnEnabled)
        assertTrue(NayutaSettings.userDictPreferTopEnabled)
    }

    @Test
    fun `自動登録オフなら手動修正してもユーザー辞書へ書かない`() {
        val app = RuntimeEnvironment.getApplication()
        NayutaSettings.init(app)
        NayutaSettings.liveDelayMs = 0
        NayutaSettings.userDictAutoLearnEnabled = false
        val ud = UserDictionary.get(app)
        ud.clear()

        commitUnknownProperNounCorrection(app)
        assertEquals("自動登録オフでは何も登録しない", 0, ud.size)

        // オンに戻すと、同じ操作で 1 件登録される（ゲートが効いていることの確認）
        NayutaSettings.userDictAutoLearnEnabled = true
        ud.clear()
        commitUnknownProperNounCorrection(app)
        assertEquals("自動登録オンなら 1 件登録される", 1, ud.size)
        assertEquals(listOf("貴社"), ud.entries("きしゃ"))
    }

    /**
     * 「きしゃ」を変換し、辞書に無い未知語（2 番目の候補）を手で選んで確定する。
     * 自動登録の対象かどうかは [Converter.shouldAutoLearnUserWord] が決める。
     */
    private fun commitUnknownProperNounCorrection(app: Context) {
        val fake = object : Converter {
            override fun convert(reading: String, context: String): List<String> =
                listOf("記者", "貴社")

            override fun segments(reading: String, context: String): List<Segment> =
                listOf(Segment(0, reading.length, listOf("記者", "貴社")))

            override fun candidatesFor(reading: String): List<String> = listOf("記者", "貴社")

            override fun shouldAutoLearnUserWord(reading: String, surface: String): Boolean =
                surface == "貴社"
        }
        val service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        val view = EditText(app)
        val conn = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = view.text
        }
        android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
            .apply { isAccessible = true; set(service, conn) }
        NayutaImeService::class.java
            .getDeclaredField("converter")
            .apply { isAccessible = true; set(service, fake) }

        service.onStartInputView(EditorInfo().apply { inputType = 1 }, false)
        service.debugSetReading("きしゃ")
        service.onConvert()
        val deadline = System.currentTimeMillis() + 5_000
        while (System.currentTimeMillis() < deadline) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            if ((service.debugSnapshot()["segment"] as Map<*, *>)["active"] == true) break
            Thread.sleep(5)
        }
        // 2 番目の候補「貴社」を手動選択して確定（segTouched = true）
        service.debugSelectCandidate(1)
        service.debugCommitSegments()
    }

    @Test
    fun `確定時に先行文節の表記が後続文節の文脈として learn へ渡る`() {
        val app = RuntimeEnvironment.getApplication()
        NayutaSettings.init(app)
        NayutaSettings.liveDelayMs = 0
        val learnedContexts = ArrayList<Pair<String, String>>()
        val fake = object : Converter {
            override fun convert(reading: String, context: String): List<String> = listOf("今日は良い天気")
            override fun segments(reading: String, context: String): List<Segment> =
                listOf(
                    Segment(0, 3, listOf("今日は", "強波")),
                    Segment(3, 6, listOf("天気", "転機")),
                )
            override fun candidatesFor(reading: String): List<String> = listOf("天気")
            override fun learn(context: String, reading: String, candidates: List<String>, chosen: Int) {
                learnedContexts.add(reading to context)
            }
        }
        val service = Robolectric.buildService(NayutaImeService::class.java).create().get()
        val view = EditText(app)
        view.setText("昨日。")
        view.setSelection(3)
        val conn = object : BaseInputConnection(view, true) {
            override fun getEditable(): Editable = view.text
        }
        android.inputmethodservice.InputMethodService::class.java
            .getDeclaredField("mInputConnection")
            .apply { isAccessible = true; set(service, conn) }
        NayutaImeService::class.java
            .getDeclaredField("converter")
            .apply { isAccessible = true; set(service, fake) }

        service.onStartInputView(EditorInfo().apply { inputType = 1 }, false)
        service.debugSetReading("きょうてんき")
        service.onConvert()
        val deadline = System.currentTimeMillis() + 5_000
        while (System.currentTimeMillis() < deadline) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            if ((service.debugSnapshot()["segment"] as Map<*, *>)["active"] == true) break
            Thread.sleep(5)
        }
        service.debugCommitSegments()
        val waitEnd = System.currentTimeMillis() + 5_000
        while (System.currentTimeMillis() < waitEnd && learnedContexts.size < 2) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(5)
        }
        assertEquals(2, learnedContexts.size)
        assertEquals("きょう" to "昨日。", learnedContexts[0])
        assertEquals("てんき" to "昨日。今日は", learnedContexts[1])
    }

    private fun clearLearnerCache() {
        val f = OnlineLearner::class.java.getDeclaredField("cached")
        f.isAccessible = true
        f.set(null, null)
    }
}
