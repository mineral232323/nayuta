package com.nayuta.ime.converter

import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * [RustConverter] が `NayutaRustBridge` の JSON を正しく [Converter] の契約へ写すか。
 *
 * 変換アルゴリズム自体は `cargo test -p nayuta-engine` が見るので、ここでは
 * 「引数の渡し方」「候補の順序」「文節のフィールド対応」「学習の記録」だけを確かめる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class RustConverterTest {

    private lateinit var bridge: FakeRustBridge
    private lateinit var converter: RustConverter

    @Before
    fun setUp() {
        bridge = FakeRustBridge()
        NayutaRustBridge.setBackendForTest(bridge)
        converter = RustConverter(RuntimeEnvironment.getApplication())
    }

    @After
    fun tearDown() {
        Converters.resetForTest()
        NayutaRustBridge.setBackendForTest(null)
    }

    @Test
    fun `convert は Rust の候補順をそのまま返す`() {
        bridge.convertResult = listOf("今日はいい天気", "今日はいい天気です", "きょうはいいてんき")

        assertEquals(
            listOf("今日はいい天気", "今日はいい天気です", "きょうはいいてんき"),
            converter.convert("きょうはいいてんき", "昨日は"),
        )
    }

    @Test
    fun `空の読みでは Rust を呼ばない`() {
        bridge.convertResult = listOf("呼ばれたら失敗")

        assertTrue(converter.convert("", "").isEmpty())
        assertTrue(converter.segments("", "").isEmpty())
        assertTrue(converter.candidatesFor("").isEmpty())
    }

    @Test
    fun `segments は文節の各フィールドを写す`() {
        bridge.segmentsResult = listOf(
            mapOf(
                "start" to 0,
                "end" to 2,
                "candidates" to listOf("今日", "京"),
                "ambiguous" to true,
                "ambiguity_score" to -1.25,
            ),
            mapOf(
                "start" to 2,
                "end" to 3,
                "candidates" to listOf("は"),
                "ambiguous" to false,
                "ambiguity_score" to 0.0,
            ),
        )

        val segments = converter.segments("きょうは", "")

        assertEquals(2, segments.size)
        assertEquals(0, segments[0].start)
        assertEquals(2, segments[0].end)
        assertEquals(listOf("今日", "京"), segments[0].candidates)
        assertTrue(segments[0].ambiguous)
        assertEquals(-1.25f, segments[0].ambiguityScore, 1e-6f)
        assertFalse(segments[1].ambiguous)
    }

    @Test
    fun `candidatesFor は 1 語分の候補を返す`() {
        bridge.candidatesForResult = listOf("橋", "箸", "端")

        assertEquals(listOf("橋", "箸", "端"), converter.candidatesFor("はし"))
    }

    @Test
    fun `shouldAutoLearnUserWord は Rust の判断に従う`() {
        bridge.autoLearn = false
        assertFalse(converter.shouldAutoLearnUserWord("さくら", "佐倉"))

        bridge.autoLearn = true
        assertTrue(converter.shouldAutoLearnUserWord("さくら", "佐倉"))
    }

    @Test
    fun `learn は候補を JSON にして渡す`() {
        converter.learn("昨日は", "はし", listOf("橋", "箸"), 1)

        assertEquals(1, bridge.learnCalls.size)
        val call = bridge.learnCalls.first()
        assertEquals("昨日は", call.context)
        assertEquals("はし", call.reading)
        assertEquals(1, call.chosen)
        assertEquals(listOf("橋", "箸"), MiniJson.parseArray(call.candidatesJson))
    }

    @Test
    fun `Converters は RustConverter を返す`() {
        Converters.resetForTest()

        val created = Converters.get(RuntimeEnvironment.getApplication())

        assertTrue(created is RustConverter)
        // ネイティブは無いのでメモリ内実装で動く（落ちないことが要件）。
        assertFalse(Converters.isNativeAvailable())
    }
}
