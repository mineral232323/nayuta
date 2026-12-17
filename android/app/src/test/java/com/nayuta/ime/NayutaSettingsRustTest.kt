package com.nayuta.ime

import android.content.Context
import android.content.SharedPreferences
import com.nayuta.ime.converter.dict.UserDictionary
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
import java.io.File

/**
 * [NayutaSettings] が Rust の `config.toml`（JSON）を正として読み書きできるか。
 *
 * 値の保存形式（列挙値は `small` / `system` / `qwerty` のような名前）まで見る。
 * 形式がずれると Desktop と同じ `config.toml` を共有できなくなるため。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class NayutaSettingsRustTest {

    private val context: Context get() = RuntimeEnvironment.getApplication()
    private lateinit var bridge: FakeRustBridge

    @Before
    fun setUp() {
        bridge = FakeRustBridge()
        NayutaRustBridge.setBackendForTest(bridge)
        NayutaSettings.resetForTest()
        UserDictionary.resetForTest()
        context.getSharedPreferences("nayuta_settings", Context.MODE_PRIVATE)
            .edit().clear().commit()
        File(context.filesDir, NayutaRustBridge.CONFIG_FILE_NAME).delete()
        NayutaSettings.init(context)
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaSettings.resetForTest()
        UserDictionary.resetForTest()
    }

    /** 実際に Rust へ渡した設定 JSON。 */
    private fun stored(): Map<String, Any?> =
        MiniJson.parseObject(
            NayutaRustBridge.backend().getConfigJson(NayutaRustBridge.handle()),
        )

    private fun storedAndroid(): Map<String, Any?> = MiniJson.asObject(stored()["android"])

    @Test
    fun `初期化直後は既定値を返す`() {
        assertEquals(500, NayutaSettings.liveDelayMs)
        assertEquals(true, NayutaSettings.englishEnabled)
        assertEquals(true, NayutaSettings.surfaceRerankEnabled)
        assertEquals(true, NayutaSettings.ambiguousFocusBetaEnabled)
        assertEquals(false, NayutaSettings.onlineLearningEnabled)
        assertEquals(2, NayutaSettings.keyHeightIndex)
        assertEquals(58f, NayutaSettings.rowUnitDp, 1e-6f)
        assertEquals(2, NayutaSettings.flickHintMode)
        assertEquals(2, NayutaSettings.flickSensitivityIndex)
        assertEquals(18f, NayutaSettings.flickThresholdDp, 1e-6f)
        assertEquals(0, NayutaSettings.themeMode)
        assertEquals(0, NayutaSettings.alphabetLayoutMode)
        assertEquals(true, NayutaSettings.autoCapitalizeEnabled)
        assertEquals(true, NayutaSettings.userDictPreferTopEnabled)
    }

    @Test
    fun `ライブ変換の待ち時間は live_conversion と ms の組で保存する`() {
        NayutaSettings.liveDelayMs = 300

        assertEquals(300, NayutaSettings.liveDelayMs)
        assertEquals(true, MiniJson.bool(stored()["live_conversion"]))
        assertEquals(300, MiniJson.int(stored()["live_conversion_ms"]))

        NayutaSettings.liveDelayMs = 0

        // 0 は「オフ」。ms は残したまま live_conversion を落とす。
        assertEquals(0, NayutaSettings.liveDelayMs)
        assertEquals(false, MiniJson.bool(stored()["live_conversion"]))
    }

    @Test
    fun `列挙値は Rust と同じ名前で保存する`() {
        NayutaSettings.keyHeightIndex = 0
        NayutaSettings.themeMode = 1
        NayutaSettings.flickHintMode = 0
        NayutaSettings.alphabetLayoutMode = NayutaSettings.ALPHABET_LAYOUT_DVORAK

        assertEquals("small", MiniJson.string(storedAndroid()["key_height"]))
        assertEquals("light", MiniJson.string(stored()["theme"]))
        assertEquals("normal", MiniJson.string(storedAndroid()["flick_hint"]))
        assertEquals("dvorak", MiniJson.string(storedAndroid()["alphabet_layout"]))
    }

    @Test
    fun `保存した値は読み直しても残る`() {
        NayutaSettings.keyHeightIndex = 1
        NayutaSettings.themeMode = 2
        NayutaSettings.vibrate = false
        NayutaSettings.alphabetLayoutMode = NayutaSettings.ALPHABET_LAYOUT_TWELVE_KEY
        NayutaSettings.lastNotifiedTag = "v0.3.5@abc"
        NayutaSettings.lastUpdateCheckMs = 1_700_000_000_000L
        NayutaSettings.onboardingCompleted = true

        // メモリキャッシュを捨てて Rust から読み直す。
        NayutaSettings.resetForTest()
        NayutaSettings.init(context)

        assertEquals(1, NayutaSettings.keyHeightIndex)
        assertEquals(2, NayutaSettings.themeMode)
        assertFalse(NayutaSettings.vibrate)
        assertEquals(
            NayutaSettings.ALPHABET_LAYOUT_TWELVE_KEY,
            NayutaSettings.alphabetLayoutMode,
        )
        assertEquals("v0.3.5@abc", NayutaSettings.lastNotifiedTag)
        assertEquals(1_700_000_000_000L, NayutaSettings.lastUpdateCheckMs)
        assertTrue(NayutaSettings.onboardingCompleted)
    }

    @Test
    fun `変更は購読者へ KEY で通知される`() {
        val changed = mutableListOf<String>()
        val listener = SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
            changed.add(key.orEmpty())
        }
        NayutaSettings.register(context, listener)
        try {
            NayutaSettings.flickHintMode = 1
            NayutaSettings.englishEnabled = false
        } finally {
            NayutaSettings.unregister(listener)
        }

        assertEquals(listOf(NayutaSettings.KEY_FLICK_HINT, NayutaSettings.KEY_ENGLISH), changed)
    }

    @Test
    fun `live_ambiguous_candidates は既定オフでトップレベルに保存する`() {
        // Rust（`NayutaConfig::live_ambiguous_candidates`）と同じ既定値。
        assertEquals(false, NayutaSettings.liveAmbiguousCandidatesEnabled)

        NayutaSettings.liveAmbiguousCandidatesEnabled = true

        assertEquals(true, MiniJson.bool(stored()["live_ambiguous_candidates"]))

        // 読み直しても残る。
        NayutaSettings.resetForTest()
        NayutaSettings.init(context)
        assertTrue(NayutaSettings.liveAmbiguousCandidatesEnabled)
    }

    @Test
    fun `include_prereleases は既定オンでトップレベルに保存する`() {
        // Rust（`NayutaConfig::include_prereleases`）と同じ既定値。
        assertEquals(true, NayutaSettings.includePrereleasesEnabled)

        NayutaSettings.includePrereleasesEnabled = false

        assertEquals(false, MiniJson.bool(stored()["include_prereleases"]))

        NayutaSettings.resetForTest()
        NayutaSettings.init(context)
        assertFalse(NayutaSettings.includePrereleasesEnabled)
    }

    @Test
    fun `未初期化でも既定値を返して落ちない`() {
        NayutaSettings.resetForTest()

        assertEquals(NayutaSettings.DEFAULT_LIVE_DELAY, NayutaSettings.liveDelayMs)
        assertEquals(NayutaSettings.DEFAULT_KEY_HEIGHT, NayutaSettings.keyHeightIndex)
        // 書き込みは捨てられる（例外は投げない）。
        NayutaSettings.liveDelayMs = 300
        assertFalse(NayutaSettings.isReady)
    }
}
