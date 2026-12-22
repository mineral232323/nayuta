package com.nayuta.ime.settings

import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.InMemoryBackend
import com.nayuta.ime.rust.NayutaRustBridge
import com.nayuta.ime.rust.NayutaRustBridge.CatalogControl
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

/**
 * 設定カタログ（Rust `SettingsCatalog` の Kotlin 側の読み口）の契約テスト。
 *
 * `.so` が無い Robolectric では `InMemoryBackend` の同梱フォールバック
 * （`SettingsCatalogFallback`）が返るので、その内容が
 * `crates/nayuta-proto/src/catalog.rs` と一致していることをここで固定する。
 * Rust 側のカタログを変えたらこのテストも直すこと。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class SettingsCatalogTest {

    @Before
    fun setUp() {
        NayutaRustBridge.setBackendForTest(FakeRustBridge())
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaRustBridge.shutdown()
    }

    /** ネイティブが空のカタログを返す環境（フォールバックの検証用）。 */
    private class EmptyCatalogBackend : NayutaRustBridge.RustBridgeBackend by InMemoryBackend() {
        override fun settingsCatalogJson(platform: String): String = "[]"
    }

    @Test
    fun `android 向けは 6 カテゴリを表示順で返す`() {
        val categories = NayutaRustBridge.settingsCatalog()

        assertEquals(
            listOf("conversion", "english", "keyboard", "user_dict", "playground", "status"),
            categories.map { it.id },
        )
        assertEquals(
            listOf("変換・学習", "英字入力", "キーボード・操作", "ユーザー辞書", "試打スペース", "ステータス・アップデート"),
            categories.map { it.title },
        )
        for (category in categories) {
            assertTrue("${category.id} の説明が空", category.description.isNotEmpty())
            assertTrue("${category.id} の項目が空", category.items.isNotEmpty())
        }
    }

    @Test
    fun `カテゴリの ID とタイトルは画面の対応表と一致する`() {
        val catalog = SettingsCatalogView.load()

        for (screen in SettingsNavigation.CATEGORY_SCREENS) {
            val categoryId = requireNotNull(SettingsNavigation.categoryIdOf(screen))
            assertEquals(
                SettingsNavigation.titleOf(screen),
                catalog.categoryTitle(categoryId, "未設定"),
            )
            assertNotNull(catalog.category(categoryId))
        }
    }

    @Test
    fun `主要項目のコントロール種別が Rust と一致する`() {
        val catalog = SettingsCatalogView.load()

        assertEquals(
            "ライブ変換時に曖昧語の候補を表示",
            catalog.item("conversion", "live_ambiguous_candidates").title,
        )
        assertTrue(
            catalog.item("conversion", "live_ambiguous_candidates").control is CatalogControl.Toggle,
        )
        assertEquals(
            "プレリリースも対象にする",
            catalog.item("status", "include_prereleases").title,
        )
        assertEquals(
            "live_ambiguous_candidates",
            catalog.item("conversion", "live_ambiguous_candidates").configKey,
        )
        assertTrue(catalog.item("english", "english_words").control is CatalogControl.MultilineText)
        assertTrue(catalog.item("keyboard", "theme").control is CatalogControl.Choice)
        assertTrue(catalog.item("keyboard", "key_height").control is CatalogControl.Choice)
        assertTrue(catalog.item("keyboard", "flick_sensitivity").control is CatalogControl.Slider)
        assertTrue(catalog.item("user_dict", "user_dict_search").control is CatalogControl.Text)
        assertTrue(catalog.item("playground", "playground_input").control is CatalogControl.MultilineText)
        assertTrue(catalog.item("status", "engine_status").control is CatalogControl.Info)
        assertTrue(catalog.item("status", "check_update_now").control is CatalogControl.Action)

        // ライブ変換の待機時間は 0〜5000ms の段階スライダー。
        val slider = catalog.item("conversion", "live_conversion_ms").control as CatalogControl.Slider
        assertEquals(0, slider.min)
        assertEquals(5000, slider.max)
        assertEquals(50, slider.step)
    }

    @Test
    fun `択一の選択肢は保存値の並びと一致する`() {
        val catalog = SettingsCatalogView.load()

        fun values(categoryId: String, itemId: String): List<String> =
            (catalog.item(categoryId, itemId).control as CatalogControl.Choice).options.map { it.value }

        // Kotlin 側の段階（0 起点）と Rust の保存値の並びを合わせている。
        assertEquals(listOf("small", "medium", "large"), values("keyboard", "key_height"))
        assertEquals(listOf("normal", "small", "hidden"), values("keyboard", "flick_hint"))
        assertEquals(listOf("system", "light", "dark"), values("keyboard", "theme"))
        assertEquals(listOf("qwerty", "dvorak", "twelve_key"), values("english", "alphabet_layout"))
        assertEquals(
            listOf("proper", "person", "place", "noun", "other"),
            values("user_dict", "user_dict_pos"),
        )
    }

    @Test
    fun `desktop 向けは Desktop 固有の項目だけを足す`() {
        val android = NayutaRustBridge.settingsCatalog(NayutaRustBridge.PLATFORM_ANDROID)
        val desktop = NayutaRustBridge.settingsCatalog(NayutaRustBridge.PLATFORM_DESKTOP)

        val androidIds = android.flatMap { category -> category.items.map { it.id } }
        val desktopIds = desktop.flatMap { category -> category.items.map { it.id } }

        // Android 固有（キーボード・英字配列）
        assertTrue(androidIds.contains("vibrate"))
        assertTrue(androidIds.contains("alphabet_layout"))
        assertTrue(androidIds.contains("floating_kana_flick"))
        assertFalse(desktopIds.contains("vibrate"))
        assertFalse(desktopIds.contains("alphabet_layout"))
        assertFalse(desktopIds.contains("floating_kana_flick"))

        // Desktop 固有（スレッド数・モード切替キー）
        assertTrue(desktopIds.contains("intra_threads"))
        assertTrue(desktopIds.contains("keymap"))
        assertFalse(androidIds.contains("intra_threads"))
        assertFalse(androidIds.contains("keymap"))

        // 共通項目はどちらにも出る。
        assertTrue(androidIds.contains("live_ambiguous_candidates"))
        assertTrue(desktopIds.contains("live_ambiguous_candidates"))
    }

    @Test
    fun `ネイティブが空でもフォールバックで 6 カテゴリを返す`() {
        NayutaRustBridge.setBackendForTest(EmptyCatalogBackend())

        val categories = NayutaRustBridge.settingsCatalog()

        assertEquals(6, categories.size)
        assertEquals("conversion", categories.first().id)
        assertEquals("変換・学習", categories.first().title)
        assertTrue(categories.first().items.any { it.id == "live_ambiguous_candidates" })
    }

    @Test
    fun `カタログに無い項目でも描画できる最小の項目を返す`() {
        val catalog = SettingsCatalogView.load()

        val missing = catalog.item("conversion", "not_a_setting")

        assertEquals("not_a_setting", missing.id)
        assertEquals("not_a_setting", missing.title)
        assertEquals("", missing.description)
        assertTrue(missing.control is CatalogControl.Unknown)
    }

    @Test
    fun `カタログの JSON は壊れていても空として読む`() {
        assertTrue(NayutaRustBridge.parseCatalog("{ broken").isEmpty())
        assertTrue(NayutaRustBridge.parseCatalog("[]").isEmpty())
    }
}
