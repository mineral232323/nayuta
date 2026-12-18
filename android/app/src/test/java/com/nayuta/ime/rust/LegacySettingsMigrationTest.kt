package com.nayuta.ime.rust

import android.content.Context
import android.content.SharedPreferences
import com.nayuta.ime.NayutaSettings
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File

/**
 * 旧 `SharedPreferences` から `config.toml` / `user_dict.tsv` への自動マイグレーション。
 *
 * `docs/rust-unification.md` §5.4 の要件をそのまま検証する。
 * - 25 キーが `NayutaConfig` のキーへ正しく写る（列挙値は名前へ）
 * - 移行後に `config.toml` / `user_dict.tsv` ができていれば再実行しない
 * - 移行先が既にある（新規ユーザー）ときは何もしない
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class LegacySettingsMigrationTest {

    private val context: Context get() = RuntimeEnvironment.getApplication()
    private lateinit var bridge: FakeRustBridge

    @Before
    fun setUp() {
        bridge = FakeRustBridge()
        NayutaRustBridge.setBackendForTest(bridge)
        NayutaSettings.resetForTest()
        com.nayuta.ime.converter.dict.UserDictionary.resetForTest()
        // 旧データを毎回まっさらにする（Robolectric のファイルはテストごとに作り直されるが、
        // バックエンドはプロセス内で共有しているため明示的に消す）。
        legacySettings().edit().clear().commit()
        legacyUserDict().edit().clear().commit()
        File(context.filesDir, NayutaRustBridge.CONFIG_FILE_NAME).delete()
        File(context.filesDir, NayutaRustBridge.USER_DICT_FILE_NAME).delete()
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaSettings.resetForTest()
        com.nayuta.ime.converter.dict.UserDictionary.resetForTest()
    }

    private fun legacySettings(): SharedPreferences =
        context.getSharedPreferences("nayuta_settings", Context.MODE_PRIVATE)

    private fun legacyUserDict(): SharedPreferences =
        context.getSharedPreferences("nayuta_user_dict", Context.MODE_PRIVATE)

    @Test
    fun `25 キーが NayutaConfig のキーへ写る`() {
        val config = LegacySettingsMigration.configJson(
            mapOf(
                "live_delay_ms" to 800,
                "english_convert" to false,
                "surface_rerank" to false,
                "ambiguous_focus_beta" to false,
                "online_learning" to true,
                "key_height" to 0,
                "vibrate" to false,
                "theme" to 2,
                "flick_hint" to 0,
                "flick_sensitivity" to 4,
                "number_row" to false,
                "auto_update_check" to false,
                "last_notified_tag" to "v0.3.5@abc",
                "last_update_check_ms" to 1_700_000_000_000L,
                "onboarding_completed" to true,
                "user_dict_auto_learn" to false,
                "user_dict_prefer_top" to false,
                "auto_capitalize" to false,
                "double_space_period" to false,
                "space_swipe_cursor" to false,
                "delete_swipe_word" to false,
                "english_prediction" to false,
                "alphabet_toolbar" to false,
                "auto_switch_input_type" to false,
                "alphabet_layout" to 1,
            ),
        )

        // トップレベル（全プラットフォーム共通）
        assertEquals(true, config["live_conversion"])
        assertEquals(800, config["live_conversion_ms"])
        assertEquals(false, config["english_conversion"])
        assertEquals(false, config["surface_refiner"])
        assertEquals(false, config["ambiguous_focus"])
        assertEquals(true, config["online_learning"])
        assertEquals(false, config["auto_update_check"])
        assertEquals(false, config["auto_user_dict"])
        assertEquals(false, config["user_dict_prefer_top"])
        assertEquals(false, config["english_prediction"])
        assertEquals("dark", config["theme"])

        // [android] テーブル
        val android = MiniJson.asObject(config["android"])
        assertEquals("small", MiniJson.string(android["key_height"]))
        assertEquals(false, MiniJson.bool(android["vibrate"]))
        assertEquals("normal", MiniJson.string(android["flick_hint"]))
        assertEquals(4, MiniJson.int(android["flick_sensitivity"]))
        assertEquals(false, MiniJson.bool(android["number_row"]))
        assertEquals("v0.3.5@abc", MiniJson.string(android["last_notified_tag"]))
        assertEquals(1_700_000_000_000L, MiniJson.long(android["last_update_check_ms"]))
        assertEquals(true, MiniJson.bool(android["onboarding_completed"]))
        assertEquals(false, MiniJson.bool(android["auto_capitalize"]))
        assertEquals(false, MiniJson.bool(android["double_space_period"]))
        assertEquals(false, MiniJson.bool(android["space_swipe_cursor"]))
        assertEquals(false, MiniJson.bool(android["delete_swipe_word"]))
        assertEquals(false, MiniJson.bool(android["alphabet_toolbar"]))
        assertEquals(false, MiniJson.bool(android["auto_switch_input_type"]))
        assertEquals("twelve_key", MiniJson.string(android["alphabet_layout"]))
    }

    @Test
    fun `ライブ変換オフは live_conversion に落とす`() {
        val config = LegacySettingsMigration.configJson(mapOf("live_delay_ms" to 0))

        assertEquals(false, config["live_conversion"])
        assertEquals(0, config["live_conversion_ms"])
    }

    @Test
    fun `保存されていないキーは書き出さない`() {
        val config = LegacySettingsMigration.configJson(mapOf("vibrate" to true))

        // Rust 側の serde(default) に任せるため、触っていないキーは含めない。
        assertEquals(1, config.size)
        assertEquals(true, MiniJson.bool(MiniJson.asObject(config["android"])["vibrate"]))
    }

    @Test
    fun `初回起動で設定とユーザー辞書が移行される`() {
        legacySettings().edit()
            .putInt("key_height", 0)
            .putInt("theme", 1)
            .putBoolean("english_convert", false)
            .putInt("live_delay_ms", 300)
            .commit()
        legacyUserDict().edit().putString("entries", "さくら\t佐倉\tplace\nてすと\tテスト\n").commit()

        // init の中でランタイム作成 → マイグレーションが走る。
        NayutaSettings.init(context)

        assertEquals(0, NayutaSettings.keyHeightIndex)
        assertEquals(1, NayutaSettings.themeMode)
        assertEquals(false, NayutaSettings.englishEnabled)
        assertEquals(300, NayutaSettings.liveDelayMs)

        val dictionary = com.nayuta.ime.converter.dict.UserDictionary.get(context)
        assertEquals(2, dictionary.size)
        assertEquals(listOf("佐倉"), dictionary.entries("さくら"))
        assertEquals(listOf("テスト"), dictionary.entries("てすと"))
    }

    @Test
    fun `config_toml があるときは再実行しない`() {
        // 本番では Rust が config.toml を書くので、2 回目以降はファイルがある。
        val file = File(context.filesDir, NayutaRustBridge.CONFIG_FILE_NAME)
        file.writeText("# 移行済み\n")
        legacySettings().edit().putInt("key_height", 0).commit()

        val handle = NayutaRustBridge.initialize(context)
        LegacySettingsMigration.migrateConfig(context, handle)

        // 何も書かれていない（既定のまま）。
        val config = MiniJson.parseObject(NayutaRustBridge.backend().getConfigJson(handle))
        assertTrue(config.isEmpty())
    }

    @Test
    fun `user_dict_tsv があるときは辞書を再取り込みしない`() {
        val file = File(context.filesDir, NayutaRustBridge.USER_DICT_FILE_NAME)
        file.writeText("さくら\t佐倉\n")
        legacyUserDict().edit().putString("entries", "てすと\tテスト\n").commit()

        val handle = NayutaRustBridge.initialize(context)
        LegacySettingsMigration.migrateUserDict(context, handle)

        val entries = MiniJson.parseArray(
            NayutaRustBridge.backend().userDictListJson(handle),
        )
        assertTrue("再取り込みしてはいけない: $entries", entries.isEmpty())
    }

    @Test
    fun `移行元が空なら何もしない`() {
        val handle = NayutaRustBridge.initialize(context)

        LegacySettingsMigration.migrateOnce(context, handle)

        val config = MiniJson.parseObject(NayutaRustBridge.backend().getConfigJson(handle))
        assertTrue(config.isEmpty())
    }
}
