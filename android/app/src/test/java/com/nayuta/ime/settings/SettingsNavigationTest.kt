package com.nayuta.ime.settings

import com.nayuta.ime.update.ReleaseInfo
import com.nayuta.ime.update.UpdateManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 設定画面の階層（画面の対応表・タイトル・トップ画面のサマリ文）の単体テスト。
 *
 * [SettingsNavigation] は Android の API を触らないため、Robolectric を使わずに
 * 素の JVM で検証できる。
 */
class SettingsNavigationTest {

    // ------------------------------------------------------------------
    // タイトルと親画面
    // ------------------------------------------------------------------

    @Test
    fun everyScreenHasTitle() {
        assertEquals("Nayuta 設定", SettingsNavigation.titleOf(SettingsScreen.HOME))
        assertEquals("変換・学習", SettingsNavigation.titleOf(SettingsScreen.CONVERSION))
        assertEquals("英字入力", SettingsNavigation.titleOf(SettingsScreen.ENGLISH))
        assertEquals("キーボード・操作", SettingsNavigation.titleOf(SettingsScreen.KEYBOARD))
        assertEquals("ユーザー辞書", SettingsNavigation.titleOf(SettingsScreen.USER_DICT))
        assertEquals("試打スペース", SettingsNavigation.titleOf(SettingsScreen.PLAYGROUND))
        assertEquals(
            "ステータス・アップデート",
            SettingsNavigation.titleOf(SettingsScreen.STATUS),
        )
    }

    @Test
    fun categoryIdsMatchTheRustCatalog() {
        // `crates/nayuta-proto/src/catalog.rs` の `CATEGORY_*` と同じ ID。
        assertEquals(null, SettingsNavigation.categoryIdOf(SettingsScreen.HOME))
        assertEquals("conversion", SettingsNavigation.categoryIdOf(SettingsScreen.CONVERSION))
        assertEquals("english", SettingsNavigation.categoryIdOf(SettingsScreen.ENGLISH))
        assertEquals("keyboard", SettingsNavigation.categoryIdOf(SettingsScreen.KEYBOARD))
        assertEquals("user_dict", SettingsNavigation.categoryIdOf(SettingsScreen.USER_DICT))
        assertEquals("playground", SettingsNavigation.categoryIdOf(SettingsScreen.PLAYGROUND))
        assertEquals("status", SettingsNavigation.categoryIdOf(SettingsScreen.STATUS))

        assertEquals("conversion", SettingsNavigation.CATEGORY_CONVERSION)
        assertEquals("english", SettingsNavigation.CATEGORY_ENGLISH)
        assertEquals("keyboard", SettingsNavigation.CATEGORY_KEYBOARD)
        assertEquals("user_dict", SettingsNavigation.CATEGORY_USER_DICT)
        assertEquals("playground", SettingsNavigation.CATEGORY_PLAYGROUND)
        assertEquals("status", SettingsNavigation.CATEGORY_STATUS)
    }

    @Test
    fun homeHasSixCategoriesInCatalogOrder() {
        assertEquals(
            listOf(
                SettingsScreen.CONVERSION,
                SettingsScreen.ENGLISH,
                SettingsScreen.KEYBOARD,
                SettingsScreen.USER_DICT,
                SettingsScreen.PLAYGROUND,
                SettingsScreen.STATUS,
            ),
            SettingsNavigation.CATEGORY_SCREENS,
        )
        assertEquals(
            SettingsScreen.entries.size,
            SettingsNavigation.CATEGORY_SCREENS.size + 1,
        )
    }

    @Test
    fun homeHasNoParentAndOthersReturnToHome() {
        assertNull(SettingsNavigation.parentOf(SettingsScreen.HOME))
        for (screen in SettingsScreen.entries.filter { it != SettingsScreen.HOME }) {
            assertEquals(SettingsScreen.HOME, SettingsNavigation.parentOf(screen))
        }
    }

    // ------------------------------------------------------------------
    // 復元・初期画面
    // ------------------------------------------------------------------

    @Test
    fun screenAtRestoresKnownScreens() {
        for (screen in SettingsScreen.entries) {
            assertEquals(screen, SettingsNavigation.screenAt(screen.name))
        }
    }

    @Test
    fun screenAtFallsBackToHome() {
        assertEquals(SettingsScreen.HOME, SettingsNavigation.screenAt(null))
        assertEquals(SettingsScreen.HOME, SettingsNavigation.screenAt(""))
        assertEquals(SettingsScreen.HOME, SettingsNavigation.screenAt("NOT_A_SCREEN"))
    }

    @Test
    fun initialScreenDefaultsToHome() {
        assertEquals(
            SettingsScreen.HOME,
            SettingsNavigation.initialScreen(openUpdateIntent = false, savedScreenName = null),
        )
    }

    @Test
    fun initialScreenRestoresSavedScreen() {
        assertEquals(
            SettingsScreen.USER_DICT,
            SettingsNavigation.initialScreen(
                openUpdateIntent = false,
                savedScreenName = SettingsScreen.USER_DICT.name,
            ),
        )
    }

    @Test
    fun updateNotificationWinsOverRestore() {
        assertEquals(
            SettingsScreen.STATUS,
            SettingsNavigation.initialScreen(
                openUpdateIntent = true,
                savedScreenName = SettingsScreen.HOME.name,
            ),
        )
        assertEquals(
            SettingsScreen.STATUS,
            SettingsNavigation.initialScreen(openUpdateIntent = true, savedScreenName = null),
        )
    }

    // ------------------------------------------------------------------
    // トップ画面のサマリ
    // ------------------------------------------------------------------

    @Test
    fun conversionSummaryShowsLiveDelayAndRerank() {
        assertEquals(
            "ライブ変換 オフ ・ AI補正オン",
            SettingsNavigation.conversionSummary(liveDelayMs = 0, surfaceRerank = true),
        )
        assertEquals(
            "ライブ変換 500ms ・ AI補正オン",
            SettingsNavigation.conversionSummary(liveDelayMs = 500, surfaceRerank = true),
        )
        assertEquals(
            "ライブ変換 1秒 ・ AI補正オフ",
            SettingsNavigation.conversionSummary(liveDelayMs = 1000, surfaceRerank = false),
        )
        assertEquals(
            "ライブ変換 300ms ・ AI補正オフ",
            SettingsNavigation.conversionSummary(liveDelayMs = 300, surfaceRerank = false),
        )
        assertEquals(
            "ライブ変換 800ms ・ AI補正オン",
            SettingsNavigation.conversionSummary(liveDelayMs = 800, surfaceRerank = true),
        )
    }

    @Test
    fun liveDelayLabelMatchesTheSummary() {
        assertEquals("オフ", SettingsNavigation.liveDelayLabel(0))
        assertEquals("300ms", SettingsNavigation.liveDelayLabel(300))
        assertEquals("800ms", SettingsNavigation.liveDelayLabel(800))
        assertEquals("1秒", SettingsNavigation.liveDelayLabel(1000))
    }

    @Test
    fun englishSummaryShowsLayoutAndPrediction() {
        assertEquals(
            "QWERTY ・ 予測候補オン",
            SettingsNavigation.englishSummary(alphabetLayoutMode = 0, englishPrediction = true),
        )
        assertEquals(
            "12キー ・ 予測候補オフ",
            SettingsNavigation.englishSummary(alphabetLayoutMode = 1, englishPrediction = false),
        )
        assertEquals(
            "Dvorak ・ 予測候補オン",
            SettingsNavigation.englishSummary(alphabetLayoutMode = 2, englishPrediction = true),
        )
        // 範囲外は端に丸める（保存値が壊れていても落ちない）
        assertEquals(
            "Dvorak ・ 予測候補オン",
            SettingsNavigation.englishSummary(alphabetLayoutMode = 9, englishPrediction = true),
        )
    }

    @Test
    fun keyboardSummaryShowsHeightSensitivityAndTheme() {
        assertEquals(
            "高さ 大 ・ 感度 標準 ・ システム",
            SettingsNavigation.keyboardSummary(
                keyHeightIndex = 2,
                flickSensitivityIndex = 2,
                themeMode = 0,
            ),
        )
        assertEquals(
            "高さ 小 ・ 感度 とても低い ・ ダーク",
            SettingsNavigation.keyboardSummary(
                keyHeightIndex = 0,
                flickSensitivityIndex = 0,
                themeMode = 2,
            ),
        )
        assertEquals(
            "高さ 中 ・ 感度 とても高い ・ ライト",
            SettingsNavigation.keyboardSummary(
                keyHeightIndex = 1,
                flickSensitivityIndex = 4,
                themeMode = 1,
            ),
        )
    }

    @Test
    fun userDictSummaryShowsDictionarySize() {
        assertEquals("ユーザー辞書 12 語 ・ 品詞つき", SettingsNavigation.userDictSummary(12))
        assertEquals("ユーザー辞書 0 語 ・ 品詞つき", SettingsNavigation.userDictSummary(0))
    }

    @Test
    fun playgroundSummaryMentionsBothTools() {
        assertEquals("その場で試打 ・ チュートリアル", SettingsNavigation.playgroundSummary())
    }

    // ------------------------------------------------------------------
    // ステータス画面（エンジンの状態）
    // ------------------------------------------------------------------

    @Test
    fun engineStatusLabelMatchesRustNames() {
        assertTrue(
            SettingsNavigation.engineStatusLabel("ready").startsWith("Ready"),
        )
        assertTrue(
            SettingsNavigation.engineStatusLabel("degraded").startsWith("Degraded"),
        )
        assertTrue(
            SettingsNavigation.engineStatusLabel("loading").startsWith("Loading"),
        )
        assertTrue(
            SettingsNavigation.engineStatusLabel("failed").startsWith("Failed"),
        )
        // ネイティブ未読込（メモリ内実装）
        assertTrue(
            SettingsNavigation.engineStatusLabel("unavailable").startsWith("利用できません"),
        )
        // 未知の値でも落ちない
        assertTrue(SettingsNavigation.engineStatusLabel("bogus").isNotEmpty())
    }

    @Test
    fun loadedModelsLabelShowsBothModels() {
        assertEquals(
            "境界モデル あり ・ 表記補正 あり",
            SettingsNavigation.loadedModelsLabel(hasScorer = true, hasRefiner = true),
        )
        assertEquals(
            "境界モデル なし ・ 表記補正 なし",
            SettingsNavigation.loadedModelsLabel(hasScorer = false, hasRefiner = false),
        )
    }

    // ------------------------------------------------------------------
    // アップデートの状態表示
    // ------------------------------------------------------------------

    @Test
    fun statusSummaryMatchesEachState() {
        val version = "0.2.18"

        assertEquals(
            "v0.2.18 ・ 未確認",
            SettingsNavigation.statusSummary(
                version,
                UpdateManager.UpdateState.Idle(lastCheckedMs = 0L),
            ),
        )
        assertEquals(
            "v0.2.18 ・ 確認中…",
            SettingsNavigation.statusSummary(version, UpdateManager.UpdateState.Checking),
        )
        assertEquals(
            "v0.2.18 ・ 最新です",
            SettingsNavigation.statusSummary(
                version,
                UpdateManager.UpdateState.UpToDate(currentVersion = version),
            ),
        )
        assertEquals(
            "v0.2.19 が利用可能",
            SettingsNavigation.statusSummary(
                version,
                UpdateManager.UpdateState.Available(release),
            ),
        )
        assertEquals(
            "v0.2.18 ・ 更新確認に失敗",
            SettingsNavigation.statusSummary(
                version,
                UpdateManager.UpdateState.Error("HTTP 403"),
            ),
        )
    }

    @Test
    fun updateBannerOnlyForActionableStates() {
        val idle = SettingsNavigation.updateBannerText(
            UpdateManager.UpdateState.Idle(lastCheckedMs = 0L),
        )
        assertNull(idle)
        assertNull(SettingsNavigation.updateBannerText(UpdateManager.UpdateState.Checking))
        assertNull(
            SettingsNavigation.updateBannerText(
                UpdateManager.UpdateState.UpToDate(currentVersion = "0.2.18"),
            ),
        )
        assertNull(SettingsNavigation.updateBannerText(UpdateManager.UpdateState.Error("失敗")))

        assertEquals(
            "新しいバージョン v0.2.19 が利用可能です",
            SettingsNavigation.updateBannerText(
                UpdateManager.UpdateState.Available(release),
            ),
        )
    }

    /** テスト用のリリース（v0.2.19）。 */
    private val release = ReleaseInfo(
        tagName = "v0.2.19",
        available = true,
        version = "0.2.19",
        name = "v0.2.19",
        notes = "- 設定画面を整理しました",
        htmlUrl = "https://github.com/mineral232323/Nayuta/releases/tag/v0.2.19",
        apkName = "nayuta-0.2.19.apk",
        apkDownloadUrl = "https://example.invalid/nayuta-0.2.19.apk",
        apkSizeBytes = 1024L * 1024L,
        isPrerelease = false,
    )

    @Test
    fun releaseFixtureIsValid() {
        // サマリ用のタグ表記（v 付き）がそのまま出ることを前提にしている。
        assertNotNull(release.version)
        assertEquals("v0.2.19", release.tagName)
    }
}
