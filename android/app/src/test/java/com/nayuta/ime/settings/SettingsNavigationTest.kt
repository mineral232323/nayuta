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
        // 6 カテゴリ画面の titleOf は Rust カタログのカテゴリ名と一致する
        // （SettingsCatalogTest がこの一致を検証する）。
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
        // サブ画面は独自のタイトル。
        assertEquals(
            "カスタム英単語リスト",
            SettingsNavigation.titleOf(SettingsScreen.ENGLISH_WORDS),
        )
        assertEquals("ユーザー辞書", SettingsNavigation.titleOf(SettingsScreen.USER_DICT_MANAGER))
        assertEquals(
            "システム詳細・プライバシー",
            SettingsNavigation.titleOf(SettingsScreen.SYSTEM_DETAILS),
        )
    }

    @Test
    fun homeTitleOfShowsOrganizedDisplayNames() {
        // トップ画面のカテゴリ行に並べる表示名（整理後のわかりやすい名前）。
        assertEquals("変換・AI補正", SettingsNavigation.homeTitleOf(SettingsScreen.CONVERSION))
        assertEquals("英字入力補助", SettingsNavigation.homeTitleOf(SettingsScreen.ENGLISH))
        assertEquals("キーボード・外観", SettingsNavigation.homeTitleOf(SettingsScreen.KEYBOARD))
        assertEquals("辞書・パーソナライズ", SettingsNavigation.homeTitleOf(SettingsScreen.USER_DICT))
        assertEquals(
            "試打スペース・チュートリアル",
            SettingsNavigation.homeTitleOf(SettingsScreen.PLAYGROUND),
        )
        assertEquals(
            "アプリ情報・アップデート",
            SettingsNavigation.homeTitleOf(SettingsScreen.STATUS),
        )
        // トップ・サブ画面は titleOf と同じ。
        assertEquals(
            SettingsNavigation.titleOf(SettingsScreen.HOME),
            SettingsNavigation.homeTitleOf(SettingsScreen.HOME),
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

        // サブ画面は親カテゴリの ID を返す（カタログの項目をそのまま引ける）。
        assertEquals("english", SettingsNavigation.categoryIdOf(SettingsScreen.ENGLISH_WORDS))
        assertEquals("user_dict", SettingsNavigation.categoryIdOf(SettingsScreen.USER_DICT_MANAGER))
        assertEquals("status", SettingsNavigation.categoryIdOf(SettingsScreen.SYSTEM_DETAILS))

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
        // 6 カテゴリ + HOME + 3 サブ画面 = 10 画面。
        assertEquals(
            SettingsNavigation.CATEGORY_SCREENS.size + 1 + 3,
            SettingsScreen.entries.size,
        )
    }

    @Test
    fun homeSectionsGroupAllCategoryScreens() {
        val grouped = SettingsNavigation.HOME_SECTIONS.flatMap { it.second }
        assertEquals(SettingsNavigation.CATEGORY_SCREENS.toSet(), grouped.toSet())
        assertEquals(3, SettingsNavigation.HOME_SECTIONS.size)
        assertEquals("入力とキーボード", SettingsNavigation.HOME_SECTIONS[0].first)
        assertEquals("辞書と学習", SettingsNavigation.HOME_SECTIONS[1].first)
        assertEquals("ツール・アプリ情報", SettingsNavigation.HOME_SECTIONS[2].first)
    }

    @Test
    fun homeHasNoParentAndCategoryScreensReturnToHome() {
        assertNull(SettingsNavigation.parentOf(SettingsScreen.HOME))
        for (screen in SettingsNavigation.CATEGORY_SCREENS) {
            assertEquals(SettingsScreen.HOME, SettingsNavigation.parentOf(screen))
        }
    }

    @Test
    fun subScreensReturnToTheirParent() {
        assertEquals(
            SettingsScreen.ENGLISH,
            SettingsNavigation.parentOf(SettingsScreen.ENGLISH_WORDS),
        )
        assertEquals(
            SettingsScreen.USER_DICT,
            SettingsNavigation.parentOf(SettingsScreen.USER_DICT_MANAGER),
        )
        assertEquals(
            SettingsScreen.STATUS,
            SettingsNavigation.parentOf(SettingsScreen.SYSTEM_DETAILS),
        )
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
        // サブ画面も復元できる。
        assertEquals(
            SettingsScreen.ENGLISH_WORDS,
            SettingsNavigation.initialScreen(
                openUpdateIntent = false,
                savedScreenName = SettingsScreen.ENGLISH_WORDS.name,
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
    }

    @Test
    fun liveDelayLabelMatchesTheSummary() {
        assertEquals("オフ", SettingsNavigation.liveDelayLabel(0))
        assertEquals("300ms", SettingsNavigation.liveDelayLabel(300))
        assertEquals("800ms", SettingsNavigation.liveDelayLabel(800))
        assertEquals("1秒", SettingsNavigation.liveDelayLabel(1000))
    }

    @Test
    fun englishSummaryShowsPredictionAndWordCount() {
        assertEquals(
            "予測候補オン ・ カスタム 12 語",
            SettingsNavigation.englishSummary(englishPrediction = true, customWordCount = 12),
        )
        assertEquals(
            "予測候補オフ ・ カスタム 0 語",
            SettingsNavigation.englishSummary(englishPrediction = false, customWordCount = 0),
        )
    }

    @Test
    fun keyboardSummaryShowsLayoutsHeightAndTheme() {
        assertEquals(
            "フリック / QWERTY ・ 高さ 大 ・ システム",
            SettingsNavigation.keyboardSummary(
                kanaLayoutMode = 0,
                alphabetLayoutMode = 0,
                keyHeightIndex = 2,
                themeMode = 0,
            ),
        )
        assertEquals(
            "QWERTY / Dvorak ・ 高さ 小 ・ ダーク",
            SettingsNavigation.keyboardSummary(
                kanaLayoutMode = 1,
                alphabetLayoutMode = 2,
                keyHeightIndex = 0,
                themeMode = 2,
            ),
        )
        // 範囲外は端に丸める（保存値が壊れていても落ちない）
        assertEquals(
            "Dvorak / Dvorak ・ 高さ 大 ・ ライト",
            SettingsNavigation.keyboardSummary(
                kanaLayoutMode = 9,
                alphabetLayoutMode = 9,
                keyHeightIndex = 2,
                themeMode = 1,
            ),
        )
    }

    @Test
    fun userDictSummaryShowsDictionarySizeAndLearningCount() {
        assertEquals(
            "ユーザー辞書 12 語 ・ 学習 34 回",
            SettingsNavigation.userDictSummary(userDictSize = 12, learnerUpdates = 34),
        )
        assertEquals(
            "ユーザー辞書 0 語 ・ 学習 0 回",
            SettingsNavigation.userDictSummary(userDictSize = 0, learnerUpdates = 0),
        )
    }

    @Test
    fun playgroundSummaryMentionsBothTools() {
        assertEquals("その場で試打 ・ 初回ガイド", SettingsNavigation.playgroundSummary())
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
