package com.nayuta.ime.settings

import com.nayuta.ime.update.ReleaseInfo
import com.nayuta.ime.update.SemVer
import com.nayuta.ime.update.UpdateManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File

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
        assertEquals("変換・AI", SettingsNavigation.titleOf(SettingsScreen.CONVERSION))
        assertEquals("キーボード・見た目", SettingsNavigation.titleOf(SettingsScreen.KEYBOARD))
        assertEquals("英字入力", SettingsNavigation.titleOf(SettingsScreen.ALPHABET))
        assertEquals("辞書・学習データ", SettingsNavigation.titleOf(SettingsScreen.DATA))
        assertEquals("アップデート", SettingsNavigation.titleOf(SettingsScreen.UPDATE))
        assertEquals("アプリ情報・ツール", SettingsNavigation.titleOf(SettingsScreen.ABOUT))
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
            SettingsScreen.DATA,
            SettingsNavigation.initialScreen(
                openUpdateIntent = false,
                savedScreenName = SettingsScreen.DATA.name,
            ),
        )
    }

    @Test
    fun updateDeepLinkWinsOverRestore() {
        assertEquals(
            SettingsScreen.UPDATE,
            SettingsNavigation.initialScreen(
                openUpdateIntent = true,
                savedScreenName = SettingsScreen.HOME.name,
            ),
        )
        assertEquals(
            SettingsScreen.UPDATE,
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
    fun alphabetSummaryShowsLayoutAndPrediction() {
        assertEquals(
            "QWERTY ・ 予測候補オン",
            SettingsNavigation.alphabetSummary(alphabetLayoutMode = 0, englishPrediction = true),
        )
        assertEquals(
            "12キー ・ 予測候補オフ",
            SettingsNavigation.alphabetSummary(alphabetLayoutMode = 1, englishPrediction = false),
        )
        assertEquals(
            "Dvorak ・ 予測候補オン",
            SettingsNavigation.alphabetSummary(alphabetLayoutMode = 2, englishPrediction = true),
        )
        // 範囲外は端に丸める（保存値が壊れていても落ちない）
        assertEquals(
            "Dvorak ・ 予測候補オン",
            SettingsNavigation.alphabetSummary(alphabetLayoutMode = 9, englishPrediction = true),
        )
    }

    @Test
    fun dataSummaryShowsDictionarySizeAndLearnerUpdates() {
        assertEquals(
            "ユーザー辞書 12 語 ・ 学習 34 回",
            SettingsNavigation.dataSummary(userDictSize = 12, learnerUpdates = 34),
        )
        assertEquals(
            "ユーザー辞書 0 語 ・ 学習 0 回",
            SettingsNavigation.dataSummary(userDictSize = 0, learnerUpdates = 0),
        )
    }

    @Test
    fun aboutSummaryShowsToolsAndVersion() {
        assertEquals(
            "テスト入力 ・ チュートリアル ・ v0.2.18",
            SettingsNavigation.aboutSummary("0.2.18"),
        )
    }

    // ------------------------------------------------------------------
    // アップデートの状態表示
    // ------------------------------------------------------------------

    @Test
    fun updateSummaryMatchesEachState() {
        val version = "0.2.18"

        assertEquals(
            "v0.2.18 ・ 未確認",
            SettingsNavigation.updateSummary(
                version,
                UpdateManager.UpdateState.Idle(lastCheckedMs = 0L),
            ),
        )
        assertEquals(
            "v0.2.18 ・ 確認中…",
            SettingsNavigation.updateSummary(version, UpdateManager.UpdateState.Checking),
        )
        assertEquals(
            "v0.2.18 ・ 最新です",
            SettingsNavigation.updateSummary(
                version,
                UpdateManager.UpdateState.UpToDate(currentVersion = version),
            ),
        )
        assertEquals(
            "v0.2.19 が利用可能",
            SettingsNavigation.updateSummary(
                version,
                UpdateManager.UpdateState.Available(release),
            ),
        )
        assertEquals(
            "v0.2.19 をダウンロード中…",
            SettingsNavigation.updateSummary(
                version,
                UpdateManager.UpdateState.Downloading(
                    release = release,
                    downloadedBytes = 1024L,
                    totalBytes = 2048L,
                ),
            ),
        )
        assertEquals(
            "v0.2.19 を検証中…",
            SettingsNavigation.updateSummary(
                version,
                UpdateManager.UpdateState.Verifying(release),
            ),
        )
        assertEquals(
            "v0.2.19 の準備ができました",
            SettingsNavigation.updateSummary(
                version,
                UpdateManager.UpdateState.ReadyToInstall(release, File("nayuta.apk")),
            ),
        )
        assertEquals(
            "v0.2.18 ・ 更新確認に失敗",
            SettingsNavigation.updateSummary(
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
        assertEquals(
            "ダウンロード中…",
            SettingsNavigation.updateBannerText(
                UpdateManager.UpdateState.Downloading(
                    release = release,
                    downloadedBytes = 0L,
                    totalBytes = 0L,
                ),
            ),
        )
        assertEquals(
            "インストールの準備ができました",
            SettingsNavigation.updateBannerText(
                UpdateManager.UpdateState.ReadyToInstall(release, File("nayuta.apk")),
            ),
        )
    }

    /** テスト用のリリース（v0.2.19）。 */
    private val release = ReleaseInfo(
        tagName = "v0.2.19",
        version = SemVer(0, 2, 19),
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
