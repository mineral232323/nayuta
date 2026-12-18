package com.nayuta.ime.update

import android.Manifest
import android.content.Context
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.rust.FakeRustBridge
import com.nayuta.ime.rust.NayutaRustBridge
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

/**
 * アップデート判定が Rust（`nayuta-updater` の純粋コア）へ委譲されていること。
 *
 * 取得（HTTP）は Android 側、判定は JNI 側という分担（`docs/rust-unification.md` §5.5）を
 * 保つため、ここでは「Rust が返した JSON をどう扱うか」と「通知の重複抑止」を見る。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class UpdateClientTest {

    private val context: Context get() = RuntimeEnvironment.getApplication()
    private lateinit var bridge: FakeRustBridge

    @Before
    fun setUp() {
        bridge = FakeRustBridge()
        NayutaRustBridge.setBackendForTest(bridge)
        NayutaSettings.resetForTest()
        NayutaSettings.init(context)
    }

    @After
    fun tearDown() {
        NayutaRustBridge.setBackendForTest(null)
        NayutaSettings.resetForTest()
    }

    private val availableJson =
        "{\"available\":true,\"is_same_version_rebuild\":false,\"tag_name\":\"v0.3.5-pre\"," +
            "\"version\":\"0.3.5-pre\",\"name\":\"Nayuta v0.3.5-pre\"," +
            "\"body\":\"- 変換エンジンを Rust へ統合\",\"html_url\":\"https://github.com/x/y/releases/tag/v0.3.5-pre\"," +
            "\"apk_name\":\"nayuta-v0.3.5-pre-release.apk\"," +
            "\"apk_download_url\":\"https://github.com/x/y/releases/download/v0.3.5-pre/nayuta-v0.3.5-pre-release.apk\"," +
            "\"apk_size_bytes\":12345,\"apk_sha256\":\"abc\",\"notify_key\":\"v0.3.5-pre@abc\"," +
            "\"error\":null}"

    @Test
    fun `Rust の評価結果を ReleaseInfo へ写す`() {
        bridge.releaseEvaluationJson = availableJson

        val release = UpdateClient().evaluate("[]", "0.3.4", "local-sha")

        assertEquals("v0.3.5-pre", release!!.tagName)
        assertEquals("0.3.5-pre", release.version)
        assertEquals("Nayuta v0.3.5-pre", release.name)
        assertEquals("- 変換エンジンを Rust へ統合", release.notes)
        assertEquals("https://github.com/x/y/releases/tag/v0.3.5-pre", release.htmlUrl)
        assertEquals("nayuta-v0.3.5-pre-release.apk", release.apkName)
        assertEquals(12345L, release.apkSizeBytes)
        assertEquals("abc", release.apkSha256)
        assertEquals("v0.3.5-pre@abc", release.notifyKey)
        assertTrue(release.available)
        assertFalse(release.isSameVersionRebuild)
        assertTrue(release.isPrerelease)
    }

    @Test
    fun `更新なしなら available が false のまま返る`() {
        bridge.releaseEvaluationJson = availableJson.replace("\"available\":true", "\"available\":false")

        val release = UpdateClient().evaluate("[]", "0.3.5", null)

        assertFalse(release!!.available)
    }

    @Test
    fun `リリースが無ければ null`() {
        // Rust は「1 件も無い」を空のタグで返す。
        val release = UpdateClient().evaluate("[]", "0.3.4", null)

        assertNull(release)
    }

    @Test
    fun `Rust のエラーは UpdateException になる`() {
        bridge.releaseEvaluationJson =
            "{\"available\":false,\"tag_name\":\"\",\"error\":\"API rate limit exceeded\"}"

        val error = runCatching { UpdateClient().evaluate("{not json", "0.3.4", null) }.exceptionOrNull()

        assertTrue(error is UpdateException)
        assertTrue(error!!.message!!.contains("API rate limit exceeded"))
    }

    @Test
    fun `同じバージョンの再ビルドを検知できる`() {
        bridge.releaseEvaluationJson = availableJson
            .replace("\"is_same_version_rebuild\":false", "\"is_same_version_rebuild\":true")

        val release = UpdateClient().evaluate("[]", "0.3.5-pre", "local-sha")

        assertTrue(release!!.available)
        assertTrue(release.isSameVersionRebuild)
    }

    @Test
    fun `通知は同じ notify_key では 1 回だけ`() {
        shadowOf(RuntimeEnvironment.getApplication()).grantPermissions(
            Manifest.permission.POST_NOTIFICATIONS,
        )
        bridge.releaseEvaluationJson = availableJson
        val release = UpdateClient().evaluate("[]", "0.3.4", null)!!
        val manager = context.getSystemService(android.app.NotificationManager::class.java)

        assertTrue(UpdateNotifier.notifyIfNeeded(context, release))
        assertEquals(1, shadowOf(manager).size())
        assertEquals("v0.3.5-pre@abc", NayutaSettings.lastNotifiedTag)

        // 同じ識別子なら通知しない（同じタグでも中身が変われば別の識別子になる）。
        assertFalse(UpdateNotifier.notifyIfNeeded(context, release))
        assertEquals(1, shadowOf(manager).size())

        // 同じタグでも APK の中身が変われば識別子が変わるので、通知し直す
        // （通知 ID は同じなので、通知欄の件数ではなく抑止キーで確かめる）。
        val rebuilt = release.copy(notifyKey = "v0.3.5-pre@def")
        assertTrue(UpdateNotifier.notifyIfNeeded(context, rebuilt))
        assertEquals("v0.3.5-pre@def", NayutaSettings.lastNotifiedTag)
    }

    @Test
    fun `更新なしのリリースは通知しない`() {
        shadowOf(RuntimeEnvironment.getApplication()).grantPermissions(
            Manifest.permission.POST_NOTIFICATIONS,
        )
        val release = ReleaseInfo(
            tagName = "v0.3.5-pre",
            version = "0.3.5-pre",
            name = "Nayuta",
            notes = "",
            htmlUrl = "https://github.com/x/y/releases/tag/v0.3.5-pre",
            notifyKey = "v0.3.5-pre@abc",
            available = false,
        )

        assertFalse(UpdateNotifier.notifyIfNeeded(context, release))
        assertEquals("", NayutaSettings.lastNotifiedTag)
    }

    @Test
    fun `クールダウン判定は Rust に委ねる`() {
        bridge.shouldCheck = false
        NayutaSettings.lastUpdateCheckMs = System.currentTimeMillis()
        val before = UpdateManager.state()

        UpdateManager.checkNow(context, force = false)

        // スキップされたので状態は動かず、通信も始まらない。
        assertSame(before, UpdateManager.state())
    }

    @Test
    fun `通知の識別子が空でもタグで抑止できる`() {
        shadowOf(RuntimeEnvironment.getApplication()).grantPermissions(
            Manifest.permission.POST_NOTIFICATIONS,
        )
        val release = ReleaseInfo(
            tagName = "v0.3.5",
            version = "0.3.5",
            name = "Nayuta",
            notes = "",
            htmlUrl = "https://github.com/x/y/releases/tag/v0.3.5",
            available = true,
        )

        assertTrue(UpdateNotifier.notifyIfNeeded(context, release))
        assertEquals("v0.3.5", NayutaSettings.lastNotifiedTag)
        assertFalse(UpdateNotifier.notifyIfNeeded(context, release))
    }

    @Test
    fun `include_prereleases の設定値が判定コアへ渡る`() {
        bridge.releaseEvaluationJson = """{"available":false,"tag_name":""}"""
        NayutaSettings.includePrereleasesEnabled = false
        UpdateClient().evaluate("[]", "0.3.4")
        assertEquals(false, bridge.lastIncludePrereleases)

        NayutaSettings.includePrereleasesEnabled = true
        UpdateClient().evaluate("[]", "0.3.4")
        assertEquals(true, bridge.lastIncludePrereleases)
    }
}
