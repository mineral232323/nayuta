package com.nayuta.ime

import android.content.pm.PackageManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * マージ後のマニフェストが「通信はアップデート確認の GET だけ」という設計を守っているか。
 *
 * Play Protect は「ネットから APK を落としてインストールさせる自己更新」と
 * 「再起動後も残る常駐通信」を危険と判定するため、その 2 つが戻っていないことを機械的に見る
 * （docs/in-app-update.md §7）。依存ライブラリの更新で Provider や権限が復活したらここで落ちる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class ManifestPermissionsTest {

    private val context get() = RuntimeEnvironment.getApplication()

    private fun requestedPermissions(): List<String> {
        val info = context.packageManager.getPackageInfo(
            context.packageName,
            PackageManager.GET_PERMISSIONS,
        )
        return info.requestedPermissions?.toList().orEmpty()
    }

    @Test
    fun `アプリ内インストール用の権限を持たない`() {
        val permissions = requestedPermissions()
        assertTrue(
            "権限一覧を読めていない: $permissions",
            permissions.contains("android.permission.INTERNET"),
        )
        assertFalse(
            "REQUEST_INSTALL_PACKAGES を持っている（アプリ内更新の導線が復活している）",
            permissions.contains("android.permission.REQUEST_INSTALL_PACKAGES"),
        )
    }

    @Test
    fun `再起動後も残る常駐用の権限を持たない`() {
        val permissions = requestedPermissions()
        assertFalse(
            "RECEIVE_BOOT_COMPLETED を持っている（setPersisted のジョブが復活している）",
            permissions.contains("android.permission.RECEIVE_BOOT_COMPLETED"),
        )
    }

    @Test
    fun `更新通知の権限は持つ`() {
        val permissions = requestedPermissions()
        assertTrue(
            "POST_NOTIFICATIONS が無い（更新通知が出せない）: $permissions",
            permissions.contains("android.permission.POST_NOTIFICATIONS"),
        )
    }

    @Test
    fun `通信系の権限は INTERNET だけ`() {
        val networkPermissions = requestedPermissions().filter {
            it.startsWith("android.permission.") &&
                (it.contains("NETWORK") || it.contains("INTERNET"))
        }
        assertEquals(
            "通信系の権限は INTERNET だけのはず: $networkPermissions",
            listOf("android.permission.INTERNET"),
            networkPermissions,
        )
    }

    @Test
    fun `onnxruntime のテレメトリ初期化を外している`() {
        val info = context.packageManager.getPackageInfo(
            context.packageName,
            PackageManager.GET_PROVIDERS,
        )
        val names = info.providers?.map { it.name }.orEmpty()
        // 一覧そのものが読めていることを先に確かめる（空リストで素通りしないように）。
        assertTrue(
            "Provider 一覧を読めていない: $names",
            names.contains("androidx.startup.InitializationProvider"),
        )
        assertFalse(
            "ai.onnxruntime.TelemetryInitializer が登録されている: $names",
            names.contains("ai.onnxruntime.TelemetryInitializer"),
        )
        assertFalse(
            "FileProvider が残っている（APK を共有する導線が復活している）: $names",
            names.contains("androidx.core.content.FileProvider"),
        )
    }
}
