package com.nayuta.ime.update

import android.content.Context
import android.os.Handler
import android.os.Looper
import com.nayuta.ime.NayutaSettings
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * アップデート機能の状態を 1 か所に持つシングルトン。
 *
 * 画面回転や設定画面からの一時離脱でダウンロードが中断されないよう、
 * 実際の通信・検証はここが持ち、[com.nayuta.ime.SettingsActivity] は状態を
 * 購読して描画するだけにする。リスナーへの通知は必ずメインスレッドで行う。
 *
 * IME 本体（NayutaImeService）からは参照されない。
 */
object UpdateManager {

    sealed class UpdateState {
        data class Idle(val lastCheckedMs: Long) : UpdateState()
        object Checking : UpdateState()
        data class UpToDate(val currentVersion: String) : UpdateState()
        data class Available(val release: ReleaseInfo) : UpdateState()
        data class Downloading(
            val release: ReleaseInfo,
            val downloadedBytes: Long,
            val totalBytes: Long,
        ) : UpdateState()

        data class Verifying(val release: ReleaseInfo) : UpdateState()
        data class ReadyToInstall(val release: ReleaseInfo, val apkFile: File) : UpdateState()
        data class Error(val message: String, val release: ReleaseInfo? = null) : UpdateState()
    }

    /** 自動確認の最短間隔（6 時間）。 */
    private const val CHECK_COOLDOWN_MS = 6L * 60 * 60 * 1000

    private val mainHandler = Handler(Looper.getMainLooper())
    private val listeners = CopyOnWriteArrayList<(UpdateState) -> Unit>()

    @Volatile
    private var current: UpdateState = UpdateState.Idle(0L)

    @Volatile
    private var cancelFlag = AtomicBoolean(false)

    @Volatile
    private var downloadGeneration = 0

    @Volatile
    private var checking = false

    private val lastProgressPublishMs = AtomicLong(0L)

    fun state(): UpdateState = current

    /** 状態購読を登録する。登録直後に現在の状態が 1 回届く。 */
    fun addListener(listener: (UpdateState) -> Unit) {
        listeners.add(listener)
        mainHandler.post { listener(current) }
    }

    fun removeListener(listener: (UpdateState) -> Unit) {
        listeners.remove(listener)
    }

    /**
     * 最新リリースを確認する。
     *
     * @param force false なら前回成功から 6 時間以内はスキップする
     */
    fun checkNow(context: Context, force: Boolean = true) {
        val appContext = context.applicationContext
        NayutaSettings.init(appContext)
        val now = System.currentTimeMillis()
        if (!force && now - NayutaSettings.lastUpdateCheckMs < CHECK_COOLDOWN_MS) return

        synchronized(this) {
            if (checking) return
            when (current) {
                is UpdateState.Downloading, is UpdateState.Verifying -> return
                else -> Unit
            }
            checking = true
            publish(UpdateState.Checking)
        }

        Thread({
            try {
                val versionName = currentVersionName(appContext)
                val release = UpdateClient().fetchLatestRelease(versionName)
                NayutaSettings.lastUpdateCheckMs = System.currentTimeMillis()
                val apkDigest = LocalApkDigest.of(appContext)
                if (release == null ||
                    !UpdateDecision.isUpdateAvailable(versionName, apkDigest, release)
                ) {
                    UpdateNotifier.cancelNotification(appContext)
                    publish(UpdateState.UpToDate(versionName))
                } else {
                    publish(UpdateState.Available(release))
                }
            } catch (e: Exception) {
                publish(
                    UpdateState.Error(e.message ?: "アップデートの確認に失敗しました"),
                )
            } finally {
                checking = false
            }
        }, "nayuta-update-check").start()
    }

    /**
     * APK をダウンロードして検証し、インストール可能な状態にする。
     *
     * 同名の検証済み APK がキャッシュに残っていれば再ダウンロードしない。
     */
    fun startDownload(context: Context, release: ReleaseInfo) {
        val appContext = context.applicationContext
        val previous = current
        if (previous is UpdateState.Downloading || previous is UpdateState.Verifying) return
        if (previous is UpdateState.ReadyToInstall &&
            previous.release.tagName == release.tagName &&
            previous.apkFile.isFile
        ) {
            publish(previous)
            return
        }

        val client = UpdateClient()
        val fileName = client.apkFileName(release)
        val dir = ApkInstaller.updatesDir(appContext)
        val cached = File(dir, fileName)
        val generation = synchronized(this) {
            downloadGeneration++
            cancelFlag = AtomicBoolean(false)
            downloadGeneration
        }
        lastProgressPublishMs.set(0L)

        publish(
            UpdateState.Downloading(
                release = release,
                downloadedBytes = 0L,
                totalBytes = release.apkSizeBytes,
            ),
        )

        Thread({
            try {
                val apk = if (cached.isFile && cached.length() > 0) {
                    publishIfCurrent(generation, UpdateState.Verifying(release))
                    cached
                } else {
                    ApkInstaller.cleanupOldApks(appContext)
                    val downloaded = client.downloadApk(
                        release = release,
                        destDir = dir,
                        cancelFlag = cancelFlag,
                    ) { done, total ->
                        val now = System.currentTimeMillis()
                        if (done == total || now - lastProgressPublishMs.get() >= 100L) {
                            lastProgressPublishMs.set(now)
                            publishIfCurrent(
                                generation,
                                UpdateState.Downloading(release, done, total),
                            )
                        }
                    }
                    publishIfCurrent(generation, UpdateState.Verifying(release))
                    downloaded
                }

                ApkVerifier.verify(appContext, apk)
                ApkInstaller.cleanupOldApks(appContext, keepFileName = apk.name)
                if (cancelFlag.get()) throw UpdateDownloadCancelled()
                publishIfCurrent(
                    generation,
                    UpdateState.ReadyToInstall(release, apk),
                )
            } catch (e: UpdateDownloadCancelled) {
                ApkInstaller.cleanupOldApks(appContext)
                publishIfCurrent(generation, UpdateState.Available(release))
            } catch (e: Exception) {
                ApkInstaller.cleanupOldApks(appContext)
                publishIfCurrent(
                    generation,
                    UpdateState.Error(
                        e.message ?: "ダウンロードに失敗しました",
                        release = release,
                    ),
                )
            }
        }, "nayuta-update-download").start()
    }

    /** 進行中のダウンロードを中止して「更新可能」に戻す。 */
    fun cancelDownload() {
        val state = current
        if (state is UpdateState.Downloading) {
            cancelFlag.set(true)
            // 走っているダウンロードの後続 publish が新しい状態を上書きしないようにする。
            downloadGeneration++
            publish(UpdateState.Available(state.release))
        }
    }

    /**
     * インストール後の後片付け。設定画面の起動時に呼ぶ。
     *
     * 既に新バージョンで動いていればキャッシュ済み APK を消して「最新」に戻す。
     */
    fun cleanupIfUpdated(context: Context) {
        val appContext = context.applicationContext
        val versionName = currentVersionName(appContext)
        val state = current
        if (state is UpdateState.ReadyToInstall) {
            // 番号が同じでも中身が違えば「まだ更新の途中」なので片付けない。
            val installed = LocalApkDigest.of(appContext)
            if (!UpdateDecision.isUpdateAvailable(versionName, installed, state.release)) {
                ApkInstaller.cleanupOldApks(appContext)
                UpdateNotifier.cancelNotification(appContext)
                NayutaSettings.init(appContext)
                NayutaSettings.lastNotifiedTag = UpdateDecision.notifyKey(state.release)
                publish(UpdateState.UpToDate(versionName))
                return
            }
        }
        if (state !is UpdateState.Downloading && state !is UpdateState.Verifying) {
            val keep = (state as? UpdateState.ReadyToInstall)?.apkFile?.name
            ApkInstaller.cleanupOldApks(appContext, keepFileName = keep)
        }
    }

    private fun publishIfCurrent(generation: Int, state: UpdateState) {
        if (generation == downloadGeneration) publish(state)
    }

    private fun publish(state: UpdateState) {
        current = state
        val snapshot = listeners.toList()
        mainHandler.post { snapshot.forEach { it(state) } }
    }

    private fun currentVersionName(context: Context): String = try {
        context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "-"
    } catch (e: Exception) {
        "-"
    }
}
