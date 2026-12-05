package com.nayuta.ime

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.color.MaterialColors
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.divider.MaterialDivider
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.textfield.MaterialAutoCompleteTextView
import com.google.android.material.textfield.TextInputLayout
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.onboarding.OnboardingActivity
import com.nayuta.ime.onboarding.OnboardingLogic
import com.nayuta.ime.update.ApkInstaller
import com.nayuta.ime.update.ReleaseInfo
import com.nayuta.ime.update.UpdateManager
import com.nayuta.ime.update.UpdateNotifier
import com.nayuta.ime.update.UpdateScheduler
import com.nayuta.ime.update.UpdateUrls
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 設定画面（Material 3）。
 *
 * - MaterialToolbar に「Nayuta 設定」
 * - セクション見出し + アウトラインカード
 * - カード内は 48〜56dp の行（ラベル + コントロール）、行全体がタップ可能
 */
class SettingsActivity : AppCompatActivity() {

    private lateinit var userDictCount: TextView
    private lateinit var onlineStatus: TextView
    private lateinit var scrollView: ScrollView
    private lateinit var updateSectionHeader: TextView
    private lateinit var updateStatus: TextView
    private lateinit var updateNotes: TextView
    private lateinit var updateProgress: LinearProgressIndicator
    private lateinit var updateCheckButton: MaterialButton
    private lateinit var updateActionButton: MaterialButton
    private lateinit var updateGithubButton: MaterialButton
    private lateinit var updateRecheckButton: MaterialButton
    private val density get() = resources.displayMetrics.density

    /** 提供元不明アプリの許可画面から戻ったあとの動作。 */
    private enum class PendingUpdateAction { DOWNLOAD, INSTALL }

    private var pendingAction: PendingUpdateAction? = null
    private var pendingRelease: ReleaseInfo? = null

    /** 状態が変わったら設定画面のアップデート欄を描き直す。 */
    private val updateListener: (UpdateManager.UpdateState) -> Unit = { state ->
        if (::updateStatus.isInitialized) renderUpdate(state)
    }

    /** Android 13+ の通知権限。拒否されてもアプリ内更新は使える。 */
    private val notificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            UpdateScheduler.sync(applicationContext)
            if (!granted) {
                toast("通知権限がオフのため、アップデート通知は表示されません")
            }
        }

    /** 提供元不明アプリの許可画面から戻ったら、元の操作を続ける。 */
    private val unknownSourcesLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
            val action = pendingAction
            val release = pendingRelease
            pendingAction = null
            pendingRelease = null
            if (!ApkInstaller.canRequestPackageInstalls(this)) {
                toast("提供元不明のアプリのインストールが許可されていません")
                return@registerForActivityResult
            }
            when (action) {
                PendingUpdateAction.DOWNLOAD -> release?.let {
                    UpdateManager.startDownload(applicationContext, it)
                }

                PendingUpdateAction.INSTALL -> {
                    val state = UpdateManager.state()
                    if (state is UpdateManager.UpdateState.ReadyToInstall) {
                        launchInstall(state)
                    }
                }

                null -> Unit
            }
        }

    /** 端末内学習データ（重み w）をユーザー指定の場所へ JSON で書き出す。 */
    private val exportLearnerLauncher =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
            if (uri == null) return@registerForActivityResult
            val l = com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, 384)
            val sb = StringBuilder(l.w.size * 10 + 128)
            sb.append("{\"type\":\"nayuta-online-learner\",\"version\":1")
                .append(",\"hidden\":").append(l.hidden)
                .append(",\"updateCount\":").append(l.updateCount)
                .append(",\"w\":[")
            for (i in l.w.indices) {
                if (i > 0) sb.append(',')
                sb.append(l.w[i])
            }
            sb.append("]}")
            writeText(uri, sb.toString(), "学習データをエクスポートしました（更新 ${l.updateCount} 回）")
        }

    /** ユーザー辞書をユーザー指定の場所へ TSV（reading\tsurface）で書き出す。 */
    private val exportDictLauncher =
        registerForActivityResult(ActivityResultContracts.CreateDocument("text/tab-separated-values")) { uri ->
            if (uri == null) return@registerForActivityResult
            val ud = UserDictionary.get(applicationContext)
            val sb = StringBuilder()
            for ((reading, surface) in ud.allEntries()) {
                sb.append(reading).append('\t').append(surface).append('\n')
            }
            writeText(uri, sb.toString(), "ユーザー辞書をエクスポートしました（${ud.size} 語）")
        }

    /** エクスポートした学習データ（JSON）を選んで読み込み、反映する。 */
    private val importLearnerLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri == null) return@registerForActivityResult
            val text = readText(uri) ?: return@registerForActivityResult
            val l = com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, 384)
            if (l.importJson(text)) {
                toast("学習データをインポートしました（更新 ${l.updateCount} 回）")
            } else {
                toast("学習データの読み込みに失敗しました（JSON 形式・hidden 次元を確認してください）")
            }
            refreshOnline()
        }

    /** エクスポートしたユーザー辞書（TSV）を選んで読み込み、反映する。 */
    private val importDictLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri == null) return@registerForActivityResult
            val text = readText(uri) ?: return@registerForActivityResult
            val ud = UserDictionary.get(applicationContext)
            val added = ud.importTsv(text)
            toast("ユーザー辞書をインポートしました（新規 $added 件 / 計 ${ud.size} 語）")
            refreshUserDict()
        }

    private fun dp(v: Int): Int = (v * density).toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        NayutaSettings.init(this)

        // 初回起動ならチュートリアルへ転送する（このとき設定画面は組み立てない）。
        if (shouldLaunchOnboarding()) {
            startActivity(OnboardingActivity.createIntent(this, replay = false))
            finish()
            return
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        root.addView(
            MaterialToolbar(this).apply {
                title = "Nayuta 設定"
            },
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(64),
            ),
        )

        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(24))
        }

        // ---------------- 変換 ----------------
        content.addView(sectionHeader("変換"))
        content.addView(
            card {
                addView(
                    dropdown(
                        "ライブ変換（入力が止まってから変換するまで）",
                        listOf("オフ", "300ms", "500ms", "800ms", "1秒"),
                        NayutaSettings.LIVE_DELAY_OPTIONS
                            .indexOf(NayutaSettings.liveDelayMs).coerceAtLeast(0),
                    ) { i -> NayutaSettings.liveDelayMs = NayutaSettings.LIVE_DELAY_OPTIONS[i] },
                )
                addView(divider())
                addView(
                    switchRow("カタカナ語を英語に変換", NayutaSettings.englishEnabled) { on ->
                        NayutaSettings.englishEnabled = on
                    },
                )
                addView(divider())
                addView(
                    switchRow("表記文 AI 補正（2 段目 Refiner）", NayutaSettings.surfaceRerankEnabled) { on ->
                        NayutaSettings.surfaceRerankEnabled = on
                    },
                )
                addView(divider())
                addView(
                    switchRow(
                        "変換時に曖昧な語へ自動でフォーカス（ベータ）",
                        NayutaSettings.ambiguousFocusBetaEnabled,
                    ) { on ->
                        NayutaSettings.ambiguousFocusBetaEnabled = on
                    },
                )
            },
        )

        // ---------------- キーボード ----------------
        content.addView(sectionHeader("キーボード"))
        content.addView(
            card {
                addView(
                    dropdown("キーの高さ", listOf("小", "中", "大"), NayutaSettings.keyHeightIndex) { i ->
                        NayutaSettings.keyHeightIndex = i
                    },
                )
                addView(divider())
                addView(
                    dropdown(
                        "フリックのヒント（キー上の小さい文字）",
                        listOf("標準", "小さめ", "非表示"),
                        NayutaSettings.flickHintMode,
                    ) { i -> NayutaSettings.flickHintMode = i },
                )
                addView(divider())
                addView(
                    dropdown(
                        "フリック感度",
                        listOf("とても低い（誤爆しにくい）", "低い", "標準", "高い", "とても高い（軽く反応）"),
                        NayutaSettings.flickSensitivityIndex,
                    ) { i -> NayutaSettings.flickSensitivityIndex = i },
                )
                addView(divider())
                addView(
                    switchRow("英字の上に数字行を出す", NayutaSettings.numberRowEnabled) { on ->
                        NayutaSettings.numberRowEnabled = on
                    },
                )
                addView(divider())
                addView(
                    switchRow("振動フィードバック", NayutaSettings.vibrate) { on ->
                        NayutaSettings.vibrate = on
                    },
                )
                addView(divider())
                addView(
                    dropdown("外観", listOf("システム", "ライト", "ダーク"), NayutaSettings.themeMode) { i ->
                        NayutaSettings.themeMode = i
                    },
                )
            },
        )

        // ---------------- 英字入力 ----------------
        // QWERTY / 記号 / 英字 12 キーの直接入力 UX の設定。
        content.addView(sectionHeader("英字入力"))
        content.addView(
            card {
                addView(
                    dropdown(
                        "英字キーボードの配列",
                        NayutaSettings.ALPHABET_LAYOUT_LABELS,
                        NayutaSettings.alphabetLayoutIndex(NayutaSettings.alphabetLayoutMode),
                    ) { i ->
                        NayutaSettings.alphabetLayoutMode = NayutaSettings.alphabetLayoutModeOf(i)
                    },
                )
                addView(divider())
                addView(
                    switchRow(
                        "文頭を自動で大文字にする",
                        NayutaSettings.autoCapitalizeEnabled,
                    ) { on -> NayutaSettings.autoCapitalizeEnabled = on },
                )
                addView(divider())
                addView(
                    switchRow(
                        "スペース 2 回でピリオドを入力",
                        NayutaSettings.doubleSpacePeriodEnabled,
                    ) { on -> NayutaSettings.doubleSpacePeriodEnabled = on },
                )
                addView(divider())
                addView(
                    switchRow(
                        "スペースバーのスワイプでカーソル移動",
                        NayutaSettings.spaceSwipeCursorEnabled,
                    ) { on -> NayutaSettings.spaceSwipeCursorEnabled = on },
                )
                addView(divider())
                addView(
                    switchRow(
                        "削除キーの左スワイプで単語削除",
                        NayutaSettings.deleteSwipeWordEnabled,
                    ) { on -> NayutaSettings.deleteSwipeWordEnabled = on },
                )
                addView(divider())
                addView(
                    switchRow(
                        "英単語の予測候補を表示",
                        NayutaSettings.englishPredictionEnabled,
                    ) { on -> NayutaSettings.englishPredictionEnabled = on },
                )
                addView(divider())
                addView(
                    switchRow(
                        "英字の上部クイックバーを表示",
                        NayutaSettings.alphabetToolbarEnabled,
                    ) { on -> NayutaSettings.alphabetToolbarEnabled = on },
                )
                addView(divider())
                addView(
                    switchRow(
                        "入力欄に応じて英字・数字へ自動切替",
                        NayutaSettings.autoSwitchInputTypeEnabled,
                    ) { on -> NayutaSettings.autoSwitchInputTypeEnabled = on },
                )
            },
        )

        // ---------------- パーソナライズ ----------------
        content.addView(sectionHeader("パーソナライズ"))
        content.addView(
            card {
                onlineStatus = caption("")
                addView(onlineStatus)
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "学習した重みをリセット"
                        setOnClickListener {
                            com.nayuta.ime.converter.bert.OnlineLearner
                                .get(applicationContext, 384).reset()
                            refreshOnline()
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
                addView(divider())
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "学習データをエクスポート"
                        setOnClickListener { exportLearnerLauncher.launch("nayuta-online.json") }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
                addView(divider())
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "学習データをインポート"
                        setOnClickListener { importLearnerLauncher.launch(arrayOf("*/*")) }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
            },
        )

        // ---------------- 辞書 ----------------
        content.addView(sectionHeader("辞書"))
        content.addView(
            card {
                userDictCount = label("登録数: ${UserDictionary.get(applicationContext).size} 語")
                addView(userDictCount)
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "ユーザー辞書をすべて削除"
                        setOnClickListener {
                            UserDictionary.get(applicationContext).clear()
                            refreshUserDict()
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
                addView(divider())
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "ユーザー辞書をエクスポート"
                        setOnClickListener { exportDictLauncher.launch("nayuta-user-dict.tsv") }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
                addView(divider())
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "ユーザー辞書をインポート"
                        setOnClickListener { importDictLauncher.launch(arrayOf("*/*")) }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
            },
        )

        // ---------------- アップデート ----------------
        updateSectionHeader = sectionHeader("アップデート")
        content.addView(updateSectionHeader)
        content.addView(
            card {
                updateStatus = caption("")
                addView(updateStatus)

                updateNotes = caption("").apply {
                    visibility = View.GONE
                    setPadding(0, dp(4), 0, dp(8))
                }
                addView(updateNotes)

                updateProgress = LinearProgressIndicator(this@SettingsActivity).apply {
                    visibility = View.GONE
                    trackThickness = dp(4)
                    isIndeterminate = false
                }
                addView(
                    updateProgress,
                    LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { topMargin = dp(4); bottomMargin = dp(8) },
                )

                // 状態に応じて「確認」「更新 / キャンセル / インストール」を入れ替える。
                updateCheckButton = outlinedButton("アップデートを確認") {
                    UpdateManager.checkNow(applicationContext, force = true)
                }
                addView(updateCheckButton, buttonParams())

                updateActionButton = filledButton("アップデート") {
                    onUpdateActionClick()
                }
                addView(updateActionButton, buttonParams())

                updateGithubButton = outlinedButton("GitHub で詳細を見る") {
                    val state = UpdateManager.state()
                    val release = releaseOf(state)
                    if (release != null && UpdateUrls.isAllowedReleasePageUrl(release.htmlUrl)) {
                        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(release.htmlUrl)))
                    }
                }
                addView(updateGithubButton, buttonParams())

                updateRecheckButton = outlinedButton("再確認") {
                    UpdateManager.checkNow(applicationContext, force = true)
                }
                addView(updateRecheckButton, buttonParams())

                addView(divider())
                addView(
                    switchRow(
                        "アップデートを自動確認して通知",
                        NayutaSettings.autoUpdateCheckEnabled,
                    ) { enabled ->
                        NayutaSettings.autoUpdateCheckEnabled = enabled
                        if (enabled &&
                            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
                            PackageManager.PERMISSION_GRANTED
                        ) {
                            notificationPermissionLauncher.launch(
                                Manifest.permission.POST_NOTIFICATIONS,
                            )
                        } else {
                            UpdateScheduler.sync(applicationContext)
                        }
                    },
                )
            },
        )

        // ---------------- その他 ----------------
        content.addView(sectionHeader("その他"))
        content.addView(
            card {
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "テスト入力画面を開く"
                        setOnClickListener {
                            startActivity(Intent(this@SettingsActivity, TestInputActivity::class.java))
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
                addView(divider())
                addView(
                    MaterialButton(
                        this@SettingsActivity,
                        null,
                        com.google.android.material.R.attr.materialButtonOutlinedStyle,
                    ).apply {
                        text = "初回チュートリアルをもう一度見る"
                        setOnClickListener {
                            startActivity(
                                OnboardingActivity.createIntent(
                                    this@SettingsActivity,
                                    replay = true,
                                ),
                            )
                        }
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = dp(8); bottomMargin = dp(8) }
                    },
                )
                addView(divider())
                addView(caption("バージョン ${versionName()}"))
                addView(
                    caption(
                        "入力内容は端末外に送信しません。" +
                            "通信はアップデート確認と更新 APK の取得のみに使います。",
                    ),
                )
            },
        )

        scrollView = ScrollView(this).apply { addView(content) }
        root.addView(scrollView)
        // Android 15 以降は edge-to-edge が強制されるため、システムバーの
        // インセットを自前で避ける（ツールバーがステータスバーに潜らないように）
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(android.view.WindowInsets.Type.systemBars())
            v.setPadding(0, bars.top, 0, bars.bottom)
            insets
        }
        setContentView(root)

        renderUpdate(UpdateManager.state())
        handleUpdateIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleUpdateIntent(intent)
    }

    override fun onStart() {
        super.onStart()
        UpdateManager.addListener(updateListener)
    }

    override fun onStop() {
        UpdateManager.removeListener(updateListener)
        super.onStop()
    }

    /**
     * チュートリアルへ転送すべきか。
     *
     * アップデート通知からの起動（設定を見せたい）と、チュートリアルから
     * 戻ってきた起動（転送ループになる）は除外する。
     */
    private fun shouldLaunchOnboarding(): Boolean {
        val fromUpdateIntent =
            intent?.getBooleanExtra(UpdateNotifier.EXTRA_OPEN_UPDATE, false) == true
        val fromOnboarding =
            intent?.getBooleanExtra(OnboardingActivity.EXTRA_FROM_ONBOARDING, false) == true
        return OnboardingLogic.shouldLaunchOnboarding(
            completed = NayutaSettings.onboardingCompleted,
            isUpdateNotificationIntent = fromUpdateIntent,
            fromOnboarding = fromOnboarding,
        )
    }

    /** 通知タップで起動されたら、アップデート欄までスクロールして再確認する。 */
    private fun handleUpdateIntent(intent: Intent?) {
        if (intent?.getBooleanExtra(UpdateNotifier.EXTRA_OPEN_UPDATE, false) != true) return
        intent.removeExtra(UpdateNotifier.EXTRA_OPEN_UPDATE)
        scrollView.post {
            if (::updateSectionHeader.isInitialized) {
                scrollView.smoothScrollTo(0, (updateSectionHeader.top - dp(8)).coerceAtLeast(0))
            }
        }
        UpdateManager.checkNow(applicationContext, force = true)
    }

    override fun onResume() {
        super.onResume()
        refreshUserDict()
        refreshOnline()
        UpdateScheduler.sync(applicationContext)
        UpdateManager.cleanupIfUpdated(applicationContext)
        renderUpdate(UpdateManager.state())
        // 6 時間のクールダウン付きの自動確認（失敗しても画面は落とさない）。
        if (NayutaSettings.autoUpdateCheckEnabled) {
            UpdateManager.checkNow(applicationContext, force = false)
        }
    }

    private fun refreshOnline() {
        val l = com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, 384)
        var norm = 0.0
        for (v in l.w) norm += v.toDouble() * v
        onlineStatus.text = "学習回数: ${l.updateCount} 回 / 重みの大きさ: %.3f".format(Math.sqrt(norm))
    }

    private fun refreshUserDict() {
        userDictCount.text = "登録数: ${UserDictionary.get(applicationContext).size} 語"
    }

    private fun writeText(uri: Uri, text: String, okMessage: String) {
        try {
            contentResolver.openOutputStream(uri)?.use { os ->
                os.write(text.toByteArray(Charsets.UTF_8))
            } ?: throw java.io.IOException("出力ストリームを開けませんでした")
            toast(okMessage)
        } catch (e: Exception) {
            toast("エクスポートに失敗しました: ${e.message}")
        }
    }

    private fun readText(uri: Uri): String? {
        return try {
            contentResolver.openInputStream(uri)?.use { it.readBytes().toString(Charsets.UTF_8) }
                ?: throw java.io.IOException("入力ストリームを開けませんでした")
        } catch (e: Exception) {
            toast("読み込みに失敗しました: ${e.message}")
            null
        }
    }

    private fun toast(message: String) {
        android.widget.Toast.makeText(this, message, android.widget.Toast.LENGTH_LONG).show()
    }

    // ------------------------------------------------------------------
    // Material 部品
    // ------------------------------------------------------------------

    private fun sectionHeader(text: String): TextView = TextView(this).apply {
        this.text = text
        setTextAppearance(com.google.android.material.R.style.TextAppearance_Material3_TitleSmall)
        setTextColor(MaterialColors.getColor(this, com.google.android.material.R.attr.colorPrimary))
        setPadding(dp(4), dp(20), 0, dp(8))
    }

    private fun card(block: LinearLayout.() -> Unit): MaterialCardView {
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(8))
            block()
        }
        return MaterialCardView(this).apply {
            radius = dp(16).toFloat()
            strokeWidth = dp(1)
            setStrokeColor(
                MaterialColors.getColor(this, com.google.android.material.R.attr.colorOutlineVariant),
            )
            setCardBackgroundColor(
                MaterialColors.getColor(this, com.google.android.material.R.attr.colorSurface),
            )
            elevation = 0f
            addView(column)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(8) }
        }
    }

    private fun label(text: String): TextView = TextView(this).apply {
        this.text = text
        setTextAppearance(com.google.android.material.R.style.TextAppearance_Material3_BodyLarge)
        setTextColor(
            MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurface),
        )
        setPadding(0, dp(16), 0, dp(4))
    }

    private fun caption(text: String): TextView = TextView(this).apply {
        this.text = text
        setTextAppearance(com.google.android.material.R.style.TextAppearance_Material3_BodySmall)
        setTextColor(
            MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant),
        )
        setPadding(0, dp(10), 0, dp(10))
    }

    private fun divider(): MaterialDivider = MaterialDivider(this).apply {
        setDividerColor(
            MaterialColors.getColor(this, com.google.android.material.R.attr.colorOutlineVariant),
        )
        setDividerInsetStart(dp(0))
        setDividerInsetEnd(dp(0))
    }

    /**
     * プルダウン（Material の Exposed Dropdown Menu）。
     * ラベルを上に出し、その下に選択式のフィールドを置く。
     */
    private fun dropdown(
        title: String,
        items: List<String>,
        selected: Int,
        onChange: (Int) -> Unit,
    ): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        addView(label(title))

        val field = MaterialAutoCompleteTextView(this@SettingsActivity).apply {
            inputType = android.text.InputType.TYPE_NULL
            isCursorVisible = false
            setSimpleItems(items.toTypedArray())
            setText(items[selected.coerceIn(0, items.size - 1)], false)
            setOnItemClickListener { _, _, position, _ -> onChange(position) }
            // TYPE_NULL だとタップで自動的に開かないので、フォーカスを外して
            // クリックで開くようにする（欄のどこを押しても開く）
            isFocusable = false
            isClickable = true
            setOnClickListener { showDropDown() }
        }
        val wrap = TextInputLayout(
            this@SettingsActivity,
            null,
            com.google.android.material.R.attr.textInputOutlinedExposedDropdownMenuStyle,
        ).apply {
            setEndIconMode(TextInputLayout.END_ICON_DROPDOWN_MENU)
            addView(field)
            setOnClickListener { field.showDropDown() }
        }
        addView(
            wrap,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(12) },
        )
    }

    private fun switchRow(text: String, checked: Boolean, onChange: (Boolean) -> Unit): LinearLayout =
        LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(56)
            addView(
                TextView(this@SettingsActivity).apply {
                    this.text = text
                    setTextAppearance(
                        com.google.android.material.R.style.TextAppearance_Material3_BodyLarge,
                    )
                    setTextColor(
                        MaterialColors.getColor(
                            this,
                            com.google.android.material.R.attr.colorOnSurface,
                        ),
                    )
                },
                LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
            )
            addView(
                MaterialSwitch(this@SettingsActivity).apply {
                    isChecked = checked
                    setOnCheckedChangeListener { _, on -> onChange(on) }
                },
            )
        }

    // ------------------------------------------------------------------
    // アップデート
    // ------------------------------------------------------------------

    private fun onUpdateActionClick() {
        when (val state = UpdateManager.state()) {
            is UpdateManager.UpdateState.Available -> beginDownload(state.release)
            is UpdateManager.UpdateState.Error -> state.release?.let { beginDownload(it) }
            is UpdateManager.UpdateState.Downloading -> UpdateManager.cancelDownload()
            is UpdateManager.UpdateState.ReadyToInstall -> openInstallScreen(state)
            else -> Unit
        }
    }

    private fun beginDownload(release: ReleaseInfo) {
        if (!ensureInstallPermission(PendingUpdateAction.DOWNLOAD, release)) return
        UpdateManager.startDownload(applicationContext, release)
    }

    private fun openInstallScreen(state: UpdateManager.UpdateState.ReadyToInstall) {
        if (!ensureInstallPermission(PendingUpdateAction.INSTALL, state.release)) return
        launchInstall(state)
    }

    private fun launchInstall(state: UpdateManager.UpdateState.ReadyToInstall) {
        try {
            ApkInstaller.launchInstall(this, state.apkFile)
        } catch (e: Exception) {
            toast("インストール画面を開けませんでした: ${e.message}")
        }
    }

    /**
     * 提供元不明アプリの許可を確認し、未許可なら理由を出して許可画面へ送る。
     * 戻ったときの続きは [unknownSourcesLauncher] が行う。
     */
    private fun ensureInstallPermission(
        action: PendingUpdateAction,
        release: ReleaseInfo?,
    ): Boolean {
        if (ApkInstaller.canRequestPackageInstalls(this)) return true
        pendingAction = action
        pendingRelease = release
        MaterialAlertDialogBuilder(this)
            .setTitle("提供元不明のアプリの許可")
            .setMessage(
                "ダウンロードした更新 APK をインストールするには、Nayuta に" +
                    "「提供元不明のアプリ」のインストールを許可する必要があります。",
            )
            .setPositiveButton("許可画面を開く") { _, _ ->
                unknownSourcesLauncher.launch(ApkInstaller.buildUnknownSourcesIntent(this))
            }
            .setNegativeButton("キャンセル", null)
            .show()
        return false
    }

    private fun renderUpdate(state: UpdateManager.UpdateState) {
        val currentVersion = versionName()
        val release = releaseOf(state)

        val status = StringBuilder("現在のバージョン: $currentVersion")
        when (state) {
            is UpdateManager.UpdateState.Idle -> {
                val last = state.lastCheckedMs.takeIf { it > 0 }
                    ?: NayutaSettings.lastUpdateCheckMs.takeIf { it > 0 }
                status.append("\n").append(
                    if (last != null) "最終確認: ${formatDateTime(last)}" else "最終確認: 未確認",
                )
            }

            is UpdateManager.UpdateState.Checking ->
                status.append("\n最新バージョンを確認しています…")

            is UpdateManager.UpdateState.UpToDate ->
                status.append("\n最新バージョンです")

            is UpdateManager.UpdateState.Available -> {
                status.append("\n新バージョン ${state.release.tagName} があります")
                if (state.release.apkSizeBytes > 0) {
                    status.append("（${formatBytes(state.release.apkSizeBytes)}）")
                }
            }

            is UpdateManager.UpdateState.Downloading -> {
                status.append("\nダウンロード中: ").append(formatBytes(state.downloadedBytes))
                if (state.totalBytes > 0) {
                    status.append(" / ").append(formatBytes(state.totalBytes))
                }
            }

            is UpdateManager.UpdateState.Verifying ->
                status.append("\nダウンロードした APK を検証しています…")

            is UpdateManager.UpdateState.ReadyToInstall ->
                status.append("\n${state.release.tagName} の準備ができました")

            is UpdateManager.UpdateState.Error ->
                status.append("\nエラー: ").append(state.message)
        }
        updateStatus.text = status.toString()

        val notes = release?.notes?.trim().orEmpty()
        if (notes.isNotEmpty()) {
            updateNotes.text = "リリースノート:\n$notes"
            updateNotes.visibility = View.VISIBLE
        } else {
            updateNotes.visibility = View.GONE
        }

        when (state) {
            is UpdateManager.UpdateState.Checking, is UpdateManager.UpdateState.Verifying -> {
                updateProgress.visibility = View.VISIBLE
                updateProgress.isIndeterminate = true
            }

            is UpdateManager.UpdateState.Downloading -> {
                updateProgress.visibility = View.VISIBLE
                if (state.totalBytes > 0) {
                    updateProgress.isIndeterminate = false
                    val percent = (state.downloadedBytes * 100 / state.totalBytes)
                        .coerceIn(0L, 100L)
                    updateProgress.setProgressCompat(percent.toInt(), true)
                } else {
                    updateProgress.isIndeterminate = true
                }
            }

            else -> updateProgress.visibility = View.GONE
        }

        val showCheck = state is UpdateManager.UpdateState.Idle ||
            state is UpdateManager.UpdateState.UpToDate ||
            (state is UpdateManager.UpdateState.Error && state.release == null)
        updateCheckButton.visibility = if (showCheck) View.VISIBLE else View.GONE

        when (state) {
            is UpdateManager.UpdateState.Available -> {
                updateActionButton.text = "${state.release.tagName} にアップデート"
                updateActionButton.visibility = View.VISIBLE
            }

            is UpdateManager.UpdateState.Error -> {
                updateActionButton.text = state.release?.let { "${it.tagName} にアップデート" }
                    ?: "アップデート"
                updateActionButton.visibility =
                    if (state.release != null) View.VISIBLE else View.GONE
            }

            is UpdateManager.UpdateState.Downloading -> {
                updateActionButton.text = "ダウンロードをキャンセル"
                updateActionButton.visibility = View.VISIBLE
            }

            is UpdateManager.UpdateState.ReadyToInstall -> {
                updateActionButton.text = "インストール画面を開く"
                updateActionButton.visibility = View.VISIBLE
            }

            else -> updateActionButton.visibility = View.GONE
        }

        val showGithub = release != null && UpdateUrls.isAllowedReleasePageUrl(release.htmlUrl)
        updateGithubButton.visibility = if (showGithub) View.VISIBLE else View.GONE
        val showRecheck = state is UpdateManager.UpdateState.Available ||
            (state is UpdateManager.UpdateState.Error && state.release != null)
        updateRecheckButton.visibility = if (showRecheck) View.VISIBLE else View.GONE
    }

    private fun releaseOf(state: UpdateManager.UpdateState): ReleaseInfo? = when (state) {
        is UpdateManager.UpdateState.Available -> state.release
        is UpdateManager.UpdateState.Downloading -> state.release
        is UpdateManager.UpdateState.Verifying -> state.release
        is UpdateManager.UpdateState.ReadyToInstall -> state.release
        is UpdateManager.UpdateState.Error -> state.release
        else -> null
    }

    private fun formatBytes(bytes: Long): String =
        if (bytes <= 0) "不明" else "%.1f MB".format(bytes / (1024.0 * 1024.0))

    private fun formatDateTime(epochMs: Long): String =
        SimpleDateFormat("yyyy/MM/dd HH:mm", Locale.JAPAN).format(Date(epochMs))

    private fun filledButton(text: String, onClick: () -> Unit): MaterialButton =
        MaterialButton(this).apply {
            this.text = text
            setOnClickListener { onClick() }
        }

    private fun outlinedButton(text: String, onClick: () -> Unit): MaterialButton =
        MaterialButton(
            this,
            null,
            com.google.android.material.R.attr.materialButtonOutlinedStyle,
        ).apply {
            this.text = text
            setOnClickListener { onClick() }
        }

    private fun buttonParams(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(8); bottomMargin = dp(8) }

    private fun versionName(): String = try {
        packageManager.getPackageInfo(packageName, 0).versionName ?: "-"
    } catch (e: Exception) {
        "-"
    }
}
