package com.nayuta.ime

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.content.res.AppCompatResources
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.color.MaterialColors
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.nayuta.ime.converter.dict.UserDictEntry
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.onboarding.OnboardingActivity
import com.nayuta.ime.onboarding.OnboardingLogic
import com.nayuta.ime.settings.SettingsNavigation
import com.nayuta.ime.settings.SettingsScreen
import com.nayuta.ime.settings.SettingsUiFactory
import com.nayuta.ime.update.ReleaseInfo
import com.nayuta.ime.update.UpdateDecision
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
 * 以前は 26 項目を 1 画面に縦積みしていたが、マテリアルの推奨に合わせて
 * 「トップ（[SettingsScreen.HOME]）→ 6 カテゴリの詳細画面」の 2 階層へ再編した。
 *
 * - トップ: 条件付きアップデートバナー + 6 つのカテゴリ行（現在値のサマリ付き）
 * - 詳細: カテゴリごとの 1〜2 カード
 * - 画面遷移は [SettingsNavigation] の対応表だけを参照する
 * - View は画面ごとに作り直すため、表示していない画面の参照は必ず null に戻す
 *   （古い画面の View を触って落ちないようにするため）
 */
class SettingsActivity : AppCompatActivity() {

    // ---- 画面の骨組み ----
    private lateinit var toolbar: MaterialToolbar
    private lateinit var scrollView: ScrollView
    private lateinit var contentColumn: LinearLayout
    private lateinit var ui: SettingsUiFactory
    private lateinit var backCallback: OnBackPressedCallback

    /** 現在表示中の画面。 */
    private var currentScreen: SettingsScreen = SettingsScreen.HOME

    // ---- 画面ごとの View 参照（表示していない画面のものは null） ----
    private var userDictCount: TextView? = null
    private var onlineStatus: TextView? = null
    private var updateStatus: TextView? = null
    private var updateNotes: TextView? = null
    private var updateCheckButton: MaterialButton? = null
    private var updateReleasesButton: MaterialButton? = null
    private var homeUpdateBanner: MaterialCardView? = null
    private var homeUpdateBannerText: TextView? = null

    /** トップ画面のカテゴリ行のサマリ（画面 → サマリ表示）。 */
    private val homeSummaries = mutableMapOf<SettingsScreen, TextView>()

    private val density get() = resources.displayMetrics.density

    /** 状態が変わったら表示中の画面を描き直す（トップならバナーとサマリ）。 */
    private val updateListener: (UpdateManager.UpdateState) -> Unit = { state ->
        renderUpdate(state)
    }

    /** Android 13+ の通知権限。拒否されても設定画面からは確認できる。 */
    private val notificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            UpdateScheduler.sync(applicationContext)
            if (!granted) {
                toast("通知権限がオフのため、アップデート通知は表示されません")
            }
        }

    /** 端末内学習データ（重み w）をユーザー指定の場所へ JSON で書き出す。 */
    private val exportLearnerLauncher =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
            if (uri == null) return@registerForActivityResult
            val l = com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, HIDDEN)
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
        registerForActivityResult(
            ActivityResultContracts.CreateDocument("text/tab-separated-values"),
        ) { uri ->
            if (uri == null) return@registerForActivityResult
            val ud = UserDictionary.get(applicationContext)
            writeText(uri, ud.exportTsv(), "ユーザー辞書をエクスポートしました（${ud.size} 語）")
        }

    /** エクスポートした学習データ（JSON）を選んで読み込み、反映する。 */
    private val importLearnerLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri == null) return@registerForActivityResult
            val text = readText(uri) ?: return@registerForActivityResult
            val l = com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, HIDDEN)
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

        ui = SettingsUiFactory(this)

        // 通知ディープリンク > 回転復元 > 既定（トップ）の優先順で初期画面を決める。
        currentScreen = SettingsNavigation.initialScreen(
            openUpdateIntent = isUpdateNotificationIntent(intent),
            savedScreenName = savedInstanceState?.getString(SettingsNavigation.STATE_SCREEN),
        )

        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        toolbar = MaterialToolbar(this)
        root.addView(
            toolbar,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(64)),
        )

        contentColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(8), dp(16), dp(24))
        }
        scrollView = ScrollView(this).apply { addView(contentColumn) }
        root.addView(scrollView)

        // Android 15 以降は edge-to-edge が強制されるため、システムバーの
        // インセットを自前で避ける（ツールバーがステータスバーに潜らないように）
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars())
            v.setPadding(0, bars.top, 0, bars.bottom)
            insets
        }
        setContentView(root)

        // 戻る操作: サブ画面ならトップへ、トップなら通常どおり終了する。
        backCallback = object : OnBackPressedCallback(false) {
            override fun handleOnBackPressed() {
                navigateTo(SettingsScreen.HOME)
            }
        }
        onBackPressedDispatcher.addCallback(this, backCallback)

        renderScreen()
        handleUpdateIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleUpdateIntent(intent)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(SettingsNavigation.STATE_SCREEN, currentScreen.name)
    }

    override fun onStart() {
        super.onStart()
        UpdateManager.addListener(updateListener)
    }

    override fun onStop() {
        UpdateManager.removeListener(updateListener)
        super.onStop()
    }

    override fun onResume() {
        super.onResume()
        refreshUserDict()
        refreshOnline()
        UpdateScheduler.sync(applicationContext)
        renderUpdate(UpdateManager.state())
        // トップ画面に戻ったとき・復帰したときにサマリを最新化する。
        refreshHome()
        // 6 時間のクールダウン付きの確認（失敗しても画面は落とさない）。
        if (NayutaSettings.autoUpdateCheckEnabled) {
            UpdateManager.checkNow(applicationContext, force = false)
        }
    }

    // ------------------------------------------------------------------
    // 画面遷移
    // ------------------------------------------------------------------

    /** 指定の画面へ移動し、中身を作り直す。 */
    private fun navigateTo(screen: SettingsScreen) {
        currentScreen = screen
        renderScreen()
    }

    /** 現在の [currentScreen] に合わせてツールバーと本文を組み立て直す。 */
    private fun renderScreen() {
        clearViewReferences()
        renderToolbar()
        contentColumn.removeAllViews()
        when (currentScreen) {
            SettingsScreen.HOME -> buildHome()
            SettingsScreen.CONVERSION -> buildConversion()
            SettingsScreen.KEYBOARD -> buildKeyboard()
            SettingsScreen.ALPHABET -> buildAlphabet()
            SettingsScreen.DATA -> buildData()
            SettingsScreen.UPDATE -> buildUpdate()
            SettingsScreen.ABOUT -> buildAbout()
        }
        scrollView.scrollTo(0, 0)
        backCallback.isEnabled = SettingsNavigation.parentOf(currentScreen) != null
    }

    /**
     * 前の画面の View 参照をすべて捨てる。
     * `lateinit` の未初期化や、破棄済み View への書き込みで落ちないようにする。
     */
    private fun clearViewReferences() {
        userDictCount = null
        onlineStatus = null
        updateStatus = null
        updateNotes = null
        updateCheckButton = null
        updateReleasesButton = null
        homeUpdateBanner = null
        homeUpdateBannerText = null
        homeSummaries.clear()
    }

    /**
     * ツールバーを現在の画面に合わせる。
     * トップは戻る矢印なし、サブ画面は戻る矢印（タップでトップへ）付き。
     */
    private fun renderToolbar() {
        toolbar.title = SettingsNavigation.titleOf(currentScreen)
        if (SettingsNavigation.parentOf(currentScreen) == null) {
            toolbar.navigationIcon = null
            toolbar.setNavigationOnClickListener(null)
            return
        }
        val icon = AppCompatResources.getDrawable(
            this,
            androidx.appcompat.R.drawable.abc_ic_ab_back_material,
        )
        icon?.setTint(
            MaterialColors.getColor(
                this,
                com.google.android.material.R.attr.colorOnSurface,
                DEFAULT_ON_SURFACE,
            ),
        )
        toolbar.navigationIcon = icon
        toolbar.setNavigationOnClickListener { navigateTo(SettingsScreen.HOME) }
    }

    // ------------------------------------------------------------------
    // トップ画面
    // ------------------------------------------------------------------

    private fun buildHome() {
        // 1. 条件付きのアップデート案内バナー（最上部）。
        val bannerText = TextView(this).apply {
            setTextAppearance(com.google.android.material.R.style.TextAppearance_Material3_BodyLarge)
            setTextColor(
                MaterialColors.getColor(
                    this@SettingsActivity,
                    com.google.android.material.R.attr.colorOnPrimaryContainer,
                    DEFAULT_ON_PRIMARY_CONTAINER,
                ),
            )
        }
        val bannerColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(14))
            addView(bannerText)
        }
        val banner = MaterialCardView(this).apply {
            radius = dp(16).toFloat()
            elevation = 0f
            setCardBackgroundColor(
                MaterialColors.getColor(
                    this@SettingsActivity,
                    com.google.android.material.R.attr.colorPrimaryContainer,
                    DEFAULT_PRIMARY_CONTAINER,
                ),
            )
            isClickable = true
            isFocusable = true
            addView(bannerColumn)
            setOnClickListener { navigateTo(SettingsScreen.UPDATE) }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(8); bottomMargin = dp(8) }
        }
        contentColumn.addView(banner)
        homeUpdateBanner = banner
        homeUpdateBannerText = bannerText

        // 2. 入力設定カード（4 カテゴリ）。
        contentColumn.addView(ui.sectionHeader("入力設定"))
        contentColumn.addView(
            ui.card {
                addCategoryRow(SettingsScreen.CONVERSION)
                addView(ui.divider())
                addCategoryRow(SettingsScreen.KEYBOARD)
                addView(ui.divider())
                addCategoryRow(SettingsScreen.ALPHABET)
                addView(ui.divider())
                addCategoryRow(SettingsScreen.DATA)
            },
        )

        // 3. 管理・その他カード（2 カテゴリ）。
        contentColumn.addView(ui.sectionHeader("管理・その他"))
        contentColumn.addView(
            ui.card {
                addCategoryRow(SettingsScreen.UPDATE)
                addView(ui.divider())
                addCategoryRow(SettingsScreen.ABOUT)
            },
        )

        refreshHome()
    }

    /** トップ画面のカテゴリ行を 1 つ足し、サマリの参照を覚えておく。 */
    private fun LinearLayout.addCategoryRow(screen: SettingsScreen) {
        val (row, summaryView) = ui.categoryRow(
            title = SettingsNavigation.titleOf(screen),
            summary = summaryFor(screen),
            onClick = { navigateTo(screen) },
        )
        homeSummaries[screen] = summaryView
        addView(row)
    }

    /**
     * トップ画面のサマリとアップデートバナーを最新の設定値で描き直す。
     * トップを表示していないときは何もしない。
     */
    private fun refreshHome() {
        if (currentScreen != SettingsScreen.HOME) return
        val state = UpdateManager.state()
        val bannerText = SettingsNavigation.updateBannerText(state)
        homeUpdateBanner?.visibility = if (bannerText != null) View.VISIBLE else View.GONE
        if (bannerText != null) homeUpdateBannerText?.text = bannerText
        for ((screen, view) in homeSummaries) {
            view.text = summaryFor(screen)
        }
    }

    /** カテゴリ 1 行ぶんのサマリ文（現在値）。 */
    private fun summaryFor(screen: SettingsScreen): String {
        val version = versionName()
        return when (screen) {
            SettingsScreen.HOME -> ""

            SettingsScreen.CONVERSION -> SettingsNavigation.conversionSummary(
                liveDelayMs = NayutaSettings.liveDelayMs,
                surfaceRerank = NayutaSettings.surfaceRerankEnabled,
            )

            SettingsScreen.KEYBOARD -> SettingsNavigation.keyboardSummary(
                keyHeightIndex = NayutaSettings.keyHeightIndex,
                flickSensitivityIndex = NayutaSettings.flickSensitivityIndex,
                themeMode = NayutaSettings.themeMode,
            )

            SettingsScreen.ALPHABET -> SettingsNavigation.alphabetSummary(
                alphabetLayoutMode = NayutaSettings.alphabetLayoutMode,
                englishPrediction = NayutaSettings.englishPredictionEnabled,
            )

            SettingsScreen.DATA -> SettingsNavigation.dataSummary(
                userDictSize = UserDictionary.get(applicationContext).size,
                learnerUpdates = learnerUpdates(),
            )

            SettingsScreen.UPDATE -> SettingsNavigation.updateSummary(
                versionName = version,
                state = UpdateManager.state(),
            )

            SettingsScreen.ABOUT -> SettingsNavigation.aboutSummary(version)
        }
    }

    /** 端末内学習の更新回数（読めなければ 0）。 */
    private fun learnerUpdates(): Int = try {
        com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, HIDDEN).updateCount
    } catch (e: Exception) {
        0
    }

    // ------------------------------------------------------------------
    // 変換・AI
    // ------------------------------------------------------------------

    private fun buildConversion() {
        contentColumn.addView(ui.sectionHeader("変換"))
        contentColumn.addView(
            ui.card {
                addView(
                    ui.dropdown(
                        "ライブ変換（入力が止まってから変換するまで）",
                        listOf("オフ", "300ms", "500ms", "800ms", "1秒"),
                        NayutaSettings.LIVE_DELAY_OPTIONS
                            .indexOf(NayutaSettings.liveDelayMs).coerceAtLeast(0),
                    ) { i -> NayutaSettings.liveDelayMs = NayutaSettings.LIVE_DELAY_OPTIONS[i] },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow("カタカナ語を英語に変換", NayutaSettings.englishEnabled) { on ->
                        NayutaSettings.englishEnabled = on
                    },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "表記文 AI 補正（2 段目 Refiner）",
                        NayutaSettings.surfaceRerankEnabled,
                    ) { on -> NayutaSettings.surfaceRerankEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "変換時に曖昧な語へ自動でフォーカス",
                        NayutaSettings.ambiguousFocusBetaEnabled,
                    ) { on -> NayutaSettings.ambiguousFocusBetaEnabled = on },
                )
            },
        )
    }

    // ------------------------------------------------------------------
    // キーボード・見た目
    // ------------------------------------------------------------------

    private fun buildKeyboard() {
        contentColumn.addView(ui.sectionHeader("キーボード"))
        contentColumn.addView(
            ui.card {
                addView(
                    ui.dropdown(
                        "キーの高さ",
                        listOf("小", "中", "大"),
                        NayutaSettings.keyHeightIndex,
                    ) { i -> NayutaSettings.keyHeightIndex = i },
                )
                addView(ui.divider())
                addView(
                    ui.dropdown(
                        "フリックのヒント（キー上の小さい文字）",
                        listOf("標準", "小さめ", "非表示"),
                        NayutaSettings.flickHintMode,
                    ) { i -> NayutaSettings.flickHintMode = i },
                )
                addView(ui.divider())
                addView(
                    ui.dropdown(
                        "フリック感度",
                        listOf("とても低い（誤爆しにくい）", "低い", "標準", "高い", "とても高い（軽く反応）"),
                        NayutaSettings.flickSensitivityIndex,
                    ) { i -> NayutaSettings.flickSensitivityIndex = i },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow("振動フィードバック", NayutaSettings.vibrate) { on ->
                        NayutaSettings.vibrate = on
                    },
                )
                addView(ui.divider())
                addView(
                    ui.dropdown(
                        "外観",
                        listOf("システム", "ライト", "ダーク"),
                        NayutaSettings.themeMode,
                    ) { i -> NayutaSettings.themeMode = i },
                )
            },
        )
    }

    // ------------------------------------------------------------------
    // 英字入力
    // ------------------------------------------------------------------

    private fun buildAlphabet() {
        // 配列と表示に関わるもの。
        contentColumn.addView(ui.sectionHeader("レイアウト"))
        contentColumn.addView(
            ui.card {
                addView(
                    ui.dropdown(
                        "英字キーボードの配列",
                        NayutaSettings.ALPHABET_LAYOUT_LABELS,
                        NayutaSettings.alphabetLayoutIndex(NayutaSettings.alphabetLayoutMode),
                    ) { i ->
                        NayutaSettings.alphabetLayoutMode = NayutaSettings.alphabetLayoutModeOf(i)
                    },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow("英字の上に数字行を出す", NayutaSettings.numberRowEnabled) { on ->
                        NayutaSettings.numberRowEnabled = on
                    },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "英字の上部クイックバーを表示",
                        NayutaSettings.alphabetToolbarEnabled,
                    ) { on -> NayutaSettings.alphabetToolbarEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "入力欄に応じて英字・数字へ自動切替",
                        NayutaSettings.autoSwitchInputTypeEnabled,
                    ) { on -> NayutaSettings.autoSwitchInputTypeEnabled = on },
                )
            },
        )

        // 入力補助とジェスチャー。
        contentColumn.addView(ui.sectionHeader("入力補助・ジェスチャー"))
        contentColumn.addView(
            ui.card {
                addView(
                    ui.switchRow(
                        "文頭を自動で大文字にする",
                        NayutaSettings.autoCapitalizeEnabled,
                    ) { on -> NayutaSettings.autoCapitalizeEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "スペース 2 回でピリオドを入力",
                        NayutaSettings.doubleSpacePeriodEnabled,
                    ) { on -> NayutaSettings.doubleSpacePeriodEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "スペースバーのスワイプでカーソル移動",
                        NayutaSettings.spaceSwipeCursorEnabled,
                    ) { on -> NayutaSettings.spaceSwipeCursorEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "削除キーの左スワイプで単語削除",
                        NayutaSettings.deleteSwipeWordEnabled,
                    ) { on -> NayutaSettings.deleteSwipeWordEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "英単語の予測候補を表示",
                        NayutaSettings.englishPredictionEnabled,
                    ) { on -> NayutaSettings.englishPredictionEnabled = on },
                )
            },
        )
    }

    // ------------------------------------------------------------------
    // 辞書・学習データ
    // ------------------------------------------------------------------

    private fun buildData() {
        contentColumn.addView(ui.sectionHeader("ユーザー辞書"))
        contentColumn.addView(
            ui.card {
                userDictCount = ui.label("登録数: ${UserDictionary.get(applicationContext).size} 語")
                addView(userDictCount)
                addView(
                    ui.switchRow(
                        "訂正した語を自動で辞書に登録",
                        NayutaSettings.userDictAutoLearnEnabled,
                    ) { on -> NayutaSettings.userDictAutoLearnEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "登録した語を候補の先頭に固定",
                        NayutaSettings.userDictPreferTopEnabled,
                    ) { on -> NayutaSettings.userDictPreferTopEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("登録した語を一覧・編集") {
                        showUserDictionaryEditor()
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("ユーザー辞書をエクスポート") {
                        exportDictLauncher.launch("nayuta-user-dict.tsv")
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("ユーザー辞書をインポート") {
                        importDictLauncher.launch(arrayOf("*/*"))
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("ユーザー辞書をすべて削除") {
                        confirmUserDictClear()
                    },
                    ui.buttonParams(),
                )
            },
        )

        contentColumn.addView(ui.sectionHeader("端末内学習（パーソナライズ）"))
        contentColumn.addView(
            ui.card {
                onlineStatus = ui.caption("")
                addView(onlineStatus)
                addView(
                    ui.switchRow(
                        "変換結果の自動パーソナライズ",
                        NayutaSettings.onlineLearningEnabled,
                    ) { on -> NayutaSettings.onlineLearningEnabled = on },
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("学習データをエクスポート") {
                        exportLearnerLauncher.launch("nayuta-online.json")
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("学習データをインポート") {
                        importLearnerLauncher.launch(arrayOf("*/*"))
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("学習した重みをリセット") {
                        confirmLearnerReset()
                    },
                    ui.buttonParams(),
                )
            },
        )

        refreshUserDict()
        refreshOnline()
    }

    /**
     * 登録済みの語を一覧し、品詞の変更と 1 件ずつの削除を行えるダイアログ（#37）。
     *
     * 全削除しか手段が無かったため、誤って自動登録された語を選んで消せるようにする。
     */
    private fun showUserDictionaryEditor() {
        val ud = UserDictionary.get(applicationContext)
        if (ud.size == 0) {
            toast("登録した語はありません")
            return
        }
        val rows = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        for (entry in ud.allEntries()) {
            rows.addView(userDictRow(ud, rows, entry))
        }
        val scroll = ScrollView(this).apply { addView(rows) }
        MaterialAlertDialogBuilder(this)
            .setTitle("登録した語")
            .setView(scroll)
            .setPositiveButton("閉じる", null)
            .show()
    }

    /**
     * 一覧の 1 行。`読み → 表記` と、品詞ボタン（押すたびに次の品詞へ）と削除ボタンを並べる。
     */
    private fun userDictRow(
        ud: UserDictionary,
        rows: LinearLayout,
        initial: UserDictEntry,
    ): LinearLayout {
        var entry = initial
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
        }
        row.addView(
            ui.label("${entry.reading} → ${entry.surface}"),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        val posButton = ui.outlinedButton(entry.pos.label) {}
        posButton.setOnClickListener {
            entry = entry.copy(pos = entry.pos.next())
            ud.setPos(entry.reading, entry.surface, entry.pos)
            posButton.text = entry.pos.label
        }
        row.addView(posButton)
        val deleteButton = ui.outlinedButton("削除") {
            ud.remove(entry.reading, entry.surface)
            rows.removeView(row)
            refreshUserDict()
        }
        row.addView(deleteButton)
        return row
    }

    /** ユーザー辞書の全削除は取り消せないので、必ず確認してから実行する。 */
    private fun confirmUserDictClear() {
        MaterialAlertDialogBuilder(this)
            .setTitle("ユーザー辞書をすべて削除")
            .setMessage("登録したユーザー辞書の項目をすべて削除します。この操作は取り消せません。")
            .setPositiveButton("削除") { _, _ ->
                UserDictionary.get(applicationContext).clear()
                refreshUserDict()
                toast("ユーザー辞書をすべて削除しました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    /** 学習した重みのリセットも取り消せないので確認する。 */
    private fun confirmLearnerReset() {
        MaterialAlertDialogBuilder(this)
            .setTitle("学習した重みをリセット")
            .setMessage("端末内で学習した重みを初期状態に戻します。この操作は取り消せません。")
            .setPositiveButton("リセット") { _, _ ->
                com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, HIDDEN).reset()
                refreshOnline()
                toast("学習した重みをリセットしました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    // ------------------------------------------------------------------
    // アップデート
    // ------------------------------------------------------------------

    private fun buildUpdate() {
        contentColumn.addView(ui.sectionHeader("アップデート"))
        contentColumn.addView(
            ui.card {
                val status = ui.caption("")
                updateStatus = status
                addView(status)

                val notes = ui.caption("").apply {
                    visibility = View.GONE
                    setPadding(0, dp(4), 0, dp(8))
                }
                updateNotes = notes
                addView(notes)

                val checkButton = ui.outlinedButton("アップデートを確認") {
                    UpdateManager.checkNow(applicationContext, force = true)
                }
                updateCheckButton = checkButton
                addView(checkButton, ui.buttonParams())

                // 更新版はブラウザで Releases を開いて入手してもらう。
                // アプリは APK の取得・インストール起動をしない（docs/in-app-update.md）。
                val releasesButton = ui.filledButton("GitHub Releases を開く") {
                    openReleasePage()
                }
                updateReleasesButton = releasesButton
                addView(releasesButton, ui.buttonParams())

                addView(ui.divider())
                addView(
                    ui.switchRow(
                        "アップデートを自動確認して通知",
                        NayutaSettings.autoUpdateCheckEnabled,
                    ) { enabled -> onAutoUpdateCheckChanged(enabled) },
                )
                addView(
                    ui.caption(
                        "更新版は Releases ページからダウンロードし、画面の案内に従って" +
                            "インストールしてください。",
                    ),
                )
            },
        )
        renderUpdateSection(UpdateManager.state())
    }

    /** 自動確認の切り替え。オンにするときは Android 13+ の通知権限も確認する。 */
    private fun onAutoUpdateCheckChanged(enabled: Boolean) {
        NayutaSettings.autoUpdateCheckEnabled = enabled
        if (enabled &&
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            UpdateScheduler.sync(applicationContext)
        }
    }

    /** リリースページ（GitHub）を外部ブラウザで開く。許可された URL のみ。 */
    private fun openReleasePage() {
        val url = releaseOf(UpdateManager.state())
            ?.htmlUrl
            ?.takeIf { UpdateUrls.isAllowedReleasePageUrl(it) }
            ?: UpdateUrls.RELEASES_PAGE_URL
        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
    }

    // ------------------------------------------------------------------
    // アプリ情報・ツール
    // ------------------------------------------------------------------

    private fun buildAbout() {
        contentColumn.addView(ui.sectionHeader("ツール・情報"))
        contentColumn.addView(
            ui.card {
                addView(
                    ui.outlinedButton("テスト入力画面を開く") {
                        startActivity(Intent(this@SettingsActivity, TestInputActivity::class.java))
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(
                    ui.outlinedButton("初回チュートリアルをもう一度見る") {
                        startActivity(
                            OnboardingActivity.createIntent(this@SettingsActivity, replay = true),
                        )
                    },
                    ui.buttonParams(),
                )
                addView(ui.divider())
                addView(ui.caption("バージョン ${versionName()}"))
                addView(
                    ui.caption(
                        "入力内容は端末外に送信しません。通信はアップデートの確認" +
                            "（GitHub Releases の問い合わせ）だけに使います。",
                    ),
                )
            },
        )
    }

    // ------------------------------------------------------------------
    // 状態の反映
    // ------------------------------------------------------------------

    /**
     * チュートリアルへ転送すべきか。
     *
     * アップデート通知からの起動（設定を見せたい）と、チュートリアルから
     * 戻ってきた起動（転送ループになる）は除外する。
     */
    private fun shouldLaunchOnboarding(): Boolean {
        val fromOnboarding =
            intent?.getBooleanExtra(OnboardingActivity.EXTRA_FROM_ONBOARDING, false) == true
        return OnboardingLogic.shouldLaunchOnboarding(
            completed = NayutaSettings.onboardingCompleted,
            isUpdateNotificationIntent = isUpdateNotificationIntent(intent),
            fromOnboarding = fromOnboarding,
        )
    }

    /** アップデート通知からの起動か。 */
    private fun isUpdateNotificationIntent(intent: Intent?): Boolean =
        intent?.getBooleanExtra(UpdateNotifier.EXTRA_OPEN_UPDATE, false) == true

    /** 通知タップで起動されたら、アップデート画面を開いて再確認する。 */
    private fun handleUpdateIntent(intent: Intent?) {
        if (!isUpdateNotificationIntent(intent)) return
        intent?.removeExtra(UpdateNotifier.EXTRA_OPEN_UPDATE)
        if (currentScreen != SettingsScreen.UPDATE) {
            navigateTo(SettingsScreen.UPDATE)
        }
        UpdateManager.checkNow(applicationContext, force = true)
    }

    /** 学習ステータス（学習回数と重みの大きさ）を表示中の画面に反映する。 */
    private fun refreshOnline() {
        val view = onlineStatus ?: return
        val l = com.nayuta.ime.converter.bert.OnlineLearner.get(applicationContext, HIDDEN)
        var norm = 0.0
        for (v in l.w) norm += v.toDouble() * v
        view.text = "学習回数: ${l.updateCount} 回 / 重みの大きさ: %.3f".format(Math.sqrt(norm))
    }

    /** ユーザー辞書の登録数を表示中の画面に反映する。 */
    private fun refreshUserDict() {
        val view = userDictCount ?: return
        view.text = "登録数: ${UserDictionary.get(applicationContext).size} 語"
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

    /**
     * 状態が変わったときの描き直し。
     * アップデート画面なら詳細欄、それ以外（トップ）はバナーとサマリを更新する。
     */
    private fun renderUpdate(state: UpdateManager.UpdateState) {
        if (currentScreen == SettingsScreen.UPDATE) {
            renderUpdateSection(state)
        } else {
            refreshHome()
        }
    }

    /** アップデート画面の状態表示・リリースノート・ボタンを更新する。 */
    private fun renderUpdateSection(state: UpdateManager.UpdateState) {
        val status = updateStatus ?: return
        val notesView = updateNotes ?: return
        val checkButton = updateCheckButton ?: return
        val releasesButton = updateReleasesButton ?: return

        val currentVersion = versionName()
        val release = releaseOf(state)

        val text = StringBuilder("現在のバージョン: $currentVersion")
        when (state) {
            is UpdateManager.UpdateState.Idle -> {
                val last = state.lastCheckedMs.takeIf { it > 0 }
                    ?: NayutaSettings.lastUpdateCheckMs.takeIf { it > 0 }
                text.append("\n").append(
                    if (last != null) "最終確認: ${formatDateTime(last)}" else "最終確認: 未確認",
                )
            }

            is UpdateManager.UpdateState.Checking ->
                text.append("\n最新バージョンを確認しています…")

            is UpdateManager.UpdateState.UpToDate ->
                text.append("\n最新バージョンです")

            is UpdateManager.UpdateState.Available -> {
                // バージョン番号が同じで APK だけ差し替わった再ビルドは、そう書く
                // （「新バージョン 0.2.18」だと今の版と同じに見えて混乱する）。
                text.append(
                    if (UpdateDecision.isSameVersionRebuild(
                            versionName(),
                            state.release,
                        )
                    ) {
                        "\n同じバージョン（${state.release.tagName}）の新しいビルドがあります"
                    } else {
                        "\n新バージョン ${state.release.tagName} があります"
                    },
                )
                if (state.release.apkSizeBytes > 0) {
                    text.append("（${formatBytes(state.release.apkSizeBytes)}）")
                }
            }

            is UpdateManager.UpdateState.Error ->
                text.append("\nエラー: ").append(state.message)
        }
        status.text = text.toString()

        val notes = release?.notes?.trim().orEmpty()
        if (notes.isNotEmpty()) {
            notesView.text = "リリースノート:\n$notes"
            notesView.visibility = View.VISIBLE
        } else {
            notesView.visibility = View.GONE
        }

        // 確認中だけ押せなくする（画面を開いた直後の自動確認と二重に走らせない）。
        checkButton.isEnabled = state !is UpdateManager.UpdateState.Checking
        checkButton.visibility = View.VISIBLE
        releasesButton.visibility = View.VISIBLE
    }

    private fun releaseOf(state: UpdateManager.UpdateState): ReleaseInfo? = when (state) {
        is UpdateManager.UpdateState.Available -> state.release
        is UpdateManager.UpdateState.Error -> state.release
        else -> null
    }

    private fun formatBytes(bytes: Long): String =
        if (bytes <= 0) "不明" else "%.1f MB".format(bytes / (1024.0 * 1024.0))

    private fun formatDateTime(epochMs: Long): String =
        SimpleDateFormat("yyyy/MM/dd HH:mm", Locale.JAPAN).format(Date(epochMs))

    private fun versionName(): String = try {
        packageManager.getPackageInfo(packageName, 0).versionName ?: "-"
    } catch (e: Exception) {
        "-"
    }

    // ------------------------------------------------------------------
    // テスト用フック（Robolectric から画面遷移を直接確かめる）
    // ------------------------------------------------------------------

    /** 現在表示中の画面。 */
    internal fun currentScreenForTest(): SettingsScreen = currentScreen

    /** 指定の画面へ移動する（UI 操作を経由せずに遷移だけ試す）。 */
    internal fun openScreenForTest(screen: SettingsScreen) {
        navigateTo(screen)
    }

    private companion object {
        /** 端末内学習の重みの次元（既存実装と同じ固定値）。 */
        const val HIDDEN = 384

        /** テーマ属性が欠けている場合の下限色（不可視にならないようにする）。 */
        const val DEFAULT_ON_SURFACE = 0xFF1B1C1E.toInt()
        const val DEFAULT_PRIMARY_CONTAINER = 0xFFD3E3FD.toInt()
        const val DEFAULT_ON_PRIMARY_CONTAINER = 0xFF041E49.toInt()
    }
}
