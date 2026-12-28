package com.nayuta.ime

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.widget.EditText
import android.widget.FrameLayout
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
import com.google.android.material.chip.ChipGroup
import com.google.android.material.color.MaterialColors
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.nayuta.ime.converter.dict.UserDictEntry
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.converter.dict.UserPos
import com.nayuta.ime.keyboard.KeyboardWindowStateStore
import com.nayuta.ime.keyboard.OneHandSide
import com.nayuta.ime.keyboard.TabletLayoutPolicy
import com.nayuta.ime.onboarding.OnboardingActivity
import com.nayuta.ime.onboarding.OnboardingLogic
import com.nayuta.ime.rust.NayutaRustBridge
import com.nayuta.ime.rust.NayutaRustBridge.CatalogChoice
import com.nayuta.ime.rust.NayutaRustBridge.CatalogItem
import com.nayuta.ime.settings.SettingsCatalogView
import com.nayuta.ime.settings.SettingsNavigation
import com.nayuta.ime.settings.SettingsScreen
import com.nayuta.ime.settings.SettingsUiFactory
import com.nayuta.ime.update.ReleaseInfo
import com.nayuta.ime.update.UpdateClient
import com.nayuta.ime.update.UpdateManager
import com.nayuta.ime.update.UpdateNotifier
import com.nayuta.ime.update.UpdateScheduler
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 設定画面（Material 3）。
 *
 * 構成は Rust の `SettingsCatalog::categories(Platform::Android)` の 6 カテゴリを
 * トップ（[SettingsScreen.HOME]）の 3 つのセクションカードにグループ化し、
 * 各カテゴリ画面からサブ画面・ダイアログへ進む階層
 * （`docs/rust-unification.md` §5.4）。
 *
 * - トップ: 条件付きアップデートバナー + 3 セクション（入力とキーボード /
 *   辞書と学習 / ツール・アプリ情報）のカテゴリ行（現在値のサマリ付き）
 * - カテゴリ画面: キーボード・外観 / 変換・AI補正 / 英字入力補助 /
 *   辞書・パーソナライズ / 試打スペース・チュートリアル / アプリ情報・アップデート
 * - サブ画面: カスタム英単語リスト / ユーザー辞書の管理 / システム詳細・プライバシー
 * - 項目のタイトル・説明・選択肢ラベルはカタログ（[SettingsCatalogView]）から引く。
 *   Kotlin 側に日本語文言を持たないので、Rust を直せば画面も揃う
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

    /** Rust の設定カタログ（6 カテゴリ）。 */
    private lateinit var catalog: SettingsCatalogView

    /** 現在表示中の画面。 */
    private var currentScreen: SettingsScreen = SettingsScreen.HOME

    // ---- 画面ごとの View 参照（表示していない画面のものは null） ----
    private var englishWordsField: EditText? = null
    private var playgroundField: EditText? = null
    private var userDictCount: TextView? = null
    private var userDictRows: LinearLayout? = null
    private var userDictFilter: EditText? = null
    private var statusEngine: TextView? = null
    private var statusModels: TextView? = null
    private var statusDict: TextView? = null
    private var statusUpdates: TextView? = null
    private var statusVersion: TextView? = null
    private var updateStatus: TextView? = null
    private var updateNotes: TextView? = null
    private var updateCheckButton: MaterialButton? = null
    private var updateReleasesButton: MaterialButton? = null
    private var homeUpdateBanner: MaterialCardView? = null
    private var homeUpdateBannerText: TextView? = null
    private var liveDelaySliderRow: View? = null
    private var userDictManagerSummaryRow: TextView? = null
    private var learningManagerSummaryRow: TextView? = null
    private var learningDialogStatusView: TextView? = null

    /** トップ画面のカテゴリ行のサマリ（画面 → サマリ表示）。 */
    private val homeSummaries = mutableMapOf<SettingsScreen, TextView>()

    /** ユーザー辞書の登録フォームで選んでいる品詞。 */
    private var userDictPos: UserPos = UserPos.DEFAULT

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

    /** 端末内学習データ（確定履歴）をユーザー指定の場所へ JSON で書き出す。 */
    private val exportLearnerLauncher =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri ->
            if (uri == null) return@registerForActivityResult
            val json = NayutaRustBridge.backend().exportLearningJson(NayutaRustBridge.handle())
            if (json.isBlank()) {
                toast("学習データを書き出せませんでした（エンジンが起動していません）")
                return@registerForActivityResult
            }
            writeText(uri, json, "学習データをエクスポートしました（更新 ${learnerUpdates()} 回）")
        }

    /** ユーザー辞書をユーザー指定の場所へ TSV（読み\tsurface）で書き出す。 */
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
            val imported = NayutaRustBridge.backend()
                .importLearningJson(NayutaRustBridge.handle(), text)
            if (imported > 0L) {
                toast("学習データをインポートしました（更新 $imported 回）")
            } else {
                toast("学習データの読み込みに失敗しました（JSON 形式を確認してください）")
            }
            refreshOnline()
            refreshHome()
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
            refreshHome()
        }

    private fun dp(v: Int): Int = (v * density).toInt()

    /** タブレットや横画面では設定カード列を最大幅（680dp）に収めて中央寄せする。 */
    private fun applyContentColumnMaxWidth(availableWidthPx: Int) {
        if (availableWidthPx <= 0) return
        val lp = (contentColumn.layoutParams as? FrameLayout.LayoutParams) ?: return
        val maxPx = TabletLayoutPolicy.settingsContentWidthPx(availableWidthPx, density)
        val wantedWidth = if (maxPx < availableWidthPx) {
            maxPx
        } else {
            ViewGroup.LayoutParams.MATCH_PARENT
        }
        if (lp.width != wantedWidth) {
            lp.width = wantedWidth
            lp.gravity = Gravity.CENTER_HORIZONTAL
            contentColumn.layoutParams = lp
        }
    }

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
        // 文言の正は Rust のカタログ（ネイティブが無ければ同梱フォールバック）。
        catalog = SettingsCatalogView.load()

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
        // タブレットや横画面でカードが画面幅いっぱいに間延びしないよう最大幅で中央寄せする。
        val contentHost = FrameLayout(this).apply {
            addView(
                contentColumn,
                FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    Gravity.CENTER_HORIZONTAL,
                ),
            )
            addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
                applyContentColumnMaxWidth(v.width)
            }
        }
        scrollView = ScrollView(this).apply {
            isFillViewport = true
            addView(
                contentHost,
                ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        root.addView(
            scrollView,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )

        // Android 15 以降は edge-to-edge が強制されるため、システムバーの
        // インセットを自前で避ける（ツールバーがステータスバーに潜らないように）
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars())
            v.setPadding(0, bars.top, 0, bars.bottom)
            insets
        }
        setContentView(root)

        // 戻る操作: サブ画面なら親画面へ、トップなら通常どおり終了する。
        backCallback = object : OnBackPressedCallback(false) {
            override fun handleOnBackPressed() {
                val parent = SettingsNavigation.parentOf(currentScreen)
                if (parent != null) navigateTo(parent)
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
        refreshStatus()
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
        userDictPos = UserPos.DEFAULT
        when (currentScreen) {
            SettingsScreen.HOME -> buildHome()
            SettingsScreen.CONVERSION -> buildConversion()
            SettingsScreen.ENGLISH -> buildEnglish()
            SettingsScreen.KEYBOARD -> buildKeyboard()
            SettingsScreen.USER_DICT -> buildUserDict()
            SettingsScreen.PLAYGROUND -> buildPlayground()
            SettingsScreen.STATUS -> buildStatus()
            SettingsScreen.ENGLISH_WORDS -> buildEnglishWords()
            SettingsScreen.USER_DICT_MANAGER -> buildUserDictManager()
            SettingsScreen.SYSTEM_DETAILS -> buildSystemDetails()
        }
        scrollView.scrollTo(0, 0)
        backCallback.isEnabled = SettingsNavigation.parentOf(currentScreen) != null
    }

    /**
     * 前の画面の View 参照をすべて捨てる。
     * `lateinit` の未初期化や、破棄済み View への書き込みで落ちないようにする。
     */
    private fun clearViewReferences() {
        englishWordsField = null
        playgroundField = null
        userDictCount = null
        userDictRows = null
        userDictFilter = null
        statusEngine = null
        statusModels = null
        statusDict = null
        statusUpdates = null
        statusVersion = null
        updateStatus = null
        updateNotes = null
        updateCheckButton = null
        updateReleasesButton = null
        homeUpdateBanner = null
        homeUpdateBannerText = null
        liveDelaySliderRow = null
        userDictManagerSummaryRow = null
        learningManagerSummaryRow = null
        learningDialogStatusView = null
        homeSummaries.clear()
    }

    /**
     * ツールバーを現在の画面に合わせる。
     * トップは戻る矢印なし、サブ画面・カテゴリ画面は戻る矢印（タップで親画面へ）付き。
     */
    private fun renderToolbar() {
        toolbar.title = titleFor(currentScreen)
        val parent = SettingsNavigation.parentOf(currentScreen)
        if (parent == null) {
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
        toolbar.setNavigationOnClickListener { navigateTo(parent) }
    }

    /**
     * 画面タイトル。
     *
     * カテゴリ画面（[SettingsNavigation.CATEGORY_SCREENS]）はカタログのカテゴリ名が正。
     * トップとサブ画面は [SettingsNavigation.titleOf] の対応表を使う。
     */
    private fun titleFor(screen: SettingsScreen): String {
        if (screen !in SettingsNavigation.CATEGORY_SCREENS) {
            return SettingsNavigation.titleOf(screen)
        }
        val categoryId = SettingsNavigation.categoryIdOf(screen)
            ?: return SettingsNavigation.titleOf(screen)
        return catalog.categoryTitle(categoryId, SettingsNavigation.titleOf(screen))
    }

    // ------------------------------------------------------------------
    // 共通の組み立て
    // ------------------------------------------------------------------

    /** カタログの項目 1 つ（無ければ ID をタイトルにした最小の項目）。 */
    private fun item(categoryId: String, itemId: String): CatalogItem =
        catalog.item(categoryId, itemId)

    /** カテゴリの説明文を画面の先頭に置く（Rust の説明をそのまま使う）。 */
    private fun addCategoryIntro(categoryId: String) {
        val description = catalog.categoryDescription(categoryId)
        if (description.isNotEmpty()) contentColumn.addView(ui.caption(description))
    }

    /**
     * カードを 1 枚足す。行の間に区切り線を入れ、ボタンは横幅いっぱいに広げる。
     */
    private fun addCard(vararg rows: () -> View) {
        contentColumn.addView(
            ui.card {
                rows.forEachIndexed { index, build ->
                    if (index > 0) addView(ui.divider())
                    val view = build()
                    if (view is MaterialButton) addView(view, ui.buttonParams()) else addView(view)
                }
            },
        )
    }

    /** スイッチ行（タイトル・説明はカタログから）。 */
    private fun toggleRow(
        categoryId: String,
        itemId: String,
        get: () -> Boolean,
        set: (Boolean) -> Unit,
    ): () -> View = { ui.switchRow(item(categoryId, itemId), get()) { on -> set(on) } }

    /** プルダウン行（選択肢ラベルはカタログから）。 */
    private fun choiceRow(
        categoryId: String,
        itemId: String,
        selected: Int,
        onChange: (Int) -> Unit,
    ): () -> View = { ui.dropdown(item(categoryId, itemId), selected, onChange) }

    /** スライダー行（値域はカタログから）。 */
    private fun sliderRow(
        categoryId: String,
        itemId: String,
        value: Int,
        label: (Int) -> String,
        onChange: (Int) -> Unit,
    ): () -> View = { ui.slider(item(categoryId, itemId), value, label, onChange) }

    /** カタログの操作ボタン（ラベルはカタログのタイトル）。 */
    private fun actionButton(
        categoryId: String,
        itemId: String,
        filled: Boolean = false,
        onClick: () -> Unit,
    ): MaterialButton {
        val title = item(categoryId, itemId).title
        return if (filled) ui.filledButton(title, onClick) else ui.outlinedButton(title, onClick)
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
            setOnClickListener { navigateTo(SettingsScreen.STATUS) }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(8); bottomMargin = dp(8) }
        }
        contentColumn.addView(banner)
        homeUpdateBanner = banner
        homeUpdateBannerText = bannerText

        // 2. 3 つのセクションカードにグループ化したカテゴリ行。
        for ((sectionTitle, screens) in SettingsNavigation.HOME_SECTIONS) {
            contentColumn.addView(ui.sectionHeader(sectionTitle))
            contentColumn.addView(
                ui.card {
                    screens.forEachIndexed { index, screen ->
                        if (index > 0) addView(ui.divider())
                        addCategoryRow(screen)
                    }
                },
            )
        }

        refreshHome()
    }

    /** トップ画面のカテゴリ行を 1 つ足し、サマリの参照を覚えておく。 */
    private fun LinearLayout.addCategoryRow(screen: SettingsScreen) {
        val (row, summaryView) = ui.categoryRow(
            title = SettingsNavigation.homeTitleOf(screen),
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
    private fun summaryFor(screen: SettingsScreen): String = when (screen) {
        SettingsScreen.HOME -> ""

        SettingsScreen.CONVERSION -> SettingsNavigation.conversionSummary(
            liveDelayMs = NayutaSettings.liveDelayMs,
            surfaceRerank = NayutaSettings.surfaceRerankEnabled,
        )

        SettingsScreen.ENGLISH -> SettingsNavigation.englishSummary(
            englishPrediction = NayutaSettings.englishPredictionEnabled,
            customWordCount = englishWordCount(),
        )

        SettingsScreen.KEYBOARD -> SettingsNavigation.keyboardSummary(
            kanaLayoutMode = NayutaSettings.kanaLayoutMode,
            alphabetLayoutMode = NayutaSettings.alphabetLayoutMode,
            keyHeightIndex = NayutaSettings.keyHeightIndex,
            themeMode = NayutaSettings.themeMode,
        )

        SettingsScreen.USER_DICT -> SettingsNavigation.userDictSummary(
            userDictSize = UserDictionary.get(applicationContext).size,
            learnerUpdates = learnerUpdates(),
        )

        SettingsScreen.PLAYGROUND -> SettingsNavigation.playgroundSummary()

        SettingsScreen.STATUS -> SettingsNavigation.statusSummary(
            versionName = versionName(),
            state = UpdateManager.state(),
        )

        // サブ画面はトップに並ばない。
        SettingsScreen.ENGLISH_WORDS,
        SettingsScreen.USER_DICT_MANAGER,
        SettingsScreen.SYSTEM_DETAILS,
        -> ""
    }

    /** カスタム英単語リストの語数（空行・コメント行を除く）。 */
    private fun englishWordCount(): Int =
        NayutaRustBridge.englishWords()
            .lines()
            .map { it.trim() }
            .count { it.isNotEmpty() && !it.startsWith("#") }

    /** 端末内学習の更新回数（読めなければ 0）。 */
    private fun learnerUpdates(): Int = try {
        NayutaRustBridge.status().onlineUpdates.toInt()
    } catch (e: Exception) {
        0
    }

    // ------------------------------------------------------------------
    // 変換・AI補正（conversion）
    // ------------------------------------------------------------------

    private fun buildConversion() {
        val category = SettingsNavigation.CATEGORY_CONVERSION
        addCategoryIntro(category)

        // ライブ変換: ON/OFF と、ON のときだけ待機時間スライダーを出す。
        // セクション見出しは項目名（カタログの「ライブ変換」）と被らないよう「自動変換」とする。
        contentColumn.addView(ui.sectionHeader("自動変換"))
        val liveDelaySlider = sliderRow(
            category,
            "live_conversion_ms",
            value = NayutaSettings.liveDelayMs,
            label = { ms -> SettingsNavigation.liveDelayLabel(ms) },
            onChange = { ms -> NayutaSettings.liveDelayMs = ms },
        )
        addCard(
            {
                ui.switchRow(
                    item(category, "live_conversion"),
                    NayutaSettings.liveDelayMs > 0,
                ) { on ->
                    NayutaSettings.liveDelayMs =
                        if (on) NayutaSettings.DEFAULT_LIVE_DELAY else 0
                    // ON/OFF に合わせてスライダーの表示と値も切り替える（二重感をなくす）。
                    liveDelaySliderRow?.let { row ->
                        row.visibility = if (on) View.VISIBLE else View.GONE
                        if (on) findSlider(row)?.value = NayutaSettings.liveDelayMs.toFloat()
                    }
                }
            },
            {
                liveDelaySlider().also { row ->
                    liveDelaySliderRow = row
                    row.visibility =
                        if (NayutaSettings.liveDelayMs > 0) View.VISIBLE else View.GONE
                }
            },
        )

        contentColumn.addView(ui.sectionHeader("変換エンジン"))
        addCard(
            toggleRow(
                category,
                "surface_refiner",
                get = { NayutaSettings.surfaceRerankEnabled },
                set = { on -> NayutaSettings.surfaceRerankEnabled = on },
            ),
            toggleRow(
                category,
                "ambiguous_focus",
                get = { NayutaSettings.ambiguousFocusBetaEnabled },
                set = { on -> NayutaSettings.ambiguousFocusBetaEnabled = on },
            ),
            toggleRow(
                category,
                "live_ambiguous_candidates",
                get = { NayutaSettings.liveAmbiguousCandidatesEnabled },
                set = { on -> NayutaSettings.liveAmbiguousCandidatesEnabled = on },
            ),
            toggleRow(
                category,
                "english_conversion",
                get = { NayutaSettings.englishEnabled },
                set = { on -> NayutaSettings.englishEnabled = on },
            ),
        )
    }

    // ------------------------------------------------------------------
    // 英字入力補助（english）
    // ------------------------------------------------------------------

    private fun buildEnglish() {
        val category = SettingsNavigation.CATEGORY_ENGLISH
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("補助機能"))
        addCard(
            toggleRow(
                category,
                "number_row",
                get = { NayutaSettings.numberRowEnabled },
                set = { on -> NayutaSettings.numberRowEnabled = on },
            ),
            toggleRow(
                category,
                "alphabet_toolbar",
                get = { NayutaSettings.alphabetToolbarEnabled },
                set = { on -> NayutaSettings.alphabetToolbarEnabled = on },
            ),
            toggleRow(
                category,
                "auto_capitalize",
                get = { NayutaSettings.autoCapitalizeEnabled },
                set = { on -> NayutaSettings.autoCapitalizeEnabled = on },
            ),
            toggleRow(
                category,
                "double_space_period",
                get = { NayutaSettings.doubleSpacePeriodEnabled },
                set = { on -> NayutaSettings.doubleSpacePeriodEnabled = on },
            ),
        )

        contentColumn.addView(ui.sectionHeader("英単語予測"))
        addCard(
            toggleRow(
                category,
                "english_prediction",
                get = { NayutaSettings.englishPredictionEnabled },
                set = { on -> NayutaSettings.englishPredictionEnabled = on },
            ),
            {
                val wordsItem = item(category, "english_words")
                val (row, _) = ui.categoryRow(
                    title = wordsItem.title,
                    summary = "${englishWordCount()} 語",
                    onClick = { navigateTo(SettingsScreen.ENGLISH_WORDS) },
                )
                row
            },
        )
    }

    // ------------------------------------------------------------------
    // カスタム英単語リスト（ENGLISH_WORDS サブ画面）
    // ------------------------------------------------------------------

    private fun buildEnglishWords() {
        val category = SettingsNavigation.CATEGORY_ENGLISH
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("カスタム英単語リスト"))
        addCard(
            {
                val (group, field) = ui.multilineTextInput(
                    item(category, "english_words"),
                    NayutaRustBridge.englishWords(),
                )
                englishWordsField = field
                group.addView(
                    ui.filledButton("保存") { saveEnglishWords() },
                    ui.buttonParams(),
                )
                group
            },
        )
    }

    /** 編集欄の内容を Rust（`en_words.txt`）へ保存する。 */
    private fun saveEnglishWords() {
        val field = englishWordsField ?: return
        val text = field.text?.toString().orEmpty()
        if (!NayutaRustBridge.setEnglishWords(text)) {
            toast("カスタム英単語リストを保存できませんでした")
            return
        }
        val words = englishWordCount()
        toast("カスタム英単語リストを保存しました（$words 語）")
        refreshHome()
    }

    // ------------------------------------------------------------------
    // キーボード・外観（keyboard）
    // ------------------------------------------------------------------

    private fun buildKeyboard() {
        val category = SettingsNavigation.CATEGORY_KEYBOARD
        val englishCategory = SettingsNavigation.CATEGORY_ENGLISH
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("持ち方"))
        addCard(
            {
                // 片手モードは端末の持ち方に依存する UI 配置なので、変換設定（Rust の
                // config.toml）ではなく KeyboardWindowStateStore に保存する。
                // IME 側はキーボードを出すたびに読み直す。
                val store = KeyboardWindowStateStore(this)
                ui.dropdown(
                    title = "片手モード",
                    items = SettingsNavigation.ONE_HAND_LABELS,
                    selected = store.load().oneHandSide.ordinal,
                    detail = "キーボードを片側へ寄せて幅を詰め、親指の届く範囲に収めます。" +
                        "次にキーボードを出したときから反映されます。",
                ) { index -> store.save(store.load().copy(oneHandSide = OneHandSide.of(index))) }
            },
        )

        contentColumn.addView(ui.sectionHeader("配列"))
        addCard(
            choiceRow(
                category,
                "kana_layout",
                selected = NayutaSettings.kanaLayoutIndex(NayutaSettings.kanaLayoutMode),
            ) { index -> NayutaSettings.kanaLayoutMode = NayutaSettings.kanaLayoutModeOf(index) },
            toggleRow(
                category,
                "floating_kana_flick",
                get = { NayutaSettings.floatingKanaFlickEnabled },
                set = { on -> NayutaSettings.floatingKanaFlickEnabled = on },
            ),
            choiceRow(
                englishCategory,
                "alphabet_layout",
                selected = NayutaSettings.alphabetLayoutIndex(NayutaSettings.alphabetLayoutMode),
            ) { index -> NayutaSettings.alphabetLayoutMode = NayutaSettings.alphabetLayoutModeOf(index) },
            toggleRow(
                category,
                "auto_switch_input_type",
                get = { NayutaSettings.autoSwitchInputTypeEnabled },
                set = { on -> NayutaSettings.autoSwitchInputTypeEnabled = on },
            ),
        )

        contentColumn.addView(ui.sectionHeader("見た目"))
        addCard(
            choiceRow(category, "theme", selected = NayutaSettings.themeMode) { index ->
                NayutaSettings.themeMode = index
            },
            choiceRow(category, "key_height", selected = NayutaSettings.keyHeightIndex) { index ->
                NayutaSettings.keyHeightIndex = index
            },
            choiceRow(category, "flick_hint", selected = NayutaSettings.flickHintMode) { index ->
                NayutaSettings.flickHintMode = index
            },
        )

        contentColumn.addView(ui.sectionHeader("操作・ジェスチャー"))
        addCard(
            sliderRow(
                category,
                "flick_sensitivity",
                value = NayutaSettings.flickSensitivityIndex,
                label = { index ->
                    SettingsNavigation.FLICK_SENSITIVITY_LABELS[
                        index.coerceIn(0, SettingsNavigation.FLICK_SENSITIVITY_LABELS.size - 1),
                    ]
                },
                onChange = { index -> NayutaSettings.flickSensitivityIndex = index },
            ),
            toggleRow(
                category,
                "vibrate",
                get = { NayutaSettings.vibrate },
                set = { on -> NayutaSettings.vibrate = on },
            ),
            toggleRow(
                category,
                "space_swipe_cursor",
                get = { NayutaSettings.spaceSwipeCursorEnabled },
                set = { on -> NayutaSettings.spaceSwipeCursorEnabled = on },
            ),
            toggleRow(
                category,
                "delete_swipe_word",
                get = { NayutaSettings.deleteSwipeWordEnabled },
                set = { on -> NayutaSettings.deleteSwipeWordEnabled = on },
            ),
        )
    }

    // ------------------------------------------------------------------
    // 辞書・パーソナライズ（user_dict）
    // ------------------------------------------------------------------

    private fun buildUserDict() {
        val category = SettingsNavigation.CATEGORY_USER_DICT
        val conversionCategory = SettingsNavigation.CATEGORY_CONVERSION
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("ユーザー辞書"))
        addCard(
            {
                val dictionary = UserDictionary.get(applicationContext)
                val (row, summaryView) = ui.categoryRow(
                    title = "登録語の管理",
                    summary = "${dictionary.size} 語",
                    onClick = { navigateTo(SettingsScreen.USER_DICT_MANAGER) },
                )
                userDictManagerSummaryRow = summaryView
                row
            },
            toggleRow(
                conversionCategory,
                "auto_user_dict",
                get = { NayutaSettings.userDictAutoLearnEnabled },
                set = { on -> NayutaSettings.userDictAutoLearnEnabled = on },
            ),
            toggleRow(
                conversionCategory,
                "user_dict_prefer_top",
                get = { NayutaSettings.userDictPreferTopEnabled },
                set = { on -> NayutaSettings.userDictPreferTopEnabled = on },
            ),
        )

        contentColumn.addView(ui.sectionHeader("端末内パーソナライズ学習"))
        addCard(
            toggleRow(
                conversionCategory,
                "online_learning",
                get = { NayutaSettings.onlineLearningEnabled },
                set = { on -> NayutaSettings.onlineLearningEnabled = on },
            ),
            {
                val (row, summaryView) = ui.categoryRow(
                    title = "学習データの管理",
                    summary = "${learnerUpdates()} 回学習",
                    onClick = { showLearningManagerDialog() },
                )
                learningManagerSummaryRow = summaryView
                row
            },
        )
    }

    // ------------------------------------------------------------------
    // ユーザー辞書の管理（USER_DICT_MANAGER サブ画面）
    // ------------------------------------------------------------------

    private fun buildUserDictManager() {
        val category = SettingsNavigation.CATEGORY_USER_DICT
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("登録した語"))
        addCard(
            { ui.label("").also { view -> userDictCount = view } },
            { userDictFilterRow(category) },
            {
                // 管理操作を横に並べてコンパクトにまとめる。
                ui.row().apply {
                    addView(
                        actionButton(category, "user_dict_export") {
                            exportDictLauncher.launch("nayuta-user-dict.tsv")
                        },
                        LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                    )
                    addView(
                        actionButton(category, "user_dict_import") {
                            importDictLauncher.launch(arrayOf("*/*"))
                        },
                        LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                    )
                    addView(
                        actionButton(category, "user_dict_clear") { confirmUserDictClear() },
                        LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
                    )
                }
            },
            {
                actionButton(category, "user_dict_add", filled = true) {
                    showUserDictAddDialog()
                }
            },
            { ui.column().also { rows -> userDictRows = rows } },
        )

        refreshUserDict()
    }

    /** 絞り込み欄（読み・表記の部分一致）。 */
    private fun userDictFilterRow(categoryId: String): LinearLayout {
        val search = item(categoryId, "user_dict_search")
        val (group, field) = ui.textField(
            title = search.title,
            hint = "読み・表記で絞り込み",
            detail = search.description,
        )
        userDictFilter = field
        field.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit

            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit

            override fun afterTextChanged(s: Editable?) {
                refreshUserDict()
            }
        })
        return group
    }

    /**
     * 新規登録ダイアログ（読み・表記・品詞チップ＋登録ボタン）。
     * 一覧が長くてもすぐ追加できるよう、管理画面からダイアログで開く。
     */
    private fun showUserDictAddDialog() {
        val category = SettingsNavigation.CATEGORY_USER_DICT
        userDictPos = UserPos.DEFAULT

        val column = ui.column().apply {
            setPadding(dp(8), dp(4), dp(8), 0)
        }
        val (readingGroup, readingField) = ui.textField("読み", "さくら")
        column.addView(readingGroup)
        val (surfaceGroup, surfaceField) = ui.textField("表記", "佐倉")
        column.addView(surfaceGroup)

        val pos = item(category, "user_dict_pos")
        val chips = ui.chipGroup()
        val posColumn = ui.column()
        posColumn.addView(ui.label(pos.title))
        if (pos.description.isNotEmpty()) posColumn.addView(ui.description(pos.description))
        posColumn.addView(chips)
        column.addView(posColumn)

        fun refreshChips() {
            chips.removeAllViews()
            for (option in posOptions()) {
                chips.addView(
                    ui.chipButton(option.label, selected = UserPos.ofId(option.value) == userDictPos) {
                        userDictPos = UserPos.ofId(option.value)
                        refreshChips()
                    },
                )
            }
        }
        refreshChips()

        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(item(category, "user_dict_add").title)
            .setView(column)
            .setPositiveButton(item(category, "user_dict_add").title, null)
            .setNegativeButton("キャンセル", null)
            .create()

        // 登録ボタンはダイアログを閉じずに入力チェックするため、show 後に上書きする。
        dialog.setOnShowListener {
            dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
                .setOnClickListener {
                    val reading = readingField.text?.toString()?.trim().orEmpty()
                    val surface = surfaceField.text?.toString()?.trim().orEmpty()
                    if (reading.isEmpty() || surface.isEmpty()) {
                        toast("読みと表記を入力してください")
                        return@setOnClickListener
                    }
                    UserDictionary.get(applicationContext).add(reading, surface, userDictPos)
                    refreshUserDict()
                    refreshHome()
                    toast("「$reading → $surface」を登録しました（${userDictPos.label}）")
                    dialog.dismiss()
                }
        }
        dialog.show()
    }

    /** 品詞の選択肢（カタログの `user_dict_pos` を正とし、無ければ列挙から作る）。 */
    private fun posOptions(): List<CatalogChoice> {
        val item = item(SettingsNavigation.CATEGORY_USER_DICT, "user_dict_pos")
        val control = item.control as? NayutaRustBridge.CatalogControl.Choice
        val options = control?.options.orEmpty()
        return options.ifEmpty { UserPos.entries.map { CatalogChoice(it.id, it.label) } }
    }

    /** 登録件数と一覧（絞り込み適用）を最新化する。 */
    private fun refreshUserDict() {
        val dictionary = UserDictionary.get(applicationContext)
        userDictCount?.text = "登録数: ${dictionary.size} 語"
        userDictManagerSummaryRow?.text = "${dictionary.size} 語"
        val rows = userDictRows ?: return
        rows.removeAllViews()
        val filter = userDictFilter?.text?.toString()?.trim().orEmpty()
        val entries = dictionary.allEntries().filter { entry ->
            filter.isEmpty() || entry.reading.contains(filter) || entry.surface.contains(filter)
        }
        if (entries.isEmpty()) {
            rows.addView(
                ui.caption(
                    if (dictionary.size == 0) {
                        "登録した語はありません"
                    } else {
                        "絞り込みに一致する語はありません"
                    },
                ),
            )
            return
        }
        for (entry in entries) rows.addView(userDictEntryRow(entry))
    }

    /**
     * 一覧の 1 行。`読み → 表記` と、品詞チップ（押すたびに次の品詞へ）と削除ボタン。
     */
    private fun userDictEntryRow(entry: UserDictEntry): LinearLayout = ui.row().apply {
        addView(
            ui.label("${entry.reading} → ${entry.surface}"),
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        addView(
            ui.chipButton(entry.pos.label, selected = false) {
                UserDictionary.get(applicationContext)
                    .setPos(entry.reading, entry.surface, entry.pos.next())
                refreshUserDict()
            },
        )
        addView(
            ui.outlinedButton("削除") {
                UserDictionary.get(applicationContext).remove(entry.reading, entry.surface)
                refreshUserDict()
                refreshHome()
            },
        )
    }

    /** ユーザー辞書の全削除は取り消せないので、必ず確認してから実行する。 */
    private fun confirmUserDictClear() {
        MaterialAlertDialogBuilder(this)
            .setTitle("ユーザー辞書をすべて削除")
            .setMessage("登録したユーザー辞書の項目をすべて削除します。この操作は取り消せません。")
            .setPositiveButton("削除") { _, _ ->
                UserDictionary.get(applicationContext).clear()
                refreshUserDict()
                refreshHome()
                toast("ユーザー辞書をすべて削除しました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    // ------------------------------------------------------------------
    // 学習データの管理ダイアログ
    // ------------------------------------------------------------------

    /**
     * 学習データの管理ダイアログ。
     * 端末内学習の説明・学習回数・書き出し／読み込み／リセットをまとめる。
     */
    private fun showLearningManagerDialog() {
        val category = SettingsNavigation.CATEGORY_CONVERSION
        val column = ui.column().apply {
            setPadding(dp(8), dp(4), dp(8), 0)
        }
        column.addView(
            ui.caption(
                "確定した選択を端末内の SemanticLearner（Rust）が学習します。" +
                    "学習内容は外部へ送信しません。",
            ),
        )
        val statusView = ui.caption("学習回数: ${learnerUpdates()} 回")
        learningDialogStatusView = statusView
        column.addView(statusView)
        column.addView(
            actionButton(category, "learning_export") {
                exportLearnerLauncher.launch("nayuta-online.json")
            },
            ui.buttonParams(),
        )
        column.addView(
            ui.outlinedButton("学習データを読み込む") {
                importLearnerLauncher.launch(arrayOf("*/*"))
            },
            ui.buttonParams(),
        )
        column.addView(
            actionButton(category, "learning_reset") { confirmLearnerReset() },
            ui.buttonParams(),
        )

        MaterialAlertDialogBuilder(this)
            .setTitle("学習データの管理")
            .setView(column)
            .setNegativeButton("閉じる", null)
            .setOnDismissListener { learningDialogStatusView = null }
            .show()
    }

    /** 学習した重みのリセットも取り消せないので確認する。 */
    private fun confirmLearnerReset() {
        MaterialAlertDialogBuilder(this)
            .setTitle("学習データをリセット")
            .setMessage("端末内で学習した選択履歴を初期状態に戻します。この操作は取り消せません。")
            .setPositiveButton("リセット") { _, _ ->
                NayutaRustBridge.backend().resetLearning(NayutaRustBridge.handle())
                refreshOnline()
                refreshHome()
                toast("学習データをリセットしました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    // ------------------------------------------------------------------
    // 試打スペース・チュートリアル（playground）
    // ------------------------------------------------------------------

    private fun buildPlayground() {
        val category = SettingsNavigation.CATEGORY_PLAYGROUND
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("試打"))
        addCard(
            { playgroundInputRow(category) },
            {
                ui.outlinedButton("テスト入力画面を全画面で開く") {
                    startActivity(Intent(this@SettingsActivity, TestInputActivity::class.java))
                }
            },
        )

        contentColumn.addView(ui.sectionHeader("ガイド"))
        addCard(
            {
                ui.outlinedButton("初回チュートリアルをもう一度見る") {
                    startActivity(OnboardingActivity.createIntent(this@SettingsActivity, replay = true))
                }
            },
        )
    }

    /** 設定画面の中に置く試打入力欄（内容は保存しない）とクリアボタン。 */
    private fun playgroundInputRow(categoryId: String): LinearLayout {
        val (group, field) = ui.multilineTextInput(item(categoryId, "playground_input"), "", minLines = 4)
        field.hint = "ここに入力してください（保存されません）"
        playgroundField = field
        group.addView(
            actionButton(categoryId, "playground_clear") { playgroundField?.setText("") },
            ui.buttonParams(),
        )
        return group
    }

    // ------------------------------------------------------------------
    // アプリ情報・アップデート（status）
    // ------------------------------------------------------------------

    private fun buildStatus() {
        val category = SettingsNavigation.CATEGORY_STATUS
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("アップデート"))
        addCard(
            { ui.infoRow(item(category, "version"), "").let { (row, value) -> statusVersion = value; row } },
            toggleRow(
                category,
                "auto_update_check",
                get = { NayutaSettings.autoUpdateCheckEnabled },
                set = { on -> onAutoUpdateCheckChanged(on) },
            ),
            toggleRow(
                category,
                "include_prereleases",
                get = { NayutaSettings.includePrereleasesEnabled },
                set = { on -> NayutaSettings.includePrereleasesEnabled = on },
            ),
            { ui.caption("").also { view -> updateStatus = view } },
            {
                ui.caption("").also { view ->
                    view.visibility = View.GONE
                    view.setPadding(0, dp(4), 0, dp(8))
                    updateNotes = view
                }
            },
            {
                actionButton(category, "check_update_now", filled = true) {
                    UpdateManager.checkNow(applicationContext, force = true)
                }.also { button -> updateCheckButton = button }
            },
            {
                actionButton(category, "release_notes") { openReleasePage() }
                    .also { button -> updateReleasesButton = button }
            },
            {
                ui.caption(
                    "更新版は Releases ページからダウンロードし、画面の案内に従って" +
                        "インストールしてください。",
                )
            },
        )

        contentColumn.addView(ui.sectionHeader("エンジン診断"))
        addCard(
            {
                val (row, _) = ui.categoryRow(
                    title = "システム詳細・プライバシー",
                    summary = "エンジン・モデル・学習の状態",
                    onClick = { navigateTo(SettingsScreen.SYSTEM_DETAILS) },
                )
                row
            },
        )

        refreshStatus()
        renderUpdateSection(UpdateManager.state())
    }

    // ------------------------------------------------------------------
    // システム詳細・プライバシー（SYSTEM_DETAILS サブ画面）
    // ------------------------------------------------------------------

    private fun buildSystemDetails() {
        val category = SettingsNavigation.CATEGORY_STATUS
        addCategoryIntro(category)

        contentColumn.addView(ui.sectionHeader("エンジン"))
        addCard(
            { ui.infoRow(item(category, "engine_status"), "").let { (row, value) -> statusEngine = value; row } },
            { ui.infoRow(item(category, "loaded_models"), "").let { (row, value) -> statusModels = value; row } },
            { ui.infoRow(item(category, "user_dict_entries"), "").let { (row, value) -> statusDict = value; row } },
            { ui.caption("").also { view -> statusUpdates = view } },
        )

        contentColumn.addView(ui.sectionHeader("プライバシー"))
        addCard(
            {
                ui.caption(
                    "入力内容は端末外に送信しません。通信はアップデートの確認" +
                        "（GitHub Releases の問い合わせ）だけに使います。",
                )
            },
        )

        refreshStatus()
    }

    /** エンジンの状態・モデル・辞書語数・学習回数を表示中の画面に反映する。 */
    private fun refreshStatus() {
        val status = try {
            NayutaRustBridge.status()
        } catch (e: Exception) {
            NayutaRustBridge.RustStatus()
        }
        statusEngine?.text = SettingsNavigation.engineStatusLabel(status.engineStatus)
        statusModels?.text = SettingsNavigation.loadedModelsLabel(status.hasScorer, status.hasRefiner)
        statusDict?.text = "${status.userDictEntries} 語"
        statusUpdates?.text = "学習の更新回数: ${status.onlineUpdates} 回"
        statusVersion?.text = "v${versionName()}"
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
            ?.takeIf { NayutaRustBridge.backend().isAllowedReleaseUrl(it) }
            ?: UpdateClient.RELEASES_PAGE_URL
        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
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

    /** 通知タップで起動されたら、ステータス画面を開いて再確認する。 */
    private fun handleUpdateIntent(intent: Intent?) {
        if (!isUpdateNotificationIntent(intent)) return
        intent?.removeExtra(UpdateNotifier.EXTRA_OPEN_UPDATE)
        if (currentScreen != SettingsScreen.STATUS) {
            navigateTo(SettingsScreen.STATUS)
        }
        UpdateManager.checkNow(applicationContext, force = true)
    }

    /** 学習ステータス（確定回数）を表示中の画面・ダイアログに反映する。 */
    private fun refreshOnline() {
        val count = learnerUpdates()
        learningManagerSummaryRow?.text = "$count 回学習"
        learningDialogStatusView?.text = "学習回数: $count 回"
    }

    /** ビュー配下の [com.google.android.material.slider.Slider] を探す。 */
    private fun findSlider(view: View): com.google.android.material.slider.Slider? {
        if (view is com.google.android.material.slider.Slider) return view
        if (view is ViewGroup) {
            for (i in 0 until view.childCount) {
                findSlider(view.getChildAt(i))?.let { return it }
            }
        }
        return null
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
     * ステータス画面なら詳細欄、それ以外（トップ）はバナーとサマリを更新する。
     */
    private fun renderUpdate(state: UpdateManager.UpdateState) {
        if (currentScreen == SettingsScreen.STATUS) {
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
                    if (state.release.isSameVersionRebuild) {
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
        /** テーマ属性が欠けている場合の下限色（不可視にならないようにする）。 */
        const val DEFAULT_ON_SURFACE = 0xFF1B1C1E.toInt()
        const val DEFAULT_PRIMARY_CONTAINER = 0xFFD3E3FD.toInt()
        const val DEFAULT_ON_PRIMARY_CONTAINER = 0xFF041E49.toInt()
    }
}
