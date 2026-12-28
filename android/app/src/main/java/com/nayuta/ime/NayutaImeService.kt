package com.nayuta.ime

import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.text.style.UnderlineSpan
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.view.Window
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.nayuta.ime.keyboard.AlphabetArrangement
import com.nayuta.ime.keyboard.AlphabetInputController
import com.nayuta.ime.keyboard.AlphabetSettingsSnapshot
import com.nayuta.ime.keyboard.AlphabetToolbarView
import com.nayuta.ime.keyboard.CandidateView
import com.nayuta.ime.keyboard.EditorContext
import com.nayuta.ime.keyboard.EditorPort
import com.nayuta.ime.keyboard.FlickDirection
import com.nayuta.ime.keyboard.FloatingHandleBar
import com.nayuta.ime.keyboard.KanaArrangement
import com.nayuta.ime.keyboard.FlickKeyboardView
import com.nayuta.ime.keyboard.KanaMarks
import com.nayuta.ime.keyboard.KeyboardColors
import com.nayuta.ime.keyboard.KeyboardLayout
import com.nayuta.ime.keyboard.KeyboardLayouts
import com.nayuta.ime.keyboard.KeyboardMode
import com.nayuta.ime.keyboard.KeyboardQuickActionsView
import com.nayuta.ime.keyboard.KeyboardWindowState
import com.nayuta.ime.keyboard.KeyboardWindowStateStore
import com.nayuta.ime.keyboard.OneHandSide
import com.nayuta.ime.keyboard.ShiftState
import com.nayuta.ime.keyboard.SoftKeyAlt
import com.nayuta.ime.keyboard.TabletLayoutPolicy
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge
import com.nayuta.ime.rust.NayutaRustBridge.InputActions
import com.nayuta.ime.rust.NayutaRustBridge.InputMode
import com.nayuta.ime.rust.NayutaRustBridge.KanaTransform
import com.nayuta.ime.rust.NayutaRustBridge.PreeditStyle
import com.nayuta.ime.rust.NayutaRustBridge.SessionSnapshot
import com.nayuta.ime.rust.NayutaRustBridge.SessionState
import com.nayuta.ime.rust.NayutaRustBridge.UiUpdate
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

/**
 * Nayuta の IME 本体。**入力の状態機械は持たない薄いアダプタ**。
 *
 * `docs/rust-unification.md` Phase 4 で、かな直接入力・文節編集・ライブ変換・
 * `゛゜小` の循環・タップ位置の文節逆引き・物理キーの写像は
 * `crates/nayuta-session`（`libnayuta_android.so` の `nativeProcessActionJson`）へ移った。
 * このクラスがやることは 3 つだけ:
 *
 * 1. キーボード View のイベントを [InputActions] の JSON へ写して Rust へ流す
 * 2. 戻ってきた [UiUpdate] を `InputConnection` / [CandidateView] / タイマーへ適用する
 * 3. 英字直接入力（Shift / CapsLock / 自動大文字化 / 単語削除）を
 *    [AlphabetInputController] に任せる
 *
 * ```text
 * View イベント → InputAction JSON → 単一ワーカー → Rust Session → UiUpdate
 *                                                              ↓（メインスレッド）
 *                                        InputConnection / 候補バー / ライブ変換タイマー
 * ```
 *
 * 変換はメインスレッドを塞がないよう単一スレッドで実行し、戻り値の適用だけを
 * [uiHandler] に戻す。適用は世代番号（[actionGeneration]）で順序を守るため、
 * 古いライブ変換の結果が後から画面を巻き戻すことはない。
 */
class NayutaImeService : InputMethodService(), FlickKeyboardView.Listener {

    /** UiUpdate の適用先（メインスレッド）。 */
    private val uiHandler = Handler(Looper.getMainLooper())

    /** Rust セッションへの入力と変換を直列に流す単一スレッド。 */
    private var sessionExecutor: ExecutorService? = null

    /** [sessionExecutor] の実スレッド（自分自身から同期呼び出ししたときのデッドロック回避用）。 */
    @Volatile
    private var sessionThread: Thread? = null

    private var rootFrame: FrameLayout? = null
    private var keyboardCard: LinearLayout? = null
    private var keyboardView: FlickKeyboardView? = null
    private var candidateView: CandidateView? = null

    /** 候補・クイック記号・タブレット用アクションを並べる上部バー（高さ 48dp）。 */
    private var topBarContainer: LinearLayout? = null

    /** 候補とクイック記号バーとフローティングドラッグ帯を重ねる領域。 */
    private var topBarMainFrame: FrameLayout? = null

    /** 英字・記号モードで予測候補が無いときに出すクイック記号バー。 */
    private var alphabetToolbarView: AlphabetToolbarView? = null

    /** フローティング中に出すドラッグ領域（モード名を表示）。 */
    private var floatingDragStrip: TextView? = null

    /** タブレット・フローティング時の右端クイック操作ボタン群。 */
    private var quickActionsView: KeyboardQuickActionsView? = null

    /** フローティングモード下部のドラッグ移動＆右下リサイズハンドル。 */
    private var floatingHandleBar: FloatingHandleBar? = null

    /** ウィンドウ配置状態（フローティング ON/OFF・位置・サイズ）。 */
    private lateinit var windowStateStore: KeyboardWindowStateStore
    private var windowState: KeyboardWindowState = KeyboardWindowState()

    /** ドラッグ移動・リサイズ中の一時状態（px）。 */
    private var floatingLeftPx: Float = 0f
    private var floatingTopPx: Float = 0f
    private var floatingPositionInitialized: Boolean = false
    private var floatingDragActive: Boolean = false
    private var resizeWidthAccumPx: Float = 0f
    private var resizeHeightAccumPx: Float = 0f
    private var lastContainerWidthPx: Int = 0
    private var lastContainerHeightPx: Int = 0
    private var lastOrientationLandscape: Boolean = false
    private var lastAppliedFloatingMode: Boolean? = null

    /**
     * 英字直接入力の状態遷移（Shift / CapsLock / 自動大文字化 / 単語削除 /
     * ダブルスペースピリオド）を閉じ込めたコントローラ。`onCreate` で作る。
     */
    private lateinit var alphabetController: AlphabetInputController

    /** Rust 側のセッション ID（[NayutaRustBridge.INVALID_HANDLE] は未作成）。 */
    private var sessionId: Long = NayutaRustBridge.INVALID_HANDLE

    /** 現在のキーボードモード。 */
    private var mode: KeyboardMode = KeyboardMode.KANA

    /** 直近に適用した `/snapshot`（タップ判定とデバッグ表示に使う）。 */
    private var lastSnapshot: SessionSnapshot = SessionSnapshot()

    /** 直近にキー配列へ反映した「未確定あり」の状態（ラベルの塗り替え判定用）。 */
    private var layoutComposing: Boolean = false

    /** 直近にキー配列へ反映した「文節変換中」の状態。 */
    private var layoutSegmentConverting: Boolean = false

    /** 直近に `InputConnection` へ書いた未確定テキスト（文脈から差し引くため）。 */
    private var lastPreeditText: String = ""

    /** 英語予測候補（[CandidateView] に出しているものと同じ並び）。 */
    private var englishCandidates: List<String> = emptyList()

    /**
     * 入力の世代番号。アクションを流すたびに増える。
     *
     * ライブ変換の結果は「発火時点の世代」と現在値が一致するときだけ適用し、
     * 古いプレビューで画面を巻き戻さない。
     */
    private val actionGeneration = AtomicLong(0L)

    /** 最後に画面へ適用した世代（古い結果を捨てるための番兵）。 */
    private var appliedGeneration: Long = 0L

    /** ライブ変換タイマー。 */
    private var liveJob: Runnable? = null

    /**
     * `setComposingText` によるカーソル移動エコーの未消化件数。
     *
     * 入力直後にライブ変換が続くと複数のエコーが非同期で届くため、
     * 1 回分のフラグではなく件数で管理する。
     */
    private var pendingSelectionEchoes: Int = 0

    // ------------------------------------------------------------------
    // ライフサイクル
    // ------------------------------------------------------------------

    /**
     * 設定が変わったときの反映。
     *
     * 高さ・外観・数字行はレイアウト自体が変わるのでビューを作り直す。
     * 一方、フリックのヒントは描画時の文字サイズだけなので再描画で足りる。
     * ここで毎回作り直すと、インセット補正が付く前の一瞬ができたり、
     * 端末によっては下の余白が消えたりする（issue #2）。
     *
     * 変換エンジンの設定（ライブ変換の待ち時間・曖昧フォーカス等）は
     * `NayutaSettings` が直接 `config.toml` を書き換えるので、ここでは
     * 見た目の追従だけを行う。
     */
    private val prefListener =
        android.content.SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
            uiHandler.post {
                when (key) {
                    NayutaSettings.KEY_FLICK_HINT -> keyboardView?.invalidate()
                    NayutaSettings.KEY_VIBRATE,
                    NayutaSettings.KEY_LIVE_DELAY,
                    NayutaSettings.KEY_SURFACE_RERANK,
                    NayutaSettings.KEY_AMBIGUOUS_FOCUS_BETA,
                    NayutaSettings.KEY_FLICK_SENSITIVITY,
                    NayutaSettings.KEY_AUTO_CAPITALIZE,
                    NayutaSettings.KEY_DOUBLE_SPACE_PERIOD,
                    NayutaSettings.KEY_SPACE_SWIPE_CURSOR,
                    NayutaSettings.KEY_DELETE_SWIPE_WORD,
                    NayutaSettings.KEY_AUTO_SWITCH_INPUT_TYPE -> Unit
                    // 予測候補の中身が変わるので出し直す
                    NayutaSettings.KEY_ENGLISH,
                    NayutaSettings.KEY_ENGLISH_PREDICTION -> updateEnglishPredictions()
                    // 上部バーの中身だけが変わるのでキーボードは作り直さない
                    NayutaSettings.KEY_ALPHABET_TOOLBAR -> updateTopBar()
                    NayutaSettings.KEY_ALPHABET_LAYOUT,
                    NayutaSettings.KEY_KANA_LAYOUT,
                    NayutaSettings.KEY_FLOATING_KANA_FLICK -> refreshKeyboardLayout()
                    else -> {
                        KeyboardColors.resolve(this)
                        setInputView(onCreateInputView())
                    }
                }
            }
        }

    override fun onCreate() {
        super.onCreate()
        NayutaSettings.init(this)
        // 入力内容を含むログを debug ビルドだけに出す（release では出さない）
        Logging.init(this)
        com.nayuta.ime.NayutaSettings.register(this, prefListener)
        sessionExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "nayuta-session").apply {
                isDaemon = true
                sessionThread = this
            }
        }
        alphabetController = AlphabetInputController(inputConnectionPort())
        windowStateStore = KeyboardWindowStateStore(this)
        windowState = windowStateStore.load()
        lastOrientationLandscape = isLandscapeOrientation()
        com.nayuta.ime.debug.DebugHooks.attachService(this)
    }

    /**
     * `InputConnection` を [EditorPort] に合わせる薄いアダプタ。
     *
     * 接続は入力欄の切り替えで差し替わるため、生成時に掴まず毎回
     * [currentInputConnection] を引き直す。
     */
    private fun inputConnectionPort(): EditorPort = object : EditorPort {
        override fun commitText(text: String) {
            currentInputConnection?.commitText(text, 1)
        }

        override fun textBeforeCursor(count: Int): String =
            currentInputConnection?.getTextBeforeCursor(count, 0)?.toString().orEmpty()

        override fun textAfterCursor(count: Int): String =
            currentInputConnection?.getTextAfterCursor(count, 0)?.toString().orEmpty()

        override fun deleteBeforeCursor(count: Int) {
            if (count <= 0) return
            val ic = currentInputConnection ?: return
            if (ic.deleteSurroundingText(count, 0)) return
            // WebView や一部カスタムエディタで deleteSurroundingText が効かない場合のフォールバック
            repeat(count) {
                ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_DEL))
                ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_DEL))
            }
        }

        override fun moveCursorHorizontal(steps: Int) {
            val direction = if (steps < 0) FlickDirection.LEFT else FlickDirection.RIGHT
            repeat(abs(steps)) { sendCursorKey(direction) }
        }
    }

    /** 現在の設定から英字入力用の設定スナップショットを作る。 */
    private fun currentAlphabetSettings(): AlphabetSettingsSnapshot = AlphabetSettingsSnapshot(
        autoCapitalize = NayutaSettings.autoCapitalizeEnabled,
        doubleSpacePeriod = NayutaSettings.doubleSpacePeriodEnabled,
        autoSwitchInputType = NayutaSettings.autoSwitchInputTypeEnabled,
    )

    override fun onDestroy() {
        val session = sessionId
        sessionId = NayutaRustBridge.INVALID_HANDLE
        if (session != NayutaRustBridge.INVALID_HANDLE) {
            runCatching { NayutaRustBridge.destroySession(session) }
        }
        sessionExecutor?.shutdownNow()
        sessionExecutor = null
        sessionThread = null
        uiHandler.removeCallbacksAndMessages(null)
        com.nayuta.ime.NayutaSettings.unregister(prefListener)
        com.nayuta.ime.debug.DebugHooks.detachService(this)
        super.onDestroy()
    }

    override fun onCreateInputView(): View {
        android.util.Log.d("NayutaInset", "onCreateInputView called")
        // 端末のダークモード設定を反映してから組む
        KeyboardColors.resolve(this)

        val root = FrameLayout(this).apply {
            clipChildren = false
            clipToPadding = false
        }

        // キーボード本体（上部バー＋キー面＋フローティングハンドル）を 1 枚のカードにまとめる。
        // ドッキング時は従来どおり全幅配置、フローティング時は角丸カードとして自由配置する。
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            clipChildren = false
            clipToPadding = false
            outlineProvider = ViewOutlineProvider.BACKGROUND
            // 最上段キーの押下バルーン・長押しポップアップを上へはみ出させるため切らない
            clipToOutline = false
        }

        // 端末によっては IME のウィンドウがナビゲーションバー（ジェスチャーバー）
        // の裏まで伸びて最下段のキーが隠れる。一方、窓がバーの上で止まっている
        // 端末（AQUOS など）では同じインセット値を足すと余白が二重になる。
        // 実際の画面座標で「重なっている分だけ」を補正する（フローティング時は
        // カードの Y クランプに使い、root には下パディングを入れない）。
        root.setOnApplyWindowInsetsListener { v, insets ->
            v.post { onRootBoundsOrInsetsChanged(v) }
            insets
        }
        root.addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
            v.post { onRootBoundsOrInsetsChanged(v) }
        }

        val candidates = CandidateView(this).apply {
            onCandidateSelected = { index, _ -> selectCandidate(index) }
        }
        val toolbar = AlphabetToolbarView(this).apply {
            onInsertText = { text -> onText(text) }
            onCursorMove = { direction -> onSpaceSwipeCursor(if (direction == FlickDirection.LEFT) -1 else 1) }
        }
        val dragStrip = buildFloatingDragStrip()
        val quickActions = KeyboardQuickActionsView(this).apply {
            onToggleFloating = { toggleFloatingMode() }
        }
        val keyboard = FlickKeyboardView(this).apply {
            listener = this@NayutaImeService
            setLayout(layoutFor(mode))
        }
        val handleBar = FloatingHandleBar(this).apply {
            listener = floatingHandleListener()
            visibility = View.GONE
        }

        // 候補バー・クイック記号バー・ドラッグ帯を重ねる領域（右端にアクション群を並べる）。
        // 候補や記号チップの横スクロールが右端ボタンへはみ出さないようここはクリップする
        // （押下バルーンは keyboardView 側からカード階層へ描くため影響を受けない）。
        val mainFrame = FrameLayout(this).apply {
            clipChildren = true
            clipToPadding = true
            addView(
                candidates,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT,
                ),
            )
            addView(
                toolbar,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT,
                ),
            )
            addView(
                dragStrip,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT,
                ),
            )
        }
        toolbar.visibility = View.GONE
        dragStrip.visibility = View.GONE

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            clipChildren = false
            clipToPadding = false
            addView(
                mainFrame,
                LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f),
            )
            addView(
                quickActions,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.MATCH_PARENT,
                ),
            )
        }
        topBar.visibility = View.GONE

        card.addView(
            topBar,
            // Gboard のサジェスチョン行と同じ 48dp（Material の最小タップ領域）
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(TabletLayoutPolicy.TOP_BAR_HEIGHT_DP.toInt()),
            ),
        )
        card.addView(
            keyboard,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )
        card.addView(
            handleBar,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        root.addView(
            card,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL,
            ),
        )

        rootFrame = root
        keyboardCard = card
        candidateView = candidates
        alphabetToolbarView = toolbar
        floatingDragStrip = dragStrip
        quickActionsView = quickActions
        topBarMainFrame = mainFrame
        topBarContainer = topBar
        floatingHandleBar = handleBar
        keyboardView = keyboard
        floatingPositionInitialized = false
        lastAppliedFloatingMode = null

        com.nayuta.ime.debug.DebugHooks.attachInputViews(keyboard, candidates)
        applyWindowModeLayout(force = true)
        updateTopBar()
        return root
    }

    /**
     * IME ウィンドウの配置をドッキング / フローティングへ合わせる。
     *
     * フローティング時はウィンドウ自体を画面全体へ広げつつ背景を透明にし、
     * [onComputeInsets] でカード領域だけをタッチ可能にする。
     */
    override fun onConfigureWindow(win: Window, isFullscreen: Boolean, isCandidatesOnly: Boolean) {
        super.onConfigureWindow(win, isFullscreen, isCandidatesOnly)
        applyImeWindowLayout(win)
    }

    /**
     * フローティング中は背後のアプリを押し上げず、カード外のタップを背後へ貫通させる。
     */
    override fun onComputeInsets(outInsets: Insets) {
        super.onComputeInsets(outInsets)
        if (!windowState.floating) return
        val root = rootFrame ?: return
        val card = keyboardCard ?: return
        val decor = window?.window?.decorView
        val decorHeight = decor?.height?.takeIf { it > 0 } ?: root.height.takeIf { it > 0 } ?: return

        outInsets.contentTopInsets = decorHeight
        outInsets.visibleTopInsets = decorHeight
        outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_REGION
        if (card.width <= 0 || card.height <= 0 || card.visibility != View.VISIBLE) {
            outInsets.touchableRegion.setEmpty()
            return
        }
        val loc = IntArray(2)
        card.getLocationInWindow(loc)
        outInsets.touchableRegion.set(
            loc[0],
            loc[1],
            loc[0] + card.width,
            loc[1] + card.height,
        )
    }

    /** インセット変化やレイアウトサイズ変化を受けたときの共通更新。 */
    private fun onRootBoundsOrInsetsChanged(v: View) {
        if (v.height <= 0 || v.width <= 0) return
        val sizeChanged = v.width != lastContainerWidthPx || v.height != lastContainerHeightPx
        lastContainerWidthPx = v.width
        lastContainerHeightPx = v.height

        if (windowState.floating) {
            if (v.paddingBottom != 0) v.setPadding(0, 0, 0, 0)
            if (sizeChanged || !floatingPositionInitialized) {
                applyFloatingCardLayout(recomputeFromNormalized = true)
            }
        } else {
            applyBottomInset(v)
            if (sizeChanged) {
                if (windowState.oneHandedActive) applyOneHandCardLayout() else applyDockedCardLayout()
            }
        }
        updateTopBar()
    }

    /**
     * ナビゲーションバーと重なっている分だけ下パディングを入れる（ドッキング時用）。
     *
     * IME のウィンドウは端末によって「画面下端まで伸びる」場合と
     * 「ナビゲーションバーの上で止まる」場合がある。実際の画面座標で
     * 重なりを測ることで、どちらでも余白が二重にならない。
     *
     * パディングが変わるときだけ `setPadding` する（レイアウトの再入を防ぐ）。
     */
    private fun applyBottomInset(v: View) {
        if (v.height <= 0 || windowState.floating) return
        val wanted = bottomSystemBarOverlapPx(v)
        if (v.paddingBottom != wanted) {
            v.setPadding(0, 0, 0, wanted)
            android.util.Log.d("NayutaInset", "docked pad=$wanted")
        }
    }

    /** View 下端とナビゲーションバーが重なっている高さ（px）。 */
    private fun bottomSystemBarOverlapPx(v: View): Int {
        val insets = v.rootWindowInsets ?: return 0
        val navBottom = if (Build.VERSION.SDK_INT >= 30) {
            insets.getInsets(WindowInsets.Type.systemBars()).bottom
        } else {
            @Suppress("DEPRECATION")
            insets.systemWindowInsetBottom
        }
        val screenH = screenHeightPx()
        if (screenH <= 0 || navBottom <= 0) return 0
        val loc = IntArray(2)
        v.getLocationOnScreen(loc)
        val viewBottom = loc[1] + v.height
        val navTop = screenH - navBottom
        // 重なりはナビゲーションバーの高さを超えない（座標が過渡状態でも暴れない）
        return (viewBottom - navTop).coerceIn(0, navBottom)
    }

    /** View 上端とステータスバーが重なっている高さ（px）。 */
    private fun topSystemBarOverlapPx(v: View): Int {
        val insets = v.rootWindowInsets ?: return 0
        val statusTop = if (Build.VERSION.SDK_INT >= 30) {
            insets.getInsets(WindowInsets.Type.systemBars()).top
        } else {
            @Suppress("DEPRECATION")
            insets.systemWindowInsetTop
        }
        if (statusTop <= 0) return 0
        val loc = IntArray(2)
        v.getLocationOnScreen(loc)
        return (statusTop - loc[1]).coerceIn(0, statusTop)
    }

    /** 画面の物理的な高さ（システムバーを含む）。 */
    private fun screenHeightPx(): Int {
        val wm = getSystemService(WindowManager::class.java) ?: return 0
        return if (Build.VERSION.SDK_INT >= 30) {
            wm.maximumWindowMetrics.bounds.height()
        } else {
            val dm = android.util.DisplayMetrics()
            @Suppress("DEPRECATION")
            wm.defaultDisplay.getRealMetrics(dm)
            dm.heightPixels
        }
    }

    /** 現在のコンテナ幅（px）。未計測時は画面幅へフォールバックする。 */
    private fun containerWidthPx(): Int =
        rootFrame?.width?.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels

    /** 現在の画面幅（dp）。 */
    private fun currentScreenWidthDp(): Float {
        val density = resources.displayMetrics.density
        if (density <= 0f) return 0f
        return containerWidthPx() / density
    }

    private fun isLandscapeOrientation(): Boolean =
        resources.configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        val landscape = newConfig.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE
        val orientationChanged = landscape != lastOrientationLandscape
        lastOrientationLandscape = landscape

        val wasDark = KeyboardColors.isDark
        val themeChanged = KeyboardColors.resolve(this) != wasDark
        if (themeChanged) {
            candidateView?.applyTheme()
            alphabetToolbarView?.applyTheme()
            quickActionsView?.applyTheme()
            floatingHandleBar?.applyTheme()
            floatingDragStrip?.setTextColor(KeyboardColors.keySubText)
            keyboardView?.applyTheme()
            applyWindowSurfaceStyle()
        }
        if (orientationChanged || rootFrame != null) {
            floatingPositionInitialized = false
            applyWindowModeLayout(force = orientationChanged)
            updateTopBar()
        }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        pendingSelectionEchoes = 0
        // 入力欄が変わったら、前の未確定は確定せずに捨てる
        submitSessionReset()
        // 入力欄の種類（メール / URL / パスワード / 数値）からモードと自動大文字化を決める
        val ctx = EditorContext.from(info)
        mode = alphabetController.onStartInput(ctx, mode, currentAlphabetSettings())
        // パスワード欄・シークレット欄は日本語入力を持ち込まない
        // （未確定読みを残さず、周辺文脈もエンジンへ渡さない）
        if (ctx.privateOrNoSuggestions) mode = KeyboardMode.ALPHABET
        alphabetToolbarView?.setFieldKind(ctx.fieldKind)
        // 入力欄が変わったので押下中・ダブルタップ履歴を持ち越さない
        keyboardView?.resetInputState()
        refreshKeyboardLayout()
        syncInputMode()
        updateEnglishPredictions()
        // 表示のたびにインセットとウィンドウ配置を取り直す（回転・分割画面・高さ変更への追従）
        reloadWindowStateIfChanged()
        applyWindowModeLayout(force = false)
        keyboardView?.rootView?.requestApplyInsets()
    }

    override fun onFinishInput() {
        super.onFinishInput()
        // フォーカスを外したら未確定は確定する（Rust 側の `focus_out`）
        val session = sessionId
        if (session != NayutaRustBridge.INVALID_HANDLE) {
            val generation = actionGeneration.incrementAndGet()
            runOnWorker {
                val update = NayutaRustBridge.focusOut(session)
                val snapshot = NayutaRustBridge.sessionSnapshot(session)
                uiHandler.post { applyResult(generation, listOf(update), snapshot) }
            }
        }
        cancelLiveConvert()
        currentInputConnection?.finishComposingText()
        lastPreeditText = ""
        pendingSelectionEchoes = 0
    }

    /**
     * ユーザーがテキスト欄を直接タップしてカーソルを動かしたときの追従処理。
     *
     * - ライブ変換 / 文節変換の最中: 未確定テキスト内のタップ位置から該当文節を選ぶ
     * - 英字直接入力モード中: 予測候補と自動大文字化を追従させる
     */
    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        super.onUpdateSelection(
            oldSelStart,
            oldSelEnd,
            newSelStart,
            newSelEnd,
            candidatesStart,
            candidatesEnd,
        )
        if (::alphabetController.isInitialized && directInputMode) {
            if (oldSelStart == newSelStart && oldSelEnd == newSelEnd) return
            // ダブルスペース時刻などを壊さず、自動大文字化と予測候補だけを追従させる
            if (alphabetController.syncAutoCapitalize(currentAlphabetSettings())) {
                refreshKeyboardLayout()
            }
            updateEnglishPredictions()
            return
        }
        val snapshot = lastSnapshot
        if (candidatesStart < 0 || candidatesEnd <= candidatesStart) return

        val totalLength = candidatesEnd - candidatesStart
        val relative = newSelStart - candidatesStart
        val matchesPreedit = lastPreeditText.isEmpty() || totalLength == lastPreeditText.length
        if (pendingSelectionEchoes > 0 &&
            matchesPreedit &&
            newSelStart == newSelEnd &&
            relative == totalLength
        ) {
            // 自分の `setComposingText` が末尾へ置いたカーソルのエコーは無視する
            pendingSelectionEchoes--
            return
        }
        if (!snapshot.isLiveConverted && !snapshot.isSegmentConverting) return
        // 古い `setComposingText` に対応する遅延エコーは範囲がずれているので無視する
        if (!matchesPreedit) return
        if (oldSelStart == newSelStart && oldSelEnd == newSelEnd) return
        if (pendingSelectionEchoes > 0) pendingSelectionEchoes = 0
        if (newSelStart !in candidatesStart..candidatesEnd) return
        if (relative < 0) return
        Logging.d("NayutaTap") { "selectSegment rel=$relative len=$totalLength" }
        submitSessionAction(InputActions.selectSegmentAtSurfaceOffset(relative, true))
    }

    /** 横画面でも全画面抽出モードにはしない（キーボードのみ表示）。 */
    override fun onEvaluateFullscreenMode(): Boolean = false

    /**
     * 物理キーボード（Bluetooth / USB / 折りたたみ端末）のキーを Rust の
     * `InputAction::Key` へ写す。
     *
     * セッションが握った（`handled == true`）ときだけ消費し、それ以外は
     * アプリへそのまま渡す。Ctrl / Alt / Meta 付きのショートカットには触れない。
     */
    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        if (event.isCtrlPressed || event.isAltPressed || event.isMetaPressed) {
            return super.onKeyDown(keyCode, event)
        }
        // 戻るキー: 未確定があればまずそれを捨てる。空なら通常どおり閉じる。
        if (keyCode == KeyEvent.KEYCODE_BACK) {
            if (!lastSnapshot.isComposing) return super.onKeyDown(keyCode, event)
            return processActionSync(InputActions.key("Escape"))?.handled == true
        }
        val action = keyAction(event) ?: return super.onKeyDown(keyCode, event)
        return processActionSync(action)?.handled == true
    }

    /** Android のキーイベントを `KeyEvent`（`KeyCode` + `Modifiers`）の JSON へ写す。 */
    private fun keyAction(event: KeyEvent): String? {
        val shift = event.isShiftPressed
        val code = when (event.keyCode) {
            KeyEvent.KEYCODE_SPACE -> "Space"
            KeyEvent.KEYCODE_ENTER, KeyEvent.KEYCODE_NUMPAD_ENTER -> "Enter"
            KeyEvent.KEYCODE_DEL -> "Backspace"
            KeyEvent.KEYCODE_FORWARD_DEL -> "Delete"
            KeyEvent.KEYCODE_ESCAPE -> "Escape"
            KeyEvent.KEYCODE_TAB -> "Tab"
            KeyEvent.KEYCODE_DPAD_LEFT -> "Left"
            KeyEvent.KEYCODE_DPAD_RIGHT -> "Right"
            KeyEvent.KEYCODE_DPAD_UP -> "Up"
            KeyEvent.KEYCODE_DPAD_DOWN -> "Down"
            KeyEvent.KEYCODE_PAGE_UP -> "PageUp"
            KeyEvent.KEYCODE_PAGE_DOWN -> "PageDown"
            KeyEvent.KEYCODE_MOVE_HOME -> "Home"
            KeyEvent.KEYCODE_MOVE_END -> "End"
            KeyEvent.KEYCODE_F6 -> "F6"
            KeyEvent.KEYCODE_F7 -> "F7"
            KeyEvent.KEYCODE_F8 -> "F8"
            KeyEvent.KEYCODE_F9 -> "F9"
            KeyEvent.KEYCODE_F10 -> "F10"
            KeyEvent.KEYCODE_MUHENKAN -> "Muhenkan"
            KeyEvent.KEYCODE_HENKAN -> "Henkan"
            KeyEvent.KEYCODE_KATAKANA_HIRAGANA -> "HiraganaKatakana"
            KeyEvent.KEYCODE_EISU -> "Eisu"
            else -> null
        }
        if (code != null) return InputActions.key(code, shift = shift)

        val unicode = event.unicodeChar
        if (unicode == 0) return null
        val raw = unicode.toChar()
        if (raw.isISOControl()) return null
        // Shift + 英字は「大文字の指定」ではなく英字入力の合図なので、
        // Desktop と同じく小文字 + `shift` で渡す（Rust 側の判定と揃える）。
        val ch = if (shift && raw.isUpperCase()) raw.lowercaseChar() else raw
        return InputActions.keyChar(ch, shift = shift)
    }

    // ------------------------------------------------------------------
    // キーボードからの入力
    // ------------------------------------------------------------------

    override fun onText(text: String) {
        // かな入力がローマ字配列（#58）なら、英字キーをセッションへ流してかなにする。
        if (romajiInputActive) {
            submitRomajiText(text)
            return
        }
        // 英字・記号・数字は日本語の未確定読み・変換を通さず直接コミットする
        if (directInputMode) {
            commitDirectText(text)
            return
        }
        submitSessionAction(InputActions.insertKana(text))
    }

    /**
     * タッチ境界・フリック閾値際の曖昧な入力（代替候補付き）。
     *
     * - かなローマ字配列: ASCII 1 文字の代替だけを `KeyAmbiguous` で流す
     * - 直接入力（英字・記号・数字）: 代替候補は使わず primary だけをコミットする
     * - かな 12 キーフリック: `InsertKanaAmbiguous` でセッションへ流す
     */
    override fun onTextAmbiguous(primary: String, alts: List<SoftKeyAlt>) {
        if (romajiInputActive) {
            submitRomajiAmbiguous(primary, alts)
            return
        }
        if (directInputMode) {
            commitDirectText(primary)
            return
        }
        submitSessionAction(InputActions.insertKanaAmbiguous(primary, alts))
    }

    /**
     * かなページの英字キーをローマ字として流すときの曖昧入力（[submitRomajiText] と同じ経路）。
     *
     * primary が 1 文字で制御文字でないときだけ、1 文字の英字の代替候補を
     * 小文字化して `KeyAmbiguous` で送る。それ以外・候補が無いときは [onText] に
     * フォールバックする。Shift の扱い（小文字 + shift フラグ・手動 Shift の消費）は
     * [submitRomajiText] と揃える。
     */
    private fun submitRomajiAmbiguous(primary: String, alts: List<SoftKeyAlt>) {
        val ch = primary.singleOrNull()
        if (ch == null || ch.isISOControl()) {
            onText(primary)
            return
        }
        val primaryLower = ch.lowercaseChar().toString()
        val byText = LinkedHashMap<String, Int>()
        for (alt in alts) {
            if (alt.text.length != 1 || !alt.text[0].isLetter()) continue
            val lower = alt.text.lowercase()
            if (lower == primaryLower) continue
            val prev = byText[lower]
            if (prev == null || alt.penalty < prev) byText[lower] = alt.penalty
        }
        if (byText.isEmpty()) {
            onText(primary)
            return
        }
        val shift = alphabetController.shiftIsManual || ch.isUpperCase()
        val altList = byText.entries
            .sortedBy { it.value }
            .map { SoftKeyAlt(it.key, it.value) }
        submitSessionAction(InputActions.keyCharAmbiguous(ch.lowercaseChar(), altList, shift = shift))
        // ローマ字入力は onDirectText を通らないので、1 文字ぶんの手動 Shift をここで消費する。
        if (alphabetController.consumeManualShift(currentAlphabetSettings())) refreshKeyboardLayout()
        updateTopBar()
    }

    /**
     * 直接入力（日本語の未確定読みを通さない）扱いか。
     *
     * かな入力がローマ字配列（#58）のときは、かなページの英字キーでも日本語入力として
     * 扱うので直接入力にしない（スペース＝変換、⌫＝未確定の削除、候補バー表示などが
     * フリックと同じ経路になる）。
     */
    private val directInputMode: Boolean
        get() = mode.isDirectInput && !romajiInputActive

    /**
     * かな入力がローマ字配列か（#58）。
     *
     * 有効なかな配列が QWERTY / Dvorak のとき、かなページの文字キーは
     * `InputAction::Key(KeyChar)` として流し、Rust のローマ字テーブルでかなに変換する。
     * フリック（既定、または `floating_kana_flick` 有効時のフローティング表示）では
     * キーがかなを直接出すので、従来どおり `InsertKana` の経路になる。
     */
    private val romajiInputActive: Boolean
        get() = mode == KeyboardMode.KANA && kanaArrangement() != KanaArrangement.FLICK

    /**
     * かなページの英字キーをローマ字としてセッションへ流す（#58）。
     *
     * 物理キーボードの [onKeyDown] と同じく「小文字 + shift」で渡し、かなへの変換は
     * `nayuta-session` のローマ字テーブルに任せる。配列（QWERTY / Dvorak）はキーが
     * どの文字を出すかだけの違いなので、同じ経路で Dvorak でも日本語が打てる。
     */
    private fun submitRomajiText(text: String) {
        // 自動大文字化（文頭の Shift）はローマ字入力では無視する。ユーザーが押した
        // Shift だけを渡し、その場合は Desktop と同じく一時英字（`shift_latin`）に入る。
        val shift = alphabetController.shiftIsManual
        val actions = text.mapNotNull { ch ->
            if (ch.isISOControl()) {
                null
            } else {
                InputActions.keyChar(ch.lowercaseChar(), shift = shift || ch.isUpperCase())
            }
        }
        if (actions.isEmpty()) return
        submitSessionActionChain(actions)
        // ローマ字入力は onDirectText を通らないので、1 文字ぶんの手動 Shift をここで消費する。
        if (alphabetController.consumeManualShift(currentAlphabetSettings())) refreshKeyboardLayout()
        updateTopBar()
    }

    /**
     * 長押しポップアップで選ばれた文字列の入力。
     *
     * 英字・記号・数字では通常の 1 文字入力と同じ扱い（自動大文字化・予測候補を更新する）。
     */
    override fun onPopupText(text: String) {
        // 長押しポップアップの文字（アクセント記号など）はローマ字を通さず直接入れる。
        if (!mode.isDirectInput) {
            onText(text)
            return
        }
        commitDirectText(text)
    }

    /**
     * 直接入力モード（英字・記号・数字）での 1 文字入力。
     *
     * Shift・自動大文字化は [AlphabetInputController] が判断する。
     */
    private fun commitDirectText(text: String) {
        if (alphabetController.onDirectText(text, currentAlphabetSettings())) {
            refreshKeyboardLayout()
        }
        updateEnglishPredictions()
    }

    /**
     * ダブルタップ（例: 、 → 。）。
     *
     * Rust の未確定読みのカーソル前が [removeLast] と一致するときだけ、
     * `Backspace` を [removeLast] の長さぶん送ってから [insert] を入れ直す。
     */
    override fun onDoubleTapText(removeLast: String, insert: String) {
        if (directInputMode) return
        val len = removeLast.length
        if (len == 0) return
        val snapshot = lastSnapshot
        if (snapshot.cursor < len || snapshot.cursor > snapshot.reading.length) return
        val start = snapshot.cursor - len
        if (snapshot.reading.substring(start, snapshot.cursor) != removeLast) return
        val actions = ArrayList<String>(len + 1)
        repeat(len) { actions.add(InputActions.backspace) }
        actions.add(InputActions.insertKana(insert))
        submitSessionActionChain(actions)
    }

    override fun onDelete() {
        // 直接入力モード（英字・記号・数字）では、自動大文字化を見直しながら 1 文字消す
        if (directInputMode) {
            if (alphabetController.onDirectDelete(currentAlphabetSettings())) {
                refreshKeyboardLayout()
            }
            updateEnglishPredictions()
            return
        }
        // 未確定があれば Rust が読み / 文節を削り、無ければハンドラで 1 文字消す
        submitSessionAction(InputActions.backspace, onUnhandled = { deleteOneCharBeforeCursor() })
    }

    /**
     * `⌫` の左スワイプ。
     *
     * - 英字・記号: 直前の単語を削除する
     * - かな入力・変換中: 未確定をまとめて捨てる（読みを打ち直すときに `⌫` を連打しなくて済む）
     * - かな入力で未確定が無い: 通常の 1 文字削除
     */
    override fun onDeleteWord() {
        if (directInputMode) {
            val result = alphabetController.onDeleteWord(currentAlphabetSettings())
            if (result.layoutChanged) refreshKeyboardLayout()
            updateEnglishPredictions()
            return
        }
        if (lastSnapshot.isComposing) {
            submitSessionReset(eraseComposing = true)
            return
        }
        submitSessionAction(InputActions.backspace, onUnhandled = { deleteOneCharBeforeCursor() })
    }

    /** 「変換」キーの上フリック: 文節変換中に 1 つ前の候補へ戻る。 */
    override fun onPreviousCandidate() {
        if (directInputMode) return
        submitSessionAction(InputActions.previousCandidate)
    }

    override fun onConvert() {
        // 英字・記号では変換キーはスペースとして働く（未確定の読みは持ち込まない）
        if (directInputMode) {
            commitDirectSpace()
            return
        }
        // 変換する読みが無ければ、空白キーとして半角スペースを入れる（Gboard と同じ）。
        submitSessionAction(InputActions.convert, onUnhandled = { commitSpaceWhenIdle() })
    }

    override fun onSpace() {
        // 英字・記号では未確定の読みを確定してから半角スペースを直接入れる（数字には元々スペースキーが無い）
        if (directInputMode) {
            commitDirectSpace()
            return
        }
        // かな入力中は空白キー = 変換（文節ごとの変換へ入る）。Rust 側が同じ規則で扱う。
        submitSessionAction(InputActions.convert, onUnhandled = { commitSpaceWhenIdle() })
    }

    /**
     * 変換する読みが無いときの空白入力をアプリへ渡す。
     *
     * Rust の `Convert` は `Idle` で `handled=false` を返すので、そのときだけ
     * 半角スペースをコミットする（未確定があるときは Rust の状態を壊さないため何もしない）。
     */
    private fun commitSpaceWhenIdle() {
        if (lastSnapshot.isComposing) return
        currentInputConnection?.commitText(" ", 1)
    }

    private fun commitDirectSpace() {
        if (alphabetController.onDirectSpace(currentAlphabetSettings())) {
            refreshKeyboardLayout()
        }
        updateEnglishPredictions()
    }

    /**
     * カーソル・文節伸縮。
     *
     * - 文節変換中: 左右は区切りの伸縮、上下は注目文節の移動
     * - 読み入力 / ライブ変換中: 左右は読みの中のカーソル移動、上下は確定してアプリへ
     * - それ以外: アプリへ矢印キーを送る
     */
    override fun onCursorMove(direction: FlickDirection) {
        if (direction == FlickDirection.CENTER) return
        if (directInputMode) {
            sendCursorKey(direction)
            return
        }
        val snapshot = lastSnapshot
        if (snapshot.isSegmentConverting) {
            when (direction) {
                FlickDirection.LEFT -> submitSessionAction(InputActions.resizeSegment(-1))
                FlickDirection.RIGHT -> submitSessionAction(InputActions.resizeSegment(1))
                FlickDirection.UP -> submitSessionAction(InputActions.focusSegment(-1))
                FlickDirection.DOWN -> submitSessionAction(InputActions.focusSegment(1))
                FlickDirection.CENTER -> Unit
            }
            return
        }
        if (snapshot.isComposing) {
            when (direction) {
                FlickDirection.LEFT -> submitSessionAction(InputActions.moveComposingCursor(-1))
                FlickDirection.RIGHT -> submitSessionAction(InputActions.moveComposingCursor(1))
                // 読みを離れるので、かなのまま確定してからアプリ側のカーソルを動かす
                FlickDirection.UP,
                FlickDirection.DOWN -> submitSessionAction(
                    InputActions.commit,
                    onApplied = { sendCursorKey(direction) },
                )

                FlickDirection.CENTER -> Unit
            }
            return
        }
        sendCursorKey(direction)
    }

    /** 確定済みテキストのカーソルを上下左右に動かす。 */
    private fun sendCursorKey(direction: FlickDirection) {
        val ic = currentInputConnection ?: return
        val code = when (direction) {
            FlickDirection.LEFT -> KeyEvent.KEYCODE_DPAD_LEFT
            FlickDirection.RIGHT -> KeyEvent.KEYCODE_DPAD_RIGHT
            FlickDirection.UP -> KeyEvent.KEYCODE_DPAD_UP
            FlickDirection.DOWN -> KeyEvent.KEYCODE_DPAD_DOWN
            FlickDirection.CENTER -> return
        }
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, code))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, code))
    }

    /**
     * ✓ / Enter。
     *
     * - 日本語の未確定があれば **確定だけ** 行う（`InputAction::Commit`）。
     *   Rust が `handled == false` を返したときだけ、通常の Enter として振る舞う。
     * - 直接入力なら通常どおり Enter（単一行の入力欄はエディタアクション、複数行は改行）。
     */
    override fun onEnter() {
        if (directInputMode) {
            enterAction()
            return
        }
        submitSessionAction(InputActions.commit, onUnhandled = { enterAction() })
    }

    /**
     * アプリ側の Enter（改行 or エディタアクション）。
     *
     * 複数行の入力欄は、アプリが `IME_ACTION_SEND` 等を宣言していても改行を入れる。
     * Discord のように複数行の入力欄へ送信アクションを宣言するアプリは、
     * アクションを実行すると「改行しようとすると送信になる」（#72）。
     */
    private fun enterAction() {
        val ic = currentInputConnection ?: return
        val editorContext = EditorContext.from(currentInputEditorInfo)
        val action = currentInputEditorInfo?.imeOptions?.and(EditorInfo.IME_MASK_ACTION) ?: 0
        if (!editorContext.multiline &&
            action != EditorInfo.IME_ACTION_NONE &&
            action != EditorInfo.IME_ACTION_UNSPECIFIED
        ) {
            ic.performEditorAction(action)
            if (directInputMode) updateEnglishPredictions()
            return
        }
        insertNewline(ic, editorContext.multiline)
        // 改行後は新しい行の文頭なので、英字の自動大文字化を評価し直す。
        // sendKeyEvent はエディタ側で非同期に処理されるため、次フレームでも再評価する。
        if (directInputMode) {
            if (alphabetController.onAfterEnter(currentAlphabetSettings())) {
                refreshKeyboardLayout()
            }
            updateEnglishPredictions()
            uiHandler.post {
                if (!directInputMode) return@post
                if (alphabetController.onAfterEnter(currentAlphabetSettings())) {
                    refreshKeyboardLayout()
                }
                updateEnglishPredictions()
            }
        }
    }

    /**
     * 本文へ改行を入れる。
     *
     * 複数行の入力欄は改行を「文字」として差し込む。`KEYCODE_ENTER` のキーイベントを
     * 送ると、Discord 等のアプリ側の Enter ハンドラに拾われて送信になってしまう（#72）。
     * 単一行の欄と、文字の差し込みを拒否された場合は従来どおりキーイベントで送る。
     */
    private fun insertNewline(ic: InputConnection, multiline: Boolean) {
        if (multiline && ic.commitText("\n", 1)) return
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
    }

    /** Shift 単押し（1 文字だけ大文字 → もう一度で解除）。 */
    override fun onShift() {
        alphabetController.onShiftTap()
        refreshKeyboardLayout()
    }

    /** Shift ダブルタップによる CapsLock の切り替え。 */
    override fun onCapsLock() {
        alphabetController.onCapsLockToggle()
        refreshKeyboardLayout()
    }

    /**
     * スペースバーの左右スワイプによるカーソル移動（負=左、正=右）。
     *
     * - 英字・記号: エディタのカーソル（＋自動大文字化の再評価）
     * - かなローマ字ページ: 文節変換中は注目文節、読み入力中は読みの中、未確定が無ければ
     *   エディタのカーソルを動かす（英字ページと同じ操作で日本語も直せる）
     */
    override fun onSpaceSwipeCursor(steps: Int) {
        if (steps == 0) return
        if (!directInputMode) {
            val snapshot = lastSnapshot
            when {
                snapshot.isSegmentConverting -> {
                    val delta = if (steps < 0) -1 else 1
                    repeat(abs(steps)) { submitSessionAction(InputActions.focusSegment(delta)) }
                }

                snapshot.isComposing -> {
                    submitSessionAction(InputActions.moveComposingCursor(steps))
                }

                else -> sendCursorKey(if (steps < 0) FlickDirection.LEFT else FlickDirection.RIGHT)
            }
            return
        }
        if (alphabetController.onSpaceSwipeCursor(steps, currentAlphabetSettings())) {
            refreshKeyboardLayout()
        }
        updateEnglishPredictions()
    }

    /**
     * 記号 1 ページ目 ⇄ 2 ページ目の切替。
     *
     * 記号ページ同士の往復では [AlphabetInputController.onUserModeChanged] を
     * 呼ばない（呼ぶと Shift と「最後に選んだ英字/かな」が潰れるため）。
     */
    override fun onSymbolPage2Toggle() {
        mode = if (mode == KeyboardMode.SYMBOL_2) KeyboardMode.SYMBOL else KeyboardMode.SYMBOL_2
        refreshKeyboardLayout()
        updateEnglishPredictions()
    }

    override fun onNumberToggle() {
        mode = if (mode == KeyboardMode.NUMBER) KeyboardMode.KANA else KeyboardMode.NUMBER
        applyUserMode()
    }

    /** 英字 → 数字・記号ページ。 */
    override fun onSymbolToggle() {
        mode = KeyboardMode.SYMBOL
        applyUserMode()
    }

    /** 数字・記号ページ → 英字。 */
    override fun onAlphabetToggle() {
        mode = KeyboardMode.ALPHABET
        applyUserMode()
    }

    override fun onKanaToggle() {
        mode = KeyboardMode.KANA
        applyUserMode()
    }

    override fun onModeToggle() {
        mode = mode.toggled()
        applyUserMode()
    }

    /**
     * ユーザーが手動でモードを切り替えた後の共通処理。
     *
     * コントローラへ通知して Shift / 最後に選んだモードを整合させ、
     * Rust セッションの入力モードも切り替える（未確定は Rust が確定する）。
     */
    private fun applyUserMode() {
        alphabetController.onUserModeChanged(mode, currentAlphabetSettings())
        refreshKeyboardLayout()
        syncInputMode()
        updateEnglishPredictions()
    }

    // ------------------------------------------------------------------
    // ゛゜小
    // ------------------------------------------------------------------

    override fun onTransformPrevious() =
        transformKana(KanaTransform.CYCLE, InputActions.cycleKanaMark)

    override fun onSmallPrevious() =
        transformKana(KanaTransform.SMALL, InputActions.applySmall)

    override fun onDakutenPrevious() =
        transformKana(KanaTransform.DAKUTEN, InputActions.insertKana(KanaMarks.DAKUTEN))

    override fun onHandakutenPrevious() =
        transformKana(KanaTransform.HANDAKUTEN, InputActions.insertKana(KanaMarks.HANDAKUTEN))

    /**
     * 「゛゜小」キーの共通処理。
     *
     * 未確定があればセッションへアクションを流し、`handled == false`（＝確定済み
     * テキストしか無い）なら [InputConnection] の直前 1 文字を Rust の
     * `nativeTransformKanaChar` で置き換える。これで確定済みの文字も連打で巡回する。
     */
    private fun transformKana(kind: KanaTransform, action: String) {
        if (directInputMode) {
            transformCommittedChar(kind)
            return
        }
        if (!lastSnapshot.isComposing) {
            transformCommittedChar(kind)
            return
        }
        submitSessionAction(action, onUnhandled = { transformCommittedChar(kind) })
    }

    /** 確定済みテキストの直前 1 文字を [kind] で置き換える。 */
    private fun transformCommittedChar(kind: KanaTransform) {
        val ic = currentInputConnection ?: return
        val before = ic.getTextBeforeCursor(1, 0)?.toString().orEmpty()
        if (before.length != 1) return
        val next = NayutaRustBridge.transformKanaChar(before, kind)
        if (next.isEmpty() || next == before) return
        ic.deleteSurroundingText(1, 0)
        ic.commitText(next, 1)
    }

    // ------------------------------------------------------------------
    // 表示（レイアウト・上部バー）
    // ------------------------------------------------------------------

    /**
     * 現在のモードに応じたレイアウト。
     *
     * 英字・記号は Shift 状態・数字行・入力欄の用途・英字配列の設定（QWERTY / Dvorak /
     * 12 キーフリック）を反映する（かな・数字テンキーは従来のフリック配列のまま）。
     */
    private fun layoutFor(mode: KeyboardMode): KeyboardLayout = KeyboardLayouts.forMode(
        mode = mode,
        shiftState = alphabetController.shiftState,
        numberRow = NayutaSettings.numberRowEnabled,
        editorContext = alphabetController.editorContext,
        arrangement = alphabetArrangement(),
        kanaArrangement = kanaArrangement(),
        isComposing = lastSnapshot.isComposing,
        isSegmentConverting = lastSnapshot.isSegmentConverting,
    )

    /** 設定値から英字配列を決める。 */
    private fun alphabetArrangement(): AlphabetArrangement = when (NayutaSettings.alphabetLayoutMode) {
        NayutaSettings.ALPHABET_LAYOUT_TWELVE_KEY -> AlphabetArrangement.TWELVE_KEY
        NayutaSettings.ALPHABET_LAYOUT_DVORAK -> AlphabetArrangement.DVORAK
        else -> AlphabetArrangement.QWERTY
    }

    /**
     * 現在の表示状態と設定値からかな入力の配列を決める。
     *
     * `floating_kana_flick` がオンかつフローティング表示中は、既定の `kana_layout`
     * に関わらず 12 キーフリックを使う。それ以外は設定に従う。
     */
    private fun kanaArrangement(): KanaArrangement {
        if (windowState.floating && NayutaSettings.floatingKanaFlickEnabled) {
            return KanaArrangement.FLICK
        }
        return when (NayutaSettings.kanaLayoutMode) {
            NayutaSettings.KANA_LAYOUT_QWERTY -> KanaArrangement.QWERTY
            NayutaSettings.KANA_LAYOUT_DVORAK -> KanaArrangement.DVORAK
            else -> KanaArrangement.FLICK
        }
    }

    /**
     * 現在のモード・Shift 状態でキーボードを作り直す。
     *
     * @param keepPress ラベルだけが変わるとき（未確定の有無・文節変換中の切り替え）は
     *   `true`。押下中の指の入力を取りこぼさない。
     */
    private fun refreshKeyboardLayout(keepPress: Boolean = false) {
        layoutComposing = lastSnapshot.isComposing
        layoutSegmentConverting = lastSnapshot.isSegmentConverting
        keyboardView?.setLayout(layoutFor(mode), keepPress = keepPress)
        if (windowState.floating) {
            updateFloatingDragStripLabel()
        }
        updateTopBar()
    }

    /**
     * 未確定の有無・文節変換中かどうかが変わったときだけキー配列を作り直す。
     *
     * かな 12 キーの `変換 / 空白`、Enter の `確定 / 送信・改行`、かなローマ字の
     * `変換 / 日本語` は未確定の有無で、`◀` `▶` のフリックヒントは文節変換中かで
     * 変わる。本体の高さは全モードで一定なので、組み直してもキーの位置は動かない。
     */
    private fun syncComposingLabels() {
        if (layoutComposing == lastSnapshot.isComposing &&
            layoutSegmentConverting == lastSnapshot.isSegmentConverting
        ) {
            return
        }
        refreshKeyboardLayout(keepPress = true)
    }

    /**
     * 上部 48dp バーの表示を現在の状態へ合わせる。
     *
     * - スマホ幅かつ非フローティング: 従来どおり候補・英字記号バーが無ければ帯ごと畳む
     * - タブレット幅またはフローティング中: 切替ボタンにいつでも触れるよう帯を常設する
     *
     * 帯を出しているときは [FlickKeyboardView.topOverflowAllowancePx] に 48dp を渡し、
     * 最上段キーの長押しポップアップが帯へはみ出せるようにする。
     */
    private fun updateTopBar() {
        val bar = topBarContainer ?: return
        val candidatesView = candidateView ?: return
        val toolbar = alphabetToolbarView
        val dragStrip = floatingDragStrip
        val quickActions = quickActionsView

        val isFloating = windowState.floating
        val isWide = TabletLayoutPolicy.isWideWidth(currentScreenWidthDp())
        val keepTopBarVisible = isFloating || isWide
        val hasEnglishCandidates = directInputMode && englishCandidates.isNotEmpty()
        var showingPrimary = false

        when {
            !directInputMode -> {
                toolbar?.visibility = View.GONE
                val hasCandidates = candidateBarHasItems()
                candidatesView.visibility = if (hasCandidates) View.VISIBLE else View.GONE
                showingPrimary = hasCandidates
            }

            hasEnglishCandidates -> {
                candidatesView.visibility = View.VISIBLE
                toolbar?.visibility = View.GONE
                showingPrimary = true
            }

            toolbar != null && NayutaSettings.alphabetToolbarEnabled -> {
                candidatesView.visibility = View.GONE
                toolbar.visibility = View.VISIBLE
                showingPrimary = true
            }

            else -> {
                candidatesView.visibility = View.GONE
                toolbar?.visibility = View.GONE
                showingPrimary = false
            }
        }

        if (keepTopBarVisible) {
            if (isFloating) {
                updateFloatingDragStripLabel()
                dragStrip?.visibility = if (showingPrimary) View.GONE else View.VISIBLE
            } else {
                // ドッキング時は空バーにモード名や区切り線を出さず、右端のフローティング切替アイコンだけ残す。
                dragStrip?.visibility = View.GONE
            }
            quickActions?.visibility = View.VISIBLE
            val showBarChrome = isFloating || showingPrimary
            quickActions?.useTransparentBackground = isFloating || !showingPrimary
            quickActions?.showChrome = showBarChrome
            quickActions?.updateState(floating = isFloating)
            bar.visibility = View.VISIBLE
        } else {
            dragStrip?.visibility = View.GONE
            quickActions?.visibility = View.GONE
            bar.visibility = if (showingPrimary) View.VISIBLE else View.GONE
        }

        keyboardView?.topOverflowAllowancePx =
            if (bar.visibility == View.VISIBLE) {
                dp(TabletLayoutPolicy.TOP_BAR_HEIGHT_DP.toInt()).toFloat()
            } else {
                0f
            }
    }

    // ------------------------------------------------------------------
    // タブレット最適化・フローティングモード
    // ------------------------------------------------------------------

    /** フローティングモードを ON / OFF 切り替える。 */
    internal fun toggleFloatingMode() {
        setFloatingMode(!windowState.floating)
    }

    /** フローティングモードを明示的に設定して保存・再レイアウトする。 */
    internal fun setFloatingMode(enabled: Boolean) {
        if (windowState.floating == enabled) return
        windowState = windowState.copy(floating = enabled)
        windowStateStore.save(windowState)
        floatingPositionInitialized = false
        // フローティング切替でかな配列が変わる場合がある（floating_kana_flick）
        keyboardView?.setLayout(layoutFor(mode))
        applyWindowModeLayout(force = true)
        updateTopBar()
        refreshInsets()
    }

    /** フローティングの位置・サイズを既定値へ戻す。 */
    private fun resetFloatingGeometry() {
        windowState = windowState.withResetFloatingGeometry()
        windowStateStore.save(windowState)
        floatingPositionInitialized = false
        applyFloatingCardLayout(recomputeFromNormalized = true)
        refreshInsets()
    }

    /**
     * 片手モードの寄せ先を設定して保存・再レイアウトする。
     *
     * 片手モードはフローティングと排他。片手を選んだらフローティングは解除する
     * （逆にフローティングを ON にしたときは寄せ先の設定値を残しておき、
     * フローティングを OFF に戻したときに復帰させる）。
     */
    internal fun setOneHandSide(side: OneHandSide) {
        if (windowState.oneHandSide == side && !windowState.floating) return
        windowState = windowState.copy(
            oneHandSide = side,
            floating = if (side == OneHandSide.NONE) windowState.floating else false,
        )
        windowStateStore.save(windowState)
        floatingPositionInitialized = false
        applyWindowModeLayout(force = true)
        updateTopBar()
        refreshInsets()
    }

    /**
     * ウィンドウ配置をストアから読み直す。
     *
     * 片手モードは設定画面（別プロセス）から変えられるので、表示のたびに読み直して
     * 反映する。フローティングのドラッグ位置は自プロセスが正なので、値が同じときは
     * 何もしない（毎回 `floatingPositionInitialized` を落とすと位置が飛ぶ）。
     */
    private fun reloadWindowStateIfChanged() {
        if (!::windowStateStore.isInitialized) return
        val stored = windowStateStore.load()
        if (stored == windowState) return
        val placementChanged = stored.oneHandedActive != windowState.oneHandedActive ||
            stored.oneHandSide != windowState.oneHandSide
        windowState = stored
        if (placementChanged) {
            floatingPositionInitialized = false
            lastAppliedFloatingMode = null
        }
    }

    /** 現在の状態に応じてウィンドウ・背景・カード配置を反映する。 */
    private fun applyWindowModeLayout(force: Boolean = false) {
        val floating = windowState.floating
        val modeChanged = force || lastAppliedFloatingMode != floating
        lastAppliedFloatingMode = floating

        val root = rootFrame ?: return
        val handle = floatingHandleBar
        val keyboard = keyboardView

        window?.window?.let { win -> applyImeWindowLayout(win) }
        applyWindowSurfaceStyle()

        if (floating) {
            if (root.paddingBottom != 0) root.setPadding(0, 0, 0, 0)
            root.minimumHeight = screenHeightPx().coerceAtLeast(0)
            val currentLp = root.layoutParams
            if (currentLp != null) {
                currentLp.height = ViewGroup.LayoutParams.MATCH_PARENT
                root.layoutParams = currentLp
            } else {
                root.layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
            }
            handle?.visibility = View.VISIBLE
            keyboard?.rowUnitDpOverride = TabletLayoutPolicy.floatingRowUnitDp(
                baseRowUnitDp = NayutaSettings.rowUnitDp,
                heightScale = windowState.floatingHeightScale,
            )
            if (modeChanged) applyFloatingCardLayout(recomputeFromNormalized = true)
        } else {
            root.minimumHeight = 0
            val currentLp = root.layoutParams
            if (currentLp != null) {
                currentLp.height = ViewGroup.LayoutParams.WRAP_CONTENT
                root.layoutParams = currentLp
            } else {
                root.layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
            handle?.visibility = View.GONE
            if (windowState.oneHandedActive) {
                // 片手モードは幅を詰めるので、高さを少し戻して 1 キーあたりの面積を保つ
                keyboard?.rowUnitDpOverride = TabletLayoutPolicy.oneHandRowUnitDp(
                    baseRowUnitDp = NayutaSettings.rowUnitDp,
                )
                applyOneHandCardLayout()
            } else {
                keyboard?.rowUnitDpOverride = null
                applyDockedCardLayout()
            }
            applyBottomInset(root)
        }
        root.requestLayout()
        refreshInsets()
    }

    /** IME ウィンドウの寸法・背景を現在モードに合わせる。 */
    private fun applyImeWindowLayout(win: Window) {
        if (windowState.floating) {
            win.setLayout(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT,
            )
            win.setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
        } else {
            win.setLayout(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
            )
        }
    }

    /** カード・バー・背景の色と角丸・影をモードとテーマへ合わせる。 */
    private fun applyWindowSurfaceStyle() {
        val root = rootFrame ?: return
        val card = keyboardCard ?: return
        val topBar = topBarContainer ?: return
        val floating = windowState.floating

        candidateView?.useTransparentBackground = floating
        alphabetToolbarView?.useTransparentBackground = floating
        quickActionsView?.useTransparentBackground = floating || !isTopBarShowingPrimary()
        keyboardView?.useTransparentBackground = floating

        if (floating) {
            val radiusPx = dpFloat(TabletLayoutPolicy.FLOATING_CORNER_RADIUS_DP)
            val strokeColor = if (floatingDragActive) {
                KeyboardColors.keySubTextActive
            } else {
                KeyboardColors.divider
            }
            root.setBackgroundColor(Color.TRANSPARENT)
            card.background = GradientDrawable().apply {
                cornerRadius = radiusPx
                setColor(KeyboardColors.keyboardBackground)
                setStroke(dpFloat(1f).toInt().coerceAtLeast(1), strokeColor)
            }
            card.elevation = dpFloat(if (floatingDragActive) 16f else 10f)
            topBar.background = GradientDrawable().apply {
                cornerRadii = floatArrayOf(radiusPx, radiusPx, radiusPx, radiusPx, 0f, 0f, 0f, 0f)
                setColor(KeyboardColors.stripBackground)
            }
        } else {
            root.setBackgroundColor(KeyboardColors.keyboardBackground)
            card.background = null
            card.elevation = 0f
            topBar.background = null
        }
    }

    /** ドッキング時は従来どおり全幅・下揃えで配置する。 */
    private fun applyDockedCardLayout() {
        val card = keyboardCard ?: return
        val lp = (card.layoutParams as? FrameLayout.LayoutParams) ?: return
        val newWidth = FrameLayout.LayoutParams.MATCH_PARENT
        val newGravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        if (lp.width != newWidth ||
            lp.height != FrameLayout.LayoutParams.WRAP_CONTENT ||
            lp.gravity != newGravity ||
            lp.leftMargin != 0 ||
            lp.rightMargin != 0 ||
            lp.topMargin != 0
        ) {
            lp.width = newWidth
            lp.height = FrameLayout.LayoutParams.WRAP_CONTENT
            lp.gravity = newGravity
            lp.leftMargin = 0
            lp.rightMargin = 0
            lp.topMargin = 0
            card.layoutParams = lp
        }
    }

    /** 片手モードのカード配置。下端に寄せたまま幅を詰め、親指の側へ寄せる。 */
    private fun applyOneHandCardLayout() {
        val root = rootFrame ?: return
        val card = keyboardCard ?: return
        val lp = (card.layoutParams as? FrameLayout.LayoutParams) ?: return
        val density = resources.displayMetrics.density
        val containerW = root.width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels
        val width = TabletLayoutPolicy.oneHandWidthPx(containerW, density)
        if (width <= 0) {
            applyDockedCardLayout()
            return
        }
        val gravity = Gravity.BOTTOM or if (windowState.oneHandSide == OneHandSide.LEFT) {
            Gravity.START
        } else {
            Gravity.END
        }
        if (lp.width != width ||
            lp.height != FrameLayout.LayoutParams.WRAP_CONTENT ||
            lp.gravity != gravity ||
            lp.leftMargin != 0 ||
            lp.rightMargin != 0 ||
            lp.topMargin != 0
        ) {
            lp.width = width
            lp.height = FrameLayout.LayoutParams.WRAP_CONTENT
            lp.gravity = gravity
            lp.leftMargin = 0
            lp.rightMargin = 0
            lp.topMargin = 0
            card.layoutParams = lp
        }
    }

    /** フローティングカードの幅・高さ・座標を反映する。 */
    private fun applyFloatingCardLayout(recomputeFromNormalized: Boolean) {
        val root = rootFrame ?: return
        val card = keyboardCard ?: return
        val lp = (card.layoutParams as? FrameLayout.LayoutParams) ?: return
        val density = resources.displayMetrics.density
        val containerW = root.width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels
        val containerH = root.height.takeIf { it > 0 } ?: screenHeightPx()
        val cardW = TabletLayoutPolicy.floatingWidthPx(windowState.floatingWidthDp, containerW, density)
        val cardH = estimateFloatingCardHeightPx(card)
        val navBottom = bottomSystemBarOverlapPx(root)
        val topSafe = topSystemBarOverlapPx(root)
        val marginPx = dpFloat(TabletLayoutPolicy.FLOATING_MARGIN_DP).toInt()

        val rect = if (recomputeFromNormalized || !floatingPositionInitialized) {
            val pos = windowState.positionFor(isLandscapeOrientation())
            TabletLayoutPolicy.computeFloatingRect(
                containerWidthPx = containerW,
                containerHeightPx = containerH,
                navBottomPx = navBottom,
                topSafePx = topSafe,
                cardWidthPx = cardW,
                cardHeightPx = cardH,
                marginPx = marginPx,
                position = pos,
            )
        } else {
            val (clamped, _) = TabletLayoutPolicy.clampAndNormalize(
                leftPx = floatingLeftPx.toInt(),
                topPx = floatingTopPx.toInt(),
                containerWidthPx = containerW,
                containerHeightPx = containerH,
                navBottomPx = navBottom,
                topSafePx = topSafe,
                cardWidthPx = cardW,
                cardHeightPx = cardH,
                marginPx = marginPx,
            )
            clamped
        }

        floatingLeftPx = rect.left.toFloat()
        floatingTopPx = rect.top.toFloat()
        floatingPositionInitialized = true

        if (lp.width != cardW ||
            lp.height != FrameLayout.LayoutParams.WRAP_CONTENT ||
            lp.gravity != (Gravity.TOP or Gravity.START) ||
            lp.leftMargin != rect.left ||
            lp.rightMargin != 0 ||
            lp.topMargin != rect.top
        ) {
            lp.width = cardW
            lp.height = FrameLayout.LayoutParams.WRAP_CONTENT
            lp.gravity = Gravity.TOP or Gravity.START
            lp.leftMargin = rect.left
            lp.rightMargin = 0
            lp.topMargin = rect.top
            card.layoutParams = lp
        }
    }

    /** 現在の設定とバー高さからフローティングカードの予定高さを算出する（初回レイアウト前対応）。 */
    private fun estimateFloatingCardHeightPx(card: View): Int {
        if (card.height > 0) return card.height
        val density = resources.displayMetrics.density
        val rowUnitDp = TabletLayoutPolicy.floatingRowUnitDp(
            baseRowUnitDp = NayutaSettings.rowUnitDp,
            heightScale = windowState.floatingHeightScale,
        )
        val bodyH = com.nayuta.ime.keyboard.KeyboardLayoutCalculator.desiredHeightPx(rowUnitDp, density)
        val topBarH = dpFloat(TabletLayoutPolicy.TOP_BAR_HEIGHT_DP)
        val handleH = dpFloat(TabletLayoutPolicy.FLOATING_HANDLE_HEIGHT_DP)
        return (topBarH + bodyH + handleH).toInt()
    }

    /** ドラッグ移動（差分 px）。 */
    private fun moveFloatingBy(dxRawPx: Float, dyRawPx: Float) {
        if (!windowState.floating) return
        floatingLeftPx += dxRawPx
        floatingTopPx += dyRawPx
        applyFloatingCardLayout(recomputeFromNormalized = false)
    }

    /** ドラッグ終了時に正規化位置を保存し、タッチ貫通領域を更新する。 */
    private fun finishFloatingMove() {
        val root = rootFrame ?: return
        val card = keyboardCard ?: return
        val containerW = root.width.takeIf { it > 0 } ?: resources.displayMetrics.widthPixels
        val containerH = root.height.takeIf { it > 0 } ?: screenHeightPx()
        val cardW = card.width.takeIf { it > 0 } ?: TabletLayoutPolicy.floatingWidthPx(
            windowState.floatingWidthDp,
            containerW,
            resources.displayMetrics.density,
        )
        val cardH = estimateFloatingCardHeightPx(card)
        val (clamped, normalized) = TabletLayoutPolicy.clampAndNormalize(
            leftPx = floatingLeftPx.toInt(),
            topPx = floatingTopPx.toInt(),
            containerWidthPx = containerW,
            containerHeightPx = containerH,
            navBottomPx = bottomSystemBarOverlapPx(root),
            topSafePx = topSystemBarOverlapPx(root),
            cardWidthPx = cardW,
            cardHeightPx = cardH,
            marginPx = dpFloat(TabletLayoutPolicy.FLOATING_MARGIN_DP).toInt(),
        )
        floatingLeftPx = clamped.left.toFloat()
        floatingTopPx = clamped.top.toFloat()
        windowState = windowState.withPosition(isLandscapeOrientation(), normalized)
        windowStateStore.save(windowState)
        refreshInsets()
    }

    /** 右下グリップのドラッグで幅・高さをリサイズする。 */
    private fun resizeFloatingBy(dxRawPx: Float, dyRawPx: Float) {
        if (!windowState.floating) return
        val density = resources.displayMetrics.density
        if (density <= 0f) return
        resizeWidthAccumPx += dxRawPx
        resizeHeightAccumPx += dyRawPx
        val screenWidthDp = containerWidthPx() / density
        val newWidthDp = TabletLayoutPolicy.clampFloatingWidthDp(
            widthDp = windowState.floatingWidthDp + resizeWidthAccumPx / density,
            screenWidthDp = screenWidthDp,
        )
        val newHeightScale = TabletLayoutPolicy.clampFloatingHeightScale(
            windowState.floatingHeightScale + (resizeHeightAccumPx / density) / 180f,
        )
        resizeWidthAccumPx = 0f
        resizeHeightAccumPx = 0f
        windowState = windowState.copy(
            floatingWidthDp = newWidthDp,
            floatingHeightScale = newHeightScale,
        )
        keyboardView?.rowUnitDpOverride = TabletLayoutPolicy.floatingRowUnitDp(
            baseRowUnitDp = NayutaSettings.rowUnitDp,
            heightScale = newHeightScale,
        )
        applyFloatingCardLayout(recomputeFromNormalized = false)
    }

    private fun finishFloatingResize() {
        windowStateStore.save(windowState)
        finishFloatingMove()
    }

    /** `onComputeInsets` を再計算させる。 */
    private fun refreshInsets() {
        window?.window?.decorView?.requestLayout()
    }

    /** 下部ハンドルのリスナ。 */
    private fun floatingHandleListener() = object : FloatingHandleBar.Listener {
        override fun onMoveStart() {
            floatingDragActive = true
            applyWindowSurfaceStyle()
        }

        override fun onMoveBy(dxRawPx: Float, dyRawPx: Float) {
            moveFloatingBy(dxRawPx, dyRawPx)
        }

        override fun onMoveEnd() {
            floatingDragActive = false
            applyWindowSurfaceStyle()
            finishFloatingMove()
        }

        override fun onResizeStart() {
            floatingDragActive = true
            resizeWidthAccumPx = 0f
            resizeHeightAccumPx = 0f
            applyWindowSurfaceStyle()
        }

        override fun onResizeBy(dxRawPx: Float, dyRawPx: Float) {
            resizeFloatingBy(dxRawPx, dyRawPx)
        }

        override fun onResizeEnd() {
            floatingDragActive = false
            applyWindowSurfaceStyle()
            finishFloatingResize()
        }

        override fun onResetGeometry() {
            resetFloatingGeometry()
        }
    }

    /** 上部バーが空のときに出すドラッグ帯（現在のモード名を控えめに表示）。 */
    private fun buildFloatingDragStrip(): TextView {
        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop.toFloat()
        var downRawX = 0f
        var downRawY = 0f
        var lastRawX = 0f
        var lastRawY = 0f
        var dragging = false
        var lastTapMs = 0L

        return TextView(this).apply {
            gravity = Gravity.CENTER_VERTICAL or Gravity.START
            setPadding(dp(14), 0, dp(8), 0)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            setTextColor(KeyboardColors.keySubText)
            setOnTouchListener { v, event ->
                if (!windowState.floating) return@setOnTouchListener false
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        downRawX = event.rawX
                        downRawY = event.rawY
                        lastRawX = downRawX
                        lastRawY = downRawY
                        dragging = false
                        true
                    }

                    MotionEvent.ACTION_MOVE -> {
                        val dxTotal = event.rawX - downRawX
                        val dyTotal = event.rawY - downRawY
                        if (!dragging) {
                            if (dxTotal * dxTotal + dyTotal * dyTotal < touchSlop * touchSlop) {
                                return@setOnTouchListener true
                            }
                            dragging = true
                            floatingDragActive = true
                            applyWindowSurfaceStyle()
                        }
                        val dx = event.rawX - lastRawX
                        val dy = event.rawY - lastRawY
                        lastRawX = event.rawX
                        lastRawY = event.rawY
                        moveFloatingBy(dx, dy)
                        true
                    }

                    MotionEvent.ACTION_UP -> {
                        if (dragging) {
                            dragging = false
                            floatingDragActive = false
                            applyWindowSurfaceStyle()
                            finishFloatingMove()
                        } else {
                            val now = event.eventTime
                            if (lastTapMs > 0L && now - lastTapMs in 0L..320L) {
                                lastTapMs = 0L
                                resetFloatingGeometry()
                            } else {
                                lastTapMs = now
                            }
                            v.performClick()
                        }
                        true
                    }

                    MotionEvent.ACTION_CANCEL -> {
                        if (dragging) {
                            dragging = false
                            floatingDragActive = false
                            applyWindowSurfaceStyle()
                            finishFloatingMove()
                        }
                        true
                    }

                    else -> false
                }
            }
        }
    }

    private fun updateFloatingDragStripLabel() {
        val strip = floatingDragStrip ?: return
        val modeLabel = when (mode) {
            KeyboardMode.KANA -> "かな"
            KeyboardMode.ALPHABET -> "ABC"
            KeyboardMode.NUMBER -> "123"
            KeyboardMode.SYMBOL, KeyboardMode.SYMBOL_2 -> "記号"
        }
        strip.text = "Nayuta・$modeLabel"
        strip.setTextColor(KeyboardColors.keySubText)
    }

    private fun isTopBarShowingPrimary(): Boolean =
        candidateView?.visibility == View.VISIBLE || alphabetToolbarView?.visibility == View.VISIBLE

    private fun dpFloat(value: Float): Float = value * resources.displayMetrics.density

    /**
     * 候補バーに今まさに出ている候補があるか。
     *
     * かな入力では [CandidateView] に実際に出ている候補で判定する。Rust はライブ変換の
     * 候補を `live_ambiguous_candidates` がオフ（または曖昧な文節が無い）ときは返さないのに、
     * スナップショットの `focusedCandidates` には候補が残るため、スナップショットで判定すると
     * 中身が空の帯だけが表示されてしまう。
     */
    private fun candidateBarHasItems(): Boolean = if (directInputMode) {
        englishCandidates.isNotEmpty()
    } else {
        candidateView?.hasItems == true
    }

    // ------------------------------------------------------------------
    // 英単語予測
    // ------------------------------------------------------------------

    /**
     * 英語予測候補を作り直す（Rust の `InputAction::SuggestEnglish`）。
     *
     * - かな/数字モード・予測オフ・パスワード等の欄では候補を出さない
     * - カーソル直前に入力中の英単語があれば、その予測・簡易スペル補完を最大 5 件出す
     */
    private fun updateEnglishPredictions() {
        if (!directInputMode || mode == KeyboardMode.NUMBER) {
            clearEnglishPredictions()
            return
        }
        if (!NayutaSettings.englishPredictionEnabled || isSensitiveField()) {
            clearEnglishPredictions()
            return
        }
        val word = alphabetController.currentWordBeforeCursor()
        if (word == null) {
            clearEnglishPredictions()
            return
        }
        val session = ensureSession()
        if (session == NayutaRustBridge.INVALID_HANDLE) {
            clearEnglishPredictions()
            return
        }
        val action = InputActions.suggestEnglish(word, ENGLISH_CANDIDATE_LIMIT)
        val inhibitLearning = isSensitiveField()
        runOnWorker {
            val update =
                NayutaRustBridge.processAction(session, action, inhibitLearning = inhibitLearning)
            val items = update.candidates?.surfaces.orEmpty()
            uiHandler.post {
                englishCandidates = items
                if (items.isEmpty()) candidateView?.clear() else candidateView?.submit(items, -1)
                updateTopBar()
            }
        }
    }

    private fun clearEnglishPredictions() {
        if (englishCandidates.isEmpty()) {
            updateTopBar()
            return
        }
        englishCandidates = emptyList()
        candidateView?.clear()
        updateTopBar()
    }

    // ------------------------------------------------------------------
    // 候補の選択
    // ------------------------------------------------------------------

    private fun selectCandidate(index: Int) {
        // 英字・記号: 予測候補のタップは、入力中の単語の置換＋学習
        if (directInputMode) {
            val chosen = englishCandidates.getOrNull(index) ?: return
            alphabetController.replaceCurrentWord(
                replacement = chosen,
                appendSpace = true,
                settings = currentAlphabetSettings(),
            )
            if (!isSensitiveField()) {
                submitSessionAction(InputActions.recordAcceptedEnglish(chosen))
            }
            refreshKeyboardLayout()
            updateEnglishPredictions()
            return
        }
        // 日本語: Rust が注目文節の表記を差し替える
        // （1 文節・末尾なら確定、途中なら次の文節へ進む）
        submitSessionAction(InputActions.replaceSegmentCandidate(index))
    }

    // ------------------------------------------------------------------
    // Rust セッションの駆動
    // ------------------------------------------------------------------

    /** セッションを必要なら作り、ID を返す（作れなければ [NayutaRustBridge.INVALID_HANDLE]）。 */
    private fun ensureSession(): Long {
        sessionId.takeIf { it != NayutaRustBridge.INVALID_HANDLE }?.let { return it }
        val handle = NayutaRustBridge.initialize(this)
        if (handle == NayutaRustBridge.INVALID_HANDLE) return NayutaRustBridge.INVALID_HANDLE
        val created = NayutaRustBridge.createSession(handle)
        sessionId = created
        return created
    }

    /** 入力モード（かな / 英数）を Rust セッションへ反映する。 */
    private fun syncInputMode() {
        val session = ensureSession()
        if (session == NayutaRustBridge.INVALID_HANDLE) return
        val target = if (directInputMode) InputMode.ALPHANUMERIC else InputMode.HIRAGANA
        val generation = actionGeneration.incrementAndGet()
        cancelLiveConvert()
        runOnWorker {
            val update = NayutaRustBridge.setInputMode(session, target)
            val snapshot = NayutaRustBridge.sessionSnapshot(session)
            uiHandler.post { applyResult(generation, listOf(update), snapshot) }
        }
    }

    /** ワーカーへ 1 タスクを積む（例外は握りつぶして IME を落とさない）。 */
    private fun runOnWorker(block: () -> Unit) {
        val executor = sessionExecutor ?: return
        executor.execute {
            try {
                block()
            } catch (e: Exception) {
                Log.e("NayutaIme", "session task failed", e)
                Logging.d("NayutaIme") { "session task failed: ${e.message}" }
            }
        }
    }

    /** 論理アクションを 1 つ流し、結果をメインスレッドで適用する。 */
    private fun submitSessionAction(
        action: String,
        live: Boolean = false,
        onApplied: ((UiUpdate) -> Unit)? = null,
        onUnhandled: ((UiUpdate) -> Unit)? = null,
    ) {
        submitSessionActionChain(listOf(action), live, onApplied, onUnhandled)
    }

    /**
     * 論理アクションをまとめて流す（ダブルタップの `Backspace` × n + 挿入など）。
     *
     * 1 つのワーカータスクで順に実行するので、途中に別の入力が割り込まない。
     */
    private fun submitSessionActionChain(
        actions: List<String>,
        live: Boolean = false,
        onApplied: ((UiUpdate) -> Unit)? = null,
        onUnhandled: ((UiUpdate) -> Unit)? = null,
    ) {
        if (actions.isEmpty()) return
        val session = ensureSession()
        if (session == NayutaRustBridge.INVALID_HANDLE) return
        val generation = actionGeneration.incrementAndGet()
        // 新しい入力が積まれた時点で予定中のライブ変換を止める（結果適用前でも発火させない）
        if (!live) cancelLiveConvert()
        // 周辺文脈はメインスレッドでしか読めないので、積む前に控える
        val left = leftContext()
        val right = rightContext()
        // 機密欄（パスワード・シークレットモード等）では Rust 側でも学習・辞書登録を止める
        val inhibitLearning = isSensitiveField()
        runOnWorker {
            val updates =
                actions.map {
                    NayutaRustBridge.processAction(
                        session,
                        it,
                        left,
                        right,
                        inhibitLearning = inhibitLearning,
                    )
                }
            val snapshot = NayutaRustBridge.sessionSnapshot(session)
            uiHandler.post {
                // ライブ変換の結果は、より新しい入力が積まれていたら捨てる
                if (live && generation != actionGeneration.get()) return@post
                applyResult(generation, updates, snapshot, false, onApplied, onUnhandled)
            }
        }
    }

    /** セッションを初期状態へ戻す（未確定は破棄する）。 */
    private fun submitSessionReset(eraseComposing: Boolean = false) {
        val session = sessionId
        if (session == NayutaRustBridge.INVALID_HANDLE) return
        val generation = actionGeneration.incrementAndGet()
        cancelLiveConvert()
        runOnWorker {
            val update = NayutaRustBridge.resetSession(session)
            val snapshot = NayutaRustBridge.sessionSnapshot(session)
            uiHandler.post {
                applyResult(generation, listOf(update), snapshot, eraseComposing)
            }
        }
    }

    /** ワーカーのキューを待ってアクションを実行し、その結果を返す（物理キー用）。 */
    private fun processActionSync(action: String): UiUpdate? {
        val session = ensureSession()
        if (session == NayutaRustBridge.INVALID_HANDLE) return null
        if (Thread.currentThread() === sessionThread) {
            // ワーカー自身から呼ばれたら積まずに実行する（デッドロック回避）
            return NayutaRustBridge.processAction(
                session,
                action,
                leftContext(),
                rightContext(),
                inhibitLearning = isSensitiveField(),
            )
        }
        val executor = sessionExecutor ?: return null
        val generation = actionGeneration.incrementAndGet()
        cancelLiveConvert()
        val left = leftContext()
        val right = rightContext()
        val inhibitLearning = isSensitiveField()
        val updateRef = AtomicReference<UiUpdate?>(null)
        val snapshotRef = AtomicReference<SessionSnapshot?>(null)
        val latch = CountDownLatch(1)
        executor.execute {
            try {
                updateRef.set(
                    NayutaRustBridge.processAction(
                        session,
                        action,
                        left,
                        right,
                        inhibitLearning = inhibitLearning,
                    ),
                )
                snapshotRef.set(NayutaRustBridge.sessionSnapshot(session))
            } finally {
                latch.countDown()
            }
        }
        if (!latch.await(WORKER_TIMEOUT_MS, TimeUnit.MILLISECONDS)) return null
        val update = updateRef.get() ?: return null
        applyResult(generation, listOf(update), snapshotRef.get() ?: lastSnapshot)
        return update
    }

    /** セッションのスナップショットを同期的に読む（タップ判定・デバッグ用）。 */
    private fun sessionSnapshotSync(): SessionSnapshot {
        val session = sessionId
        if (session == NayutaRustBridge.INVALID_HANDLE) return lastSnapshot
        if (Thread.currentThread() === sessionThread) {
            return NayutaRustBridge.sessionSnapshot(session)
        }
        val executor = sessionExecutor ?: return lastSnapshot
        val ref = AtomicReference<SessionSnapshot?>(null)
        val latch = CountDownLatch(1)
        executor.execute {
            try {
                ref.set(NayutaRustBridge.sessionSnapshot(session))
            } finally {
                latch.countDown()
            }
        }
        if (!latch.await(WORKER_TIMEOUT_MS, TimeUnit.MILLISECONDS)) return lastSnapshot
        return ref.get() ?: lastSnapshot
    }

    /**
     * 結果をメインスレッドで適用する。
     *
     * [generation] が適用済みより古ければ何もしない（後から届いた古い結果で
     * 画面を巻き戻さないため）。
     */
    private fun applyResult(
        generation: Long,
        updates: List<UiUpdate>,
        snapshot: SessionSnapshot,
        eraseComposing: Boolean = false,
        onApplied: ((UiUpdate) -> Unit)? = null,
        onUnhandled: ((UiUpdate) -> Unit)? = null,
    ) {
        if (generation < appliedGeneration) return
        appliedGeneration = generation
        lastSnapshot = snapshot
        val isLatest = generation == actionGeneration.get()
        updates.forEachIndexed { index, update ->
            applyUiUpdate(update, eraseComposing, scheduleLive = isLatest && index == updates.lastIndex)
        }
        val last = updates.lastOrNull() ?: return
        onApplied?.invoke(last)
        if (!last.handled) onUnhandled?.invoke(last)
    }

    /**
     * [UiUpdate] を `InputConnection` / 候補バー / ライブ変換タイマーへ適用する。
     *
     * 未確定テキストは文節ごとの下線・ハイライトを組み立てて `setComposingText` し、
     * `preedit_cursor` が末尾以外を指していれば `setSelection` で途中へ戻す
     * （そのエコーは [onUpdateSelection] で件数ぶん無視する）。
     */
    private fun applyUiUpdate(
        update: UiUpdate,
        eraseComposing: Boolean = false,
        scheduleLive: Boolean = true,
    ) {
        val ic = currentInputConnection
        update.commitText?.takeIf { it.isNotEmpty() }?.let { ic?.commitText(it, 1) }

        if (update.preedit.isEmpty()) {
            // 未確定を「確定せずに捨てた」更新（削除・リセット）では、空の未確定を
            // 書いてから終える。`finishComposingText()` だけだと未確定文字が
            // 確定済みとしてエディタに残ってしまう（issue #28）。
            val dropped = lastPreeditText.isNotEmpty() && update.commitText.isNullOrEmpty()
            if (eraseComposing || dropped) ic?.setComposingText("", 1)
            ic?.finishComposingText()
            lastPreeditText = ""
            pendingSelectionEchoes = 0
        } else {
            val builder = SpannableStringBuilder()
            for (span in update.preedit) {
                val start = builder.length
                builder.append(span.text)
                if (builder.length == start) continue
                when (span.style) {
                    PreeditStyle.SELECTED -> {
                        builder.setSpan(
                            BackgroundColorSpan(COLOR_FOCUSED_SEGMENT),
                            start,
                            builder.length,
                            Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                        )
                        builder.setSpan(
                            UnderlineSpan(),
                            start,
                            builder.length,
                            Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                        )
                    }

                    PreeditStyle.AMBIGUOUS -> builder.setSpan(
                        BackgroundColorSpan(COLOR_AMBIGUOUS_SEGMENT),
                        start,
                        builder.length,
                        Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                    )

                    PreeditStyle.UNDERLINE,
                    PreeditStyle.PLAIN -> builder.setSpan(
                        UnderlineSpan(),
                        start,
                        builder.length,
                        Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                    )
                }
            }
            val total = builder.length
            val cursor = (update.preeditCursor ?: total).coerceIn(0, total)
            if (ic != null) pendingSelectionEchoes++
            ic?.setComposingText(builder, 1)
            if (cursor != total) placeComposingCursor(ic, total, cursor)
            lastPreeditText = builder.toString()
        }

        val candidates = update.candidates
        if (candidates != null) {
            // 9 件で切り捨てず全候補を横スクロールで出す（選択は自動追従）。
            // インデックスは候補列の並びとそのまま対応する。
            val surfaces = candidates.surfaces
            val selected = candidates.cursor.coerceIn(0, (surfaces.size - 1).coerceAtLeast(0))
            candidateView?.submit(surfaces, if (surfaces.isEmpty()) -1 else selected)
        } else if (!directInputMode) {
            candidateView?.clear()
        }

        update.mode?.let { target ->
            val keyboard = if (target == InputMode.ALPHANUMERIC) {
                if (directInputMode) null else KeyboardMode.ALPHABET
            } else {
                if (directInputMode) KeyboardMode.KANA else null
            }
            if (keyboard != null) {
                mode = keyboard
                refreshKeyboardLayout()
            }
        }

        val delay = update.liveConvertAfterMs
        if (scheduleLive && delay != null && delay > 0) scheduleLiveConvert(delay) else cancelLiveConvert()

        syncComposingLabels()
        updateTopBar()
    }

    /**
     * `setComposingText(text, 1)` はカーソルを末尾に置くので、読みの途中に
     * カーソルがある場合だけ、その位置へ戻す。
     */
    private fun placeComposingCursor(
        ic: android.view.inputmethod.InputConnection?,
        textLength: Int,
        pos: Int,
    ) {
        if (ic == null || pos == textLength) return
        val et = ic.getExtractedText(ExtractedTextRequest(), 0) ?: return
        val end = et.startOffset + et.selectionStart
        val start = end - textLength
        if (start < 0) return
        val absolute = (start + pos).coerceIn(start, start + textLength)
        ic.setSelection(absolute, absolute)
        Logging.d("NayutaCursor") { "len=$textLength pos=$pos start=$start abs=$absolute" }
    }

    /** ライブ変換タイマーを張り直す。 */
    private fun scheduleLiveConvert(delayMs: Int) {
        cancelLiveConvert()
        val job = Runnable { triggerLiveConvert() }
        liveJob = job
        uiHandler.postDelayed(job, delayMs.toLong())
    }

    private fun cancelLiveConvert() {
        liveJob?.let { uiHandler.removeCallbacks(it) }
        liveJob = null
    }

    /** ライブ変換を 1 回走らせる（`nativeTriggerLiveConvertJson`）。 */
    private fun triggerLiveConvert() {
        liveJob = null
        val session = sessionId
        if (session == NayutaRustBridge.INVALID_HANDLE) return
        val generation = actionGeneration.incrementAndGet()
        val left = leftContext()
        val right = rightContext()
        runOnWorker {
            // ワーカー待ちの間に新しい入力が来ていたら、古いライブ変換は走らせない
            if (generation != actionGeneration.get()) return@runOnWorker
            val update = NayutaRustBridge.triggerLiveConvert(session, left, right)
            if (generation != actionGeneration.get()) return@runOnWorker
            val snapshot = NayutaRustBridge.sessionSnapshot(session)
            uiHandler.post {
                if (generation != actionGeneration.get()) return@post
                applyResult(generation, listOf(update), snapshot)
            }
        }
    }

    // ------------------------------------------------------------------
    // 周辺文脈
    // ------------------------------------------------------------------

    /** パスワード・シークレット欄か（周辺文脈も予測も渡さない）。 */
    private fun isSensitiveField(): Boolean =
        ::alphabetController.isInitialized && alphabetController.editorContext.privateOrNoSuggestions

    /**
     * カーソル前の確定済みテキスト（最大 [CONTEXT_MAX_LENGTH] 文字）。
     *
     * 入力中の未確定テキストは文脈に含めない（二重に数えると変換の精度が落ちる）。
     * 機密入力欄では `null` を返し、Rust 側にも文字を渡さない。
     */
    private fun leftContext(): String? {
        if (isSensitiveField()) return null
        val ic = currentInputConnection ?: return null
        val preedit = lastPreeditText
        val before = ic.getTextBeforeCursor(CONTEXT_MAX_LENGTH + preedit.length, 0)
            ?.toString()
            ?: return null
        val text = if (preedit.isNotEmpty() && before.endsWith(preedit)) {
            before.dropLast(preedit.length)
        } else {
            before
        }
        return text.takeLast(CONTEXT_MAX_LENGTH)
    }

    /** カーソル直後の確定済みテキスト（改行手前まで・機密入力欄では `null`）。 */
    private fun rightContext(): String? {
        if (isSensitiveField()) return null
        val ic = currentInputConnection ?: return null
        val after = ic.getTextAfterCursor(RIGHT_CONTEXT_MAX_LENGTH, 0)?.toString() ?: return null
        return after.substringBefore('\n').substringBefore('\r').take(RIGHT_CONTEXT_MAX_LENGTH)
    }

    // ------------------------------------------------------------------
    // ヘルパ
    // ------------------------------------------------------------------

    private fun deleteOneCharBeforeCursor() {
        val ic: android.view.inputmethod.InputConnection = currentInputConnection ?: return
        if (ic.deleteSurroundingText(1, 0)) return
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_DEL))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_DEL))
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    /**
     * テスト用: ワーカーのキューが空になるまで待つ。
     *
     * ワーカーはメインスレッドへ適用を post するので、呼び出し側は続けて
     * `ShadowLooper` を idle すること。
     */
    internal fun awaitWorkerForTest(timeoutMs: Long = WORKER_TIMEOUT_MS) {
        val executor = sessionExecutor ?: return
        if (Thread.currentThread() === sessionThread) return
        val latch = CountDownLatch(1)
        executor.execute { latch.countDown() }
        latch.await(timeoutMs, TimeUnit.MILLISECONDS)
    }

    // ------------------------------------------------------------------
    // デバッグ API 用
    //
    // `app/src/debug` のローカルサーバからのみ呼ばれる。値の読み書きは
    // すべてメインスレッド前提（サーバ側がメインスレッドへ marshal する）。
    // release ビルドでは参照されない。
    // ------------------------------------------------------------------

    /**
     * 現在の状態を JSON 化できる形で返す。
     *
     * `tests/ui` 配下のケースが参照する `state`（`"IDLE"` / `"COMPOSING"` / `"CONVERTING"`）、
     * `reading`、`cursor`、候補、`segment.*`、`editor` を欠落なく埋める。
     */
    internal fun debugSnapshot(): Map<String, Any?> {
        val snapshot = sessionSnapshotSync()
        val reading = snapshot.reading
        val candidates = if (directInputMode) emptyList() else snapshot.focusedCandidates
        val selected = if (directInputMode) 0 else snapshot.focusedSelected
        return linkedMapOf(
            "state" to debugStateName(snapshot),
            "reading" to reading,
            "cursor" to snapshot.cursor,
            "livePreview" to snapshot.livePreview,
            "liveSegmentCount" to snapshot.segmentSurfaces.size,
            "candidates" to candidates,
            "selected" to selected,
            "mode" to mode.name,
            "shift" to (alphabetController.shiftState != ShiftState.OFF),
            "shiftState" to alphabetController.shiftState.name,
            "englishCandidates" to englishCandidates,
            "segment" to linkedMapOf(
                "active" to snapshot.isSegmentConverting,
                "reading" to reading,
                "bounds" to debugSegmentBounds(snapshot),
                "surfaces" to snapshot.segmentSurfaces,
                "candidates" to snapshot.segmentCandidates,
                "selected" to snapshot.segmentSelected,
                "touched" to snapshot.segmentTouched,
                "ambiguous" to snapshot.segmentAmbiguous,
                "ambiguityScores" to snapshot.segmentAmbiguityScores,
                "beta" to NayutaSettings.ambiguousFocusBetaEnabled,
                "index" to snapshot.focusedSegment,
                // 末尾の再変換は Rust が `ResizeSegment` の中で完了するので常に false
                "resplitting" to false,
            ),
            "editor" to debugEditorState(),
        )
    }

    /**
     * `state` の表示名。
     *
     * 統合後の `SessionState` は 5 状態だが、デバッグブリッジの契約は
     * `IDLE` / `COMPOSING` / `CONVERTING` の 3 つなので、文節変換中だけ
     * `CONVERTING` へ寄せる（候補ストリップが出ている状態）。
     */
    private fun debugStateName(snapshot: SessionSnapshot): String = when (snapshot.state) {
        SessionState.IDLE -> "IDLE"
        SessionState.SEGMENT_CONVERTING -> "CONVERTING"
        SessionState.COMPOSING,
        SessionState.LATIN_COMPOSING,
        SessionState.LIVE_CONVERTED -> "COMPOSING"
    }

    /** 旧 `segBounds` と同じ「文節の境界位置」の並び（`[0, e0, e1, ...]`）。 */
    private fun debugSegmentBounds(snapshot: SessionSnapshot): List<Int> {
        if (snapshot.segmentBounds.isEmpty()) return emptyList()
        val bounds = ArrayList<Int>(snapshot.segmentBounds.size + 1)
        bounds.add(snapshot.segmentBounds.first().first)
        for ((_, end) in snapshot.segmentBounds) bounds.add(end)
        return bounds
    }

    private fun debugEditorState(): Map<String, Any?> {
        val ic = currentInputConnection
        val info = currentInputEditorInfo
        val extracted = try {
            ic?.getExtractedText(ExtractedTextRequest(), 0)
        } catch (e: Exception) {
            android.util.Log.w("NayutaDebug", "getExtractedText failed", e)
            null
        }
        return linkedMapOf(
            "connected" to (ic != null),
            "package" to info?.packageName,
            "inputType" to info?.inputType,
            "fieldId" to info?.fieldId,
            "text" to extracted?.text?.toString(),
            "selectionStart" to extracted?.selectionStart,
            "selectionEnd" to extracted?.selectionEnd,
            "startOffset" to extracted?.startOffset,
        )
    }

    internal fun debugSelectCandidate(index: Int) = selectCandidate(index)

    internal fun debugFocusSegment(index: Int) {
        val current = sessionSnapshotSync().focusedSegment
        val delta = index - current
        if (delta == 0) return
        submitSessionAction(InputActions.focusSegment(delta))
    }

    internal fun debugCommitSegments() = submitSessionAction(InputActions.commit)

    /**
     * 未確定テキスト内の相対オフセットをタップした動きを再現する（デバッグ・テスト用）。
     *
     * 実際の `onUpdateSelection` と同じく `InputAction::SelectSegmentAtSurfaceOffset`
     * を流すので、ライブ変換プレビュー中でも文節モード中でも同じ経路を通る。
     */
    internal fun debugTapComposingOffset(offset: Int) {
        submitSessionAction(InputActions.selectSegmentAtSurfaceOffset(offset.coerceAtLeast(0), true))
    }

    internal fun debugCommit() = submitSessionAction(InputActions.commit)

    /**
     * エディタの全テキストを消す（デバッグ・テスト用）。
     *
     * `debugClear` は未確定の読みだけを捨てるため、ケースをまたいだ入力欄の
     * 残りは消えない。「消えたこと」を検証するケースが前のケースの文字を
     * 拾って誤判定しないよう、こちらで入力欄そのものを空にする。
     */
    internal fun debugClearEditor() {
        val ic = currentInputConnection ?: return
        submitSessionReset(eraseComposing = true)
        val len = try {
            ic.getExtractedText(ExtractedTextRequest(), 0)?.text?.length ?: 0
        } catch (e: Exception) {
            0
        }
        // 入力欄の端までをまとめて消す（カーソルの前後に十分大きな長さを指定する）
        ic.deleteSurroundingText(len + 256, len + 256)
    }

    internal fun debugClear() = submitSessionReset(eraseComposing = true)

    /** 候補ストリップを出す変換（通常の「変換」キーは文節モードに入るため別）。 */
    internal fun debugStartConversion() = submitSessionAction(InputActions.convert)

    /** 読みを丸ごと置き換える（テストのセットアップ用）。 */
    internal fun debugSetReading(text: String) {
        debugClear()
        if (text.isEmpty()) return
        submitSessionAction(InputActions.insertKana(text))
    }

    /** 変換エンジン単体の実行（UI を介さない精度・速度の確認用）。 */
    internal fun debugEngineConvert(readingText: String, context: String): Map<String, Any?> {
        val handle = NayutaRustBridge.handle()
        if (handle == NayutaRustBridge.INVALID_HANDLE) {
            return linkedMapOf(
                "candidates" to emptyList<String>(),
                "ms" to -1L,
                "error" to "engine not initialized",
            )
        }
        val start = android.os.SystemClock.uptimeMillis()
        val json = NayutaRustBridge.backend().convertJson(handle, readingText, context, "")
        val candidates = MiniJson.parseArray(json).mapNotNull { MiniJson.string(it) }
        return linkedMapOf(
            "candidates" to candidates,
            "ms" to (android.os.SystemClock.uptimeMillis() - start),
        )
    }

    internal fun debugEngineSegments(readingText: String, context: String): Map<String, Any?> {
        val handle = NayutaRustBridge.handle()
        if (handle == NayutaRustBridge.INVALID_HANDLE) {
            return linkedMapOf(
                "segments" to emptyList<Any?>(),
                "ms" to -1L,
                "error" to "engine not initialized",
            )
        }
        val start = android.os.SystemClock.uptimeMillis()
        val json = NayutaRustBridge.backend().segmentsJson(handle, readingText, context, "")
        val segments = MiniJson.parseArray(json).mapNotNull { raw ->
            val obj = MiniJson.asObject(raw)
            val begin = MiniJson.int(obj["start"]) ?: return@mapNotNull null
            val end = MiniJson.int(obj["end"]) ?: begin
            linkedMapOf(
                "start" to begin,
                "end" to end,
                "candidates" to MiniJson.asArray(obj["candidates"])
                    .mapNotNull { MiniJson.string(it) },
            )
        }
        return linkedMapOf(
            "segments" to segments,
            "ms" to (android.os.SystemClock.uptimeMillis() - start),
        )
    }

    private companion object {
        /** BERT に渡す文脈の最大文字数（設計書 §5.1: 直前 64 文字）。 */
        const val CONTEXT_MAX_LENGTH = 64

        /** Refiner に渡す右文脈の最大文字数（カーソル直後 32 文字）。 */
        const val RIGHT_CONTEXT_MAX_LENGTH = 32

        /** 英単語予測の最大件数。 */
        const val ENGLISH_CANDIDATE_LIMIT = 5

        /** ワーカーの待ち上限（デバッグ・物理キーの同期呼び出し用）。 */
        const val WORKER_TIMEOUT_MS = 5_000L

        /** 注目文節のハイライト（薄い青）。 */
        const val COLOR_FOCUSED_SEGMENT = 0x330B57D0

        /** 曖昧な文節のハイライト（薄いオレンジ）。 */
        const val COLOR_AMBIGUOUS_SEGMENT = 0x26D96500
    }
}
