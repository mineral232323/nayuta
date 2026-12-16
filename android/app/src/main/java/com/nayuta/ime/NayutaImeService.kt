package com.nayuta.ime

import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.text.style.UnderlineSpan
import android.os.Looper
import android.view.KeyEvent
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import android.widget.FrameLayout
import android.widget.LinearLayout
import com.nayuta.ime.converter.Converter
import com.nayuta.ime.converter.Converters
import com.nayuta.ime.converter.Segment
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.converter.dict.buildPrefixContext
import com.nayuta.ime.converter.dict.initialSegmentIndex
import com.nayuta.ime.converter.dict.normalizeTailSegments
import com.nayuta.ime.converter.dict.segmentIndexForSurfaceOffset
import com.nayuta.ime.converter.english.EnglishWordPredictor
import com.nayuta.ime.keyboard.AlphabetArrangement
import com.nayuta.ime.keyboard.AlphabetInputController
import com.nayuta.ime.keyboard.AlphabetSettingsSnapshot
import com.nayuta.ime.keyboard.AlphabetToolbarView
import com.nayuta.ime.keyboard.CandidateView
import com.nayuta.ime.keyboard.EditorContext
import com.nayuta.ime.keyboard.EditorPort
import com.nayuta.ime.keyboard.FlickDirection
import com.nayuta.ime.keyboard.FlickKeyboardView
import com.nayuta.ime.keyboard.KeyboardColors
import com.nayuta.ime.keyboard.KeyboardLayout
import com.nayuta.ime.keyboard.KeyboardLayouts
import com.nayuta.ime.keyboard.KeyboardMode
import com.nayuta.ime.keyboard.KanaMarks
import com.nayuta.ime.keyboard.ShiftState
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs

/** 変換中の状態。 */
private enum class ComposingState {
    /** 何も入力していない。 */
    IDLE,

    /** 読みを入力中。 */
    COMPOSING,

    /** 候補を表示中（変換キー / 空白キーで入る）。 */
    CONVERTING,
}

/**
 * Nayuta の IME 本体。
 *
 * 入力ビューは「候補バー + 12 キーフリックキーボード」の 2 段。
 * 変換ロジックは [Converter] の向こう側だけにあり、このクラスは
 * 「読みを貯める → convert() に渡す → 候補を出す → 確定する」の状態遷移だけを持つ。
 *
 * 状態遷移:
 * ```
 * IDLE --かな入力--> COMPOSING --変換/空白--> CONVERTING --タップ/確定--> IDLE
 *   ^                    |                        |
 *   +------- 削除で空 -----+--- 削除で読みに戻る ----+
 * ```
 * 変換はメインスレッドを塞がないよう単一スレッドの executor で実行し、
 * 結果だけメインスレッドに戻す（将来の ONNX 推論を見越した作り）。
 */
class NayutaImeService : InputMethodService(), FlickKeyboardView.Listener {

    private var converter: Converter? = null
    private var convertExecutor: ExecutorService? = null
    private val uiHandler = Handler(Looper.getMainLooper())

    private var keyboardView: FlickKeyboardView? = null
    private var candidateView: CandidateView? = null

    /** 候補とクイック記号ツールバーを重ねる上部バー（高さ 48dp）。 */
    private var topBarContainer: FrameLayout? = null

    /** 英字・記号モードで予測候補が無いときに出すクイック記号バー。 */
    private var alphabetToolbarView: AlphabetToolbarView? = null

    /**
     * 英字直接入力の状態遷移（Shift / CapsLock / 自動大文字化 / 単語削除 /
     * ダブルスペースピリオド）を閉じ込めたコントローラ。`onCreate` で作る。
     */
    private lateinit var alphabetController: AlphabetInputController

    /** 英単語予測。辞書の読み込みが重いので初回の英字入力まで遅延させる。 */
    private var englishPredictor: EnglishWordPredictor? = null

    /** 現在表示中の英語予測候補（[CandidateView] に出しているものと同じ並び）。 */
    private var englishCandidates: List<String> = emptyList()

    /** 未確定の読み（ひらがな）。 */
    private val reading = StringBuilder()

    /** 未確定の読みの中でのカーソル位置（0..reading.length）。 */
    private var cursor = 0

    private var candidates: List<String> = emptyList()

    /**
     * ライブ変換のプレビュー。読みは [reading] に貯めたまま、表示だけ変換結果にする。
     * null のときは読み（かな）をそのまま表示する。
     */
    private var livePreview: String? = null

    /** ライブ変換で得た文節一覧。テキスト欄の直接タップ訂正や「変換」の即時突入に使う。 */
    private var liveSegments: List<Segment> = emptyList()
    private var liveSegmentsReading: String = ""
    private var liveSegmentsContext: String = ""

    /** ライブ変換の setComposingText による末尾カーソル移動エコーを 1 回だけ無視するためのフラグ。 */
    private var awaitingLiveSelectionEcho = false

    /** 入力が止まってから変換を発火するまでの待ち時間。 */
    private var liveJob: Runnable? = null

    // ---- 単語ごとの変換モード ----
    private var segMode = false
    private var segReading = ""
    private var segBaseContext = ""
    private val segBounds = ArrayList<Int>()
    private val segCands = ArrayList<List<String>>()
    private val segSel = ArrayList<Int>()
    private val segTouched = ArrayList<Boolean>()

    /** 各語が「曖昧（接戦）」と判定されたか（ベータ機能用）。 */
    private val segAmbiguous = ArrayList<Boolean>()

    /** 各語の曖昧さスコア（大きいほど迷っている。`-Infinity` は自信あり）。 */
    private val segAmbiguityScores = ArrayList<Float>()
    private var segActive = 0
    private var segGeneration = 0

    /** 非同期で末尾を再変換している対象の開始文節インデックス（実行中でなければ -1）。 */
    private var segResplitTailIndex = -1

    /** 自前の setComposingText による末尾カーソル移動エコーを 1 回だけ無視するためのフラグ。 */
    private var awaitingSegmentSelectionEcho = false

    /** 直前に確定した語（訂正の対象）。 */
    private var selectedIndex = 0
    private var state: ComposingState = ComposingState.IDLE
    private var mode: KeyboardMode = KeyboardMode.KANA

    /** 変換要求の世代番号。古い非同期結果を捨てるために使う。 */
    private var convertGeneration = 0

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
     */
    private val prefListener =
        android.content.SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
            uiHandler.post {
                when (key) {
                    NayutaSettings.KEY_FLICK_HINT -> keyboardView?.invalidate()
                    NayutaSettings.KEY_VIBRATE,
                    NayutaSettings.KEY_LIVE_DELAY,
                    NayutaSettings.KEY_ENGLISH,
                    NayutaSettings.KEY_SURFACE_RERANK,
                    NayutaSettings.KEY_AMBIGUOUS_FOCUS_BETA,
                    NayutaSettings.KEY_FLICK_SENSITIVITY,
                    // 英字 UX のうち、ロジック参照だけで足りるものは再構築しない
                    NayutaSettings.KEY_AUTO_CAPITALIZE,
                    NayutaSettings.KEY_DOUBLE_SPACE_PERIOD,
                    NayutaSettings.KEY_SPACE_SWIPE_CURSOR,
                    NayutaSettings.KEY_DELETE_SWIPE_WORD,
                    NayutaSettings.KEY_ENGLISH_PREDICTION,
                    NayutaSettings.KEY_AUTO_SWITCH_INPUT_TYPE -> Unit
                    // 上部バーの中身だけが変わるのでキーボードは作り直さない
                    NayutaSettings.KEY_ALPHABET_TOOLBAR -> updateTopBar()
                    NayutaSettings.KEY_ALPHABET_LAYOUT -> refreshKeyboardLayout()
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
        converter = Converters.get(this)
        convertExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "nayuta-convert")
        }
        alphabetController = AlphabetInputController(inputConnectionPort())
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

    /** 英単語予測を初回利用時に読み込む（起動時間を増やさないための遅延生成）。 */
    private fun getEnglishPredictor(): EnglishWordPredictor {
        englishPredictor?.let { return it }
        val loaded = EnglishWordPredictor.get(this)
        englishPredictor = loaded
        return loaded
    }

    override fun onDestroy() {
        convertExecutor?.shutdownNow()
        convertExecutor = null
        uiHandler.removeCallbacksAndMessages(null)
        com.nayuta.ime.NayutaSettings.unregister(prefListener)
        com.nayuta.ime.debug.DebugHooks.detachService(this)
        super.onDestroy()
    }

    override fun onCreateInputView(): View {
        android.util.Log.d("NayutaInset", "onCreateInputView called")
        // 端末のダークモード設定を反映してから組む
        KeyboardColors.resolve(this)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(KeyboardColors.keyboardBackground)
            // QWERTY 最上段の押下バルーン・長押しポップアップは、キーボードの
            // 上端より上（上部バーの帯）へはみ出して描く必要がある。
            clipChildren = false
            clipToPadding = false
        }

        // 端末によっては IME のウィンドウがナビゲーションバー（ジェスチャーバー）
        // の裏まで伸びて最下段のキーが隠れる。一方、窓がバーの上で止まっている
        // 端末（AQUOS など）では同じインセット値を足すと余白が二重になる。
        // 実際の画面座標で「重なっている分だけ」を補正する。
        //
        // アタッチ時の 1 回だけ計算すると、レイアウト前で height が 0 だったり、
        // IME 表示アニメーション中でインセットが 0 だったりした値のまま固定され、
        // 余白が出たり消えたりする（issue #1 / #2）。インセット変化とレイアウト
        // 変化の両方で再計算する。
        root.setOnApplyWindowInsetsListener { v, insets ->
            v.post { applyBottomInset(v) }
            insets
        }
        root.addOnLayoutChangeListener { v, _, _, _, _, _, _, _, _ ->
            v.post { applyBottomInset(v) }
        }

        val candidates = CandidateView(this).apply {
            onCandidateSelected = { index, _ -> selectCandidate(index) }
        }
        val toolbar = AlphabetToolbarView(this).apply {
            onInsertText = { text -> onText(text) }
            onCursorMove = { direction -> onSpaceSwipeCursor(if (direction == FlickDirection.LEFT) -1 else 1) }
        }
        val keyboard = FlickKeyboardView(this).apply {
            listener = this@NayutaImeService
            setLayout(layoutFor(mode))
        }

        // 候補バーとクイック記号バーは同じ 48dp の帯に重ねる。候補があるときは
        // 候補、無いときはクイック記号バーを出し、どちらも無ければ帯ごと畳む。
        val topBar = FrameLayout(this).apply {
            clipChildren = false
            clipToPadding = false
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
        }
        toolbar.visibility = View.GONE
        topBar.visibility = View.GONE

        root.addView(
            topBar,
            // Gboard のサジェスチョン行と同じ 48dp（Material の最小タップ領域）
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(48)),
        )
        root.addView(
            keyboard,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ),
        )

        candidateView = candidates
        alphabetToolbarView = toolbar
        topBarContainer = topBar
        keyboardView = keyboard
        com.nayuta.ime.debug.DebugHooks.attachInputViews(keyboard, candidates)
        updateTopBar()
        return root
    }

    /**
     * ナビゲーションバーと重なっている分だけ下パディングを入れる。
     *
     * IME のウィンドウは端末によって「画面下端まで伸びる」場合と
     * 「ナビゲーションバーの上で止まる」場合がある。実際の画面座標で
     * 重なりを測ることで、どちらでも余白が二重にならない。
     *
     * パディングが変わるときだけ `setPadding` する（レイアウトの再入を防ぐ）。
     */
    private fun applyBottomInset(v: View) {
        if (v.height <= 0) return
        val insets = v.rootWindowInsets ?: return
        val navBottom = if (Build.VERSION.SDK_INT >= 30) {
            insets.getInsets(WindowInsets.Type.systemBars()).bottom
        } else {
            @Suppress("DEPRECATION")
            insets.systemWindowInsetBottom
        }
        val screenH = screenHeightPx()
        if (screenH <= 0) return
        val loc = IntArray(2)
        v.getLocationOnScreen(loc)
        val viewBottom = loc[1] + v.height
        val navTop = screenH - navBottom
        // 重なりはナビゲーションバーの高さを超えない（座標が過渡状態でも暴れない）
        val wanted = (viewBottom - navTop).coerceIn(0, navBottom)
        if (v.paddingBottom != wanted) {
            v.setPadding(0, 0, 0, wanted)
            android.util.Log.d(
                "NayutaInset",
                "screenH=$screenH navBottom=$navBottom viewBottom=$viewBottom navTop=$navTop pad=$wanted",
            )
        }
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

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        val wasDark = KeyboardColors.isDark
        if (KeyboardColors.resolve(this) == wasDark) return
        // テーマが変わったときだけ塗り直す
        candidateView?.applyTheme()
        alphabetToolbarView?.applyTheme()
        keyboardView?.applyTheme()
        (keyboardView?.parent as? View)?.setBackgroundColor(KeyboardColors.keyboardBackground)
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        resetComposing(finishComposing = true)
        // 入力欄の種類（メール / URL / パスワード / 数値）からモードと自動大文字化を決める
        val ctx = EditorContext.from(info)
        mode = alphabetController.onStartInput(ctx, mode, currentAlphabetSettings())
        alphabetToolbarView?.setFieldKind(ctx.fieldKind)
        // 入力欄が変わったので押下中・ダブルタップ履歴を持ち越さない
        keyboardView?.resetInputState()
        refreshKeyboardLayout()
        updateEnglishPredictions()
        // 表示のたびにインセットを取り直す（ウィンドウの高さが変わることがある）
        keyboardView?.rootView?.requestApplyInsets()
    }

    override fun onFinishInput() {
        super.onFinishInput()
        resetComposing(finishComposing = true)
    }

    /**
     * ユーザーがテキスト欄を直接タップしてカーソルを動かしたときの追従処理。
     *
     * - 単語ごとの変換モード中: 未確定テキスト内のタップ位置から該当文節を逆引きして選択する
     *   （アプリ側が未確定状態を保ってくれる入力欄でのベストエフォート対応）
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
        if (segMode && segCands.isNotEmpty()) {
            handleSegmentSelectionTap(
                oldSelStart = oldSelStart,
                oldSelEnd = oldSelEnd,
                newSelStart = newSelStart,
                newSelEnd = newSelEnd,
                candidatesStart = candidatesStart,
                candidatesEnd = candidatesEnd,
            )
            return
        }
        if (!mode.isDirectInput &&
            state == ComposingState.COMPOSING &&
            livePreview != null &&
            liveSegments.isNotEmpty()
        ) {
            handleLiveSelectionTap(
                oldSelStart = oldSelStart,
                oldSelEnd = oldSelEnd,
                newSelStart = newSelStart,
                newSelEnd = newSelEnd,
                candidatesStart = candidatesStart,
                candidatesEnd = candidatesEnd,
            )
            return
        }
        if (!mode.isDirectInput || state != ComposingState.IDLE) return
        if (oldSelStart == newSelStart && oldSelEnd == newSelEnd) return
        if (::alphabetController.isInitialized) {
            // ダブルスペース時刻などを壊さず、自動大文字化と予測候補だけを追従させる
            if (alphabetController.syncAutoCapitalize(currentAlphabetSettings())) {
                refreshKeyboardLayout()
            }
            updateEnglishPredictions()
        }
    }

    /** 横画面でも全画面抽出モードにはしない（キーボードのみ表示）。 */
    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        // 入力中に戻るキー: まず未確定入力を消す。空なら通常どおり閉じる。
        if (keyCode == KeyEvent.KEYCODE_BACK && state != ComposingState.IDLE) {
            resetComposing(finishComposing = true)
            return true
        }
        // 入力中の矢印キー: アプリ側に渡すと変換が確定してしまうため、
        // キーボードの ◀▶ と同じカーソル処理に流す（#5）
        if (state != ComposingState.IDLE) {
            val direction = when (keyCode) {
                KeyEvent.KEYCODE_DPAD_LEFT -> FlickDirection.LEFT
                KeyEvent.KEYCODE_DPAD_RIGHT -> FlickDirection.RIGHT
                KeyEvent.KEYCODE_DPAD_UP -> FlickDirection.UP
                KeyEvent.KEYCODE_DPAD_DOWN -> FlickDirection.DOWN
                else -> null
            }
            if (direction != null) {
                onCursorMove(direction)
                return true
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    // ------------------------------------------------------------------
    // キーボードからの入力
    // ------------------------------------------------------------------

    override fun onText(text: String) {
        // 英字・記号・数字は日本語の未確定読み・変換を通さず直接コミットする
        if (mode.isDirectInput) {
            commitDirectText(text)
            return
        }
        if (segMode) commitSegments()
        if (state == ComposingState.CONVERTING) commitCurrent()

        when (text) {
            KanaMarks.DAKUTEN -> applyMark(DAKUTEN_MAP, KanaMarks.DAKUTEN_CHAR)
            KanaMarks.HANDAKUTEN -> applyMark(HANDAKUTEN_MAP, KanaMarks.HANDAKUTEN_CHAR)
            else -> {
                reading.insert(cursor, text)
                cursor += text.length
            }
        }

        candidates = emptyList()
        selectedIndex = 0
        clearLivePreview()
        state = if (reading.isEmpty()) ComposingState.IDLE else ComposingState.COMPOSING
        render()
        scheduleLiveConversion()
    }

    /**
     * 長押しポップアップで選ばれた文字列の入力。
     *
     * 英字・記号・数字では通常の 1 文字入力と同じ扱い（自動大文字化・予測候補を更新する）。
     */
    override fun onPopupText(text: String) {
        if (!mode.isDirectInput) {
            onText(text)
            return
        }
        commitDirectText(text)
    }

    /**
     * 直接入力モード（英字・記号・数字）での 1 文字入力。
     *
     * 未確定の読みが残っていれば先に確定し、[text] をそのままコミットする。
     * ライブ変換・候補表示は行わない。Shift・自動大文字化は
     * [AlphabetInputController] が判断する。
     */
    private fun commitDirectText(text: String) {
        if (segMode) commitSegments()
        if (state != ComposingState.IDLE || reading.isNotEmpty()) commitCurrent()
        if (alphabetController.onDirectText(text, currentAlphabetSettings())) {
            refreshKeyboardLayout()
        }
        updateEnglishPredictions()
    }

    /** 入力が 500ms 止まったら変換を走らせる（ライブ変換）。 */
    private fun scheduleLiveConversion() {
        cancelLiveConversion()
        if (segMode) return
        if (reading.isEmpty()) return
        // 読みの途中にカーソルがあるときは、勝手に変換結果へ差し替えない
        if (cursor != reading.length) return
        val target = reading.toString()
        val delay = NayutaSettings.liveDelayMs
        if (delay <= 0) return
        val job = Runnable { startLiveConversion(target) }
        liveJob = job
        uiHandler.postDelayed(job, delay.toLong())
    }

    private fun cancelLiveConversion() {
        liveJob?.let { uiHandler.removeCallbacks(it) }
        liveJob = null
    }

    /**
     * ライブ変換。読みは保持したまま、表示だけ変換結果に差し替える。
     *
     * `engine.segments()` の結果を保持しておくことで、変換キーを押さなくても
     * テキスト欄の文字を直接タップした瞬間に 0ms で文節訂正へ入れる。
     */
    private fun startLiveConversion(target: String) {
        if (state != ComposingState.COMPOSING) return
        if (reading.toString() != target) return
        val engine = converter ?: return
        val executor = convertExecutor ?: return
        val generation = ++convertGeneration
        val contextBefore = contextBeforeCursor()
        val contextAfter = contextAfterCursor()

        executor.execute {
            val segs = try {
                engine.segments(target, contextBefore, contextAfter)
            } catch (e: Exception) {
                // 例外そのものは常に残すが、入力中の読みは debug ビルドだけに出す
                android.util.Log.e("NayutaIme", "live segments failed", e)
                Logging.d("NayutaIme") { "live segments failed: $target" }
                emptyList()
            }
            val preview = if (segs.isNotEmpty()) {
                segs.joinToString("") { sg ->
                    sg.candidates.firstOrNull() ?: target.substring(
                        sg.start.coerceIn(0, target.length),
                        sg.end.coerceIn(0, target.length),
                    )
                }.ifEmpty { target }
            } else {
                val fallback = try {
                    engine.convert(target, contextBefore, contextAfter)
                } catch (e: Exception) {
                    android.util.Log.e("NayutaIme", "live convert failed", e)
                    Logging.d("NayutaIme") { "live convert failed: $target" }
                    emptyList()
                }
                fallback.firstOrNull() ?: target
            }
            uiHandler.post {
                if (generation != convertGeneration) return@post
                if (reading.toString() != target) return@post
                if (state != ComposingState.COMPOSING) return@post
                if (cursor != reading.length) return@post
                livePreview = preview
                liveSegments = segs
                liveSegmentsReading = target
                liveSegmentsContext = contextBefore
                render(candidatesChanged = false)
            }
        }
    }

    private fun clearLivePreview() {
        livePreview = null
        liveSegments = emptyList()
        liveSegmentsReading = ""
        liveSegmentsContext = ""
        awaitingLiveSelectionEcho = false
    }

    override fun onDelete() {
        // 直接入力モード（英字・記号・数字）のアイドル状態では、自動大文字化を見直しながら 1 文字消す
        if (mode.isDirectInput && state == ComposingState.IDLE) {
            if (alphabetController.onDirectDelete(currentAlphabetSettings())) {
                refreshKeyboardLayout()
            }
            updateEnglishPredictions()
            return
        }
        if (segMode) exitSegmentMode()
        when (state) {
            ComposingState.CONVERTING -> {
                // 変換中に削除 → 読みの編集に戻る
                candidates = emptyList()
                selectedIndex = 0
                clearLivePreview()
                if (reading.isEmpty()) {
                    endComposingWithEmpty()
                    return
                }
                state = ComposingState.COMPOSING
                render()
                scheduleLiveConversion()
            }

            ComposingState.COMPOSING -> {
                if (cursor > 0) {
                    reading.deleteCharAt(cursor - 1)
                    cursor--
                }
                clearLivePreview()
                if (reading.isEmpty()) {
                    endComposingWithEmpty()
                    return
                }
                render()
                scheduleLiveConversion()
            }

            ComposingState.IDLE -> deleteOneCharBeforeCursor()
        }
    }

    override fun onConvert() {
        if (segMode) {
            cycleSegmentCandidate()
            return
        }
        when (state) {
            ComposingState.CONVERTING -> {
                if (candidates.size > 1) {
                    selectedIndex = (selectedIndex + 1) % candidates.size
                    render(candidatesChanged = false)
                }
            }

            ComposingState.COMPOSING -> startSegmentMode()
            ComposingState.IDLE -> Unit
        }
    }

    override fun onSpace() {
        // 英字・記号では未確定の読みを確定してから半角スペースを直接入れる（数字には元々スペースキーが無い）
        // （文節変換モードには入らない）。2 回目のスペースは「. 」になる。
        if (mode.isDirectInput) {
            if (state != ComposingState.IDLE || reading.isNotEmpty()) commitCurrent()
            if (alphabetController.onDirectSpace(currentAlphabetSettings())) {
                refreshKeyboardLayout()
            }
            updateEnglishPredictions()
            return
        }
        if (segMode) {
            cycleSegmentCandidate()
            return
        }
        when (state) {
            ComposingState.CONVERTING -> {
                commitCurrent()
                insertText(spaceForMode())
            }

            // かな入力中は空白キー = 変換（単語ごとの変換モードに入る）
            ComposingState.COMPOSING -> startSegmentMode()
            ComposingState.IDLE -> insertText(spaceForMode())
        }
    }

    override fun onCursorMove(direction: FlickDirection) {
        if (segMode) {
            when (direction) {
                FlickDirection.LEFT -> adjustSegmentBoundary(left = true)
                FlickDirection.RIGHT -> adjustSegmentBoundary(left = false)
                // 上下は語の移動。ベータ機能で自信のある語を飛ばしていても、
                // 手で前後の語へ戻れる逃げ道を必ず残す。
                FlickDirection.UP -> if (segActive > 0) {
                    segActive--
                    renderSegmentMode()
                }

                FlickDirection.DOWN -> if (segActive < segCands.size - 1) {
                    segActive++
                    renderSegmentMode()
                }

                FlickDirection.CENTER -> Unit
            }
            return
        }
        when (state) {
            ComposingState.IDLE -> sendCursorKey(direction)

            // 入力中: 左右は確定せず読みの中を移動、上下は読みを確定して移動（#5, #6）
            // 端にいても矢印操作でライブ変換のプレビューは解除する
            ComposingState.COMPOSING -> handleComposingMove(direction, forceRender = true)

            ComposingState.CONVERTING -> {
                // 候補を確定せず、読みの編集に戻してカーソルを動かす（#5）
                candidates = emptyList()
                selectedIndex = 0
                clearLivePreview()
                state = if (reading.isEmpty()) ComposingState.IDLE else ComposingState.COMPOSING
                if (state == ComposingState.COMPOSING) {
                    handleComposingMove(direction, forceRender = true)
                } else {
                    render()
                    sendCursorKey(direction)
                }
            }
        }
    }

    private fun handleComposingMove(direction: FlickDirection, forceRender: Boolean = false) {
        when (direction) {
            FlickDirection.LEFT,
            FlickDirection.RIGHT -> moveComposingCursor(direction, forceRender)

            FlickDirection.UP,
            FlickDirection.DOWN -> commitReadingAndMove(direction)

            FlickDirection.CENTER -> Unit
        }
    }

    /**
     * 上下移動は読みの行を離れるため、読みをそのまま（変換せずに）確定してから動かす。
     * 左右のように読みの中へ留まることはできない。
     */
    private fun commitReadingAndMove(direction: FlickDirection) {
        val ic = currentInputConnection ?: return
        val raw = reading.toString()
        if (raw.isNotEmpty()) ic.commitText(raw, 1)
        resetComposing(finishComposing = false)
        sendCursorKey(direction)
    }

    /**
     * 未確定の読みの中のカーソルを動かす。左右のみ。
     * 端にいるときは何もしない（勝手に確定しない）。
     */
    private fun moveComposingCursor(direction: FlickDirection, forceRender: Boolean = false) {
        val moved = when (direction) {
            FlickDirection.LEFT -> if (cursor > 0) {
                cursor--
                true
            } else {
                false
            }

            FlickDirection.RIGHT -> if (cursor < reading.length) {
                cursor++
                true
            } else {
                false
            }

            else -> false
        }
        if (!moved && !forceRender) return
        // 読みの途中ではライブ変換のプレビューを出さない
        cancelLiveConversion()
        clearLivePreview()
        render()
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
     * - 未確定（入力中・変換中・ライブ変換のプレビュー中）なら **確定だけ** 行う。
     *   ここで改行まで入れてしまうと「変換したら改行された」ことになる。
     * - 何も未確定でないときだけ Enter。単一行の入力欄（検索・送信など）は
     *   エディタアクションを実行し、複数行なら改行する。
     */
    override fun onEnter() {
        if (segMode) {
            commitSegments()
            return
        }
        val ic = currentInputConnection ?: return

        if (state != ComposingState.IDLE) {
            commitCurrent()
            return
        }

        val imeOptions = currentInputEditorInfo?.imeOptions ?: 0
        // 複数行の入力欄は IME_FLAG_NO_ENTER_ACTION が立っていて、
        // Enter は「送信」ではなく「改行」として扱う必要がある。
        val newlineField = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        val action = imeOptions and EditorInfo.IME_MASK_ACTION
        if (!newlineField &&
            action != EditorInfo.IME_ACTION_NONE &&
            action != EditorInfo.IME_ACTION_UNSPECIFIED
        ) {
            ic.performEditorAction(action)
            if (mode.isDirectInput) updateEnglishPredictions()
        } else {
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
            ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
            // 改行後は新しい行の文頭なので、英字の自動大文字化を評価し直す。
            // sendKeyEvent はエディタ側で非同期に処理されるため、次フレームでも再評価する。
            if (mode.isDirectInput) {
                if (alphabetController.onAfterEnter(currentAlphabetSettings())) {
                    refreshKeyboardLayout()
                }
                updateEnglishPredictions()
                uiHandler.post {
                    if (!mode.isDirectInput) return@post
                    if (alphabetController.onAfterEnter(currentAlphabetSettings())) {
                        refreshKeyboardLayout()
                    }
                    updateEnglishPredictions()
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // 単語ごとの変換モード
    // ------------------------------------------------------------------

    /** 保留中の読みを単語に区切り、編集対象を選択状態にする。 */
    private fun startSegmentMode() {
        val target = reading.toString()
        Logging.d("NayutaSeg") { "start target=$target state=$state" }
        if (target.isEmpty()) return
        cancelLiveConversion()

        // ライブ変換で同じ読みの文節がすでに手元にあれば 0ms でそのまま入る
        if (livePreview != null && liveSegments.isNotEmpty() && liveSegmentsReading == target) {
            enterSegmentModeFromSegments(
                target = target,
                ctx = liveSegmentsContext,
                segs = liveSegments,
                focusIndex = null,
            )
            return
        }

        val engine = converter ?: return
        val executor = convertExecutor ?: return
        val gen = ++segGeneration
        val ctx = contextBeforeCursor()
        val rightCtx = contextAfterCursor()

        executor.execute {
            val segs = try {
                engine.segments(target, ctx, rightCtx)
            } catch (e: Exception) {
                emptyList()
            }
            uiHandler.post {
                if (gen != segGeneration) return@post
                if (reading.toString() != target) return@post
                enterSegmentModeFromSegments(
                    target = target,
                    ctx = ctx,
                    segs = segs,
                    focusIndex = null,
                )
            }
        }
    }

    /**
     * 取得済みの [segs] から単語ごとの変換モードへ入る共通処理。
     *
     * [focusIndex] が指定されていればその文節へ直接フォーカスし（テキスト欄タップ時）、
     * `null` なら設定に応じた既定位置（先頭または最初の曖昧語）に置く。
     */
    private fun enterSegmentModeFromSegments(
        target: String,
        ctx: String,
        segs: List<Segment>,
        focusIndex: Int?,
    ) {
        segBounds.clear()
        segBounds.add(0)
        for (sg in segs) {
            if (sg.start == segBounds.last() && sg.end > sg.start) segBounds.add(sg.end)
        }
        if (segBounds.last() != target.length) segBounds.add(target.length)
        Logging.d("NayutaSeg") { "enter segs=${segs.size} bounds=$segBounds focus=$focusIndex" }
        if (segBounds.size < 2) return

        segReading = target
        segBaseContext = ctx
        segResplitTailIndex = -1
        segCands.clear(); segSel.clear(); segTouched.clear()
        segAmbiguous.clear(); segAmbiguityScores.clear()
        for (i in 0 until segBounds.size - 1) {
            // 変換器が返した候補をそのまま使う（0 番目 = ライブ変換の採用表記）。
            // ここで candidatesOf() に上書きすると、押した瞬間に文が崩れる。
            val sg = segs.getOrNull(i)
                ?.takeIf { it.start == segBounds[i] && it.end == segBounds[i + 1] }
            val fromSeg = sg?.candidates.orEmpty()
            segCands.add(if (fromSeg.isNotEmpty()) fromSeg else candidatesOf(target, i))
            segSel.add(0)
            segTouched.add(false)
            segAmbiguous.add(sg?.ambiguous == true)
            segAmbiguityScores.add(sg?.ambiguityScore ?: Float.NEGATIVE_INFINITY)
        }
        segActive = focusIndex?.coerceIn(0, segCands.lastIndex) ?: initialSegmentIndex(
            segAmbiguous,
            segAmbiguityScores,
            NayutaSettings.ambiguousFocusBetaEnabled,
        )
        segMode = true
        clearLivePreview()
        renderSegmentMode()
    }

    private fun candidatesOf(target: String, i: Int): List<String> {
        val part = target.substring(segBounds[i], segBounds[i + 1])
        val c = converter?.candidatesFor(part).orEmpty()
        return if (c.isEmpty()) listOf(part) else c
    }

    private fun currentSegmentSurface(i: Int): String {
        if (i !in segCands.indices) return ""
        return segCands[i].getOrNull(segSel[i])
            ?: segReading.substring(segBounds[i], segBounds[i + 1])
    }

    private fun currentSegmentSurfaces(): List<String> =
        segCands.indices.map { currentSegmentSurface(it) }

    /** 編集対象の文節を指定インデックスへ切り替える（テキスト欄タップ用）。 */
    private fun focusSegment(index: Int) {
        if (!segMode || segCands.isEmpty()) return
        val target = index.coerceIn(0, segCands.size - 1)
        if (target == segActive) return
        segActive = target
        renderSegmentMode()
    }

    /**
     * ライブ変換プレビュー表示中にテキスト欄を直接タップしたとき、
     * 「変換」キーを押さずにタップした文節の訂正モードへ即座に入る。
     */
    private fun handleLiveSelectionTap(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        val targetReading = reading.toString()
        val preview = livePreview ?: return
        if (liveSegments.isEmpty() || liveSegmentsReading != targetReading) return
        if (candidatesStart < 0 || candidatesEnd <= candidatesStart) return

        val rel = newSelStart - candidatesStart
        android.util.Log.d(
            "NayutaSeg",
            "liveTap old=$oldSelStart..$oldSelEnd new=$newSelStart..$newSelEnd " +
                "cand=$candidatesStart..$candidatesEnd rel=$rel echo=$awaitingLiveSelectionEcho",
        )
        if (awaitingLiveSelectionEcho && rel == preview.length && newSelStart == newSelEnd) {
            awaitingLiveSelectionEcho = false
            return
        }
        awaitingLiveSelectionEcho = false

        if (oldSelStart == newSelStart && oldSelEnd == newSelEnd) return
        if (newSelStart !in candidatesStart..candidatesEnd) return

        val liveSurfaces = liveSegments.map { sg ->
            sg.candidates.firstOrNull() ?: targetReading.substring(
                sg.start.coerceIn(0, targetReading.length),
                sg.end.coerceIn(0, targetReading.length),
            )
        }
        val targetIdx = segmentIndexForSurfaceOffset(
            surfaces = liveSurfaces,
            offset = rel,
            includeTrailingEnd = true,
        ) ?: return
        enterSegmentModeFromSegments(
            target = targetReading,
            ctx = liveSegmentsContext,
            segs = liveSegments,
            focusIndex = targetIdx,
        )
    }

    /**
     * テキスト欄を直接タップしたときの選択変化から、未確定テキスト内の該当文節へ移動する。
     */
    private fun handleSegmentSelectionTap(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        if (candidatesStart < 0 || candidatesEnd <= candidatesStart) return
        val surfaces = currentSegmentSurfaces()
        val totalLen = surfaces.sumOf { it.length }
        if (totalLen <= 0) return

        val rel = newSelStart - candidatesStart
        android.util.Log.d(
            "NayutaSeg",
            "segTap old=$oldSelStart..$oldSelEnd new=$newSelStart..$newSelEnd " +
                "cand=$candidatesStart..$candidatesEnd rel=$rel echo=$awaitingSegmentSelectionEcho",
        )
        if (awaitingSegmentSelectionEcho && rel == totalLen && newSelStart == newSelEnd) {
            awaitingSegmentSelectionEcho = false
            return
        }
        awaitingSegmentSelectionEcho = false

        if (oldSelStart == newSelStart && oldSelEnd == newSelEnd) return
        if (newSelStart !in candidatesStart..candidatesEnd) return

        val target = segmentIndexForSurfaceOffset(
            surfaces = surfaces,
            offset = rel,
            includeTrailingEnd = true,
        ) ?: return
        if (target != segActive) {
            focusSegment(target)
        }
    }

    /** 選択中の語を青ハイライト＋下線、曖昧な他文節を薄いオレンジでハイライトして出力する。 */
    private fun renderSegmentMode() {
        val ic = currentInputConnection ?: return
        if (!segMode || segCands.isEmpty()) return
        val sb = SpannableStringBuilder()
        for (i in segCands.indices) {
            val surface = currentSegmentSurface(i)
            val ambiguous = segAmbiguous.getOrElse(i) { false }
            val start = sb.length
            sb.append(surface)
            if (sb.length > start) {
                when {
                    i == segActive -> {
                        sb.setSpan(
                            BackgroundColorSpan(0x330B57D0),
                            start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                        )
                        sb.setSpan(UnderlineSpan(), start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    }

                    ambiguous -> {
                        sb.setSpan(
                            BackgroundColorSpan(0x26D96500),
                            start, sb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                        )
                    }
                }
            }
        }
        awaitingSegmentSelectionEcho = true
        ic.setComposingText(sb, 1)
        val cur = segCands[segActive]
        candidateView?.submit(cur, segSel[segActive].coerceIn(0, cur.size - 1))
        updateTopBar()
    }

    /**
     * 選択中の語の長さ（区切り）を 1 文字単位で変える。
     *
     * 区切りを変えた直後は `i` と直後を即座に仮反映して体感を保ちつつ、
     * バックグラウンドで `i + 1` 以降の残りの読みを文脈付きで再変換（末尾リスプリット）し、
     * 後ろの文字が連鎖して崩れるのを防ぐ。
     */
    private fun adjustSegmentBoundary(left: Boolean) {
        Logging.d("NayutaSeg") { "adjust left=$left segMode=$segMode active=$segActive" }
        if (!segMode || segCands.isEmpty()) return
        val i = segActive
        if (left) {
            if (segBounds[i + 1] - segBounds[i] > 1) {
                segBounds[i + 1] -= 1
                // 最後の語を縮めたときは、はみ出した分を新しい語として足す
                if (i == segCands.size - 1 && segBounds[i + 1] < segReading.length) {
                    segBounds.add(segReading.length)
                    segCands.add(emptyList())
                    segSel.add(0)
                    segTouched.add(false)
                    segAmbiguous.add(false)
                    segAmbiguityScores.add(Float.NEGATIVE_INFINITY)
                }
                refreshSegment(i)
                if (i + 1 < segCands.size) refreshSegment(i + 1)
                segTouched[i] = true
                renderSegmentMode()
                resplitSuffixAfter(i)
            } else if (i > 0) {
                focusSegment(i - 1)
            }
        } else {
            if (segBounds[i + 1] < segReading.length) {
                segBounds[i + 1] += 1
                // 飲み込まれた後続の空文節を先に詰める
                while (i + 1 < segCands.size && segBounds[i + 2] <= segBounds[i + 1]) {
                    removeSegmentAt(i + 1)
                }
                refreshSegment(i)
                if (i + 1 < segCands.size) refreshSegment(i + 1)
                segTouched[i] = true
                renderSegmentMode()
                resplitSuffixAfter(i)
            } else if (i < segCands.size - 1) {
                focusSegment(i + 1)
            }
        }
    }

    private fun removeSegmentAt(index: Int) {
        if (index !in segCands.indices) return
        segBounds.removeAt(index)
        segCands.removeAt(index)
        segSel.removeAt(index)
        segTouched.removeAt(index)
        segAmbiguous.removeAt(index)
        segAmbiguityScores.removeAt(index)
    }

    /**
     * [prefixIndex] までの文節を固定したまま、その後ろの読みを文脈付きで再変換する。
     *
     * 区切り調整を連打しても [segGeneration] で古い結果を捨てるため、
     * 最後の区切り位置に対する結果だけが反映される。
     */
    private fun resplitSuffixAfter(prefixIndex: Int) {
        if (!segMode || prefixIndex !in segCands.indices) return
        val tailStart = segBounds.getOrNull(prefixIndex + 1) ?: return
        val targetReading = segReading
        if (tailStart >= targetReading.length) {
            segGeneration++
            segResplitTailIndex = -1
            return
        }
        val engine = converter ?: return
        val executor = convertExecutor ?: return
        val gen = ++segGeneration
        segResplitTailIndex = prefixIndex + 1

        val suffixReading = targetReading.substring(tailStart)
        val prefixSurfaces = (0..prefixIndex).map { currentSegmentSurface(it) }
        val prefixContext = buildPrefixContext(
            baseContext = segBaseContext,
            prefixSurfaces = prefixSurfaces,
            maxLength = CONTEXT_MAX_LENGTH,
        )
        val rightCtx = contextAfterCursor()

        executor.execute {
            val tailSegs = try {
                engine.segments(suffixReading, prefixContext, rightCtx)
            } catch (e: Exception) {
                android.util.Log.e("NayutaSeg", "resplit suffix failed", e)
                Logging.d("NayutaSeg") { "resplit suffix failed: $suffixReading" }
                emptyList()
            }
            uiHandler.post {
                if (gen != segGeneration) return@post
                if (!segMode || segReading != targetReading) return@post
                if (prefixIndex !in segCands.indices) return@post
                if (segBounds.getOrNull(prefixIndex + 1) != tailStart) return@post

                val entries = normalizeTailSegments(
                    fullReading = targetReading,
                    tailStart = tailStart,
                    tailSegments = tailSegs,
                    fallbackCandidates = { part ->
                        val c = converter?.candidatesFor(part).orEmpty()
                        if (c.isEmpty()) listOf(part) else c
                    },
                )
                if (entries.isEmpty()) {
                    segResplitTailIndex = -1
                    return@post
                }

                val tailIndex = prefixIndex + 1
                while (segCands.size > tailIndex) {
                    segCands.removeAt(segCands.lastIndex)
                    segSel.removeAt(segSel.lastIndex)
                    segTouched.removeAt(segTouched.lastIndex)
                    segAmbiguous.removeAt(segAmbiguous.lastIndex)
                    segAmbiguityScores.removeAt(segAmbiguityScores.lastIndex)
                }
                while (segBounds.size > tailIndex + 1) {
                    segBounds.removeAt(segBounds.lastIndex)
                }
                for (entry in entries) {
                    segBounds.add(entry.end)
                    segCands.add(entry.candidates)
                    segSel.add(entry.selected)
                    segTouched.add(entry.touched)
                    segAmbiguous.add(entry.ambiguous)
                    segAmbiguityScores.add(entry.ambiguityScore)
                }
                segResplitTailIndex = -1
                segActive = segActive.coerceIn(0, segCands.lastIndex)
                renderSegmentMode()
            }
        }
    }

    private fun cycleSegmentCandidate() {
        if (segCands.isEmpty()) return
        val cur = segCands[segActive]
        if (cur.size > 1) {
            if (segResplitTailIndex in 0..segActive) {
                segGeneration++
                segResplitTailIndex = -1
            }
            segSel[segActive] = (segSel[segActive] + 1) % cur.size
            segTouched[segActive] = true
            setSegmentAmbiguity(segActive, false, Float.NEGATIVE_INFINITY)
        }
        renderSegmentMode()
    }

    private fun refreshSegment(i: Int) {
        if (i < 0 || i >= segCands.size) return
        segCands[i] = candidatesOf(segReading, i)
        segSel[i] = 0
        // 区切りを手で変えた語は変換器の判定が当てはまらないので「自信あり」に戻す。
        setSegmentAmbiguity(i, false, Float.NEGATIVE_INFINITY)
    }

    /** [segAmbiguous] / [segAmbiguityScores] を要素数に合わせて安全に更新する。 */
    private fun setSegmentAmbiguity(i: Int, ambiguous: Boolean, score: Float) {
        if (i < 0 || i >= segCands.size) return
        while (segAmbiguous.size <= i) segAmbiguous.add(false)
        while (segAmbiguityScores.size <= i) segAmbiguityScores.add(Float.NEGATIVE_INFINITY)
        segAmbiguous[i] = ambiguous
        segAmbiguityScores[i] = score
    }

    private fun commitSegments() {
        val ic = currentInputConnection
        // 変換開始前に控えた確定済み文脈をオンライン学習へ渡す
        val ctx = segBaseContext
        val snapshot = segCands.indices.map { i ->
            Triple(
                segReading.substring(segBounds[i], segBounds[i + 1]),
                segCands[i],
                segSel[i],
            )
        }
        val out = buildString {
            for (i in segCands.indices) append(segCands[i].getOrNull(segSel[i]) ?: "")
        }
        if (ic != null && out.isNotEmpty()) ic.commitText(out, 1)

        // パスワード欄・シークレットモードでは一切学習しない。
        //
        // 英字側は privateOrNoSuggestions で止めているが、日本語はここを通るので
        // 別に見る必要がある（パスワード欄でも「かな」キーで KANA モードに切り替えられる）。
        val learnable = !alphabetController.editorContext.privateOrNoSuggestions

        // 1) 辞書に無い未知語・独自表記を手で選んだ場合だけユーザー辞書に覚える
        //    （システム辞書に既存の同音異義語は丸暗記せず、AI の文脈判定を残す）
        //    設定で自動登録をオフにしているときは何もしない（#37）。
        if (learnable && NayutaSettings.userDictAutoLearnEnabled) {
            val ud = UserDictionary.get(applicationContext)
            for (i in segCands.indices) {
                if (!segTouched.getOrElse(i) { false }) continue
                val r = segReading.substring(segBounds[i], segBounds[i + 1])
                val s = segCands[i].getOrNull(segSel[i]) ?: continue
                if (r.isNotEmpty() && s.isNotEmpty() && converter?.shouldAutoLearnUserWord(r, s) != false) {
                    ud.add(r, s)
                }
            }
        }

        // 2) 確定履歴の学習（Rust の `ChoiceLearner`。設定で有効なときだけ反映される）。
        //    先行文節の確定表記を逐次コンテキストへ足しながら渡す。
        val engine = converter
        val executor = convertExecutor
        if (learnable && engine != null && executor != null) {
            executor.execute {
                var runCtx = ctx
                for ((r, cands, chosen) in snapshot) {
                    try {
                        engine.learn(runCtx, r, cands, chosen)
                    } catch (e: Exception) {
                        android.util.Log.e("NayutaOnline", "learn failed", e)
                    }
                    val chosenSurf = cands.getOrNull(chosen).orEmpty()
                    if (chosenSurf.isNotEmpty()) {
                        runCtx = (runCtx + chosenSurf).takeLast(CONTEXT_MAX_LENGTH)
                    }
                }
            }
        }

        exitSegmentMode()
        resetComposing(finishComposing = true)
    }

    private fun exitSegmentMode() {
        segMode = false
        segBaseContext = ""
        segResplitTailIndex = -1
        awaitingSegmentSelectionEcho = false
        segCands.clear(); segBounds.clear(); segSel.clear(); segTouched.clear()
        segAmbiguous.clear(); segAmbiguityScores.clear()
        segActive = 0
    }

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
    )

    /** 設定値から英字配列を決める。 */
    private fun alphabetArrangement(): AlphabetArrangement = when (NayutaSettings.alphabetLayoutMode) {
        NayutaSettings.ALPHABET_LAYOUT_TWELVE_KEY -> AlphabetArrangement.TWELVE_KEY
        NayutaSettings.ALPHABET_LAYOUT_DVORAK -> AlphabetArrangement.DVORAK
        else -> AlphabetArrangement.QWERTY
    }

    /** 現在のモード・Shift 状態でキーボードを作り直す。 */
    private fun refreshKeyboardLayout() {
        keyboardView?.setLayout(layoutFor(mode))
    }

    /**
     * ダブルタップ（例: 、 → 。）。
     * 1 回目のタップは読みのカーソル直前に入っているので、直前が [removeLast] なら
     * それを取り消して [insert] を入れ直す。
     */
    override fun onDoubleTapText(removeLast: String, insert: String) {
        val len = removeLast.length
        if (len == 0 || cursor < len || cursor > reading.length) return
        val start = cursor - len
        if (reading.substring(start, cursor) != removeLast) return
        reading.delete(start, cursor)
        cursor = start
        onText(insert)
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

    /** スペースバーの左右スワイプによるカーソル移動（負=左、正=右）。 */
    override fun onSpaceSwipeCursor(steps: Int) {
        if (!mode.isDirectInput) return
        if (alphabetController.onSpaceSwipeCursor(steps, currentAlphabetSettings())) {
            refreshKeyboardLayout()
        }
        updateEnglishPredictions()
    }

    /** `⌫` の左スワイプによる単語削除。 */
    override fun onDeleteWord() {
        if (!mode.isDirectInput) return
        val result = alphabetController.onDeleteWord(currentAlphabetSettings())
        if (result.layoutChanged) refreshKeyboardLayout()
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

    private fun toast(message: String) {
        android.widget.Toast.makeText(this, message, android.widget.Toast.LENGTH_SHORT).show()
    }

    override fun onNumberToggle() {
        if (state != ComposingState.IDLE) commitCurrent()
        mode = if (mode == KeyboardMode.NUMBER) KeyboardMode.KANA else KeyboardMode.NUMBER
        applyUserMode()
    }

    /** 英字 → 数字・記号ページ。 */
    override fun onSymbolToggle() {
        if (state != ComposingState.IDLE) commitCurrent()
        mode = KeyboardMode.SYMBOL
        applyUserMode()
    }

    /** 数字・記号ページ → 英字。 */
    override fun onAlphabetToggle() {
        if (state != ComposingState.IDLE) commitCurrent()
        mode = KeyboardMode.ALPHABET
        applyUserMode()
    }

    override fun onKanaToggle() {
        if (state != ComposingState.IDLE) commitCurrent()
        mode = KeyboardMode.KANA
        applyUserMode()
    }

    override fun onModeToggle() {
        if (state != ComposingState.IDLE) commitCurrent()
        mode = mode.toggled()
        applyUserMode()
    }

    /**
     * ユーザーが手動でモードを切り替えた後の共通処理。
     *
     * コントローラへ通知して Shift / 最後に選んだモードを整合させ、レイアウトと
     * 予測候補を作り直す。
     */
    private fun applyUserMode() {
        alphabetController.onUserModeChanged(mode, currentAlphabetSettings())
        refreshKeyboardLayout()
        updateEnglishPredictions()
    }

    // ------------------------------------------------------------------
    // 変換
    // ------------------------------------------------------------------

    /**
     * 変換を開始する。実エンジン（単語ラティス + BERT）は重いので
     * 別スレッドに投げ、戻ってきたら世代番号で古い結果を捨てる。
     */
    private fun startConversion() {
        cancelLiveConversion()
        clearLivePreview()
        val target = reading.toString()
        if (target.isEmpty()) return

        val executor = convertExecutor ?: return
        val engine = converter ?: return
        val generation = ++convertGeneration
        val contextBefore = contextBeforeCursor()
        val contextAfter = contextAfterCursor()

        executor.execute {
            val result = try {
                engine.convert(target, contextBefore, contextAfter)
            } catch (e: Exception) {
                android.util.Log.e("NayutaIme", "convert() failed", e)
                Logging.d("NayutaIme") { "convert() failed: $target" }
                emptyList()
            }
            uiHandler.post {
                if (generation != convertGeneration) return@post
                if (reading.toString() != target) return@post
                candidates = if (result.isEmpty()) listOf(target) else result
                selectedIndex = 0
                state = ComposingState.CONVERTING
                render()
            }
        }
    }

    private fun selectCandidate(index: Int) {
        // 英字・記号: 予測候補のタップは、入力中の単語の置換＋学習
        if (mode.isDirectInput && englishCandidates.isNotEmpty()) {
            val chosen = englishCandidates.getOrNull(index) ?: return
            alphabetController.replaceCurrentWord(
                replacement = chosen,
                appendSpace = true,
                settings = currentAlphabetSettings(),
            )
            if (!alphabetController.editorContext.privateOrNoSuggestions) {
                getEnglishPredictor().recordAccepted(chosen)
            }
            refreshKeyboardLayout()
            updateEnglishPredictions()
            return
        }
        // 単語モード: 候補をタップしたらその語の表記だけ差し替え、勝手に全文確定はしない
        if (segMode) {
            if (segCands.isEmpty()) return
            val cur = segCands[segActive]
            if (cur.isEmpty()) return
            if (segResplitTailIndex in 0..segActive) {
                segGeneration++
                segResplitTailIndex = -1
            }
            segSel[segActive] = index.coerceIn(0, cur.size - 1)
            segTouched[segActive] = true
            setSegmentAmbiguity(segActive, false, Float.NEGATIVE_INFINITY)
            renderSegmentMode()
            return
        }
        if (state != ComposingState.CONVERTING) return
        if (candidates.isEmpty()) return
        selectedIndex = index.coerceIn(0, candidates.size - 1)
        commitCurrent()
    }

    /** 選択中の候補（未変換なら読み）を確定する。 */
    private fun commitCurrent() {
        if (segMode) {
            commitSegments()
            return
        }
        val ic = currentInputConnection
        val text = candidates.getOrNull(selectedIndex) ?: livePreview ?: reading.toString()
        if (ic != null && text.isNotEmpty()) {
            ic.commitText(text, 1)
            if (reading.isNotEmpty()) {
            }
        }
        resetComposing(finishComposing = ic == null)
    }

    /** 変換対象より前の文脈。COMPSING の読みは文脈から除く。 */
    private fun contextBeforeCursor(maxLength: Int = CONTEXT_MAX_LENGTH): String {
        val ic = currentInputConnection ?: return ""
        val readingText = livePreview ?: reading.toString()
        val before = ic.getTextBeforeCursor(maxLength + readingText.length, 0)?.toString() ?: return ""
        return if (readingText.isNotEmpty() && before.endsWith(readingText)) {
            before.dropLast(readingText.length).takeLast(maxLength)
        } else {
            before.takeLast(maxLength)
        }
    }

    /** カーソル直後の確定済み右文脈（改行まで・機密入力欄では空文字）。 */
    private fun contextAfterCursor(maxLength: Int = RIGHT_CONTEXT_MAX_LENGTH): String {
        if (alphabetController.editorContext.privateOrNoSuggestions) return ""
        val ic = currentInputConnection ?: return ""
        val after = ic.getTextAfterCursor(maxLength, 0)?.toString() ?: return ""
        return after.substringBefore('\n').substringBefore('\r').take(maxLength)
    }

    // ------------------------------------------------------------------
    // 表示
    // ------------------------------------------------------------------

    private fun render(candidatesChanged: Boolean = true) {
        if (segMode) {
            renderSegmentMode()
            return
        }
        val ic = currentInputConnection
        when (state) {
            ComposingState.IDLE -> {
                ic?.finishComposingText()
                if (candidatesChanged) candidateView?.clear()
            }

            ComposingState.COMPOSING -> {
                val text = livePreview ?: reading.toString()
                if (livePreview != null) awaitingLiveSelectionEcho = true
                ic?.setComposingText(text, 1)
                // 読みの途中にカーソルがあるときは、その位置に戻す
                if (livePreview == null) placeComposingCursor(ic, text.length, cursor)
                if (candidatesChanged) candidateView?.clear()
            }

            ComposingState.CONVERTING -> {
                val shown = candidates.getOrNull(selectedIndex) ?: reading.toString()
                ic?.setComposingText(shown, 1)
                if (candidatesChanged) {
                    candidateView?.submit(candidates, selectedIndex)
                } else {
                    candidateView?.updateSelection(selectedIndex)
                }
            }
        }
        updateTopBar()
    }

    /**
     * `setComposingText(text, 1)` はカーソルを末尾に置くので、読みの途中に
     * カーソルがある場合だけ、その位置へ戻す。
     */
    private fun placeComposingCursor(ic: InputConnection?, textLength: Int, pos: Int) {
        if (ic == null || pos == textLength) return
        val et = ic.getExtractedText(ExtractedTextRequest(), 0) ?: return
        val end = et.startOffset + et.selectionStart
        val start = end - textLength
        if (start < 0) return
        val absolute = (start + pos).coerceIn(start, start + textLength)
        ic.setSelection(absolute, absolute)
        Logging.d("NayutaCursor") { "len=$textLength pos=$pos start=$start abs=$absolute" }
    }

    /**
     * 未確定テキストをエディタから取り除く（確定させずに消す）。
     *
     * `finishComposingText()` だけでは未確定だった文字が「確定」として残るため、
     * 空の未確定テキストを書いてから終了する。1 文字だけ入力して ⌫ を押すと
     * 「確定 → もう一度押して削除」の 2 段階になっていた不具合（issue #28）の修正。
     */
    private fun clearComposingText() {
        val ic = currentInputConnection ?: return
        ic.setComposingText("", 1)
        ic.finishComposingText()
    }

    /**
     * 読みが空になったときの後始末。状態を IDLE に戻し、エディタ側にも
     * 未確定文字を残さない（[clearComposingText]）。
     */
    private fun endComposingWithEmpty() {
        cursor = 0
        candidates = emptyList()
        selectedIndex = 0
        state = ComposingState.IDLE
        cancelLiveConversion()
        clearComposingText()
        candidateView?.clear()
        updateTopBar()
    }

    private fun resetComposing(finishComposing: Boolean) {
        convertGeneration++
        segGeneration++
        exitSegmentMode()
        cancelLiveConversion()
        clearLivePreview()
        reading.setLength(0)
        cursor = 0
        candidates = emptyList()
        selectedIndex = 0
        state = ComposingState.IDLE
        candidateView?.clear()
        if (finishComposing) {
            currentInputConnection?.finishComposingText()
        }
        updateTopBar()
    }

    // ------------------------------------------------------------------
    // 英単語予測と上部バー
    // ------------------------------------------------------------------

    /**
     * 英語予測候補を作り直す。
     *
     * - かな/数字モード・予測オフ・パスワード等の欄では候補を出さない
     * - カーソル直前に入力中の英単語があれば、その予測・簡易スペル補完を最大 5 件出す
     *
     * 候補が出せないときはクイック記号ツールバー（設定でオンなら）に切り替わる。
     */
    private fun updateEnglishPredictions() {
        // かな/数字モードでは日本語の候補を消さない（英字用の候補だけ片付ける）。
        // 数字テンキーは数字を英単語として補完しないので、予測は作らない（#35）。
        if (!mode.isDirectInput || mode == KeyboardMode.NUMBER) {
            if (englishCandidates.isNotEmpty()) {
                englishCandidates = emptyList()
                candidateView?.clear()
            }
            updateTopBar()
            return
        }
        if (!NayutaSettings.englishPredictionEnabled ||
            alphabetController.editorContext.privateOrNoSuggestions
        ) {
            englishCandidates = emptyList()
            candidateView?.clear()
            updateTopBar()
            return
        }
        val word = alphabetController.currentWordBeforeCursor()
        if (word == null) {
            englishCandidates = emptyList()
            candidateView?.clear()
            updateTopBar()
            return
        }
        val suggestions = getEnglishPredictor().suggest(word, limit = 5)
        englishCandidates = suggestions
        // 選択ハイライトは出さない（予測候補は変換候補ではないので -1）
        candidateView?.submit(suggestions, -1)
        updateTopBar()
    }

    /**
     * 上部 48dp バーの表示を現在の状態へ合わせる。
     *
     * - かな・数字テンキー: 候補があれば候補バー、無ければ帯ごと畳む（従来と同じ）
     * - 英字・記号: 予測候補 → 候補バー / 無ければクイック記号バー / それも無ければ畳む
     *
     * 帯を出しているときは [FlickKeyboardView.topOverflowAllowancePx] に 48dp を渡し、
     * 最上段キーの長押しポップアップが帯へはみ出せるようにする。
     */
    private fun updateTopBar() {
        val bar = topBarContainer ?: return
        val candidatesView = candidateView ?: return
        val toolbar = alphabetToolbarView
        val hasEnglishCandidates = mode.isDirectInput && englishCandidates.isNotEmpty()
        when {
            !mode.isDirectInput -> {
                toolbar?.visibility = View.GONE
                val hasCandidates = candidateBarHasItems()
                candidatesView.visibility = if (hasCandidates) View.VISIBLE else View.GONE
                bar.visibility = if (hasCandidates) View.VISIBLE else View.GONE
            }

            hasEnglishCandidates -> {
                candidatesView.visibility = View.VISIBLE
                toolbar?.visibility = View.GONE
                bar.visibility = View.VISIBLE
            }

            toolbar != null && NayutaSettings.alphabetToolbarEnabled -> {
                candidatesView.visibility = View.GONE
                toolbar.visibility = View.VISIBLE
                bar.visibility = View.VISIBLE
            }

            else -> {
                candidatesView.visibility = View.GONE
                toolbar?.visibility = View.GONE
                bar.visibility = View.GONE
            }
        }
        keyboardView?.topOverflowAllowancePx =
            if (bar.visibility == View.VISIBLE) dp(48).toFloat() else 0f
    }

    /** 候補バーに今まさに出ている候補があるか（[CandidateView] に問い合わせる代わりの判定）。 */
    private fun candidateBarHasItems(): Boolean = if (segMode) {
        segCands.getOrNull(segActive)?.isNotEmpty() == true
    } else {
        state == ComposingState.CONVERTING && candidates.isNotEmpty()
    }

    // ------------------------------------------------------------------
    // ヘルパ
    // ------------------------------------------------------------------

    /**
     * 中央（と下フリック）: 文字種に応じて小文字・濁点・半濁点を巡回する。
     *
     * - あ/や/わ行 → 小文字（あ→ぁ）。もう一度で元に戻る
     * - つ → っ → づ → つ と巡回する（#38）。左フリックの濁点（つ→づ）に
     *   連打だけで到達できるようにするため、小文字を経てから濁点へ進む
     * - か/さ/た行（つ を除く）→ 濁点（か→が）。もう一度で元に戻る
     * - は行 → 濁点 → 半濁点 → 元（は→ば→ぱ→は）
     */
    private fun autoTransform(ch: Char): Char? {
        // つ は 小文字 → 濁点 の順に巡回する。っ をここで拾わないと
        // [SMALL_INVERSE] が つ へ戻してしまい、づ に到達できない
        if (ch == 'っ') return 'づ'
        SMALL_INVERSE[ch]?.let { return it }
        HANDAKUTEN_INVERSE[ch]?.let { return it }
        DAKUTEN_INVERSE[ch]?.let { base ->
            return HANDAKUTEN_MAP[base] ?: base
        }
        if (ch in SMALL_MAP) return SMALL_MAP[ch]
        if (ch != 'つ' && ch != 'ツ') DAKUTEN_MAP[ch]?.let { return it }
        return null
    }

    /** 上フリック: 小文字化（すでに小文字なら変化なし）。 */
    private fun smallTarget(ch: Char): Char? = SMALL_MAP[ch]

    /** 左フリック: 濁点化（つ→づ も含む。すでに濁点なら変化なし）。 */
    private fun dakutenTarget(ch: Char): Char? = DAKUTEN_MAP[ch]

    /** 右フリック: 半濁点化（ば→ぱ も含む。すでに半濁点なら変化なし）。 */
    private fun handakutenTarget(ch: Char): Char? {
        DAKUTEN_INVERSE[ch]?.let { base -> HANDAKUTEN_MAP[base]?.let { return it } }
        return HANDAKUTEN_MAP[ch]
    }

    override fun onTransformPrevious() = transformPrevious(::autoTransform)

    override fun onSmallPrevious() = transformPrevious(::smallTarget)

    override fun onDakutenPrevious() = transformPrevious(::dakutenTarget)

    override fun onHandakutenPrevious() = transformPrevious(::handakutenTarget)

    /** 直前の 1 文字を [transform] で置き換える。変化しなければ何もしない。 */
    private fun transformPrevious(transform: (Char) -> Char?) {
        if (segMode) {
            commitSegments()
            transformCommitted(transform)
            return
        }
        when (state) {
            ComposingState.COMPOSING -> {
                if (reading.isEmpty() || cursor == 0) return
                val index = cursor - 1
                val next = transform(reading[index]) ?: return
                reading.setCharAt(index, next)
                candidates = emptyList()
                selectedIndex = 0
                clearLivePreview()
                render()
                scheduleLiveConversion()
            }

            ComposingState.CONVERTING -> {
                commitCurrent()
                transformCommitted(transform)
            }

            ComposingState.IDLE -> transformCommitted(transform)
        }
    }

    /** 確定済みテキストの直前 1 文字を置き換える（未確定の読みが無いとき）。 */
    private fun transformCommitted(transform: (Char) -> Char?) {
        val ic = currentInputConnection ?: return
        val before = ic.getTextBeforeCursor(1, 0)?.toString().orEmpty()
        if (before.length != 1) return
        val next = transform(before[0]) ?: return
        ic.deleteSurroundingText(1, 0)
        ic.commitText(next.toString(), 1)
    }

    private fun applyMark(map: Map<Char, Char>, fallback: Char) {
        if (reading.isEmpty()) {
            reading.insert(cursor, fallback.toString())
            cursor++
            return
        }
        // 読みの先頭にカーソルがあるときは、直前の文字がないので何もしない
        if (cursor == 0) return
        val index = cursor - 1
        val replaced = map[reading[index]]
        if (replaced != null) {
            reading.setCharAt(index, replaced)
        } else {
            reading.insert(cursor, fallback.toString())
            cursor++
        }
    }

    private fun insertText(text: String) {
        currentInputConnection?.commitText(text, 1)
    }

    private fun deleteOneCharBeforeCursor() {
        val ic: InputConnection = currentInputConnection ?: return
        if (ic.deleteSurroundingText(1, 0)) return
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_DEL))
        ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_DEL))
    }

    /** 空白は常に半角。変換キーと同居するため、未確定時は変換として働く。 */
    private fun spaceForMode(): String = " "

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    // ------------------------------------------------------------------
    // デバッグ API 用
    //
    // `app/src/debug` のローカルサーバからのみ呼ばれる。値の読み書きは
    // すべてメインスレッド前提（サーバ側がメインスレッドへ marshal する）。
    // release ビルドでは参照されない。
    // ------------------------------------------------------------------

    /** 現在の状態を JSON 化できる形で返す。 */
    internal fun debugSnapshot(): Map<String, Any?> = linkedMapOf(
        "state" to state.name,
        "reading" to reading.toString(),
        "cursor" to cursor,
        "livePreview" to livePreview,
        "liveSegmentCount" to liveSegments.size,
        "candidates" to candidates,
        "selected" to selectedIndex,
        "mode" to mode.name,
        "shift" to (alphabetController.shiftState != ShiftState.OFF),
        "shiftState" to alphabetController.shiftState.name,
        "englishCandidates" to englishCandidates,
        "segment" to linkedMapOf(
            "active" to segMode,
            "reading" to segReading,
            "bounds" to segBounds.toList(),
            "surfaces" to currentSegmentSurfaces(),
            "candidates" to segCands.map { it.toList() },
            "selected" to segSel.toList(),
            "touched" to segTouched.toList(),
            "ambiguous" to segAmbiguous.toList(),
            "ambiguityScores" to segAmbiguityScores.toList(),
            "beta" to NayutaSettings.ambiguousFocusBetaEnabled,
            "index" to segActive,
            "resplitting" to (segResplitTailIndex >= 0),
        ),
        "editor" to debugEditorState(),
    )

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

    internal fun debugFocusSegment(index: Int) = focusSegment(index)

    internal fun debugCommitSegments() = commitSegments()

    /**
     * 未確定テキスト内の相対オフセットをタップした動きを再現する（デバッグ・テスト用）。
     *
     * ライブ変換プレビュー中でも、すでに単語モードに入っていても、
     * 実際の `onUpdateSelection` と同じ判定経路を通して該当文節へ入る。
     */
    internal fun debugTapComposingOffset(offset: Int) {
        val ic = currentInputConnection ?: return
        val text = if (segMode) {
            currentSegmentSurfaces().joinToString("")
        } else {
            livePreview ?: return
        }
        val len = text.length
        if (len <= 0) return
        val safeOffset = offset.coerceIn(0, len)
        val extracted = ic.getExtractedText(ExtractedTextRequest(), 0)
        val candEnd = if (extracted != null) {
            extracted.startOffset + extracted.selectionEnd
        } else {
            len
        }
        val candStart = (candEnd - len).coerceAtLeast(0)
        val absPos = candStart + safeOffset
        awaitingLiveSelectionEcho = false
        awaitingSegmentSelectionEcho = false
        onUpdateSelection(
            oldSelStart = candEnd,
            oldSelEnd = candEnd,
            newSelStart = absPos,
            newSelEnd = absPos,
            candidatesStart = candStart,
            candidatesEnd = candEnd,
        )
    }

    internal fun debugCommit() = commitCurrent()

    /**
     * 未確定の読みを破棄する（テストの初期化用）。
     *
     * `resetComposing(finishComposing = true)` は「確定」なので、テストの reset には
     * 使えない。空の composing text を書いてから finish することで、エディタ側にも
     * 読みを残さずに消す。
     */
    /**
     * エディタの全テキストを消す（デバッグ・テスト用）。
     *
     * `debugClear` は未確定の読みだけを捨てるため、ケースをまたいだ入力欄の
     * 残りは消えない。「消えたこと」を検証するケースが前のケースの文字を
     * 拾って誤判定しないよう、こちらで入力欄そのものを空にする。
     */
    internal fun debugClearEditor() {
        val ic = currentInputConnection ?: return
        resetComposing(finishComposing = false)
        val len = try {
            ic.getExtractedText(android.view.inputmethod.ExtractedTextRequest(), 0)?.text?.length ?: 0
        } catch (e: Exception) {
            0
        }
        // 入力欄の端までをまとめて消す（カーソルの前後に十分大きな長さを指定する）
        ic.deleteSurroundingText(len + 256, len + 256)
    }

    internal fun debugClear() {
        resetComposing(finishComposing = false)
        clearComposingText()
    }

    /** 候補ストリップを出す変換（通常の「変換」キーは単語モードに入るため別）。 */
    internal fun debugStartConversion() = startConversion()

    /** 読みを丸ごと置き換える（テストのセットアップ用）。 */
    internal fun debugSetReading(text: String) {
        debugClear()
        if (text.isEmpty()) return
        reading.append(text)
        cursor = text.length
        state = ComposingState.COMPOSING
        render()
        scheduleLiveConversion()
    }

    /** 変換エンジン単体の実行（UI を介さない精度・速度の確認用）。 */
    internal fun debugEngineConvert(readingText: String, context: String): Map<String, Any?> {
        val engine = converter ?: return linkedMapOf(
            "candidates" to emptyList<String>(),
            "ms" to -1L,
            "error" to "converter not initialized",
        )
        val start = android.os.SystemClock.uptimeMillis()
        val result = try {
            engine.convert(readingText, context)
        } catch (e: Exception) {
            android.util.Log.e("NayutaDebug", "engine convert failed", e)
            emptyList()
        }
        return linkedMapOf(
            "candidates" to result,
            "ms" to (android.os.SystemClock.uptimeMillis() - start),
        )
    }

    internal fun debugEngineSegments(readingText: String, context: String): Map<String, Any?> {
        val engine = converter ?: return linkedMapOf(
            "segments" to emptyList<Any?>(),
            "ms" to -1L,
            "error" to "converter not initialized",
        )
        val start = android.os.SystemClock.uptimeMillis()
        val result = try {
            engine.segments(readingText, context)
        } catch (e: Exception) {
            android.util.Log.e("NayutaDebug", "engine segments failed", e)
            emptyList()
        }
        return linkedMapOf(
            "segments" to result.map {
                linkedMapOf("start" to it.start, "end" to it.end, "candidates" to it.candidates)
            },
            "ms" to (android.os.SystemClock.uptimeMillis() - start),
        )
    }

    private companion object {
        /** BERT に渡す文脈の最大文字数（設計書 §5.1: 直前 64 文字）。 */
        const val CONTEXT_MAX_LENGTH = 64

        /** Refiner に渡す右文脈の最大文字数（カーソル直後 32 文字）。 */
        const val RIGHT_CONTEXT_MAX_LENGTH = 32

        /** 入力が止まってからライブ変換を発火するまでの時間。 */
        const val LIVE_CONVERT_DELAY_MS = 500L

        val DAKUTEN_MAP: Map<Char, Char> = buildMap {
            val pairs = "かがきぎくぐけげこごさざしじすずせぜそぞただちぢつづてでとどはばひびふぶへべほぼ"
            for (i in pairs.indices step 2) {
                put(pairs[i], pairs[i + 1])
            }
            put('う', 'ゔ')
        }

        val HANDAKUTEN_MAP: Map<Char, Char> = buildMap {
            val pairs = "はぱひぴふぷへぺほぽ"
            for (i in pairs.indices step 2) {
                put(pairs[i], pairs[i + 1])
            }
        }

        /** 小書きにできるかな。 */
        val SMALL_MAP: Map<Char, Char> = buildMap {
            val pairs = "あぁいぃうぅえぇおぉつっやゃゆゅよょわゎ" +
                "アァイィウゥエェオォツッヤャユュヨョワヮ"
            for (i in pairs.indices step 2) {
                put(pairs[i], pairs[i + 1])
            }
        }

        /** 濁点を外す。 */
        val DAKUTEN_INVERSE: Map<Char, Char> = buildMap {
            DAKUTEN_MAP.forEach { (base, voiced) -> put(voiced, base) }
        }

        /** 半濁点を外す。 */
        val HANDAKUTEN_INVERSE: Map<Char, Char> = buildMap {
            HANDAKUTEN_MAP.forEach { (base, semi) -> put(semi, base) }
        }

        /** 小文字を戻す。 */
        val SMALL_INVERSE: Map<Char, Char> = buildMap {
            SMALL_MAP.forEach { (base, small) -> put(small, base) }
        }
    }
}
