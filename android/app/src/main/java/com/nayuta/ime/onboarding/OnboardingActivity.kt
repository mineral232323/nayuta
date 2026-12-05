package com.nayuta.ime.onboarding

import android.content.Context
import android.content.Intent
import android.graphics.Typeface
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.color.MaterialColors
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.R
import com.nayuta.ime.SettingsActivity

/**
 * 初回起動チュートリアル（Material 3）。
 *
 * 4 ステップで「特徴紹介 → IME 有効化 → 入力方法の選択 → ミニ試打」を案内する。
 * IME 本体（NayutaImeService）には触らず、設定の保存とシステム設定の起動だけを行う。
 *
 * 画面は [SettingsActivity] と同じくコードで組み立てる。共通フレームは
 * 「ヘッダー（ステップ表示 + スキップ） / スクロールする本文 / フッター（戻る +
 * プライマリ）」の 3 段構成で、本文だけをステップごとに差し替える。
 */
class OnboardingActivity : AppCompatActivity() {

    /** 現在のステップ位置（0..STEP_COUNT-1）。画面回転でも保持する。 */
    private var stepIndex: Int = 0

    /** リプレイ起動（設定画面の「もう一度見る」）か。 */
    private var replay: Boolean = false

    private val step: OnboardingStep
        get() = OnboardingLogic.stepAt(stepIndex)

    // 共通フレームのパーツ
    private lateinit var stepCaption: TextView
    private lateinit var progress: LinearProgressIndicator
    private lateinit var skipButton: MaterialButton
    private lateinit var content: LinearLayout
    private lateinit var scrollView: ScrollView
    private lateinit var backButton: MaterialButton
    private lateinit var primaryButton: MaterialButton

    // ステップ 1 / 2 のリアルタイム状態カード（状態を取り直して書き換える）
    private var setupStatusText: TextView? = null
    private var setupActionButton: MaterialButton? = null
    private var setupSatisfiedLabel: String = ""
    private var setupUnsatisfiedLabel: String = ""

    private val density get() = resources.displayMetrics.density

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        NayutaSettings.init(this)
        replay = intent?.getBooleanExtra(EXTRA_REPLAY, false) == true
        stepIndex = (savedInstanceState?.getInt(KEY_STEP_INDEX, 0) ?: 0)
            .coerceIn(0, OnboardingLogic.STEP_COUNT - 1)

        setContentView(buildFrame())
        registerBackHandling()
        renderStep()
    }

    override fun onResume() {
        super.onResume()
        // システム設定から戻ってきたときに状態を取り直す。
        refreshSetupState()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        // 入力方法ピッカーはダイアログなので onResume が走らない端末が多い。
        // フォーカスが戻った時点でも必ず取り直す。
        if (hasFocus) refreshSetupState()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putInt(KEY_STEP_INDEX, stepIndex)
    }

    // ------------------------------------------------------------------
    // 共通フレーム
    // ------------------------------------------------------------------

    private fun buildFrame(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        // ---- ヘッダー: ステップ表示 + スキップ ----
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(12), dp(8), dp(4))
        }
        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        stepCaption = textView("", 13f, muted = true)
        headerRow.addView(
            stepCaption,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        skipButton = textButton("スキップ") { finishOnboarding() }
        headerRow.addView(skipButton)
        header.addView(headerRow)

        progress = LinearProgressIndicator(this).apply {
            max = OnboardingLogic.STEP_COUNT
            setProgressCompat(1, false)
        }
        header.addView(
            progress,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(8); marginEnd = dp(12) },
        )
        root.addView(header)

        // ---- 本文（ステップごとに差し替える） ----
        content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(24))
        }
        scrollView = ScrollView(this).apply { addView(content) }
        root.addView(
            scrollView,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )

        // ---- フッター: 戻る + プライマリ ----
        val footer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(16))
        }
        backButton = outlinedButton("戻る") { goPrevious() }
        footer.addView(
            backButton,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                .apply { marginEnd = dp(8) },
        )
        primaryButton = MaterialButton(this).apply {
            setOnClickListener { goNext() }
        }
        footer.addView(
            primaryButton,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                .apply { marginStart = dp(8) },
        )
        root.addView(footer)

        // Android 15 以降は edge-to-edge が強制されるため、システムバーと
        // ソフトキーボード（Step 4 の試打欄）の両方のインセットを避ける。
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(
                WindowInsets.Type.systemBars() or WindowInsets.Type.ime(),
            )
            v.setPadding(0, bars.top, 0, bars.bottom)
            insets
        }

        return root
    }

    /** 現在のステップに合わせてヘッダー・本文・フッターを描き直す。 */
    private fun renderStep() {
        val current = step
        val index = OnboardingLogic.stepIndex(current)

        stepCaption.text = "${index + 1} / ${OnboardingLogic.STEP_COUNT}"
        progress.setProgressCompat(index + 1, true)
        skipButton.visibility = if (current == OnboardingStep.TRY_IT) View.GONE else View.VISIBLE
        backButton.visibility = if (index == 0) View.GONE else View.VISIBLE
        (primaryButton.layoutParams as? LinearLayout.LayoutParams)?.let { lp ->
            lp.marginStart = if (index == 0) 0 else dp(8)
            primaryButton.layoutParams = lp
        }
        primaryButton.text = when (current) {
            OnboardingStep.WELCOME -> "はじめる"
            OnboardingStep.ENABLE_IME, OnboardingStep.SELECT_IME -> "次へ"
            OnboardingStep.TRY_IT -> "Nayuta を使い始める"
        }

        // 前のステップの View を触らないよう参照を捨てる。
        setupStatusText = null
        setupActionButton = null

        content.removeAllViews()
        when (current) {
            OnboardingStep.WELCOME -> buildWelcome()
            OnboardingStep.ENABLE_IME -> buildEnableIme()
            OnboardingStep.SELECT_IME -> buildSelectIme()
            OnboardingStep.TRY_IT -> buildTryIt()
        }
        scrollView.scrollTo(0, 0)
    }

    // ------------------------------------------------------------------
    // 各ステップの本文
    // ------------------------------------------------------------------

    /** Step 0: ようこそ（特徴紹介）。 */
    private fun buildWelcome() {
        content.addView(
            ImageView(this).apply {
                setImageResource(R.drawable.ic_launcher_nayuta)
                contentDescription = null
            },
            LinearLayout.LayoutParams(dp(72), dp(72)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                topMargin = dp(8)
            },
        )

        content.addView(
            textView("Nayuta へようこそ", 26f, bold = true).apply {
                gravity = Gravity.CENTER_HORIZONTAL
            },
            matchWidth().apply { topMargin = dp(16) },
        )
        content.addView(
            textView("端末内で完結する日本語 AI キーボード", 15f, muted = true).apply {
                gravity = Gravity.CENTER_HORIZONTAL
            },
            matchWidth().apply { topMargin = dp(4); bottomMargin = dp(16) },
        )

        content.addView(
            featureCard(
                "完全オンデバイス AI 変換",
                "入力内容は端末の外へ一切送信しません。文脈を読んで自然に変換します。",
            ),
        )
        content.addView(
            featureCard(
                "ライブ変換 ＆ タップ訂正",
                "入力が止まると自動で変換。直したい文字をタップしてその場で候補を選び直せます。",
            ),
        )
        content.addView(
            featureCard(
                "快適なフリック ＆ 英字入力",
                "12 キーフリック・QWERTY・カーソルスワイプに対応。普段使いを気持ちよく。",
            ),
        )
    }

    /** Step 1: キーボードを有効にする。 */
    private fun buildEnableIme() {
        content.addView(heading("1. Nayuta を有効にする"))
        content.addView(
            body("システム設定で『Nayuta 日本語入力』をオンにして戻ってきてください。"),
        )
        content.addView(
            setupCard(
                unsatisfiedLabel = "未設定",
                satisfiedLabel = "✓ 有効になっています",
                hint = "設定アプリの「キーボードと入力方法」から Nayuta を有効化します。",
                actionLabel = "システム設定を開く",
            ) { ImeSetupChecker.openInputMethodSettings(this) },
        )
        refreshSetupState()
    }

    /** Step 2: 入力方法を切り替える。 */
    private fun buildSelectIme() {
        content.addView(heading("2. Nayuta に切り替える"))
        content.addView(body("入力方法の一覧から『Nayuta 日本語入力』を選んでください。"))
        content.addView(
            setupCard(
                unsatisfiedLabel = "未選択",
                satisfiedLabel = "✓ Nayuta が選択されています",
                hint = "キーボード表示中なら、切り替えボタンからも選べます。",
                actionLabel = "キーボードを切り替える",
            ) { ImeSetupChecker.showInputMethodPicker(this) },
        )
        refreshSetupState()
    }

    /** Step 3: さっそく試してみよう。 */
    private fun buildTryIt() {
        content.addView(heading("準備完了！試してみよう"))
        content.addView(body("下の入力欄でそのまま打ってみてください。送信も保存もされません。"))

        // 使い方ミニヒント
        content.addView(
            card {
                addView(
                    textView("使い方のヒント", 14f, bold = true),
                    matchWidth().apply { bottomMargin = dp(8) },
                )
                addView(tipText("ひらがなを打って少し待つと ライブ変換 が動きます"))
                addView(tipText("直したい語を タップ（または 変換 キー）で候補を選択、◀ ▶ で区切りを調整"))
                addView(tipText("✓ で確定できます"))
            },
            matchWidth().apply { bottomMargin = dp(16) },
        )

        // 体験用の入力欄（複数行）
        val inputLayout = TextInputLayout(this).apply {
            boxBackgroundMode = TextInputLayout.BOX_BACKGROUND_OUTLINE
            hint = "ここに入力してください"
            helperText = "例: きょうはいいてんき / あしたのてんきははれです"
        }
        val field = TextInputEditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            minLines = 3
            gravity = Gravity.TOP or Gravity.START
        }
        // TextInputLayout は EditText の LayoutParams を LinearLayout.LayoutParams と
        // して読み替えるため、明示的に LinearLayout.LayoutParams を渡す。
        inputLayout.addView(
            field,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ),
        )
        content.addView(inputLayout, matchWidth())

        content.addView(
            textButton("クリア") { field.setText("") },
            matchWidth().apply { topMargin = dp(4) },
        )
    }

    // ------------------------------------------------------------------
    // ステップ 1 / 2 の状態カード
    // ------------------------------------------------------------------

    /**
     * リアルタイム状態カード。実際の表示は [refreshSetupState] が行う。
     */
    private fun setupCard(
        unsatisfiedLabel: String,
        satisfiedLabel: String,
        hint: String,
        actionLabel: String,
        onAction: () -> Unit,
    ): MaterialCardView {
        setupUnsatisfiedLabel = unsatisfiedLabel
        setupSatisfiedLabel = satisfiedLabel
        return card {
            setupStatusText = textView(unsatisfiedLabel, 18f, bold = true)
            addView(setupStatusText, matchWidth())
            addView(
                textView(hint, 13f, muted = true),
                matchWidth().apply { topMargin = dp(4) },
            )
            setupActionButton = outlinedButton(actionLabel) { onAction() }
            addView(setupActionButton, matchWidth().apply { topMargin = dp(12) })
        }
    }

    /**
     * IME の有効化・選択状態を取り直してカードを更新する。
     * Step 1 / 2 以外で呼ばれたときは何もしない。
     */
    private fun refreshSetupState() {
        val status = setupStatusText ?: return
        val satisfied = when (step) {
            OnboardingStep.ENABLE_IME -> ImeSetupChecker.isEnabled(this)
            OnboardingStep.SELECT_IME -> ImeSetupChecker.isSelected(this)
            else -> return
        }
        status.text = if (satisfied) setupSatisfiedLabel else setupUnsatisfiedLabel
        status.setTextColor(
            MaterialColors.getColor(
                status,
                if (satisfied) {
                    com.google.android.material.R.attr.colorPrimary
                } else {
                    com.google.android.material.R.attr.colorOnSurfaceVariant
                },
            ),
        )
        setupActionButton?.visibility = if (satisfied) View.GONE else View.VISIBLE
    }

    // ------------------------------------------------------------------
    // 遷移
    // ------------------------------------------------------------------

    /** プライマリボタン: 次へ進む。最終ステップなら完了する。 */
    private fun goNext() {
        val next = OnboardingLogic.nextStep(step)
        if (next == null) {
            finishOnboarding()
            return
        }
        stepIndex = OnboardingLogic.stepIndex(next)
        renderStep()
    }

    /** 戻るボタン: ひとつ前のステップへ戻れたら true。 */
    private fun goPrevious(): Boolean {
        val previous = OnboardingLogic.previousStep(step) ?: return false
        stepIndex = OnboardingLogic.stepIndex(previous)
        renderStep()
        return true
    }

    /**
     * 戻るキー。前のステップがあれば戻り、最初のステップならスキップと同じ後処理をする。
     * （onBackPressed を上書きせず、AndroidX のコールバックで受ける）
     */
    private fun registerBackHandling() {
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (!goPrevious()) finishOnboarding()
            }
        })
    }

    /** 完了・スキップ時の後処理。 */
    private fun finishOnboarding() {
        if (!replay) {
            // 通常起動: 完了を記録して設定画面へ渡す
            //（EXTRA_FROM_ONBOARDING で起動し直しを防ぐ）。
            NayutaSettings.onboardingCompleted = true
            startActivity(
                Intent(this, SettingsActivity::class.java)
                    .putExtra(EXTRA_FROM_ONBOARDING, true),
            )
        }
        // リプレイ起動では設定画面が背後にいるので finish だけで戻る。
        finish()
    }

    // ------------------------------------------------------------------
    // View 生成のヘルパー
    // ------------------------------------------------------------------

    private fun heading(text: String): TextView =
        textView(text, 22f, bold = true).apply {
            setPadding(0, dp(8), 0, dp(8))
        }

    private fun body(text: String): TextView =
        textView(text, 14f, muted = true).apply {
            setPadding(0, 0, 0, dp(12))
        }

    private fun tipText(text: String): TextView =
        textView("・$text", 13f).apply {
            setPadding(0, dp(2), 0, dp(2))
        }

    /**
     * Material 3 のアウトラインカード。[block] はカード内側の縦 LinearLayout に対して実行する。
     * 背景色と輪郭はテーマの色を使うので、ライト/ダークどちらでも読める。
     */
    private fun card(block: LinearLayout.() -> Unit): MaterialCardView {
        val card = MaterialCardView(this).apply {
            strokeWidth = dp(1)
            strokeColor = MaterialColors.getColor(
                this,
                com.google.android.material.R.attr.colorOutlineVariant,
            )
            setCardBackgroundColor(
                MaterialColors.getColor(this, com.google.android.material.R.attr.colorSurface),
            )
            layoutParams = matchWidth().apply { bottomMargin = dp(12) }
        }
        val inner = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
            block()
        }
        card.addView(
            inner,
            ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ),
        )
        return card
    }

    private fun featureCard(title: String, description: String): MaterialCardView = card {
        addView(textView(title, 16f, bold = true), matchWidth())
        addView(
            textView(description, 13f, muted = true),
            matchWidth().apply { topMargin = dp(4) },
        )
    }

    private fun textView(
        text: String,
        sizeSp: Float,
        bold: Boolean = false,
        muted: Boolean = false,
    ): TextView = TextView(this).apply {
        this.text = text
        textSize = sizeSp
        if (bold) setTypeface(typeface, Typeface.BOLD)
        setTextColor(
            MaterialColors.getColor(
                this,
                if (muted) {
                    com.google.android.material.R.attr.colorOnSurfaceVariant
                } else {
                    com.google.android.material.R.attr.colorOnSurface
                },
            ),
        )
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

    private fun textButton(text: String, onClick: () -> Unit): MaterialButton =
        MaterialButton(
            this,
            null,
            com.google.android.material.R.attr.borderlessButtonStyle,
        ).apply {
            this.text = text
            setOnClickListener { onClick() }
        }

    private fun matchWidth(): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        )

    private fun dp(value: Int): Int = (value * density).toInt()

    /** テスト用: 現在表示しているステップ。 */
    internal fun currentStepForTest(): OnboardingStep = step

    companion object {
        /** 設定画面の「もう一度見る」からの起動か（true なら完了フラグを触らない）。 */
        const val EXTRA_REPLAY = "com.nayuta.ime.extra.REPLAY"

        /** チュートリアルから設定画面へ戻ったことを示す（再起動ループを避ける）。 */
        const val EXTRA_FROM_ONBOARDING = "com.nayuta.ime.extra.FROM_ONBOARDING"

        /** 画面回転で保持するステップ位置。 */
        private const val KEY_STEP_INDEX = "onboarding_step_index"

        /**
         * @param replay true なら設定画面の「チュートリアルをもう一度見る」からの起動。
         */
        fun createIntent(context: Context, replay: Boolean = false): Intent =
            Intent(context, OnboardingActivity::class.java).apply {
                putExtra(EXTRA_REPLAY, replay)
            }
    }
}
