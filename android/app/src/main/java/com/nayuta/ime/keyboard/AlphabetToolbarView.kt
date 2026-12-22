package com.nayuta.ime.keyboard

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.util.AttributeSet
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView

/**
 * 英字・記号モードで予測候補が無いときに上部へ表示するクイックバー。
 *
 * 左端にカーソル移動ボタン（◀ ▶）を固定配置し、右側に用途別の
 * よく使う記号・スニペットチップを横スクロールで並べる。
 *
 * 高さは親から `48dp` を指定される前提で、内側の要素は `36dp` に収める。
 * [CandidateView] と同じ高さに揃えることで、候補の有無でキーボード全体の
 * 高さが上下にガタつかない。また最上段キーの長押しポップアップがこの帯へ
 * はみ出して表示できるため、指に隠れない。
 *
 * 色は既存の [KeyboardColors] プロパティだけを参照する（テーマ対応は [applyTheme]）。
 */
class AlphabetToolbarView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : LinearLayout(context, attrs) {

    /** チップ押下で文字・スニペットを挿入するコールバック。 */
    var onInsertText: ((String) -> Unit)? = null

    /** ◀ / ▶ ボタン押下でカーソルを移動するコールバック。 */
    var onCursorMove: ((FlickDirection) -> Unit)? = null

    private val cursorLeft = TextView(context)
    private val cursorRight = TextView(context)
    private val separator = View(context)
    private val chipRow = LinearLayout(context)
    private val scroller = HorizontalScrollView(context)
    // 初回描画（applyTheme 前）からテーマ色の hairline を引くため、生成時に色を入れる
    private val dividerPaint = Paint().apply { color = KeyboardColors.divider }

    private val sans = Typeface.create("sans-serif", Typeface.NORMAL)
    private val sansMedium = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    /** フローティングカード内など、親の背景をそのまま使うときは true。 */
    var useTransparentBackground: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            setBackgroundColor(if (value) Color.TRANSPARENT else KeyboardColors.stripBackground)
        }

    /** 現在の入力欄種別。 */
    private var fieldKind: EditorFieldKind = EditorFieldKind.TEXT

    /** 現在表示中のチップ文字列。 */
    private var chips: List<String> = emptyList()

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(4f).toInt(), 0, dp(4f).toInt(), 0)
        setBackgroundColor(KeyboardColors.stripBackground)

        setupCursorButton(cursorLeft, "◀") { onCursorMove?.invoke(FlickDirection.LEFT) }
        setupCursorButton(cursorRight, "▶") { onCursorMove?.invoke(FlickDirection.RIGHT) }

        separator.setBackgroundColor(KeyboardColors.divider)
        addView(separator, LayoutParams(dp(1f).toInt(), dp(20f).toInt()).apply {
            gravity = Gravity.CENTER_VERTICAL
            marginStart = dp(4f).toInt()
            marginEnd = dp(4f).toInt()
        })

        chipRow.orientation = HORIZONTAL
        chipRow.gravity = Gravity.CENTER_VERTICAL

        scroller.isHorizontalScrollBarEnabled = false
        scroller.overScrollMode = OVER_SCROLL_NEVER
        // HorizontalScrollView は FrameLayout 系の LayoutParams しか受け付けない
        scroller.addView(
            chipRow,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.MATCH_PARENT,
            ),
        )
        addView(scroller, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))

        rebuildChips()
    }

    /**
     * 現在の入力欄種別に応じて表示チップを切り替える。
     *
     * メール欄・URL 欄では `@` や `.com` など、その欄で必ず使う記号を前に出す。
     */
    fun setFieldKind(fieldKind: EditorFieldKind) {
        if (this.fieldKind == fieldKind && chips.isNotEmpty()) return
        this.fieldKind = fieldKind
        rebuildChips()
    }

    /** ダーク/ライトテーマ切替の再適用。 */
    fun applyTheme() {
        dividerPaint.color = KeyboardColors.divider
        setBackgroundColor(if (useTransparentBackground) Color.TRANSPARENT else KeyboardColors.stripBackground)
        separator.setBackgroundColor(KeyboardColors.divider)
        styleCursorButton(cursorLeft)
        styleCursorButton(cursorRight)
        rebuildChips()
        invalidate()
    }

    /** 現在表示中のチップ文字列一覧（テスト・デバッグ観測用）。 */
    fun currentChips(): List<String> = chips

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        // キーボード面との境界に hairline を 1 本（CandidateView と統一）
        val hairline = dp(1f)
        canvas.drawRect(0f, height - hairline, width.toFloat(), height.toFloat(), dividerPaint)
    }

    // ---- チップ構築 ----

    private fun rebuildChips() {
        chips = chipsFor(fieldKind)
        chipRow.removeAllViews()
        chips.forEach { label ->
            chipRow.addView(buildChip(label))
        }
    }

    private fun buildChip(label: String): TextView = TextView(context).apply {
        text = label
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
        gravity = Gravity.CENTER
        setPadding(dp(12f).toInt(), 0, dp(12f).toInt(), 0)
        minWidth = dp(40f).toInt()
        typeface = sans
        isClickable = true
        layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, dp(32f).toInt()).apply {
            marginEnd = dp(6f).toInt()
        }
        styleChip(this)
        setOnClickListener { onInsertText?.invoke(label) }
    }

    private fun styleChip(view: TextView) {
        view.setTextColor(KeyboardColors.keyText)
        view.background = RippleDrawable(
            ColorStateList.valueOf(KeyboardColors.ripple),
            pill(KeyboardColors.key, dp(16f)),
            pill(Color.WHITE, dp(16f)),
        )
    }

    private fun setupCursorButton(view: TextView, label: String, action: () -> Unit) {
        view.text = label
        view.gravity = Gravity.CENTER
        view.isClickable = true
        styleCursorButton(view)
        view.setOnClickListener { action() }
        // 幅・高さはボタン自身に設定する（親である自分自身の layoutParams を壊さない）
        addView(view, LayoutParams(dp(40f).toInt(), dp(36f).toInt()))
    }

    private fun styleCursorButton(view: TextView) {
        view.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
        view.setTextColor(KeyboardColors.keySubText)
        view.typeface = sansMedium
        view.background = RippleDrawable(
            ColorStateList.valueOf(KeyboardColors.ripple),
            null,
            pill(Color.WHITE, dp(18f)),
        )
    }

    private fun pill(color: Int, radiusPx: Float): GradientDrawable = GradientDrawable().apply {
        cornerRadius = radiusPx
        setColor(color)
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        resources.displayMetrics,
    )

    companion object {
        /** 汎用テキスト欄のチップ（記号の頻度順）。 */
        private val TEXT_CHIPS = listOf("_", "-", "/", "@", "(", ")", "!", "?", ":", "\"")

        /** メールアドレス欄のチップ（ドメインの補完が主目的）。 */
        private val EMAIL_CHIPS = listOf("@", ".com", ".jp", ".co.jp", "_", "-", "+")

        /** URL 欄のチップ（スキームとドメインの補完が主目的）。 */
        private val URI_CHIPS = listOf("https://", "/", ".com", ".jp", "www.", "?", "=", "&", "#")

        /** 入力欄種別ごとのチップ定義。 */
        private fun chipsFor(fieldKind: EditorFieldKind): List<String> = when (fieldKind) {
            EditorFieldKind.EMAIL -> EMAIL_CHIPS
            EditorFieldKind.URI -> URI_CHIPS
            EditorFieldKind.TEXT,
            EditorFieldKind.PASSWORD,
            EditorFieldKind.NUMBER,
            -> TEXT_CHIPS
        }
    }
}
