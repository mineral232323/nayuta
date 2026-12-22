package com.nayuta.ime.keyboard

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.util.AttributeSet
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout

/**
 * 上部 48dp バーの右端に置くタブレット・フローティング用のクイック操作ボタン。
 *
 * - **フローティング切替ボタン**: ドッキング ⇄ フローティングをワンタップで切替
 *
 * 端末フォントに依存しないよう、アイコンはベクターパスで描画する。
 * スマホ幅の非フローティング時は親から `GONE` にされ、既存 UI には影響しない。
 */
class KeyboardQuickActionsView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : LinearLayout(context, attrs) {

    var onToggleFloating: (() -> Unit)? = null

    private val floatButton = FloatToggleIconView(context)
    private val dividerPaint = Paint().apply { color = KeyboardColors.divider }
    private val separator = View(context)

    /** セパレータと下端 hairline を描くか（空バーに溶け込ませるときは false）。 */
    var showChrome: Boolean = true
        set(value) {
            if (field == value) return
            field = value
            separator.visibility = if (value) View.VISIBLE else View.GONE
            invalidate()
        }

    /** フローティングカード内など、親の背景をそのまま使うときは true。 */
    var useTransparentBackground: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            setBackgroundColor(if (value) Color.TRANSPARENT else KeyboardColors.stripBackground)
        }

    private var isFloating: Boolean = false

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(2f).toInt(), 0, dp(6f).toInt(), 0)
        setBackgroundColor(KeyboardColors.stripBackground)

        separator.setBackgroundColor(KeyboardColors.divider)
        addView(
            separator,
            LayoutParams(dp(1f).toInt(), dp(20f).toInt()).apply {
                marginStart = dp(2f).toInt()
                marginEnd = dp(4f).toInt()
            },
        )

        floatButton.apply {
            contentDescription = "フローティングモードを切り替え"
            isClickable = true
            isFocusable = true
            applyButtonRipple(this)
            setOnClickListener { onToggleFloating?.invoke() }
        }
        addView(floatButton, LayoutParams(dp(38f).toInt(), dp(36f).toInt()))

        updateState(floating = false)
    }

    /** 表示状態（フローティング中か）を更新する。 */
    fun updateState(floating: Boolean) {
        this.isFloating = floating
        floatButton.isFloating = floating
        floatButton.contentDescription = if (floating) "キーボードを下に戻す" else "フローティングモードにする"
        floatButton.invalidate()
    }

    /** ダーク / ライトテーマの再適用。 */
    fun applyTheme() {
        dividerPaint.color = KeyboardColors.divider
        setBackgroundColor(if (useTransparentBackground) Color.TRANSPARENT else KeyboardColors.stripBackground)
        separator.setBackgroundColor(KeyboardColors.divider)
        applyButtonRipple(floatButton)
        floatButton.invalidate()
        invalidate()
    }

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        if (!showChrome) return
        val hairline = dp(1f)
        canvas.drawRect(0f, height - hairline, width.toFloat(), height.toFloat(), dividerPaint)
    }

    private fun applyButtonRipple(view: View) {
        view.background = RippleDrawable(
            ColorStateList.valueOf(KeyboardColors.ripple),
            null,
            GradientDrawable().apply {
                cornerRadius = dp(18f)
                setColor(Color.WHITE)
            },
        )
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        resources.displayMetrics,
    )

    /** フローティング（浮かせる）⇄ ドッキング（下へ戻す）のアイコン。 */
    private class FloatToggleIconView(context: Context) : View(context) {
        var isFloating: Boolean = false

        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        private val rect = RectF()
        private val path = Path()

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val d = resources.displayMetrics.density
            val cx = width / 2f
            val cy = height / 2f
            val outerW = 20f * d
            val outerH = 15f * d
            val left = cx - outerW / 2f
            val top = cy - outerH / 2f
            val right = cx + outerW / 2f
            val bottom = cy + outerH / 2f

            strokePaint.strokeWidth = 1.6f * d
            if (isFloating) {
                // ドッキングへ戻す: 外枠＋下端の塗り帯＋下向き矢印
                strokePaint.color = KeyboardColors.keySubTextActive
                rect.set(left, top, right, bottom)
                canvas.drawRoundRect(rect, 3f * d, 3f * d, strokePaint)

                fillPaint.color = KeyboardColors.keySubTextActive
                rect.set(left + 2.5f * d, bottom - 5.5f * d, right - 2.5f * d, bottom - 2.2f * d)
                canvas.drawRoundRect(rect, 1.2f * d, 1.2f * d, fillPaint)

                path.reset()
                path.moveTo(cx, top + 2.6f * d)
                path.lineTo(cx, bottom - 7.5f * d)
                path.moveTo(cx - 2.6f * d, bottom - 9.9f * d)
                path.lineTo(cx, bottom - 7.3f * d)
                path.lineTo(cx + 2.6f * d, bottom - 9.9f * d)
                canvas.drawPath(path, strokePaint)
            } else {
                // フローティングへ切替: 外枠＋中に浮かぶ小窓
                strokePaint.color = KeyboardColors.keySubText
                rect.set(left, top, right, bottom)
                canvas.drawRoundRect(rect, 3f * d, 3f * d, strokePaint)

                fillPaint.color = KeyboardColors.keySubTextActive
                rect.set(cx - 5.5f * d, cy - 3.6f * d, cx + 5.5f * d, cy + 2.6f * d)
                canvas.drawRoundRect(rect, 1.8f * d, 1.8f * d, fillPaint)
            }
        }
    }
}
