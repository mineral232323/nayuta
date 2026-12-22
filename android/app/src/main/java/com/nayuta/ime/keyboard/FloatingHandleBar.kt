package com.nayuta.ime.keyboard

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration

/**
 * フローティングカード下部のドラッグ移動＆右下リサイズハンドル（Gboard 風）。
 *
 * - 中央〜左側の帯をドラッグするとキーボード全体を移動する
 * - 右端（右下角 `48dp` 幅）をドラッグすると幅・高さをリサイズする
 * - 中央をダブルタップすると既定の位置・サイズへリセットする
 *
 * 座標計算は `rawX` / `rawY` の差分を使うため、ドラッグ中に親コンテナが動いても
 * 振動や追従ズレが起きない。
 */
class FloatingHandleBar @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    interface Listener {
        fun onMoveStart()
        fun onMoveBy(dxRawPx: Float, dyRawPx: Float)
        fun onMoveEnd()

        fun onResizeStart()
        fun onResizeBy(dxRawPx: Float, dyRawPx: Float)
        fun onResizeEnd()

        fun onResetGeometry()
    }

    var listener: Listener? = null

    private val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val gripPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val pillRect = RectF()
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()

    private enum class DragMode { NONE, MOVE, RESIZE }

    private var dragMode = DragMode.NONE
    private var dragging = false
    private var downRawX = 0f
    private var downRawY = 0f
    private var lastRawX = 0f
    private var lastRawY = 0f
    private var lastTapTimeMs = 0L

    init {
        isClickable = true
        contentDescription = "ドラッグして移動、右端をドラッグしてサイズ変更、ダブルタップでリセット"
    }

    /** ダーク / ライトテーマの再適用。 */
    fun applyTheme() {
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        val height = dp(TabletLayoutPolicy.FLOATING_HANDLE_HEIGHT_DP).toInt()
        setMeasuredDimension(width, height)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val d = resources.displayMetrics.density

        // 中央のピル型移動ハンドル
        val pillW = 42f * d
        val pillH = 4f * d
        val cx = width / 2f
        val cy = height / 2f
        pillRect.set(cx - pillW / 2f, cy - pillH / 2f, cx + pillW / 2f, cy + pillH / 2f)
        pillPaint.color = if (dragMode == DragMode.MOVE) {
            KeyboardColors.keySubTextActive
        } else {
            KeyboardColors.keySubText
        }
        pillPaint.alpha = if (dragMode == DragMode.MOVE) 230 else 140
        canvas.drawRoundRect(pillRect, pillH / 2f, pillH / 2f, pillPaint)

        // 右下のリサイズグリップ（斜め 2 本線）
        gripPaint.color = if (dragMode == DragMode.RESIZE) {
            KeyboardColors.keySubTextActive
        } else {
            KeyboardColors.keySubText
        }
        gripPaint.alpha = if (dragMode == DragMode.RESIZE) 240 else 155
        gripPaint.strokeWidth = 1.8f * d
        val r = width - 11f * d
        val b = height - 6f * d
        canvas.drawLine(r - 7f * d, b, r, b - 7f * d, gripPaint)
        canvas.drawLine(r - 3f * d, b, r, b - 3f * d, gripPaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downRawX = event.rawX
                downRawY = event.rawY
                lastRawX = downRawX
                lastRawY = downRawY
                dragging = false
                val resizeZonePx = dp(RESIZE_ZONE_DP)
                dragMode = if (event.x >= width - resizeZonePx) DragMode.RESIZE else DragMode.MOVE
                invalidate()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                val dxTotal = event.rawX - downRawX
                val dyTotal = event.rawY - downRawY
                if (!dragging) {
                    if (dxTotal * dxTotal + dyTotal * dyTotal < touchSlop * touchSlop) return true
                    dragging = true
                    if (dragMode == DragMode.RESIZE) {
                        listener?.onResizeStart()
                    } else {
                        listener?.onMoveStart()
                    }
                }
                val dx = event.rawX - lastRawX
                val dy = event.rawY - lastRawY
                lastRawX = event.rawX
                lastRawY = event.rawY
                if (dragMode == DragMode.RESIZE) {
                    listener?.onResizeBy(dx, dy)
                } else {
                    listener?.onMoveBy(dx, dy)
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                val wasDragging = dragging
                val mode = dragMode
                dragging = false
                dragMode = DragMode.NONE
                invalidate()
                if (wasDragging) {
                    if (mode == DragMode.RESIZE) listener?.onResizeEnd() else listener?.onMoveEnd()
                } else if (mode == DragMode.MOVE) {
                    val now = event.eventTime
                    if (lastTapTimeMs > 0L && now - lastTapTimeMs in 0L..DOUBLE_TAP_MS) {
                        lastTapTimeMs = 0L
                        listener?.onResetGeometry()
                    } else {
                        lastTapTimeMs = now
                    }
                }
                performClick()
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                val wasDragging = dragging
                val mode = dragMode
                dragging = false
                dragMode = DragMode.NONE
                invalidate()
                if (wasDragging) {
                    if (mode == DragMode.RESIZE) listener?.onResizeEnd() else listener?.onMoveEnd()
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    private fun dp(value: Float): Float = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        resources.displayMetrics,
    )

    private companion object {
        const val RESIZE_ZONE_DP = 48f
        const val DOUBLE_TAP_MS = 320L
    }
}
