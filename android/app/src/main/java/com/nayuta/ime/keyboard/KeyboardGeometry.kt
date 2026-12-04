package com.nayuta.ime.keyboard

import android.graphics.RectF

/**
 * キー 1 個分の読み取り専用ジオメトリ。
 *
 * [FlickKeyboardView.keyGeometry] が返す。デバッグ API が「ラベルからキーを
 * 引いて、その中心をタッチする」ために使う。描画や入力のロジックには使わない。
 */
data class KeyGeometry(
    val row: Int,
    val col: Int,
    val label: String,
    /** `flick` / `function` / `spacer`。 */
    val kind: String,
    /** 機能キーの動作（[KeyAction] 名）。フリックキーでは null。 */
    val action: String?,
    /** フリックキーの方向ごとの出力（`center` / `up` / `right` / `left` / `down`）。 */
    val outputs: Map<String, String>,
    /** 機能キーのフリック方向ごとの動作。 */
    val flickActions: Map<String, String>,
    /** ダブルタップ時の出力または動作名。 */
    val doubleTap: String?,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val centerX: Float get() = (left + right) / 2f
    val centerY: Float get() = (top + bottom) / 2f
    val width: Float get() = right - left
    val height: Float get() = bottom - top

    fun toMap(): Map<String, Any?> = linkedMapOf(
        "row" to row,
        "col" to col,
        "label" to label,
        "kind" to kind,
        "action" to action,
        "outputs" to outputs,
        "flickActions" to flickActions,
        "doubleTap" to doubleTap,
        "center" to mapOf("x" to centerX, "y" to centerY),
        "rect" to mapOf("left" to left, "top" to top, "right" to right, "bottom" to bottom),
    )

    companion object {
        fun from(row: Int, col: Int, key: KeySpec, rect: RectF): KeyGeometry {
            val outputs = LinkedHashMap<String, String>()
            val flickActions = LinkedHashMap<String, String>()
            var action: String? = null
            var doubleTap: String? = null
            val kind: String
            when (key) {
                is FlickKey -> {
                    kind = "flick"
                    for (direction in FlickDirection.entries) {
                        key.output(direction)?.let { outputs[direction.name.lowercase()] = it }
                    }
                    doubleTap = key.doubleTapText
                }

                is FunctionKey -> {
                    kind = "function"
                    action = key.action.name
                    for ((direction, mapped) in key.flickActions) {
                        flickActions[direction.name.lowercase()] = mapped.name
                    }
                    doubleTap = key.doubleTapAction?.name
                }

                is SpacerKey -> {
                    kind = "spacer"
                }
            }
            return KeyGeometry(
                row = row,
                col = col,
                label = key.label,
                kind = kind,
                action = action,
                outputs = outputs,
                flickActions = flickActions,
                doubleTap = doubleTap,
                left = rect.left,
                top = rect.top,
                right = rect.right,
                bottom = rect.bottom,
            )
        }
    }
}
