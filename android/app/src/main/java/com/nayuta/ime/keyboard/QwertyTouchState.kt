package com.nayuta.ime.keyboard

/**
 * QWERTY タッチの現在状態（描画・テスト参照用のイミュータブルなスナップショット）。
 *
 * Task A（タッチエンジン）と Task C（描画レンダラー）が互いに依存せず
 * 並列実装できるよう、共有する状態を Wave 0 で固定する。
 */
data class QwertyTouchState(
    val pressedRow: Int = -1,
    val pressedCol: Int = -1,
    val popupItems: List<String> = emptyList(),
    val popupSelectedIndex: Int = 0,
    val popupAnchorRow: Int = -1,
    val popupAnchorCol: Int = -1,
    val isSpaceSwiping: Boolean = false,
    val isDeleteSwiping: Boolean = false,
) {
    /** いずれかのキーを押下中か。 */
    val isPressed: Boolean get() = pressedRow >= 0 && pressedCol >= 0

    /** 長押しポップアップを表示中か。 */
    val isPopupVisible: Boolean get() = popupItems.isNotEmpty()
}

/** 長押しポップアップのタッチ選択と描画で共有する座標計算。 */
object PopupGeometry {
    /** ポップアップ 1 セルの幅（dp）。 */
    const val CELL_WIDTH_DP = 40f

    /**
     * ポップアップ全体の左端 x 座標。
     *
     * アンカーキーの中心を基準に中央寄せし、ビューの左右からはみ出さないように
     * [edgePaddingPx] の範囲へ丸める。
     */
    fun computePopupLeft(
        anchorCenterX: Float,
        itemCount: Int,
        cellWidthPx: Float,
        viewWidthPx: Float,
        edgePaddingPx: Float,
    ): Float {
        val totalWidth = itemCount * cellWidthPx
        val maxLeft = (viewWidthPx - totalWidth - edgePaddingPx).coerceAtLeast(edgePaddingPx)
        return (anchorCenterX - totalWidth / 2f).coerceIn(edgePaddingPx, maxLeft)
    }
}
