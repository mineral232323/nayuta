package com.nayuta.ime.keyboard

/**
 * フローティングカードの外形矩形（親コンテナ内の px 座標）。
 */
data class FloatingRect(
    val left: Int,
    val top: Int,
    val width: Int,
    val height: Int,
) {
    val right: Int get() = left + width
    val bottom: Int get() = top + height
}

/**
 * 正規化されたフローティング位置。
 *
 * 画面解像度・マルチウィンドウの分割幅が変わっても画面外へ消えないよう、
 * 移動可能レンジに対する 0.0〜1.0 の比率で保存する。
 *
 * - [xRatio]: `0f` = 左端 / `0.5f` = 中央 / `1f` = 右端
 * - [bottomRatio]: `0f` = 最下部（ナビバー直上の余白位置） / `1f` = 最上部（安全領域の下）
 */
data class NormalizedFloatingPosition(
    val xRatio: Float,
    val bottomRatio: Float,
)

/**
 * タブレット・大画面の判定と寸法計算を行う純粋ロジック。
 *
 * Android の View / Context に依存しないため、Robolectric なしの JVM 単体テストで
 * スマホ・タブレット縦・タブレット横・分割画面の各パターンを検証できる。
 */
object TabletLayoutPolicy {

    /** タブレット・大画面の `smallestScreenWidthDp` 基準。 */
    const val TABLET_SW_DP = 600f

    /** 分割画面や横向きワイド端末も含めてタブレット UI を出す画面幅基準（dp）。 */
    const val WIDE_WIDTH_DP = 600f

    /** フローティングモードの既定幅（dp）。スマホ縦幅に近く 12 キー・QWERTY とも打ちやすい。 */
    const val DEFAULT_FLOATING_WIDTH_DP = 380f

    /** フローティングモードの最小幅（dp）。 */
    const val MIN_FLOATING_WIDTH_DP = 290f

    /** フローティングモードの最大幅（dp）。 */
    const val MAX_FLOATING_WIDTH_DP = 680f

    /** フローティングモードの既定の高さ倍率。 */
    const val DEFAULT_FLOATING_HEIGHT_SCALE = 0.94f

    /** フローティングモードの高さ倍率の最小・最大。 */
    const val MIN_FLOATING_HEIGHT_SCALE = 0.78f
    const val MAX_FLOATING_HEIGHT_SCALE = 1.25f

    /** フローティングカードの画面端からの最小余白（dp）。 */
    const val FLOATING_MARGIN_DP = 8f

    /** フローティングカードの既定位置（下部からの余白 dp）。 */
    const val FLOATING_DEFAULT_BOTTOM_MARGIN_DP = 20f

    /**
     * 片手モードの幅（ウィンドウ幅に対する比率）。
     *
     * 幅を詰めるとキーも小さくなるが、親指の可動域へ寄せる効果のほうが大きい。
     * 360dp 幅の端末なら 306dp（キーは 76 → 63dp、左端の列は右端から 302 → 256dp）。
     */
    const val ONE_HAND_WIDTH_RATIO = 0.85f

    /** 片手モードの幅の上限（dp）。タブレットで間延びしないよう頭打ちにする。 */
    const val ONE_HAND_MAX_WIDTH_DP = 460f

    /** 片手モードの高さ倍率。幅を詰めたぶん縦で補う。 */
    const val ONE_HAND_HEIGHT_SCALE = 1.1f

    /** フローティングカードの角丸（dp）。 */
    const val FLOATING_CORNER_RADIUS_DP = 20f

    /** フローティングカード下部のドラッグハンドル帯の高さ（dp）。 */
    const val FLOATING_HANDLE_HEIGHT_DP = 24f

    /** 上部バー（候補・クイック記号・ツールアクション）の高さ（dp）。 */
    const val TOP_BAR_HEIGHT_DP = 48f

    /** 設定画面コンテンツ列の最大幅（dp）。 */
    const val SETTINGS_MAX_CONTENT_WIDTH_DP = 680f

    /** 端末または現在のウィンドウがタブレット UI 対象か。 */
    fun isTablet(screenWidthDp: Float, smallestScreenWidthDp: Float): Boolean =
        smallestScreenWidthDp >= TABLET_SW_DP || screenWidthDp >= WIDE_WIDTH_DP

    /** 現在のウィンドウ幅がワイド表示（フローティング切替ボタン常設対象）か。 */
    fun isWideWidth(screenWidthDp: Float): Boolean = screenWidthDp >= WIDE_WIDTH_DP

    /** フローティング幅（dp）を画面幅と最小・最大で安全に丸める。 */
    fun clampFloatingWidthDp(widthDp: Float, screenWidthDp: Float): Float {
        val screenMax = (screenWidthDp - FLOATING_MARGIN_DP * 2f)
            .coerceAtLeast(MIN_FLOATING_WIDTH_DP)
        val max = MAX_FLOATING_WIDTH_DP.coerceAtMost(screenMax)
        return widthDp.coerceIn(MIN_FLOATING_WIDTH_DP, max)
    }

    /** フローティング幅（px）。 */
    fun floatingWidthPx(widthDp: Float, containerWidthPx: Int, density: Float): Int {
        if (containerWidthPx <= 0 || density <= 0f) return 0
        val screenWidthDp = containerWidthPx / density
        val clampedDp = clampFloatingWidthDp(widthDp, screenWidthDp)
        return (clampedDp * density).toInt().coerceAtMost(containerWidthPx)
    }

    /** フローティング高さ倍率を安全範囲へ丸める。 */
    fun clampFloatingHeightScale(scale: Float): Float =
        scale.coerceIn(MIN_FLOATING_HEIGHT_SCALE, MAX_FLOATING_HEIGHT_SCALE)

    /** フローティング時の 1 行単位の高さ（dp）。 */
    fun floatingRowUnitDp(baseRowUnitDp: Float, heightScale: Float): Float =
        (baseRowUnitDp * clampFloatingHeightScale(heightScale)).coerceIn(36f, 68f)

    /**
     * 片手モードのカード幅（px）。
     *
     * 画面幅に対する比率で決め、（プレビュー用ではなく）実際に指が届く幅にする。
     * 大画面では [ONE_HAND_MAX_WIDTH_DP] で頭打ちにする。
     */
    fun oneHandWidthPx(containerWidthPx: Int, density: Float): Int {
        if (containerWidthPx <= 0 || density <= 0f) return 0
        val screenWidthDp = containerWidthPx / density
        val widthDp = (screenWidthDp * ONE_HAND_WIDTH_RATIO)
            .coerceAtMost(ONE_HAND_MAX_WIDTH_DP)
            .coerceAtMost(screenWidthDp)
        return (widthDp * density).toInt().coerceIn(0, containerWidthPx)
    }

    /** 片手モードの 1 行単位の高さ（dp）。幅を詰めたぶん縦で補う。 */
    fun oneHandRowUnitDp(baseRowUnitDp: Float): Float =
        floatingRowUnitDp(baseRowUnitDp, ONE_HAND_HEIGHT_SCALE)

    /**
     * フローティングカードの左上座標を正規化比率から計算し、画面内へクランプする。
     */
    fun computeFloatingRect(
        containerWidthPx: Int,
        containerHeightPx: Int,
        navBottomPx: Int,
        topSafePx: Int,
        cardWidthPx: Int,
        cardHeightPx: Int,
        marginPx: Int,
        position: NormalizedFloatingPosition,
    ): FloatingRect {
        val clampedW = cardWidthPx.coerceIn(0, containerWidthPx.coerceAtLeast(0))
        val clampedH = cardHeightPx.coerceIn(0, containerHeightPx.coerceAtLeast(0))

        val minLeft = marginPx.coerceAtMost((containerWidthPx - clampedW).coerceAtLeast(0))
        val maxLeft = (containerWidthPx - clampedW - marginPx).coerceAtLeast(minLeft)

        val minTop = (topSafePx + marginPx).coerceAtMost((containerHeightPx - clampedH).coerceAtLeast(0))
        val maxTop = (containerHeightPx - navBottomPx - clampedH - marginPx).coerceAtLeast(minTop)

        val left = (minLeft + (maxLeft - minLeft) * position.xRatio.coerceIn(0f, 1f)).toInt()
            .coerceIn(minLeft, maxLeft)
        // bottomRatio = 0 が最下部、1 が最上部。
        val top = (maxTop - (maxTop - minTop) * position.bottomRatio.coerceIn(0f, 1f)).toInt()
            .coerceIn(minTop, maxTop)

        return FloatingRect(left = left, top = top, width = clampedW, height = clampedH)
    }

    /**
     * 画面内のカード左上座標を、安全なクランプ後の座標と正規化比率へ変換する。
     */
    fun clampAndNormalize(
        leftPx: Int,
        topPx: Int,
        containerWidthPx: Int,
        containerHeightPx: Int,
        navBottomPx: Int,
        topSafePx: Int,
        cardWidthPx: Int,
        cardHeightPx: Int,
        marginPx: Int,
    ): Pair<FloatingRect, NormalizedFloatingPosition> {
        val clampedW = cardWidthPx.coerceIn(0, containerWidthPx.coerceAtLeast(0))
        val clampedH = cardHeightPx.coerceIn(0, containerHeightPx.coerceAtLeast(0))

        val minLeft = marginPx.coerceAtMost((containerWidthPx - clampedW).coerceAtLeast(0))
        val maxLeft = (containerWidthPx - clampedW - marginPx).coerceAtLeast(minLeft)

        val minTop = (topSafePx + marginPx).coerceAtMost((containerHeightPx - clampedH).coerceAtLeast(0))
        val maxTop = (containerHeightPx - navBottomPx - clampedH - marginPx).coerceAtLeast(minTop)

        val clampedLeft = leftPx.coerceIn(minLeft, maxLeft)
        val clampedTop = topPx.coerceIn(minTop, maxTop)

        val xRange = (maxLeft - minLeft)
        val yRange = (maxTop - minTop)
        val xRatio = if (xRange <= 0) 0.5f else (clampedLeft - minLeft).toFloat() / xRange.toFloat()
        val bottomRatio = if (yRange <= 0) 0f else (maxTop - clampedTop).toFloat() / yRange.toFloat()

        return FloatingRect(clampedLeft, clampedTop, clampedW, clampedH) to
            NormalizedFloatingPosition(xRatio.coerceIn(0f, 1f), bottomRatio.coerceIn(0f, 1f))
    }

    /**
     * 設定画面のコンテンツ列の最大幅（px）。
     *
     * タブレットや横画面でカードが画面いっぱいに間延びしないよう、最大幅で中央寄せする。
     */
    fun settingsContentWidthPx(availableWidthPx: Int, density: Float): Int {
        if (availableWidthPx <= 0 || density <= 0f) return availableWidthPx.coerceAtLeast(0)
        val maxPx = (SETTINGS_MAX_CONTENT_WIDTH_DP * density).toInt()
        return availableWidthPx.coerceAtMost(maxPx)
    }
}
