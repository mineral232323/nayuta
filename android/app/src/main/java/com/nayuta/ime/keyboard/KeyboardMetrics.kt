package com.nayuta.ime.keyboard

import android.graphics.RectF

/**
 * 配列方式ごとの寸法トークン（すべて dp / sp 単位）。
 *
 * 12 キーかな（[InputBehavior.FLICK]）と QWERTY（[InputBehavior.QWERTY]）は
 * キーの縦横比がまったく違うため、隙間・角丸・文字サイズを方式ごとに分ける。
 * 従来の [FLICK] の値は既存の描画と完全に一致させてある（かな入力の見た目を変えない）。
 */
data class KeyboardMetrics(
    /** 左右のキー間のすき間。 */
    val colGapDp: Float,
    /** 行間のすき間。 */
    val rowGapDp: Float,
    /** キーボード外周の左右余白。 */
    val edgePaddingHorizontalDp: Float,
    /** キーボード外周の上下余白。 */
    val edgePaddingVerticalDp: Float,
    /** キーの角丸半径。 */
    val cornerRadiusDp: Float,
    /** 1 文字キーのラベルサイズ。 */
    val letterLabelSp: Float,
    /** 数字行（先頭行が数字の 5 行構成）のラベルサイズ。 */
    val numberRowLabelSp: Float,
    /** 機能キー（Shift / Enter / 空白など）のラベルサイズ。 */
    val functionLabelSp: Float,
    /** キー右上の長押しヒントのラベルサイズ。 */
    val hintLabelSp: Float,
    /** キー下端に 1dp の立体エッジを描くか（QWERTY のみ true）。 */
    val drawKeyElevationEdge: Boolean,
    /**
     * 従来の「列数ぶんの隙間を引いてから分割する」横幅計算を使うか。
     *
     * true のときは 12 キーかなの既存挙動と完全一致する。false のときは
     * 全ウェイト合計で分割してから各キーへ左右 [colGapDp] / 2 のインセットを入れる方式になり、
     * [SpacerKey] の数が違う行同士でも 1 文字キーの実効幅が完全に揃う（QWERTY 用）。
     */
    val useLegacyColumnGap: Boolean = true,
) {
    companion object {
        /** 従来の 12 キーフリック向け（既存挙動と完全一致）。 */
        val FLICK = KeyboardMetrics(
            colGapDp = 4f,
            rowGapDp = 4f,
            edgePaddingHorizontalDp = 4f,
            edgePaddingVerticalDp = 4f,
            cornerRadiusDp = 10f,
            letterLabelSp = 20f,
            numberRowLabelSp = 20f,
            functionLabelSp = 13.5f,
            hintLabelSp = 9.5f,
            drawKeyElevationEdge = false,
            useLegacyColumnGap = true,
        )

        /** QWERTY / 記号向け（10 列でも打ちやすく端正な Gboard 風プロポーション）。 */
        val QWERTY = KeyboardMetrics(
            colGapDp = 3f,
            rowGapDp = 6f,
            edgePaddingHorizontalDp = 3f,
            edgePaddingVerticalDp = 5f,
            cornerRadiusDp = 6.5f,
            letterLabelSp = 21f,
            numberRowLabelSp = 18f,
            functionLabelSp = 13f,
            hintLabelSp = 9f,
            drawKeyElevationEdge = true,
            useLegacyColumnGap = false,
        )

        /** 入力方式に対応する寸法トークンを返す。 */
        fun forBehavior(behavior: InputBehavior): KeyboardMetrics = when (behavior) {
            InputBehavior.FLICK -> FLICK
            InputBehavior.QWERTY -> QWERTY
        }
    }
}

/**
 * キーボードの必要高さと各キーの矩形（[RectF]）を計算する純粋レイアウト計算器。
 *
 * View から切り離してあるので、端末なしのユニットテストで幅・高さの整合性を検証できる。
 * 座標系は View の左上を原点とする px。
 */
object KeyboardLayoutCalculator {

    /**
     * レイアウトが必要とする高さ（px）。
     *
     * [rowUnitDp] は `heightWeight = 1` の 1 行ぶんの高さ（dp）。
     * [layout] の [KeyboardLayout.heightScale] を掛けたうえで、
     * 上下の外周余白と行間を足し込む。
     */
    fun desiredHeightPx(
        layout: KeyboardLayout,
        rowUnitDp: Float,
        metrics: KeyboardMetrics,
        density: Float,
    ): Float {
        val rows = layout.rows
        if (rows.isEmpty()) return 240f * density
        val unit = rowUnitDp * density * layout.heightScale
        val rowGap = metrics.rowGapDp * density
        var total = metrics.edgePaddingVerticalDp * density * 2f
        rows.forEach { total += unit * it.heightWeight }
        total += rowGap * (rows.size - 1)
        return total
    }

    /**
     * 各キーの矩形を `rows × cols` で返す。
     *
     * [metrics] の [KeyboardMetrics.useLegacyColumnGap] が true のときは従来の
     * 「列数ぶんの隙間を引いてから分割」方式（= 12 キーかなの既存計算）を使う。
     * false のときは行の全ウェイト合計で分割し、各キーへ左右 `colGap / 2` の
     * インセットを入れる。後者では [SpacerKey] を含む行（2 段目）でも
     * 1 文字キーの実効幅が 1 段目とピクセル単位で一致する。
     */
    fun computeKeyRects(
        widthPx: Int,
        heightPx: Int,
        layout: KeyboardLayout,
        metrics: KeyboardMetrics,
        density: Float,
    ): List<List<RectF>> {
        val rows = layout.rows
        if (widthPx <= 0 || heightPx <= 0 || rows.isEmpty()) return emptyList()

        val edgeHorizontal = metrics.edgePaddingHorizontalDp * density
        val edgeVertical = metrics.edgePaddingVerticalDp * density
        val rowGap = metrics.rowGapDp * density
        val colGap = metrics.colGapDp * density

        val totalWeight = rows.sumOf { it.heightWeight.toDouble() }.toFloat()
            .coerceAtLeast(0.01f)
        val usableHeight = heightPx - 2f * edgeVertical - rowGap * (rows.size - 1)
        val unitHeight = usableHeight / totalWeight

        val result = ArrayList<List<RectF>>(rows.size)
        var y = edgeVertical
        rows.forEach { row ->
            val rowHeight = unitHeight * row.heightWeight
            val weightSum = row.keys.sumOf { it.widthWeight.toDouble() }.toFloat()
                .coerceAtLeast(0.01f)
            val rects = ArrayList<RectF>(row.keys.size)
            if (metrics.useLegacyColumnGap) {
                val columns = row.keys.size.coerceAtLeast(1)
                val usableWidth = widthPx - 2f * edgeHorizontal - colGap * (columns - 1)
                val unitWidth = usableWidth / weightSum
                var x = edgeHorizontal
                row.keys.forEach { key ->
                    val cellWidth = unitWidth * key.widthWeight
                    rects.add(RectF(x, y, x + cellWidth, y + rowHeight))
                    x += cellWidth + colGap
                }
            } else {
                val usableWidth = widthPx - 2f * edgeHorizontal
                val unitWidth = usableWidth / weightSum
                var x = edgeHorizontal
                row.keys.forEach { key ->
                    val cellWidth = unitWidth * key.widthWeight
                    val inset = colGap / 2f
                    val left = x + inset
                    val right = (x + cellWidth - inset).coerceAtLeast(left)
                    rects.add(RectF(left, y, right, y + rowHeight))
                    x += cellWidth
                }
            }
            result.add(rects)
            y += rowHeight + rowGap
        }
        return result
    }
}
