package com.nayuta.ime.keyboard

import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * キーボード座標から対象キー `(row, col)` を特定するヒットテスター。
 *
 * QWERTY 用の [hitTestQwerty] は「最近傍スナップ」方式で、指のズレ・段のずれ・
 * 段端の `SpacerKey` を吸収する。12 キーかな用の [hitTestFlick] は
 * 従来の先勝ち方式（`FlickKeyboardView` と同一挙動）を後方互換のために残す。
 *
 * Android 依存は `android.graphics.RectF` のみで、状態を持たない純粋関数として
 * 実装しているため単体テストできる。
 */
object KeyHitTester {

    /** 距離が同点とみなせる許容誤差（px）。 */
    private const val EPSILON = 1e-3f

    /**
     * QWERTY 配列向けのヒット判定。
     *
     * 優先順位:
     * 1. いずれかの非 [SpacerKey] の矩形内に直接入っていればそれを返す。
     * 2. [SpacerKey] の矩形内に入っていれば、同じ行内で最も近い非 [SpacerKey]
     *    （例: `a` や `l`）へ吸収する。
     * 3. キー間の隙間やキーボード端の余白に落ちた場合は、全非 [SpacerKey] の中で
     *    矩形境界までの距離（同距離なら中心距離）が最小のキーを返す。
     *    最短距離が [maxSnapDistancePx] を超える場合（画面外ドラッグ等）は null。
     */
    fun hitTestQwerty(
        x: Float,
        y: Float,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        maxSnapDistancePx: Float,
    ): Pair<Int, Int>? {
        if (keyRects.isEmpty()) return null

        // 1. 非 SpacerKey の矩形内に直接入っていればそれを採用する。
        for (row in keyRects.indices) {
            val rects = keyRects[row]
            val keys = layout.rows.getOrNull(row)?.keys ?: continue
            for (col in rects.indices) {
                if (!rects[col].contains(x, y)) continue
                if (keys.getOrNull(col) is SpacerKey) continue
                if (keys.getOrNull(col) == null) continue
                return row to col
            }
        }

        // 2. SpacerKey 内なら、同じ行で最も近い非 SpacerKey へ吸収する。
        for (row in keyRects.indices) {
            val rects = keyRects[row]
            val keys = layout.rows.getOrNull(row)?.keys ?: continue
            for (col in rects.indices) {
                if (!rects[col].contains(x, y)) continue
                if (keys.getOrNull(col) !is SpacerKey) continue
                val absorbed = nearestInRow(x, keys, rects) ?: continue
                return row to absorbed
            }
        }

        // 3. 隙間・外周は、矩形境界までの距離が最小のキーへスナップする。
        var bestRow = -1
        var bestCol = -1
        var bestEdge = Float.MAX_VALUE
        var bestCenter = Float.MAX_VALUE
        for (row in keyRects.indices) {
            val rects = keyRects[row]
            val keys = layout.rows.getOrNull(row)?.keys ?: continue
            for (col in rects.indices) {
                val key = keys.getOrNull(col) ?: continue
                if (key is SpacerKey) continue
                val rect = rects[col]
                val edge = distanceToRect(x, y, rect)
                if (edge > maxSnapDistancePx) continue
                val center = hypot(x - rect.centerX(), y - rect.centerY())
                val better = bestRow < 0 ||
                    edge < bestEdge - EPSILON ||
                    (abs(edge - bestEdge) <= EPSILON && center < bestCenter)
                if (better) {
                    bestRow = row
                    bestCol = col
                    bestEdge = edge
                    bestCenter = center
                }
            }
        }
        return if (bestRow >= 0) bestRow to bestCol else null
    }

    /**
     * 従来の 12 キーフリック向けヒット判定（後方互換用）。
     *
     * キー間の隙間も押せるように矩形を [slopPx] だけ広げ、走査順で最初に
     * 当たったキーを採用する（`FlickKeyboardView` と同じ先勝ち方式）。
     */
    fun hitTestFlick(
        x: Float,
        y: Float,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        slopPx: Float,
    ): Pair<Int, Int>? {
        for (row in keyRects.indices) {
            val rects = keyRects[row]
            val keys = layout.rows.getOrNull(row)?.keys ?: continue
            for (col in rects.indices) {
                val rect = rects[col]
                if (x < rect.left - slopPx || x > rect.right + slopPx) continue
                if (y < rect.top - slopPx || y > rect.bottom + slopPx) continue
                if (keys.getOrNull(col) is SpacerKey) continue
                return row to col
            }
        }
        return null
    }

    /** 同じ行の中で、横方向の距離（同距離なら中心距離）が最小の非 SpacerKey の列番号。 */
    private fun nearestInRow(x: Float, keys: List<KeySpec>, rects: List<RectF>): Int? {
        var bestCol = -1
        var bestEdge = Float.MAX_VALUE
        var bestCenter = Float.MAX_VALUE
        for (col in rects.indices) {
            val key = keys.getOrNull(col) ?: continue
            if (key is SpacerKey) continue
            val rect = rects[col]
            val edge = horizontalDistance(x, rect)
            val center = abs(x - rect.centerX())
            val better = bestCol < 0 ||
                edge < bestEdge - EPSILON ||
                (abs(edge - bestEdge) <= EPSILON && center < bestCenter)
            if (better) {
                bestCol = col
                bestEdge = edge
                bestCenter = center
            }
        }
        return if (bestCol >= 0) bestCol else null
    }

    /** 点と矩形の水平距離（矩形の内側なら 0）。 */
    private fun horizontalDistance(x: Float, rect: RectF): Float = when {
        x < rect.left -> rect.left - x
        x > rect.right -> x - rect.right
        else -> 0f
    }

    /** 点と矩形の境界までの距離（矩形の内側なら 0）。 */
    private fun distanceToRect(x: Float, y: Float, rect: RectF): Float {
        val dx = when {
            x < rect.left -> rect.left - x
            x > rect.right -> x - rect.right
            else -> 0f
        }
        val dy = when {
            y < rect.top -> rect.top - y
            y > rect.bottom -> y - rect.bottom
            else -> 0f
        }
        return hypot(dx, dy)
    }

    /**
     * キー境界際のタップに対する代替キー候補を返す。
     *
     * `(x, y)` が primary 矩形の内側で全辺から [marginPx] 以上離れていれば
     * 境界際ではないので即空を返す。そうでないとき、primary 以外の [FlickKey]
     * （[SpacerKey] / [FunctionKey] は除外）について `(x, y)` からそのキー矩形
     * までの距離 `edge` を測り、`edge <= marginPx` かつ
     * `edge - primaryEdge <= marginPx`（`primaryEdge` は primary 矩形までの距離）の
     * キーを距離昇順で最大 [maxAlts] 件返す。ペナルティは `edge` を
     * `0..marginPx` で [minPenalty]..[maxPenalty] へ線形補間する（近いほど低い）。
     *
     * 戻り値は `((row, col) to penalty)` の並び。文字への変換は呼び出し側が行う。
     */
    fun boundaryAlternatives(
        x: Float,
        y: Float,
        primaryRow: Int,
        primaryCol: Int,
        layout: KeyboardLayout,
        keyRects: List<List<RectF>>,
        marginPx: Float,
        maxAlts: Int = 2,
        minPenalty: Int = 700,
        maxPenalty: Int = 1800,
    ): List<Pair<Pair<Int, Int>, Int>> {
        if (marginPx <= 0f || maxAlts <= 0) return emptyList()
        val primaryRect = keyRects.getOrNull(primaryRow)?.getOrNull(primaryCol)
            ?: return emptyList()
        // primary の内側で全辺から marginPx 以上離れていれば境界際ではない。
        if (primaryRect.contains(x, y)) {
            val edgeDistance = min(
                min(x - primaryRect.left, primaryRect.right - x),
                min(y - primaryRect.top, primaryRect.bottom - y),
            )
            if (edgeDistance >= marginPx) return emptyList()
        }
        val primaryEdge = distanceToRect(x, y, primaryRect)
        val found = ArrayList<Pair<Pair<Int, Int>, Float>>()
        for (row in keyRects.indices) {
            val rects = keyRects[row]
            val keys = layout.rows.getOrNull(row)?.keys ?: continue
            for (col in rects.indices) {
                if (row == primaryRow && col == primaryCol) continue
                if (keys.getOrNull(col) !is FlickKey) continue
                val edge = distanceToRect(x, y, rects[col])
                if (edge > marginPx) continue
                if (edge - primaryEdge > marginPx) continue
                found.add((row to col) to edge)
            }
        }
        return found
            .sortedBy { it.second }
            .take(maxAlts)
            .map { (pos, edge) ->
                val t = (edge / marginPx).coerceIn(0f, 1f)
                pos to (minPenalty + (maxPenalty - minPenalty) * t).roundToInt()
            }
    }
}
