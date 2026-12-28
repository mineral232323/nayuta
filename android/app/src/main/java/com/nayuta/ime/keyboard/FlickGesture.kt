package com.nayuta.ime.keyboard

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 指の移動量（押下開始点からの差分）からフリック方向を決める。
 *
 * 8 方向ではなく 4 方向で、移動量が大きい軸だけで判定する。
 * 閾値未満はタップ扱い（[FlickDirection.CENTER]）。
 *
 * 軸が拮抗しているときもタップ扱いにする（[AXIS_DOMINANCE]）。片手の親指で打つと
 * 指は弧を描いて流れるため、45 度付近の移動は「狙った方向」ではなく「狙いが
 * 定まっていない」ことが多い。誤った方向へ倒すより、中央の文字（＝タップ）に
 * 倒したほうが被害が小さい。
 *
 * View から切り離した純粋関数にしてあるのは、実機なしでフリック判定を
 * 単体テストするため（`app/src/test`）。
 */
fun flickDirectionFor(dx: Float, dy: Float, threshold: Float): FlickDirection {
    if (hypot(dx, dy) < threshold) return FlickDirection.CENTER
    val ax = abs(dx)
    val ay = abs(dy)
    if (max(ax, ay) < min(ax, ay) * AXIS_DOMINANCE) return FlickDirection.CENTER
    return if (ax > ay) {
        if (dx > 0) FlickDirection.RIGHT else FlickDirection.LEFT
    } else {
        if (dy > 0) FlickDirection.DOWN else FlickDirection.UP
    }
}

/**
 * フリック方向を決めるのに必要な「大きい軸 / 小さい軸」の比。
 *
 * 1.25 なら軸から ±38.7 度までが方向として認められ、45 度の前後 12.6 度
 * （斜め）はタップ扱いになる。
 */
private const val AXIS_DOMINANCE = 1.25f

/** タッチ境界・フリック閾値際の代替文字候補。 */
data class SoftKeyAlt(val text: String, val penalty: Int)

/**
 * フリック判定の主方向と、境界際だった場合の副方向候補（最大 2 件）。
 *
 * `alts` のペナルティは「その方向だった可能性の低さ」を表す整数で、
 * 値が小さいほど有力な代替になる（Rust 側の曖昧性スコアへそのまま渡す）。
 */
data class FlickAmbiguity(
    val primary: FlickDirection,
    val alts: List<Pair<FlickDirection, Int>>,
)

/**
 * フリックの移動量から、主方向と境界際の副方向候補を返す。
 *
 * 主方向（[FlickAmbiguity.primary]）は必ず [flickDirectionFor] と一致する。
 * 副方向は「タップとフリックの境目（距離閾値際）」と「斜めの角度際」だけに付く:
 *
 * - 距離閾値際（`0.55..1.35 * threshold`）:
 *   - 中央（タップ）なら、移動が大きい軸の方向を候補にする
 *     （`0.55 * threshold` でペナルティ 1600 → `threshold` で 700 へ線形補間）
 *   - 方向が決まっていれば、中央（タップ）を候補にする
 *     （`threshold` で 700 → `1.35 * threshold` で 1600 へ線形補間）
 * - 斜め角度際（`dist >= threshold` かつ `min(ax, ay) > 0` かつ軸比が 1.8 未満）:
 *   - 斜めで軸が拮抗して中央に倒れたなら、大きい軸・小さい軸の両方向を候補にする
 *     （ペナルティ 650..1300。軸比が 1 に近いほど曖昧なので低い）
 *   - 軸の境界付近でフリックしたなら、小さい軸の方向を候補にする（750..1600）
 *
 * 同じ方向が重複するときは最小ペナルティを残し、ペナルティ昇順で最大 2 件に絞る。
 * View から切り離した純粋関数なので単体テストできる。
 */
fun flickDirectionAmbiguity(dx: Float, dy: Float, threshold: Float): FlickAmbiguity {
    val primary = flickDirectionFor(dx, dy, threshold)
    if (threshold <= 0f) return FlickAmbiguity(primary, emptyList())

    val ax = abs(dx)
    val ay = abs(dy)
    val dist = hypot(dx, dy)
    val candidates = LinkedHashMap<FlickDirection, Int>()

    fun add(direction: FlickDirection, penalty: Int) {
        if (direction == primary) return
        val prev = candidates[direction]
        if (prev == null || penalty < prev) candidates[direction] = penalty
    }

    // 大きい軸 / 小さい軸の方向（軸が同値なら横軸を大きい側にする）。
    // どちらも min(ax, ay) > 0 のときだけ副候補に使うので、0 の符号は問題にならない。
    val horizontal = ax >= ay
    val largeDirection = if (horizontal) {
        if (dx > 0) FlickDirection.RIGHT else FlickDirection.LEFT
    } else {
        if (dy > 0) FlickDirection.DOWN else FlickDirection.UP
    }
    val smallDirection = if (horizontal) {
        if (dy > 0) FlickDirection.DOWN else FlickDirection.UP
    } else {
        if (dx > 0) FlickDirection.RIGHT else FlickDirection.LEFT
    }

    // 距離閾値際: タップとフリックの境目の移動。
    if (dist >= 0.55f * threshold && dist < 1.35f * threshold) {
        if (primary == FlickDirection.CENTER) {
            // タップのつもりの移動が閾値に近い: 大きい軸の方向だったかもしれない。
            if (max(ax, ay) > 0f) {
                val t = ((dist - 0.55f * threshold) / (0.45f * threshold)).coerceIn(0f, 1f)
                add(largeDirection, lerpPenalty(1600, 700, t))
            }
        } else {
            // フリックだが距離が閾値付近: タップ（中央）だったかもしれない。
            val t = ((dist - threshold) / (0.35f * threshold)).coerceIn(0f, 1f)
            add(FlickDirection.CENTER, lerpPenalty(700, 1600, t))
        }
    }

    // 斜め角度際: 軸が拮抗しているか、軸の境界付近のフリック。
    val minAxis = min(ax, ay)
    val maxAxis = max(ax, ay)
    if (dist >= threshold && minAxis > 0f && maxAxis < minAxis * DIAGONAL_AXIS_LIMIT) {
        val ratio = maxAxis / minAxis
        if (primary == FlickDirection.CENTER) {
            // 斜めで軸が拮抗して中央に倒れた: 両方の軸方向が候補。
            val t = ((ratio - 1f) / (AXIS_DOMINANCE - 1f)).coerceIn(0f, 1f)
            val penalty = lerpPenalty(650, 1300, t)
            add(largeDirection, penalty)
            add(smallDirection, penalty)
        } else {
            // 軸の境界付近でフリックした: 小さい軸の方向だったかもしれない。
            val t = ((ratio - AXIS_DOMINANCE) / (DIAGONAL_AXIS_LIMIT - AXIS_DOMINANCE))
                .coerceIn(0f, 1f)
            add(smallDirection, lerpPenalty(750, 1600, t))
        }
    }

    val alts = candidates.entries
        .sortedBy { it.value }
        .take(MAX_ALTS)
        .map { it.key to it.value }
    return FlickAmbiguity(primary, alts)
}

/** ペナルティを from..to へ t（0..1）で線形補間して丸める。 */
private fun lerpPenalty(from: Int, to: Int, t: Float): Int =
    (from + (to - from) * t).roundToInt()

/** 斜め角度際とみなす軸比の上限（これ以上離れていれば角度は曖昧でない）。 */
private const val DIAGONAL_AXIS_LIMIT = 1.8f

/** 副方向候補の最大件数。 */
private const val MAX_ALTS = 2
