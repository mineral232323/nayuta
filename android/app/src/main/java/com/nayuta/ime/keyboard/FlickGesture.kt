package com.nayuta.ime.keyboard

import kotlin.math.abs
import kotlin.math.hypot

/**
 * 指の移動量（押下開始点からの差分）からフリック方向を決める。
 *
 * 8 方向ではなく 4 方向で、移動量が大きい軸だけで判定する。
 * 閾値未満はタップ扱い（[FlickDirection.CENTER]）。
 *
 * View から切り離した純粋関数にしてあるのは、実機なしでフリック判定を
 * 単体テストするため（`app/src/test`）。
 */
fun flickDirectionFor(dx: Float, dy: Float, threshold: Float): FlickDirection {
    if (hypot(dx, dy) < threshold) return FlickDirection.CENTER
    return if (abs(dx) > abs(dy)) {
        if (dx > 0) FlickDirection.RIGHT else FlickDirection.LEFT
    } else {
        if (dy > 0) FlickDirection.DOWN else FlickDirection.UP
    }
}
