package com.nayuta.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [flickDirectionAmbiguity] の回帰テスト。
 *
 * 主方向が [flickDirectionFor] と一致すること・距離閾値際と斜め角度際だけに
 * 副候補が付くこと・ペナルティの線形補間と重複畳みを検証する。
 */
class FlickAmbiguityTest {

    private val threshold = 100f

    @Test
    fun `主方向は flickDirectionFor と常に一致する`() {
        val points = listOf(
            0f to 0f, 10f to 10f, 54f to 0f, 55f to 0f, 70f to 0f, 99f to 0f,
            100f to 0f, 134f to 0f, 135f to 0f, 200f to 0f,
            80f to 80f, 90f to 80f, 120f to 120f, 130f to 100f, 110f to 70f,
            -70f to 0f, 0f to -70f, -80f to 80f, 120f to 50f,
        )
        for ((dx, dy) in points) {
            val ambiguity = flickDirectionAmbiguity(dx, dy, threshold)
            assertEquals(
                "dx=$dx dy=$dy",
                flickDirectionFor(dx, dy, threshold),
                ambiguity.primary,
            )
            assertTrue("dx=$dx dy=$dy", ambiguity.alts.size <= 2)
            // ペナルティは昇順に並んでいる
            assertEquals(
                "dx=$dx dy=$dy",
                ambiguity.alts.map { it.second }.sorted(),
                ambiguity.alts.map { it.second },
            )
        }
    }

    @Test
    fun `threshold が 0 以下なら副候補は付かない`() {
        assertEquals(emptyList<Pair<FlickDirection, Int>>(), flickDirectionAmbiguity(30f, 0f, 0f).alts)
        assertEquals(emptyList<Pair<FlickDirection, Int>>(), flickDirectionAmbiguity(30f, 0f, -5f).alts)
        assertEquals(
            flickDirectionFor(30f, 0f, 0f),
            flickDirectionAmbiguity(30f, 0f, 0f).primary,
        )
    }

    @Test
    fun `閾値の 0_55 倍未満の小さな移動には副候補が付かない`() {
        // dist = 14.1 < 55
        val ambiguity = flickDirectionAmbiguity(10f, 10f, threshold)
        assertEquals(FlickDirection.CENTER, ambiguity.primary)
        assertEquals(emptyList<Pair<FlickDirection, Int>>(), ambiguity.alts)
        // dist = 54 < 55（境界の直下）
        assertEquals(emptyList<Pair<FlickDirection, Int>>(), flickDirectionAmbiguity(54f, 0f, threshold).alts)
    }

    @Test
    fun `距離閾値際のタップは大きい軸の方向を候補にする`() {
        // dist = 55（0.55 * threshold ちょうど）→ ペナルティ 1600
        assertEquals(
            listOf(FlickDirection.RIGHT to 1600),
            flickDirectionAmbiguity(55f, 0f, threshold).alts,
        )
        // dist = 70 → 1600 + (700-1600) * (15/45) = 1300
        assertEquals(
            listOf(FlickDirection.RIGHT to 1300),
            flickDirectionAmbiguity(70f, 0f, threshold).alts,
        )
        // dist = 99（閾値の直下）→ 720
        assertEquals(
            listOf(FlickDirection.RIGHT to 720),
            flickDirectionAmbiguity(99f, 0f, threshold).alts,
        )
        // 向きは移動方向に従う
        assertEquals(
            listOf(FlickDirection.LEFT to 1300),
            flickDirectionAmbiguity(-70f, 0f, threshold).alts,
        )
        assertEquals(
            listOf(FlickDirection.DOWN to 1300),
            flickDirectionAmbiguity(0f, 70f, threshold).alts,
        )
        assertEquals(
            listOf(FlickDirection.UP to 1300),
            flickDirectionAmbiguity(0f, -70f, threshold).alts,
        )
    }

    @Test
    fun `距離閾値際のフリックは中央タップを候補にする`() {
        // dist = 100（閾値ちょうど）→ ペナルティ 700
        val at = flickDirectionAmbiguity(100f, 0f, threshold)
        assertEquals(FlickDirection.RIGHT, at.primary)
        assertEquals(listOf(FlickDirection.CENTER to 700), at.alts)
        // dist = 117 → 700 + 900 * (17/35) = 1137
        assertEquals(
            listOf(FlickDirection.CENTER to 1137),
            flickDirectionAmbiguity(117f, 0f, threshold).alts,
        )
        // dist = 134 → 700 + 900 * (34/35) = 1574
        assertEquals(
            listOf(FlickDirection.CENTER to 1574),
            flickDirectionAmbiguity(134f, 0f, threshold).alts,
        )
        // dist = 135（1.35 * threshold ちょうど）は範囲外 → 副候補なし
        assertEquals(
            emptyList<Pair<FlickDirection, Int>>(),
            flickDirectionAmbiguity(135f, 0f, threshold).alts,
        )
    }

    @Test
    fun `斜めに拮抗して中央に倒れたときは両方の軸方向を候補にする`() {
        // dist = 113.1、軸比 1.0 → 両方ペナルティ 650（距離則の 700 より低いので 650 が残る）
        val square = flickDirectionAmbiguity(80f, 80f, threshold)
        assertEquals(FlickDirection.CENTER, square.primary)
        assertEquals(
            listOf(FlickDirection.RIGHT to 650, FlickDirection.DOWN to 650),
            square.alts,
        )
        // 向きは移動方向に従う
        assertEquals(
            listOf(FlickDirection.LEFT to 650, FlickDirection.DOWN to 650),
            flickDirectionAmbiguity(-80f, 80f, threshold).alts,
        )
        // 軸比 1.125 → 斜め則のペナルティ 975 だが距離則の 700 が大きい軸には残る
        assertEquals(
            listOf(FlickDirection.RIGHT to 700, FlickDirection.DOWN to 975),
            flickDirectionAmbiguity(90f, 80f, threshold).alts,
        )
        // dist が 1.35 * threshold を超えても斜め則だけは効く
        assertEquals(
            listOf(FlickDirection.RIGHT to 650, FlickDirection.DOWN to 650),
            flickDirectionAmbiguity(120f, 120f, threshold).alts,
        )
    }

    @Test
    fun `軸の境界付近のフリックは小さい軸の方向を候補にする`() {
        // dist = 164（距離則の範囲外）、軸比 1.3 → 小さい軸（下）だけ
        val flick = flickDirectionAmbiguity(130f, 100f, threshold)
        assertEquals(FlickDirection.RIGHT, flick.primary)
        assertEquals(listOf(FlickDirection.DOWN to 827), flick.alts)
        // 距離則と斜め則が両方効くときはペナルティ昇順に並ぶ
        // dist = 130.4 → CENTER 1481、軸比 1.571 → DOWN 1247
        assertEquals(
            listOf(FlickDirection.DOWN to 1247, FlickDirection.CENTER to 1481),
            flickDirectionAmbiguity(110f, 70f, threshold).alts,
        )
    }

    @Test
    fun `軸比が 1_8 以上なら斜め則は効かない`() {
        // dist = 130（距離則の範囲内）、軸比 2.4 → 中央タップの候補だけ
        val wide = flickDirectionAmbiguity(120f, 50f, threshold)
        assertEquals(FlickDirection.RIGHT, wide.primary)
        assertEquals(listOf(FlickDirection.CENTER to 1471), wide.alts)
    }

    @Test
    fun `同じ方向の重複は最小ペナルティが残る`() {
        // 距離則（700）と斜め則（650）が同じ RIGHT を指すときは 650 が残る
        val ambiguity = flickDirectionAmbiguity(80f, 80f, threshold)
        assertEquals(650, ambiguity.alts.first { it.first == FlickDirection.RIGHT }.second)
        // 副候補に主方向自身は現れない
        assertTrue(ambiguity.alts.none { it.first == ambiguity.primary })
    }
}
