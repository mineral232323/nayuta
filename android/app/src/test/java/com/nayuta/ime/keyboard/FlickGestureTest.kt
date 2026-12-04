package com.nayuta.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Test

class FlickGestureTest {

    private val threshold = 18f

    @Test
    fun `tiny movement is a tap`() {
        assertEquals(FlickDirection.CENTER, flickDirectionFor(0f, 0f, threshold))
        assertEquals(FlickDirection.CENTER, flickDirectionFor(10f, 10f, threshold))
        assertEquals(FlickDirection.CENTER, flickDirectionFor(-5f, 12f, threshold))
    }

    @Test
    fun `four directions`() {
        assertEquals(FlickDirection.RIGHT, flickDirectionFor(30f, 2f, threshold))
        assertEquals(FlickDirection.LEFT, flickDirectionFor(-30f, 2f, threshold))
        assertEquals(FlickDirection.DOWN, flickDirectionFor(2f, 30f, threshold))
        assertEquals(FlickDirection.UP, flickDirectionFor(2f, -30f, threshold))
    }

    @Test
    fun `dominant axis wins on diagonal`() {
        assertEquals(FlickDirection.DOWN, flickDirectionFor(20f, 21f, threshold))
        assertEquals(FlickDirection.LEFT, flickDirectionFor(-22f, 20f, threshold))
    }

    @Test
    fun `exactly at threshold is a flick`() {
        assertEquals(FlickDirection.RIGHT, flickDirectionFor(threshold, 0f, threshold))
        assertEquals(FlickDirection.CENTER, flickDirectionFor(threshold - 0.1f, 0f, threshold))
    }

    @Test
    fun `threshold scales with density`() {
        // 高密度端末では 18dp = 54px。54px 未満はタップ。
        val highDensityThreshold = 54f
        assertEquals(FlickDirection.CENTER, flickDirectionFor(50f, 0f, highDensityThreshold))
        assertEquals(FlickDirection.RIGHT, flickDirectionFor(60f, 0f, highDensityThreshold))
    }
}
