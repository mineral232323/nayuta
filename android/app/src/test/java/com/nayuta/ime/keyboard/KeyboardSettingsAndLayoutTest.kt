package com.nayuta.ime.keyboard

import com.nayuta.ime.NayutaSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class KeyboardSettingsAndLayoutTest {

    @Test
    fun waKeyMatchesGboardLayout() {
        val kana = KeyboardLayouts.forMode(KeyboardMode.KANA)
        val waKey = kana.rows
            .flatMap { it.keys }
            .filterIsInstance<FlickKey>()
            .first { it.label == "わ" }

        assertEquals("わ", waKey.output(FlickDirection.CENTER))
        assertEquals("を", waKey.output(FlickDirection.LEFT))
        assertEquals("ん", waKey.output(FlickDirection.UP))
        assertEquals("ー", waKey.output(FlickDirection.RIGHT))
        assertNull(waKey.output(FlickDirection.DOWN))
    }

    @Test
    fun flickSensitivityThresholdsAreStrictlyDecreasingAndDefaultIs18dp() {
        val thresholds = NayutaSettings.FLICK_THRESHOLD_DP
        assertEquals(5, thresholds.size)
        for (i in 0 until thresholds.size - 1) {
            assertTrue(
                "Higher sensitivity must have smaller threshold: ${thresholds[i]} vs ${thresholds[i + 1]}",
                thresholds[i] > thresholds[i + 1],
            )
        }
        assertEquals(18f, NayutaSettings.flickThresholdDp, 1e-4f)
    }
}
