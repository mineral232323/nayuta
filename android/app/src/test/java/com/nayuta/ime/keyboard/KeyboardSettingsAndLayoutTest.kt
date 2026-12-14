package com.nayuta.ime.keyboard

import com.nayuta.ime.NayutaSettings
import org.junit.Assert.assertEquals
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
        // 下フリックは Gboard と同じく波ダッシュ 〜（U+301C）を出す（issue #36）
        assertEquals("〜", waKey.output(FlickDirection.DOWN))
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

    @Test
    fun twelveKeyPalettesUseUniformKeyWeightsAndHeightScale() {
        val kana = KeyboardLayouts.forMode(KeyboardMode.KANA)
        val number = KeyboardLayouts.forMode(KeyboardMode.NUMBER)
        val alpha12 = KeyboardLayouts.alphabet(use12Key = true)

        assertEquals(kana.heightScale, number.heightScale, 1e-4f)
        assertEquals(kana.heightScale, alpha12.heightScale, 1e-4f)
        assertEquals(kana.rows.size, number.rows.size)
        assertEquals(kana.rows.size, alpha12.rows.size)

        for (r in kana.rows.indices) {
            val kanaWeights = kana.rows[r].keys.map { it.widthWeight }
            val numberWeights = number.rows[r].keys.map { it.widthWeight }
            val alphaWeights = alpha12.rows[r].keys.map { it.widthWeight }
            assertEquals("row $r number weights", kanaWeights, numberWeights)
            assertEquals("row $r alpha12 weights", kanaWeights, alphaWeights)
        }
    }
}
