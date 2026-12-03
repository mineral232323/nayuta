package com.nayuta.ime.converter.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [Dictionary] の `.ndict` 読み出しの単体テスト。
 *
 * 本物のアセットは APK にしか無いので、[Dictionary.packForTest] で
 * `train/export_dict.py` と同じレイアウトを組み立てて検証する。
 */
class DictionaryTest {

    /** 1 読みあたりの表記数を変えた最小辞書を作る。 */
    private fun build(countsPerReading: List<Int>): Dictionary {
        val readings = ArrayList<String>(countsPerReading.size)
        val starts = ArrayList<Int>(countsPerReading.size)
        val counts = ArrayList<Int>(countsPerReading.size)
        val surfaces = ArrayList<String>()
        val costs = ArrayList<Int>()
        var acc = 0
        for ((i, c) in countsPerReading.withIndex()) {
            readings.add("よみ$i")
            starts.add(acc)
            counts.add(c)
            for (k in 0 until c) {
                surfaces.add("表記${i}_$k")
                // 偶数は正、奇数は小さい負値（i16 の範囲内）も往復できることを見る
                costs.add(if (k % 2 == 0) 1000 + (k % 1000) else -(k % 100))
            }
            acc += c
        }
        return Dictionary.packForTest(readings, surfaces, costs, starts, counts)
    }

    @Test
    fun `surfaceCountOf は u16 として読む`() {
        // 32768 件以上を持つ読みは、符号付き getShort だと負になる。
        // `train/export_dict.py` は `<H` で書いているので unsigned で読むのが正しい。
        val big = 40000
        val d = build(listOf(big, 3))

        assertEquals(big, d.surfaceCountOf(0))
        assertEquals(3, d.surfaceCountOf(1))
        assertEquals(2, d.readingCount)
        assertEquals(big + 3, d.entryTotal)
    }

    @Test
    fun `境界値 32768 でも件数が正しい`() {
        val d = build(listOf(32768))
        assertEquals(32768, d.surfaceCountOf(0))
        assertTrue("u16 読み込みが符号付きになっている", d.surfaceCountOf(0) > 0)
    }

    @Test
    fun `u16 の最大値まで読める`() {
        // 65535 件は u16 の上限。getShort だと -1 になる。
        val d = build(listOf(65535))
        assertEquals(65535, d.surfaceCountOf(0))
    }

    @Test
    fun `costOf は符号付き i16 として読む`() {
        val d = build(listOf(4))
        // k=0 -> 1000, k=1 -> -1, k=2 -> 1002, k=3 -> -3
        assertEquals(1000, d.costOf(0, 0))
        assertEquals(-1, d.costOf(0, 1))
        assertEquals(1002, d.costOf(0, 2))
        assertEquals(-3, d.costOf(0, 3))
    }

    @Test
    fun `surfaceOf は表記を正しく引く`() {
        val d = build(listOf(3, 2))
        assertEquals("表記0_0", d.surfaceOf(0, 0))
        assertEquals("表記0_2", d.surfaceOf(0, 2))
        assertEquals("表記1_1", d.surfaceOf(1, 1))
    }

    @Test
    fun `indexOfReading は二分探索で見つける`() {
        val d = build(listOf(1, 1, 1))
        assertEquals(0, d.indexOfReading("よみ0", 0, 3))
        assertEquals(1, d.indexOfReading("よみ1", 0, 3))
        assertEquals(2, d.indexOfReading("よみ2", 0, 3))
        assertEquals(-1, d.indexOfReading("よみ9", 0, 3))
        // 範囲指定（文中の一部を引く）
        assertEquals(1, d.indexOfReading("xxよみ1yy", 2, 5))
    }

    @Test
    fun `maxReadingLength は詰めた読みの最大長`() {
        val d = build(listOf(1))
        assertEquals("よみ0".length, d.maxReadingLength)
    }
}
