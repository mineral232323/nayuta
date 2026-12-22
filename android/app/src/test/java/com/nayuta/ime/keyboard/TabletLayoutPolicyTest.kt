package com.nayuta.ime.keyboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [TabletLayoutPolicy] の純粋レイアウト計算テスト。
 *
 * スマホ縦・タブレット縦・タブレット横・分割画面の境界で
 * フローティング座標クランプ・設定画面幅が崩れないことを検証する。
 */
class TabletLayoutPolicyTest {

    @Test
    fun `スマホとタブレットの判定が境界で正しく分かれる`() {
        assertFalse(TabletLayoutPolicy.isTablet(screenWidthDp = 392f, smallestScreenWidthDp = 392f))
        assertFalse(TabletLayoutPolicy.isWideWidth(392f))
        assertTrue(TabletLayoutPolicy.isTablet(screenWidthDp = 800f, smallestScreenWidthDp = 800f))
        assertTrue(TabletLayoutPolicy.isWideWidth(800f))
        assertTrue(TabletLayoutPolicy.isTablet(screenWidthDp = 1280f, smallestScreenWidthDp = 800f))
        assertTrue(TabletLayoutPolicy.isWideWidth(1280f))
        // 折りたたみ/タブレットの狭い分割画面: 端末はタブレットでも幅が狭ければ全幅表示
        assertTrue(TabletLayoutPolicy.isTablet(screenWidthDp = 420f, smallestScreenWidthDp = 640f))
        assertFalse(TabletLayoutPolicy.isWideWidth(420f))
    }

    @Test
    fun `フローティングの幅と高さ倍率は安全範囲へクランプされる`() {
        assertEquals(
            TabletLayoutPolicy.MIN_FLOATING_WIDTH_DP,
            TabletLayoutPolicy.clampFloatingWidthDp(100f, 1280f),
            1e-3f,
        )
        assertEquals(
            TabletLayoutPolicy.MAX_FLOATING_WIDTH_DP,
            TabletLayoutPolicy.clampFloatingWidthDp(999f, 1280f),
            1e-3f,
        )
        // 画面幅が狭いときは画面幅 - 左右余白までしか広がらない
        assertEquals(
            384f,
            TabletLayoutPolicy.clampFloatingWidthDp(600f, 400f),
            1e-3f,
        )
        assertEquals(
            TabletLayoutPolicy.MIN_FLOATING_HEIGHT_SCALE,
            TabletLayoutPolicy.clampFloatingHeightScale(0.2f),
            1e-3f,
        )
        assertEquals(
            TabletLayoutPolicy.MAX_FLOATING_HEIGHT_SCALE,
            TabletLayoutPolicy.clampFloatingHeightScale(2.5f),
            1e-3f,
        )
    }

    @Test
    fun `フローティング座標のクランプと正規化が往復一致する`() {
        val containerW = 2000
        val containerH = 1200
        val navBottom = 60
        val topSafe = 48
        val cardW = 760
        val cardH = 560
        val margin = 16

        // 画面外（左上はみ出し）は安全領域内へクランプされる
        val (clampedTopLeft, posTopLeft) = TabletLayoutPolicy.clampAndNormalize(
            leftPx = -500,
            topPx = -500,
            containerWidthPx = containerW,
            containerHeightPx = containerH,
            navBottomPx = navBottom,
            topSafePx = topSafe,
            cardWidthPx = cardW,
            cardHeightPx = cardH,
            marginPx = margin,
        )
        assertEquals(margin, clampedTopLeft.left)
        assertEquals(topSafe + margin, clampedTopLeft.top)
        assertEquals(0f, posTopLeft.xRatio, 1e-3f)
        assertEquals(1f, posTopLeft.bottomRatio, 1e-3f)

        // 画面外（右下はみ出し）はナビバー上の余白位置へクランプされる
        val (clampedBottomRight, posBottomRight) = TabletLayoutPolicy.clampAndNormalize(
            leftPx = 9999,
            topPx = 9999,
            containerWidthPx = containerW,
            containerHeightPx = containerH,
            navBottomPx = navBottom,
            topSafePx = topSafe,
            cardWidthPx = cardW,
            cardHeightPx = cardH,
            marginPx = margin,
        )
        assertEquals(containerW - cardW - margin, clampedBottomRight.left)
        assertEquals(containerH - navBottom - cardH - margin, clampedBottomRight.top)
        assertEquals(1f, posBottomRight.xRatio, 1e-3f)
        assertEquals(0f, posBottomRight.bottomRatio, 1e-3f)

        // 任意の正規化比率からの復元が一致する
        val targetPos = NormalizedFloatingPosition(xRatio = 0.25f, bottomRatio = 0.4f)
        val restored = TabletLayoutPolicy.computeFloatingRect(
            containerWidthPx = containerW,
            containerHeightPx = containerH,
            navBottomPx = navBottom,
            topSafePx = topSafe,
            cardWidthPx = cardW,
            cardHeightPx = cardH,
            marginPx = margin,
            position = targetPos,
        )
        val (_, roundTripped) = TabletLayoutPolicy.clampAndNormalize(
            leftPx = restored.left,
            topPx = restored.top,
            containerWidthPx = containerW,
            containerHeightPx = containerH,
            navBottomPx = navBottom,
            topSafePx = topSafe,
            cardWidthPx = cardW,
            cardHeightPx = cardH,
            marginPx = margin,
        )
        assertEquals(targetPos.xRatio, roundTripped.xRatio, 0.01f)
        assertEquals(targetPos.bottomRatio, roundTripped.bottomRatio, 0.01f)
    }

    @Test
    fun `設定画面の最大幅制約はタブレットでのみ効く`() {
        val density = 2.5f
        val phoneW = (400f * density).toInt()
        val tabletW = (1280f * density).toInt()
        assertEquals(phoneW, TabletLayoutPolicy.settingsContentWidthPx(phoneW, density))
        assertEquals(
            (TabletLayoutPolicy.SETTINGS_MAX_CONTENT_WIDTH_DP * density).toInt(),
            TabletLayoutPolicy.settingsContentWidthPx(tabletW, density),
        )
    }
}
