package com.nayuta.ime.keyboard

import android.view.View
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * 候補バー（[CandidateView]）の表示状態を検証する。
 *
 * かな入力では候補バーの表示判定を [CandidateView.hasItems] に一本化しているので、
 * 「空にしたら隠す」「候補があれば出す」がここで崩れないようにする。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CandidateViewTest {

    private lateinit var view: CandidateView

    @Before
    fun setUp() {
        KeyboardColors.setDark(false)
        view = CandidateView(RuntimeEnvironment.getApplication())
    }

    @Test
    fun `候補を入れると項目を持ち 空にすると持たなくなる`() {
        assertFalse("初期状態は候補なし", view.hasItems)
        assertEquals(View.GONE, view.visibility)

        view.submit(listOf("今日", "京"), 0)
        assertTrue("候補があれば出す", view.hasItems)
        assertEquals(View.VISIBLE, view.visibility)

        // ライブ変換で候補が返らないときは空で上書きされる（帯ごと畳む判定に使う）
        view.clear()
        assertFalse("空にしたら持たない", view.hasItems)
        assertEquals(View.GONE, view.visibility)
    }

    @Test
    fun `空の候補を渡しても項目を持たない`() {
        view.submit(emptyList(), -1)
        assertFalse(view.hasItems)
        assertEquals(View.GONE, view.visibility)
    }
}
