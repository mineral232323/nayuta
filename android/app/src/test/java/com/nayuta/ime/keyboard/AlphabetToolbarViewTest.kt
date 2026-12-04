package com.nayuta.ime.keyboard

import android.util.TypedValue
import android.view.View
import android.view.ViewGroup
import android.widget.HorizontalScrollView
import android.widget.TextView
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * 英字クイックツールバーの表示内容と押下時のコールバックを検証する。
 *
 * 実機なしで View を組み立てられるよう Robolectric を使う。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AlphabetToolbarViewTest {

    private lateinit var toolbar: AlphabetToolbarView

    @Before
    fun setUp() {
        KeyboardColors.setDark(false)
        toolbar = AlphabetToolbarView(RuntimeEnvironment.getApplication())
        toolbar.onInsertText = null
        toolbar.onCursorMove = null
        layout()
    }

    @After
    fun tearDown() {
        KeyboardColors.setDark(false)
    }

    /** 親から高さ 48dp を指定される前提なので、実際にレイアウトして例外が出ないことも見る。 */
    private fun layout() {
        val width = dp(360f)
        val height = dp(48f)
        toolbar.measure(
            View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY),
        )
        toolbar.layout(0, 0, width, height)
    }

    private fun dp(value: Float): Int = TypedValue.applyDimension(
        TypedValue.COMPLEX_UNIT_DIP,
        value,
        toolbar.resources.displayMetrics,
    ).toInt()

    @Test
    fun `テキスト欄では汎用記号のチップが並ぶ`() {
        toolbar.setFieldKind(EditorFieldKind.TEXT)
        val chips = toolbar.currentChips()
        assertTrue(chips.containsAll(listOf("_", "-", "/", "@")))
    }

    @Test
    fun `メール欄ではドメイン補完のチップが並ぶ`() {
        toolbar.setFieldKind(EditorFieldKind.EMAIL)
        val chips = toolbar.currentChips()
        assertTrue(chips.containsAll(listOf("@", ".com", ".jp")))
    }

    @Test
    fun `URL 欄ではスキーム補完のチップが並ぶ`() {
        toolbar.setFieldKind(EditorFieldKind.URI)
        val chips = toolbar.currentChips()
        assertTrue(chips.containsAll(listOf("https://", "/", ".com")))
    }

    @Test
    fun `パスワード欄と数値欄はテキスト欄と同じチップ`() {
        toolbar.setFieldKind(EditorFieldKind.TEXT)
        val textChips = toolbar.currentChips()
        toolbar.setFieldKind(EditorFieldKind.PASSWORD)
        assertEquals(textChips, toolbar.currentChips())
        toolbar.setFieldKind(EditorFieldKind.NUMBER)
        assertEquals(textChips, toolbar.currentChips())
    }

    @Test
    fun `チップをタップすると onInsertText が呼ばれる`() {
        toolbar.setFieldKind(EditorFieldKind.EMAIL)
        var inserted: String? = null
        toolbar.onInsertText = { inserted = it }

        findTextView(".com").performClick()

        assertEquals(".com", inserted)
    }

    @Test
    fun `カーソルボタンをタップすると onCursorMove が左右を渡す`() {
        var direction: FlickDirection? = null
        toolbar.onCursorMove = { direction = it }

        findTextView("◀").performClick()
        assertEquals(FlickDirection.LEFT, direction)

        findTextView("▶").performClick()
        assertEquals(FlickDirection.RIGHT, direction)
    }

    @Test
    fun `表示中のチップはすべて横スクロール領域に横並びで置かれる`() {
        toolbar.setFieldKind(EditorFieldKind.URI)
        layout()

        assertEquals(toolbar.currentChips().size, chipViews().size)

        // 左端がカーソルボタン、右側がチップの横スクロール領域という並び
        assertEquals("◀", (toolbar.getChildAt(0) as TextView).text)
        assertEquals("▶", (toolbar.getChildAt(1) as TextView).text)
        val scroller = toolbar.getChildAt(toolbar.childCount - 1) as HorizontalScrollView
        val chipRow = scroller.getChildAt(0) as ViewGroup
        assertEquals(toolbar.currentChips().size, chipRow.childCount)

        // 高さ 48dp の帯に収まる
        assertTrue(chipViews().all { it.top >= 0 && it.bottom <= toolbar.height })
    }

    @Test
    fun `カーソルボタンの大きさはボタン自身に設定される`() {
        layout()

        val left = findTextView("◀")
        val right = findTextView("▶")
        assertEquals(dp(40f), left.layoutParams.width)
        assertEquals(dp(36f), left.layoutParams.height)
        assertEquals(dp(40f), right.layoutParams.width)
        assertEquals(dp(36f), right.layoutParams.height)
        // 実際にレイアウトされた幅も指定どおり（親の layoutParams を壊していない）
        assertEquals(dp(40f), left.width)
        assertEquals(dp(40f), right.width)

        // バー自身の layoutParams は親（サービス側）が決めるので、ここで設定しない
        assertNull(toolbar.layoutParams)
    }

    @Test
    fun `ライトとダークを切り替えても applyTheme が例外なく色を塗り直す`() {
        toolbar.setFieldKind(EditorFieldKind.TEXT)

        KeyboardColors.setDark(false)
        toolbar.applyTheme()
        val lightChips = toolbar.currentChips()
        assertEquals(KeyboardColors.keyText, findTextView("@").currentTextColor)

        KeyboardColors.setDark(true)
        toolbar.applyTheme()
        assertEquals(lightChips, toolbar.currentChips())
        assertEquals(KeyboardColors.keyText, findTextView("@").currentTextColor)
        assertEquals(KeyboardColors.keySubText, findTextView("◀").currentTextColor)
    }

    /** 表示中のチップ（カーソルボタン以外の [TextView]）を返す。 */
    private fun chipViews(): List<TextView> {
        val labels = toolbar.currentChips()
        return textViews(toolbar).filter { it.text.toString() in labels }
    }

    /** 表示中の [TextView] のうち、ラベルが [label] のものを返す。 */
    private fun findTextView(label: String): TextView =
        textViews(toolbar).first { it.text == label }

    private fun textViews(view: View): List<TextView> {
        val found = ArrayList<TextView>()
        if (view is TextView) found.add(view)
        if (view is ViewGroup) {
            for (i in 0 until view.childCount) found.addAll(textViews(view.getChildAt(i)))
        }
        return found
    }
}
