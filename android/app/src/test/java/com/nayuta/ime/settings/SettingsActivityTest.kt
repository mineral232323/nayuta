package com.nayuta.ime.settings

import android.content.DialogInterface
import android.content.Intent
import android.os.Bundle
import android.os.Looper
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.nayuta.ime.converter.dict.UserDictionary
import com.nayuta.ime.converter.dict.UserPos
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.SettingsActivity
import com.nayuta.ime.update.UpdateNotifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.shadows.ShadowDialog
import org.robolectric.annotation.Config

/**
 * 2 階層になった設定画面（[SettingsActivity]）の遷移・復元の検証。
 *
 * 画面はコードで組み立てていて id を持たないため、表示中の View を文言で探して確かめる。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class SettingsActivityTest {

    @Before
    fun setUp() {
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        // チュートリアルへの転送を避け、設定画面そのものを検証する。
        NayutaSettings.onboardingCompleted = true
    }

    // ------------------------------------------------------------------
    // トップ画面
    // ------------------------------------------------------------------

    @Test
    fun homeShowsAllSixCategories() {
        val activity = launch()

        assertEquals(SettingsScreen.HOME, activity.currentScreenForTest())
        assertEquals("Nayuta 設定", toolbarTitle(activity))

        for (screen in SUB_SCREENS) {
            assertNotNull(
                "カテゴリ「${SettingsNavigation.titleOf(screen)}」が見つかりません",
                findTextView(activity, SettingsNavigation.titleOf(screen)),
            )
        }
    }

    @Test
    fun homeShowsCategorySummaries() {
        val activity = launch()

        // サマリは現在値から作られるので、既定値の文言が出ていること。
        assertNotNull(findAnyText(activity, "ライブ変換"))
        assertNotNull(findAnyText(activity, "高さ "))
        assertNotNull(findAnyText(activity, "予測候補"))
        assertNotNull(findAnyText(activity, "ユーザー辞書"))
        assertNotNull(findAnyText(activity, "テスト入力 ・ チュートリアル"))
    }

    @Test
    fun updateBannerHiddenWhenNoUpdate() {
        val activity = launch()

        // 既定（Idle）ではバナーを出さない。
        assertNull(findTextView(activity, "ダウンロード中…"))
        assertNull(findTextView(activity, "インストールの準備ができました"))
    }

    // ------------------------------------------------------------------
    // サブ画面への遷移とツールバー・戻る
    // ------------------------------------------------------------------

    @Test
    fun everySubScreenOpensAndReturnsToHome() {
        val activity = launch()

        for (screen in SUB_SCREENS) {
            activity.openScreenForTest(screen)
            assertEquals(screen, activity.currentScreenForTest())
            assertEquals(SettingsNavigation.titleOf(screen), toolbarTitle(activity))

            activity.onBackPressedDispatcher.onBackPressed()
            assertEquals(
                "戻る操作でトップへ戻りませんでした（${SettingsNavigation.titleOf(screen)}）",
                SettingsScreen.HOME,
                activity.currentScreenForTest(),
            )
            assertEquals("Nayuta 設定", toolbarTitle(activity))
        }
    }

    @Test
    fun subScreensShowTheirOwnSettings() {
        val activity = launch()

        activity.openScreenForTest(SettingsScreen.KEYBOARD)
        assertNotNull(findTextView(activity, "キーの高さ"))
        assertNotNull(findTextView(activity, "振動フィードバック"))
        assertNotNull(findTextView(activity, "外観"))

        activity.openScreenForTest(SettingsScreen.DATA)
        assertNotNull(findTextView(activity, "ユーザー辞書をエクスポート"))
        assertNotNull(findTextView(activity, "ユーザー辞書をすべて削除"))
        assertNotNull(findTextView(activity, "学習した重みをリセット"))

        activity.openScreenForTest(SettingsScreen.ABOUT)
        assertNotNull(findTextView(activity, "テスト入力画面を開く"))
        assertNotNull(findTextView(activity, "初回チュートリアルをもう一度見る"))
    }

    @Test
    fun deletingUserDictionaryAsksBeforeClearing() {
        val app = RuntimeEnvironment.getApplication()
        val dictionary = UserDictionary.get(app)
        dictionary.clear()
        dictionary.add("てすと", "テスト")

        val activity = launch()
        activity.openScreenForTest(SettingsScreen.DATA)
        assertNotNull(findTextView(activity, "登録数: 1 語"))

        findButton(activity, "ユーザー辞書をすべて削除").performClick()
        // 確認ダイアログが出ている間は消さない。
        assertEquals(1, dictionary.size)

        val dialog = ShadowDialog.getLatestDialog() as? AlertDialog
        assertNotNull(dialog)
        assertTrue(dialog!!.isShowing)
        dialog.getButton(DialogInterface.BUTTON_POSITIVE).performClick()
        // ダイアログのボタンは Handler 経由で呼ばれるので、メインルーパーを進める。
        shadowOf(Looper.getMainLooper()).idle()

        assertEquals(0, dictionary.size)
        assertNotNull(findTextView(activity, "登録数: 0 語"))
    }

    @Test
    fun userDictionaryEditorCyclesPosAndDeletesOneEntry() {
        val app = RuntimeEnvironment.getApplication()
        val dictionary = UserDictionary.get(app)
        dictionary.clear()
        dictionary.add("さくら", "佐倉", UserPos.PLACE)

        val activity = launch()
        activity.openScreenForTest(SettingsScreen.DATA)
        assertNotNull(findTextView(activity, "訂正した語を自動で辞書に登録"))
        assertNotNull(findTextView(activity, "登録した語を候補の先頭に固定"))

        findButton(activity, "登録した語を一覧・編集").performClick()
        shadowOf(Looper.getMainLooper()).idle()
        val dialog = ShadowDialog.getLatestDialog() as? AlertDialog
        assertNotNull(dialog)
        assertTrue(dialog!!.isShowing)
        val root = dialog.window!!.decorView
        assertNotNull(findViewByText(root, "さくら → 佐倉"))

        // 品詞ボタンは押すたびに次の品詞へ進む（地名 → 名詞）
        (findViewByText(root, "地名") as MaterialButton).performClick()
        assertEquals(UserPos.NOUN, dictionary.entriesWithPos("さくら").single().pos)
        assertNotNull(findViewByText(root, "名詞"))

        // 1 件だけ削除でき、全削除せずに済む
        (findViewByText(root, "削除") as MaterialButton).performClick()
        shadowOf(Looper.getMainLooper()).idle()
        assertEquals(0, dictionary.size)
        assertNull(findViewByText(root, "さくら → 佐倉"))
        assertNotNull(findTextView(activity, "登録数: 0 語"))
    }

    // ------------------------------------------------------------------
    // 画面回転
    // ------------------------------------------------------------------

    @Test
    fun keepsScreenAcrossRecreation() {
        val controller = Robolectric.buildActivity(SettingsActivity::class.java).create()
        val before = controller.get()
        before.openScreenForTest(SettingsScreen.ALPHABET)
        assertEquals(SettingsScreen.ALPHABET, before.currentScreenForTest())

        val state = Bundle()
        controller.saveInstanceState(state).destroy()

        val recreated = Robolectric.buildActivity(SettingsActivity::class.java)
            .create(state)
            .get()
        assertEquals(SettingsScreen.ALPHABET, recreated.currentScreenForTest())
        assertEquals(
            SettingsNavigation.titleOf(SettingsScreen.ALPHABET),
            toolbarTitle(recreated),
        )
    }

    // ------------------------------------------------------------------
    // アップデート画面
    // ------------------------------------------------------------------

    @Test
    fun updateScreenOffersReleasesPageInsteadOfInAppInstall() {
        val activity = launch()
        activity.openScreenForTest(SettingsScreen.UPDATE)

        assertEquals(SettingsScreen.UPDATE, activity.currentScreenForTest())
        assertEquals("アップデート", toolbarTitle(activity))
        // 更新版はブラウザで入手する。アプリ内でのダウンロード・インストールは行わない。
        findButton(activity, "GitHub Releases を開く")
        findButton(activity, "アップデートを確認")
        assertNull(findAnyText(activity, "インストール画面を開く"))
        assertNull(findAnyText(activity, "提供元不明のアプリ"))
        // 新バージョンの通知は残す（自動確認のオン・オフも設定画面から）。
        assertNotNull(findTextView(activity, "アップデートを自動確認して通知"))
    }

    @Test
    fun updateNotificationOpensUpdateScreen() {
        // 初回チュートリアル未完了でも、通知タップなら設定画面を開く。
        NayutaSettings.onboardingCompleted = false
        val intent = Intent(RuntimeEnvironment.getApplication(), SettingsActivity::class.java)
            .putExtra(UpdateNotifier.EXTRA_OPEN_UPDATE, true)

        val activity = Robolectric.buildActivity(SettingsActivity::class.java, intent)
            .create()
            .get()

        assertEquals(SettingsScreen.UPDATE, activity.currentScreenForTest())
        assertEquals("アップデート", toolbarTitle(activity))
        assertNull(shadowOf(activity).nextStartedActivity)
        assertFalse(activity.isFinishing)
    }

    // ------------------------------------------------------------------
    // ヘルパー
    // ------------------------------------------------------------------

    /**
     * 設定画面を起動する。
     *
     * 戻るコールバックは ON_START で登録されるため、`create()` だけでは
     * 戻る操作を検証できない。`start()` まで進めてから返す。
     */
    private fun launch(): SettingsActivity =
        Robolectric.buildActivity(SettingsActivity::class.java).create().start().get()

    /** 表示中のツールバーのタイトル。 */
    private fun toolbarTitle(activity: SettingsActivity): String? =
        findToolbar(activity.window.decorView)?.title?.toString()

    private fun findToolbar(root: View): MaterialToolbar? {
        if (root is MaterialToolbar) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findToolbar(root.getChildAt(i))
                if (found != null) return found
            }
        }
        return null
    }

    /** 表示中のボタンを文言で探す。 */
    private fun findButton(activity: SettingsActivity, text: String): MaterialButton =
        findViewByText(activity.window.decorView, text) as? MaterialButton
            ?: throw AssertionError("ボタン「$text」が見つかりません")

    /** 画面に出ている（VISIBLE の）TextView を文言で探す。 */
    private fun findTextView(activity: SettingsActivity, text: String): TextView? =
        findViewByText(activity.window.decorView, text) as? TextView

    private fun findViewByText(root: View, text: String): View? {
        if (root.visibility != View.VISIBLE) return null
        if (root is TextView && root.text?.toString() == text) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findViewByText(root.getChildAt(i), text)
                if (found != null) return found
            }
        }
        return null
    }

    /** 文言の部分一致で探す（サマリのように長い文字列向け）。 */
    private fun findAnyText(activity: SettingsActivity, contains: String): TextView? =
        findViewContaining(activity.window.decorView, contains)

    private fun findViewContaining(root: View, contains: String): TextView? {
        if (root.visibility != View.VISIBLE) return null
        if (root is TextView && root.text?.contains(contains) == true) return root
        if (root is ViewGroup) {
            for (i in 0 until root.childCount) {
                val found = findViewContaining(root.getChildAt(i), contains)
                if (found != null) return found
            }
        }
        return null
    }

    private companion object {
        /** トップ画面から開ける 6 カテゴリ。 */
        val SUB_SCREENS = listOf(
            SettingsScreen.CONVERSION,
            SettingsScreen.KEYBOARD,
            SettingsScreen.ALPHABET,
            SettingsScreen.DATA,
            SettingsScreen.UPDATE,
            SettingsScreen.ABOUT,
        )
    }
}
