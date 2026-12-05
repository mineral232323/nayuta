package com.nayuta.ime.onboarding

import android.app.Activity
import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import com.google.android.material.button.MaterialButton
import com.nayuta.ime.NayutaSettings
import com.nayuta.ime.SettingsActivity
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
import org.robolectric.annotation.Config

/**
 * チュートリアル画面（[OnboardingActivity]）と、設定画面からの転送の検証。
 *
 * 実機のキーボード設定を触らずに「次へ / 戻る / スキップ / 完了」で
 * 状態と遷移先インテントが期待どおりになることを確認する。
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class OnboardingActivityTest {

    @Before
    fun setUp() {
        // SharedPreferences はプロセス内で使い回されるので、各テストの前提を明示する。
        NayutaSettings.init(RuntimeEnvironment.getApplication())
        NayutaSettings.onboardingCompleted = false
    }

    // ------------------------------------------------------------------
    // 起動直後
    // ------------------------------------------------------------------

    @Test
    fun startsAtWelcomeStep() {
        val activity = launch()
        assertEquals(OnboardingStep.WELCOME, activity.currentStepForTest())
        // 最初のステップでは「戻る」を出さない。
        assertNull(findButtonOrNull(activity, "戻る"))
        assertNotNull(findButton(activity, "はじめる"))
        assertNotNull(findButton(activity, "スキップ"))
    }

    // ------------------------------------------------------------------
    // 前進 / 後退
    // ------------------------------------------------------------------

    @Test
    fun walksForwardAndBackward() {
        val activity = launch()
        findButton(activity, "はじめる").performClick()
        assertEquals(OnboardingStep.ENABLE_IME, activity.currentStepForTest())

        findButton(activity, "次へ").performClick()
        assertEquals(OnboardingStep.SELECT_IME, activity.currentStepForTest())

        findButton(activity, "戻る").performClick()
        assertEquals(OnboardingStep.ENABLE_IME, activity.currentStepForTest())

        findButton(activity, "次へ").performClick()
        findButton(activity, "次へ").performClick()
        assertEquals(OnboardingStep.TRY_IT, activity.currentStepForTest())
        // 最終ステップではスキップを出さない。
        assertNull(findButtonOrNull(activity, "スキップ"))
        assertNotNull(findButton(activity, "Nayuta を使い始める"))
    }

    @Test
    fun completesAfterWalkingThroughAllSteps() {
        val activity = launch(replay = false)
        findButton(activity, "はじめる").performClick()
        findButton(activity, "次へ").performClick()
        findButton(activity, "次へ").performClick()
        findButton(activity, "Nayuta を使い始める").performClick()

        assertTrue(NayutaSettings.onboardingCompleted)
        assertTrue(activity.isFinishing)

        // 設定画面へは「チュートリアルから戻った」印を付けて渡す（転送ループ防止）。
        val started = shadowOf(activity).nextStartedActivity
        assertNotNull(started)
        assertEquals(SettingsActivity::class.java.name, started!!.component?.className)
        assertTrue(started.getBooleanExtra(OnboardingActivity.EXTRA_FROM_ONBOARDING, false))
    }

    @Test
    fun backKeyReturnsToPreviousStep() {
        val activity = launch()
        findButton(activity, "はじめる").performClick()
        assertEquals(OnboardingStep.ENABLE_IME, activity.currentStepForTest())

        activity.onBackPressedDispatcher.onBackPressed()
        assertEquals(OnboardingStep.WELCOME, activity.currentStepForTest())
    }

    // ------------------------------------------------------------------
    // スキップ / リプレイ
    // ------------------------------------------------------------------

    @Test
    fun skipMarksCompletedAndOpensSettings() {
        val activity = launch(replay = false)
        findButton(activity, "スキップ").performClick()

        assertTrue(NayutaSettings.onboardingCompleted)
        assertTrue(activity.isFinishing)
        val started = shadowOf(activity).nextStartedActivity
        assertNotNull(started)
        assertEquals(SettingsActivity::class.java.name, started!!.component?.className)
    }

    @Test
    fun replayFinishesWithoutRelaunchingSettings() {
        NayutaSettings.onboardingCompleted = true
        val activity = launch(replay = true)

        // リプレイでも各ステップは通常どおり操作できる。
        findButton(activity, "はじめる").performClick()
        findButton(activity, "次へ").performClick()
        findButton(activity, "次へ").performClick()
        findButton(activity, "Nayuta を使い始める").performClick()

        assertTrue(activity.isFinishing)
        // 設定画面はすでに背後にいるので起動し直さない。
        assertNull(shadowOf(activity).nextStartedActivity)
        // 完了フラグは true のまま維持される。
        assertTrue(NayutaSettings.onboardingCompleted)
    }

    // ------------------------------------------------------------------
    // 画面回転
    // ------------------------------------------------------------------

    @Test
    fun keepsStepAcrossRecreation() {
        val intent = OnboardingActivity.createIntent(RuntimeEnvironment.getApplication(), false)
        val controller = Robolectric.buildActivity(OnboardingActivity::class.java, intent)
            .setup()
        val before = controller.get()
        findButton(before, "はじめる").performClick()
        findButton(before, "次へ").performClick()
        assertEquals(OnboardingStep.SELECT_IME, before.currentStepForTest())

        // 画面回転と同じ経路（onSaveInstanceState → 再生成）を通す。
        val state = Bundle()
        controller.saveInstanceState(state).pause().stop().destroy()

        val recreated = Robolectric.buildActivity(OnboardingActivity::class.java, intent)
            .create(state)
            .start()
            .resume()
            .get()
        assertEquals(OnboardingStep.SELECT_IME, recreated.currentStepForTest())
    }

    // ------------------------------------------------------------------
    // 設定画面からの転送
    // ------------------------------------------------------------------

    @Test
    fun settingsRedirectsToOnboardingOnFirstRun() {
        NayutaSettings.onboardingCompleted = false
        val activity = Robolectric.buildActivity(SettingsActivity::class.java).create().get()

        val started = shadowOf(activity).nextStartedActivity
        assertNotNull(started)
        assertEquals(OnboardingActivity::class.java.name, started!!.component?.className)
        assertFalse(started.getBooleanExtra(OnboardingActivity.EXTRA_REPLAY, false))
        assertTrue(activity.isFinishing)
    }

    @Test
    fun settingsStaysWhenOnboardingAlreadyCompleted() {
        NayutaSettings.onboardingCompleted = true
        val activity = Robolectric.buildActivity(SettingsActivity::class.java).create().get()

        assertNull(shadowOf(activity).nextStartedActivity)
        assertFalse(activity.isFinishing)
    }

    @Test
    fun settingsStaysWhenOpenedFromUpdateNotification() {
        NayutaSettings.onboardingCompleted = false
        val intent = android.content.Intent(
            RuntimeEnvironment.getApplication(),
            SettingsActivity::class.java,
        ).putExtra(com.nayuta.ime.update.UpdateNotifier.EXTRA_OPEN_UPDATE, true)
        val activity = Robolectric.buildActivity(SettingsActivity::class.java, intent)
            .create()
            .get()

        assertNull(shadowOf(activity).nextStartedActivity)
        assertFalse(activity.isFinishing)
    }

    // ------------------------------------------------------------------
    // ヘルパー
    // ------------------------------------------------------------------

    private fun launch(replay: Boolean = false): OnboardingActivity =
        Robolectric.buildActivity(
            OnboardingActivity::class.java,
            OnboardingActivity.createIntent(RuntimeEnvironment.getApplication(), replay),
        ).setup().get()

    /** 表示中のボタンを文言で探す（画面はコードで組むので id を持たない）。 */
    private fun findButton(activity: Activity, text: String): MaterialButton =
        findButtonOrNull(activity, text)
            ?: throw AssertionError("ボタン「$text」が見つかりません")

    private fun findButtonOrNull(activity: Activity, text: String): MaterialButton? =
        findViewByText(activity.window.decorView, text) as? MaterialButton

    /** 画面に出ている（VISIBLE の）View だけを対象にする。 */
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
}
