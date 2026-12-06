package com.nayuta.ime.onboarding

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * チュートリアルの純ロジック（ステップ遷移・起動判定・IME 設定文字列のパース）。
 * Android に依存しないので Robolectric 無しで動く。
 */
class OnboardingLogicTest {

    private val pkg = "com.nayuta.ime"

    // ---- ステップ遷移 ----

    @Test
    fun stepsAreFourAndOrderedAsDesigned() {
        assertEquals(4, OnboardingLogic.STEP_COUNT)
        assertEquals(
            listOf(
                OnboardingStep.WELCOME,
                OnboardingStep.ENABLE_IME,
                OnboardingStep.SELECT_IME,
                OnboardingStep.TRY_IT,
            ),
            OnboardingStep.entries.toList(),
        )
    }

    @Test
    fun stepIndexIsZeroBased() {
        assertEquals(0, OnboardingLogic.stepIndex(OnboardingStep.WELCOME))
        assertEquals(1, OnboardingLogic.stepIndex(OnboardingStep.ENABLE_IME))
        assertEquals(2, OnboardingLogic.stepIndex(OnboardingStep.SELECT_IME))
        assertEquals(3, OnboardingLogic.stepIndex(OnboardingStep.TRY_IT))
    }

    @Test
    fun nextStepWalksForwardAndStopsAtTheEnd() {
        assertEquals(
            OnboardingStep.ENABLE_IME,
            OnboardingLogic.nextStep(OnboardingStep.WELCOME),
        )
        assertEquals(
            OnboardingStep.SELECT_IME,
            OnboardingLogic.nextStep(OnboardingStep.ENABLE_IME),
        )
        assertEquals(
            OnboardingStep.TRY_IT,
            OnboardingLogic.nextStep(OnboardingStep.SELECT_IME),
        )
        assertNull(OnboardingLogic.nextStep(OnboardingStep.TRY_IT))
    }

    @Test
    fun previousStepWalksBackwardAndStopsAtTheStart() {
        assertNull(OnboardingLogic.previousStep(OnboardingStep.WELCOME))
        assertEquals(
            OnboardingStep.WELCOME,
            OnboardingLogic.previousStep(OnboardingStep.ENABLE_IME),
        )
        assertEquals(
            OnboardingStep.ENABLE_IME,
            OnboardingLogic.previousStep(OnboardingStep.SELECT_IME),
        )
        assertEquals(
            OnboardingStep.SELECT_IME,
            OnboardingLogic.previousStep(OnboardingStep.TRY_IT),
        )
    }

    @Test
    fun nextAndPreviousAreInverseInTheMiddle() {
        for (step in OnboardingStep.entries) {
            val next = OnboardingLogic.nextStep(step)
            if (next != null) {
                assertEquals(step, OnboardingLogic.previousStep(next))
            }
        }
    }

    @Test
    fun stepAtClampsOutOfRangeIndexes() {
        assertEquals(OnboardingStep.WELCOME, OnboardingLogic.stepAt(0))
        assertEquals(OnboardingStep.TRY_IT, OnboardingLogic.stepAt(3))
        // 範囲外（破損した保存値）は先頭へ丸める。
        assertEquals(OnboardingStep.WELCOME, OnboardingLogic.stepAt(-1))
        assertEquals(OnboardingStep.WELCOME, OnboardingLogic.stepAt(99))
    }

    // ---- 起動判定 ----

    @Test
    fun launchesOnlyOnFirstRun() {
        assertTrue(
            OnboardingLogic.shouldLaunchOnboarding(
                completed = false,
                isUpdateNotificationIntent = false,
                fromOnboarding = false,
            ),
        )
    }

    @Test
    fun doesNotLaunchWhenAlreadyCompleted() {
        assertFalse(
            OnboardingLogic.shouldLaunchOnboarding(
                completed = true,
                isUpdateNotificationIntent = false,
                fromOnboarding = false,
            ),
        )
    }

    @Test
    fun doesNotLaunchFromUpdateNotification() {
        assertFalse(
            OnboardingLogic.shouldLaunchOnboarding(
                completed = false,
                isUpdateNotificationIntent = true,
                fromOnboarding = false,
            ),
        )
    }

    @Test
    fun doesNotLaunchWhenComingBackFromOnboarding() {
        assertFalse(
            OnboardingLogic.shouldLaunchOnboarding(
                completed = false,
                isUpdateNotificationIntent = false,
                fromOnboarding = true,
            ),
        )
    }

    @Test
    fun doesNotLaunchWhenEveryConditionIsSet() {
        assertFalse(
            OnboardingLogic.shouldLaunchOnboarding(
                completed = true,
                isUpdateNotificationIntent = true,
                fromOnboarding = true,
            ),
        )
    }

    // ---- IME 有効化の判定 ----

    @Test
    fun detectsShortFormComponent() {
        assertTrue(
            OnboardingLogic.isNayutaEnabledInList(
                "$pkg/.NayutaImeService",
                pkg,
            ),
        )
    }

    @Test
    fun detectsFullyQualifiedComponent() {
        assertTrue(
            OnboardingLogic.isNayutaEnabledInList(
                "$pkg/$pkg.NayutaImeService",
                pkg,
            ),
        )
    }

    @Test
    fun detectsNayutaAmongOtherInputMethods() {
        val enabled = "com.google.android.inputmethod.latin/" +
            "com.google.android.inputmethod.latin.LatinIME" +
            ":$pkg/.NayutaImeService" +
            ":com.other.ime/.OtherImeService"
        assertTrue(OnboardingLogic.isNayutaEnabledInList(enabled, pkg))
    }

    @Test
    fun ignoresOtherInputMethodsOnly() {
        val enabled = "com.google.android.inputmethod.latin/" +
            "com.google.android.inputmethod.latin.LatinIME" +
            ":com.other.ime/com.other.ime.OtherImeService"
        assertFalse(OnboardingLogic.isNayutaEnabledInList(enabled, pkg))
    }

    @Test
    fun ignoresNayutaServiceInOtherPackage() {
        // パッケージが違えば同じクラス名でも Nayuta とはみなさない。
        assertFalse(
            OnboardingLogic.isNayutaEnabledInList(
                "com.other.ime/.NayutaImeService",
                pkg,
            ),
        )
    }

    @Test
    fun returnsFalseForNullAndBlankEnabledList() {
        assertFalse(OnboardingLogic.isNayutaEnabledInList(null, pkg))
        assertFalse(OnboardingLogic.isNayutaEnabledInList("", pkg))
        assertFalse(OnboardingLogic.isNayutaEnabledInList("   ", pkg))
        // 空要素が混ざっていても落ちない。
        assertFalse(OnboardingLogic.isNayutaEnabledInList("::$pkg/.Other:", pkg))
    }

    // ---- 既定 IME の判定 ----

    @Test
    fun detectsShortFormDefault() {
        assertTrue(OnboardingLogic.isNayutaSelectedAsDefault("$pkg/.NayutaImeService", pkg))
    }

    @Test
    fun detectsFullyQualifiedDefault() {
        assertTrue(OnboardingLogic.isNayutaSelectedAsDefault("$pkg/$pkg.NayutaImeService", pkg))
    }

    @Test
    fun ignoresOtherDefaultInputMethod() {
        assertFalse(
            OnboardingLogic.isNayutaSelectedAsDefault(
                "com.google.android.inputmethod.latin/" +
                    "com.google.android.inputmethod.latin.LatinIME",
                pkg,
            ),
        )
    }

    @Test
    fun returnsFalseForNullOrBlankDefault() {
        assertFalse(OnboardingLogic.isNayutaSelectedAsDefault(null, pkg))
        assertFalse(OnboardingLogic.isNayutaSelectedAsDefault("", pkg))
        assertFalse(OnboardingLogic.isNayutaSelectedAsDefault("  ", pkg))
    }

    @Test
    fun toleratesSurroundingWhitespace() {
        assertTrue(
            OnboardingLogic.isNayutaSelectedAsDefault("  $pkg/.NayutaImeService  ", pkg),
        )
        assertTrue(
            OnboardingLogic.isNayutaEnabledInList(
                " com.google.android.inputmethod.latin/.LatinIME : $pkg/.NayutaImeService ",
                pkg,
            ),
        )
    }
}
