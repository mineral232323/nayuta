package com.nayuta.ime.onboarding

/**
 * 初回起動チュートリアルの純粋なロジック。
 *
 * Android のクラスを一切参照しないので、Robolectric 無しの JVM 単体テストで
 * ステップ遷移・起動判定・IME の設定文字列パースを検証できる。
 * Android API の取得は [ImeSetupChecker] が担当し、判定だけをここへ寄せる。
 */
object OnboardingLogic {

    /** IME サービスのクラス名（パッケージからの相対で扱う）。 */
    const val IME_SERVICE_SIMPLE_NAME = "NayutaImeService"

    /** チュートリアルのステップ数。 */
    val STEP_COUNT = OnboardingStep.entries.size

    /**
     * 現在のステップの次を返す。最終ステップなら null。
     */
    fun nextStep(current: OnboardingStep): OnboardingStep? =
        OnboardingStep.entries.getOrNull(stepIndex(current) + 1)

    /**
     * 現在のステップの前を返す。最初のステップなら null。
     */
    fun previousStep(current: OnboardingStep): OnboardingStep? {
        val index = stepIndex(current)
        return if (index <= 0) null else OnboardingStep.entries[index - 1]
    }

    /** ステップの 0 始まりの位置（0..3）。 */
    fun stepIndex(step: OnboardingStep): Int = step.ordinal

    /** 保存されたステップ位置からステップを復元する。範囲外は先頭に丸める。 */
    fun stepAt(index: Int): OnboardingStep =
        OnboardingStep.entries.getOrElse(index) { OnboardingStep.entries.first() }

    /**
     * チュートリアルを起動すべきか。
     *
     * - すでに完了していれば出さない
     * - アップデート通知から開いたときは設定画面をそのまま見せたいので出さない
     * - チュートリアルから設定画面へ戻ってきたときは出さない（無限ループ防止）
     */
    fun shouldLaunchOnboarding(
        completed: Boolean,
        isUpdateNotificationIntent: Boolean,
        fromOnboarding: Boolean,
    ): Boolean = !completed && !isUpdateNotificationIntent && !fromOnboarding

    /**
     * `Settings.Secure.ENABLED_INPUT_METHODS`（`pkg/cls:pkg/cls` 形式）に
     * [packageName] の Nayuta の IME サービスが含まれるか。
     *
     * 端末やベンダーによって短縮名（`com.nayuta.ime/.NayutaImeService`）と
     * 完全修飾名（`com.nayuta.ime/com.nayuta.ime.NayutaImeService`）が混在する
     * ため、どちらも同じサービスとして扱う。
     */
    fun isNayutaEnabledInList(enabledInputMethods: String?, packageName: String): Boolean =
        parseComponentIds(enabledInputMethods).any { isNayutaComponent(it, packageName) }

    /**
     * `Settings.Secure.DEFAULT_INPUT_METHOD` が Nayuta の IME サービスか。
     */
    fun isNayutaSelectedAsDefault(defaultInputMethod: String?, packageName: String): Boolean {
        val id = defaultInputMethod?.trim().orEmpty()
        if (id.isEmpty()) return false
        return isNayutaComponent(id, packageName)
    }

    /** `pkg/cls:pkg/cls` を個々の `pkg/cls` に分解する（空要素は捨てる）。 */
    private fun parseComponentIds(raw: String?): List<String> =
        raw?.split(':')
            ?.map { it.trim() }
            ?.filter { it.isNotEmpty() }
            ?: emptyList()

    /** `pkg/cls` が [packageName] の [IME_SERVICE_SIMPLE_NAME] を指しているか。 */
    private fun isNayutaComponent(componentId: String, packageName: String): Boolean {
        val slash = componentId.indexOf('/')
        if (slash <= 0 || slash == componentId.length - 1) return false
        val pkg = componentId.substring(0, slash).trim()
        if (pkg != packageName) return false
        // 短縮名（`.NayutaImeService`）と、パッケージ省略（`NayutaImeService`）を
        // 完全修飾名へそろえてから比べる。
        val className = componentId.substring(slash + 1).trim()
        val qualified = when {
            className.startsWith(".") -> packageName + className
            className.contains('.') -> className
            else -> "$packageName.$className"
        }
        return qualified == "$packageName.$IME_SERVICE_SIMPLE_NAME"
    }
}

/**
 * チュートリアルのステップ。宣言順がそのまま表示順になる。
 */
enum class OnboardingStep {
    /** 0: ようこそ（特徴紹介）。 */
    WELCOME,

    /** 1: システム設定で IME を有効化する。 */
    ENABLE_IME,

    /** 2: 入力方法ピッカーで Nayuta を選ぶ。 */
    SELECT_IME,

    /** 3: ミニ試打でライブ変換を体験する。 */
    TRY_IT,
}
