package com.nayuta.ime.onboarding

import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.view.inputmethod.InputMethodManager

/**
 * IME の有効化・選択状態を調べ、設定画面や切り替えピッカーを開く。
 *
 * 判定そのものは [OnboardingLogic] の純関数に任せ、ここは Android API の
 * 取得と画面遷移だけを担当する。端末によっては例外や null が返るので、
 * どの関数も落ちないように握りつぶして結果を返す。
 */
object ImeSetupChecker {

    /** Nayuta が IME として有効化されているか。 */
    fun isEnabled(context: Context): Boolean {
        val packageName = context.packageName

        // 1. InputMethodManager から取れる一覧を優先する（実際に OS が認識している状態）。
        val fromManager = enabledIdsFromManager(context)
        if (fromManager != null && OnboardingLogic.isNayutaEnabledInList(fromManager, packageName)) {
            return true
        }

        // 2. 取れなかった / 含まれていなかった場合は Settings.Secure を見る。
        //    ベンダーによっては InputMethodManager の一覧が空のままになるため。
        val stored = try {
            Settings.Secure.getString(
                context.contentResolver,
                Settings.Secure.ENABLED_INPUT_METHODS,
            )
        } catch (e: Exception) {
            null
        }
        return OnboardingLogic.isNayutaEnabledInList(stored, packageName)
    }

    /** Nayuta が既定の入力方法として選ばれているか。 */
    fun isSelected(context: Context): Boolean {
        val current = try {
            Settings.Secure.getString(
                context.contentResolver,
                Settings.Secure.DEFAULT_INPUT_METHOD,
            )
        } catch (e: Exception) {
            null
        }
        return OnboardingLogic.isNayutaSelectedAsDefault(current, context.packageName)
    }

    /**
     * 端末の「キーボードと入力方法」設定を開く。
     * 開けなかったときは false（呼び出し側は案内文だけ出す）。
     */
    fun openInputMethodSettings(context: Context): Boolean = try {
        val intent = Intent(Settings.ACTION_INPUT_METHOD_SETTINGS).apply {
            // Activity 以外の Context から開いても落ちないようにする。
            if (context !is android.app.Activity) addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
        true
    } catch (e: Exception) {
        false
    }

    /**
     * 入力方法の切り替えピッカーを開く。
     * 開けなかったときは false。
     */
    fun showInputMethodPicker(context: Context): Boolean = try {
        val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            ?: return false
        imm.showInputMethodPicker()
        true
    } catch (e: Exception) {
        false
    }

    /** `InputMethodManager.enabledInputMethodList` を `pkg/cls:pkg/cls` 形式へ変換する。 */
    private fun enabledIdsFromManager(context: Context): String? = try {
        val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        val list = imm?.enabledInputMethodList
        list?.joinToString(":") { "${it.packageName}/${it.serviceName}" }
    } catch (e: Exception) {
        null
    }
}
