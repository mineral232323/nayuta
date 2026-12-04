package com.nayuta.ime.keyboard

import android.content.Context
import android.content.res.Configuration
import android.graphics.Color

/**
 * Gboard 風 / Material 3 の配色トークン。ライト・ダークの 2 パレットを持つ。
 *
 * 呼び出し側は `KeyboardColors.key` のようにプロパティを読むだけでよく、
 * 現在どちらのテーマかは [setDark] で切り替える。色を保持したままの View は
 * 各自 `applyTheme()` を実装して再適用する（Paint の color は生成時に確定するため）。
 */
object KeyboardColors {

    /** 1 テーマ分の色。 */
    data class Palette(
        val keyboardBackground: Int,
        val stripBackground: Int,
        val key: Int,
        val keyPressed: Int,
        val functionKey: Int,
        val functionKeyPressed: Int,
        val keyText: Int,
        val keySubText: Int,
        val keySubTextActive: Int,
        val balloonBackground: Int,
        val balloonText: Int,
        val balloonOutline: Int,
        val balloonShadow: Int,
        val candidateText: Int,
        val candidateSelectedText: Int,
        val candidateSelectedBackground: Int,
        val divider: Int,
        val ripple: Int,
        // ---- QWERTY（英字・記号）専用トークン ----
        val accentKey: Int,
        val accentKeyPressed: Int,
        val accentKeyText: Int,
        val activeKey: Int,
        val activeKeyPressed: Int,
        val activeKeyText: Int,
        val lockedKey: Int,
        val lockedKeyPressed: Int,
        val lockedKeyText: Int,
        val keyHintText: Int,
        val keyBottomShadow: Int,
        val popupSelectedBackground: Int,
        val popupSelectedText: Int,
    )

    /**
     * ライト。surfaceContainer / surfaceContainerLowest / surfaceContainerHigh を
     * そのままキーの階層に対応させている。
     */
    private fun light() = Palette(
        keyboardBackground = Color.parseColor("#F1F3F4"),
        stripBackground = Color.parseColor("#F8F9FA"),
        key = Color.parseColor("#FFFFFF"),
        keyPressed = Color.parseColor("#E8F0FE"),
        functionKey = Color.parseColor("#E6E8EB"),
        functionKeyPressed = Color.parseColor("#D3D7DC"),
        keyText = Color.parseColor("#1B1C1E"),
        keySubText = Color.parseColor("#5F6368"),
        keySubTextActive = Color.parseColor("#0B57D0"),
        balloonBackground = Color.parseColor("#FFFFFF"),
        balloonText = Color.parseColor("#1B1C1E"),
        balloonOutline = Color.parseColor("#E3E6EA"),
        balloonShadow = Color.argb(7, 0, 0, 0),
        candidateText = Color.parseColor("#1B1C1E"),
        candidateSelectedText = Color.parseColor("#041E49"),
        candidateSelectedBackground = Color.parseColor("#D3E3FD"),
        divider = Color.parseColor("#E3E6EA"),
        ripple = Color.parseColor("#1F000000"),
        accentKey = Color.parseColor("#0B57D0"),
        accentKeyPressed = Color.parseColor("#0842A0"),
        accentKeyText = Color.parseColor("#FFFFFF"),
        activeKey = Color.parseColor("#D3E3FD"),
        activeKeyPressed = Color.parseColor("#C2D7FC"),
        activeKeyText = Color.parseColor("#041E49"),
        lockedKey = Color.parseColor("#0B57D0"),
        lockedKeyPressed = Color.parseColor("#0842A0"),
        lockedKeyText = Color.parseColor("#FFFFFF"),
        keyHintText = Color.parseColor("#747775"),
        keyBottomShadow = Color.parseColor("#1A000000"),
        popupSelectedBackground = Color.parseColor("#0B57D0"),
        popupSelectedText = Color.parseColor("#FFFFFF"),
    )

    /**
     * ダーク。Gboard のダークに寄せたニュートラル + M3 の primary 系。
     * キーは地より一段明るくして、面の階層が逆転しないようにする。
     */
    private fun dark() = Palette(
        keyboardBackground = Color.parseColor("#1E1F22"),
        stripBackground = Color.parseColor("#26272B"),
        key = Color.parseColor("#35363A"),
        keyPressed = Color.parseColor("#414A6B"),
        functionKey = Color.parseColor("#2A2B2F"),
        functionKeyPressed = Color.parseColor("#3A3C42"),
        keyText = Color.parseColor("#E3E3E3"),
        keySubText = Color.parseColor("#9AA0A6"),
        keySubTextActive = Color.parseColor("#A8C7FA"),
        balloonBackground = Color.parseColor("#3C4043"),
        balloonText = Color.parseColor("#E8EAED"),
        balloonOutline = Color.parseColor("#5F6368"),
        balloonShadow = Color.argb(64, 0, 0, 0),
        candidateText = Color.parseColor("#E3E3E3"),
        candidateSelectedText = Color.parseColor("#D3E3FD"),
        candidateSelectedBackground = Color.parseColor("#0842A0"),
        divider = Color.parseColor("#3C4043"),
        ripple = Color.parseColor("#1FFFFFFF"),
        accentKey = Color.parseColor("#A8C7FA"),
        accentKeyPressed = Color.parseColor("#8AB4F8"),
        accentKeyText = Color.parseColor("#041E49"),
        activeKey = Color.parseColor("#394B72"),
        activeKeyPressed = Color.parseColor("#465B88"),
        activeKeyText = Color.parseColor("#D3E3FD"),
        lockedKey = Color.parseColor("#A8C7FA"),
        lockedKeyPressed = Color.parseColor("#8AB4F8"),
        lockedKeyText = Color.parseColor("#041E49"),
        keyHintText = Color.parseColor("#8E918F"),
        keyBottomShadow = Color.parseColor("#40000000"),
        popupSelectedBackground = Color.parseColor("#A8C7FA"),
        popupSelectedText = Color.parseColor("#041E49"),
    )

    @Volatile
    private var palette: Palette = light()

    /** 現在のテーマがダークか。 */
    @Volatile
    var isDark: Boolean = false
        private set

    /**
     * テーマを決める。設定で「ライト/ダーク」が選ばれていればそれに従い、
     * 「システム」なら端末の uiMode に従う。
     */
    fun resolve(context: Context): Boolean {
        val mode = com.nayuta.ime.NayutaSettings.themeMode
        val dark = when (mode) {
            1 -> false
            2 -> true
            else -> {
                val night = context.resources.configuration.uiMode and
                    Configuration.UI_MODE_NIGHT_MASK
                night == Configuration.UI_MODE_NIGHT_YES
            }
        }
        setDark(dark)
        return dark
    }

    fun setDark(dark: Boolean) {
        isDark = dark
        palette = if (dark) dark() else light()
    }

    val keyboardBackground: Int get() = palette.keyboardBackground
    val stripBackground: Int get() = palette.stripBackground
    val key: Int get() = palette.key
    val keyPressed: Int get() = palette.keyPressed
    val functionKey: Int get() = palette.functionKey
    val functionKeyPressed: Int get() = palette.functionKeyPressed
    val keyText: Int get() = palette.keyText
    val keySubText: Int get() = palette.keySubText
    val keySubTextActive: Int get() = palette.keySubTextActive
    val balloonBackground: Int get() = palette.balloonBackground
    val balloonText: Int get() = palette.balloonText
    val balloonOutline: Int get() = palette.balloonOutline
    val balloonShadow: Int get() = palette.balloonShadow
    val candidateText: Int get() = palette.candidateText
    val candidateSelectedText: Int get() = palette.candidateSelectedText
    val candidateSelectedBackground: Int get() = palette.candidateSelectedBackground
    val divider: Int get() = palette.divider
    val ripple: Int get() = palette.ripple

    // ---- QWERTY（英字・記号）専用トークン ----

    /** Enter キー（[KeyVisualStyle.ACCENT]）の通常面。 */
    val accentKey: Int get() = palette.accentKey

    /** Enter キーの押下面。 */
    val accentKeyPressed: Int get() = palette.accentKeyPressed

    /** Enter キーの文字色。 */
    val accentKeyText: Int get() = palette.accentKeyText

    /** Shift ON（[KeyVisualStyle.ACTIVE]）の面。 */
    val activeKey: Int get() = palette.activeKey

    /** Shift ON の押下面。 */
    val activeKeyPressed: Int get() = palette.activeKeyPressed

    /** Shift ON の文字色。 */
    val activeKeyText: Int get() = palette.activeKeyText

    /** CapsLock（[KeyVisualStyle.LOCKED]）の面。 */
    val lockedKey: Int get() = palette.lockedKey

    /** CapsLock の押下面。 */
    val lockedKeyPressed: Int get() = palette.lockedKeyPressed

    /** CapsLock の文字色（インジケータの色にも使う）。 */
    val lockedKeyText: Int get() = palette.lockedKeyText

    /** キー右上の長押しヒント文字色。 */
    val keyHintText: Int get() = palette.keyHintText

    /** QWERTY キー下端 1dp の薄い立体エッジ。 */
    val keyBottomShadow: Int get() = palette.keyBottomShadow

    /** 長押しポップアップの選択中セル背景。 */
    val popupSelectedBackground: Int get() = palette.popupSelectedBackground

    /** 長押しポップアップの選択中セル文字色。 */
    val popupSelectedText: Int get() = palette.popupSelectedText
}
