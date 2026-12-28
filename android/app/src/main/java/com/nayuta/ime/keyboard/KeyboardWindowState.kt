package com.nayuta.ime.keyboard

import android.content.Context
import android.content.SharedPreferences

/** 片手モードの寄せ先。 */
enum class OneHandSide {
    /** 通常（全幅）。 */
    NONE,

    /** 右寄せ（右手の親指で打つ）。 */
    RIGHT,

    /** 左寄せ（左手の親指で打つ）。 */
    LEFT,
    ;

    companion object {
        /** 保存値（[ordinal]）から復元する。範囲外は [NONE]。 */
        fun of(value: Int): OneHandSide = entries.getOrNull(value) ?: NONE
    }
}

/**
 * キーボードのウィンドウ配置状態（Android 固有の表示・ジェスチャー状態）。
 *
 * 変換エンジンや共通設定（Rust `config.toml`）には含めない。端末の向きや画面サイズに
 * 強く依存する UI の配置状態だけを保持する。
 */
data class KeyboardWindowState(
    val floating: Boolean = false,
    val floatingWidthDp: Float = TabletLayoutPolicy.DEFAULT_FLOATING_WIDTH_DP,
    val floatingHeightScale: Float = TabletLayoutPolicy.DEFAULT_FLOATING_HEIGHT_SCALE,
    val portraitPosition: NormalizedFloatingPosition = DEFAULT_POSITION,
    val landscapePosition: NormalizedFloatingPosition = DEFAULT_POSITION,
    /**
     * 片手モードの寄せ先。
     *
     * フローティングとは排他の「下端に寄せたまま幅を詰める」配置。フローティング中は
     * そちらが優先される（[oneHandedActive] が false になる）が、設定値は残す。
     */
    val oneHandSide: OneHandSide = OneHandSide.NONE,
) {

    /** 実際に片手モードで描くか（フローティング中はフローティングが優先）。 */
    val oneHandedActive: Boolean
        get() = !floating && oneHandSide != OneHandSide.NONE

    /** 画面の向きに応じたフローティング位置を返す。 */
    fun positionFor(isLandscape: Boolean): NormalizedFloatingPosition =
        if (isLandscape) landscapePosition else portraitPosition

    /** 画面の向きに応じたフローティング位置を差し替える。 */
    fun withPosition(
        isLandscape: Boolean,
        position: NormalizedFloatingPosition,
    ): KeyboardWindowState = if (isLandscape) {
        copy(landscapePosition = position)
    } else {
        copy(portraitPosition = position)
    }

    /** 位置・サイズだけを既定値へ戻す（フローティング ON/OFF は維持）。 */
    fun withResetFloatingGeometry(): KeyboardWindowState = copy(
        floatingWidthDp = TabletLayoutPolicy.DEFAULT_FLOATING_WIDTH_DP,
        floatingHeightScale = TabletLayoutPolicy.DEFAULT_FLOATING_HEIGHT_SCALE,
        portraitPosition = DEFAULT_POSITION,
        landscapePosition = DEFAULT_POSITION,
    )

    companion object {
        /** 既定位置: 水平中央・下部寄り（下端から可動域の 6% だけ浮かせる）。 */
        val DEFAULT_POSITION = NormalizedFloatingPosition(
            xRatio = 0.5f,
            bottomRatio = 0.06f,
        )
    }
}

/**
 * [KeyboardWindowState] の永続化ストア（`SharedPreferences`）。
 *
 * IME サービスとテストから扱いやすいよう、読み書きを 1 箇所に閉じ込める。
 */
class KeyboardWindowStateStore(context: Context) {

    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(): KeyboardWindowState {
        val widthDp = prefs.getFloat(
            KEY_FLOATING_WIDTH_DP,
            TabletLayoutPolicy.DEFAULT_FLOATING_WIDTH_DP,
        ).coerceIn(
            TabletLayoutPolicy.MIN_FLOATING_WIDTH_DP,
            TabletLayoutPolicy.MAX_FLOATING_WIDTH_DP,
        )
        val heightScale = TabletLayoutPolicy.clampFloatingHeightScale(
            prefs.getFloat(
                KEY_FLOATING_HEIGHT_SCALE,
                TabletLayoutPolicy.DEFAULT_FLOATING_HEIGHT_SCALE,
            ),
        )
        return KeyboardWindowState(
            floating = prefs.getBoolean(KEY_FLOATING, false),
            floatingWidthDp = widthDp,
            floatingHeightScale = heightScale,
            portraitPosition = readPosition(KEY_PORTRAIT_X, KEY_PORTRAIT_BOTTOM),
            landscapePosition = readPosition(KEY_LANDSCAPE_X, KEY_LANDSCAPE_BOTTOM),
            oneHandSide = OneHandSide.of(prefs.getInt(KEY_ONE_HAND_SIDE, OneHandSide.NONE.ordinal)),
        )
    }

    fun save(state: KeyboardWindowState) {
        prefs.edit()
            .putBoolean(KEY_FLOATING, state.floating)
            .putFloat(KEY_FLOATING_WIDTH_DP, state.floatingWidthDp)
            .putFloat(KEY_FLOATING_HEIGHT_SCALE, state.floatingHeightScale)
            .putFloat(KEY_PORTRAIT_X, state.portraitPosition.xRatio)
            .putFloat(KEY_PORTRAIT_BOTTOM, state.portraitPosition.bottomRatio)
            .putFloat(KEY_LANDSCAPE_X, state.landscapePosition.xRatio)
            .putFloat(KEY_LANDSCAPE_BOTTOM, state.landscapePosition.bottomRatio)
            .putInt(KEY_ONE_HAND_SIDE, state.oneHandSide.ordinal)
            .apply()
    }

    private fun readPosition(xKey: String, bottomKey: String): NormalizedFloatingPosition {
        val def = KeyboardWindowState.DEFAULT_POSITION
        return NormalizedFloatingPosition(
            xRatio = prefs.getFloat(xKey, def.xRatio).coerceIn(0f, 1f),
            bottomRatio = prefs.getFloat(bottomKey, def.bottomRatio).coerceIn(0f, 1f),
        )
    }

    private companion object {
        const val PREFS_NAME = "nayuta_window_state"
        const val KEY_FLOATING = "floating"
        const val KEY_FLOATING_WIDTH_DP = "floating_width_dp"
        const val KEY_FLOATING_HEIGHT_SCALE = "floating_height_scale"
        const val KEY_PORTRAIT_X = "portrait_x"
        const val KEY_PORTRAIT_BOTTOM = "portrait_bottom"
        const val KEY_LANDSCAPE_X = "landscape_x"
        const val KEY_LANDSCAPE_BOTTOM = "landscape_bottom"
        const val KEY_ONE_HAND_SIDE = "one_hand_side"
    }
}
