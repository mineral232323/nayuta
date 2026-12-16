package com.nayuta.ime.converter

import android.content.Context
import com.nayuta.ime.rust.NayutaRustBridge

/**
 * 変換エンジンの生成点。**ここが差し替え点の唯一の場所**。
 *
 * `docs/rust-unification.md` Phase 3 で、変換の実体は
 * `crates/nayuta-android-jni`（`libnayuta_android.so`）へ移った。Kotlin 側の
 * 旧実装（`converter/v2` の Stage 1 ラッパ、`converter/bert` の ONNX 推論、
 * `converter/dict` のラティス）はすべて削除済みで、[RustConverter] が
 * JSON を [Segment] へ写すだけになる。
 *
 * [Context] を渡してあるのは、Rust のランタイムが APK 内アセット
 * （`.nv2b` / `.onnx`）の fd を受け取る必要があるため。
 */
object Converters {

    @Volatile
    private var instance: Converter? = null

    /** プロセス内で 1 個だけ生成する（モデルのロードは高価なので）。 */
    fun get(context: Context): Converter =
        instance ?: synchronized(this) {
            instance ?: create(context.applicationContext).also { instance = it }
        }

    // ======================= 差し替え点 =======================
    private fun create(context: Context): Converter {
        // ネイティブが使えない端末・環境では、RustConverter 自身が
        // 「候補なし（読みをそのまま確定）」へ安全に落ちる。
        return RustConverter(context)
    }
    // ==========================================================

    /** テスト用に生成し直す。 */
    internal fun resetForTest() {
        synchronized(this) {
            instance = null
        }
    }

    /** ネイティブが読み込めているか（診断・テスト用）。 */
    fun isNativeAvailable(): Boolean = NayutaRustBridge.isNativeAvailable()
}
