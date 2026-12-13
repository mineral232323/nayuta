package com.nayuta.ime.converter

import android.content.Context
import com.nayuta.ime.converter.v2.V2HybridConverter

/**
 * 変換エンジンの生成点。**ここが差し替え点の唯一の場所**。
 *
 * 現在は v2 Stage 1（ネイティブ `libnayuta_decoder.so` + `nayuta_v2_p6.nv2b`）と
 * v1 Stage 2（`surface_refiner.onnx`）を組み合わせた [V2HybridConverter] を返す。
 * 実装を入れ替えるときは [create] の中の一行だけを変えればよい。
 *
 * [Context] を渡してあるのは、実装が assets から辞書・ONNX・ネイティブバンドルを
 * 読む必要があるため。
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
        // v2: ネイティブ Stage 1（libnayuta_decoder.so + nayuta_v2_p6.nv2b）と
        // v1 Stage 2（surface_refiner.onnx）を組み合わせたハイブリッド変換。
        // .so やバンドルが無い端末では、この実装自身がかな入力へ安全に落ちる。
        return V2HybridConverter(context)
    }
    // ==========================================================
}
