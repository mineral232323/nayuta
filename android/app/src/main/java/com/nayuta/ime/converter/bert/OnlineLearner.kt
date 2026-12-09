package com.nayuta.ime.converter.bert

import android.content.Context
import android.content.SharedPreferences

/**
 * 端末内オンライン学習。更新するのは**最後の薄い線形層だけ**。
 *
 * スコア = BERT の元スコア + Σ_d w_d · h_d · c_d
 *     h = BERT が出力した文脈ベクトル（スパンの平均）
 *     c = 候補表記の文字埋め込み平均
 *
 * 確定するたびに、選ばれた候補の確率を上げ・競合の確率を下げる方向へ
 * w（数百次元）だけを SGD で更新する。モデル本体は凍結したまま。
 */
class OnlineLearner private constructor(
    private val prefs: SharedPreferences,
    val hidden: Int,
) {

    /** 学習する重み。初期値は 0（＝学習前は元スコアと同じ振る舞い）。 */
    val w: FloatArray = FloatArray(hidden)

    /** これまでに何回更新したか（設定画面などで表示する用）。 */
    var updateCount: Int = 0
        private set

    init {
        load()
    }

    private fun load() {
        val savedAlgo = prefs.getInt(KEY_ALGO_VERSION, 0)
        if (savedAlgo != ALGO_VERSION) {
            // 旧世代（LR=3.0 時代やモデル更新前）の偏った重みはアップグレード時にリセットする。
            for (i in w.indices) w[i] = 0f
            updateCount = 0
            prefs.edit()
                .putString(KEY_W, "")
                .putInt(KEY_COUNT, 0)
                .putInt(KEY_ALGO_VERSION, ALGO_VERSION)
                .apply()
            return
        }
        val raw = prefs.getString(KEY_W, "").orEmpty()
        if (raw.isNotEmpty()) {
            val parts = raw.split(',')
            for (i in 0 until minOf(parts.size, hidden)) {
                w[i] = parts[i].toFloatOrNull() ?: 0f
            }
        }
        updateCount = prefs.getInt(KEY_COUNT, 0)
    }

    /**
     * 搭載中の `scorer.onnx` 世代（署名）と照合し、モデルが差し替わっていれば重みをリセットする。
     * 旧モデルの特徴空間で学習した `w` が新モデルのスコアを歪めるのを防ぐため。
     */
    fun syncModelSignature(signature: String) {
        if (signature.isEmpty()) return
        val saved = prefs.getString(KEY_MODEL_SIG, "").orEmpty()
        if (saved == signature) return
        if (saved.isNotEmpty() && (updateCount > 0 || w.any { it != 0f })) {
            for (i in w.indices) w[i] = 0f
            updateCount = 0
            prefs.edit()
                .putString(KEY_W, "")
                .putInt(KEY_COUNT, 0)
                .putInt(KEY_ALGO_VERSION, ALGO_VERSION)
                .putString(KEY_MODEL_SIG, signature)
                .apply()
        } else {
            prefs.edit()
                .putInt(KEY_ALGO_VERSION, ALGO_VERSION)
                .putString(KEY_MODEL_SIG, signature)
                .apply()
        }
    }

    private fun persist() {
        val sb = StringBuilder(w.size * 8)
        for (i in w.indices) {
            if (i > 0) sb.append(',')
            sb.append(w[i])
        }
        prefs.edit()
            .putString(KEY_W, sb.toString())
            .putInt(KEY_COUNT, updateCount)
            .putInt(KEY_ALGO_VERSION, ALGO_VERSION)
            .apply()
    }

    /**
     * 1 回分の更新。
     *
     * @param phi   (K, H) の特徴（スパン方向の余弦 × 候補方向の余弦）
     * @param probs (K) 現在のモデルが出した確率
     * @param chosen 実際に確定した候補の添字
     */
    fun update(phi: Array<FloatArray>, probs: FloatArray, chosen: Int) {
        if (phi.isEmpty() || chosen !in phi.indices) return
        val grad = FloatArray(hidden)
        for (k in phi.indices) {
            val coef = if (k == chosen) probs[k] - 1f else probs[k]
            if (coef == 0f) continue
            val pk = phi[k]
            val n = minOf(hidden, pk.size)
            for (d in 0 until n) grad[d] += coef * pk[d]
        }
        // 勾配に L2 を足して降下。暴れないよう重みをクリップする。
        for (d in 0 until hidden) {
            w[d] -= LR * (grad[d] + WEIGHT_DECAY * w[d])
            if (w[d] > MAX_ABS) w[d] = MAX_ABS
            if (w[d] < -MAX_ABS) w[d] = -MAX_ABS
        }
        updateCount++
        persist()
    }

    fun save() = persist()

    fun reset() {
        for (i in w.indices) w[i] = 0f
        updateCount = 0
        persist()
    }

    /**
     * エクスポートした JSON を読み込んで反映する。
     * 形式: {"type":"nayuta-online-learner","version":1,"hidden":H,"updateCount":N,"w":[...]}
     *
     * @return 正しく読み込めた場合 true（hidden不一致・形式不正なら false で何も変えない）
     */
    fun importJson(json: String): Boolean {
        return try {
            val o = org.json.JSONObject(json)
            if (o.optString("type") != "nayuta-online-learner") return false
            val arr = o.getJSONArray("w")
            if (arr.length() != hidden) return false
            for (i in 0 until hidden) w[i] = arr.getDouble(i).toFloat()
            updateCount = o.optInt("updateCount", updateCount)
            persist()
            true
        } catch (e: Exception) {
            false
        }
    }

    companion object {
        private const val PREFS = "nayuta_online"
        private const val KEY_W = "w"
        private const val KEY_COUNT = "count"
        private const val KEY_ALGO_VERSION = "algo_version"
        private const val KEY_MODEL_SIG = "model_sig"

        /** アルゴリズム世代。旧版（0/未保存）から上がったら重みを自動初期化する。 */
        private const val ALGO_VERSION = 2

        /** 学習率（旧 3.0f から抑えて暴走・過学習を防ぐ）。 */
        private const val LR = 0.1f

        /** L2 正則化。 */
        private const val WEIGHT_DECAY = 1e-3f

        /** 重みの絶対値の上限。 */
        private const val MAX_ABS = 1.0f

        @Volatile
        private var cached: OnlineLearner? = null

        fun get(context: Context, hidden: Int): OnlineLearner =
            cached ?: synchronized(this) {
                cached ?: OnlineLearner(
                    context.applicationContext
                        .getSharedPreferences(PREFS, Context.MODE_PRIVATE),
                    hidden,
                ).also { cached = it }
            }
    }
}
