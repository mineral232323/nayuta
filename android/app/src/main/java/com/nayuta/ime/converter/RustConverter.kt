package com.nayuta.ime.converter

import android.content.Context
import com.nayuta.ime.rust.MiniJson
import com.nayuta.ime.rust.NayutaRustBridge

/**
 * Rust（`libnayuta_android.so`）を唯一の変換エンジンとして使う [Converter]。
 *
 * v2 Stage 1（`.nv2b`）＋境界・カタカナ ONNX＋Stage 2 SurfaceRefiner のパイプライン、
 * 左文脈の符号化、カスケード判定、候補の組み立て、曖昧語スコアは
 * `nayuta-engine` 側の実装がそのまま返す（`docs/rust-unification.md` §5.1）。
 * Kotlin 側は JSON を [Segment] へ写すだけで、変換アルゴリズムは持たない。
 *
 * ## フォールバック
 * ネイティブが使えない環境（ホスト JVM / Robolectric）では
 * [NayutaRustBridge] がメモリ内実装へ切り替わり、候補は空になる。UI 側は
 * 「候補なし＝読みをそのまま確定」として扱うので落ちない。
 */
class RustConverter internal constructor(
    private val handleProvider: () -> Long,
) : Converter {

    /** 本番用。Rust のランタイムを作り（初回だけ）、アセットと設定を渡す。 */
    constructor(context: Context) : this({ NayutaRustBridge.initialize(context) })

    override fun convert(reading: String, context: String): List<String> =
        convert(reading, context, "")

    override fun convert(reading: String, context: String, rightContext: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return emptyList()
        val json = NayutaRustBridge.backend()
            .convertJson(handle, reading, context, rightContext)
        return MiniJson.parseArray(json).mapNotNull { MiniJson.string(it) }
    }

    override fun segments(reading: String, context: String): List<Segment> =
        segments(reading, context, "")

    override fun segments(reading: String, context: String, rightContext: String): List<Segment> {
        if (reading.isEmpty()) return emptyList()
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return emptyList()
        val json = NayutaRustBridge.backend()
            .segmentsJson(handle, reading, context, rightContext)
        return parseSegments(json)
    }

    override fun candidatesFor(reading: String): List<String> {
        if (reading.isEmpty()) return emptyList()
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return emptyList()
        val json = NayutaRustBridge.backend().candidatesForJson(handle, reading)
        return MiniJson.parseArray(json).mapNotNull { MiniJson.string(it) }
    }

    override fun shouldAutoLearnUserWord(reading: String, surface: String): Boolean {
        if (reading.isEmpty() || surface.isEmpty()) return false
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return false
        return NayutaRustBridge.backend().shouldAutoLearnUserWord(handle, reading, surface)
    }

    override fun learn(context: String, reading: String, candidates: List<String>, chosen: Int) {
        if (reading.isEmpty() || candidates.isEmpty()) return
        val handle = handleProvider()
        if (handle == NayutaRustBridge.INVALID_HANDLE) return
        NayutaRustBridge.backend().learn(
            handle,
            context,
            reading,
            MiniJson.write(candidates),
            chosen,
        )
    }

    /** `[{start, end, candidates, ambiguous, ambiguity_score}]` を [Segment] へ写す。 */
    private fun parseSegments(json: String): List<Segment> {
        val items = MiniJson.parseArray(json)
        val out = ArrayList<Segment>(items.size)
        for (item in items) {
            val obj = MiniJson.asObject(item)
            val start = MiniJson.int(obj["start"]) ?: continue
            val end = MiniJson.int(obj["end"]) ?: continue
            val candidates = MiniJson.asArray(obj["candidates"]).mapNotNull { MiniJson.string(it) }
            out.add(
                Segment(
                    start = start,
                    end = end,
                    candidates = candidates,
                    ambiguous = MiniJson.bool(obj["ambiguous"]) ?: false,
                    ambiguityScore = (MiniJson.double(obj["ambiguity_score"]) ?: 0.0).toFloat(),
                ),
            )
        }
        return out
    }
}
