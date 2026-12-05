package com.nayuta.ime.converter.dict

import com.nayuta.ime.converter.Segment

/**
 * 単語ごとの変換モードで 1 文節分の状態をまとめる値オブジェクト。
 *
 * `NayutaImeService` の状態配列へ反映する前の純 Kotlin 表現として使い、
 * 末尾の再変換マージやカーソル位置からの文節逆引きを JVM 単体テストで検証できるようにする。
 */
internal data class SegmentEntry(
    val start: Int,
    val end: Int,
    val candidates: List<String>,
    val selected: Int = 0,
    val touched: Boolean = false,
    val ambiguous: Boolean = false,
    val ambiguityScore: Float = Float.NEGATIVE_INFINITY,
) {
    val surface: String
        get() = candidates.getOrNull(selected) ?: candidates.firstOrNull().orEmpty()
}

/**
 * 末尾の再変換へ渡す直前文脈を組み立てる。
 *
 * エディタ上のカーソル直前テキスト [baseContext] の後ろに、すでに固定されている
 * 先頭側の文節表記 [prefixSurfaces] を連結し、末尾 [maxLength] 文字に切り詰める。
 */
internal fun buildPrefixContext(
    baseContext: String,
    prefixSurfaces: List<String>,
    maxLength: Int = 64,
): String {
    if (maxLength <= 0) return ""
    val combined = buildString {
        append(baseContext)
        for (surface in prefixSurfaces) append(surface)
    }
    return if (combined.length > maxLength) combined.takeLast(maxLength) else combined
}

/**
 * 末尾の読みを再変換した結果 [tailSegments] を、全文の読み [fullReading] 上の
 * `[tailStart, fullReading.length)` 範囲へ安全にマージするための [SegmentEntry] 列へ変換する。
 *
 * - 変換器が返した各文節の `[start, end)` に [tailStart] を加算する
 * - 連続していない・空・範囲外の文節はスキップする
 * - 末尾まで覆えていない（または変換結果が空の）場合は [fallbackCandidates] で残り区間を補う
 */
internal fun normalizeTailSegments(
    fullReading: String,
    tailStart: Int,
    tailSegments: List<Segment>,
    fallbackCandidates: (String) -> List<String>,
): List<SegmentEntry> {
    if (tailStart < 0 || tailStart >= fullReading.length) return emptyList()

    val tailLength = fullReading.length - tailStart
    val result = ArrayList<SegmentEntry>(tailSegments.size.coerceAtLeast(1))
    var cursor = 0

    for (sg in tailSegments) {
        if (sg.start != cursor || sg.end <= sg.start || sg.end > tailLength) continue
        val absStart = tailStart + sg.start
        val absEnd = tailStart + sg.end
        val readingPart = fullReading.substring(absStart, absEnd)
        val cands = if (sg.candidates.isNotEmpty()) {
            sg.candidates
        } else {
            val fb = fallbackCandidates(readingPart)
            if (fb.isNotEmpty()) fb else listOf(readingPart)
        }
        result.add(
            SegmentEntry(
                start = absStart,
                end = absEnd,
                candidates = cands,
                selected = 0,
                touched = false,
                ambiguous = sg.ambiguous,
                ambiguityScore = sg.ambiguityScore,
            ),
        )
        cursor = sg.end
    }

    if (cursor < tailLength) {
        val absStart = tailStart + cursor
        val absEnd = fullReading.length
        val readingPart = fullReading.substring(absStart, absEnd)
        val fb = fallbackCandidates(readingPart)
        result.add(
            SegmentEntry(
                start = absStart,
                end = absEnd,
                candidates = if (fb.isNotEmpty()) fb else listOf(readingPart),
                selected = 0,
                touched = false,
                ambiguous = false,
                ambiguityScore = Float.NEGATIVE_INFINITY,
            ),
        )
    }

    return result
}

/**
 * 未確定テキスト内の相対カーソル位置 [offset] から、該当する文節インデックスを逆引きする。
 *
 * - 各文節 `i` は `[pos, pos + surfaces[i].length)` を担当する
 * - [offset] が全体の末尾（`totalLength`）と一致する場合、[includeTrailingEnd] が `true` の
 *   ときだけ最後の非空文節を返し、`false` なら `null` を返す（`setComposingText(..., 1)`
 *   が末尾へカーソルを置く自前のエコーと区別するため）
 */
internal fun segmentIndexForSurfaceOffset(
    surfaces: List<String>,
    offset: Int,
    includeTrailingEnd: Boolean = false,
): Int? {
    if (surfaces.isEmpty() || offset < 0) return null
    var pos = 0
    var lastNonEmpty = -1
    for (i in surfaces.indices) {
        val len = surfaces[i].length
        if (len <= 0) continue
        lastNonEmpty = i
        if (offset < pos + len) return i
        pos += len
    }
    if (includeTrailingEnd && offset == pos && lastNonEmpty >= 0) {
        return lastNonEmpty
    }
    return null
}
