package com.nayuta.ime.update

/**
 * Nayuta のバージョン表記（`v0.2.11-pre` / `0.2.11` など）を扱う値。
 *
 * GitHub のタグは `v<versionName>-pre`、端末内の `versionName` はサフィックスなし、
 * という運用なので「数値部分だけで新旧を判定する」ことを明示的に分けている。
 */
data class SemVer(
    val major: Int,
    val minor: Int,
    val patch: Int,
    val isPrerelease: Boolean = false,
) : Comparable<SemVer> {

    /**
     * 数値部分（major, minor, patch）だけで更新かどうかを判定する。
     *
     * タグ `v0.2.11-pre` と端末の `0.2.11` は数値が同じなので「更新なし」。
     * サフィックスの有無で勝手に新しくならないようにしている。
     */
    fun isNewerThan(current: SemVer): Boolean = compareNumeric(this, current) > 0

    /**
     * 数値部分を優先して比較し、同じ数値なら正式版をプレリリースより上位にする。
     * リリース一覧から最新を選ぶときに使う。
     */
    override fun compareTo(other: SemVer): Int {
        val numeric = compareNumeric(this, other)
        if (numeric != 0) return numeric
        // 正式版（isPrerelease == false）のほうを大きくする。
        return when {
            isPrerelease == other.isPrerelease -> 0
            isPrerelease -> -1
            else -> 1
        }
    }

    override fun toString(): String =
        "$major.$minor.$patch" + if (isPrerelease) "-pre" else ""

    companion object {
        /** `v` 任意 + 数値 3 つ + 任意の `-suffix`。 */
        private val PATTERN = Regex("^[vV]?(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?$")

        private fun compareNumeric(a: SemVer, b: SemVer): Int {
            if (a.major != b.major) return a.major.compareTo(b.major)
            if (a.minor != b.minor) return a.minor.compareTo(b.minor)
            return a.patch.compareTo(b.patch)
        }

        /** パースできなければ null（例外は投げない）。 */
        fun parse(text: String): SemVer? {
            val match = PATTERN.matchEntire(text.trim()) ?: return null
            val major = match.groupValues[1].toIntOrNull() ?: return null
            val minor = match.groupValues[2].toIntOrNull() ?: return null
            val patch = match.groupValues[3].toIntOrNull() ?: return null
            val suffix = match.groupValues[4]
            return SemVer(
                major = major,
                minor = minor,
                patch = patch,
                isPrerelease = suffix.isNotEmpty(),
            )
        }
    }
}
