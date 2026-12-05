package com.nayuta.ime.update

/**
 * 「このリリースは更新か？」の判定。
 *
 * 1. バージョン番号（`major.minor.patch`）が上がっていれば更新。従来どおり。
 * 2. 番号が同じでも、APK の中身（SHA-256）が違えば更新として扱う。
 *    master に PR がマージされるたび `release.yml` が同じ `vX.Y.Z-pre` の APK を
 *    差し替えるため、番号だけ見ていると「バージョンを上げていない修正」を
 *    受け取れない（issue #31）。
 * 3. どちらかのハッシュが不明（古いリリースなど）なら番号だけで判定する。
 */
object UpdateDecision {

    /**
     * `NayutaSettings.lastNotifiedTag` に保存する値。
     *
     * 同じタグでもビルドが変われば通知し直せるよう、ハッシュを後ろに付ける。
     * ハッシュが不明ならタグだけ。
     */
    fun notifyKey(release: ReleaseInfo): String =
        if (release.apkSha256.isBlank()) {
            release.tagName
        } else {
            "${release.tagName}@${release.apkSha256}"
        }

    /**
     * [release] を受け取るべきか。
     *
     * @param currentVersionName 端末に入っているバージョン名（例 `0.2.18`）
     * @param currentApkSha256 端末に入っている APK の SHA-256（不明なら null）
     */
    fun isUpdateAvailable(
        currentVersionName: String,
        currentApkSha256: String?,
        release: ReleaseInfo,
    ): Boolean {
        val current = SemVer.parse(currentVersionName) ?: SemVer(0, 0, 0)
        if (release.version.isNewerThan(current)) return true
        if (!sameNumeric(release.version, current)) return false
        // 同じ番号。中身が違うときだけ「更新あり」にする。
        return LocalApkDigest.differsFrom(currentApkSha256, release.apkSha256)
    }

    /**
     * バージョン番号は同じで中身だけ違うリリースか（UI の文言切り替えに使う）。
     */
    fun isSameVersionRebuild(currentVersionName: String, release: ReleaseInfo): Boolean {
        val current = SemVer.parse(currentVersionName) ?: return false
        return sameNumeric(release.version, current)
    }

    private fun sameNumeric(a: SemVer, b: SemVer): Boolean =
        a.major == b.major && a.minor == b.minor && a.patch == b.patch
}
