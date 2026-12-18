//! ネットワークに依存しない更新判定コア。
//!
//! Android の `UpdateDecision.kt` が持っていた「同じバージョン番号でも成果物の中身
//! （SHA-256）が違えば再ビルドとして通知する」判定（issue #31）と、確認間隔のクールダウン
//! 判定を、全プラットフォーム共通の純粋関数として提供する。
//!
//! このモジュールはソケット API を一切使わない。取得（`curl` / Kotlin の `HttpURLConnection`）
//! と適用は呼び出し側の責務で、ここへは取得済みの [`ReleaseInfo`] と手元の成果物ハッシュだけを
//! 渡す（docs/rust-unification.md §5.5）。

use crate::model::{ReleaseAsset, ReleaseInfo};
use crate::parse::{normalize_version, select_apk_asset};

/// 手動／自動を問わず、続けて確認してよい最短間隔（6 時間）。
///
/// Android の `UpdateManager.CHECK_COOLDOWN_MS` と同値。
pub const DEFAULT_CHECK_COOLDOWN_MS: u64 = 6 * 60 * 60 * 1000;

/// 1 リリース分の更新判定結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateEvaluation {
    /// 受け取るべき更新があるか。
    pub available: bool,
    /// バージョン番号は同じで、成果物の中身だけが違う（再ビルド）か。
    pub same_version_rebuild: bool,
    /// 通知済み判定に使うキー（`<tag_name>` または `<tag_name>@<sha256>`）。
    pub notify_key: String,
    /// 対象アセットの SHA-256（小文字 16 進。不明なら `None`）。
    pub asset_sha256: Option<String>,
}

/// リリースを受け取るべきかを判定する。
///
/// 1. バージョン番号（`major.minor.patch`）が上がっていれば更新。改訂番号の接尾辞
///    （`-pre`）は見ないので、端末 `0.3.4` に対して `v0.3.4-pre` は更新ではない。
/// 2. 番号が同じでも、手元の成果物と対象アセットの SHA-256 が両方分かっていて違えば
///    「再ビルド」として更新扱いにする。配布 CI は同じタグの成果物を差し替えることがあるため
///    （issue #31）。
/// 3. どちらかのハッシュが不明なら番号だけで判定する（誤って再インストールを勧めない）。
///
/// `target_asset_name` は比較対象のアセット名（例 `nayuta-linux-x64.tar.gz`）。
/// `None` のときは APK の自動選択（[`select_apk_asset`]）を使う。
pub fn evaluate_release_update(
    current_version: &str,
    current_artifact_sha256: Option<&str>,
    release: &ReleaseInfo,
    target_asset_name: Option<&str>,
) -> UpdateEvaluation {
    let asset_sha256 = target_asset(release, target_asset_name)
        .and_then(|asset| asset.digest.as_deref())
        .and_then(normalize_sha256);
    let notify_key = match &asset_sha256 {
        Some(sha256) => format!("{}@{sha256}", release.tag_name),
        None => release.tag_name.clone(),
    };

    // タグがバージョンとして読めないリリースは判定対象外。
    let Some(release_numbers) = numeric_version(&release.version) else {
        return UpdateEvaluation {
            available: false,
            same_version_rebuild: false,
            notify_key,
            asset_sha256,
        };
    };
    // 端末側の表記が読めないときは `0.0.0` とみなす（Android の `UpdateDecision` と同じ）。
    let current_numbers = numeric_version(current_version).unwrap_or((0, 0, 0));

    if release_numbers > current_numbers {
        return UpdateEvaluation {
            available: true,
            same_version_rebuild: false,
            notify_key,
            asset_sha256,
        };
    }
    if release_numbers < current_numbers {
        return UpdateEvaluation {
            available: false,
            same_version_rebuild: false,
            notify_key,
            asset_sha256,
        };
    }

    // 番号が同じ。中身が違うときだけ「更新あり」にする。
    let rebuild = match (
        current_artifact_sha256.and_then(normalize_sha256),
        asset_sha256.as_deref(),
    ) {
        (Some(local), Some(remote)) => local != remote,
        _ => false,
    };
    UpdateEvaluation {
        available: rebuild,
        same_version_rebuild: rebuild,
        notify_key,
        asset_sha256,
    }
}

/// 前回の確認から `cooldown_ms` 以上経っていれば `true`。
///
/// `last_check_ms == 0` は「一度も確認していない」を表すので常に `true` を返す。
/// 端末の時計が巻き戻って `now_ms < last_check_ms` になっても慌てて確認しない
/// （差分は 0 として扱う）。
pub fn should_check_for_updates(last_check_ms: u64, now_ms: u64, cooldown_ms: u64) -> bool {
    last_check_ms == 0 || now_ms.saturating_sub(last_check_ms) >= cooldown_ms
}

/// 比較対象のアセットを選ぶ。名前指定が無ければ APK の自動選択へフォールバックする。
fn target_asset<'a>(
    release: &'a ReleaseInfo,
    target_asset_name: Option<&str>,
) -> Option<&'a ReleaseAsset> {
    match target_asset_name {
        Some(name) => release.assets.iter().find(|asset| asset.name == name),
        None => select_apk_asset(release),
    }
}

/// バージョン表記から数値部（`major`, `minor`, `patch`）を取り出す。
///
/// 接尾辞（`-pre` / `-rc1`）は無視する。`0.3.4` と `v0.3.4-pre` は同じ数値。
fn numeric_version(raw: &str) -> Option<(u64, u64, u64)> {
    normalize_version(raw).map(|v| (v.major, v.minor, v.patch))
}

/// 手元の成果物ハッシュを小文字 16 進へ揃える。
///
/// 素の 64 桁 16 進と `sha256:` 接頭辞付きの両方を受け付ける。それ以外は `None`。
fn normalize_sha256(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let hex = trimmed
        .split_once(':')
        .map_or(trimmed, |(_, rest)| rest.trim());
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ReleaseAsset;
    use crate::parse::parse_github_releases_list;

    const LOCAL_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const REMOTE_SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn asset(name: &str, digest: Option<&str>) -> ReleaseAsset {
        ReleaseAsset {
            name: name.to_string(),
            download_url: format!("https://github.com/o/r/releases/download/v0.3.4/{name}"),
            size: 1,
            digest: digest.map(str::to_string),
        }
    }

    /// APK 1 本だけを持つリリース。
    fn apk_release(tag: &str, digest: Option<&str>) -> ReleaseInfo {
        ReleaseInfo {
            tag_name: tag.to_string(),
            version: tag.trim_start_matches('v').to_string(),
            title: tag.to_string(),
            body: String::new(),
            html_url: format!("https://github.com/o/r/releases/tag/{tag}"),
            prerelease: tag.contains('-'),
            published_at: String::new(),
            assets: vec![asset("nayuta-0.3.4-release.apk", digest)],
        }
    }

    #[test]
    fn numeric_bump_is_an_update() {
        let release = apk_release("v0.3.5-pre", Some(REMOTE_SHA));
        let eval = evaluate_release_update("0.3.4", Some(LOCAL_SHA), &release, None);
        assert!(eval.available);
        assert!(!eval.same_version_rebuild);
        assert_eq!(eval.notify_key, format!("v0.3.5-pre@{REMOTE_SHA}"));
        assert_eq!(eval.asset_sha256.as_deref(), Some(REMOTE_SHA));

        // 桁上がりも数値で比較する。
        assert!(
            evaluate_release_update("0.3.4", None, &apk_release("v0.10.0-pre", None), None)
                .available
        );
        assert!(
            evaluate_release_update("0.9.9", None, &apk_release("v1.0.0", None), None).available
        );
    }

    #[test]
    fn same_numeric_ignores_prerelease_suffix() {
        // 端末 `0.3.4` に対する `v0.3.4-pre` は数値同一。SemVer の順序では prerelease が
        // 下だが、番号が上がっていないので更新ではない。
        let eval = evaluate_release_update("0.3.4", None, &apk_release("v0.3.4-pre", None), None);
        assert!(!eval.available);
        assert!(!eval.same_version_rebuild);
        // 接尾辞のない正式版でも同じ番号なら更新ではない。
        let stable = evaluate_release_update("0.3.4", None, &apk_release("v0.3.4", None), None);
        assert!(!stable.available);
    }

    #[test]
    fn older_numeric_is_not_an_update() {
        let eval = evaluate_release_update(
            "0.3.4",
            Some(LOCAL_SHA),
            &apk_release("v0.3.3-pre", None),
            None,
        );
        assert!(!eval.available);
        assert!(!eval.same_version_rebuild);
    }

    #[test]
    fn same_version_with_different_digest_is_a_rebuild() {
        let release = apk_release("v0.3.4-pre", Some(REMOTE_SHA));
        let eval = evaluate_release_update("0.3.4", Some(LOCAL_SHA), &release, None);
        assert!(eval.available);
        assert!(eval.same_version_rebuild);
        assert_eq!(eval.notify_key, format!("v0.3.4-pre@{REMOTE_SHA}"));
    }

    #[test]
    fn same_version_with_same_digest_is_up_to_date() {
        for local in [LOCAL_SHA.to_string(), LOCAL_SHA.to_ascii_uppercase()] {
            let release = apk_release("v0.3.4-pre", Some(LOCAL_SHA));
            let eval = evaluate_release_update("0.3.4", Some(local.as_str()), &release, None);
            assert!(!eval.available, "{local} は同じハッシュ");
            assert!(!eval.same_version_rebuild);
        }
    }

    #[test]
    fn unknown_digest_falls_back_to_version_numbers() {
        // 古いリリースは `digest` を持たない。誤って再インストールを勧めない。
        let no_digest = apk_release("v0.3.4-pre", None);
        assert!(!evaluate_release_update("0.3.4", Some(LOCAL_SHA), &no_digest, None).available);
        assert!(
            !evaluate_release_update(
                "0.3.4",
                None,
                &apk_release("v0.3.4-pre", Some(REMOTE_SHA)),
                None
            )
            .available
        );
        // 不正な手元ハッシュも「不明」として扱う。
        let odd_local = "not-a-hash";
        assert!(
            !evaluate_release_update(
                "0.3.4",
                Some(odd_local),
                &apk_release("v0.3.4-pre", Some(REMOTE_SHA)),
                None
            )
            .available
        );
        // 番号が上がっていれば、ハッシュが無くても更新。
        let newer = apk_release("v0.3.5-pre", None);
        let eval = evaluate_release_update("0.3.4", None, &newer, None);
        assert!(eval.available);
        assert_eq!(eval.notify_key, "v0.3.5-pre");
        assert_eq!(eval.asset_sha256, None);
    }

    #[test]
    fn notify_key_appends_digest_to_tag() {
        let with_hash = apk_release("v0.3.4-pre", Some(REMOTE_SHA));
        assert_eq!(
            evaluate_release_update("0.3.4", None, &with_hash, None).notify_key,
            format!("v0.3.4-pre@{REMOTE_SHA}")
        );
        // digest に `sha256:` が付いたままでも正規化して扱う。
        let prefixed_digest = format!("sha256:{}", REMOTE_SHA.to_uppercase());
        let prefixed = apk_release("v0.3.4-pre", Some(prefixed_digest.as_str()));
        assert_eq!(
            evaluate_release_update("0.3.4", None, &prefixed, None).notify_key,
            format!("v0.3.4-pre@{REMOTE_SHA}")
        );
    }

    #[test]
    fn target_asset_name_selects_the_compared_asset() {
        let mut release = apk_release("v0.3.4-pre", Some(REMOTE_SHA));
        release.assets = vec![
            asset("nayuta-linux-x64.tar.gz", Some(LOCAL_SHA)),
            asset("nayuta-0.3.4-release.apk", Some(REMOTE_SHA)),
        ];

        // APK を対象にすれば中身が違うので更新。
        let apk = evaluate_release_update("0.3.4", Some(LOCAL_SHA), &release, None);
        assert!(apk.available);
        assert_eq!(apk.asset_sha256.as_deref(), Some(REMOTE_SHA));

        // tarball を指定すれば手元と同じなので更新ではない。
        let tarball = evaluate_release_update(
            "0.3.4",
            Some(LOCAL_SHA),
            &release,
            Some("nayuta-linux-x64.tar.gz"),
        );
        assert!(!tarball.available);
        assert_eq!(tarball.notify_key, format!("v0.3.4-pre@{LOCAL_SHA}"));

        // 存在しないアセット名ならハッシュ不明として番号だけで判定する。
        let missing = evaluate_release_update("0.3.4", Some(LOCAL_SHA), &release, Some("none.bin"));
        assert!(!missing.available);
        assert_eq!(missing.notify_key, "v0.3.4-pre");
    }

    #[test]
    fn unparsable_release_version_is_not_evaluated() {
        let release = apk_release("not-a-version", None);
        let eval = evaluate_release_update("0.3.4", None, &release, None);
        assert!(!eval.available);
        assert!(!eval.same_version_rebuild);
        // 通知済みキーはタグのまま返す（呼び出し側が落ちないように）。
        assert_eq!(eval.notify_key, "not-a-version");
    }

    #[test]
    fn unparsable_current_version_is_treated_as_zero() {
        let eval = evaluate_release_update("-", None, &apk_release("v0.0.1-pre", None), None);
        assert!(eval.available);
        assert!(
            !evaluate_release_update("-", None, &apk_release("v0.0.0-pre", None), None).available
        );
    }

    #[test]
    fn evaluates_parsed_github_releases_json() {
        let json = format!(
            r#"[
              {{
                "tag_name": "v0.3.5-pre",
                "name": "v0.3.5-pre",
                "html_url": "https://github.com/mineral232323/nayuta/releases/tag/v0.3.5-pre",
                "draft": false,
                "prerelease": true,
                "assets": [
                  {{"name": "nayuta-0.3.5-release.apk", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.5-pre/nayuta-0.3.5-release.apk", "size": 100, "digest": "sha256:{REMOTE_SHA}"}}
                ]
              }}
            ]"#
        );
        let release = parse_github_releases_list(&json, true)
            .unwrap()
            .into_iter()
            .next()
            .expect("リリースが 1 件ある");
        assert_eq!(
            release.assets[0].digest.as_deref(),
            Some(REMOTE_SHA),
            "アセットの digest は小文字 16 進で保持する"
        );
        let eval = evaluate_release_update("0.3.4", Some(LOCAL_SHA), &release, None);
        assert!(eval.available);
        assert!(!eval.same_version_rebuild);
        assert_eq!(eval.notify_key, format!("v0.3.5-pre@{REMOTE_SHA}"));
    }

    #[test]
    fn cooldown_gates_repeated_checks() {
        const COOLDOWN: u64 = DEFAULT_CHECK_COOLDOWN_MS;
        assert_eq!(COOLDOWN, 21_600_000, "6 時間");

        // 一度も確認していない。
        assert!(should_check_for_updates(0, 1_000, COOLDOWN));
        // 直前の確認から間もない。
        assert!(!should_check_for_updates(1_000, 1_000, COOLDOWN));
        assert!(!should_check_for_updates(
            1_000,
            1_000 + COOLDOWN - 1,
            COOLDOWN
        ));
        // ちょうどクールダウン経過。
        assert!(should_check_for_updates(1_000, 1_000 + COOLDOWN, COOLDOWN));
        assert!(should_check_for_updates(
            1_000,
            1_000 + COOLDOWN * 2,
            COOLDOWN
        ));
        // 時計が巻き戻っても確認はしない（差分は 0 扱い）。
        assert!(!should_check_for_updates(10_000, 5_000, COOLDOWN));
        // クールダウン 0 は常に確認する。
        assert!(should_check_for_updates(10_000, 10_000, 0));
    }
}
