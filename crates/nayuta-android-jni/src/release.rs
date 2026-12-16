//! アップデート判定の JNI 向け JSON 化。
//!
//! `docs/rust-unification.md` §5.5 の 2 層分離に従い、**取得は Kotlin**
//! （`UpdateClient.kt` の `HttpURLConnection`）が行い、ここは
//! `nayuta-updater` の純粋判定コア
//! （[`parse_github_releases_list`] / [`evaluate_release_update`] /
//! [`should_check_for_updates`] / [`is_allowed_release_url`]）を JSON へ写すだけ。
//!
//! `libnayuta_android.so` には HTTP / TLS クライアントを一切リンクしない。
//! `nayuta-updater` の `install`（外部 `curl` を起動する層）もここからは呼ばない。

use nayuta_updater::{
    evaluate_release_update, parse_github_releases_list, select_apk_asset,
    should_check_for_updates, ReleaseInfo, UpdateEvaluation, DEFAULT_CHECK_COOLDOWN_MS,
};
use serde_json::json;

pub use nayuta_updater::is_allowed_release_url;

/// `nativeEvaluateReleaseUpdateJson` の本体。
///
/// `releases_json` は GitHub API の `/releases`（配列）と `/releases/latest`
/// （単一オブジェクト）のどちらでもよい。 パース失敗・API エラー応答でも
/// 同じキー構成の JSON を返す（`available = false` + `error`）。
pub fn evaluate_release_update_json(
    releases_json: &str,
    current_version: &str,
    current_apk_sha256: Option<&str>,
    include_prereleases: bool,
) -> String {
    match evaluate(
        releases_json,
        current_version,
        current_apk_sha256,
        include_prereleases,
    ) {
        Ok(json) => json,
        Err(error) => result_json(Some(&error)),
    }
}

fn evaluate(
    releases_json: &str,
    current_version: &str,
    current_apk_sha256: Option<&str>,
    include_prereleases: bool,
) -> Result<String, String> {
    let payload = normalize_payload(releases_json)?;
    let releases =
        parse_github_releases_list(&payload, include_prereleases).map_err(|e| e.to_string())?;

    // 公開順（新しい順）。更新対象が無ければ先頭（最新）を情報表示用に返す。
    let mut chosen: Option<(usize, UpdateEvaluation)> = None;
    for (index, release) in releases.iter().enumerate() {
        let evaluation =
            evaluate_release_update(current_version, current_apk_sha256, release, None);
        let available = evaluation.available;
        if chosen.is_none() || available {
            chosen = Some((index, evaluation));
        }
        if available {
            break;
        }
    }

    match chosen {
        Some((index, evaluation)) => Ok(release_json(&releases[index], &evaluation)),
        None => Ok(result_json(None)),
    }
}

/// `/releases/latest` の単一オブジェクトを配列へ包む。
///
/// GitHub API のエラー応答（`{"message": "Not Found"}`）は、その `message` を
/// そのまま理由として返す。
fn normalize_payload(releases_json: &str) -> Result<String, String> {
    let trimmed = releases_json.trim();
    if trimmed.is_empty() {
        return Err("empty releases JSON".to_string());
    }
    if !trimmed.starts_with('{') {
        return Ok(trimmed.to_string());
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let looks_like_release = value.get("tag_name").is_some() || value.get("assets").is_some();
        if !looks_like_release {
            if let Some(message) = value.get("message").and_then(|m| m.as_str()) {
                return Err(message.to_string());
            }
        }
    }
    Ok(format!("[{trimmed}]"))
}

/// 1 リリース分の結果 JSON（キー構成は `error_json` と同一）。
fn release_json(release: &ReleaseInfo, evaluation: &UpdateEvaluation) -> String {
    let apk = select_apk_asset(release);
    json!({
        "available": evaluation.available,
        "is_same_version_rebuild": evaluation.same_version_rebuild,
        "tag_name": release.tag_name,
        "version": release.version,
        "name": release.title,
        "body": release.body,
        "html_url": release.html_url,
        "apk_name": apk.map(|asset| asset.name.clone()),
        "apk_download_url": apk.map(|asset| asset.download_url.clone()),
        "apk_size_bytes": apk.map(|asset| asset.size),
        "apk_sha256": evaluation.asset_sha256,
        "notify_key": evaluation.notify_key,
        "error": serde_json::Value::Null,
    })
    .to_string()
}

/// 失敗・更新なしの結果 JSON。
///
/// `error` が `None` なら「リリースが 1 件も無い（更新なし）」を表す。
fn result_json(error: Option<&str>) -> String {
    json!({
        "available": false,
        "is_same_version_rebuild": false,
        "tag_name": "",
        "version": "",
        "name": "",
        "body": "",
        "html_url": "",
        "apk_name": serde_json::Value::Null,
        "apk_download_url": serde_json::Value::Null,
        "apk_size_bytes": serde_json::Value::Null,
        "apk_sha256": serde_json::Value::Null,
        "notify_key": "",
        "error": error,
    })
    .to_string()
}

/// `nativeShouldCheckUpdates` の本体（6 時間クールダウン）。
///
/// `last_checked_ms == 0` は「未確認」なので常に `true`。 端末の時計が巻き戻っても
/// 差分は 0 として扱う（[`should_check_for_updates`] と同じ）。
pub fn should_check_updates(last_checked_ms: u64, now_ms: u64) -> bool {
    should_check_for_updates(last_checked_ms, now_ms, DEFAULT_CHECK_COOLDOWN_MS)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCAL_SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const REMOTE_SHA: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn releases_array(tag: &str, digest: &str) -> String {
        format!(
            r#"[
              {{
                "tag_name": "{tag}",
                "name": "Nayuta {tag}",
                "body": "リリースノート",
                "html_url": "https://github.com/mineral232323/nayuta/releases/tag/{tag}",
                "draft": false,
                "prerelease": true,
                "assets": [
                  {{"name": "nayuta-{tag}-release.apk",
                    "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/{tag}/nayuta-{tag}-release.apk",
                    "size": 12345,
                    "digest": "sha256:{digest}"}}
                ]
              }}
            ]"#
        )
    }

    fn parse(json: &str) -> serde_json::Value {
        serde_json::from_str(json).expect("JSON として読める")
    }

    #[test]
    fn newer_release_is_reported_with_every_field() {
        let json = evaluate_release_update_json(
            &releases_array("v0.3.5-pre", REMOTE_SHA),
            "0.3.4",
            Some(LOCAL_SHA),
            true,
        );
        let value = parse(&json);
        assert_eq!(value["available"], true);
        assert_eq!(value["is_same_version_rebuild"], false);
        assert_eq!(value["tag_name"], "v0.3.5-pre");
        assert_eq!(value["version"], "0.3.5-pre");
        assert_eq!(value["name"], "Nayuta v0.3.5-pre");
        assert_eq!(value["body"], "リリースノート");
        assert_eq!(
            value["html_url"],
            "https://github.com/mineral232323/nayuta/releases/tag/v0.3.5-pre"
        );
        assert_eq!(value["apk_name"], "nayuta-v0.3.5-pre-release.apk");
        assert!(value["apk_download_url"]
            .as_str()
            .unwrap()
            .ends_with("nayuta-v0.3.5-pre-release.apk"));
        assert_eq!(value["apk_size_bytes"], 12345);
        assert_eq!(value["apk_sha256"], REMOTE_SHA);
        assert_eq!(value["notify_key"], format!("v0.3.5-pre@{REMOTE_SHA}"));
        assert!(value["error"].is_null());
    }

    #[test]
    fn same_version_rebuild_is_detected() {
        let json = evaluate_release_update_json(
            &releases_array("v0.3.4", REMOTE_SHA),
            "0.3.4",
            Some(LOCAL_SHA),
            true,
        );
        let value = parse(&json);
        assert_eq!(value["available"], true);
        assert_eq!(value["is_same_version_rebuild"], true);
        assert_eq!(value["notify_key"], format!("v0.3.4@{REMOTE_SHA}"));
    }

    #[test]
    fn same_version_with_same_digest_is_up_to_date() {
        let json = evaluate_release_update_json(
            &releases_array("v0.3.4", LOCAL_SHA),
            "0.3.4",
            Some(LOCAL_SHA),
            true,
        );
        let value = parse(&json);
        assert_eq!(value["available"], false);
        assert_eq!(value["is_same_version_rebuild"], false);
        // 情報表示用にタグは残す。
        assert_eq!(value["tag_name"], "v0.3.4");
        assert!(value["error"].is_null());
    }

    #[test]
    fn single_object_payload_is_accepted_like_the_latest_endpoint() {
        let array = releases_array("v0.3.5-pre", REMOTE_SHA);
        let single = array.trim().trim_start_matches('[').trim_end_matches(']');
        let json = evaluate_release_update_json(single, "0.3.4", None, true);
        assert_eq!(parse(&json)["available"], true);
        // 配列経由と同じ結果になる。
        assert_eq!(
            json,
            evaluate_release_update_json(&array, "0.3.4", None, true)
        );
    }

    #[test]
    fn prereleases_are_filtered_out_when_disabled() {
        let json = evaluate_release_update_json(
            &releases_array("v0.3.5-pre", REMOTE_SHA),
            "0.3.4",
            None,
            false,
        );
        let value = parse(&json);
        assert_eq!(value["available"], false);
        assert_eq!(value["tag_name"], "");
        assert!(value["error"].is_null());
    }

    #[test]
    fn empty_list_is_not_an_error() {
        let json = evaluate_release_update_json("[]", "0.3.4", None, true);
        let value = parse(&json);
        assert_eq!(value["available"], false);
        assert_eq!(value["tag_name"], "");
        assert!(value["error"].is_null());
    }

    #[test]
    fn api_error_message_becomes_the_error_field() {
        let json = evaluate_release_update_json(
            r#"{"message":"API rate limit exceeded"}"#,
            "0.3.4",
            None,
            true,
        );
        let value = parse(&json);
        assert_eq!(value["available"], false);
        assert_eq!(value["error"], "API rate limit exceeded");
    }

    #[test]
    fn broken_json_reports_the_parse_error_and_keeps_the_shape() {
        let json = evaluate_release_update_json("{not json", "0.3.4", None, true);
        let value = parse(&json);
        assert_eq!(value["available"], false);
        assert!(value["error"].as_str().is_some_and(|e| !e.is_empty()));
        // どの失敗でも全キーが揃っている。
        for key in [
            "available",
            "is_same_version_rebuild",
            "tag_name",
            "version",
            "name",
            "body",
            "html_url",
            "apk_name",
            "apk_download_url",
            "apk_size_bytes",
            "apk_sha256",
            "notify_key",
            "error",
        ] {
            assert!(value.get(key).is_some(), "{key} が無い");
        }
    }

    #[test]
    fn empty_input_is_an_error_not_a_panic() {
        let value = parse(&evaluate_release_update_json("   ", "0.3.4", None, true));
        assert_eq!(value["available"], false);
        assert!(value["error"].is_string());
    }

    #[test]
    fn cooldown_matches_the_six_hour_rule() {
        assert!(should_check_updates(0, 1_000));
        assert!(!should_check_updates(1_000, 1_000));
        assert!(should_check_updates(
            1_000,
            1_000 + DEFAULT_CHECK_COOLDOWN_MS
        ));
        assert!(!should_check_updates(
            1_000,
            1_000 + DEFAULT_CHECK_COOLDOWN_MS - 1
        ));
        // 時計の巻き戻しでは確認しない。
        assert!(!should_check_updates(10_000, 5_000));
    }

    #[test]
    fn release_urls_are_restricted() {
        assert!(is_allowed_release_url(
            "https://github.com/mineral232323/nayuta/releases/tag/v0.3.4"
        ));
        assert!(!is_allowed_release_url("http://github.com/x/y/releases"));
        assert!(!is_allowed_release_url(
            "https://evil.example/releases/tag/v1"
        ));
    }

    #[test]
    fn error_json_str_keeps_the_error_message() {
        let value = parse(&result_json(Some("boom")));
        assert_eq!(value["error"], "boom");
        assert_eq!(value["available"], false);
    }
}
