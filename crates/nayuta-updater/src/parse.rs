//! Pure parsers and verification helpers for versions, GitHub Releases, Atom feeds, and SHA-256.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use semver::Version;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::install::select_assets_for_install;
use crate::model::{
    InstallKind, ReleaseAsset, ReleaseInfo, Result, UpdateError, LINUX_CHECKSUM_ASSET,
    LINUX_TARBALL_ASSET, WINDOWS_CHECKSUM_ASSET, WINDOWS_INSTALLER_ASSET, WINDOWS_ZIP_ASSET,
};

/// Parses a tag or version string (stripping an optional leading `v`/`V`) into SemVer.
pub fn normalize_version(raw: &str) -> Option<Version> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    if trimmed.is_empty() {
        return None;
    }
    Version::parse(trimmed).ok()
}

/// Returns `true` when `candidate` is strictly newer than `current` according to SemVer.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (normalize_version(current), normalize_version(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

#[derive(Debug, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
    /// `"sha256:<64 桁の 16 進>"` 形式。古いリリースでは存在しない。
    #[serde(default)]
    digest: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    html_url: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

/// Parses the JSON array returned by `/repos/{owner}/{repo}/releases` and picks the highest SemVer.
pub fn parse_github_releases_json(
    json: &str,
    include_prereleases: bool,
) -> Result<Option<ReleaseInfo>> {
    let candidates = collect_release_candidates(json, include_prereleases)?;
    Ok(pick_highest_release(candidates))
}

/// 公開されているリリースを新しい順のまま全件返す。
///
/// `parse_github_releases_json` が SemVer 最大の 1 件だけを返すのに対し、こちらは呼び出し側が
/// 独自の条件（配布アセットの有無など）で絞り込むために使う。
pub fn parse_github_releases_list(
    json: &str,
    include_prereleases: bool,
) -> Result<Vec<ReleaseInfo>> {
    let candidates = collect_release_candidates(json, include_prereleases)?;
    Ok(candidates.into_iter().map(|(_, info)| info).collect())
}

/// `install_kind` 向けの配布アセットを持つリリースだけを候補にして SemVer 最大の 1 件を返す。
///
/// 統合リポジトリには Android 専用リリース（APK のみ）と統合リリース（APK + Linux + Windows）が
/// 混在するため、アセットを持たないリリースを最新版として採用しないようにする。
/// `InstallKind::Unsupported` はプラットフォーム判定ができないのでアセットで絞らない。
pub fn parse_github_releases_json_for_install(
    json: &str,
    include_prereleases: bool,
    install_kind: &InstallKind,
) -> Result<Option<ReleaseInfo>> {
    let candidates = collect_release_candidates(json, include_prereleases)?
        .into_iter()
        .filter(|(_, rel)| release_supports_install(rel, install_kind));
    Ok(pick_highest_release(candidates))
}

/// `release` が `install_kind` 向けのダウンロード対象アセットを持つか。
pub fn release_supports_install(release: &ReleaseInfo, install_kind: &InstallKind) -> bool {
    if matches!(install_kind, InstallKind::Unsupported { .. }) {
        return true;
    }
    select_assets_for_install(release, install_kind).0.is_some()
}

/// GitHub アセットの `digest`（例 `sha256:0123abcd...`）を小文字 16 進の SHA-256 へ正規化する。
///
/// 接頭辞 `sha256:` は大文字小文字を無視して受け付ける。`sha512:` などの未対応アルゴリズム、
/// 64 桁でない値、16 進以外の文字を含む値は「不明」として `None` を返す
/// （呼び出し側はバージョン番号だけの判定に戻す）。
pub fn parse_sha256_digest(raw: &str) -> Option<String> {
    let (algorithm, hex) = raw.trim().split_once(':')?;
    if !algorithm.trim().eq_ignore_ascii_case("sha256") {
        return None;
    }
    normalize_sha256_hex(hex)
}

/// 64 桁の 16 進文字列を小文字へ正規化する。長さ違い・16 進以外は `None`。
fn normalize_sha256_hex(raw: &str) -> Option<String> {
    let hex = raw.trim();
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

/// リリースから APK 配布アセットを選ぶ。
///
/// CI は署名済みの `nayuta-<version>-release.apk` と素の `nayuta-<version>.apk` を作るため、
/// `-release.apk` を優先し、無ければ最初の `.apk` を返す。いずれも `https` かつ許可ホスト
/// （`github.com` / `api.github.com` / `*.githubusercontent.com`）の URL だけを対象にする
/// （API が返す URL をそのまま信頼しない）。
pub fn select_apk_asset(release: &ReleaseInfo) -> Option<&ReleaseAsset> {
    let candidates: Vec<&ReleaseAsset> = release
        .assets
        .iter()
        .filter(|asset| asset.name.ends_with(".apk") && is_allowed_apk_url(&asset.download_url))
        .collect();
    candidates
        .iter()
        .find(|asset| asset.name.ends_with("-release.apk"))
        .copied()
        .or_else(|| candidates.first().copied())
}

/// APK のダウンロード先として許可してよい URL か。
///
/// `https` のみを許し、ホストは `github.com` / `api.github.com` /
/// `*.githubusercontent.com` に限定する。
fn is_allowed_apk_url(url: &str) -> bool {
    https_host(url).is_some_and(is_allowed_host)
}

/// アプリから開いてよいリリースページ / ダウンロード URL か。
///
/// Android の `UpdateNotifier` / `SettingsActivity` が通知や「Releases を開く」から
/// ブラウザを起動する前に、必ずこの関数で検証する（`UpdateUrls.kt` 相当）。
///
/// * スキームは `https` のみ（`http` / `file` / `intent` は不可）
/// * ホストは `github.com` / `api.github.com` / `*.githubusercontent.com`
/// * `github.com` と `api.github.com` はパスもリリース関連（`/releases` か `/repos/`）に限る。
///   成果物の実体を配る `*.githubusercontent.com` はパスに `/releases` を含まないため、
///   ホストの許可だけで判定する（APK の自動選択と同じ基準）。
pub fn is_allowed_release_url(url: &str) -> bool {
    let Some(host) = https_host(url) else {
        return false;
    };
    if !is_allowed_host(host) {
        return false;
    }
    if host.to_ascii_lowercase().ends_with(".githubusercontent.com") {
        return true;
    }
    let lower = url.to_ascii_lowercase();
    lower.contains("/releases") || lower.contains("/repos/")
}

/// `https://` の URL からホスト部（ポート・認証情報を除く）を取り出す。
fn https_host(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    // 認証情報（`user:pass@`）とポートはホスト判定に含めない。
    let host_port = authority.rsplit('@').next().unwrap_or_default();
    Some(host_port.split(':').next().unwrap_or_default())
}

/// リリース配布物を置いてよいホストか。
fn is_allowed_host(host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    host == "github.com" || host == "api.github.com" || host.ends_with(".githubusercontent.com")
}

/// GitHub Releases JSON を SemVer へ正規化した組のリストへ変換する（公開順を保つ）。
fn collect_release_candidates(
    json: &str,
    include_prereleases: bool,
) -> Result<Vec<(Version, ReleaseInfo)>> {
    let releases: Vec<GithubRelease> =
        serde_json::from_str(json).map_err(|e| UpdateError::Parse(e.to_string()))?;

    let candidates = releases
        .into_iter()
        .filter(|rel| !rel.draft)
        .filter(|rel| include_prereleases || !rel.prerelease)
        .filter_map(|rel| {
            let ver = normalize_version(&rel.tag_name)?;
            let version = ver.to_string();
            let title = rel
                .name
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| rel.tag_name.clone());
            let info = ReleaseInfo {
                tag_name: rel.tag_name,
                version,
                title,
                body: rel.body.unwrap_or_default(),
                html_url: rel.html_url,
                prerelease: rel.prerelease,
                published_at: rel.published_at.unwrap_or_default(),
                assets: rel
                    .assets
                    .into_iter()
                    .map(|a| ReleaseAsset {
                        name: a.name,
                        download_url: a.browser_download_url,
                        size: a.size,
                        digest: a.digest.as_deref().and_then(parse_sha256_digest),
                    })
                    .collect(),
            };
            Some((ver, info))
        });

    Ok(candidates.collect())
}

/// Parses GitHub's `releases.atom` feed as a rate-limit-free fallback.
///
/// Since the Atom feed does not distinguish pre-releases explicitly, tags containing `-` (such as
/// `v0.1.6-pre`) are treated as pre-releases.
pub fn parse_releases_atom_feed(
    xml: &str,
    repo: &str,
    github_base: &str,
    include_prereleases: bool,
) -> Result<Option<ReleaseInfo>> {
    let base = github_base.trim_end_matches('/');
    let mut candidates = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<entry>") {
        let after_start = &rest[start + "<entry>".len()..];
        let Some(end) = after_start.find("</entry>") else {
            break;
        };
        let entry = &after_start[..end];
        rest = &after_start[end + "</entry>".len()..];

        let Some(tag) = extract_tag_from_atom_entry(entry) else {
            continue;
        };
        let prerelease = tag.contains('-');
        if !include_prereleases && prerelease {
            continue;
        }
        let Some(ver) = normalize_version(&tag) else {
            continue;
        };
        let version = ver.to_string();
        let title = extract_xml_tag(entry, "title").unwrap_or_else(|| tag.clone());
        let published_at = extract_xml_tag(entry, "updated").unwrap_or_default();
        let html_url = format!("{base}/{repo}/releases/tag/{tag}");
        let dl_prefix = format!("{base}/{repo}/releases/download/{tag}");
        let deb_name = format!("nayuta_{version}_amd64.deb");

        let assets = [
            LINUX_TARBALL_ASSET,
            deb_name.as_str(),
            LINUX_CHECKSUM_ASSET,
            WINDOWS_INSTALLER_ASSET,
            WINDOWS_ZIP_ASSET,
            WINDOWS_CHECKSUM_ASSET,
        ]
        .into_iter()
        .map(|name| ReleaseAsset {
            name: name.to_string(),
            download_url: format!("{dl_prefix}/{name}"),
            size: 0,
            digest: None,
        })
        .collect();

        candidates.push((
            ver,
            ReleaseInfo {
                tag_name: tag,
                version,
                title,
                body: String::new(),
                html_url,
                prerelease,
                published_at,
                assets,
            },
        ));
    }
    Ok(pick_highest_release(candidates))
}

fn pick_highest_release(
    items: impl IntoIterator<Item = (Version, ReleaseInfo)>,
) -> Option<ReleaseInfo> {
    items
        .into_iter()
        .max_by(|(a, _), (b, _)| a.cmp(b))
        .map(|(_, info)| info)
}

fn extract_tag_from_atom_entry(entry: &str) -> Option<String> {
    let marker = "releases/tag/";
    let idx = entry.find(marker)?;
    let tail = &entry[idx + marker.len()..];
    let end = tail
        .find(['"', '<', '\'', '&', '\n', '\r', ' '])
        .unwrap_or(tail.len());
    let tag = tail[..end].trim();
    if tag.is_empty() {
        None
    } else {
        Some(tag.to_string())
    }
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)?;
    Some(xml[start..start + end].trim().to_string())
}

/// Extracts the expected lowercase SHA-256 hex digest for `target_filename` from a `SHA256SUMS`
/// manifest (`<hash>  <filename>` or `<hash> *<filename>`).
pub fn parse_sha256sums(text: &str, target_filename: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let hash = parts.next()?.trim();
        let rest = parts.next()?.trim().trim_start_matches('*');
        let basename = rest.rsplit(['/', '\\']).next().unwrap_or(rest);
        if basename != target_filename && rest != target_filename {
            continue;
        }
        if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

/// Computes the SHA-256 digest of `path` and verifies it matches `expected_hex`.
pub fn verify_sha256_file(path: &Path, expected_hex: &str) -> Result<()> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    let expected = expected_hex.trim().to_ascii_lowercase();
    if actual != expected {
        return Err(UpdateError::ChecksumMismatch {
            file: path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("asset")
                .to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

/// Validates that `url` uses HTTPS (unless matching an explicit test `allowed_insecure_base`).
pub(crate) fn validate_download_url(url: &str, allowed_insecure_base: Option<&str>) -> Result<()> {
    if url.starts_with("https://") {
        return Ok(());
    }
    if let Some(base) = allowed_insecure_base {
        if !base.is_empty() && url.starts_with(base) {
            return Ok(());
        }
    }
    Err(UpdateError::UnsafeUrl(url.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_handles_tags_and_prereleases() {
        assert!(is_newer_version("0.1.0", "v0.1.6-pre"));
        assert!(is_newer_version("v0.1.6-pre", "v0.1.7-pre"));
        assert!(is_newer_version("0.1.6-pre", "v0.1.6"));
        assert!(is_newer_version("0.0.0-dev", "v0.1.6-pre"));
        assert!(!is_newer_version("0.1.6-pre", "v0.1.6-pre"));
        assert!(!is_newer_version("0.1.7", "v0.1.6-pre"));
        assert!(!is_newer_version("invalid", "v0.1.6-pre"));
    }

    #[test]
    fn parses_github_releases_json_respecting_drafts_and_prereleases() {
        let json = r#"[
          {
            "tag_name": "v0.1.7-pre",
            "name": "v0.1.7-pre",
            "body": "notes 1.7",
            "html_url": "https://github.com/o/r/releases/tag/v0.1.7-pre",
            "draft": false,
            "prerelease": true,
            "published_at": "2026-12-06T00:00:00Z",
            "assets": [
              {"name": "nayuta-linux-x64.tar.gz", "browser_download_url": "https://github.com/o/r/releases/download/v0.1.7-pre/nayuta-linux-x64.tar.gz", "size": 123}
            ]
          },
          {
            "tag_name": "v0.2.0",
            "name": "v0.2.0",
            "body": "draft",
            "html_url": "https://github.com/o/r/releases/tag/v0.2.0",
            "draft": true,
            "prerelease": false,
            "published_at": "2026-12-06T01:00:00Z",
            "assets": []
          },
          {
            "tag_name": "v0.1.5",
            "name": "v0.1.5",
            "body": "stable",
            "html_url": "https://github.com/o/r/releases/tag/v0.1.5",
            "draft": false,
            "prerelease": false,
            "published_at": "2026-12-01T00:00:00Z",
            "assets": []
          }
        ]"#;

        let with_pre = parse_github_releases_json(json, true).unwrap().unwrap();
        assert_eq!(with_pre.tag_name, "v0.1.7-pre");
        assert_eq!(with_pre.version, "0.1.7-pre");
        assert_eq!(with_pre.assets.len(), 1);

        let stable_only = parse_github_releases_json(json, false).unwrap().unwrap();
        assert_eq!(stable_only.tag_name, "v0.1.5");
        assert!(!stable_only.prerelease);
    }

    /// 統合リポジトリの実際の並び: Android 専用の `v0.3.1-pre`（APK のみ）が、
    /// Linux/Windows 配布物を含む統合リリース `v0.3.0-pre` より新しい位置にある。
    const MIXED_RELEASES_JSON: &str = r#"[
      {
        "tag_name": "v0.3.1-pre",
        "name": "v0.3.1-pre",
        "body": "android only",
        "html_url": "https://github.com/mineral232323/nayuta/releases/tag/v0.3.1-pre",
        "draft": false,
        "prerelease": true,
        "published_at": "2026-12-10T00:00:00Z",
        "assets": [
          {"name": "nayuta-0.3.1-pre.apk", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.1-pre/nayuta-0.3.1-pre.apk", "size": 100}
        ]
      },
      {
        "tag_name": "v0.3.0-pre",
        "name": "v0.3.0-pre（統合）",
        "body": "desktop + android",
        "html_url": "https://github.com/mineral232323/nayuta/releases/tag/v0.3.0-pre",
        "draft": false,
        "prerelease": true,
        "published_at": "2026-12-09T00:00:00Z",
        "assets": [
          {"name": "nayuta-0.3.0-pre.apk", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/nayuta-0.3.0-pre.apk", "size": 100},
          {"name": "nayuta-linux-x64.tar.gz", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/nayuta-linux-x64.tar.gz", "size": 200},
          {"name": "nayuta_0.3.0-pre_amd64.deb", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/nayuta_0.3.0-pre_amd64.deb", "size": 300},
          {"name": "SHA256SUMS-linux.txt", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/SHA256SUMS-linux.txt", "size": 10},
          {"name": "NayutaSetup-x64.exe", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/NayutaSetup-x64.exe", "size": 400},
          {"name": "nayuta-windows-x64.zip", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/nayuta-windows-x64.zip", "size": 500},
          {"name": "SHA256SUMS-windows.txt", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.3.0-pre/SHA256SUMS-windows.txt", "size": 11}
        ]
      },
      {
        "tag_name": "v0.2.24-pre",
        "name": "v0.2.24-pre",
        "body": "legacy android only",
        "html_url": "https://github.com/mineral232323/nayuta/releases/tag/v0.2.24-pre",
        "draft": false,
        "prerelease": true,
        "published_at": "2026-12-01T00:00:00Z",
        "assets": [
          {"name": "nayuta-0.2.24-pre.apk", "browser_download_url": "https://github.com/mineral232323/nayuta/releases/download/v0.2.24-pre/nayuta-0.2.24-pre.apk", "size": 90}
        ]
      }
    ]"#;

    fn desktop_kinds() -> Vec<InstallKind> {
        vec![
            InstallKind::LinuxUserTarball {
                prefix: std::path::PathBuf::from("/home/u/.local"),
            },
            InstallKind::LinuxSystemTarball {
                prefix: std::path::PathBuf::from("/usr/local"),
            },
            InstallKind::LinuxDeb,
            InstallKind::WindowsInnoSetup {
                install_dir: std::path::PathBuf::from(r"C:\Program Files\Nayuta"),
            },
            InstallKind::WindowsPortable {
                install_dir: std::path::PathBuf::from(r"D:\nayuta"),
            },
        ]
    }

    #[test]
    fn install_filtered_parse_skips_android_only_releases() {
        for kind in desktop_kinds() {
            let picked = parse_github_releases_json_for_install(MIXED_RELEASES_JSON, true, &kind)
                .unwrap()
                .unwrap();
            assert_eq!(
                picked.tag_name, "v0.3.0-pre",
                "{kind:?} は Android 専用の v0.3.1-pre を飛ばして統合リリースを選ぶ"
            );
        }
    }

    #[test]
    fn unfiltered_parse_still_returns_highest_semver() {
        let latest = parse_github_releases_json(MIXED_RELEASES_JSON, true)
            .unwrap()
            .unwrap();
        assert_eq!(latest.tag_name, "v0.3.1-pre");

        let all = parse_github_releases_list(MIXED_RELEASES_JSON, true).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(
            all.iter().map(|r| r.tag_name.as_str()).collect::<Vec<_>>(),
            vec!["v0.3.1-pre", "v0.3.0-pre", "v0.2.24-pre"]
        );

        // プラットフォーム判定ができない場合はアセットで絞らない（従来動作の維持）。
        let unsupported = InstallKind::Unsupported {
            os: "freebsd".to_string(),
        };
        let picked =
            parse_github_releases_json_for_install(MIXED_RELEASES_JSON, true, &unsupported)
                .unwrap()
                .unwrap();
        assert_eq!(picked.tag_name, "v0.3.1-pre");
    }

    #[test]
    fn unified_release_provides_assets_for_every_install_kind() {
        let unified = parse_github_releases_list(MIXED_RELEASES_JSON, true)
            .unwrap()
            .into_iter()
            .find(|r| r.tag_name == "v0.3.0-pre")
            .expect("統合リリースが JSON に含まれる");

        let expected = [
            ("nayuta-linux-x64.tar.gz", "SHA256SUMS-linux.txt"),
            ("nayuta-linux-x64.tar.gz", "SHA256SUMS-linux.txt"),
            ("nayuta_0.3.0-pre_amd64.deb", "SHA256SUMS-linux.txt"),
            ("NayutaSetup-x64.exe", "SHA256SUMS-windows.txt"),
            ("nayuta-windows-x64.zip", "SHA256SUMS-windows.txt"),
        ];
        for (kind, (asset, sums)) in desktop_kinds().into_iter().zip(expected) {
            let (picked, checksum) = select_assets_for_install(&unified, &kind);
            assert_eq!(picked.unwrap().name, asset, "{kind:?}");
            assert_eq!(checksum.unwrap().name, sums, "{kind:?}");
            assert!(release_supports_install(&unified, &kind), "{kind:?}");
        }
    }

    #[test]
    fn parses_atom_feed_fallback() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>tag:github.com,2008:Repository/1/v0.1.6-pre</id>
            <updated>2026-12-05T10:00:00Z</updated>
            <link rel="alternate" type="text/html" href="https://github.com/mineral232323/nayuta-desktop/releases/tag/v0.1.6-pre"/>
            <title>v0.1.6-pre</title>
          </entry>
          <entry>
            <id>tag:github.com,2008:Repository/1/v0.1.5</id>
            <updated>2026-12-01T10:00:00Z</updated>
            <link rel="alternate" type="text/html" href="https://github.com/mineral232323/nayuta-desktop/releases/tag/v0.1.5"/>
            <title>v0.1.5</title>
          </entry>
        </feed>"#;

        let pre = parse_releases_atom_feed(
            xml,
            "mineral232323/nayuta-desktop",
            "https://github.com",
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(pre.tag_name, "v0.1.6-pre");
        assert!(pre.prerelease);
        assert!(pre
            .assets
            .iter()
            .any(|a| a.name == "nayuta-linux-x64.tar.gz"
                && a.download_url == "https://github.com/mineral232323/nayuta-desktop/releases/download/v0.1.6-pre/nayuta-linux-x64.tar.gz"));

        let stable = parse_releases_atom_feed(
            xml,
            "mineral232323/nayuta-desktop",
            "https://github.com",
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(stable.tag_name, "v0.1.5");
        assert!(!stable.prerelease);
    }

    #[test]
    fn parses_and_verifies_sha256sums() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("nayuta-linux-x64.tar.gz");
        std::fs::write(&file, b"hello nayuta").unwrap();

        let expected = hex::encode(Sha256::digest(b"hello nayuta"));
        let manifest = format!(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  other.deb\n\
             {expected}  dist/nayuta-linux-x64.tar.gz\n"
        );
        let parsed = parse_sha256sums(&manifest, "nayuta-linux-x64.tar.gz").unwrap();
        assert_eq!(parsed, expected);
        assert!(verify_sha256_file(&file, &parsed).is_ok());

        let wrong = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        assert!(matches!(
            verify_sha256_file(&file, wrong),
            Err(UpdateError::ChecksumMismatch { .. })
        ));
    }

    /// アセットを指定して組み立てる（APK 選定のテスト用）。
    fn release_with_assets(assets: Vec<(&str, &str, Option<&str>)>) -> ReleaseInfo {
        ReleaseInfo {
            tag_name: "v0.3.4-pre".to_string(),
            version: "0.3.4-pre".to_string(),
            title: "v0.3.4-pre".to_string(),
            body: String::new(),
            html_url: "https://github.com/mineral232323/nayuta/releases/tag/v0.3.4-pre".to_string(),
            prerelease: true,
            published_at: String::new(),
            assets: assets
                .into_iter()
                .map(|(name, url, digest)| ReleaseAsset {
                    name: name.to_string(),
                    download_url: url.to_string(),
                    size: 1,
                    digest: digest.map(str::to_string),
                })
                .collect(),
        }
    }

    #[test]
    fn parses_sha256_digest_only_for_lowercase_hex() {
        let hex = "0123456789abcdef".repeat(4);
        assert_eq!(
            parse_sha256_digest(&format!("sha256:{hex}")),
            Some(hex.clone())
        );
        // 接頭辞の大文字小文字と 16 進の大文字は正規化して受け付ける。
        assert_eq!(
            parse_sha256_digest(&format!("SHA256:{}", hex.to_uppercase())),
            Some(hex.clone())
        );
        assert_eq!(parse_sha256_digest(&format!("  sha256:{hex}  ")), Some(hex));

        // 未対応アルゴリズム・長さ違い・16 進以外・接頭辞なしは「不明」。
        assert_eq!(
            parse_sha256_digest(&format!("sha512:{}", "a".repeat(128))),
            None
        );
        assert_eq!(parse_sha256_digest("sha256:short"), None);
        assert_eq!(
            parse_sha256_digest(&format!("sha256:{}", "z".repeat(64))),
            None
        );
        assert_eq!(parse_sha256_digest(&"a".repeat(64)), None);
        assert_eq!(parse_sha256_digest(""), None);
    }

    #[test]
    fn release_assets_carry_parsed_digest() {
        let hex = "0123456789abcdef".repeat(4);
        let json = format!(
            r#"[{{
              "tag_name": "v0.3.4-pre",
              "name": "v0.3.4-pre",
              "html_url": "https://github.com/mineral232323/nayuta/releases/tag/v0.3.4-pre",
              "prerelease": true,
              "assets": [
                {{"name": "nayuta-0.3.4.apk", "browser_download_url": "https://github.com/a.apk", "size": 1, "digest": "sha256:{hex}"}},
                {{"name": "nayuta-0.3.4-release.apk", "browser_download_url": "https://github.com/b.apk", "size": 2}},
                {{"name": "nayuta-linux-x64.tar.gz", "browser_download_url": "https://github.com/c.tar.gz", "size": 3, "digest": "sha512:{sha512}"}}
              ]
            }}]"#,
            sha512 = "a".repeat(128)
        );
        let release = parse_github_releases_json(&json, true).unwrap().unwrap();
        // `digest` を持つアセットは小文字 16 進で保持する。
        assert_eq!(release.assets[0].digest.as_deref(), Some(hex.as_str()));
        // `digest` フィールドが無い古いリリースは None（バージョン番号だけで判定する）。
        assert_eq!(release.assets[1].digest, None);
        // `sha512:` は未対応なので None。
        assert_eq!(release.assets[2].digest, None);
    }

    #[test]
    fn selects_apk_asset_preferring_release_apk() {
        let release = release_with_assets(vec![
            (
                "nayuta-0.3.4.apk",
                "https://github.com/mineral232323/nayuta/releases/download/v0.3.4-pre/nayuta-0.3.4.apk",
                None,
            ),
            (
                "nayuta-0.3.4-release.apk",
                "https://github.com/mineral232323/nayuta/releases/download/v0.3.4-pre/nayuta-0.3.4-release.apk",
                None,
            ),
            (
                "nayuta-linux-x64.tar.gz",
                "https://github.com/mineral232323/nayuta/releases/download/v0.3.4-pre/nayuta-linux-x64.tar.gz",
                None,
            ),
        ]);
        let picked = select_apk_asset(&release).expect("APK がある");
        assert_eq!(picked.name, "nayuta-0.3.4-release.apk");

        // `-release.apk` が無ければ最初の `.apk`。
        let plain = release_with_assets(vec![(
            "nayuta-0.3.4.apk",
            "https://github.com/mineral232323/nayuta/releases/download/v0.3.4-pre/nayuta-0.3.4.apk",
            None,
        )]);
        assert_eq!(
            select_apk_asset(&plain).map(|a| a.name.as_str()),
            Some("nayuta-0.3.4.apk")
        );
    }

    #[test]
    fn selects_apk_asset_skips_disallowed_urls() {
        // 許可外ホストの `-release.apk` は飛ばして、許可ホストの `.apk` を選ぶ。
        let release = release_with_assets(vec![
            (
                "nayuta-0.3.4-release.apk",
                "https://evil.example.com/nayuta-0.3.4-release.apk",
                None,
            ),
            (
                "nayuta-0.3.4.apk",
                "https://objects.githubusercontent.com/nayuta-0.3.4.apk",
                None,
            ),
        ]);
        let picked = select_apk_asset(&release).expect("許可ホストの APK が残る");
        assert_eq!(picked.name, "nayuta-0.3.4.apk");
        assert_eq!(
            picked.download_url,
            "https://objects.githubusercontent.com/nayuta-0.3.4.apk"
        );
    }

    #[test]
    fn selects_apk_asset_rejects_everything_when_all_urls_are_disallowed() {
        let release = release_with_assets(vec![
            (
                "nayuta-0.3.4-release.apk",
                "http://github.com/nayuta-0.3.4-release.apk",
                None,
            ),
            (
                "nayuta-0.3.4.apk",
                "https://github.com.evil.com/nayuta-0.3.4.apk",
                None,
            ),
        ]);
        assert_eq!(select_apk_asset(&release), None);

        // APK 以外しか無ければ選ばない。
        let no_apk = release_with_assets(vec![(
            "nayuta-linux-x64.tar.gz",
            "https://github.com/nayuta-linux-x64.tar.gz",
            None,
        )]);
        assert_eq!(select_apk_asset(&no_apk), None);
        assert_eq!(select_apk_asset(&release_with_assets(vec![])), None);
    }

    #[test]
    fn normalizes_versions_like_android_semver() {
        assert!(is_newer_version("0.2.11", "v0.2.12-pre"));
        assert!(!is_newer_version("0.2.11", "v0.2.11-pre"));
        assert!(is_newer_version("0.2.11-pre", "v0.3.0-pre"));

        // `v` の有無・大文字を許し、壊れた表記は読めないものとして扱う。
        assert_eq!(
            normalize_version("V1.2.3").map(|v| v.to_string()),
            Some("1.2.3".to_string())
        );
        for broken in ["", "abc", "1.2", "1.2.3.4", "v1.2.x", "-pre", "v-1.2.3"] {
            assert_eq!(normalize_version(broken), None, "{broken} は読めない");
        }
    }

    #[test]
    fn release_urls_must_be_https_github_release_pages() {
        // 通知からブラウザを開いてよい URL。
        assert!(is_allowed_release_url(
            "https://github.com/mineral232323/nayuta/releases/tag/v0.3.4"
        ));
        assert!(is_allowed_release_url(
            "https://github.com/mineral232323/nayuta/releases/download/v0.3.4/nayuta-0.3.4-release.apk"
        ));
        assert!(is_allowed_release_url(
            "https://api.github.com/repos/mineral232323/nayuta/releases/latest"
        ));
        assert!(is_allowed_release_url(
            "https://objects.githubusercontent.com/github-production-release-asset/x.apk"
        ));

        // スキーム・ホスト・パスのいずれかが外れれば開かない。
        for unsafe_url in [
            "http://github.com/mineral232323/nayuta/releases/tag/v0.3.4",
            "file:///data/local/tmp/nayuta.apk",
            "intent://scan/#Intent;scheme=zxing;end",
            "https://github.com.evil.example/nayuta/releases/tag/v0.3.4",
            "https://evil.example.com/releases/tag/v0.3.4",
            "https://github.com/mineral232323/nayuta",
            "https://github.com/mineral232323/nayuta/raw/main/README.md",
            "",
            "github.com/nayuta/releases",
        ] {
            assert!(
                !is_allowed_release_url(unsafe_url),
                "{unsafe_url} は許可しない"
            );
        }
    }

    #[test]
    fn release_url_host_matching_ignores_case_and_credentials() {
        assert!(is_allowed_release_url(
            "https://GitHub.com/owner/repo/releases/tag/v1.0.0"
        ));
        assert!(is_allowed_release_url(
            "https://user:pass@github.com/owner/repo/releases/tag/v1.0.0"
        ));
        assert!(is_allowed_release_url(
            "https://github.com:443/owner/repo/releases/tag/v1.0.0"
        ));
        assert_eq!(https_host("https://GitHub.com/a/b"), Some("GitHub.com"));
        assert_eq!(https_host("http://github.com/a/b"), None);
    }
}
