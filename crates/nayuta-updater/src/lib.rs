//! Cross-platform update checker and applier for Nayuta desktop IME.

#![deny(missing_debug_implementations)]

mod decision;
mod install;
mod model;
mod parse;

pub use decision::{
    evaluate_release_update, should_check_for_updates, UpdateEvaluation, DEFAULT_CHECK_COOLDOWN_MS,
};
pub use install::{
    apply_update, apply_update_with_progress, check_for_updates, detect_install_kind,
    detect_install_kind_parts, select_assets_for_install,
};
pub use model::{
    ApplyProgress, ApplyStage, ApplyStatus, InstallKind, ReleaseAsset, ReleaseInfo, Result,
    UpdateApplyResult, UpdateCheckResult, UpdateError, UpdaterConfig, DEFAULT_API_BASE,
    DEFAULT_GITHUB_BASE, DEFAULT_REPO, LINUX_CHECKSUM_ASSET, LINUX_TARBALL_ASSET, REPO_ENV,
    UPDATE_API_BASE_ENV, UPDATE_GITHUB_BASE_ENV, WINDOWS_CHECKSUM_ASSET, WINDOWS_INSTALLER_ASSET,
    WINDOWS_ZIP_ASSET,
};
pub use parse::{
    is_allowed_release_url, is_newer_version, normalize_version, parse_github_releases_json,
    parse_github_releases_json_for_install, parse_github_releases_list, parse_releases_atom_feed,
    parse_sha256_digest, parse_sha256sums, release_supports_install, select_apk_asset,
    verify_sha256_file,
};
