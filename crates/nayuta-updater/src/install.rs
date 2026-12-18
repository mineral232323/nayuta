//! Installation layout detection, network fetch via `curl`, and update application.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::model::{
    ApplyProgress, ApplyStage, ApplyStatus, InstallKind, ReleaseAsset, ReleaseInfo, Result,
    UpdateApplyResult, UpdateCheckResult, UpdateError, UpdaterConfig, LINUX_CHECKSUM_ASSET,
    LINUX_TARBALL_ASSET, WINDOWS_CHECKSUM_ASSET, WINDOWS_INSTALLER_ASSET, WINDOWS_ZIP_ASSET,
};
use crate::parse::{
    is_newer_version, parse_github_releases_json_for_install, parse_releases_atom_feed,
    parse_sha256sums, validate_download_url, verify_sha256_file,
};

/// Detects how Nayuta is installed based on the current executable path and platform checks.
pub fn detect_install_kind() -> InstallKind {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) => {
            return InstallKind::Unsupported {
                os: std::env::consts::OS.to_string(),
            }
        }
    };
    detect_install_kind_for_exe(&exe)
}

fn detect_install_kind_for_exe(exe: &Path) -> InstallKind {
    #[cfg(target_os = "linux")]
    {
        let has_dpkg = is_deb_installed();
        let prefix = exe
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("/usr/local"));
        let has_manifest = prefix.join("share/nayuta/install-manifest.txt").is_file();
        let writable = is_dir_writable(&prefix) && is_dir_writable(&prefix.join("bin"));
        detect_install_kind_parts("linux", exe, has_dpkg, has_manifest, writable, false)
    }
    #[cfg(target_os = "windows")]
    {
        let install_dir = exe
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let has_uninstaller = install_dir.join("unins000.exe").is_file();
        detect_install_kind_parts("windows", exe, false, false, false, has_uninstaller)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = exe;
        InstallKind::Unsupported {
            os: std::env::consts::OS.to_string(),
        }
    }
}

/// Pure installation-kind classifier for unit testing across platforms.
pub fn detect_install_kind_parts(
    os: &str,
    exe: &Path,
    has_dpkg_nayuta: bool,
    has_user_manifest: bool,
    prefix_writable: bool,
    has_windows_uninstaller: bool,
) -> InstallKind {
    if is_cargo_target_exe(exe) {
        return InstallKind::Development;
    }
    match os {
        "linux" => {
            let prefix = exe
                .parent()
                .and_then(Path::parent)
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("/usr/local"));
            if has_dpkg_nayuta && prefix == Path::new("/usr") {
                return InstallKind::LinuxDeb;
            }
            if prefix_writable && (has_user_manifest || !prefix.starts_with("/usr")) {
                InstallKind::LinuxUserTarball { prefix }
            } else {
                InstallKind::LinuxSystemTarball { prefix }
            }
        }
        "windows" => {
            let install_dir = exe
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            if has_windows_uninstaller {
                InstallKind::WindowsInnoSetup { install_dir }
            } else {
                InstallKind::WindowsPortable { install_dir }
            }
        }
        other => InstallKind::Unsupported {
            os: other.to_string(),
        },
    }
}

fn is_cargo_target_exe(exe: &Path) -> bool {
    let mut prev_target = false;
    for comp in exe.components() {
        let part = comp.as_os_str().to_string_lossy();
        if prev_target && (part == "debug" || part == "release") {
            return true;
        }
        prev_target = part == "target";
    }
    false
}

#[cfg(target_os = "linux")]
fn is_deb_installed() -> bool {
    Command::new("dpkg")
        .args(["-s", "nayuta"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(target_os = "linux")]
fn is_dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(format!(".nayuta-write-probe.{}", std::process::id()));
    match std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Picks the downloadable artifact and SHA-256 manifest matching `kind`.
pub fn select_assets_for_install(
    release: &ReleaseInfo,
    kind: &InstallKind,
) -> (Option<ReleaseAsset>, Option<ReleaseAsset>) {
    let find = |name: &str| release.assets.iter().find(|a| a.name == name).cloned();
    match kind {
        InstallKind::LinuxDeb => {
            let deb = release
                .assets
                .iter()
                .find(|a| a.name.ends_with("_amd64.deb") || a.name.ends_with(".deb"))
                .cloned();
            (deb, find(LINUX_CHECKSUM_ASSET))
        }
        InstallKind::LinuxUserTarball { .. } | InstallKind::LinuxSystemTarball { .. } => {
            (find(LINUX_TARBALL_ASSET), find(LINUX_CHECKSUM_ASSET))
        }
        InstallKind::WindowsInnoSetup { .. } => {
            (find(WINDOWS_INSTALLER_ASSET), find(WINDOWS_CHECKSUM_ASSET))
        }
        InstallKind::WindowsPortable { .. } => {
            (find(WINDOWS_ZIP_ASSET), find(WINDOWS_CHECKSUM_ASSET))
        }
        InstallKind::Development => {
            if cfg!(target_os = "windows") {
                (find(WINDOWS_INSTALLER_ASSET), find(WINDOWS_CHECKSUM_ASSET))
            } else {
                (find(LINUX_TARBALL_ASSET), find(LINUX_CHECKSUM_ASSET))
            }
        }
        InstallKind::Unsupported { .. } => (None, None),
    }
}

/// Queries GitHub Releases (falling back to `releases.atom`) and compares versions.
pub fn check_for_updates(config: &UpdaterConfig) -> Result<UpdateCheckResult> {
    let install_kind = detect_install_kind();
    let allowed_insecure = insecure_override_base(config);
    let latest = fetch_latest_release(config, &install_kind, allowed_insecure.as_deref())?;
    let update_available = latest
        .as_ref()
        .is_some_and(|rel| is_newer_version(&config.current_version, &rel.tag_name));
    let (recommended_asset, checksum_asset) = latest
        .as_ref()
        .map(|rel| select_assets_for_install(rel, &install_kind))
        .unwrap_or((None, None));

    Ok(UpdateCheckResult {
        current_version: config.current_version.clone(),
        latest,
        update_available,
        install_kind,
        recommended_asset,
        checksum_asset,
        allowed_insecure_base: allowed_insecure,
    })
}

fn insecure_override_base(config: &UpdaterConfig) -> Option<String> {
    if !config.api_base.starts_with("https://") {
        return Some(config.api_base.clone());
    }
    if !config.github_base.starts_with("https://") {
        return Some(config.github_base.clone());
    }
    None
}

/// GitHub Releases を取得し、`install_kind` 向けの配布アセットを持つ最新リリースを選ぶ。
///
/// 統合リポジトリには Android 専用リリース（APK のみ）も並ぶため、アセットで絞らずに
/// SemVer 最大を採ると Desktop 側が更新不能になる。`per_page` を増やして
/// 「直近の Android 専用リリース」の下にある統合リリースまで候補に含める。
fn fetch_latest_release(
    config: &UpdaterConfig,
    install_kind: &InstallKind,
    allowed_insecure: Option<&str>,
) -> Result<Option<ReleaseInfo>> {
    let api_url = format!(
        "{}/repos/{}/releases?per_page=30",
        config.api_base, config.repo
    );
    match fetch_text(&api_url, allowed_insecure, true) {
        Ok(json) => {
            parse_github_releases_json_for_install(&json, config.include_prereleases, install_kind)
        }
        Err(api_err) => {
            tracing::warn!("GitHub API release check failed ({api_err}); falling back to Atom feed");
            let atom_url = format!("{}/{}/releases.atom", config.github_base, config.repo);
            let xml = fetch_text(&atom_url, allowed_insecure, false).map_err(|atom_err| {
                UpdateError::Network {
                    url: atom_url,
                    message: format!("{atom_err} (after API failure: {api_err})"),
                }
            })?;
            parse_releases_atom_feed(
                &xml,
                &config.repo,
                &config.github_base,
                config.include_prereleases,
            )
        }
    }
}

/// Downloads, verifies SHA-256 (when provided by the release), and applies the update.
pub fn apply_update(
    check: &UpdateCheckResult,
    allow_gui_elevation: bool,
) -> Result<UpdateApplyResult> {
    apply_update_with_progress(check, allow_gui_elevation, |_| {})
}

/// [`apply_update`] の進捗通知版。
///
/// `on_progress` は段階が変わるたびに、ダウンロード中は受信バイト数が増えるたび
/// （約 100 ms 間隔）に呼ばれる。UI 側はこれをそのまま進捗表示に使う。
pub fn apply_update_with_progress<F>(
    check: &UpdateCheckResult,
    allow_gui_elevation: bool,
    mut on_progress: F,
) -> Result<UpdateApplyResult>
where
    F: FnMut(ApplyProgress),
{
    if !check.update_available {
        return Ok(UpdateApplyResult {
            status: ApplyStatus::UpToDate,
            version: check.current_version.clone(),
            message: format!("現在のバージョン ({}) は最新です。", check.current_version),
            command_hint: None,
            downloaded_path: None,
        });
    }
    let Some(latest) = &check.latest else {
        return Err(UpdateError::AssetMissing);
    };
    let Some(asset) = &check.recommended_asset else {
        return Err(UpdateError::AssetMissing);
    };

    on_progress(ApplyProgress::stage(ApplyStage::Preparing));
    let staging = create_staging_dir()?;
    let asset_path = staging.join(&asset.name);
    download_file_with_progress(
        &asset.download_url,
        &asset_path,
        check.allowed_insecure_base.as_deref(),
        &mut on_progress,
    )?;
    set_world_readable(&asset_path);

    if let Some(checksum_asset) = &check.checksum_asset {
        on_progress(ApplyProgress::stage(ApplyStage::Verifying));
        let checksum_text = fetch_text(
            &checksum_asset.download_url,
            check.allowed_insecure_base.as_deref(),
            false,
        )?;
        let expected = parse_sha256sums(&checksum_text, &asset.name).ok_or_else(|| {
            UpdateError::ChecksumMissing {
                file: asset.name.clone(),
                manifest: checksum_asset.name.clone(),
            }
        })?;
        verify_sha256_file(&asset_path, &expected)?;
    }

    on_progress(ApplyProgress::stage(ApplyStage::Installing));
    let result = apply_staged_asset(
        &check.install_kind,
        latest,
        &staging,
        &asset_path,
        allow_gui_elevation,
    );
    if result.is_ok() {
        on_progress(ApplyProgress::stage(ApplyStage::Finished));
    }
    result
}

fn apply_staged_asset(
    kind: &InstallKind,
    latest: &ReleaseInfo,
    staging: &Path,
    asset_path: &Path,
    allow_gui_elevation: bool,
) -> Result<UpdateApplyResult> {
    match kind {
        InstallKind::LinuxUserTarball { prefix } => {
            let result = run_linux_tarball_install(staging, asset_path, prefix, false);
            let _ = std::fs::remove_dir_all(staging);
            result?;
            reload_linux_ime_processes();
            Ok(UpdateApplyResult {
                status: ApplyStatus::UpdatedRestartRequired,
                version: latest.tag_name.clone(),
                message: format!(
                    "{} へ更新しました。設定アプリを再起動すると新しい画面が反映されます。",
                    latest.tag_name
                ),
                command_hint: None,
                downloaded_path: None,
            })
        }
        InstallKind::LinuxSystemTarball { prefix } => {
            if allow_gui_elevation
                && has_command("pkexec")
                && run_linux_tarball_install(staging, asset_path, prefix, true).is_ok()
            {
                let _ = std::fs::remove_dir_all(staging);
                reload_linux_ime_processes();
                return Ok(UpdateApplyResult {
                    status: ApplyStatus::UpdatedRestartRequired,
                    version: latest.tag_name.clone(),
                    message: format!(
                        "{} へ更新しました。設定アプリを再起動すると新しい画面が反映されます。",
                        latest.tag_name
                    ),
                    command_hint: None,
                    downloaded_path: None,
                });
            }
            let _ = std::fs::remove_dir_all(staging);
            let cmd = format!(
                "curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash -s -- --system --force --version {}",
                latest.tag_name
            );
            Ok(UpdateApplyResult {
                status: ApplyStatus::ManualCommandRequired,
                version: latest.tag_name.clone(),
                message: "システム領域へのインストールには管理者権限が必要です。端末で次のコマンドを実行してください。".to_string(),
                command_hint: Some(cmd),
                downloaded_path: None,
            })
        }
        InstallKind::LinuxDeb => {
            if allow_gui_elevation && has_command("pkexec") {
                let status = Command::new("pkexec")
                    .args(["apt-get", "install", "-y"])
                    .arg(asset_path)
                    .status();
                if status.is_ok_and(|s| s.success()) {
                    let _ = std::fs::remove_dir_all(staging);
                    reload_linux_ime_processes();
                    return Ok(UpdateApplyResult {
                        status: ApplyStatus::UpdatedRestartRequired,
                        version: latest.tag_name.clone(),
                        message: format!(
                            "{} (.deb) へ更新しました。設定アプリを再起動してください。",
                            latest.tag_name
                        ),
                        command_hint: None,
                        downloaded_path: None,
                    });
                }
            }
            let cmd = format!("sudo apt install \"{}\"", asset_path.display());
            Ok(UpdateApplyResult {
                status: ApplyStatus::ManualCommandRequired,
                version: latest.tag_name.clone(),
                message: format!(
                    "{} の .deb パッケージをダウンロードしました。端末で次を実行して更新してください。",
                    latest.tag_name
                ),
                command_hint: Some(cmd),
                downloaded_path: Some(asset_path.to_path_buf()),
            })
        }
        InstallKind::WindowsInnoSetup { .. } => {
            Command::new(asset_path)
                .args(["/SILENT", "/NORESTART"])
                .spawn()
                .map_err(|e| {
                    UpdateError::Apply(format!(
                        "インストーラ {} を起動できませんでした: {e}",
                        asset_path.display()
                    ))
                })?;
            Ok(UpdateApplyResult {
                status: ApplyStatus::InstallerLaunched,
                version: latest.tag_name.clone(),
                message: format!(
                    "{} のインストーラを起動しました。インストール完了までお待ちください。",
                    latest.tag_name
                ),
                command_hint: None,
                downloaded_path: Some(asset_path.to_path_buf()),
            })
        }
        InstallKind::WindowsPortable { .. } | InstallKind::Development => {
            Ok(UpdateApplyResult {
                status: ApplyStatus::ManualCommandRequired,
                version: latest.tag_name.clone(),
                message: format!(
                    "パッケージを {} にダウンロードしました。手動で差し替えてください。",
                    asset_path.display()
                ),
                command_hint: Some(latest.html_url.clone()),
                downloaded_path: Some(asset_path.to_path_buf()),
            })
        }
        InstallKind::Unsupported { os } => Err(UpdateError::Apply(format!(
            "unsupported platform: {os}"
        ))),
    }
}

fn run_linux_tarball_install(
    staging: &Path,
    archive: &Path,
    prefix: &Path,
    elevated: bool,
) -> Result<()> {
    let extract_dir = staging.join("extracted");
    std::fs::create_dir_all(&extract_dir)?;

    let tar_out = Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(&extract_dir)
        .output()?;
    if !tar_out.status.success() {
        return Err(UpdateError::Apply(format!(
            "tar extract failed: {}",
            String::from_utf8_lossy(&tar_out.stderr).trim()
        )));
    }

    let script = extract_dir.join("nayuta-linux-x64/install.sh");
    if !script.is_file() {
        return Err(UpdateError::Apply(format!(
            "missing installer inside tarball: {}",
            script.display()
        )));
    }

    let out = if elevated {
        Command::new("pkexec")
            .arg("bash")
            .arg(&script)
            .arg("--force")
            .arg("--prefix")
            .arg(prefix)
            .output()?
    } else {
        Command::new("bash")
            .arg(&script)
            .arg("--force")
            .arg("--prefix")
            .arg(prefix)
            .output()?
    };

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(UpdateError::Apply(format!(
            "install.sh failed ({}): {}",
            out.status,
            if stderr.trim().is_empty() {
                stdout.trim()
            } else {
                stderr.trim()
            }
        )));
    }
    Ok(())
}

fn reload_linux_ime_processes() {
    #[cfg(target_os = "linux")]
    {
        if let Ok(mut client) = nayuta_client::NayutaClient::connect(nayuta_client::ClientConfig {
            client_name: "nayuta-updater".to_string(),
            auto_spawn: false,
            timeout: std::time::Duration::from_secs(1),
            ..nayuta_client::ClientConfig::default()
        }) {
            let _ = client.shutdown();
        }
        if is_process_running("fcitx5") {
            // `fcitx5-remote -r` only reloads config and keeps the old `nayuta.so` mapped in RAM;
            // replace the daemonized fcitx5 process (`-dr`) so it dlopens the updated addon.
            if has_command("fcitx5") {
                let _ = Command::new("fcitx5")
                    .arg("-dr")
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            } else if has_command("fcitx5-remote") {
                let _ = Command::new("fcitx5-remote").arg("-r").status();
            }
        }
        if is_process_running("ibus-daemon") && has_command("ibus-daemon") {
            let _ = Command::new("ibus-daemon").arg("-drx").status();
        }
    }
}

#[cfg(target_os = "linux")]
fn is_process_running(name: &str) -> bool {
    Command::new("pgrep")
        .args(["-x", name])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// コンソールアプリ（`where`）を起動したときにウィンドウが一瞬出ないようにする。
///
/// `CREATE_NO_WINDOW` を付けないと、更新確認や適用のたびにコンソールウィンドウが点滅する。
#[cfg(target_os = "windows")]
fn hide_console(command: &mut Command) -> &mut Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW)
}

fn has_command(name: &str) -> bool {
    #[cfg(target_os = "windows")]
    let probe = {
        let mut command = Command::new("where");
        command.arg(name);
        hide_console(&mut command);
        command.output()
    };
    #[cfg(not(target_os = "windows"))]
    let probe = Command::new("which").arg(name).output();
    probe.is_ok_and(|o| o.status.success())
}

fn create_staging_dir() -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("nayuta-update-{}", std::process::id()));
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755));
    }
    Ok(dir)
}

fn set_world_readable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644));
    }
    #[cfg(not(unix))]
    let _ = path;
}

fn curl_binary() -> &'static str {
    if cfg!(target_os = "windows") {
        "curl.exe"
    } else {
        "curl"
    }
}

/// `curl` を、Windows でコンソールウィンドウを出さずに起動する準備をする。
///
/// GUI アプリ (Tauri) からコンソールアプリを起動すると、既定では新しいコンソールが一瞬出る。
/// 更新チェック（`fetch_text`）とダウンロード（`download_file_with_progress`）のたびに点滅するので、
/// `hide_console` を共通の入口で当てる。
fn curl_command() -> Command {
    #[cfg_attr(not(target_os = "windows"), allow(unused_mut))]
    let mut command = Command::new(curl_binary());
    #[cfg(target_os = "windows")]
    hide_console(&mut command);
    command
}

fn fetch_text(
    url: &str,
    allowed_insecure: Option<&str>,
    github_api_headers: bool,
) -> Result<String> {
    validate_download_url(url, allowed_insecure)?;
    let mut cmd = curl_command();
    cmd.args([
        "-fsSL",
        "--retry",
        "2",
        "--connect-timeout",
        "8",
        "--max-time",
        "25",
        "-A",
        "nayuta-updater",
    ]);
    if allowed_insecure.is_none() {
        cmd.args(["--proto", "=https"]);
    }
    if github_api_headers {
        cmd.args(["-H", "Accept: application/vnd.github+json"]);
    }
    cmd.arg(url);

    let out = cmd.output().map_err(|e| UpdateError::Network {
        url: url.to_string(),
        message: e.to_string(),
    })?;
    if !out.status.success() {
        return Err(UpdateError::Network {
            url: url.to_string(),
            message: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    String::from_utf8(out.stdout).map_err(|e| UpdateError::Parse(e.to_string()))
}

/// 進捗を通知しながら `curl` でファイルを取得する。
///
/// `curl` は外部プロセスなので、進捗は「出力先ファイルのサイズ」を一定間隔で
/// 観測して作る。総バイト数は `HEAD` リクエストの `Content-Length` を使い、
/// 取れない場合は `None`（呼び出し側は不定表示にする）。
fn download_file_with_progress<F>(
    url: &str,
    dest: &Path,
    allowed_insecure: Option<&str>,
    on_progress: &mut F,
) -> Result<()>
where
    F: FnMut(ApplyProgress),
{
    validate_download_url(url, allowed_insecure)?;
    let total_bytes = fetch_content_length(url, allowed_insecure);
    on_progress(ApplyProgress {
        stage: ApplyStage::Downloading,
        received_bytes: 0,
        total_bytes,
    });

    let mut cmd = curl_command();
    cmd.args([
        "-fsSL",
        "--retry",
        "2",
        "--connect-timeout",
        "10",
        "--max-time",
        "300",
        "-A",
        "nayuta-updater",
    ]);
    if allowed_insecure.is_none() {
        cmd.args(["--proto", "=https"]);
    }
    cmd.arg("-o").arg(dest).arg(url);
    // 進捗はファイルサイズから作るので、curl 自身の進捗メーターは出さない。
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| UpdateError::Network {
        url: url.to_string(),
        message: e.to_string(),
    })?;

    let mut reported = 0u64;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {}
            Err(e) => {
                return Err(UpdateError::Network {
                    url: url.to_string(),
                    message: e.to_string(),
                })
            }
        }
        if let Ok(meta) = std::fs::metadata(dest) {
            let len = meta.len();
            if len > reported {
                reported = len;
                on_progress(ApplyProgress {
                    stage: ApplyStage::Downloading,
                    received_bytes: len,
                    total_bytes,
                });
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let out = child.wait_with_output().map_err(|e| UpdateError::Network {
        url: url.to_string(),
        message: e.to_string(),
    })?;
    if !out.status.success() {
        return Err(UpdateError::Network {
            url: url.to_string(),
            message: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        });
    }
    // ポーリングが最後の伸びを取り逃している場合の埋め合わせ。
    if let Ok(meta) = std::fs::metadata(dest) {
        let len = meta.len();
        if len > reported {
            on_progress(ApplyProgress {
                stage: ApplyStage::Downloading,
                received_bytes: len,
                total_bytes,
            });
        }
    }
    Ok(())
}

/// `HEAD` リクエストで配布アセットの `Content-Length` を取る。
///
/// 取れない（HEAD 非対応・リダイレクト先が長さを返さない等）場合は `None`。
fn fetch_content_length(url: &str, allowed_insecure: Option<&str>) -> Option<u64> {
    validate_download_url(url, allowed_insecure).ok()?;
    let mut cmd = curl_command();
    cmd.args([
        "-fsSIL",
        "--connect-timeout",
        "8",
        "--max-time",
        "20",
        "-A",
        "nayuta-updater",
    ]);
    if allowed_insecure.is_none() {
        cmd.args(["--proto", "=https"]);
    }
    cmd.arg(url);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    parse_content_length(&String::from_utf8_lossy(&out.stdout))
}

/// `curl -I -L` の出力から最後に現れた `content-length` を拾う。
///
/// リダイレクトを追うとヘッダーが複数回出るので、最終応答の値（最後の出現）を使う。
fn parse_content_length(headers: &str) -> Option<u64> {
    headers
        .lines()
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<u64>().ok())
                .flatten()
        })
        .next_back()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_install_kinds_accurately() {
        assert_eq!(
            detect_install_kind_parts(
                "linux",
                Path::new("/home/user/repo/target/release/nayuta-cli"),
                false,
                false,
                true,
                false,
            ),
            InstallKind::Development
        );
        assert_eq!(
            detect_install_kind_parts(
                "linux",
                Path::new("/home/user/.local/bin/nayuta-settings"),
                false,
                true,
                true,
                false,
            ),
            InstallKind::LinuxUserTarball {
                prefix: PathBuf::from("/home/user/.local")
            }
        );
        assert_eq!(
            detect_install_kind_parts(
                "linux",
                Path::new("/usr/bin/nayuta-cli"),
                true,
                false,
                false,
                false,
            ),
            InstallKind::LinuxDeb
        );
        assert_eq!(
            detect_install_kind_parts(
                "linux",
                Path::new("/usr/local/bin/nayuta-cli"),
                false,
                false,
                false,
                false,
            ),
            InstallKind::LinuxSystemTarball {
                prefix: PathBuf::from("/usr/local")
            }
        );
        assert_eq!(
            detect_install_kind_parts(
                "windows",
                Path::new("C:/Program Files/Nayuta/nayuta-settings.exe"),
                false,
                false,
                false,
                true,
            ),
            InstallKind::WindowsInnoSetup {
                install_dir: PathBuf::from("C:/Program Files/Nayuta")
            }
        );
        assert_eq!(
            detect_install_kind_parts(
                "windows",
                Path::new("D:/Tools/nayuta/nayuta-cli.exe"),
                false,
                false,
                false,
                false,
            ),
            InstallKind::WindowsPortable {
                install_dir: PathBuf::from("D:/Tools/nayuta")
            }
        );
    }

    #[test]
    fn selects_expected_assets_per_install_kind() {
        let release = ReleaseInfo {
            tag_name: "v0.1.7-pre".to_string(),
            version: "0.1.7-pre".to_string(),
            title: "v0.1.7-pre".to_string(),
            body: String::new(),
            html_url: "https://github.com/o/r/releases/tag/v0.1.7-pre".to_string(),
            prerelease: true,
            published_at: String::new(),
            assets: vec![
                ReleaseAsset {
                    name: "nayuta-linux-x64.tar.gz".to_string(),
                    download_url: "https://example.com/tar".to_string(),
                    size: 1,
                    digest: None,
                },
                ReleaseAsset {
                    name: "nayuta_0.1.7-pre_amd64.deb".to_string(),
                    download_url: "https://example.com/deb".to_string(),
                    size: 2,
                    digest: None,
                },
                ReleaseAsset {
                    name: "SHA256SUMS-linux.txt".to_string(),
                    download_url: "https://example.com/sums-linux".to_string(),
                    size: 3,
                    digest: None,
                },
                ReleaseAsset {
                    name: "NayutaSetup-x64.exe".to_string(),
                    download_url: "https://example.com/exe".to_string(),
                    size: 4,
                    digest: None,
                },
                ReleaseAsset {
                    name: "nayuta-windows-x64.zip".to_string(),
                    download_url: "https://example.com/zip".to_string(),
                    size: 5,
                    digest: None,
                },
                ReleaseAsset {
                    name: "SHA256SUMS-windows.txt".to_string(),
                    download_url: "https://example.com/sums-win".to_string(),
                    size: 6,
                    digest: None,
                },
            ],
        };

        let (tar, sum) = select_assets_for_install(
            &release,
            &InstallKind::LinuxUserTarball {
                prefix: PathBuf::from("/home/u/.local"),
            },
        );
        assert_eq!(tar.unwrap().name, "nayuta-linux-x64.tar.gz");
        assert_eq!(sum.unwrap().name, "SHA256SUMS-linux.txt");

        let (deb, _) = select_assets_for_install(&release, &InstallKind::LinuxDeb);
        assert_eq!(deb.unwrap().name, "nayuta_0.1.7-pre_amd64.deb");

        let (exe, sum) = select_assets_for_install(
            &release,
            &InstallKind::WindowsInnoSetup {
                install_dir: PathBuf::from(r"C:\Program Files\Nayuta"),
            },
        );
        assert_eq!(exe.unwrap().name, "NayutaSetup-x64.exe");
        assert_eq!(sum.unwrap().name, "SHA256SUMS-windows.txt");

        let (zip, _) = select_assets_for_install(
            &release,
            &InstallKind::WindowsPortable {
                install_dir: PathBuf::from(r"D:\nayuta"),
            },
        );
        assert_eq!(zip.unwrap().name, "nayuta-windows-x64.zip");
    }

    #[test]
    fn enforces_https_unless_explicitly_overridden() {
        assert!(validate_download_url("https://github.com/a/b", None).is_ok());
        assert!(validate_download_url("http://github.com/a/b", None).is_err());
        assert!(validate_download_url("http://127.0.0.1:8080/a", Some("http://127.0.0.1:8080")).is_ok());
    }

    #[test]
    fn parses_last_content_length_from_redirect_headers() {
        let headers = "HTTP/2 302\r\ncontent-length: 0\r\nlocation: https://x/y\r\n\
                       \r\nHTTP/2 200\r\nContent-Length: 1234567\r\ncontent-type: application/octet-stream\r\n";
        assert_eq!(parse_content_length(headers), Some(1_234_567));
        assert_eq!(parse_content_length("HTTP/2 200\r\ncontent-type: text/plain\r\n"), None);
        assert_eq!(parse_content_length("HTTP/2 200\r\ncontent-length: abc\r\n"), None);
    }

    #[test]
    fn reports_fraction_only_when_total_is_known() {
        let progress = ApplyProgress {
            stage: ApplyStage::Downloading,
            received_bytes: 25,
            total_bytes: Some(100),
        };
        assert_eq!(progress.fraction(), Some(0.25));

        let unknown = ApplyProgress {
            stage: ApplyStage::Downloading,
            received_bytes: 25,
            total_bytes: None,
        };
        assert_eq!(unknown.fraction(), None);

        // 受信量が総量を超えても 1.0 で止める（進捗バーがはみ出さない）。
        let overflow = ApplyProgress {
            stage: ApplyStage::Downloading,
            received_bytes: 200,
            total_bytes: Some(100),
        };
        assert_eq!(overflow.fraction(), Some(1.0));
    }

    /// ローカルの HTTP サーバーからダウンロードし、進捗が実際に流れることを確かめる。
    ///
    /// `curl` を子プロセスとして観測する実装なので、総バイト数（`Content-Length`）と
    /// 受信バイト数の両方が揃うところまで通しで確認する。
    #[test]
    fn reports_download_progress_from_a_local_server() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("ローカルサーバーを立てられない");
        let port = listener
            .local_addr()
            .expect("ローカルアドレスが取れない")
            .port();
        let body = vec![b'x'; 200_000];
        let server = std::thread::spawn(move || {
            // `HEAD`（総バイト数の取得）と `GET`（本体）に 1 回ずつ応答する。
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let request = String::from_utf8_lossy(&buf).to_string();
                let head_only = request.starts_with("HEAD");
                let mut response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .into_bytes();
                if !head_only {
                    response.extend_from_slice(&body);
                }
                let _ = stream.write_all(&response);
                let _ = stream.flush();
            }
        });

        let dir = std::env::temp_dir().join(format!("nayuta-updater-progress-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("一時ディレクトリを作れない");
        let dest = dir.join("asset.bin");
        let base = format!("http://127.0.0.1:{port}");

        let mut progress = Vec::new();
        let result = download_file_with_progress(
            &format!("{base}/asset.bin"),
            &dest,
            Some(&base),
            &mut |p| progress.push(p),
        );
        let _ = server.join();
        let downloaded = std::fs::metadata(&dest).map(|m| m.len());
        let _ = std::fs::remove_dir_all(&dir);

        result.expect("進捗付きダウンロードに失敗した");
        assert_eq!(downloaded.ok(), Some(200_000));
        assert!(
            progress
                .iter()
                .all(|p| p.stage == ApplyStage::Downloading),
            "ダウンロード段階以外の通知が混ざっている: {progress:?}"
        );
        assert_eq!(
            progress.first().map(|p| p.total_bytes),
            Some(Some(200_000)),
            "`Content-Length` が総バイト数として通知されていない"
        );
        let last = progress.last().expect("進捗が一度も通知されていない");
        assert_eq!(last.received_bytes, 200_000);
        assert_eq!(last.fraction(), Some(1.0));
    }

    #[test]
    fn stage_ids_are_stable_for_the_ui() {
        assert_eq!(ApplyStage::Preparing.id(), "preparing");
        assert_eq!(ApplyStage::Downloading.id(), "downloading");
        assert_eq!(ApplyStage::Verifying.id(), "verifying");
        assert_eq!(ApplyStage::Installing.id(), "installing");
        assert_eq!(ApplyStage::Finished.id(), "finished");
    }
}
