//! `nayuta-settings`: non-resident Tauri v2 settings app for Nayuta desktop IME.
//!
//! Launches on demand, talks to `nayuta-daemon` over `nayuta-client` (falling back to direct
//! `config.toml` read/write when the daemon is offline), and exits completely as soon as the
//! window closes (zero resident memory).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io;
use std::path::Path;
use std::time::Duration;

use nayuta_client::{access_denied_hint, ClientConfig, ClientError, NayutaClient};
use nayuta_proto::keymap::{Chord, Keymap};
use nayuta_proto::{
    default_config_path, default_endpoint, EngineStatus, NayutaConfig, Platform, Response,
    SettingControl, SettingsCatalog, SettingsCategory, UserDictEntry, UserPos,
};
use tauri::Emitter;
use nayuta_updater::{
    apply_update_with_progress as run_apply_update_with_progress, check_for_updates, ApplyProgress,
    UpdateApplyResult, UpdateCheckResult, UpdaterConfig,
};
use serde::Serialize;

const CONFIG_HEADER: &str = "# Nayuta desktop IME configuration\n\
# Edited automatically by nayuta-settings / nayuta-cli, or edit by hand.\n\n";

#[derive(Debug, Serialize)]
struct StatusPayload {
    engine_status: String,
    has_scorer: bool,
    has_refiner: bool,
    online_updates: u64,
    user_dict_entries: usize,
    daemon_pid: u32,
}

/// ユーザー辞書の 1 語（品詞付き）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct DictEntry {
    reading: String,
    surface: String,
    /// 品詞そのもの（serde 表現は `proper_noun` / `noun` など）。
    pos: UserPos,
    /// `user_dict.tsv` の 3 列目に書く正規 ID（`proper` / `noun` など）。
    pos_id: String,
    /// 画面に出す日本語ラベル（`固有名詞` など）。
    pos_label: String,
}

impl From<UserDictEntry> for DictEntry {
    fn from(entry: UserDictEntry) -> Self {
        DictEntry {
            reading: entry.reading,
            surface: entry.surface,
            pos: entry.pos,
            pos_id: entry.pos.id().to_string(),
            pos_label: entry.pos.label().to_string(),
        }
    }
}

/// 品詞ドロップダウンの 1 択。
///
/// `value` は Tauri コマンド（`pos: Option<UserPos>`）がそのまま受け取れる serde 表現、
/// `id` は TSV / IPC の正規 ID で、`label` は `SettingsCatalog` の文言。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct UserPosOption {
    value: String,
    id: String,
    label: String,
}

#[derive(Debug, Serialize)]
struct AppStatePayload {
    daemon_connected: bool,
    daemon_error: Option<String>,
    endpoint: String,
    config_path: String,
    current_version: String,
    status: Option<StatusPayload>,
    config: NayutaConfig,
    user_dict: Vec<DictEntry>,
    english_words: String,
    /// `SettingsCatalog::categories(Platform::Desktop)` をそのまま渡す。
    catalog: Vec<SettingsCategory>,
    /// 品詞の選択肢（名詞 → 固有名詞 → 人名 → 地名 → その他の順）。
    pos_options: Vec<UserPosOption>,
}

#[derive(Debug, Serialize)]
struct SaveConfigResult {
    config: NayutaConfig,
    daemon_connected: bool,
}

fn engine_status_label(status: EngineStatus) -> &'static str {
    match status {
        EngineStatus::Loading => "loading",
        EngineStatus::Ready => "ready",
        EngineStatus::Degraded => "degraded",
        EngineStatus::Failed => "failed",
    }
}

fn connect_daemon() -> Result<NayutaClient, String> {
    let config = ClientConfig {
        client_name: "nayuta-settings".to_string(),
        auto_spawn: true,
        timeout: Duration::from_secs(2),
        ..ClientConfig::default()
    };
    NayutaClient::connect_or_spawn(config).map_err(describe_connect_error)
}

/// `connect_daemon` のエラーに、Windows のアクセス拒否だけ対処法を添える。
fn describe_connect_error(error: ClientError) -> String {
    match access_denied_hint(&error) {
        Some(hint) => format!("{error}\n{hint}"),
        None => error.to_string(),
    }
}

fn load_config_offline(path: &Path) -> NayutaConfig {
    let Ok(text) = std::fs::read_to_string(path) else {
        return NayutaConfig::default();
    };
    toml::from_str::<NayutaConfig>(&text)
        .map(NayutaConfig::sanitized)
        .unwrap_or_default()
}

fn save_config_offline(path: &Path, config: &NayutaConfig) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let body = toml::to_string_pretty(config)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    let content = format!("{CONFIG_HEADER}{body}");
    let tmp = path.with_file_name(format!(".config.toml.tmp.{}", std::process::id()));
    std::fs::write(&tmp, content)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Chords in `keymap` that a text service must not claim.
///
/// Returns the chords themselves rather than display strings so the GUI can match them against its
/// own rows structurally, without depending on how either side formats a key name. The daemon drops
/// these in `NayutaConfig::sanitized`, so the GUI asks first and warns the user instead of letting
/// a binding disappear silently after saving.
#[tauri::command]
fn keymap_conflicts(keymap: Keymap) -> Vec<Chord> {
    keymap.conflicts()
}

/// The built-in mode-switch bindings, for the 「既定に戻す」 button.
#[tauri::command]
fn default_keymap() -> Keymap {
    Keymap::default()
}

fn map_entries(entries: Vec<UserDictEntry>) -> Vec<DictEntry> {
    entries.into_iter().map(DictEntry::from).collect()
}

/// 品詞バッジを押したときの切り替え順（名詞 → 固有名詞 → 人名 → 地名 → その他）。
///
/// 既定の [`UserPos::Noun`] を先頭に置いているので、`pos_options` の並びをそのまま
/// 巡回すれば画面のボタン 1 つで一周する。
const USER_POS_CYCLE: [UserPos; 5] = [
    UserPos::Noun,
    UserPos::ProperNoun,
    UserPos::Person,
    UserPos::Place,
    UserPos::Other,
];

/// 品詞の選択肢。並びは [`USER_POS_CYCLE`]、文言は `SettingsCatalog` から引く。
fn user_pos_options() -> Vec<UserPosOption> {
    USER_POS_CYCLE
        .into_iter()
        .map(|pos| UserPosOption {
            value: user_pos_value(pos),
            id: pos.id().to_string(),
            label: catalog_pos_label(pos).unwrap_or_else(|| pos.label().to_string()),
        })
        .collect()
}

/// `UserPos` を Tauri コマンドの引数として受け取れる文字列（serde 表現）にする。
///
/// `#[serde(rename_all = "snake_case")]` の表記を 1 箇所に閉じ込めるため、手書きの
/// 対応表ではなく serde 自身に変換させる。
fn user_pos_value(pos: UserPos) -> String {
    match serde_json::to_value(pos) {
        Ok(serde_json::Value::String(name)) => name,
        _ => pos.id().to_string(),
    }
}

/// `SettingsCatalog` の `user_dict_pos` 項目から `pos` の日本語ラベルを引く。
fn catalog_pos_label(pos: UserPos) -> Option<String> {
    let item = SettingsCatalog::item("user_dict_pos")?;
    let SettingControl::Choice { options } = item.control else {
        return None;
    };
    options
        .into_iter()
        .find(|option| option.value == pos.id())
        .map(|option| option.label)
}

/// 設定カタログ（Desktop スコープ）。文言・選択肢の正は Rust 側に置く。
#[tauri::command]
fn get_settings_catalog() -> Vec<SettingsCategory> {
    SettingsCatalog::categories(Platform::Desktop)
}

#[tauri::command]
fn get_state() -> Result<AppStatePayload, String> {
    let config_path = default_config_path();
    let endpoint = default_endpoint();

    match connect_daemon() {
        Ok(mut client) => {
            let hello = client.hello_info();
            let status = client.status().ok().map(|s| StatusPayload {
                engine_status: engine_status_label(s.engine_status).to_string(),
                has_scorer: s.has_scorer,
                has_refiner: s.has_refiner,
                online_updates: s.online_updates,
                user_dict_entries: s.user_dict_entries,
                daemon_pid: hello.daemon_pid,
            });
            let config = client
                .get_config()
                .unwrap_or_else(|_| load_config_offline(&config_path));
            let user_dict = client
                .user_dict_list_with_pos()
                .map(map_entries)
                .unwrap_or_default();
            let english_words = client.english_words_get().unwrap_or_default();

            Ok(AppStatePayload {
                daemon_connected: true,
                daemon_error: None,
                endpoint,
                config_path: config_path.display().to_string(),
                current_version: nayuta_proto::VERSION.to_string(),
                status,
                config,
                user_dict,
                english_words,
                catalog: get_settings_catalog(),
                pos_options: user_pos_options(),
            })
        }
        Err(err) => Ok(AppStatePayload {
            daemon_connected: false,
            daemon_error: Some(err),
            endpoint,
            config_path: config_path.display().to_string(),
            current_version: nayuta_proto::VERSION.to_string(),
            status: None,
            config: load_config_offline(&config_path),
            user_dict: Vec::new(),
            english_words: String::new(),
            catalog: get_settings_catalog(),
            pos_options: user_pos_options(),
        }),
    }
}

#[tauri::command]
fn save_config(config: NayutaConfig) -> Result<SaveConfigResult, String> {
    let sanitized = config.sanitized();
    match connect_daemon() {
        Ok(mut client) => {
            let saved = client.set_config(&sanitized).map_err(|e| e.to_string())?;
            Ok(SaveConfigResult {
                config: saved,
                daemon_connected: true,
            })
        }
        Err(_) => {
            let path = default_config_path();
            save_config_offline(&path, &sanitized)
                .map_err(|e| format!("config.toml の保存に失敗しました: {e}"))?;
            Ok(SaveConfigResult {
                config: sanitized,
                daemon_connected: false,
            })
        }
    }
}

#[tauri::command]
fn user_dict_add(
    reading: String,
    surface: String,
    pos: Option<UserPos>,
) -> Result<Vec<DictEntry>, String> {
    let reading = reading.trim();
    let surface = surface.trim();
    if reading.is_empty() || surface.is_empty() {
        return Err("読みと単語の両方を入力してください".to_string());
    }
    let mut client = connect_daemon()?;
    client
        .user_dict_add_with_pos(reading, surface, pos.unwrap_or_default())
        .map_err(|e| e.to_string())?;
    client
        .user_dict_list_with_pos()
        .map(map_entries)
        .map_err(|e| e.to_string())
}

/// 登録済みの語の品詞だけを差し替える（TSV の 3 列目を書き換える）。
#[tauri::command]
fn user_dict_set_pos(
    reading: String,
    surface: String,
    pos: UserPos,
) -> Result<Vec<DictEntry>, String> {
    let mut client = connect_daemon()?;
    client
        .user_dict_set_pos(&reading, &surface, pos)
        .map_err(|e| e.to_string())?;
    client
        .user_dict_list_with_pos()
        .map(map_entries)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn user_dict_remove(reading: String, surface: String) -> Result<Vec<DictEntry>, String> {
    let mut client = connect_daemon()?;
    match client
        .user_dict_remove(&reading, &surface)
        .map_err(|e| e.to_string())?
    {
        Response::Ok => {}
        Response::Error { message } => return Err(message),
        other => return Err(format!("予期しない応答: {other:?}")),
    }
    client
        .user_dict_list_with_pos()
        .map(map_entries)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn save_english_words(content: String) -> Result<(), String> {
    let mut client = connect_daemon()?;
    client
        .english_words_set(&content)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn reset_learning() -> Result<(), String> {
    let mut client = connect_daemon()?;
    client.reset_learning().map_err(|e| e.to_string())
}

#[tauri::command]
fn user_dict_export() -> Result<String, String> {
    let mut client = connect_daemon()?;
    let tsv = client.user_dict_export().map_err(|e| e.to_string())?;
    save_exported_file("nayuta-user-dict.tsv", &tsv)
}

#[tauri::command]
fn user_dict_import(tsv: String) -> Result<(usize, Vec<DictEntry>), String> {
    let mut client = connect_daemon()?;
    let added = client.user_dict_import(&tsv).map_err(|e| e.to_string())?;
    let list = client
        .user_dict_list_with_pos()
        .map(map_entries)
        .map_err(|e| e.to_string())?;
    Ok((added, list))
}

#[tauri::command]
fn user_dict_clear() -> Result<Vec<DictEntry>, String> {
    let mut client = connect_daemon()?;
    client.user_dict_clear().map_err(|e| e.to_string())?;
    client
        .user_dict_list_with_pos()
        .map(map_entries)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn learning_export() -> Result<String, String> {
    let mut client = connect_daemon()?;
    let json = client.learning_export().map_err(|e| e.to_string())?;
    save_exported_file("nayuta-online.json", &json)
}

#[tauri::command]
fn learning_import(json: String) -> Result<u64, String> {
    let mut client = connect_daemon()?;
    client.learning_import(&json).map_err(|e| e.to_string())
}

fn save_exported_file(default_name: &str, content: &str) -> Result<String, String> {
    let chosen = pick_save_path(default_name);
    let path = match chosen {
        Some(Some(p)) => p,
        Some(None) => return Err("キャンセルしました".to_string()),
        None => {
            let base = dirs_download_or_home();
            std::fs::create_dir_all(&base).map_err(|e| e.to_string())?;
            base.join(default_name)
        }
    };
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

/// Returns `Some(Some(path))` when a native save dialog chose a path, `Some(None)` if the user
/// cancelled, or `None` when no native dialog helper is available.
fn pick_save_path(default_name: &str) -> Option<Option<std::path::PathBuf>> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(out) = std::process::Command::new("zenity")
            .args([
                "--file-selection",
                "--save",
                "--confirm-overwrite",
                "--filename",
                default_name,
            ])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Some((!text.is_empty()).then(|| std::path::PathBuf::from(text)));
            }
            if out.status.code() == Some(1) {
                return Some(None);
            }
        }
        if let Ok(out) = std::process::Command::new("kdialog")
            .args(["--getsavefilename", default_name])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Some((!text.is_empty()).then(|| std::path::PathBuf::from(text)));
            }
            if out.status.code() == Some(1) {
                return Some(None);
            }
        }
        None
    }
    #[cfg(target_os = "windows")]
    {
        let escaped = default_name.replace('\'', "''");
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.SaveFileDialog; \
             $d.FileName = '{escaped}'; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ Write-Output $d.FileName }} else {{ exit 2 }}"
        );
        let mut dialog = std::process::Command::new("powershell");
        dialog.args(["-NoProfile", "-STA", "-Command", &script]);
        hide_console(&mut dialog);
        if let Ok(out) = dialog.output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
                return Some((!text.is_empty()).then(|| std::path::PathBuf::from(text)));
            }
            if out.status.code() == Some(2) {
                return Some(None);
            }
        }
        None
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = default_name;
        None
    }
}

fn dirs_download_or_home() -> std::path::PathBuf {
    #[cfg(target_os = "windows")]
    let home = std::env::var_os("USERPROFILE").map(std::path::PathBuf::from);
    #[cfg(not(target_os = "windows"))]
    let home = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let home = home.unwrap_or_else(|| std::path::PathBuf::from("."));
    let downloads = home.join("Downloads");
    if downloads.is_dir() {
        downloads
    } else {
        home
    }
}

#[tauri::command]
fn restart_daemon() -> Result<(), String> {
    if let Ok(mut client) = NayutaClient::connect(ClientConfig {
        client_name: "nayuta-settings".to_string(),
        auto_spawn: false,
        timeout: Duration::from_secs(1),
        ..ClientConfig::default()
    }) {
        let _ = client.shutdown();
    }
    // Brief pause so the old daemon removes its socket before auto-spawning a fresh one.
    std::thread::sleep(Duration::from_millis(120));
    connect_daemon().map(|_| ())
}

#[tauri::command]
async fn check_updates(include_prereleases: bool) -> Result<UpdateCheckResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let cfg = UpdaterConfig::from_env(include_prereleases);
        check_for_updates(&cfg).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// 適用処理の進捗を UI へ送るペイロード（`update-progress` イベント）。
///
/// `stage` は `nayuta_updater::ApplyStage::id()` と同じ機械可読 ID で、UI はこれを
/// 表示文言とボタンの活性条件に使う。`fraction` は総バイト数が不明なとき `null`。
#[derive(Debug, Clone, Serialize)]
struct UpdateProgressPayload {
    stage: &'static str,
    received_bytes: u64,
    total_bytes: Option<u64>,
    fraction: Option<f64>,
}

impl From<ApplyProgress> for UpdateProgressPayload {
    fn from(progress: ApplyProgress) -> Self {
        Self {
            stage: progress.stage.id(),
            received_bytes: progress.received_bytes,
            total_bytes: progress.total_bytes,
            fraction: progress.fraction(),
        }
    }
}

#[tauri::command]
async fn apply_update(
    app: tauri::AppHandle,
    check: UpdateCheckResult,
) -> Result<UpdateApplyResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        run_apply_update_with_progress(&check, true, |progress| {
            let _ = app.emit("update-progress", UpdateProgressPayload::from(progress));
        })
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// コンソールアプリ（`cmd` / `powershell`）を起動したときにウィンドウが一瞬出ないようにする。
///
/// `CREATE_NO_WINDOW` を付けないと、Tauri から `cmd /C start` や `powershell.exe` を
/// 呼ぶたびにコンソールウィンドウが点滅する（Windows の既定の挙動）。
#[cfg(target_os = "windows")]
fn hide_console(command: &mut std::process::Command) -> &mut std::process::Command {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW)
}

#[tauri::command]
fn open_release_page(url: String) -> Result<(), String> {
    if !url.starts_with("https://github.com/") {
        return Err("許可されていない URL です".to_string());
    }
    #[cfg(target_os = "linux")]
    let spawn = std::process::Command::new("xdg-open").arg(&url).spawn();
    #[cfg(target_os = "windows")]
    let spawn = {
        let mut opener = std::process::Command::new("cmd");
        opener.args(["/C", "start", "", &url]);
        hide_console(&mut opener);
        opener.spawn()
    };
    #[cfg(target_os = "macos")]
    let spawn = std::process::Command::new("open").arg(&url).spawn();
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    let spawn: std::io::Result<std::process::Child> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "unsupported OS",
    ));
    spawn.map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
fn exit_app(app: tauri::AppHandle) {
    app.exit(0);
}

#[tauri::command]
fn restart_app(app: tauri::AppHandle) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    // After an in-place Linux tarball/.deb update overwrites the running binary, `/proc/self/exe`
    // resolves with a trailing ` (deleted)` suffix; launch the updated on-disk path instead.
    #[cfg(unix)]
    let exe = if !exe.exists() {
        exe.to_string_lossy()
            .strip_suffix(" (deleted)")
            .map(std::path::PathBuf::from)
            .filter(|candidate| candidate.exists())
            .unwrap_or(exe)
    } else {
        exe
    };
    std::process::Command::new(&exe)
        .spawn()
        .map_err(|e| format!("設定アプリを再起動できませんでした: {e}"))?;
    app.exit(0);
    Ok(())
}

fn main() {
    // On Wayland sessions, GTK3's `im-fcitx5.so` module misreports the WebKitGTK preedit caret
    // offset (anchoring it before the preedit text), whereas GTK3's native `wayland` IM module
    // (`zwp_text_input_v3`) places the caret accurately at the end of the preedit.
    #[cfg(target_os = "linux")]
    {
        let on_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
        let forced_x11 = std::env::var("GDK_BACKEND")
            .map(|v| v.trim().eq_ignore_ascii_case("x11"))
            .unwrap_or(false);
        let keep_env = std::env::var_os("NAYUTA_KEEP_GTK_IM_MODULE").is_some();
        if on_wayland && !forced_x11 && !keep_env {
            std::env::set_var("GTK_IM_MODULE", "wayland");
        }
    }

    tauri::Builder::default()
        .setup(|app| {
            #[cfg(target_os = "linux")]
            {
                use tauri::Manager;
                use webkit2gtk::{InputMethodContextExt, WebViewExt};
                // `wry` calls `input_context.set_enable_preedit(false)` on WebKitGTK, which hides
                // inline IME preedit inside `<input>` / `<textarea>` until commit. Re-enable it
                // so Japanese composition renders inline naturally.
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.with_webview(|platform| {
                        if let Some(im_ctx) = platform.inner().input_method_context() {
                            im_ctx.set_enable_preedit(true);
                        }
                    });
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = app;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_state,
            get_settings_catalog,
            save_config,
            user_dict_add,
            user_dict_set_pos,
            user_dict_remove,
            user_dict_export,
            user_dict_import,
            user_dict_clear,
            save_english_words,
            reset_learning,
            learning_export,
            learning_import,
            restart_daemon,
            check_updates,
            apply_update,
            open_release_page,
            exit_app,
            restart_app,
            keymap_conflicts,
            default_keymap,
        ])
        .run(tauri::generate_context!())
        .expect("error while running nayuta-settings");
}

#[cfg(test)]
mod tests {
    use super::*;
    use nayuta_proto::ThemeMode;
    use nayuta_updater::{ApplyProgress, ApplyStage};

    /// テスト専用の一時ディレクトリを掘り、その中の `config.toml` のパスを返す。
    ///
    /// `tempfile` を足さずに済ませるため、プロセス ID とタグ名で一意にする（各テストは
    /// 別のタグを使うので、テストが並列に走っても衝突しない）。
    fn temp_config_path(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nayuta-settings-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("一時ディレクトリを作れない");
        dir.join("config.toml")
    }

    fn remove_temp_config(path: &std::path::Path) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    fn sample_payload() -> AppStatePayload {
        AppStatePayload {
            daemon_connected: false,
            daemon_error: Some("オフライン".to_string()),
            endpoint: "nayuta.sock".to_string(),
            config_path: "/tmp/config.toml".to_string(),
            current_version: "0.3.4".to_string(),
            status: None,
            config: NayutaConfig::default(),
            user_dict: vec![
                DictEntry::from(UserDictEntry::with_pos(
                    "なゆた",
                    "Nayuta",
                    UserPos::ProperNoun,
                )),
                DictEntry::from(UserDictEntry::new("とうきょう", "東京")),
            ],
            english_words: String::new(),
            catalog: get_settings_catalog(),
            pos_options: user_pos_options(),
        }
    }

    #[test]
    fn dict_entry_serializes_the_pos_id_and_label() {
        let entry = DictEntry::from(UserDictEntry::with_pos(
            "なゆた",
            "Nayuta",
            UserPos::ProperNoun,
        ));
        let json = serde_json::to_value(&entry).expect("DictEntry を JSON にできない");
        assert_eq!(json["reading"], "なゆた");
        assert_eq!(json["surface"], "Nayuta");
        // `pos` は serde 表現、`pos_id` は TSV の 3 列目、`pos_label` は画面のバッジ。
        assert_eq!(json["pos"], "proper_noun");
        assert_eq!(json["pos_id"], "proper");
        assert_eq!(json["pos_label"], "固有名詞");

        // 既定の品詞は名詞で、TSV の 3 列目を省略できる値になる。
        let noun = DictEntry::from(UserDictEntry::new("とうきょう", "東京"));
        assert_eq!(noun.pos, UserPos::Noun);
        assert_eq!(noun.pos_id, "noun");
        assert_eq!(noun.pos_label, "名詞");
        assert_eq!(
            serde_json::to_value(noun.pos).expect("UserPos を JSON にできない"),
            serde_json::Value::String("noun".to_string())
        );
    }

    #[test]
    fn pos_options_are_catalog_driven_and_round_trip_through_the_commands() {
        let options = user_pos_options();
        let labels: Vec<&str> = options.iter().map(|option| option.label.as_str()).collect();
        // 名詞 → 固有名詞 → 人名 → 地名 → その他 の巡回順。
        assert_eq!(labels, vec!["名詞", "固有名詞", "人名", "地名", "その他"]);

        let catalog_labels: Vec<String> = SettingsCatalog::item("user_dict_pos")
            .and_then(|item| match item.control {
                SettingControl::Choice { options } => Some(options),
                _ => None,
            })
            .expect("カタログに品詞の選択肢がある")
            .into_iter()
            .map(|option| option.label)
            .collect();
        for option in &options {
            // 文言はカタログと同じ、ID は TSV と同じ、value はコマンドが受理する形。
            assert!(catalog_labels.contains(&option.label));
            assert_eq!(
                UserPos::from_id(&option.id).map(UserPos::label),
                Some(option.label.as_str())
            );
            let decoded: UserPos =
                serde_json::from_value(serde_json::Value::String(option.value.clone()))
                    .expect("value がコマンドの引数として読めない");
            assert_eq!(decoded.id(), option.id);
        }
    }

    #[test]
    fn app_state_payload_carries_the_desktop_catalog_and_the_dict() {
        let payload = sample_payload();
        let json = serde_json::to_value(&payload).expect("AppStatePayload を JSON にできない");

        let categories = json["catalog"].as_array().expect("catalog が配列でない");
        assert_eq!(
            categories.len(),
            SettingsCatalog::category_ids().len(),
            "Desktop のカテゴリ数が設計と違う"
        );
        let ids: Vec<&str> = categories
            .iter()
            .map(|category| category["id"].as_str().expect("カテゴリ ID が無い"))
            .collect();
        assert_eq!(ids, SettingsCatalog::category_ids().to_vec());
        for category in categories {
            assert!(!category["title"].as_str().unwrap_or_default().is_empty());
            assert!(!category["items"]
                .as_array()
                .expect("items が配列でない")
                .is_empty());
        }

        // 新しい UI が使う項目が Desktop スコープに出ている。
        let item_ids: Vec<&str> = categories
            .iter()
            .flat_map(|category| {
                category["items"]
                    .as_array()
                    .expect("items が配列でない")
                    .iter()
            })
            .map(|item| item["id"].as_str().expect("項目 ID が無い"))
            .collect();
        for id in [
            "user_dict_prefer_top",
            "english_prediction",
            "theme",
            "user_dict_pos",
        ] {
            assert!(item_ids.contains(&id), "Desktop カタログに {id} が無い");
        }

        // 辞書は品詞付きで載る。
        let dict = json["user_dict"]
            .as_array()
            .expect("user_dict が配列でない");
        assert_eq!(dict.len(), 2);
        assert_eq!(dict[0]["pos_label"], "固有名詞");
        assert_eq!(dict[1]["pos_id"], "noun");
        assert_eq!(
            json["pos_options"].as_array().expect("pos_options").len(),
            5
        );
    }

    #[test]
    fn offline_config_round_trips_prefer_top_prediction_and_theme() {
        let path = temp_config_path("roundtrip");
        let config = NayutaConfig {
            user_dict_prefer_top: false,
            english_prediction: false,
            theme: ThemeMode::Dark,
            ..NayutaConfig::default()
        };

        save_config_offline(&path, &config).expect("config.toml を書けない");
        let text = std::fs::read_to_string(&path).expect("config.toml を読めない");
        assert!(text.contains("user_dict_prefer_top = false"));
        assert!(text.contains("english_prediction = false"));
        assert!(text.contains("theme = \"dark\""));

        let loaded = load_config_offline(&path);
        assert!(!loaded.user_dict_prefer_top);
        assert!(!loaded.english_prediction);
        assert_eq!(loaded.theme, ThemeMode::Dark);

        // 既定値（true / true / system）へ戻す往復も通る。
        save_config_offline(&path, &NayutaConfig::default()).expect("config.toml を上書きできない");
        let loaded = load_config_offline(&path);
        assert!(loaded.user_dict_prefer_top);
        assert!(loaded.english_prediction);
        assert_eq!(loaded.theme, ThemeMode::System);

        // 明示指定した明るいテーマも保持される。
        let light = NayutaConfig {
            theme: ThemeMode::Light,
            ..NayutaConfig::default()
        };
        save_config_offline(&path, &light).expect("config.toml を上書きできない");
        assert_eq!(load_config_offline(&path).theme, ThemeMode::Light);

        remove_temp_config(&path);
    }

    #[test]
    fn offline_config_defaults_new_keys_when_the_file_predates_them() {
        let path = temp_config_path("legacy");
        // 統合前の `config.toml`（3 キーとも書かれていない）。
        std::fs::write(&path, "live_conversion = false\n").expect("config.toml を書けない");

        let loaded = load_config_offline(&path);
        assert!(!loaded.live_conversion);
        assert!(loaded.user_dict_prefer_top, "既定は先頭固定オン");
        assert!(loaded.english_prediction, "既定は英単語予測オン");
        assert_eq!(loaded.theme, ThemeMode::System, "既定は OS 追従");

        remove_temp_config(&path);
    }

    #[test]
    fn update_progress_payload_exposes_stage_and_fraction() {
        let payload = UpdateProgressPayload::from(ApplyProgress {
            stage: ApplyStage::Downloading,
            received_bytes: 512,
            total_bytes: Some(2048),
        });
        assert_eq!(payload.stage, "downloading");
        assert_eq!(payload.received_bytes, 512);
        assert_eq!(payload.total_bytes, Some(2048));
        assert_eq!(payload.fraction, Some(0.25));

        // 総バイト数が不明なら進捗率は null（UI は不定表示にする）。
        let unknown = UpdateProgressPayload::from(ApplyProgress {
            stage: ApplyStage::Verifying,
            received_bytes: 0,
            total_bytes: None,
        });
        assert_eq!(unknown.stage, "verifying");
        assert_eq!(unknown.fraction, None);

        let json = serde_json::to_value(&payload).expect("進捗ペイロードを JSON にできない");
        assert_eq!(json["stage"], "downloading");
        assert_eq!(json["fraction"], 0.25);
    }

    #[test]
    fn the_desktop_catalog_is_not_empty() {
        let catalog = get_settings_catalog();
        assert_eq!(catalog.len(), SettingsCatalog::category_ids().len());
        for category in &catalog {
            assert!(
                !category.items.is_empty(),
                "カテゴリ {} に Desktop 向けの項目が無い",
                category.id
            );
        }
        // カタログから引いた項目は値域も揃っている。
        let theme = SettingsCatalog::item("theme").expect("テーマの項目がある");
        let SettingControl::Choice { options } = theme.control else {
            panic!("テーマは択一であるべき");
        };
        let values: Vec<&str> = options.iter().map(|option| option.value.as_str()).collect();
        assert_eq!(values, vec!["system", "light", "dark"]);
        for option in &options {
            assert_eq!(
                ThemeMode::parse(&option.value).map(ThemeMode::as_str),
                Some(option.value.as_str())
            );
        }
    }
}
