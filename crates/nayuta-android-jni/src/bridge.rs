//! JNI から呼ぶコア API。
//!
//! `libnayuta_android.so` の JNI エントリポイント（`src/jni_api.rs`）は、ここにある
//! 純 Rust の関数を呼ぶだけの薄いラッパにしてある。 そのため `cargo test -p nayuta-android-jni`
//! がホスト上で全 API を検証できる（`docs/rust-unification.md` §5.1 / §6.3）。
//!
//! ハンドルは `u64` の不透明な ID で、`0` は「無効」。 プロセス内に複数のランタイムを
//! 作れるが、IME は 1 個だけ作る想定（`NayutaRuntime` は 1 プロセス 1 個が前提）。

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nayuta_engine::{
    Converter, EngineAssetOverrides, NayutaEngine, Segment, DEFAULT_INTRA_THREADS,
};
use nayuta_proto::{
    EngineStatus, InputAction, InputMode, NayutaConfig, Platform, SessionAction, SettingsCatalog,
    UiUpdate, UserPos,
};
use nayuta_runtime::{NayutaRuntime, RuntimeConfig};
use serde::Serialize;
use serde_json::json;

/// `nativeStatusJson` が失敗したときに返す既定 JSON。
pub const FALLBACK_STATUS_JSON: &str = "{\"engine_status\":\"failed\",\"has_scorer\":false,\
\"has_refiner\":false,\"online_updates\":0,\"user_dict_entries\":0,\"engine_loaded\":false}";

/// 変換結果が無いときの JSON（空配列）。
pub const EMPTY_ARRAY_JSON: &str = "[]";

/// 無効なハンドルを表す値。
pub const INVALID_HANDLE: u64 = 0;

/// `serde_json` への書き出し（失敗しても JSON として壊れない文字列を返す）。
pub fn to_json<T>(value: &T) -> String
where
    T: Serialize + ?Sized,
{
    serde_json::to_string(value)
        .unwrap_or_else(|e| json!({ "error": format!("serialization failed: {e}") }).to_string())
}

/// 失敗を表す [`UiUpdate`] JSON。
///
/// キーは消費扱い（`handled = true`）にし、誤って入力欄へ文字を流さない。
pub fn error_ui_json(message: &str) -> String {
    to_json(&UiUpdate::passthrough().handled(true).aux(message))
}

/// エンジンが無いときの [`UiUpdate`]（`handled = true` で入力を握りつぶす）。
pub fn unavailable_ui_json(message: &str) -> String {
    error_ui_json(message)
}

fn engine_status_name(status: EngineStatus) -> &'static str {
    match status {
        EngineStatus::Loading => "loading",
        EngineStatus::Ready => "ready",
        EngineStatus::Degraded => "degraded",
        EngineStatus::Failed => "failed",
    }
}

/// JNI ハンドル 1 個分の状態。
#[derive(Debug)]
pub struct Bridge {
    runtime: Arc<NayutaRuntime>,
    /// バックグラウンド読み込みスレッド（破棄時に join する）。
    loader: Mutex<Option<JoinHandle<()>>>,
}

#[derive(Debug, Default)]
struct Registry {
    next: u64,
    bridges: HashMap<u64, Arc<Bridge>>,
}

fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        Mutex::new(Registry {
            // `0` は無効ハンドルなので `1` から払い出す。
            next: 1,
            bridges: HashMap::new(),
        })
    })
}

fn lock_registry() -> MutexGuard<'static, Registry> {
    registry().lock().unwrap_or_else(PoisonError::into_inner)
}

fn bridge(handle: u64) -> Option<Arc<Bridge>> {
    lock_registry().bridges.get(&handle).cloned()
}

fn runtime(handle: u64) -> Option<Arc<NayutaRuntime>> {
    bridge(handle).map(|bridge| Arc::clone(&bridge.runtime))
}

fn engine(handle: u64) -> Option<Arc<NayutaEngine>> {
    runtime(handle)?.engine()
}

/// `nativeCreateRuntime` の引数をまとめたもの。
///
/// JNI は 15 個の引数を取るので、コア側ではこの構造体に詰め替えて受け取る。
#[derive(Clone, Debug, Default)]
pub struct CreateRuntimeParams {
    /// `filesDir` 相当（`user_dict.tsv` / `semantic_learner.json` / `en_words.txt`）。
    pub data_dir: Option<PathBuf>,
    /// `filesDir/config.toml`。
    pub config_path: Option<PathBuf>,
    /// アセットのラベル用ディレクトリ（APK 内アセットを fd で渡す場合は実体が無くてよい）。
    pub assets_dir: Option<PathBuf>,
    /// `<nativeLibraryDir>/libonnxruntime.so`。
    pub ort_dylib_path: Option<PathBuf>,
    /// APK 内アセットの差し替え。
    pub assets: EngineAssetOverrides,
    /// ONNX セッションあたりの intra-op スレッド数。
    pub intra_threads: Option<usize>,
}

impl CreateRuntimeParams {
    /// `fd < 0`（Kotlin の「未使用」）を `None` に落とす。
    pub fn set_bundle_fd(&mut self, fd: i32, offset: u64, length: u64) {
        self.assets.bundle_fd = asset_fd(fd, offset, length);
    }

    /// `model/boundary_katakana.onnx` の位置。
    pub fn set_boundary_fd(&mut self, fd: i32, offset: u64, length: u64) {
        self.assets.boundary_fd = asset_fd(fd, offset, length);
    }

    /// `model/surface_refiner.onnx` の位置。
    pub fn set_refiner_fd(&mut self, fd: i32, offset: u64, length: u64) {
        self.assets.refiner_fd = asset_fd(fd, offset, length);
    }
}

/// `(fd, offset, length)` を [`nayuta_engine::EngineAssetFd`] にする（未使用なら `None`）。
fn asset_fd(fd: i32, offset: u64, length: u64) -> Option<nayuta_engine::EngineAssetFd> {
    let spec = nayuta_engine::EngineAssetFd { fd, offset, length };
    spec.is_usable().then_some(spec)
}

/// 呼び出し側（Kotlin `AssetFileDescriptor.use {}`）が `create_runtime` 復帰直後に
/// 元 fd を閉じてもバックグラウンド読み込みスレッドが安全に読めるよう、同期的に fd を複製する。
#[cfg(unix)]
fn dup_asset_fds(assets: &mut EngineAssetOverrides) -> Vec<std::os::fd::OwnedFd> {
    use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};

    let mut owned: Vec<OwnedFd> = Vec::with_capacity(3);
    for slot in [&mut assets.bundle_fd, &mut assets.boundary_fd, &mut assets.refiner_fd] {
        let Some(spec) = slot.as_mut() else {
            continue;
        };
        // SAFETY: `create_runtime` の呼び出し中は Kotlin 側の `AssetFileDescriptor` が
        // まだ開いている前提で、非負の fd から `F_DUPFD_CLOEXEC` で独立した所有 fd を得る。
        let cloned = unsafe { BorrowedFd::borrow_raw(spec.fd) }.try_clone_to_owned();
        match cloned {
            Ok(dup_fd) => {
                spec.fd = dup_fd.as_raw_fd();
                owned.push(dup_fd);
            }
            Err(error) => {
                tracing::warn!("failed to duplicate asset fd {}: {error}", spec.fd);
                *slot = None;
            }
        }
    }
    owned
}

/// ランタイムを作り、エンジンの読み込みをバックグラウンドで始める。
///
/// 返るハンドルは [`destroy_runtime`] で破棄する。 エンジンの読み込み完了は
/// [`await_engine_ready`] で待てる（待たずに [`status_json`] を叩いてもよい）。
pub fn create_runtime(params: CreateRuntimeParams) -> u64 {
    #[cfg(target_os = "android")]
    crate::android_log::init_once();
    let intra_threads = params.intra_threads.unwrap_or(DEFAULT_INTRA_THREADS);
    let runtime_config = RuntimeConfig {
        assets: params.assets_dir,
        data: params.data_dir,
        config_path: params.config_path,
        intra_threads: params.intra_threads,
    };
    // fd の複製は unix だけで行う。Windows まで `mut` を付けると `unused_mut` で落ちる。
    #[cfg(unix)]
    let mut assets = params.assets;
    #[cfg(not(unix))]
    let assets = params.assets;
    #[cfg(unix)]
    let owned_fds = dup_asset_fds(&mut assets);
    // 上書きが 1 つも無ければ Desktop と同じファイル読み込みへ戻す。
    let assets_override = Some(assets).filter(|assets| !assets.is_empty());
    let runtime = Arc::new(NayutaRuntime::new_with_engine_assets(
        runtime_config,
        assets_override,
        params.ort_dylib_path,
    ));
    let loader_runtime = Arc::clone(&runtime);
    let loader = std::thread::Builder::new()
        .name("nayuta-engine-load".to_string())
        .spawn(move || {
            #[cfg(unix)]
            let _keep_fds_until_loaded = owned_fds;
            loader_runtime.load_engine_sync(intra_threads);
        })
        .ok();
    if loader.is_none() {
        tracing::error!("could not start the engine loader thread");
    }
    let entry = Arc::new(Bridge {
        runtime,
        loader: Mutex::new(loader),
    });

    let mut registry = lock_registry();
    let handle = registry.next;
    registry.next = handle.saturating_add(1);
    registry.bridges.insert(handle, entry);
    handle
}

/// ハンドルを破棄する（読み込み中なら完了まで待ってから解放する）。
pub fn destroy_runtime(handle: u64) -> bool {
    let Some(entry) = lock_registry().bridges.remove(&handle) else {
        return false;
    };
    entry.runtime.shutdown();
    let loader = entry
        .loader
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    if let Some(loader) = loader {
        // 読み込みスレッドが assets を掴んだまま `.so` を解放しないよう待つ。
        let _ = loader.join();
    }
    true
}

/// 存在するハンドルの数（診断用）。
pub fn runtime_count() -> usize {
    lock_registry().bridges.len()
}

/// バックグラウンド読み込みが終わるまで待つ。
///
/// `timeout_ms` を過ぎても `Loading` のままなら `false`。 `Ready` / `Degraded` /
/// `Failed` のいずれかになった時点で `true`。
pub fn await_engine_ready(handle: u64, timeout_ms: u64) -> bool {
    let Some(runtime) = runtime(handle) else {
        return false;
    };
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        if !matches!(runtime.engine_status(), EngineStatus::Loading) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// エンジン稼働状況の JSON。
pub fn status_json(handle: u64) -> String {
    let Some(runtime) = runtime(handle) else {
        return FALLBACK_STATUS_JSON.to_string();
    };
    let status = runtime.status();
    json!({
        "engine_status": engine_status_name(status.engine_status),
        "has_scorer": status.has_scorer,
        "has_refiner": status.has_refiner,
        "online_updates": status.online_updates,
        "user_dict_entries": status.user_dict_entries,
        "engine_loaded": runtime.engine().is_some(),
        "sessions": runtime.session_count(),
    })
    .to_string()
}

/// セッションを作る（失敗時は [`INVALID_HANDLE`]）。
pub fn create_session(handle: u64) -> u64 {
    match runtime(handle) {
        Some(runtime) => runtime.create_session(),
        None => INVALID_HANDLE,
    }
}

/// セッションを破棄する。存在しなければ `false`。
pub fn destroy_session(handle: u64, session: u64) -> bool {
    let Some(runtime) = runtime(handle) else {
        return false;
    };
    if runtime.session(session).is_none() {
        return false;
    }
    runtime.destroy_session(session);
    true
}

/// ハンドルのセッション数。
pub fn session_count(handle: u64) -> usize {
    runtime(handle)
        .map(|runtime| runtime.session_count())
        .unwrap_or(0)
}

/// セッション内部状態のデバッグスナップショット JSON（Android `DebugApi` 用）。
///
/// 未知ハンドル・未知セッション時は `{"state":"Idle","reading":""}` の安全側 JSON を返す。
pub fn session_snapshot_json(handle: u64, session: u64) -> String {
    let Some(snapshot) = runtime(handle).and_then(|rt| rt.session_snapshot(session)) else {
        return json!({
            "state": "Idle",
            "reading": "",
            "cursor": 0,
            "mode": "Hiragana",
            "live_preview": serde_json::Value::Null,
            "segment_bounds": [],
            "segment_surfaces": [],
            "segment_candidates": [],
            "segment_selected": [],
            "segment_touched": [],
            "segment_ambiguous": [],
            "segment_ambiguity_scores": [],
            "focused_segment": 0,
            "ambiguous_focus": true,
        })
        .to_string();
    };
    json!({
        "state": snapshot.state,
        "reading": snapshot.reading,
        "cursor": snapshot.cursor,
        "mode": snapshot.mode,
        "live_preview": snapshot.live_preview,
        "segment_bounds": snapshot.segment_bounds,
        "segment_surfaces": snapshot.segment_surfaces,
        "segment_candidates": snapshot.segment_candidates,
        "segment_selected": snapshot.segment_selected,
        "segment_touched": snapshot.segment_touched,
        "segment_ambiguous": snapshot.segment_ambiguous,
        "segment_ambiguity_scores": snapshot.segment_ambiguity_scores,
        "focused_segment": snapshot.focused_segment,
        "ambiguous_focus": snapshot.ambiguous_focus,
    })
    .to_string()
}

/// かな 1 文字を `kind`（`"cycle"` / `"small"` / `"dakuten"` / `"handakuten"`）で変換する。
///
/// `Idle` 中に確定済みテキストの直前 1 文字を置き換える用途。変化しなければ空文字列を返す。
pub fn transform_kana_char(text: &str, kind: &str) -> String {
    let mut chars = text.chars();
    let (Some(ch), None) = (chars.next(), chars.next()) else {
        return String::new();
    };
    let next = match kind {
        "cycle" => nayuta_session::cycle_kana_mark(ch),
        "small" => nayuta_session::apply_small(ch),
        "dakuten" => nayuta_session::apply_dakuten(ch),
        "handakuten" => nayuta_session::apply_handakuten(ch),
        _ => None,
    };
    next.map(|c| c.to_string()).unwrap_or_default()
}

/// `InputAction` JSON をセッションへ流し、`UiUpdate` JSON を返す。
pub fn process_action_json(
    handle: u64,
    session: u64,
    action_json: &str,
    left_context: Option<&str>,
    right_context: Option<&str>,
    inhibit_learning: bool,
) -> String {
    let Some(runtime) = runtime(handle) else {
        return error_ui_json("unknown runtime handle");
    };
    let action: InputAction = match serde_json::from_str(action_json) {
        Ok(action) => action,
        Err(e) => return error_ui_json(&format!("invalid InputAction JSON: {e}")),
    };
    let action = SessionAction::new(session, action)
        .with_context(
            left_context.map(str::to_string),
            right_context.map(str::to_string),
        )
        .with_learning_inhibited(inhibit_learning);
    match runtime.process_action(&action) {
        Ok(update) => to_json(&update),
        Err(e) => error_ui_json(&e.to_string()),
    }
}

/// ライブ変換タイマー発火時の `UiUpdate` JSON。
pub fn trigger_live_convert_json(
    handle: u64,
    session: u64,
    left_context: Option<&str>,
    right_context: Option<&str>,
) -> String {
    let Some(runtime) = runtime(handle) else {
        return error_ui_json("unknown runtime handle");
    };
    match runtime.trigger_live_convert(session, left_context, right_context) {
        Ok(update) => to_json(&update),
        Err(e) => error_ui_json(&e.to_string()),
    }
}

/// フォーカスを外したときの `UiUpdate` JSON（未確定を確定する）。
pub fn focus_out_json(handle: u64, session: u64) -> String {
    let Some(runtime) = runtime(handle) else {
        return error_ui_json("unknown runtime handle");
    };
    match runtime.focus_out(session) {
        Ok(update) => to_json(&update),
        Err(e) => error_ui_json(&e.to_string()),
    }
}

/// セッションを初期状態へ戻す。
pub fn reset_session_json(handle: u64, session: u64) -> String {
    let Some(runtime) = runtime(handle) else {
        return error_ui_json("unknown runtime handle");
    };
    match runtime.reset(session) {
        Ok(update) => to_json(&update),
        Err(e) => error_ui_json(&e.to_string()),
    }
}

/// 入力モードを切り替える。
pub fn set_input_mode_json(handle: u64, session: u64, mode_json: &str) -> String {
    let Some(runtime) = runtime(handle) else {
        return error_ui_json("unknown runtime handle");
    };
    let Some(mode) = parse_input_mode(mode_json) else {
        return error_ui_json(&format!("invalid InputMode: {mode_json}"));
    };
    match runtime.set_input_mode(session, mode) {
        Ok(update) => to_json(&update),
        Err(e) => error_ui_json(&e.to_string()),
    }
}

/// [`InputMode`] の JSON（`"hiragana"`）と素の単語（`hiragana`）の両方を受ける。
fn parse_input_mode(raw: &str) -> Option<InputMode> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(mode) = serde_json::from_str::<InputMode>(trimmed) {
        return Some(mode);
    }
    match trimmed.trim_matches('"').to_ascii_lowercase().as_str() {
        "hiragana" | "kana" | "japanese" => Some(InputMode::Hiragana),
        "alphanumeric" | "ascii" | "latin" => Some(InputMode::Alphanumeric),
        _ => None,
    }
}

/// 全文変換の候補 JSON（`Vec<String>`）。
pub fn convert_json(handle: u64, reading: &str, left_context: &str, right_context: &str) -> String {
    match engine(handle) {
        Some(engine) => {
            to_json(&engine.convert_with_right_context(reading, left_context, right_context))
        }
        None => EMPTY_ARRAY_JSON.to_string(),
    }
}

/// 文節変換の候補 JSON（`Vec<Segment>` 相当）。
pub fn segments_json(
    handle: u64,
    reading: &str,
    left_context: &str,
    right_context: &str,
) -> String {
    let Some(engine) = engine(handle) else {
        return EMPTY_ARRAY_JSON.to_string();
    };
    let segments = engine.segments_with_right_context(reading, left_context, right_context);
    segments_to_json(&segments)
}

/// [`Segment`] を JSON 化する（`nayuta-engine` の型は `Serialize` を持たない）。
fn segments_to_json(segments: &[Segment]) -> String {
    let items: Vec<serde_json::Value> = segments
        .iter()
        .map(|segment| {
            json!({
                "start": segment.start,
                "end": segment.end,
                "candidates": segment.candidates,
                "ambiguous": segment.ambiguous,
                "ambiguity_score": segment.ambiguity_score,
            })
        })
        .collect();
    serde_json::Value::Array(items).to_string()
}

/// 読み 1 語分の候補 JSON。
pub fn candidates_for_json(handle: u64, reading: &str) -> String {
    match engine(handle) {
        Some(engine) => to_json(&engine.candidates_for(reading)),
        None => EMPTY_ARRAY_JSON.to_string(),
    }
}

/// 手動選択した語をユーザー辞書へ自動登録してよいか。
pub fn should_auto_learn_user_word(handle: u64, reading: &str, surface: &str) -> bool {
    engine(handle).is_some_and(|engine| engine.should_auto_learn_user_word(reading, surface))
}

/// 確定結果を学習する（`candidatesJson` は `Vec<String>`）。
pub fn learn(
    handle: u64,
    context: &str,
    reading: &str,
    candidates_json: &str,
    chosen: usize,
) -> bool {
    let Some(engine) = engine(handle) else {
        return false;
    };
    let candidates: Vec<String> = match serde_json::from_str(candidates_json) {
        Ok(candidates) => candidates,
        Err(e) => {
            tracing::warn!("invalid candidates JSON for learn(): {e}");
            return false;
        }
    };
    engine.learn(context, reading, &candidates, chosen);
    true
}

/// 英単語予測の候補 JSON。
pub fn suggest_english_json(handle: u64, prefix: &str, limit: usize) -> String {
    match engine(handle) {
        Some(engine) => to_json(&engine.suggest_english_words(prefix, limit)),
        None => EMPTY_ARRAY_JSON.to_string(),
    }
}

/// 英単語予測候補の採用を記録する。
pub fn record_accepted_english(handle: u64, word: &str) -> bool {
    let Some(engine) = engine(handle) else {
        return false;
    };
    engine.record_accepted_english(word);
    true
}

/// 現在の設定 JSON（`config.toml` と同じキー構成）。
pub fn get_config_json(handle: u64) -> String {
    match runtime(handle) {
        Some(runtime) => to_json(&runtime.get_config()),
        None => to_json(&NayutaConfig::default()),
    }
}

/// 設定 JSON を保存して反映し、**保存後の設定**を返す。
///
/// パースに失敗した場合は保存せず、いま効いている設定を返す（呼び出し側は
/// 返ってきた JSON をそのまま UI へ反映すればよい）。
pub fn set_config_json(handle: u64, config_json: &str) -> String {
    let Some(runtime) = runtime(handle) else {
        return to_json(&NayutaConfig::default());
    };
    let parsed: NayutaConfig = match serde_json::from_str(config_json) {
        Ok(config) => config,
        Err(e) => {
            tracing::warn!("invalid config JSON: {e}");
            return to_json(&runtime.get_config());
        }
    };
    match runtime.set_config(&parsed) {
        Ok(saved) => to_json(&saved),
        Err(e) => {
            tracing::warn!("failed to save the config: {e}");
            to_json(&runtime.get_config())
        }
    }
}

/// 設定画面のカタログ JSON（6 カテゴリ）。
pub fn settings_catalog_json(platform: &str) -> String {
    let platform = if platform.trim().eq_ignore_ascii_case("desktop") {
        Platform::Desktop
    } else {
        Platform::Android
    };
    to_json(&SettingsCatalog::categories(platform))
}

/// ユーザー辞書の全内容 JSON（`[{reading, surface, pos}]`）。
pub fn user_dict_list_json(handle: u64) -> String {
    match runtime(handle).map(|runtime| runtime.user_dict_entries_with_pos()) {
        Some(Ok(entries)) => to_json(&entries),
        Some(Err(e)) => {
            tracing::warn!("failed to list the user dictionary: {e}");
            EMPTY_ARRAY_JSON.to_string()
        }
        None => EMPTY_ARRAY_JSON.to_string(),
    }
}

/// 品詞付きでユーザー辞書へ追加する。
pub fn user_dict_add(handle: u64, reading: &str, surface: &str, pos_id: &str) -> bool {
    let Some(pos) = parse_user_pos(pos_id) else {
        return false;
    };
    match runtime(handle).map(|runtime| runtime.user_dict_add_with_pos(reading, surface, pos)) {
        Some(Ok(added)) => added,
        Some(Err(e)) => {
            tracing::warn!("failed to add a user dictionary entry: {e}");
            false
        }
        None => false,
    }
}

/// 登録済みエントリの品詞を変える。
pub fn user_dict_set_pos(handle: u64, reading: &str, surface: &str, pos_id: &str) -> bool {
    let Some(pos) = parse_user_pos(pos_id) else {
        return false;
    };
    match runtime(handle).map(|runtime| runtime.user_dict_set_pos(reading, surface, pos)) {
        Some(Ok(changed)) => changed,
        Some(Err(e)) => {
            tracing::warn!("failed to update a user dictionary POS: {e}");
            false
        }
        None => false,
    }
}

/// ユーザー辞書から削除する。
pub fn user_dict_remove(handle: u64, reading: &str, surface: &str) -> bool {
    match runtime(handle).map(|runtime| runtime.user_dict_remove(reading, surface)) {
        Some(Ok(removed)) => removed,
        Some(Err(e)) => {
            tracing::warn!("failed to remove a user dictionary entry: {e}");
            false
        }
        None => false,
    }
}

/// ユーザー辞書を空にする。
pub fn user_dict_clear(handle: u64) -> bool {
    match runtime(handle).map(|runtime| runtime.user_dict_clear()) {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            tracing::warn!("failed to clear the user dictionary: {e}");
            false
        }
        None => false,
    }
}

/// `読み\t表記[\t品詞]` の TSV を書き出す。
pub fn user_dict_export_tsv(handle: u64) -> String {
    match runtime(handle).map(|runtime| runtime.user_dict_export_tsv()) {
        Some(Ok(tsv)) => tsv,
        Some(Err(e)) => {
            tracing::warn!("failed to export the user dictionary: {e}");
            String::new()
        }
        None => String::new(),
    }
}

/// TSV を取り込み、追加件数を返す。
pub fn user_dict_import_tsv(handle: u64, tsv: &str) -> usize {
    match runtime(handle).map(|runtime| runtime.user_dict_import_tsv(tsv)) {
        Some(Ok(count)) => count,
        Some(Err(e)) => {
            tracing::warn!("failed to import the user dictionary: {e}");
            0
        }
        None => 0,
    }
}

/// 品詞 ID（`proper` / `person` / `place` / `noun` / `other` と日本語ラベル）を解析する。
fn parse_user_pos(raw: &str) -> Option<UserPos> {
    UserPos::from_id(raw)
}

/// 確定履歴学習をリセットする。
pub fn reset_learning(handle: u64) -> bool {
    match runtime(handle).map(|runtime| runtime.learning_reset()) {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            tracing::warn!("failed to reset the choice learner: {e}");
            false
        }
        None => false,
    }
}

/// 確定履歴学習の JSON を書き出す。
pub fn export_learning_json(handle: u64) -> String {
    match runtime(handle).map(|runtime| runtime.learning_export_json()) {
        Some(Ok(json)) => json,
        Some(Err(e)) => {
            tracing::warn!("failed to export the choice learner: {e}");
            String::new()
        }
        None => String::new(),
    }
}

/// 確定履歴学習の JSON を取り込み、取り込み後の確定回数を返す。
pub fn import_learning_json(handle: u64, json: &str) -> u64 {
    match runtime(handle).map(|runtime| runtime.learning_import_json(json)) {
        Some(Ok(updates)) => updates,
        Some(Err(e)) => {
            tracing::warn!("failed to import the choice learner: {e}");
            0
        }
        None => 0,
    }
}

/// カスタム英単語リスト（`en_words.txt`）の中身。
pub fn get_english_words(handle: u64) -> String {
    match runtime(handle).map(|runtime| runtime.english_words_get()) {
        Some(Ok(content)) => content,
        Some(Err(e)) => {
            tracing::warn!("failed to read en_words.txt: {e}");
            String::new()
        }
        None => String::new(),
    }
}

/// カスタム英単語リストを保存する。
pub fn set_english_words(handle: u64, content: &str) -> bool {
    match runtime(handle).map(|runtime| runtime.english_words_set(content)) {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            tracing::warn!("failed to write en_words.txt: {e}");
            false
        }
        None => false,
    }
}

#[cfg(test)]mod tests {
    use super::*;

    fn tempdir_params() -> (tempfile::TempDir, CreateRuntimeParams) {
        let dir = tempfile::tempdir().unwrap();
        let params = CreateRuntimeParams {
            data_dir: Some(dir.path().join("data")),
            config_path: Some(dir.path().join("data/config.toml")),
            assets_dir: Some(dir.path().join("assets")),
            ..CreateRuntimeParams::default()
        };
        std::fs::create_dir_all(dir.path().join("data")).unwrap();
        (dir, params)
    }

    #[test]
    fn create_and_destroy_a_runtime() {
        let (_dir, params) = tempdir_params();
        let handle = create_runtime(params);
        assert_ne!(handle, INVALID_HANDLE);
        // アセットが無いので読み込みは失敗するが、ハンドルは生きている。
        assert!(await_engine_ready(handle, 5_000));
        assert!(destroy_runtime(handle));
        assert!(!destroy_runtime(handle), "二重破棄は false");
    }

    #[test]
    fn status_json_reports_a_failed_engine_without_assets() {
        let (_dir, params) = tempdir_params();
        let handle = create_runtime(params);
        assert!(await_engine_ready(handle, 5_000));
        let status = status_json(handle);
        assert!(status.contains("\"engine_loaded\":false"), "{status}");
        assert!(status.contains("\"engine_status\":\"failed\""), "{status}");
        assert!(destroy_runtime(handle));

        // 無効ハンドルは既定 JSON。
        assert_eq!(status_json(INVALID_HANDLE), FALLBACK_STATUS_JSON);
    }

    #[test]
    fn unknown_handle_returns_safe_defaults() {
        assert_eq!(create_session(INVALID_HANDLE), INVALID_HANDLE);
        assert!(!destroy_session(INVALID_HANDLE, 1));
        assert_eq!(convert_json(INVALID_HANDLE, "きょう", "", ""), "[]");
        assert_eq!(segments_json(INVALID_HANDLE, "きょう", "", ""), "[]");
        assert_eq!(candidates_for_json(INVALID_HANDLE, "きょう"), "[]");
        assert_eq!(suggest_english_json(INVALID_HANDLE, "he", 5), "[]");
        assert_eq!(user_dict_list_json(INVALID_HANDLE), "[]");
        assert!(!user_dict_add(INVALID_HANDLE, "よみ", "表記", "noun"));
        assert!(!user_dict_clear(INVALID_HANDLE));
        assert_eq!(user_dict_export_tsv(INVALID_HANDLE), "");
        assert_eq!(user_dict_import_tsv(INVALID_HANDLE, "よみ\t表記\n"), 0);
        assert!(!reset_learning(INVALID_HANDLE));
        assert_eq!(export_learning_json(INVALID_HANDLE), "");
        assert_eq!(import_learning_json(INVALID_HANDLE, "{}"), 0);
        assert_eq!(get_english_words(INVALID_HANDLE), "");
        assert!(!set_english_words(INVALID_HANDLE, "hello\n"));
        assert!(!should_auto_learn_user_word(INVALID_HANDLE, "よみ", "表記"));
        assert!(!learn(INVALID_HANDLE, "", "よみ", "[]", 0));
        assert!(!record_accepted_english(INVALID_HANDLE, "hello"));
        assert!(!await_engine_ready(INVALID_HANDLE, 1));
    }

    #[test]
    fn action_errors_are_consumed_ui_updates() {
        let (_dir, params) = tempdir_params();
        let handle = create_runtime(params);
        assert!(await_engine_ready(handle, 5_000));

        // 壊れた JSON でもパニックせず、キーを消費する UiUpdate を返す。
        let update = process_action_json(handle, 1, "{not json", None, None, false);
        assert!(update.contains("\"handled\":true"), "{update}");
        assert!(update.contains("\"aux_text\""), "{update}");

        // 存在しないセッションはエラーを aux に載せる。
        let unknown = focus_out_json(handle, 999);
        assert!(unknown.contains("\"handled\":true"), "{unknown}");
        assert!(destroy_runtime(handle));
    }

    #[test]
    fn sessions_lifecycle_without_an_engine() {
        let (_dir, params) = tempdir_params();
        let handle = create_runtime(params);
        assert!(await_engine_ready(handle, 5_000));

        let session = create_session(handle);
        assert_ne!(session, INVALID_HANDLE);
        assert_eq!(session_count(handle), 1);
        // エンジンが無くてもセッションは作れる（NullConverter で縮退運転）。
        let update = process_action_json(handle, session, "\"Convert\"", Some("きょうは"), None, false);
        assert!(update.contains("\"handled\""), "{update}");
        let reset = set_input_mode_json(handle, session, "\"alphanumeric\"");
        assert!(reset.contains("\"handled\""), "{reset}");
        assert!(reset_session_json(handle, session).contains("\"handled\""));
        assert!(destroy_session(handle, session));
        assert_eq!(session_count(handle), 0);
        assert!(!destroy_session(handle, session));
        assert!(destroy_runtime(handle));
    }

    #[test]
    fn input_mode_accepts_json_and_bare_words() {
        assert_eq!(parse_input_mode("\"hiragana\""), Some(InputMode::Hiragana));
        assert_eq!(
            parse_input_mode("alphanumeric"),
            Some(InputMode::Alphanumeric)
        );
        assert_eq!(parse_input_mode("  ASCII "), Some(InputMode::Alphanumeric));
        assert_eq!(parse_input_mode("nope"), None);
        assert_eq!(parse_input_mode(""), None);
    }

    #[test]
    fn config_round_trips_and_rejects_broken_json() {
        let (_dir, params) = tempdir_params();
        let handle = create_runtime(params);
        assert!(await_engine_ready(handle, 5_000));

        let config = get_config_json(handle);
        assert!(config.contains("live_conversion"), "{config}");

        // 保存すると書き戻る。
        let mut parsed: NayutaConfig = serde_json::from_str(&config).unwrap();
        parsed.live_conversion_ms = 321;
        let saved = set_config_json(handle, &serde_json::to_string(&parsed).unwrap());
        assert!(saved.contains("\"live_conversion_ms\":321"), "{saved}");
        assert!(get_config_json(handle).contains("\"live_conversion_ms\":321"));

        // 壊れた JSON は保存せず、いまの設定を返す。
        let fallback = set_config_json(handle, "{ broken");
        assert!(
            fallback.contains("\"live_conversion_ms\":321"),
            "{fallback}"
        );
        assert!(destroy_runtime(handle));
    }

    #[test]
    fn settings_catalog_returns_six_categories_for_both_platforms() {
        for platform in ["android", "desktop", "Android"] {
            let catalog = settings_catalog_json(platform);
            let parsed: serde_json::Value = serde_json::from_str(&catalog).unwrap();
            assert_eq!(parsed.as_array().map(Vec::len), Some(6), "{platform}");
        }
        // 未知の値は Android 扱い（JNI の既定）。
        let unknown: serde_json::Value =
            serde_json::from_str(&settings_catalog_json("bogus")).unwrap();
        let android: serde_json::Value =
            serde_json::from_str(&settings_catalog_json("android")).unwrap();
        assert_eq!(unknown, android);
    }

    #[test]
    fn asset_fd_helpers_treat_negative_fd_as_unused() {
        let mut params = CreateRuntimeParams::default();
        params.set_bundle_fd(-1, 0, 0);
        params.set_boundary_fd(-1, 0, 0);
        params.set_refiner_fd(-1, 0, 0);
        assert!(params.assets.is_empty());

        params.set_bundle_fd(7, 1024, 4096);
        assert_eq!(
            params
                .assets
                .bundle_fd
                .map(|spec| (spec.fd, spec.offset, spec.length)),
            Some((7, 1024, 4096))
        );
        assert!(!params.assets.is_empty());
    }

    #[test]
    fn user_pos_ids_are_parsed_like_the_tsv_column() {
        assert_eq!(parse_user_pos("proper"), Some(UserPos::ProperNoun));
        assert_eq!(parse_user_pos("人名"), Some(UserPos::Person));
        assert_eq!(parse_user_pos(""), Some(UserPos::Noun));
        assert_eq!(parse_user_pos("unknown"), None);
    }

    #[test]
    fn session_snapshot_and_kana_char_transform_work() {
        let dir = tempfile::tempdir().unwrap();
        let handle = create_runtime(CreateRuntimeParams {
            data_dir: Some(dir.path().to_path_buf()),
            config_path: Some(dir.path().join("config.toml")),
            ..CreateRuntimeParams::default()
        });
        let session = create_session(handle);
        assert_ne!(session, INVALID_HANDLE);
        process_action_json(handle, session, r#"{"InsertKana":"つ"}"#, None, None, false);
        let snap: serde_json::Value =
            serde_json::from_str(&session_snapshot_json(handle, session)).unwrap();
        assert_eq!(snap["state"], "Composing");
        assert_eq!(snap["reading"], "つ");
        assert_eq!(snap["cursor"], 1);
        assert!(destroy_runtime(handle));

        assert_eq!(transform_kana_char("つ", "cycle"), "っ");
        assert_eq!(transform_kana_char("っ", "cycle"), "づ");
        assert_eq!(transform_kana_char("つ", "small"), "っ");
        assert_eq!(transform_kana_char("か", "dakuten"), "が");
        assert_eq!(transform_kana_char("は", "handakuten"), "ぱ");
        assert_eq!(transform_kana_char("ん", "small"), "");
    }
}
