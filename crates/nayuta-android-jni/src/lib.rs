//! # nayuta-android-jni
//!
//! Android の `libnayuta_android.so`（`crates/nayuta-android-jni`）。 Kotlin の
//! `com.nayuta.ime.rust.NayutaRustBridge` から呼ばれる JNI 層で、
//! `docs/rust-unification.md` Phase 3 の「Android 変換・辞書・更新判定層の Rust 切替」を担う。
//!
//! ## 構成
//!
//! * [`bridge`] — ハンドル管理と全 API の実体（純 Rust、ホストで動く）
//! * [`release`] — アップデート判定コアの JSON 化（HTTP / TLS クライアントは持たない）
//! * `jni_api` — `extern "system"` の薄いラッパ（すべて `catch_unwind` で保護）
//!
//! ## 通信しないこと
//!
//! このクレートは `reqwest` / `ureq` などの HTTP・TLS クライアントを一切リンクしない。
//! 取得は Kotlin の `UpdateClient.kt`（`HttpURLConnection`）が行い、ここへは取得済みの
//! JSON 文字列だけが渡る（`docs/rust-unification.md` §5.5）。 `nayuta-updater` の
//! `install`（外部 `curl` を起動する層）も呼ばない。
//!
//! ## アセットの読み込み
//!
//! `build.gradle.kts` の `noCompress = listOf("nv2b", "onnx")` により、
//! `AssetManager.openFd()` が「fd + オフセット + 長さ」を返せる。それを
//! [`nayuta_engine::EngineAssetFd`] として `nativeCreateRuntime` へ渡すと、
//! `nayuta-engine` が `dup(2)` + `mmap(2)` で直接読み込むため、Java ヒープの
//! 一時確保（`surface_refiner.onnx` で約 100 MB）も `filesDir` へのコピーも発生しない。
//!
//! ## JNI シグネチャ
//!
//! Kotlin 側は `com.nayuta.ime.rust.NayutaRustBridge`（`external fun`）として宣言する。
//! `handle` / `sessionId` は `Long`、`fd` は `Int`、`offset` / `length` は `Long`。
//!
//! ```text
//! nativeCreateRuntime(dataDir, configPath, assetsDir, ortLibPath,
//!                     bundleFd, bundleOffset, bundleLength,
//!                     boundaryFd, boundaryOffset, boundaryLength,
//!                     refinerFd, refinerOffset, refinerLength,
//!                     unigramBytes: ByteArray?, englishBytes: ByteArray?): Long
//! nativeDestroyRuntime(handle: Long)
//! nativeAwaitEngineReady(handle: Long, timeoutMs: Long): Boolean
//! nativeStatusJson(handle: Long): String
//! nativeCreateSession(handle: Long): Long
//! nativeDestroySession(handle: Long, sessionId: Long)
//! nativeProcessActionJson(handle, sessionId, actionJson, leftContext?, rightContext?, inhibitLearning: Boolean): String
//! nativeTriggerLiveConvertJson(handle, sessionId, leftContext?, rightContext?): String
//! nativeFocusOutJson(handle, sessionId): String
//! nativeResetSessionJson(handle, sessionId): String
//! nativeSetInputModeJson(handle, sessionId, modeJson): String
//! nativeConvertJson(handle, reading, leftContext, rightContext): String
//! nativeSegmentsJson(handle, reading, leftContext, rightContext): String
//! nativeCandidatesForJson(handle, reading): String
//! nativeShouldAutoLearnUserWord(handle, reading, surface): Boolean
//! nativeLearn(handle, context, reading, candidatesJson, chosen: Int)
//! nativeSuggestEnglishJson(handle, prefix, limit: Int): String
//! nativeRecordAcceptedEnglish(handle, word)
//! nativeGetConfigJson(handle): String
//! nativeSetConfigJson(handle, configJson): String
//! nativeSettingsCatalogJson(platform): String
//! nativeUserDictListJson(handle): String
//! nativeUserDictAdd(handle, reading, surface, posId): Boolean
//! nativeUserDictSetPos(handle, reading, surface, posId): Boolean
//! nativeUserDictRemove(handle, reading, surface): Boolean
//! nativeUserDictClear(handle): Boolean
//! nativeUserDictExportTsv(handle): String
//! nativeUserDictImportTsv(handle, tsv): Int
//! nativeResetLearning(handle): Boolean
//! nativeExportLearningJson(handle): String
//! nativeImportLearningJson(handle, json): Long
//! nativeGetEnglishWords(handle): String
//! nativeSetEnglishWords(handle, content): Boolean
//! nativeEvaluateReleaseUpdateJson(releasesJson, currentVersion, currentApkSha256?, includePrereleases): String
//! nativeShouldCheckUpdates(lastCheckedMs: Long, nowMs: Long): Boolean
//! nativeIsAllowedReleaseUrl(url): Boolean
//! nativeSessionSnapshotJson(handle: Long, sessionId: Long): String
//! nativeTransformKanaChar(ch: String, kind: String): String
//! ```
//!
//! 失敗しても例外は投げない。`*Json` は常に「壊れていない JSON」を返し、
//! 入力操作系は `handled = true` の [`nayuta_proto::UiUpdate`] に `aux_text` で理由を載せる。

#![deny(missing_debug_implementations)]

#[cfg(target_os = "android")]
mod android_log;
pub mod bridge;
pub mod release;

mod jni_api;

pub use bridge::{
    await_engine_ready, candidates_for_json, convert_json, create_runtime, create_session,
    destroy_runtime, destroy_session, error_ui_json, export_learning_json, focus_out_json,
    get_config_json, get_english_words, import_learning_json, learn, process_action_json,
    record_accepted_english, reset_learning, reset_session_json, runtime_count, segments_json,
    session_count, session_snapshot_json, set_config_json, set_english_words,
    set_input_mode_json, settings_catalog_json, should_auto_learn_user_word, status_json,
    suggest_english_json, to_json, transform_kana_char, trigger_live_convert_json,
    unavailable_ui_json, user_dict_add, user_dict_clear, user_dict_export_tsv,
    user_dict_import_tsv, user_dict_list_json, user_dict_remove, user_dict_set_pos, Bridge,
    CreateRuntimeParams, EMPTY_ARRAY_JSON, FALLBACK_STATUS_JSON, INVALID_HANDLE,
};
pub use release::{evaluate_release_update_json, is_allowed_release_url, should_check_updates};

/// クレートバージョン（`nativeStatusJson` の診断用に Kotlin が読む想定）。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
