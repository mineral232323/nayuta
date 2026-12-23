//! Android JNI エントリポイント（`com.nayuta.ime.rust.NayutaRustBridge`）。
//!
//! すべての関数は「`catch_unwind` でパニックを止めて既定値を返す」薄いラッパで、
//! 実処理は [`crate::bridge`] と [`crate::release`] にある（ホストの `cargo test` で検証する）。
//! JNI 境界でパニックが外へ出るとアプリが即クラッシュするため、ここでは絶対に
//! `unwrap` を使わず、失敗は既定値（`0` / `false` / 空文字 / 空 JSON）へ落とす。
//!
//! ハンドル（`handle`）は `nativeCreateRuntime` が返す `Long`（`0` は無効）、
//! セッション（`sessionId`）は `nativeCreateSession` が返す `Long`。

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use jni::objects::{JByteArray, JClass, JString};
use jni::sys::{jboolean, jint, jlong, jstring};
use jni::JNIEnv;

use crate::bridge::{self, CreateRuntimeParams};
use crate::release;

/// JNI から返す `jstring` を作る（失敗時は `null` を返し、呼び出し側は空文字として扱う）。
fn new_string(env: &mut JNIEnv, text: &str) -> jstring {
    match env.new_string(text) {
        Ok(value) => value.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

/// パニックを捕まえて既定値へ落とす。アプリは落とさない。
fn guard<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        Err(_) => {
            tracing::error!("panic in a JNI entry point; returning the default value");
            fallback
        }
    }
}

/// `jstring` を `Option<String>` にする（`null` は `None`）。
fn opt_string(env: &mut JNIEnv, value: &JString) -> Option<String> {
    if value.is_null() {
        return None;
    }
    env.get_string(value).ok().map(String::from)
}

/// `jstring` を `String` にする（`null` は空文字）。
fn string(env: &mut JNIEnv, value: &JString) -> String {
    opt_string(env, value).unwrap_or_default()
}

/// `byte[]` を `Option<Vec<u8>>` にする（`null`・空は `None`）。
fn opt_bytes(env: &JNIEnv, value: &JByteArray) -> Option<Vec<u8>> {
    if value.is_null() {
        return None;
    }
    env.convert_byte_array(value)
        .ok()
        .filter(|bytes| !bytes.is_empty())
}

/// Kotlin の `Long` をオフセット・長さとして扱う（負値は `0`）。
fn offset_of(value: jlong) -> u64 {
    if value < 0 {
        0
    } else {
        value as u64
    }
}

/// `jboolean` へ変換する。
fn jbool(value: bool) -> jboolean {
    u8::from(value)
}

/// `nativeCreateRuntime`。
///
/// `fd < 0` のアセットは「APK に無い」として `assets_dir` 配下のファイルから読む。
/// 8 バイトの `unigram_vocab.tsv` / `english.tsv` は `byte[]` で渡す（`null` 可）。
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeCreateRuntime<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    data_dir: JString<'local>,
    config_path: JString<'local>,
    assets_dir: JString<'local>,
    ort_lib_path: JString<'local>,
    bundle_fd: jint,
    bundle_offset: jlong,
    bundle_length: jlong,
    boundary_fd: jint,
    boundary_offset: jlong,
    boundary_length: jlong,
    refiner_fd: jint,
    refiner_offset: jlong,
    refiner_length: jlong,
    unigram_bytes: JByteArray<'local>,
    english_bytes: JByteArray<'local>,
) -> jlong {
    guard(0, || {
        let mut params = CreateRuntimeParams {
            data_dir: opt_string(&mut env, &data_dir).map(PathBuf::from),
            config_path: opt_string(&mut env, &config_path).map(PathBuf::from),
            assets_dir: opt_string(&mut env, &assets_dir).map(PathBuf::from),
            ort_dylib_path: opt_string(&mut env, &ort_lib_path).map(PathBuf::from),
            ..CreateRuntimeParams::default()
        };
        params.set_bundle_fd(
            bundle_fd,
            offset_of(bundle_offset),
            offset_of(bundle_length),
        );
        params.set_boundary_fd(
            boundary_fd,
            offset_of(boundary_offset),
            offset_of(boundary_length),
        );
        params.set_refiner_fd(
            refiner_fd,
            offset_of(refiner_offset),
            offset_of(refiner_length),
        );
        params.assets.unigram_vocab_bytes = opt_bytes(&env, &unigram_bytes);
        params.assets.english_lexicon_bytes = opt_bytes(&env, &english_bytes);
        bridge::create_runtime(params) as jlong
    })
}

/// `nativeDestroyRuntime`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeDestroyRuntime<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    guard((), || {
        bridge::destroy_runtime(handle as u64);
    });
}

/// `nativeAwaitEngineReady`（バックグラウンド読み込みの完了待ち）。
///
/// 既定は非同期読み込みなので、設定画面や初回変換の直前にだけこれで待つ。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeAwaitEngineReady<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    timeout_ms: jlong,
) -> jboolean {
    jbool(guard(false, || {
        bridge::await_engine_ready(handle as u64, offset_of(timeout_ms))
    }))
}

/// `nativeStatusJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeStatusJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let text = guard(bridge::FALLBACK_STATUS_JSON.to_string(), || {
        bridge::status_json(handle as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeCreateSession`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeCreateSession<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jlong {
    guard(0, || bridge::create_session(handle as u64) as jlong)
}

/// `nativeDestroySession`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeDestroySession<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
) {
    guard((), || {
        bridge::destroy_session(handle as u64, session_id as u64);
    });
}

/// `nativeProcessActionJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeProcessActionJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
    action_json: JString<'local>,
    left_context: JString<'local>,
    right_context: JString<'local>,
    inhibit_learning: jboolean,
) -> jstring {
    let text = guard(
        bridge::error_ui_json("panic in nativeProcessActionJson"),
        || {
            let action_json = string(&mut env, &action_json);
            let left = opt_string(&mut env, &left_context);
            let right = opt_string(&mut env, &right_context);
            bridge::process_action_json(
                handle as u64,
                session_id as u64,
                &action_json,
                left.as_deref(),
                right.as_deref(),
                inhibit_learning != 0,
            )
        },
    );
    new_string(&mut env, &text)
}

/// `nativeTriggerLiveConvertJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeTriggerLiveConvertJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
    left_context: JString<'local>,
    right_context: JString<'local>,
) -> jstring {
    let text = guard(
        bridge::error_ui_json("panic in nativeTriggerLiveConvertJson"),
        || {
            let left = opt_string(&mut env, &left_context);
            let right = opt_string(&mut env, &right_context);
            bridge::trigger_live_convert_json(
                handle as u64,
                session_id as u64,
                left.as_deref(),
                right.as_deref(),
            )
        },
    );
    new_string(&mut env, &text)
}

/// `nativeFocusOutJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeFocusOutJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
) -> jstring {
    let text = guard(bridge::error_ui_json("panic in nativeFocusOutJson"), || {
        bridge::focus_out_json(handle as u64, session_id as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeResetSessionJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeResetSessionJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
) -> jstring {
    let text = guard(
        bridge::error_ui_json("panic in nativeResetSessionJson"),
        || bridge::reset_session_json(handle as u64, session_id as u64),
    );
    new_string(&mut env, &text)
}

/// `nativeSetInputModeJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSetInputModeJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
    mode_json: JString<'local>,
) -> jstring {
    let text = guard(
        bridge::error_ui_json("panic in nativeSetInputModeJson"),
        || {
            let mode_json = string(&mut env, &mode_json);
            bridge::set_input_mode_json(handle as u64, session_id as u64, &mode_json)
        },
    );
    new_string(&mut env, &text)
}

/// `nativeConvertJson`（全文変換、`Vec<String>`）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeConvertJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
    left_context: JString<'local>,
    right_context: JString<'local>,
) -> jstring {
    let text = guard(bridge::EMPTY_ARRAY_JSON.to_string(), || {
        let reading = string(&mut env, &reading);
        let left = string(&mut env, &left_context);
        let right = string(&mut env, &right_context);
        bridge::convert_json(handle as u64, &reading, &left, &right)
    });
    new_string(&mut env, &text)
}

/// `nativeSegmentsJson`（文節変換、`Vec<Segment>`）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSegmentsJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
    left_context: JString<'local>,
    right_context: JString<'local>,
) -> jstring {
    let text = guard(bridge::EMPTY_ARRAY_JSON.to_string(), || {
        let reading = string(&mut env, &reading);
        let left = string(&mut env, &left_context);
        let right = string(&mut env, &right_context);
        bridge::segments_json(handle as u64, &reading, &left, &right)
    });
    new_string(&mut env, &text)
}

/// `nativeCandidatesForJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeCandidatesForJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
) -> jstring {
    let text = guard(bridge::EMPTY_ARRAY_JSON.to_string(), || {
        let reading = string(&mut env, &reading);
        bridge::candidates_for_json(handle as u64, &reading)
    });
    new_string(&mut env, &text)
}

/// `nativeShouldAutoLearnUserWord`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeShouldAutoLearnUserWord<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
    surface: JString<'local>,
) -> jboolean {
    jbool(guard(false, || {
        let reading = string(&mut env, &reading);
        let surface = string(&mut env, &surface);
        bridge::should_auto_learn_user_word(handle as u64, &reading, &surface)
    }))
}

/// `nativeLearn`（確定結果の学習）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeLearn<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    context: JString<'local>,
    reading: JString<'local>,
    candidates_json: JString<'local>,
    chosen: jint,
) {
    guard((), || {
        let context = string(&mut env, &context);
        let reading = string(&mut env, &reading);
        let candidates_json = string(&mut env, &candidates_json);
        let chosen = if chosen < 0 { 0 } else { chosen as usize };
        bridge::learn(handle as u64, &context, &reading, &candidates_json, chosen);
    });
}

/// `nativeSuggestEnglishJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSuggestEnglishJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    prefix: JString<'local>,
    limit: jint,
) -> jstring {
    let text = guard(bridge::EMPTY_ARRAY_JSON.to_string(), || {
        let prefix = string(&mut env, &prefix);
        let limit = if limit < 0 { 0 } else { limit as usize };
        bridge::suggest_english_json(handle as u64, &prefix, limit)
    });
    new_string(&mut env, &text)
}

/// `nativeRecordAcceptedEnglish`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeRecordAcceptedEnglish<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    word: JString<'local>,
) {
    guard((), || {
        let word = string(&mut env, &word);
        bridge::record_accepted_english(handle as u64, &word);
    });
}

/// `nativeGetConfigJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeGetConfigJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let text = guard(String::from("{}"), || {
        bridge::get_config_json(handle as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeSetConfigJson`（保存後の設定 JSON を返す）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSetConfigJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    config_json: JString<'local>,
) -> jstring {
    let text = guard(String::from("{}"), || {
        let config_json = string(&mut env, &config_json);
        bridge::set_config_json(handle as u64, &config_json)
    });
    new_string(&mut env, &text)
}

/// `nativeSettingsCatalogJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSettingsCatalogJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    platform: JString<'local>,
) -> jstring {
    let text = guard(bridge::EMPTY_ARRAY_JSON.to_string(), || {
        let platform = string(&mut env, &platform);
        bridge::settings_catalog_json(&platform)
    });
    new_string(&mut env, &text)
}

/// `nativeUserDictListJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictListJson<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let text = guard(bridge::EMPTY_ARRAY_JSON.to_string(), || {
        bridge::user_dict_list_json(handle as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeUserDictAdd`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictAdd<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
    surface: JString<'local>,
    pos_id: JString<'local>,
) -> jboolean {
    jbool(guard(false, || {
        let reading = string(&mut env, &reading);
        let surface = string(&mut env, &surface);
        let pos_id = string(&mut env, &pos_id);
        bridge::user_dict_add(handle as u64, &reading, &surface, &pos_id)
    }))
}

/// `nativeUserDictSetPos`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictSetPos<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
    surface: JString<'local>,
    pos_id: JString<'local>,
) -> jboolean {
    jbool(guard(false, || {
        let reading = string(&mut env, &reading);
        let surface = string(&mut env, &surface);
        let pos_id = string(&mut env, &pos_id);
        bridge::user_dict_set_pos(handle as u64, &reading, &surface, &pos_id)
    }))
}

/// `nativeUserDictRemove`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictRemove<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    reading: JString<'local>,
    surface: JString<'local>,
) -> jboolean {
    jbool(guard(false, || {
        let reading = string(&mut env, &reading);
        let surface = string(&mut env, &surface);
        bridge::user_dict_remove(handle as u64, &reading, &surface)
    }))
}

/// `nativeUserDictClear`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictClear<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jboolean {
    jbool(guard(false, || bridge::user_dict_clear(handle as u64)))
}

/// `nativeUserDictExportTsv`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictExportTsv<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let text = guard(String::new(), || {
        bridge::user_dict_export_tsv(handle as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeUserDictImportTsv`（追加件数）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeUserDictImportTsv<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    tsv: JString<'local>,
) -> jint {
    guard(0, || {
        let tsv = string(&mut env, &tsv);
        let count = bridge::user_dict_import_tsv(handle as u64, &tsv);
        jint::try_from(count).unwrap_or(jint::MAX)
    })
}

/// `nativeResetLearning`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeResetLearning<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jboolean {
    jbool(guard(false, || bridge::reset_learning(handle as u64)))
}

/// `nativeExportLearningJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeExportLearningJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let text = guard(String::new(), || {
        bridge::export_learning_json(handle as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeImportLearningJson`（取り込み後の確定回数）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeImportLearningJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    json: JString<'local>,
) -> jlong {
    guard(0, || {
        let json = string(&mut env, &json);
        bridge::import_learning_json(handle as u64, &json) as jlong
    })
}

/// `nativeGetEnglishWords`（`en_words.txt` の中身）。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeGetEnglishWords<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
) -> jstring {
    let text = guard(String::new(), || bridge::get_english_words(handle as u64));
    new_string(&mut env, &text)
}

/// `nativeSetEnglishWords`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSetEnglishWords<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    content: JString<'local>,
) -> jboolean {
    jbool(guard(false, || {
        let content = string(&mut env, &content);
        bridge::set_english_words(handle as u64, &content)
    }))
}

/// `nativeEvaluateReleaseUpdateJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeEvaluateReleaseUpdateJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    releases_json: JString<'local>,
    current_version: JString<'local>,
    current_apk_sha256: JString<'local>,
    include_prereleases: jboolean,
) -> jstring {
    let text = guard(
        release::evaluate_release_update_json("", "", None, true),
        || {
            let releases_json = string(&mut env, &releases_json);
            let current_version = string(&mut env, &current_version);
            let current_apk_sha256 = opt_string(&mut env, &current_apk_sha256);
            release::evaluate_release_update_json(
                &releases_json,
                &current_version,
                current_apk_sha256.as_deref(),
                include_prereleases != 0,
            )
        },
    );
    new_string(&mut env, &text)
}

/// `nativeShouldCheckUpdates`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeShouldCheckUpdates<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    last_checked_ms: jlong,
    now_ms: jlong,
) -> jboolean {
    jbool(guard(false, || {
        release::should_check_updates(offset_of(last_checked_ms), offset_of(now_ms))
    }))
}

/// `nativeIsAllowedReleaseUrl`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeIsAllowedReleaseUrl<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    url: JString<'local>,
) -> jboolean {
    jbool(guard(false, || {
        let url = string(&mut env, &url);
        release::is_allowed_release_url(&url)
    }))
}

/// `nativeSessionSnapshotJson`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeSessionSnapshotJson<
    'local,
>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    handle: jlong,
    session_id: jlong,
) -> jstring {
    let text = guard("{\"state\":\"Idle\",\"reading\":\"\"}".to_string(), || {
        bridge::session_snapshot_json(handle as u64, session_id as u64)
    });
    new_string(&mut env, &text)
}

/// `nativeTransformKanaChar`。
#[no_mangle]
pub extern "system" fn Java_com_nayuta_ime_rust_NayutaRustBridge_nativeTransformKanaChar<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    ch: JString<'local>,
    kind: JString<'local>,
) -> jstring {
    let text = guard(String::new(), || {
        let ch = string(&mut env, &ch);
        let kind = string(&mut env, &kind);
        bridge::transform_kana_char(&ch, &kind)
    });
    new_string(&mut env, &text)
}
