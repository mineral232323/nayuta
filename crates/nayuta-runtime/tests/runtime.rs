//! `nayuta-runtime` の統合テスト。
//!
//! 実アセットが無い環境でも通るように、テスト内で最小の `NV2B` バンドルを書き出して
//! エンジンを開く（ONNX モデルは同梱しないので `EngineStatus::Degraded` になる）。
//! バンドルの組み立ては `nayuta-engine/tests/v2_pipeline.rs` と同じもの。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nayuta_engine::{EngineConfig, NayutaEngine};
use nayuta_proto::{
    EngineStatus, InputAction, InputMode, KeyEvent, NayutaConfig, Request, Response, SessionAction,
    UserDictEntry, UserPos, PROTOCOL_VERSION,
};
use nayuta_runtime::{load_config_file, save_config_file, NayutaRuntime, RuntimeConfig};

const HEADER_LEN: usize = 32;
const DIR_ENTRY_LEN: usize = 40;
const NAME_LEN: usize = 16;
const PARAM_COUNT: usize = 20;
const CONN_STRIDE: u64 = 2;
const N_POS: u64 = 2;

struct Section {
    name: &'static str,
    bytes: Vec<u8>,
    elem: u32,
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i16s(values: &[i16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `NV2B`（version 2）を組み立てる。ヘッダ + セクション表 + 8 バイト整列データ。
fn assemble(sections: Vec<Section>) -> Vec<u8> {
    let n = sections.len();
    let dir_offset = HEADER_LEN;
    let mut cursor = (dir_offset + n * DIR_ENTRY_LEN + 7) & !7;
    let mut offsets = Vec::with_capacity(n);
    for section in &sections {
        offsets.push(cursor);
        cursor += (section.bytes.len() + 7) & !7;
    }
    let total = cursor;
    let mut out = vec![0u8; total];

    out[0..4].copy_from_slice(b"NV2B");
    out[4..6].copy_from_slice(&2u16.to_le_bytes());
    out[8..16].copy_from_slice(&(total as u64).to_le_bytes());
    out[16..24].copy_from_slice(&(dir_offset as u64).to_le_bytes());
    out[24..28].copy_from_slice(&(n as u32).to_le_bytes());

    for (i, section) in sections.iter().enumerate() {
        let base = dir_offset + i * DIR_ENTRY_LEN;
        let name = section.name.as_bytes();
        assert!(name.len() <= NAME_LEN);
        out[base..base + name.len()].copy_from_slice(name);
        out[base + 16..base + 24].copy_from_slice(&(offsets[i] as u64).to_le_bytes());
        out[base + 24..base + 32].copy_from_slice(&(section.bytes.len() as u64).to_le_bytes());
        out[base + 32..base + 36].copy_from_slice(&section.elem.to_le_bytes());
        let start = offsets[i];
        out[start..start + section.bytes.len()].copy_from_slice(&section.bytes);
    }
    out
}

/// 最小バンドル: `きょう` → 京(900) / 今日(1200) / 強(1500)、`は` → 歯(1800)。
fn synthetic_bundle() -> Vec<u8> {
    let readings = ["きょう", "は"];
    let mut r_bytes: Vec<u8> = Vec::new();
    let mut r_offs: Vec<u32> = vec![0];
    for reading in readings {
        r_bytes.extend_from_slice(reading.as_bytes());
        r_offs.push(r_bytes.len() as u32);
    }

    let surfaces = ["京", "今日", "強", "歯"];
    let mut s_bytes: Vec<u8> = Vec::new();
    let mut s_offs: Vec<u32> = vec![0];
    for surface in surfaces {
        s_bytes.extend_from_slice(surface.as_bytes());
        s_offs.push(s_bytes.len() as u32);
    }

    // 1 reading あたりの平坦エントリ。`(word_cost, surface)` 昇順に並べる。
    let entries: [(u32, i32); 4] = [(0, 900), (1, 1200), (2, 1500), (3, 1800)];
    let mut entries_bytes: Vec<u8> = Vec::with_capacity(entries.len() * 16);
    for (surface_id, word_cost) in entries {
        // CompactEntry { surface_id: u32, left_id: u16, right_id: u16, word_cost: i32, sem_id: i32 }
        entries_bytes.extend_from_slice(&surface_id.to_le_bytes());
        entries_bytes.extend_from_slice(&1u16.to_le_bytes());
        entries_bytes.extend_from_slice(&1u16.to_le_bytes());
        entries_bytes.extend_from_slice(&word_cost.to_le_bytes());
        entries_bytes.extend_from_slice(&(-1i32).to_le_bytes());
    }

    let params: [u64; PARAM_COUNT] = [
        readings.len() as u64,  // N_READINGS
        entries.len() as u64,   // N_ENTRIES
        surfaces.len() as u64,  // N_SURFACES
        3,                      // MAX_READING_CHARS
        CONN_STRIDE,            // CONN_STRIDE
        N_POS,                  // N_POS
        0,                      // SEM_VOCAB
        0,                      // SEM_DIM
        1,                      // SEM_MAX_K
        0,                      // M_LEFT_K
        0,                      // M_RIGHT_K
        0,                      // DISTANCE_DECAY
        0,                      // N_COLLOC
        0,                      // HR_SEM_DIM
        0,                      // HR_HIDDEN_DIM
        0,                      // HR_RES_DIM
        0,                      // HR_VOCAB
        0,                      // HR_MAX_DELTA_BITS
        0,                      // HR_ZERO_CONTEXT
        0,                      // KEEP_FLOAT_ROWS
    ];

    assemble(vec![
        Section {
            name: "params",
            bytes: params.iter().flat_map(|v| v.to_le_bytes()).collect(),
            elem: 8,
        },
        Section {
            name: "r_bytes",
            bytes: r_bytes,
            elem: 1,
        },
        Section {
            name: "r_offs",
            bytes: u32s(&r_offs),
            elem: 4,
        },
        Section {
            name: "bucket_starts",
            bytes: u32s(&[0, 3]),
            elem: 4,
        },
        Section {
            name: "bucket_counts",
            bytes: u32s(&[3, 1]),
            elem: 4,
        },
        Section {
            name: "entries",
            bytes: entries_bytes,
            elem: 16,
        },
        Section {
            name: "s_bytes",
            bytes: s_bytes,
            elem: 1,
        },
        Section {
            name: "s_offs",
            bytes: u32s(&s_offs),
            elem: 4,
        },
        Section {
            name: "mozc_conn",
            bytes: i16s(&vec![0; (CONN_STRIDE * CONN_STRIDE) as usize]),
            elem: 2,
        },
        Section {
            name: "pos_weights",
            bytes: f32s(&vec![0.0; N_POS as usize]),
            elem: 4,
        },
        Section {
            name: "pos_is_func",
            bytes: vec![0, 1],
            elem: 1,
        },
        Section {
            name: "pos_is_particle",
            bytes: vec![0, 1],
            elem: 1,
        },
        Section {
            name: "pos_is_pred",
            bytes: vec![1, 0],
            elem: 1,
        },
    ])
}

struct Fixture {
    _dir: tempfile::TempDir,
    runtime_config: RuntimeConfig,
    config_path: PathBuf,
}

impl Fixture {
    fn assets(&self) -> &Path {
        self.runtime_config.assets.as_deref().expect("assets")
    }

    fn data(&self) -> &Path {
        self.runtime_config.data.as_deref().expect("data")
    }
}

/// 合成バンドル（ONNX 無し）と一時 `config.toml` / データディレクトリを用意する。
fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let assets = dir.path().join("assets");
    let data = dir.path().join("data");
    std::fs::create_dir_all(assets.join("dict")).unwrap();
    std::fs::create_dir_all(assets.join("model")).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(assets.join("dict/nayuta_v2_p6.nv2b"), synthetic_bundle()).unwrap();
    let config_path = dir.path().join("config.toml");
    Fixture {
        runtime_config: RuntimeConfig {
            assets: Some(assets),
            data: Some(data),
            config_path: Some(config_path.clone()),
            intra_threads: Some(1),
        },
        config_path,
        _dir: dir,
    }
}

/// エンジンを同期読み込みしたランタイム。
fn ready_runtime(fixture: &Fixture) -> Arc<NayutaRuntime> {
    let runtime = Arc::new(NayutaRuntime::new(fixture.runtime_config.clone()));
    runtime.load_engine_sync(1);
    assert_eq!(
        runtime.engine_status(),
        EngineStatus::Degraded,
        "合成バンドルは ONNX 無しで開く"
    );
    runtime
}

#[test]
fn new_loads_the_config_file_and_falls_back_to_defaults() {
    let fixture = fixture();

    // ファイルが無ければ既定値。
    let runtime = NayutaRuntime::new(fixture.runtime_config.clone());
    assert_eq!(runtime.get_config(), NayutaConfig::default());

    // 既存の `config.toml` は読み込む。
    let saved_config = NayutaConfig {
        live_conversion_ms: 320,
        user_dict_prefer_top: false,
        ..NayutaConfig::default()
    };
    save_config_file(&fixture.config_path, &saved_config).unwrap();

    let reloaded = NayutaRuntime::new(fixture.runtime_config.clone());
    assert_eq!(reloaded.get_config(), saved_config);
    assert_eq!(reloaded.engine_status(), EngineStatus::Loading);
    assert!(reloaded.engine().is_none());
}

#[test]
fn engine_load_applies_every_flag_including_user_dict_prefer_top() {
    let fixture = fixture();
    let config = NayutaConfig {
        english_conversion: false,
        surface_refiner: false,
        online_learning: true,
        user_dict_prefer_top: false,
        ..NayutaConfig::default()
    };
    let runtime = Arc::new(NayutaRuntime::with_user_config(
        fixture.runtime_config.clone(),
        config,
    ));

    // バックグラウンド読み込みでも同じ反映を通る。
    let loader = runtime.start_engine_load(1).expect("loader thread");
    loader.join().unwrap();

    let engine = runtime.engine().expect("engine loaded");
    assert!(
        !engine.is_user_dict_prefer_top(),
        "user_dict_prefer_top must reach the engine on load"
    );
    assert_eq!(runtime.engine_status(), EngineStatus::Degraded);
    // `online_learning` を有効にしたので学習器も開く。
    assert!(runtime.get_config().online_learning);
}

#[test]
fn set_config_persists_and_reflects_user_dict_prefer_top_immediately() {
    let fixture = fixture();
    let runtime = ready_runtime(&fixture);
    assert!(runtime.engine().unwrap().is_user_dict_prefer_top());

    let mut config = runtime.get_config();
    config.user_dict_prefer_top = false;
    let saved = runtime.set_config(&config).unwrap();
    assert_eq!(saved, config);
    assert!(
        !runtime.engine().unwrap().is_user_dict_prefer_top(),
        "SetConfig must apply user_dict_prefer_top to the live engine"
    );

    // ディスクにも落ち、再起動相当の初期化でも維持される。
    assert_eq!(load_config_file(&fixture.config_path), config);
    let reopened = NayutaRuntime::new(fixture.runtime_config.clone());
    assert_eq!(reopened.get_config(), config);

    // 元へ戻すと即時に戻る。
    config.user_dict_prefer_top = true;
    runtime.set_config(&config).unwrap();
    assert!(runtime.engine().unwrap().is_user_dict_prefer_top());
}

#[test]
fn set_engine_installs_an_externally_opened_engine() {
    let fixture = fixture();
    let runtime = NayutaRuntime::new(fixture.runtime_config.clone());
    assert!(runtime.engine().is_none());

    let engine = NayutaEngine::open(EngineConfig::with_paths(fixture.assets(), fixture.data()))
        .expect("synthetic bundle opens");
    runtime.set_engine(Some(Arc::new(engine)));
    runtime.set_engine_status(EngineStatus::Degraded);

    let status = runtime.status();
    assert_eq!(status.engine_status, EngineStatus::Degraded);
    assert!(!status.has_scorer);
    assert_eq!(status.user_dict_entries, 0);
    assert_eq!(status.online_updates, 0);
}

#[test]
fn session_actions_dispatch_over_the_request_path() {
    let fixture = fixture();
    let runtime = ready_runtime(&fixture);
    let session = runtime.create_session();
    assert_eq!(runtime.session_count(), 1);

    // かな直接入力（Android のフリック入力と同じ経路）。
    let update = runtime
        .process_action(&SessionAction::new(
            session,
            InputAction::InsertKana("きょう".to_string()),
        ))
        .unwrap();
    assert!(update.handled);
    let preedit: String = update.preedit.iter().map(|span| span.text.as_str()).collect();
    assert_eq!(preedit, "きょう");

    // 変換 → 候補ウィンドウ。
    let update = runtime
        .process_action(&SessionAction::new(session, InputAction::Convert))
        .unwrap();
    assert!(update.candidates.is_some(), "変換で候補が出る");

    // 確定。
    let update = runtime
        .process_action(&SessionAction::new(session, InputAction::Commit))
        .unwrap();
    let committed = update.commit_text.expect("確定テキスト");
    assert!(!committed.is_empty());
    assert!(update.preedit.is_empty());

    // `Request::SessionAction` も同じ経路を通る。
    let (response, stop) = runtime.handle_request(&Request::SessionAction(SessionAction::new(
        session,
        InputAction::InsertKana("あ".to_string()),
    )));
    let Response::Ui(update) = response else {
        panic!("expected Ui, got {response:?}");
    };
    assert!(!stop);
    assert_eq!(update.preedit[0].text, "あ");

    runtime.destroy_session(session);
    assert_eq!(runtime.session_count(), 0);
}

#[test]
fn session_action_and_process_key_agree_for_physical_keys() {
    let fixture = fixture();
    let runtime = ready_runtime(&fixture);
    let from_key = runtime.create_session();
    let from_action = runtime.create_session();

    let by_key = runtime
        .process_key(from_key, &KeyEvent::ch('a'), None, None)
        .unwrap();
    let by_action = runtime
        .process_action(&SessionAction::new(
            from_action,
            InputAction::Key(KeyEvent::ch('a')),
        ))
        .unwrap();
    assert_eq!(by_key, by_action);
    assert_eq!(by_key.preedit[0].text, "あ");
}

#[test]
fn user_dictionary_keeps_positions_through_the_request_dispatch() {
    let fixture = fixture();
    let runtime = ready_runtime(&fixture);

    let (response, stop) = runtime.handle_request(&Request::UserDictAddWithPos {
        reading: "なゆた".to_string(),
        surface: "Nayuta".to_string(),
        pos: UserPos::ProperNoun,
    });
    assert!(matches!(response, Response::Ok), "got {response:?}");
    assert!(!stop);

    let expected = UserDictEntry::with_pos("なゆた", "Nayuta", UserPos::ProperNoun);
    let (response, _) = runtime.handle_request(&Request::UserDictListWithPos);
    let Response::UserDictEntriesWithPos(entries) = response else {
        panic!("expected UserDictEntriesWithPos, got {response:?}");
    };
    assert_eq!(entries, vec![expected]);

    // 品詞の更新は `Ok`（同じ品詞の再指定も成功扱い）。
    let (response, _) = runtime.handle_request(&Request::UserDictSetPos {
        reading: "なゆた".to_string(),
        surface: "Nayuta".to_string(),
        pos: UserPos::Person,
    });
    assert!(matches!(response, Response::Ok), "got {response:?}");
    let (response, _) = runtime.handle_request(&Request::UserDictListWithPos);
    let Response::UserDictEntriesWithPos(entries) = response else {
        panic!("expected UserDictEntriesWithPos, got {response:?}");
    };
    assert_eq!(entries[0].pos, UserPos::Person);

    // 未登録の語は分かりやすいエラー（`Ok` を返して黙って無視しない）。
    let (response, _) = runtime.handle_request(&Request::UserDictSetPos {
        reading: "なゆた".to_string(),
        surface: "Nope".to_string(),
        pos: UserPos::Noun,
    });
    let Response::Error { message } = response else {
        panic!("expected Error for an unregistered entry");
    };
    assert!(message.contains("not found"), "got {message}");

    // 品詞は TSV の 3 列目に落ちる（既定の名詞は列ごと省略）。
    let tsv = std::fs::read_to_string(fixture.data().join("user_dict.tsv")).unwrap();
    assert_eq!(tsv, "なゆた\tNayuta\tperson\n");

    // 2 列目だけの API とも同じ辞書を共有する。
    let (response, _) = runtime.handle_request(&Request::UserDictList);
    let Response::UserDictEntries(entries) = response else {
        panic!("expected UserDictEntries, got {response:?}");
    };
    assert_eq!(entries, vec![("なゆた".to_string(), "Nayuta".to_string())]);
}

#[test]
fn hello_status_and_shutdown_are_answered_by_the_runtime() {
    let fixture = fixture();
    let runtime = ready_runtime(&fixture);

    let (response, stop) = runtime.handle_request(&Request::Hello {
        protocol_version: PROTOCOL_VERSION,
        client_name: "runtime-test".to_string(),
    });
    let Response::Hello {
        protocol_version,
        engine_status,
        daemon_pid,
    } = response
    else {
        panic!("expected Hello, got {response:?}");
    };
    assert!(!stop);
    assert_eq!(protocol_version, PROTOCOL_VERSION);
    assert_eq!(engine_status, EngineStatus::Degraded);
    assert_eq!(daemon_pid, std::process::id());

    let (response, _) = runtime.handle_request(&Request::Hello {
        protocol_version: PROTOCOL_VERSION - 1,
        client_name: "old-client".to_string(),
    });
    assert!(matches!(response, Response::Error { .. }));

    let (response, _) = runtime.handle_request(&Request::Status);
    let Response::Status {
        engine_status,
        has_scorer,
        user_dict_entries,
        ..
    } = response
    else {
        panic!("expected Status, got {response:?}");
    };
    assert_eq!(engine_status, EngineStatus::Degraded);
    assert!(!has_scorer);
    assert_eq!(user_dict_entries, 0);

    // 未知のセッションはエラー、停止要求は `true` を返す。
    let (response, stop) = runtime.handle_request(&Request::Reset { session_id: 999 });
    assert!(matches!(response, Response::Error { .. }));
    assert!(!stop);

    let (response, stop) = runtime.handle_request(&Request::Shutdown);
    assert!(matches!(response, Response::Ok));
    assert!(stop);
    assert!(runtime.is_shutdown());
}

#[test]
fn dictionary_requests_without_an_engine_report_a_clear_error() {
    let fixture = fixture();
    let runtime = NayutaRuntime::new(fixture.runtime_config.clone());

    for request in [
        Request::UserDictList,
        Request::UserDictListWithPos,
        Request::UserDictAddWithPos {
            reading: "あ".to_string(),
            surface: "亜".to_string(),
            pos: UserPos::Noun,
        },
        Request::UserDictSetPos {
            reading: "あ".to_string(),
            surface: "亜".to_string(),
            pos: UserPos::Noun,
        },
    ] {
        let (response, _) = runtime.handle_request(&request);
        let Response::Error { message } = response else {
            panic!("expected Error for {request:?}");
        };
        assert!(message.contains("engine is not ready"), "got {message}");
    }
}

#[test]
fn global_input_mode_is_shared_and_synced_on_every_input_path() {
    let fixture = fixture();
    let runtime = ready_runtime(&fixture);

    assert_eq!(runtime.global_input_mode(), InputMode::Hiragana);
    let session1 = runtime.create_session();
    let session_existing = runtime.create_session();

    // 1 つのセッションの切り替えがデーモン全体（全フロント・全入力欄）へ波及する。
    let update = runtime
        .set_input_mode(session1, InputMode::Alphanumeric)
        .unwrap();
    assert_eq!(update.mode, Some(InputMode::Alphanumeric));
    assert_eq!(runtime.global_input_mode(), InputMode::Alphanumeric);
    let (response, _) = runtime.handle_request(&Request::GetInputMode);
    assert_eq!(response, Response::InputMode(InputMode::Alphanumeric));

    // 新規セッションは全体モードを引き継ぐので、物理キーはそのまま素通しされる。
    let session2 = runtime.create_session();
    let pass_new = runtime
        .process_key(session2, &KeyEvent::ch('a'), None, None)
        .unwrap();
    assert!(!pass_new.handled);
    assert!(pass_new.preedit.is_empty());

    // 既存セッションも入力の入口で全体モードへ揃う（Android の SessionAction 経路）。
    let pass_existing = runtime
        .process_action(&SessionAction::new(
            session_existing,
            InputAction::Key(KeyEvent::ch('a')),
        ))
        .unwrap();
    assert!(!pass_existing.handled);
    assert_eq!(pass_existing.mode, Some(InputMode::Alphanumeric));

    // セッション無しで全体モードを戻すと、次の入力からかな入力に戻る。
    let (response, stop) = runtime.handle_request(&Request::SetGlobalInputMode {
        mode: InputMode::Hiragana,
    });
    assert_eq!(response, Response::Ok);
    assert!(!stop);
    assert_eq!(runtime.global_input_mode(), InputMode::Hiragana);
    let compose = runtime
        .process_action(&SessionAction::new(
            session2,
            InputAction::InsertKana("あ".to_string()),
        ))
        .unwrap();
    assert!(compose.handled);
    assert_eq!(compose.preedit[0].text, "あ");
}

#[test]
fn runtime_is_send_and_sync_for_in_process_use() {
    // Android JNI（Phase 3）は `NayutaRuntime` を複数スレッドから共有する。
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NayutaRuntime>();
    assert_send_sync::<std::sync::Arc<NayutaRuntime>>();
}
