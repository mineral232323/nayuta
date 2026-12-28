//! 合成 `.nv2b` バンドルに対する v2 パイプラインの検証。
//!
//! 実アセット（`dict/nayuta_v2_p6.nv2b`）が無い環境でも Stage 1 → 候補組み立て →
//! ユーザー辞書 → 確定履歴学習までを通すために、テスト内で最小の `NV2B` バンドルを
//! 書き出して読み込ませる。 ONNX モデルは同梱しないので Stage 2 は常に無効
//! （＝コスト差による曖昧語判定の経路）になる。

use std::path::{Path, PathBuf};

use nayuta_engine::{
    Converter, DecodeHints, EngineConfig, NayutaEngine, PinnedSpan, Segment, SoftReadingAlt,
    UserPos, SEGMENT_MENU_CANDIDATES,
};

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
    assets: PathBuf,
    data: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let assets = dir.path().join("assets");
    let data = dir.path().join("data");
    std::fs::create_dir_all(assets.join("dict")).unwrap();
    std::fs::create_dir_all(assets.join("model")).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(assets.join("dict/nayuta_v2_p6.nv2b"), synthetic_bundle()).unwrap();
    Fixture {
        _dir: dir,
        assets,
        data,
    }
}

fn engine(fixture: &Fixture) -> NayutaEngine {
    NayutaEngine::open(EngineConfig::with_paths(&fixture.assets, &fixture.data))
        .expect("synthetic v2 bundle should open")
}

fn first_surface(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|segment| segment.candidates[0].clone())
        .collect()
}

#[test]
fn opens_the_stage1_bundle_without_onnx_models() {
    let fixture = fixture();
    let engine = engine(&fixture);
    assert_eq!(engine.bundle_path(), fixture.assets.join("dict/nayuta_v2_p6.nv2b"));
    assert!(!engine.has_boundary_model());
    assert!(!engine.has_refiner());
    assert!(!engine.has_scorer(), "旧 API 互換の has_scorer はモデル無しで false");
    assert_eq!(engine.user_dict_len(), 0);
    assert_eq!(engine.online_update_count(), 0);
}

#[test]
fn converts_and_segments_cover_the_reading() {
    let fixture = fixture();
    let engine = engine(&fixture);

    let converted = engine.convert("きょうは", "");
    assert!(!converted.is_empty(), "conversion must not be empty");
    assert!(
        converted.iter().any(|s| s == "京歯"),
        "the cheapest path is 京歯: {converted:?}"
    );

    let segments = engine.segments("きょうは", "");
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].start, 0);
    assert_eq!(segments[0].end, 3);
    assert_eq!(segments[1].start, 3);
    assert_eq!(segments[1].end, 4);
    assert_eq!(first_surface(&segments), "京歯");
    assert!(engine.convert("きょうは", "").contains(&first_surface(&segments)));

    // 文節候補は必ず採用表記で始まり、一覧の上限を超えない（窓の外の辞書候補も並ぶ）。
    for segment in &segments {
        assert!(!segment.candidates.is_empty());
        assert!(segment.candidates.len() <= SEGMENT_MENU_CANDIDATES);
    }
    // 曖昧語判定: Stage 2 無効時は上位 2 候補のコスト差 150 未満で true。
    // 京(900) と 今日(1200) は 300 離れているので曖昧ではない。
    assert!(!segments[0].ambiguous);

    // 空読みは空。
    assert!(engine.convert("", "").is_empty());
    assert!(engine.segments("", "").is_empty());
}

#[test]
fn segment_candidates_reserve_katakana_and_hiragana() {
    let fixture = fixture();
    let engine = engine(&fixture);
    let segments = engine.segments("きょう", "");
    let candidates = &segments[0].candidates;
    // 辞書候補（京・今日・強）で埋まってもカタカナ・ひらがな読みの枠は残る。
    assert!(candidates.contains(&"キョウ".to_string()), "got {candidates:?}");
    assert!(candidates.contains(&"きょう".to_string()), "got {candidates:?}");
    assert_eq!(candidates[0], "京");
}

#[test]
fn candidates_for_lists_dictionary_katakana_and_reading() {
    let fixture = fixture();
    let engine = engine(&fixture);
    let candidates = engine.candidates_for("きょう");
    assert_eq!(candidates[0], "京");
    assert!(candidates.contains(&"今日".to_string()));
    assert!(candidates.contains(&"強".to_string()));
    assert!(candidates.contains(&"キョウ".to_string()));
    assert_eq!(candidates.last().map(String::as_str), Some("きょう"));
    assert!(engine.candidates_for("").is_empty());
    // 未知の読みでもカタカナと読みは返る。
    assert_eq!(
        engine.candidates_for("ぬぬぬ"),
        vec!["ヌヌヌ".to_string(), "ぬぬぬ".to_string()]
    );
}

#[test]
fn user_dictionary_pos_and_prefer_top() {
    let fixture = fixture();
    let engine = engine(&fixture);
    assert!(engine.is_user_dict_prefer_top());

    assert!(engine
        .add_user_entry_with_pos("きょう", "強", UserPos::Noun)
        .unwrap());
    assert!(!engine.add_user_entry("きょう", "強").unwrap(), "重複は追加しない");
    assert_eq!(engine.convert("きょう", "")[0], "強");
    assert_eq!(engine.user_dict_entries("きょう"), vec!["強".to_string()]);

    // 全語先頭優先を切ると、名詞は文脈ランキングへ合流する。
    engine.set_user_dict_prefer_top(false);
    assert_eq!(engine.convert("きょう", "")[0], "京");
    // 固有名詞系は先頭固定のまま（文節候補の 0 番は常に採用表記なので 1 番に出る）。
    assert!(engine
        .add_user_entry_with_pos("きょう", "今日", UserPos::ProperNoun)
        .unwrap());
    assert_eq!(engine.convert("きょう", "")[0], "今日");
    let segments = engine.segments("きょう", "");
    assert_eq!(segments[0].candidates[0], "京", "0 番は採用表記");
    assert_eq!(segments[0].candidates[1], "今日", "固有名詞は先頭固定");
    assert!(!segments[0].ambiguous, "ユーザー辞書の確定語は曖昧にしない");

    // 品詞は TSV に 3 列目として載り、2 列の旧形式も読める。
    engine.set_user_entry_pos("きょう", "強", UserPos::Place).unwrap();
    let tsv = engine.export_user_dict_tsv();
    assert!(tsv.contains("きょう\t強\tplace\n"), "{tsv}");
    assert!(tsv.contains("きょう\t今日\tproper\n"), "{tsv}");
    assert_eq!(engine.import_user_dict_tsv("たろう\t太郎\n").unwrap(), 1);
    assert!(engine
        .user_dict_all_entries_with_pos()
        .iter()
        .any(|entry| entry.reading == "たろう" && entry.pos == UserPos::Noun));

    assert!(engine.remove_user_entry("たろう", "太郎").unwrap());
    engine.clear_user_dict().unwrap();
    assert_eq!(engine.user_dict_len(), 0);
}

#[test]
fn semantic_learner_reorders_and_persists() {
    let fixture = fixture();
    let engine = engine(&fixture);
    // 学習は既定で無効。
    assert!(!engine.is_online_learning_enabled());
    let before = engine.segments("きょう", "");
    assert_eq!(before[0].candidates[1], "今日", "cost order");

    engine.set_online_learning_enabled(true);
    assert!(engine.is_online_learning_enabled());

    // 第 3 候補（強）を選んだ、という確定履歴を 2 回積む。
    let candidates = vec!["京".to_string(), "今日".to_string(), "強".to_string()];
    engine.learn("", "きょう", &candidates, 2);
    engine.learn("", "きょう", &candidates, 2);
    assert_eq!(engine.online_update_count(), 2);

    let after = engine.segments("きょう", "");
    assert_eq!(
        after[0].candidates[0], "強",
        "学習したコストが Stage 1 に入り、採用表記も動く: {:?}",
        after[0].candidates
    );

    // JSON は往復し、開き直しても学習が残る。
    let exported = engine.export_online_learning_json().unwrap();
    assert!(exported.contains("nayuta-semantic-learner"));
    let reopened = NayutaEngine::open(EngineConfig {
        assets_dir: Some(fixture.assets.clone()),
        data_dir: Some(fixture.data.clone()),
        online_learning_enabled: Some(true),
        ..EngineConfig::default()
    })
    .unwrap();
    assert_eq!(reopened.online_update_count(), 2);
    reopened.reset_online_learning().unwrap();
    assert_eq!(reopened.online_update_count(), 0);
    assert_eq!(reopened.import_online_learning_json(&exported).unwrap(), 2);
    // 旧 v1 形式は安全に拒否する。
    assert!(reopened
        .import_online_learning_json(r#"{"type":"nayuta-online-learner","version":1}"#)
        .is_err());
}

#[test]
fn auto_user_dictionary_skips_known_words() {
    let fixture = fixture();
    let engine = engine(&fixture);
    // 辞書にある語・読みそのものは学習しない。
    assert!(!engine.should_auto_learn_user_word("きょう", "京"));
    assert!(!engine.should_auto_learn_user_word("きょう", "今日"));
    assert!(!engine.should_auto_learn_user_word("きょう", "きょう"));
    // 数詞と未知語は学習対象。
    assert!(!engine.should_auto_learn_user_word("さんびゃく", "300"));
    assert!(engine.should_auto_learn_user_word("たろう", "太郎"));
    assert!(!engine.should_auto_learn_user_word("", "太郎"));

    // 覚えた語は次回の変換で先頭に来る。
    engine.remember_user_entry("きょう", "強");
    assert_eq!(engine.convert("きょう", "")[0], "強");
}

#[test]
fn right_context_and_english_settings_are_accepted() {
    let fixture = fixture();
    let engine = engine(&fixture);
    // 右文脈は Stage 1 が見ないが、パイプラインは落ちない。
    let plain = engine.convert("きょうは", "");
    let with_right = engine.convert_with_right_context("きょうは", "", "です。");
    assert_eq!(plain, with_right);
    assert_eq!(
        engine.segments_with_right_context("きょうは", "", "です。").len(),
        2
    );

    // 英語辞書が無いので候補は空 / 無効のまま。
    assert!(!engine.is_english_enabled());
    engine.set_english_enabled(true);
    assert!(!engine.is_english_enabled(), "english.tsv 未ロードなら false");
    // 英単語予測は同梱リストだけで動く。
    assert!(engine
        .suggest_english_words("hel", 3)
        .iter()
        .any(|word| word.starts_with("hel")));
    assert_eq!(engine.english_word("hel"), None);
    engine.record_accepted_english("NayutaPipelineTest");
    assert_eq!(
        engine.english_word("nayutapipelinetest"),
        Some("NayutaPipelineTest".to_string())
    );
    assert_eq!(
        engine.read_user_english_words().unwrap(),
        String::new()
    );
    engine.write_user_english_words("MyTool\n").unwrap();
    assert_eq!(engine.read_user_english_words().unwrap(), "MyTool\n");
    assert_eq!(engine.english_word("mytool"), Some("MyTool".to_string()));

    // リファイナ設定はモデル未配置でも保持される。
    engine.set_surface_refiner_enabled(false);
    assert!(!engine.is_surface_refiner_enabled());
    engine.set_surface_refiner_enabled(true);
    assert!(!engine.is_surface_refiner_enabled(), "モデル無しでは false");
}

#[test]
fn converter_trait_object_is_usable() {
    let fixture = fixture();
    let engine = engine(&fixture);
    let converter: &dyn Converter = &engine;
    assert!(!converter.convert("きょう", "").is_empty());
    assert!(!converter.segments("きょう", "").is_empty());
    assert!(!converter
        .convert_with_right_context("きょう", "", "")
        .is_empty());
    converter.learn("", "きょう", &["京".to_string(), "今日".to_string()], 1);
    assert_eq!(engine.online_update_count(), 0, "学習は既定で無効");
    assert!(Path::new(engine.assets_dir()).is_dir());
}

#[test]
fn a_correction_changes_the_first_candidate() {
    let fixture = fixture();
    let engine = engine(&fixture);
    engine.set_online_learning_enabled(true);

    // 既定は 京(900) が最安。
    assert_eq!(engine.convert("きょう", "").first().unwrap(), "京");

    // 京 -> 今日 に 3 回訂正する。文脈なし（gamma = 0）なので Δb だけが動く。
    let candidates = vec!["京".to_string(), "今日".to_string(), "強".to_string()];
    for _ in 0..3 {
        engine.learn("", "きょう", &candidates, 1);
    }
    assert_eq!(engine.online_update_count(), 3);

    let converted = engine.convert("きょう", "");
    assert_eq!(
        converted.first().map(String::as_str),
        Some("今日"),
        "learned base-cost bias should reorder the first candidate: {converted:?}"
    );
    // 候補一覧も学習後のコスト順になる。
    assert_eq!(engine.candidates_for("きょう").first().unwrap(), "今日");
}

#[test]
fn an_unconfirmed_known_word_is_not_learned() {
    let fixture = fixture();
    let engine = engine(&fixture);
    engine.set_online_learning_enabled(true);

    let candidates = vec!["京".to_string(), "今日".to_string()];
    for _ in 0..5 {
        engine.learn("", "きょう", &candidates, 0);
    }
    // 1 位のまま確定した既知語は、ベクトルもコストも書き換えない。
    assert_eq!(engine.online_update_count(), 0);
    assert!(!fixture.data.join("semantic_learner.json").exists());
    assert_eq!(engine.convert("きょう", "").first().unwrap(), "京");
}

#[test]
fn a_user_dictionary_word_enters_the_stage1_lattice() {
    let fixture = fixture();
    let engine = engine(&fixture);

    // 辞書に無い読みは 1 文字ずつ OOV になる。
    assert_eq!(engine.convert("なゆた", "").first().unwrap(), "なゆた");

    engine.add_user_entry("なゆた", "那由多").unwrap();
    // ユーザー辞書語が Stage 1 のラティスに載り、既定の変換結果になる。
    assert_eq!(
        engine.convert("なゆた", "").first().unwrap(),
        "那由多",
        "the user dictionary word should be a Stage 1 edge"
    );

    // 辞書から消すと元に戻る（オーバーレイも作り直される）。
    engine.remove_user_entry("なゆた", "那由多").unwrap();
    assert_eq!(engine.convert("なゆた", "").first().unwrap(), "なゆた");
}

#[test]
fn learning_can_be_disabled_without_losing_the_user_dictionary() {
    let fixture = fixture();
    let engine = engine(&fixture);
    engine.add_user_entry("なゆた", "那由多").unwrap();
    engine.set_online_learning_enabled(true);
    let candidates = vec!["京".to_string(), "今日".to_string()];
    engine.learn("", "きょう", &candidates, 1);
    assert_eq!(engine.online_update_count(), 1);

    // 学習を切ると学習分は反映されないが、辞書語は残る。
    engine.set_online_learning_enabled(false);
    assert_eq!(engine.convert("きょう", "").first().unwrap(), "京");
    assert_eq!(engine.convert("なゆた", "").first().unwrap(), "那由多");

    // 学習データ自体は消えていない。
    assert_eq!(engine.online_update_count(), 1);
}

#[test]
fn learned_dynamic_word_keeps_realistic_base_cost_and_clears_with_user_dict() {
    let fixture = fixture();
    let engine = engine(&fixture);
    engine.set_online_learning_enabled(true);
    engine.set_user_dict_prefer_top(false);
    engine
        .add_user_entry_with_pos("きょう", "協", UserPos::Noun)
        .unwrap();

    // 1 回訂正しても動的語のコストは `USER_CONTEXTUAL_WORD_COST(4200) - 280 = 3920` であり、
    // `1` のような極小コストに崩壊して 京(900)/今日(1200)/強(1500) を追い抜かない。
    engine.learn(
        "",
        "きょう",
        &["京".to_string(), "今日".to_string(), "強".to_string(), "協".to_string()],
        3,
    );
    assert_eq!(
        engine.convert("きょう", "").first().map(String::as_str),
        Some("京"),
        "dynamic contextual word must not collapse to cost 1"
    );
    let cands = engine.candidates_for("きょう");
    assert_eq!(cands[0], "京");
    assert_eq!(cands[1], "今日");
    assert_eq!(cands[2], "強");
    assert_eq!(cands[3], "協");

    // 辞書外語を学習しても `clear_user_dict` で学習側まで連動削除される。
    engine
        .add_user_entry_with_pos("なゆた", "那由多", UserPos::ProperNoun)
        .unwrap();
    engine.learn(
        "",
        "なゆた",
        &["なゆた".to_string(), "那由多".to_string()],
        1,
    );
    assert_eq!(engine.convert("なゆた", "").first().unwrap(), "那由多");
    engine.clear_user_dict().unwrap();
    assert_eq!(engine.convert("なゆた", "").first().unwrap(), "なゆた");
}

#[test]
fn unindexed_known_word_at_rank_zero_does_not_warm_up() {
    let fixture = fixture();
    let engine = engine(&fixture);
    engine.set_online_learning_enabled(true);

    // テストバンドルは SEM_VOCAB = 0 のため全既知語が `sem_id == -1` だが、
    // `.nv2b` に収録済みの語を 1 位のまま確定しても学習しない。
    for _ in 0..3 {
        engine.learn("は", "きょう", &["京".to_string(), "今日".to_string()], 0);
    }
    assert_eq!(engine.online_update_count(), 0);
    assert!(!fixture.data.join("semantic_learner.json").exists());
}

// ---------------------------------------------------------------------------
// DecodeHints（ピン留め・ソフト代替読み）のテスト
// ---------------------------------------------------------------------------

/// ヒントテスト用バンドル: `きょう` → 京(900) / 今日(1200)、
/// `きょー` → 協(100)（ソフト代替読み用）、`は` → 歯(1800)。
/// 読みはバイト順に並べる必要がある: きょう < きょー < は。
fn hints_bundle() -> Vec<u8> {
    let readings = ["きょう", "きょー", "は"];
    let mut r_bytes: Vec<u8> = Vec::new();
    let mut r_offs: Vec<u32> = vec![0];
    for reading in readings {
        r_bytes.extend_from_slice(reading.as_bytes());
        r_offs.push(r_bytes.len() as u32);
    }

    let surfaces = ["京", "今日", "協", "歯"];
    let mut s_bytes: Vec<u8> = Vec::new();
    let mut s_offs: Vec<u32> = vec![0];
    for surface in surfaces {
        s_bytes.extend_from_slice(surface.as_bytes());
        s_offs.push(s_bytes.len() as u32);
    }

    // (surface_id, word_cost): きょう→京(900), 今日(1200); きょー→協(100); は→歯(1800)
    let entries: [(u32, i32); 4] = [(0, 900), (1, 1200), (2, 100), (3, 1800)];
    let mut entries_bytes: Vec<u8> = Vec::with_capacity(entries.len() * 16);
    for (surface_id, word_cost) in entries {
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
            bytes: u32s(&[0, 2, 3]),
            elem: 4,
        },
        Section {
            name: "bucket_counts",
            bytes: u32s(&[2, 1, 1]),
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

fn hints_fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let assets = dir.path().join("assets");
    let data = dir.path().join("data");
    std::fs::create_dir_all(assets.join("dict")).unwrap();
    std::fs::create_dir_all(assets.join("model")).unwrap();
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(assets.join("dict/nayuta_v2_p6.nv2b"), hints_bundle()).unwrap();
    Fixture {
        _dir: dir,
        assets,
        data,
    }
}

#[test]
fn pinned_span_forces_surface_and_clears_ambiguity() {
    let fixture = hints_fixture();
    let engine = engine(&fixture);

    // ヒント無しでは「京」(900) が最安。
    let plain = engine.segments("きょう", "");
    assert_eq!(plain[0].candidates[0], "京");
    assert!(plain[0].matched_reading.is_none());

    // (0,3) を「今日」でピン留めする。
    let pins = [PinnedSpan {
        start: 0,
        end: 3,
        surface: "今日".to_string(),
    }];
    let hints = DecodeHints {
        pinned_spans: &pins,
        soft_alts: &[],
    };
    let segments = engine.segments_with_hints("きょう", "", "", &hints);

    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].start, 0);
    assert_eq!(segments[0].end, 3);
    assert_eq!(
        segments[0].candidates[0], "今日",
        "pinned surface must be the chosen candidate"
    );
    assert!(
        !segments[0].ambiguous,
        "pinned segment must not be flagged ambiguous"
    );
    assert_eq!(segments[0].ambiguity_score, 0.0);
    assert!(segments[0].matched_reading.is_none());

    // convert_with_hints でもピン留めが効く。
    let converted = engine.convert_with_hints("きょう", "", "", &hints);
    assert_eq!(converted[0], "今日");
}

#[test]
fn pinned_span_on_partial_reading_keeps_other_segments() {
    let fixture = hints_fixture();
    let engine = engine(&fixture);

    // 「きょうは」のうち「きょう」(0..3) だけを「今日」でピン留め。
    let pins = [PinnedSpan {
        start: 0,
        end: 3,
        surface: "今日".to_string(),
    }];
    let hints = DecodeHints {
        pinned_spans: &pins,
        soft_alts: &[],
    };
    let segments = engine.segments_with_hints("きょうは", "", "", &hints);

    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].candidates[0], "今日");
    assert!(!segments[0].ambiguous, "pinned segment is not ambiguous");
    assert_eq!(segments[1].candidates[0], "歯");
    assert_eq!(segments[1].start, 3);
    assert_eq!(segments[1].end, 4);
}

#[test]
fn soft_alt_propagates_matched_reading() {
    let fixture = hints_fixture();
    let engine = engine(&fixture);

    // 主読み「きょう」では「京」(900) が最安。
    // ソフト代替読みで「う」(2..3) を「ー」に差し替えると「きょー」→「協」(100)。
    // ペナルティ 50 なら 100+50=150 < 900 なので「協」が勝つ。
    let alts = [SoftReadingAlt {
        start: 2,
        end: 3,
        alt: "ー".to_string(),
        penalty: 50,
    }];
    let hints = DecodeHints {
        pinned_spans: &[],
        soft_alts: &alts,
    };
    let segments = engine.segments_with_hints("きょう", "", "", &hints);

    assert_eq!(segments.len(), 1);
    assert_eq!(
        segments[0].candidates[0], "協",
        "soft alt reading should win with a small penalty"
    );
    assert_eq!(
        segments[0].matched_reading.as_deref(),
        Some("きょー"),
        "matched_reading must carry the alternative reading"
    );
    // start/end は主読み上の文字添字のまま。
    assert_eq!(segments[0].start, 0);
    assert_eq!(segments[0].end, 3);
    // 代替読みから採用された文節は曖昧ハイライトしない。
    assert!(!segments[0].ambiguous);

    // ペナルティが大きすぎれば主読みが勝ち、matched_reading は付かない。
    let alts = [SoftReadingAlt {
        start: 2,
        end: 3,
        alt: "ー".to_string(),
        penalty: 5000,
    }];
    let hints = DecodeHints {
        pinned_spans: &[],
        soft_alts: &alts,
    };
    let segments = engine.segments_with_hints("きょう", "", "", &hints);
    assert_eq!(segments[0].candidates[0], "京");
    assert!(segments[0].matched_reading.is_none());
}

#[test]
fn default_hints_match_legacy_results() {
    let fixture = hints_fixture();
    let engine = engine(&fixture);

    let legacy_segments = engine.segments("きょうは", "");
    let legacy_convert = engine.convert("きょうは", "");

    let hints = DecodeHints::default();
    let hinted_segments = engine.segments_with_hints("きょうは", "", "", &hints);
    let hinted_convert = engine.convert_with_hints("きょうは", "", "", &hints);

    assert_eq!(legacy_segments, hinted_segments);
    assert_eq!(legacy_convert, hinted_convert);
}
