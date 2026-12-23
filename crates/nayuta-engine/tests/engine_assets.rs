//! 実アセット（v2 Hybrid）に対するエンドツーエンド検証。
//!
//! リポジトリの `assets/` シンボリックリンク、`NAYUTA_ASSETS_DIR`、または
//! `android/app/src/main/assets` が見つからない場合はスキップする（素のチェックアウトでも
//! テストスイートが通るように）。

use std::path::PathBuf;

use nayuta_engine::{
    CharVocab, Converter, EngineConfig, NayutaEngine, SurfaceRefiner, UnigramVocab, UserPos,
    BOUNDARY_ASSET, VOCAB_TYPE_SUBWORD,
};

/// v2 Stage 1 バンドルのファイル名（優先順）。
const BUNDLE_NAMES: [&str; 2] = ["nayuta_v2_p6.nv2b", "nayuta.nv2b"];

fn has_bundle(dir: &std::path::Path) -> bool {
    BUNDLE_NAMES
        .iter()
        .any(|name| dir.join("dict").join(name).is_file())
}

fn assets_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("NAYUTA_ASSETS_DIR") {
        let dir = PathBuf::from(dir);
        // 相対指定（`android/app/src/main/assets`）でも動くようにしておく。
        candidates.push(dir.clone());
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join(&dir));
            candidates.push(cwd.join("..").join(&dir));
        }
    }
    for relative in [
        "assets",
        "../assets",
        "../../assets",
        "android/app/src/main/assets",
        "../../android/app/src/main/assets",
    ] {
        candidates.push(PathBuf::from(relative));
    }
    if let Some(manifest) = std::env::var_os("CARGO_MANIFEST_DIR") {
        let manifest = PathBuf::from(manifest);
        for relative in ["../../assets", "../../android/app/src/main/assets"] {
            candidates.push(manifest.join(relative));
        }
    }
    candidates.into_iter().find(|dir| has_bundle(dir))
}

fn engine() -> Option<(NayutaEngine, tempfile::TempDir)> {
    let assets = assets_dir()?;
    let data = tempfile::tempdir().unwrap();
    let engine = NayutaEngine::open(EngineConfig {
        assets_dir: Some(assets),
        data_dir: Some(data.path().to_path_buf()),
        online_learning_enabled: Some(true),
        ..EngineConfig::default()
    })
    .expect("engine opens with real v2 assets");
    Some((engine, data))
}

#[test]
fn converts_known_readings_with_the_v2_hybrid() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    assert!(
        engine.bundle_path().is_file(),
        "stage-1 bundle should be resolved"
    );

    let converted = engine.convert("きょうはいいてんき", "");
    assert_eq!(
        converted.first().map(String::as_str),
        Some("今日はいい天気"),
        "got {converted:?}"
    );

    let converted = engine.convert("にほんごのへんかん", "");
    assert_eq!(
        converted.first().map(String::as_str),
        Some("日本語の変換"),
        "got {converted:?}"
    );

    // カタカナ語は Stage 1 のカタカナ経路で出る（英語辞書があれば併記される）。
    let converted = engine.convert("あんどろいど", "");
    assert!(!converted.is_empty());
    assert!(
        converted.iter().any(|s| s == "アンドロイド"),
        "got {converted:?}"
    );

    // 空読みは空。
    assert!(engine.convert("", "").is_empty());
}

#[test]
fn left_context_changes_the_stage1_decision() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    // 「鉄道博物館の」＋「きしゃ」は左文脈で「汽車」が選ばれる（設計書 §2.2 の例）。
    let with_context = engine.convert("きしゃ", "鉄道博物館の");
    let without_context = engine.convert("きしゃ", "");
    let rank = |surfaces: &[String], target: &str| surfaces.iter().position(|s| s == target);

    assert!(
        with_context.iter().any(|s| s == "汽車"),
        "汽車 should be a candidate: {with_context:?}"
    );
    let with_rank = rank(&with_context, "汽車").expect("汽車 in the left-context result");
    let without_rank = rank(&without_context, "汽車").unwrap_or(usize::MAX);
    assert!(
        with_rank <= without_rank,
        "left context must not lower 汽車: with={with_context:?} without={without_context:?}"
    );
    // 文節変換も左文脈を引き継ぐ。
    let segments = engine.segments_with_right_context("きしゃ", "鉄道博物館の", "");
    assert!(!segments.is_empty());
    assert!(segments[0].candidates.contains(&"汽車".to_string()));
}

#[test]
fn segment_candidates_keep_the_reserved_hiragana_and_katakana() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    // #55: 辞書候補で埋まってもカタカナ・ひらがな読みの枠は必ず残る。
    let segments = engine.segments("すいせい", "");
    assert!(!segments.is_empty());
    let candidates = &segments[0].candidates;
    assert!(
        candidates.contains(&"すいせい".to_string()),
        "hiragana reading must stay: {candidates:?}"
    );
    assert!(
        candidates.contains(&"スイセイ".to_string()),
        "katakana must stay: {candidates:?}"
    );
    assert!(
        candidates.len() <= nayuta_engine::SEGMENT_MENU_CANDIDATES,
        "candidate menu is capped: {candidates:?}"
    );

    // 複合数詞の枠も残る。
    let segments = engine.segments("さんびゃく", "");
    assert!(segments[0].candidates.contains(&"300".to_string()));
    assert!(segments[0].candidates.contains(&"さんびゃく".to_string()));
}

#[test]
fn segment_candidates_go_past_the_model_window() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    // 同音異義語が多い読みでも、変換キーの候補は窓（8 件）で打ち切らない。
    let segments = engine.segments("こう", "");
    assert!(!segments.is_empty());
    let candidates = &segments[0].candidates;
    assert!(
        candidates.len() > nayuta_engine::BERT_MAX_CANDIDATES,
        "candidate menu must go past the model window: {candidates:?}"
    );
    assert!(
        candidates.len() <= nayuta_engine::SEGMENT_MENU_CANDIDATES,
        "candidate menu is capped: {candidates:?}"
    );
    // カタカナ・ひらがな読みの候補も落ちない。
    assert!(
        candidates.contains(&"コウ".to_string()),
        "katakana must stay: {candidates:?}"
    );
    assert!(
        candidates.contains(&"こう".to_string()),
        "hiragana reading must stay: {candidates:?}"
    );
}

#[test]
fn segments_and_candidates_are_consistent_with_the_sentence_conversion() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    let segments = engine.segments("きょうはいいてんき", "");
    assert!(!segments.is_empty());
    assert_eq!(segments[0].candidates[0], "今日");
    let joined: String = segments.iter().map(|s| s.candidates[0].clone()).collect();
    assert_eq!(joined, "今日はいい天気");
    for (i, segment) in segments.iter().enumerate() {
        assert!(segment.start < segment.end);
        assert!(!segment.candidates.is_empty());
        if i > 0 {
            assert_eq!(segments[i - 1].end, segment.start);
        }
    }

    let candidates = engine.candidates_for("きょう");
    assert_eq!(candidates.first().map(String::as_str), Some("今日"));
    assert!(candidates.len() > 1);

    // 長い読みでも文節は読み全体を覆い、落ちない。
    let long = "きょうはいいてんき".repeat(7);
    let segments = engine.segments(&long, "");
    assert_eq!(segments.last().unwrap().end, long.chars().count());
    assert!(!engine.convert(&long, "").is_empty());
}

#[test]
fn user_dictionary_pos_and_prefer_top() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    assert!(engine.is_user_dict_prefer_top(), "既定は全語先頭優先");

    // 固有名詞は既定でも先頭固定。
    assert!(engine
        .add_user_entry_with_pos("あんどろいど", "アンドロイドOS", UserPos::ProperNoun)
        .unwrap());
    assert_eq!(
        engine.convert("あんどろいど", "").first().map(String::as_str),
        Some("アンドロイドOS")
    );
    assert_eq!(engine.user_dict_len(), 1);

    // 名詞は「全語先頭優先」のときだけ先頭に来る。
    assert!(engine
        .add_user_entry_with_pos("きょう", "強", UserPos::Noun)
        .unwrap());
    assert_eq!(
        engine.convert("きょう", "").first().map(String::as_str),
        Some("強")
    );
    engine.set_user_dict_prefer_top(false);
    assert!(!engine.is_user_dict_prefer_top());
    let without_pin = engine.convert("きょう", "");
    assert_ne!(without_pin.first().map(String::as_str), Some("強"));
    // 固有名詞系は先頭固定のまま。
    assert_eq!(
        engine.convert("あんどろいど", "").first().map(String::as_str),
        Some("アンドロイドOS")
    );

    // 品詞は 3 列 TSV として往復し、変更も永続化される。
    engine.set_user_entry_pos("きょう", "強", UserPos::Place).unwrap();
    let tsv = engine.export_user_dict_tsv();
    assert!(tsv.contains("あんどろいど\tアンドロイドOS\tproper\n"), "{tsv}");
    assert!(tsv.contains("きょう\t強\tplace\n"), "{tsv}");
    let entries = engine.user_dict_all_entries_with_pos();
    assert!(entries.iter().any(|e| e.reading == "きょう" && e.pos == UserPos::Place));

    // 2 列 TSV（旧形式）も読める。
    assert_eq!(engine.import_user_dict_tsv("いーろんますく\tイーロンマスク\n").unwrap(), 1);
    assert!(engine
        .user_dict_entries_with_pos("いーろんますく")
        .iter()
        .any(|e| e.pos == UserPos::Noun));
}

#[test]
fn semantic_learner_round_trip() {
    let Some((engine, data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    assert_eq!(engine.online_update_count(), 0);
    let candidates = vec!["今日".to_string(), "京".to_string()];
    engine.learn("", "きょう", &candidates, 1);
    assert_eq!(engine.online_update_count(), 1);

    let state = data.path().join("semantic_learner.json");
    assert!(state.is_file(), "semantic learner state should be persisted");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&state).unwrap()).unwrap();
    assert_eq!(json["type"], "nayuta-semantic-learner");
    assert_eq!(json["version"], 1);
    assert_eq!(json["updateCount"], 1);
    assert_eq!(json["dim"], 128);
    let entries = json["entries"].as_array().unwrap();
    assert!(entries
        .iter()
        .any(|entry| entry["surface"] == "京" && entry["deltaCost"].as_f64().unwrap() < 0.0));

    // エクスポート／インポートは自分の形式を受け付ける。
    let exported = engine.export_online_learning_json().unwrap();
    engine.reset_online_learning().unwrap();
    assert_eq!(engine.online_update_count(), 0);
    assert_eq!(engine.import_online_learning_json(&exported).unwrap(), 1);

    // 旧 nayuta-online-learner 形式は安全に拒否する（状態は変わらない）。
    let legacy =
        r#"{"type":"nayuta-online-learner","version":1,"hidden":384,"updateCount":9,"w":[0.0]}"#;
    assert!(engine.import_online_learning_json(legacy).is_err());
    assert_eq!(engine.online_update_count(), 1);

    // 旧 choice_learner 形式は選択回数からコストへ片道移行する。
    let choice = r#"{"type":"nayuta-choice-learner","version":1,"updateCount":2,"entries":[
        {"reading":"きょう","chosen":"京","count":2,"updatedAt":1}
    ]}"#;
    assert_eq!(engine.import_online_learning_json(choice).unwrap(), 2);

    // 開き直しても学習は残る。
    let reopened = NayutaEngine::open(EngineConfig {
        assets_dir: Some(engine.assets_dir().to_path_buf()),
        data_dir: Some(data.path().to_path_buf()),
        online_learning_enabled: Some(true),
        ..EngineConfig::default()
    })
    .unwrap();
    assert_eq!(reopened.online_update_count(), 2);

    // 敗者として拒否されただけの .nv2b 外候補は動的エッジとして注入されない。
    let rejected_loser = "仮設敗者テスト候補";
    reopened.learn(
        "",
        "きょう",
        &[rejected_loser.to_string(), "今日".to_string()],
        1,
    );
    assert!(
        !reopened
            .candidates_for("きょう")
            .iter()
            .any(|cand| cand == rejected_loser),
        "rejected non-dict loser should not be synthesized into overlay"
    );
}

#[test]
fn a_kana_surface_is_learned_as_a_dynamic_edge() {
    // `星街すいせい` の `すいせい` のように、読みそのままのひらがなが正解の人名がある。
    // `.nv2b` のエッジではなく t13n の合成で候補に出るため、動的エッジとして覚える。
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    let reading = "すいせい";
    let before = engine.segments(reading, "")[0].candidates.clone();
    let Some(chosen) = before.iter().position(|c| c == reading) else {
        eprintln!("skipping: `{reading}` is not offered by this bundle");
        return;
    };
    assert!(chosen > 0, "the kana should not already be the first candidate");
    assert_ne!(before[0], reading);

    engine.learn("", reading, &before, chosen);
    assert_eq!(engine.online_update_count(), 1);

    let after = engine.segments(reading, "")[0].candidates.clone();
    assert_eq!(
        after.first().map(String::as_str),
        Some(reading),
        "a chosen kana surface should be synthesized as a dynamic edge: {after:?}"
    );
    let state = engine.export_online_learning_json().unwrap();
    assert!(
        state.contains("\"surface\":\"すいせい\""),
        "the kana choice should be persisted: {state}"
    );
}

#[test]
fn english_prediction_and_spell_completion() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    let suggestions = engine.suggest_english_words("hel", 5);
    assert!(!suggestions.is_empty(), "prefix suggestions for `hel`");
    assert!(suggestions[0].to_lowercase().starts_with("hel"));

    // 距離 1 のスペル補完（`teh` → `the`）。
    let typo = engine.suggest_english_words("teh", 5);
    assert!(typo.iter().any(|w| w == "the"), "got {typo:?}");

    // 採用語は加点され、辞書に無い語は次回から候補になる。
    engine.record_accepted_english("NayutaImeAssetTest");
    assert_eq!(engine.english_word("nayutaimeassettest"), Some("NayutaImeAssetTest".to_string()));
    assert!(engine
        .suggest_english_words("NayutaIme", 3)
        .iter()
        .any(|w| w == "NayutaImeAssetTest"));
}

#[test]
fn numerals_and_refiner_work_with_real_assets() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    if engine
        .assets_dir()
        .join("model/surface_refiner.onnx")
        .is_file()
    {
        assert!(
            engine.has_refiner(),
            "surface_refiner.onnx is present and should load"
        );
    }
    if engine.assets_dir().join(BOUNDARY_ASSET).is_file() {
        assert!(
            engine.has_boundary_model(),
            "boundary_katakana.onnx is present and should load"
        );
        assert!(engine.has_scorer(), "旧 API 互換の has_scorer は true");
    }
    let year = engine.convert("せんきゅうひゃくきゅうじゅういちねん", "");
    assert!(year.iter().any(|s| s == "1991年"), "expected 1991年 in {year:?}");
    assert!(engine
        .candidates_for("さんびゃく")
        .contains(&"300".to_string()));
}

#[test]
fn unigram_vocab_matches_modernbert_ja_golden_tokens() {
    let Some(assets) = assets_dir() else {
        eprintln!("skipping: assets not available");
        return;
    };
    let path = assets.join("model/unigram_vocab.tsv");
    if !path.is_file() {
        eprintln!("skipping: model/unigram_vocab.tsv not present");
        return;
    }
    let vocab = UnigramVocab::open(&path).expect("unigram_vocab.tsv should load");
    // 語彙は `scripts/assets/slim_refiner.py` が IME で読む語だけに剪定している
    // （102400 → 49257）。golden は剪定後の ID で、切り詰め前の分割と同じ piece を指す。
    assert_eq!(vocab.len(), 49_257);
    assert_eq!(vocab.cls(), 1);
    assert_eq!(vocab.sep(), 2);
    assert_eq!(vocab.pad(), 3);
    assert_eq!(vocab.mask(), 5);
    assert_eq!(vocab.unk(), 0);

    let golden: &[(&str, &[i64])] = &[
        ("", &[]),
        ("日本語", &[1887]),
        ("日本語の変換精度", &[22670, 5101, 11867]),
        ("ニューギャラリーの開館", &[3145, 6832, 285, 21137]),
        ("4月1日 50cm", &[288, 338, 276, 344, 271, 286, 274, 536]),
        (" abc ABC 123", &[271, 2101, 362, 271, 8901, 271, 276, 278, 283]),
        ("民意の村長", &[2364, 4707, 285, 1000, 792]),
        ("🎉", &[27290]),
        ("🫠", &[255, 174, 186, 175]),
        ("🤖🫠", &[255, 174, 179, 165, 255, 174, 186, 175]),
        ("a🫠b", &[323, 255, 174, 186, 175, 379]),
    ];
    for &(text, expected) in golden {
        assert_eq!(vocab.encode(text), expected, "encode({text:?})");
    }

    let long_ctx = "Nayuta IME の変換精度を上げるために、辞書と bigram を更新した。次は表記 Refiner の量子化を試す。きょうは いい 天気ですね。";
    let long_ctx_golden = [
        12871, 305, 271, 379, 3018, 969, 345, 271, 12424, 378, 277, 4286, 6329, 271, 702, 377,
        369, 330, 271, 285, 20185, 681, 303, 28310, 277, 35061, 271, 829, 271, 4289, 562, 277,
    ];
    assert_eq!(vocab.encode_context(long_ctx, 32), long_ctx_golden);
}

#[test]
fn surface_refiner_scores_real_model_with_and_without_context() {
    let Some(assets) = assets_dir() else {
        eprintln!("skipping: assets not available");
        return;
    };
    let refiner_path = assets.join("model/surface_refiner.onnx");
    if !refiner_path.is_file() {
        eprintln!("skipping: model/surface_refiner.onnx not present");
        return;
    }
    // `vocab_type = "subword"` のモデルは `model/vocab.txt` が無くても読める。
    let char_vocab = CharVocab::open(assets.join("model/vocab.txt")).ok();
    let refiner = SurfaceRefiner::load(&refiner_path, char_vocab, Some(1))
        .expect("refiner load should succeed")
        .expect("refiner should be Some");

    if assets.join("model/unigram_vocab.tsv").is_file() {
        assert_eq!(refiner.vocab_type(), VOCAB_TYPE_SUBWORD);
    }

    let surfaces = vec!["民意".to_string(), "の".to_string(), "村長".to_string()];
    let candidates = vec![
        vec!["民意".to_string()],
        vec!["の".to_string()],
        vec!["村長".to_string(), "村鳥".to_string(), "村庁".to_string()],
    ];
    for ctx in ["", "きょうは", &"あ".repeat(64)] {
        let out = refiner
            .refine(ctx, &surfaces, &candidates)
            .expect("refine should succeed");
        assert_eq!(out.err_probs.len(), surfaces.len());
        assert_eq!(out.cand_logits.len(), surfaces.len());
        assert!(out.err_probs.iter().all(|&p| p > 0.0 && p < 1.0));
        assert!(out
            .cand_logits
            .iter()
            .all(|row| row.len() == refiner.max_candidates()
                && row.iter().all(|v| v.is_finite())));
    }

    let out = refiner
        .refine("", &surfaces, &candidates)
        .expect("refine should succeed");
    assert!(
        out.err_probs[2] > out.err_probs[1] + 0.2,
        "erroneous content word p_err={} should exceed particle p_err={}",
        out.err_probs[2],
        out.err_probs[1]
    );

    // メモリからのロード（Android の `mmap` 経路）でも同じように推論できる。
    let bytes = std::fs::read(&refiner_path).unwrap();
    if let Some(memory) = SurfaceRefiner::from_bytes(&bytes, &refiner_path, None, Some(1))
        .expect("refiner should load from memory")
    {
        let out = memory.refine("", &surfaces, &candidates).expect("refine");
        assert_eq!(out.err_probs.len(), surfaces.len());
    }
}
