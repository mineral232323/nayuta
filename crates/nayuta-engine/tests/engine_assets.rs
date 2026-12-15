//! End-to-end checks against the real Nayuta assets.
//!
//! These run only when the repository `assets/` symlink (or `NAYUTA_ASSETS_DIR`) is present;
//! otherwise they are skipped so the suite still passes on a bare checkout.

use std::path::PathBuf;

use nayuta_engine::{
    CharVocab, Converter, EngineConfig, NayutaEngine, SurfaceRefiner, UnigramVocab,
    VOCAB_TYPE_SUBWORD,
};

fn assets_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("NAYUTA_ASSETS_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    for relative in ["assets", "../assets", "../../assets"] {
        candidates.push(PathBuf::from(relative));
    }
    candidates
        .into_iter()
        .find(|dir| dir.join("dict/lexicon.ndict").is_file())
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
    .expect("engine opens with real assets");
    Some((engine, data))
}

#[test]
fn converts_known_readings_with_the_scorer() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    assert!(engine.has_scorer(), "scorer.onnx should load");

    let converted = engine.convert("きょうはいいてんき", "");
    assert_eq!(converted.first().map(String::as_str), Some("今日はいい天気"));

    let converted = engine.convert("にほんごのへんかん", "");
    assert_eq!(converted.first().map(String::as_str), Some("日本語の変換"));

    // Katakana loanword: the english lexicon provides the latin surface.
    let converted = engine.convert("あんどろいど", "");
    assert_eq!(converted.first().map(String::as_str), Some("アンドロイド"));
    assert!(engine
        .candidates_for("あんどろいど")
        .contains(&"Android".to_string()));
}

#[test]
fn long_readings_stay_scorable_with_the_real_model() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    // Longer than the scorer's 48-character window: the tail spans must be left unscored
    // (WORST_LOGPROB fallback) rather than being sent to ONNX with out-of-range positions.
    // "きょうはいいてんき" is 9 characters.
    let reading = "きょうはいいてんき".repeat(4);
    assert_eq!(reading.chars().count(), 36);
    let longer = "きょうはいいてんき".repeat(5);
    assert_eq!(longer.chars().count(), 45);

    for candidate in [reading, longer] {
        let converted = engine.convert(&candidate, "");
        assert!(!converted.is_empty(), "no candidates for {candidate}");
        assert!(!converted[0].is_empty());
    }

    // 63 characters: spans past the window are dropped from the scoring request.
    let longest = "きょうはいいてんき".repeat(7);
    assert!(longest.chars().count() > 48);
    let converted = engine.convert(&longest, "");
    assert!(!converted.is_empty());
    let segments = engine.segments(&longest, "");
    assert!(!segments.is_empty());
    assert_eq!(
        segments.last().unwrap().end,
        longest.chars().count(),
        "segments must still cover the whole reading"
    );
}

#[test]
fn segments_and_candidates_are_consistent() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    let segments = engine.segments("きょうはいいてんき", "");
    assert!(!segments.is_empty());
    assert_eq!(segments[0].candidates[0], "今日");
    let joined: String = segments.iter().map(|s| s.candidates[0].clone()).collect();
    assert_eq!(joined, "今日はいい天気");
    for segment in &segments {
        assert!(segment.start < segment.end);
    }

    let candidates = engine.candidates_for("きょう");
    assert_eq!(candidates.first().map(String::as_str), Some("今日"));
    assert!(candidates.len() > 1);
}

#[test]
fn user_dictionary_and_online_learning_round_trip() {
    let Some((engine, data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };

    // User dictionary: registered surfaces win immediately.
    assert!(engine.add_user_entry("あんどろいど", "アンドロイドOS").unwrap());
    assert_eq!(
        engine.convert("あんどろいど", "").first().map(String::as_str),
        Some("アンドロイドOS")
    );
    assert_eq!(engine.user_dict_len(), 1);

    // Online learning: one confirmed candidate updates and persists the weights when the scorer
    // exports the online-learning tensors (`w`/`extra`/`phi`). Logits-only models safely no-op.
    let candidates = vec!["今日".to_string(), "京".to_string()];
    assert_eq!(engine.online_update_count(), 0);
    engine.learn("", "きょう", &candidates, 0);
    if engine.supports_online_learning() {
        assert_eq!(engine.online_update_count(), 1);

        let state = data.path().join("online_learner.json");
        assert!(state.is_file(), "online learner state should be persisted");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&state).unwrap()).unwrap();
        assert_eq!(json["type"], "nayuta-online-learner");
        assert_eq!(json["version"], 1);
        assert_eq!(json["hidden"], 384);
        assert_eq!(json["updateCount"], 1);
        let weights = json["w"].as_array().unwrap();
        assert_eq!(weights.len(), 384);
        assert!(weights.iter().any(|w| w.as_f64().unwrap() != 0.0));

        // A fresh engine on the same data directory sees the update.
        let reopened = NayutaEngine::open(EngineConfig {
            assets_dir: Some(engine.assets_dir().to_path_buf()),
            data_dir: Some(data.path().to_path_buf()),
            online_learning_enabled: Some(true),
            ..EngineConfig::default()
        })
        .unwrap();
        assert_eq!(reopened.online_update_count(), 1);
        assert_eq!(reopened.user_dict_len(), 1);
    } else {
        assert_eq!(engine.online_update_count(), 0);
    }
}

#[test]
fn refiner_and_numerals_work_with_real_assets() {
    let Some((engine, _data)) = engine() else {
        eprintln!("skipping: assets not available");
        return;
    };
    if engine.assets_dir().join("model/surface_refiner.onnx").is_file() {
        assert!(
            engine.has_refiner(),
            "surface_refiner.onnx is present and should load"
        );
    }
    let year = engine.convert("せんきゅうひゃくきゅうじゅういちねん", "");
    assert!(
        year.iter().any(|s| s == "1991年"),
        "expected 1991年 in {year:?}"
    );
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
    let vocab = CharVocab::open(assets.join("model/vocab.txt")).expect("vocab.txt should load");
    let refiner = SurfaceRefiner::load(&refiner_path, vocab, Some(1))
        .expect("refiner load should succeed")
        .expect("refiner should be Some");

    if assets.join("model/unigram_vocab.tsv").is_file() {
        assert_eq!(refiner.vocab_type(), VOCAB_TYPE_SUBWORD);
    }

    let surfaces = vec![
        "民意".to_string(),
        "の".to_string(),
        "村長".to_string(),
    ];
    let candidates = vec![
        vec!["民意".to_string()],
        vec!["の".to_string()],
        vec![
            "村長".to_string(),
            "村鳥".to_string(),
            "村庁".to_string(),
        ],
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
            .all(|row| row.len() == refiner.max_candidates() && row.iter().all(|v| v.is_finite())));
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
    assert!(out.err_probs[2] >= 0.25);
    assert!(out.err_probs[1] < 0.25);
}
