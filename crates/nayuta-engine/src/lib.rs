//! # nayuta-engine
//!
//! Nayuta の v2 Hybrid 変換エンジン（`docs/rust-unification.md` §5.1）。
//!
//! パイプライン:
//!
//! 1. Stage 1 デコーダ [`nayuta_decoder`]（`dict/nayuta_v2_p6.nv2b` を `mmap`）。
//!    確定済み左文脈は `encode_left_context` で `.nv2b` の表層テーブルから逆引きする。
//! 2. [`BoundaryKatakanaModel`]（`model/boundary_katakana.onnx`）で境界・カタカナ確率を予測。
//! 3. Stage 1 の n-best（最大 4 本）を取り、カスケード条件を満たしたときだけ
//!    [`SurfaceRefiner`] の Phase C 経路比較を走らせる。
//! 4. 文節候補は [品詞付きユーザー辞書](UserDictionary) → 英語 → Stage 1 候補 → 括弧の別表記 →
//!    カタカナ → 複合数詞 → ひらがな読み、の順に組み立て、末尾の予約枠を必ず確保する。
//! 5. 手動選択は [`ChoiceLearner`]（`choice_learner.json`）へ記録し、次回の候補順へ
//!    有界ボーナスとして反映する。
//!
//! 旧 v1 の `lexicon.ndict` / `bigram.bin` / `scorer.onnx` は読み込まない。 ONNX 依存は
//! すべて任意で、モデルが無ければ Stage 1 単体で動く。

#![deny(missing_debug_implementations)]

mod asset_fd;
mod assets;
mod bert;
pub mod brackets;
mod engine;
mod english;
mod english_words;
pub mod error;
pub mod lattice;
pub mod numeral;
pub mod refiner_data;
mod unigram_vocab;
mod user_dict;
mod vocab;

pub use asset_fd::{EngineAssetFd, EngineAssetOverrides};
pub use assets::{
    find_bundle, resolve_assets_dir, resolve_data_dir, ASSETS_ENV, BUNDLE_NAMES, DATA_ENV,
};
pub use bert::{
    collate_refiner_batch, encode_chars, encode_refiner_input, encode_refiner_input_full,
    encode_refiner_input_with_vocab, onnx_runtime_library_path, parse_vocab,
    set_ort_dylib_path_override, BoundaryKatakanaModel, BoundaryPrediction, ChoiceEntry,
    ChoiceLearner, ChoiceLearnerState, CollatedRefinerBatch, EncodedRefinerInput,
    RefinerInputOptions, RefinerOutput, RefinerPathRequest, RefinerVocab, SurfaceRefiner,
    BONUS_MAX, BONUS_PER_CHOICE, BOUNDARY_ASSET, DEFAULT_INTRA_THREADS, DEFAULT_PAD_ID,
    DEFAULT_UNK_ID, MAX_ENTRIES, STATE_KIND, STATE_VERSION, VOCAB_TYPE_CHAR, VOCAB_TYPE_SUBWORD,
};
pub use engine::{open_engine, Converter, EngineConfig, NayutaEngine, Segment};
pub use english::EnglishLexicon;
pub use english_words::EnglishWordList;
pub use error::{EngineError, Result};
pub use refiner_data::{
    gold_joined_surface, gold_word_map, path_sample, span_record, span_sample, span_scores,
    PathCandidates, PathSample, SpanCandidates, SpanRecord, SpanSample,
};
pub use lattice::{
    build_segment_candidates, evaluate_segment_ambiguity, fuse_path_score, hira2kata,
    initial_segment_index, log_sigmoid, next_segment_index, normalize_reading,
    normalize_reading_with_map, AmbiguityMode, Arc, ArcCandidate, SegmentCandidateInput,
    AMBIGUOUS_ERR_PROB, AMBIGUITY_COST_MARGIN, CANDIDATES_FOR_READING, CANDIDATES_PER_SPAN,
    CASCADE_MARGIN, MAX_CANDIDATES, MAX_PATHS, MAX_SUGGESTIONS, PATH_COST_DIV, RESERVED_TAIL_SLOTS,
};
pub use unigram_vocab::UnigramVocab;
pub use user_dict::UserDictionary;
pub use vocab::CharVocab;

/// 品詞付きユーザー辞書の型（`nayuta-proto` を直接依存させないための再エクスポート）。
pub use nayuta_proto::{UserDictEntry, UserPos};

/// IME の候補ウィンドウに出す文節候補の上限（旧 v1 の `BERT_MAX_CANDIDATES` 互換）。
pub const BERT_MAX_CANDIDATES: usize = lattice::MAX_CANDIDATES;

/// クレートバージョン（CLI が表示する）。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
