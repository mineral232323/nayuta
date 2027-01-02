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
//! 5. 確定時の訂正・未知語採用は [`SemanticLearner`]（`semantic_learner.json`）へ記録し、
//!    [`DecodeOverlay`] 経由で Stage 1 の意味ベクトルと基礎コストへ直接反映する。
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
mod unigram_vocab;
mod user_dict;
mod verify;
mod vocab;

pub use verify::{
    VERIFY_SWAP_COST_ALPHA, VERIFY_SWAP_MAX_CANDS, VERIFY_SWAP_MIN_ERR_PROB,
    VERIFY_SWAP_THRESHOLD,
};

pub use asset_fd::{EngineAssetFd, EngineAssetOverrides};
pub use assets::{
    find_bundle, resolve_assets_dir, resolve_data_dir, ASSETS_ENV, BUNDLE_NAMES, DATA_ENV,
};
pub use bert::{
    collate_refiner_batch, encode_chars, encode_refiner_input, encode_refiner_input_full,
    encode_refiner_input_with_vocab, onnx_runtime_library_path, parse_vocab,
    set_ort_dylib_path_override, BoundaryKatakanaModel, BoundaryPrediction, Correction,
    LearnedWord, SemanticEntry, SemanticLearner, SemanticLearnerState, CollatedRefinerBatch,
    EncodedRefinerInput, RefinerInputOptions, RefinerOutput, RefinerPathRequest, RefinerVocab,
    SurfaceRefiner, BOUNDARY_ASSET, DEFAULT_INTRA_THREADS, DEFAULT_PAD_ID, DEFAULT_UNK_ID,
    MAX_ENTRIES, STATE_KIND, STATE_VERSION, VOCAB_TYPE_CHAR, VOCAB_TYPE_SUBWORD,
};
pub use engine::{open_engine, Converter, EngineConfig, NayutaEngine, Segment};
/// Stage 1 デコーダのヒント型（`nayuta-session` が直接使えるように再エクスポート）。
pub use nayuta_decoder::decoder::{DecodeHints, PinnedSpan, SoftReadingAlt};
pub use english::EnglishLexicon;
pub use english_words::EnglishWordList;
pub use error::{EngineError, Result};
pub use lattice::{
    build_segment_candidates, evaluate_segment_ambiguity, fuse_path_score, hira2kata,
    initial_segment_index, log_sigmoid, next_segment_index, AmbiguityMode, Arc, ArcCandidate,
    SegmentCandidateInput, AMBIGUOUS_ERR_PROB, AMBIGUITY_COST_MARGIN, CANDIDATES_FOR_READING,
    CANDIDATES_PER_SPAN, CASCADE_MARGIN, MAX_CANDIDATES, MAX_PATHS, MAX_SUGGESTIONS,
    PATH_COST_DIV, RESERVED_TAIL_SLOTS, SEGMENT_MENU_CANDIDATES,
};
pub use unigram_vocab::UnigramVocab;
pub use user_dict::UserDictionary;
pub use vocab::CharVocab;

/// 品詞付きユーザー辞書の型（`nayuta-proto` を直接依存させないための再エクスポート）。
pub use nayuta_proto::{UserDictEntry, UserPos};

/// Refiner の候補窓（`k`）と確定時の学習窓になる文節候補数（旧 v1 の
/// `BERT_MAX_CANDIDATES` 互換）。
///
/// 候補一覧の表示上限は [`SEGMENT_MENU_CANDIDATES`]。この定数は表示の上限ではなく、
/// 候補列の先頭この件数がモデルの見る窓だという意味を持つ。
pub const BERT_MAX_CANDIDATES: usize = lattice::MAX_CANDIDATES;

/// クレートバージョン（CLI が表示する）。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
