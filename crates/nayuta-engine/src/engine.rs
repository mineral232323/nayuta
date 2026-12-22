//! v2 Hybrid エンジンのファサード。
//!
//! パイプライン（`docs/rust-unification.md` §5.1）:
//!
//! 1. 左文脈エンコード（`nayuta_decoder::NayutaEngine::encode_left_context`）
//! 2. 境界・カタカナ予測（[`BoundaryKatakanaModel`]、モデル未配置なら省略）
//! 3. Stage 1 デコード（`decode_with_katakana_nbest`、[`MAX_PATHS`] 本）
//! 4. カスケード判定（上位 2 本のスコア差 < [`CASCADE_MARGIN`]、または右文脈あり）
//! 5. Stage 2 Phase C（[`SurfaceRefiner`] の経路比較。[`PATH_COST_DIV`] で
//!    Stage 1 のスコア差を Refiner のコスト尺度へ写す）
//! 6. スパン差し替え（勝者の各文節を `p_err` と `cand_logits` で局所編集。[`SPAN_COST_DIV`]）
//! 7. 候補組み立て（`convert` は文全体、`segments` は文節ごとに予約枠を確保）
//!
//! 旧 v1 の `lexicon.ndict` / `bigram.bin` / `scorer.onnx` は読まない。 すべての ONNX
//! 依存は任意で、モデルが無ければ Stage 1 単体（＋コスト差による曖昧語判定）で動く。

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, RwLock};

use nayuta_decoder::bundle::Bundle;
use nayuta_decoder::decoder::{DecodeOutput, DecoderParams, NayutaEngine as Stage1Engine};
use nayuta_proto::{UserDictEntry, UserPos};

use crate::asset_fd::{map_asset, EngineAssetFd, EngineAssetOverrides};
use crate::assets::{find_bundle, resolve_assets_dir, resolve_data_dir, BUNDLE_NAMES};
use crate::bert::{
    set_ort_dylib_path_override, BoundaryKatakanaModel, ChoiceLearner, RefinerOutput,
    RefinerPathRequest, SurfaceRefiner, DEFAULT_INTRA_THREADS,
};
use crate::english::EnglishLexicon;
use crate::english_words::EnglishWordList;
use crate::error::{EngineError, Result};
use crate::refiner_data::{PathCandidates as RefinerPathCandidates, SpanCandidates as RefinerSpanCandidates};
use crate::lattice::{
    build_segment_candidates, choose_span_replacement, evaluate_segment_ambiguity,
    fuse_path_score, hira2kata, normalize_reading, normalize_reading_with_map, AmbiguityMode, Arc,
    ArcCandidate, SegmentCandidateInput, CANDIDATES_FOR_READING, CANDIDATES_PER_SPAN,
    CASCADE_MARGIN, MAX_CANDIDATES, MAX_PATHS, MAX_SUGGESTIONS, PATH_COST_DIV, SPAN_COST_DIV,
    SPAN_TAU_ERR, SPAN_TAU_MARGIN,
};
use crate::user_dict::UserDictionary;
use crate::vocab::CharVocab;

/// 旧版が自動学習した同音異義語を 1 回だけ掃除するためのフラグ。
const USER_DICT_PRUNED_V1: &str = "pruned_auto_homophones_v1";

/// 1 文節に返す候補の上限（`BERT_MAX_CANDIDATES` 互換）。
const SEGMENT_CANDIDATES: usize = MAX_CANDIDATES;

/// 変換結果の 1 文節。
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// 読み上の開始位置（文字）。
    pub start: usize,
    /// 読み上の終了位置（文字、排他）。
    pub end: usize,
    /// 候補表記。0 番は必ず採用表記。
    pub candidates: Vec<String>,
    /// 誤変換の疑いがあるか。
    pub ambiguous: bool,
    /// 曖昧度（大きいほど不確か）。
    pub ambiguity_score: f32,
}

/// デーモンと CLI が使う変換エンジンの契約。
pub trait Converter: Send + Sync {
    /// 読み全体の変換候補（0 番が最有力）。
    fn convert(&self, reading: &str, context: &str) -> Vec<String>;
    /// 文節ごとの候補。
    fn segments(&self, reading: &str, context: &str) -> Vec<Segment>;
    /// 読み 1 語分の候補。
    fn candidates_for(&self, reading: &str) -> Vec<String>;
    /// 確定結果を学習する。
    fn learn(&self, context: &str, reading: &str, candidates: &[String], chosen: usize);

    /// カーソル後ろの確定済みテキストも見る変換（Phase B/C 右文脈）。
    ///
    /// 右文脈に対応しない実装は [`Converter::convert`] へ委譲する。
    fn convert_with_right_context(
        &self,
        reading: &str,
        context: &str,
        _right_context: &str,
    ) -> Vec<String> {
        self.convert(reading, context)
    }

    /// カーソル後ろの確定済みテキストも見る文節変換。
    fn segments_with_right_context(
        &self,
        reading: &str,
        context: &str,
        _right_context: &str,
    ) -> Vec<Segment> {
        self.segments(reading, context)
    }

    /// 手動選択した `(reading, surface)` をユーザー辞書へ自動登録してよいか。
    ///
    /// 既知の一般語を固定すると文脈判断が凍結するため、未知語・固有名詞だけを対象にする。
    fn should_auto_learn_user_word(&self, _reading: &str, _surface: &str) -> bool {
        true
    }

    /// ASCII 英単語の正規表記を引く。
    fn english_word(&self, _word: &str) -> Option<String> {
        None
    }

    /// `prefix` で始まる英単語があるか（大小文字を無視）。
    fn has_english_prefix(&self, _prefix: &str) -> bool {
        false
    }

    /// 手動選択した `(reading, surface)` をユーザー辞書で先頭へ寄せる。
    fn remember_user_entry(&self, _reading: &str, _surface: &str) {}

    /// 英字入力の予測候補（前方一致 + 距離 1 スペル補完）。
    ///
    /// 既定実装は候補なし。 パスワード欄などでは呼び出し側が呼ばない。
    fn suggest_english_words(&self, _prefix: &str, _limit: usize) -> Vec<String> {
        Vec::new()
    }

    /// 英単語予測候補の採用を記録する。
    fn record_accepted_english(&self, _word: &str) {}
}

/// [`NayutaEngine`] の設定。
#[derive(Clone, Debug, Default)]
pub struct EngineConfig {
    /// アセットディレクトリ（`dict/`, `model/`）の明示指定。
    pub assets_dir: Option<PathBuf>,
    /// データディレクトリ（`user_dict.tsv`, `choice_learner.json`）の明示指定。
    pub data_dir: Option<PathBuf>,
    /// `dict/english.tsv` を読むか（既定は有効）。
    pub english_enabled: Option<bool>,
    /// `model/surface_refiner.onnx` を読むか（既定は有効）。
    pub surface_refiner_enabled: Option<bool>,
    /// 確定履歴学習を有効にするか（既定は無効）。
    pub online_learning_enabled: Option<bool>,
    /// ONNX セッションあたりの intra-op スレッド数。
    pub intra_threads: Option<usize>,
    /// APK 内アセットの差し替え（Android の `AssetManager.openFd()` / メモリ渡し）。
    ///
    /// `None` または全フィールド `None` なら、従来どおり `assets_dir` 配下の
    /// ファイルを読む（Desktop はこのフィールドを設定しない）。
    pub assets_override: Option<EngineAssetOverrides>,
    /// ONNX Runtime の動的ライブラリの明示パス。
    ///
    /// Android は `nativeLibraryDir/libonnxruntime.so` を渡す。 プロセス内で最初の
    /// 指定だけが有効（[`set_ort_dylib_path_override`] は `OnceLock`）。
    pub ort_dylib_path: Option<PathBuf>,
}

impl EngineConfig {
    /// アセットディレクトリだけを指定した設定。
    pub fn with_assets(dir: impl Into<PathBuf>) -> Self {
        EngineConfig {
            assets_dir: Some(dir.into()),
            ..EngineConfig::default()
        }
    }

    /// アセットとデータディレクトリを指定した設定。
    pub fn with_paths(assets: impl Into<PathBuf>, data: impl Into<PathBuf>) -> Self {
        EngineConfig {
            assets_dir: Some(assets.into()),
            data_dir: Some(data.into()),
            ..EngineConfig::default()
        }
    }
}

/// 環境変数の正整数上書き。
fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
}

/// 環境変数の真偽文字列を解釈する（空文字は `default`、`0`/`0.0`/`off`/`false`/`no` は偽、それ以外は真）。
fn parse_env_flag(raw: &str, default: bool) -> bool {
    let value = raw.trim().to_ascii_lowercase();
    if value.is_empty() {
        return default;
    }
    if matches!(value.as_str(), "0" | "off" | "false" | "no") {
        return false;
    }
    if let Ok(num) = value.parse::<f64>() {
        if num.is_finite() {
            return num != 0.0;
        }
    }
    true
}

/// 環境変数の真偽上書き（`0`/`0.0`/`off`/`false`/`no` は偽、空文字は既定値）。
fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(value) => parse_env_flag(&value, default),
        Err(_) => default,
    }
}

/// 環境変数の浮動小数点上書き（解釈できない値は無視）。
fn env_f32(name: &str) -> Option<f32> {
    env_f64(name).map(|value| value as f32)
}

/// 環境変数の浮動小数点上書き（解釈できない値は無視）。
fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite())
}

/// スパン差し替え（Phase C の勝者に対する局所編集）の動作点。
///
/// 既定値は [`crate::lattice`] の校正済み定数で、環境変数（`NAYUTA_SPAN_*`）で
/// 上書きできる。校正は dev セットで行い、凍結セットの数値に合わせて調整しないこと
/// （`docs/v2-longtail-improvement.md` §3・§10）。
///
/// **既定は無効**。dev セット（`data/eval/sns2000` で +6.8 pt など）では効くが、凍結セットでは
/// `bench500` +2 件 / `standard` +1 件 / `holdout-2026-12` −3 件と有意な改善にならない。
/// `surface_refiner.onnx` が v1 粒度のままなので、`cand_logits` が文節境界のずれで
/// 信用できない候補を押し上げる（§2・§5.3）。**Refiner を v2 分割粒度で再学習したあとに
/// `NAYUTA_SPAN_REPLACE=1` で有効化する**前提の実装として置いている。
#[derive(Clone, Copy, Debug)]
struct SpanReplaceParams {
    /// 差し替え自体を行うか（`NAYUTA_SPAN_REPLACE=1` で有効）。
    enabled: bool,
    /// 差し替えを検討する `p_err` の下限（`NAYUTA_SPAN_TAU_ERR`）。
    tau_err: f32,
    /// 差し替えに要求する融合スコア差（`NAYUTA_SPAN_TAU_MARGIN`）。
    tau_margin: f32,
    /// 候補コストを融合スコアへ写す除数（`NAYUTA_SPAN_COST_DIV`）。
    cost_div: f64,
    /// `gamma_cand` の上書き（`NAYUTA_SPAN_GAMMA`、既定はモデルの metadata）。
    gamma_cand: Option<f32>,
}

impl Default for SpanReplaceParams {
    fn default() -> Self {
        SpanReplaceParams {
            enabled: false,
            tau_err: SPAN_TAU_ERR,
            tau_margin: SPAN_TAU_MARGIN,
            cost_div: SPAN_COST_DIV,
            gamma_cand: None,
        }
    }
}

impl SpanReplaceParams {
    /// 既定値に環境変数の上書きを重ねる。
    fn from_env() -> Self {
        let defaults = SpanReplaceParams::default();
        SpanReplaceParams {
            enabled: env_flag("NAYUTA_SPAN_REPLACE", defaults.enabled),
            tau_err: env_f32("NAYUTA_SPAN_TAU_ERR").unwrap_or(defaults.tau_err),
            tau_margin: env_f32("NAYUTA_SPAN_TAU_MARGIN").unwrap_or(defaults.tau_margin),
            cost_div: env_f64("NAYUTA_SPAN_COST_DIV").unwrap_or(defaults.cost_div),
            gamma_cand: env_f32("NAYUTA_SPAN_GAMMA"),
        }
    }
}

/// Stage 2 の発火状況。曖昧語判定の分岐に使う。
enum Stage2State {
    /// `surface_refiner.onnx` 未配置・無効。
    Unavailable,
    /// 有効だがカスケードで省略した（Stage 1 が十分に自信あり）。
    Cascaded,
    /// 発火した。文節ごとの誤変換確率。
    Refined(Vec<f32>),
}

/// 変換パイプラインの出力。
struct HybridResult {
    /// 並べ替え済みの経路（0 番が採用）。
    paths: Vec<DecodeOutput>,
    stage2: Stage2State,
}

impl HybridResult {
    fn empty() -> Self {
        HybridResult {
            paths: Vec::new(),
            stage2: Stage2State::Unavailable,
        }
    }
}

/// 1 経路分の Stage 2 入力。
struct AlignedPath {
    /// `paths` 上の添字。
    index: usize,
    arcs: Vec<Arc>,
    candidates: Vec<Vec<ArcCandidate>>,
    request: RefinerPathRequest,
}

/// Nayuta の変換エンジン（v2 Hybrid）。
pub struct NayutaEngine {
    stage1: Stage1Engine,
    decoder_params: DecoderParams,
    boundary: Option<BoundaryKatakanaModel>,
    refiner: Option<SurfaceRefiner>,
    refiner_runtime_enabled: AtomicBool,
    english: Option<EnglishLexicon>,
    english_runtime_enabled: AtomicBool,
    english_words: RwLock<EnglishWordList>,
    user_dict: Mutex<UserDictionary>,
    user_dict_prefer_top: AtomicBool,
    learner: Mutex<ChoiceLearner>,
    online_learning_runtime_enabled: AtomicBool,
    span_replace: SpanReplaceParams,
    assets_dir: PathBuf,
    data_dir: PathBuf,
    bundle_path: PathBuf,
}

impl fmt::Debug for NayutaEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NayutaEngine")
            .field("assets_dir", &self.assets_dir)
            .field("data_dir", &self.data_dir)
            .field("bundle", &self.bundle_path)
            .field("has_boundary_model", &self.has_boundary_model())
            .field("has_refiner", &self.has_refiner())
            .finish()
    }
}

impl NayutaEngine {
    /// `config` からエンジンを開く（アセット・データディレクトリ未指定なら自動探索）。
    pub fn open(config: EngineConfig) -> Result<Self> {
        let overrides = config.assets_override.clone().unwrap_or_default();
        // ONNX Runtime の探索より先に明示パスを効かせる（`OnceLock` なので最初の 1 回だけ）。
        if let Some(path) = config.ort_dylib_path.as_deref() {
            if !set_ort_dylib_path_override(path) {
                tracing::debug!(
                    "ONNX Runtime path override ignored (already set): {}",
                    path.display()
                );
            }
        }

        // APK のバンドルを fd で渡された場合、`assets_dir` には `dict/*.nv2b` が無い
        // （APK の中にある）のでディレクトリの検証は行わない。
        let assets_dir = match overrides.bundle_fd {
            Some(_) => config.assets_dir.clone().unwrap_or_default(),
            None => resolve_assets_dir(config.assets_dir.as_deref())?,
        };
        let data_dir = resolve_data_dir(config.data_dir.as_deref());

        let bundle_path = match overrides.bundle_fd {
            // 表示用のラベル。実体は fd の指す APK 内アセット。
            Some(_) => assets_dir.join("dict").join(BUNDLE_NAMES[0]),
            None => find_bundle(&assets_dir).ok_or_else(|| {
                EngineError::AssetMissing(assets_dir.join("dict").join(BUNDLE_NAMES[0]))
            })?,
        };
        let bundle = match overrides.bundle_fd {
            Some(spec) => open_bundle_fd(spec, &bundle_path)?,
            None => open_bundle(&bundle_path)?,
        };
        let (stage1, decoder_params) =
            Stage1Engine::from_bundle_with_profile(&bundle).map_err(|e| {
                EngineError::other(format!(
                    "failed to open stage-1 bundle {}: {e}",
                    bundle_path.display()
                ))
            })?;
        drop(bundle);
        tracing::info!("stage-1 bundle loaded: {}", bundle_path.display());

        let intra_threads = config
            .intra_threads
            .or_else(|| env_usize("NAYUTA_INTRA_THREADS"))
            .unwrap_or(DEFAULT_INTRA_THREADS)
            .max(1);

        let boundary = if env_flag("NAYUTA_BOUNDARY", true) {
            let loaded = match overrides.boundary_fd {
                // APK 内アセットは `mmap` したスライスから直接セッションを作る。
                Some(spec) => map_asset(spec).and_then(|mapped| {
                    BoundaryKatakanaModel::from_bytes(&mapped, Some(intra_threads))
                }),
                None => BoundaryKatakanaModel::from_file(
                    assets_dir.join("model/boundary_katakana.onnx"),
                    Some(intra_threads),
                ),
            };
            match loaded {
                Ok(model) => model,
                Err(e) => {
                    tracing::warn!("boundary katakana model disabled after load error: {e}");
                    None
                }
            }
        } else {
            None
        };

        let refiner_enabled = config
            .surface_refiner_enabled
            .unwrap_or_else(|| env_flag("NAYUTA_SURFACE_REFINER", true));
        let refiner = if refiner_enabled {
            // 文字語彙（`vocab_type = "char"`）のモデルだけが `model/vocab.txt` を必要とする。
            let char_vocab = match overrides.char_vocab_bytes.as_deref() {
                Some(bytes) => {
                    CharVocab::from_bytes(bytes, assets_dir.join("model/vocab.txt")).ok()
                }
                None => CharVocab::open(assets_dir.join("model/vocab.txt")).ok(),
            };
            let loaded = match overrides.refiner_fd {
                Some(spec) => map_asset(spec).and_then(|mapped| {
                    SurfaceRefiner::from_bytes_with_unigram(
                        &mapped,
                        assets_dir.join("model/surface_refiner.onnx"),
                        overrides.unigram_vocab_bytes.as_deref(),
                        char_vocab,
                        Some(intra_threads),
                    )
                }),
                None => SurfaceRefiner::load(
                    assets_dir.join("model/surface_refiner.onnx"),
                    char_vocab,
                    Some(intra_threads),
                ),
            };
            match loaded {
                Ok(refiner) => refiner,
                Err(e) => {
                    tracing::warn!("surface refiner disabled after load error: {e}");
                    None
                }
            }
        } else {
            None
        };

        let english_enabled = config
            .english_enabled
            .unwrap_or_else(|| env_flag("NAYUTA_ENGLISH", true));
        let english = if english_enabled {
            let loaded = match overrides.english_lexicon_bytes.as_deref() {
                Some(bytes) => {
                    EnglishLexicon::from_bytes(bytes, assets_dir.join("dict/english.tsv"))
                }
                None => EnglishLexicon::open(assets_dir.join("dict/english.tsv")),
            };
            match loaded {
                Ok(lexicon) => {
                    tracing::info!("english lexicon loaded: {} entries", lexicon.len());
                    Some(lexicon)
                }
                Err(e) => {
                    tracing::warn!("english lexicon unavailable ({e}); disabled");
                    None
                }
            }
        } else {
            None
        };

        let online_learning = config
            .online_learning_enabled
            .unwrap_or_else(|| env_flag("NAYUTA_ONLINE_LEARNING", false));
        let learner = ChoiceLearner::load(data_dir.join("choice_learner.json"));

        let mut user_dict = UserDictionary::open(data_dir.join("user_dict.tsv"))?;
        // 旧版が自動学習した同音異義語を 1 回だけ掃除する。 ユーザーが本当に登録した
        // 未知語・固有名詞は残す。
        {
            let known = |reading: &str, surface: &str| {
                is_known_system_word(&stage1, english.as_ref(), reading, surface)
            };
            match user_dict.prune_once(USER_DICT_PRUNED_V1, known) {
                Ok(0) => {}
                Ok(removed) => tracing::info!(
                    "pruned {removed} auto-learned system words from the user dictionary"
                ),
                Err(e) => tracing::warn!("failed to prune the user dictionary: {e}"),
            }
        }

        let user_en_words = data_dir.join("en_words.txt");
        let english_words = EnglishWordList::build(english.as_ref(), Some(&user_en_words));
        tracing::info!("english word list loaded: {} words", english_words.len());

        Ok(NayutaEngine {
            stage1,
            decoder_params,
            boundary,
            refiner_runtime_enabled: AtomicBool::new(refiner.is_some()),
            refiner,
            english_runtime_enabled: AtomicBool::new(english.is_some()),
            english,
            english_words: RwLock::new(english_words),
            user_dict: Mutex::new(user_dict),
            user_dict_prefer_top: AtomicBool::new(true),
            learner: Mutex::new(learner),
            online_learning_runtime_enabled: AtomicBool::new(online_learning),
            span_replace: SpanReplaceParams::from_env(),
            assets_dir,
            data_dir,
            bundle_path,
        })
    }

    /// 使用中のアセットディレクトリ。
    pub fn assets_dir(&self) -> &Path {
        &self.assets_dir
    }

    /// 使用中のデータディレクトリ。
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// 読み込んだ Stage 1 バンドル。
    pub fn bundle_path(&self) -> &Path {
        &self.bundle_path
    }

    /// 旧 API 互換: スコアラ（境界モデルまたは Stage 2）が載っているか。
    pub fn has_scorer(&self) -> bool {
        self.has_boundary_model() || self.has_refiner()
    }

    /// `model/boundary_katakana.onnx` を読み込めたか。
    pub fn has_boundary_model(&self) -> bool {
        self.boundary.is_some()
    }

    /// `model/surface_refiner.onnx` を読み込めたか。
    pub fn has_refiner(&self) -> bool {
        self.refiner.is_some()
    }

    /// `dict/english.tsv` の候補を変換中に出すか切り替える。
    pub fn set_english_enabled(&self, enabled: bool) {
        self.english_runtime_enabled
            .store(enabled, Ordering::Relaxed);
    }

    /// `dict/english.tsv` の候補が有効か。
    pub fn is_english_enabled(&self) -> bool {
        self.english.is_some() && self.english_runtime_enabled.load(Ordering::Relaxed)
    }

    /// Stage 2（`SurfaceRefiner`）の経路比較を切り替える。
    pub fn set_surface_refiner_enabled(&self, enabled: bool) {
        self.refiner_runtime_enabled
            .store(enabled, Ordering::Relaxed);
    }

    /// Stage 2 が有効か。
    pub fn is_surface_refiner_enabled(&self) -> bool {
        self.refiner.is_some() && self.refiner_runtime_enabled.load(Ordering::Relaxed)
    }

    /// 確定履歴学習を切り替える。
    pub fn set_online_learning_enabled(&self, enabled: bool) {
        self.online_learning_runtime_enabled
            .store(enabled, Ordering::Relaxed);
    }

    /// 確定履歴学習が有効か。
    pub fn is_online_learning_enabled(&self) -> bool {
        self.online_learning_runtime_enabled.load(Ordering::Relaxed)
    }

    /// 確定履歴学習が使えるか（[`ChoiceLearner`] は常に用意する）。
    pub fn supports_online_learning(&self) -> bool {
        true
    }

    /// 学習済みの確定回数。
    pub fn online_update_count(&self) -> u64 {
        self.lock_learner().update_count()
    }

    /// ユーザー辞書の登録数。
    pub fn user_dict_len(&self) -> usize {
        self.lock_user_dict().len()
    }

    /// 読みに対するユーザー辞書の表記。
    pub fn user_dict_entries(&self, reading: &str) -> Vec<String> {
        self.lock_user_dict().entries(reading)
    }

    /// 読みに対するユーザー辞書の登録内容（品詞込み）。
    pub fn user_dict_entries_with_pos(&self, reading: &str) -> Vec<UserDictEntry> {
        self.lock_user_dict().entries_with_pos(reading)
    }

    /// ユーザー辞書の「全語先頭優先」を切り替える。
    ///
    /// `true`（既定）は全登録語をコスト 0 で先頭に固定し、`false` は固有名詞系
    /// （固有名詞・人名・地名）だけを先頭固定して名詞・その他は文脈ランキングへ合流させる。
    pub fn set_user_dict_prefer_top(&self, prefer_top: bool) {
        self.user_dict_prefer_top
            .store(prefer_top, Ordering::Relaxed);
    }

    /// 「全語先頭優先」が有効か。
    pub fn is_user_dict_prefer_top(&self) -> bool {
        self.user_dict_prefer_top.load(Ordering::Relaxed)
    }

    /// 既定の品詞（名詞）でユーザー辞書へ追加し、永続化する。
    pub fn add_user_entry(&self, reading: &str, surface: &str) -> Result<bool> {
        self.add_user_entry_with_pos(reading, surface, UserPos::default())
    }

    /// 品詞を指定してユーザー辞書へ追加し、永続化する。
    pub fn add_user_entry_with_pos(
        &self,
        reading: &str,
        surface: &str,
        pos: UserPos,
    ) -> Result<bool> {
        // 変更と永続化を 1 つのロックで行い、デーモンの並行要求が割り込まないようにする。
        let mut dict = self.lock_user_dict();
        let changed = dict.add_with_pos(reading, surface, pos);
        if changed {
            dict.save()?;
        }
        Ok(changed)
    }

    /// 登録済みの語の品詞を変え、永続化する。
    pub fn set_user_entry_pos(&self, reading: &str, surface: &str, pos: UserPos) -> Result<bool> {
        let mut dict = self.lock_user_dict();
        let changed = dict.set_pos(reading, surface, pos);
        if changed {
            dict.save()?;
        }
        Ok(changed)
    }

    /// ユーザー辞書から削除し、永続化する。
    pub fn remove_user_entry(&self, reading: &str, surface: &str) -> Result<bool> {
        let mut dict = self.lock_user_dict();
        let changed = dict.remove(reading, surface);
        if changed {
            dict.save()?;
        }
        Ok(changed)
    }

    /// 全登録内容（読み順、`(reading, surface)`）。
    pub fn user_dict_all_entries(&self) -> Vec<(String, String)> {
        self.lock_user_dict().all_entries()
    }

    /// 全登録内容（読み順、品詞込み）。
    pub fn user_dict_all_entries_with_pos(&self) -> Vec<UserDictEntry> {
        self.lock_user_dict().all_entries_with_pos()
    }

    /// `読み\t表記[\t品詞]` 行を取り込む。
    pub fn import_user_dict_tsv(&self, tsv: &str) -> Result<usize> {
        let mut dict = self.lock_user_dict();
        let added = dict.import_tsv(tsv);
        if added > 0 {
            dict.save()?;
        }
        Ok(added)
    }

    /// ユーザー辞書を空にする。
    pub fn clear_user_dict(&self) -> Result<()> {
        let mut dict = self.lock_user_dict();
        dict.clear();
        dict.save()
    }

    /// `読み\t表記[\t品詞]\n` の TSV を書き出す。
    pub fn export_user_dict_tsv(&self) -> String {
        self.lock_user_dict().to_tsv()
    }

    /// 確定履歴学習をリセットし、空の状態を永続化する。
    pub fn reset_online_learning(&self) -> Result<()> {
        self.lock_learner().reset()
    }

    /// 確定履歴学習の JSON（`choice_learner.json` と同じ形式）。
    pub fn export_online_learning_json(&self) -> Result<String> {
        Ok(self.lock_learner().export_json())
    }

    /// 確定履歴学習の JSON を取り込み、永続化して新しい確定回数を返す。
    ///
    /// 旧 `nayuta-online-learner` 形式（`scorer.onnx` の `phi` 依存）は取り込めないため、
    /// その場合はエラーを返す（現在の状態は変わらない）。
    pub fn import_online_learning_json(&self, json: &str) -> Result<u64> {
        let mut learner = self.lock_learner();
        if !learner.import_json(json) {
            return Err(EngineError::other(
                "invalid choice learner JSON (expected type `nayuta-choice-learner`)",
            ));
        }
        let count = learner.update_count();
        learner.save()?;
        Ok(count)
    }

    /// 英単語辞書の語数。
    pub fn english_word_count(&self) -> usize {
        self.read_english_words().len()
    }

    /// `<data_dir>/en_words.txt` を読む（未作成なら空文字）。
    pub fn read_user_english_words(&self) -> Result<String> {
        let path = self.data_dir.join("en_words.txt");
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
            Err(e) => Err(EngineError::Io { path, source: e }),
        }
    }

    /// `<data_dir>/en_words.txt` を原子的に保存し、語彙を読み直す。
    pub fn write_user_english_words(&self, content: &str) -> Result<()> {
        let path = self.data_dir.join("en_words.txt");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| EngineError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let tmp = self
            .data_dir
            .join(format!("en_words.txt.tmp.{}", std::process::id()));
        std::fs::write(&tmp, content).map_err(|source| EngineError::Io {
            path: tmp.clone(),
            source,
        })?;
        std::fs::rename(&tmp, &path).map_err(|source| EngineError::Io {
            path: path.clone(),
            source,
        })?;
        let rebuilt = EnglishWordList::build(self.english.as_ref(), Some(&path));
        *self
            .english_words
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = rebuilt;
        Ok(())
    }

    fn lock_user_dict(&self) -> MutexGuard<'_, UserDictionary> {
        self.user_dict
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lock_learner(&self) -> MutexGuard<'_, ChoiceLearner> {
        self.learner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn read_english_words(&self) -> std::sync::RwLockReadGuard<'_, EnglishWordList> {
        self.english_words
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Stage 1 から 1 語分の候補を引く（コスト昇順）。
    fn stage1_candidates(&self, span: &str, limit: usize) -> Vec<ArcCandidate> {
        if span.is_empty() || limit == 0 {
            return Vec::new();
        }
        self.stage1
            .candidates_for(span, limit)
            .into_iter()
            .map(|(surface, cost)| ArcCandidate::new(surface, cost))
            .collect()
    }

    /// Refiner 用の文節候補列（採用表記 → Stage 1 候補 → カタカナ → 数詞 → 読み）。
    ///
    /// Android `V2HybridConverter.spanCandidates` と同じ構成で、Stage 2 の
    /// `cand_logits` と位置が対応するようにする。 コストは採用表記（`chosen_cost`）を
    /// 基準にした相対値として使うので、合成候補（カタカナ・数詞・読み）にも
    /// 同じ基準コストを与えて「0 円だから最有力」に見えないようにする。
    fn refiner_span_candidates(
        &self,
        span: &str,
        chosen: &str,
        chosen_cost: i32,
        limit: usize,
    ) -> Vec<ArcCandidate> {
        let limit = limit.max(1);
        let mut out: Vec<ArcCandidate> = Vec::with_capacity(limit);
        let mut seen: Vec<String> = Vec::with_capacity(limit);
        let mut push = |surface: &str, cost: i32, out: &mut Vec<ArcCandidate>| {
            if surface.is_empty() || seen.iter().any(|s| s == surface) {
                return;
            }
            seen.push(surface.to_string());
            out.push(ArcCandidate::new(surface, cost));
        };
        push(chosen, chosen_cost, &mut out);
        for candidate in self.stage1_candidates(span, CANDIDATES_PER_SPAN.max(limit)) {
            push(&candidate.surface, candidate.cost, &mut out);
        }
        if !span.is_empty() {
            push(&hira2kata(span), chosen_cost, &mut out);
            if let Some(numeral) = crate::numeral::parse_compound(span) {
                push(&numeral, chosen_cost, &mut out);
            }
            push(span, chosen_cost, &mut out);
        }
        out.truncate(limit);
        out
    }

    /// Stage 1 の n-best 経路（境界・カタカナ予測込み）。
    fn stage1_nbest(&self, reading: &str, context: &str, max_paths: usize) -> Vec<DecodeOutput> {
        let left = self.stage1.encode_left_context(context);
        let prediction = self.boundary.as_ref().and_then(|model| {
            match model.predict(reading) {
                Ok(prediction) => Some(prediction),
                Err(e) => {
                    tracing::warn!("boundary/katakana prediction failed ({e}); Stage 1 only");
                    None
                }
            }
        });
        let (boundaries, katakana) = match prediction {
            Some(prediction) => (
                prediction.boundary,
                prediction.katakana.unwrap_or_default(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        self.stage1.decode_with_katakana_nbest(
            reading,
            &boundaries,
            &katakana,
            &self.decoder_params,
            &left.as_input(),
            max_paths,
        )
    }

    /// Stage 2（`SurfaceRefiner`）の学習データ用に、Stage 1 の n-best 経路を
    /// 文節候補つきで返す（`docs/v2-longtail-improvement.md` §5.2）。
    ///
    /// `candidates` は 1 文節あたりの候補数（実行時の `k` と同じ並び:
    /// 採用表記 → Stage 1 候補 → カタカナ → 複合数詞 → 読み）。
    pub fn refiner_training_paths(
        &self,
        reading: &str,
        context: &str,
        max_paths: usize,
        candidates: usize,
    ) -> Vec<RefinerPathCandidates> {
        if reading.is_empty() {
            return Vec::new();
        }
        let limit = candidates.clamp(1, MAX_CANDIDATES);
        let chars: Vec<char> = reading.chars().collect();
        self.stage1_nbest(reading, context, max_paths.clamp(1, MAX_PATHS))
            .into_iter()
            .filter(|path| !path.path.is_empty())
            .map(|path| {
                let spans = path
                    .path
                    .iter()
                    .map(|edge| {
                        let start = edge.start.min(chars.len());
                        let end = edge.end.clamp(start, chars.len());
                        let span: String = chars[start..end].iter().collect();
                        let chosen = if edge.surface.is_empty() {
                            span.clone()
                        } else {
                            edge.surface.clone()
                        };
                        RefinerSpanCandidates {
                            start,
                            end,
                            read: span.clone(),
                            candidates: self.refiner_span_candidates(
                                &span,
                                &chosen,
                                edge.word_cost,
                                limit,
                            ),
                            chosen,
                            chosen_cost: edge.word_cost,
                        }
                    })
                    .collect();
                RefinerPathCandidates {
                    spans,
                    total_score: path.total_score,
                }
            })
            .collect()
    }

    /// カスケード判定込みの変換（`hybrid_gated`）。
    fn hybrid_paths(&self, reading: &str, context: &str, right_context: &str) -> HybridResult {
        if reading.is_empty() {
            return HybridResult::empty();
        }
        let paths = self.stage1_nbest(reading, context, MAX_PATHS);
        if paths.is_empty() {
            return HybridResult::empty();
        }

        let refiner = self
            .refiner
            .as_ref()
            .filter(|_| self.refiner_runtime_enabled.load(Ordering::Relaxed));
        let Some(refiner) = refiner else {
            return HybridResult {
                paths,
                stage2: Stage2State::Unavailable,
            };
        };
        if paths.len() < 2 || paths.iter().any(|path| path.path.is_empty()) {
            return HybridResult {
                paths,
                stage2: Stage2State::Cascaded,
            };
        }
        // 上位 2 本が十分に離れているときは Stage 2 を省く。 ただし右文脈があるときは
        // Stage 1 が右文脈を見ないため必ず Stage 2 を走らせる。
        let margin = paths[0].total_score - paths[1].total_score;
        if margin >= CASCADE_MARGIN && right_context.is_empty() {
            return HybridResult {
                paths,
                stage2: Stage2State::Cascaded,
            };
        }
        let top_score = paths[0].total_score;
        match self.phase_c(reading, context, right_context, &paths, top_score, refiner) {
            Ok(result) => result,
            Err(e) => {
                tracing::warn!("stage 2 failed ({e}); keeping the stage-1 order");
                HybridResult {
                    paths,
                    stage2: Stage2State::Unavailable,
                }
            }
        }
    }

    /// `hybrid_nbest_phase_c`: 経路ごとの文節候補を 1 回のバッチ forward で採点し、
    /// 融合経路スコアで 1 本選ぶ。
    fn phase_c(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        paths: &[DecodeOutput],
        top_score: f64,
        refiner: &SurfaceRefiner,
    ) -> Result<HybridResult> {
        let chars: Vec<char> = reading.chars().collect();
        let mut aligned: Vec<AlignedPath> = Vec::with_capacity(paths.len());
        for (index, path) in paths.iter().enumerate() {
            if path.path.is_empty() {
                continue;
            }
            let mut arcs: Vec<Arc> = Vec::with_capacity(path.path.len());
            let mut spans: Vec<String> = Vec::with_capacity(path.path.len());
            let mut candidates: Vec<Vec<ArcCandidate>> = Vec::with_capacity(path.path.len());
            for edge in &path.path {
                let start = edge.start.min(chars.len());
                let end = edge.end.clamp(start, chars.len());
                let span: String = chars[start..end].iter().collect();
                let chosen = if edge.surface.is_empty() {
                    span.clone()
                } else {
                    edge.surface.clone()
                };
                arcs.push(Arc::new(start, end, chosen.clone(), edge.word_cost));
                candidates.push(self.refiner_span_candidates(
                    &span,
                    &chosen,
                    edge.word_cost,
                    refiner.max_candidates(),
                ));
                spans.push(span);
            }
            let request = RefinerPathRequest {
                surfaces: arcs.iter().map(|arc| arc.surface.clone()).collect(),
                span_readings: spans,
                candidates: candidates
                    .iter()
                    .map(|row| row.iter().map(|c| c.surface.clone()).collect())
                    .collect(),
            };
            aligned.push(AlignedPath {
                index,
                arcs,
                candidates,
                request,
            });
        }
        // 表記を復元できた経路が 2 本未満なら比較にならない。
        if aligned.len() < 2 {
            return Ok(HybridResult {
                paths: paths.to_vec(),
                stage2: Stage2State::Cascaded,
            });
        }

        let requests: Vec<RefinerPathRequest> = aligned.iter().map(|a| a.request.clone()).collect();
        let outputs = refiner.refine_batch(context, right_context, &requests)?;
        if outputs.len() != aligned.len() {
            return Err(EngineError::other(format!(
                "refiner returned {} outputs for {} paths",
                outputs.len(),
                aligned.len()
            )));
        }

        let (w_cost, w_head, w_err, w_cand) = refiner.path_weights();
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, path) in aligned.iter().enumerate() {
            let output = &outputs[i];
            let base_cost = ((top_score - paths[path.index].total_score) / PATH_COST_DIV) as f32;
            let score = fuse_path_score(
                &path.arcs,
                &path.candidates,
                &output.err_logits,
                &output.cand_logits,
                base_cost,
                output.path_logit,
                w_cost,
                w_head,
                w_err,
                w_cand,
            );
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        let winner = &aligned[best];
        let winner_output = &outputs[best];
        let winner_err_probs = winner_output.err_probs.clone();

        // 勝者経路の表記を、既に計算済みの文節候補スコアで局所的に差し替える
        // （追加 forward は無し。`docs/desktop/ENGINE_SPEC.md` §3.3）。
        let replaced = self.span_replaced_path(
            &chars,
            winner,
            winner_output,
            &paths[winner.index],
            refiner.gamma_cand(),
        );

        // 差し替え版 → 勝者 → 残りの順に置き、同じ表記の経路は重複させない。
        let mut merged: Vec<DecodeOutput> = Vec::with_capacity(paths.len() + 1);
        let mut seen: Vec<String> = Vec::with_capacity(paths.len() + 1);
        for path in replaced
            .iter()
            .chain(std::iter::once(&paths[winner.index]))
            .chain(paths.iter())
        {
            if seen.contains(&path.text) {
                continue;
            }
            seen.push(path.text.clone());
            merged.push(path.clone());
        }
        if best > 0 {
            tracing::debug!(
                "refiner winner={} ({}/{} paths) reading={reading}",
                winner.request.surfaces.join("/"),
                best + 1,
                aligned.len()
            );
        }
        Ok(HybridResult {
            paths: merged,
            stage2: Stage2State::Refined(winner_err_probs),
        })
    }

    /// 勝者経路の文節を、`cand_logits` と辞書コストの融合スコアで差し替えた経路を作る。
    ///
    /// 差し替えが 1 箇所も無ければ `None`（呼び出し側は勝者経路だけを並べる）。
    /// 文節ごとの判定は [`choose_span_replacement`] に閉じており、ここは
    /// 「誤り確率が高い文節だけを対象にする」「差し替えた表記で文を組み直す」を担う。
    fn span_replaced_path(
        &self,
        chars: &[char],
        winner: &AlignedPath,
        output: &RefinerOutput,
        base: &DecodeOutput,
        model_gamma_cand: f32,
    ) -> Option<DecodeOutput> {
        if !self.span_replace.enabled {
            return None;
        }
        let gamma_cand = self.span_replace.gamma_cand.unwrap_or(model_gamma_cand);
        let mut surfaces: Vec<String> = winner.arcs.iter().map(|arc| arc.surface.clone()).collect();
        let span_count = winner.arcs.len().min(output.err_probs.len());
        let mut changed = false;
        for w in 0..span_count {
            if output.err_probs[w] < self.span_replace.tau_err {
                continue;
            }
            let Some(logits) = output.cand_logits.get(w) else {
                continue;
            };
            let candidates = &winner.candidates[w];
            let chosen = &winner.arcs[w].surface;
            let Some(chosen_index) = candidates.iter().position(|c| &c.surface == chosen) else {
                continue;
            };
            let Some(index) = choose_span_replacement(
                candidates,
                logits,
                chosen_index,
                winner.arcs[w].cost,
                gamma_cand,
                self.span_replace.cost_div,
                self.span_replace.tau_margin,
            ) else {
                continue;
            };
            surfaces[w] = candidates[index].surface.clone();
            changed = true;
            tracing::debug!(
                "span replacement: [{}] {} -> {} (p_err={:.3}, reading={})",
                w,
                chosen,
                surfaces[w],
                output.err_probs[w],
                chars[winner.arcs[w].start.min(chars.len())..winner.arcs[w].end.min(chars.len())]
                    .iter()
                    .collect::<String>()
            );
        }
        if !changed {
            return None;
        }
        let mut edited = base.clone();
        for (w, surface) in surfaces.iter().enumerate() {
            if let Some(edge) = edited.path.get_mut(w) {
                if edge.surface != *surface {
                    edge.surface = surface.clone();
                    edge.word_cost = winner.candidates[w]
                        .iter()
                        .find(|c| &c.surface == surface)
                        .map(|c| c.cost)
                        .unwrap_or(edge.word_cost);
                }
            }
        }
        edited.text = surfaces.concat();
        Some(edited)
    }

    /// 1 文節のユーザー辞書候補を（先頭固定分, 文脈優先分）に分ける。
    fn user_entries_for_span(&self, span: &str) -> (Vec<String>, Vec<String>) {
        let dict = self.lock_user_dict();
        if self.user_dict_prefer_top.load(Ordering::Relaxed) {
            (dict.entries(span), Vec::new())
        } else {
            (dict.proper_entries(span), dict.contextual_entries(span))
        }
    }

    /// 確定履歴のボーナスを引く（学習が無効なら `0.0`）。
    fn choice_bonus(&self, context: &str, reading: &str, surface: &str) -> f32 {
        if !self.online_learning_runtime_enabled.load(Ordering::Relaxed) {
            return 0.0;
        }
        self.lock_learner().bonus(context, reading, surface)
    }

    /// 確定済みの選択を学習する。
    fn learn_choice(&self, context: &str, reading: &str, candidates: &[String], chosen: usize) {
        if !self.online_learning_runtime_enabled.load(Ordering::Relaxed) {
            return;
        }
        // 候補が 1 件だけでは好みの信号にならない（Android も同じ扱い）。
        if reading.is_empty() || candidates.len() < 2 || chosen >= candidates.len() {
            return;
        }
        if let Err(e) = self
            .lock_learner()
            .record(context, reading, &candidates[chosen])
        {
            tracing::warn!("failed to persist the choice learner update: {e}");
        }
    }
}

/// assets ディレクトリ内のバンドルを Stage 1 用に開く。
fn open_bundle(path: &Path) -> Result<Bundle> {
    let fail = |e: nayuta_decoder::bundle::BundleError| {
        EngineError::other(format!("failed to read {}: {e}", path.display()))
    };
    match path.to_str() {
        Some(text) => Bundle::open_path(text).map_err(fail),
        None => {
            let bytes = std::fs::read(path).map_err(|e| EngineError::io(path, e))?;
            Bundle::from_bytes(bytes).map_err(fail)
        }
    }
}

/// APK 内のバンドルを `(fd, offset, length)` から直接 `mmap` で開く。
///
/// `label` はログとエラーメッセージ用（`assets_dir/dict/nayuta_v2_p6.nv2b`）。
/// 記述子の所有権は Kotlin 側に残るので、ここでは複製しない
/// （`nayuta_decoder::bundle::Bundle` は `mmap` を所有するため、`close` 後も読める）。
fn open_bundle_fd(spec: EngineAssetFd, label: &Path) -> Result<Bundle> {
    Bundle::open_fd(spec.fd, spec.offset, spec.length).map_err(|e| {
        EngineError::other(format!(
            "failed to map {} from fd {}: {e}",
            label.display(),
            spec.fd
        ))
    })
}

/// `(reading, surface)` がシステム辞書・数詞・英単語として既知か。
///
/// Android v0.2.23 の `isKnownSystemWord`。 これらをユーザー辞書へ固定すると
/// 文脈判断が凍結するため、自動学習の対象から外す。
fn is_known_system_word(
    stage1: &Stage1Engine,
    english: Option<&EnglishLexicon>,
    reading: &str,
    surface: &str,
) -> bool {
    if reading.is_empty() || surface.is_empty() || surface == reading {
        return true;
    }
    if crate::numeral::parse_compound(reading).as_deref() == Some(surface) {
        return true;
    }
    if english.and_then(|lexicon| lexicon.lookup(reading)) == Some(surface) {
        return true;
    }
    stage1.contains_pair(reading, surface)
}

impl Converter for NayutaEngine {
    fn convert(&self, reading: &str, context: &str) -> Vec<String> {
        self.convert_with_right_context(reading, context, "")
    }

    fn convert_with_right_context(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
    ) -> Vec<String> {
        if reading.is_empty() {
            return Vec::new();
        }
        let normalized = normalize_reading(reading);
        let norm = normalized.as_ref();
        let result = self.hybrid_paths(norm, context, right_context);
        let mut out: Vec<String> = Vec::with_capacity(MAX_SUGGESTIONS);
        let push = |surface: &str, out: &mut Vec<String>| {
            if surface.is_empty() || out.iter().any(|s| s == surface) {
                return;
            }
            out.push(surface.to_string());
        };

        // 読み全体に一致するユーザー辞書語のうち、先頭固定分が最優先
        // （v1 のユーザー辞書弧と同じ扱い）。 文脈優先分は経路の後ろへ回す。
        let (leading, contextual) = self.user_entries_for_span(norm);
        for surface in &leading {
            push(surface, &mut out);
        }
        for path in &result.paths {
            if out.len() >= MAX_SUGGESTIONS {
                break;
            }
            push(&path.text, &mut out);
        }
        // 括弧だけの読みは、同じ種類の別表記を候補に並べる（（ → 「 『 【 …、#53）。
        for variant in crate::brackets::variants(norm) {
            if out.len() >= MAX_SUGGESTIONS {
                break;
            }
            push(&variant, &mut out);
        }
        for surface in &contextual {
            if out.len() >= MAX_SUGGESTIONS {
                break;
            }
            push(surface, &mut out);
        }
        if self.english_runtime_enabled.load(Ordering::Relaxed) && out.len() < MAX_SUGGESTIONS {
            if let Some(surface) = self.english.as_ref().and_then(|e| e.lookup(norm)) {
                push(surface, &mut out);
            }
        }
        // Stage 1 が読めない環境でも読みを落とさない（経路が空・不足時のフォールバック）。
        if out.len() < 2 {
            push(norm, &mut out);
        }
        if out.len() < 2 {
            push(reading, &mut out);
        }
        out
    }

    fn segments(&self, reading: &str, context: &str) -> Vec<Segment> {
        self.segments_with_right_context(reading, context, "")
    }

    fn segments_with_right_context(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
    ) -> Vec<Segment> {
        if reading.is_empty() {
            return Vec::new();
        }
        let orig_len = reading.chars().count();
        let (normalized, orig_map) = normalize_reading_with_map(reading);
        let norm = normalized.as_ref();
        let chars: Vec<char> = norm.chars().collect();
        let result = self.hybrid_paths(norm, context, right_context);
        let Some(best) = result.paths.first() else {
            // 経路が 1 本も無いときも読みを落とさない。
            return vec![Segment {
                start: 0,
                end: orig_len,
                candidates: vec![reading.to_string()],
                ambiguous: false,
                ambiguity_score: 0.0,
            }];
        };
        if best.path.is_empty() {
            return vec![Segment {
                start: 0,
                end: orig_len,
                candidates: vec![reading.to_string()],
                ambiguous: false,
                ambiguity_score: 0.0,
            }];
        }

        let map_pos = |pos: usize| -> usize {
            match orig_map.as_deref() {
                Some(map) => map.get(pos).copied().unwrap_or(orig_len),
                None => pos.min(orig_len),
            }
        };

        let mut out: Vec<Segment> = Vec::with_capacity(best.path.len());
        for (i, edge) in best.path.iter().enumerate() {
            let n_start = edge.start.min(chars.len());
            let n_end = edge.end.clamp(n_start, chars.len());
            let span: String = chars[n_start..n_end].iter().collect();
            let start = map_pos(n_start);
            let end = map_pos(n_end).max(start);
            let chosen = if edge.surface.is_empty() {
                span.clone()
            } else {
                edge.surface.clone()
            };
            let span_candidates = self.stage1_candidates(&span, CANDIDATES_PER_SPAN);
            let (leading, contextual) = self.user_entries_for_span(&span);
            let english = if self.english_runtime_enabled.load(Ordering::Relaxed) {
                self.english.as_ref().and_then(|e| e.lookup(&span))
            } else {
                None
            };
            let bonus = |surface: &str| self.choice_bonus(context, &span, surface);
            let candidates = build_segment_candidates(&SegmentCandidateInput {
                chosen: &chosen,
                reading: &span,
                user_leading: &leading,
                user_contextual: &contextual,
                english,
                span_candidates: &span_candidates,
                bonus: Some(&bonus),
                limit: SEGMENT_CANDIDATES,
            });

            let user_pinned = leading.contains(&chosen) || contextual.contains(&chosen);
            let mode = match &result.stage2 {
                Stage2State::Refined(err_probs) => {
                    AmbiguityMode::Refined(err_probs.get(i).copied().unwrap_or(0.0))
                }
                Stage2State::Cascaded => AmbiguityMode::Cascaded,
                Stage2State::Unavailable => AmbiguityMode::Unavailable {
                    span_candidates: &span_candidates,
                },
            };
            let (ambiguous, ambiguity_score) =
                evaluate_segment_ambiguity(&chosen, user_pinned, &mode);
            out.push(Segment {
                start,
                end,
                candidates,
                ambiguous,
                ambiguity_score,
            });
        }
        out
    }

    fn candidates_for(&self, reading: &str) -> Vec<String> {
        if reading.is_empty() {
            return Vec::new();
        }
        let normalized = normalize_reading(reading);
        let norm = normalized.as_ref();
        let mut out: Vec<String> = Vec::new();
        let push = |surface: &str, out: &mut Vec<String>| {
            if surface.is_empty() || out.iter().any(|s| s == surface) {
                return;
            }
            out.push(surface.to_string());
        };
        let (leading, contextual) = self.user_entries_for_span(norm);
        for surface in &leading {
            push(surface, &mut out);
        }
        if self.english_runtime_enabled.load(Ordering::Relaxed) {
            if let Some(surface) = self.english.as_ref().and_then(|e| e.lookup(norm)) {
                push(surface, &mut out);
            }
        }
        for candidate in self.stage1_candidates(norm, CANDIDATES_FOR_READING) {
            push(&candidate.surface, &mut out);
        }
        for surface in &contextual {
            push(surface, &mut out);
        }
        // 括弧だけの読みは、同じ種類の別表記を候補に並べる（#53）。
        for variant in crate::brackets::variants(norm) {
            push(&variant, &mut out);
        }
        push(&hira2kata(norm), &mut out);
        if let Some(numeral) = crate::numeral::parse_compound(norm) {
            push(&numeral, &mut out);
        }
        push(norm, &mut out);
        out
    }

    fn learn(&self, context: &str, reading: &str, candidates: &[String], chosen: usize) {
        self.learn_choice(context, reading, candidates, chosen);
    }

    fn english_word(&self, word: &str) -> Option<String> {
        self.read_english_words().lookup(word).map(str::to_string)
    }

    fn has_english_prefix(&self, prefix: &str) -> bool {
        self.read_english_words().has_prefix(prefix)
    }

    fn should_auto_learn_user_word(&self, reading: &str, surface: &str) -> bool {
        if reading.is_empty() || surface.is_empty() {
            return false;
        }
        let norm = normalize_reading(reading);
        !is_known_system_word(&self.stage1, self.english.as_ref(), norm.as_ref(), surface)
    }

    fn remember_user_entry(&self, reading: &str, surface: &str) {
        let mut dict = self.lock_user_dict();
        if dict.promote(reading, surface) {
            if let Err(e) = dict.save() {
                tracing::warn!("failed to persist remembered user entry: {e}");
            }
        }
    }

    fn suggest_english_words(&self, prefix: &str, limit: usize) -> Vec<String> {
        self.read_english_words().suggest(prefix, limit)
    }

    fn record_accepted_english(&self, word: &str) {
        self.english_words
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record_accepted(word);
    }
}

/// アセット・データディレクトリの組からエンジンを組み立てる便宜関数。
pub fn open_engine(assets: Option<&Path>, data: Option<&Path>) -> Result<NayutaEngine> {
    if let Some(assets) = assets {
        if !assets.is_dir() {
            return Err(EngineError::AssetsDirMissing(assets.display().to_string()));
        }
    }
    NayutaEngine::open(EngineConfig {
        assets_dir: assets.map(Path::to_path_buf),
        data_dir: data.map(Path::to_path_buf),
        ..EngineConfig::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NayutaEngine>();
        assert_send_sync::<Box<dyn Converter>>();
    }

    #[test]
    fn missing_bundle_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        // 旧 v1 の辞書だけを置いても v2 としては開けない。
        std::fs::create_dir_all(dir.path().join("assets/dict")).unwrap();
        std::fs::write(dir.path().join("assets/dict/lexicon.ndict"), b"x").unwrap();
        assert!(NayutaEngine::open(EngineConfig::with_paths(
            dir.path().join("assets"),
            dir.path()
        ))
        .is_err());
        assert!(open_engine(Some(&dir.path().join("nope")), None).is_err());
    }

    #[test]
    fn env_helpers_parse_overrides() {
        assert_eq!(env_usize("NAYUTA_SURELY_UNSET_VARIABLE"), None);
        assert!(env_flag("NAYUTA_SURELY_UNSET_VARIABLE", true));
        assert!(!env_flag("NAYUTA_SURELY_UNSET_VARIABLE", false));

        // 数値の 0（0.0 / -0.0 / 00 / 0e0）も偽として扱う。
        for falsy in ["0", "0.0", "-0.0", "00", "0e0", "off", "OFF", "false", "no"] {
            assert!(!parse_env_flag(falsy, true), "expected false for {falsy:?}");
        }
        for truthy in ["1", "1.0", "2", "-1", "on", "true", "yes"] {
            assert!(parse_env_flag(truthy, false), "expected true for {truthy:?}");
        }
        // 空文字・空白のみは既定値へフォールバックする。
        assert!(parse_env_flag("", true));
        assert!(!parse_env_flag("   ", false));
    }

    #[test]
    fn hybrid_result_empty_has_no_paths() {
        let empty = HybridResult::empty();
        assert!(empty.paths.is_empty());
        assert!(!empty.stage2.is_refined());
    }

    impl Stage2State {
        fn is_refined(&self) -> bool {
            matches!(self, Stage2State::Refined(_))
        }
    }
}
