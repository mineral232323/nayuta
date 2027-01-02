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
//! 6. 候補組み立て（`convert` は文全体、`segments` は文節ごとに予約枠を確保）
//!
//! 旧 v1 の `lexicon.ndict` / `bigram.bin` / `scorer.onnx` は読まない。 すべての ONNX
//! 依存は任意で、モデルが無ければ Stage 1 単体（＋コスト差による曖昧語判定）で動く。

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc as SyncArc, Mutex, MutexGuard, RwLock};

use nayuta_decoder::bundle::Bundle;
use nayuta_decoder::decoder::{
    DecodeHints, DecodeOutput, DecoderParams, NayutaEngine as Stage1Engine,
};
use nayuta_decoder::overlay::DecodeOverlay;
use nayuta_proto::{UserDictEntry, UserPos};

use crate::asset_fd::{map_asset, EngineAssetFd, EngineAssetOverrides};
use crate::assets::{find_bundle, resolve_assets_dir, resolve_data_dir, BUNDLE_NAMES};
use crate::bert::{
    set_ort_dylib_path_override, BoundaryKatakanaModel, Correction, RefinerPathRequest,
    SemanticLearner, SurfaceRefiner, DEFAULT_INTRA_THREADS,
};
use crate::english::EnglishLexicon;
use crate::english_words::EnglishWordList;
use crate::error::{EngineError, Result};
use crate::lattice::{
    build_segment_candidates, evaluate_segment_ambiguity, fuse_path_score, hira2kata,
    AmbiguityMode, Arc, ArcCandidate, SegmentCandidateInput, CANDIDATES_FOR_READING,
    CANDIDATES_PER_SPAN, CASCADE_MARGIN, MAX_PATHS, MAX_SUGGESTIONS, PATH_COST_DIV,
    SEGMENT_MENU_CANDIDATES,
};
use crate::user_dict::UserDictionary;
use crate::vocab::CharVocab;

/// 旧版が自動学習した同音異義語を 1 回だけ掃除するためのフラグ。
const USER_DICT_PRUNED_V1: &str = "pruned_auto_homophones_v1";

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
    /// 代替読み（`SoftReadingAlt`）から採用された場合の本来の読み（通常は `None`）。
    pub matched_reading: Option<String>,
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

    /// 確定結果を前後文脈つきで学習する。
    ///
    /// `right_context` は確定文の後続文節とカーソル後ろのテキスト、`touched` は
    /// その文節をユーザーが選び直したか（訂正か）を表す。 右文脈を使わない実装は
    /// [`Converter::learn`] へ委譲する。
    fn learn_with_right_context(
        &self,
        context: &str,
        _right_context: &str,
        reading: &str,
        candidates: &[String],
        chosen: usize,
        _touched: bool,
    ) {
        self.learn(context, reading, candidates, chosen);
    }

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

    /// ピン留め制約・代替読みヒント付きで文節変換する。
    ///
    /// ヒントに対応しない実装は [`Converter::segments_with_right_context`] へ委譲する。
    fn segments_with_hints(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        _hints: &DecodeHints<'_>,
    ) -> Vec<Segment> {
        self.segments_with_right_context(reading, context, right_context)
    }

    /// ピン留め制約・代替読みヒント付きで文全体を変換する。
    ///
    /// ヒントに対応しない実装は [`Converter::convert_with_right_context`] へ委譲する。
    fn convert_with_hints(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        _hints: &DecodeHints<'_>,
    ) -> Vec<String> {
        self.convert_with_right_context(reading, context, right_context)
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
    /// データディレクトリ（`user_dict.tsv`, `semantic_learner.json`）の明示指定。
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

/// 環境変数の真偽上書き（`0`/`off`/`false`/`no` 以外は真）。
fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(value) => {
            let value = value.trim().to_ascii_lowercase();
            !matches!(value.as_str(), "0" | "off" | "false" | "no")
        }
        Err(_) => default,
    }
}

/// Stage 2 の発火状況。曖昧語判定の分岐に使う。
enum Stage2State {
    /// `surface_refiner.onnx` 未配置・無効。
    Unavailable,
    /// 有効だがカスケードで省略した（Stage 1 が十分に自信あり）。
    Cascaded,
    /// 発火した。文節ごとの誤変換確率と生ロジット。
    Refined {
        err_probs: Vec<f32>,
        err_logits: Vec<f32>,
    },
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
    verify_swap_runtime_enabled: AtomicBool,
    english: Option<EnglishLexicon>,
    english_runtime_enabled: AtomicBool,
    english_words: RwLock<EnglishWordList>,
    user_dict: Mutex<UserDictionary>,
    user_dict_prefer_top: AtomicBool,
    learner: Mutex<SemanticLearner>,
    /// `UserDictionary` と `SemanticLearner` から組んだ Stage 1 オーバーレイ。
    ///
    /// 変換時は `Arc` を clone するだけでロックを取らない。 学習・辞書・
    /// 設定の切り替え時にだけ [`NayutaEngine::rebuild_overlay`] で作り直す。
    overlay: RwLock<SyncArc<DecodeOverlay>>,
    online_learning_runtime_enabled: AtomicBool,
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

        let verify_swap_enabled = env_flag("NAYUTA_VERIFY_SWAP", true);
        let online_learning = config
            .online_learning_enabled
            .unwrap_or_else(|| env_flag("NAYUTA_ONLINE_LEARNING", false));
        let learner = SemanticLearner::load(
            data_dir.join("semantic_learner.json"),
            stage1.semantic_dim(),
        );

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

        // 学習とユーザー辞書を Stage 1 へ差し込む。 ここで 1 回だけ組み、
        // 以降は辞書・学習・設定が変わったときに作り直す。
        let overlay = SyncArc::new(build_overlay(
            &stage1,
            &user_dict,
            &learner,
            true,
            online_learning,
            decoder_params.katakana_noun_id,
        ));

        Ok(NayutaEngine {
            stage1,
            decoder_params,
            boundary,
            refiner_runtime_enabled: AtomicBool::new(refiner.is_some()),
            refiner,
            verify_swap_runtime_enabled: AtomicBool::new(verify_swap_enabled),
            english_runtime_enabled: AtomicBool::new(english.is_some()),
            english,
            english_words: RwLock::new(english_words),
            user_dict: Mutex::new(user_dict),
            user_dict_prefer_top: AtomicBool::new(true),
            learner: Mutex::new(learner),
            overlay: RwLock::new(overlay),
            online_learning_runtime_enabled: AtomicBool::new(online_learning),
            assets_dir,
            data_dir,
            bundle_path,
        })
    }

    /// 候補差し替え型の確認フェーズ（方式 B）を実行時に切り替える。
    pub fn set_verify_swap_enabled(&self, enabled: bool) {
        self.verify_swap_runtime_enabled
            .store(enabled, Ordering::Relaxed);
    }

    /// 候補差し替え型の確認フェーズが実行時に有効か。
    pub fn verify_swap_enabled(&self) -> bool {
        self.verify_swap_runtime_enabled.load(Ordering::Relaxed)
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
    ///
    /// オフのときは学習もオーバーレイへの反映もしない（既存の学習データは残す）。
    pub fn set_online_learning_enabled(&self, enabled: bool) {
        self.online_learning_runtime_enabled
            .store(enabled, Ordering::Relaxed);
        self.rebuild_overlay();
    }

    /// 確定履歴学習が有効か。
    pub fn is_online_learning_enabled(&self) -> bool {
        self.online_learning_runtime_enabled.load(Ordering::Relaxed)
    }

    /// 確定履歴学習が使えるか（[`SemanticLearner`] は常に用意する）。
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
        self.rebuild_overlay();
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
        let changed = {
            let mut dict = self.lock_user_dict();
            let changed = dict.add_with_pos(reading, surface, pos);
            if changed {
                dict.save()?;
            }
            changed
        };
        if changed {
            self.rebuild_overlay();
        }
        Ok(changed)
    }

    /// 登録済みの語の品詞を変え、永続化する。
    pub fn set_user_entry_pos(&self, reading: &str, surface: &str, pos: UserPos) -> Result<bool> {
        let changed = {
            let mut dict = self.lock_user_dict();
            let changed = dict.set_pos(reading, surface, pos);
            if changed {
                dict.save()?;
            }
            changed
        };
        if changed {
            self.rebuild_overlay();
        }
        Ok(changed)
    }

    /// ユーザー辞書から削除し、永続化する。
    ///
    /// 同じ語の学習状態も一緒に消す（辞書から消した語が学習で復活しないように）。
    pub fn remove_user_entry(&self, reading: &str, surface: &str) -> Result<bool> {
        let changed = {
            let mut dict = self.lock_user_dict();
            let changed = dict.remove(reading, surface);
            if changed {
                dict.save()?;
            }
            changed
        };
        if changed {
            {
                let mut learner = self.lock_learner();
                if learner.forget(reading, surface) {
                    learner.save()?;
                }
            }
            self.rebuild_overlay();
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
        let added = {
            let mut dict = self.lock_user_dict();
            let added = dict.import_tsv(tsv);
            if added > 0 {
                dict.save()?;
            }
            added
        };
        if added > 0 {
            self.rebuild_overlay();
        }
        Ok(added)
    }

    /// ユーザー辞書を空にする。
    ///
    /// 登録語に紐づく学習状態もあわせて消す（消した語が動的エッジとして残らないように）。
    pub fn clear_user_dict(&self) -> Result<()> {
        let removed: Vec<(String, String)> = {
            let mut dict = self.lock_user_dict();
            let removed = dict.all_entries();
            dict.clear();
            dict.save()?;
            removed
        };
        if !removed.is_empty() {
            let mut learner = self.lock_learner();
            let mut forgot = false;
            for (reading, surface) in &removed {
                if learner.forget(reading, surface) {
                    forgot = true;
                }
            }
            if forgot {
                learner.save()?;
            }
        }
        self.rebuild_overlay();
        Ok(())
    }

    /// `読み\t表記[\t品詞]\n` の TSV を書き出す。
    pub fn export_user_dict_tsv(&self) -> String {
        self.lock_user_dict().to_tsv()
    }

    /// 確定履歴学習をリセットし、空の状態を永続化する。
    pub fn reset_online_learning(&self) -> Result<()> {
        let result = self.lock_learner().reset();
        self.rebuild_overlay();
        result
    }

    /// 確定履歴学習の JSON（`semantic_learner.json` と同じ形式）。
    pub fn export_online_learning_json(&self) -> Result<String> {
        Ok(self.lock_learner().export_json())
    }

    /// 確定履歴学習の JSON を取り込み、永続化して新しい確定回数を返す。
    ///
    /// 旧 `nayuta-choice-learner` は選択回数から初期コストへ移行して受理し、
    /// 旧 v1 `nayuta-online-learner`（`scorer.onnx` の `phi` 依存）は取り込めない
    /// ためエラーを返す（現在の状態は変わらない）。
    pub fn import_online_learning_json(&self, json: &str) -> Result<u64> {
        let count = {
            let mut learner = self.lock_learner();
            if !learner.import_json(json) {
                return Err(EngineError::other(
                    "invalid semantic learner JSON (expected type `nayuta-semantic-learner`)",
                ));
            }
            let count = learner.update_count();
            learner.save()?;
            count
        };
        self.rebuild_overlay();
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

    fn lock_learner(&self) -> MutexGuard<'_, SemanticLearner> {
        self.learner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// 変換時に使うオーバーレイのスナップショット。
    fn overlay_snapshot(&self) -> SyncArc<DecodeOverlay> {
        self.overlay
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// ユーザー辞書と学習状態からオーバーレイを作り直す。
    ///
    /// `learner` → `user_dict` の順でロックするので、呼び出し側はどちらも
    /// 掴んだまま呼ばないこと（`Mutex` は再入不可）。
    fn rebuild_overlay(&self) {
        let overlay = {
            let learner = self.lock_learner();
            let user_dict = self.lock_user_dict();
            build_overlay(
                &self.stage1,
                &user_dict,
                &learner,
                self.user_dict_prefer_top.load(Ordering::Relaxed),
                self.online_learning_runtime_enabled.load(Ordering::Relaxed),
                self.decoder_params.katakana_noun_id,
            )
        };
        *self
            .overlay
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = SyncArc::new(overlay);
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
        let overlay = self.overlay_snapshot();
        self.stage1
            .candidates_for_with_overlay(span, limit, Some(overlay.as_ref()))
            .into_iter()
            .map(|(surface, cost)| ArcCandidate::new(surface, cost))
            .collect()
    }

    /// Refiner 用の文節候補列（採用表記 → Stage 1 候補 → カタカナ → 数詞 → 読み）。
    ///
    /// Android `V2HybridConverter.spanCandidates` と同じ構成で、Stage 2 の
    /// `cand_logits` と位置が対応するようにする。
    fn refiner_span_candidates(&self, span: &str, chosen: &str, limit: usize) -> Vec<ArcCandidate> {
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
        push(chosen, 0, &mut out);
        for candidate in self.stage1_candidates(span, CANDIDATES_PER_SPAN.max(limit)) {
            push(&candidate.surface, candidate.cost, &mut out);
        }
        if !span.is_empty() {
            push(&hira2kata(span), 0, &mut out);
            if let Some(numeral) = crate::numeral::parse_compound(span) {
                push(&numeral, 0, &mut out);
            }
            push(span, 0, &mut out);
        }
        out.truncate(limit);
        out
    }

    /// カスケード判定込みの変換（ピン留め制約・代替読みヒント付き）。
    ///
    /// `hints.pinned_spans` が非空のとき（ユーザー修正後の再変換）は、
    /// `margin >= CASCADE_MARGIN` でも Stage 2 をスキップしない（後ろを直したときに
    /// 前が直る逆方向伝播を効かせるため）。 `hints.soft_alts` が非空のときも同様。
    fn hybrid_paths_with_hints(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        hints: &DecodeHints<'_>,
    ) -> HybridResult {
        let mut result =
            self.hybrid_paths_with_hints_inner(reading, context, right_context, hints);
        let has_hints = !hints.pinned_spans.is_empty() || !hints.soft_alts.is_empty();
        // 方式 B: 文脈あり入力のみ、候補差し替え型の確認フェーズを通す。
        if !has_hints && self.verify_swap_runtime_enabled.load(Ordering::Relaxed) {
            let refiner = self
                .refiner
                .as_ref()
                .filter(|_| self.refiner_runtime_enabled.load(Ordering::Relaxed));
            if let (Some(refiner), Some(top)) = (refiner, result.paths.first_mut()) {
                let overlay = self.overlay_snapshot();
                let cached = match &result.stage2 {
                    Stage2State::Refined {
                        err_probs,
                        err_logits,
                    } => Some((err_probs.as_slice(), err_logits.as_slice())),
                    _ => None,
                };
                if let Some((_, new_probs, new_logits)) = crate::verify::verify_swap_top_path(
                    refiner,
                    &self.stage1,
                    Some(overlay.as_ref()),
                    reading,
                    context,
                    right_context,
                    top,
                    cached,
                ) {
                    result.stage2 = Stage2State::Refined {
                        err_probs: new_probs,
                        err_logits: new_logits,
                    };
                }
            }
        }
        result
    }

    fn hybrid_paths_with_hints_inner(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        hints: &DecodeHints<'_>,
    ) -> HybridResult {
        if reading.is_empty() {
            return HybridResult::empty();
        }
        let overlay = self.overlay_snapshot();
        let left = self.stage1.encode_left_context_slots_with_overlay(
            context,
            nayuta_decoder::decoder::LEFT_CONTEXT_SLOTS,
            Some(overlay.as_ref()),
        );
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
        let paths = self.stage1.decode_with_katakana_nbest_with_hints(
            reading,
            &boundaries,
            &katakana,
            &self.decoder_params,
            &left.as_input(),
            MAX_PATHS,
            Some(overlay.as_ref()),
            hints,
        );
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
        // 上位 2 本が十分に離れているときは Stage 2 を省く。 ただし右文脈があるときや
        // ピン留め・代替読みヒントがあるときは Stage 1 がそれらを見ないため必ず Stage 2
        // を走らせる（後ろを直したときに前が直る逆方向伝播を効かせる）。
        let margin = paths[0].total_score - paths[1].total_score;
        let has_hints = !hints.pinned_spans.is_empty() || !hints.soft_alts.is_empty();
        if margin >= CASCADE_MARGIN && right_context.is_empty() && !has_hints {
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
    ///
    /// `edge.matched_reading` が `Some(alt_reading)` のエッジでは、候補組み立てと
    /// Refiner への入力に `alt_reading` を読みとして使う（正しい読みの候補がメニューに
    /// 出るようにし、Stage 2 Refiner に正確な読みを見せる）。 `Arc` の `start`/`end` は
    /// 主読み上の文字添字のまま保持する。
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
                let main_span: String = chars[start..end].iter().collect();
                // 代替読みから採用されたエッジでは、候補引き・Refiner 入力に
                // 代替読みを使う（start/end は主読み上の添字のまま）。
                let span: String = edge
                    .matched_reading
                    .clone()
                    .unwrap_or(main_span);
                let chosen = if edge.surface.is_empty() {
                    span.clone()
                } else {
                    edge.surface.clone()
                };
                arcs.push(Arc::new(start, end, chosen.clone(), edge.word_cost));
                candidates.push(self.refiner_span_candidates(
                    &span,
                    &chosen,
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
        let winner_err_probs = outputs[best].err_probs.clone();
        let winner_err_logits = outputs[best].err_logits.clone();

        // 勝者を先頭に置き、表記が同じ経路は重複させない。
        let mut merged: Vec<DecodeOutput> = Vec::with_capacity(paths.len());
        let mut seen: Vec<String> = Vec::with_capacity(paths.len());
        for index in std::iter::once(winner.index).chain(0..paths.len()) {
            let path = &paths[index];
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
            stage2: Stage2State::Refined {
                err_probs: winner_err_probs,
                err_logits: winner_err_logits,
            },
        })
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

    /// 確定済みの選択を学習する。
    ///
    /// `chosen > 0` は訂正として意味ベクトルと基礎コストを動かし、
    /// `chosen == 0` は静的ベクトルを持たない未知語だけをウォームアップする
    /// （既知語をそのまま確定しただけでは何も書かない）。
    fn learn_choice(
        &self,
        context: &str,
        right_context: &str,
        reading: &str,
        candidates: &[String],
        chosen: usize,
    ) {
        if !self.online_learning_runtime_enabled.load(Ordering::Relaxed) {
            return;
        }
        if reading.is_empty() || candidates.is_empty() || chosen >= candidates.len() {
            return;
        }
        let winner = candidates[chosen].as_str();
        let winner_sem = self.stage1.sem_id_of(reading, winner);
        let winner_in_dict = winner_sem.is_some();
        // 1 位のまま確定した既知語（`.nv2b` 収録語）は学習しない（エコーチェンバー・
        // 助詞や未インデックス語の不要なウォームアップ / fsync を防ぐ）。
        if chosen == 0 && winner_in_dict {
            return;
        }
        let winner_base = winner_sem
            .filter(|sid| *sid >= 0)
            .and_then(|sid| self.stage1.semantic_row(sid));

        let context_vector = {
            let overlay = self.overlay_snapshot();
            self.stage1.build_context_vector(
                context,
                right_context,
                &self.decoder_params,
                Some(overlay.as_ref()),
            )
        };
        let context_ref = context_vector
            .as_ref()
            .map(|(vector, gamma)| (vector.as_slice(), *gamma));

        let loser = (chosen > 0).then(|| candidates[0].as_str());
        let loser_base = loser
            .and_then(|surface| self.stage1.sem_id_of(reading, surface))
            .filter(|sid| *sid >= 0)
            .and_then(|sid| self.stage1.semantic_row(sid));

        let result = {
            let mut learner = self.lock_learner();
            match loser {
                Some(loser) => learner.record_correction(
                    reading,
                    Correction {
                        winner,
                        winner_base: winner_base.as_deref(),
                        loser: Some(loser),
                        loser_base: loser_base.as_deref(),
                        loser_is_reading: loser == reading,
                        context: context_ref,
                    },
                ),
                None => learner.record_usage(reading, winner, context_ref, winner_in_dict),
            }
        };
        let updated = match result {
            Ok(updated) => updated,
            Err(e) => {
                tracing::warn!("failed to persist the semantic learner update: {e}");
                return;
            }
        };
        if updated {
            self.rebuild_overlay();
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

/// `.nv2b` に載らないユーザー辞書語の先頭固定コスト。
pub const USER_PINNED_WORD_COST: i32 = 2200;
/// `.nv2b` に載らないユーザー辞書語の文脈優先コスト。
pub const USER_CONTEXTUAL_WORD_COST: i32 = 4200;

/// ユーザー辞書と学習状態から Stage 1 のオーバーレイを組む。
///
/// 同じ `(読み, 表記)` が両方にあるときは学習側を優先する。 辞書語でも
/// `.nv2b` に載っていなければ動的エッジとしてラティスへ入れ、文中の未知語
/// （`なゆたをつかう` の `なゆた`）が Stage 1 で 1 語として分割されるようにする。
fn build_overlay(
    stage1: &Stage1Engine,
    user_dict: &UserDictionary,
    learner: &SemanticLearner,
    prefer_top: bool,
    learning_enabled: bool,
    pos_id: u16,
) -> DecodeOverlay {
    let mut overlay = DecodeOverlay::new(stage1.semantic_dim(), stage1.semantic_vocab());
    let mut seen: std::collections::BTreeSet<(String, String)> = std::collections::BTreeSet::new();

    if learning_enabled {
        // 別読み・同表記が `by_surface` で衝突したときに、採用回数が多く
        // 新しい語が後勝ちで残るように昇順で並べる。
        let mut ordered: Vec<_> = learner.words().iter().collect();
        ordered.sort_by(|a, b| {
            (a.pos_count, a.updated_at, a.reading.as_str(), a.surface.as_str())
                .cmp(&(b.pos_count, b.updated_at, b.reading.as_str(), b.surface.as_str()))
        });
        for word in ordered {
            let base = stage1
                .sem_id_of(&word.reading, &word.surface)
                .filter(|sid| *sid >= 0)
                .and_then(|sid| stage1.semantic_row(sid));
            // 意味ベクトル差分が全ゼロの語は仮想 sem_id を消費せず、
            // 既存 Int8 SIMD カーネルと `.nv2b` 左文脈情報をそのまま使う。
            let vector = if word.has_delta_v() {
                word.effective_vector(base.as_deref())
            } else {
                None
            };
            let delta = word.delta_cost_i32();
            if vector.is_none() && delta == 0 {
                continue;
            }
            // 辞書に載っていない語は、実際に選ばれたことのある語だけ動的エッジにする。
            // 一度も選ばれず敗者として記録されただけの辞書外候補（合成数詞/カタカナ/
            // 英単語等）は注入しない。
            //
            // 読みそのままのひらがな（`星街すいせい` の `すいせい`）は `.nv2b` の
            // エッジではなく t13n の合成で候補に出るため、コスト差分を当てる先が無い。
            // 選ばれた語なら動的エッジとして自分のコストで立てる。
            let in_dict = stage1.contains_pair(&word.reading, &word.surface);
            let chosen_before = word.pos_count > 0 || word.delta_cost < 0.0;
            let dynamic = if in_dict {
                false
            } else if chosen_before || user_dict.pos_of(&word.reading, &word.surface).is_some() {
                true
            } else {
                continue;
            };
            if !seen.insert((word.reading.clone(), word.surface.clone())) {
                continue;
            }
            // 動的エッジの値は差分ではなく実効 `word_cost` なので、基礎コストへ `delta` を足す。
            let cost_or_delta = if dynamic {
                let base_cost = match user_dict.pos_of(&word.reading, &word.surface) {
                    Some(pos) if prefer_top || pos.is_proper() => USER_PINNED_WORD_COST,
                    _ => USER_CONTEXTUAL_WORD_COST,
                };
                (base_cost + delta).clamp(1, 16000)
            } else {
                delta
            };
            overlay.insert_prescaled(
                &word.reading,
                &word.surface,
                cost_or_delta,
                dynamic,
                pos_id,
                vector.as_deref(),
            );
        }
    }

    for entry in user_dict.all_entries_with_pos() {
        let key = (entry.reading.clone(), entry.surface.clone());
        if seen.contains(&key) || stage1.contains_pair(&entry.reading, &entry.surface) {
            continue;
        }
        seen.insert(key);
        let pinned = prefer_top || entry.pos.is_proper();
        let cost = if pinned {
            USER_PINNED_WORD_COST
        } else {
            USER_CONTEXTUAL_WORD_COST
        };
        overlay.insert_prescaled(&entry.reading, &entry.surface, cost, true, pos_id, None);
    }
    overlay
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
        self.convert_with_hints(reading, context, right_context, &DecodeHints::default())
    }

    fn convert_with_hints(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        hints: &DecodeHints<'_>,
    ) -> Vec<String> {
        if reading.is_empty() {
            return Vec::new();
        }
        let result = self.hybrid_paths_with_hints(reading, context, right_context, hints);
        let mut out: Vec<String> = Vec::with_capacity(MAX_SUGGESTIONS);
        let push = |surface: &str, out: &mut Vec<String>| {
            if surface.is_empty() || out.iter().any(|s| s == surface) {
                return;
            }
            out.push(surface.to_string());
        };

        // 読み全体に一致するユーザー辞書語のうち、先頭固定分が最優先
        // （v1 のユーザー辞書弧と同じ扱い）。 文脈優先分は経路の後ろへ回す。
        let (leading, contextual) = self.user_entries_for_span(reading);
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
        for variant in crate::brackets::variants(reading) {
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
            if let Some(surface) = self.english.as_ref().and_then(|e| e.lookup(reading)) {
                push(surface, &mut out);
            }
        }
        // Stage 1 が読めない環境でも読みを落とさない（経路が空・不足時のフォールバック）。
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
        self.segments_with_hints(reading, context, right_context, &DecodeHints::default())
    }

    fn segments_with_hints(
        &self,
        reading: &str,
        context: &str,
        right_context: &str,
        hints: &DecodeHints<'_>,
    ) -> Vec<Segment> {
        if reading.is_empty() {
            return Vec::new();
        }
        let chars: Vec<char> = reading.chars().collect();
        let result = self.hybrid_paths_with_hints(reading, context, right_context, hints);
        let Some(best) = result.paths.first() else {
            // 経路が 1 本も無いときも読みを落とさない。
            return vec![Segment {
                start: 0,
                end: chars.len(),
                candidates: vec![reading.to_string()],
                ambiguous: false,
                ambiguity_score: 0.0,
                matched_reading: None,
            }];
        };
        if best.path.is_empty() {
            return vec![Segment {
                start: 0,
                end: chars.len(),
                candidates: vec![reading.to_string()],
                ambiguous: false,
                ambiguity_score: 0.0,
                matched_reading: None,
            }];
        }

        // ピン留めされた区間（ユーザーが明示的に直した場所）は曖昧ハイライトしない。
        let pinned_spans: Vec<(usize, usize)> = hints
            .pinned_spans
            .iter()
            .map(|pin| (pin.start, pin.end))
            .collect();

        let mut out: Vec<Segment> = Vec::with_capacity(best.path.len());
        for (i, edge) in best.path.iter().enumerate() {
            let start = edge.start.min(chars.len());
            let end = edge.end.clamp(start, chars.len());
            let main_span: String = chars[start..end].iter().collect();
            // 代替読みから採用されたエッジでは、候補引きに代替読みを使う
            // （正しい読みの候補がメニューに出るようにする）。 start/end は
            // 主読み上の文字添字のまま保持する。
            let span: String = edge.matched_reading.clone().unwrap_or(main_span);
            let chosen = if edge.surface.is_empty() {
                span.clone()
            } else {
                edge.surface.clone()
            };
            // 候補一覧は絞らない: 窓（`MAX_CANDIDATES`）を超える分も辞書から引き、
            // `build_segment_candidates` が窓の後ろへ並べる。
            let span_candidates = self.stage1_candidates(&span, SEGMENT_MENU_CANDIDATES);
            let (leading, contextual) = self.user_entries_for_span(&span);
            let english = if self.english_runtime_enabled.load(Ordering::Relaxed) {
                self.english.as_ref().and_then(|e| e.lookup(&span))
            } else {
                None
            };
            // 学習は Stage 1 のコストと意味ベクトルに直接入っているので、
            // 候補の並びは `stage1_candidates` の実効コスト順をそのまま使う。
            let candidates = build_segment_candidates(&SegmentCandidateInput {
                chosen: &chosen,
                reading: &span,
                user_leading: &leading,
                user_contextual: &contextual,
                english,
                span_candidates: &span_candidates,
                bonus: None,
                limit: SEGMENT_MENU_CANDIDATES,
            });

            // ユーザー辞書で固定されているか、ピン留めされた区間か、
            // 代替読みから採用された場合は曖昧ハイライトしない。
            let is_pinned = pinned_spans
                .iter()
                .any(|&(ps, pe)| ps == start && pe == end);
            let user_pinned = leading.contains(&chosen)
                || contextual.contains(&chosen)
                || is_pinned
                || edge.matched_reading.is_some();
            let mode = match &result.stage2 {
                Stage2State::Refined { err_probs, .. } => {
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
                matched_reading: edge.matched_reading.clone(),
            });
        }
        out
    }

    fn candidates_for(&self, reading: &str) -> Vec<String> {
        if reading.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        let push = |surface: &str, out: &mut Vec<String>| {
            if surface.is_empty() || out.iter().any(|s| s == surface) {
                return;
            }
            out.push(surface.to_string());
        };
        let (leading, contextual) = self.user_entries_for_span(reading);
        for surface in &leading {
            push(surface, &mut out);
        }
        if self.english_runtime_enabled.load(Ordering::Relaxed) {
            if let Some(surface) = self.english.as_ref().and_then(|e| e.lookup(reading)) {
                push(surface, &mut out);
            }
        }
        for candidate in self.stage1_candidates(reading, CANDIDATES_FOR_READING) {
            push(&candidate.surface, &mut out);
        }
        for surface in &contextual {
            push(surface, &mut out);
        }
        // 括弧だけの読みは、同じ種類の別表記を候補に並べる（#53）。
        for variant in crate::brackets::variants(reading) {
            push(&variant, &mut out);
        }
        push(&hira2kata(reading), &mut out);
        if let Some(numeral) = crate::numeral::parse_compound(reading) {
            push(&numeral, &mut out);
        }
        push(reading, &mut out);
        out
    }

    fn learn(&self, context: &str, reading: &str, candidates: &[String], chosen: usize) {
        self.learn_choice(context, "", reading, candidates, chosen);
    }

    fn learn_with_right_context(
        &self,
        context: &str,
        right_context: &str,
        reading: &str,
        candidates: &[String],
        chosen: usize,
        _touched: bool,
    ) {
        self.learn_choice(context, right_context, reading, candidates, chosen);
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
        !is_known_system_word(&self.stage1, self.english.as_ref(), reading, surface)
    }

    fn remember_user_entry(&self, reading: &str, surface: &str) {
        let promoted = {
            let mut dict = self.lock_user_dict();
            let promoted = dict.promote(reading, surface);
            if promoted {
                if let Err(e) = dict.save() {
                    tracing::warn!("failed to persist remembered user entry: {e}");
                }
            }
            promoted
        };
        if promoted {
            self.rebuild_overlay();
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
    }

    #[test]
    fn hybrid_result_empty_has_no_paths() {
        let empty = HybridResult::empty();
        assert!(empty.paths.is_empty());
        assert!(!empty.stage2.is_refined());
    }

    impl Stage2State {
        fn is_refined(&self) -> bool {
            matches!(self, Stage2State::Refined { .. })
        }
    }
}
