//! 確定結果からの意味ベクトル・基礎コスト学習（`SemanticLearner`）。
//!
//! Stage 1（`nayuta-decoder`）が文脈から作る 128 次元の文脈ベクトル `c` を教師
//! 信号に使い、語 `(読み, 表記)` ごとに次の 2 つを持つ。
//!
//! * `delta_v` — 意味ベクトルの差分。静的ベクトルを持つ既知語は
//!   `normalize(v0 + dv)`、持たない未知語は `dv / max(|dv|, TAU_V)` で実効値になる。
//! * `delta_cost` — 基礎コスト（Mozc の `word_cost`）の差分。
//!
//! 更新は**誤り駆動**で、1 位以外を選び直したときだけ動かす。 1 位のまま確定した
//! 既知語は一切触らない（エコーチェンバー防止）。 ただし静的ベクトルを持たない
//! 未知語だけは、登録直後の数回に限り文中確定でも正例 EMA を回して意味を育てる。
//!
//! 保存先は `<data_dir>/semantic_learner.json`。 ベクトルは IEEE-754 `f16` の
//! 16 進文字列で持つので、外部クレートを足さずに済み、Int8 量子化のような丸め
//! 潰れも起きない。

use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};

/// 保存形式の ID。
pub const STATE_KIND: &str = "nayuta-semantic-learner";
/// 旧 `ChoiceLearner` の保存形式 ID（取り込み時に片道移行する）。
pub const LEGACY_STATE_KIND: &str = "nayuta-choice-learner";
/// 旧 v1（`scorer.onnx` 依存）の保存形式 ID。安全に拒否する。
pub const REJECTED_STATE_KIND: &str = "nayuta-online-learner";
/// 保存形式のバージョン。
pub const STATE_VERSION: u32 = 1;

/// 保持する語数の上限。
pub const MAX_ENTRIES: usize = 4096;
/// 訂正時のベクトル学習率。
pub const ETA_V: f32 = 0.35;
/// 未知語ウォームアップの学習率。
pub const ETA_WARM: f32 = 0.25;
/// 負例（1 位だった語）を押し返す比率。
pub const BETA: f32 = 0.35;
/// ベクトル更新ごとの減衰（使わない偏りが元の `ruri-v3` へ戻る）。
pub const LAMBDA_V: f32 = 0.01;
/// コスト更新ごとの減衰。
pub const LAMBDA_B: f32 = 0.02;
/// `v0 = 0` の語を正規化するときの下限ノルム。
pub const TAU_V: f32 = 0.35;
/// これ以上コサイン差がついていればベクトルを回さない。
pub const M_MAX: f64 = 0.60;
/// `|delta_v|` の上限（既知語・未知語・負例）。
pub const R_KNOWN: f32 = 1.2;
pub const R_UNK: f32 = 1.5;
pub const R_LOSE: f32 = 0.8;
/// 文脈なし 1 回の訂正で動かすコスト（Mozc 単位）。
pub const DELTA_B_BASE: f32 = 280.0;
/// `delta_cost` の上下限。
pub const B_MIN: f32 = -1200.0;
pub const B_MAX: f32 = 800.0;
/// ウォームアップを止める確定回数。
pub const WARMUP_COUNT: u32 = 5;
/// ベクトル更新を始める文脈信頼度。
pub const GAMMA_MIN: f32 = 0.05;
/// ウォームアップを始める文脈信頼度。
pub const WARMUP_GAMMA: f32 = 0.25;
/// 学習語として受け付ける読み・表記の最大文字数。
const MAX_FIELD_CHARS: usize = 64;
/// 旧 `choice_learner.json` 1 回分の移行コスト。
const MIGRATION_STEP: f32 = 120.0;
/// 旧形式から移行するコストの下限。
const MIGRATION_MAX: f32 = 600.0;

/// 1 語ぶんの学習状態。
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedWord {
    /// 読み。
    pub reading: String,
    /// 表記。
    pub surface: String,
    /// 意味ベクトルの差分（`dim` 次元）。
    pub delta_v: Vec<f32>,
    /// 基礎コストの差分（Mozc 単位）。
    pub delta_cost: f32,
    /// 正例として選ばれた回数。
    pub pos_count: u32,
    /// 負例として押し返した回数。
    pub neg_count: u32,
    /// 最後に更新した時刻（UNIX ミリ秒）。
    pub updated_at: u64,
}

impl LearnedWord {
    /// コストへ足す整数値（`delta_cost` の丸め・クランプ後）。
    pub fn delta_cost_i32(&self) -> i32 {
        self.delta_cost.round().clamp(B_MIN, B_MAX) as i32
    }

    /// 意味ベクトル差分が非ゼロか。
    pub fn has_delta_v(&self) -> bool {
        self.delta_v.iter().any(|v| *v != 0.0)
    }

    /// 実効ベクトル `v~`。
    ///
    /// `base` は静的辞書のベクトル（`sem_id >= 0` のときだけ渡ってくる）。
    /// 無い場合は「学習で得た意味だけ」の語として、`TAU_V` でソフトに正規化する。
    pub fn effective_vector(&self, base: Option<&[f32]>) -> Option<Vec<f32>> {
        if self.delta_v.is_empty() {
            return base.map(<[f32]>::to_vec);
        }
        match base {
            Some(base) if base.len() == self.delta_v.len() => {
                let mut sum: Vec<f32> = base
                    .iter()
                    .zip(self.delta_v.iter())
                    .map(|(b, d)| b + d)
                    .collect();
                let norm = l2_norm(&sum);
                if norm <= 1e-6 {
                    return Some(base.to_vec());
                }
                for value in sum.iter_mut() {
                    *value /= norm;
                }
                Some(sum)
            }
            _ => {
                let norm = l2_norm(&self.delta_v);
                if norm < 1e-4 {
                    return None;
                }
                let divisor = norm.max(TAU_V);
                Some(self.delta_v.iter().map(|v| v / divisor).collect())
            }
        }
    }
}

/// 保存形式の 1 語。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticEntry {
    pub reading: String,
    pub surface: String,
    #[serde(default, rename = "deltaCost")]
    pub delta_cost: f32,
    /// `f16` のリトルエンディアン 16 進文字列（零ベクトルなら省略）。
    #[serde(default, rename = "dvF16")]
    pub dv_f16: Option<String>,
    #[serde(default, rename = "posCount")]
    pub pos_count: u32,
    #[serde(default, rename = "negCount")]
    pub neg_count: u32,
    #[serde(default, rename = "updatedAt")]
    pub updated_at: u64,
}

/// 保存形式（JSON）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticLearnerState {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u32,
    pub dim: usize,
    #[serde(rename = "updateCount")]
    pub update_count: u64,
    #[serde(default)]
    pub entries: Vec<SemanticEntry>,
}

/// 1 件の訂正を学習する材料。
#[derive(Debug)]
pub struct Correction<'a> {
    /// 選ばれた語（正例）。
    pub winner: &'a str,
    /// 選ばれた語の静的ベクトル（`.nv2b` に無ければ `None`）。
    pub winner_base: Option<&'a [f32]>,
    /// 1 位だった語（負例。読みそのままなら押し返さない）。
    pub loser: Option<&'a str>,
    /// 1 位だった語の静的ベクトル。
    pub loser_base: Option<&'a [f32]>,
    /// 1 位が読みそのもの（未変換のひらがな）か。
    pub loser_is_reading: bool,
    /// `(文脈ベクトル, 信頼度)`。
    pub context: Option<(&'a [f32], f32)>,
}

/// 確定結果から意味ベクトルと基礎コストを学ぶ学習器。
pub struct SemanticLearner {
    path: Option<PathBuf>,
    dim: usize,
    words: Vec<LearnedWord>,
    update_count: u64,
}

impl fmt::Debug for SemanticLearner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SemanticLearner")
            .field("path", &self.path)
            .field("dim", &self.dim)
            .field("words", &self.words.len())
            .field("update_count", &self.update_count)
            .finish()
    }
}

impl SemanticLearner {
    /// 空の学習器を作る。
    pub fn new(path: Option<PathBuf>, dim: usize) -> Self {
        SemanticLearner {
            path,
            dim,
            words: Vec::new(),
            update_count: 0,
        }
    }

    /// `semantic_learner.json` を読む。
    ///
    /// 未作成で同じディレクトリに旧 `choice_learner.json` があれば、そこから
    /// 片道移行した状態で始める（元ファイルは消さない）。
    pub fn load(path: impl AsRef<Path>, dim: usize) -> Self {
        let path = path.as_ref().to_path_buf();
        let mut learner = SemanticLearner::new(Some(path.clone()), dim);
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                if !learner.import_json(&text) {
                    tracing::info!(
                        "ignoring incompatible semantic learner state at {}",
                        path.display()
                    );
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if let Some(parent) = path.parent() {
                    let legacy = parent.join("choice_learner.json");
                    if legacy.exists() {
                        learner.migrate_from_legacy(&legacy);
                    }
                }
            }
            Err(e) => tracing::warn!("failed to read {}: {e}", path.display()),
        }
        learner
    }

    /// 旧 `choice_learner.json` の選択回数を初期 `delta_cost` へ片道移行する。
    fn migrate_from_legacy(&mut self, path: &Path) {
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            return;
        };
        if value.get("type").and_then(|v| v.as_str()) != Some(LEGACY_STATE_KIND) {
            return;
        }
        let Some((words, total)) = parse_legacy_words(&value, self.dim) else {
            return;
        };
        if !words.is_empty() {
            tracing::info!(
                "migrated {} choices from {} into the semantic learner",
                words.len(),
                path.display()
            );
            self.words = words;
            self.update_count = total;
            self.evict_if_needed();
        }
    }

    /// 永続化先。
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// 意味空間の次元。
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 学習済みの語数。
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// 学習が空か。
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// 確定・ウォームアップで更新した累計回数。
    pub fn update_count(&self) -> u64 {
        self.update_count
    }

    /// 学習済みの語（テスト・オーバーレイ構築用）。
    pub fn words(&self) -> &[LearnedWord] {
        &self.words
    }

    /// `(読み, 表記)` の学習状態。
    pub fn word(&self, reading: &str, surface: &str) -> Option<&LearnedWord> {
        self.find(reading, surface)
    }

    fn find(&self, reading: &str, surface: &str) -> Option<&LearnedWord> {
        self.words
            .iter()
            .find(|w| w.reading == reading && w.surface == surface)
    }

    fn ensure(&mut self, reading: &str, surface: &str, now: u64) -> &mut LearnedWord {
        if let Some(pos) = self
            .words
            .iter()
            .position(|w| w.reading == reading && w.surface == surface)
        {
            return &mut self.words[pos];
        }
        self.words.push(LearnedWord {
            reading: reading.to_string(),
            surface: surface.to_string(),
            delta_v: vec![0.0; self.dim],
            delta_cost: 0.0,
            pos_count: 0,
            neg_count: 0,
            updated_at: now,
        });
        self.words.last_mut().expect("just pushed")
    }

    /// 訂正 1 件（1 位以外を選び直した）を学習し、永続化する。
    ///
    /// 実際に更新・保存したら `true`。 文脈が濃い（`gamma` が大きい）ときは
    /// 意味ベクトルを主に動かし、文脈が薄いときは基礎コストを主に動かす。
    ///
    /// 読みそのままのひらがな（`星街すいせい` の `すいせい` のような人名表記）も、
    /// 選び直された訂正なら表記として学習する。 1 位のまま確定しただけのひらがなは
    /// 変換していないだけなので、[`Self::record_usage`] 側で除外する。
    pub fn record_correction(&mut self, reading: &str, update: Correction<'_>) -> Result<bool> {
        let reading = reading.trim();
        let winner = update.winner.trim();
        if !acceptable(reading, winner) {
            return Ok(false);
        }
        let now = now_millis();
        let gamma = update
            .context
            .map_or(0.0f32, |(_, g)| g.clamp(0.0, 1.0));

        // 1. 意味ベクトル（濃い文脈のときだけ）。
        if let Some((context, _)) = update.context.filter(|_| gamma > GAMMA_MIN) {
            let margin = self.margin(
                context,
                reading,
                winner,
                update.winner_base,
                update.loser.map(|loser| (reading, loser, update.loser_base)),
            );
            let hinge = (1.0 - margin / M_MAX).clamp(0.0, 1.0) as f32;
            let step = ETA_V * gamma * hinge;
            if step > 0.0 {
                let limit = if update.winner_base.is_some() {
                    R_KNOWN
                } else {
                    R_UNK
                };
                {
                    let entry = self.ensure(reading, winner, now);
                    axpy(&mut entry.delta_v, 1.0 - LAMBDA_V, context, step);
                    clip_norm(&mut entry.delta_v, limit);
                    entry.pos_count = entry.pos_count.saturating_add(1);
                    entry.updated_at = now;
                }
                if let Some(loser) = update.loser.filter(|_| !update.loser_is_reading) {
                    if acceptable_choice(reading, loser) {
                        let entry = self.ensure(reading, loser, now);
                        axpy(&mut entry.delta_v, 1.0 - LAMBDA_V, context, -BETA * step);
                        clip_norm(&mut entry.delta_v, R_LOSE);
                        entry.neg_count = entry.neg_count.saturating_add(1);
                        entry.updated_at = now;
                    }
                }
            }
        }

        // 2. 基礎コスト（訂正なら必ず動かす。文脈が濃いほど控えめに）。
        let eta_b = DELTA_B_BASE * (1.0 - 0.65 * gamma);
        {
            let entry = self.ensure(reading, winner, now);
            entry.delta_cost =
                (entry.delta_cost * (1.0 - LAMBDA_B) - eta_b).clamp(B_MIN, B_MAX);
            entry.updated_at = now;
        }
        if let Some(loser) = update.loser.filter(|_| !update.loser_is_reading) {
            if acceptable_choice(reading, loser) {
                let entry = self.ensure(reading, loser, now);
                entry.delta_cost = (entry.delta_cost * (1.0 - LAMBDA_B) + BETA * eta_b)
                    .clamp(B_MIN, B_MAX);
                entry.updated_at = now;
            }
        }

        self.update_count = self.update_count.saturating_add(1);
        self.evict_if_needed();
        self.save()?;
        Ok(true)
    }

    /// 未知語ウォームアップ（1 位のまま確定した静的ベクトル無しの語）。
    ///
    /// 学習したら `true`。 既知語・上限に達した語・薄い文脈では何もしない。
    pub fn record_usage(
        &mut self,
        reading: &str,
        surface: &str,
        context: Option<(&[f32], f32)>,
        indexed: bool,
    ) -> Result<bool> {
        if indexed {
            return Ok(false);
        }
        let reading = reading.trim();
        let surface = surface.trim();
        // 1 位のまま確定したひらがなは、変換しなかっただけなので育てない。
        if !acceptable_choice(reading, surface) {
            return Ok(false);
        }
        let Some((vector, gamma)) = context else {
            return Ok(false);
        };
        let gamma = gamma.clamp(0.0, 1.0);
        if gamma < WARMUP_GAMMA {
            return Ok(false);
        }
        let pos_count = self.find(reading, surface).map_or(0, |w| w.pos_count);
        if pos_count >= WARMUP_COUNT {
            return Ok(false);
        }
        let now = now_millis();
        {
            let entry = self.ensure(reading, surface, now);
            axpy(&mut entry.delta_v, 1.0 - LAMBDA_V, vector, ETA_WARM * gamma);
            clip_norm(&mut entry.delta_v, R_UNK);
            entry.pos_count = entry.pos_count.saturating_add(1);
            entry.updated_at = now;
        }
        self.update_count = self.update_count.saturating_add(1);
        self.evict_if_needed();
        self.save()?;
        Ok(true)
    }

    /// 現在の類似度マージン `c·v~win - c·v~lose`。
    fn margin(
        &self,
        context: &[f32],
        reading: &str,
        winner: &str,
        winner_base: Option<&[f32]>,
        loser: Option<(&str, &str, Option<&[f32]>)>,
    ) -> f64 {
        let Some(winner_vector) = self.effective_of(reading, winner, winner_base) else {
            return 0.0;
        };
        let win = dot(context, &winner_vector);
        let lose = loser
            .and_then(|(r, s, base)| self.effective_of(r, s, base))
            .map_or(0.0, |vector| dot(context, &vector));
        (win - lose) as f64
    }

    fn effective_of(
        &self,
        reading: &str,
        surface: &str,
        base: Option<&[f32]>,
    ) -> Option<Vec<f32>> {
        match self.find(reading, surface) {
            Some(entry) => entry.effective_vector(base),
            None => base.map(<[f32]>::to_vec),
        }
    }

    /// 語の学習状態を消す（辞書から消した語の連動削除）。 消せたら `true`。
    pub fn forget(&mut self, reading: &str, surface: &str) -> bool {
        let before = self.words.len();
        self.words
            .retain(|w| !(w.reading == reading && w.surface == surface));
        self.words.len() != before
    }

    /// 学習状態を消し、空の状態を永続化する。
    pub fn reset(&mut self) -> Result<()> {
        self.words.clear();
        self.update_count = 0;
        self.save()
    }

    /// JSON 文字列として書き出す。
    pub fn to_json(&self) -> String {
        let entries = self
            .words
            .iter()
            .map(|word| SemanticEntry {
                reading: word.reading.clone(),
                surface: word.surface.clone(),
                delta_cost: word.delta_cost,
                dv_f16: encode_vector(&word.delta_v),
                pos_count: word.pos_count,
                neg_count: word.neg_count,
                updated_at: word.updated_at,
            })
            .collect();
        let state = SemanticLearnerState {
            kind: STATE_KIND.to_string(),
            version: STATE_VERSION,
            dim: self.dim,
            update_count: self.update_count,
            entries,
        };
        serde_json::to_string(&state).unwrap_or_else(|_| "{}".to_string())
    }

    /// [`SemanticLearner::to_json`] の別名（デーモン RPC 互換）。
    pub fn export_json(&self) -> String {
        self.to_json()
    }

    /// JSON を取り込む。成功したら `true`。
    ///
    /// 旧 `nayuta-choice-learner` は選択回数から初期コストへ片道移行して受理する。
    /// 旧 v1 `nayuta-online-learner`（`scorer.onnx` の `phi` 依存）は `false` を
    /// 返して状態を変えない。
    pub fn import_json(&mut self, json: &str) -> bool {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(json) else {
            return false;
        };
        match value.get("type").and_then(|v| v.as_str()) {
            Some(STATE_KIND) => self.import_state(value),
            Some(LEGACY_STATE_KIND) => self.import_legacy(value),
            Some(REJECTED_STATE_KIND) => {
                tracing::info!(
                    "旧 nayuta-online-learner 形式は v2 では取り込めません（semantic learner へ移行済み）"
                );
                false
            }
            _ => false,
        }
    }

    fn import_state(&mut self, value: serde_json::Value) -> bool {
        let Ok(state) = serde_json::from_value::<SemanticLearnerState>(value) else {
            return false;
        };
        if state.version > STATE_VERSION {
            return false;
        }
        if state.dim != 0 && self.dim != 0 && state.dim != self.dim {
            tracing::warn!(
                "semantic learner dim mismatch ({:?} vs {}); ignoring",
                state.dim,
                self.dim
            );
            return false;
        }
        let dim = if self.dim == 0 { state.dim } else { self.dim };
        self.dim = dim;
        let mut dedup: Vec<LearnedWord> = Vec::with_capacity(state.entries.len());
        let mut index_by_key: std::collections::HashMap<(String, String), usize> =
            std::collections::HashMap::with_capacity(state.entries.len());
        for entry in state.entries {
            if !acceptable(&entry.reading, &entry.surface) {
                continue;
            }
            let word = LearnedWord {
                reading: entry.reading,
                surface: entry.surface,
                delta_v: decode_vector(entry.dv_f16.as_deref(), dim),
                delta_cost: entry.delta_cost.clamp(B_MIN, B_MAX),
                pos_count: entry.pos_count,
                neg_count: entry.neg_count,
                updated_at: entry.updated_at,
            };
            let key = (word.reading.clone(), word.surface.clone());
            if let Some(&idx) = index_by_key.get(&key) {
                if word.updated_at >= dedup[idx].updated_at {
                    dedup[idx] = word;
                }
            } else {
                index_by_key.insert(key, dedup.len());
                dedup.push(word);
            }
        }
        self.words = dedup;
        self.evict_if_needed();
        self.update_count = state
            .update_count
            .max(self.words.iter().map(|w| w.pos_count as u64).sum());
        true
    }

    fn import_legacy(&mut self, value: serde_json::Value) -> bool {
        let Some((words, total)) = parse_legacy_words(&value, self.dim) else {
            return false;
        };
        self.words = words;
        self.evict_if_needed();
        self.update_count = total;
        true
    }

    /// 現在の状態を原子的に書き出す。
    pub fn save(&self) -> Result<()> {
        let Some(path) = self.path.as_ref() else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| EngineError::io(parent, e))?;
            }
        }
        let directory = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut temp = tempfile::Builder::new()
            .prefix(".semantic_learner")
            .suffix(".tmp")
            .tempfile_in(&directory)
            .map_err(|e| EngineError::io(&directory, e))?;
        temp.write_all(self.to_json().as_bytes())
            .map_err(|e| EngineError::io(temp.path(), e))?;
        temp.flush().map_err(|e| EngineError::io(temp.path(), e))?;
        temp.as_file()
            .sync_all()
            .map_err(|e| EngineError::io(temp.path(), e))?;
        temp.persist(path)
            .map_err(|e| EngineError::io(path, e.error))?;
        Ok(())
    }

    /// 上限を超えた分を最終更新の古い順に 1/16 ずつ捨てる。
    fn evict_if_needed(&mut self) {
        if self.words.len() <= MAX_ENTRIES {
            return;
        }
        self.words.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.pos_count.cmp(&b.pos_count))
        });
        let keep = MAX_ENTRIES - MAX_ENTRIES / 16;
        self.words.truncate(keep);
    }
}

/// 旧 `nayuta-choice-learner` JSON の文脈別エントリを `(読み, 表記)` ごとに合算する。
fn parse_legacy_words(value: &serde_json::Value, dim: usize) -> Option<(Vec<LearnedWord>, u64)> {
    let entries = value.get("entries").and_then(|v| v.as_array())?;
    let now = now_millis();
    let mut merged: indexmap::IndexMap<(String, String), (u32, u64)> = indexmap::IndexMap::new();
    for entry in entries {
        let Some(reading) = entry.get("reading").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(surface) = entry.get("chosen").and_then(|v| v.as_str()) else {
            continue;
        };
        if !acceptable_choice(reading, surface) {
            continue;
        }
        let count = entry.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
        if count == 0 {
            continue;
        }
        let count = count.min(u32::MAX as u64) as u32;
        let updated_at = entry
            .get("updatedAt")
            .and_then(|v| v.as_u64())
            .filter(|&ts| ts > 0)
            .unwrap_or(now);
        merged
            .entry((reading.to_string(), surface.to_string()))
            .and_modify(|(total, ts)| {
                *total = total.saturating_add(count);
                *ts = (*ts).max(updated_at);
            })
            .or_insert((count, updated_at));
    }
    let words: Vec<LearnedWord> = merged
        .into_iter()
        .map(|((reading, surface), (count, updated_at))| LearnedWord {
            reading,
            surface,
            delta_v: vec![0.0; dim],
            delta_cost: -(MIGRATION_STEP * count as f32).min(MIGRATION_MAX),
            pos_count: count,
            neg_count: 0,
            updated_at,
        })
        .collect();
    let total = words.iter().map(|w| w.pos_count as u64).sum();
    Some((words, total))
}

/// 学習対象として妥当な `(読み, 表記)` か。
///
/// 空・長すぎる入力は学習しない。 読みそのままのひらがなも、選び直された
/// 訂正なら表記として学習できるので、ここでは弾かない。
fn acceptable(reading: &str, surface: &str) -> bool {
    !reading.is_empty()
        && !surface.is_empty()
        && reading.chars().count() <= MAX_FIELD_CHARS
        && surface.chars().count() <= MAX_FIELD_CHARS
}

/// 変換結果として妥当な `(読み, 表記)` か。
///
/// 読みそのままのひらがな（未変換）は「変換しなかった」選択なので、
/// 負例・ウォームアップ・旧形式の移行からは外す。 ただし人名のように
/// ひらがな表記を意図して選び直した訂正は [`acceptable`] 側で拾う。
fn acceptable_choice(reading: &str, surface: &str) -> bool {
    acceptable(reading, surface) && reading != surface
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn l2_norm(vector: &[f32]) -> f32 {
    vector.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

/// `dst = decay * dst + step * src`
fn axpy(dst: &mut [f32], decay: f32, src: &[f32], step: f32) {
    for (target, value) in dst.iter_mut().zip(src.iter()) {
        *target = decay * *target + step * *value;
    }
}

fn clip_norm(vector: &mut [f32], limit: f32) {
    let norm = l2_norm(vector);
    if norm > limit && norm > 0.0 {
        let scale = limit / norm;
        for value in vector.iter_mut() {
            *value *= scale;
        }
    }
}

/// `f32` の列を `f16` のリトルエンディアン 16 進文字列にする（零なら `None`）。
fn encode_vector(vector: &[f32]) -> Option<String> {
    if vector.is_empty() || vector.iter().all(|v| *v == 0.0) {
        return None;
    }
    let mut out = String::with_capacity(vector.len() * 4);
    for value in vector {
        let bits = f32_to_f16(*value);
        out.push_str(&format!("{bits:04x}"));
    }
    Some(out)
}

/// [`encode_vector`] の逆。壊れた文字列は零ベクトルとして扱う。
fn decode_vector(hex: Option<&str>, dim: usize) -> Vec<f32> {
    let Some(hex) = hex else {
        return vec![0.0; dim];
    };
    if dim == 0 || hex.len() != dim * 4 {
        return vec![0.0; dim];
    }
    let mut out = Vec::with_capacity(dim);
    for chunk in 0..dim {
        let slice = &hex[chunk * 4..chunk * 4 + 4];
        match u16::from_str_radix(slice, 16) {
            Ok(bits) => out.push(f16_to_f32(bits)),
            Err(_) => return vec![0.0; dim],
        }
    }
    out
}

/// `f32` → IEEE-754 binary16（最近接偶数丸め）。
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        // inf / NaN
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let exp = exponent - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        // subnormal（half の最小は 2^-24）
        if exp < -10 {
            return sign;
        }
        let mantissa = mantissa | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut half = (mantissa >> shift) as u16;
        let remainder = mantissa & ((1 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && (half & 1) == 1) {
            half += 1;
        }
        return sign | half;
    }
    let mut half = (mantissa >> 13) as u16;
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && (half & 1) == 1) {
        half += 1;
        if half == 0x400 {
            return sign | (((exp + 1) as u16) << 10);
        }
    }
    sign | ((exp as u16) << 10) | half
}

/// IEEE-754 binary16 → `f32`。
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let mantissa = (bits & 0x3ff) as f32;
    if exponent == 0 {
        sign * mantissa * (2.0f32).powi(-24)
    } else if exponent == 0x1f {
        if mantissa == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + mantissa / 1024.0) * (2.0f32).powi(exponent - 15)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_learner() -> SemanticLearner {
        SemanticLearner::new(None, 4)
    }

    fn context(values: [f32; 4], gamma: f32) -> (Vec<f32>, f32) {
        (values.to_vec(), gamma)
    }

    #[test]
    fn f16_round_trip_is_exact_for_representable_values() {
        for value in [0.0, 1.0, -0.5, 0.25, 2.0, -3.0] {
            let back = f16_to_f32(f32_to_f16(value));
            assert!((back - value).abs() < 1e-6, "{value} -> {back}");
        }
        // 学習で出る程度の小さい値は 0.1% 以内で往復する。
        for value in [0.001, 0.0123, -0.0456, 0.35] {
            let back = f16_to_f32(f32_to_f16(value));
            assert!(
                ((back - value) / value).abs() < 1e-3,
                "{value} -> {back}"
            );
        }
        // subnormal も潰れない。
        let tiny = f16_to_f32(f32_to_f16(1e-6));
        assert!(tiny > 0.0 && tiny < 1e-5);
    }

    #[test]
    fn a_correction_moves_the_context_vector_and_the_cost() {
        let mut learner = empty_learner();
        let (vector, gamma) = context([1.0, 0.0, 0.0, 0.0], 0.96);
        learner
            .record_correction(
                "きしゃ",
                Correction {
                    winner: "汽車",
                    winner_base: None,
                    loser: Some("記者"),
                    loser_base: None,
                    loser_is_reading: false,
                    context: Some((&vector, gamma)),
                },
            )
            .unwrap();
        assert_eq!(learner.update_count(), 1);
        let winner = learner.word("きしゃ", "汽車").unwrap();
        assert!(winner.delta_v[0] > 0.0);
        assert!((winner.delta_cost + DELTA_B_BASE * (1.0 - 0.65 * gamma)).abs() < 1e-3);
        let loser = learner.word("きしゃ", "記者").unwrap();
        assert!(loser.delta_v[0] < 0.0);
        assert!(loser.delta_cost > 0.0);
        // 未知語でも濃い文脈なら単位長近くまで立ち上がる。
        let effective = winner.effective_vector(None).unwrap();
        assert!(l2_norm(&effective) > 0.5);
    }

    #[test]
    fn a_thin_context_only_moves_the_base_cost() {
        let mut learner = empty_learner();
        learner
            .record_correction(
                "さいとう",
                Correction {
                    winner: "齋藤",
                    winner_base: None,
                    loser: Some("斎藤"),
                    loser_base: None,
                    loser_is_reading: false,
                    context: None,
                },
            )
            .unwrap();
        let winner = learner.word("さいとう", "齋藤").unwrap();
        assert_eq!(winner.delta_v, vec![0.0; 4]);
        assert!((winner.delta_cost + DELTA_B_BASE).abs() < 1e-3);
    }

    #[test]
    fn a_kana_surface_is_learned_when_it_is_chosen_over_the_conversion() {
        // `星街すいせい` の `すいせい` のように、ひらがなのままが正解の人名がある。
        let mut learner = empty_learner();
        learner
            .record_correction(
                "すいせい",
                Correction {
                    winner: "すいせい",
                    winner_base: None,
                    loser: Some("水星"),
                    loser_base: None,
                    loser_is_reading: false,
                    context: None,
                },
            )
            .unwrap();
        let winner = learner.word("すいせい", "すいせい").unwrap();
        assert!((winner.delta_cost + DELTA_B_BASE).abs() < 1e-3);
        assert_eq!(winner.delta_v, vec![0.0; 4]);
        // 1 位だった漢字表記は押し返す。
        assert!(learner.word("すいせい", "水星").unwrap().delta_cost > 0.0);
    }

    #[test]
    fn a_kana_surface_is_never_warmed_up_nor_pushed_down() {
        let mut learner = empty_learner();
        let (vector, gamma) = context([0.0, 1.0, 0.0, 0.0], 0.8);
        // 1 位のまま確定しただけのひらがなは何も残さない。
        assert!(!learner
            .record_usage("すいせい", "すいせい", Some((&vector, gamma)), false)
            .unwrap());
        assert!(learner.is_empty());

        // 1 位がひらがなで別表記を選んでも、ひらがな側は負例にしない。
        learner
            .record_correction(
                "すいせい",
                Correction {
                    winner: "彗星",
                    winner_base: None,
                    loser: Some("すいせい"),
                    loser_base: None,
                    loser_is_reading: false,
                    context: None,
                },
            )
            .unwrap();
        assert!(learner.word("すいせい", "彗星").is_some());
        assert!(learner.word("すいせい", "すいせい").is_none());
    }

    #[test]
    fn warm_up_only_touches_unindexed_words_and_stops_after_five_times() {
        let mut learner = empty_learner();
        let (vector, gamma) = context([0.0, 1.0, 0.0, 0.0], 0.8);
        // 既知語はウォームアップしない。
        assert!(!learner
            .record_usage("たろう", "太郎", Some((&vector, gamma)), true)
            .unwrap());
        assert!(learner.is_empty());
        for expected in 1..=WARMUP_COUNT {
            assert!(learner
                .record_usage("たろう", "太郎", Some((&vector, gamma)), false)
                .unwrap());
            assert_eq!(learner.word("たろう", "太郎").unwrap().pos_count, expected);
        }
        assert!(!learner
            .record_usage("たろう", "太郎", Some((&vector, gamma)), false)
            .unwrap());
        // 薄い文脈では育てない。
        assert!(!learner
            .record_usage("はなこ", "花子", Some((&vector, 0.1)), false)
            .unwrap());
    }

    #[test]
    fn state_round_trips_through_json() {
        let mut learner = empty_learner();
        let (vector, gamma) = context([0.6, 0.8, 0.0, 0.0], 0.9);
        learner
            .record_correction(
                "きしゃ",
                Correction {
                    winner: "汽車",
                    winner_base: None,
                    loser: Some("記者"),
                    loser_base: None,
                    loser_is_reading: false,
                    context: Some((&vector, gamma)),
                },
            )
            .unwrap();
        let json = learner.to_json();
        assert!(json.contains(STATE_KIND));
        assert!(json.contains("dvF16"));
        let mut other = empty_learner();
        assert!(other.import_json(&json));
        assert_eq!(other.update_count(), 1);
        let original = learner.word("きしゃ", "汽車").unwrap();
        let restored = other.word("きしゃ", "汽車").unwrap();
        for (a, b) in original.delta_v.iter().zip(restored.delta_v.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
        assert!((original.delta_cost - restored.delta_cost).abs() < 1e-3);
    }

    #[test]
    fn the_legacy_choice_format_is_migrated_and_the_v1_format_is_rejected() {
        let legacy = r#"{"type":"nayuta-choice-learner","version":1,"updateCount":5,"entries":[
            {"previous":"","reading":"きょう","chosen":"京","count":2,"updatedAt":1},
            {"previous":"の","reading":"きょう","chosen":"京","count":3,"updatedAt":10}
        ]}"#;
        let mut learner = empty_learner();
        assert!(learner.import_json(legacy));
        // 文脈別の重複エントリは 1 語に合算される。
        assert_eq!(learner.len(), 1);
        let word = learner.word("きょう", "京").unwrap();
        assert_eq!(word.pos_count, 5);
        assert_eq!(word.updated_at, 10);
        assert!((word.delta_cost + MIGRATION_MAX).abs() < 1e-3);

        let mut other = empty_learner();
        let rejected = r#"{"type":"nayuta-online-learner","version":1,"w":[1.0]}"#;
        assert!(!other.import_json(rejected));
        assert!(other.is_empty());
    }

    #[test]
    fn persistence_and_reset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("semantic_learner.json");
        let mut learner = SemanticLearner::load(&path, 4);
        assert!(learner.is_empty());
        learner
            .record_correction(
                "きょう",
                Correction {
                    winner: "京",
                    winner_base: None,
                    loser: Some("今日"),
                    loser_base: None,
                    loser_is_reading: false,
                    context: None,
                },
            )
            .unwrap();
        let reloaded = SemanticLearner::load(&path, 4);
        // 正例（京）と負例（今日）の 2 語が残る。
        assert_eq!(reloaded.len(), 2);
        assert!(reloaded.word("きょう", "京").is_some());
        assert!(reloaded.word("きょう", "今日").is_some());
        learner.reset().unwrap();
        assert!(SemanticLearner::load(&path, 4).is_empty());
    }

    #[test]
    fn an_existing_choice_learner_file_is_migrated_on_first_load() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("choice_learner.json"),
            r#"{"type":"nayuta-choice-learner","version":1,"updateCount":2,"entries":[
                {"reading":"きょう","chosen":"京","count":2,"updatedAt":1}
            ]}"#,
        )
        .unwrap();
        let learner = SemanticLearner::load(dir.path().join("semantic_learner.json"), 4);
        assert_eq!(learner.len(), 1);
        assert_eq!(learner.word("きょう", "京").unwrap().pos_count, 2);
    }

    #[test]
    fn eviction_keeps_the_newest_entries() {
        let mut learner = empty_learner();
        for i in 0..(MAX_ENTRIES + 512) {
            learner
                .record_correction(
                    &format!("よみ{i}"),
                    Correction {
                        winner: &format!("表記{i}"),
                        winner_base: None,
                        loser: None,
                        loser_base: None,
                        loser_is_reading: false,
                        context: None,
                    },
                )
                .unwrap();
        }
        assert!(learner.len() <= MAX_ENTRIES);
        assert!(learner.word("よみ0", "表記0").is_none());
        assert!(learner
            .word(&format!("よみ{}", MAX_ENTRIES + 511), &format!("表記{}", MAX_ENTRIES + 511))
            .is_some());
    }

    #[test]
    fn import_state_deduplicates_duplicate_keys_keeping_newest() {
        let json = r#"{"type":"nayuta-semantic-learner","version":1,"dim":4,"updateCount":3,"entries":[
            {"reading":"きしゃ","surface":"汽車","deltaCost":-50.0,"posCount":1,"negCount":0,"updatedAt":10},
            {"reading":"きしゃ","surface":"汽車","deltaCost":-180.0,"posCount":3,"negCount":0,"updatedAt":20}
        ]}"#;
        let mut learner = empty_learner();
        assert!(learner.import_json(json));
        assert_eq!(learner.len(), 1);
        let word = learner.word("きしゃ", "汽車").unwrap();
        assert_eq!(word.pos_count, 3);
        assert_eq!(word.updated_at, 20);
        assert!((word.delta_cost + 180.0).abs() < 1e-3);
    }
}
