//! 確定履歴学習（`ChoiceLearner`）。
//!
//! 旧 v1 の `OnlineLearner` は `scorer.onnx` が出力する中間特徴ベクトル `phi` に依存して
//! いたため、v2 Hybrid（`scorer.onnx` 廃止）では動かせない。 代わりにこのモジュールは
//! 「どの文脈で、どの読みに対して、どの表記が手動で選ばれたか」だけを数える
//! （`docs/rust-unification.md` §5.1）。
//!
//! * 保存先: `<data_dir>/choice_learner.json`
//! * 上限: [`MAX_ENTRIES`] エントリ（超過時は最終更新の古い順に捨てる LRU）
//! * 効果: 次回変換で `(直前語, 読み, 表記)` が一致する候補へ有界ボーナス
//!   （[`BONUS_PER_CHOICE`] × 回数、[`BONUS_MAX`] で頭打ち）を与える。
//!
//! `reset` / `export_json` / `import_json` / `update_count` はデーモンの RPC 互換のため
//! そのまま維持している。 旧 `nayuta-online-learner` 形式の JSON は安全に拒否する
//! （[`ChoiceLearner::import_json`] が `false` を返すだけで状態は壊さない）。

use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, Result};

/// 保存形式の ID。
pub const STATE_KIND: &str = "nayuta-choice-learner";

/// 保存形式のバージョン。
pub const STATE_VERSION: u32 = 1;

/// 旧 v1（`scorer.onnx` 依存）の保存形式 ID。
pub const LEGACY_STATE_KIND: &str = "nayuta-online-learner";

/// 保持するエントリ数の上限。
pub const MAX_ENTRIES: usize = 4096;

/// 1 回確定されるたびに加算するボーナス（コスト換算）。
pub const BONUS_PER_CHOICE: f32 = 0.4;

/// 1 エントリあたりのボーナス上限（暴走防止）。
pub const BONUS_MAX: f32 = 2.0;

/// 読み・表記の最大文字数（異常に長い入力を捨てる）。
const MAX_FIELD_CHARS: usize = 64;

/// 1 つの確定履歴。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceEntry {
    /// 直前の内容語（表記）。文頭・文脈なしは空文字。
    #[serde(default)]
    pub previous: String,
    /// 読み。
    pub reading: String,
    /// 手動で選ばれた表記。
    pub chosen: String,
    /// 選ばれた回数。
    #[serde(default)]
    pub count: u32,
    /// 最後に選ばれた時刻（UNIX ミリ秒）。LRU と時間減衰に使う。
    #[serde(default, rename = "updatedAt")]
    pub updated_at: u64,
}

impl ChoiceEntry {
    /// 空の履歴（1 回目の選択）を作る。
    pub fn new(previous: &str, reading: &str, chosen: &str, now: u64) -> Self {
        ChoiceEntry {
            previous: previous.to_string(),
            reading: reading.to_string(),
            chosen: chosen.to_string(),
            count: 1,
            updated_at: now,
        }
    }

    /// この履歴が候補へ与えるボーナス（有界）。
    pub fn bonus(&self) -> f32 {
        (self.count as f32 * BONUS_PER_CHOICE).min(BONUS_MAX)
    }
}

/// 保存形式（JSON）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceLearnerState {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u32,
    #[serde(rename = "updateCount")]
    pub update_count: u64,
    #[serde(default)]
    pub entries: Vec<ChoiceEntry>,
}

/// 文節変換の手動選択を数える学習器。
pub struct ChoiceLearner {
    path: Option<PathBuf>,
    entries: Vec<ChoiceEntry>,
    update_count: u64,
}

impl fmt::Debug for ChoiceLearner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChoiceLearner")
            .field("path", &self.path)
            .field("entries", &self.entries.len())
            .field("update_count", &self.update_count)
            .finish()
    }
}

impl ChoiceLearner {
    /// 空の学習器を作る（`path` があれば [`ChoiceLearner::save`] で永続化できる）。
    pub fn new(path: Option<PathBuf>) -> Self {
        ChoiceLearner {
            path,
            entries: Vec::new(),
            update_count: 0,
        }
    }

    /// `choice_learner.json` を読む。未作成・破損・旧形式なら空の状態で始める。
    pub fn load(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let mut learner = ChoiceLearner::new(Some(path.clone()));
        let Ok(text) = std::fs::read_to_string(&path) else {
            return learner;
        };
        if !learner.import_json(&text) {
            tracing::info!(
                "ignoring incompatible choice learner state at {}",
                path.display()
            );
        }
        learner
    }

    /// 永続化先。
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// 記録済みのエントリ数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 記録が空か。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 確定選択の累計回数。
    pub fn update_count(&self) -> u64 {
        self.update_count
    }

    /// 記録済みエントリ（読み順、テスト・エクスポート用）。
    pub fn entries(&self) -> &[ChoiceEntry] {
        &self.entries
    }

    /// `(直前語, 読み, 表記)` の選択ボーナス（未記録は `0.0`）。
    ///
    /// 記録時の「直前語」は文脈末尾の数文字なので、呼び出し側の文脈がそれを
    /// 末尾に含んでいれば同じ文脈とみなす。
    pub fn bonus(&self, previous: &str, reading: &str, surface: &str) -> f32 {
        if reading.is_empty() || surface.is_empty() {
            return 0.0;
        }
        let previous = normalize_previous(previous);
        self.entries
            .iter()
            .find(|e| {
                previous_matches(&previous, &e.previous)
                    && e.reading == reading
                    && e.chosen == surface
            })
            .map(ChoiceEntry::bonus)
            .unwrap_or(0.0)
    }

    /// 手動選択を 1 件記録し、永続化する。
    ///
    /// 表記が読みそのもの（未変換）や空の場合は学習しない。
    pub fn record(&mut self, previous: &str, reading: &str, chosen: &str) -> Result<()> {
        let reading = reading.trim();
        let chosen = chosen.trim();
        if reading.is_empty() || chosen.is_empty() {
            return Ok(());
        }
        if reading == chosen {
            return Ok(());
        }
        if reading.chars().count() > MAX_FIELD_CHARS || chosen.chars().count() > MAX_FIELD_CHARS {
            return Ok(());
        }
        let previous = normalize_previous(previous);
        let now = now_millis();
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|e| e.previous == previous && e.reading == reading && e.chosen == chosen)
        {
            entry.count = entry.count.saturating_add(1);
            entry.updated_at = now;
        } else {
            self.entries
                .push(ChoiceEntry::new(&previous, reading, chosen, now));
            self.evict_if_needed();
        }
        self.update_count = self.update_count.saturating_add(1);
        self.save()
    }

    /// 学習状態を消し、空の状態を永続化する。
    pub fn reset(&mut self) -> Result<()> {
        self.entries.clear();
        self.update_count = 0;
        self.save()
    }

    /// JSON 文字列として書き出す（`export_json` 互換）。
    pub fn to_json(&self) -> String {
        let state = ChoiceLearnerState {
            kind: STATE_KIND.to_string(),
            version: STATE_VERSION,
            update_count: self.update_count,
            entries: self.entries.clone(),
        };
        serde_json::to_string(&state).unwrap_or_else(|_| "{}".to_string())
    }

    /// [`ChoiceLearner::to_json`] の別名（デーモン RPC 互換）。
    pub fn export_json(&self) -> String {
        self.to_json()
    }

    /// JSON を取り込む。成功したら `true`。
    ///
    /// 旧 `nayuta-online-learner` 形式（`scorer.onnx` の `phi` に依存）は取り込めないため
    /// `false` を返す。 呼び出し側はエラーとして扱ってよいが、現在の状態は変更しない。
    pub fn import_json(&mut self, json: &str) -> bool {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(json) else {
            return false;
        };
        match value.get("type").and_then(|v| v.as_str()) {
            Some(STATE_KIND) => {}
            Some(LEGACY_STATE_KIND) => {
                tracing::info!(
                    "旧 nayuta-online-learner 形式は v2 では取り込めません（choice learner へ移行済み）"
                );
                return false;
            }
            _ => return false,
        }
        let Ok(state) = serde_json::from_value::<ChoiceLearnerState>(value) else {
            return false;
        };
        if state.version > STATE_VERSION {
            return false;
        }
        self.entries = state.entries;
        // 他端末で肥大化したファイルを取り込んでも上限を守る。
        self.evict_if_needed();
        self.update_count = state.update_count.max(self.entries.iter().map(|e| e.count as u64).sum());
        true
    }

    /// 現在の状態を書き出す。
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
            .prefix(".choice_learner")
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

    /// 上限を超えた分を最終更新の古い順に捨てる。
    ///
    /// 1 件ずつではなく 1/16 ずつまとめて捨てることで、満杯時のソート回数を抑える。
    fn evict_if_needed(&mut self) {
        if self.entries.len() <= MAX_ENTRIES {
            return;
        }
        self.entries
            .sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.count.cmp(&b.count)));
        let keep = MAX_ENTRIES - MAX_ENTRIES / 16;
        self.entries.truncate(keep);
    }
}

/// 記録済みの直前語が、いまの文脈の末尾と一致するか。
///
/// 文頭（記録側が空文字）は文脈も空のときだけ一致する。
fn previous_matches(context: &str, stored: &str) -> bool {
    if stored.is_empty() {
        context.is_empty()
    } else {
        context.ends_with(stored)
    }
}

/// 文脈文字列から「直前の内容語」を作る（末尾 [`MAX_FIELD_CHARS`] 文字）。
fn normalize_previous(context: &str) -> String {
    let context = context.trim();
    if context.is_empty() {
        return String::new();
    }
    let count = context.chars().count();
    // 直前語は「文脈末尾の 1 語」で足りるので、語境界は持たずに末尾 8 文字を使う。
    const PREVIOUS_CHARS: usize = 8;
    let skip = count.saturating_sub(PREVIOUS_CHARS.min(MAX_FIELD_CHARS));
    context.chars().skip(skip).collect()
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_bonus_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("choice_learner.json");
        let mut learner = ChoiceLearner::load(&path);
        assert!(learner.is_empty());
        assert_eq!(learner.bonus("", "きょう", "京"), 0.0);

        learner.record("", "きょう", "京").unwrap();
        assert_eq!(learner.update_count(), 1);
        assert!((learner.bonus("", "きょう", "京") - BONUS_PER_CHOICE).abs() < 1e-6);
        assert_eq!(learner.bonus("", "きょう", "今日"), 0.0);

        // 同じ選択を重ねると回数が増え、上限で頭打ちになる。
        for _ in 0..20 {
            learner.record("", "きょう", "京").unwrap();
        }
        assert_eq!(learner.update_count(), 21);
        assert_eq!(learner.bonus("", "きょう", "京"), BONUS_MAX);

        // 読みそのままの確定は学習しない。
        learner.record("", "すいせい", "すいせい").unwrap();
        assert_eq!(learner.update_count(), 21);

        // 永続化され、開き直しても同じ状態になる。
        let reloaded = ChoiceLearner::load(&path);
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded.update_count(), 21);
        assert_eq!(reloaded.bonus("", "きょう", "京"), BONUS_MAX);
    }

    #[test]
    fn context_separates_choices() {
        let mut learner = ChoiceLearner::new(None);
        learner.record("きしゃ", "でんしゃ", "汽車").unwrap();
        assert_eq!(learner.bonus("きしゃ", "でんしゃ", "汽車"), BONUS_PER_CHOICE);
        assert_eq!(learner.bonus("", "でんしゃ", "汽車"), 0.0);
        // 直前語は末尾 8 文字で作るので、長い文脈でも末尾一致で当たる。
        assert_eq!(
            learner.bonus("きょうはきしゃ", "でんしゃ", "汽車"),
            BONUS_PER_CHOICE
        );
    }

    #[test]
    fn reset_clears_state_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("choice_learner.json");
        let mut learner = ChoiceLearner::load(&path);
        learner.record("", "きょう", "京").unwrap();
        learner.reset().unwrap();
        assert!(learner.is_empty());
        assert_eq!(learner.update_count(), 0);
        assert!(ChoiceLearner::load(&path).is_empty());
    }

    #[test]
    fn legacy_online_learner_json_is_rejected_without_touching_state() {
        let mut learner = ChoiceLearner::new(None);
        learner.record("", "きょう", "京").unwrap();
        let legacy =
            r#"{"type":"nayuta-online-learner","version":1,"hidden":2,"updateCount":7,"w":[1.0,2.0]}"#;
        assert!(!learner.import_json(legacy));
        assert_eq!(learner.len(), 1);
        assert_eq!(learner.update_count(), 1);

        // 自分の形式は取り込める。
        let json = learner.to_json();
        assert!(json.contains("nayuta-choice-learner"));
        let mut other = ChoiceLearner::new(None);
        assert!(other.import_json(&json));
        assert_eq!(other.len(), 1);
    }

    #[test]
    fn eviction_keeps_the_newest_entries() {
        let mut learner = ChoiceLearner::new(None);
        for i in 0..(MAX_ENTRIES + 512) {
            learner
                .record("", &format!("よみ{i}"), &format!("表記{i}"))
                .unwrap();
        }
        assert!(learner.len() <= MAX_ENTRIES);
        // 直近の記録は残っている。
        let last = MAX_ENTRIES + 511;
        assert!(learner
            .entries()
            .iter()
            .any(|e| e.reading == format!("よみ{last}")));
    }

    #[test]
    fn missing_file_yields_an_empty_learner() {
        let dir = tempfile::tempdir().unwrap();
        let learner = ChoiceLearner::load(dir.path().join("absent.json"));
        assert!(learner.is_empty());
        assert_eq!(learner.update_count(), 0);
    }
}
