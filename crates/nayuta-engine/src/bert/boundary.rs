//! 文字レベルの境界・カタカナ予測（`model/boundary_katakana.onnx`）。
//!
//! v2 Stage 1 のデコーダは「どこで文節が切れるか」と「どの文字が外来語（カタカナ）か」を
//! 外部入力として受け取る。 このモジュールは学習済みの ByteGRU 系モデルを ONNX Runtime で
//! 1 回 forward し、その 2 つを確率で返す（Android `BoundaryKatakanaModel.kt` の Rust 版）。
//!
//! 入出力（エクスポート側 `export_android.export_boundary_onnx` と一致）:
//!
//! * inputs : `char_ids` `[B, L]` int64 / `lengths` `[B]` int64
//! * outputs: `boundary_logits` `[B, L+1]` float / `katakana_logits` `[B, L]` float
//!
//! 語彙・ID は ONNX のカスタムメタデータ（`vocab` / `unk_id` / `pad_id` /
//! `has_katakana_head`）から読む。 モデルが無い環境では
//! [`BoundaryKatakanaModel::from_file`] が `None` を返し、変換側は境界・カタカナ入力なしで
//! そのまま動く。

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::{OutputSelector, RunOptions, Session, SessionInputValue};
use ort::value::Tensor;

use crate::bert::{environment, ort_error, DEFAULT_INTRA_THREADS};
use crate::error::{EngineError, Result};

/// 同梱するモデルのアセットパス。
pub const BOUNDARY_ASSET: &str = "model/boundary_katakana.onnx";

/// メタデータ未設定時の未知文字 id。
pub const DEFAULT_UNK_ID: i64 = 1;

/// メタデータ未設定時のパディング id。
pub const DEFAULT_PAD_ID: i64 = 0;

/// 1 回の forward の結果。
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryPrediction {
    /// 文字境界ごとの確率（長さ `L + 1`、sigmoid 済み）。
    pub boundary: Vec<f32>,
    /// 文字ごとのカタカナ確率（長さ `L`）。カタカナヘッドを持たないモデルでは `None`。
    pub katakana: Option<Vec<f32>>,
}

impl BoundaryPrediction {
    /// 空読みに対する結果（文全体が 1 境界）。
    pub fn trivial(has_katakana_head: bool) -> Self {
        BoundaryPrediction {
            boundary: vec![1.0],
            katakana: if has_katakana_head {
                Some(Vec::new())
            } else {
                None
            },
        }
    }
}

/// 境界・カタカナ予測モデルの ONNX セッション。
pub struct BoundaryKatakanaModel {
    session: Mutex<Session>,
    vocab: HashMap<String, i64>,
    unk_id: i64,
    pad_id: i64,
    has_katakana_head: bool,
    model: PathBuf,
}

impl fmt::Debug for BoundaryKatakanaModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundaryKatakanaModel")
            .field("model", &self.model)
            .field("vocab", &self.vocab.len())
            .field("unk_id", &self.unk_id)
            .field("pad_id", &self.pad_id)
            .field("has_katakana_head", &self.has_katakana_head)
            .finish()
    }
}

impl BoundaryKatakanaModel {
    /// `path` からモデルを読み込む。アセット未配置なら `Ok(None)`。
    pub fn from_file(path: impl AsRef<Path>, intra_threads: Option<usize>) -> Result<Option<Self>> {
        let model = path.as_ref().to_path_buf();
        if !model.is_file() {
            tracing::debug!(
                "boundary katakana model not present at {}; boundary input disabled",
                model.display()
            );
            return Ok(None);
        }
        let bytes = std::fs::read(&model).map_err(|e| EngineError::io(&model, e))?;
        let mut built = Self::build(&bytes, intra_threads)?;
        if let Some(model_ref) = built.as_mut() {
            model_ref.model = model;
        }
        Ok(built)
    }

    /// 生の ONNX バイト列から読み込む（Android の APK アセットやメモリロード用）。
    ///
    /// 空のバイト列は `Ok(None)`（モデル未配置と同じ扱い）。
    pub fn from_bytes(bytes: &[u8], intra_threads: Option<usize>) -> Result<Option<Self>> {
        if bytes.is_empty() {
            return Ok(None);
        }
        Self::build(bytes, intra_threads)
    }

    fn build(bytes: &[u8], intra_threads: Option<usize>) -> Result<Option<Self>> {
        let env = environment().ok_or_else(|| {
            EngineError::OrtUnavailable("ONNX Runtime library could not be loaded".to_string())
        })?;
        let builder = Session::builder(env).map_err(|e| ort_error("Session::builder", e))?;
        let builder = builder
            .with_intra_threads(intra_threads.unwrap_or(DEFAULT_INTRA_THREADS).max(1))
            .map_err(|e| ort_error("with_intra_threads", e))?;
        let builder = builder
            .with_inter_threads(1)
            .map_err(|e| ort_error("with_inter_threads", e))?;
        let mut builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| ort_error("with_optimization_level", e))?;
        let session = builder
            .commit_from_memory(bytes)
            .map_err(|e| ort_error("failed to open boundary_katakana.onnx", e))?;

        let (vocab_json, unk_id, pad_id, declared_head) = {
            let metadata = session.metadata();
            let custom = |key: &str| -> Option<String> {
                metadata
                    .as_ref()
                    .ok()
                    .and_then(|m| m.custom(key))
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            };
            let id = |key: &str, fallback: i64| -> i64 {
                custom(key)
                    .and_then(|v| v.parse::<i64>().ok())
                    .filter(|v| *v >= 0)
                    .unwrap_or(fallback)
            };
            (
                custom("vocab"),
                id("unk_id", DEFAULT_UNK_ID),
                id("pad_id", DEFAULT_PAD_ID),
                custom("has_katakana_head").is_some_and(|v| v == "1"),
            )
        };

        let vocab = parse_vocab(vocab_json.as_deref());
        if vocab.is_empty() {
            tracing::warn!("{} の vocab メタデータを読めないため、境界入力を無効化します", BOUNDARY_ASSET);
            return Ok(None);
        }
        let has_katakana_head =
            declared_head || session.outputs().iter().any(|o| o.name() == "katakana_logits");

        tracing::info!(
            "loaded {} ({} bytes, vocab={}, unk={}, pad={}, katakana_head={})",
            BOUNDARY_ASSET,
            bytes.len(),
            vocab.len(),
            unk_id,
            pad_id,
            has_katakana_head
        );
        Ok(Some(BoundaryKatakanaModel {
            session: Mutex::new(session),
            vocab,
            unk_id,
            pad_id,
            has_katakana_head,
            model: PathBuf::from(BOUNDARY_ASSET),
        }))
    }

    /// モデルファイル（`from_bytes` の場合はアセット既定名）。
    pub fn model_path(&self) -> &Path {
        &self.model
    }

    /// 語彙サイズ（学習済みモデルの文字種数）。
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// 未知文字の id。
    pub fn unk_id(&self) -> i64 {
        self.unk_id
    }

    /// パディングの id。
    pub fn pad_id(&self) -> i64 {
        self.pad_id
    }

    /// カタカナ補助ヘッドを持つモデルか。
    pub fn has_katakana_head(&self) -> bool {
        self.has_katakana_head
    }

    /// 読みを 1 回 forward し、境界確率とカタカナ確率を返す。
    ///
    /// 読みが空のときは推論せず [`BoundaryPrediction::trivial`] を返す。
    pub fn predict(&self, reading: &str) -> Result<BoundaryPrediction> {
        let chars: Vec<String> = reading.chars().map(|c| c.to_string()).collect();
        if chars.is_empty() {
            return Ok(BoundaryPrediction::trivial(self.has_katakana_head));
        }
        let length = chars.len();
        let ids: Vec<i64> = chars
            .iter()
            .map(|c| self.vocab.get(c).copied().unwrap_or(self.unk_id))
            .collect();

        let inputs: Vec<(&'static str, SessionInputValue<'static>)> = vec![
            (
                "char_ids",
                tensor_i64(vec![1, length as i64], ids)?.into(),
            ),
            (
                "lengths",
                tensor_i64(vec![1], vec![length as i64])?.into(),
            ),
        ];
        let mut selector = OutputSelector::no_default().with("boundary_logits");
        if self.has_katakana_head {
            selector = selector.with("katakana_logits");
        }
        let run_options = RunOptions::new()
            .map_err(|e| ort_error("RunOptions::new", e))?
            .with_outputs(selector);

        let (boundary_row, katakana_row) = {
            let mut session = self.lock();
            let outputs = session
                .run_with_options(inputs, &run_options)
                .map_err(|e| ort_error("boundary katakana inference failed", e))?;
            let boundary = extract_f32(&outputs, "boundary_logits")?;
            let katakana = if self.has_katakana_head {
                Some(extract_f32(&outputs, "katakana_logits")?)
            } else {
                None
            };
            (boundary, katakana)
        };

        let boundary = (0..=length)
            .map(|i| sigmoid(boundary_row.get(i).copied().unwrap_or(0.0)))
            .collect();
        let katakana = katakana_row.map(|row| {
            (0..length)
                .map(|i| sigmoid(row.get(i).copied().unwrap_or(0.0)))
                .collect()
        });
        Ok(BoundaryPrediction { boundary, katakana })
    }

    fn lock(&self) -> MutexGuard<'_, Session> {
        self.session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// ONNX メタデータ `vocab`（`{"<pad>":0,"あ":3,...}`）を `文字 → id` にする。
///
/// 端末側で追加の JSON 依存を持たないよう、`serde_json` の汎用パーサだけを使う。
pub fn parse_vocab(json: Option<&str>) -> HashMap<String, i64> {
    let Some(json) = json else {
        return HashMap::new();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(json) else {
        return HashMap::new();
    };
    let Some(object) = value.as_object() else {
        return HashMap::new();
    };
    object
        .iter()
        .filter_map(|(key, value)| {
            let id = value.as_i64()?;
            if key.is_empty() {
                return None;
            }
            Some((key.clone(), id))
        })
        .collect()
}

/// 読み文字列を id 列にする。語彙に無い文字は `unk_id` にする。
pub fn encode_chars(reading: &str, vocab: &HashMap<String, i64>, unk_id: i64) -> Vec<i64> {
    reading
        .chars()
        .map(|ch| {
            let key = ch.to_string();
            vocab.get(&key).copied().unwrap_or(unk_id)
        })
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn tensor_i64(shape: Vec<i64>, data: Vec<i64>) -> Result<Tensor<i64>> {
    Tensor::from_array((shape, data)).map_err(|e| ort_error("failed to build i64 tensor", e))
}

fn extract_f32(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> Result<Vec<f32>> {
    let value = outputs
        .get(name)
        .ok_or_else(|| EngineError::Inference(format!("model did not return output `{name}`")))?;
    let (_, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| ort_error(&format!("failed to extract `{name}`"), e))?;
    Ok(data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_metadata_is_parsed_from_json() {
        let vocab = parse_vocab(Some(r#"{"<pad>":0,"<unk>":1,"あ":3,"漢":7}"#));
        assert_eq!(vocab.len(), 4);
        assert_eq!(vocab.get("あ"), Some(&3));
        assert_eq!(vocab.get("漢"), Some(&7));
        assert!(parse_vocab(None).is_empty());
        assert!(parse_vocab(Some("not json")).is_empty());
        assert!(parse_vocab(Some("[1,2,3]")).is_empty());
    }

    #[test]
    fn encode_chars_falls_back_to_unk() {
        let vocab = parse_vocab(Some(r#"{"あ":3}"#));
        assert_eq!(encode_chars("あい", &vocab, 1), vec![3, 1]);
        assert!(encode_chars("", &vocab, 1).is_empty());
    }

    #[test]
    fn empty_bytes_disable_the_model() {
        // ONNX Runtime をロードできない環境でも `Ok(None)` で落ちないこと。
        assert!(BoundaryKatakanaModel::from_bytes(&[], Some(1)).unwrap().is_none());
    }

    #[test]
    fn trivial_prediction_matches_the_head_configuration() {
        assert_eq!(
            BoundaryPrediction::trivial(false),
            BoundaryPrediction {
                boundary: vec![1.0],
                katakana: None
            }
        );
        assert_eq!(
            BoundaryPrediction::trivial(true),
            BoundaryPrediction {
                boundary: vec![1.0],
                katakana: Some(Vec::new())
            }
        );
    }

    #[test]
    fn sigmoid_is_stable() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(50.0) > 0.99);
        assert!(sigmoid(-50.0) < 0.01);
    }
}
