//! Stage 1 デコードへ差し込む学習オーバーレイ。
//!
//! `.nv2b` は `mmap` のまま不変に保ち、学習で得た語（未知語の追加・既知語の
//! コスト補正・意味ベクトルの差分）だけをこの型に持つ。 デコーダは
//! `Option<&DecodeOverlay>` を受け取り、`None` のときは従来と完全に同じ経路を
//! 走る（オーバーレイ空時のスコアは 1 ビットも変わらない）。
//!
//! 語の意味ベクトルは `unit_rows` に事前正規化して並べ、`sem_id` は
//! `static_vocab + row` の仮想 ID で表す。 静的語彙の範囲を広げないので、
//! 既存の Int8 SIMD カーネル（`0..vocab` 専用）には一切手を入れずに済む。

use std::collections::HashMap;

/// 読み 1 件に紐づくオーバーレイ項目。
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayWord {
    /// 表記。
    pub surface: Box<str>,
    /// 既知語では `word_cost` への加算値（負で優先）、動的語では実効 `word_cost`。
    pub cost_or_delta: i32,
    /// `true` なら `.nv2b` に無い語としてラティスへエッジを合成する。
    pub dynamic: bool,
    /// 合成エッジの連接 ID（既定は普通名詞）。
    pub pos_id: u16,
    /// 仮想意味 ID（`static_vocab + row`）。ベクトル未獲得なら `-1`。
    pub virt_sem_id: i32,
}

/// 表層から引くオーバーレイ項目（左文脈の分割と仮想意味 ID 解決に使う）。
#[derive(Debug, Clone, PartialEq)]
pub struct OverlaySurface {
    pub pos_id: u16,
    /// 動的語の実効 `word_cost`（既知語では `0`）。
    pub effective_cost: i32,
    pub dynamic: bool,
    pub virt_sem_id: i32,
}

/// Stage 1 デコード・左文脈分割に差し込む不変オーバーレイ。
#[derive(Debug, Clone, Default)]
pub struct DecodeOverlay {
    /// 意味空間の次元（`SemanticTables::dim` と一致させる）。
    pub dim: usize,
    /// `.nv2b` の静的語彙数。仮想 ID はこの値から始まる。
    pub static_vocab: usize,
    /// 仮想意味ベクトル行（`virt_vocab * dim`、各行はノルム 1 以下）。
    pub unit_rows: Vec<f32>,
    /// 読み → オーバーレイ語。
    pub by_reading: HashMap<Box<str>, Vec<OverlayWord>>,
    /// 表層 → オーバーレイ項目。
    pub by_surface: HashMap<Box<str>, OverlaySurface>,
    /// 動的語の最長読み文字数（ラティスの最大スパンを広げる）。
    pub max_reading_chars: usize,
}

impl DecodeOverlay {
    /// 空のオーバーレイ。
    pub fn new(dim: usize, static_vocab: usize) -> Self {
        DecodeOverlay {
            dim,
            static_vocab,
            ..DecodeOverlay::default()
        }
    }

    /// 何も登録されていないか。
    pub fn is_empty(&self) -> bool {
        self.by_reading.is_empty()
    }

    /// 仮想語彙数。
    pub fn virt_vocab(&self) -> usize {
        self.unit_rows.len().checked_div(self.dim).unwrap_or(0)
    }

    /// `sem_id` が仮想語彙を指すか。
    pub fn is_virt(&self, sem_id: i32) -> bool {
        sem_id >= 0 && (sem_id as usize) >= self.static_vocab && self.row(sem_id).is_some()
    }

    /// 仮想語彙の単位ベクトル行。
    pub fn row(&self, sem_id: i32) -> Option<&[f32]> {
        if self.dim == 0 || sem_id < 0 {
            return None;
        }
        let row = (sem_id as usize).checked_sub(self.static_vocab)?;
        let off = row * self.dim;
        let end = off + self.dim;
        if end > self.unit_rows.len() {
            return None;
        }
        Some(&self.unit_rows[off..end])
    }

    /// 表層のオーバーレイ項目。
    pub fn surface(&self, surface: &str) -> Option<&OverlaySurface> {
        self.by_surface.get(surface)
    }

    /// 語を登録し、仮想意味 ID を返す（ベクトル無しなら `-1`）。
    ///
    /// `vector` は正規化前でよい。 ノルムが `1e-6` 未満のベクトルは
    /// 「まだ意味ベクトル未獲得」として捨てる。
    pub fn insert(
        &mut self,
        reading: &str,
        surface: &str,
        cost_or_delta: i32,
        dynamic: bool,
        pos_id: u16,
        vector: Option<&[f32]>,
    ) -> i32 {
        self.insert_inner(reading, surface, cost_or_delta, dynamic, pos_id, vector, true)
    }

    /// 語を登録し、仮想意味 ID を返す（呼び出し側のノルムを保持する）。
    ///
    /// `SemanticLearner::effective_vector` のように `TAU_V` でソフト正規化済みの
    /// ベクトルを渡す経路で使う。 ノルムが `1.0` を超えるときだけ単位長へ抑えるので、
    /// 薄い文脈の微弱ベクトルがフル強度へ引き伸ばされない。
    pub fn insert_prescaled(
        &mut self,
        reading: &str,
        surface: &str,
        cost_or_delta: i32,
        dynamic: bool,
        pos_id: u16,
        vector: Option<&[f32]>,
    ) -> i32 {
        self.insert_inner(reading, surface, cost_or_delta, dynamic, pos_id, vector, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_inner(
        &mut self,
        reading: &str,
        surface: &str,
        cost_or_delta: i32,
        dynamic: bool,
        pos_id: u16,
        vector: Option<&[f32]>,
        force_unit: bool,
    ) -> i32 {
        let virt_sem_id = match vector {
            Some(values) if self.dim > 0 && values.len() == self.dim => {
                let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm < 1e-6 {
                    -1
                } else {
                    let row = self.virt_vocab();
                    let scale = if force_unit || norm > 1.0 {
                        1.0 / norm
                    } else {
                        1.0
                    };
                    self.unit_rows.extend(values.iter().map(|v| v * scale));
                    (self.static_vocab + row) as i32
                }
            }
            _ => -1,
        };

        let reading_chars = reading.chars().count();
        if dynamic {
            self.max_reading_chars = self.max_reading_chars.max(reading_chars);
        }

        // 既知語でベクトル差も無い（コスト補正だけの）エントリは表層表へ入れず、
        // 左文脈分割で `.nv2b` 本来の品詞・連接・辞書形をそのまま活かす。
        if dynamic || virt_sem_id >= 0 {
            self.by_surface
                .entry(surface.into())
                .and_modify(|existing| {
                    if dynamic && !existing.dynamic {
                        existing.dynamic = true;
                        existing.pos_id = pos_id;
                        existing.effective_cost = cost_or_delta;
                    }
                    // 別読みのベクトル無し登録が既存の仮想 ID を `-1` で潰さないようにする。
                    if virt_sem_id >= 0 {
                        existing.virt_sem_id = virt_sem_id;
                    }
                })
                .or_insert(OverlaySurface {
                    pos_id,
                    effective_cost: if dynamic { cost_or_delta } else { 0 },
                    dynamic,
                    virt_sem_id,
                });
        }
        self.by_reading
            .entry(reading.into())
            .or_default()
            .push(OverlayWord {
                surface: surface.into(),
                cost_or_delta,
                dynamic,
                pos_id,
                virt_sem_id,
            });
        virt_sem_id
    }
}

#[cfg(test)]
mod tests {
    use super::DecodeOverlay;

    #[test]
    fn a_vector_gets_a_virtual_id_from_the_static_vocab() {
        let mut overlay = DecodeOverlay::new(2, 10);
        let id = overlay.insert("たろう", "太郎", 2200, true, 1851, Some(&[3.0, 4.0]));
        assert_eq!(id, 10);
        assert_eq!(overlay.virt_vocab(), 1);
        // 事前正規化されている。
        let row = overlay.row(id).unwrap();
        assert!((row[0] - 0.6).abs() < 1e-6);
        assert!((row[1] - 0.8).abs() < 1e-6);
        assert!(overlay.is_virt(id));
        assert!(!overlay.is_virt(3));
        assert_eq!(overlay.max_reading_chars, 3);
        assert_eq!(overlay.surface("太郎").unwrap().effective_cost, 2200);
    }

    #[test]
    fn a_degenerate_vector_stays_unvectorized() {
        let mut overlay = DecodeOverlay::new(2, 10);
        let id = overlay.insert("たろう", "太郎", 2200, true, 1851, Some(&[0.0, 0.0]));
        assert_eq!(id, -1);
        assert_eq!(overlay.virt_vocab(), 0);
        assert!(!overlay.is_virt(10));
    }

    #[test]
    fn a_known_word_only_carries_a_cost_delta() {
        let mut overlay = DecodeOverlay::new(2, 10);
        overlay.insert("きしゃ", "汽車", -120, false, 1851, Some(&[1.0, 0.0]));
        let surface = overlay.surface("汽車").unwrap();
        assert_eq!(surface.effective_cost, 0);
        assert!(!surface.dynamic);
        assert_eq!(overlay.by_reading["きしゃ"][0].cost_or_delta, -120);
        // 既知語はラティスの読みスパンを広げない。
        assert_eq!(overlay.max_reading_chars, 0);
    }

    #[test]
    fn prescaled_vector_keeps_soft_norm_and_skips_cost_only_surface() {
        let mut overlay = DecodeOverlay::new(2, 10);
        // ノルム 0.5 はそのまま保持される（TAU_V ソフト正規化を潰さない）。
        let id = overlay.insert_prescaled("なゆた", "那由多", 3900, true, 1851, Some(&[0.3, 0.4]));
        assert_eq!(id, 10);
        let row = overlay.row(id).unwrap();
        assert!((row[0] - 0.3).abs() < 1e-6);
        assert!((row[1] - 0.4).abs() < 1e-6);

        // ノルム > 1.0 は単位長へクランプする。
        let id2 = overlay.insert_prescaled("ほげ", "ホゲ", 3900, true, 1851, Some(&[3.0, 4.0]));
        let row2 = overlay.row(id2).unwrap();
        assert!((row2[0] - 0.6).abs() < 1e-6);
        assert!((row2[1] - 0.8).abs() < 1e-6);

        // 既知語のコスト補正のみは by_surface へ入れない。
        overlay.insert_prescaled("きょう", "京", -280, false, 1851, None);
        assert!(overlay.surface("京").is_none());

        // 別読みのベクトル無し登録は既存の仮想 ID を `-1` で潰さない。
        overlay.insert_prescaled("別よみ", "那由多", 3900, true, 1851, None);
        assert_eq!(overlay.surface("那由多").unwrap().virt_sem_id, id);
    }
}
