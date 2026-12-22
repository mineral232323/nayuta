# Nayuta Conversion Engine Specification (`nayuta-engine` + `nayuta-decoder`)

本仕様書は Desktop / Android 共通の **v2 Hybrid 変換エンジン**の契約・アセット形式・パイプライン・定数を定義する。上位仕様は [docs/rust-unification.md](../rust-unification.md) §5.1 / §5.2、実装は次のファイルが正である（本書と実装が食い違った場合は実装を直すか本書を直すかを必ずどちらかに揃えること）。

- `crates/nayuta-engine/src/lib.rs` — クレート構成と公開 API
- `crates/nayuta-engine/src/assets.rs` — アセット / データディレクトリ探索
- `crates/nayuta-engine/src/engine.rs` — `NayutaEngine`（パイプライン・候補組み立て）
- `crates/nayuta-engine/src/lattice.rs` — 動作点の定数・経路融合・曖昧語判定
- `crates/nayuta-engine/src/brackets.rs` — 括弧の別表記（`（` を変換すると `「` `『` `【` … が候補に出る）
- `crates/nayuta-engine/src/user_dict.rs` — 品詞付き `UserDictionary`
- `crates/nayuta-engine/src/english_words.rs` — 英単語予測・スペル補完
- `crates/nayuta-engine/src/bert/{boundary.rs,refiner.rs,learner.rs}` — 境界モデル・Stage 2 Refiner・`ChoiceLearner`
- `crates/nayuta-decoder/src/{bundle.rs,decoder.rs,index.rs,colloc.rs,simd.rs}` — Stage 1 デコーダ

旧 v1（`dict/lexicon.ndict` / `dict/bigram.bin` / `model/scorer.onnx` / `model/vocab.txt` を前提とした `.ndict` + Bigram 誘導ビーム + 1 段目 `BertScorer` + `OnlineLearner`）は**廃止済み**で、`nayuta-engine` はこれらのファイルを読み込まない。`model/vocab.txt` だけは Refiner が `vocab_type = "char"` のときに限り読む。

---

## 1. Public Engine Contract

```rust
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
    fn convert(&self, reading: &str, context: &str) -> Vec<String>;
    fn segments(&self, reading: &str, context: &str) -> Vec<Segment>;
    fn candidates_for(&self, reading: &str) -> Vec<String>;
    fn learn(&self, context: &str, reading: &str, candidates: &[String], chosen: usize);

    // 以下は既定実装を持つ拡張点（右文脈・自動学習の可否・英単語予測）
    fn convert_with_right_context(&self, reading: &str, context: &str, _right_context: &str) -> Vec<String>;
    fn segments_with_right_context(&self, reading: &str, context: &str, _right_context: &str) -> Vec<Segment>;
    fn should_auto_learn_user_word(&self, _reading: &str, _surface: &str) -> bool;
    fn english_word(&self, _word: &str) -> Option<String>;
    fn has_english_prefix(&self, _prefix: &str) -> bool;
    fn remember_user_entry(&self, _reading: &str, _surface: &str);
    fn suggest_english_words(&self, _prefix: &str, _limit: usize) -> Vec<String>;
    fn record_accepted_english(&self, _word: &str);
}
```

`EngineConfig`（`NayutaEngine::open` の引数）:

```rust
pub struct EngineConfig {
    pub assets_dir: Option<PathBuf>,            // 未指定なら assets.rs の探索順
    pub data_dir: Option<PathBuf>,              // 未指定なら NAYUTA_DATA_DIR / dirs::data_dir()
    pub english_enabled: Option<bool>,          // 既定 true（NAYUTA_ENGLISH）
    pub surface_refiner_enabled: Option<bool>,  // 既定 true（NAYUTA_SURFACE_REFINER）
    pub online_learning_enabled: Option<bool>,  // 既定 false（NAYUTA_ONLINE_LEARNING）
    pub intra_threads: Option<usize>,           // 既定 2（NAYUTA_INTRA_THREADS）
}
```

`NayutaEngine` の公開面（デーモン / CLI / 設定 GUI が使う）:

| 種別 | API |
|---|---|
| 状態 | `assets_dir()`, `data_dir()`, `bundle_path()`, `has_scorer()`, `has_boundary_model()`, `has_refiner()`, `supports_online_learning()`, `online_update_count()`, `user_dict_len()`, `english_word_count()` |
| 実行時トグル | `set_english_enabled()`, `set_surface_refiner_enabled()`, `set_online_learning_enabled()`, `set_user_dict_prefer_top()` と各 `is_*()` |
| ユーザー辞書 | `add_user_entry()`, `add_user_entry_with_pos()`, `set_user_entry_pos()`, `remove_user_entry()`, `user_dict_entries()`, `user_dict_entries_with_pos()`, `user_dict_all_entries()`, `user_dict_all_entries_with_pos()`, `import_user_dict_tsv()`, `export_user_dict_tsv()`, `clear_user_dict()` |
| 確定履歴 | `reset_online_learning()`, `export_online_learning_json()`, `import_online_learning_json()`（JSON は `choice_learner.json` と同形式） |
| 英単語 | `read_user_english_words()`, `write_user_english_words()` |

`has_scorer()` は互換 API で、意味は「境界カタカナモデル **または** Stage 2 Refiner が載っているか」（`has_boundary_model() || has_refiner()`）。

---

## 2. Assets (v2 Hybrid)

アセットの存在判定は `dict/nayuta_v2_p6.nv2b` の有無だけで行う（[`assets.rs`](../../crates/nayuta-engine/src/assets.rs) の `BUNDLE_NAMES = ["nayuta_v2_p6.nv2b", "nayuta.nv2b"]`）。取得は `python3 scripts/desktop/fetch_assets.py`。

| パス | 必須 | 用途 |
|---|---|---|
| `dict/nayuta_v2_p6.nv2b` | 必須 | Stage 1 バンドル（読み・表記・連接・品詞・意味・同音 residual・collocation） |
| `model/boundary_katakana.onnx` | 任意 | 境界 / カタカナ確率 |
| `model/surface_refiner.onnx` | 任意 | Stage 2 Phase C 経路比較 |
| `model/unigram_vocab.tsv` | 任意 | Refiner の subword 語彙（`vocab_type = "subword"`） |
| `model/vocab.txt` | 任意 | Refiner の文字語彙（`vocab_type = "char"` のときだけ読む。同梱 Refiner は `subword` なので配布物には入らない） |
| `dict/english.tsv` | 任意 | カタカナ読み → 英単語表記 |

### 2.1 `dict/*.nv2b` (`NV2B`)

`mmap` した 1 本のバンドル。すべてリトルエンディアン、データは 8 バイト境界に整列する。ヘッダ 32 バイト:

| 位置 | 型 | 内容 |
|---|---|---|
| 0 | `[u8;4]` | マジック `NV2B` |
| 4 | `u16` | バージョン（現行書き出しは `2`、読み手は `1` も受理） |
| 6 | `u16` | フラグ（予約、`0`） |
| 8 | `u64` | 総長（ファイル全体のバイト数） |
| 16 | `u64` | セクション表の開始オフセット |
| 24 | `u32` | セクション数 |
| 28 | `u32` | 予約（`0`） |

セクション表の 1 エントリは 40 バイト（名前 16 バイト ASCII NUL 埋め、オフセット `u64`、長さ `u64`、要素サイズ `u32`、予約 `u32`）。セクション名から型付きテーブルとして引く（`Bundle::table::<T>()` は要素サイズと長さの整除性を検証する）。

- **`params` セクション**（20 個の `u64`）に読み数・エントリ数・表記数・最大読み長・連接行列の一辺・品詞数・意味次元・文脈窓 `K`・左右射影行列の枚数・距離減衰フラグ・collocation 数・同音 residual の各次元などを格納する（添字は `bundle::param` モジュールの定数）。
- **v2 レイアウト**は `scripts/assets/pack_nv2b_v2.py` が作る詰めた配置（`bucket_offs` / `entry_words` / `l_bits`+`l_rank`+`l_vals` / `ortho16` / 文字列オフセットのブロック表 `r_bases`+`r_lens` など）。読み手はセクションの有無で v1 / v2 を判別するので、**v1 バンドルもそのまま読める**。
- **`decode_profile` セクション**があれば `DecoderParams` をそこから校正済みの値で上書きする（`decoder_params_from_bundle`）。無ければコンパイル時既定値。
- 破損・切り詰め・マジック不一致・未対応バージョンは `BundleError`（`Truncated` / `BadMagic` / `UnsupportedVersion` / `BadDirectory` / `MissingSection` / `BadSection` / `Misaligned`）として返し、`nayuta-engine` は `AssetsDirMissing` / `EngineError::Other` に包んでデーモンへ伝える。

### 2.2 `model/boundary_katakana.onnx`

Stage 1 デコーダは「どこで文節が切れるか」と「どの文字が外来語か」を外部入力として受け取る。このモデルがそれを 1 回の forward で返す。

- 入力: `char_ids` `[B, L]` `i64`、`lengths` `[B]` `i64`
- 出力: `boundary_logits` `[B, L+1]` `f32`（sigmoid して `BoundaryPrediction::boundary`）、`katakana_logits` `[B, L]` `f32`（sigmoid して `katakana`）
- 語彙は ONNX custom metadata `vocab`（JSON）、`unk_id`（既定 `1`）、`pad_id`（既定 `0`）、`has_katakana_head`（`"1"` のときだけカタカナヘッドを持つ）。ヘッドが無ければ `katakana` は `None`。
- ファイルが無い / 空 / `NAYUTA_BOUNDARY=0` のときは `None` を返し、境界・カタカナ入力なしで Stage 1 が動く（クラッシュしない）。

### 2.3 `model/surface_refiner.onnx` + `model/unigram_vocab.tsv`

Stage 2 の非自己回帰 Refiner。モデルが無い・ロード失敗・`NAYUTA_SURFACE_REFINER=0` のときは `None` となり Stage 1 単体で動く。

ONNX custom metadata（未設定時の既定値）:

| キー | 既定 | 意味 |
|---|---|---|
| `vocab_type` | `"char"` | `"char"`（`model/vocab.txt`）または `"subword"`（`model/unigram_vocab.tsv`） |
| `gamma_cand` | `1.0` | 候補 logits の融合係数 |
| `max_ctx` | `32` | 左文脈の最大トークン数 |
| `k` | `8` | 文節あたりの候補数 |
| `cand_len` | `12` | 候補表記の最大トークン数 |
| `max_read_len` | `16` | 読み埋め込みの最大トークン数 |
| `mid_no_sep` | `false` | 文途中で `[SEP]` を省くモデルか |
| `max_right_ctx` | `16` | 右文脈の最大トークン数 |
| `has_reading_emb` | 入力名から判定 | `read_ids` / `read_mask` を受けるか |
| `has_path_head` | 出力名から判定 | `path_logits` を返すか |
| `path_w_cost` / `path_w_head` / `path_w_err` / `path_w_cand` | `1.0 / 1.0 / 0.5 / 0.5` | 経路融合の重み |
| `cls_id` / `sep_id` / `pad_id` / `mask_id` / `unk_id` | 語彙から解決 | subword 語彙の特殊トークン ID |

エンコード（`encode_refiner_input_full`）:

```text
[CLS] + encode_ctx(context, max_ctx) + [SEP]
      + s_0 + ... + s_{W-1} + [SEP]
      + encode_right_ctx(right_context, max_right_ctx) + [SEP]
```

- `mid_no_sep` かつ左文脈が空でなく文末終端文字（`。．.！!？?…\n`）で終わらないときは、左の `[SEP]` を省いて文節へ直結する。右文脈側は**先頭**が終端文字のときに `[SEP]` を入れる。
- `char` 語彙は末尾 `max_ctx` 文字、`subword` 語彙は末尾 `max(2 * max_ctx, max_ctx)` 文字を分割してから末尾 `max_ctx` トークンへ切り詰める。右文脈は先頭側で同じ規則。
- 空表記の文節には `[UNK]` 1 トークンを入れ、`1 <= starts[w] < ends[w] <= seq_len - 1` を保証する。
- `cand_ids` `[B, W, K, cand_len]` は `pad` で初期化し、`cand_mask` は有効トークンだけ `1`。
- `read_ids` / `read_mask` `[B, W, max_read_len]` は `has_reading_emb` のときだけ作る。

出力 `RefinerOutput`:

- `err_logits` → `err_probs[w] = sigmoid(err_logits[w])`（文節単位の誤変換確率）
- `cand_logits` → 文節ごとの `[K]`（候補の対数スコア）
- `path_logit` → `has_path_head` のときだけ。無ければ `0.0`

### 2.4 `dict/english.tsv`

- UTF-8 TSV（`english.tsv.gz` のみ存在する場合は自動で gunzip する。先頭が gzip マジックなら圧縮とみなす）。
- **1 行目はヘッダとして無条件に読み飛ばす**。空行と `#` 始まりはスキップし、最初の `\t` で読みと表記に分けて `HashMap<String, String>` に入れる。

---

## 3. Pipeline

```text
入力: reading, left_context, right_context
  │
  ├─ 0. 入力読みの正規化   lattice::normalize_reading_with_map
  │     全角・半角カタカナ（濁点/半濁点結合含む）→ ひらがな、全角数字 → 半角数字
  │     （全角括弧・句読点・長音は保持。`segments` は元読み文字位置へ逆写像）
  ├─ 1. 左文脈エンコード   nayuta_decoder::NayutaEngine::encode_left_context
  │     左文脈末尾をバンドルの表層ハッシュで最長一致分割し、
  │     直近 LEFT_CONTEXT_SLOTS(=6) 語の (hist_ids, hist_func) と
  │     seed_right_id / seed_surface / seed_lemma / seed_particle を構築
  ├─ 2. 境界・カタカナ予測 BoundaryKatakanaModel::predict（無ければスキップ）
  ├─ 3. Stage 1 デコード   decode_with_katakana_nbest(..., MAX_PATHS = 4)
  ├─ 4. カスケード判定     margin = paths[0].total_score - paths[1].total_score
  ├─ 5. Stage 2 Phase C    SurfaceRefiner::refine_batch（1 バッチ）→ fuse_path_score で 1 本選択
  ├─ 6. スパン差し替え     勝者の各文節を p_err と cand_logits で局所編集（追加 forward なし）
  └─ 7. 候補組み立て       convert / segments / candidates_for
```

### 3.1 定数（`crates/nayuta-engine/src/lattice.rs`）

| 定数 | 値 | 意味 |
|---|---|---|
| `MAX_PATHS` | `4` | Stage 1 から取る経路数（校正済み `cascade_paths`） |
| `CASCADE_MARGIN` | `2000.0` | 上位 2 本のスコア差がこれ未満なら Stage 2 を起動 |
| `PATH_COST_DIV` | `500.0` | Stage 1 のコスト差を Refiner のスコア尺度へ写す除数 |
| `SPAN_COST_DIV` | `2000.0` | スパン差し替えで候補コストを融合スコアへ写す除数 |
| `SPAN_TAU_ERR` | `0.70` | スパン差し替えを検討する `p_err` の下限 |
| `SPAN_TAU_MARGIN` | `1.00` | スパン差し替えに要求する融合スコア差 |
| `CANDIDATES_PER_SPAN` | `8` | 1 文節あたりに Stage 1 から引く候補数 |
| `CANDIDATES_FOR_READING` | `16` | `candidates_for` が Stage 1 から引く候補数 |
| `MAX_CANDIDATES` | `8` | 1 文節に返す候補の上限（`BERT_MAX_CANDIDATES` と同値） |
| `RESERVED_TAIL_SLOTS` | `3` | 文節候補の末尾に必ず確保する枠（カタカナ・複合数詞・ひらがな読み） |
| `MAX_SUGGESTIONS` | `9` | `convert` が返す候補文の最大件数 |

括弧だけの読み（`（` `）` `（）` `(` `()` など）は、[`brackets::variants`] が同じ種類（開き / 閉じ / 組）の別表記を最大 8 件返し、文節候補と `convert` の両方に並ぶ（#53）。全角を先、半角（`(` `[` `{`）を末尾に置く。

### 3.2 カスケード判定

- `paths.len() < 2`、または経路に空の表記が含まれる → Stage 2 を省略（`Stage2State::Cascaded`）。
- `margin >= CASCADE_MARGIN` **かつ右文脈が空** → 省略。右文脈があるときは Stage 1 が右文脈を見ないため**必ず** Stage 2 を走らせる。
- Refiner が無い / 無効 → `Stage2State::Unavailable`。ロード済みだが省略 → `Cascaded`。発火 → `Refined(err_probs)`。

### 3.3 Stage 2 Phase C（経路比較）

1. 各経路の各エッジを `Arc { start, end, surface, word_cost }` に写し、文節候補列を `refiner_span_candidates`（採用表記 → Stage 1 候補 → カタカナ → 複合数詞 → 読み、`k` 件で打ち切り）で作る。
2. 表記を復元できた経路が 2 本未満なら省略扱い。
3. `refine_batch(context, right_context, requests)` で**全経路を 1 回の forward** にまとめる。
4. `base_cost = (top_score - path.total_score) / PATH_COST_DIV` として経路ごとに融合スコアを計算する（`fuse_path_score`）:

```text
score = -w_cost * base_cost
      + w_head * path_logit
      + w_err  * Σ_w log σ(-err_logits[w])
      + w_cand * Σ_{w: 有効候補 >= 2 かつ採用表記が候補に含まれる} log p(採用表記)
```

5. 最大スコアの経路を先頭に置き、表記が同じ経路は重複させずに後続へ並べる。勝者の `err_probs` が各文節の曖昧判定に使われる。
6. 勝者の各文節 `w` について、`p_err[w] >= SPAN_TAU_ERR` なら候補列を融合スコアで並べ直し、差し替えるかを判定する（追加の forward は無し）:

```text
fused[w][j] = -((cand[w][j].cost - chosen[w].cost) / SPAN_COST_DIV) + gamma_cand * cand_logits[w][j]
```

- 有効候補（空表記を除く）が 2 件以上、かつ採用表記が候補列にある文節だけが対象
- `fused` 最大の候補が採用表記と異なり、その差が `SPAN_TAU_MARGIN` 以上のとき差し替える
- `gamma_cand` は `surface_refiner.onnx` の metadata（既定は無ければ `1.0`、上書きは `NAYUTA_SPAN_GAMMA`）
- 差し替えた経路を**先頭候補**にし、編集前の勝者経路を 2 番手に残す（フォールバック性の維持）
- 合成候補（カタカナ・複合数詞・ひらがな読み）は採用表記と同じ基準コストを持つ。`0` を入れると「無料の候補」として最上位に来てしまうため
- **既定は無効**。有効化は `NAYUTA_SPAN_REPLACE=1`（校正済みの動作点は `SPAN_*` 定数）。dev セットでは効くが凍結セットでは有意な改善にならないため、`SurfaceRefiner` を v2 分割粒度で再学習するまで既定では切っておく（`docs/v2-longtail-improvement.md` §10）

### 3.4 候補組み立て

- **`convert_with_right_context`**（文全体）: 読み全体に一致するユーザー辞書語（先頭固定分）→ 経路群の表記 → ユーザー辞書語（文脈優先分）→ 英語表記（まだ 9 件未満のとき）→ 2 件未満なら読みそのもの。重複は除去。`MAX_SUGGESTIONS = 9` で打ち切り。
- **`segments_with_right_context`**（文節）: 1 位経路の各エッジについて `Segment` を作る。候補列は `build_segment_candidates` の順:
  1. 採用表記（必ず 0 番）
  2. ユーザー辞書（先頭固定分）
  3. 英語表記（`english.lookup(span)`、`english_conversion` 有効時）
  4. Stage 1 のスパン候補（確定履歴ボーナス降順 → コスト昇順。ボーナスが無ければコスト昇順）
  5. ユーザー辞書（文脈優先分）
  6. 予約枠: カタカナ（`hira2kata`）→ 複合数詞 → ひらがな読み

  辞書候補で上限（8 件）が埋まっても**末尾 3 枠は必ず確保する**（`keep_head = limit - tail.len()`、最低 1 件）。
- **`candidates_for`**（読み 1 語）: ユーザー辞書（先頭固定分）→ 英語 → Stage 1 候補（`CANDIDATES_FOR_READING = 16`）→ ユーザー辞書（文脈優先分）→ カタカナ → 複合数詞 → ひらがな読み。
- 経路が 1 本も無い / 空のときは、読み全体を 1 文節・候補 1 件として返す（変換結果を落とさない）。

### 3.5 Stage 1 デコーダの内部（`nayuta-decoder`）

- Mozc 系のラティス + ビーム探索（`DecoderParams.beam_size`）、語彙コスト整形（`word_cost_scale` / `word_cost_transform` / `span_cost_saturate` + `span_cost_deadband`）、連接コスト、意味左文脈（`semantic_scale` / 距離減衰 / 事前分布ゲート `prior_grace` + `prior_decay`）、collocation、2 パス（`two_pass` + `two_pass_top_paths`）、信頼度ゲート（`use_confidence_gating` / `conf_tau`）を組み合わせる。
- 字形・カタカナ・数詞の合成弧（`katakana_t13n_cost` / `numeral_t13n_cost`、OOV 1 文字弧 `OOV_SURFACE_ID = -1`）を持ち、句読点は `punct_hard_boundary` で強い境界として扱える。
- Int8 量子化 + SIMD（`crates/nayuta-decoder/src/simd.rs`）で候補スコアをまとめて計算する。
- 公開 API: `from_bundle` / `from_bundle_with_profile`（`(engine, DecoderParams)`）、`decode_with_katakana_nbest(reading, boundaries, katakana_probs, params, left, max_paths)`、`candidates_for(reading, max_cands)`（`(surface, word_cost)` 昇順）、`contains_pair(reading, surface)`、`encode_left_context` / `encode_left_context_slots`。
- `DecodeOutput` は `text` / `path: Vec<DecodedEdgeInfo>` / `total_score` / `base_score` / `semantic_score` / `colloc_score` / `n_edges` / `n_hypotheses` / `n_collocation_pairs` / `latency_ms` を持つ。`DecodedEdgeInfo` は `start` / `end` / `surface_id` / `left_id` / `right_id` / `word_cost` / `sem_id` / `unknown` / `surface`（旧 Android の `alignPath` DP 復元は廃止し、エッジが表記を直接持つ）。

---

## 4. 曖昧語（誤変換疑い文節）判定

`evaluate_segment_ambiguity(chosen, user_pinned, mode)`:

| 条件 | 結果 |
|---|---|
| ユーザー辞書の登録語が採用されている | `false`, `0.0` |
| 採用表記が 1 文字のひらがな（`U+3041..=U+3096`） | `false`, `0.0` |
| Stage 2 発火（`Refined(err_prob)`） | `err_prob >= AMBIGUOUS_ERR_PROB (0.35)` で `true`、スコアは `err_prob` |
| Stage 2 カスケード省略（`Cascaded`） | `false`, `0.0`（Stage 1 が十分に自信を持っている） |
| Stage 2 無効（`Unavailable`） | スパン候補の表記ユニーク上位 2 件のコスト差 `< AMBIGUITY_COST_MARGIN (150)` で `true`、スコアは `(150 - diff) / 150` |

文節フォーカスは `initial_segment_index` / `next_segment_index` が決める。`ambiguous_focus` が有効なら最初の曖昧文節（無ければ曖昧度最大）へ入り、確定後は次の曖昧文節へ進む。

---

## 5. ユーザー辞書（`UserDictionary`）

- 保存先: `<data_dir>/user_dict.tsv`。形式は `読み\t表記[\t品詞ID]`（改行区切り、原子的に temp file + rename で保存）。
- 品詞は `nayuta_proto::UserPos`（`proper` / `person` / `place` / `noun` / `other`）。既定の `noun` は 3 列目を省略するため、既存の 2 列 TSV と **100% 互換**。読み込み時は `UserPos::from_id` が空文字を `noun` として扱う。
- 新規追加は先頭へ挿入。既存の `(reading, surface)` は品詞だけ更新し、順序は変えない。`promote()` は順序だけ先頭へ移す。
- **`user_dict_prefer_top`**（エンジン既定 `true`。`set_user_dict_prefer_top` で切り替える。`nayuta-runtime` がロード時と `SetConfig` 時に反映する）: `true` なら全登録語を `user_leading` として最優先。`false` なら `UserPos::is_proper()`（固有名詞・人名・地名）だけを `user_leading` にし、`noun` / `other` は `user_contextual` として候補列の後ろ（文脈ランキング側）へ回す。
- 自動登録（`auto_user_dict`）は `should_auto_learn_user_word` が真のときだけ。`is_known_system_word` が真になる語（システム辞書に存在 / 複合数詞として解釈できる / `english.tsv` の表記と一致 / 表記 == 読み）は登録しない（同音異義語の固定化防止）。
- `prune_once("pruned_auto_homophones_v1", pred)`: 旧版が自動登録したシステム辞書内の一般語を 1 回だけ掃除する。実行済みフラグは `user_dict.tsv.flags` に残し、ユーザーが後から登録し直した語は消さない。

---

## 6. 確定履歴学習（`ChoiceLearner`）

旧 `OnlineLearner`（`scorer.onnx` の `phi` 依存）を置き換えた、文脈付きの選択回数カウンタ。

- 保存先: `<data_dir>/choice_learner.json`。原子的保存（temp file + rename）。
- 定数: `STATE_KIND = "nayuta-choice-learner"`、`STATE_VERSION = 1`、`MAX_ENTRIES = 4096`（超過時は `updatedAt` が古い順に捨てる LRU）、`BONUS_PER_CHOICE = 0.4`、`BONUS_MAX = 2.0`。
- 記録は `online_learning` 有効時のみ。`reading` が空・`chosen` が空・`reading == chosen`・候補が 1 件以下・フィールドが 64 文字超のときは記録しない。
- ボーナスは `(直前語, 読み, 表記)` の一致で引き、`min(count * 0.4, 2.0)`。呼び出し側の文脈が記録時の「直前語」を末尾に含んでいれば同じ文脈とみなす。ボーナスは文節候補の並べ替えキーになる（`build_segment_candidates` の `bonus`）。
- JSON 形式（`choice_learner.json` と `LearningExport` の応答は同一形式）:

```json
{
  "type": "nayuta-choice-learner",
  "version": 1,
  "updateCount": 12,
  "entries": [
    { "previous": "きょうは", "reading": "いいてんき", "chosen": "いい天気", "count": 3, "updatedAt": 1700000000000 }
  ]
}
```

- 旧 `nayuta-online-learner` 形式は `import_json` が `false` を返して拒否し、現在の状態は変えない（`import_online_learning_json` はエラーにする）。

---

## 7. 英単語予測・スペル補完（`EnglishWordList`）

Android `EnglishWordPredictor.kt` と Desktop の実装を統合したもの（`docs/rust-unification.md` §5.2）。

- 語彙は 4 系統を頻度順に統合: 同梱 `data/en_common_words.txt` → 同梱 `data/en_tech_words.txt` → `dict/english.tsv` の表記 → ユーザー語 `<data_dir>/en_words.txt`。
- **第 1 段階**: 先頭文字バケット内の前方一致。素点は `BASE_SCORE(10000) / (rank + BASE_RANK_OFFSET(20))`（`rank` は登録順＝頻度順）に、セッション内採用ブースト `+120 / 回`（上限 `+600`）を加え、完全一致なら `+EXACT_MATCH_BONUS(5000)`、前方一致で余分な文字があれば `-LENGTH_PENALTY(3) × 余分な文字数`。
- **第 2 段階**: 第 1 段階の候補が `limit` 未満かつ入力が `MIN_TYPO_QUERY_LENGTH(3)` 文字以上のとき、Damerau-Levenshtein **距離 1**（置換・欠落・余分・隣接転置）で補完する（長さの差が 2 以上の語は走査しない）。素点は `base_score × TYPO_SCORE_FACTOR(0.7) + 採用ブースト` に、QWERTY 隣接キーへの置換 `+80` / 同文字の押し込み・打ち漏らし `+100` を加える。第 1 段階の候補は常に第 2 段階より前に置く。
- 入力長の上限は `MAX_QUERY_LENGTH = 32`、辞書に載せる語長の上限は `MAX_WORD_LENGTH = 32`。
- 大小文字パターンを継承する（`lower` → そのまま、`Title` → 先頭だけ大文字化、`ALL CAPS` → 全大文字）。`git` → `GitHub` のように固有表記はそのまま返す。
- ホスト側は `InputAction::SuggestEnglish { prefix, limit }` で候補を引き、採用時に `InputAction::RecordAcceptedEnglish(word)` でセッション内ブーストを記録する（パスワード欄では呼ばない）。設定 `english_prediction` が無効なら候補を返さない。

---

## 8. CLI (`nayuta-cli`)

```bash
nayuta-cli convert --text <reading> [--context <ctx>] [--right-context <ctx>] [--assets <dir>] [--data <dir>] [--json]
nayuta-cli segments --text <reading> [--context <ctx>] [--right-context <ctx>] [--assets <dir>] [--data <dir>] [--json]
nayuta-cli repl [--assets <dir>] [--data <dir>] [--context <ctx>]        # モデルロードは 1 回のみ
nayuta-cli parity --input <jsonl|txt> [--assets <dir>] [--data <dir>] [--quiet]   # p50/p95 計測
nayuta-cli refiner-data --input <corpus.jsonl> --out <jsonl> [--level spans|paths|both] [--paths 4] [--candidates 8] [--cost-div <f64>] [--limit <n>] [--assets <dir>] [--data <dir>]   # Stage 2 の学習データ生成
nayuta-cli daemon-status [--socket <path>] [--json]
nayuta-cli user-dict add|remove <reading> <surface> / list / export [--output <file>] / import <file> / clear
nayuta-cli config show [--json] / path / set <key> <value>
nayuta-cli reset-learning
nayuta-cli learning export [--output <file>] / import <file> / reset
nayuta-cli update [--check] [--apply] [--prerelease <bool>] [--json]
```

`refiner-data` は行の `words`（`[読み, 表記]` の列）から正解を作り、Stage 1 n-best の文節候補と局所スコアを
`train_surface_refiner.py` / `train_refiner_paths.py` が読む JSONL へ書き出す
（`crates/nayuta-engine/src/refiner_data.rs`、手順は `docs/v2-longtail-improvement.md` §5.2.1）。
スコアは実行時と同じ尺度にする: 文節は `s1_scores = -(cost - chosen_cost) / SPAN_COST_DIV`、
経路は `base_cost = (paths[0].total_score - total_score) / PATH_COST_DIV`（上記 4. と同じ式）。

`convert` / `segments` / `repl` / `parity` / `refiner-data` はエンジンをインプロセスで開き、`--data` を省略すると `NAYUTA_DATA_DIR` → `dirs::data_dir()` の順で解決する。`user-dict` / `config` / `learning` / `daemon-status` はデーモンへ IPC する（`--socket` か `NAYUTA_SOCKET_PATH`）。
