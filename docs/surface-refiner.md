# Phase 2 設計書: `B=1` 非自己回帰・表記ベース Refiner BERT（SurfaceRefiner）

> 対象 Issue: [#14 別アプローチのAI（文レベルLM / 生成型モデル等）を組み合わせて変換ミスを修正できるようにする](https://github.com/mineral232323/nayuta/issues/14)
> 前提ドキュメント: [docs/design.md](design.md) / [docs/surface-reranker.md](surface-reranker.md)

---

## 1. 背景と Phase 2 の狙い

Phase 1（`surface_reranker.onnx`, `v0.2.13`）では、1 段目 v4a の重複除去済み上位 `K=8` 仮説を `B=8` の 1 パス BERT で再ランキングし、全 4 評価セットで正の改善（`wiki +0.20pt / sns +2.80pt / head +2.55pt / suru +2.00pt`）を達成した。

一方、Phase 1 には構造的な限界が 2 つ残る。

1. **計算量が `B=K`（8 文分）かかる**
   - 14.8MB の 1 層モデルでも 1 回の変換で 8 仮説を同時にエンコードするため、2 層化するとレイテンシが跳ね上がる。
2. **N-best 外の同区切り誤りと、変換後 UX（誤り位置の特定）を扱えない**
   - Step 0 分析では「1 位と同じ分割だが N-best 外にある誤り」が `head_prior_wrong` で **+9.00pt**、`wiki2000` で **+4.00pt**、`suru_amb` で **+4.33pt** 存在する。
   - また Step 2-A（`v0.2.14`）で導入した「曖昧な語だけ候補を出す（ベータ）」は現在 1 段目（ひらがな読みベース）のマージン閾値のみで判定しており、変換後の漢字文脈を踏まえた誤り検出ができていない。

Phase 2 では、**1 段目（または Phase 1）のトップ 1 変換結果（漢字まじり表記）を `B=1` で 1 回通すだけの非自己回帰 Refiner BERT（`SurfaceRefiner`）** を導入し、以下を同時に実現する。

- **誤り検出ヘッド `p_err(w)`（ELECTRA 型）**: 各文節が誤変換である確率を出力 → ライブ変換の自動修正ゲート、および Step 2-A の「曖昧語フォーカス UX」の直接の判定根拠にする。
- **局所候補再採点ヘッド `cand_logits(w, j)`（`SpanScorer` 互換）**: 変換後の漢字文脈を使って、各文節の辞書候補（`<= 8` 件）を 1 パスで採点し直す → N-best 外の同区切り誤りの救済と、単語モード候補順の改善。
- **選択的 Mask-Predict（任意 Pass 2、`B=1` もう 1 回）**: Pass 1 で最も誤り確率が高い 1 文節だけを `[MASK]` に置換して同じ `B=1` モデルにもう 1 回通すことで、自己確証バイアスを構造的に 0 にする。

---

## 2. アーキテクチャ設計

### 2.1 入力フォーマットと語彙

既存 1 段目（`scorer.onnx`）・Phase 1（`surface_reranker.onnx`）と完全に同一の `vocab.txt`（`cl-tohoku/bert-base-japanese-char-v3`、文字単位、6,144 語彙）を共有する。

- 特殊トークン ID は必ず `vocab.txt` から動的に読む（ハードコードしない）:
  - `[PAD] = 0`, `[UNK] = 1`, `[CLS] = 2`, `[SEP] = 3`, `[MASK] = 4`
- 入力列（`B=1`, 1 文字 = 1 トークン）:
  ```text
  [CLS]  確定済み文脈 (末尾最大 MAX_CTX_LEN=32 文字)  [SEP]  s_0  s_1  ...  s_{W-1}  [SEP]
  ```
  - `s_w` はトップ 1 変換結果の第 `w` 文節の表記文字列。
  - 各文節 `w` のトークン範囲 `[starts[w], ends[w])` は文字単位で 1:1 対応するため、常に `1 <= starts[w] < ends[w] <= L - 1` が保証される。
  - したがって左境界 `left_idx = starts[w] - 1`（先頭文節なら `[SEP]`）と右境界 `right_idx = ends[w]`（末尾文節なら `[SEP]`）は必ず有効インデックスになる。

### 2.2 境界認識プーリングと 2 ヘッド構成

エンコーダ出力 `H ∈ R^{B × L × D}` から、各文節 `w ∈ {0, ..., W-1}` について 3 つの表現を抽出する。

- `h_span[w]`: `[starts[w], ends[w])` の平均プーリング（`SpanScorer.pool_spans` と同型、ONNX opset 17 互換の float マスク乗算で実装）
- `h_left[w]`: `H[:, starts[w] - 1, :]`（直前の漢字・助詞または `[SEP]`）
- `h_right[w]`: `H[:, ends[w], :]`（直後の漢字・助詞または `[SEP]`）

#### (1) 誤り検出ヘッド（`err_head`）

現在のスパン内部表記 `h_span` と周辺文脈 `h_left, h_right` の不整合を検出する。

```text
h_ctx_mid = 0.5 * (h_left + h_right)
err_feat  = concat([h_span, h_left, h_right, h_span - h_ctx_mid])   # 4D
err_logit = Linear(D -> 1)(Dropout(GELU(Linear(4D -> D)(err_feat)))) # (B, W)
p_err     = sigmoid(err_logit)
```

#### (2) 局所候補再採点ヘッド（`cand_head`）

周辺漢字文脈と候補表記の文字埋め込みを相互作用させる。候補埋め込み `cand_embed(cand_ids, cand_mask)` は `train/scorer.py` の `SpanScorer` と同じ **非可換・位置重み付き文字埋め込み（`cand_pos=True`、`MAX_CAND_LEN=12`）** を用い、`会社` と `社会` のようなアナグラムも区別する。

```text
h_ctx     = LayerNorm(GELU(Linear(3D -> D)(concat([h_left, h_right, h_span])))) # (B, W, D)
c         = cand_embed(cand_ids, cand_mask)                                     # (B, W, K, D)
cand_feat = concat([h_ctx, c, h_ctx * c])                                       # (B, W, K, 3D)
cand_logit = Linear(D -> 1)(Dropout(GELU(Linear(3D -> D)(cand_feat))))          # (B, W, K)
```

#### (3) Cost-Fused スコア統合

Phase 1 で有効だった Cost-Fused 方式を文節単位に適用する。1 段目の局所スコア `s1_local(w, j)` は、隣接文節 `w-1, w+1` を固定して文節 `w` の表記を候補 `c_j` に差し替えたときの **正確な Stage B 局所コストの符号反転（nat 単位、大きいほど良い）** とする:

```text
local_cost(w, j) = conn(prev_surf, c_j) + conn(c_j, next_surf) - BETA * bert_logp(w, c_j)
s1_local(w, j)   = -local_cost(w, j)
fused_logit(w, j) = s1_local(w, j) + exp(log_gamma_cand) * cand_logit(w, j)
```

- `conn(u, v)` は `bigram.bin` の接続コスト（未登録なら後続語の unigram 辞書コスト）。先頭文節の左接続は `prev_surf = None`（BOS）、末尾文節は右接続項なし。
- `gamma_cand = exp(log_gamma_cand)` は学習可能な正のスカラー（初期値 `1.0`）とし、ONNX の `custom_metadata_map["gamma_cand"]` に保存する。

### 2.3 自己確証バイアス対策と選択的 Mask-Predict（Pass 2）

誤変換表記（例: `動機は間もなく空港に着陸いたします`）をそのまま入力すると、モデルが入力済みの `動機` を信用して修正しなくなる（自己確証バイアス）。以下の 2 段構えで対策し、**Pass 1 のみ** と **Pass 1 + 選択的 Mask-Predict** を同一モデルで比較評価する。

1. **学習時の動的データ拡張（1 モデルで Pass 1 / Pass 2 両対応）**
   - **実誤りビュー**: 1 段目 v4a の実出力をそのまま入力。
   - **合成誤り置換ビュー（ELECTRA 型）**: 複数候補を持つ内容語スパンに対し、確率 `p_corrupt`（既定 `0.25`、1 文あたり最大 2 スパン）で、`softmax(s1_local)` に比例する **現実的なハード負例（別候補）** へ置換し、`is_err = 1` とする。周辺漢字は正解のまま保たれるため、文脈と矛盾する誤変換の検出・修正を密に学習できる。
   - **Mask-Predict ビュー**: 各学習サンプルに対し確率 `p_mask`（既定 `0.30`）で、1 文節だけ（誤り文節があれば優先、無ければランダムな複数候補文節）を **単一の `[MASK]` トークン（長さ 1）** に置換する。
     - 長さ 1 の `[MASK]` に統一することで、誤表記の文字長（例: `どうき` 3 文字 → `同機` 2 文字、`ちゃく陸` 4 文字 → `着陸` 2 文字）がリークするのを防ぐ。
     - `[MASK]` 化されたスパンは `cand_loss` のみを計算し、`err_loss` はマスクアウトする（`[MASK]` 自体は推論時の問い合わせトークンであるため）。

2. **推論時の選択的 Mask-Predict（Pass 2）**
   - **Pass 1（`B=1`）**: トップ 1 変換結果をそのまま入力し、全スパンの `p_err(w)` と `cand_logits_1(w, :)` を得る。
   - **Mask 発動判定**: 複数候補を持つスパンのうち最大の `p_err(w*)` が閾値 `tau_mask` 以上（例: `0.25`）なら、その 1 スパン `w*` だけを単一の `[MASK]` トークンに置換し、**同じ ONNX モデル** を `B=1` でもう 1 回実行して `cand_logits_2(w*, :)` を取得する（Pass 2 の `cand_logits_2(w*, :)` で `w*` の候補スコアを差し替える）。
   - **自動適用ゲート**: `p_err(w) >= tau_err_apply` かつ `fused(best_cand) - fused(orig_cand) >= tau_margin` のときのみライブ変換の表記を自動置換する（高信頼の正解文を壊さないための安全弁）。

### 2.4 ONNX 入出力契約（opset 17 厳守）

`scorer.onnx`（`InferenceScorer`）と同じ入力設計を踏襲し、Android 実装と 100% 一致させる。

| 種別 | 名前 | 型・形状 | 説明 |
|---|---|---|---|
| input | `input_ids` | `int64[batch, seq]` | `[CLS] ctx[:32] [SEP] surf [SEP]`（通常 `batch=1`） |
| input | `attention_mask` | `int64[batch, seq]` | 有効位置 `1`、パディング `0` |
| input | `starts` | `int64[batch, spans]` | 各文節スパンの開始位置（inclusive） |
| input | `ends` | `int64[batch, spans]` | 各文節スパンの終了位置（exclusive） |
| input | `cand_ids` | `int64[batch, spans, K, S]` | 各文節の辞書候補文字 ID（`K=8`, `S=12`） |
| input | `cand_mask` | `int64[batch, spans, K, S]` | 候補文字の有効マスク（`1/0`） |
| output | `err_logits` | `float32[batch, spans]` | 各文節の誤りロジット（`sigmoid` で確率） |
| output | `cand_logits` | `float32[batch, spans, K]` | 各文節の候補スコア（`s1_local` と `gamma_cand` で統合） |

**ONNX opset 17 制約（Phase 1 の教訓）**:
- `bool` 型テンソルの `torch.where` を使わない（ORT opset 17 で `NOT_IMPLEMENTED` になる）。比較結果は `.to(hidden.dtype)` して積・和で表現する。
- `torch.onnx.export(..., dynamo=False, opset_version=17)` でエクスポートする。
- メタデータ（`custom_metadata_map`）に `gamma_cand`, `max_ctx`, `sep_id`, `mask_id`, `arch`, `layer_select`, `k`, `cand_len` を埋め込む。

---

## 3. モデル規模比較と蒸留設計

`B=1` 推論のため、Phase 1（`B=8`）より約 6〜8 倍軽い。Phase 1 で `pretrained-2l` が `[0, 11]`（10 層飛ばし）で `wiki` の長文脈が落ちた教訓を踏まえ、2 層生徒には **連続層 `[0, 1]`（`layer_select="first"`）** を採用する。

| モデル | 層数 / 次元 | 層選択 | 量子化後サイズ目安 | `B=1` CPU 目安 | 役割 |
|---|---|---|---|---|---|
| `teacher-12l` | 12L / 768 | 全層 | (~110MB, GPU 専用) | — | Phase 2 精度上限測定＋オンライン蒸留の教師 |
| `pretrained-1l` | 1L / 768 | `[0]` | **~15 MB** | **~2–4 ms** | 軽量最有力（APK 予算内・Phase 1 置換候補） |
| `pretrained-2l` | 2L / 768 | **`[0, 1]`（連続）** | **~22 MB** | **~4–7 ms** | 表現力強化版（`B=1` なら十分高速） |

### 損失関数とオンライン教師蒸留

`B=1` は 1 バッチあたりの系列数が Phase 1 の 1/8 なので、生徒学習時に `teacher-12l` を `torch.no_grad()` + AMP で **オンライン推論** できる（40,000 文 × 4 epoch でも L4/T4 上で数分）。これにより、動的な合成誤り置換・Mask-Predict の全サンプルに対して正確な教師分布を転写できる。

- **基本損失（教師・生徒共通）**:
  - `L_err`: 有効スパンに対する `BCEWithLogitsLoss(err_logits, is_err, pos_weight=w_pos)`（誤りスパンは少数派なので `pos_weight` でクラス不均衡を補正、既定 `3.0`）。
  - `L_cand_fused`: 正解候補が辞書候補内にある複数候補スパンに対する `CrossEntropyLoss(fused_logits, gold_cand_idx)`（無効候補スロットは `-1e4` でマスク）。
  - `L_cand_raw`: `cand_logits` 単体での `CrossEntropyLoss`（重み `0.3`）。1 段目コストに頼り切らず、漢字文脈そのものの表現を育てる補助項。
- **オンライン蒸留損失（生徒学習時のみ）**:
  - `L_distill_cand`: 教師と生徒の `cand_logits / T`（温度 `T=2.0`）の有効候補上 KL 発散 + 生スコア MSE。
  - `L_distill_err`: 教師と生徒の `err_logits` の MSE + `sigmoid(teacher_err)` をソフトラベルとする BCE。
- **重み初期化**: `pretrained-1l` / `pretrained-2l` は学習済み `teacher-12l` の埋め込み・先頭 `N` 層（`[0]` または `[0, 1]`）・ヘッド重みをコピーして warm-start する（`--init-from-teacher`）。

---

## 4. 学習データ生成（`train/build_refiner_data.py`）

Phase 1 と同じコーパス（Wikipedia + `kokkai_speech`、4 評価セットは CRC32 で完全除外）を入力とし、現行 1 段目 v4a で変換して各文節のアライメント結果を JSONL に書き出す。

各行のスキーマ:
```json
{
  "ctx": "確定済み文脈",
  "read": "どうきはくうこうにちゃくりくした",
  "gold": "同機は空港に着陸した",
  "has_err": true,
  "segments": [
    {
      "rs": 0, "re": 3,
      "read": "どうき",
      "pred": "動機",
      "cands": ["動機", "同期", "同機", "どうき", "動悸", "道義"],
      "s1_scores": [-6.12, -6.45, -6.70, -7.10, -8.30, -8.90],
      "pred_idx": 0,
      "gold_idx": 2,
      "is_err": 1,
      "supervise_err": true,
      "supervise_cand": true
    }
  ]
}
```

アライメント規則:
- 正解単語列 `words = [[r_i, s_i], ...]` から読み区間 `(rs, re) -> gold_surf` と読み位置ごとの文字範囲を構築する。
- 1 段目トップ 1 経路の各アーク `(rs, re, pred_surf)` について:
  1. 候補列 `cands` は辞書 `lex.candidates(read[rs:re])`（最大 8 件、コスト昇順）をベースとし、`pred_surf` が未収録なら末尾に追加する。
  2. `s1_scores` は §2.2 の `s1_local(w, j)`（nat 単位）を計算して格納する。
  3. `(rs, re)` が正解単語の読み区間と一致するとき:
     - `gold_surf in cands` なら `gold_idx = cands.index(gold_surf)`, `is_err = int(pred_surf != gold_surf)`, `supervise_err = True`, `supervise_cand = True`。
     - `gold_surf not in cands`（辞書天井外）なら `gold_idx = -1`, `is_err = 1`, `supervise_err = True`, `supervise_cand = False`。
  4. `(rs, re)` が正解単語の読み区間と不一致（分割誤り）のとき:
     - 正解単語列の同じ読み範囲の結合表記が `pred_surf` と一致する harmless な分割差なら `is_err = 0, supervise_err = True, supervise_cand = False`。
     - 表記も不一致なら `is_err = 1, supervise_err = True, supervise_cand = False`（誤り検出ヘッドが分割誤りも UX 上で警告できるようにする）。
- サンプリング方針: `has_err == True` の文は `--hard-keep 1.0` で全保持、全スパン正解の文は `--easy-keep 0.5` で保持（オンラインの合成誤り置換の母集団としても活用するため、Phase 1 よりやや多めに残す）。

---

## 5. 評価計画（`train/eval_surface_refiner.py`）

Phase 1 と同一の 4 評価セット（`wiki2000`, `sns2000`, `head_prior_wrong`, `suru_amb`）および Issue #14 定性例で、以下の 6 条件を横並び比較する。

1. `stage1`: 現行 1 段目 v4a のみ
2. `phase1`: Phase 1（`surface_reranker_pretrained-1l.onnx`, `tau=3.0`）のみ
3. `phase2_pass1`: Stage 1 → Phase 2 Refiner（Pass 1 のみ）
4. `phase2_mask`: Stage 1 → Phase 2 Refiner（Pass 1 + 選択的 Mask-Predict）
5. `phase1+phase2_pass1`: Phase 1 → Phase 2 Refiner（Pass 1 のみ）
6. `phase1+phase2_mask`: Phase 1 → Phase 2 Refiner（Pass 1 + 選択的 Mask-Predict）

出力メトリクス:
- **文完全一致率（Exact Match）** および 1 段目比差分（`pt`）
- **自動修正の内訳**: `fixed`（誤り→正解）/ `broken`（正解→誤り）/ `changed`（誤り→別の誤り）
- **誤り検出 UX 指標（`p_err`）**: スパン単位の AUROC / AP、および閾値 `tau_err ∈ {0.15, 0.25, 0.35, 0.50}` ごとの Precision / Recall / F1 / ハイライト率（全スパンのうち何 % を曖昧語として強調するか）
- **レイテンシ**: CPU `B=1` の Pass 1 単発 ms と、Mask-Predict 発火率を加味した実効平均 ms

---

## 6. 実装・実験ステップ

1. **Python パイプライン実装（Mistral Vibe）**
   - `train/surface_refiner.py`: モデル本体（`SurfaceRefiner`, `InferenceRefiner`, エンコード関数, 動的拡張, 損失・蒸留）
   - `train/build_refiner_data.py`: 1 段目アライメント＋局所コスト計算データ生成
   - `train/train_surface_refiner.py`: 12L Teacher 学習 + `pretrained-1l` / `pretrained-2l [0,1]` オンライン蒸留学習
   - `train/export_refiner_onnx.py`: ONNX opset 17 書き出し + int8 動的量子化 + 数値一致・`B=1` レイテンシ計測
   - `train/eval_surface_refiner.py`: 6 条件一括評価（Phase 2 単体 / Phase 1+2 / Pass 1 / Mask-Predict / UX `p_err` 指標）
   - `scripts/colab_train_refiner.py` & `notebooks/train_surface_refiner.ipynb`: Google Drive（`/content/drive/MyDrive/nayuta-refiner-v1`）自動保存・冪等再開対応の Colab 一気通貫スクリプト＆ノートブック
   - ローカル CPU スモークテスト（データ 20 文生成 → mini 学習 → ONNX 書き出し・int8 量子化・数値一致 → 評価スクリプト完走）
2. **Colab GPU 学習・評価**
   - `teacher-12l` / `pretrained-1l` / `pretrained-2l [0,1]` を学習し、6 条件の実測表をもとに採用モデルと Phase 1 との併用/置換を判断する。
3. **Android 統合（実測確認後）**
   - `SurfaceRefiner.kt` 新規追加、`LatticeConverter.kt` の自動修正＋`Segment.ambiguous` / `Segment.candidates` への直結、実 ONNX JVM テスト、モデル公開、`v0.2.15` リリース。
