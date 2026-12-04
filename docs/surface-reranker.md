# 非自己回帰（1 パス / BERT 系）2 段目リランカー設計書（Issue #14）

> 状態: Phase 1 v2（`pretrained-1l`）Android 統合・アセット配布対応済み / 最終更新: 2026-12-04

## 1. 背景と方針

現行の Nayuta（v0.2.10〜、Stage B + Cost-Fused Listwise v4a）は「単語ラティス + bigram + 読みベース文字 BERT スパン採点器（`SpanScorer`, 14MB int8, 6〜20ms）」により高速・省電力に動作するが、構造的に**変換後の表記文（漢字列）全体を読んで自然さを判定できない**。

例:
- `きしゃする → 記者する`（正解: `帰社する`）
- `にほんごのへんかんせいど → 日本語の変換制度`（正解: `日本語の変換精度`）
- `みんいのそんちょう → 民意の村長`（正解: `民意の尊重`）

Nayuta の強みである **低計算量・低消費電力・完全オンデバイス** を守るため、自己回帰の生成 LM ではなく **非自己回帰（1 パス / BERT 系）** にこだわって 2 段階で拡張する。

```
Phase 1（本設計）: 表記文リランカー（Surface Cross-Encoder BERT, B=K 1パス）
                  ＋ 確信度ゲートによる省電力実行
Phase 2（次期）  : 表記ベース Refiner（B=1 1パス局所差し替え）
                  ※ Phase 1 の表記文 BERT バックボーンを共有し、1 モデル 2 ヘッド化も視野
```

---

## 2. Phase 1 アーキテクチャ（Surface Cross-Encoder）

### 2.1 パイプライン

```
入力（かな） + 直前文脈（最大 32 文字）
   ↓
[1 段目] LatticeConverter（既存・6〜15ms）
   単語ラティス → bigram 誘導ビーム → 読みベース SpanScorer（14MB）
   → 上位候補列 [(surface_0, cost_0), (surface_1, cost_1), ...]
   ↓
[省電力ゲート] 確信度判定
   - 重複除去後の候補数が 1 以下 → スキップ（0ms）
   - cost_1 - cost_0 >= margin_threshold (τ) → スキップ（0ms）
   ↓ （1 位と 2 位が接戦のときのみ）
[2 段目] SurfaceReranker（新規・事前学習 char-BERT から均等層抽出 1 層 / hidden 768 / 約 15MB int8）
   上位 K 本（既定 K=6〜8）の表記文を 1 回のバッチ forward で採点
   input_k = [CLS] context [SEP] surface_k [SEP]
   output  = surface_score_k (スカラー)
   ↓
[最終スコア統合]
   final_cost(k) = stage1_cost(k) - γ · surface_score(k)
   （最小コストの候補を 1 位にする）
```

- 1 段目のコスト（辞書 unigram + bigram + 1 段目 BERT + ユーザー辞書 + オンライン学習）を土台にするため、既存のパーソナライズやユーザー辞書の挙動を壊さない。
- モデル未配置時・設定オフ時は自動で 1 段目の結果をそのまま返す。

### 2.2 モデル仕様（v2 採用モデル `pretrained-1l`）

| 項目 | 仕様 |
|---|---|
| バックボーン | `tohoku-nlp/bert-base-japanese-char-v3`（12 層 / hidden 768）から**均等層抽出で 1 層**（`layer_select=even` → `[0]`）を切り出した生徒 |
| 語彙 | 1 段目と同一の `assets/model/vocab.txt`（7,027 語彙、`CharVocab` 共有） |
| 入力テンソル | `input_ids: int64[B, L]`, `attention_mask: int64[B, L]`（v1 から変更なし） |
| 最大長 | `context <= 32`（`max_ctx`）+ `surface <= 64` + 特殊トークン 3 = 最大 99 |
| プーリング | `cls_surf_mean_max`: `[CLS]` 表現・表記スパンの平均・表記スパンの最大を連結（`3H = 2304` 次元） |
| 出力ヘッド | `Dropout -> Linear(3H, H) -> GELU -> Dropout -> Linear(H, 1)` → `scores: float32[B]` |
| 推論ランタイム | 既存の ONNX Runtime Android を流用（ネイティブ `.so` 追加 0MB） |
| 量子化・サイズ | int8 動的量子化、14.78MB（`assets/model/surface_reranker.onnx`, sha256 `c8797670…136e`） |
| CPU 推論 | 8〜17ms（B=K・`max_ctx=32`。v1 の 64 文字モデル比で約 1.8 倍高速） |

- 表記スパンマスクは **`input_ids` と `attention_mask` だけ** から計算する（`[SEP]` の累積和が 1 の区間＝表記部分）。ONNX の入出力契約が v1 と同じままなので、端末側の `SurfaceReranker.kt` は入力組み立てを変えずにモデルだけ差し替えられる。
- モデルは ONNX メタデータに `gamma` と `max_ctx`（=32）を埋め込み、端末側はそれを読んで重み付けと文脈長を自動で合わせる。メタデータが無いモデルでは既定値（`gamma=1.0` / `max_ctx=32`）にフォールバックする。

> 将来の Phase 2（Refiner）では、このバックボーンの全トークン出力 `last_hidden_state [B, L, H]` の上にスパン採点ヘッドを追加する形で拡張できる。

---

## 3. 確信度ゲート（省電力設計）

ライブ変換の UX を保ちつつ計算量・バッテリー消費を抑えるため、Android 側では **確信度ゲート付きの同期 2 段** を採用する。

- **ゲート条件**:
  1. 1 段目の重複除去済み候補数 `N <= 1` ならスキップ
  2. 1 位と 2 位のコスト差 `margin = cost[1] - cost[0]` が閾値 `τ` 以上ならスキップ
  3. ゲート通過時のみ上位 `topK` 件を `SurfaceReranker` で一括採点
- **閾値 τ の決め方**:
  - 評価セット（dev）上で `τ` を掃引し、「2 段目発火率（例: 30〜50%） vs 精度改善維持率（95% 以上維持）」のパレート最適点を選ぶ。
  - v2 の採用値は **`τ = 3.0`**（4 評価セットで発火率 51〜78%）+ `gamma ≈ 0.994`（ONNX メタデータから読み取り）。
- **UI / 設定**:
  - 既定 ON（設定画面から「表記文 AI 再ランク」の ON/OFF 切替可能）。
  - 接戦時のみ +15〜30ms 増のため、ライブ変換の 500ms 待ちと調和し表示ちらつきが起きない。

---

## 4. 学習・蒸留パイプライン（Google Colab GPU）

推論モデルを **15MB 前後の非自己回帰 char-BERT** に収めながら高い日本語自然さ判定力を得るため、**事前学習済み 12 層日本語 char-BERT を教師にした Cost-Fused Listwise 蒸留** を行う。v1 の失敗（dev 偏り・蒸留ロス・CLS 単独プーリング）を踏まえ、v2 では「均等層抽出」「表記スパン プーリング」「生スコア蒸留」の 3 点を変更した。

1. **Step 0: 評価セット再生成と誤り内訳分析**
   - コーパス（Wikipedia / 国会会議録）から 4 評価セットを再生成:
     `wiki2000` / `sns2000` / `head_prior_wrong` / `suru_amb`
   - 現行 v4a の誤りを「① N-best 内表記ミス / ② N-best 内分割ミス / ③ N-best 圏外（ラティス内）/ ④ 辞書天井外」に分類し、Phase 1 の理論上限と Phase 2 の余地を数値化する。

2. **Step 1: 学習用 N-best データ生成**
   - 現行 1 段目（`lexicon.ndict` + `bigram.bin` + `scorer.onnx` v4a）で学習文から上位 K 候補の `(surface, stage1_cost)` を生成。
   - 正解表記が上位 K に入る文を中心に、1 段目が 1 位を外した **hard negative 文** を厚めに残す（正解が K 外でも gold を仮説に注入した対照サンプルもオプションで併用）。

3. **Step 2: 教師モデル fine-tune（12 層 `tohoku-nlp/bert-base-japanese-char-v3`）**
   - 推論式と一致した Cost-Fused Listwise Loss:
     `z_k = -stage1_cost_k + γ · teacher(ctx, surface_k)`
     `L = CrossEntropy(z, gold_idx)`（`γ = softplus(raw_gamma)` も同時学習）
   - 事前学習で漢字文脈を熟知した 12 層モデルから始めるため、Colab GPU で短時間に強い教師が得られる。
   - 教師自体も v2 では `cls_surf_mean_max` プーリング + `max_ctx=32` で学習し、生徒と完全に同じ入力契約にする。

4. **Step 3: 生徒モデル蒸留（v2: 事前学習 BERT から均等層抽出）**
   - 生徒は `scratch`（from scratch）ではなく **`pretrained-{1..4}l`**（事前学習済み 12 層から `layer_select=even` で均等に層を選ぶ）を基本とする。1 層なら `[0]`、2 層なら `[0, 11]`、3 層なら `[0, 6, 11]`、4 層なら `[0, 3, 7, 11]`。
   - `init_student_from_teacher` で教師の `embeddings` / 選択層 / `head` をそのままコピーして初期化する（蒸留の立ち上がりを速くする）。
   - 損失関数（v2 は生スコア蒸留を追加）:
     `L = (1 - α) · CE(z_student, gold_idx)`
     `    + α · [ w_mse · MSE(raw_student, raw_teacher) + w_kl · T² · KL(softmax(raw_teacher/T) || softmax(raw_student/T)) ]`
     （v2 の採用値は `α=0.3` / `w_mse=w_kl=0.5` / `T=2.0`。KL だけだと候補間のスケール情報が落ちるため MSE を併用する）
   - 生徒の入力は 1 段目と同一の `vocab.txt` を使用。`--dev` 未指定時は train を **分割前に `random.Random(seed)` でシャッフル**してから末尾 5% を dev にする（v1 は dev がコーパス順の末尾に偏っていた）。

5. **Step 4: ONNX 書き出し・int8 量子化・評価**
   - `surface_reranker_fp32.onnx` → int8 動的量子化 → `surface_reranker.onnx`（`opset_version=17`）
   - `custom_metadata_map` に `gamma` / `pooling` / `max_ctx` を埋め込み、端末側（`SurfaceReranker.kt`）が同じ設定で動くようにする。
   - 4 評価セットで「1 段目のみ vs 1 段目 + 教師 vs 1 段目 + 生徒 int8 vs ゲート付き生徒 int8」を比較。
   - 確認済み失敗例（`きしゃする` / `にほんごのへんかんせいど` / `みんいのそんちょう` 等）の定性確認。

---

## 5. 実装ファイル構成

### Python（`train/`）
- `train/surface_reranker.py`: モデル定義（`SurfaceReranker`）・バッチエンコード・ONNX ラッパー
- `train/analyze_errors_v4.py`: Step 0 誤り内訳分析（現行 v4a のボトルネック分類）
- `train/build_surface_nbest.py`: 現行 v4a から 2 段目学習・評価用 N-best JSONL を生成
- `train/train_surface_reranker.py`: 教師 fine-tune / 生徒蒸留の学習スクリプト
- `train/export_surface_onnx.py`: ONNX 書き出し・int8 量子化・出力一致検証
- `train/eval_surface_reranker.py`: 4 評価セットでの精度・ゲート閾値掃引・CPU レイテンシ評価

### Android（`android/`）
- `converter/bert/SurfaceReranker.kt`: ONNX Runtime による 2 段目表記文採点器
- `converter/dict/LatticeConverter.kt`: 確信度ゲート＋2 段目再ランク統合
- `NayutaSettings.kt` / `SettingsActivity.kt`: 2 段目リランカー ON/OFF 設定
- 単体テスト（確信度ゲート・再ランク順序・フォールバック）
- `converter/bert/SurfaceRerankerModelTest.kt`: 実モデル（`assets/model/surface_reranker.onnx`）を JVM の ONNX Runtime で読み、`gamma` / `max_ctx` メタデータ・バッチ 3 件の推論・`max_ctx` 超の長文脈切り詰めを検証する（アセット未配置ならスキップ）

アセットの配布: `scripts/publish_surface_reranker.sh` で `Mineral232323/nayuta-assets` の
`model-surface-v2-1l` リリースへ `surface_reranker.onnx` として公開し、
`scripts/android/fetch_assets.sh`（`NAYUTA_SURFACE_RERANKER` / `NAYUTA_SURFACE_TAG` /
`NAYUTA_SURFACE_SHA256` / `NAYUTA_SURFACE_REQUIRED`）が取得・sha256 検証する。

---

## 6. 実験結果（Step 0・v1・v2）

評価は 4 セット（`wiki2000` / `sns2000` / `head_prior_wrong` / `suru_amb`）各 `eval_limit=500` 文、
確信度ゲート `τ=3.0` 付きの文単位正解率（%）。伸び幅は 1 段目のみ（v4a）との差。

### 6.1 Step 0: 伸びしろの見積もり

1 段目（v4a）の文正解率と、N-best 内に正解が入っている上限（`oracle_topK`）:

| 評価セット | 1 段目のみ | oracle_topK（2 段目の上限） | 伸びしろ |
|---|---|---|---|
| wiki2000 | 63.80 | 80.40 | +16.60 |
| sns2000 | 77.20 | 92.80 | +15.60 |
| head_prior_wrong | 38.53 | 66.30 | +27.77 |
| suru_amb | 63.00 | 84.00 | +21.00 |

- 1 段目の誤りは「① N-best 内の表記ミス」「② 分割ミス」のように **表記文全体を読めば直せる類型** と、「③ N-best 圏外（ラティス内）」「④ 辞書天井外」のように **2 段目では届かない類型** に分かれる。① ② が `oracle_topK` との差（+16〜+28pt）の主成分で、Phase 1（表記文リランカー）の担当範囲になる。
- ③ ④ は Phase 2（Refiner）以降の課題として切り分けた。

### 6.2 v1 → v2 の全モデル比較（int8 ONNX, `τ=3.0`）

v1 の生徒は 3 種とも伸びず（dev 偏り・蒸留ロス・CLS 単独プーリングが原因）、教師 12 層だけが伸びた。
v2 は「均等層抽出 + `cls_surf_mean_max` + 生スコア蒸留 + dev 分割前シャッフル + `max_ctx=32`」で作り直したもの。

| モデル | サイズ | wiki2000 | sns2000 | head_prior_wrong | suru_amb | 平均 |
|---|---|---|---|---|---|---|
| 1 段目のみ（v4a） | — | 63.80 | 77.20 | 38.53 | 63.00 | — |
| **v2 生徒 `pretrained-1l`（採用）** | **14.78MB** | **64.00 (+0.20)** | **80.00 (+2.80)** | **41.08 (+2.55)** | **65.00 (+2.00)** | **+1.89** |
| v2 生徒 `pretrained-2l` | 21.94MB | 63.00 (-0.80) | 81.20 (+4.00) | 41.64 (+3.12) | 65.00 (+2.00) | +2.08 |
| v2 生徒 `scratch-small` | 14.24MB | 63.20 (-0.60) | 80.00 (+2.80) | 41.08 (+2.55) | 63.00 (+0.00) | +1.19 |
| v2 教師 `teacher_12l`（上限参考） | — | 68.40 (+4.60) | 84.20 (+7.00) | 45.04 (+6.52) | 72.33 (+9.33) | +6.86 |

2 段目の CPU 推論時間（`pretrained-1l`, B=K）は 8.0〜17.3ms、発火率は 51〜78%。
v1（6 層 / `max_ctx=64` / CLS プーリング）の `pretrained-2l` が B=8・L=129 で 88.5ms だったのに対し、
v2 は 1.5〜1.8 倍高速。

### 6.3 採用理由（`pretrained-1l`）

- **全 4 評価セットで改善した唯一のモデル**（`pretrained-2l` は wiki2000 が -0.80pt、`scratch-small` は suru_amb が ±0）。偏りなく効くのは実機の変換品質に直結する。
- **14.78MB / 8〜17ms** と最軽量級。APK の増加を 15MB 弱に抑えられ、`τ=3.0` ゲートで実発火は半分程度なのでライブ変換の体感を損なわない。
- `pretrained-2l` は sns2000 でさらに +4.00pt と局所的に強いが、+7MB と引き換えに wiki2000 を落とすため、既定採用は 1 層にした。

### 6.4 今後の改善余地

- **v2.1: 事前学習小型モデル**（例: 4〜6 層の char-BERT を直接 fine-tune）で、層抽出の近似誤差を減らす。教師との差（平均 +6.86pt）が上限の目安。
- **Phase 2: Refiner**（B=1 1 パス局所差し替え）で、N-best 圏外・分割ミス（Step 0 の ②③）に手を付ける。Phase 1 のバックボーンを共有できる。
- 学習データ（wiki 35,000 文 / sns 25,000 文）とエポック数はまだ律速で、`head_prior_wrong`（+2.55pt）は特に伸びしろが大きい。
