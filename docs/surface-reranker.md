# 非自己回帰（1 パス / BERT 系）2 段目リランカー設計書（Issue #14）

> 状態: Phase 1 設計・実装中 / 最終更新: 2026-12-04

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
入力（かな） + 直前文脈（最大 64 文字）
   ↓
[1 段目] LatticeConverter（既存・6〜15ms）
   単語ラティス → bigram 誘導ビーム → 読みベース SpanScorer（14MB）
   → 上位候補列 [(surface_0, cost_0), (surface_1, cost_1), ...]
   ↓
[省電力ゲート] 確信度判定
   - 重複除去後の候補数が 1 以下 → スキップ（0ms）
   - cost_1 - cost_0 >= margin_threshold (τ) → スキップ（0ms）
   ↓ （1 位と 2 位が接戦のときのみ）
[2 段目] SurfaceReranker（新規・6 層 / hidden 384 / 約 14MB int8）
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

### 2.2 モデル仕様

| 項目 | 仕様 |
|---|---|
| バックボーン | 文字レベル BERT（6 層 / hidden 384 / 6 heads / intermediate 1536） |
| 語彙 | 1 段目と同一の `assets/model/vocab.txt`（7,027 語彙、`CharVocab` 共有） |
| 入力テンソル | `input_ids: int64[B, L]`, `attention_mask: int64[B, L]` |
| 最大長 | `context <= 64` + `surface <= 64` + 特殊トークン 3 = 最大 131 |
| 出力ヘッド | `[CLS]` 表現 → `Linear(H, H) -> GELU -> Dropout -> Linear(H, 1)` → `scores: float32[B]` |
| 推論ランタイム | 既存の ONNX Runtime Android を流用（ネイティブ `.so` 追加 0MB） |
| 量子化・サイズ | int8 動的量子化、約 14MB（`assets/model/surface_reranker.onnx`） |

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
- **UI / 設定**:
  - 既定 ON（設定画面から「表記文 AI 再ランク」の ON/OFF 切替可能）。
  - 接戦時のみ +15〜30ms 増のため、ライブ変換の 500ms 待ちと調和し表示ちらつきが起きない。

---

## 4. 学習・蒸留パイプライン（Google Colab GPU）

推論モデルを 14MB の非自己回帰 6 層 BERT に収めながら高い日本語自然さ判定力を得るため、**事前学習済み 12 層日本語 char-BERT を教師にした Cost-Fused Listwise 蒸留** を行う。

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

4. **Step 3: 生徒モデル蒸留（6 層 / hidden 384）**
   - 損失関数:
     `L = (1 - α) · CE(z_student, gold_idx) + α · T² · KL(softmax(z_teacher / T) || softmax(z_student / T))`
   - 生徒の入力は 1 段目と同一の `vocab.txt` を使用。

5. **Step 4: ONNX 書き出し・int8 量子化・評価**
   - `surface_reranker_fp32.onnx` → int8 動的量子化 → `surface_reranker.onnx`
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
