# Nayuta v2 長文・長尾（固有名詞・同音異義語）精度改善計画と実装手順

> 前提ドキュメント:
> - [docs/desktop/ENGINE_SPEC.md](desktop/ENGINE_SPEC.md) — 現行 v2 Hybrid 変換エンジンの契約・定数・アセット仕様
> - [docs/v2-hybrid-integration.md](v2-hybrid-integration.md) — Stage 1（`nayuta-decoder`）＋ Stage 2（`SurfaceRefiner` Phase C）統合メモ
> - [docs/surface-refiner.md](surface-refiner.md) — `SurfaceRefiner` の誤り検出ヘッド・候補再採点ヘッド・Mask-Predict 設計

本書は、出荷アセット（合計 151.9 MB）における `ja-ime-bench` / `AJIMEE-200` の実測分析に基づき、**配布サイズ（約 152 MB）と推論速度（mean ~10 ms / p95 ~23 ms）を維持したまま、長文・未知語・同音異義語の変換精度を引き上げるための設計詳細と作業手順**をまとめる。

---

## 1. 現状のベースラインと課題の位置づけ

出荷アセット（`nayuta_v2_p6.nv2b` 87.6 MB + `surface_refiner.onnx` 61.7 MB + 補助 2.5 MB = **151.9 MB**）のホスト x86_64 実測値（`nayuta-cli parity`、同一採点ハーネス）は以下のとおり。

| ベンチマーク | Nayuta v2 Stage 1 | Nayuta v2 Stage 1+2 | sweet-zenz v1.2 small (単体) | zenz v3.1 xsmall | Nayuta 特徴 |
|---|---:|---:|---:|---:|---|
| `bench500` | 77.6% (388/500) | **80.2% (401/500)** | 79.4% | 74.2% | sweet と統計的に互角（McNemar `p=0.73`）、mean 10.6 ms |
| `standard` | 88.5% (354/400) | **90.5% (362/400)** | **97.8%** | 95.0% | 別解許容時は 95.0% |
| `holdout-2026-12` | 50.0% (42/84) | **54.8% (46/84)** | **82.1%** | 47.6% | 公開直後の Wikipedia / GitHub 長文（中央値 54 文字） |
| `AJIMEE-200`（左文脈あり） | 67.5% (135/200) | **74.0% (148/200)** | **89.0%** | 70.0% | `with_ctx` 71.0% / `no_ctx` 77.0%（実機 Galaxy S24 と完全一致） |

- **強み**: 辞書込み 151.9 MB・平均 10 ms 台という軽量・低遅延領域で、`bench500`（日常文＋数値・人名）では 181 MB 級のニューラル生成モデル（sweet-zenz）と同等の精度が出ている。
- **課題**: 読み長が 50〜100 文字に伸びる百科・技術文（`holdout-2026-12`）や文脈依存の同音語（`AJIMEE-200`）で 15〜27 pt の差が開く。

---

## 2. ボトルネック診断（`holdout-2026-12` 誤り全 38 件の完全分解）

`holdout-2026-12`（84 文）における Stage 1+2 の誤り **38 文すべて** について、`nayuta_v2_p6.nv2b` の `contains_pair`・ラティス DP 分解・Stage 1 ビーム探索（`max_paths` / `beam_size` 拡大）・Stage 2 発火ログを突き合わせた要因内訳は次の 4 つに分かれる。

| 分類 | 件数（割合） | 代表例（正解 → 現行出力） | 真の原因 |
|---|---:|---|---|
| **① ラティス構築不能**（単漢字を繋いでも `.nv2b` から生成不能） | **8 件 (21.1%)** | `日東紡 → 日当帽`、`遼 → 量`、`平昌 → 平生`、`楊瓚 → 養蚕`、`菊池寛 → 菊池甘楽`（計 5 件）<br>※残り 3 件（`黄道十二宮[じゅうにぐう]`、`森陶岳[もりとうたけ]`、`1月4日[1がつ4か]`）はベンチ側の読み付与揺れ＋辞書未登録 | `.nv2b` に該当複合語だけでなく構成単漢字の読み（`ぼう→紡`、`りょう→遼`、`しょう→昌`、`かん→寛`、`とう→陶`）自体が存在しない |
| **② 複合語・外来語として `.nv2b` 未登録**（断片継ぎ接ぎ頼みで `beam=64` でも到達不能） | **7 件 (18.4%)** | 一般複合語 2 件：`官選/公選 → 観戦/光線/高専`、`新券/みなと銀行 → 真剣/港銀行`<br>外来語・生物名 5 件：`スジコガネ → 筋黄金`、`ヘルットニエミ → 減るっとに笑み`（2 件）、`コズムワン → こず無ワン`、`ヌスクァマ → ぬすくぁま` | 二字熟語の抜け、および `boundary_katakana.onnx` のカタカナ合成が `decode_profile` 上で無効化されていることによる漢字当て字崩壊 |
| **③ 辞書に単語登録はあるが Stage 1 の分割・探索で上位 4 経路から脱落** | **17 件 (44.7%)** | 分割負け：`飴屋(#1) → 雨+や`、`兵学(#1) → へ+医学`、`県東部 → 検討+部`、`総裁と → サイト`、`この未確定 → 好み+確定`<br>同音負け：`菜切(#3) → 百鬼`、`瞳孔(#7) → 同項`、`虹彩(#4) → 交際`、`作製(#2) → 作成`、`寄主(#4) → 機種`、`1校(#25) → 1項`、`千里`、`域`、`後`、`擁する` | 長文で全文 4 経路（`MAX_PATHS = 4`）が他文節の揺れで埋まり、Stage 2（Refiner）に正解経路が 1 本も渡っていない |
| **④ Stage 1 上位 4 経路（`oracle@4`）に正解があり Stage 2 で取りこぼし** | **6 件 (15.8%)** | 表記揺れ 3 件：`とくに → 特に`、`体 → 身体`、`食います → 喰います`<br>Stage 2 改悪 1 件：`キノ → きの`<br>純粋な選択ミス 2 件：`ボウマン → 某マン`、`製油所 → 製油書` | Phase C のみ（全文経路選択のみ）で救える実質的な誤りは残り 2〜3 件しかない |

### 2.1 診断から判明したアーキテクチャ上の死角

1. **全文 N-best（`MAX_PATHS`）だけを増やしても天井はほぼ動かない**
   - 出荷 `.nv2b` の `decode_profile` は `beam_size = 16`（`two_pass_top_paths = 6`）であり、重複除去後に残る全文経路は平均 **7.1 本**しかない。
   - `holdout-2026-12` の `oracle@K` は `@4 = 52/84 (61.9%)` → `@8 = 54/84 (64.3%)` → `@16 = @64 = 54/84 (64.3%)` と **+2 件で完全に頭打ち**になる（`beam_size = 64` まで 4 倍に広げても `@64 = 61/84 (72.6%)`）。
   - なお `surface_refiner.onnx` のメタデータ `cand_len = 12` は「1 候補表記あたりの最大サブワードトークン長」（`cand_ids: [B, W, K=8, cand_len=12]`）であり、経路数ではない。
2. **すでに毎回推論している ONNX 出力が 2 箇所で死蔵されている**
   - **死蔵①（Stage 2 のスパン別候補スコア）**: `crates/nayuta-engine/src/engine.rs` の `phase_c` は、各文節の上位 `k = 8` 個の Stage 1 辞書候補（`瞳孔`・`虹彩`・`菜切`・`作製`・`寄主` 等を含む）を毎回 `SurfaceRefiner` に渡して `err_logits[B, W]` と `cand_logits[B, W, 8]` を計算しているが、全文経路の選択（`fuse_path_score`）にしか使わず、**文節単体の表記差し替えを一切行っていない**。
   - **死蔵②（`boundary_katakana.onnx` のカタカナ確率と境界重み）**: 毎回 494 KB の `boundary_katakana.onnx`（`has_katakana_head = 1`）を推論して `boundaries` と `katakana_probs` を `nayuta-decoder` に渡しているが、出荷 `.nv2b` の `decode_profile` が **`katakana_t13n_cost = 0.0`・`katakana_prob_threshold = 0.0`・`katakana_prob_bonus = 0.0`・`boundary_weight = 1.0`（Mozc コスト数千に対し実質ゼロ）** となっているため、`push_katakana_t13n` が一度も発火していない（`holdout` 84 文でモデル有無による出力差 0 件）。

---

## 3. 改善ロードマップ全体像

モデルサイズとレイテンシの制約を守りつつ上記の死角を解消するため、以下の **3 フェーズ** で進める。

```mermaid
flowchart TD
    A["現状: Stage 1 (beam=16, MAX_PATHS=4) + Stage 2 (Phase C 経路選択のみ)"]
    B["Phase 1 (0 MB増 / 0 ms増)<br/>① boundary_katakana プロファイル有効化<br/>② 自立語限定の単漢字コスト下限"]
    C["Phase 2 (0 MB増 / +0〜3 ms)<br/>① v2 分割粒度・コスト尺度で SurfaceRefiner FT<br/>② Phase C 勝者に対するスパン単位差し替え復活<br/>③ 同音競合スパンのカスケード省略防止"]
    D["Phase 3 (+3〜5 MB / 0 ms増)<br/>sem_id = -1（意味ベクトル無し）での<br/>一般複合語・単漢字読み・定番固有名詞の軽量追加"]
    A --> B --> C --> D
```

| フェーズ | 主な対象分類 | サイズ増分 | レイテンシ増分 | 触るレイヤ |
|---|---|---:|---:|---|
| **Phase 1** | ② カタカナ語崩壊 + ③ 不自然な 2 語分割 | **0 MB** | **0 ms** | `crates/nayuta-decoder` + `.nv2b` の `decode_profile` |
| **Phase 2** | ③ 辞書 8 位以内だが全文 4 経路から漏れる同音語 + ④ Stage 2 選択 | **0 MB** | **0〜3 ms** | `train/*refiner*` + `crates/nayuta-engine` + `surface_refiner.onnx` |
| **Phase 3** | ① ラティス構築不能 + ② 未登録二字熟語・固有名詞 | **+3〜5 MB** | **0 ms** | `.nv2b` 辞書ビルダ + `scripts/assets/*` |

> [!IMPORTANT]
> **データリーク防止の鉄則**: `bench500`・`standard`・`holdout-2026-12`・`AJIMEE-200` は最終テストセットとして凍結する。ハイパーパラメータ校正・学習データ作成・辞書追加語の選定で、これら 4 セットの本文や誤り語リストを直接参照してピンポイント追加してはならない（必ず Wikipedia ダンプ / Sudachi 辞書などの外部コーパス・汎用ルールから機械的に生成する）。

---

## 4. Phase 1 詳細手順：`boundary_katakana.onnx` 有効化と Stage 1 分割改善

### 4.1 自立語限定の単漢字コスト下限（`crates/nayuta-decoder`）

現行 `crates/nayuta-decoder/src/decoder.rs` の `build_lattice`（2044 行付近）にある `single_char_cost_floor` は、1 文字表記すべてに適用されるため、そのまま正値を入れると助詞（`は` `が` `を` `の` `に`）や句読点のコストまで跳ね上がり精度が崩壊する（`single_char_cost_floor = 3800` で `bench500` Stage 1 が `77.6% → 52.8%` に低下することを実測確認済み）。

**変更仕様（`crates/nayuta-decoder/src/decoder.rs`）**:
- `single_char_cost_floor` の適用対象を **「機能語・助詞ではなく（`self.is_content` 相当）、かつひらがな 1 文字素通しではない 1 文字漢字エントリ」** に限定する。
- これにより助詞の連接を一切壊さず、`兵学 → へ + 医学`、`日東紡 → 日 + 逃亡`、`飴屋 → 雨 + や` のような「低コスト単漢字＋別語」への不自然な細分化だけを抑制する。

```rust
// crates/nayuta-decoder/src/decoder.rs (build_lattice 内)
let surf = self.index.surface(entry.surface_id);
let is_single_kanji = {
    let mut chars = surf.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) => !('\u{3041}'..='\u{30FF}').contains(&ch) && !is_punct_char(ch),
        _ => false,
    }
};
let is_func = self
    .pos_is_func
    .get(entry.left_id as usize)
    .copied()
    .unwrap_or(0)
    != 0;
if params.single_char_cost_floor > 0
    && word_cost < params.single_char_cost_floor
    && is_single_kanji
    && !is_func
{
    word_cost = params.single_char_cost_floor;
}
```

### 4.2 `decode_profile` のカタカナ合成・境界重み再校正

出荷 `.nv2b` の `decode_profile`（48 個の `f64`、`crates/nayuta-decoder/src/ffi.rs` の `cdparams_from_profile` に対応）のうち、死蔵されている以下の 5 項目を dev セット（`hard_dev + probe_dev` ＋ 外来語を含む Wikipedia dev 文）上でグリッドサーチして更新する。

| `decode_profile` 添字 | パラメータ名 | 現行出荷値 | 探索レンジ目安 | 役割 |
|---:|---|---:|---|---|
| `[18]` | `boundary_weight` | `1.0` | `80.0 .. 250.0` | `boundary_katakana.onnx` の境界確率 `log p` を Mozc コスト尺度に反映（語中分割の抑制） |
| `[28]` | `katakana_t13n_cost` | `0.0` | `4800 .. 6200` | `> 0` にすることで `push_katakana_t13n` を有効化（基底カタカナ弧コスト） |
| `[31]` | `single_char_cost_floor` | `0.0` | `2800 .. 4200` | §4.1 修正後の単漢字自立語コスト下限 |
| `[46]` | `katakana_prob_threshold` | `0.0` | `0.55 .. 0.80` | `katakana_probs` の区間平均がこの閾値以上のとき未知カタカナ弧を合成（T3-2） |
| `[47]` | `katakana_prob_bonus` | `0.0` | `1200.0 .. 2800.0` | 高確信カタカナ区間に対するコスト割引幅 |

> [!NOTE]
> `decoder.rs` の `push_katakana_t13n` には既に `has_common_dict` ガード（同一スパンに `word_cost < 4800` の既知語がある場合は合成しない）と `boundaries[start] >= 0.35 && boundaries[end] >= 0.35` の境界ガードが入っているため、常用漢字語が誤ってカタカナ化される副作用は抑えられている。

### 4.3 プロファイル反映とビルド手順

1. `.nv2b` の `decode_profile` セクション（384 bytes = `48 * f64`）を更新したら、必ずアセット軽量化・検証スクリプトを通す:
   ```bash
   python3 scripts/assets/slim_nv2b.py android/app/src/main/assets/dict/nayuta_v2_p6.nv2b
   python3 scripts/assets/pack_nv2b_v2.py android/app/src/main/assets/dict/nayuta_v2_p6.nv2b
   python3 scripts/assets/pack_nv2b_v2.py --check android/app/src/main/assets/dict/nayuta_v2_p6.nv2b
   ```
2. `crates/nayuta-decoder` を変更した場合はホストテストと Android `.so` 再生成を同一コミットで行う:
   ```bash
   cargo test --workspace
   bash scripts/android/build-rust.sh
   ```

---

## 5. Phase 2 詳細手順：`SurfaceRefiner` の v2 粒度再学習とスパン差し替え復活

### 5.1 現行ハイブリッドでスパン差し替えが効かなかった 3 つの原因

1. **分割粒度の不一致**: 現行 `surface_refiner.onnx`（ModernBERT-ja-70M Phase C）は旧 v1 ラティスの文節単位で学習されているが、v2 `nayuta-decoder` のエッジは形態素（単語）単位に近い。そのため `err_head`（境界認識プーリング `h_left, h_span, h_right`）の分布がずれている。
2. **候補コストの尺度不一致**: `crates/nayuta-engine/src/engine.rs` の `refiner_span_candidates`（713 行付近）が `push(chosen, 0, &mut out)` として採用表記に仮コスト `0` を入れ、他候補には Mozc 生 `word_cost`（`4500〜7500`）を入れている。Cost-Fused 式 `fused[j] = s1_score[j] + gamma_cand * cand_logits[j]` に渡すには、採用表記自身の辞書 `word_cost` を基準にした相対コスト `-(cand_cost - chosen_cost) / SPAN_COST_DIV`（`SPAN_COST_DIV ≈ 500.0`）へ正規化する必要がある。
3. **長文窓とカスケード省略**: `SurfaceRefiner` 学習データの多くが短文だったうえ、`max_ctx = 32` トークンで切られる。また `CASCADE_MARGIN = 2000.0` は全文合計スコア差で判定するため、長文で 1 箇所だけ大差の別候補が混ざると、他の僅差の同音異義スパン（例：`虹彩` vs `交際`）まで Stage 2 ごとスキップされる（`holdout` 誤り 38 件中 10 件がカスケード未発火）。

### 5.2 v2 Stage 1 出力を使った学習データ生成手順

旧 v1 ラティス（`train/build_refiner_data.py`）の代わりに、**出荷 v2 `libnayuta_decoder.so`（＋ `boundary_katakana.onnx`）でコーパスをデコードした出力**から JSONL を生成する。

1. **対象コーパス構成**（目安 30 万〜50 万文）:
   - 日常・対話・Web 文（短〜中文、`bench500` / `standard` 領域の回帰防止）：60%
   - Wikipedia 本文・技術ドキュメントの長文（**読み 50〜110 文字**を明示的にサンプリング）：40%
   - ※凍結テストセット 4 種と重複する記事リビジョン・文はハッシュ照合で除外する。
2. **1 サンプルあたりの記録形式**（`train/train_surface_refiner.py` / `train/train_refiner_paths.py` 互換）:
   - Stage 1 で `decode_with_katakana_nbest(..., max_paths=4)` を走らせる。
   - 各経路の各エッジ `(start, end, chosen_surface, chosen_word_cost)` について、`candidates_for(span_reading, 8)` から候補列 `cands[0..K]` と正規化済み Stage 1 相対スコア `s1_scores[j] = -(cand_cost[j] - chosen_word_cost) / SPAN_COST_DIV`（`chosen` 自身は `0.0`）を付与する。
   - 正解文を同じスパン境界へアラインメントし、一致しないスパンに `is_err = 1`、候補内に正解表記があれば `gold_idx` を付与する。

#### 5.2.1 生成コマンド（実装済み: `nayuta-cli refiner-data`）

`train/build_refiner_data.py` は v1 アセット（`lexicon.ndict` / `bigram.bin` / `scorer.onnx`）前提で
v2 では動かないため、v2 Stage 1 をそのまま回す生成器を `nayuta-cli` に置いた
（`crates/nayuta-engine/src/refiner_data.rs` がラベル付けの実装、`crates/nayuta-cli` が JSONL 書き出し）。
正解は行の `words`（`[読み, 表記]` の列）から作り、読みの連結が `read` と一致しない行は捨てる。

```bash
# span レベル（train_surface_refiner.py 用）
./target/release/nayuta-cli refiner-data \
    --input data/dev/valid.jsonl --out logs/refiner_v2/train_spans.jsonl \
    --level spans --paths 4 --candidates 8 \
    --assets android/app/src/main/assets

# 経路レベル（train_refiner_paths.py 用）と両方
./target/release/nayuta-cli refiner-data \
    --input data/dev/valid.jsonl --out logs/refiner_v2/train_both.jsonl \
    --level both --paths 4 --candidates 8
```

- `--level spans` は先頭経路（Stage 1 の Top-1）の文節列を出す。`paths` は n-best 全経路と
  `span_cands`（経路をまたいだ `(start, end)` の和集合）を出し、**正解表記が n-best に無い文は捨てる**
  （`skipped_paths` に計上）。`both` は 1 ファイルに両方を書く（各ローダは他方の行を読み飛ばす）。
- `s1_scores` は実行時と同じ `-(cost - chosen_cost) / SPAN_COST_DIV`（既定 `2000`、`--cost-div` で変更）。
  v1 の学習時は連接コスト込みの生コスト（数千のオーダー）だったため、**v1 の `.pt` から継続する場合は
  尺度が違う**点に注意。今回のように HF ベースから学習し直す場合は実行時と揃う。
- 経路レコードの `base_cost` も実行時（`engine.rs` の Phase C）と同じ
  `(最良経路の total_score - その経路の total_score) / PATH_COST_DIV`（`500`）にする。
  最良経路が `0.0` で他が正になる。生の `-total_score` を入れると `train_refiner_paths.py` が
  学ぶコスト重みの尺度が実行時と 500 倍ずれ、経路選択が壊れる（実測は §10.5）。
- 出力は `train_surface_refiner.load_jsonl` / `train_refiner_paths.load_records` でそのまま読めることを
  確認済み（2026-12-21、`data/dev/valid.jsonl` の 40 文で span 410 文節・経路 20 文）。

### 5.3 Refiner FT → 経路ヘッド学習 → ONNX 書き出し・軽量化手順

**重要**: ONNX の入出力テンソル名（8 入力・3 出力）と使用演算子を変えないことで、追跡済みの 42 op 限定 `jniLibs/arm64-v8a/libonnxruntime.so` を再ビルドせずにそのまま動かせる。出荷モデルは実測で **8 入力**（`input_ids` / `attention_mask` / `starts` / `ends` / `cand_ids` / `cand_mask` / `read_ids` / `read_mask`）・**3 出力**（`err_logits` / `cand_logits` / `path_logits`）・**41 op**。

> [!WARNING]
> **開始点の `.pt` が無い（2026-12-21 確認）。** 出荷物は int8 量子化済みの `.onnx` だけで、
> `train_surface_refiner.py` に渡せるチェックポイントはリポジトリに存在しない。`--init-ckpt`
> を省略すると `--arch modernbert-70m` の素の重みから**一から学習**することになり、
> 「FT」ではなく再学習になる（コスト・精度とも前提が変わる）。開始点を用意する手段
> （Phase C 学習時の `.pt` を保管する / ONNX から重みを移植する）を先に決めること。
> `--exclude-mlp-wo` と `--cand-tol` の仕様も下の注記を参照。

> [!NOTE]
> **既定の `uv` 環境は CPU 版 torch**（`pyproject.toml` の `pytorch-cpu` index、実測
> `torch 2.15.0+cpu` / `cuda False`）。70M のモデルを 30〜50 万文で回すなら GPU が要る。
> RTX 50 系（`sm_120`）は cu128 版が必須なので、`uv sync --index https://download.pytorch.org/whl/cu128`
> で入れ直すこと（手順は [phase2-local-gpu-runbook.md](phase2-local-gpu-runbook.md) §2.2）。

```bash
# 0. 前提: v2 分割粒度の学習データ（§5.2）と開始点の .pt を用意する
#    v2 の .pt が無い場合、--init-ckpt 無しは「再学習」になる点に注意

# 1. Stage 2 本体（err_head + cand_head + ReadingSpanEmb）を v2 分割・長文混合データで FT
uv run python -m train.train_surface_refiner \
    --arch modernbert-70m \
    --init-ckpt logs/refiner_v2/modernbert_70m_base.pt \
    --use-reading-emb --mid-no-sep \
    --p-ctx-slice 0.5 --p-cmlm 0.3 \
    --margin-weight 0.2 --margin 0.5 \
    --train logs/refiner_v2/train_spans.jsonl \
    --out logs/refiner_v2/modernbert_70m_v2span.pt \
    --epochs 2

# 2. Phase C 経路比較ヘッド（path_head + path_w_*）を v2 4-best 経路データで学習
#    （補助損失 --aux-refiner-weight 0.3 で err_head / cand_head の校正を維持する）
#    入力の指定は --train / --dev（--data という引数は無い）
uv run python -m train.train_refiner_paths \
    --init-ckpt logs/refiner_v2/modernbert_70m_v2span.pt \
    --train logs/refiner_v2/nbest_train.jsonl \
    --dev logs/refiner_v2/nbest_dev.jsonl \
    --aux-refiner-weight 0.3 \
    --out logs/refiner_v2/modernbert_70m_v2path.pt

# 3. ONNX opset 17 書き出し + INT8 量子化（mlp/Wo 除外検証込み）
#    --exclude-mlp-wo は *.nomlpwo.onnx を「追加候補」として作り、--cand-tol（既定 0.15）で
#    量子化誤差を比べて最良のものが --out にコピーされる。--out が必ず nomlpwo 版になるわけではない。
uv run python -m train.export_refiner_onnx \
    --checkpoint logs/refiner_v2/modernbert_70m_v2path.pt \
    --exclude-mlp-wo \
    --fp32-out logs/refiner_v2/refiner_fp32.onnx \
    --out android/app/src/main/assets/model/surface_refiner.onnx

# 4. FP16 格納 + Unigram 語彙剪定（約 100 MB -> 約 61.7 MB、必須）
python3 scripts/assets/slim_refiner.py \
    --onnx android/app/src/main/assets/model/surface_refiner.onnx \
    --vocab android/app/src/main/assets/model/unigram_vocab.tsv \
    --verify
```

### 5.4 Rust エンジン側のスパン差し替え（実装済み）

`crates/nayuta-engine/src/{engine.rs,lattice.rs}` に実装した内容（契約は
[docs/desktop/ENGINE_SPEC.md](desktop/ENGINE_SPEC.md) §3.1・§3.3 を同時に更新済み）。

1. **`refiner_span_candidates` の実コスト保持**: `push(chosen, edge.word_cost, ...)` とし、
   合成候補（カタカナ・数詞・ひらがな読み）にも同じ基準コストを与える。`0` のままだと
   「無料の候補」として融合スコア最上位に来る。
2. **Phase C 勝者に対する局所スパン差し替え（追加 forward 0 回）**: `phase_c` で勝者を決めた
   直後、文節ごとに次を判定する（判定は `lattice::choose_span_replacement` に閉じている）。

   ```text
   fused[w][j] = -((cand[w][j].cost - chosen[w].cost) / SPAN_COST_DIV) + gamma_cand * cand_logits[w][j]
   ```

   - `err_probs[w] >= SPAN_TAU_ERR` かつ `fused[best] - fused[chosen] >= SPAN_TAU_MARGIN` のとき、
     勝者経路の第 `w` 文節の表記を差し替えた経路を**先頭候補**にし、編集前の勝者を 2 番手に残す
   - `gamma_cand` は `surface_refiner.onnx` の metadata（`0.832002`）をそのまま使う
   - 実装は `NayutaEngine::span_replaced_path`。**既定は無効**で、`NAYUTA_SPAN_REPLACE=1` で有効化する（理由は §10.3）
3. **カスケード省略条件の精緻化は実装しない（実測で棄却）**: 先頭経路にコストの近い同音別表記が
   あるとき Stage 2 を省かない案を実装して測ったところ、dev 4,242 文で**精度差 0 件**、
   `wiki2000` の mean レイテンシが **11.2 ms → 14.1 ms（+26%）** だった。同音候補を持つ文節は
   すでに Stage 2 が走っているケースが大半で、走らせても勝者経路が変わらないため。
   左文脈があるときも必ず走らせる案（§5.4 初版）も同じ理由で採らない（実運用の常時発火になる）。
4. **未実施**: Mask-Predict の再推論（§5.4 初版の任意拡張）と、`SurfaceRefiner` 自体の
   v2 分割粒度での再学習（§5.3）。後者は学習データ生成に Stage 1 全コーパスの再デコードが要り、
   本 PR の範囲外。


---

## 6. Phase 3 詳細手順：意味ベクトル無し（`sem_id = -1`）軽量辞書拡充

### 6.1 容量見積もり

`NV2B` v2 レイアウト（`scripts/assets/pack_nv2b_v2.py`）では、意味ベクトル（`sem_int8_rows` 128 B/語 + `hr_rows_*`）を増やさず **`sem_id = -1`（未インデックス）** として辞書エントリだけを追加する場合、1 エントリあたりの増分は次になる（§6.4 で実測）。

- `entry_words`: **12 bytes / エントリ**（実測で一致）
- 文字列（`s_bytes` / `r_bytes` + 32 件ブロックオフセット）: 既存の読みを再利用できるかで変わる
- **合計（実測）**: 単漢字読み（読み再利用）で **15.4 B/エントリ**、新規読み＋新規表記の複合語・固有名詞で **62.4 B/エントリ**
  - 10 万件で **1.5 MB**（単漢字系）/ **6.2 MB**（複合語系）。§6 の初版見積もり（2.7〜3.4 MB）は複合語では約 2 倍甘い

> [!IMPORTANT]
> `surface_id` は **20 bit**（`params` の上限）なので、追加できる表層は **142,910 件**が上限。NEologd 全量（約 83 万語）は入らない。

`sem_id = -1` の語は Stage 1 の意味内積項を持たない（`protect_unindexed_margin = 400.0` で保護される）が、Stage 2 `SurfaceRefiner` がサブワード埋め込みで候補採点を行うため、意味ベクトル無しでも文脈選択は機能する。ただし出荷 `.nv2b` の `sem_nonneg_mode = 2` では、同一スパンに未インデックス表記が 1 つでもあると**その文節全体の負のコサインが 0 に潰れる**ため、`sem_id = -1` の追加は既存語の意味スコアに副作用を持ち得る（§6.4）。


### 6.2 追加対象エントリの機械的抽出ルール

SudachiDict（`full`）および Wikipedia 日本語版ダンプ（見出し語・リダイレクト・読み仮名抽出）と現行 `.nv2b` の差分を取り、以下の 4 カテゴリを抽出する。

1. **常用・準常用漢字の単漢字読み抜け**:
   - 例：`遼（りょう）`、`寛（かん）`、`昌（しょう）`、`紡（ぼう）`、`陶（とう）` など、JIS 第 1・第 2 水準漢字の音訓読みで `.nv2b` にバケットが無いもの（高めの `word_cost` で登録し、単体暴発を防ぎつつ複合語・人名分割時のラティス断裂をなくす）。
2. **一般二字・三字熟語の抜け**:
   - Sudachi Core/Full に存在する一般名詞・サ変名詞のうち `.nv2b` 未登録の語（`官選`、`公選`、`新券` 等）。
3. **Wikipedia 被リンク数上位の固有名詞・企業略称・地名**:
   - 被リンク数閾値（例：被リンク ≥ 20）で機械的に足切りした人名・企業略称・施設名（例：`日東紡`、`菊池寛`、`みなと銀行` クラスの基本固有名詞）。
4. **複合語の連濁・清音読みバリエーションと異表記**:
   - 既存エントリの連濁双対（例：`菜切り包丁[なきりぼうちょう]` に対する `菜切包丁[なきりほうちょう / なきりぼうちょう]`、および `平昌[ぴょんちゃん]` に対する漢字音読み `平昌[へいしょう]`）。

### 6.3 バンドル再生成時の必須パイプライン

> [!WARNING]
> **以下のコマンド列は v1 バンドル前提で、出荷 v2 アセットには効かない**（§6.4 で実測）。
> `slim_nv2b.py` は v2 を読めず `error: 未対応のバージョン 2` で終了し、`pack_nv2b_v2.py` は
> v2 ファイルに対して `既に version 2 です` と表示して何もしない。Phase 3 を回すには
> **v2 を読んで書けるビルダを先に用意する**必要がある。

`.nv2b` に新しい表記文字列を追加したときは、Refiner 側の Unigram 語彙剪定マスク（`scripts/assets/refiner_vocab_keep.b64`）も更新しないと、新規表記に含まれるサブワードが `<unk>` や 1 文字分割に落ちる場合がある。処理順は次のとおり（1 のバンドル書き換えだけが未実装）。

```bash
# 0. v2 を読んでエントリを追加し、v2 のまま書き戻す（ビルダは未実装。§6.4 の仕様参照）
python3 scripts/assets/expand_nv2b.py \
    --bundle android/app/src/main/assets/dict/nayuta_v2_p6.nv2b \
    --entries /tmp/phase3/entries.tsv --out /tmp/phase3/nayuta_v2_p6.nv2b

# 1. 追加後のバンドルを検証（`pack_nv2b_v2.py --check` は版数マーカーしか見ないので、
#    既存ペアの保持・セクション長・読み順はビルダ側の自己検証で担保する）
./target/release/nayuta-cli convert --text にっとうぼう --assets /tmp/phase3  # 実ローダで開けること

# 2. 新しい .nv2b の表層を網羅するよう Refiner 語彙 keep マスクを更新し、Refiner を再スリム化
python3 scripts/assets/slim_refiner.py --build-mask \
    --bundle /tmp/phase3/nayuta_v2_p6.nv2b \
    --corpus data/lexicon_v3_wiki12m.tsv --corpus data/valid_v3.jsonl
python3 scripts/assets/slim_refiner.py \
    --onnx android/app/src/main/assets/model/surface_refiner.onnx \
    --vocab android/app/src/main/assets/model/unigram_vocab.tsv \
    --verify
```

リリース経路は **`scripts/desktop/fetch_assets.py` の `V2_BUNDLE_SHA256` 1 箇所**だけが正（`scripts/android/fetch_assets.sh` は SHA を持たない薄いラッパ）。`android/app/src/main/assets/dict/` は追跡外（`.gitignore`）なので、バンドルの更新は「アセットのリリース＋定数の更新」で行い、リポジトリにバイナリをコミットしない。

---

### 6.4 Phase 3 の実測と、現行ツールでは回せない理由（2026-12-21）

§6.1〜§6.3 の前提を実アセット・実ローダで検証した結果を記録する。**Phase 3 は「ビルダを実行する」フェーズではなく「ビルダを書く」フェーズ**であることが分かった。

#### 6.4.1 ツールの現状

| ツール | 現状 | 出荷 v2 に対して |
|---|---|---|
| `scripts/assets/pack_nv2b_v2.py` | v1 → v2 変換専用。`assemble()` は汎用ライタとして再利用可 | `既に version 2 です` で**何もしない**（冪等） |
| `scripts/assets/slim_nv2b.py` | v1 の `entries` 16 B 前提 | `error: 未対応のバージョン 2` で**異常終了** |
| `scripts/eval/decode_profile_sweep.py` | `decode_profile` 384 B の in-place 書き換えのみ | 動く（Phase 1 の校正用） |
| Rust（`crates/nayuta-decoder/src/bundle.rs`） | 読み取り専用。ライタ無し | — |
| `train/` | `NV2B` 非対応 | — |

#### 6.4.2 追記の実装仕様（実測ベース）

- **末尾追加は不可**。読みは UTF-8 バイト順で二分探索され（`index.rs::get_range`）、エントリはバケット連続配置なので、途中の読みを足すと後続が全部ずれる。**全体書き換え**が必要で、Python 実装で **+10 万件 2.8 秒**。
- 変更が要るセクションは 34 中 **8 個**: `params` / `bucket_offs` / `entry_words` / `r_bytes` / `r_bases` / `r_lens` / `s_bytes` / `s_bases` / `s_lens` / `l_bits` / `l_rank` / `ortho16`。`sem_*` / `hr_*` / `colloc_*` / `mozc_conn` / `pos_*` / `l_vals` / `l_bytes` / `decode_profile` はバイトコピーで済む（これが `sem_id = -1` の利点）。
- **Mozc POS id の対応表が無い**。`left_id` / `right_id` を誤ると連接コストが 0 になり、その語が不当に安くなる。追加語の POS 写像を用意しないと安全に増やせない。

#### 6.4.3 被覆と、Phase 3 で動く範囲

- §6.2 の単漢字読みの例 **5 件（`りょう→遼` `しょう→昌` `かん→寛` `ぼう→紡` `とう→陶`）は実際に未登録**（`nayuta-cli segments` の候補列に出ない）。
- ただし **単漢字読みを足しても単体変換は変わらない**（`りょう` は依然 `量`、`しょう` は `症`）。効くのは **ラティスが繋がる複合語**（`日東紡` など）側で、これは §2 の分類 ①（8 件 / 21.1%）に対応する。
- **既存の読みバケットに語を足しても順位は動かない**。`かんせん→官選` `こうせん→公選` `しんけん→新券` は追加後も 感染 / 高専 / 真剣 に負ける（§2 の分類 ② はコスト校正か Stage 2 側の仕事）。
- 出荷エントリの **76.9% が既に `sem_id = -1`** なので、この機構自体は本番実績がある。

#### 6.4.4 候補ソースと試験ビルド

- **KANJIDIC2**（外部・1 ダウンロード）から単漢字の音訓読みを機械的に引くと、差分 **13,811 件 / +212 KB**。ただし上記のとおり単体変換は動かない。
- 複合語・固有名詞は **NEologd** が `日東紡` `菊池寛` をそのまま含む。こちらは 62.4 B/エントリなので 10 万件で +6.2 MB。
- 試験ビルド（`/tmp` 上の作業のみ・出荷アセットは未変更）で確認したこと:
  - 無変更での再構築は**バイト一致**（既存 1,097,298 ペアが全保持）
  - 実 CLI が新バンドルをロードし、`にっとうぼう→日東紡` `きくちかん→菊池寛` が 1 位になる（辞書機構の動作確認）
  - 上記 2 語はデモ用の手動エントリで、**出荷には入れない**（§3 のリーク防止規律）

#### 6.4.5 結論

Phase 3 は「+3〜5 MB で ① を 8 件救う」見込みに対して、**v2 ライタ・POS 写像・語彙マスク更新の 3 点を新規実装する必要がある**。Phase 2（Stage 2）で ③ を先に取るほうが投資対効果が高い、という §2 の判断はこの実測でも変わらない。


---

## 7. 評価・回帰テスト手順と採用ゲート

各フェーズの変更ごとに、以下の同一コマンドで **Stage 1 単体** と **Stage 1+2** の両方を計測し、どの段がどれだけ寄与したかを切り分けて記録する。

### 7.1 ベンチマーク一括計測コマンド

```bash
cargo build --release -p nayuta-cli

# Stage 1 単体（boundary_katakana.onnx は有効、SurfaceRefiner のみ無効）
for s in bench500 standard holdout-2026-12 ajimee_ctx; do
  ORT_DYLIB_PATH=/home/ryouta/.local/lib/nayuta/libonnxruntime.so \
  NAYUTA_SURFACE_REFINER=0 \
  ./target/release/nayuta-cli parity \
    --input ".cache/japanese-ime-bench/parity_${s}_in.jsonl" \
    --assets android/app/src/main/assets \
    --data /tmp/nayuta-bench-data \
    > "/tmp/parity_${s}_s1.jsonl"
done

# Stage 1 + Stage 2（出荷構成）
for s in bench500 standard holdout-2026-12 ajimee_ctx; do
  ORT_DYLIB_PATH=/home/ryouta/.local/lib/nayuta/libonnxruntime.so \
  ./target/release/nayuta-cli parity \
    --input ".cache/japanese-ime-bench/parity_${s}_in.jsonl" \
    --assets android/app/src/main/assets \
    --data /tmp/nayuta-bench-data \
    > "/tmp/parity_${s}_s12.jsonl"
done
```

> [!WARNING]
> `ORT_DYLIB_PATH` を未設定にして Stage 1 を測ると、`SurfaceRefiner` だけでなく Stage 1 側の `boundary_katakana.onnx` までロード失敗して両方無効になる。**Stage 1 単体を正しく測るときは必ず `ORT_DYLIB_PATH` を設定したうえで `NAYUTA_SURFACE_REFINER=0` を使うこと**。

### 7.2 採用ゲート（出荷判定基準）

1. **精度条件**:
   - `bench500`: 現行 **80.2% (401/500) 以上**（日常＋数値・人名での退行ゼロを必須ゲートとする）
   - `standard`: 現行 **90.5% 以上**
   - `AJIMEE-200`（左文脈あり）および `holdout-2026-12`: 有意な改善（目安として Phase 1–3 合計で `AJIMEE` +4〜6 pt、`holdout` +10〜15 pt）かつ `broken`（改悪文）の内容を目視確認すること
2. **サイズ・速度条件**:
   - 出荷アセット合計 **160 MB 以下**（現行 151.9 MB + Phase 3 辞書増分以内）
   - ホスト `bench500` の p95 レイテンシ **30 ms 以下**（現行 23.2 ms）、実機 Galaxy S24 の AJIMEE 中央値 **35 ms 以下**（現行 30.0 ms）
3. **ビルド・品質チェック（Rust / Android 共通）**:
   ```bash
   cargo test --workspace
   cargo clippy --workspace --all-targets -- -D warnings
   bash scripts/android/build-rust.sh            # jniLibs/arm64-v8a/libnayuta_android.so 更新
   bash scripts/android/build.sh testDebugUnitTest
   bash scripts/android/build.sh lintDebug
   ```
   - `SurfaceRefiner` の ONNX 演算子構成を変えた場合に限り、実機または `scripts/android/build-ort.sh` で 42 op 限定 `libonnxruntime.so` のセッション生成が落ちないことを確認する。

---

## 8. 避けるべきアンチパターン（検証で棄却済みの施策）

- **`MAX_PATHS`（全文 N-best 本数）だけを 4 → 8 / 12 / 16 に増やす**: 現行 `beam_size = 16` では `holdout` の `oracle` が +2 件（61.9% → 64.3%）で頭打ちになり、Refiner のバッチサイズ増加でレイテンシだけが悪化する。
- **Phase C（経路選択のみ）のまま `SurfaceRefiner` を FT する**: `oracle@4` 内に残る実質的な語選択誤りが 2〜3 件しかないため、スパン単位差し替え（§5.4）とセットでなければ投資対効果が出ない。
- **`single_char_cost_floor` を機能語除外なしで有効化する**: 助詞・句読点のコストが壊れ、`bench500` が 20 pt 以上急落する（必ず §4.1 の自立語漢字限定ガードを先に入れる）。
- **ベンチマークの誤り語を手動で辞書に足す**: 凍結テストセットへの過学習（データリーク）になり真の長尾性能が測れなくなるため、必ず §6.2 の外部辞書・コーパス統計ルールから一括生成する。

---

## 9. Phase 1 実測結果（2026-12-21・ホスト x86_64）

§4 の施策を実際に流した結果を記録する。計測は
[scripts/eval/decode_profile_sweep.py](../scripts/eval/decode_profile_sweep.py) で行い、
**出荷アセットは変更せず** `cp -r android/app/src/main/assets /tmp/assets-tune` した
コピーの `.nv2b` だけを書き換えた。なお同スクリプトは `--bench` 配下の原本
（`ja-ime-bench/sets/<name>.jsonl` や `ajimee/JWTD_v2/v1/evaluation_items.json`）から
`parity_*_in.jsonl` を `--work` 配下へ自動生成するため、事前の手作業ファイル無しで再現できる。

```bash
# Stage 1 単体（boundary_katakana は有効、SurfaceRefiner のみ無効）
uv run python scripts/eval/decode_profile_sweep.py --assets /tmp/assets-tune \
    --config baseline \
    --config 'bw200+kata:boundary_weight=200,katakana_t13n_cost=5500,katakana_prob_threshold=0.65,katakana_prob_bonus=1800'

# Stage 1+2（出荷構成）
uv run python scripts/eval/decode_profile_sweep.py --assets /tmp/assets-tune --stage2 \
    --config baseline --config 'bw200+kata:boundary_weight=200,katakana_t13n_cost=5500,katakana_prob_threshold=0.65,katakana_prob_bonus=1800'
```

`standard` は別解許容があるため **strict** を主指標にする（`bench500` / `holdout-2026-12` は
参照解が 1 つなので strict = accepted）。

### 9.1 §4.1 単漢字コスト下限（自立語ガード導入後・Stage 1）

| `single_char_cost_floor` | bench500 | standard (strict) | holdout-2026-12 |
|---:|---:|---:|---:|
| `0`（出荷） | **77.6%** | **88.5%** | **50.0%** |
| `2800` | 75.4% | 85.2% | 45.2% |
| `3200` | 74.8% | 85.0% | 45.2% |
| `3800` | 74.0% | 84.2% | 46.4% |
| `4200` | 73.0% | 83.0% | 46.4% |

- ガードの効果は確認できた: ガード無しの `3800` は bench500 が **52.8%** まで落ちていたが、
  自立語漢字限定にすると **74.0%** まで戻る（−3.6 pt に収まる）。
- ただし **どの値でも全セットで退行**するため、出荷値は `0` のまま据え置く。
  `single_char_cost_floor` は「誤って有効化すると壊れるパラメータ」であり、本 PR のガードは
  その事故を防ぐための安全装置として残す。

### 9.2 §4.2 `decode_profile` 再校正（Stage 1）

| config | bench500 | standard (strict) | holdout-2026-12 |
|---|---:|---:|---:|
| baseline（出荷） | 77.6% | 88.5% | 50.0% |
| `boundary_weight=80` | 77.6% | 88.5% | 50.0% |
| `boundary_weight=200` | 78.0% | 88.5% | 51.2% |
| `boundary_weight=250` | 78.0% | 88.5% | 51.2% |
| `kata(4800, thr 0.65, bonus 1800)` | 77.6% | 88.2% | 51.2% |
| `kata(5500, thr 0.65, bonus 1800)` | 77.6% | 88.5% | 51.2% |
| `kata(6200, thr 0.65, bonus 1800)` | 77.6% | 88.5% | 51.2% |
| `kata(5500, thr 0.80, bonus 1200)` | 77.6% | 88.5% | 50.0% |
| `kata(5500, thr 0.55, bonus 2800)` | 77.6% | 88.2% | 51.2% |

### 9.3 組み合わせ（Stage 1+2・出荷構成）

| config | bench500 | standard (strict) | holdout-2026-12 |
|---|---:|---:|---:|
| baseline（出荷） | **80.2%** (401) | **90.5%** (362) | 54.8% (46) |
| `boundary_weight=200` | 80.2% (401) | 90.0% (360) | 58.3% (49) |
| `boundary_weight=200` + `kata(5500, 0.65, 1800)` | 80.2% (401) | 90.0% (360) | **59.5%** (50) |

McNemar（baseline vs `bw200+kata`）:

| セット | 勝敗 | p |
|---|---|---:|
| `bench500` | +2 / −2 | 1.0000（ns） |
| `standard` | +0 / −2 | 0.5000（ns） |
| `holdout-2026-12` | **+4 / −0** | 0.1250（ns） |

- `holdout` は **+4 件（54.8% → 59.5%）で取りこぼしゼロ**、`bench500` は件数据え置き
  （入れ替わり ±2 件）、`standard` は −2 件。84 件では有意にはならないが、向きは §2 の
  診断（カタカナ合成と境界重みが死んでいる）と一致する。
- `katakana_t13n_cost` は `5500〜6200` の範囲で結果が同じ、`0` 以外にすると
  `holdout` が +1 件動く。`boundary_weight` は `200` と `250` が同値なので `200` を採る。

### 9.4 結論と次のアクション

1. **Phase 1 の実効は「holdout +4 件」で、Phase 2 の見込み（§2.1 の約 45% が
   スパン差し替え対象）に比べると小さい。** サイズ・速度は変わらないため採否のコストは
   ほぼゼロだが、`standard` が −2 件動くので採用には dev セットでの確認が要る。
2. **採用前に dev セット（`hard_dev` + `probe_dev` + 外来語 dev 文）で再校正する**。
   本節の数値は凍結セット上での探索であり、§3 のリーク防止規律により、このまま
   出荷値を決めてはならない。
3. **`single_char_cost_floor` は `0` 固定**。§4.1 のガードはコードの安全装置として残す。
4. 本命は Phase 2（`SurfaceRefiner` の v2 粒度 FT ＋ スパン差し替え復活）。§2.1 の
   「辞書にあるのに全文 4 経路から漏れる 17 件（44.7%）」は Phase 1 では動かないことを
   本節が裏づけている。

---

## 10. Phase 2 実測結果（2026-12-21・ホスト x86_64）

§5.4 のスパン差し替えを実装して測った結果を記録する。**結論は「dev では効くが、
凍結セットでは採用ゲートに届かない」**。既定は無効（`NAYUTA_SPAN_REPLACE=1` で有効化）とした。

### 10.1 dev セットでの校正（`scripts/eval/span_replace_sweep.py`）

`data/dev/valid.jsonl`（242 文）と `data/eval/wiki2000.jsonl` / `data/eval/sns2000.jsonl`
（各 2000 文）で、校正済みの動作点（`cost_div=2000` / `tau_err=0.7` / `tau_margin=1.0`）を比べる。

| config | valid | wiki2000 | sns2000 |
|---|---:|---:|---:|
| 無効（出荷相当） | 129/242 (53.3%) | 1000/2000 (50.0%) | 1215/2000 (60.8%) |
| 有効（校正済み動作点） | 130（+1） | **1029（+29）** | **1351（+136）** |
| `tau_err=0.6` | 130（+1） | 1026（+26） | 1355（+140） |

- `sns2000` は **改善 153 件 / 改悪 17 件**、`wiki2000` は **改善 42 件 / 改悪 13 件**。
- `cost_div` は 1500〜2500、`tau_err` は 0.6〜0.8 で結果がほぼ横ばい（プラトー）。
  `cost_div=500`（`PATH_COST_DIV` と同じ値）以下にすると辞書コストが支配的になり、
  逆に **dev が −2.5 pt 前後まで落ちる**（`wiki2000` 939〜959）。`5.4` 初版の目安
  `SPAN_COST_DIV ≈ 500` は、v1 粒度のモデルには厳しすぎた。

### 10.2 凍結セットでの確認（Stage 1+2）

| set | 無効 | 有効 | Δ | 改善/改悪 | McNemar p |
|---|---:|---:|---:|---:|---:|
| `bench500` | 80.2% (401) | 80.6% (403) | **+2** | +4 / −2 | 0.6875（ns） |
| `standard`（strict） | 90.5% (362) | 90.8% (363) | **+1** | +3 / −2 | 1.0000（ns） |
| `holdout-2026-12` | 54.8% (46) | 51.2% (43) | **−3** | +0 / −3 | 0.2500（ns） |
| AJIMEE-200（accepted） | 73.5% (147) | 74.5% (149) | **+2** | +3 / −1 | 0.6250（ns） |
| AJIMEE-200（strict） | 60.0% (120) | 59.0% (118) | −2 | — | — |

- Stage 1 は全セットで **±0 件**（スパン差し替えは Stage 2 からしか到達しない）。
- レイテンシは無効時と同水準（追加 forward が無いため。`bench500` mean 6.90 → 6.56 ms、
  `holdout` 19.04 → 19.16 ms、いずれもノイズ内）。
- **`holdout-2026-12` は改善 0 件・改悪 3 件**。`歴史画→歴史が`、`日活製作→日活制作`、
  `保証付き→保証つき` のように、v1 粒度で学習した `cand_logits` が文節境界のずれで
  誤った候補を押し上げる。

### 10.3 なぜ既定を無効にしたか

1. **採用ゲート（§7.2）に届かない**: `holdout` は有意な改善が必要だが −3 件。84 件では
   検出力が足りないとはいえ、改善が 1 件も出ていない方向は採用できない。
2. **dev と凍結セットの乖離**: dev の +136 件（sns2000）は、旧 v1 期の表記揺れを含む
   コーパスで `cand_logits` が好む表記が正解になっているため。凍結セットでは
   Stage 1 がすでに同水準に校正済みで、上積みが出ない。
3. **原因は §5.3 の未実施**: `surface_refiner.onnx` は v1 ラティスの文節単位で学習されており、
   `err_head` / `cand_head` が v2 の形態素粒度とずれている。§5.3 の FT（v2 粒度・長文混合）
   を通したあとで `NAYUTA_SPAN_REPLACE=1` を既定にする、という順序が正しい。
   （§10.7 で FT 後に測った結果、副作用は消えるが上積みも出ないため既定は無効のまま据え置き）
4. **§5.3 を回すための前提は 3 つ足りない**（2026-12-21 に実装と突き合わせて確認）:
   - ~~v2 分割粒度の学習データ生成スクリプト~~ → **`nayuta-cli refiner-data` として実装済み**（§5.2.1）。
     2026-12-22 に実際へ回した結果は §10.5（HF ベースからの再学習では出荷物に届かず、`.pt` が要る）
   - ~~FT の開始点になる `.pt`~~ → **出荷 ONNX から逆算して復元できる**（§10.6）。復元 `.pt` からの
     FT とその凍結セット A/B は §10.7（スパン差し替えの副作用は消えるが上積みは出ない）
   - 既定の `uv` 環境は CPU 版 torch（`torch 2.15.0+cpu`）。GPU は cu128/cu130 への `uv sync` が要る
   あわせて §5.3 のコマンドの誤り（`train_refiner_paths.py` は `--data` ではなく `--train`）を修正した。

### 10.4 棄却した施策

- **カスケード省略の解除**（先頭経路に同音競合があれば Stage 2 を走らせる、§5.4 初版 3）:
  dev 4,242 文で**精度差 0 件**、`wiki2000` の mean が **11.2 → 14.1 ms（+26%）**。
  同音候補を持つ文節はすでに Stage 2 が走っており、走らせても勝者経路が変わらない。
- **`cost_div` を小さくして辞書コストを優先**: `50〜200` で dev が −2.5〜−0.5 pt。
  Stage 1 の文脈判断を、文脈を見ない局所コストで上書きしてしまう。

### 10.5 `refiner-data` で作ったデータからの再学習（2026-12-22・RTX 5070 Ti 16.3 GB）

§5.3 の手順を実際に最後まで通した記録。**出荷アセットは据え置き**（下記のとおり届かなかった）。

**データ**（`nayuta-cli refiner-data`）: `data/train_v3*.jsonl` から 30 万文を抽選
（wiki 20 万 / web 5 万 / sns 5 万）。凍結セット（bench500 / standard / holdout-2026-12 / AJIMEE）と
dev セットの読みと重複する 2,858 行を除外し、読み長 2〜48（`MAX_READ_LEN`）で絞り、読みの重複も除去した。

| 出力 | 文 | 文節 | 誤り文節 | 経路レコード |
|---|---:|---:|---:|---:|
| train（295,000 文・28 分） | 295,000 | 3,246,003 | 430,686（13.3 %） | 166,621 |
| dev（5,000 文・別取り） | 5,000 | 55,561 | 7,256（13.1 %） | 2,806 |

**学習**（`~/.freetoken/venv`: torch 2.11.0+cu130 / transformers 5.16.1 / bf16）:

| 段 | 設定 | 所要 | dev |
|---|---|---:|---|
| span（err/cand ヘッド含む本体） | 4 epoch / batch 32 / lr 3e-5 | 21 分 | `err_auroc 0.9727` / `cand@pass1 96.69 %` / `fused_em 53.78 %` |
| 経路ヘッド | 1 epoch / batch 8 / `--aux-refiner-weight 0.3` | 68 分 | `path_acc 0.8998`（`base_cost` のみ 0.7655） |

**見つけた不具合**: `refiner-data` の経路レコードが `base_cost` に生の `-total_score` を入れていた。
実行時（`engine.rs` の Phase C）は `(最良経路の total_score − その経路の total_score) / PATH_COST_DIV` を
渡すため、**尺度が 500 倍ずれる**（符号は偶然そろう）。この状態のモデルは dev では良く見えるのに
実行時の経路選択が壊れ、bench500 **325/500（−76）**、AJIMEE **97/200（−50）** まで落ちた。
`b4870ff` で実行時と同じ式に修正し、`base_cost` の変換が再生成結果と一致することを 2,806 行で確認した。

**修正後の凍結セット**（同一バイナリ・同一入力・出荷アセットとの A/B、`nayuta-cli parity`）:

| セット | 出荷（strict / accepted） | 再学習 int8 | 再学習 fp32 |
|---|---:|---:|---:|
| bench500 | **80.2 %** | 75.8 % | 76.2 % |
| standard | **90.5 % / 95.0 %** | 85.3 % / 90.0 % | 86.5 % / 90.8 % |
| holdout-2026-12 | **54.8 %** | 48.8 % | 48.8 % |
| AJIMEE-200 | **60.0 % / 73.5 %** | 51.0 % / 63.5 % | 50.0 % / 62.0 % |

- int8 と fp32 がほぼ同じ（`path_logits` の量子化誤差は最大 0.064）ので、**量子化は律速ではない**。
- 分布が近い `data/dev/valid.jsonl`（242 文、学習から除外）でも 47.9 % vs 出荷 53.3 %。
  dev 指標が高いのにここで負けるのは、出荷物が 12L teacher からの蒸留込みで学習されているのに対し、
  こちらは HF ベースからの素の学習（30 万文 4 epoch・教師なし）だから。
- レイテンシは int8 で p50 8.2 ms（出荷 4.8 ms）。モデルを置き換える価値は無い。

**結論**: HF ベースからの 30 万文では出荷物に届かない。§5.3 の警告どおり、**Phase C の `.pt` を
用意するのが前提**で、それが無い限り `NAYUTA_SPAN_REPLACE` の既定化も含めて前に進めない。
計測手順は `.cache/refiner-corpus/{gen,gate}.sh` に残してあり、`.pt` が手に入れば同じ手順で再測定できる。

### 10.6 出荷 `.pt` の復元（`train/import_refiner_onnx.py`）

§10.5 の「開始点が無い」に対する回避策。出荷物は int8 の `.onnx` だけだが、その ONNX には
量子化済みの重みが入っているので、**逆算して `.pt` に戻せる**（2026-12-22 に実装・検証）。

```bash
python -m train.import_refiner_onnx \
    --onnx <surface_refiner.onnx> --out logs/refiner_v2/refiner_imported.pt
```

- `torch.onnx.export` はモジュール名をノード名に残す（`/encoder/layers.0/attn/Wqkv/MatMul_quant`）。
  量子化された層は `onnx::MatMul_<id>_quantized` / `_scale` / `_zero_point` の 3 つ組から
  `(q - zero_point) * scale` で float に戻す（重みは `(in, out)` なので転置する）。
  量子化から除外された層（`mlp/Wo`・各 head・`read_proj` / `cand_proj`）は fp32 のまま入っている。
- `path_w_*` / `gamma_cand` はメタデータに `exp` 後の値が入っているので `log` で戻す。
- 復元結果は **出荷物とほぼ等価**: 復元 `.pt` を書き出した ONNX と元 ONNX の出力差は
  `err_logits` 0.14 / `cand_logits` 0.26 / `path_logits` 0.04（int8 → dequant → int8 の二重量子化ぶん）。

> [!IMPORTANT]
> **語彙 ID を合わせないと評価を誤る。** 出荷 `surface_refiner.onnx` は語彙剪定後（`vocab_size=49257`、
> ID は剪定後の連番）だが、剪定前の ONNX は `102400` 語彙（元の ID）で動く。剪定前 ONNX に
> 出荷 `unigram_vocab.tsv`（49257 行）を渡すと ID がずれて bench500 が **380/500** まで落ちる。
> `train/export_unigram_vocab.py` 相当の**剪定前 TSV（102400 行）**を渡すと **400/500** で出荷（401/500）と一致する。
> 復元 `.pt` で評価するときは剪定前の TSV を用意すること。

復元した `.pt` を使えば「HF ベースからの再学習」ではなく**出荷物の続きからの FT**になる（§5.3 の本来の形）。

### 10.7 復元 `.pt` からの FT と凍結セット A/B（2026-12-22〜23・RTX 5070 Ti）

§10.6 の復元 `.pt`（`import_pilchard.pt`）を開始点に、§10.5 と同じデータ・同じ手順で FT した。
**出荷アセットは据え置き**（下記のとおり採用ゲートには届かなかった）。

**学習**（`~/.freetoken/venv`: torch 2.11.0+cu130 / bf16）:

| 段 | 設定 | 所要 | dev |
|---|---|---:|---|
| span（err/cand ヘッド含む本体） | 1 epoch / batch 32（micro 9,219 step） | 5.4 分 | `err_auroc 0.9664` / `cand@pass1 93.57 %` / `cand@mask 66.92 %` / `fused_em 44.88 %`、`gamma_cand 0.868` |
| 経路ヘッド | 1 epoch / batch 8 / lr 1.5e-5 / `--aux-refiner-weight 0.3`（20,828 step） | 71.7 分 | `path_acc 0.8878`（`base_cost` のみ 0.7655） |

HF ベースからの再学習（§10.5）より dev の絶対値は低いが、`gamma_cand` が 0.868（出荷 0.832）に
収束していることから、復元重みがそのまま初期値として載っていることを確認した。

**凍結セット**（`nayuta-cli parity`、同一バイナリ・同一入力。`gate.sh` の 4 セット）:

| 設定 | bench500 | standard（strict / accepted） | holdout-2026-12 | AJIMEE-200（strict / accepted） |
|---|---:|---:|---:|---:|
| 出荷（control） | **401 (80.2 %)** | 362 / **380** (90.5 / 95.0 %) | 46 (54.8 %) | 120 / 147 (60.0 / 73.5 %) |
| 出荷 + `SPAN_REPLACE=1` | 403 (80.6 %) | 363 / 380 (90.8 / 95.0 %) | **43 (51.2 %)** | 118 / 149 (59.0 / 74.5 %) |
| FT | 400 (80.0 %) | 363 / 378 (90.8 / 94.5 %) | **48 (57.1 %)** | 123 / 149 (61.5 / 74.5 %) |
| FT + `SPAN_REPLACE=1` | 401 (80.2 %) | **364** / 379 (91.0 / 94.8 %) | **48 (57.1 %)** | 121 / 148 (60.5 / 74.0 %) |

McNemar（出荷 → FT、accepted）:

| set | 改善 / 改悪 | 差 | p |
|---|---:|---:|---:|
| bench500 | +8 / −9 | −1 | 1.0000 |
| standard | +1 / −3 | −2 | 0.6250 |
| holdout-2026-12 | **+2 / −0** | **+2** | 0.5000 |
| AJIMEE-200 | +3 / −1 | +2 | 0.6250 |

- **HF ベースの再学習（§10.5）が全セットで −4〜−10 pt 負けたのに対し、復元 `.pt` からの FT は
  負けない水準に乗った**。改善は狙いどおり `holdout-2026-12`（§2 の分類 ④）に出ており、
  改悪 0 件。`ロブ・某マン → ロブ・ボウマン`、`きの → キノ` は §2 ④ の「Stage 2 の純粋な選択ミス」そのもの。
- 一方 `bench500` は +8 / −9 で相殺（`その県 → その件` のような改善と、`お陰様 → おかげさまで` の
  ような表記揺れの押し戻しが同数）、`standard` は accepted で −2。**どのセットも有意差なし**。
- **`NAYUTA_SPAN_REPLACE` の副作用は FT で消えた**。出荷モデルでは `holdout` が 46 → 43（−3）で
  §10.2 の再現だが、FT モデルでは 48 → 48（±0）になり、スパン差し替えが「有害」から「中立」に移る。
  ただし上積みも出ない（`bench500` +1 / `standard` +1 / `AJIMEE` −1）ため、**既定は無効のまま**が正しい。
- レイテンシは同等（`bench500` p50 4.82 → 4.75 ms、`holdout` p50 18.56 → 18.06 ms、いずれもノイズ内）。
  語彙剪定・FP16 化後のモデルサイズも 61,700,867 B（出荷 61,708,583 B）で実質同一。
- 学習済みスカラーは出荷から動いている（`gamma_cand` 0.832 → 0.868、`path_w_cost` 0.819 → 0.936、
  `path_w_err` 0.491 → 0.506）。FT で経路融合の重みが再校正された結果で、これが `holdout` の
  改善と `standard` の微減の両方を説明する。

**結論**: 復元 `.pt` は §5.3 の開始点として機能する。ただし出荷物からの 1 epoch の追加学習
（span 1 + 経路ヘッド 1、計 77 分）では採用ゲート（§7.2）に届かない。次に効くのは
(a) 12L teacher 蒸留の再現（出荷物の学習条件そのもの）、(b) スパン差し替えのスコア校正
（`cand_logits` の温度・しきい値）で、どちらもデータ／校正の作業でありモデル構造の変更ではない。
計測は `.cache/refiner-corpus/{train_span,train_path,gate}.sh` と
`gate/{control,controlspan,ft,ftspan}` に残してある。

> この優先順位は §10.8 の棚卸しで更新した（Stage 1 の N-best 再現率が先）。

### 10.8 「アテンションをきかせる」の効きしろ（2026-12-23・実装の棚卸し）

Refiner のスコアリングに注意機構を足す案の見積もり。**まだ実測していない**（§2 の誤り分解と
`oracle@K` の実測値から上限を出す計算）。実装の現状は次のとおり。

| 箇所 | 現状の実装 | 注意機構 |
|---|---|---|
| エンコーダ（ModernBERT-ja 70m・12 層） | 窓は左 32 / 右 16 サブワード（`REFINER_MAX_CTX` / `REFINER_MAX_RIGHT_CTX`） | 自己注意は**窓内の全文脈**に効いている |
| スパン表現 | `pool_spans` = `[starts, ends)` の**平均**（[surface_refiner.py:1035](/home/ryouta/products/Nayuta/train/surface_refiner.py:1035)）、境界は 1 トークンを gather（`:1050`） | 学習可能な注意プーリングではない |
| 誤り検出・候補再採点 | `err_head`（`:937`）/ `cand_head`（`:947`）は**文節ごとに独立**した MLP。入力は `[h_span, h_left, h_right]` と `[h_ctx, c, h_ctx*c]` | 文節同士は互いを見ない |
| 経路スコア | `path_head([CLS], 有効スパン平均)` の**1 スカラー**（`:1237`） | 経路同士の比較はしない（比較は `lattice::fuse_path_score` の線形融合のみ） |
| 候補内の比較 | `cand_head` の後段で K 上の `CrossEntropyLoss` + 最難負例マージン（`refiner_losses`） | **すでに listwise**。ここに足す余地はほぼ無い |

**天井の見積もり**: `holdout-2026-12` の残り誤り 36 件（§10.7 で ④ を 2 件解消済み）を
§2 の分類に割り当てると、スパン側のアテンションで動くのは ④ だけ。

| 分類 | 残件数 | アテンションで解けるか |
|---|---:|---|
| ① ラティス構築不能（単漢字の読み欠落） | 8 | × 辞書（Phase 3） |
| ② 複合語・外来語の `.nv2b` 未登録 | 7 | × 辞書（Phase 3） |
| ③ 辞書にはあるが Stage 1 の 4 経路から脱落 | 17 | × **経路がモデルに渡っていない** |
| ④ N-best 内の選択ミス | 4 | ○ |
| **合計** | **36** | **上積みは最大 +4 件（+4.8 pt）** |

一方 Stage 1 側の天井は開いている。`oracle@K` は `@4 = 52/84 (61.9 %)` → `@8 = 54 (64.3 %)` →
`@16 = 54` → `@64 = 61 (72.6 %)` で、律速は `MAX_PATHS = 4`
（[lattice.rs:21](/home/ryouta/products/Nayuta/crates/nayuta-engine/src/lattice.rs:21)）と
`decode_profile.beam_size = 16`
（[decoder.rs:414](/home/ryouta/products/Nayuta/crates/nayuta-decoder/src/decoder.rs:414)）。
経路を増やすと「増えた経路から 1 本を選ぶ」側の負荷が上がるので、**注意を入れるなら文節ヘッドより
経路選択側**が筋。

実装上の制約は 1 つクリアできる。同梱モデルから生成した op 設定
（`scripts/android/build-ort.sh` → `create_reduced_build_config.py`、現行 `.cache/ort/ops-1.31.1.config`）に
**`Softmax` が既に入っている**（`boundary_katakana.onnx` 由来）ので、注意機構を足しても
`libonnxruntime.so` の作り直しは不要。

優先順（実施は未定）:

1. **N-best の天井を実測**（学習ゼロ）: `MAX_PATHS` と `decode_profile.beam_size` を一時的に上げて
   凍結セット A/B。③ にどれだけ届くかを先に確定させる。レイテンシとのトレードオフも同時に取る。
2. 届いたら**経路選択の listwise 化・注意化**。`path_logits` は経路ごとの 1 スカラー出力なので、
   経路間比較を入れるには ONNX の出力契約と `engine.rs` の融合式（`fuse_path_score`）の変更が要る。
3. スパン間 self-attention（文節 MLP の前に 1 層、W 軸方向）。天井 +4.8 pt、実装 1 時間 + FT 80 分。
4. ① ② はモデルでは動かない。Phase 3（辞書・ラティスの読み追加）の仕事。
