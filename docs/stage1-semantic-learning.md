# Stage 1 意味ベクトル・基礎コスト学習（`SemanticLearner` + `DecodeOverlay`）設計・実装計画

本書は、Nayuta v2 Hybrid 変換エンジンの Stage 1（`nayuta-decoder`）に対して、**文脈からの単語意味ベクトル獲得・偏り補正（$\Delta v$）**と**単語基礎コスト補正（$\Delta b$）**、および**ユーザー辞書語のラティス／左文脈統合**を導入するための設計仕様と実装計画を定義する。

---

## 1. 背景と解決したい課題（As-Is）

モノレポ統合・v2 Hybrid 刷新（コミット `5f58f6f`）後の学習機構は Rust 側へ集約されているが、旧 v1（`scorer.onnx` の中間特徴 `phi` + 384 次元重み `w`）の廃止に伴い、暫定実装の `ChoiceLearner`（`crates/nayuta-engine/src/bert/learner.rs`）へ縮退していた。現行実装には以下の構造的課題がある。

1. **Stage 1 デコードに学習とユーザー辞書が一切入っていない**
   - `hybrid_paths`（`crates/nayuta-engine/src/engine.rs`）は `.nv2b` の静的テーブルのみで Stage 1 を走らせており、`ChoiceLearner` のボーナスは文節候補メニュー組み立て（`build_segment_candidates`）の 2 番目以降の並び替えにしか効かない。そのため**何度訂正しても全文変換・ライブ変換の 1 位（既定変換結果）が変わらない**。
   - `UserDictionary`（`user_dict.tsv`）も Stage 1 のラティスと左文脈分割（`encode_left_context`）に入っていないため、文中に未知の登録語が含まれる文（例：`なゆたをつかう` → `那由多を使う`）でラティス分割に乗らず、登録語が文脈に出たときに隣接する同音異義語の意味選択を助けることもできない。
2. **直前文字列の完全一致カウントによる汎化不足とエコーチェンバー**
   - `ChoiceLearner` は「文脈末尾 8 文字の完全一致 × 読み × 表記」の回数しか持たないため、同じ意味領域の別の文脈へ汎化しない。
   - `Session::commit_segments`（`crates/nayuta-session/src/session.rs`）が未操作の文節（`chosen == 0`）まで毎回 `learn()` に流しているため、コーパス頻度の高い既定候補が確定のたびに強化されるうえ、確定ごとに JSON 書き出し＋`fsync` が発生する。
3. **確定時学習における SOV 右文脈の欠落と候補窓 8 件制限**
   - 日本語は動詞・格助詞が後ろに来る（例：`きしゃにのる` の先頭文節 `汽車` を決める手がかりは右側の `に乗る` にある）にもかかわらず、`commit_segments` は左文脈しか `learn()` に渡していない。
   - 旧 v1 `scorer.onnx` のテンソル形状制約だった `BERT_MAX_CANDIDATES = 8` での候補切り詰めが `session.rs` に残っており、候補一覧の 9 番目以降から選んだ希少語や未知カタカナ語が学習対象から漏れている。
4. **機密入力欄でのかな入力時の書き込みガード漏れとドキュメント乖離**
   - Android の機密入力欄（`isSensitiveField()`：パスワード欄・`IME_FLAG_NO_PERSONALIZED_LEARNING`・URL/メール欄）でかな入力へ切り替えた際、周辺文脈は `null` になるが Rust セッション側の `auto_user_dict` / `learn` 抑止フラグが渡っていない。
   - `docs/online-learning.md` が旧 v1（`scorer.onnx` + SGD）の記述のまま残っており、現行実装と乖離している。

---

## 2. 設計方針（To-Be）

1. **Stage 1 の双方向文脈ベクトル $c$ をそのまま意味学習の教師信号に使う**
   - Stage 1（`nayuta-decoder`）はすでに前後最大 4 語の `ruri-v3` 128 次元ベクトルに射影行列 `M_left` / `M_right` を掛けて正規化した**文脈ベクトル $c \in \mathbb{R}^{128}$**（＝その位置に来るべき単語ベクトルの予測値）をマイクロ秒単位で計算している。
   - 端末上で BERT の逆伝播を回さず、この $c$ を使って単語側のベクトル差分 $\Delta v$ を更新する。
2. **静的 `.nv2b` は `mmap` のまま不変に保ち、未知語と既知語を単一のオーバーレイ層で統一する**
   - 語 `(reading, surface)` ごとに **128 次元の意味ベクトル差分 $\Delta v_w$** と **スカラーの基礎コスト差分 $\Delta b_w$** を持つ。
   - 既知語（$v_{w,0} \neq \mathbf{0}$）のコーパス偏り修正も、`.nv2b` 内の未インデックス希少語（約 80 万語ある `sem_id == -1` 語、$v_{w,0} = \mathbf{0}$）の意味獲得も、未知語（`user_dict.tsv` や辞書外カタカナ語、$v_{w,0} = \mathbf{0}$）の初期ベクトル獲得も、**すべて同じデータ構造と更新式**で扱う。
3. **誤り駆動（訂正時のみ更新）＋未知語ウォームアップ**
   - 既知語が 1 位のまま無修正で確定されたとき（`chosen == 0`）は何も更新しない。ユーザーが 1 位以外の候補を選び直したとき（`chosen > 0`）のみ、正答を引き寄せ・負けた 1 位を少し押し返すマージン更新を行う。
   - 例外として、まだ静的ベクトルを持たない未知語（$v_{w,0} = \mathbf{0}$）だけは、登録直後の数回（ウォームアップ期間）に限り `chosen == 0` の文中確定でも正例方向の EMA 更新を行い、複数文から自然な意味ベクトルを育てる。
4. **文脈信頼度 $\gamma$ による $\Delta v$ と $\Delta b$ の自然な役割分担**
   - 文脈が濃いときの訂正（$\gamma \to 1$）は主に **$\Delta v_w$（この文脈領域ではこちらを選ぶ）** を動かし、単発変換の既定順位を壊さない。
   - 文脈が無い／薄いときの訂正（$\gamma \to 0$、単発入力の異体字・表記好みなど）は $\Delta v_w$ を汚さず、主に **$\Delta b_w$（普段からこちらを優先する）** を動かす。

---

## 3. 数理モデルと校正パラメータ

### 3.1 同梱バンドル（`nayuta_v2_p6.nv2b`）の基準動作点

パラメータのスケールは以下の実測バンドル設定に合わせて校正する。

| 項目 | 実測値 | 学習設計への意味 |
| --- | --- | --- |
| 意味空間次元 $D$ / 静的語彙数 | `128` / `100,000`（総エントリ `1,097,298`） | 静的ベクトル行はすべて単位長（$\|v_{w,0}\|_2 \approx 1.0$）。残り約 99.7 万行は `sem_id == -1` |
| `mozc_scale` / `word_cost_scale` | `1.0` / `1.0`（線形、`transform = 0`） | `word_cost` 1 単位 ＝ 最終スコア 1 単位（p10: `3234`, p50: `6968`, p90: `8596`） |
| `semantic_scale` / `len_scale_mode` | `1350.0` / `1`（$\min(\text{文字数}, 3)$） | 2 文字読みで最大 `2700`、3 文字以上読みで最大 `4050` × コサイン類似度 × 信頼度 $\gamma$ |
| `conf_tau` | `0.4` | $\gamma = \tanh(\|r_{\text{raw}}\|_2 / 0.4)$。文脈なしは $\gamma = 0$、内容語 1 語隣接で $\gamma \approx 0.95$ |
| `protect_unindexed_margin` | `400.0` | 学習ベクトル獲得後に正の仮想 `sem_id` を与えれば未インデックス保護の対象外にならない |
| `content_right_window` | `true` | 右文脈は助詞等の機能語を飛ばして直近 `context_k = 4` 個の内容語から `M_right` 射影する |
| `tie_orthographic_variants` | `true` | 学習ベクトルを持つ候補は意味タイイングから切り離し、表記揺れの文脈学習を許す |

### 3.2 実効ベクトル $\tilde{v}_w$ と実効コスト $\widetilde{\text{cost}}_w$

語 $w = (\text{reading}, \text{surface})$ に対し、学習状態 $(\Delta v_w \in \mathbb{R}^{128},\; \Delta b_w \in \mathbb{R})$ から変換時の実効値を次式で定める。

- **静的ベクトル $v_{w,0}$ を持つ語（`0 <= base_sem_id < static_vocab`）**:
  $$\tilde{v}_w = \frac{v_{w,0} + \Delta v_w}{\|v_{w,0} + \Delta v_w\|_2} \quad (\text{分母} \le 10^{-6} \text{ のときは } v_{w,0})$$
- **静的ベクトルを持たない語（未知語・`UserDictionary` 語・`.nv2b` の `sem_id == -1` 語）**:
  $$\tilde{v}_w = \frac{\Delta v_w}{\max(\|\Delta v_w\|_2,\; \tau_v)} \qquad (\tau_v = 0.35)$$
  - 濃い文脈（$\gamma \approx 0.95, \eta_v = 0.35$）での初回学習直後から $\|\tilde{v}_w\|_2 \approx 0.95$ の十分な強度で立ち上がり、逆に薄い文脈（$\gamma \approx 0.2$）での微弱ベクトルが単位長へ過増幅されてノイズになるのを防ぐ。複数文で更新が重なると $\|\Delta v_w\|_2 \ge \tau_v$ となり、単位球面 $S^{127}$ 上の球面移動平均に一致する。
  - $\|\Delta v_w\|_2 < 10^{-4}$ の間は「まだ意味ベクトル未獲得」として `sem_id = -1` のままとする。
- **実効単語コスト**:
  $$\widetilde{\text{cost}}_w = \mathrm{clamp}\big(\text{base\_cost}_w + \mathrm{round}(\Delta b_w),\; 1,\; 16000\big)$$
  - `.nv2b` 既知語は辞書の `entry.word_cost`（`single_char_cost_floor` 適用後）を `base_cost` とする。
  - `.nv2b` 未収録の動的語は、`UserDictionary` の先頭固定対象（`user_dict_prefer_top == true` または固有名詞・人名・地名）を `USER_PINNED_WORD_COST = 2200`、文脈優先対象（`user_dict_prefer_top == false` の名詞・その他、および辞書外の学習済み表記）を `USER_CONTEXTUAL_WORD_COST = 4200` とする。

### 3.3 更新則

確定文節の前後文脈 `(left_context, right_context)` から Stage 1 と同一の射影で双方向文脈ベクトル $c$（$\|c\|_2 = 1$）と信頼度 $\gamma \in [0, 1)$ を得る。

#### A. 訂正発生時（`chosen > 0`：$w_{\text{lose}} = \text{candidates}[0] \to w_{\text{win}} = \text{candidates}[\text{chosen}]$）

1. **意味ベクトル更新**（$\gamma > 0.05$ のときのみ実行）:
   現在の類似度マージン $m = c \cdot \tilde{v}_{\text{win}} - c \cdot \tilde{v}_{\text{lose}}$ からヒンジ減衰係数
   $$g = \mathrm{clamp}\!\left(1.0 - \frac{m}{m_{\max}},\; 0.0,\; 1.0\right) \qquad (m_{\max} = 0.60)$$
   を計算し、すでに十分なコサイン差がついている文脈での過剰回転を抑える。
   $$\Delta v_{\text{win}} \leftarrow \mathrm{clip\_norm}\Big((1 - \lambda_v)\Delta v_{\text{win}} + \eta_v \gamma g \, c,\; R_{\text{win}}\Big)$$
   $$\Delta v_{\text{lose}} \leftarrow \mathrm{clip\_norm}\Big((1 - \lambda_v)\Delta v_{\text{lose}} - \beta \eta_v \gamma g \, c,\; R_{\text{lose}}\Big)$$
   （ただし $w_{\text{lose}}$ が読みそのままのひらがなフォールバックである場合は負例更新を行わない。）

   $w_{\text{win}}$ が読みそのままのひらがな（`星街すいせい` の `すいせい`）でも、訂正なら
   ひらがな表記を $\Delta b$ の対象にする。 この表記は `.nv2b` のエッジではなく t13n 合成で
   候補に出るため、`DecodeOverlay` では**動的エッジ**として自分のコストで立てる
   （`stage1.contains_pair` が偽で、かつ選ばれたことのある語）。 1 位のまま確定しただけの
   ひらがなは変換していないだけなので、ウォームアップにも負例にも回さない。

2. **基礎コストバイアス更新**（すべての訂正で実行）:
   $$\eta_b(\gamma) = \Delta b_{\text{base}} \cdot (1.0 - 0.65 \, \gamma)$$
   $$\Delta b_{\text{win}} \leftarrow \mathrm{clamp}\big((1 - \lambda_b)\Delta b_{\text{win}} - \eta_b(\gamma),\; B_{\min},\; B_{\max}\big)$$
   $$\Delta b_{\text{lose}} \leftarrow \mathrm{clamp}\big((1 - \lambda_b)\Delta b_{\text{lose}} + \beta \eta_b(\gamma),\; B_{\min},\; B_{\max}\big)$$

#### B. 未知語ウォームアップ（`chosen == 0` かつ静的ベクトル無し $v_{w,0} = \mathbf{0}$ かつ `pos_count < 5` かつ $\gamma \ge 0.25$）

負例押し返しと $\Delta b$ 更新は行わず、正例の意味方向のみを穏やかに積む。
$$\Delta v_{\text{win}} \leftarrow \mathrm{clip\_norm}\Big((1 - \lambda_v)\Delta v_{\text{win}} + \eta_{\text{warm}} \gamma \, c,\; R_{\text{unk}}\Big)$$

### 3.4 初期ハイパーパラメータ一覧と挙動試算

| 定数 | 値 | 役割と根拠 |
| --- | --- | --- |
| `MAX_ENTRIES` | `4096` | 保持する語 `(reading, surface)` の上限（超過時は `updated_at` 昇順で 1/16 ずつ LRU 退避） |
| $\eta_v$ / $\eta_{\text{warm}}$ | `0.35` / `0.25` | 訂正時 / 未知語ウォームアップ時のベクトル学習率 |
| $\beta$ | `0.35` | 負けた 1 位候補への非対称押し返し比率（正例より控えめにして他文脈への副作用を抑える） |
| $\lambda_v$ / $\lambda_b$ | `0.01` / `0.02` | 更新ごとの緩やかな減衰（使わなくなった一時的偏りが元の `ruri-v3` / Mozc コストへ戻る） |
| $\tau_v$ | `0.35` | $v_0 = \mathbf{0}$ 語のソフト正規化下限ノルム |
| $m_{\max}$ | `0.60` | ベクトル更新を止めるコサイン類似度マージン上限 |
| $R_{\text{known}}$ / $R_{\text{unk}}$ / $R_{\text{lose}}$ | `1.2` / `1.5` / `0.8` | $\|\Delta v\|_2$ の上限クリップ（既知語は元の $v_0$ 成分を残し、負例は本来の意味を失わせない） |
| $\Delta b_{\text{base}}$ | `280.0` | 単発変換（$\gamma = 0$）での 1 回あたりコスト改善幅（正例 `-280`・負例 `+98`＝計 `378`） |
| $[B_{\min}, B_{\max}]$ | `[-1200.0, +800.0]` | $\Delta b_w$ の上下限（極端なコスト破壊による誤分割を防止） |

- **試算 1（文脈訂正）**: `きしゃにのる`（$\gamma \approx 0.96$）で `記者` → `汽車` に 1 回訂正すると、同系文脈（コサイン類似 0.6〜1.0）で意味スコア差が **$+900\text{〜}1500$** 動く一方、$\Delta b$ の差は約 $140$ に留まるため、単発の `きしゃ` や `新聞のきしゃ` は `記者` のまま保たれる。
- **試算 2（文脈なし単発訂正）**: `さいとう` 単発（$\gamma = 0$）で `斎藤` → `齋藤` に訂正すると、$\Delta v$ は一切汚れず、1 回あたり約 `378` コスト差が縮まり、2〜3 回で単発既定 1 位が `齋藤` に入れ替わる。

---

## 4. クレート別詳細設計

### 4.1 `crates/nayuta-decoder`（Stage 1 デコーダ）

純標準ライブラリ（外部クレート依存ゼロ）のまま、不変オーバーレイ型 `DecodeOverlay` を導入する。既存の `encode_left_context` / `decode_with_katakana_nbest` / `candidates_for` は `overlay: None` を渡す互換ラッパとして残し、FFI・既存テストを壊さない。

```rust
/// 読み 1 件に紐づくオーバーレイ項目。
#[derive(Debug, Clone)]
pub struct OverlayWord {
    /// 表記。
    pub surface: Box<str>,
    /// `.nv2b` 既知語に対するコスト加算値（負で優先）。動的語では実効 `word_cost` そのもの。
    pub cost_or_delta: i32,
    /// `true` なら `.nv2b` に無い動的語として `LatticeEdge` を合成する。
    pub dynamic: bool,
    /// 動的語の連接 ID（既定は普通名詞 `katakana_noun_id = 1851`）。
    pub pos_id: u16,
    /// 仮想意味 ID（`static_vocab + row_idx`、ベクトル未獲得時は `-1`）。
    pub virt_sem_id: i32,
}

/// Stage 1 デコード・左文脈分割に差し込む不変オーバーレイ。
#[derive(Debug, Clone, Default)]
pub struct DecodeOverlay {
    /// 仮想意味ベクトル行（`virt_vocab * dim`、各行は事前正規化済み）。
    pub unit_rows: Vec<f32>,
    pub dim: usize,
    /// 読み → オーバーレイ語リスト（`FnvBuildHasher`）。
    pub by_reading: HashMap<Box<str>, Vec<OverlayWord>, FnvBuildHasher>,
    /// 表層 → `(pos_id, effective_cost, virt_sem_id)`（左文脈の最長一致分割・仮想意味 ID 解決用）。
    pub by_surface: HashMap<Box<str>, OverlaySurface, FnvBuildHasher>,
    /// 動的語の最長読み文字数。
    pub max_reading_chars: usize,
}
```

- **SIMD バッチとの統合（`score_bucket_similarities` / `single_similarity` / `add_scaled_projected_row`）**:
  - `0 <= sid < tables.vocab` は既存の `score_candidates_i8_batch`（AVX-512BW / AVX2 / NEON）を無変更で実行する。
  - `tables.vocab <= sid < tables.vocab + overlay_vocab` のスロットだけを、既に計算済みの正規化済み文脈ベクトル `ctx_f32` と `overlay.unit_rows` の `f32` 内積で上書きする。
  - `HomophoneResidualTable`（T3-1 MLP）は静的 `0..hr_vocab` 専用のため、`sid >= hr_vocab` は既存の境界チェックにより安全に `0.0`（介入なし）となる。
- **ラティスと Pass 2 の調整**:
  - `build_lattice`: スパン読み `sub` が `overlay.by_reading` にヒットしたときだけ既知エッジの `(word_cost, sem_id)` 更新と、`dynamic == true`（かつ同表記の静的エッジが未存在）の `SYNTH_SURFACE_ID` エッジ追加を行う。
  - `tie_orthographic_variants`: `sem_id >= tables.vocab` の候補は意味スコア共有（`bucket_sem_deltas` / `group_max` の意味項）から除外し、共起（`collocation`）の共有のみ維持する。
  - `span_has_competing_homophones` / `rescore_pass2_hyp`: 複数の `SYNTH_SURFACE_ID (-2)` 候補を `synth_surface` 実文字列で区別し、スパン内に `sem_id >= tables.vocab` を持つ候補が存在する場合は `homophone_residual` 無効時でも Pass 2 の再選択（`allow_here = true`）を有効にする。
- **双方向文脈ベクトル抽出 API**:
  - `NayutaEngine::build_context_vector(&self, left_context: &str, right_context: &str, params: &DecoderParams, overlay: Option<&DecodeOverlay>) -> Option<(Vec<f32>, f32)>` を追加する。
  - 左側は `encode_left_context_with_overlay` の `hist_ids` / `hist_func` から `build_one_side(..., right = false)`、右側は `right_context` 先頭から前方最長一致でトークン列を切り出し（`params.content_right_window` に従い機能語をスキップして内容語最大 `context_k` 件を収集）、`build_one_side(..., right = true)` で合成して `(ctx_unit, confidence)` を返す。

### 4.2 `crates/nayuta-engine`（`SemanticLearner` とハイブリッド統合）

- **`SemanticLearner`（`crates/nayuta-engine/src/bert/learner.rs`）**:
  - `NayutaEngine` 起動時に `<data_dir>/semantic_learner.json` を読み込む（未作成かつ `<data_dir>/choice_learner.json` が存在する場合は §4.4 の片道マイグレーションを 1 回実行する）。
  - `NayutaEngine` 内に `overlay_cache: RwLock<Arc<DecodeOverlay>>` を持ち、以下のタイミングでのみ再構築する：
    1. エンジン初期化時
    2. `SemanticLearner` の更新・インポート・リセット時
    3. `UserDictionary` の追加・削除・品詞変更・インポート・全消去時（削除・全消去時は同じ語を `SemanticLearner` からも除去）
    4. `set_online_learning_enabled` / `set_user_dict_prefer_top` の切り替え時
  - 変換時（`hybrid_paths` / `segments` / `candidates_for`）は `Arc::clone` するだけでロック競合を起こさない。
- **Stage 2 `SurfaceRefiner`（`phase_c`）との協調**:
  - `DecodeOutput` の `total_score` には学習後の `Δb` と意味スコアがすでに反映されており、`base_cost = (top_score - path.total_score) / PATH_COST_DIV` を通じて Stage 2 の経路融合に入る。
  - ただし異体字やカタカナ表記（`齋藤`・`ニホンゴ` 等）の個人選好に対して凍結 BERT の `err_logits` / `cand_logits` が強く逆向きに働く場合があるため、各経路に含まれる学習済み正例ボーナスの合計に応じた穏やかな補正項を `phase_c` で加え、「1 回目の誤選択なら右文脈 BERT が抑止でき、2〜3 回一貫して選んだ表記は Stage 2 込みでも 1 位に定着する」動作点にする。
- **候補一覧（`segments` / `candidates_for`）**:
  - `stage1.candidates_for_with_overlay` により、1 語候補も文節メニュー候補も学習後のコスト順（および動的学習語込み）で返るようにし、旧 `choice_bonus` クロージャを廃止する。

### 4.3 `crates/nayuta-session` / `crates/nayuta-proto` / フロントエンド連携

1. **`Converter::learn_with_right_context` の追加（`crates/nayuta-engine/src/lib.rs`）**:
   ```rust
   fn learn_with_right_context(
       &self,
       context: &str,
       right_context: &str,
       reading: &str,
       candidates: &[String],
       chosen: usize,
       touched: bool,
   ) {
       let _ = (right_context, touched);
       self.learn(context, reading, candidates, chosen);
   }
   ```
   既定実装で旧 `learn()` に委譲することで、既存のモックや JNI 単体呼び出しの後方互換を保つ。
2. **`Session::commit_segments` の双方向文脈化と候補窓制限の解除（`crates/nayuta-session/src/session.rs`）**:
   - 先に確定文全体の各文節 `(reading_i, surface_i)` を確定させてから、各文節 `i` について：
     - `left_i = format!("{surrounding_context}{prefix_0..i}")`
     - `right_i = format!("{suffix_{i+1}..N}{}", self.right_context)`
     を組み立てて `learn_with_right_context` を呼ぶ。
   - `BERT_MAX_CANDIDATES (8)` による `candidates` の切り詰めを廃止し、`SEGMENT_MENU_CANDIDATES (64)` 内のどの位置から選んだ候補でも学習できるようにする。
   - 全文候補の直接選択（`learn_sentence`）では、`reading` が単一文節の場合、または 1 位文と選択文の差分が単一文節に特定できる場合にその文節へ分解して学習する。
3. **機密入力欄での学習・辞書登録の完全遮断（プライバシー保護）**:
   - `nayuta_proto::SessionAction` に `#[serde(default)] pub inhibit_learning: bool` を追加する（`postcard` / JSON の既存テスト互換を維持しつつ拡張）。
   - Android の `NayutaImeService.kt` で `isSensitiveField()` が真のときは `inhibit_learning = true` を付与し、`Session` 側で `auto_user_dict` と `online_learning` の両方をスキップする。
4. **`online_learning` 既定値の整理**:
   - `NayutaConfig` の既定値 `false`（設定画面で明示オンにする opt-in）を維持し、`Session::with_options` 側の不整合な初期値 `true` を `false` に揃える（既存セッション単体テストで学習を見る箇所のみ明示的に有効化する）。

### 4.4 永続化形式・メモリ使用量・マイグレーション

- **保存先**: `<data_dir>/semantic_learner.json`（一時ファイル書き出し＋`sync_all`＋`persist` による原子的更新）
- **JSON スキーマ**:
  ```json
  {
    "type": "nayuta-semantic-learner",
    "version": 1,
    "dim": 128,
    "updateCount": 14,
    "entries": [
      {
        "reading": "きしゃ",
        "surface": "汽車",
        "deltaCost": -106.4,
        "dvF16": "00003432bc18...",
        "posCount": 2,
        "negCount": 0,
        "updatedAt": 1766472000123
      }
    ]
  }
  ```
  - メモリ上は `delta_v: [f32; 128]` を保持し（最大 4,096 語でも約 2.1 MB）、JSON 保存時のみ非ゼロの `delta_v` を IEEE-754 `f16` リトルエンディアン 16 進文字列（512 文字/語）に変換する。外部クレート追加が不要で、微小な更新も Int8 量子化のような丸め潰れを起こさず、1,000 語学習してもファイルサイズは約 600 KB に収まる。$\Delta v = \mathbf{0}$ のエントリ（単発訂正のみ）では `dvF16` フィールド自体を省略する。
- **互換性とマイグレーション**:
  - 公開 API（`online_update_count`, `reset_online_learning`, `export_online_learning_json`, `import_online_learning_json`）、デーモン RPC、CLI、設定 GUI、Android JNI（`NayutaRustBridge.kt` の `external fun` 38 本）はシグネチャ変更なし。
  - `import_json` および初回起動時フォールバックは、旧 `nayuta-choice-learner`（v1）を受理して `(reading, chosen, count)` から穏やかな初期 `delta_cost`（および `previous` が空でなければ左文脈から起こした初期 `delta_v`）へ片道変換する。旧 v1 の `nayuta-online-learner`（`scorer.onnx` 依存）は従来どおり `false` で安全に拒否する。

---

## 5. 段階的実装計画

### Phase 1: Stage 1 `DecodeOverlay` と双方向文脈ベクトル抽出（`crates/nayuta-decoder`）
- **対象**: `crates/nayuta-decoder/src/{lib.rs, decoder.rs, overlay.rs}`
- **内容**:
  - `DecodeOverlay`（`unit_rows`, `by_reading`, `by_surface`）と前方・後方文脈トークナイザの実装。
  - `build_lattice`・`encode_left_context_with_overlay`・`decode_with_katakana_nbest_with_overlay`・`candidates_for_with_overlay`・`build_context_vector` の実装。
  - 仮想 `sem_id` の `f32` 内積合成、`tie_orthographic_variants` の意味タイイング分離、Pass 2 再選択ガードの調整。
- **検証**: `cargo test -p nayuta_decoder`（動的語の文中ラティス分割、仮想 `sem_id` による左右両方からの同音異義語誘導、オーバーレイ空時の既存スコア完全一致）。

### Phase 2: `SemanticLearner` と永続化・マイグレーション（`crates/nayuta-engine`）
- **対象**: `crates/nayuta-engine/src/bert/learner.rs`
- **内容**:
  - `SemanticLearner` の状態管理、誤り駆動マージン更新、$\Delta b$ 補完更新、未知語ウォームアップ、LRU 退避。
  - `f16` 16 進エンコード／デコード、`semantic_learner.json` の原子的保存、旧 `nayuta-choice-learner` JSON の片道マイグレーション、旧 `nayuta-online-learner` の拒否。
- **検証**: `cargo test -p nayuta-engine` の `learner` 単体テスト（単発更新・文脈更新・減衰とクリップ・LRU・JSON 往復・旧形式移行）。

### Phase 3: `NayutaEngine` ハイブリッドパイプライン統合（`crates/nayuta-engine`）
- **対象**: `crates/nayuta-engine/src/{lib.rs, engine.rs, lattice.rs}`
- **内容**:
  - `UserDictionary` + `SemanticLearner` から `Arc<DecodeOverlay>` を構築・キャッシュする機構の実装（辞書削除連動を含む）。
  - `hybrid_paths` / `phase_c` / `segments_with_right_context` / `candidates_for` / `learn_with_right_context` の接続と旧 `choice_bonus` の置き換え。
- **検証**: Stage 1 + Stage 2 通しでの変換・候補順・ユーザー辞書 `prefer_top` オン／オフ挙動のテスト。

### Phase 4: セッション双方向文脈・候補窓解除・機密欄ガード（`nayuta-proto`, `nayuta-session`, Android）
- **対象**:
  - `crates/nayuta-proto/src/types.rs`
  - `crates/nayuta-session/src/session.rs`, `crates/nayuta-session/tests/state_machine.rs`
  - `crates/nayuta-android-jni/src/{bridge.rs, jni_api.rs}`（JSON アクション経由のため JNI 関数本数は不変）
  - `android/app/src/main/java/com/nayuta/ime/NayutaImeService.kt`
- **内容**:
  - `commit_segments` での確定文内右文脈組み立て、`BERT_MAX_CANDIDATES` 学習切り詰めの解除、`Session::with_options` 既定値統一。
  - `SessionAction::inhibit_learning` の追加と Android `isSensitiveField()` からの接続。
- **検証**: `cargo test -p nayuta-session`（SOV 先頭文節での右文脈受け渡し、9 番目以降の候補選択学習、`inhibit_learning` 時の学習・辞書登録ゼロ）。

### Phase 5: E2E シナリオ回帰テスト（`crates/nayuta-engine/tests/v2_pipeline.rs` ほか）
- **検証シナリオ**:
  1. **既知同音語の文脈別学習**: 文脈 A で候補 B に訂正すると、文脈 A（および類似文脈 A'）では全文変換 1 位が B に変わり、無関係な文脈 C では元の候補 A が維持される。
  2. **未知語の意味ベクトル獲得と波及**: 辞書外の未知語 W を文脈付きで確定すると、次回以降の文中で W が正しく分割されるだけでなく、W が左文脈／右文脈に現れたときに隣接する既知同音異義語が同領域の表記へ誘導される。
  3. **単発訂正の頻度バイアス補正**: 文脈なし（$\gamma = 0$）で候補を 2〜3 回訂正すると、ベクトルを汚さずに `Δb` で単発変換 1 位が入れ替わる。
  4. **無修正確定の非干渉**: 既知語を `chosen == 0` のまま何度確定しても `update_count` もベクトルも動かず、ディスク書き込みが発生しない。

### Phase 6: 全体ビルド・Android ネイティブ `.so` 更新・ドキュメント同期
- **対象**:
  - `android/app/src/main/jniLibs/arm64-v8a/libnayuta_android.so`（`bash scripts/android/build-rust.sh`）
  - `docs/online-learning.md`, `docs/desktop/ENGINE_SPEC.md`, `README.md`
  - `crates/nayuta-proto/src/catalog.rs`, `apps/nayuta-settings/ui/index.html`（設定説明文の更新）
- **完了条件**:
  - `cargo test --workspace` / `cargo clippy --workspace --all-targets -- -D warnings` が警告ゼロで通ること。
  - `bash scripts/android/build-rust.sh` 実行後、`bash scripts/android/build.sh testDebugUnitTest` が通ること。

---

## 6. 実装状況（2026-12 時点）

Phase 1〜6 は実装済み。 変更点は次のとおり。

| 項目 | 状態 | 実体 |
| --- | --- | --- |
| `DecodeOverlay`・仮想 `sem_id`・`candidates_for_with_overlay`・`encode_left_context_slots_with_overlay`・`build_context_vector` | 実装済み | `crates/nayuta-decoder/src/overlay.rs`, `decoder.rs` |
| Pass 2 の再選択（学習語を含むスパンは residual 無しでも開き直す） | 実装済み | `decoder.rs` の `learned_span` |
| 表記揺れタイイングからの仮想ベクトル切り離し | 実装済み | `decoder.rs` の `is_virtual` |
| `SemanticLearner`・`f16` JSON・LRU・旧形式移行 | 実装済み | `crates/nayuta-engine/src/bert/learner.rs` |
| `Arc<DecodeOverlay>` キャッシュと再構築点 | 実装済み | `crates/nayuta-engine/src/engine.rs` の `rebuild_overlay` |
| セッションの前後文脈供給・8 件窓の撤廃 | 実装済み | `crates/nayuta-session/src/session.rs` の `commit_segments` |
| 機密欄での学習停止 | 実装済み | `SessionAction::inhibit_learning` + `Session::set_learning_inhibited` |
| 検証 | 実施済み | `cargo test --workspace` / `cargo clippy -D warnings` / `bash scripts/android/build.sh testDebugUnitTest` |

### 6.1 設計からの差分

1. **機密欄フラグの経路**: `SessionAction::inhibit_learning`（`#[serde(default)]`）に加えて、
   `nativeProcessActionJson` の第 6 引数（`jboolean`）で渡す。 Android の
   `NayutaImeService` は `isSensitiveField()` の結果を各アクションに付ける。
2. **Stage 2 との協調項は未実装**: `phase_c` に学習改善分のバイアスを足す案は入れていない。
   そのため、初回の訂正では凍結 BERT が元の表記を押し戻すことがあり、2〜3 回の一貫した
   選択で Stage 1 の差が Stage 2 を上回る、という挙動になる。
3. **旧 `choice_learner.json` からの移行は `deltaCost` のみ**: `previous` から初期
   `delta_v` を起こすには取り込み時にデコーダの文脈ベクトルが要るため、初期コスト
   （`count` × 120、上限 600）だけを移す。
4. **Stage 1 の意味ベクトルを使わない環境**: `SEM_VOCAB = 0` の最小バンドルでは
   ベクトル学習は no-op になり、`deltaCost` だけで順位が動く（`v2_pipeline.rs` の
   テストはこの経路を検証している）。

### 6.2 未着手

- `phase_c` の Stage 2 協調項（§4.2）
- 実際の `.nv2b` を使った「未知語が左文脈に来たとき隣接同音語へ波及する」シナリオの
  自動テスト（現状は手元の `nayuta-cli convert` での確認に留まる）
