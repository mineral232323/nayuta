# Nayuta

BERT を使って日本語入力を変換する Android IME（試作）。

一般的な IME の予測変換を**トークン（文節）単位に区切り**、その前後の文脈を
BERT に読ませて「どの表記が自然か」を採点する。予測で文字列を生成するのではなく、
**辞書が持つ候補を文脈で選び直す**（リランカー）方式を採っている。

![入力から変換までの流れ](docs/screenshots/demo.gif)

*`にほん` と入力 → ライブ変換で `日本` → `変換` で文節ごとの候補*

## できること

- **かな 12 キーフリック入力**（標準フリック: い=左 / う=上 / え=右 / お=下。数字テンキーもかなと同一の 5 列 × 4 行サイズで統一し、非フリックキーは指ズレで入力が消えない）
- **小゛・や の Gboard 互換フリック** — 小゛: 上=小文字 / 左=濁点 / 右=半濁点、や: 左右=括弧
- **英字入力（QWERTY / 片手打ち 12 キーフリック）** — 変換を迂回する直接入力。マルチタッチ（ロールオーバー）、スライド修正、Shift / CapsLock（ダブルタップ固定）、自動大文字化、ダブルスペース `. `、スペースバー左右スワイプでカーソル移動、`⌫` 左スワイプで単語削除、長押し代替文字ポップアップ、記号 2 ページ（ASCII 記号 32 種網羅）、入力欄（パスワード・メール・URL・数値）に応じた自動切替・専用下段キー
- **上部クイック記号バー＆オフライン英単語予測** — 英字入力中は完全オフラインの頻出 4,000 語＋編集距離 1 スペル補完を候補表示、未入力時はカーソル `◀ ▶` と用途別記号チップを表示（パスワード欄等では自動無効化）
- **ライブ変換** — 入力が止まって 500ms で自動変換（待ち時間は設定可、オフも可）
- **2 段目 表記ベース AI 補正（SurfaceRefiner）** — 変換後の漢字列を `B=1` の非自己回帰 BERT に 1 回通し、文脈に合わない誤変換を自動修正・候補順を改善（設定でオン／オフ可）
- **単語ごとの変換** — 文節の区切りを ◀▶ で調整し、候補をタップで選択。**「曖昧な語だけ候補を出す（ベータ）」** をオンにすると、2 段目 AI の誤り確率 `p_err` に基づいて怪しい語だけを巡回できる（上下フリックで全語へ移動可）
- **カーソル移動** — ◀▶ のタップで左右、フリックで上下左右。左右は入力中も確定しない（上下は読みを確定して移動）
- **カタカナ語 → 英語** — `あんどろいど` → `Android`
- **端末内オンライン学習** — 確定のたびに「自分の癖」だけを学習（[詳細](docs/online-learning.md)）
- **アップデート通知・アプリ内更新** — GitHub Releases の新バージョンを通知し、設定画面からダウンロード・インストール（[詳細](docs/in-app-update.md)）
- ダークモード、キーの高さ・フリック感度・振動・ヒント表示・英字入力の各挙動設定

入力・変換は完全に端末内で完結し、入力内容は外部送信しない。
ネットワーク通信と権限はアップデート確認およびアプリ内更新のみに使用する。

## スクリーンショット

| かな（12 キーフリック） | 単語ごとの変換 |
|---|---|
| ![かな](docs/screenshots/kana.png) | ![単語](docs/screenshots/word.png) |

| 英字（QWERTY + 数字行） | 設定（Material 3） |
|---|---|
| ![QWERTY](docs/screenshots/qwerty.png) | ![設定](docs/screenshots/settings.png) |

スクリーンショットはアプリ内の**テスト入力画面**で撮影しています（個人情報を含みません）。

## 仕組み

```
入力（かな）
   ↓
単語ラティス構築（辞書 50 万読み + ユーザー辞書 + 未知語）
   ↓
bigram 誘導ビーム探索（beam 32 / want 48）
   ↓  N-best 経路
1 段目 BERT 再ランク（読みベース・文字レベル BERT 6 層で各スパン×候補を文脈採点）
   ↓  トップ 1 表記文
2 段目 表記 Refiner BERT（B=1 1 パス・2 層で変換後の漢字文脈から誤り確率 p_err と局所候補を再採点）
   ↓
表示・確定（ライブ変換自動修正 / 単語モード候補順・曖昧語フォーカス連動）
```

- **1 段目モデル（`scorer.onnx`）**: 読みベース文字レベル BERT（6 層 / hidden 384 / 語彙 7,027 / 14.0M パラメータ）。Cost-Fused Full-Lexicon Listwise で学習（v4a）し、int8 量子化（14.2MB）
- **2 段目モデル（`surface_refiner.onnx`）**: 表記ベース非自己回帰 Refiner BERT（`cl-tohoku/bert-base-japanese-char-v3` 連続 2 層 `[0, 1]` / hidden 768 / int8 26.1MB）。12 層教師からオンライン蒸留し、**`B=1` の 1 パス推論** で誤り検出 `p_err(w)` と局所候補再採点 `cand_logits(w, j)` を同時に出力（[設計と実験](docs/surface-refiner.md)）
- **端末推論**: 両モデルとも自己回帰生成を使わない非自己回帰 BERT＋ONNX Runtime（ネイティブ追加なし・完全オフライン）

## 精度と速度

固定評価セット 4 種での文完全一致率（EM、beam 32 / want 48、端末と同一条件。`wiki2000` / `sns2000` は各 500 文、`head_prior_wrong` は 353 文、`suru_amb` は 300 文で比較）。

| 構成 | Wikipedia (`wiki2000`) | 話し言葉 (`sns2000`) | 文頭難例 (`head_prior`) | する接続 (`suru_amb`) | 正解破壊 (`-brk` 合計) |
|---|---:|---:|---:|---:|---:|
| （参考）1 段目 v3（旧） | 57.10%* | 67.60%* | — | — | — |
| 1 段目 v4a（現行ベース） | 63.80% | 77.20% | 38.53% | 63.00% | 0 |
| ＋ Phase 1 表記文リランカー（`B=8`, 14.8MB） | 64.00% (+0.20pt) | 80.00% (+2.80pt) | **41.08% (+2.55pt)** | **65.00% (+2.00pt)** | -41 文 |
| **＋ Phase 2 表記 Refiner（`B=1`, 26.1MB・採用）** | **64.60% (+0.80pt)** | **80.80% (+3.60pt)** | **41.08% (+2.55pt)** | 63.67% (+0.67pt) | **-15 文** |
| （参考）Phase 2 12 層教師上限 | 65.60% (+1.80pt) | 81.20% (+4.00pt) | 42.49% (+3.96pt) | 64.67% (+1.67pt) | — |

*\* v3 のみ 2,000 文全件での測定値。*

- **2 段目 Refiner の採用理由**: Phase 1（`B=8`）と比べ、4 セット平均改善幅で上回り（`+1.91pt` vs `+1.89pt`）、**正解文を壊す数（`-broken`）を 41 文 → 15 文と約 1/3 に削減**。推論も `B=1` 1 パスのため CPU **2.0〜4.6ms** と 3〜4 倍高速
- **曖昧語フォーカス UX の誤り検出精度（`p_err` AUROC）**: Wikipedia `0.890` / 話し言葉 `0.944` / 文頭 `0.883` / する接続 `0.915`（4 セット平均 **0.9082**。1 段目マージン判定の平均 `0.8657` から **+4.25pt** 改善）。`tau = 0.25` で文中の 5〜13% の語だけに絞り込みつつ誤変換の 55〜66% を捕捉
- 天井（正解経路が辞書・候補内に存在）: **90.85%**（v3 時点、2,000 文測定）
- 詳細は [docs/surface-refiner.md](docs/surface-refiner.md)（Phase 2）、[docs/surface-reranker.md](docs/surface-reranker.md)（Phase 1）、[docs/retrain-v3.md](docs/retrain-v3.md)、[docs/phase0-ceiling.md](docs/phase0-ceiling.md) を参照

## リポジトリ構成

```
docs/       設計書と実験レポート
train/      1 段目 BERT 採点器・2 段目 Refiner の学習・評価・書き出し（Python）
notebooks/  Colab 向け学習・評価ノートブック
android/    IME 本体（Kotlin）
scripts/    SDK セットアップ、ビルド、アセット取得・公開、デバッグ CLI
tests/      UI の回帰テストケース（JSON）および Python 単体テスト
.github/    CI（PR/master でビルド検証）とリリース（v* タグで pre-release 作成）
```

アップデート確認・アプリ内更新の仕組みは [docs/in-app-update.md](docs/in-app-update.md) を参照。

学習済みモデルと辞書（展開後 合計約 89MB: 辞書 23.9MB / bigram 23.7MB / 1 段目 ONNX 14.2MB / 2 段目 Refiner ONNX 26.1MB など）は**リポジトリに含めていない**。
`scripts/android/fetch_assets.sh` で自動取得する（または下の手順で学習から生成する）。

## ビルド

### 1. 必要なもの

- JDK 21、Android SDK（`scripts/android/setup_jdk.sh` と `setup_sdk.sh` が
  `./.cache/jdk21` / `./.android-sdk` に入れる。sudo 不要）
- Python 3.12 + uv（`uv sync`）

手順の詳細は [docs/setup.md](docs/setup.md) を参照。最短手順:

```bash
uv sync
bash scripts/android/setup_jdk.sh
bash scripts/android/setup_sdk.sh
bash scripts/android/fetch_assets.sh   # 配布 APK からモデルと辞書を展開
bash scripts/android/build.sh
```

### 2. 学習済みアセットを生成

学習から作り直す場合の手順（GPU 推奨）。配布 APK から取り出すだけなら
`scripts/android/fetch_assets.sh` で済む。

```bash
# 1) コーパスを取得（Wikipedia 全量 / mC4 web / 国会会議録）
HF_HUB_DISABLE_XET=1 python -m train.fetch_corpus --what all

# 2) 学習データとコーパス辞書を作る
#    文脈は記事・ドキュメント単位で引き継ぐ（付与率 35% → 99%）
python -m train.prep_data \
    --source wiki:'data/raw/*.parquet' \
    --source web:'data/corpus/web/*.jsonl.gz' \
    --source sns:'data/corpus/sns/*.jsonl.gz' --lines-per-doc 5

# 3) 辞書を育てる（SudachiDict full + NEologd + Wikipedia タイトル）
python -m train.build_lex_v3 --corpus-lexicon data/lexicon.tsv \
    --variant-penalty 6.0 --default-cost 18.0 --topk 8 \
    --max-readings 500000 --max-rows 1200000 --max-size-mb 30

# 4) 上限モデル（12 層）を学習 → 6 層へ蒸留（GPU 推奨）
python -m train.train --arch scratch-12l --k 8 \
    --lexicon lexicon_v3.tsv --alt-prob 0.25 --hard-neg-prob 0.5 \
    --out models/scorer_12l_v3.pt
python -m train.train --arch scratch-small --k 8 \
    --lexicon lexicon_v3.tsv --alt-prob 0.25 --hard-neg-prob 0.5 \
    --distill-teacher models/scorer_12l_v3.pt --distill-alpha 0.5 \
    --out models/scorer_v3.pt

# 5) 端末用アセットを書き出す（v3 は 1 コマンドにまとめてある）
bash scripts/export_v3_assets.sh
```

> 英語候補機能（JMdict 由来）は品質上の理由で無効です。
> `train.build_english_lexicon` は実行せず、`english.tsv(.gz)` も生成しません。

### 3. APK をビルドして入れる

```bash
bash scripts/android/build.sh
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
adb shell ime enable com.nayuta.ime/.NayutaImeService
adb shell ime set    com.nayuta.ime/.NayutaImeService
```

APK は約 101MB（ONNX Runtime のネイティブライブラリ＋辞書 50 万読み＋1 段目/2 段目 int8 ONNX を同梱）。

### 4. リリース（CI/CD が自動で実行）

**PR を master にマージするだけで**、`v<versionName>-pre`（例: `v0.2.17-pre`）の pre-release に
署名付きの `nayuta-v<version>-release.apk` が自動で添付（または上書き）される（`release` Environment の承認後に実行）。
`v*` タグの push や、Actions 画面から「Release」の手動実行でも同じことができる。
モデル・辞書のアセットは「自分を除く最新リリース」から自動取得する（`scripts/android/fetch_assets.sh`）。
PR と master への push では `.github/workflows/ci.yml` が `assembleDebug` + `lintDebug` を実行し、
APK をビルド成果物（artifact）として保存する。

バージョンを上げるには `android/app/build.gradle.kts` の `versionName` / `versionCode` を編集してマージする。
詳しい運用は [docs/ci-cd.md](docs/ci-cd.md) を参照。

## PC で変換を試す（CLI）

端末と同じ 2 段階（ビーム探索 → BERT 再ランク）を PC で回して、変換結果と精度を
その場で確認できる。アセットは `data/` と `android/app/src/main/assets/` から自動で探す
（無ければ `bash scripts/android/fetch_assets.sh` で展開する）。

```bash
# 1 回だけ変換（読みはひらがな。カタカナも可）
python -m train.cli convert にほんごのへんかんせいど
python -m train.cli convert --text きょうはいいてんきですね --context "おはよう、"

# 対話モード（モデルのロードは 1 回だけ。:ctx / :beta / :preset などを変更できる。
# 全角の「：」でも動く。:top のように値を省くと現在値の表示）
python -m train.cli repl

# 評価セットで文正解率・CER・誤り一覧（--limit 0 で全件、--json-out で保存）
python -m train.cli eval --data data/eval/wiki2000.jsonl --limit 200

# 「する」接続（記者する / 帰社する など）の曖昧性だけを集めた評価セットを作る
python -m train.make_suru_eval --limit 300
python -m train.cli eval --data data/eval/suru_amb.jsonl --limit 300
```

条件はプリセットで切り替える。

| プリセット | 仮説の生成 | 重み | 想定 |
|---|---|---|---|
| `--preset wiki`（既定） | bigram ビーム | delta=1.0, beta=0.5 | Wikipedia 57.10% |
| `--preset sns` | bigram ビーム | delta=2.0, beta=2.0 | 話し言葉 67.60% |
| `--preset device` | unigram ビーム | beta=1.2 | Android の `LatticeConverter` と同じ条件 |

`--preset device` は端末と同じアセット・同じ式で動く（ユーザー辞書・カタカナ→英語・
オンライン学習は端末のみのため含まない）。出力の所要時間は PC の Python 実測なので、
実機の 7〜11ms とは比較できない。`--no-bert` / `--no-bigram` で各段の寄与も見られる。

## 使い方

起動すると設定画面が開く。`テスト入力画面` からキーボードの動作を確認できる。

| 操作 | 動き |
|---|---|
| かな入力 | 12 キーフリック。`数字` で数字テンキー、`1@` で記号ページ |
| `あa` / `123` / `=\<` | かな ⇄ 英字 ⇄ 記号 1 ページ目 ⇄ 記号 2 ページ目 |
| Shift（`⇧`） | タップで 1 文字大文字、ダブルタップで CapsLock（`⇪`）固定 |
| キー長押し（QWERTY） | 代替文字ポップアップを横スライド選択（数字行オフ時は `q〜p` で `1〜0`、`.` で `?` / `.com` 等） |
| `Space` 左右スワイプ（QWERTY） | カーソルを左右に移動 |
| `⌫` 長押し / 左スワイプ | 長押しで連続削除、QWERTY の左スワイプで単語単位削除 |
| `Space` 2 回押し（QWERTY） | 英数字直後の素早い 2 回押しで `. ` を入力（自動大文字化連動） |
| 変換 | 文節ごとの変換モード。候補をタップで決定、◀▶ で区切り調整 |
| ◀▶ | タップで左右、フリックで上下左右。左右は入力中も確定せず、上下は読みを確定して移動 |
| ✓ / ↵ | かな未確定があれば確定、確定済みや英字直接入力では改行（単一行なら検索・送信） |

### 設定

`設定` から以下を変更できる：
- **変換**: ライブ変換の待ち時間 / カタカナ語の英語化 / 表記文 AI 補正（2 段目 Refiner） / 曖昧な語だけ候補を出す（ベータ）
- **キーボード**: キーの高さ / フリックのヒント / フリック感度 / 英字の上に数字行を出す / 振動 / 外観
- **英字入力**: 英字配列（QWERTY / Dvorak / 12キーフリック） / 文頭を自動で大文字にする / スペース 2 回でピリオドを入力 / スペースバーのスワイプでカーソル移動 / 削除キーの左スワイプで単語削除 / 英単語の予測候補を表示 / 英字の上部クイックバーを表示 / 入力欄に応じて英字・数字へ自動切替
- **パーソナライズ・辞書**: 学習のリセット、端末内学習データ（重み w、JSON）とユーザー辞書（TSV）のエクスポート／インポート（機種変更・初期化後の復元などに利用可）

## デバッグ（LLM / エージェント向け）

debug ビルドには、端末内で動く小さな HTTP API が入る（release には入らない・権限追加なし）。
エージェントは adb 越しに「状態を見る → フリックを送る → 結果を見る → テストとして残す」
を同じインターフェースで回せる。

```bash
bash scripts/android/build.sh
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
./scripts/nayuta/nayuta start      # IME 有効化 + テスト入力画面 + 接続
./scripts/nayuta/nayuta state
./scripts/nayuta/nayuta flick か down
./scripts/nayuta/nayuta test tests/ui
```

- キーボードは Canvas 描画なので、`flick` は**キーのラベルと方向**で指定する（座標計算は不要）
- フリックはアプリ内で `MotionEvent` を合成するので、**閾値・長押し・ダブルタップ**まで実際の入力経路を通る
- 同じ操作を JSON に並べたものが UI の回帰テスト（`tests/ui`）
- 詳しい API とトラブルシューティングは [docs/debug-bridge.md](docs/debug-bridge.md)

## パーソナライズ（端末内オンライン学習）

BERT 本体は凍結し、**最後の薄い線形層だけ**を確定のたびに端末内で更新する。

```
スコア = BERT の元スコア + Σ_d w_d · h_d · c_d
```

学習対象は 384 次元の `w` のみ。初期値 0 のため、学習前は通常の変換と完全に同じ挙動になる。
仕組みと実測は [docs/online-learning.md](docs/online-learning.md)。

## 設計と実験の記録

- [docs/setup.md](docs/setup.md) — 開発環境のセットアップ（uv / JDK / SDK / アセット）
- [docs/design.md](docs/design.md) — 全体設計（文字＝モデル / 単語＝探索 / 文節＝UI）
- [docs/m0-results.md](docs/m0-results.md) — BERT 採点の効果と文脈の寄与
- [docs/m2-step-a.md](docs/m2-step-a.md) / [docs/m2-step-b.md](docs/m2-step-b.md) — 端末実装と bigram の効果
- [docs/online-learning.md](docs/online-learning.md) — オンライン学習
- [docs/experiment-mlm-rerank.md](docs/experiment-mlm-rerank.md) — 「する」接続の分解と文レベル LM 再ランク実験
- [docs/experiment-lexicon-scale.md](docs/experiment-lexicon-scale.md) — 辞書規模と精度・ロード時間の実験
- [docs/experiment-bigram-backoff.md](docs/experiment-bigram-backoff.md) — bigram の語彙拡張とバックオフの実験
- [docs/device-memory.md](docs/device-memory.md) — 実機メモリの内訳（Sumire / Samsung 標準との比較）
- [docs/eval-head.md](docs/eval-head.md) — 文頭 prior-wrong 評価セットと文頭語正解率
- [docs/rerank-listwise.md](docs/rerank-listwise.md) — 文頭 hard negative の経路単位再ランク学習
- [docs/surface-reranker.md](docs/surface-reranker.md) — Phase 1: 非自己回帰 2 段目表記文リランカーの設計と実験結果（Step 0 / v1 / v2）
- [docs/surface-refiner.md](docs/surface-refiner.md) — Phase 2: `B=1` 非自己回帰・表記ベース Refiner BERT の設計と実験結果（現行採用）
- [docs/phase2-local-gpu-runbook.md](docs/phase2-local-gpu-runbook.md) — Phase 2 ローカル GPU（RTX 5070 Ti 等）学習・評価の実行手順書
- [docs/alphabet-ux/00-overview.md](docs/alphabet-ux/00-overview.md) — アルファベット画面 UX 改善（QWERTY タッチ・記号 2 ページ・描画・入力制御・オフライン英語予測の設計書）
- [docs/debug-bridge.md](docs/debug-bridge.md) — デバッグ API と UI テスト

## 既知の制約

- 変換精度は Phase 2 Refiner により Wikipedia 64.6% / 話し言葉 80.8% まで改善したが、辞書・N-best 天井との差はまだ残る（12 層教師上限は Wikipedia 65.6% / 話し言葉 81.2% / 文頭 42.5%）
- 辞書 50 万読み＋2 段目 Refiner モデル（26.1MB）の同梱により、APK は約 101MB、初回の辞書ロードは約 1.8s かかる
- オンライン学習は単語モードの確定時のみ（通常の変換確定では文節境界が取れないため）
- 端末は arm64-v8a のみ

## ライセンス

コードは **Apache License 2.0**。詳細は [LICENSE](LICENSE) と
第三者ライセンスの [NOTICE](NOTICE) を参照。

同梱・生成するデータの一部は別ライセンス:

| 対象 | ライセンス |
|---|---|
| 本リポジトリのコード | Apache-2.0 |
| カタカナ語→英単語 辞書（JMdict 由来・既定で無効） | CC BY-SA 4.0 |
| 学習済みモデル（`bert-base-japanese-char-v3` の語彙を利用） | Apache-2.0 |
| 辞書（SudachiDict 由来） | Apache-2.0 |
| 辞書（mecab-ipadic-NEologd 由来） | Apache-2.0（付随する帰属表示は NOTICE 参照） |
| 学習コーパス（日本語 Wikipedia） | CC BY-SA 3.0 / GFDL |
| 学習コーパス（mC4 日本語 web テキスト） | ODC-BY 1.0 |
| 学習コーパス（国会会議録・話し言葉） | 公共データ利用規約 1.0（≒CC BY 4.0）/ MIT（再配布） |
