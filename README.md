# Nayuta

**通信不要・完全オンデバイスで動く、AI 搭載の日本語キーボードです。**
Android IME と Desktop IME（Linux `fcitx5` / IBus、Windows Beta、macOS Beta）向け
入力内容を外部サーバーに一切送信せず、端末内の
軽量ニューラルモデルと辞書エンジンだけで、文脈に合った自然なかな漢字変換を実現します。

![Nayuta Demo](docs/screenshots/demo.gif)

---

## 対応プラットフォーム

| プラットフォーム | フロントエンド | 状態 | インストール方法 |
|:---|:---|:---|:---|
| Android | 独自 IME（`InputMethodService`） | 安定版 | [APK](#android) |
| Linux | `fcitx5` アドオン / IBus エンジン | 安定版 | [ワンライナー / `.deb`](#linux) |
| Windows | TSF テキストサービス | Beta | [インストーラ / zip](#windows-beta) |
| macOS | IMKit | Beta（Apple Silicon のみ・ad-hoc 署名） | [手順](packaging/macos/README.md) |

変換コア（辞書・bigram・ONNX リランカー・オンライン学習）は Android と Desktop で共通です。
違いは UI と OS との接続部分だけで、どちらも入力内容を端末外へ送りません。

---

## インストールと使い方

開発環境（Android Studio / Rust ツールチェーンなど）は不要です。各プラットフォームの
配布物をそのまま導入できます。

### Android

#### 1. APKのダウンロードとインストール

1. [GitHub Releases](https://github.com/mineral232323/nayuta/releases) から最新の `app-release.apk`（または最新のリリースAPK）をダウンロードします。
2. ダウンロードしたファイルを開き、画面の案内に従ってインストールします（初回のみ「提供元不明のアプリのインストール」の許可が必要です）。

#### 2. キーボードの有効化と切り替え

1. Androidの **設定 > システム > 言語と入力 > 画面キーボード** を開き、**Nayuta** をオンにします（初回起動時のセットアップ画面からも設定できます）。
2. 文字入力欄をタップしてキーボードを表示し、画面右下のキーボード切替アイコン（または地球儀アイコン）から **Nayuta** を選択します。

#### 3. アップデート方法

新しいバージョンが公開されると通知が届きます（設定画面からも確認できます）。「GitHub Releases を開く」からAPKをダウンロードし、画面の案内に従って上書きインストールしてください（アプリ内での自動ダウンロード・インストールは行いません）。

### Linux

Ubuntu 24.04+ / Debian 13+（x86_64）に対応しています。fcitx5 5.1 系と IBus の両方を同梱し、
辞書・ONNX モデル・ONNX Runtime を含むため、オフラインでもインストール直後から動作します。

```bash
# sudo 不要。~/.local にインストールする（fcitx5 / IBus / 設定アプリ / 辞書をまとめて配置）
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash

# システム全体 (/usr/local) に入れる場合は --system を付ける
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash -s -- --system
```

`.deb` を使う場合:

```bash
# 配布中のリリースは prerelease のため `releases/latest` は 404 を返す。最新タグは API / atom から解決する
tag=$(curl -fsSL https://github.com/mineral232323/nayuta/releases.atom |
      grep -m1 -oE 'releases/tag/[^"<]+' | sed 's|releases/tag/||')
ver=${tag#v}
curl -fLO "https://github.com/mineral232323/nayuta/releases/download/$tag/nayuta_${ver}_amd64.deb"
sudo apt install "./nayuta_${ver}_amd64.deb"
```

インストール後は `fcitx5 -dr` で fcitx5 を再起動し、`fcitx5-configtool` で「Nayuta」を追加してください
（IBus の場合は `ibus-daemon -drx` のあと `ibus-setup`）。設定アプリは `nayuta-settings` で起動します。
詳細・トラブルシューティングは [Linux インストールガイド](docs/desktop/INSTALL_LINUX.md) を参照してください。

### Windows (Beta)

[GitHub Releases](https://github.com/mineral232323/nayuta/releases) から配布物をダウンロードしてください。

| ファイル | 用途 |
|:---|:---|
| `NayutaSetup-x64.exe` | インストーラ（TSF への登録まで自動） |
| `nayuta-windows-x64.zip` | 展開して手動インストールする場合 |

インストール後は **設定 → 時刻と言語 → 言語と地域 → 日本語 → キーボード** に **Nayuta** を追加します。
`nayuta_tsf.dll` は TSF テキストサービスとして動き、`nayuta-daemon.exe` に名前付きパイプ経由で接続します。
既知の制約・検証手順は [frontends/windows/README.md](frontends/windows/README.md) を参照してください。

---

## Nayuta の特徴

### 1. 完全オフライン・プライバシー重視のオンデバイスAI

一般的なクラウド型AI変換とは異なり、Nayutaは文字変換のすべての処理を端末内部で完結させます。

- **入力データは端末の外に出ません**：パスワード、メッセージ、メモなど、あらゆる入力内容が外部サーバーに送信されることはありません。
- **機内モードや地下鉄でも快適**：通信環境に左右されず、安定したスピードで変換できます。

### 2. 「ラティス探索 × 軽量BERTモデル」による文脈変換

従来の辞書ベース（ラティス探索）の変換エンジンに、日本語向けに学習を行った小型のニューラルモデル（ONNX）を組み合わせています。

- **前後の文脈を読んだ候補選び（Surface Reranker）**：同音異義語や送り仮名の揺れを、入力中の文章全体の流れから判断して適切な候補を上位に表示します。
- **自然な表記への補正（Surface Refiner）**：変換候補の表層を文脈に合わせて細かく調整し、誤変換を減らします。

### 3. 使うほど馴染む端末内オンライン学習

あなたがどの変換候補を選び直したかだけを端末内で学習し、変換エンジンのスコアに直接反映します。文脈の意味ベクトルと単語の基礎コストの両方を調整するので、`きしゃにのる` のような文脈では `汽車`、`新聞のきしゃ` では `記者` のように、同じ読みでも文脈ごとに寄せていきます。既知の語をそのまま確定したときは何も学習しません。詳細は [docs/online-learning.md](docs/online-learning.md)。

### 4. サクサク打てるキーボードUIと便利な操作

日常のタイピングストレスを減らすための入力機能を備えています。

- **日本語12キー（フリック入力）**：連続フリック入力、キー上でのカーソル移動、文節の区切り直し（文節伸縮）に対応。
- **QWERTY英字入力**：英単語の予測変換、スムーズな記号ページ切り替え、Shift/CapsLock、ダブルスペースでのピリオド入力やジェスチャー操作に対応。
- **カスタマイズ性**：キーの高さ・レイアウトや入力挙動を好みに合わせて細かく調整でき、ユーザー辞書（品詞つきの登録・一覧・個別削除）にも対応しています。

---

## 変換精度

外部の日本語IMEベンチマーク [ja-ime-bench](https://github.com/frost-1256/ja-ime-bench) で、
出荷アセット（`dict/nayuta_v2_p6.nv2b` + `model/boundary_katakana.onnx` +
`model/surface_refiner.onnx`）の精度を測った結果です（2026-12-16 計測）。
**Stage 1** はv2ネイティブデコーダ単体、**Stage 1+2** は表記Refinerの経路選択まで含めた値。
strict Acc@1 は第1候補が参照解と完全一致した率です。

| セット | 項目数 | Stage 1 | Stage 1+2 | MinCER | Mean / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bench500`（本命・難問を多めに配分） | 500 | 77.6% (388) | **80.2% (401)** | 3.01% → 2.72% | 6.3 / 13.1 ms |
| `standard`（日常文の回帰用） | 400 | 88.5% (354) | **90.5% (362)**（別解許容 95.0%） | 0.54% → 0.41% | 5.7 / 12.7 ms |
| `holdout-2026-12`（脱汚染・長文） | 84 | 50.0% (42) | **54.8% (46)** | 4.83% → 4.27% | 18.3 / 35.9 ms |

ベンチマーク側の基準値（Windows実測）は、辞書のみ 74.4%、Sweet IME + Sweet-zenz v1.2 Q8 が 81.8% です。

- **計測条件**: 左文脈なし・1文をまとめて変換・n-best 4経路。Stage 2は端末と同じく
  上位2経路のスコア差が 2000 未満のときだけ発火し（`bench500` では 167 件 = 33.4%）、
  経路の並べ替えだけを行う（文節単位の表記差し替えはしない）
- **Stage 2の効き方**: `bench500` で勝者が入れ替わったのは 38 件、正解 +16 / 不正解 -3。
  n-best 内に正解が入る率（oracle@4）は 86.6% なので、順位付けにはまだ伸びしろがある
- **弱いカテゴリ**: `numbers` 42.0%（漢数字と算用数字の選択）、`names` 50.0%（難読姓）。
  日常文（`schedule` / `tech` / `news`）は 94〜97%
- **検算**: AJIMEE-Bench で同じパイプラインを回すと Stage 1 62.0% → 68.0%（+6.0）で、
  [docs/v2-hybrid-integration.md](docs/v2-hybrid-integration.md) に記録されている
  Stage 2 の寄与（+5.5〜+6.5）と一致する。絶対値は同ドキュメントより低い（左文脈を
  渡していない等、計測条件の差）
- **計測環境**: ホスト x86_64 のCPU実行（端末実測ではない）。レイテンシは参考値

### IME Benchmark system（他 IME 比較）

[IME Benchmark system](https://github.com/Capitata-dev/ime-benchmark-system)（cycle 3 + `ajimee` + `mozc`、日本語 7 セット 1,692 文）で **Nayuta 0.3.22** を計測し、公開結果（`results/202612*`）と比較しました（2027-01-02 計測）。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/ime-bench-ranking-dark.svg">
  <img alt="日本語 IME 総合ランキング — exact %（Nayuta 0.3.22）" src="docs/screenshots/ime-bench-ranking-light.svg" width="760">
</picture>

| 指標 | Nayuta 0.3.22 | 順位（11 IME 中） | 参考（他 IME） |
| --- | ---: | :---: | --- |
| 総合 `exact %`（1,692 文） | **77.7%** | **3 位** | Meltype 81.5% / shunti 79.3% / TEKITO 76.8% / MS IME 70.9% / Google 67.6% |
| 総合 `fair %` \* | **85.9%** | **3 位** | Meltype 90.8% / shunti 88.3% / TEKITO 85.2% / MS IME 80.7% / Google 76.7% |
| `AJIMEE` 公式 `acc@1`（`MinCER`） | **72.5%** (`0.035`) | **2 位** | shunti 73.0% (`0.035`) / Meltype 64.0% / MS IME 59.0% / Google 57.5% |
| `c3_jactx` `exact %`（文脈あり） | **62.5%** | **3 位** | Meltype 77.5% / shunti 67.0% / TEKITO 46.0% / MS IME 43.0% / Google 41.5% |
| `c3_postsja` `places/post` | **0.11** | — | Meltype 0.04 / TEKITO 0.11 / shunti 0.13 / Google 0.21 / MS IME 0.23 |

- **計測条件**: Nayuta は Linux 上で `nayuta-session::Session` に romaji キー列 → `Space` → `Enter` を送って計測（学習オフ・空ユーザー辞書・`NAYUTA_VERIFY_SWAP=1`、標準アセット）。他 IME は公開済みの Windows 実測値であり、**公式ランキング提出値ではなくローカル計測の参考比較**です
- **`fair %` \* について**: `exact %`・`CER %`・`AJIMEE` 公式指標はラベル不要。`fair %` は `labels.tsv` に未登録の Nayuta 出力（82 件）を誤答扱いした下限値です
- **出典・限界**: [IME Benchmark system](https://capitata-dev.github.io/ime-benchmark-system/)（Nayuta 0.3.22-pre, 2027-01-02 計測）／[この結果から分からないこと](https://capitata-dev.github.io/ime-benchmark-system/#note)（[LIMITS_JP.md](https://github.com/Capitata-dev/ime-benchmark-system/blob/main/LIMITS_JP.md)）

---

## スクリーンショット

| かな入力                           | 変換候補                                 | QWERTY英字                             | 設定画面                                   |
|:----------------------------------:|:----------------------------------------:|:--------------------------------------:|:------------------------------------------:|
| ![Kana](docs/screenshots/kana.png) | ![Convert](docs/screenshots/convert.png) | ![QWERTY](docs/screenshots/qwerty.png) | ![Settings](docs/screenshots/settings.png) |

---

## 開発者向け情報

ソースコードからビルドする場合や、変換パイプライン・学習の詳細を知りたい場合はこちらを参照してください。

### Android のビルド

```bash
# 辞書・ONNXモデルなどのアセットを取得
bash scripts/android/fetch_assets.sh

# デバッグAPKをビルド
bash scripts/android/build.sh assembleDebug
```

JDK と Android SDK はリポジトリ内（`.cache/jdk21` / `.android-sdk`）に用意されるため、
`gradlew` を直接叩く必要はありません（`scripts/android/build.sh` が環境変数を設定します）。

### Desktop のビルド

```bash
# 辞書・モデルを assets/ に取得（Android と共通の取得元・sha256）
python3 scripts/desktop/fetch_assets.py

cargo build --release                 # コア / デーモン / CLI / IBus
cargo test --workspace                # 単体テスト

bash packaging/linux/build-bundle.sh  # Linux 配布物 (dist/nayuta-linux-x64/)
bash packaging/linux/build-deb.sh     # .deb
```

`packaging/linux/build-bundle.sh` は fcitx5 アドオンも CMake でビルドするため、`cmake`・`pkg-config`・
`libfcitx5core-dev`（Debian/Ubuntu 名）が必要です。ONNX Runtime は `NAYUTA_ORT_LIB` で場所を
指定します（未指定時は `/usr/lib/nayuta/libonnxruntime.so` を探します）。

### 学習パイプライン（Python）

辞書構築・モデルの学習と評価は `train/` にあり、CPU でも実行できます。

```bash
uv sync                       # 依存関係の導入
uv run python -m train.evaluate_v2 --help
```

### プロジェクト構成

```
.
├── android/             # Android IME 本体 (Kotlin / Gradle)
├── crates/              # 共通変換エンジン・デーモン・IPC クライアント (Rust)
├── frontends/           # OS ごとのフロントエンド (fcitx5 / ibus / windows)
├── apps/nayuta-settings # Desktop 設定アプリ (Tauri v2)
├── packaging/           # Linux 配布物 (.tar.gz / .deb) のビルド
├── train/               # 辞書構築・ONNXモデル学習・評価スクリプト (Python)
├── scripts/             # android/ と desktop/ のビルド・アセット取得スクリプト
├── tests/               # UI自動テストシナリオ・Python単体テスト
└── docs/                # 設計ドキュメント・実験レポート
```

### ドキュメント一覧

- **セットアップ・実機デバッグ**: [docs/setup.md](docs/setup.md) / [android/README.md](android/README.md) / [docs/debug-bridge.md](docs/debug-bridge.md)

- **変換エンジン・モデル設計**: [docs/design.md](docs/design.md) / [docs/surface-refiner.md](docs/surface-refiner.md) / [docs/surface-reranker.md](docs/surface-reranker.md) / [docs/online-learning.md](docs/online-learning.md)

- **Desktop（Linux / Windows）**: [docs/desktop/README.md](docs/desktop/README.md) / [docs/desktop/INSTALL_LINUX.md](docs/desktop/INSTALL_LINUX.md) / [docs/desktop/ARCHITECTURE.md](docs/desktop/ARCHITECTURE.md) / [docs/desktop/ENGINE_SPEC.md](docs/desktop/ENGINE_SPEC.md) / [docs/desktop/PROTOCOL.md](docs/desktop/PROTOCOL.md) / [frontends/windows/README.md](frontends/windows/README.md)

- **英字入力・UX仕様**: [docs/alphabet-ux/00-overview.md](docs/alphabet-ux/00-overview.md)

- **テスト・CI/CD・更新確認**: [tests/ui/README.md](tests/ui/README.md) / [docs/ci-cd.md](docs/ci-cd.md) / [docs/in-app-update.md](docs/in-app-update.md)

- **AIエージェント向けガイド**: [AGENTS.md](AGENTS.md)

## ライセンス

[LICENSE](LICENSE) および [NOTICE](NOTICE) を参照してください。
