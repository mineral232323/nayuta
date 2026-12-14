# Nayuta 

**通信不要・完全オンデバイスで動く、AI搭載の日本語キーボード（Android IME）です。**  
入力内容を外部サーバーに一切送信せず、端末内の軽量ニューラルモデルと辞書エンジンだけで、文脈に合った自然なかな漢字変換を実現します。

![Nayuta Demo](docs/screenshots/demo.gif)

---

## インストールと使い方

開発環境（Android Studioなど）は不要です。Android端末単体で導入できます。

### 1. APKのダウンロードとインストール

1. [GitHub Releases](../../releases) から最新の `app-release.apk`（または最新のリリースAPK）をダウンロードします。
2. ダウンロードしたファイルを開き、画面の案内に従ってインストールします（初回のみ「提供元不明のアプリのインストール」の許可が必要です）。

### 2. キーボードの有効化と切り替え

1. Androidの **設定 > システム > 言語と入力 > 画面キーボード** を開き、**Nayuta** をオンにします（初回起動時のセットアップ画面からも設定できます）。
2. 文字入力欄をタップしてキーボードを表示し、画面右下のキーボード切替アイコン（または地球儀アイコン）から **Nayuta** を選択します。

### 3. アップデート方法

新しいバージョンが公開されると通知が届きます（設定画面からも確認できます）。「GitHub Releases を開く」からAPKをダウンロードし、画面の案内に従って上書きインストールしてください（アプリ内での自動ダウンロード・インストールは行いません）。

---

## Nayuta の特徴

### 1. 完全オフライン・プライバシー重視のオンデバイスAI

一般的なクラウド型AI変換とは異なり、Nayutaは文字変換のすべての処理をスマートフォン内部で完結させます。

- **入力データは端末の外に出ません**：パスワード、メッセージ、メモなど、あらゆる入力内容が外部サーバーに送信されることはありません。
- **機内モードや地下鉄でも快適**：通信環境に左右されず、安定したスピードで変換できます。

### 2. 「ラティス探索 × 軽量BERTモデル」による文脈変換

従来の辞書ベース（ラティス探索）の変換エンジンに、日本語向けに学習を行った小型のニューラルモデル（ONNX）を組み合わせています。

- **前後の文脈を読んだ候補選び（Surface Reranker）**：同音異義語や送り仮名の揺れを、入力中の文章全体の流れから判断して適切な候補を上位に表示します。
- **自然な表記への補正（Surface Refiner）**：変換候補の表層を文脈に合わせて細かく調整し、誤変換を減らします。

### 3. 使うほど馴染む端末内オンライン学習

あなたがどの変換候補を選んだか（確定履歴）を端末内だけで学習し、スコアをリアルタイムに調整します。よく使う固有名詞や言い回しが優先的に出てくるようになり、あなた専用の変換エンジンに育ちます。

### 4. サクサク打てるキーボードUIと便利な操作

日常のタイピングストレスを減らすための入力機能を備えています。

- **日本語12キー（フリック入力）**：連続フリック入力、キー上でのカーソル移動、文節の区切り直し（文節伸縮）に対応。
- **QWERTY英字入力**：英単語の予測変換、スムーズな記号ページ切り替え、Shift/CapsLock、ダブルスペースでのピリオド入力やジェスチャー操作に対応。
- **カスタマイズ性**：キーの高さ・レイアウトや入力挙動を好みに合わせて細かく調整でき、ユーザー辞書（品詞つきの登録・一覧・個別削除）にも対応しています。

---

## スクリーンショット

| かな入力                           | 変換候補                                 | QWERTY英字                             | 設定画面                                   |
|:----------------------------------:|:----------------------------------------:|:--------------------------------------:|:------------------------------------------:|
| ![Kana](docs/screenshots/kana.png) | ![Convert](docs/screenshots/convert.png) | ![QWERTY](docs/screenshots/qwerty.png) | ![Settings](docs/screenshots/settings.png) |

---

## 開発者向け情報

ソースコードからビルドする場合や、学習パイプライン・アーキテクチャの詳細を知りたい場合はこちらを参照してください。

### ソースからのビルド

```bash
# 辞書・ONNXモデルなどのアセットを取得
./scripts/android/fetch_assets.sh

# デバッグAPKをビルド
cd android && ./gradlew assembleDebug
```

### プロジェクト構成

```
.
├── android/    # Android IMEアプリ本体 (Kotlin / Gradle)
├── train/      # 辞書構築・ONNXモデル学習・評価スクリプト (Python)
├── scripts/    # ビルド・アセット取得・リリース用スクリプト
├── tests/      # UI自動テストシナリオ・Python単体テスト
└── docs/       # 設計ドキュメント・実験レポート
```

### ドキュメント一覧

- **セットアップ・実機デバッグ**: [docs/setup.md](https://www.google.com/search?q=docs/setup.md&authuser=1) / [android/README.md](https://www.google.com/search?q=android/README.md&authuser=1) / [docs/debug-bridge.md](https://www.google.com/search?q=docs/debug-bridge.md&authuser=1)

- **変換エンジン・モデル設計**: [docs/design.md](https://www.google.com/search?q=docs/design.md&authuser=1) / [docs/surface-refiner.md](https://www.google.com/search?q=docs/surface-refiner.md&authuser=1) / [docs/surface-reranker.md](https://www.google.com/search?q=docs/surface-reranker.md&authuser=1) / [docs/online-learning.md](https://www.google.com/search?q=docs/online-learning.md&authuser=1)

- **英字入力・UX仕様**: [docs/alphabet-ux/00-overview.md](https://www.google.com/search?q=docs/alphabet-ux/00-overview.md&authuser=1)

- **テスト・CI/CD・更新確認**: [tests/ui/README.md](https://www.google.com/search?q=tests/ui/README.md&authuser=1) / [docs/ci-cd.md](https://www.google.com/search?q=docs/ci-cd.md&authuser=1) / [docs/in-app-update.md](https://www.google.com/search?q=docs/in-app-update.md&authuser=1)

- **AIエージェント向けガイド**: [AGENTS.md](AGENTS.md)

## ライセンス

[LICENSE](https://www.google.com/search?q=LICENSE&authuser=1) および [NOTICE](https://www.google.com/search?q=NOTICE&authuser=1) を参照してください。
