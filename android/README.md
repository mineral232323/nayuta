# Nayuta Android IME

BERT 採点つきの日本語 IME 本体（Kotlin）。プロジェクト全体は
[トップの README](../README.md) を参照。

- `InputMethodService` ベース。キーボードは**自前 View で描画**（フリック判定・候補バー・配色も自前）
- 変換は端末内で完結（ラティス + Viterbi + BERT 再ランク + bigram）
- 設定画面だけ Material 3（`MaterialCardView` / `ExposedDropdownMenu` など）を使っている
- ネットワークを使うのはアップデート確認（GitHub Releases の GET）だけ
  （[設計](../docs/in-app-update.md)）。入力・変換は完全に端末内で完結し、
  入力内容は外部送信しない

## 権限と通信

宣言している権限は `INTERNET` と `POST_NOTIFICATIONS` だけ。通信は GitHub Releases の
更新確認にのみ使い、入力内容を送る通信は無い。APK のダウンロード・インストール起動は
行わないので `REQUEST_INSTALL_PACKAGES` は持たず、24 時間周期の確認ジョブは
`setPersisted(true)` を使わないため `RECEIVE_BOOT_COMPLETED` も宣言しない
（理由は [設計](../docs/in-app-update.md) の 7 節）。

## ビルド

```bash
# 初回のみ: JDK 21 と SDK をリポジトリ内に入れる（sudo 不要）
bash ../scripts/android/setup_jdk.sh
bash ../scripts/android/setup_sdk.sh

# ビルド（JDK / SDK / Gradle キャッシュの設定はラッパが面倒を見る）
bash ../scripts/android/build.sh

# エミュレーター（x86_64）で試す場合は ABI を切り替える
bash ../scripts/android/build.sh assembleDebug -PnayutaAbi=x86_64
```

`scripts/android/build.sh` がやっていることを手で書くと:

```bash
export JAVA_HOME=$PWD/../.cache/jdk21   # システムの JDK 21 でも可
export ANDROID_HOME=$PWD/../.android-sdk
export ANDROID_SDK_ROOT=$ANDROID_HOME
export GRADLE_USER_HOME=$PWD/../.cache/gradle
cd android
./gradlew assembleDebug
```

学習済みモデルと辞書（`app/src/main/assets/`、約 30MB）は**リポジトリに含まれない**。
開発用なら `bash ../scripts/android/fetch_assets.sh` で配布 APK から取り出せる。
学習から作る場合は `train/` の手順で生成する（[トップの README](../README.md#2-学習済みアセットを生成)）。

## 構成

```
app/src/main/java/com/nayuta/ime/
├── NayutaImeService.kt          IME 本体（状態遷移・ライブ変換・確定・学習呼び出し）
├── NayutaSettings.kt            設定（SharedPreferences）
├── SettingsActivity.kt          設定画面（Material 3）
├── TestInputActivity.kt         動作確認用の入力画面
├── debug/DebugHooks.kt          デバッグサーバから IME へ届く最小の口
├── converter/
│   ├── Converter.kt             変換エンジンのインターフェース
│   ├── Converters.kt            生成点（ここで実装を選ぶ）
│   ├── KanaConverter.kt         フォールバック（辞書なしで読みを返す）
│   ├── bert/
│   │   ├── BertScorer.kt        ONNX 推論（採点 / phi）
│   │   ├── OnlineLearner.kt     薄い層のオンライン学習
│   │   └── CharVocab.kt         文字語彙
│   └── dict/
│       ├── LatticeConverter.kt  本命の変換（ラティス + Viterbi + 再ランク）
│       ├── Dictionary.kt        辞書（読み → 候補）
│       ├── BigramLM.kt          単語 bigram
│       ├── EnglishLexicon.kt    カタカナ語 → 英単語
│       └── UserDictionary.kt    ユーザー辞書
├── keyboard/
│   ├── KeyboardLayout.kt            KeySpec / FlickKey / FunctionKey / SpacerKey
│   ├── KeyboardLayouts.kt           かな / 英字(QWERTY) / 数字テンキー / 記号 の配列
│   ├── FlickKeyboardView.kt         描画・フリック判定・長押し・ポップアップ
│   ├── FlickGesture.kt              フリック方向の判定（純粋関数・単体テスト対象）
│   ├── KeyboardGeometry.kt          キー矩形の読み出し（デバッグ用）
│   ├── CandidateView.kt             横スクロールの候補バー
│   └── KeyboardColors.kt            配色（ライト / ダーク）
└── update/
    ├── UpdateVersion.kt             SemVer のパース・比較
    ├── UpdateUrls.kt                HTTPS / 許可ホストの検証
    ├── GitHubReleaseParser.kt       Releases JSON のパースと最新選定
    ├── UpdateClient.kt              リリース取得・APK ダウンロード
    ├── ApkVerifier.kt               パッケージ名・署名・バージョンコード検証
    ├── ApkInstaller.kt              FileProvider 経由のインストールとキャッシュ掃除
    ├── UpdateNotifier.kt            更新通知
    ├── UpdateScheduler.kt           24 時間周期の JobScheduler 登録
    ├── UpdateCheckJobService.kt     バックグラウンド更新チェック
    └── UpdateManager.kt             UI と共有する状態管理
```

## デバッグ API（debug ビルドのみ）

`app/src/debug/` に、端末内で待ち受ける小さな HTTP API がある。
`localabstract:nayuta_debug` を `adb forward` して使う（この API 自体は
`INTERNET` 権限を使わない。メイン Manifest の `INTERNET` はアップデート確認専用）。

```bash
bash scripts/android/build.sh
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
./scripts/nayuta/nayuta start
./scripts/nayuta/nayuta flick か down
```

リリースには入らない。詳細は [docs/debug-bridge.md](../docs/debug-bridge.md)。

## キーボード配列

### かな（12 キー + 補助列）

```
1@  あ  か  さ  ⌫
◀   た  な  は  ▶
数字 ま  や  ら  変換
あa 小゛ わ 、。  ✓
```

フリックは母音の並びに合わせて **左=い / 上=う / 右=え / 下=お**:

```
       う
  い ← あ → え
       お
```

や行の左右は **（ / ）**、わ行は未使用方向が無入力。
`小゛` は Gboard と同じ割り当て:

- 中央・下: 小文字 → 濁点 → 半濁点 を巡回（あ→ぁ、か→が、は→ば→ぱ→は）
- 上: 小文字 / 左: 濁点 / 右: 半濁点

`◀▶` はタップで左右、フリックで上下左右にカーソル移動する。
入力中は左右が読みの中のカーソル移動（確定しない）、上下は読みをそのまま確定して移動する。
文節変換中は区切り調整になる。

### 英字（QWERTY）

```
1 2 3 4 5 6 7 8 9 0     ← 設定で表示/非表示
q w e r t y u i o p
 a s d f g h j k l
⇧ z x c v b n m  ⌫
あa  ,   空白   .  123  ✓
```

1 行の高さは 0.82 倍にして、かなより少し低くしてある。

### 数字・記号（`1@` / `123` から）

```
1 2 3 4 5 6 7 8 9 0
@ # ¥ % & - + ( ) /
ABC * " ' : ; ! ?  ⌫
あa  ,   空白   .   ⏎
```

かなの `数字` キーは従来の 12 キーテンキー（`1`〜`9` `0` `.` `,` など）。

## デザイン

見た目は Gboard と Material 3 に合わせている。色は
[keyboard/KeyboardColors.kt](app/src/main/java/com/nayuta/ime/keyboard/KeyboardColors.kt)
に Material のカラーロール名でまとまっている。

| ロール | 値 | 用途 |
|---|---|---|
| surfaceContainer | `#F1F3F4` | キーボードの地 |
| surface | `#F8F9FA` | 候補ストリップの地 |
| surfaceContainerLowest | `#FFFFFF` | キー（角丸 10dp） |
| surfaceContainerHigh | `#E6E8EB` | 機能キー |
| primary (state layer 12%) | `#E8F0FE` | 押下中のキー |
| primary | `#0B57D0` | 押下中のフリック方向のサブラベル |

- タイポグラフィ: かな 20sp、機能キー 13.5sp、サブラベル 11sp、候補 16sp
- 寸法: 4dp グリッド。行の基準高は設定（44 / 50 / 58dp）
- 押下中はキーが primary の状態レイヤーで薄く青くなり、上に角丸ポップアップが出る
- ダークモードは端末設定またはアプリ設定（システム / ライト / ダーク）に従う

## 実機で使う

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell ime enable com.nayuta.ime/.NayutaImeService
adb shell ime set    com.nayuta.ime/.NayutaImeService
```

挙動確認は `adb shell am start -n com.nayuta.ime/.TestInputActivity` の
テスト入力画面で行う（個人情報を含むアプリを開かなくて済む）。

## デバッグ

```bash
adb logcat -s NayutaConv NayutaDict NayutaBert NayutaOnline
```

| タグ | 内容 |
|---|---|
| `NayutaConv` | 変換結果と所要時間 |
| `NayutaDict` | 辞書・bigram の読み込み |
| `NayutaBert` | モデルの読み込み |
| `NayutaOnline` | オンライン学習の更新ログ |
