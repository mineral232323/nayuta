# Nayuta 全プラットフォーム Rust 統合・UI/機能統一 設計書（Issue #56）

## 1. 背景と目的

Nayuta は Android（Kotlin + 一部 Rust JNI）と Desktop（Linux `fcitx5` / `IBus`、Windows `TSF`、将来 macOS `IMKit`）を単一モノレポで開発しているが、歴史的経緯（Android 先行開発 → Desktop への Rust 移植 → Android 単体での v2 ハイブリッド導入）により、**変換エンジンの世代・入力状態機械・辞書仕様・設定項目・アップデート確認ロジックがプラットフォーム間で分裂**している。

本設計書（Issue #56）では、以下の 2 点を同時に達成するためのアーキテクチャと段階的移行計画を定める。

1. **コアロジックの完全 Rust 一本化**:
   変換エンジン・ONNX 推論・入力セッション状態機械・ユーザー辞書・英単語予測/スペル補完・設定管理・アップデート判定コアをすべて Rust クレート群に集約し、Android の重複 Kotlin 実装（約 8,500 行）と Java 版 ONNX Runtime AAR を廃止する。
2. **プラットフォーム間の機能・UI 体験の統一**:
   各 OS ネイティブのフロントエンド操作感（Android のタッチキーボード / Material 3、Desktop のインライン変換 / Tauri 設定 UI）を活かしつつ、変換精度・候補構成・ユーザー辞書（品詞対応）・設定情報設計（IA）を全プラットフォームで 100% 一致させる。

---

## 2. 現状分析（As-Is）と解決すべき 4 つの構造的乖離

現行コードベースの調査により、以下の 4 つの乖離が確認された。

### 2.1 現状の実装マトリクス

| レイヤ | Android (`android/`) | Desktop (`crates/`, `frontends/`, `apps/`) | 現状の課題 |
| --- | --- | --- | --- |
| **Stage 1 変換器** | **v2** (`crates/nayuta-decoder` Rust `.so` + `nayuta_v2_p6.nv2b` + Kotlin `BoundaryKatakanaModel.kt`) ※旧 v1 Kotlin 約 2,000 行も残存 | **旧 v1** (`crates/nayuta-engine`: `lexicon.ndict` + `bigram.bin` + `scorer.onnx`) | **世代逆転**。Desktop に v2 が未統合で、`fetch_assets.py` も旧 v1 アセットを取得している |
| **Stage 2 Refiner & ONNX** | **Kotlin** (`SurfaceRefiner.kt` + `UnigramVocab.kt` + `onnxruntime-android-slim.aar` + `libonnxruntime.so`) | **Rust** (`bert/refiner.rs` + `unigram_vocab.rs` + `ort` crate `api-31`) | 同一モデルのトークナイザ・バッチ推論・経路融合が Kotlin と Rust で二重実装 |
| **ユーザー辞書・英語予測** | **Kotlin** (`UserDictionary.kt` **品詞 `UserPos` / `preferTop` 対応**、`EnglishWordPredictor.kt` **編集距離 1 スペル補完あり**) | **Rust** (`user_dict.rs` **品詞なし 2 列 TSV**、`english_words.rs` **前方一致のみ**) | Android 側の優位機能が Desktop に無く、Desktop 側の `en_words.txt` 編集等が Android に無い |
| **セッション状態機械** | **Kotlin** (`NayutaImeService.kt` + `SegmentEditor.kt` + `AlphabetInputController.kt`) | **Rust** (`crates/nayuta-session`: `session.rs` + `romaji.rs`) | 文節伸縮・候補構築・曖昧語閾値（Android `0.5` vs Desktop `0.25`）が別実装でバグ（#55 等）の温床 |
| **設定スキーマ・設定 UI** | **Kotlin** (`NayutaSettings.kt` `SharedPreferences` 28 項目 + Material 3 `SettingsActivity.kt`) | **Rust + Tauri v2** (`NayutaConfig` `config.toml` 16 項目 + `apps/nayuta-settings`) | 共通設定のキー名・初期値・説明文・画面構成が別管理 |
| **アップデート確認** | **Kotlin** (`update/*.kt` 777 行: GitHub JSON 解析・SemVer・APK SHA-256 比較) | **Rust** (`crates/nayuta-updater` 1,620 行: JSON/Atom 解析・SemVer・自己更新) | リリース判定・ハッシュ比較ロジックが二重実装 |
| **OS 接続・キーボード UI** | **Kotlin** (`InputMethodService` + `keyboard/*` 約 4,800 行: フリック / QWERTY / Canvas 描画) | **Rust** (`frontends/ibus`, `frontends/windows`) + **C++20** (`frontends/fcitx5` 912 行) | Desktop は既にほぼ Rust 化済み。Android のソフトキーボード層はモバイル固有 UI |

### 2.2 v2 ハイブリッド統合で残っていた技術課題の同時解消

`docs/v2-hybrid-integration.md` §4 で課題となっていた以下の 2 点も、Stage 1 と Stage 2 を Rust 内で直結することで根本解決できる。

1. **確定済み左文脈の Stage 1 未供給**:
   現行 Android は JNI 境界の都合で `leftSemIds = null` を渡しており、確定済み文脈をまたぐ同音異義語選択（例: `鉄道博物館の` + `きしゃ`）で `ruri-v3` 意味ベクトルと連鎖テーブルが効いていない。Rust 統合により `.nv2b` 表層テーブルから確定済み左文脈を直接逆引きして Stage 1 に供給できる。
2. **JNI ペイロードの弧表記欠落と DP 復元 (`alignPath`)**:
   現行 `jni.rs` は弧の `(start, end, word_cost)` のみを返し、Kotlin 側で 64 候補プール上の DP により各文節表記を逆算している。Rust 内で `DecodeOutput` の各エッジに採用 `surface` を直接保持すれば `alignPath` 自体が不要になる。

---

## 3. 基本方針（アーキテクチャ決定事項）

### 方針 1: 変換エンジンは高性能な「v2 Hybrid」に完全一本化し、旧 v1 を廃止する

ベンチマーク実測において、v2 Hybrid（`nayuta_v2_p6.nv2b` + `boundary_katakana.onnx` + `surface_refiner.onnx` Phase C）は旧 v1（`lexicon.ndict` + `bigram.bin` + `scorer.onnx` + `surface_refiner.onnx`）に対し、**精度（AJIMEE 72〜73% → 76.0%、bench500 80.2%、standard 90.5%）と速度（Stage 1 単体 ~5 ms、ゲート付き E2E 中央値 ~15 ms）の両面で優位**である。

- 全プラットフォームの変換エンジンを **v2 Hybrid** に統一する。
- 旧 v1 アセット（`lexicon.ndict`, `bigram.bin`, `scorer.onnx`, `vocab.txt`）および旧 v1 コード（Kotlin の `LatticeConverter` / `BertScorer` 一式、Rust `nayuta-engine` 内の `dictionary.rs` / `bigram.rs` / `bert/scorer.rs` / `vocab.rs`）は完全に削除する。
- アセット取得スクリプトは `scripts/desktop/fetch_assets.py` を全プラットフォーム共通の v2 アセット取得・軽量化スクリプト（`scripts/fetch_assets.py` 相当）へ昇格させ、Android / Linux / Windows で完全に同一の 5 アセットを使用する。

### 方針 2: Android ソフトキーボード層は Kotlin フロントエンドとして残し、それ以外の全ロジックを Rust に統一する

各 OS が要求する UI フレームワーク境界に従い、責務を明確に切り分ける。

- **ネイティブフロントエンドに残す領域（表示と OS イベント変換のみ）**:
  - **Android (Kotlin)**: ソフトキーボード層（`keyboard/`: 配列定義、フリック・QWERTY タッチ判定、Canvas 描画、`CandidateView`、`AlphabetToolbarView`）、`InputMethodService` / `InputConnection` 接続、Material 3 設定画面の View 描画、OS 権限・SAF・通知・JobScheduler 呼び出し。
  - **Linux (`IBus`: Rust / `fcitx5`: 薄い C++20)**: キーイベント正規化とプリエディット・候補窓の描画委譲。
  - **Windows (`TSF`: Rust)**: TSF COM 接続と Win32 候補ウィンドウ描画。
  - **macOS (将来 `IMKit`: 薄い Swift または `objc2` Rust)**: IMKit 接続と候補描画。
- **Rust に 100% 集約する領域**:
  - 変換エンジン（v2 Stage 1 + 境界/カタカナ ONNX + Stage 2 SurfaceRefiner ONNX + 数詞 + 英語変換）
  - ユーザー辞書（品詞 `UserPos`・先頭固定制御 `prefer_top`・TSV 入出力・ワンショット掃除）
  - 英単語予測・Damerau-Levenshtein 距離 1 スペル補完・カスタム英単語リスト
  - 入力セッション状態機械（ローマ字入力・かな直接入力・`゛゜小` 循環・ライブ変換・文節分割/伸縮・曖昧語フォーカス・確定時学習）
  - 設定スキーマ（`config.toml`）・バリデーション・設定カタログ定義
  - アップデート判定コア（GitHub Releases JSON 解析・SemVer 比較・SHA-256 再ビルド検知・クールダウン判定）

### 方針 3: 設定 UI は「Rust 宣言的設定カタログ ＋ 各デバイスネイティブ薄層レンダラ」で統一する

設定画面については「各デバイスに馴染む操作感」と「機能・使い勝手の共通化（二重管理の排除）」を両立させるため、以下の 2 案を比較した上で **案 A** を採用する。

| 観点 | 案 A（採用）: Rust 宣言的設定カタログ + ネイティブ薄層 UI | 案 B: Web UI (`apps/nayuta-settings/ui`) を Android WebView でも共用 |
| --- | --- | --- |
| **デバイス適合性** | **◎** Android は Material 3（Dynamic Color・OS 標準スイッチ・SAF・権限ダイアログ・オンボーディング直結）、Desktop は Tauri 2 ペイン UI（キー割り当て録音対応） | **△** Android でスクロール物理・配色・アクセシビリティが WebView 調になり、SAF や権限・IME 有効化導線は結局 Kotlin ブリッジが別途必要 |
| **機能・文言の一貫性** | **◎** カテゴリ構成・項目 ID・ラベル・説明文・選択肢・既定値・検証規則を Rust の `SettingsCatalog` で一元定義し、両 UI はカタログを走査して描画する | **◎** HTML/JS を直接共有（ただしモバイル固有項目・デスクトップ固有項目の出し分けは必要） |
| **メモリ・APK サイズ** | **◎** 追加コスト 0。Android の既存 `SettingsUiFactory`（約 270 行）をカタログ駆動化するだけで完結 | **○** 設定起動時に WebView プロセス（約 60〜100 MB）が立ち上がる |

採用する **案 A** により、共通項目を Rust 側に 1 つ追加すれば Android / Desktop 双方の設定画面に同じ文言・同じ初期値・同じ制約で反映される仕組みとする。あわせて、これまで片方にしかなかった有用機能（Desktop の「試打スペース」「エンジン稼働ステータス」「カスタム英単語編集」、Android の「品詞付きユーザー辞書」「ユーザー辞書の先頭固定オフ設定」）を双方の設定画面に揃える。

### 方針 4: 単一コア `NayutaRuntime` を Desktop は「常駐デーモン IPC」、Android は「インプロセス JNI」でホストする

- **Desktop**: Windows TSF の全プロセス DLL ロードによるメモリ重複と AppContainer 書込制限を避けるため、現行の **`nayuta-daemon` + `nayuta-client` (`nayuta-client-ffi`)** による IPC 構成を維持する。
- **Android**: OS 全体で単一の IME サービスプロセス（`com.nayuta.ime`）しか存在せず、APK 内の非圧縮アセットを `AssetFileDescriptor` 経由で直接 `mmap` するのが最速・最小メモリであるため、**`nayuta-android-jni`（単一の `libnayuta_android.so`）** がインプロセスで直接同じ `NayutaRuntime` を保持する。

---

## 4. 目標アーキテクチャとクレート構成（To-Be）

### 4.1 全体コンポーネント図

```mermaid
flowchart TD
    subgraph Frontends["各 OS フロントエンド層 (UI・OS 接続のみ)"]
        AND["Android IME (Kotlin)\nInputMethodService + Flick/QWERTY View\nMaterial 3 SettingsUiFactory"]
        FCITX["Linux fcitx5 (C++20)\nnayuta_fcitx5.cpp"]
        IBUS["Linux IBus (Rust)\nfrontends/ibus"]
        WIN["Windows TSF (Rust)\nfrontends/windows + Win32 候補窓"]
        MAC["macOS IMKit (将来)\nfrontends/macos"]
        TSET["Desktop 設定アプリ (Tauri v2)\napps/nayuta-settings"]
    end

    subgraph Transport["接続境界層"]
        JNI["crates/nayuta-android-jni\nlibnayuta_android.so (インプロセス JNI)"]
        FFI["crates/nayuta-client-ffi\nC ABI staticlib"]
        CLI_IPC["crates/nayuta-client\nUDS / Named Pipe IPC"]
        DAEMON["crates/nayuta-daemon\n常駐 1 プロセスサーバー"]
    end

    subgraph Core["共通 Rust コア層 (全プラットフォーム 100% 共通)"]
        RUNTIME["crates/nayuta-runtime\nエンジン・セッション・設定ライフサイクル管理"]
        PROTO["crates/nayuta-proto\nInputEvent / UiUpdate / NayutaConfig / SettingsCatalog"]
        SESSION["crates/nayuta-session\nかな直接入力 + ローマ字 + ライブ変換 + 文節伸縮 + 英字状態"]
        ENGINE["crates/nayuta-engine (v2 Hybrid)\nHybrid 制御 + BoundaryKatakana(ort) + SurfaceRefiner(ort)\nUserDictionary(品詞対応) + EnglishWordPredictor + Numeral"]
        DECODER["crates/nayuta-decoder\nNV2B mmap + ruri-v3 Int8 SIMD + 疎連鎖 + 左文脈逆引き"]
        UPDATER["crates/nayuta-updater\nGitHub Releases 解析 + SemVer/SHA-256 更新判定"]
    end

    AND --> JNI
    FCITX --> FFI
    MAC --> FFI
    FFI --> CLI_IPC
    IBUS --> CLI_IPC
    WIN --> CLI_IPC
    TSET --> CLI_IPC
    TSET --> UPDATER
    CLI_IPC --> DAEMON

    JNI --> RUNTIME
    JNI --> UPDATER
    DAEMON --> RUNTIME

    RUNTIME --> PROTO
    RUNTIME --> SESSION
    RUNTIME --> ENGINE
    SESSION --> ENGINE
    SESSION --> PROTO
    ENGINE --> DECODER
```

### 4.2 Rust ワークスペース構成と各クレートの責務

| クレート | 区分 | 変更後の責務 |
| --- | --- | --- |
| `crates/nayuta-decoder` | 改修 | v2 Stage 1 デコーダ純粋コア（外部依存ゼロ）。① `jni.rs` を `nayuta-android-jni` へ分離、② `DecodeEdge` に採用 `surface` と `sem_id` を保持して `alignPath` を不要化、③ `.nv2b` 表層インデックスを用いた確定済み左文脈の逆引き（`encode_left_context`）を追加 |
| `crates/nayuta-engine` | 刷新 | **v2 Hybrid 統合エンジン**。`nayuta-decoder` を直接呼び出し、`ort` で `BoundaryKatakanaModel` と `SurfaceRefiner` を実行する。品詞対応 `UserDictionary`、距離 1 スペル補完付き `EnglishWordPredictor`、`Numeral`、確定履歴学習を内包。旧 v1 モジュールは削除 |
| `crates/nayuta-proto` | 拡張 | 論理入力イベント（物理キー + ソフトキーボードかな/操作）、`UiUpdate`、統合設定 `NayutaConfig`、UI 自動構築用 `SettingsCatalog`、品詞付き辞書型 `UserDictEntry` |
| `crates/nayuta-session` | 拡張 | ローマ字入力（Desktop / Android 物理キーボード）とフリックかな直接入力（Android）を統合した状態機械。`゛゜小` 循環、末尾再変換マージ（旧 `SegmentEditor.kt`）、テキスト欄タップ位置からの文節逆引き、英字予測候補生成を担当 |
| `crates/nayuta-runtime` | **新規** | `nayuta-daemon` から抽出した OS 非依存ランタイムコア。バックグラウンドモデル読込（`EngineStatus`）、セッション管理、`config.toml` 永続化と即時反映を一元管理 |
| `crates/nayuta-android-jni` | **新規** | Android 向け単一ネイティブライブラリ（`libnayuta_android.so`）。`NayutaRuntime` と `nayuta-updater` を `postcard`（または JSON）単一バッファ往復 + `catch_unwind` で公開 |
| `crates/nayuta-daemon` | 簡素化 | `nayuta-runtime` を UDS / Named Pipe サーバーとして公開する薄いバイナリクレート |
| `crates/nayuta-client` / `nayuta-client-ffi` | 維持 | プロトコル v5（品詞付き辞書・全フロント共有の入力モード・新設定項目）への追従のみ |
| `crates/nayuta-updater` | 改修 | 通信実行部（Desktop: `curl` + 自己適用）と純粋判定部（JSON 解析・SemVer・APK/アーカイブ SHA-256 再ビルド判定・6 時間クールダウン）を分離し、Android からも純粋判定部を利用可能にする |
| `crates/nayuta-cli` | 更新 | v2 Hybrid エンジンでの `convert` / `segments` / `repl` / `parity` / ベンチマーク実行に対応 |

---

## 5. 各サブシステムの詳細設計

### 5.1 変換エンジン統合設計（`nayuta-engine` + `nayuta-decoder`）

#### パイプラインと左文脈統合

```text
入力: reading (&str), left_context (&str), right_context (&str)
  │
  ├─ 1. 左文脈エンコード (nayuta-decoder)
  │     left_context 末尾を .nv2b 表層トライ/ハッシュで最長一致分割し、
  │     直近最大 4 語の (left_sem_ids, left_is_func, seed_surface, seed_particle) を構築
  │
  ├─ 2. 境界・カタカナ予測 (BoundaryKatakanaModel via ort)
  │     model/boundary_katakana.onnx を 1 回推論 → (boundary_probs [L+1], katakana_probs [L])
  │     ※ モデル不在・ORT 未ロード時は None で Stage 1 単体へフォールバック
  │
  ├─ 3. Stage 1 デコード (nayuta-decoder::decode_nbest)
  │     MAX_PATHS = 4 本の候補経路を取得。各エッジは (start, end, surface, word_cost) を直接保持
  │     （旧 Android の alignPath DP 復元は完全廃止）
  │
  ├─ 4. カスケード判定 (hybrid_gated)
  │     margin = paths[0].total_score - paths[1].total_score
  │     閾値: CASCADE_MARGIN = 2000.0（右文脈が存在する場合は Stage 1 が右文脈を見ないため必ず Stage 2 を実行）
  │     margin < 閾値 かつ SurfaceRefiner 有効時のみ Stage 5 へ進む
  │
  ├─ 5. Stage 2 経路比較 (SurfaceRefiner::refine_batch via ort)
  │     left_context + 各経路の文節表記/読み/候補 + right_context を 1 バッチ推論
  │     base_cost = (top_score - path.total_score) / 500.0 で fuse_path_score を計算し最良経路を選択
  │     勝者経路の err_probs から各文節の ambiguous / ambiguity_score を設定
  │
  └─ 6. 候補組み立てと予約枠保証
        - 全文変換 convert(): ユーザー辞書優先分 → 採用経路群 → 英語辞書 → 読み（最大 9 件）
        - 文節変換 segments():
          [0] 採用表記 → ユーザー辞書(先頭固定分) → 英語候補 → Stage 1 スパン候補
          → ユーザー辞書(文脈優先分) → カタカナ → 複合数詞 → ひらがな読み
          ※ 辞書候補で上限（8 件）が埋まっても、末尾の「カタカナ・数詞・ひらがな」枠は必ず予約確保する（#55 仕様の共通化）
```

#### 曖昧語（誤変換疑い文節）判定の統一

これまで Android v2（`errProb >= 0.50`、Stage 2 未発火時は `false`）と Desktop v1（`errProb >= 0.25` または Stage 1 マージン `< 2.5`）で食い違っていた基準を以下に統一する。

- Stage 2 が発火した場合: 校正済みの `err_prob >= 0.35`（1 文字ひらがな機能語・ユーザー辞書確定語は除外）
- Stage 2 がカスケード省略された場合: Stage 1 上位 2 経路が十分に離れているため `ambiguous = false`
- Stage 2 無効/未ロード時: 該当スパンの上位 2 候補のコスト差が `150` 未満のとき `ambiguous = true`

#### Android におけるアセットゼロコピー読込と ONNX Runtime 統合

- **Java 版 ONNX Runtime AAR の廃止**:
  Android の `jniLibs/arm64-v8a/libonnxruntime.so` は既に ORT `1.31.1`（Rust `ort` クレートの `api-31` と完全一致）で最小ビルドされている。`libs/onnxruntime-android-slim.aar`（Java ラッパー + `libonnxruntime4j_jni.so`）を削除し、Kotlin `Application.onCreate()` で `nativeLibraryDir + "/libonnxruntime.so"` のパスを Rust 初期化へ渡して `ort::init_from` で直接ロードする。これにより `build-ort.sh` で Java JNI の未定義シンボル回避のためだけに入れていた `--use_nnapi` も外すことができる。
- **APK 内アセットの直接 `mmap`**:
  `android/app/build.gradle.kts` の `noCompress` を `listOf("nv2b", "onnx")` とする。Kotlin から `AssetManager.openFd()` の `(fd, offset, length)` を Rust へ渡し、`.nv2b` と同様に ONNX モデルも `mmap` スライス（`SessionBuilder::commit_from_memory`）でロードすることで、従来 `readBytes()` で発生していた約 100 MB の Java ヒープ一時確保スパイクを解消する。

#### パーソナライズ学習の v2 対応（旧 `OnlineLearner` の扱い）

旧 v1 の `OnlineLearner` は `scorer.onnx` が出力する中間特徴ベクトル `phi` に依存していたため、`scorer.onnx` 廃止に伴い置き換えた。 経緯として、まず **選択回数カウンタ（`ChoiceLearner`）** に縮退させ、その後 **Stage 1 の意味ベクトル・基礎コスト学習（`SemanticLearner`）** へ発展させている。

- 現行実装: `SemanticLearner` + `DecodeOverlay`（`<data_dir>/semantic_learner.json`）。
  文脈ベクトルを教師信号に `delta_v`（128 次元）と `delta_cost` を更新し、Stage 1 の
  ラティスコストと意味スコアへ直接反映する。 設計と数理は
  [stage1-semantic-learning.md](stage1-semantic-learning.md)、仕様は
  [online-learning.md](online-learning.md) を参照。
- 設定の `online_learning`（既定オフ）・リセット・JSON エクスポート/インポート UI は
  この学習器に接続する。 旧 `choice_learner.json` は初回起動時に片道移行する。

---

### 5.2 ユーザー辞書と英単語予測の仕様統一

#### 品詞付きユーザー辞書（`UserDictionary`）

Android の `UserDictionary.kt` + `UserPos.kt` の仕様を Rust `nayuta-engine::user_dict` に昇格させ、全プラットフォーム共通とする。

- **品詞 (`UserPos`)**:
  `ProperNoun ("proper", "固有名詞")` / `Person ("person", "人名")` / `Place ("place", "地名")` / `Noun ("noun", "名詞", 既定)` / `Other ("other", "その他")`
- **保存形式 (`user_dict.tsv`)**:
  `読み\t表記[\t品詞ID]\n`。既定の `noun` は 3 列目を省略するため、既存の Desktop 2 列 TSV・Android エクスポート TSV の両方と **100% 前方・後方互換** を保つ。
- **先頭固定制御 (`user_dict_prefer_top`)**:
  - `true`（既定）: すべてのユーザー辞書登録語をコスト 0 で最優先する。
  - `false`: 読みから推測不能な固有名詞系（`proper` / `person` / `place`）のみ先頭に固定し、`noun` / `other` は文脈ランキングの候補プールに合流させる。

#### 英単語予測・スペル補完（`EnglishWordPredictor`）

Android の `EnglishWordPredictor.kt` と Desktop の `EnglishWordList` を `nayuta-engine::english_words` に統合する。

- 組み込み頻出語 + 技術語（`en_common_words.txt`, `en_tech_words.txt`）+ `english.tsv` + ユーザー追加語（`<data_dir>/en_words.txt`）を統合ロード。
- **第 1 段階**: 先頭文字バケットからの高速前方一致（完全一致ボーナス + 長さペナルティ + セッション内採用ブースト）。
- **第 2 段階**: 候補不足かつ 3 文字以上のとき、Damerau-Levenshtein 編集距離 1（置換・欠落・余分・隣接転置）によるスペル補完。
- **大小文字パターン継承**: 入力が `hel` → `hello`、`Hel` → `Hello`、`HEL` → `HELLO`、`git` → `GitHub`（固有表記保持）。

---

### 5.3 セッション状態機械の統合設計（`nayuta-session` + `nayuta-proto`）

Desktop の物理キーボード入力と Android のソフトキーボード（フリックかな / QWERTY）入力を同一の `Session` で扱うため、`nayuta-proto` に論理アクション `InputAction` を導入する（既存の `Request::ProcessKey` は `InputAction::Key(KeyEvent)` の糖衣として維持）。

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputAction {
    /// 物理キー押下（Desktop および Android ハードウェアキーボード接続時）
    Key(KeyEvent),
    /// ソフトキーボードからのかな直接挿入（ローマ字テーブルを通さず reading の cursor 位置へ挿入）
    InsertKana(String),
    /// 「゛゜小」キーによるカーソル直前文字の循環変換（か→が→か、つ→っ→づ→つ、は→ば→ぱ→は 等）
    CycleKanaMark,
    /// 未確定読み内のカーソル移動（文字単位、負=左 / 正=右）
    MoveComposingCursor(i32),
    /// エディタ上の未確定テキストタップ位置（UTF-16 / char オフセット）からの対象文節選択
    SelectSegmentAtSurfaceOffset {
        offset: usize,
        include_trailing_end: bool,
    },
    /// 変換開始 / 次候補（Android「変換」キー、Desktop Space 相当）
    Convert,
    /// 注目文節の区切り伸縮（delta = -1 で 1 文字縮める、+1 で 1 文字伸ばし、末尾を prefix 文脈付きで再変換）
    ResizeSegment(i32),
    /// 注目文節の移動（delta = -1 / +1）
    FocusSegment(i32),
    /// 候補インデックス指定選択（タップ / クリック）
    SelectCandidate(usize),
    /// 現在の未確定文字列を確定
    Commit,
    /// 1 文字削除（未確定中は reading / 文節解除、Idle 時は未処理 handled=false を返してエディタ削除へ委譲）
    Backspace,
    /// 英字直接入力中の予測候補クエリ（パスワード欄ではフロント側が呼ばない）
    SuggestEnglish {
        prefix: String,
        limit: usize,
    },
    /// 英単語予測候補の採用記録
    RecordAcceptedEnglish(String),
    /// カーソル直前 1 文字の強制小書き変換（Android「小゛」上フリック等、つ→っ・あ→ぁ）
    ApplySmall,
    /// 注目文節の表記だけを候補から差し替える（文節変換中は全文確定せず留まる、タッチ UI 用）
    ReplaceSegmentCandidate(usize),
}
```

#### この設計で得られる効果

1. **文節編集ロジックの完全共有**: Android の `SegmentEditor.kt`（固定済み先頭文節を `baseContext` に連結して末尾だけ再変換する `buildPrefixContext` + `normalizeTailSegments`）を `nayuta-session` に取り込むことで、Desktop の `Shift + ←/→` 文節伸縮でも末尾の再変換精度が向上する。
2. **Android 物理キーボード対応の自動獲得**: タブレットや折りたたみ端末に Bluetooth/USB キーボードを繋いだ際、`NayutaImeService.onKeyDown` から `InputAction::Key` を流すだけで Desktop と同じローマ字かな変換・ショートカットがそのまま動作する。
3. **非同期実行とメインスレッド保護**: Android では `NayutaImeService` の単一ワーカースレッド（または Rust 側ワーカー）から JNI を呼び出し、世代番号（`generation: u64`）付きの `UiUpdate` をメインスレッドで `InputConnection` と `CandidateView` に適用する。これにより 120fps のタッチ描画を一切ブロックしない。

#### 実装時に確定した差分（Phase 3 / Phase 4）

設計時の記述から実装で具体化した点を、実コードで確認できた範囲で記す。

- **`InputAction` は 15 バリアント**。Phase 4 で末尾に `ApplySmall`（強制小書き）、実機検証時に `ReplaceSegmentCandidate`（全文確定しない候補差し替え）を追加した。`nayuta-session` は `ApplySmall` を `CycleKanaMark` と同じ `action_transform_kana_mark` 経路で適用し、`Idle` / `LatinComposing` では `handled = false` を返してエディタへ委譲する。`ReplaceSegmentCandidate` は `SegmentConverting` / ライブ候補あり状態で注目文節の表記と `touched` だけを更新し、`Commit` まで全文確定しない。
- **`NayutaRustBridge` の JNI は 38 本**（`crates/nayuta-android-jni/src/jni_api.rs` の `extern "system"` 38 本と、`android/.../rust/NayutaRustBridge.kt` の `external fun` 38 本が 1 対 1 で対応する）。`nativeCreateRuntime` / `nativeAwaitEngineReady` / `nativeProcessActionJson` / `nativeUserDict*` / `nativeEvaluateReleaseUpdateJson` などに加え、Phase 4 で `nativeSessionSnapshotJson`（`SessionDebugSnapshot` の JSON）と `nativeTransformKanaChar(ch, kind)`（`cycle` / `small` / `dakuten` / `handakuten`）を追加した。
- **APK 内の fd は同期 `dup(2)` で保護する**。`create_runtime` は Kotlin へ戻る前にアセット 3 本（`.nv2b` / `boundary_katakana.onnx` / `surface_refiner.onnx`）の fd を `try_clone_to_owned`（`F_DUPFD_CLOEXEC`）で複製し、バックグラウンド読み込みスレッドが終わるまで保持する。呼び出し側の `AssetFileDescriptor.use {}` が復帰直後に元 fd を閉じても、`mmap` した領域は読み続けられる。
- **設定の正は `filesDir/config.toml`**。`NayutaSettings.kt` は `getConfigJson` / `setConfigJson` への薄いファサード（メモリキャッシュ + 書き込み時に Rust へ保存）で、`SettingsActivity.kt`（`settings/SettingsUiFactory.kt` / `settings/SettingsNavigation.kt`）はこの `NayutaSettings` を読み書きする。`SettingsCatalog` を画面生成に使うのは Phase 5。Phase 4 完了時点の `NayutaImeService.kt` は 1,636 行（設計時の目標は 700 行以下）。

---

### 5.4 設定スキーマ・設定カタログとデータ移行（`nayuta-proto::config`）

#### 統一 `config.toml` スキーマ

既存の Desktop `config.toml`（フラットなトップレベルキー）との後方互換性を `#[serde(default)]` で 100% 維持したまま、共通設定とプラットフォーム固有設定を構造化する。

```toml
# === 全プラットフォーム共通（トップレベル維持で既存 config.toml と完全互換） ===
live_conversion = true
live_conversion_ms = 500
ambiguous_focus = true
live_ambiguous_candidates = false
english_conversion = true
surface_refiner = true
auto_user_dict = true
user_dict_prefer_top = true      # Android から共通化（新規）
online_learning = false
english_prediction = true        # Android から共通化（新規）
auto_update_check = true
include_prereleases = true
theme = "system"                 # "system" | "light" | "dark"（共通化）
intra_threads = 2

# === Desktop 固有 ===
shift_latin = true
auto_english = "auto"            # "auto" | "candidates" | "off"
auto_return_to_japanese = true

[keymap]
# 既存のモード切替キーバインド配列

[exclusions]
apps = []

# === Android 固有 ===
[android]
key_height = "large"             # "small"(44dp) | "medium"(50dp) | "large"(58dp)
vibrate = true
flick_hint = "hidden"            # "normal" | "small" | "hidden"
flick_sensitivity = 2            # 0..=4 (28dp..10dp)
number_row = true
auto_capitalize = true
double_space_period = true
space_swipe_cursor = true
delete_swipe_word = true
alphabet_toolbar = true
auto_switch_input_type = true
alphabet_layout = "qwerty"       # "qwerty" | "dvorak" | "twelve_key"
kana_layout = "flick"             # "flick" | "qwerty" | "dvorak"（#58。QWERTY/Dvorak はローマ字でかな入力）
onboarding_completed = false
last_notified_tag = ""
last_update_check_ms = 0
```

#### 設定画面の統一カテゴリ構成（全 6 カテゴリ）

Rust 側の `SettingsCatalog::categories(platform)` が以下の共通 6 カテゴリ構造と各項目のメタデータ（ID、日本語タイトル、説明文、コントロール種別、値域、対象プラットフォーム）を返す。

1. **変換・学習**: ライブ変換 ON/OFF・待機時間、曖昧語自動フォーカス、ライブ変換時の曖昧語候補自動表示、表記文 AI 補正（Stage 2 Refiner）、カタカナ語の英語変換、手動修正の自動ユーザー辞書登録、先頭固定優先（`user_dict_prefer_top`）、自動パーソナライズ学習 + JSON バックアップ/リセット、推論スレッド数（Desktop）。
2. **英字入力**: 英単語予測・スペル補完、カスタム英単語リスト編集（`en_words.txt`）、＋ デバイス別項目（Desktop: `Shift` 英字・小文字自動英語切替 / Android: 英字配列 `QWERTY/Dvorak/12キー`・数字行・自動大文字化・ダブルスペースピリオド・上部記号バー）。
3. **キーボード・操作**:
   - Android: キーの高さ、フリック感度、フリックガイド表示、キー押下時の振動、スペース左右スワイプカーソル移動、削除キー左スワイプ単語削除、入力欄種別に応じた自動モード切替、外観テーマ。
   - Desktop: モード切替キー割り当て（競合検査付き）、除外アプリ一覧。
4. **ユーザー辞書**: 品詞選択（固有名詞 / 人名 / 地名 / 名詞 / その他）付き新規登録、読み・表記検索フィルタ、品詞バッジタップ切替、個別削除・全削除、TSV インポート / エクスポート。
5. **試打スペース**: 設定変更をその場で試せるテスト入力欄（従来 Desktop のみにあった機能を Android 設定画面にも追加）。
6. **ステータス・アップデート**: エンジン状態（Ready / Degraded・ロード済みモデル一覧・辞書語数・学習回数）、現在のバージョン、自動更新確認スイッチ、今すぐ確認ボタン、リリースノート表示（Desktop は自己更新適用、Android は Releases ページ起動）。

#### 既存 Android ユーザーデータの自動マイグレーション

アップデート時に既存ユーザーの設定・登録辞書を一切失わないよう、初回起動時に 1 回だけ以下を実行する。

1. `filesDir/config.toml` が未存在かつ `SharedPreferences("nayuta_settings")` が存在する場合、全 28 キーを読み出して `NayutaConfig` に変換し、Rust 側でアトミック保存する。
2. `filesDir/user_dict.tsv` が未存在かつ `SharedPreferences("nayuta_user_dict")` に `entries` が存在する場合、品詞列付きの TSV 文字列をそのまま Rust `UserDictionary::import_tsv` に渡して `filesDir/user_dict.tsv` へ保存する。

---

### 5.5 アップデート確認の統合とプライバシー境界（`nayuta-updater`）

Nayuta の最重要原則である **「変換エンジン本体は一切のネットワーク通信能力を持たない」**（および Android Play Protect のポリシー遵守：`REQUEST_INSTALL_PACKAGES` 不保持）を守るため、`nayuta-updater` を以下の 2 層に分離する。

1. **純粋判定コア（全プラットフォーム共通・ソケット API 非依存）**:
   - `evaluate_github_releases(json: &str, current_version: &str, current_artifact_sha256: Option<&str>, include_prereleases: bool) -> Result<UpdateEvaluation>`
   - SemVer 比較に加え、Android の `UpdateDecision.kt` が持っていた **「同一バージョン番号でも成果物の SHA-256 が異なれば再ビルドリリースとして更新通知する（`notify_key = tag@sha256`）」** ロジックと **6 時間クールダウン判定** を Rust 側に統合する。
2. **トランスポート・適用層（OS 別）**:
   - **Desktop**: 従来通り `nayuta-updater::install` が外部 `curl` コマンドで取得・SHA-256 検証・展開適用を行う。適用の進行状況は `apply_update_with_progress`（`ApplyProgress { stage, received_bytes, total_bytes }`）で通知し、設定アプリは Tauri の `update-progress` イベントとして受け取って段階（準備 / ダウンロード / 検証 / 適用 / 完了）と進捗率を表示する。総バイト数は配布アセットへの `HEAD` リクエストの `Content-Length` から取り、取れない場合は不定表示（受信バイト数と速度のみ）にする。
   - **Android**: `libnayuta_android.so` には TLS / HTTP クライアントを一切リンクしない（バイナリサイズ肥大化の防止＋変換ネイティブ層の無通信保証）。Kotlin の `UpdateClient.kt`（約 40 行の標準 `HttpURLConnection`）が取得した JSON 文字列と自 APK の SHA-256 を JNI 経由で `nayuta-updater` 純粋判定コアへ渡し、結果に応じて `UpdateNotifier` が通知を出す。

---

## 6. ビルド・アセット・テスト・CI/CD の統一計画

### 6.1 アセット取得の完全一本化

- `scripts/desktop/fetch_assets.py` を v2 アセット構成に更新する:
  - `dict/nayuta_v2_p6.nv2b`（取得後に `slim_nv2b.py` + `pack_nv2b_v2.py` を自動適用）
  - `model/boundary_katakana.onnx`
  - `model/surface_refiner.onnx` + `model/unigram_vocab.tsv`（取得後に `slim_refiner.py` を自動適用）
  - `dict/english.tsv`
- `scripts/android/fetch_assets.sh` は `python3 scripts/desktop/fetch_assets.py --out android/app/src/main/assets` を呼ぶだけの薄いラッパーに置き換え、SHA-256 固定値の二重管理を完全に廃止する。
- Linux / Windows の配布物バンドル（`packaging/linux/build-bundle.sh`, `build-deb.sh`, `frontends/windows/installer/nayuta.iss`）も上記 v2 アセット一式を同梱する形に更新する（配布ファイル名 `nayuta-linux-x64.tar.gz` 等は不変）。

### 6.2 Android ネイティブビルドの更新

- `scripts/android/build-decoder.sh` を `scripts/android/build-rust.sh`（互換エイリアスとして `build-decoder.sh` も残す）へ拡張し、`crates/nayuta-android-jni`（`libnayuta_android.so`）を `aarch64-linux-android`（およびエミュレータ検証時は `x86_64-linux-android`）向けにビルドして `android/app/src/main/jniLibs/` へ配置する。
- `scripts/android/build-ort.sh` は `assets/model/boundary_katakana.onnx` と `surface_refiner.onnx` の 2 本から op 設定を生成する現行フローを維持しつつ、`onnxruntime-android-slim.aar` と `prepare_ort_aar.sh` を削除する。

### 6.3 テストとデバッグブリッジの互換維持

- **Rust ワークスペーステスト (`cargo test --workspace`)**:
  v2 Hybrid 変換、左文脈供給、候補予約枠（#55）、品詞付きユーザー辞書、距離 1 英単語スペル補完、かな直接入力＋ローマ字入力状態機械、文節伸縮マージ、設定マイグレーション、アップデート判定をすべてホスト上で高速（数秒）に実行・検証する。
- **Android 実機デバッグブリッジ (`docs/debug-bridge.md` / `./scripts/nayuta/nayuta test tests/ui`)**:
  `http://127.0.0.1:8765/v1/*` のエンドポイントと JSON 形式は **一切変更しない**。`DebugApi.kt` の内部参照先を `NayutaImeService` 経由で `nayuta-android-jni` の状態スナップショットへ繋ぎ替えることで、既存の `tests/ui/*.json` 回帰テスト群を無修正でそのまま通す。

---

## 7. 段階的移行ロードマップ

ビッグバン書き換えによる長期ビルド不能を避け、**各フェーズ完了時点で必ず全プラットフォームがビルド・テスト通過してリリース可能**な状態を維持する。

```mermaid
flowchart LR
    P1["Phase 1\nエンジンの v2 Hybrid Rust 統合\n(Desktop v2 化 + アセット一本化)"]
    P2["Phase 2\n辞書・英語予測・設定カタログ\nアップデータ判定の共通化"]
    P3["Phase 3\nAndroid エンジンの完全 Rust 切替\n(Java ORT AAR・旧 Kotlin 変換層削除)"]
    P4["Phase 4\nセッション状態機械の統合\n(NayutaImeService 薄層化)"]
    P5["Phase 5\n設定 UI カタログ駆動化と\n全プラットフォーム機能パリティ完成"]

    P1 --> P2 --> P3 --> P4 --> P5
```

### Phase 1: 変換エンジンの v2 Hybrid Rust 統合（Desktop の v2 化・アセット一本化）

- **内容**:
  - `nayuta-decoder` の `DecodeEdge` に採用 `surface` を保持させ、`.nv2b` 左文脈逆引き（`encode_left_context`）を追加する。
  - `nayuta-engine` に `ort` ベースの `BoundaryKatakanaModel` と `V2HybridEngine`（`nayuta-decoder` + `SurfaceRefiner` Phase C ゲート統合）を実装し、旧 v1 モジュールを置き換える。
  - `scripts/desktop/fetch_assets.py` を v2 アセット対応に更新し、`scripts/android/fetch_assets.sh` をそのラッパーに統合する。
  - Linux / Windows パッケージングスクリプトの対象アセットを `.nv2b` + `boundary_katakana.onnx` + `surface_refiner.onnx` へ更新する。
- **完了条件**:
  `cargo test --workspace` 全通過、`nayuta-cli convert` / `ja-ime-bench` で Android v2 Hybrid と同等以上の精度（左文脈改善込み）を確認、Linux / Windows の E2E スモークテスト通過。

### Phase 2: ユーザー辞書（品詞）・英単語予測・設定スキーマ・更新判定の Rust 共通化

- **内容**:
  - `nayuta-engine::user_dict` に `UserPos` と `user_dict_prefer_top` を追加（2 列 / 3 列 TSV 両対応）。
  - `nayuta-engine::english_words` に `EnglishWordPredictor`（Damerau-Levenshtein 距離 1 スペル補完・大小文字パターン継承）を統合。
  - `nayuta-proto` に統合 `NayutaConfig`、`SettingsCatalog`、プロトコル v5（品詞付き辞書 RPC・全フロント共有の入力モード）を実装。
  - `nayuta-updater` に SHA-256 再ビルド検知・クールダウン判定を含む純粋判定 API を切り出す。
  - `nayuta-daemon` から OS 非依存の `crates/nayuta-runtime` を抽出する。
- **完了条件**:
  既存 `config.toml` / `user_dict.tsv` の後方互換単体テスト通過、Desktop 設定アプリでの品詞付きユーザー辞書 CRUD 動作確認。

### Phase 3: Android 変換・辞書・更新判定層の Rust (`libnayuta_android.so`) 切替

- **内容**:
  - `crates/nayuta-android-jni` を新設し、`AssetFileDescriptor` ゼロコピー `mmap` と `nativeLibraryDir/libonnxruntime.so` 動的ロードを接続する。
  - Android 側の `Converters.kt` を `nayuta-android-jni` バックエンドへ切り替え、設定・辞書の `SharedPreferences` → `config.toml` / `user_dict.tsv` 自動マイグレータを実装する。
  - **削除対象**:
    - `android/.../converter/dict/*`（`SegmentEditor.kt` を除く全ファイル）
    - `android/.../converter/bert/*` 全ファイル
    - `android/.../converter/v2/*` 全ファイル
    - `android/.../converter/english/EnglishWordPredictor.kt`
    - `android/.../update/GitHubReleaseParser.kt`, `UpdateDecision.kt`, `UpdateVersion.kt`
    - `android/app/libs/onnxruntime-android-slim.aar`, `scripts/android/prepare_ort_aar.sh`
- **完了条件**:
  `testDebugUnitTest` / `lintDebug` / `ManifestPermissionsTest` 通過、APK サイズおよび初期メモリ（Java ヒープスパイク解消）の確認。

### Phase 4: セッション状態機械（かな直接入力・文節編集）の Rust 統合

- **内容**:
  - `nayuta-proto::InputAction` と `nayuta-session` にかな直接挿入、`゛゜小` 循環、末尾再変換マージ（`SegmentEditor`）、タップ位置文節逆引きを実装する。
  - `NayutaImeService.kt`（現行 2,206 行）から変換・文節・ライブ変換タイマー状態配列を撤去し、「キーボード View イベント → `nayuta-android-jni` → `UiUpdate` を `InputConnection` と `CandidateView` に描画する薄いアダプタ（目標 700 行以下）」へ縮退させる。
  - `SegmentEditor.kt` を削除し、物理キーボード `onKeyDown` を `InputAction::Key` に接続する。
- **完了条件**:
  `cargo test -p nayuta-session` 全ケース通過、実機（またはエミュレータ）で `./scripts/nayuta/nayuta test tests/ui` 全件通過。

### Phase 5: 設定 UI のカタログ駆動統一と全プラットフォーム機能パリティ完成

- **内容**:
  - Desktop `apps/nayuta-settings` と Android `SettingsActivity.kt` (`SettingsUiFactory.kt`) を `SettingsCatalog` 駆動に揃える。
  - Android 設定画面に「試打スペース」「エンジン稼働ステータス」「ライブ変換時の曖昧語候補自動表示」「カスタム英単語編集」を追加する。
  - Desktop 設定画面に「品詞バッジ付きユーザー辞書」「ユーザー辞書の先頭固定優先スイッチ」を追加する。
  - 既存の設計ドキュメント（`AGENTS.md`, `docs/desktop/ARCHITECTURE.md`, `docs/desktop/ENGINE_SPEC.md`, `docs/desktop/PROTOCOL.md`）を統合後の仕様へ更新する。
- **完了条件**:
  Android / Linux / Windows 全 CI 緑、全設定項目の往復保存テスト・UI 回帰テスト通過。

---

## 8. 期待される定量効果まとめ

| 指標 | 移行前（現状） | 移行後（To-Be） |
| --- | --- | --- |
| **Desktop 変換精度 (`AJIMEE` / `bench500`)** | 旧 v1（AJIMEE ~73%） | **v2 Hybrid 統一（AJIMEE 76%+ / bench500 80.2%+、左文脈供給でさらに向上）** |
| **Android Kotlin コード量** | 約 17,000 行 | **約 8,500 行（変換・ONNX・辞書・状態機械・更新判定の重複約 8,500 行を削減）** |
| **ONNX Runtime 構成 (Android)** | `libonnxruntime.so` + Java AAR (`libonnxruntime4j_jni.so`) + Java ヒープ読込 | **`libonnxruntime.so` 1 本のみ + APK 直接 `mmap`（Java ヒープ 100 MB スパイク解消）** |
| **アセット取得管理** | `fetch_assets.sh` (v2) と `fetch_assets.py` (旧 v1) に分裂 | **`fetch_assets.py` 1 本に完全統一（全 OS 同一アセット・同一 SHA-256）** |
| **変換・状態遷移バグの修正箇所** | Android (Kotlin) と Desktop (Rust) の 2 箇所修正が必須 | **Rust クレート 1 箇所の修正で全 OS（Android / Linux / Windows / macOS）へ即時反映** |
