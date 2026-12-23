# Nayuta Desktop Architecture

## 1. Goals & Platform Priority

Android IME **Nayuta** と Desktop IME が共有する **v2 Hybrid 変換エンジン**（`crates/nayuta-engine` + `crates/nayuta-decoder`）を、デスクトップ向けマルチプラットフォーム IME として動かす。パイプラインは Stage 1 の Mozc 系ラティスデコーダ（`dict/nayuta_v2_p6.nv2b`）、境界・カタカナ予測（`model/boundary_katakana.onnx`）、Stage 2 表記 Refiner の Phase C 経路比較（`model/surface_refiner.onnx`）で構成する。旧 v1（`.ndict` + `bigram.bin` + `scorer.onnx`）は廃止済みで、本リポジトリには残っていない。設計の全体像は [docs/rust-unification.md](../rust-unification.md)（Issue #56）を参照。

### 優先順位
1. **Linux (`fcitx5`, `ibus`)** — 最優先・本命ターゲット
2. **Windows (`TSF`)** — Beta ターゲット
3. **macOS (`IMKit`)** — 低優先度・Beta（将来対応、プロトコルと C ABI で備える）

---

## 2. Core Architectural Decision: Rust Daemon + Shared Rust IPC Client (C ABI)

```
┌───────────────────────────┐   C ABI (staticlib)
│ frontends/fcitx5 (C++20)  │─────────────────────┐
└───────────────────────────┘                     │
                                                  ▼
┌───────────────────────────┐   Rust crate    ┌──────────────────┐     UDS / Named Pipe      ┌────────────────────────┐
│ frontends/ibus   (Rust)   │────────────────▶│  nayuta-client   │◀─────────────────────────▶│     nayuta-daemon      │
└───────────────────────────┘                 │ (+ client-ffi)   │   u32 LE len + postcard   │  ├─ nayuta-session     │
                                              └──────────────────┘                           │  └─ nayuta-engine      │
┌───────────────────────────┐   C ABI             ▲                                          │      ├─ nayuta_decoder │
│ frontends/windows (C++)   │─────────────────────┤                                          │      ├─ boundary.onnx  │
│ frontends/macos   (Swift) │─────────────────────┘                                          │      ├─ refiner.onnx?  │
└───────────────────────────┘                                                                │      ├─ english.tsv    │
                                                                                             │      ├─ user_dict.tsv  │
                                                                                             │      ├─ semantic_lear. │
                                                                                             │      └─ en_words.txt   │
                                                                                             └────────────────────────┘
```

### なぜこの構成なのか
1. **メモリ・プロセス分離**: `.nv2b` バンドル（Mozc 115.5 万エントリ、`mmap` で共有）と ONNX モデル（`boundary_katakana.onnx` + 任意の `surface_refiner.onnx`）をマシン全体で 1 プロセス (`nayuta-daemon`) に集約する。
   - Windows TSF では全アプリに DLL がロードされるため、インプロセス実装はメモリ爆発と AppContainer サンドボックスによる学習データ書込不可を引き起こす。
   - fcitx5 でもアドオン内で推論クラッシュが起きると入力環境全体が落ちるのを防げる。
2. **Dumb Frontend 原則**: ローマ字変換・文節分割/伸縮・ライブ変換状態・曖昧語ジャンプ（`p_err`）はすべて `nayuta-session`（デーモン側）に集約する。フロントエンドは「OS キー → 論理キー送信」「`UiUpdate` 描画」のみを行う。
3. **IPC 実装の 1 箇所集約 (`nayuta-client` + `nayuta-client-ffi`)**:
   - ソケット接続・再接続・デーモン自動起動・フレーミング・シリアライズはすべて Rust の `nayuta-client` に 1 度だけ実装する。
   - C++ (`fcitx5`, `windows`) や Swift (`macos`) は `nayuta-client-ffi`（`cbindgen` 生成ヘッダ + 静的ライブラリ）をリンクするだけでよく、外部プロトコルコンパイラ（`protoc`）や各言語ごとの IPC 実装が不要になる。
4. **完全同期 Request-Response + フロント側ワンショットタイマー**:
   - ライブ変換のために双方向非同期 push IPC を導入すると、fcitx5 / IBus / TSF / IMKit 各々のイベントループとスレッド競合を起こしやすい。
   - 代わりに `UiUpdate.live_convert_after_ms: Option<u32>` を返し、フロント側がネイティブタイマー（fcitx5 `EventSourceTime`、IBus timer、Win32 `SetTimer`、macOS `Timer`）で `TriggerLiveConvert` を呼ぶ方式に統一する。

---

## 3. Monorepo Directory Layout

統合モノレポ（Android / Desktop / 学習パイプラインが同居するフラット構成）の中では、
次の部分が Desktop の担当になる。

```text
nayuta/
├── Cargo.toml                  # Rust workspace root (pinned dependency versions)
├── android/                    # Android IME 本体 (Kotlin / Gradle)。移植元の参照実装
├── crates/
│   ├── nayuta-engine/          # v2 Hybrid 変換エンジン（候補組み立て・Refiner 経路融合・品詞付きユーザー辞書・確定履歴学習・英単語予測）
│   ├── nayuta-decoder/         # Stage 1 デコーダ（`.nv2b` mmap・Mozc 系ラティス + ビーム探索・Int8 SIMD・意味左文脈・連接）
│   ├── nayuta-proto/           # OS非依存キー型・論理入力アクション・IPC Request/Response 型定義・設定スキーマ (`config`)・設定カタログ (`catalog`)・モード切替キーマップ (`keymap`)・除外アプリ規則 (`exclusion`)
│   ├── nayuta-session/         # ローマ字→かな変換・文節状態機械・ライブ変換状態
│   ├── nayuta-daemon/          # 常駐サーバーバイナリ（UDS / Named Pipe）
│   ├── nayuta-client/          # IPC クライアント（接続・自動起動・再接続）
│   ├── nayuta-client-ffi/      # C++ / Swift 向け C ABI 静的ライブラリ + cbindgen ヘッダ
│   ├── nayuta-cli/             # 変換 CLI / REPL / パリティ検証 / デーモン制御 CLI
│   └── nayuta-updater/         # アプリ内アップデート確認（GitHub Releases）
├── frontends/
│   ├── fcitx5/                 # C++20 + CMake (fcitx5 InputMethodEngineV2 アドオン)
│   ├── ibus/                   # Pure Rust (zbus D-Bus IBus Engine コンポーネント)
│   └── windows/                # [Beta] 純 Rust の TSF COM DLL + Win32 候補UI（installer/ に Inno Setup）
├── apps/
│   └── nayuta-settings/        # Tauri v2 設定アプリ（`SettingsCatalog` を描画。workspace から exclude。--manifest-path 指定でビルド）
├── packaging/
│   └── linux/                  # build-bundle.sh / build-deb.sh / install.sh / uninstall.sh
├── scripts/
│   ├── android/                # Android のビルド・アセット取得
│   ├── assets/                 # slim_nv2b.py / pack_nv2b_v2.py / slim_refiner.py（取得後の軽量化）
│   └── desktop/
│       ├── fetch_assets.py     # v2 Hybrid の辞書・モデルを assets/ へ取得（sha256 固定値は Android と共通）
│       └── setup_assets.sh     # fetch_assets.py の bash ラッパー
├── train/                      # 辞書構築・モデル学習・評価 (Python)
├── tests/                      # UI 自動テスト・Python 単体テスト
└── docs/
    ├── rust-unification.md     # 全プラットフォーム Rust 統合の設計書（Issue #56。本ドキュメント群の上位仕様）
    └── desktop/                # 本ドキュメント群
        ├── ARCHITECTURE.md     # 本ドキュメント
        ├── ENGINE_SPEC.md      # v2 Hybrid 変換エンジン仕様
        ├── PROTOCOL.md         # IPC プロトコル（v4）・セッション状態機械・C ABI 仕様
        ├── INSTALL_LINUX.md
        └── HANDOFF_WINDOWS.md
```

macOS (`frontends/macos`) は Beta / 低優先度で、まだ実装を置いていない（プロトコルと C ABI で備える）。
`frontends/windows/installer/` の Inno Setup 定義も Desktop 側の配布物に含まれる。

---

## 4. Runtime Paths & Environment Variables

### アセット探索順 (`nayuta-engine`)
必要なファイル（v2 Hybrid が読むのはこの 5 本だけ。`docs/rust-unification.md` §6.1）:

| パス | 必須 | 内容 |
|---|---|---|
| `dict/nayuta_v2_p6.nv2b` | **必須** | Stage 1 バンドル（Mozc 115.5 万エントリ + 疎連鎖 + 意味テーブル + 同音 residual）。旧名 `dict/nayuta.nv2b` も受理（`BUNDLE_NAMES`） |
| `model/boundary_katakana.onnx` | 任意 | 文字境界 / カタカナ予測 |
| `model/surface_refiner.onnx` | 任意 | Stage 2 表記 Refiner（Phase C 経路比較） |
| `model/unigram_vocab.tsv` | 任意 | Refiner の subword 語彙（`vocab_type = "subword"` のとき ONNX と組で使う） |
| `dict/english.tsv` | 任意 | カタカナ読み → 英単語表記（`.tsv.gz` も可） |

探索の可否は **`.nv2b` バンドルの有無だけ**で判定する。旧 v1 の `dict/lexicon.ndict` / `dict/bigram.bin` / `model/scorer.onnx` / `model/vocab.txt` を置いても v2 としては認識せず、`fetch_assets.py` は取得せずに残っていれば削除する（`LEGACY_ASSETS`）。

探索優先順:
1. CLI 引数 / 設定で明示指定されたディレクトリ（`.nv2b` が無ければ `EngineError::AssetsDirMissing`）
2. 環境変数 `NAYUTA_ASSETS_DIR`
3. 実行ファイルと同階層の `assets/` または `../share/nayuta/assets/`
4. カレントディレクトリの `assets/`、`android/app/src/main/assets`（`../` / `../../` も）
5. `CARGO_MANIFEST_DIR` 基準の `../../assets` / `../../android/app/src/main/assets`
6. ユーザーデータディレクトリ:
   - Linux: `$XDG_DATA_HOME/nayuta/assets`（既定 `~/.local/share/nayuta/assets`）
   - Windows: `%APPDATA%\nayuta\assets`
   - macOS: `~/Library/Application Support/nayuta/assets`
7. システムディレクトリ (Linux): `/usr/share/nayuta/assets`

4・5 があるため、`cargo test` / `cargo run` をリポジトリルートで叩くと `./assets`（リポジトリ直下のシンボリックリンク）がそのまま使われる。

### ONNX Runtime 動的ライブラリ探索 (`ort` `load-dynamic` + `api-31`)
`ort` クレートは `default-features = false, features = ["std", "load-dynamic", "api-31"]` を使用する。
探索順（`nayuta_engine::bert::onnx_runtime_library_path`）:
1. 環境変数 `ORT_DYLIB_PATH`（ファイルが存在するときのみ採用）
2. Linux の配布レイアウト: 実行ファイルの 1 つ上がプレフィックスのとき `<prefix>/lib/nayuta/libonnxruntime.so` / `libonnxruntime.so.1.31.1`、続いて `/usr/lib/nayuta/libonnxruntime.so` / `libonnxruntime.so.1.31.1`
3. 実行ファイル同階層の `libonnxruntime.so`（Windows は `onnxruntime.dll`、macOS は `libonnxruntime.dylib`）
4. 動的ローダに任せる（`libonnxruntime.so` / `onnxruntime.dll` / `libonnxruntime.dylib`）

ONNX Runtime が見つからない・ロード失敗した場合はクラッシュせず、**Stage 1 単体モード**へ安全にフォールバックし、`EngineStatus::Degraded` として動作を継続する（境界モデル・Refiner は `None` になる）。

### ユーザーデータ保存先（ユーザー辞書・確定履歴・英単語リスト）
- Linux: `$XDG_DATA_HOME/nayuta/`（既定 `~/.local/share/nayuta/`）
  - `user_dict.tsv` — `読み\t表記[\t品詞ID]`。3 列目は `UserPos`（`proper` / `person` / `place` / `noun` / `other`）で、既定の `noun` は省略するため既存の 2 列 TSV と前方・後方互換（`crates/nayuta-engine/src/user_dict.rs`）
  - `semantic_learner.json` — Stage 1 意味ベクトル＋基礎コスト学習 `SemanticLearner` の保存形式（`type = "nayuta-semantic-learner"`、`version = 1`、`dim`、`updateCount`、`entries[]`）。上限 `MAX_ENTRIES = 4096`（LRU）。旧 `choice_learner.json`（`nayuta-choice-learner`）は初回読み込み時・インポート時に片道移行し、旧 v1 の `online_learner.json`（`nayuta-online-learner`、`scorer.onnx` の `phi` 依存）は拒否する
  - `en_words.txt` — ユーザー追加の英単語（1 行 1 語）。設定 GUI の複数行テキストから書き換える
  - `user_dict.tsv.flags` — `prune_once` の実行済みフラグ（旧版が自動登録した同音異義語の 1 回限りの掃除）
- Windows: `%APPDATA%\nayuta\`、macOS: `~/Library/Application Support/nayuta/`（いずれも `dirs::data_dir()` 基準）
- 環境変数オーバーライド:
  - `NAYUTA_DATA_DIR`: データディレクトリ全体を上書き
  - `NAYUTA_LIVE_CONVERSION_MS=<u32>`: セッション既定のライブ変換待ち時間（既定 `500`、`0` で無効）
  - `NAYUTA_ONLINE_LEARNING=0|off|false`: 確定履歴学習を無効化（既定は無効。`1` などで有効化）
  - `NAYUTA_SURFACE_REFINER=0|off|false`: 2 段目 Refiner を無効化
  - `NAYUTA_BOUNDARY=0|off|false`: 境界・カタカナモデルを無効化
  - `NAYUTA_ENGLISH=0|off|false`: `dict/english.tsv` の候補を無効化
  - `NAYUTA_INTRA_THREADS=<usize>`: ONNX セッションあたりの intra-op スレッド数（既定 `2`）

### IPC エンドポイント
- Linux: `$XDG_RUNTIME_DIR/nayuta/daemon.sock`（`XDG_RUNTIME_DIR` 未設定時は `/tmp/nayuta-<uid>/daemon.sock`、ディレクトリ権限 `0700`）
- macOS: `$TMPDIR/nayuta-<uid>/daemon.sock`（権限 `0700`）
- Windows: `\\.\pipe\nayuta-daemon-<user>`（`USERNAME`）。DACL は `SY` / `BA` / `OW`（所有者権限）に加えて**実行ユーザーの SID** と `AC`（`S-1-15-2-1` ALL APPLICATION PACKAGES）/ `S-1-15-2-2` に R/W を許可し、Low Integrity ラベル `S:(ML;;NW;;;LW)` を付ける（`crates/nayuta-daemon/src/windows_acl.rs`）。所有者権限だけでは、昇格して起動したデーモンのパイプ（所有者が `BUILTIN\Administrators`）に非昇格クライアントが繋げない
- 環境変数オーバーライド: `NAYUTA_SOCKET_PATH`（テスト・ヘッドレス E2E 用に独立ソケットで起動可能にする）

---

## 5. Implementation Phases & Verification Gates

| Phase | 対象 | 完了条件（受け入れ基準） |
|---|---|---|
| **Phase 1** | `nayuta-decoder`, `nayuta-engine`, `nayuta-cli` | 単体テスト全 PASS。`android/` と共通の実アセット（`python3 scripts/desktop/fetch_assets.py`）で Stage 1 デコード・境界予測・`segments`・`candidates_for`・`learn` が動作。p50 レイテンシ計測と Nayuta 基準ケースとのパリティ確認。 |
| **Phase 2** | `nayuta-proto`, `nayuta-session`, `nayuta-daemon`, `nayuta-client`, `nayuta-client-ffi` | ローマ字・文節操作・論理入力アクション・ライブ変換・曖昧語ジャンプの単体テスト PASS。デーモン起動→クライアント往復→自動再接続の結合テスト PASS。`cbindgen` C ヘッダ生成と C テストリンク PASS。 |
| **Phase 3** | `frontends/fcitx5`, `frontends/ibus` | `fcitx5` アドオン CMake ビルド成功＆ヘッドレス fcitx5 E2E テスト PASS。`ibus` Pure Rust (`zbus`) バイナリのビルド＆ユニット/モック D-Bus テスト PASS。 |
| **Phase 4** | `frontends/windows` (Beta) | TSF COM DLL + Named Pipe (AppContainer ACL) + 最小 Win32 候補ウィンドウのクロス確認/ビルド整備。 |
| **Phase 5** | `frontends/macos` (Beta) | Swift IMKit パッケージ + `nayuta-client-ffi` 接続（実機入手後に検証）。 |

---

## 6. Coding & Quality Standards

- Rust edition 2021 以上、MSRV は現行ツールチェーン（1.99）で警告ゼロ（`cargo clippy --workspace --all-targets` クリーン）。
- FFI 境界（`nayuta-client-ffi`）では **`std::panic::catch_unwind` で全エントリポイントを囲み、絶対に panic を C/C++ 側へ漏らさない**。
- フロントエンドはデーモン未起動・切断・タイムアウト時に絶対にクラッシュせず、入力文字を素通しまたはかな直確定でフォールバックする。
- デーモンのモデル読み込みはバックグラウンドスレッドで行い、ソケット受付は即座に開始する（未ロード中は `EngineStatus::Loading` として応答し、UI をフリーズさせない）。
