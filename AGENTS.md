# For AI agents

Nayuta は日本語 IME のモノレポ。Android IME（Kotlin）＋ Desktop IME（Rust / C++ / Tauri。
Linux `fcitx5` / IBus、Windows Beta）＋ BERT 変換器の学習・評価（Python）が同居する。
フラット構成（`android/`, `crates/`, `frontends/`, `apps/nayuta-settings/`, `packaging/`,
`train/`, `scripts/`, `tests/`, `docs/`）で、リリースは全プラットフォーム共通の統合タグ（`v*`）。

## まず読む

- [README.md](README.md) — 全体像・ビルド・精度
- [docs/debug-bridge.md](docs/debug-bridge.md) — 端末をデバッグするための API と CLI
- [docs/design.md](docs/design.md) — 変換パイプラインの設計
- [docs/desktop/README.md](docs/desktop/README.md) — Desktop のビルドとインストール
- [docs/desktop/ARCHITECTURE.md](docs/desktop/ARCHITECTURE.md) — Desktop の構成（デーモン + 共有 IPC クライアント）
- [docs/ci-cd.md](docs/ci-cd.md) — CI / リリースの構成

## ビルドとテスト（端末なしでできること）

### Android

```bash
bash scripts/android/build.sh assembleDebug
bash scripts/android/build.sh testDebugUnitTest   # JSON / HTTP / フリック判定 / キーボード UI（Robolectric）
bash scripts/android/build.sh lintDebug
```

JDK と SDK はリポジトリ内（`.cache/jdk21` / `.android-sdk`）にある。
`scripts/android/build.sh` が環境変数を設定するので、直接 `gradlew` を叩かなくてよい。

Android のネイティブ層は `crates/nayuta-android-jni`（`libnayuta_android.so`）1 本に統合済みで、
変換エンジン（`crates/nayuta-decoder` / `crates/nayuta-engine`）・セッション・ユーザー辞書・
英単語予測・更新判定コアが静的リンクされている。Rust を触ったときは `.so` を作り直す:

```bash
cargo test -p nayuta_decoder                       # ホストの x86_64 でも通る
bash scripts/android/build-rust.sh                 # jniLibs/arm64-v8a/libnayuta_android.so を再生成
bash scripts/android/build-rust.sh --check         # ビルドのみ（jniLibs へ配置しない）
```

`scripts/android/build-decoder.sh` は引数をそのまま `build-rust.sh` へ渡す互換ラッパとして
残っている（旧 `jniLibs/arm64-v8a/libnayuta_decoder.so` は Phase 3 で廃止）。

### Desktop

```bash
python3 scripts/desktop/fetch_assets.py            # 辞書・モデルを assets/ に取得（初回のみ／更新時）
cargo build --release
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

ONNX を使うテスト（`engine_assets` の Refiner 系、`daemon_client`）は ORT の共有ライブラリを
要する。ホストに無い場合は `ORT_DYLIB_PATH` で指定すれば全件通る:

```bash
ORT_DYLIB_PATH=/path/to/libonnxruntime.so cargo test --workspace
```

未指定だと `OrtUnavailable` で 4 件落ちる（コードの不具合ではない）。

`apps/nayuta-settings` は workspace から `exclude` してあるので、単体で触る場合は
`--manifest-path apps/nayuta-settings/Cargo.toml` を付ける。

配布物（`cmake` / `pkg-config` / `libfcitx5core-dev` が必要）:

```bash
bash packaging/linux/build-bundle.sh               # dist/nayuta-linux-x64/ と .tar.gz
bash packaging/linux/build-deb.sh                  # dist/nayuta_<version>_amd64.deb
```

`assets/`（`/assets`）と `dist/` は生成物で追跡しない。`android/app/src/main/jniLibs/**/*.so`
は追跡対象（ビルド済み .so をコミットしている）なので、`.gitignore` の例外行を消さないこと。

## 端末で動かしながらデバッグする

debug ビルドには端末内デバッグ API が入る（release には入らない・権限追加なし）。
`adb` で繋がった端末があるとき:

```bash
./scripts/nayuta/nayuta start          # ビルド済み APK を install 済みなら IME 有効化 + 接続
./scripts/nayuta/nayuta state          # 未確定の読み・候補・エディタの状態
./scripts/nayuta/nayuta keyboard       # 今のキー配列（ラベル・出力・矩形）
./scripts/nayuta/nayuta flick か down  # 本物のタッチとしてフリックを送る
./scripts/nayuta/flicktype にほんご  # ひらがなをフリック列に開いてまとめて打つ
./scripts/nayuta/nayuta open --hero   # 入力欄をキーボード直上へ寄せる（スクショ・録画用）
./scripts/nayuta/nayuta test tests/ui  # 回帰テスト
```

- キーはラベル（`か` / `変換` / `⌫`）か `"row,col"` で指定する
- `direction` は `center` / `up` / `down` / `left` / `right`
- `--distance-dp` を小さくすると「閾値未満＝タップ」を再現できる
- 状態がおかしいときは `nayuta doctor`（`problems` と `fix` が出る）
- 画面は `nayuta shot`（キーボード） / `nayuta shot --full`（全画面）
- debug ビルドは `com.nayuta.ime.debug` の別パッケージなので release と同じ端末に入れられる
  （デバッグ API は debug 側だけ。`nayuta start` は debug の IME に切り替えるので、
  普段使いへ戻すときは `adb shell ime set com.nayuta.ime/.NayutaImeService`）

生の API は `http://127.0.0.1:8765/v1/...`。詳細は
[docs/debug-bridge.md](docs/debug-bridge.md)。

Desktop は GUI を介さず CLI で確認できる:

```bash
cargo run -p nayuta-cli -- daemon-status
cargo run -p nayuta-cli -- convert --text きょうはいいてんき
```

## 変更するときの約束

- コードコメントとドキュメントは日本語で書く（`frontends/windows/README.md` は英語のまま）
- キーボード配列は `keyboard/KeyboardLayouts.kt` の表だけを触る
- 変換エンジンの差し替え点は `converter/Converters.kt` の 1 箇所（実体は `RustConverter`
  → `libnayuta_android.so`）
- 入力・変換の状態遷移は `crates/nayuta-session`（Android の `NayutaImeService` は
  `nayuta-android-jni` を呼ぶ薄いアダプタ）
- 新しい UI 挙動を足したら `tests/ui/` にケースを足す
- 変換アルゴリズムを変えるときは Rust（`crates/nayuta-engine` / `crates/nayuta-decoder`）だけを
  直す。仕様の基準は [docs/desktop/ENGINE_SPEC.md](docs/desktop/ENGINE_SPEC.md)

### モノレポ統合後のルール

- **エンジン・セッション・設定・更新判定の正は Rust**。`crates/nayuta-engine`（変換）、
  `crates/nayuta-decoder`（v2 Stage 1）、`crates/nayuta-session`（入力状態機械）、
  `crates/nayuta-runtime`（ランタイム）、`crates/nayuta-proto`（プロトコル型・`NayutaConfig`）、
  `crates/nayuta-updater`（更新判定）、`crates/nayuta-android-jni`（Android JNI）に集約済み。
  Kotlin 側は UI と OS 接続（`NayutaImeService` / `SettingsActivity` / `keyboard/`）だけを持ち、
  変換・状態遷移・辞書・設定の複製実装を置かない
- **バージョンは 5 箇所を同時に上げる**: `Cargo.toml`（`[workspace.package] version`）、
  `apps/nayuta-settings/Cargo.toml`、`apps/nayuta-settings/tauri.conf.json`、
  `android/app/build.gradle.kts`（`versionName` / `versionCode`）、
  `frontends/windows/installer/nayuta.iss`（`AppVersion` / `AppNumericVersion` の既定値）。
  ずれると配布物ごとにバージョンが食い違う
- **リリースは統合タグ `v*` のみ**。`master` への push では `release.yml` は走らない
  （Android / Linux / Windows が同じタグで並列に成果物を上げる）。手順は
  [docs/ci-cd.md](docs/ci-cd.md)
- **アセットの取得は `scripts/desktop/fetch_assets.py` に一本化**。sha256 の固定値は
  `scripts/android/fetch_assets.sh` と一致させる
- **取得したアセットはその場で軽量化する**（`scripts/assets/slim_nv2b.py` /
  `pack_nv2b_v2.py` / `slim_refiner.py`、`fetch_assets.*` が自動で呼ぶ）。
  `.nv2b` の到達不能な意味テーブル行を削ってから v2 レイアウトに詰め直し
  （105.9 MB -> 87.6 MB、読み手は v1 も読める）、Refiner の FP32 重みを FP16 化して
  語彙を剪定する。どれも再学習なしで変換結果はビット一致（FP16 化のみ数値誤差あり）。
  手で assets を差し替えたときは同じスクリプトを通すこと。`NAYUTA_SLIM_ASSETS=0` で省略できる
  （CI の release では使わない）
- **ONNX Runtime は 42 op 限定ビルドを追跡している**。`jniLibs/arm64-v8a/libonnxruntime.so`
  （約 11.6 MB、`.onnx` 形式対応のまま同梱 ONNX の 42 op だけに絞ったもの）は `scripts/android/build-ort.sh` の成果物。
  Java 版 AAR（`libs/onnxruntime-android-slim.aar` / `prepare_ort_aar.sh` /
  `libonnxruntime4j_jni.so`）は廃止し、Rust の `ort` クレートが
  `nativeLibraryDir/libonnxruntime.so` を `ort::init_from` で直接ロードする（Java JNI の
  未定義シンボルを埋める必要が無いので `--use_nnapi` も付けない）。
  `jniLibs/arm64-v8a/` に置くのは `libnayuta_android.so` とこの `libonnxruntime.so` の 2 本だけ。
  **同梱 ONNX を足したら op 設定を作り直して .so を更新する**こと（足りない op は
  セッション作成時に落ちる）
- **Android のネイティブライブラリは `crates/nayuta-android-jni`（`libnayuta_android.so`）1 本**。
  v2 Stage 1 のデコーダ（`crates/nayuta-decoder`）は純粋コアとして静的リンクされ、
  `jniLibs/arm64-v8a/` に `libnayuta_decoder.so` は置かない。Rust を変えたら
  `scripts/android/build-rust.sh` で作り直して同じコミットに含める（ソースと .so がずれると
  端末の挙動だけが古いまま残る）。JNI エントリポイントは
  `android/app/src/main/java/com/nayuta/ime/rust/NayutaRustBridge.kt` の `external fun` 38 本
- **`.gitignore` の `!android/app/src/main/jniLibs/**/*.so` を残す**。`/assets` や `/dist/`
  の除外に巻き込むと、追跡済みの .so が消える
- Desktop の成果物名（`nayuta-linux-x64.tar.gz` / `nayuta_<version>_amd64.deb` /
  `NayutaSetup-x64.exe` / `nayuta-windows-x64.zip`）は変更しない。`install.sh` と
  ドキュメントがこの名前で取得している
