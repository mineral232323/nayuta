# Nayuta v2 Stage 1 + v1 Stage 2 ハイブリッド統合メモ（現状と改善計画）

ブランチ `feat/v2-hybrid-android` における変更点、実測評価（オフラインおよび実機 Galaxy S24 / `SC-51E`）、およびリリースに向けた残課題・改善計画をまとめたドキュメント。

---

## 1. 統合の狙いとアーキテクチャ

- **背景**:
  - **Nayuta v1** は辞書ラティス＋`scorer.onnx`（Stage 1）と ModernBERT-ja-70M `surface_refiner.onnx`（Stage 2）の組み合わせで高い文脈自然な表記選定力を持つ一方、Stage 1 単体の同音異字・意味識別や探索速度に制約があった。
  - **Nayuta v2**（別ワークスペース `/home/ryouta/products/nayuta-v2`）は Mozc 辞書（115.5 万エントリ / インデックス保持 109.7 万行）＋ `ruri-v3` 128d Int8 意味ベクトル（360,000 語彙＋前後 4 語射影行列）＋ 疎連鎖テーブル（941,583 ペア）＋ 同音異義語残差スコアラー ＋ 文字境界/カタカナ予測モデルを Rust ネイティブエンジンで動かし、CPU で約 4〜5 ms と高速に動作する一方、静的意味空間ゆえ文脈依存の表記選択に上限があった。
  - 事前診断で v2 の `p6_tier3_mid_r018` は Stage 1 出力のスパン候補内に正解が含まれる率（`span_oracle`）が Hard 99.0% / Probe 97.9% / AJIMEE 93.0% と非常に高かったため、**「Stage 1 = v2 Rust（`decode_nbest`）」×「Stage 2 = v1 `surface_refiner.onnx`（Phase C `path_logits` による複数経路比較）」** を組み合わせた。

```
入力読み + (左/右文脈)
   │
   ▼ BoundaryKatakanaModel (boundary_katakana.onnx, 494 KB)
   │   境界確率 [L+1], カタカナ確率 [L]
   ▼
NativeV2Engine (libnayuta_decoder.so, ARM64 NEON + nayuta_v2_p6.nv2b mmap)
   │   ruri-v3 128d Int8 + 連鎖テーブル + 同音残差 + 双方向 2-pass ビーム
   │   → 上位 K 本の重複除去済み候補パス (MAX_PATHS = 4)
   │
   ├─(paths[0].totalScore - paths[1].totalScore >= CASCADE_MARGIN=2000.0)─▶ Stage 1 採用（高速経路）
   │
   ▼ (スコア差 < 2000.0)
SurfaceRefiner (surface_refiner.onnx, ModernBERT-ja-70M Phase C int8)
   │   context + rightContext + 各経路のスパン/候補を 1 バッチで評価
   │   fusePathScore(path_cost_div = 500.0) で最良経路を選択（スパン個別編集は無効）
   ▼
確定候補リスト / 文節リスト (UserDictionary / EnglishLexicon / Numeral 統合済み)
```

> 注記: `hybrid_span_p1` / `hybrid_span_mask` のような単体スパン表記差し替えは、v2 と v1 のコスト尺度・文節分割粒度の違いにより dev 集合で改善しなかった（`span_edits = 0`）ため、実アプリおよび最終ハイブリッドでは **Phase C 複数経路比較（`hybrid_nbest_phase_c` / `hybrid_gated`）のみ** を採用している。

---

## 2. ブランチ `feat/v2-hybrid-android` での変更一覧

### 2.1 Android 本体（コミット `3af8fe3`）

| ファイル | 役割 |
| --- | --- |
| `android/app/src/main/java/com/nayuta/ime/converter/v2/NativeV2Engine.kt` | JNI 6 メソッド（`nativeOpenBundlePath` / `nativeOpenBundleFd` / `nativeFree` / `nativeDecodeNbest` / `nativeCandidatesFor` / `nativeContainsPair`）、リトルエンディアンバイナリ復号、`AssetManager.openFd()` 経由のゼロコピー `mmap`（失敗時は `filesDir` コピーフォールバック） |
| `android/app/src/main/java/com/nayuta/ime/converter/v2/BoundaryKatakanaModel.kt` | `assets/model/boundary_katakana.onnx` の ORT 推論および ONNX カスタムメタデータからの語彙・ヘッド有無読み込み |
| `android/app/src/main/java/com/nayuta/ime/converter/v2/V2HybridConverter.kt` | `Converter` 実装本体。`hybrid_gated`（`MAX_PATHS=4`, `CASCADE_MARGIN=2000.0`, `PATH_COST_DIV=500.0`）＋ `SurfaceRefiner.refineBatch` ＋ `UserDictionary` / `EnglishLexicon` / `Numeral` / `Segment` 連携 ＋ DP による文節表記復元（`alignPath`） |
| `android/app/src/main/java/com/nayuta/ime/converter/v2/V2Log.kt` | JVM 単体テストと実機 Logcat を両立する薄いログシム |
| `android/app/src/main/java/com/nayuta/ime/converter/Converters.kt` | `create()` の差し替え点のみを `V2HybridConverter(context)` へ変更（`LatticeConverter`・`NayutaImeService`・キーボード UI は未変更） |
| `android/app/src/main/jniLibs/arm64-v8a/libnayuta_decoder.so` | ARM64 Android (API 26+, NDK r28c) 向けにクロスコンパイルした Rust ネイティブライブラリ（786,968 bytes。NEON Int8 カーネル・`NV2B` `mmap`・JNI 内蔵） |
| `android/app/build.gradle.kts` | `androidResources.noCompress += listOf("ndict", "nv2b")` を設定し、`.nv2b` を APK 内で非圧縮（`STORED`）化して `openFd()` による直接 `mmap` を可能に |
| `scripts/android/build.sh` | `assets/dict/nayuta_v2_p6.nv2b` 同梱時に旧 `lexicon.ndict` / `scorer.onnx` 無しでビルドできるよう条件を拡張 |
| `android/app/src/main/java/com/nayuta/ime/TestInputActivity.kt` | `--es mem 1` 用計測が旧 Stage 1 アセット不在時にクラッシュしないよう各段を `try/catch` スキップに変更 |
| `android/app/src/test/java/com/nayuta/ime/converter/v2/` | `NativeV2PayloadTest`（9 件）・`BoundaryKatakanaModelTest`（8 件）・`V2HybridConverterTest`（19 件）を追加 |

### 2.2 Python 側の事前診断・辞書整備（コミット `2fe3224`）

- `train/eval_stage1_oracle.py`: 現行 v1 Stage 1 の `oracle@4/8/16/48` と正規化比較基準の整備
- `train/context_lattice_scorer.py` / `train/train_context_scorer.py` / `train/benchmark_context_stage1.py`: Dual-Encoder 型 Stage 1 文脈スコアリング検証
- `train/clean_lexicon.py` / `train/build_lex_v3.py` / `tests/test_clean_lexicon.py`: v6 辞書の既存コスト保持・ノイズ除去・復元パイプライン

### 2.3 Stage 1 Rust デコーダソース（`crates/nayuta-decoder/`）

`android/app/src/main/jniLibs/arm64-v8a/libnayuta_decoder.so` の元となるネイティブデコーダ（外部クレート依存なし・純標準ライブラリ実装）を、ワークスペースクレート `crates/nayuta-decoder` として同梱している。Desktop 側の `crates/nayuta-engine` と同じワークスペースに載るため、`cargo test --workspace` / `cargo clippy --workspace` の対象に入る。

| ファイル | 役割 |
| --- | --- |
| `crates/nayuta-decoder/Cargo.toml` | クレート定義（`cdylib` + `rlib`）。バージョン・edition・ライセンスは `[workspace.package]` を継承 |
| `crates/nayuta-decoder/src/lib.rs` | モジュール公開（`bundle`, `colloc`, `decoder`, `ffi`, `index`, `jni`, `simd`） |
| `crates/nayuta-decoder/src/bundle.rs` | `NV2B` v1 バイナリバンドル形式・POSIX `mmap` 読み込み（`AssetManager.openFd` 経由のオフセット付き `mmap` 対応） |
| `crates/nayuta-decoder/src/index.rs` | 読みインデックス・表層表記・意味ベクトルテーブル（所有版および `mmap` ゼロコピー参照版） |
| `crates/nayuta-decoder/src/decoder.rs` | Mozc ソフトラティス + `ruri-v3` Int8 意味スコア + 同音残差 + 数詞変換 + 双方向 2-pass / N-best デコーダ |
| `crates/nayuta-decoder/src/colloc.rs` | Blake2b ハッシュ + fp16 疎連鎖テーブル参照 |
| `crates/nayuta-decoder/src/simd.rs` | ARM64 NEON (`dot_i8_neon`) / AVX-512BW / AVX2 / スカラー Int8 内積カーネル |
| `crates/nayuta-decoder/src/ffi.rs` | Python / C 向け FFI エントリポイント・設定プロファイル |
| `crates/nayuta-decoder/src/jni.rs` | Android JNI バインディング（`NativeV2Engine` 6 メソッドとバイナリペイロードパッキング） |

単体テスト（37 件。ホストの x86_64 でも動く）と、ネイティブライブラリの再生成:

```bash
cargo test -p nayuta_decoder                  # 37 件
bash scripts/android/build-decoder.sh         # jniLibs/arm64-v8a/libnayuta_decoder.so を作り直す
bash scripts/android/build-decoder.sh --check  # ビルドだけ（配置しない）
```

クレート単体では `opt-level = 3` / `lto = "thin"` / `codegen-units = 1` を使うが、ワークスペースではルートのプロファイルが優先されるため、`.so` を作る `scripts/android/build-decoder.sh` が `CARGO_PROFILE_RELEASE_*` で同じ設定を与えている。

`bundle.rs` の `Table::mapped` は、`AssetManager.openFd()` が返すアセット位置がページ境界でない場合に `mmap` の先頭が型の整列を満たさないため、そのテーブルだけヒープへコピーする（未整列の `from_raw_parts` を作らない）。

### 2.4 ネイティブ資産の配置（`.gitignore` 対象・ローカルビルド用）

- `android/app/src/main/assets/dict/nayuta_v2_p6.nv2b`: `146,431,736 B`（STORED・非圧縮）
  - `nayuta-assets` の [v2-p6-tier3-mid-r018](https://github.com/Mineral232323/nayuta-assets/releases/tag/v2-p6-tier3-mid-r018) で公開済み（sha256 `06c2e4c7…f6f6`）
- `android/app/src/main/assets/model/boundary_katakana.onnx`: `494,577 B`（同リリース・sha256 `1db55cf0…6a0e`）
- `android/app/src/main/assets/model/surface_refiner.onnx`: `100,693,076 B`（継続同梱・`model-surface-refiner-v7-70m`）
- `android/app/src/main/assets/model/unigram_vocab.tsv`: `2,226,132 B`（継続同梱・同リリース）
- `android/app/src/main/assets/dict/english.tsv`: `914,369 B`（継続同梱）
- 旧 Stage 1 アセット（`lexicon.ndict` / `bigram.bin` / `scorer.onnx` / `vocab.txt`）は `logs/assets_backup_v1/` へ退避済み。
- 取得は `bash scripts/android/fetch_assets.sh`（sha256 検証付き）で完結する。配布物が手元に無い場合は
  `bash scripts/android/pull_assets_from_device.sh` で端末のインストール済み APK から吸い出せる。

---

## 3. 検証結果と実測値

### 3.1 オフライン評価（`nayuta-v2` ワークスペース・Python/Rust `avx512bw`・CPU `threads=2`）

| 構成 | Hard 206 | Probe 48 | AJIMEE 200 (Clean-198) | Held-out 1,000 | E2E median / p95 | Stage 2 発火率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p6_tier3_mid_r018` (v2 単体) | 74.27% | 81.25% | 68.50% (68.18%) | 40.60% | 5.23 / 12.68 ms | 0.0% |
| `hybrid_nbest_phase_c` (8 経路全件) | **77.18%** | **87.50%** | 75.00% (74.75%) | **43.90%** (+55/-22) | 24.57 / 51.08 ms | 100.0% |
| `hybrid_gated` (4 経路ゲート) | 76.70% | **87.50%** | **76.00%** (**75.76%**) | 43.60% (+50/-20) | **15.21 / 36.99 ms** | 55.95% |

- （参考）統合前の v1 単体（`mode=raw`）は AJIMEE 200 で Stage 1 `65.50%` → Stage 1+2 `72.00%`（辞書整理後 `73.00%`）。
- 校正パラメータは `hard_dev + probe_dev`（125 文）のみを使い、`test` / `AJIMEE` / `Held-out` に対してリークなしで決定。

### 3.2 単体テスト・ビルド・実機（Galaxy S24 `SC-51E`）実測

- **Android 単体テスト**: `bash scripts/android/build.sh testDebugUnitTest` → **43 クラス・458 tests passed**（0 failures, 0 errors, 0 skipped）
- **Lint**: `bash scripts/android/build.sh lintDebug` → 通過（`converter/v2` の新規指摘 0 件）
- **Debug APK**: `android/app/build/outputs/apk/debug/app-debug.apk` → **275,156,655 bytes**（`ls -lh`: **263M**）
- **実機（Galaxy S24）初期化 & UI 回帰**:
  - `.nv2b` `mmap`: **10 ms**（初回変換全体は `surface_refiner.onnx` ロード込みで 2,238 ms）
  - `./scripts/nayuta/nayuta test tests/ui`: **18/18 passed**（フリック、文節変換、候補選択、確定、英字、Dvorak）
- **実機 AJIMEE-200 連続計測（`evaluation_items.json`）**:
  - 正解率: **148/200 (74.00%)**（`with_ctx 71.00%` / `no_ctx 77.00%`）
  - E2E レイテンシ: **median `30.0 ms`**・mean `39.4 ms`・p95 `120 ms`（min `2 ms` / max `175 ms`）
- **実機メモリ（`adb shell dumpsys meminfo com.nayuta.ime`）**:
  - 初期ロード直後（GC 後）: **TOTAL PSS 358,647 KB（350.2 MB）**（`Java Heap 28,364 KB`, `Native Heap 158,144 KB`, `.apk mmap 55,289 KB`, `Graphics 59,360 KB`）
  - AJIMEE-200 完走後: **TOTAL PSS 457,274 KB（446.6 MB）**（`Java Heap 25,828 KB`, `Native Heap 216,572 KB`, `.apk mmap 98,497 KB`, `Graphics 59,360 KB`）

---

## 4. 確認された課題と今後の改善計画

### 4.1 プリエディット外の確定済み文脈の扱い（最優先）

実機検証（例: `にほんごのへんかんせいど` vs `日本語の`＋`へんかんせいど`、`鉄道博物館の`＋`きしゃ`）から、現行実装には以下の 2 点のギャップがあることを確認した:

1. **Stage 1（`NativeV2Engine`）へ確定済み文脈が渡っていない**
   - `NayutaImeService.contextBeforeCursor()` は確定済み文脈を正しく抽出して `V2HybridConverter` へ渡しており、Stage 2（`SurfaceRefiner`）には届いている。
   - しかし `V2HybridConverter.kt` 側で Stage 1 に **`leftSemIds = null`, `leftIsFunc = null`, `seedSurface = null`, `seedParticle = null`** を固定渡ししているため、確定済みテキストをまたぐ場合に v2 の `ruri-v3` 意味ベクトルと `SparseCollocationTable` が効いていない（`鉄道博物館の` ＋ `きしゃ` が `記者` になる等、また実機 AJIMEE `with_ctx` が Python 版 75.0% より低い 71.0% になる主因）。
   - **改善案**: `.nv2b` バンドル内に既にある約 90.6 万表層・`sem_id`・機能語/助詞フラグを使い、Rust 側で `context` 末尾を最長一致分割して `leftSemIds` / `leftIsFunc` / `seedSurface` / `seedParticle` を自動構築して Stage 1 へ供給する。
2. **確定済み文脈があっても `CASCADE_MARGIN = 2000.0` で Stage 2 をスキップするケースがある**
   - Stage 1 が（確定済み文脈を知らないまま）`paths[0] - paths[1] >= 2000.0` を出すと Stage 2 も起動せず、Stage 1・2 ともに確定済みテキストを一切参照しない。
   - **改善案**: Stage 1 左文脈供給を入れたうえで、`context.isNotEmpty()` の場合はゲート閾値を緩める（あるいは文脈依存の同音候補がある場合に Stage 2 を確実に回す）。

### 4.2 長文・まとめ打ち時の Stage 1 ビーム多様性と JNI ペイロード改善

1. **同一接頭句下でのビーム多様性不足**
   - `にほんごのへんかんせいど` 一括変換では Stage 1 のビーム内で `[日本語|の|変換|制度]`（`-12219.5`）と `[日本語|の|変|完成度]`（`-16092.8`, 差 `3873.2`）が上位を占め、同じ `日本語` 分節の `変換精度` が上位パスに残らなかった。`max_paths` やビーム内の同音展開幅・再ランキング対象の見直し余地がある。
2. **JNI ペイロードへの弧表記直接同梱**
   - 現行 `jni.rs` の `pack_nbest` は各弧の `(start, end, word_cost)` のみを返し、`V2HybridConverter.alignPath()` が 64 候補プール上の DP で各文節表記を復元している。`pack_nbest` に弧ごとの表記文字列を直接含めれば DP 復元（および復元失敗時の 1 文節フォールバック）を完全になくせる。

### 4.3 リリース / CI・配布・アプリ体験の改善

1. **CI / リリース基盤の v2 対応（リリース前ブロッカー）**
   - `fetch_assets.sh` の v2 対応は**済み**。`nayuta-assets` に `v2-p6-tier3-mid-r018`
     として `nayuta_v2_p6.nv2b` / `boundary_katakana.onnx` を公開し、`fetch_assets.sh` が
     `NAYUTA_V2_TAG`（既定 `v2-p6-tier3-mid-r018`）から sha256 検証付きで取得するようにした。
     `.nv2b` があるビルドでは旧 v1 の `lexicon.ndict` / `bigram.bin` は取得しない
     （`NAYUTA_V3_ASSETS=1` で強制）。`.github/actions/setup-env/action.yml` は
     `fetch_assets.sh` を呼ぶだけなので追加変更は不要。残りは CI で
     `NAYUTA_V2_REQUIRED=1` を立てて取得失敗をエラーにするかの判断。
   - `V2HybridConverter.kt` のログ判定（`merged.firstOrNull() !== winner` ではなく `bestIdx > 0` が意図）を修正し、`assembleRelease` 通電・`android/app/build.gradle.kts` の `versionCode` / `versionName` 更新を行ってから `release.yml` を回す。
2. **APK 容量・背景メモリの軽量化（必要時）**
   - 現行 `app-debug.apk` は **263 MB**・背景 IME 常駐メモリは **~292〜389 MB** 帯。配布サイズや中〜低スペック端末での常駐負荷を下げたい場合、語彙数（360k → 150k〜200k）・次元（128d → 64d）・Mozc `top_k` のトリムや `SurfaceRefiner` 側の軽量化を検討できる。
3. **オンライン学習（`OnlineLearner`）と学習/エクスポータ側の Git 管理**
   - 現在はユーザー辞書自動登録（`shouldAutoLearnUserWord`）のみ有効で、`Converter.learn()` による確定履歴の重み学習は未接続。
   - Stage 1 Rust デコーダ本体（`crates/nayuta-decoder/`）は本ブランチに取り込み済みだが、`.nv2b` や `boundary_katakana.onnx` を生成する Python 学習・エクスポート側（`/home/ryouta/products/nayuta-v2`）はまだ `.git` 管理外のため、資産再生成の再現性を保つために別リポジトリ化または統合が望ましい。
