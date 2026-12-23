# CI/CD 運用ガイド

GitHub Actions で「PR のビルド検証」と「統合タグ `v*` での一斉リリース」を行う。
ローカルの `scripts/android/*` / `scripts/desktop/*` / `packaging/linux/*` と同じ手順を踏むので、
CI が緑ならローカルビルドもほぼ同じ結果になる。

Nayuta は Android / Linux / Windows が同居するモノレポだが、**配布物は 1 つの統合タグに集約する**。
`v*` タグを push すると 3 つの release 関連 workflow が並列に走り、同じ GitHub Release へ
それぞれの成果物をアップロードする。

## 構成

```
.github/
├── actions/setup-env/action.yml   共通環境構築: JDK21 → Android SDK → assets 取得 → (署名鍵の復号) → Gradle ビルド
└── workflows/
    ├── ci.yml                    Android CI: PR / master push（android/** の変更時のみ）
    ├── release.yml               Android Release: v* タグ push / 手動実行 → 署名済み APK
    ├── desktop-linux.yml         Linux: PR / master push / v* タグ → tar.gz + .deb
    └── desktop-windows.yml       Windows: PR / master push / v* タグ → インストーラ + zip
```

## トリガーと動作

| トリガー | workflow | 動作 |
|---|---|---|
| PR を開く / 更新 | `ci.yml` | `testDebugUnitTest assembleDebug lintDebug` を実行。APK を artifact `nayuta-debug-<sha>` として保存（14日保持）。debug 署名 |
| PR を開く / 更新 | `desktop-linux.yml` / `desktop-windows.yml` | Rust / C++ / Tauri のパスが変わったときだけ実行。テスト + `clippy -D warnings` + 配布物ビルド + 起動スモークテスト。artifact を 30 日保持 |
| `master` に push（PR マージ含む） | `ci.yml` / `desktop-linux.yml` / `desktop-windows.yml` | 上記の検証のみ。**リリースは作らない** |
| `v*` タグを push | `release.yml` + `desktop-linux.yml` + `desktop-windows.yml` | 3 つが並列に走り、同じタグの GitHub Release へ APK / tar.gz + `.deb` / インストーラ + zip を `--clobber` でアップロードする |
| Actions 画面から「Release」を手動実行 | `release.yml` | `ref`（ビルド対象 ref）と `tag`（作成するタグ名。省略時は `v<versionName>-pre` を自動採番）を指定できる |
| Actions 画面から「Linux」「Windows」を手動実行 | `desktop-*.yml` | 配布物を作って artifact に保存（タグ ref ならリリースにも添付） |

### なぜ `master` push で自動リリースしないのか

統合前は「master push で Android の pre-release を自動作成」していたが、次の理由でやめた。

- Desktop だけの変更でも承認待ちのリリースジョブが起動してしまう
- Android の APK だけが新しい統合リリースができ、Desktop 成果物が欠けた半端な配布物になる

そのため `release.yml` は `tags: ["v*"]` と `workflow_dispatch` だけで発火する。
`paths-ignore` によるドキュメント変更の除外は不要になった（タグ push が無ければ走らない）。

### パスフィルタの扱い

- `ci.yml` は `android/**` / `scripts/android/**` / `.github/actions/setup-env/**` /
  `.github/workflows/ci.yml` に絞る。Desktop だけの変更で Android のビルドを回さないため
- `desktop-linux.yml` / `desktop-windows.yml` は **`pull_request` にだけ `paths:` を置き、
  `push:` には置かない**。GitHub はタグ push にも `paths:` を適用するので、リリースタグの
  コミットが該当ファイルを触っていないとビルドもリリースも黙ってスキップされる

## リリースの中身

統合タグ 1 つに対して、次の成果物が並ぶ。

| プラットフォーム | 成果物 | 生成元 |
|---|---|---|
| Android | `nayuta-v<version>-release.apk` | `release.yml` |
| Linux | `nayuta-linux-x64.tar.gz`, `nayuta_<version>_amd64.deb`, `SHA256SUMS-linux.txt` | `desktop-linux.yml` |
| Windows | `NayutaSetup-x64.exe`, `nayuta-windows-x64.zip`, `SHA256SUMS-windows.txt` | `desktop-windows.yml` |

- タグ/名前: `v0.3.0-pre` なら「Nayuta 0.3.0-pre」。`-` を含むタグだけ pre-release 扱い
- **APK のファイル名は `scripts/android/fetch_assets.sh` が吸い上げる名前と一致**させている。
  変えるときは `fetch_assets.sh` の候補リストと同時に更新する
- **署名**: リリース用 keystore（PKCS12 / RSA 4096）で **v2 + v3 署名**する。署名直後に証明書の
  SHA-256 指紋を照合し、鍵の取り違えや debug 署名へのフォールバックを検出して失敗させる
- **Secret が未登録の場合、`release.yml` はビルド前に失敗する**（debug 署名の APK を配布しないため）
- **モデル・辞書（`assets/`）はリポジトリに含めない**。「自分を除く最新リリース」の APK から
  `fetch_assets.sh` で取得する（`self-tag` input で自身のタグを除外し、自己参照を回避）
- Desktop 側のアセットは `python3 scripts/desktop/fetch_assets.py --no-local-android` で揃える。
  辞書・モデルは `Mineral232323/nayuta-assets` の各タグから（sha256 は `scripts/android/fetch_assets.sh`
  と共通の固定値）、`english.tsv` / `vocab.txt` はベースリリース APK から抜き出す

### 並列アップロードの冪等性

3 つの workflow が同じタグへ同時に `gh release create` すると、片方が `already exists` で落ちる。
各ワークフローは「作成に失敗しても他ジョブが作ったリリースが見えれば成功として扱い、
`--clobber` でアップロードする」形にしてある。`release.yml` はさらに
`concurrency: { group: release, cancel-in-progress: false }` で直列化している（手動実行との競合対策）。

## 署名鍵（Secrets）

`release.yml` は次の2つの Secret を使う。どちらもリポジトリの Secrets に登録する。

| Secret | 内容 | 登録方法 |
|---|---|---|
| `NAYUTA_KEYSTORE_BASE64` | `.cache/nayuta-release.p12` を base64 化したもの | `base64 -w0 .cache/nayuta-release.p12` の出力を `gh secret set NAYUTA_KEYSTORE_BASE64` に渡す |
| `NAYUTA_STORE_PASSWORD` | キーストアのパスワード（PKCS12 なので鍵パスワードも兼ねる） | `gh secret set NAYUTA_STORE_PASSWORD`（対話入力） |

`setup-env` が Secret を `.cache/nayuta-release.p12` に復号し、`NAYUTA_*` 環境変数を
`$GITHUB_ENV` に書いて Gradle に渡す。`build.gradle.kts` は環境変数 > `keystore.properties` の順で読み、
どちらも無ければ debug 署名にフォールバックする（`release.yml` のガードで CI では未然に防いでいる）。

**`ci.yml`（PR 検証）は Secret を使わず debug 署名のまま。** fork からの PR に鍵を渡さないための意図的な分離。

ローカルでは `android/keystore.properties`（git 管理外）が同じ役割を果たす。書式は
`android/keystore.properties.example` を参照。

## 承認制（Environment）

`release.yml` の `release` ジョブは `environment: release` を指定している。 現在この Environment に
**Required reviewers は設定していない**ので、`v*` タグを push すると Android も承認なしで
そのままビルド・署名・アップロードまで走る（Desktop の 3 ワークフローと同じ挙動に揃えてある）。

| 設定 | 値 | 理由 |
|---|---|---|
| Required reviewers | なし | Android だけ毎回止まるのを避けるため |
| `can_admins_bypass` | `false` | 承認を戻したときに管理者でも飛ばせない |
| `prevent_self_review` | `false` | 承認を戻したときに自分の push を自分で承認できる |
| Deployment branches | 未設定 | 任意のブランチ/タグから実行可能 |

承認を戻したいときは `Settings → Environments → release` で Required reviewers に自分を足す
（API でも可）。

```bash
# 承認者を追加（id は `gh api users/<login> --jq .id` で取れる）
echo '{"reviewers":[{"type":"User","id":193243102}]}' \
  | gh api -X PUT repos/mineral232323/nayuta/environments/release --input -

# 承認者を外す
echo '{"reviewers":[]}' \
  | gh api -X PUT repos/mineral232323/nayuta/environments/release --input -
```

Required reviewers を外すと、**`v*` タグを push できる人は誰でも署名済み APK を作れる**。
Secrets はブランチ保護された `master` 上のワークフローからしか読めないが、タグを切れる権限は
そのままなので、リポジトリの権限管理は別途締めておくこと。

`ci.yml` / `desktop-*.yml` は Environment を使わない（Desktop のリリース添付は `GITHUB_TOKEN`
だけで完結し、署名鍵を必要としない）。

## バージョンの上げ方

バージョンは 5 箇所に散っている。**すべて同時に上げる**。

| ファイル | 箇所 |
|---|---|
| `Cargo.toml` | `[workspace.package] version` |
| `apps/nayuta-settings/Cargo.toml` | `[package] version` |
| `apps/nayuta-settings/tauri.conf.json` | `version` |
| `android/app/build.gradle.kts` | `versionName` / `versionCode` |
| `frontends/windows/installer/nayuta.iss` | `AppVersion` / `AppNumericVersion` の既定値（CI は `-D` で上書きする） |

手順:

1. 上記 5 箇所を上げる（例: `0.3.0` → `0.4.0`）
2. `master` にマージする（この時点ではリリースは作られない。CI の検証だけが走る）
3. 統合タグを push する

   ```bash
   git checkout master && git pull
   git tag -a v0.4.0-pre -m "Nayuta 0.4.0-pre"
   git push origin v0.4.0-pre
   ```

4. Actions の「Release」が承認待ちになるので承認する。Android / Linux / Windows の 3 つが
   同じ `v0.4.0-pre` のリリースへ成果物をアップロードする

> **番号を上げ忘れると配布物が届かない**
>
> `release.yml` は同じ `versionName` なら既存タグの APK を `--clobber` で差し替えるだけなので、
> 番号を上げないまま修正をマージしても、既にその版を入れている端末からは「最新です」に見える。
> 端末側は APK の SHA-256 でも比較する（[in-app-update.md](in-app-update.md) の 1.1 節）が、
> 一度その仕組みの入った版を入れていないと働かないため、**修正を配るときは必ず番号も上げる**。

## ローカル手順との対応

| CI のステップ | ローカルで同じことをするには |
|---|---|
| `actions/setup-java` (temurin 21) | `bash scripts/android/setup_jdk.sh` |
| `bash scripts/android/setup_sdk.sh` | 同じ（`.android-sdk/` に入る） |
| `fetch_assets.sh`（最新リリースから） | `bash scripts/android/fetch_assets.sh` |
| Gradle ビルド（PR 検証） | `bash scripts/android/build.sh testDebugUnitTest assembleDebug lintDebug` |
| Gradle ビルド（リリース） | `bash scripts/android/build.sh assembleRelease`（`android/keystore.properties` が必要） |
| Desktop のテスト / clippy | `cargo test --workspace` / `cargo clippy --workspace --all-targets -- -D warnings` |
| `scripts/desktop/fetch_assets.py` | `python3 scripts/desktop/fetch_assets.py`（CI は `--no-local-android`） |
| `packaging/linux/build-bundle.sh` | 同じ（`NAYUTA_VERSION` でタグ名を渡す） |
| `packaging/linux/build-deb.sh` | 同じ |
| Windows のインストーラ | `frontends/windows/scripts/build.ps1` + Inno Setup 6（`dist/NayutaSetup-x64.exe`） |

##ハマりどころ（すでに対処済み・再発防止のメモ）

- **composite action 内では `secrets` コンテキストを直接参照できない**
  （`Unrecognized named-value: 'secrets'`）→ 呼び出し元 workflow から input で渡す
  （`github-token` / `keystore-base64` / `store-password`）
- **composite action の step 間で環境変数は引き継がれない**（step ごとに別シェル）→
  復号した鍵のパスやパスワードは `$GITHUB_ENV` に書いて後続 step に渡す
- **`gh ... --jq` は `--arg` を解釈しない**（`unknown command "self"`）→ jq 側で変数を使わず、
  シェルの `grep -v -x -F "$SELF_TAG"` で除外する
- **配布 APK の名前を変えると `fetch_assets.sh` が壊れる** → 添付名（`-release.apk`）と
  `fetch_assets.sh` の候補リストは必ず同時に更新する。旧 `-debug.apk` は後方互換で残している
- **既存コードの lint エラーで `lintDebug` が abort する** → `build.gradle.kts` で
  `lint { abortOnError = false }`（レポートは出力される）
- **タグ push にも `paths:` フィルタが効く** → リリースを出す workflow の `push:` には
  `paths:` を書かない（`desktop-*.yml` のコメント参照）
- **クリーンチェックアウトには `android/app/src/main/assets` が無い** →
  `scripts/desktop/fetch_assets.py --no-local-android` でベースリリース APK から抜き出す
- **Linux のスモークテストは「何もインストールされていない状態」で通す必要がある** →
  `NAYUTA_*` を一切設定せず、bundle の相対レイアウト（`<exe>/../share/nayuta/assets`）だけで
  解決できることを確認している
- **`tar -tzf ... | grep -q` は `pipefail` 下で失敗する**（grep が早期終了して SIGPIPE）→
  一覧をファイルに落としてから `grep -qx` する
- actions v4 系は Node.js 20 非推奨の警告が出る（現状は動作する）。将来 v5 系へ移行を検討
- GitHub 側の障害で push が `remote: fatal error in commit_refs` で失敗することがある
  （2026-11-04〜05 のインシデントなど）。時間を置いて再試行で復旧する

## 手動でリリースをやり直したい場合

Actions 画面 → 「Release」→ "Run workflow" で `ref` と `tag` を指定して実行。
既存タグを指定した場合は `gh release upload --clobber` で同名 APK が上書きされる。

Desktop の成果物だけ作り直したい場合は「Linux」/「Windows」を `ref` = 対象タグで手動実行する
（同じタグのリリースへ `--clobber` で上書きされる）。
