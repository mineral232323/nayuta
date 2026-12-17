# macOS 実機検証 引き継ぎ (HANDOFF)

最終更新: 2026-12-17 / 対象: モノレポ `master` の macOS (InputMethodKit) 版

このドキュメントは **macOS (Apple Silicon) 実機を持っているエージェント** が、Nayuta Desktop の
macOS IMKit IME を実機で検証し、見つけた問題を修正して PR を出すための引き継ぎ資料です。

まず [Desktop の README](README.md)（全体像）・[ARCHITECTURE.md](ARCHITECTURE.md)（構成）・
[MACOS_PLAN.md](MACOS_PLAN.md)（実装計画と設計判断）・同梱
[`packaging/macos/README.md`](../../packaging/macos/README.md)（利用者向け手順）を読んでください。
本ドキュメントは **macOS 実機作業** に限定した手順・チェックリスト・既知リスクをまとめたものです。

---

## 1. 現在の状態 (作業開始時点)

| 項目 | 状態 |
| --- | --- |
| GitHub | `https://github.com/mineral232323/nayuta` (public、Android / Desktop / 学習の統合モノレポ) |
| ブランチ | `master` がデフォルト |
| macOS CI | `pull_request` / `master` push / `v*` タグで実行 (`.github/workflows/desktop-macos.yml`、`macos-latest` = arm64) |
| CI Artifact | `nayuta-macos-arm64`（`nayuta-macos-arm64.zip` + `SHA256SUMS-macos.txt`、30 日保持） |
| 署名 | **ad-hoc (`codesign -s -`) のみ**。Apple Developer 証明書・公証 (notarization) は無し |
| リリース | 統合タグ `v*` への Release 添付は **未だ無効**（`Publish GitHub Release` ステップが `if: false`） |
| 対応 CPU | **Apple Silicon (`arm64` / `aarch64-apple-darwin`) のみ**。Intel Mac は対象外 |
| 対応 OS | macOS 13 Ventura 以降（開発・CI は Sonoma / Sequoia 想定） |
| Swift フロントエンド | `NayutaCore`（77 単体テスト）＋ `NayutaIM`（IMKit コントローラ / 自前 `NSPanel` 候補ウィンドウ）まで実装済み |

> Linux ホスト上でも `cargo test` / `clippy` は通るが、**Swift の IMKit 実装は実際の
> アプリに読み込ませた検証が一切できていない**。CI はビルド・単体テスト・署名検証・
> ヘッドレス変換スモークテストまでしか見ていない。今回の作業の中心はここ。

---

## 2. 最初にやること (セットアップ)

### 2.1 成果物の取得

CI の Artifact から `nayuta-macos-arm64` を落とす（`v*` タグのリリースはまだ無い）。

```bash
# 例: gh でワークフロー成果物を取得する
gh run download --repo mineral232323/nayuta \
  --name nayuta-macos-arm64 --dir ~/Downloads/nayuta-macos-artifact
cd ~/Downloads/nayuta-macos-artifact
shasum -a 256 -c SHA256SUMS-macos.txt
unzip nayuta-macos-arm64.zip
bash nayuta-macos-arm64/install.sh
```

自分でビルドする場合:

```bash
git clone https://github.com/mineral232323/nayuta.git
cd nayuta
git log --oneline -3
python3 scripts/desktop/fetch_assets.py --no-local-android   # 辞書・モデルを assets/ へ

# ONNX Runtime は fetch_assets.py では取ってこない。CI と同じ NuGet から osx-arm64 版を抜くか、
# 手元の libonnxruntime.dylib を NAYUTA_ORT_LIB で渡す。無い場合は --skip-ort で
# ONNX Runtime 抜きのバンドルを作れる (engine は Degraded、変換は動くが精度が落ちる)。
curl -fsSL -o /tmp/ort.nupkg \
  "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.31.1/microsoft.ml.onnxruntime.1.31.1.nupkg"
unzip -o -j /tmp/ort.nupkg 'runtimes/osx-arm64/native/libonnxruntime.dylib' -d /tmp/ort
NAYUTA_ORT_LIB=/tmp/ort/libonnxruntime.dylib bash packaging/macos/build-bundle.sh

bash dist/nayuta-macos-arm64/install.sh
```

`build-bundle.sh` は macOS 専用（`codesign` / `ditto` / `uname -s` 検査）。バージョンは
`git describe --tags --abbrev=0` から取り、`NAYUTA_VERSION` で上書きできる。

### 2.2 ツールチェーン

| 必要なもの | 確認コマンド | 備考 |
| --- | --- | --- |
| Xcode Command Line Tools | `xcode-select -p` / `swift --version` | Swift 5.10 以上。`swift test` と `sips` / `iconutil` を使う |
| Rust (stable) | `cargo --version` | `rustup target add aarch64-apple-darwin`（ホストが arm64 なら既定で入っている） |
| Python 3 | `python3 --version` | `fetch_assets.py` と `onnx==1.23.2`（アセット軽量化）に必要 |
| `ditto` / `codesign` / `otool` / `nm` / `lipo` | — | macOS 標準 |

`build-bundle.sh` は **macOS でしか動かない**（`codesign` と `ditto` を前提にしている）。
Linux ホストではクロスコンパイル (`cargo build --target aarch64-apple-darwin`) までしか
できないので、バンドル生成以降は CI か実機に任せる。

### 2.3 インストール先

| モード | パス | sudo |
| --- | --- | --- |
| 既定 | `~/Library/Input Methods/Nayuta.app` | 不要 |
| `--system` | `/Library/Input Methods/Nayuta.app` | 必要 |
| `--prefix DIR` | `DIR/Nayuta.app` | 書けなければ sudo |

`install.sh` が行うこと: プロセス停止 (`killall -q Nayuta nayuta-daemon nayuta-settings`) →
`ditto` での差し替え → `xattr -dr com.apple.quarantine` → `TISRegisterInputSource` の
best-effort 呼び出し → 「システム設定」への追加手順の表示。

> ad-hoc 署名なので Gatekeeper は初回起動を止める。`xattr` の除去を飛ばすと
> 「開発元を確認できません」で IME が読み込まれない。手動なら
> `xattr -dr com.apple.quarantine "$HOME/Library/Input Methods/Nayuta.app"`。

バンドルレイアウト（[MACOS_PLAN.md](MACOS_PLAN.md) §2.3）:

```text
Nayuta.app/Contents/
├── Info.plist                            # @VERSION@ を build-bundle.sh が埋める
├── MacOS/
│   ├── Nayuta                            # Swift IMKit 本体 (libnayuta_client_ffi.a を静的リンク)
│   ├── nayuta-daemon                     # 同階層 → nayuta-client が current_exe().parent() で発見
│   ├── nayuta-cli                        # 実機診断用 (daemon-status / convert / config ...)
│   └── libonnxruntime.dylib              # 同階層 → nayuta-engine (bert/mod.rs) が自動発見
├── Helpers/Nayuta Settings.app/Contents/{Info.plist,MacOS/nayuta-settings,Resources}
└── Resources/
    ├── assets/{dict,model}/...           # <exe>/../Resources/assets で自動解決
    ├── ja.lproj/InfoPlist.strings        # 入力ソースの表示名
    └── menu_hiragana.pdf / menu_alphanumeric.pdf
```

`Contents/MacOS/` に `assets/` を置いてはいけない（`codesign --strict` が失敗する）。
辞書・モデルは必ず `Contents/Resources/assets` に置く。

> **実行ファイル名の対応**: SwiftPM の executable product は `NayutaIM`
> （`swift build --show-bin-path` が返すディレクトリに `NayutaIM` が出る）。バンドル内では
> `Info.plist` の `CFBundleExecutable = Nayuta` に合わせて `Contents/MacOS/Nayuta` へ
> **リネームして配置する**（`build-bundle.sh` の `SWIFT_EXECUTABLE` / `BUNDLE_EXECUTABLE`）。
> ここがずれると IMKit は入力ソースを見つけられず、エラーも出さずに起動しない。

---

## 3. 有効化

1. **システム設定 → キーボード → テキスト入力「入力ソース」→ 編集…**
2. 左下の **`+`** → **日本語** → **Nayuta** を追加
3. メニューバーの入力メニュー（あ / A）で **Nayuta** を選ぶ

一覧に出ない場合の切り分け:

```bash
ls -d "$HOME/Library/Input Methods/Nayuta.app"          # 配置されているか
codesign --verify --deep --strict --verbose=2 "$HOME/Library/Input Methods/Nayuta.app"
xattr -l "$HOME/Library/Input Methods/Nayuta.app"       # com.apple.quarantine が残っていないか
swift -e 'import Carbon; import Foundation; TISRegisterInputSource(URL(fileURLWithPath: NSHomeDirectory() + "/Library/Input Methods/Nayuta.app") as CFURL)'
```

それでも出なければ **一度ログアウト → 再ログイン**（入力ソース DB のキャッシュ）。
`~/Library/Caches/com.apple.IntlDataCache*` を消す方法もあるが、まずは再ログインで足りる。

---

## 4. デーモン単体の動作確認 (IME より先にこれ)

IME のデバッグは難しいので、まずデーモン/CLI が単体で動くことを確認します。

```bash
APP="$HOME/Library/Input Methods/Nayuta.app"
CLI="$APP/Contents/MacOS/nayuta-cli"

# 起動中のデーモンの状態（engine: ready / scorer: true が正常）
"$CLI" daemon-status

# 変換そのもの（デーモンを介さずエンジンを直接叩く）
"$CLI" convert --text きょうはいいてんき
"$CLI" convert --text きょうはいいてんき --json
"$CLI" segments --text とうきょうにいく
"$CLI" config path
"$CLI" config show
```

- `engine: degraded` → `Contents/MacOS/libonnxruntime.dylib` が見つかっていない。バンドルに
  入っているか、`otool -L` で依存が壊れていないかを確認。
- デーモンが居ない → `nayuta-client` が同階層の `nayuta-daemon` を自動起動する。起動しない
  場合は `NAYUTA_LOG=debug "$APP/Contents/MacOS/nayuta-daemon"` を手で動かして stderr を見る。
- ソケットは既定で `$TMPDIR/nayuta-<uid>/daemon.sock`。パスが `sun_path` 上限（104 bytes）を
  超える環境では `/tmp/nayuta-<uid>/daemon.sock` にフォールバックする
  （`crates/nayuta-proto/src/endpoint.rs`）。`NAYUTA_SOCKET_PATH` で上書き可能。

---

## 5. 実機検証チェックリスト

各項目について **期待動作 / 実際の動作 / 再現手順** を記録してください。失敗したら
`docs/desktop/HANDOFF_MACOS_FINDINGS.md`（新規作成・現状は未作成）に追記し、修正後に PR を出します。

### 5.1 登録・表示

- [ ] 入力ソース一覧に **Nayuta** が出る（`日本語` 配下、表示名は `ja.lproj/InfoPlist.strings`）
- [ ] メニューバーの入力メニューに「あ / A」アイコン（`menu_hiragana.pdf` / `menu_alphanumeric.pdf`）が出る
- [ ] メニューから「ひらがな / 英数」を切り替えると、アイコンと実挙動が一致する
- [ ] `install.sh` を 2 回続けて実行しても壊れない（更新インストールで再追加・再ログイン不要）
- [ ] `--system` で `/Library/Input Methods` に入れても同じように動く
- [ ] `uninstall.sh` でアイコン・プロセスが消え、ユーザーデータは残る

```bash
plutil -p "$APP/Contents/Info.plist" | grep -E 'CFBundleIdentifier|InputMethod'
# dev.nayuta.inputmethod.Nayuta / dev.nayuta.inputmethod.Nayuta_Connection が見えること
```

### 5.2 基本入力・変換

- [ ] ローマ字入力でひらがなプリエディットが出る
- [ ] ライブ変換が有効なとき、入力が止まると自動で漢字候補に変わる
- [ ] `Space` で文節変換、`Enter` で確定
- [ ] 候補パネルが `1`〜`9` で選べる / マウスクリックで選べる（フォーカスを奪わない）
- [ ] `Shift+←→` で文節を伸縮できる
- [ ] `Tab` で曖昧語へジャンプする（`ambiguous_focus`）
- [ ] `Esc` でプリエディットが消え、**marked text が残らない**（最重要。残ると以降の入力が壊れる）
- [ ] `Backspace` でローマ字プレフィックスを再吸収する（`たいpk` → BS → `ingu`）
- [ ] 未確定状態でアプリを切り替えてもプリエディットが宙に浮かない
- [ ] 候補ウィンドウが空になったとき、確実に `setMarkedText("")` で閉じる

### 5.3 キー・モード切替

モード切替キーは `nayuta-proto` の `keymap`（`Keymap::default()`）が決めます。Swift 側は
`NSEvent` → `NayutaKeyEvent` の正規化だけを行います（`frontends/macos/Sources/NayutaCore/KeyTranslator.swift`）。

| キー | 期待 |
| --- | --- |
| `かな` (`kVK_JIS_Kana` 0x68) | 日本語 ON (`NAYUTA_KEY_KANA` → `Action::ToHiragana`) |
| `英数` (`kVK_JIS_Eisu` 0x66) | 日本語 OFF (`NAYUTA_KEY_EISU` → `Action::ToAlphanumeric`) |
| `Option` + `` ` `` | 日本語 ON/OFF トグル（US 配列） |
| `Ctrl+Space` | **既定では未割当**（アプリのショートカットを奪わない） |
| `Space` / `Enter` / `Esc` | 変換 / 確定 / 取り消し |
| `↑` `↓` / `1`–`9` / クリック | 候補選択 |
| `Cmd+C` / `Cmd+V` / `Cmd+Space` 等 | **必ず素通り**（`has_command()`） |

- [ ] JIS キーボードで `英数` / `かな` が方向つきで効く（トグルではない）
- [ ] US キーボードで `Option` + `` ` `` が効く
- [ ] 変換途中に `英数` を押すと、未確定文字が **消えずに確定** されてから英数に切り替わる
- [ ] `Shift+Tab` が `NAYUTA_KEY_TAB` + `shift` に正規化される
- [ ] JIS の `¥` / `_` が印字文字として出る（`kVK_JIS_Yen` 0x5D / `kVK_JIS_Underscore` 0x5E）
- [ ] `Cmd` 系ショートカットを一切奪わない（`Cmd+C`、`Cmd+Z`、`Cmd+Space` の Spotlight 等）
- [ ] 矢印キーに付く `.numericPad` / `.function` フラグで誤判定しない
- [ ] `Ctrl` / `Option` 併用時に Option 特殊文字（`Option+`` ` `` → `\``）が混ざらない

### 5.4 アプリ別互換性（最重要）

それぞれで「あ」入力 → `Space` 変換 → `Enter` 確定 ができるか:

- [ ] **ネイティブ Cocoa**: TextEdit, メモ, Safari, Finder のリネーム, Spotlight 検索欄, Xcode
- [ ] **Chromium / Electron**: Chrome, VS Code, Slack, Discord
      （`selectedRange` が `NSNotFound` を返す・`insertText` の replacementRange 挙動が違う）
- [ ] **ターミナル**: Terminal.app, iTerm2, Ghostty / Alacritty
      （インラインプリエディットと候補パネルのキャレット座標）
- [ ] **セキュア入力**: パスワード欄で前後文脈を読まず（`IsSecureEventInputEnabled()`）、
      プリエディットを出さず直接入力になる
- [ ] **Electron の入力欄**で候補ウィンドウがキャレット直下に出る（左上に出ない）
- [ ] 長文を連続入力しても span のシフト漏れ・クラッシュが無い

### 5.5 UI / 描画

- [ ] 候補パネルが **キャレット直下**に出る（`attributes(forCharacterIndex:lineHeightRectangle:)`）
- [ ] 画面下端でキャレットがあるとき、候補が **上にフリップ**する（`CandidateLayout.swift`）
- [ ] 左右端でパネルが `visibleFrame` 内にクランプされる
- [ ] マルチディスプレイ（Retina / 非 Retina 混在）で位置がずれない
- [ ] ライトモード / ダークモードで候補パネルの文字・背景が見やすい（`NSVisualEffectView`）
- [ ] プリエディットの下線 3 種（通常 / 選択文節 / 曖昧文節）が見分けられる
- [ ] 絵文字・サロゲートペア・日本語混在で **UTF-16 オフセット**がずれない（`PreeditModel.swift`）

### 5.6 フォーカス・セッション

- [ ] アプリ切替でプリエディットが破棄/確定され、`nayuta_session_focus_out` が呼ばれる
- [ ] 同じアプリ内で別の入力欄へフォーカス移動しても壊れない
- [ ] デーモン未起動状態でタイピング → 素通りし、起動後に自動で復帰する（2 秒クールダウン）
- [ ] デーモンを `kill` しても IME・アプリがハングしない
- [ ] ライブ変換タイマーが暴走しない（`activateServer` / `deactivateServer` で確実に invalidate）
- [ ] マウスクリックなどで `commitComposition(_:)` が来たとき、未確定文字が確定されてから
      セッションがリセットされる

### 5.7 設定アプリ・除外アプリ

- [ ] 入力メニューの「Nayuta 設定…」で `Nayuta Settings.app` が起動する
- [ ] 設定変更 → 保存 → IME 再起動で保持される
- [ ] ユーザー辞書の追加・削除が変換に反映される
- [ ] キー割り当て変更がメニューバー・キー入力の両方に反映される（60 秒キャッシュを待つ）
- [ ] 「除外アプリ」に `Terminal.app` を追加 → そのアプリでは一切キーを奪わない
- [ ] 設定ウィンドウを閉じたら `nayuta-settings` プロセスが終了する（常駐禁止）

---

## 6. デバッグ手法

### 6.1 ログ

- **IME 本体**: `~/Library/Logs/Nayuta/imkit.log` と OSLog
  (`subsystem: dev.nayuta.inputmethod.Nayuta`, `category: imkit`)。既定レベルは `info`
  （起動・モード切替・デーモン接続失敗のみ。打鍵内容は残さない）。
  `NAYUTA_MACOS_LOG=debug` か、`~/Library/Application Support/nayuta/debug_imkit` ファイルの
  存在でキーコード・矩形座標まで出る。
- **デーモン**: `NAYUTA_LOG=debug`（または `RUST_LOG`）を設定して
  `Contents/MacOS/nayuta-daemon` をコンソールから起動すると stderr に出る。
  バンドル内のデーモンは IME から起動されるので、環境変数を渡すときは一度手動で起動して
  同じソケットを使わせる。

```bash
# 詳細ログを有効にする（GUI プロセスの IMKit へは環境変数が届かないのでファイルフラグを使う）
touch ~/Library/Application\ Support/nayuta/debug_imkit

tail -f ~/Library/Logs/Nayuta/imkit.log
log stream --predicate 'subsystem == "dev.nayuta.inputmethod.Nayuta"' --level debug
# プロセス名で絞る（サブシステム predicate より確実）
log stream --predicate 'process == "Nayuta"' --level debug

# IME を読み直させる（差し替え・設定変更の後は必ずこれ）
killall Nayuta

# デーモンを手でデバッグ起動する（既定ソケットを IME と共有させるため、まず自動起動分を止める）
killall nayuta-daemon
NAYUTA_LOG=debug "$HOME/Library/Input Methods/Nayuta.app/Contents/MacOS/nayuta-daemon"
```

`debug_imkit` を消せば `info` に戻る（`rm ~/Library/Application\ Support/nayuta/debug_imkit`）。
`imkit.log` は追記のみでローテートしないため、調査が長引いたら `: >` で空にしてから取る。

### 6.2 使えるツール

| ツール | 用途 |
| --- | --- |
| Console.app / `log stream` | OSLog のリアルタイム表示 |
| `sample Nayuta 3 -file /tmp/nayuta.sample` | IME が固まったときのスタック採取 |
| `spindump` / `Activity Monitor` のサンプル | UI スレッドのブロック調査 |
| `fs_usage \| grep nayuta` | 辞書・モデルの読み込み先の確認 |
| `lsof -p <pid> \| grep -E 'dylib\|ndict\|onnx'` | 実際に開いているバンドル内ファイルの確認 |
| `otool -L <binary>` | 動的リンク先（Homebrew 混入の有無） |
| `codesign -dv --verbose=4 <app>` | 署名の状態 |
| `plutil -p Info.plist` | IMKit のキー確認 |

`Nayuta.app` が読み込まれているかは、`ps aux | grep Nayuta` に加えて
「システム設定 → キーボード → 入力ソース」で Nayuta を選んだ状態で
`log stream --predicate 'process == "Nayuta"'` を見るのが確実です。
**プロセスが居ない → 登録/検疫の問題**、**居るが入力できない → デーモン接続かキー処理の問題**、
と切り分けます。

---

## 7. 既知のリスク / 予想される不具合

優先度順。修正 PR を出すときは 1 トピック 1 PR を推奨。

1. **ad-hoc 署名 + 公証なし**。配布形態は暫定。ブラウザ経由の zip は検疫属性が付くため、
   `install.sh` の `xattr` 除去が効いていないと IME が読み込まれない。Developer ID 署名と
   notarization への移行は実機検証後に判断する。
2. **`TISRegisterInputSource` が効かない環境**。Swift ワンライナーが失敗する場合
   （CLT 未導入など）はログアウト/再ログインが必要。`install.sh` は best-effort なので
   失敗しても続行する。
3. **Chromium / Electron の `selectedRange` 差異**。`NSNotFound` を返すアプリでは前後文脈が
   取れない。取れないことを前提にフォールバックしているか（`SurroundingContext.swift`）を実機で確認。
4. **`setMarkedText` の selectionRange は UTF-16 単位**。Rust 側は Unicode スカラー単位なので、
   絵文字を含む文字列でカーソルがずれる可能性。`PreeditModel` の単体テストは通っているが、
   実機の IME クライアント実装差は未検証。
5. **候補パネルの座標系**。macOS は左下原点・Y 上向き。`visibleFrame` とキャレット矩形の
   組み合わせでマルチディスプレイ・画面回転時にずれる可能性。
   `attributes(forCharacterIndex:lineHeightRectangle:)` がボーダーレスの
   `NSPanel` を返すアプリでは、キャレット位置が左上 (0,0) 付近になりパネルが画面左上へ飛ぶ。
   **Electron (VS Code / Slack / Discord) と Terminal.app / iTerm2 で必ず再現確認**し、
   取れない場合はマウス座標・選択範囲・`NSStatusBar` 位置への段階フォールバックを効かせる
   （§5.4 のチェック項目に対応）。
6. **`$TMPDIR` の UDS パス長**。`sun_path` は 104 bytes 上限。フォールバック
   (`/tmp/nayuta-<uid>/daemon.sock`) が実際に発動する環境があるか要確認。
7. **ライブ変換タイマー**。`RunLoop.main` の `.common` モードでワンショット。スクロール中などに
   発火してちらつかないか。
8. **`Nayuta Settings.app` の Tauri 起動**。`Helpers/` 配下という非標準の場所からの起動で、
   WKWebView のサンドボックスやリソース解決が問題ないか。`apps/nayuta-settings` は
   `workspace.exclude` なので `--manifest-path` 指定が必須（`build-bundle.sh` は対応済み）。
9. **アセットサイズ**。zip は約 100 MB 超（辞書・モデル・ONNX Runtime 込み）。CI の
   Artifact 上限には収まるが、ダウンロード時間は長い。
10. **`nayuta-cli` に `shutdown` サブコマンドが無い**。CI のスモークテストは `shutdown` を
    試して失敗したら SIGTERM に落としている。終了用のサブコマンドを足すかは要検討
    （`nayuta-client` に `shutdown()` は既にある）。
11. **TCC（アクセシビリティ / 入力監視）は本来不要**。IMKit の `IMKInputController`
    コールバックだけで完結する設計なので、システム設定に「アクセシビリティ」許可の項目は
    出ないはず。実機で許可ダイアログが出たら、グローバルキー監視や `AXUIElement` に
    手を出しているサイン（設計逸脱）なので、実装を疑う。将来 `NSEvent` のグローバル
    モニタを足す場合だけ `CGPreflightListenEventAccess()` と Info.plist の用途文言が要る。

---

## 8. 修正して PR を出すときの手順

1. `master` から作業ブランチを切る:
   ```bash
   git checkout master && git pull
   git checkout -b fix/macos-<topic>
   ```
2. 修正 + ローカル検証（macOS 実機で）:
   ```bash
   cargo test --workspace --exclude nayuta-ibus --exclude nayuta-tsf
   cargo clippy --workspace --exclude nayuta-ibus --exclude nayuta-tsf --all-targets -- -D warnings
   cargo build --release --target aarch64-apple-darwin -p nayuta-client-ffi
   swift test --package-path frontends/macos \
     -Xlinker -L"$PWD/target/aarch64-apple-darwin/release" -Xlinker -lnayuta_client_ffi
   bash packaging/macos/build-bundle.sh
   ```
3. 実機で再検証（該当チェックリスト項目を再実行）。
4. `docs/desktop/HANDOFF_MACOS_FINDINGS.md`（新規作成）に「症状 / 原因 / 修正 / 検証結果」を記録。
5. PR 作成（`.github/workflows/desktop-macos.yml` が自動で走る。`macos-latest` で
   test / clippy / Swift 単体テスト / アセット取得 / バンドル生成 / 署名検証 / `otool -L` 検査 /
   環境変数ゼロのスモークテスト / Artifact 生成）:
   ```bash
   gh pr create --title "fix(macos): <topic>" --body "<症状・原因・修正・検証>"
   ```
6. CI グリーン + 実機 OK を確認してマージ（squash）。

### 8.1 実機検証完了後のリリース統合（残タスク）

1. `.github/workflows/desktop-macos.yml` の `Publish GitHub Release` ステップの `if: false` を
   `if: startsWith(github.ref, 'refs/tags/v')` に変えて有効化する（コメントに
   「実機テスト完了後に有効化する」と書いてある箇所）。
2. `crates/nayuta-updater` に macOS アセット名
   (`nayuta-macos-arm64.zip` / `SHA256SUMS-macos.txt`) を追加する。
3. [docs/desktop/README.md](README.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、
   [docs/ci-cd.md](../ci-cd.md)、[AGENTS.md](../../AGENTS.md) の配布物一覧を更新する
   （現在 macOS は「準備中 / 未配布」）。
4. バージョンは 5 箇所同時に上げる（`AGENTS.md` の「モノレポ統合後のルール」）。
   さらに `frontends/macos/Info.plist.in` の `@VERSION@` は `build-bundle.sh` が埋めるので、
   テンプレートに固定値を書かないこと。

### ブランチ運用

- `delete_branch_on_merge = true` なのでマージ後のリモートブランチ削除は自動。
- コミットメッセージは Conventional Commits (`fix(macos): ...`, `feat(macos): ...`)。

---

## 9. コードマップ (macOS 関連)

| パス | 役割 |
| --- | --- |
| `frontends/macos/Package.swift` | SwiftPM 定義 (`CNayutaClient`, `NayutaCore`, `NayutaIM`, `NayutaCoreTests`)。`.macOS(.v13)` |
| `frontends/macos/Info.plist.in` | IMKit バンドル定義テンプレート（`@VERSION@` を置換） |
| `frontends/macos/Resources/ja.lproj/InfoPlist.strings` | 入力ソースの表示名 |
| `frontends/macos/Resources/menu_hiragana.pdf` / `menu_alphanumeric.pdf` | メニューバー用テンプレートアイコン |
| `frontends/macos/Sources/CNayutaClient` | `crates/nayuta-client-ffi/include/nayuta_client.h` のブリッジ |
| `frontends/macos/Sources/NayutaCore/KeyTranslator.swift` | `keyCode` + modifiers → `NayutaKeyEvent`（テスト対象） |
| `frontends/macos/Sources/NayutaCore/PreeditModel.swift` | span 構築 + Rust 文字オフセット → UTF-16 `NSRange`（テスト対象） |
| `frontends/macos/Sources/NayutaCore/CandidateLayout.swift` | キャレット矩形 + `visibleFrame` → パネル座標・上フリップ（テスト対象） |
| `frontends/macos/Sources/NayutaIM/main.swift` | `NSApplication` + `IMKServer` 初期化 |
| `frontends/macos/Sources/NayutaIM/DaemonConnection.swift` | 共有 `NayutaClient`・2 秒クールダウン再接続・Keymap キャッシュ |
| `frontends/macos/Sources/NayutaIM/NayutaInputController.swift` | `IMKInputController` サブクラス（入力・モード・タイマー・メニュー） |
| `frontends/macos/Sources/NayutaIM/SurroundingContext.swift` | 前後文脈取得 + `IsSecureEventInputEnabled()` ガード |
| `frontends/macos/Sources/NayutaIM/CandidatePanel.swift` | 非アクティブ `NSPanel` の候補ウィンドウ |
| `frontends/macos/Sources/NayutaIM/Logger.swift` | OSLog + `~/Library/Logs/Nayuta/imkit.log` |
| `packaging/macos/build-bundle.sh` | `Nayuta.app` + `Nayuta Settings.app` の組み立て・署名・zip 化 |
| `packaging/macos/install.sh` / `uninstall.sh` | 配置・検疫除去・入力ソース登録 / 削除 |
| `packaging/macos/README.md` | zip に同梱する利用者向け手順（日本語） |
| `.github/workflows/desktop-macos.yml` | macOS CI（test / clippy / swift test / スモーク / Artifact） |
| `crates/nayuta-client-ffi/src/lib.rs` | `NAYUTA_KEY_KANA` を含む C ABI |
| `crates/nayuta-engine/src/assets.rs` | `#[cfg(target_os = "macos")]` の `../Resources/assets` 探索 |
| `crates/nayuta-engine/src/bert/mod.rs` | `libonnxruntime.dylib` の探索（`ORT_DYLIB_PATH` → exe 隣） |
| `crates/nayuta-proto/src/endpoint.rs` | `$TMPDIR/nayuta-<uid>/daemon.sock` とパス長フォールバック |

### 固定 ID (リリース後は変更禁止)

```text
CFBundleIdentifier            dev.nayuta.inputmethod.Nayuta
InputMethodConnectionName     dev.nayuta.inputmethod.Nayuta_Connection
設定アプリ                     dev.nayuta.settings
日本語モード                   dev.nayuta.inputmethod.Nayuta.Japanese  (TISIntendedLanguage = ja)
英数モード                     dev.nayuta.inputmethod.Nayuta.Roman     (TISIntendedLanguage = en)
```

> `InputMethodServerControllerClass` は `NayutaInputController`。Swift のモジュール名
> プレフィックスでクラス解決に失敗しないよう、`@objc(NayutaInputController)` で
> Objective-C ランタイム名を固定している。変えると IME が起動しなくなる。

---

## 10. 制約・方針 (必ず守る)

- **回答は日本語で簡潔に**。
- **`sudo` / 管理者権限の操作を勝手に実行しない**。`--system` インストールや
  `rm -rf /Library/Input Methods/...` はユーザーに提示する。
- **`android/` は Android IME 本体（変換コアの参照実装）**。Desktop 側の移植で挙動を変えるときは
  両方を直し、[ENGINE_SPEC.md](ENGINE_SPEC.md) のパリティを保つ。
- **`packaging/macos/build-bundle.sh` は署名順序を変えない**。`--deep` の一発署名に戻すと
  ネストした `.app` / `.dylib` で検証が壊れる。内側 (dylib → 実行ファイル → ヘルパー →
  バンドル) から順に署名する。
- **`assets/` を `Contents/MacOS/` に置かない**（`codesign --strict` が失敗する）。
- `apps/nayuta-settings` は **常駐禁止 (ウィンドウを閉じたら完全終了)** かつ
  **Vanilla HTML/CSS/JS (Node / bundler 不要)** を維持。
- バンドルは Apple Silicon 専用。Intel 対応はしない（`lipo -info` で `arm64` のみであることを
  CI が検査している）。
- 変更後は必ず `cargo test --workspace --exclude nayuta-ibus --exclude nayuta-tsf` +
  `cargo clippy --workspace --exclude nayuta-ibus --exclude nayuta-tsf --all-targets -- -D warnings` +
  `swift test --package-path frontends/macos` を通す。
- 実機で見つけた問題は `docs/desktop/HANDOFF_MACOS_FINDINGS.md` に追記してから修正する
  (再現手順と期待/実際を残す)。

---

## 11. 完了条件 (Definition of Done)

- [ ] §4 のデーモン/CLI 確認がすべて通る (`engine: ready` / `scorer: true`、環境変数ゼロ)
- [ ] §5 のチェックリストがすべて「OK」または「理由付きで N/A」
- [ ] 見つかった不具合が修正済み・PR マージ済み (または別 Issue 化して記録)
- [ ] `docs/desktop/HANDOFF_MACOS_FINDINGS.md` に検証結果と修正内容がまとまっている
- [ ] `master` の macOS CI がグリーン
- [ ] (任意) 統合タグ `v*` のリリース添付を有効化し、`nayuta-macos-arm64.zip` を配布
