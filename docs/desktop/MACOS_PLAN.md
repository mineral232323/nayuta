# macOS 版（InputMethodKit）実装・検証計画

対象: モノレポ `master`（Apple Silicon `arm64`）

本ドキュメントは、Linux 開発環境と GitHub Actions (`macos-latest`) を使って Nayuta Desktop の macOS 版（`InputMethodKit`）を実装・自動検証し、完成度を高めた状態で実機テストへ持ち込むための具体的な設計・作業計画を定義する。

既存の全体設計は [ARCHITECTURE.md](ARCHITECTURE.md)、IPC / C ABI 契約は [PROTOCOL.md](PROTOCOL.md)、先行する実機検証フローは [HANDOFF_WINDOWS.md](HANDOFF_WINDOWS.md) を参照。

---

## 1. 前提と決定事項

| 項目 | 決定内容 |
| --- | --- |
| **ターゲット CPU / OS** | **Apple Silicon (`arm64` / `aarch64-apple-darwin`) 単体**。Deployment Target は `macOS 13.0`（Sonoma / Sequoia 以降を主対象） |
| **フロントエンド技術** | Swift 5.10+ (`AppKit` + `InputMethodKit` + `Carbon.HIToolbox`) + `nayuta-client-ffi` (`libnayuta_client_ffi.a`) 静的リンク |
| **ビルドシステム** | `.xcodeproj` 不使用。**SwiftPM (`Package.swift`) + `packaging/macos/build-bundle.sh`** で完結させる |
| **候補ウィンドウ** | 標準 `IMKCandidates` は使わず、**自前の非アクティブ `NSPanel`** で描画（位置ずれ・注釈崩れ回避） |
| **署名・配布形態** | Apple Developer 証明書なしの **ad-hoc 署名 (`codesign -s -`)** + **`nayuta-macos-arm64.zip`**（`Nayuta.app` / `install.sh` / `uninstall.sh` 同梱） |
| **インストール先** | 既定はユーザー領域 **`~/Library/Input Methods/Nayuta.app`**（`sudo` 不要）。`install.sh --system` で `/Library/Input Methods/` にも対応 |
| **CI / リリース連動** | `.github/workflows/desktop-macos.yml` で PR / `master` push 時にテスト・ビルド・Artifact 出力を実行。`v*` タグでは GitHub Release へ `nayuta-macos-arm64.zip` / `SHA256SUMS-macos.txt` を自動添付する（実機検証完了後に有効化済み） |

---

## 2. アーキテクチャとファイル構成

### 2.1 プロセス・通信構成

```text
┌──────────────────────────────────────────┐
│ Nayuta.app (Swift / InputMethodKit)      │
│  ├─ NayutaInputController                │
│  ├─ CandidatePanel (NSPanel)             │
│  └─ NayutaCore (KeyTranslator / Layout)  │
│         │ C ABI (static link)            │
│         ▼                                │
│  libnayuta_client_ffi.a (nayuta-client)  │
└─────────┼────────────────────────────────┘
          │ Unix Domain Socket ($TMPDIR/nayuta-<uid>/daemon.sock)
          │ [u32 LE len][postcard frame] (PROTOCOL_VERSION = 3)
          ▼
┌──────────────────────────────────────────┐
│ nayuta-daemon (Contents/MacOS/ 同階層)    │
│  ├─ nayuta-session (ローマ字・文節・学習) │
│  └─ nayuta-engine  (Resources/assets +   │
│                     libonnxruntime.dylib)│
└──────────────────────────────────────────┘
```

- **App Sandbox は無効**とする（UDS 接続および `nayuta-client` からの `nayuta-daemon` 自動起動を許可するため。サードパーティ製 macOS IME の標準構成）。
- 変換状態・ローマ字テーブル・文節状態機械・ライブ変換判定はすべて `nayuta-daemon` 側が持ち、Swift 側はキーイベント正規化と `NayutaUiUpdate` の描画のみを担う（Dumb Frontend 原則）。

### 2.2 追加・変更ファイルマップ

#### 既存ファイルの変更（Phase 1）
| パス | 変更内容 |
| --- | --- |
| `crates/nayuta-engine/src/assets.rs` | `#[cfg(target_os = "macos")]` で `<exe_dir>/../Resources/assets` を探索候補に追加 |
| `crates/nayuta-client/src/lib.rs` | `daemon_search_dirs()` に macOS の `~/Library/Input Methods/Nayuta.app/Contents/MacOS` と `/Library/Input Methods/Nayuta.app/Contents/MacOS` を追加 |
| `crates/nayuta-proto/src/endpoint.rs` | macOS の `$TMPDIR` ソケットパスが UDS `sun_path` 上限（104 bytes）を超える場合に `/tmp/nayuta-<uid>/daemon.sock` へフォールバックする長さガードを追加 |
| `crates/nayuta-client-ffi/src/lib.rs` | `NayutaKeyCode::NayutaKeyKana` (`NAYUTA_KEY_KANA`) を追加し、`nayuta_keymap_resolve` で `KeyName::Kana`（`Action::ToHiragana`）へ解決 |
| `crates/nayuta-client-ffi/include/nayuta_client.h` | `cbindgen` による再生成（`NAYUTA_KEY_KANA` 反映） |

#### 新規作成ファイル（Phase 2〜5）
```text
frontends/macos/
├── Package.swift                          # SwiftPM 定義 (CNayutaClient, NayutaCore, NayutaIM, NayutaCoreTests)
├── Info.plist.in                          # IMKit バンドル定義テンプレート (@VERSION@ 置換)
├── Resources/
│   ├── ja.lproj/InfoPlist.strings         # 入力ソース表示名（「Nayuta」「ひらがな」「英数」）
│   ├── menu_hiragana.pdf                  # メニューバー用テンプレートアイコン（あ）
│   └── menu_alphanumeric.pdf              # メニューバー用テンプレートアイコン（A）
├── Sources/
│   ├── CNayutaClient/
│   │   ├── include/module.modulemap       # crates/nayuta-client-ffi/include/nayuta_client.h を公開
│   │   └── shim.c                         # SwiftPM C ターゲット認識用の空 TU
│   ├── NayutaCore/                        # IMKit 非依存の純粋ロジック（swift test 対象）
│   │   ├── KeyTranslator.swift            # macOS keyCode + modifiers → NayutaKeyEvent 変換
│   │   ├── PreeditModel.swift             # Span 構築 + Rust 文字オフセット → UTF-16 NSRange 計算
│   │   ├── CandidateLayout.swift          # キャレット矩形 + 画面 visibleFrame → パネル座標・上フリップ計算
│   │   └── ContextSlice.swift             # UTF-16 カーソル位置からの前後文脈スライス（テスト対象）
│   └── NayutaIM/                          # AppKit / InputMethodKit 本体
│       ├── main.swift                     # NSApplication + IMKServer 初期化エントリ
│       ├── DaemonConnection.swift         # NayutaClient 共有接続・2秒クールダウン再接続・Keymap キャッシュ
│       ├── NayutaInputController.swift    # IMKInputController サブクラス（入力・モード・タイマー・メニュー）
│       ├── SurroundingContext.swift       # IMKTextInput 前後文脈取得 + セキュア入力ガード
│       ├── CandidatePanel.swift           # 非アクティブ NSPanel 候補ウィンドウ（ダークモード・クリック対応）
│       └── Logger.swift                   # OSLog + ~/Library/Logs/Nayuta/imkit.log 出力
└── Tests/
    └── NayutaCoreTests/
        ├── KeyTranslatorTests.swift
        ├── PreeditModelTests.swift
        ├── CandidateLayoutTests.swift
        └── ContextSliceTests.swift

packaging/macos/
├── build-bundle.sh                        # Nayuta.app + Nayuta Settings.app 組み立て・署名・zip 化
├── install.sh                             # ~/Library/Input Methods 配置・quarantine 除去・プロセス再起動
└── uninstall.sh                           # プロセス停止・Nayuta.app 削除

.github/workflows/
└── desktop-macos.yml                      # macos-latest (arm64) ビルド・テスト・スモーク検証・Artifact 生成

docs/desktop/
├── MACOS_PLAN.md                          # 本ドキュメント
└── HANDOFF_MACOS.md                       # 実機検証手順・チェックリスト（Phase 5 で作成）
```

### 2.3 `Nayuta.app` バンドルレイアウト

macOS の `codesign` 規約では `Contents/MacOS/` 直下にデータディレクトリ（`assets/` 等）を置くと署名検証（`--strict`）で失敗する。そのため、コード（実行ファイル・`.dylib`）とリソースを厳密に分離する。

```text
Nayuta.app/
└── Contents/
    ├── Info.plist
    ├── MacOS/
    │   ├── Nayuta                  # Swift IMKit フロントエンド実行ファイル
    │   ├── nayuta-daemon           # 同階層配置 → nayuta-client が current_exe().parent() で即発見
    │   ├── nayuta-cli              # 実機診断用 CLI
    │   └── libonnxruntime.dylib    # 同階層配置 → nayuta-engine (bert/mod.rs) が自動で発見
    ├── Helpers/
    │   └── Nayuta Settings.app/    # Tauri v2 設定アプリ（IME メニュー「設定…」から起動）
    │       └── Contents/
    │           ├── Info.plist
    │           ├── MacOS/nayuta-settings
    │           └── Resources/icon.icns
    └── Resources/
        ├── assets/
        │   ├── dict/{lexicon.ndict, bigram.bin, english.tsv}
        │   └── model/{scorer.onnx, vocab.txt, surface_refiner.onnx, ...}
        ├── ja.lproj/InfoPlist.strings
        ├── menu_hiragana.pdf
        └── menu_alphanumeric.pdf
```

---

## 3. Phase 1: Rust コア・FFI の事前調整（Linux ローカル完結）

実機や Swift 実装に入る前に、既存の Rust クレート側で判明している 4 つの隙間を埋め、Linux 上の `cargo test --workspace` で検証する。

### 3.1 バンドル内 `Resources/assets` の自動解決 (`nayuta-engine`)
- `crates/nayuta-engine/src/assets.rs` の `candidates()` において、`std::env::current_exe()` の親ディレクトリ `dir` から探す候補に以下を追加する:
  ```rust
  #[cfg(target_os = "macos")]
  out.push(dir.join("../Resources/assets"));
  ```
- これにより、`Contents/MacOS/nayuta-daemon` を環境変数ゼロで起動しても `Contents/Resources/assets` を自動発見できる。

### 3.2 デーモンバイナリ探索パスの追加 (`nayuta-client`)
- `Nayuta`（IMKit 本体）から起動する場合は同階層の `nayuta-daemon` が見つかるが、`Nayuta Settings.app`（`Contents/Helpers/Nayuta Settings.app/Contents/MacOS/nayuta-settings`）や外部にコピーした `nayuta-cli` からデーモンを自動起動する場合に備え、`crates/nayuta-client/src/lib.rs` の `daemon_search_dirs()` に以下を追加する（`#[cfg(target_os = "macos")]`）:
  1. `<exe_dir>/../../../MacOS`（`Helpers/Nayuta Settings.app/Contents/MacOS` から見た親バンドルの `MacOS/`）
  2. `$HOME/Library/Input Methods/Nayuta.app/Contents/MacOS`
  3. `/Library/Input Methods/Nayuta.app/Contents/MacOS`

### 3.3 Mac JIS「かな」キーの C ABI 対応 (`nayuta-client-ffi`)
- 現状、`NayutaKeyCode` には `NAYUTA_KEY_EISU` と `NAYUTA_KEY_HIRAGANA_KATAKANA`（`KeyName::ZenkakuHankaku` = トグル動作にマップ）しかなく、C FFI 経由で `KeyName::Kana`（`Action::ToHiragana` = 閉じずに常に日本語 ON）を解決する経路がない。
- 対応方針（**ワイヤープロトコル `PROTOCOL_VERSION = 3` を変更せず影響範囲を FFI に閉じる**）:
  1. `NayutaKeyCode` の末尾に `NayutaKeyKana` (`NAYUTA_KEY_KANA`) を追加する。
  2. `nayuta_keymap_resolve` 内で `NayutaKeyCode::NayutaKeyKana` を直接 `KeyName::Kana` にマップして `keymap.resolve(...)` を呼ぶ。
  3. 万一 `nayuta_session_process_key` に `NayutaKeyKana` が渡された場合は `key_event()` が `None` を返し、`UiUpdate::passthrough()` として安全に無視する（モードキーはタイピング文字ではないため）。
  4. `crates/nayuta-client-ffi/tests/c_abi.rs` に `NAYUTA_KEY_EISU`（→ `Alphanumeric`）と `NAYUTA_KEY_KANA`（→ `Hiragana`、再度押しても `Hiragana` 維持）の単体テストを追加し、`nayuta_client.h` を更新する。

### 3.4 macOS `$TMPDIR` の UDS パス長ガード (`nayuta-proto`)
- macOS の Unix Domain Socket (`sockaddr_un.sun_path`) は NUL 終端を含め **104 bytes**（有効 103 bytes）が上限。`$TMPDIR`（`/var/folders/.../T/`）が長い環境で溢れる事故を防ぐため、`crates/nayuta-proto/src/endpoint.rs` の macOS 分岐で生成パスのバイト長を検査し、`>= 100` bytes の場合は `/tmp/nayuta-<uid>/daemon.sock`（ディレクトリ権限 `0700` は `nayuta-daemon` の `bind` が保証済み）へフォールバックする。

### Phase 1 完了条件
- `cargo test --workspace` および `cargo clippy --workspace --all-targets -- -D warnings` が Linux ローカルで全件 PASS。
- `crates/nayuta-client-ffi/include/nayuta_client.h` に `NAYUTA_KEY_KANA` が反映され、C ABI テストが PASS。

---

## 4. Phase 2: Swift IMKit フロントエンド (`frontends/macos/`) 詳細設計

### 4.1 SwiftPM パッケージ構成 (`frontends/macos/Package.swift`)
- `platforms: [.macOS(.v13)]`
- ターゲットを 4 つに分離し、UI フレームワークに依存しないロジックを CI で高速テストできるようにする:
  1. **`CNayutaClient`** (`target`, C 言語): `../../crates/nayuta-client-ffi/include` をヘッダ検索パスに持つブリッジモジュール。
  2. **`NayutaCore`** (`target`, Swift): `Foundation` と `CNayutaClient` のみに依存。キー変換・UTF-16 プリエディット計算・候補パネル座標計算を実装。
  3. **`NayutaIM`** (`executableTarget`, Swift): `NayutaCore`, `AppKit`, `InputMethodKit`, `Carbon` に依存。`libnayuta_client_ffi.a` の探索パスはビルド時の `-Xlinker -L... -Xlinker -lnayuta_client_ffi` で注入する。
  4. **`NayutaCoreTests`** (`testTarget`, Swift): `NayutaCore` の単体テスト群。

### 4.2 `Info.plist` と入力モード設計
- **Bundle Identifier**: `dev.nayuta.inputmethod.Nayuta`
- **`InputMethodConnectionName`**: `dev.nayuta.inputmethod.Nayuta_Connection`
- **`InputMethodServerControllerClass`**: `NayutaInputController`（`@objc(NayutaInputController)` で Objective-C ランタイム名を固定し、Swift モジュール名プレフィックスによるクラス解決失敗を防ぐ）
- **`LSBackgroundOnly` / `LSUIElement`**: `LSUIElement = true`（Dock に出さず、`NSPanel` 候補ウィンドウとメニュー表示は許可）
- **`ComponentInputModeDict` (`tsInputModeListKey`)**:
  - `dev.nayuta.inputmethod.Nayuta.Japanese` — 日本語（ひらがな）モード（`TISIntendedLanguage = "ja"`、アイコン `menu_hiragana.pdf`）
  - `dev.nayuta.inputmethod.Nayuta.Roman` — 直接入力（英数）モード（`TISIntendedLanguage = "en"`、アイコン `menu_alphanumeric.pdf`）

### 4.3 キーコード正規化 (`KeyTranslator.swift`)
`NSEvent`（`.keyDown`）の `keyCode` (`UInt16`, `Carbon.HIToolbox` の `kVK_*`)、`modifierFlags`、`characters`、`charactersIgnoringModifiers` から `NayutaKeyEvent` を生成する純粋関数を実装する。

| macOS Virtual KeyCode (`kVK_*`) | 変換先 `NayutaKeyCode` | 備考 |
| --- | --- | --- |
| `kVK_Space` (`0x31`) | `NAYUTA_KEY_SPACE` | Shift/Ctrl 併用も modifiers に保持 |
| `kVK_Return` (`0x24`), `kVK_ANSI_KeypadEnter` (`0x4C`) | `NAYUTA_KEY_ENTER` | |
| `kVK_Delete` (`0x33`) | `NAYUTA_KEY_BACKSPACE` | Mac の Delete キーは Backspace |
| `kVK_ForwardDelete` (`0x75`) | `NAYUTA_KEY_DELETE` | Fn+Delete / フルキーボード Forward Delete |
| `kVK_Escape` (`0x35`) | `NAYUTA_KEY_ESCAPE` | |
| `kVK_Tab` (`0x30`) | `NAYUTA_KEY_TAB` | Shift+Tab (`0x19` backtab 文字) も `NAYUTA_KEY_TAB` + `shift = true` に正規化 |
| `kVK_LeftArrow` (`0x7B`) / `Right` (`0x7C`) / `Up` (`0x7E`) / `Down` (`0x7D`) | `NAYUTA_KEY_LEFT` / `RIGHT` / `UP` / `DOWN` | ※矢印キーに付く `.numericPad` / `.function` フラグは無視する |
| `kVK_PageUp` (`0x74`) / `PageDown` (`0x79`) / `Home` (`0x73`) / `End` (`0x77`) | `NAYUTA_KEY_PAGE_UP` / `PAGE_DOWN` / `HOME` / `END` | |
| `kVK_F6` (`0x61`) / `F7` (`0x62`) / `F8` (`0x64`) / `F9` (`0x65`) / `F10` (`0x6D`) | `NAYUTA_KEY_F6` .. `NAYUTA_KEY_F10` | ひらがな/カタカナ/半角/全角英数変換 |
| `kVK_JIS_Eisu` (`0x66`) | `NAYUTA_KEY_EISU` | Mac JIS 英数キー |
| `kVK_JIS_Kana` (`0x68`) | `NAYUTA_KEY_KANA` | Mac JIS かなキー |
| JIS `¥` (`kVK_JIS_Yen` `0x5D`) / `_` (`kVK_JIS_Underscore` `0x5E`) | `NAYUTA_KEY_CHAR` | `¥` または `\` / `_` の印字文字として扱う |
| その他印字可能キー (`0x20 <= scalar`, 制御文字・PUA `0xF700..0xF8FF` 除外) | `NAYUTA_KEY_CHAR` | `ctrl` / `alt` (`option`) / `super_key` (`command`) 押下時は Option 特殊文字化を避けるため `charactersIgnoringModifiers` を優先し、通常入力時は `characters` を使用する |

- **修飾キー対応**:
  - `.shift` → `shift`
  - `.control` → `ctrl`
  - `.option` → `alt`（US 配列での `Option + \`` トグル等が既存 `Keymap::default()` の `Alt + \`` とそのまま一致する）
  - `.command` → `super_key`（`Cmd+C` / `Cmd+V` / `Cmd+Space` 等は `has_command() == true` により確実にアプリ/OS へ素通しされる）

### 4.4 デーモン接続と設定キャッシュ (`DaemonConnection.swift`)
- `fcitx5` (`Connection` シングルトン) と `windows` (`keymap_cache.rs`) の実績パターンを踏襲する:
  - プロセス全体で 1 つの `DaemonConnection` を共有（`NSLock` で直列化）。
  - デーモン未起動時は `nayuta_client_new("macos-imkit")` が自動で同階層の `nayuta-daemon` を起動する。失敗時は **2 秒間の再接続クールダウン**を挟み、その間のキー入力は即座に `false`（素通し）を返してアプリの UI スレッドを絶対に固めない。
  - `NayutaKeymap`（モード切替キー＋除外アプリ）は接続成功時に取得してキャッシュし、60 秒間隔のバックグラウンド `DispatchSourceTimer` で非同期リフレッシュする（キー打鍵パスで `GetConfig` IPC を発生させない）。

### 4.5 `NayutaInputController` の状態・描画契約
1. **セッション管理**:
   - 各 `NayutaInputController` インスタンスにつき 1 つの `session_id` を遅延生成（初回利用時または `activateServer` 時）し、`deinit` で `nayuta_session_destroy` を呼ぶ。
   - `deactivateServer(_:)` ではライブ変換タイマー停止・候補パネル非表示・`nayuta_session_focus_out` を実行する。
   - `commitComposition(_:)`（マウスクリック等でアプリ側から確定要求された場合）では、未確定文字列があれば現在のプリエディット文字列を `insertText` して `nayuta_session_reset` を呼ぶ。
2. **モード同期（OS 入力ソース ⇄ デーモン `InputMode`）**:
   - OS 側からのモード変更（メニューバーやシステムショートカット）は `setValue(_ value: Any!, forTag tag: Int, client sender: Any!)` にモード ID 文字列（`...Japanese` / `...Roman`）として届く。受け取ったら `nayuta_session_set_input_mode` を呼び、返った `commit_text`（変換中だった場合の自動確定分）があればコミットしてからモードを更新する。
   - キーマップ解決（`nayuta_keymap_resolve` で `Alt+\`` / `英数` / `かな` / `Ctrl+Space` 等が発火）でモードが変わった場合は、`nayuta_session_set_input_mode` を呼ぶとともに `(sender as? IMKTextInput)?.selectMode(targetModeID)` を呼んでメニューバーの「あ / A」アイコンも同期させる。
3. **除外アプリ判定**:
   - `(sender as? IMKTextInput)?.bundleIdentifier()` から `NSRunningApplication`（または `NSWorkspace.shared.frontmostApplication`）を引き、`executableURL?.path`（または `bundleURL?.path`）とプロセス名を取得して `nayuta_keymap_excludes_app` に渡す。除外対象なら候補を隠して即 `return false`（一切のキーを奪わない）。
4. **プリエディット（Marked Text）と UTF-16 カーソル変換 (`PreeditModel.swift`)**:
   - `NayutaPreeditSpan` 配列から `NSMutableAttributedString` を構築する:
     - `NAYUTA_PREEDIT_PLAIN` / `UNDERLINE`: 細下線 (`NSUnderlineStyle.single`)
     - `NAYUTA_PREEDIT_SELECTED`: 太下線 (`NSUnderlineStyle.thick`) + 選択強調属性
     - `NAYUTA_PREEDIT_AMBIGUOUS`: 点線下線 (`NSUnderlineStyle.single | .patternDot`)
   - **重要**: `NayutaUiUpdate.preedit_cursor` は Unicode スカラー（Rust `char`）単位のインデックスだが、IMKit の `setMarkedText(_:selectionRange:replacementRange:)` の `selectionRange` は **UTF-16 code unit 単位の `NSRange`** を要求する。`PreeditModel` で文字インデックス → UTF-16 オフセット変換を厳密に行い、単体テストで絵文字・サロゲートペア・日本語混在を検証する。
5. **確定と消去の順序**:
   - `commit_text` が非 NULL なら `client.insertText(commitText, replacementRange: NSRange(location: NSNotFound, length: 0))` を呼ぶ。
   - `preedit_len > 0` なら `client.setMarkedText(...)` を呼ぶ。
   - `preedit_len == 0` かつ直前フレームでプリエディットが表示中（かつ `commit_text == NULL`、例: `Esc` や `Backspace` で空になったとき）は、`client.setMarkedText("", selectionRange: NSRange(location: 0, length: 0), replacementRange: NSRange(location: NSNotFound, length: 0))` を呼んで確実に消去する。
6. **前後文脈取得 (`SurroundingContext.swift`)**:
   - `IsSecureEventInputEnabled()` が真（パスワード入力欄など）のときは必ず `(nil, nil)` を返す。
   - `client.selectedRange()` が有効（`location != NSNotFound`）なときのみ、カーソル前最大 64 文字・カーソル後最大 32 文字（改行まで）の最小 `NSRange` だけを `attributedSubstring(from:)` で取得する（ドキュメント全体を読まないため巨大ファイルでも遅延しない）。例外・範囲外はすべて握り潰して `nil` にフォールバックする。
7. **ライブ変換タイマー**:
   - `has_live_timer == true` なら既存の `Timer` を invalidate した上で `TimeInterval(live_convert_after_ms) / 1000.0` 秒後のワンショット `Timer` を `RunLoop.main` (`.common` モード) にスケジュールする。発火時に `nayuta_session_trigger_live_convert` を呼び、`NayutaUiUpdate` を同じ描画関数へ流す。
8. **IME メニュー (`menu() -> NSMenu!`)**:
   - 「Nayuta 設定…」（`Contents/Helpers/Nayuta Settings.app` を `NSWorkspace.shared.openApplication` で起動）
   - エンジン状態表示行（Ready / Loading / Degraded / Disconnected）

### 4.6 自前候補ウィンドウ (`CandidatePanel.swift` + `CandidateLayout.swift`)
- `NSPanel`: `styleMask: [.borderless, .nonactivatingPanel]`, `level: .popUpMenu`, `isOpaque = false`, `backgroundColor = .clear`, `hasShadow = true`。`NSVisualEffectView`（`.popover` または `.menu` マテリアル）をベースにし、macOS のライト/ダークモードに自動追従させる。
- 1 ページあたり `candidate_page_size`（既定 9 件）を表示し、各行に `1`〜`9` の番号バッジ・`surface`・`annotation`（右寄せ補助色）・ページインジケータ（例: `1 / 3`）を描画する。
- 行クリック時はフォーカスを奪わずにコントローラへ選択インデックス（ページ先頭オフセット + 行番号）を通知し、`nayuta_session_select_candidate` で確定/次文節移動を行う。
- **座標計算 (`CandidateLayout.swift`)**:
  - `client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)`（取得失敗時はフォーカス中選択範囲やマウス座標付近へ安全フォールバック）からキャレット矩形を取得。
  - macOS の画面座標系（左下原点 Y 上向き）に注意し、通常は `lineRect.minY - panelHeight - 4`（キャレット直下）に配置、その座標が所属 `NSScreen.visibleFrame.minY` を下回る場合は `lineRect.maxY + 4`（キャレット直上）へフリップ、左右端も `visibleFrame` 内にクランプする。この座標計算は純粋関数として `NayutaCoreTests` で単体テストする。

### 4.7 実機デバッグ用ログ (`Logger.swift`)
- `os.Logger(subsystem: "dev.nayuta.inputmethod.Nayuta", category: "imkit")` と、`~/Library/Logs/Nayuta/imkit.log` への追記ログを備える。
- 既定レベルは `info`（起動・モード切替・デーモン接続失敗のみ記録し、日常の打鍵内容は一切ディスクに残さない）。`NAYUTA_MACOS_LOG=debug` 設定時または `~/Library/Application Support/nayuta/debug_imkit` ファイル存在時のみキーコードや矩形座標を詳細出力する（GUI プロセスである IMKit へもファイルフラグ1つでデバッグ有効化できるようにする）。

### Phase 2 完了条件
- `swift build -c release` が警告ゼロで通り、`swift test`（`KeyTranslatorTests`, `PreeditModelTests`, `CandidateLayoutTests`）が全件 PASS。

---

## 5. Phase 3: バンドル組み立て・インストーラ (`packaging/macos/`)

### 5.1 `packaging/macos/build-bundle.sh`
Linux の `packaging/linux/build-bundle.sh` と同じインターフェース思想で、`dist/nayuta-macos-arm64/` と `dist/nayuta-macos-arm64.zip` を組み立てる。

1. **Rust ビルド**:
   - `cargo build --release --target aarch64-apple-darwin -p nayuta-daemon -p nayuta-cli -p nayuta-client-ffi`
   - `cargo build --release --target aarch64-apple-darwin --manifest-path apps/nayuta-settings/Cargo.toml`
2. **Swift ビルド**:
   - `swift build --package-path frontends/macos -c release --arch arm64 -Xlinker -L"$RELEASE_DIR" -Xlinker -lnayuta_client_ffi`
3. **シンボル検査**:
   - 生成された `Nayuta` バイナリに対して `nm -u` を実行し、`nayuta_client_*` / `nayuta_session_*` が動的未解決のまま残っていないこと（静的リンクされていること）を検査する。
4. **バンドル配置**:
   - §2.3 のレイアウトどおりに `Nayuta.app` と `Nayuta Settings.app` を組み立て、`Info.plist.in` の `@VERSION@` を埋める。
   - `NAYUTA_ORT_LIB` で指定された `libonnxruntime.dylib` を `Contents/MacOS/` へコピーし、`install_name_tool -id @rpath/libonnxruntime.dylib` で ID を整える。
   - `assets/` を `Contents/Resources/assets/` へコピーする。
5. **内側から順に行う ad-hoc 署名 (`codesign`)**:
   - `--deep` 一発署名は macOS で非推奨かつネストした `.app` / `.dylib` で壊れやすいため、以下の順序で個別に署名してから検証する:
     1. `Contents/MacOS/libonnxruntime.dylib`
     2. `Contents/MacOS/nayuta-daemon`, `Contents/MacOS/nayuta-cli`
     3. `Contents/Helpers/Nayuta Settings.app`
     4. `Nayuta.app` 本体
     5. `codesign --verify --deep --strict --verbose=2 Nayuta.app`
6. **アーカイブ生成**:
   - `Nayuta.app`, `install.sh`, `uninstall.sh`, `README.md` を `dist/nayuta-macos-arm64/` に揃え、`ditto -c -k --keepParent` で macOS メタデータ・実行権限を保持した `dist/nayuta-macos-arm64.zip` と `dist/SHA256SUMS-macos.txt` を生成する。

### 5.2 `packaging/macos/install.sh` / `uninstall.sh`
実機テストでの最大のハマりどころである **「Gatekeeper 検疫属性」** と **「旧 IMKit プロセスの残留」** をスクリプト側で自動処理する:

1. `DEST="$HOME/Library/Input Methods"`（`--system` 時は `sudo` で `/Library/Input Methods`）を作成。
2. 既存の `Nayuta` / `nayuta-daemon` / `nayuta-settings` が動いていれば `killall -q Nayuta nayuta-daemon nayuta-settings || true` で停止。
3. 旧 `Nayuta.app` を削除して新しい `Nayuta.app` を `ditto` でコピー。
4. **`xattr -dr com.apple.quarantine "$DEST/Nayuta.app"`** を実行（ブラウザでダウンロードした zip の ad-hoc 署名バイナリが Gatekeeper にブロックされるのを防ぐ）。
5. Swift ワンライナー（または同梱 `nayuta-cli` / ヘルパ）から `TISRegisterInputSource` を呼んで入力ソース DB に即時登録し、「システム設定 → キーボード → 入力ソース → 編集 → `+` → 日本語 → Nayuta」の追加手順を表示する（2回目以降の更新インストールでは再追加・再ログイン不要で即反映される）。

---

## 6. Phase 4: GitHub Actions CI (`.github/workflows/desktop-macos.yml`)

Linux ホスト上で書いた Swift / packaging コードを `macos-latest`（Apple Silicon `arm64` ランナー）で毎回本ビルド・検証する。

### 6.1 トリガー設計
- `workflow_dispatch`: 任意ブランチから手動実行可能
- `push`: `branches: [master]` と `tags: ["v*"]`。`v*` タグでは Release アップロード step も実行する
- `pull_request`: `Cargo.toml`, `Cargo.lock`, `crates/**`, `frontends/macos/**`, `apps/nayuta-settings/**`, `packaging/macos/**`, `scripts/desktop/**`, `.github/workflows/desktop-macos.yml`

### 6.2 検証パイプライン（全ステップ PASS を実機投入ゲートとする）
1. **Rust テスト & Clippy**:
   - `cargo test`（`nayuta-ibus` 以外の全コア・FFI クレート）
   - `cargo clippy --workspace --exclude nayuta-ibus --all-targets -- -D warnings`
2. **Swift 単体テスト**:
   - `nayuta-client-ffi` ビルド後、`swift test --package-path frontends/macos` を実行し、キー変換・UTF-16 カーソル・候補配置テストを全件通す。
3. **アセット & ONNX Runtime 取得**:
   - `python3 scripts/desktop/fetch_assets.py --no-local-android`（辞書・モデルの取得と軽量化）
   - NuGet `microsoft.ml.onnxruntime` (`1.31.1`、Linux/Windows と同一バージョン) から `runtimes/osx-arm64/native/libonnxruntime.dylib` を展開。
4. **バンドル生成 & 署名検証**:
   - `packaging/macos/build-bundle.sh`
   - `codesign --verify --deep --strict dist/nayuta-macos-arm64/Nayuta.app`
   - `otool -L` で意図しない Homebrew パス等への動的リンクが混入していないことを検査。
5. **環境変数ゼロのヘッドレス変換スモークテスト**:
   - `NAYUTA_ASSETS_DIR` / `ORT_DYLIB_PATH` を一切設定せず、`dist/nayuta-macos-arm64/Nayuta.app/Contents/MacOS/nayuta-daemon` を一時ソケットで起動。
   - 同梱 `nayuta-cli status` が `engine: ready` かつ `has_scorer: true` になるまで待機（ONNX Runtime `osx-arm64` での BERT 推論ロード成功を証明）。
   - `nayuta-cli convert --text きょうはいいてんき` が空でない日本語変換結果を返すこと、`nayuta-cli shutdown` でクリーン終了することを検証。
6. **Artifact 保存**:
   - `dist/nayuta-macos-arm64.zip` と `dist/SHA256SUMS-macos.txt` を Artifact `nayuta-macos-arm64`（30 日保持）としてアップロード。

---

## 7. Phase 5: 実機テスト移行とリリース統合

Phase 1〜4 が CI グリーンになった時点で `docs/desktop/HANDOFF_MACOS.md` を作成し、実機テストへ移行する。

### 7.1 実機テストの初期導入手順（予定）
```bash
# CI Artifact から取得した nayuta-macos-arm64.zip を展開して実行
unzip nayuta-macos-arm64.zip -d nayuta-macos
bash nayuta-macos/install.sh
```
その後、初回のみ「システム設定 → キーボード → テキスト入力（入力ソース）→ 編集… → `+` → 日本語 → **Nayuta**」を追加する（どうしても一覧に出ない macOS キャッシュ発生時のみ一度ログアウト/再ログイン）。

### 7.2 実機で重点確認するチェックポイント
1. **基本入力・変換**:
   - ローマ字入力 → ライブ変換 → `Enter` 確定 / `Space` 文節変換・候補パネル表示 / `Shift+←→` 文節伸縮 / `Tab` 曖昧語ジャンプ / `1`〜`9` およびマウスクリック選択
2. **モード切替**:
   - JIS キーボードの `英数` / `かな` キー、US キーボードの `Option + \``、メニューバーからの「ひらがな / 英数」切替で表示と実挙動が一致すること
   - 変換途中に `英数` を押したとき、未確定文字が消えずに確定されてから英数に切り替わること
3. **アプリ別互換性**:
   - **ネイティブ Cocoa**: TextEdit, Safari, メモ, Finder リネーム, Spotlight 検索欄
   - **Chromium / Electron**: Chrome, VS Code, Slack, Discord（`selectedRange` と `insertText` の挙動差確認）
   - **ターミナル**: Terminal.app, iTerm2, Ghostty / Alacritty（インラインプリエディットとキャレット座標）
   - **セキュア入力**: パスワード欄で前後文脈を読まず直接入力になること
4. **UI・マルチ環境**:
   - ライトモード / ダークモードでの候補パネル視認性とプリエディット下線（通常 / 選択文節 / 曖昧文節）
   - 画面下端での候補パネル上フリップ、外部ディスプレイ（Retina / 非 Retina 混在）での表示位置
5. **設定アプリ・除外アプリ**:
   - メニューバーの Nayuta メニュー →「Nayuta 設定…」から `Nayuta Settings.app` が開き、設定変更・ユーザー辞書追加・キー割り当て変更・除外アプリ（例: `Terminal.app`）が反映されること
   - 設定ウィンドウを閉じたら `nayuta-settings` プロセスが終了すること

### 7.3 実機検証完了後の本リリース統合タスク
実機テストで見つかった微修正を反映して安定したら、以下を行って正式に統合リリース対象に加える:
1. ~~`.github/workflows/desktop-macos.yml` の `Publish GitHub Release` ステップ（`v*` タグ時に `nayuta-macos-arm64.zip` と `SHA256SUMS-macos.txt` を `gh release upload --clobber`）を有効化~~ 完了。
2. `crates/nayuta-updater` に macOS アセット名（`nayuta-macos-arm64.zip` / `SHA256SUMS-macos.txt`）を追加。
3. [docs/desktop/README.md](README.md)、[docs/desktop/ARCHITECTURE.md](ARCHITECTURE.md)、[docs/ci-cd.md](../ci-cd.md)、[AGENTS.md](../../AGENTS.md) の配布物一覧を更新。
