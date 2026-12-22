# Desktop IME（Linux / Windows）

Nayuta の Desktop フロントエンドです。Android と同じ変換エンジン（`.ndict` mmap 辞書 +
Bigram 誘導ビーム + 2段 BERT + オンライン学習）を、Linux `fcitx5` / IBus、Windows（TSF、Beta）で
使えるようにします。macOS（IMKit、Apple Silicon のみ・ad-hoc 署名）は実機検証済みの Beta です。

Android 版を含むリポジトリ全体は [トップの README](../../README.md) を参照してください。
このディレクトリのドキュメントは Desktop 固有の内容だけを扱います。

## インストール

### Linux

対応: Ubuntu 24.04+ / Debian 13+（x86_64）。fcitx5 5.1 系と IBus の両方を同梱し、辞書・モデル・
ONNX Runtime を含むためオフラインでも動作します。

```bash
# sudo 不要。~/.local にインストール
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash

# システム全体 (/usr/local) に入れる場合
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash -s -- --system
```

`.deb` を使う場合:

```bash
# リリースは prerelease のみなので `releases/latest` は 404。atom フィードからタグを解決する
tag=$(curl -fsSL https://github.com/mineral232323/nayuta/releases.atom |
      grep -m1 -oE 'releases/tag/[^"<]+' | sed 's|releases/tag/||')
ver=${tag#v}
curl -fLO "https://github.com/mineral232323/nayuta/releases/download/$tag/nayuta_${ver}_amd64.deb"
sudo apt install "./nayuta_${ver}_amd64.deb"
```

インストール後は fcitx5 を再起動 (`fcitx5 -dr`) し、`fcitx5-configtool` で「Nayuta」を追加して
ください（IBus の場合は `ibus-daemon -drx` 後に `ibus-setup`）。詳細・トラブルシューティングは
[Linux インストールガイド](INSTALL_LINUX.md) を参照してください。

### Windows (Beta)

[GitHub Releases](https://github.com/mineral232323/nayuta/releases) から `NayutaSetup-x64.exe`
（インストーラ）または `nayuta-windows-x64.zip` をダウンロードしてください。`nayuta_tsf.dll` は TSF
テキストサービスとして動作し、`nayuta-daemon.exe` に名前付きパイプ経由で接続します。

デーモンが動いていないように見えるときは、まず `%LOCALAPPDATA%\nayuta\daemon-error.log` を見て
ください（release ビルドはコンソールを持たないため、起動に失敗した理由はここにだけ残ります）。
`\\.\pipe\nayuta-daemon-<user>` への接続が「アクセスが拒否されました (os error 5)」になる場合は、
別のセキュリティコンテキストで起動した `nayuta-daemon.exe` がパイプ名を占有しています。管理者と
してタスク マネージャーを開いて残っている `nayuta-daemon.exe` を終了するか、Windows を再起動して
から、インストーラで入れ直してください。

## アーキテクチャ

- **コア & 常駐デーモン (`nayuta-engine` / `nayuta-session` / `nayuta-daemon`)**: Rust 製。`.ndict` mmap 辞書 + Bigram 誘導ビーム + ONNX 2段 BERT リランカー + オンライン学習 + ローマ字/文節状態機械を集約。
- **共有 IPC クライアント (`nayuta-client` / `nayuta-client-ffi`)**: UDS / Named Pipe 通信とデーモン自動起動を Rust に集約し、C++ / Swift フロントエンドへ C ABI 静的ライブラリとして提供。
- **フロントエンド (`frontends/`)**:
  - `fcitx5` (Linux, C++20 / CMake)
  - `ibus` (Linux, Pure Rust / D-Bus)
  - `windows` (Beta, 純 Rust の TSF COM DLL + Win32 候補ウィンドウ)
  - `macos` (Beta, Swift IMKit。Apple Silicon のみ・ad-hoc 署名)
- **設定アプリ (`apps/nayuta-settings`)**: Tauri v2 製。ユーザー辞書管理・学習リセット・変換設定。

## ドキュメント

- [アーキテクチャ設計](ARCHITECTURE.md)
- [変換エンジン移植仕様 (v0.2.23 準拠)](ENGINE_SPEC.md)
- [IPC プロトコル・セッション・C ABI 仕様](PROTOCOL.md)
- [Linux インストールガイド](INSTALL_LINUX.md)
- [Windows 実機検証の引き継ぎ](HANDOFF_WINDOWS.md)
- [Windows フロントエンド](../../frontends/windows/README.md)
- [macOS 版 実装・検証計画](MACOS_PLAN.md)

## ビルド

```bash
# 辞書・モデルを assets/ に取得（Android と共通の取得元・sha256、初回のみ／更新時）
python3 scripts/desktop/fetch_assets.py
# 同じことをする bash ラッパー
bash scripts/desktop/setup_assets.sh

cargo build --release                          # コア / デーモン / CLI / IBus
bash packaging/linux/build-bundle.sh           # Linux 配布物 (tar.gz の中身)
bash packaging/linux/build-deb.sh              # .deb
```

`packaging/linux/build-bundle.sh` は fcitx5 アドオンも CMake でビルドするため、`cmake`・`pkg-config`・
`libfcitx5core-dev`（Debian/Ubuntu 名）が必要です。ONNX Runtime は `NAYUTA_ORT_LIB` で場所を指定します
（未指定時は `/usr/lib/nayuta/libonnxruntime.so` を探します）。

`assets/`（リポジトリ直下）は生成物で、`.gitignore` の対象です。CI のクリーンチェックアウトのように
`android/app/src/main/assets` が無い場合は `--no-local-android` を付けてベースリリース APK から
`english.tsv` / `vocab.txt` を抜き出してください。
