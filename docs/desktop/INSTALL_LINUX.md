# Linux へのインストール

Nayuta は Linux では **fcitx5** と **IBus** の両方のフロントエンドを同梱して頒布しています。辞書・
ニューラルモデル・ONNX Runtime をすべてパッケージに含むため、オフラインでもインストール直後から動作します。

対応環境（1つのバイナリで以下すべてをカバーします）:

| ディストリビューション | バージョン |
| --- | --- |
| Ubuntu | 24.04 / 24.10 / 25.04 以降 |
| Debian | 13 (trixie) 以降 |
| その他 | glibc 2.39+, fcitx5 5.1.x, GTK3 + WebKitGTK 4.1 が利用可能な x86_64 Linux |

> **Ubuntu 22.04 / Debian 12 は非対応です。** fcitx5 が 5.0 系で、アドオンの ABI
> (`libFcitx5Core.so.5`) が 5.1 系と互換でないためです。IBus フロントエンドは fcitx5 に依存しませんが、
> 同一パッケージに含まれる fcitx5 アドオンの依存関係を満たせないため、インストールできません。

## インストール方法

3 通り用意しています。用途に応じて選んでください。

### 1. ワンライナー（推奨 / sudo 不要）

`~/.local` 配下にインストールします。システムのファイルは一切変更しません。

```bash
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash
```

システム全体（`/usr/local`）に入れたい場合は `--system` を付けます（`sudo` を使います）:

```bash
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash -s -- --system
```

特定のバージョンを入れたい場合:

```bash
curl -fsSL https://raw.githubusercontent.com/mineral232323/nayuta/master/packaging/linux/install.sh | bash -s -- --version v0.3.0-pre
```

インストーラの主なオプション:

| オプション | 意味 |
| --- | --- |
| `--system` | `/usr/local` にインストール（要 sudo） |
| `--prefix DIR` | 任意のプレフィックスにインストール |
| `--version TAG` | リリースタグを指定（既定: latest） |
| `--no-fcitx5` / `--no-ibus` | 使わないフロントエンドを省略 |
| `--force` | 既存のインストールを上書き |

アンインストールは、インストール時に配置される `~/.local/share/nayuta/uninstall.sh` を実行します。

```bash
~/.local/share/nayuta/uninstall.sh            # プログラムのみ削除
~/.local/share/nayuta/uninstall.sh --purge    # 学習データ・設定も削除
```

### 2. tar.gz から手動で

リリースはすべて prerelease なので `releases/latest` は 404 を返します。atom フィードからタグを解決して
から取得してください（`install.sh` も同じ方法を使っています）。

```bash
tag=$(curl -fsSL https://github.com/mineral232323/nayuta/releases.atom |
      grep -m1 -oE 'releases/tag/[^"<]+' | sed 's|releases/tag/||')
curl -fLO "https://github.com/mineral232323/nayuta/releases/download/$tag/nayuta-linux-x64.tar.gz"
tar -xzf nayuta-linux-x64.tar.gz
cd nayuta-linux-x64
./install.sh                      # ~/.local へ
./install.sh --prefix "$HOME/opt/nayuta"   # 任意の場所へ
```

### 3. .deb（Debian / Ubuntu）

```bash
tag=$(curl -fsSL https://github.com/mineral232323/nayuta/releases.atom |
      grep -m1 -oE 'releases/tag/[^"<]+' | sed 's|releases/tag/||')
ver=${tag#v}
curl -fLO "https://github.com/mineral232323/nayuta/releases/download/$tag/nayuta_${ver}_amd64.deb"
sudo apt install "./nayuta_${ver}_amd64.deb"
```

`apt` を使うと依存パッケージ（`libfcitx5core7` など）が自動で入ります。`dpkg -i` だけでは依存関係が
解決されないため、`sudo apt -f install` を併用してください。

削除は `sudo apt remove nayuta`（`--purge` でシステム側の設定も削除）。ユーザーの学習データは
`~/.local/share/nayuta` に残るので、消す場合は手動で削除してください。

## インストール後の設定

デーモン (`nayuta-daemon`) はログイン時に XDG autostart（`~/.config/autostart/nayuta-daemon.desktop`、
`--system` なら `/etc/xdg/autostart/`）から起動します。手動での起動は不要です。初回入力の待ちを
避けるためで、autostart を無効にした場合も最初の入力時にフロントエンドが自動起動します。

- 自動起動を入れたくない: `NAYUTA_NO_AUTOSTART=1` を付けて `install.sh` を実行する
- 起動済みか確認する: `nayuta-cli daemon-status`
- 独自の prefix に入れた場合: fcitx5/IBus から見つけられるよう `NAYUTA_DAEMON_BIN` を設定する
  （`~/.local/bin` / `/usr/local/bin` / `/usr/bin` は自動で探します）

### fcitx5

```bash
fcitx5 -dr              # fcitx5 を再起動（アドオンと設定を読み直させる）
fcitx5-configtool       # 「入力メソッド」→ 追加 → Nayuta
```

`fcitx5 -dr` の代わりにログアウト → ログインでも構いません。入力メソッドの一覧に Nayuta が
現れない場合は、fcitx5 がアドオンを認識できていません。`fcitx5-diagnose` の "Addons" セクションを
確認してください。

### IBus

```bash
ibus-daemon -drx
ibus-setup              # 「インプットメソッド」→ 追加 → 日本語 → Nayuta
```

`ibus list-engine | grep -i nayuta` でエンジンが登録されているか確認できます。

### 設定アプリ

```bash
nayuta-settings
```

ユーザー辞書の管理、学習のリセット、変換設定の変更ができます。アプリケーションメニューにも
「Nayuta 設定」として登録されます。

## インストール先のレイアウト

`--prefix`（既定 `~/.local`）配下、`.deb` の場合は `/usr` 配下に以下を配置します。

```
bin/nayuta-daemon            変換エンジンの常駐プロセス
bin/nayuta-cli               辞書管理・変換の確認用 CLI
bin/ibus-engine-nayuta       IBus エンジン
bin/nayuta-settings          設定アプリ (Tauri)
lib/nayuta/libonnxruntime.so ONNX Runtime 1.31.1
lib/fcitx5/nayuta.so         fcitx5 アドオン
share/nayuta/assets/dict/     nayuta_v2_p6.nv2b（Stage 1 辞書バンドル）と english.tsv
share/nayuta/assets/model/    boundary_katakana.onnx / surface_refiner.onnx / unigram_vocab.tsv
share/fcitx5/addon/nayuta.conf
share/fcitx5/inputmethod/nayuta.conf
share/ibus/component/nayuta.xml
share/applications/nayuta-settings.desktop
```

`~/.local` のような非標準プレフィックスにインストールした場合、`install.sh` は fcitx5 のアドオン定義に
**絶対パス** (`Library=/home/<user>/.local/lib/fcitx5/nayuta`) を書き込みます。fcitx5 は自身の
コンパイル時アドオンディレクトリしか探さないため、この書き換えがないとアドオンが読み込まれません。
そのため環境変数 (`FCITX_ADDON_DIRS`) の設定は不要です。

## ユーザーデータ

| パス | 内容 |
| --- | --- |
| `~/.local/share/nayuta/` | ユーザー辞書 (`user_dict.tsv`、3 列目に品詞を任意で持つ)、学習データ (`semantic_learner.json`)、ユーザー英単語 (`en_words.txt`) |
| `~/.config/nayuta/config.toml` | 設定ファイル |
| `$XDG_RUNTIME_DIR/nayuta/daemon.sock` | デーモンの UNIX ソケット |
| `~/.config/autostart/nayuta-daemon.desktop` | ログイン時のデーモン自動起動（`--system` は `/etc/xdg/autostart/`） |

`semantic_learner.json` は Stage 1 意味ベクトル学習（`SemanticLearner`）の保存先です。旧 `choice_learner.json`
は初回起動時やインポート時に自動で片道移行されます。旧 v1 の `online_learner.json`
（`scorer.onnx` の特徴ベクトルに依存）とは互換性が無く、読み込まずに空の状態から学習し直します。

## トラブルシューティング

**入力メソッド一覧に Nayuta が出ない**
`fcitx5 -dr` で fcitx5 を再起動してください。古い手動インストール
(`/usr/lib/fcitx5/nayuta.so`, `/usr/share/fcitx5/addon/nayuta.conf`) が残っていると衝突します。
`install.sh` はこれらを検出して警告を出します。

**変換が遅い / 最初の入力で数秒待たされる**
辞書バンドル (`.nv2b`) の mmap とモデルのロードには数秒かかります。デーモンはログイン時の autostart で起動し、
ロードはソケットを開いた後にバックグラウンドで進むため、通常は最初の入力までに完了します。
autostart を無効にしている場合や、再起動直後にすぐ入力した場合は、ロード完了まで待つことがあります。
`nayuta-cli daemon-status` で `engine` の状態を確認できます。

**デーモンが自動起動しない**
`nayuta-cli daemon-status` で接続できないときは、autostart の登録を確認してください
（`~/.config/autostart/nayuta-daemon.desktop`）。手動起動は `~/.local/bin/nayuta-daemon` です。
fcitx5 から起動する経路は `$NAYUTA_DAEMON_BIN` → 実行ファイルの隣 → `~/.local/bin` /
`/usr/local/bin` / `/usr/bin` → `PATH` の順で探します。

**`scorer: false` と表示される**
`nayuta-cli daemon-status` の `scorer:` は「境界カタカナモデル (`model/boundary_katakana.onnx`) か
2 段目 Refiner (`model/surface_refiner.onnx`) のどちらかが載っているか」を表します（`refiner:` は後者のみ）。
`false` のときは Stage 1 単体で動作しており、精度は落ちますが入力は継続できます。ONNX Runtime が
見つかっていない可能性があるので、`lib/nayuta/libonnxruntime.so` の存在と `NAYUTA_ASSETS_DIR` の
向き先（`dict/nayuta_v2_p6.nv2b` と `model/` があるか）を確認してください。旧 v1 の
`dict/lexicon.ndict` / `dict/bigram.bin` / `model/scorer.onnx` は v2 では使いません
（`python3 scripts/desktop/fetch_assets.py` が取得時に削除します）。

**fcitx5 のバージョンが古い**
`fcitx5 --version` が 5.1 未満だとアドオンをロードできません（`.deb` なら `apt` が弾きます）。

**ログを見たい**
`RUST_LOG=nayuta_engine=debug nayuta-daemon --socket ...` のように環境変数で出力を制御できます。
fcitx5 側のログは `fcitx5 -d --verbose '*=5'` で確認できます。

## ビルド（配布物を作る場合）

```bash
python3 scripts/desktop/fetch_assets.py            # 辞書・モデルを assets/ に取得
NAYUTA_ORT_LIB=/usr/lib/nayuta/libonnxruntime.so \
  bash packaging/linux/build-bundle.sh             # dist/nayuta-linux-x64/
bash packaging/linux/build-deb.sh                  # dist/nayuta_<version>_amd64.deb
```

詳細は [`packaging/linux/`](../../packaging/linux/) の各スクリプトを参照してください。CI は
`.github/workflows/desktop-linux.yml` が `v*` タグ（統合リリース）で tar.gz と .deb を GitHub Releases
に添付します。Android の APK と Windows の配布物も同じタグに並びます（[CI/CD 運用ガイド](../ci-cd.md)）。
