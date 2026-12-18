# Nayuta for macOS (Apple Silicon)

Nayuta は日本語のための IME（入力メソッド）です。変換エンジンは常駐デーモン
（`nayuta-daemon`）側にあり、メニューバーの入力メソッド（`Nayuta.app`）はキー入力を
デーモンへ渡して候補を描くだけです。

- 対象: **Apple Silicon (`arm64`) / macOS 13 Ventura 以降**
- 署名: **ad-hoc 署名**（Apple Developer 証明書なし・公証なし）
- 同梱物: `Nayuta.app`（IME 本体＋デーモン＋`nayuta-cli`）、`Nayuta Settings.app`（設定アプリ）、
  辞書・モデル（`Contents/Resources/assets`）、ONNX Runtime（`Contents/MacOS/libonnxruntime.dylib`）

> 実機テスト用のビルドです。Intel Mac では動きません。

## インストール

```bash
unzip nayuta-macos-arm64.zip
cd nayuta-macos-arm64
./install.sh          # ~/Library/Input Methods へ (sudo 不要)
# ./install.sh --system   # /Library/Input Methods へ (sudo が必要)
```

`install.sh` が行うこと:

1. 実行中の `Nayuta` / `nayuta-daemon` / `nayuta-settings` を停止
2. `Nayuta.app` を `ditto` で差し替え（更新インストールでも同じコマンド）
3. `xattr -dr com.apple.quarantine` で検疫属性を外す（ad-hoc 署名のため必須）
4. `TISRegisterInputSource` で入力ソース DB へ即時登録

## 有効化（初回のみ）

1. **システム設定 → キーボード → テキスト入力「入力ソース」→ 編集…**
2. 左下の **`+`** → **日本語** → **Nayuta** を追加
3. メニューバーの入力メニュー（あ / A）で **Nayuta** を選ぶ

一覧に Nayuta が出ないときは、一度ログアウトして再ログインしてください（入力ソース DB の
キャッシュ更新）。2 回目以降の更新インストールでは再追加も再ログインも不要です。

## 使い方

| 操作 | キー |
| --- | --- |
| ローマ字入力 | そのまま（ひらがなプリエディット + ライブ変換） |
| 変換 / 次候補 | `Space` |
| 確定 | `Enter` |
| 取り消し | `Esc` |
| 候補選択 | `↑` `↓` / `1`–`9` / 候補クリック |
| 日本語 ON | `かな`（JIS）/ `Option` + `` ` ``（US） |
| 日本語 OFF | `英数`（JIS）/ `Option` + `` ` ``（US） |
| 設定 | 入力メニューの「Nayuta 設定…」 |

変換途中に `英数` を押すと、未確定の文字は**確定してから**英数モードに切り替わります。

## 動作確認

```bash
APP="$HOME/Library/Input Methods/Nayuta.app"

# 変換デーモンの状態（engine: ready / scorer: true が正常）
"$APP/Contents/MacOS/nayuta-cli" daemon-status

# 変換そのもの（デーモンを介さずエンジンを直接叩く）
"$APP/Contents/MacOS/nayuta-cli" convert --text きょうはいいてんき
```

辞書とモデルは `Contents/Resources/assets` から、ONNX Runtime は `Contents/MacOS` から
自動で見つかります。環境変数（`NAYUTA_ASSETS_DIR` / `ORT_DYLIB_PATH`）を設定する必要はありません。

## アンインストール

```bash
./uninstall.sh          # または ./uninstall.sh --system
```

`~/Library/Application Support/nayuta`（学習データ・ユーザー辞書・設定）は残ります。完全に
消す場合は README の代わりに `uninstall.sh` の出力に従ってください:

```bash
rm -rf ~/Library/Application\ Support/nayuta ~/Library/Logs/Nayuta
```

## 困ったとき

| 症状 | 対処 |
| --- | --- |
| 「開発元を確認できません」で開けない | `install.sh` を実行し直す（検疫属性の除去）。手動なら `xattr -dr com.apple.quarantine "$APP"` |
| 入力ソース一覧に Nayuta が出ない | ログアウト → 再ログイン。それでも出なければ `swift -e 'import Carbon; import Foundation; TISRegisterInputSource(URL(fileURLWithPath: "…/Nayuta.app") as CFURL)'` |
| 変換が遅い / 候補が出ない | `nayuta-cli daemon-status` で `engine:` を確認。`degraded` なら `Contents/MacOS/libonnxruntime.dylib` の欠落 |
| 特定のアプリで日本語入力が邪魔 | 設定アプリ「除外アプリ」に追加する（そのアプリでは一切キーを奪いません） |
| 候補ウィンドウの位置がおかしい | 設定アプリで報告先を確認しつつ、`~/Library/Logs/Nayuta/imkit.log` を見る |

ログ:

- IME 本体: `~/Library/Logs/Nayuta/imkit.log`（既定は `info`。打鍵内容は残しません）
  - GUI プロセスの IME には環境変数が届かないため、詳細ログは**ファイルフラグ**で有効にします:
    `touch ~/Library/Application\ Support/nayuta/debug_imkit` → `killall Nayuta`。
    元に戻すときは同じファイルを削除してください。
  - OSLog でも見られます: `log stream --predicate 'subsystem == "dev.nayuta.inputmethod.Nayuta"' --level debug`
- デーモン: `NAYUTA_LOG=debug` を設定して `Contents/MacOS/nayuta-daemon` を手動起動すると stderr に出る
  （自動起動中のものと衝突するので、先に `killall nayuta-daemon`）
