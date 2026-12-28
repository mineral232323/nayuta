# デバッグ API / LLM エージェント向けテスト

Nayuta はキーボードを自前 View で描画しているため、`uiautomator` の
ような汎用ツールでは「どのキーが押されたか」を外から観測できない。
そこで **debug ビルドにだけ入る小さなデバッグ API** を用意し、
LLM / エージェントが adb 経由で

```
状態を見る → フリックを送る → 結果を見る → 回帰テストとして残す
```

を同じインターフェースで回せるようにしている。

- アプリ側: `android/app/src/debug/`（release には入らない）
- ホスト側: `scripts/nayuta/nayuta`（Python 3 標準ライブラリのみ）
- テストケース: `tests/ui/*.json`

## 1. なぜ HTTP なのか

- キーボードは Canvas 描画なので、View 階層を読んでもキーが分からない
- 画面座標をエージェントに計算させると、端末・密度・回転で壊れる
- 文字列と意味（キー・方向・アクション）で操作できた方がデバッグしやすい
- `curl` でも叩けるので、特定のエージェント製品に依存しない

MCP ではなく素の HTTP + JSON にしてある。MCP クライアントから使いたい場合は、
`/v1/call` を薄くラップするだけで済む（プロトコルを増やしていない）。

## 2. 有効になる条件

| 条件 | 内容 |
|---|---|
| ビルド | **debug ビルドのみ**。`src/debug/AndroidManifest.xml` で Application を差し替え |
| 権限 | **追加なし**。TCP ではなく abstract UNIX ソケットなので `INTERNET` も不要 |
| 待ち受け | `localabstract:nayuta_debug` |
| アクセス | `adb forward` 経由のみ（他アプリからは直接届かない） |

release APK のサイズ・権限・挙動は変わらない。

### release と同居させる

debug は `com.nayuta.ime.debug` という別パッケージで入るので、release を残したまま
同じ端末に入れられる。以前は同じ applicationId だったため、署名が違うぶん
`adb install` が `INSTALL_FAILED_UPDATE_INCOMPATIBLE` で失敗し、release を消してから
入れ直す必要があった。

| ビルド | applicationId | 表示名 | デバッグ API |
|---|---|---|---|
| release | `com.nayuta.ime` | Nayuta | 無し |
| debug | `com.nayuta.ime.debug` | Nayuta (debug) | 有り |

- `namespace` は `com.nayuta.ime` のままなので、JNI のエントリポイント名
  （`Java_com_nayuta_ime_rust_*`）と Manifest の相対クラス名は変わらない
- 学習データ・設定（`filesDir`）はパッケージごとに独立する。debug 側は学習し直し
- **両方の IME を同時には使えない**。デバッグ API は debug の IME が選択されている
  ときだけ動くので `nayuta start` は debug に切り替える。普段使いへ戻すときは
  `adb shell ime set com.nayuta.ime/.NayutaImeService`
- CLI の既定パッケージは debug。release 側を触るときは `NAYUTA_PACKAGE=com.nayuta.ime`
- ローカルの keystore 無しでビルドした release APK は debug 署名になるため、配布 APK
  とは入れ替えできない（別パッケージの debug とは無関係の落とし穴）

## 3. 起動

```bash
# 1) ビルドしてインストール
bash scripts/android/build.sh assembleDebug
adb install -r android/app/build/outputs/apk/debug/app-debug.apk

# 2) IME を有効化して接続（テスト入力画面も開く）
./scripts/nayuta/nayuta start
```

`start` がやること:

1. `adb devices` で端末を確認
2. パッケージが無ければ debug APK をインストール
3. `adb shell ime enable com.nayuta.ime.debug/com.nayuta.ime.NayutaImeService`
4. `adb shell ime set com.nayuta.ime.debug/com.nayuta.ime.NayutaImeService`
5. `TestInputActivity` を開く（個人情報を含むアプリを使わないため）
6. `adb forward tcp:8765 localabstract:nayuta_debug`
7. `/v1/doctor` が通るまで待つ

```bash
./scripts/nayuta/nayuta status   # 検査だけ（変更しない）
```

### 手動で繋ぐ場合

```bash
adb forward tcp:8765 localabstract:nayuta_debug
curl -s http://127.0.0.1:8765/v1/state | python3 -m json.tool
```

## 4. CLI

```bash
./scripts/nayuta/nayuta guide
```

| コマンド | 内容 |
|---|---|
| `start` / `status` | 接続・IME の有効化と検査（`start --hero` で撮影用レイアウト） |
| `state` | IME の状態（reading / candidates / editor） |
| `keyboard` / `keys` | 現在のキー配列（矩形・出力） |
| `flick KEY DIR` | フリックを本物のタッチとして送る |
| `tap KEY` / `long-press KEY` / `double-tap KEY` | タップ・長押し・ダブルタップ |
| `type TEXT` | 読みを直接入力（UI を介さない） |
| `press ACTION` | `CONVERT` / `DELETE` / `ENTER` / `CURSOR_LEFT` など |
| `set-reading TEXT` | 読みの置き換え（セットアップ用） |
| `commit` / `clear` | 確定・破棄 |
| `select N` | 候補の選択 |
| `segment left\|right` | 単語モードの区切り調整 |
| `convert READING` | 変換エンジン単体（候補と所要 ms） |
| `settings` | 設定の表示・変更 |
| `wait --until k=v` | ライブ変換などの非同期完了待ち |
| `shot` | キーボードの PNG（`--full` で全画面） |
| `log` | 直近のデバッグ操作（`--app` で logcat） |
| `open [--hero]` | テスト入力画面を開く（`--hero` で入力欄をキーボード直上へ） |
| `case FILE` / `test DIR` | テストケースの実行 |
| `flicktype TEXT` | ひらがなをフリック列に開いて流す（下記） |
| `call TOOL JSON` | 任意のツール呼び出し |
| `build` / `install` | Gradle / インストール |

### 例

```bash
# かなフリック
nayuta flick か down          # こ
nayuta flick わ up            # ん
nayuta state

# 機能キー
nayuta tap 変換
nayuta select 0

# 閾値の確認（18dp 未満はタップ扱い）
nayuta flick か down --distance-dp 5    # か のまま
nayuta flick か down --distance-dp 40   # こ

# 長押し削除
nayuta long-press ⌫ --hold-ms 800

# 変換エンジンだけ
nayuta convert きょうはいいてんき
```

### ひらがなをまとめて打つ（`flicktype`）

`scripts/nayuta/flicktype` は、ひらがなを 1 文字ずつ（キー, 方向）に開いて
`/v1/run_case` にまとめて流す。1 回の往復で、端末側は本物のタッチとして順に叩く。

```bash
./scripts/nayuta/flicktype にほんご              # 未確定のまま読みを置く
./scripts/nayuta/flicktype --dry-run えんじん     # ステップを出すだけ（端末を触らない）
./scripts/nayuta/flicktype --convert きょうはいいてんき   # 変換して確定まで
./scripts/nayuta/flicktype --commit にほんご      # 読みをそのまま確定
./scripts/nayuta/flicktype --clear-editor こんにちは  # 入力欄のテキストも消してから
./scripts/nayuta/flicktype --slow にほんご       # ゆっくり（待ち 120ms・押下 50ms）
./scripts/nayuta/flicktype --slow --delay-ms 200 --hold-ms 60 にほんご    # 間隔を詰める／伸ばす
./scripts/nayuta/flicktype --selftest            # 変換表の自己テスト
printf 'かんじ\n' | ./scripts/nayuta/flicktype     # 標準入力から
```

- 濁点・半濁点・小書きは「直前の文字 + `DAKUTEN` / `HANDAKUTEN` / `SMALL`」に開く
  （小゛キーの 左 / 右 / 上 と同じ）。`が` = `flick か center` + `press DAKUTEN`。
- 打っている間だけ `live_delay_ms` を 0 にして、読みが勝手に漢字にならないようにする。
  打ち終わりに元の値へ戻す（`--keep-live` で触らない）。
- キーボードが英数・数字モードなら、かなへ切り替えてから打つ。
- 打てるのは かな・カタカナ・`ー`・`〜`・`、。！？…`・`（）` だけ。漢字・英数字・空白は
  `--skip-unknown` を付けない限りエラーにする（読みではなく、打つキーが無いため）。
- `--slow` で「人が打つくらい」の速さになる。キーとキーの間に `wait` を挟み、
  フリックの押下時間を伸ばす（既定は待ち 120ms・押下 50ms、`--delay-ms` / `--hold-ms` で
  上書き）。`--convert` / `--commit` のときは変換キーの前にも同じ待ちを入れる。
  画面収録やデモで「一気に打ち込まれた」ように見せたくないときに使う。
  `にほんご` を打ったときの目安: オプション無し 180ms / `--slow` 840ms /
  `--slow --delay-ms 60` 575ms / `--slow --delay-ms 200` 1170ms。
- 打ち終わりに読みが一致したかを検証する（`PASS` / `FAIL` と `elapsed_ms` を表示）。

### 撮影用のレイアウト（`open --hero`）

LP のヒーローなど、入力中の文字とキーボードを 1 枚に収めたいとき:

```bash
./scripts/nayuta/nayuta start --hero            # 接続して撮影用レイアウトで開く
./scripts/nayuta/nayuta open --hero --field-lines 1   # 入力欄を 1 行に
./scripts/nayuta/nayuta open                    # 通常のレイアウトへ戻す
```

- 説明文を消し、入力欄を画面下（キーボードの直上）へ寄せる。入力欄の高さは
  `--field-lines`（既定は `--hero` で 2 行、通常は 6 行）。
- 生の intent: `adb shell am start -n com.nayuta.ime/.TestInputActivity --es hero 1 --ei field_lines 2`
- 画面を開き直すと `onNewIntent` → `recreate()` でレイアウトを作り直す。
- この画面は開いたときに自分でキーボードを出す（フォーカスだけでは出ないことがある）。

### 送信アクションを持つ入力欄（`open --ime-action`）

Discord のように「複数行の入力欄へ送信アクションを宣言する」アプリを再現する:

```bash
./scripts/nayuta/nayuta open --ime-action send
```

- 入力欄は複数行のまま `imeOptions` に `IME_ACTION_SEND` を立てる。この欄では
  Enter（↵）が**改行**になり、送信は実行されない（#72 の回帰確認）。
- 値は `send` / `search` / `done` / 指定なし（`IME_ACTION_NONE`）。
- 生の intent: `adb shell am start -n com.nayuta.ime/.TestInputActivity --es ime_action send`

## 5. HTTP API

ベース: `http://127.0.0.1:8765`

### 観測

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/v1/ping` | 疎通確認 |
| GET | `/v1/state` | IME + キーボード + サーバの状態 |
| GET | `/v1/keyboard` | キー配列（ラベル・出力・矩形） |
| GET | `/v1/doctor` | 自己診断（問題と修正手順） |
| GET | `/v1/settings` | 設定 |
| GET | `/v1/log` | 直近 200 件の操作履歴 |
| GET | `/v1/screenshot.png` | キーボードの PNG |

### 操作

すべて `POST`、body は JSON。成功時は `{"ok": true, "data": {...}}`。

```jsonc
// フリック（キーはラベル or "row,col" or {row,col}）
POST /v1/flick  {"key": "か", "direction": "down"}
POST /v1/flick  {"key": "か", "direction": "down", "distance_dp": 40, "hold_ms": 0}

// タップ・長押し・ダブルタップ・スワイプ・ロールオーバー（2本指）
POST /v1/tap         {"key": "変換"}
POST /v1/long_press  {"key": "⌫", "hold_ms": 800}
POST /v1/double_tap  {"key": "、。"}
POST /v1/swipe       {"key": "Space", "dx_dp": -60, "dy_dp": 0, "steps": 6}
POST /v1/rollover    {"first_key": "t", "second_key": "h"}

// UI を介さない入力（速いセットアップ）
POST /v1/type        {"text": "きょうはいいてんき"}
POST /v1/press       {"action": "CONVERT"}
POST /v1/set_reading {"text": "あい"}

// 変換・候補
POST /v1/commit      {}
POST /v1/clear       {}
POST /v1/select      {"index": 0}
POST /v1/segment     {"direction": "left"}
POST /v1/convert     {"reading": "きょうはいいてんき", "context": ""}
POST /v1/segments    {"reading": "きょうはいいてんき"}

// 設定・待機・画面
POST /v1/settings    {"live_delay_ms": 0, "english": true, "auto_capitalize": false, "double_space_period": true, "space_swipe_cursor": true, "delete_swipe_word": true, "english_prediction": true, "alphabet_toolbar": true, "auto_switch_input_type": true, "alphabet_layout": 0, "user_dict_auto_learn": true, "user_dict_prefer_top": true}  # 0=QWERTY / 1=12キーフリック / 2=Dvorak
POST /v1/wait        {"until": {"reading": "こ"}, "timeout_ms": 3000}
POST /v1/wait        {"ms": 500}
POST /v1/open_editor {}
POST /v1/run_case    { ...テストケース... }

// 汎用（ツール名を文字列で渡す）
POST /v1/call        {"tool": "flick", "args": {"key": "か", "direction": "down"}}
```

### 状態 JSON

```jsonc
{
  "ime": {
    "running": true,
    "state": "COMPOSING",        // IDLE / COMPOSING / CONVERTING
    "reading": "こ",
    "cursor": 1,
    "livePreview": null,
    "candidates": [],
    "selected": 0,
    "mode": "KANA",              // KANA / ALPHABET / NUMBER / SYMBOL / SYMBOL_2
    "shift": false,
    "shiftState": "OFF",         // OFF / ON / CAPS_LOCK
    "englishCandidates": [],
    "segment": { "active": false, "bounds": [], "candidates": [], "selected": [], "index": 0 },
    "editor": {
      "connected": true,
      "package": "com.nayuta.ime",
      "text": "",
      "selectionStart": 0
    }
  },
  "keyboard": { "attached": true, "laidOut": true, "width": 1080, "height": 760, "threshold_px": 54, "key_count": 18 },
  "server": { "version": "1", "pid": 12345 }
}
```

### エラー

```json
{
  "ok": false,
  "error": {
    "code": "no_keyboard",
    "message": "キーボードが表示されていません",
    "hint": "エディタにフォーカスして Nayuta のキーボードを表示してください",
    "fix": ["nayuta open", "nayuta doctor --fix"]
  }
}
```

`fix` に具体的なコマンドを入れてあるので、エージェントはそのまま実行できる。

## 6. フリックの UI テスト

`flick` は `adb shell input tap` ではなく、**アプリ内で `MotionEvent` を合成**して
`FlickKeyboardView.dispatchTouchEvent` に流す。したがって

```
hitTest → directionFor（18dp の閾値）→ emit → Listener → IME の状態遷移
```

という実際の入力経路を通る。座標はキーの矩形から計算するので、
端末の画面サイズ・密度・回転に依存しない。

再現できるもの:

| 操作 | 実装 |
|---|---|
| タップ | DOWN → UP（同じ座標） |
| フリック | DOWN → MOVE ×2 → UP（方向へ 56dp） |
| 閾値未満 | `distance_dp` を 5 などにして CENTER のまま |
| 長押し | DOWN → 実時間で待つ → UP（`LONG_PRESS_MS = 400`） |
| 長押しの連続削除 | 実時間で待つので Handler の repeat も動く |
| ダブルタップ | DOWN/UP を 2 回（`DOUBLE_TAP_MS = 300` 以内） |

注意: `View.dispatchTouchEvent` への直接注入なので、**ウィンドウ層のタッチ配送**
（ディスプレイのタッチイベント → WindowManager → ViewRootImpl）は検証しない。
そこまで見たい場合は `adb shell input swipe` を併用する。

同じ経路は Robolectric でも検証している（実機不要）。

```bash
bash scripts/android/build.sh testDebugUnitTest
# com.nayuta.ime.keyboard.FlickKeyboardViewTest
#   か↓→こ / 5 方向 / 閾値未満はタップ / 機能キー / ダブルタップ
```

`FlickKeyboardView` を実際にレイアウトして `MotionEvent` を流すので、
キー配列を変えたときの回帰は CI で落ちる。

## 7. テストケース

`tests/ui/*.json`。1 ファイル = 1 ケース。

```json
{
  "name": "かなフリックで こんにちは",
  "steps": [
    {"set": {"live_delay_ms": 0}},
    {"clear": true},
    {"flick": "か", "direction": "down"},
    {"expect": {"reading": "こ"}}
  ]
}
```

```bash
nayuta test tests/ui
nayuta test tests/ui --filter flick
nayuta case tests/ui/01_flick_kana.json --json
```

形式の詳細は [tests/ui/README.md](../tests/ui/README.md)。

### ケースが失敗したとき

`--json` を付けると、どのステップのどのフィールドが期待と違うかが返る。

```json
{
  "name": "かなフリック",
  "passed": false,
  "steps": 5,
  "failures": [
    {"step": 4, "action": "flick た left", "field": "reading", "expected": "こんにちわ", "actual": "こんにちは"}
  ]
}
```

## 8. エージェント向けワークフロー

```bash
# 変更したら
nayuta install            # assembleDebug + adb install
nayuta start              # IME 有効化 + 画面 + 疎通
nayuta test tests/ui      # 既存の回帰
nayuta flick か down      # 個別に触って state を見る
nayuta shot               # 見た目を確認（PNG）
```

状態がおかしいときは `nayuta doctor`。`problems` と `fix` に原因と次の一手が出る。

## 9. トラブルシューティング

| 症状 | 原因 / 対処 |
|---|---|
| `デバッグサーバに接続できません` | `adb forward` が切れている。`nayuta start` |
| `キーボードが表示されていません` | エディタにフォーカスがない。`nayuta open` |
| `IME が起動していません` | Nayuta が入力方法に選ばれていない。`nayuta doctor --fix` |
| フリックしても何も起きない | キーボードのモードが違う。`nayuta keys` でラベルを確認 |
| `キーが見つかりません` | そのモードに無いキー。`nayuta keyboard` で一覧 |
| 候補が出ない | アセット（辞書・モデル）が APK に入っているか確認 |

## 10. 制約

- IME の入力ビューは**エディタにフォーカスがある間だけ**存在する
- `editor.text` はアプリ側の入力欄なので、ケースをまたぐと蓄積する
- 変換候補の中身は辞書・モデルに依存する
- debug ビルドのみ。リリースには一切入らない
