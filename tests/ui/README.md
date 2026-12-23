# UI テストケース

`nayuta test tests/ui` で、端末上のデバッグサーバに順番に送られる。
JSON 1 ファイル = 1 ケース。実機のキーボードを**本物のタッチイベント**で叩く。

## 形式

```json
{
  "name": "表示名",
  "steps": [
    {"set": {"live_delay_ms": 0}},
    {"clear": true},
    {"flick": "か", "direction": "down"},
    {"expect": {"reading": "こ"}}
  ]
}
```

### ステップに書ける操作

| キー | 意味 |
|---|---|
| `flick` | 文字列（キーのラベル）または `{"row":1,"col":1}`。`direction` は center/up/down/left/right |
| `flick.distance_dp` | フリックの距離。18dp 未満はタップ扱いになる（閾値のテスト） |
| `flick.hold_ms` | 押し続ける時間 |
| `tap` / `long_press` / `double_tap` | キーのタップ・長押し・ダブルタップ |
| `swipe` | `{"swipe": {"key": "⌫", "dx_dp": -40, "dy_dp": 0, "steps": 5}}`。キーに指を置いて滑らせる（`⌫` の左スワイプ等） |
| `type` | 読みを直接入れる（UI を介さない） |
| `press` | `CONVERT` / `DELETE` / `ENTER` / `CURSOR_LEFT` / `LIVE_CONVERT` など |
| `set_reading` | 読みを置き換える（セットアップ用） |
| `select` | 候補の index |
| `segment` | `left` / `right`（単語モードの区切り調整） |
| `set` | 設定（`live_delay_ms` / `english` / `key_height` / `theme` / `number_row` / `auto_capitalize` / `double_space_period` / `space_swipe_cursor` / `delete_swipe_word` / `english_prediction` / `alphabet_toolbar` / `auto_switch_input_type` / `alphabet_layout` / `kana_layout` …） |
| `wait` | `{"ms": 500}` または `{"until": {"state": "CONVERTING"}, "timeout_ms": 5000}` |
| `reset` / `clear` / `commit` | 未確定の破棄・確定 |
| `clear_editor` | 入力欄のテキストも消す。ケースをまたいでも「消えたこと」を検証できる |
| `open_editor` | テスト入力画面を開く。`{"hero": true, "field_lines": 2}` で撮影用レイアウト、`{"ime_action": "send"}` で送信アクション付きの入力欄 |

### 期待値

`{"expect": {...}}` は直前の操作の後に評価される。操作と同じステップに書いてもよい。

| フィールド | 内容 |
|---|---|
| `reading` / `reading_length` | 未確定の読み |
| `state` | `IDLE` / `COMPOSING` / `CONVERTING` |
| `mode` | `KANA` / `ALPHABET` / `NUMBER` / `SYMBOL` / `SYMBOL_2` |
| `shift` | `true` / `false`（Shift ON または CapsLock 中なら `true`） |
| `candidates` / `candidate0` / `candidate_count` / `selected` | 変換候補 |
| `cursor` | 読みの中のカーソル位置 |
| `segment_count` / `segment_active` | 単語ごとの変換 |
| `editor_text` / `editor_contains` / `editor_not_contains` | アプリ側の入力欄 |

比較演算子も使える: `{"reading_length": {"gt": 0, "lt": 10}}`、
`{"state": {"not": "IDLE"}}`、`{"editor_text": {"contains": "こんにちは"}}`。

## 注意

- ケースは端末の設定を変更する（`live_delay_ms` など）。デバッグ用端末で実行する。
- 英字の並びに依存するケースは `set` で `alphabet_layout` を明示する
  （`0=QWERTY` / `1=12キーフリック` / `2=Dvorak`）。前のケースの設定が残るため。
- `editor_text` はアプリの入力欄の内容なので、ケースをまたぐと蓄積する。
  `clear_editor` を使うと入力欄も空にできる。
  基本は `reading` を見て、エディタは `editor_contains` / `editor_not_contains` で確認する。
  消えたことを見たいとき（例: 最後の 1 文字の削除）は `editor_not_contains` を使う。
- 変換候補の中身は辞書・モデルに依存する。個数や「空でない」で見るのが安全。
