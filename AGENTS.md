# For AI agents

Nayuta は Android IME（Kotlin）＋ BERT 変換器（Python）のリポジトリ。

## まず読む

- [README.md](README.md) — 全体像・ビルド・精度
- [docs/debug-bridge.md](docs/debug-bridge.md) — 端末をデバッグするための API と CLI
- [docs/design.md](docs/design.md) — 変換パイプラインの設計

## ビルドとテスト（端末なしでできること）

```bash
bash scripts/android/build.sh assembleDebug
bash scripts/android/build.sh testDebugUnitTest   # JSON / HTTP / フリック判定 / キーボード UI（Robolectric）
bash scripts/android/build.sh lintDebug
```

JDK と SDK はリポジトリ内（`.cache/jdk21` / `.android-sdk`）にある。
`scripts/android/build.sh` が環境変数を設定するので、直接 `gradlew` を叩かなくてよい。

## 端末で動かしながらデバッグする

debug ビルドには端末内デバッグ API が入る（release には入らない・権限追加なし）。
`adb` で繋がった端末があるとき:

```bash
./scripts/nayuta/nayuta start          # ビルド済み APK を install 済みなら IME 有効化 + 接続
./scripts/nayuta/nayuta state          # 未確定の読み・候補・エディタの状態
./scripts/nayuta/nayuta keyboard       # 今のキー配列（ラベル・出力・矩形）
./scripts/nayuta/nayuta flick か down  # 本物のタッチとしてフリックを送る
./scripts/nayuta/nayuta test tests/ui  # 回帰テスト
```

- キーはラベル（`か` / `変換` / `⌫`）か `"row,col"` で指定する
- `direction` は `center` / `up` / `down` / `left` / `right`
- `--distance-dp` を小さくすると「閾値未満＝タップ」を再現できる
- 状態がおかしいときは `nayuta doctor`（`problems` と `fix` が出る）
- 画面は `nayuta shot`（キーボード） / `nayuta shot --full`（全画面）

生の API は `http://127.0.0.1:8765/v1/...`。詳細は
[docs/debug-bridge.md](docs/debug-bridge.md)。

## 変更するときの約束

- コードコメントとドキュメントは日本語で書く
- キーボード配列は `keyboard/KeyboardLayouts.kt` の表だけを触る
- 変換エンジンの差し替え点は `converter/Converters.kt` の 1 箇所
- 入力・変換の状態遷移は `NayutaImeService` に閉じる
- 新しい UI 挙動を足したら `tests/ui/` にケースを足す
