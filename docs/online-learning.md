# 確定履歴からの意味ベクトル・基礎コスト学習（`SemanticLearner`）

「自分の癖」だけを端末内で学習する仕組み。 設計と経緯は
[stage1-semantic-learning.md](stage1-semantic-learning.md) を参照。

v2 Hybrid 以降、学習は **Stage 1（`nayuta-decoder`）のスコアに直接効く**。
Stage 1 は前後最大 4 語の `ruri-v3` 128 次元ベクトルから文脈ベクトル `c` を作って
いるので、それを教師信号にして語側のベクトルとコストを更新する。 BERT の逆伝播は
端末で回さない。

## 何を学習するか

語 `(読み, 表記)` ごとに 2 つを持つ。

| 量 | 意味 | 効き方 |
| --- | --- | --- |
| `delta_v`（128 次元） | 意味ベクトルの差分 | 静的ベクトルを持つ語は `normalize(v0 + dv)`、持たない語は `dv / max(\|dv\|, 0.35)` |
| `delta_cost`（Mozc 単位） | 基礎コストの差分 | `word_cost + delta_cost`（`1..16000` にクランプ） |

同じデータ構造で、**未知語の意味獲得**（`v0 = 0`）と**既知語のコーパス偏り補正**
（`v0 ≠ 0`）の両方を扱う。

## いつ動くか

**誤り駆動**。 1 位以外を選び直したとき（訂正）だけ更新する。

- `chosen > 0`（訂正）
  - 濃い文脈（`gamma > 0.05`）: 意味ベクトルを回す。
    類似度マージン `m = c·v~win - c·v~lose` からヒンジ減衰
    `g = clamp(1 - m / 0.60, 0, 1)` を掛け、既に勝っている文脈では回さない。
    ```
    dv_win  ← clip_norm((1 - 0.01) dv_win  + 0.35 * gamma * g * c,  R)
    dv_lose ← clip_norm((1 - 0.01) dv_lose - 0.35 * 0.35 * gamma * g * c, 0.8)
    ```
  - 基礎コストは必ず動かす。 文脈が濃いほど控えめ。
    ```
    eta_b = 280 * (1 - 0.65 * gamma)
    db_win  ← clamp((1 - 0.02) db_win  - eta_b,  [-1200, +800])
    db_lose ← clamp((1 - 0.02) db_lose + 0.35 * eta_b, [-1200, +800])
    ```
- `chosen == 0`（1 位のまま確定）
  - 既知語なら**何もしない**（エコーチェンバー防止。書き込みも発生しない）。
  - 静的ベクトルを持たない語だけ、`pos_count < 5` かつ `gamma >= 0.25` の間
    正例 EMA（学習率 `0.25`）で初期ベクトルを育てる。

`|delta_v|` の上限は既知語 `1.2` / 未知語 `1.5` / 負例 `0.8`。 負例が読みそのままの
ひらがな（未変換）のときは押し返さない。

### 読みそのままのひらがな

`星街すいせい` の `すいせい` のように、**読みのままのひらがなが正解**の人名がある。

- 選び直された訂正（`chosen > 0`）なら、ひらがなも `(読み, 表記)` として学習する。
  `.nv2b` のエッジではなく t13n の合成で候補に出る表記なので、**動的エッジ**として
  自分のコスト（既定 `4200` + `delta_cost`）でラティスへ立てる。
- 1 位のまま確定しただけのひらがなは、変換していないだけなので何もしない
  （ウォームアップにも負例にも回さない）。
- 1 位がひらがなで別表記を選んだ場合も、ひらがな側は押し返さない。

「常にひらがなで出したい」は学習の副作用ではなくユーザー辞書で固定するのが確実だが、
数回の訂正でも `delta_cost` が下限 `-1200` まで動いて定着する。

## Stage 1 への入り方（`DecodeOverlay`）

`.nv2b` は `mmap` のまま不変。 学習結果は `DecodeOverlay` にだけ載せる。

- 語のベクトルは `unit_rows`（正規化済み）に並べ、`sem_id = static_vocab + row` の
  **仮想 ID** で指す。 静的語彙の範囲を広げないので、Int8 SIMD カーネル
  （`0..vocab` 専用）は無変更のまま、仮想分だけ `f32` 内積で埋める。
- 既知語はラティスの `word_cost` と `sem_id` を差し替え、辞書に無い語は合成エッジ
  （`surface_id = -2`）としてラティスへ足す。 読みスパンの上限も学習語の長さまで広げる。
- 辞書外の語を動的エッジにするのは、**実際に選ばれたことのある語**だけ
  （`pos_count > 0` または `delta_cost < 0`、もしくはユーザー辞書にある語）。
  敗者として記録されただけの候補は注入しない。
- 左文脈の分割（`encode_left_context`）も学習語を 1 トークンとして拾う。
- 表記揺れの意味タイイング（`tie_orthographic_variants`）からは仮想ベクトルを外し、
  かな／漢字の使い分けも文脈で競わせる。

学習の反映は `UserDictionary` と `SemanticLearner` から作る `Arc<DecodeOverlay>` を
作り直すだけで、変換時はロックを取らない。 作り直すのは次の瞬間だけ。

1. エンジン初期化
2. 学習の更新・インポート・リセット
3. ユーザー辞書の追加・削除・品詞変更・インポート・全消去（削除は学習側も連動削除）
4. `online_learning` / `user_dict_prefer_top` の切り替え

ユーザー辞書語も同じオーバーレイに載るので、`.nv2b` に無い登録語
（`なゆた` → `那由多`）が文中で 1 語として分割される。

## 学習タイミング（前後文脈）

日本語は SOV なので、先頭文節の手がかりは後ろの文節にある。 文節確定時は各文節 `i` を

- 左文脈 = 周辺文脈 + 確定済みの前方文節
- 右文脈 = 後続文節 + カーソル後ろのテキスト

で学習する（`Converter::learn_with_right_context`）。 旧 v1 の BERT 入力窓だった
「候補 8 件で打ち切り」は廃止し、文節候補メニューの全件（`SEGMENT_MENU_CANDIDATES`）
から選んだ位置をそのまま学習する。

## 保存形式

`<data_dir>/semantic_learner.json`（一時ファイル + `sync_all` + rename の原子的更新）。

```json
{
  "type": "nayuta-semantic-learner",
  "version": 1,
  "dim": 128,
  "updateCount": 14,
  "entries": [
    {
      "reading": "きしゃ",
      "surface": "汽車",
      "deltaCost": -106.4,
      "dvF16": "00003432bc18...",
      "posCount": 2,
      "negCount": 0,
      "updatedAt": 1766472000123
    }
  ]
}
```

- ベクトルは IEEE-754 `f16` の 16 進文字列（128 次元で 512 文字/語）。 零ベクトルなら
  `dvF16` 自体を省略する。 外部クレート不要で、Int8 量子化のような丸め潰れも起きない。
- 上限 `MAX_ENTRIES = 4096`。 超過時は `updatedAt` の古い順に 1/16 ずつ捨てる。
- 旧 `nayuta-choice-learner`（`choice_learner.json`）は、初回起動時または
  `import_json` 時に選択回数から初期 `deltaCost` へ**片道移行**する（元ファイルは残す）。
  旧 v1 `nayuta-online-learner`（`scorer.onnx` の `phi` 依存）は従来どおり拒否する。
- 公開 API（`online_update_count` / `reset_online_learning` /
  `export_online_learning_json` / `import_online_learning_json`）、デーモン RPC、
  CLI（`nayuta-cli learning export|import|reset`）、JNI のシグネチャは変えていない。

## 効果の確認

- 文脈つき: `きしゃにのる` で `記者` → `汽車` に選び直すと、以降の同系文脈では
  `汽車` が 1 位になる。 `新聞のきしゃ` のような別文脈は `記者` のまま。
- 文脈なし: `さいとう` 単発で `斎藤` → `齋藤` を 2〜3 回選ぶと、ベクトルを汚さずに
  基礎コストだけで既定順位が入れ替わる。
- 無修正確定: 既知語を 1 位のまま何度確定しても学習回数は増えず、書き込みも起きない。

## 学習しない欄（プライバシー）

次の欄では `UserDictionary` にも `SemanticLearner` にも**一切書き込まない**。

| 条件 | 判定 |
| --- | --- |
| パスワード欄（`TYPE_TEXT_VARIATION_PASSWORD` / `WEB_PASSWORD` / `VISIBLE_PASSWORD` / `TYPE_NUMBER_VARIATION_PASSWORD`） | `EditorContext.isPassword` |
| アプリが学習禁止を宣言（`EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING`） | `EditorContext.noPersonalizedLearning` |
| `TYPE_TEXT_FLAG_NO_SUGGESTIONS` | `privateOrNoSuggestions` |
| URL・メール欄 | `fieldKind == URI / EMAIL` |

Rust 側にも `SessionAction::inhibit_learning`（`#[serde(default)]`）と
`Session::set_learning_inhibited` があり、Android は `isSensitiveField()` の結果を
`nativeProcessActionJson` の第 6 引数で渡す。 機密欄では `auto_user_dict` も
`online_learning` も両方止まる。

外部送信は行わない（すべて端末内）。

## ログ

読みや変換結果を含むログ（`NayutaSeg` / `NayutaOnline` / `NayutaCursor`）は
`Logging.d` 経由で **debug ビルドだけ**に出す。 release では `Logging.isVerbose` が
false になり、メッセージの文字列連結も行わない。 例外のスタックトレース
（`Log.e`）だけは常に残すが、読みを含む文面は `Logging.d` 側へ移してある。

## 既知の制約

- 学習するのは文節モードの確定時と、全文候補の直接選択時
- 文脈は「確定前のカーソル前テキスト + 確定文内の前方文節 / 後続文節 + カーソル後テキスト」
- バンドルを差し替えて `dim` が変わった場合、`semantic_learner.json` は `dim` 不一致で
  取り込まず、空の状態から始める（学習し直しになる）
- Stage 2（`SurfaceRefiner`）は凍結 BERT なので、1 回目の訂正では元の表記を
  押し戻すことがある。 2〜3 回一貫して選ぶと Stage 1 の差が Stage 2 を上回る
