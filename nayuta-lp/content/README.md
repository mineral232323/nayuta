# 文面の置き場所

LP の文言はすべて `content/copy.mjs` にあります。HTML（`index.html` / `privacy.html` / `terms.html`）は
`*.template.html` と `content/copy.mjs` から生成されるので、**HTML を直接直しても次の生成で上書きされます**。

```
content/copy.mjs        文面（ここだけ直せばよい）
index.template.html     トップの構造（{{ }} の差し込み位置）
legal.template.html     privacy.html / terms.html の共通の構造
scripts/render-copy.mjs 生成スクリプト（copy.mjs + テンプレート → HTML）
scripts/lib/template.mjs  {{ }} を埋める小さなエンジン
scripts/lib/font-url.mjs  ページの文字だけを切り出す Google Fonts の URL を作る
```

## 直し方

```bash
# 1. content/copy.mjs の文言を直す
# 2. 生成して確認する
npm run copy        # index.html / privacy.html / terms.html を作り直す
npm run dev         # predev が先に生成する（http://localhost:5173/）
npm run build       # prebuild が先に生成する（dist/ に 3 ページ出る）
```

`content/copy.mjs` は値が HTML としてそのまま入ります（`<span class="muted">` や `<br>` も書ける）。
配列は `{{#each}}` で並ぶので、行を足せばそのまま増えます（候補リスト・メモ・機能カードの画像・
対応 OS の手順・フッターの列など）。

## 触るときの約束（このページの検査に通すため）

- 見出しは名詞で終える、ボタンは「動詞＋目的語」（`ダウンロード` だけにしない）
- 1 画面 1 つの主張。見出しの灰色の半分（`h2sub` など）は独立した一文にする
- 数字は事実だけ。推測値を書かない（`93.67%`、`950,827`、`38.15% → 52.05%` はリポジトリ由来）
- 用例の文（メモ・候補）を変えたら、候補の並びと `aria-label`（`convert.windowAria`）も合わせる
- `nav.cta` と `hero.download` と `close.cta` は同じ文言にしておく（ページ全体で主ボタンを 1 つに保つ）

## 検査

```bash
node ~/.agents/skills/design-taste-frontend/scripts/copy-lint.mjs index.html --kind software
```

`0 FAIL, 0 WARN` が現在の状態です。文面を変えたらここも通してください。

## 文言以外に効くもの

- `site.version`（と `hero.pillVersion` / `download.release.version`）は 1 か所の `version` から作っています
- `download.actions` は「この端末は Android / Linux / Windows か」で主ボタンの文言を差し替える表です
  （`?os=linux` を付けると別の端末の見え方を確認できます）
- 併設ページの小節は `legal.privacy.blocks` / `legal.terms.blocks`（`h2` と `p` と `list` の組み合わせ）
