#!/usr/bin/env node
// content/copy.mjs（文面）と *.template.html（構造）から、公開する HTML を生成する。
//   index.html / privacy.html / terms.html
//   npm run copy      … 生成だけ
//   npm run build|dev … 先に自動で走る（package.json の prebuild / predev）
// 生成物は直接編集せず、文面は content/copy.mjs、構造は *.template.html を直すこと。
// フォントのサブセット URL は 3 ページの本文から毎回作り直す（scripts/lib/font-url.mjs）。
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { render } from './lib/template.mjs';
import { fontUrl, pageText } from './lib/font-url.mjs';
import { copy } from '../content/copy.mjs';

const path = (p) => fileURLToPath(new URL(`../${p}`, import.meta.url));
const banner = [
  '<!-- このファイルは生成物です。文面は content/copy.mjs、構造は *template.html を直して `npm run copy`。',
  '     直接編集しても次の生成で上書きされます。 -->',
].join('\n');

const pages = [
  { out: 'index.html', template: 'index.template.html', data: copy },
  { out: 'privacy.html', template: 'legal.template.html', data: { ...copy, page: copy.legal.privacy } },
  { out: 'terms.html', template: 'legal.template.html', data: { ...copy, page: copy.legal.terms } },
];

const rendered = pages.map(({ out, template, data }) => {
  try {
    const html = render(readFileSync(path(template), 'utf8'), data);
    const left = html.match(/\{\{[^}]*\}\}/);
    if (left) throw new Error(`${out}: 未処理の差し込みが残っています: ${left[0]}`);
    return { out, html };
  } catch (error) {
    console.error(`render-copy: ${error.message}`);
    process.exit(1);
  }
});

// 3 ページぶんの文字をまとめて 1 本のフォント URL にする（どのページも同じフォントを読む）
const url = fontUrl(rendered.map(({ html }) => pageText(html)));

for (const { out, html } of rendered) {
  const doctype = '<!doctype html>';
  let body = html.replaceAll('__FONT_URL__', url);
  body = body.startsWith(doctype) ? `${doctype}\n${banner}${body.slice(doctype.length)}` : `${banner}\n${body}`;
  writeFileSync(path(out), body);
  console.log(`render-copy: ${out}（${body.length.toLocaleString()} 文字）`);
}
