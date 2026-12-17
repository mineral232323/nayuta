#!/usr/bin/env node
// 生成済みの 3 ページからフォント URL を作り直して表示する（確認用）。
// 実際の差し込みは npm run copy（scripts/render-copy.mjs）が自動で行う。
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { fontUrl, pageText } from './lib/font-url.mjs';

const read = (p) => fileURLToPath(new URL(`../${p}`, import.meta.url));
const pages = ['index.html', 'privacy.html', 'terms.html'].map((p) => {
  try {
    return pageText(readFileSync(read(p), 'utf8'));
  } catch {
    return '';
  }
});
console.log(fontUrl(pages));
