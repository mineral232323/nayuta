// 3 ページ（トップ・プライバシー・利用条件）をまとめてビルドする。
// ページを足したら input に 1 行足し、content/copy.mjs と *template.html を用意する。
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const page = (name: string) => fileURLToPath(new URL(name, import.meta.url));

export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        index: page('index.html'),
        privacy: page('privacy.html'),
        terms: page('terms.html'),
      },
    },
  },
});
