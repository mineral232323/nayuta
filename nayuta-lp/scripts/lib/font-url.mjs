// ページが実際に使う文字だけを Google Fonts の text= で切り出し、日本語フォントの
// サブセット（数十ファイル）を数ファイルにまとめるための URL を 1 本作る。
// 3 ページ（index / privacy / terms）の本文をまとめて 1 本にしているので、
// どのページでも同じフォントを読む。文言を変えたら index.html は npm run copy が、
// 併設ページも同じく生成時に自動で作り直す（手で URL を貼り直す必要はない）。

const FAMILIES = 'family=IBM+Plex+Sans+JP:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap';

/** HTML から、画面に出る文字だけを取り出す（script / style / コメント / タグを落とす） */
export const pageText = (html) =>
  html
    .split('<body>')[1]
    ?.replace(/<script[\s\S]*?<\/script>/g, ' ')
    .replace(/<style[\s\S]*?<\/style>/g, ' ')
    .replace(/<!--[\s\S]*?-->/g, ' ')
    .replace(/<[^>]+>/g, ' ') ?? '';

/** 与えた本文の文字をすべて含むフォント URL（HTML の属性に入れられるよう & は実体参照） */
export const fontUrl = (texts) => {
  const chars = [...new Set(texts.join(''))].filter((c) => c.trim() !== '').sort().join('');
  return `https://fonts.googleapis.com/css2?${FAMILIES}&text=${encodeURIComponent(chars)}`.replace(/&/g, '&amp;');
};
