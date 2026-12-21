// ごく小さいテンプレートエンジン。index.template.html の {{ }} を content/copy.mjs の値で埋める。
// 使える記法は 5 つだけ:
//   {{a.b.c}}                 値を差し込む（配列は a.0 のように添字で取る）。HTML はそのまま通す
//   {{#each a.b}}…{{/each}}   配列を繰り返す。中では {{this}} / {{this.field}} / {{this.0}} が使える
//   {{#if a.b}}…{{else}}…{{/if}}   ある/ない（空文字・0・false・空配列は「ない」）
//   {{@index}} {{@first}} {{@last}}   each の中の位置
//   {{json a.b}}              JSON.stringify した文字列（<script> に設定を渡すとき用）
//   {{! コメント }}            何も出力しない（テンプレート側の覚え書き）
// 値を書き忘れたキーは例外にする（空欄のまま公開されるより、ビルドが落ちるほうがよい）。
// each / if の中の {{this.field}} だけは、無ければ空文字（行ごとに省略できる項目のため）。

const TOKEN = /\{\{\{?\s*([^{}]*?)\s*\}?\}\}/g;

const parse = (template) => {
  const root = [];
  const stack = [{ type: 'root', body: root, alt: null, inAlt: false }];
  const current = () => {
    const top = stack[stack.length - 1];
    return top.type === 'if' && top.inAlt ? top.alt : top.body;
  };
  const push = (node) => current().push(node);
  let pos = 0;
  let m;
  TOKEN.lastIndex = 0;
  while ((m = TOKEN.exec(template))) {
    if (m.index > pos) push({ type: 'text', text: template.slice(pos, m.index) });
    pos = m.index + m[0].length;
    const tag = m[1].trim();
    if (tag.startsWith('!')) {
      // コメント
    } else if (tag.startsWith('#each ')) {
      const node = { type: 'each', expr: tag.slice(6).trim(), body: [], alt: null, inAlt: false };
      push(node);
      stack.push(node);
    } else if (tag.startsWith('#if ')) {
      const node = { type: 'if', expr: tag.slice(4).trim(), body: [], alt: [], inAlt: false };
      push(node);
      stack.push(node);
    } else if (tag === 'else') {
      const top = stack[stack.length - 1];
      if (top.type !== 'if') throw new Error('{{else}} は {{#if}} の中だけで使えます');
      top.inAlt = true;
    } else if (tag === '/each' || tag === '/if') {
      const top = stack[stack.length - 1];
      if (top.type !== tag.slice(1)) throw new Error(`{{${tag}}} に対応する {{#${tag.slice(1)} …}} がありません`);
      stack.pop();
    } else if (tag.startsWith('json ')) {
      push({ type: 'json', expr: tag.slice(5).trim() });
    } else {
      push({ type: 'var', expr: tag });
    }
  }
  if (stack.length > 1) throw new Error('{{#each}} / {{#if}} が閉じていません');
  if (pos < template.length) push({ type: 'text', text: template.slice(pos) });
  return root;
};

const walk = (base, path) => {
  let node = base;
  for (const part of path.split('.').filter(Boolean)) {
    if (node == null) return '';
    node = node[part];
  }
  return node === undefined ? '' : node;
};

const lookup = (expr, stack, meta) => {
  if (expr === '@index') return meta.index;
  if (expr === '@first') return meta.index === 0;
  if (expr === '@last') return meta.last;
  if (expr === 'this' || expr === '.') return stack[0];
  if (expr.startsWith('this.') || expr.startsWith('this[')) return walk(stack[0], expr.slice(5));
  const data = stack[stack.length - 1];
  let node = data;
  for (const part of expr.split('.')) {
    if (node == null || typeof node !== 'object') throw new Error(`copy にキーがありません: {{${expr}}}`);
    node = node[part];
  }
  if (node === undefined) throw new Error(`copy にキーがありません: {{${expr}}}`);
  return node;
};

const truthy = (v) =>
  !(v === undefined || v === null || v === '' || v === false || v === 0 || (Array.isArray(v) && v.length === 0));

const run = (nodes, stack, meta = { index: -1, last: false }) => {
  let out = '';
  for (const node of nodes) {
    switch (node.type) {
      case 'text':
        out += node.text;
        break;
      case 'var':
        out += String(lookup(node.expr, stack, meta) ?? '');
        break;
      case 'json':
        out += JSON.stringify(lookup(node.expr, stack, meta));
        break;
      case 'each': {
        const list = lookup(node.expr, stack, meta);
        if (Array.isArray(list))
          for (let i = 0; i < list.length; i += 1)
            out += run(node.body, [list[i], ...stack], { index: i, last: i === list.length - 1 });
        break;
      }
      case 'if':
        out += truthy(lookup(node.expr, stack, meta)) ? run(node.body, stack, meta) : run(node.alt, stack, meta);
        break;
      default:
        break;
    }
  }
  return out;
};

export const render = (template, data) => run(parse(template), [data]);
