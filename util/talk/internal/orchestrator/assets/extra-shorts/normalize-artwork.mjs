// Parse, never execute, model-provided stylesheet and timeline.
import {readFileSync} from 'node:fs';
import {parse} from 'acorn';
import * as cssTree from 'css-tree';

const {css, javascript, families} = JSON.parse(readFileSync(0, 'utf8'));
function apply(source, edits) {
  for (const [start,end,replacement] of edits.sort((a,b)=>b[0]-a[0])) {
    source = source.slice(0,start) + replacement + source.slice(end);
  }
  return source;
}

const fonts = [];
const sheet = cssTree.parse(css, {positions:true});
cssTree.walk(sheet, {visit:'Declaration', enter(d) {
  const property = d.property.toLowerCase();
  if (!['font-family','font'].includes(property) || d.value.type !== 'Value') return;
  const match = cssTree.lexer.matchProperty(property, d.value);
  const tokens = d.value.children.toArray();
  const first = tokens.findIndex(n=>match.isType(n,'family-name') || match.isType(n,'generic-family'));
  if (first < 0) return;
  const names = [];
  let group = [];
  function finish() {
    if (!group.length) return;
    const name = group.map(n=>n.value ?? n.name).join(' ');
    const known = families.find(f=>f.toLowerCase()===name.toLowerCase());
    if (!known && !match.isType(group[0],'generic-family')) {
      const serif = /serif|명조|바탕|myeongjo|batang/i.test(name)
        && !/sans[ -]?serif/i.test(name);
      names.push([group[0].loc.start.offset,group.at(-1).loc.end.offset,
        serif ? '"Noto Serif CJK KR"' : '"Noto Sans CJK KR"']);
    }
    group = [];
  }
  for (const token of tokens.slice(first)) {
    if (token.type==='Operator' && token.value===',') finish();
    else group.push(token);
  }
  finish();
  fonts.push(...names);
}});

const edits = [];
const tree = parse(javascript, {ecmaVersion:'latest'});
const pending = [tree];
let helper = '__shortsRandom';
while (javascript.includes(helper)) helper += '_';
while (pending.length) {
  const node = pending.pop();
  if (!node || typeof node !== 'object') continue;
  if (node.type==='CallExpression' && node.callee.type==='MemberExpression') {
    const {object,property,computed} = node.callee;
    if (object.type==='Identifier' && object.name==='Math' &&
        (computed ? property.value : property.name)==='random') {
      edits.push([node.callee.start,node.callee.end,helper]);
    }
  }
  pending.push(...Object.values(node));
}
const prelude = edits.length ? `const ${helper} = (() => {
  let seed = 0x4d595df4;
  return () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  };
})();
` : '';
process.stdout.write(JSON.stringify({css:apply(css,fonts),javascript:prelude+apply(javascript,edits)}));
