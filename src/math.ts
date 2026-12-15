import katex from 'katex';
import type { FormulaToken, PageSpec } from './model';

export function formulaHtml(latex: string): string {
  return katex.renderToString(latex, { throwOnError: true, displayMode: true, trust: false, strict: 'error', maxExpand: 1000 });
}

export async function formulaLayout(latex: string) {
  const element = document.createElement('div');
  element.className = 'formula-measure';
  element.innerHTML = formulaHtml(latex);
  document.body.append(element);
  try {
    await document.fonts.ready;
    const root = element.querySelector<HTMLElement>('.katex-html')!;
    const base = root.getBoundingClientRect();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const tokens: FormulaToken[] = [];
    let node: Node | null;
    while ((node = walker.nextNode())) {
      const value = node.textContent?.replace(/\u200b/g, '') || '';
      if (!value.trim()) continue;
      const range = document.createRange(); range.selectNodeContents(node);
      const box = range.getBoundingClientRect();
      if (box.width && box.height) tokens.push({ text: value, x: box.x-base.x, y: box.y-base.y, width: box.width, height: box.height });
    }
    root.querySelectorAll<HTMLElement>('.frac-line, .overline-line, .underline-line').forEach(rule => {
      const box = rule.getBoundingClientRect();
      tokens.push({ text: '', x: box.x-base.x, y: box.y-base.y, width: box.width, height: Math.max(1,box.height), rule: true });
    });
    root.querySelectorAll<HTMLElement>('.sqrt').forEach(radical => {
      const image = radical.querySelector<HTMLElement>('.svg-align');
      if (!image) return;
      const box = image.getBoundingClientRect();
      tokens.push({ text: '√', x: box.x - base.x, y: box.y - base.y, width: 16, height: box.height });
      if (box.width > 16) tokens.push({ text: '', x: box.x - base.x + 14, y: box.y - base.y + Math.max(1, box.height * 0.08), width: box.width - 13, height: 1, rule: true });
    });
    if (!tokens.length) throw new Error('This formula did not produce a supported layout.');
    const minx = Math.min(0, ...tokens.map(token => token.x)), miny = Math.min(0, ...tokens.map(token => token.y));
    const maxx = Math.max(base.width, ...tokens.map(token => token.x + token.width)), maxy = Math.max(base.height, ...tokens.map(token => token.y + token.height));
    return { tokens: tokens.map(token => ({ ...token, x: token.x - minx, y: token.y - miny })), width: maxx - minx, height: maxy - miny };
  } finally { element.remove(); }
}

export async function compileSpec(spec: PageSpec): Promise<PageSpec> {
  const blocks = [];
  for (const block of spec.blocks) blocks.push(block.kind === 'math' ? { ...block, ...await formulaLayout(block.latex) } : block);
  return { ...spec, blocks };
}
