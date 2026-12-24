import { useEffect, useState } from 'react';
import { api } from './api';
import { formulaHtml } from './math';
import type { Block, BlockAlign, BlockLayout, BlockSpan, DiagramShape, PageLayout, PageSpec, TreeNode } from './model';

export function FormulaPreview({ latex }: { latex: string }) {
  try { return <div className="formula-preview" dangerouslySetInnerHTML={{ __html: formulaHtml(latex) }} />; }
  catch (reason) { return <p className="error">{(reason as Error).message.replace(/^KaTeX parse error: /, '')}</p>; }
}

function PlotPreview({ block }: { block: Extract<Block, { kind: 'plot' }> }) {
  const [geometry, setGeometry] = useState<{ paths: number[][][]; axes: number[][][]; range: number[] } | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let active = true; setGeometry(null); setError('');
    const timer = setTimeout(() => {
      void api<typeof geometry>('/plot-preview', block).then(value => { if (active) setGeometry(value); }).catch(reason => { if (active) setError(reason.message); });
    }, 350);
    return () => { active = false; clearTimeout(timer); };
  }, [block]);
  if (error) return <p className="error">{error}</p>;
  if (!geometry) return <p className="helper" role="status">Preparing graph preview…</p>;
  return <figure className="geometry-preview"><svg viewBox="-28 -15 656 296" role="img" aria-label={`Graph of ${block.expression || 'the supplied points'}`}>
    {geometry.axes.map((path, index) => <polyline key={`axis${index}`} points={path.map(p => p.join(',')).join(' ')} stroke="currentColor" fill="none" strokeWidth="1.2" />)}
    {geometry.paths.map((path, index) => block.mode === 'scatter' ? <g key={index}>{path.map(([x, y], point) => <circle key={point} cx={x} cy={y} r="2" fill="currentColor" />)}</g> : <polyline key={index} points={path.map(p => p.join(',')).join(' ')} stroke="currentColor" fill="none" strokeWidth="2" />)}
  </svg><figcaption>Geometry preview. Range: x [{geometry.range[0]}, {geometry.range[1]}], y [{geometry.range[2].toFixed(2)}, {geometry.range[3].toFixed(2)}].</figcaption></figure>;
}

function treeToOutline(node: TreeNode, depth = 0): string {
  const pad = '  '.repeat(depth);
  return [`${pad}${node.label}`, ...(node.children || []).map(child => treeToOutline(child, depth + 1))].join('\n');
}

function outlineToTree(text: string): TreeNode {
  const lines = text.split('\n').filter(line => line.trim());
  if (!lines.length) throw new Error('Enter at least a root label.');
  const stack: { indent: number; node: TreeNode }[] = [];
  let root: TreeNode | null = null;
  for (const raw of lines) {
    const indent = raw.length - raw.trimStart().length;
    const node: TreeNode = { label: raw.trim().replace(/^[-*•]\s+/, ''), children: [] };
    while (stack.length && stack[stack.length - 1].indent >= indent) stack.pop();
    if (!stack.length) {
      if (root) throw new Error('Keep a single unindented root line at the top.');
      root = node;
    } else {
      stack[stack.length - 1].node.children!.push(node);
    }
    stack.push({ indent, node });
  }
  return root!;
}

function TreePreview({ block }: { block: Extract<Block, { kind: 'tree' }> }) {
  type PosNode = { label: string; x: number; y: number; children: PosNode[] };
  function measure(node: TreeNode): number {
    if (!node.children?.length) return 1;
    return node.children.reduce((acc, c) => acc + measure(c), 0);
  }
  const totalLeaves = Math.max(1, measure(block.root));
  const orientation = block.orientation || 'top-down';
  function layout(node: TreeNode, a0: number, a1: number, depth: number): PosNode {
    const leaves = measure(node);
    const pos = (a0 + a1) / 2;
    const x = orientation === 'top-down' ? pos : 48 + depth * 92;
    const y = orientation === 'top-down' ? 28 + depth * 56 : pos;
    let cur = a0;
    const children = (node.children || []).map(child => {
      const span = (a1 - a0) * (measure(child) / leaves);
      const out = layout(child, cur, cur + span, depth + 1);
      cur += span;
      return out;
    });
    return { label: node.label, x, y, children };
  }
  const positioned = layout(block.root, 24, orientation === 'top-down' ? 336 : Math.max(140, totalLeaves * 38), 0);
  const edges: { x1: number; y1: number; x2: number; y2: number }[] = [];
  const nodes: PosNode[] = [];
  function collect(n: PosNode) {
    nodes.push(n);
    for (const c of n.children) { edges.push({ x1: n.x, y1: n.y, x2: c.x, y2: c.y }); collect(c); }
  }
  collect(positioned);
  const height = Math.max(120, Math.min(240, Math.max(...nodes.map(n => n.y)) + 28));
  return <svg className="diagram-preview" viewBox={`0 0 360 ${height}`} role="img" aria-label={`Tree preview: ${block.root.label}`}>
    {edges.map((e, i) => <line key={i} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} stroke="currentColor" strokeWidth="1.5" />)}
    {nodes.map((n, i) => <g key={i}>
      {(block.nodeShape || 'underline') === 'box' && <rect x={n.x - 30} y={n.y - 10} width="60" height="20" fill="var(--surface)" stroke="currentColor" strokeWidth="1.2" />}
      {(block.nodeShape || 'underline') === 'underline' && <line x1={n.x - 24} y1={n.y + 7} x2={n.x + 24} y2={n.y + 7} stroke="currentColor" strokeWidth="1.2" />}
      <text x={n.x} y={n.y + 3} fontSize="10" textAnchor="middle" fill="currentColor">{n.label.slice(0, 14)}</text>
    </g>)}
  </svg>;
}

export function DraftEditor({ spec, onChange, disabled }: { spec: PageSpec; onChange: (spec: PageSpec) => void; disabled: boolean }) {
  function change(block: Block) { onChange({ ...spec, blocks: spec.blocks.map(item => item.id === block.id ? block : item) }); }
  function add(kind: Block['kind']) {
    const id = crypto.randomUUID();
    let block: Block;
    if (kind === 'text' || kind === 'heading') block = { id, kind, text: '' };
    else if (kind === 'math') block = { id, kind, latex: 'y = x^2' };
    else if (kind === 'plot') block = { id, kind, expression: 'x^2', xmin: -5, xmax: 5 };
    else if (kind === 'table') block = { id, kind, headers: ['Topic', 'Notes'], rows: [['Item 1', 'Detail'], ['Item 2', 'Detail']], borders: 'open' };
    else if (kind === 'tree') block = { id, kind, root: { label: 'Main Idea', children: [{ label: 'Branch A', children: [] }, { label: 'Branch B', children: [] }] }, orientation: 'top-down', nodeShape: 'underline', edgeStyle: 'curved' };
    else block = { id, kind: 'diagram', elements: [{ shape: 'arrow', x: 40, y: 30, width: 220, height: 0 }] };
    onChange({ ...spec, blocks: [...spec.blocks, block] });
  }
  function updateLayout(block: Block, patch: Partial<BlockLayout>) {
    const next: BlockLayout = { ...block.layout, ...patch };
    if (next.span === 'auto') delete next.span;
    if (next.align === 'left') delete next.align;
    if (!next.group?.trim()) delete next.group;
    change({ ...block, layout: Object.keys(next).length ? next : undefined });
  }
  const labels: Record<Block['kind'], string> = { text: 'Text', heading: 'Heading', math: 'Equation', plot: 'Graph', table: 'Table', tree: 'Tree', diagram: 'Diagram' };
  return <fieldset className="draft-editor" disabled={disabled}>
    <legend className="visually-hidden">Review page content</legend>
    <label>Notebook title<input value={spec.title} maxLength={200} onChange={event => onChange({ ...spec, title: event.target.value })} /></label>
    <label>Page layout<select value={spec.layout || 'auto'} onChange={event => onChange({ ...spec, layout: event.target.value as PageLayout })}>
      <option value="auto">Smart (context-aware)</option>
      <option value="compact">Compact (dense columns)</option>
      <option value="flow">Single column</option>
    </select></label>
    <p className="helper">Review the text, equations, and geometry before writing.</p>
    {spec.blocks.map((block, index) => <section className="block-editor" key={block.id} aria-label={`${labels[block.kind]} block ${index + 1}`}>
      <div className="block-heading"><h3>{labels[block.kind]}</h3><div className="button-row">
        <button className="quiet small" disabled={!index || disabled} aria-label={`Move block ${index + 1} up`} onClick={() => { const blocks = [...spec.blocks]; [blocks[index - 1], blocks[index]] = [blocks[index], blocks[index - 1]]; onChange({ ...spec, blocks }); }}>↑</button>
        <button className="quiet small" disabled={index === spec.blocks.length - 1 || disabled} aria-label={`Move block ${index + 1} down`} onClick={() => { const blocks = [...spec.blocks]; [blocks[index + 1], blocks[index]] = [blocks[index], blocks[index + 1]]; onChange({ ...spec, blocks }); }}>↓</button>
        <button className="quiet small" aria-label={`Remove block ${index + 1}`} onClick={() => onChange({ ...spec, blocks: spec.blocks.filter(item => item.id !== block.id) })}>Remove</button>
      </div></div>
      {(block.kind === 'text' || block.kind === 'heading') && <label><span className="visually-hidden">{labels[block.kind]} content</span><textarea rows={block.kind === 'heading' ? 2 : 4} maxLength={10000} value={block.text} onChange={event => change({ ...block, text: event.target.value })} /></label>}
      {block.kind === 'math' && <><label>LaTeX<textarea className="code-input" rows={2} maxLength={2000} value={block.latex} onChange={event => change({ ...block, latex: event.target.value, tokens: undefined })} /></label><FormulaPreview latex={block.latex} /></>}
      {block.kind === 'plot' && <>
        <label>Function of x<input className="code-input" value={block.expression} maxLength={300} placeholder="sin(x), x^2, or 1/x" onChange={event => change({ ...block, expression: event.target.value, series: undefined })} /></label>
        <div className="field-grid"><label>x minimum<input type="number" min={-10000} max={10000} value={block.xmin} onChange={event => change({ ...block, xmin: Number(event.target.value) })} /></label><label>x maximum<input type="number" min={-10000} max={10000} value={block.xmax} onChange={event => change({ ...block, xmax: Number(event.target.value) })} /></label></div>
        <details><summary>Graph options</summary><div className="field-grid"><label>y minimum<input type="number" value={block.ymin ?? ''} placeholder="Automatic" onChange={event => change({ ...block, ymin: event.target.value === '' ? undefined : Number(event.target.value) })} /></label><label>y maximum<input type="number" value={block.ymax ?? ''} placeholder="Automatic" onChange={event => change({ ...block, ymax: event.target.value === '' ? undefined : Number(event.target.value) })} /></label></div>
          <label>Plot mode<select value={block.mode || 'line'} onChange={event => change({ ...block, mode: event.target.value as 'line' | 'scatter' | 'bar' })}><option value="line">Lines</option><option value="scatter">Points</option><option value="bar">Bars</option></select></label>
          <label className="check"><input type="checkbox" checked={block.labels || false} onChange={event => change({ ...block, labels: event.target.checked })} />Include handwritten axis labels</label><p className="helper">Axis labels use the neural pen or your labeled number samples.</p>
          <SeriesEditor series={block.series} onChange={series => change({ ...block, expression: '', series })} />
        </details><PlotPreview block={block} />
      </>}
      {block.kind === 'table' && <TableEditor block={block} onChange={change} disabled={disabled} />}
      {block.kind === 'tree' && <TreeEditor block={block} onChange={change} />}
      {block.kind === 'diagram' && <>
        <svg className="diagram-preview" viewBox="0 0 650 650" role="img" aria-label="Diagram geometry preview">
          {block.elements.map((element, i) => <g key={i} stroke="currentColor" strokeWidth="2" fill="none">
            {element.shape === 'rectangle' && <rect x={element.x} y={element.y} width={element.width} height={Math.abs(element.height)} />}
            {element.shape === 'rounded' && <rect x={element.x} y={element.y} width={element.width} height={Math.abs(element.height)} rx={14} />}
            {element.shape === 'circle' && <ellipse cx={element.x + element.width / 2} cy={element.y + element.height / 2} rx={element.width / 2} ry={Math.abs(element.height) / 2} />}
            {element.shape === 'triangle' && <polygon points={`${element.x + element.width / 2},${element.y} ${element.x + element.width},${element.y + element.height} ${element.x},${element.y + element.height}`} />}
            {element.shape === 'diamond' && <polygon points={`${element.x + element.width / 2},${element.y} ${element.x + element.width},${element.y + element.height / 2} ${element.x + element.width / 2},${element.y + element.height} ${element.x},${element.y + element.height / 2}`} />}
            {(element.shape === 'arrow' || element.shape === 'line' || element.shape === 'curved_arrow') && <><line x1={element.x} y1={element.y} x2={element.x + element.width} y2={element.y + element.height} />{(element.shape === 'arrow' || element.shape === 'curved_arrow') && <path d={`M${element.x + element.width - 12 * Math.cos(Math.atan2(element.height, element.width) - .45)},${element.y + element.height - 12 * Math.sin(Math.atan2(element.height, element.width) - .45)}L${element.x + element.width},${element.y + element.height}L${element.x + element.width - 12 * Math.cos(Math.atan2(element.height, element.width) + .45)},${element.y + element.height - 12 * Math.sin(Math.atan2(element.height, element.width) + .45)}`} />}</>}
            {element.label && <text x={element.x + 5} y={element.y + 20} fontSize="18" stroke="none" fill="currentColor">{element.label}</text>}
          </g>)}
        </svg>
        <details><summary>Edit diagram elements ({block.elements.length})</summary>
          {block.elements.map((element, i) => <div className="element-editor" key={i}>
            <label>Shape<select value={element.shape} onChange={event => change({ ...block, elements: block.elements.map((item, at) => at === i ? { ...item, shape: event.target.value as DiagramShape } : item) })}>{['line', 'arrow', 'curved_arrow', 'double_arrow', 'dashed_line', 'dashed_arrow', 'rectangle', 'square', 'rounded', 'circle', 'ellipse', 'triangle', 'right_triangle', 'parallelogram', 'trapezoid', 'polygon', 'diamond', 'brace', 'label', 'cube', 'cylinder', 'cone', 'number_line'].map(shape => <option key={shape} value={shape}>{shape}</option>)}</select></label>
            <div className="field-grid">{(['x', 'y', 'width', 'height'] as const).map(key => <label key={key}>{key}<input type="number" value={element[key]} min={key === 'height' || key === 'width' && (element.shape === 'line' || element.shape === 'arrow' || element.shape === 'curved_arrow') ? -600 : 0} max={600} onChange={event => change({ ...block, elements: block.elements.map((item, at) => at === i ? { ...item, [key]: Number(event.target.value) } : item) })} /></label>)}</div>
            <label>Label<input value={element.label || ''} maxLength={110} onChange={event => change({ ...block, elements: block.elements.map((item, at) => at === i ? { ...item, label: event.target.value } : item) })} /></label>
            <button className="quiet" disabled={disabled || block.elements.length === 1} onClick={() => change({ ...block, elements: block.elements.filter((_, at) => at !== i) })}>Remove element</button>
          </div>)}
          <button onClick={() => change({ ...block, elements: [...block.elements, { shape: 'arrow', x: 40, y: 30, width: 220, height: 0 }] })}>Add element</button>
        </details>
      </>}
      <details><summary>Space & placement</summary>
        <div className="field-grid">
          <label>Width<select value={block.layout?.span || 'auto'} onChange={e => updateLayout(block, { span: e.target.value as BlockSpan })}>
            <option value="auto">Auto</option><option value="full">Full width</option><option value="two-thirds">Two-thirds</option><option value="half">Half</option><option value="third">Third</option>
          </select></label>
          <label>Alignment<select value={block.layout?.align || 'left'} onChange={e => updateLayout(block, { align: e.target.value as BlockAlign })}>
            <option value="left">Left</option><option value="center">Center</option><option value="right">Right</option>
          </select></label>
        </div>
        <label>Group<input value={block.layout?.group || ''} maxLength={40} placeholder="Optional shared group name" onChange={e => updateLayout(block, { group: e.target.value })} /></label>
      </details>
    </section>)}
    <label>Add content<select value="" onChange={event => { if (event.target.value) add(event.target.value as Block['kind']); }}><option value="">Choose a block…</option>{Object.entries(labels).map(([kind, label]) => <option key={kind} value={kind}>{label}</option>)}</select></label>
  </fieldset>;
}

function TableEditor({ block, onChange, disabled }: { block: Extract<Block, { kind: 'table' }>; onChange: (b: Block) => void; disabled: boolean }) {
  const cols = Math.max(block.headers?.length || 0, ...block.rows.map(r => r.length), 1);
  const headers = block.headers || [];
  function updateHeader(c: number, val: string) {
    const next = Array.from({ length: cols }, (_, i) => headers[i] || '');
    next[c] = val;
    onChange({ ...block, headers: next });
  }
  function updateCell(r: number, c: number, val: string) {
    const rows = block.rows.map((row, ri) => ri === r ? Array.from({ length: cols }, (_, ci) => ci === c ? val : (row[ci] || '')) : row);
    onChange({ ...block, rows });
  }
  return <>
    <label>Borders<select value={block.borders || 'open'} onChange={event => onChange({ ...block, borders: event.target.value as typeof block.borders })}>
      <option value="open">Open cross-bars</option>
      <option value="full">Full grid</option>
      <option value="horizontal">Horizontal rules</option>
      <option value="minimal">Header line only</option>
    </select></label>
    <div className="table-grid">
      <div className="table-row" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
        {Array.from({ length: cols }, (_, c) => <input key={`h${c}`} aria-label={`Header ${c + 1}`} placeholder={`Col ${c + 1}`} value={headers[c] || ''} onChange={e => updateHeader(c, e.target.value)} />)}
      </div>
      {block.rows.map((row, r) => <div className="table-row" key={r} style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
        {Array.from({ length: cols }, (_, c) => <input key={`c${r}-${c}`} aria-label={`Row ${r + 1} Col ${c + 1}`} value={row[c] || ''} onChange={e => updateCell(r, c, e.target.value)} />)}
      </div>)}
    </div>
    <div className="button-row">
      <button type="button" className="quiet small" onClick={() => onChange({ ...block, rows: [...block.rows, Array(cols).fill('')] })}>+ Row</button>
      <button type="button" className="quiet small" disabled={disabled || block.rows.length <= 1} onClick={() => onChange({ ...block, rows: block.rows.slice(0, -1) })}>- Row</button>
      <button type="button" className="quiet small" disabled={disabled || cols >= 12} onClick={() => onChange({ ...block, headers: headers.length ? [...headers, `Col ${cols + 1}`] : [], rows: block.rows.map(r => [...r, '']) })}>+ Col</button>
      <button type="button" className="quiet small" disabled={disabled || cols <= 1} onClick={() => onChange({ ...block, headers: headers.slice(0, -1), rows: block.rows.map(r => r.slice(0, -1)) })}>- Col</button>
    </div>
  </>;
}

function TreeEditor({ block, onChange }: { block: Extract<Block, { kind: 'tree' }>; onChange: (b: Block) => void }) {
  const [text, setText] = useState(() => treeToOutline(block.root));
  const [error, setError] = useState('');
  return <>
    <TreePreview block={block} />
    <div className="field-grid">
      <label>Orientation<select value={block.orientation || 'top-down'} onChange={e => onChange({ ...block, orientation: e.target.value as typeof block.orientation })}>
        <option value="top-down">Top-down</option><option value="left-right">Left-to-right</option>
      </select></label>
      <label>Node style<select value={block.nodeShape || 'underline'} onChange={e => onChange({ ...block, nodeShape: e.target.value as typeof block.nodeShape })}>
        <option value="underline">Underline</option><option value="none">Plain text</option><option value="box">Box</option><option value="pill">Pill</option><option value="circle">Circle</option>
      </select></label>
    </div>
    <label>Branch style<select value={block.edgeStyle || 'curved'} onChange={e => onChange({ ...block, edgeStyle: e.target.value as typeof block.edgeStyle })}>
      <option value="curved">Curved</option><option value="straight">Straight</option><option value="elbow">Elbow</option>
    </select></label>
    <label>Outline (indent 2 spaces per level)<textarea rows={5} className="code-input" value={text} onChange={e => {
      const next = e.target.value; setText(next);
      try { const root = outlineToTree(next); onChange({ ...block, root }); setError(''); }
      catch (reason) { setError((reason as Error).message); }
    }} /></label>
    {error && <p className="error" role="alert">{error}</p>}
  </>;
}

function SeriesEditor({ series, onChange }: { series?: number[][]; onChange: (series: number[][]) => void }) {
  const [value, setValue] = useState(series ? JSON.stringify(series) : '');
  const [error, setError] = useState('');
  return <><label>Data points (JSON pairs)<textarea rows={2} className="code-input" value={value} placeholder="[[0, 1], [1, 3], [2, 2]]" onChange={event => setValue(event.target.value)} /></label><button onClick={() => {
    try { const parsed = JSON.parse(value); if (!Array.isArray(parsed) || !parsed.length || parsed.length > 500 || parsed.some(point => !Array.isArray(point) || point.length !== 2 || point.some(n => typeof n !== 'number' || !Number.isFinite(n)))) throw new Error('Use up to 500 numeric [x, y] pairs.'); onChange(parsed); setError(''); }
    catch (reason) { setError((reason as Error).message); }
  }}>Use data points</button>{error && <p className="error" role="alert">{error}</p>}</>;
}
