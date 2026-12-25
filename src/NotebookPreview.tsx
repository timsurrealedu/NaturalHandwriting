import { memo, useEffect, useMemo, useState } from 'react';
import { linedAccentColor, linedAccentPaths, paperLines, strokePath, timelineCount } from './ink';
import type { Notebook, Page, Paper, Stroke } from './model';

const Ink = memo(function Ink({ stroke, count, selected }: { stroke: Stroke; count: number; selected: boolean }) {
  const path = useMemo(() => strokePath(stroke, count), [stroke, count]);
  return count ? <path d={path} fill={selected ? '#385775' : stroke.color} /> : null;
});

export function NotebookPreview({ notebook, paper, pageIndex, onPage, selectedBlock, onSelectBlock, busy }: {
  notebook: Notebook | null; paper: Paper; pageIndex: number; onPage: (page: number) => void;
  selectedBlock: string; onSelectBlock: (id: string) => void; busy: boolean;
}) {
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(Infinity);
  const [speed, setSpeed] = useState(4);
  const [zoom, setZoom] = useState(1);
  const page: Page = notebook?.pages[pageIndex] || { id: 'empty', paper, width: 794, height: 1123, strokes: [] };
  const start = page.strokes[0]?.points[0]?.t || 0;
  const end = page.strokes.at(-1)?.points.at(-1)?.t || 0;
  const selected = useMemo(() => new Set(notebook?.blocks.find(block => block.id === selectedBlock)?.strokeIds || []), [notebook, selectedBlock]);
  useEffect(() => { setPlaying(false); setTime(Infinity); }, [notebook, pageIndex]);
  useEffect(() => {
    if (!playing) return;
    let animation = 0, before = performance.now();
    const tick = (now: number) => {
      const elapsed = Math.min(250, now - before) * speed; before = now;
      setTime(current => Math.min(end, current + elapsed)); animation = requestAnimationFrame(tick);
    };
    animation = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(animation);
  }, [playing, speed, end]);
  useEffect(() => { if (time >= end) setPlaying(false); }, [time, end]);
  function play() {
    if (playing) { setPlaying(false); return; }
    if (time >= end) setTime(start);
    setPlaying(true);
  }
  const progress = end > start ? Math.min(100, ((Number.isFinite(time) ? time : end) - start) / (end - start) * 100) : 0;
  return <>
    <div className="preview-toolbar">
      <div className="page-navigation"><button className="quiet small" aria-label="Previous page" disabled={!pageIndex || busy} onClick={() => onPage(pageIndex - 1)}>←</button><span>{notebook ? `Page ${pageIndex + 1} of ${notebook.pages.length}` : 'A4 paper'}</span><button className="quiet small" aria-label="Next page" disabled={!notebook || pageIndex + 1 >= notebook.pages.length || busy} onClick={() => onPage(pageIndex + 1)}>→</button></div>
      <label className="compact-label">Zoom<select value={zoom} onChange={event => setZoom(Number(event.target.value))}><option value={1}>Fit</option><option value={1.25}>125%</option><option value={1.5}>150%</option></select></label>
    </div>
    <div className="paper-stage">
      <div className="paper-wrap" style={{ '--paper-zoom': zoom } as React.CSSProperties}>
        <svg className="paper" viewBox={`0 0 ${page.width} ${page.height}`} role="img" aria-label={notebook ? `${notebook.title}, page ${pageIndex + 1}` : 'Empty notebook paper'}>
          <rect width={page.width} height={page.height} fill={page.paper.color} />
          {page.paper.style === 'dot' ? <><defs><pattern id="paper-dots" x={page.paper.spacing / 2} y={page.paper.spacing / 2} width={page.paper.spacing} height={page.paper.spacing} patternUnits="userSpaceOnUse"><circle cx={page.paper.spacing / 2} cy={page.paper.spacing / 2} r="1" fill={page.paper.lineColor} /></pattern></defs><rect x={page.paper.spacing - 1} y={page.paper.spacing - 1} width={page.width - page.paper.spacing + 1} height={page.height - page.paper.spacing + 1} fill="url(#paper-dots)" /></> : <>
            <path d={paperLines(page)} fill="none" stroke={page.paper.lineColor} strokeWidth=".65" />
            {page.paper.style === 'lined' && (() => {
              const accent = linedAccentColor(page.paper.lineColor);
              const { top, bottom } = linedAccentPaths(page);
              return <>
                {top && <path d={top} fill="none" stroke={accent} strokeWidth="1.15" />}
                {bottom && <path d={bottom} fill="none" stroke={accent} strokeWidth=".85" />}
              </>;
            })()}
          </>}
          {page.strokes.map(stroke => <Ink key={stroke.id} stroke={stroke} count={timelineCount(stroke, time)} selected={selected.has(stroke.id)} />)}
        </svg>
        {!notebook && <div className="paper-empty"><p className="empty-heading">Your handwriting starts here.</p><p>Add a reference, describe a page,<br />then let the pen write.</p></div>}
      </div>
    </div>
    <div className="playback-bar">
      <button onClick={play} disabled={!end} aria-label={playing ? 'Pause handwriting playback' : 'Play handwriting playback'}>{playing ? 'Pause' : end && time >= end ? 'Replay' : 'Play'}</button>
      <input type="range" aria-label="Handwriting playback position" min={0} max={100} value={progress} disabled={!end} onChange={event => { setPlaying(false); setTime(start + Number(event.target.value) / 100 * (end - start)); }} />
      <button className="quiet" disabled={!end} onClick={() => { setPlaying(false); setTime(Infinity); }}>Skip</button>
      <label className="compact-label"><span className="visually-hidden">Playback speed</span><select value={speed} onChange={event => setSpeed(Number(event.target.value))}><option value={1}>1×</option><option value={4}>4×</option><option value={10}>10×</option></select></label>
    </div>
    {notebook && <div className="block-selector"><label className="compact-label">Select block<select value={selectedBlock} onChange={event => onSelectBlock(event.target.value)}><option value="">Whole page</option>{notebook.spec.blocks.map((block, index) => <option key={block.id} value={block.id}>{index + 1}. {block.kind === 'text' || block.kind === 'heading' ? block.text.slice(0, 34) : block.kind === 'math' ? block.latex.slice(0, 34) : block.kind === 'plot' ? `Graph: ${block.expression || 'data points'}` : block.kind === 'table' ? `Table (${block.rows.length} rows)` : block.kind === 'tree' ? `Tree: ${block.root.label.slice(0, 26)}` : 'Diagram'}</option>)}</select></label><span className="helper">{notebook.generation.motionSource === 'recorded' ? 'Recorded motion informs this pen' : 'Stroke motion inferred from images'}</span></div>}
  </>;
}
