import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { Dialog } from './Dialog';
import { api, fileData } from './api';
import { loadPdfDocument, type LoadedPdf } from './pdfImport';
import type { Point, Profile } from './model';

type Box = { x: number; y: number; width: number; height: number };
const clamp = (n: number, limit: number) => Math.max(0, Math.min(limit, n));

function rasterPayload(canvas: HTMLCanvasElement) {
  const context = canvas.getContext('2d', { willReadFrequently: true })!;
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const pixels = new Uint8Array(canvas.width * canvas.height);
  for (let i = 0; i < pixels.length; i++) pixels[i] = Math.round(rgba[i * 4] * .299 + rgba[i * 4 + 1] * .587 + rgba[i * 4 + 2] * .114);
  let binary = '';
  for (let i = 0; i < pixels.length; i += 8192) binary += String.fromCharCode(...pixels.subarray(i, i + 8192));
  return { width: canvas.width, height: canvas.height, pixels: btoa(binary), preview: canvas.toDataURL('image/png') };
}

export function ReferenceEditor({ profile, mode, onClose, onSaved }: {
  profile: Profile; mode: 'image' | 'draw'; onClose: () => void; onSaved: (profile: Profile) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const pad = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const activePointer = useRef<number | null>(null);
  const currentStroke = useRef<Point[]>([]);
  const started = useRef(0);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [original, setOriginal] = useState('');
  const [name, setName] = useState(mode === 'draw' ? 'Digital sample' : 'Reference image');
  const [angle, setAngle] = useState(0);
  const [rotation, setRotation] = useState(0);
  const [box, setBox] = useState<Box | null>(null);
  const [size, setSize] = useState({ width: 800, height: 300 });
  const [kind, setKind] = useState<'text' | 'symbol' | 'drawing'>('text');
  const [label, setLabel] = useState('');
  const [ruling, setRuling] = useState(true);
  const [strokes, setStrokes] = useState<Point[][]>([]);
  const [pressureSource, setPressureSource] = useState('estimated');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [suggestion, setSuggestion] = useState('');
  const [pdfDoc, setPdfDoc] = useState<LoadedPdf | null>(null);
  const [pdfPage, setPdfPage] = useState(1);
  const [pdfScale, setPdfScale] = useState(1);
  const [batchLines, setBatchLines] = useState(false);

  useEffect(() => () => { void pdfDoc?.destroy(); }, [pdfDoc]);

  useEffect(() => {
    if (!image || !canvas.current) return;
    const target = canvas.current;
    const radians = (angle + rotation) * Math.PI / 180;
    const width = Math.abs(image.naturalWidth * Math.cos(radians)) + Math.abs(image.naturalHeight * Math.sin(radians));
    const height = Math.abs(image.naturalWidth * Math.sin(radians)) + Math.abs(image.naturalHeight * Math.cos(radians));
    const scale = Math.min(1, 1600 / Math.max(width, height));
    target.width = Math.max(8, Math.round(width * scale)); target.height = Math.max(8, Math.round(height * scale));
    const context = target.getContext('2d')!;
    context.fillStyle = '#fffefb'; context.fillRect(0, 0, target.width, target.height);
    context.translate(target.width / 2, target.height / 2); context.rotate(radians); context.scale(scale, scale);
    context.drawImage(image, -image.naturalWidth / 2, -image.naturalHeight / 2);
    context.setTransform(1, 0, 0, 1, 0, 0);
    setSize({ width: target.width, height: target.height });
    setBox({ x: 0, y: 0, width: target.width, height: target.height });
  }, [image, angle, rotation]);

  useEffect(() => {
    if (mode !== 'draw' || !pad.current) return;
    const context = pad.current.getContext('2d')!;
    context.fillStyle = '#fffefb'; context.fillRect(0, 0, 800, 300);
    for (const stroke of strokes) drawSamples(context, stroke);
  }, [mode, strokes]);

  async function loadPdfPage(loaded: LoadedPdf, pageNumber: number, baseName: string) {
    const rendered = await loaded.renderPage(pageNumber);
    const next = new Image(); next.src = rendered.dataUrl; await next.decode();
    setOriginal(rendered.dataUrl);
    setName(`${baseName.replace(/\.pdf$/i, '')} p${pageNumber}`);
    setPdfPage(pageNumber); setPdfScale(rendered.scale);
    setAngle(0); setRotation(0); setImage(next);
  }

  async function choose(file: File | undefined) {
    if (!file) return;
    setError(''); setSuggestion('');
    try {
      const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
      if (isPdf) {
        if (file.size > 48_000_000) throw new Error('Choose a PDF below 48 MB.');
        setBusy(true);
        await pdfDoc?.destroy();
        const loaded = await loadPdfDocument(file);
        setPdfDoc(loaded);
        setBatchLines(true);
        await loadPdfPage(loaded, 1, file.name);
        return;
      }
      await pdfDoc?.destroy(); setPdfDoc(null);
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || file.size > 24_000_000) throw new Error('Choose a PNG, JPEG, WebP image, or Flexcil PDF.');
      const data = await fileData(file);
      const next = new Image(); next.src = data; await next.decode();
      if (next.naturalWidth * next.naturalHeight > 80_000_000) throw new Error('Resize this image to below 80 megapixels before uploading.');
      setOriginal(data); setName(file.name); setAngle(0); setRotation(0); setImage(next);
    } catch (reason) { setError(String((reason as Error).message)); }
    finally { setBusy(false); }
  }

  function cropped() {
    if (mode === 'draw') {
      if (!strokes.length) throw new Error('Write a sample on the pad first.');
      return rasterPayload(pad.current!);
    }
    if (!canvas.current || !image || !box || box.width < 8 || box.height < 8) throw new Error('Select a crop containing your handwriting.');
    const target = document.createElement('canvas');
    target.width = Math.round(box.width); target.height = Math.round(box.height);
    target.getContext('2d')!.drawImage(canvas.current, box.x, box.y, box.width, box.height, 0, 0, target.width, target.height);
    return rasterPayload(target);
  }

  async function save() {
    setBusy(true); setError('');
    try {
      const raster = cropped();
      const vectorHints = pdfDoc && box && mode === 'image' && Math.abs(angle) < 1 && ((rotation % 360) === 0)
        ? await pdfDoc.extractVectorHints(pdfPage, pdfScale, {
          x: box.x / (size.width / image!.naturalWidth),
          y: box.y / (size.height / image!.naturalHeight),
          width: box.width / (size.width / image!.naturalWidth),
          height: box.height / (size.height / image!.naturalHeight),
        })
        : undefined;
      const endpoint = mode === 'image' && kind === 'text' && batchLines
        ? `/profiles/${profile.id}/references/batch`
        : `/profiles/${profile.id}/references`;
      const updated = await api<Profile>(endpoint, {
        ...raster, original: mode === 'draw' ? raster.preview : original, name, kind, label, removeRuling: ruling,
        ...(vectorHints?.length ? { vectorHints } : {}),
        ...(mode === 'draw' ? { strokes, pressureSource } : {}),
      });
      onSaved(updated); onClose();
    } catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }

  async function suggestLabel() {
    setBusy(true); setError('');
    try {
      const { label: value, kind: type } = await api<{ label: string; kind: typeof kind }>('/annotate', { preview: cropped().preview });
      setLabel(value); setKind(type); setSuggestion('Suggested by the local model. Check this label before saving.');
    } catch (reason) { setError((reason as Error).message); }
    finally { setBusy(false); }
  }

  function cropPoint(event: PointerEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    return { x: clamp((event.clientX - rect.left) / rect.width * size.width, size.width), y: clamp((event.clientY - rect.top) / rect.height * size.height, size.height) };
  }

  function drawSamples(context: CanvasRenderingContext2D, points: Point[]) {
    context.strokeStyle = '#253044'; context.fillStyle = '#253044'; context.lineCap = 'round'; context.lineJoin = 'round';
    points.forEach((point, i) => {
      const before = points[i - 1]; context.lineWidth = 1.3 + 2.8 * point.p;
      context.beginPath();
      if (before) { context.moveTo(before.x, before.y); context.lineTo(point.x, point.y); context.stroke(); }
      else { context.arc(point.x, point.y, context.lineWidth / 2, 0, Math.PI * 2); context.fill(); }
    });
  }

  function record(event: PointerEvent<HTMLCanvasElement>) {
    if (activePointer.current !== event.pointerId) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const samples = event.nativeEvent.getCoalescedEvents?.() || [];
    const values = samples.length ? samples : [event.nativeEvent];
    for (const value of values) {
      const point = { x: clamp((value.clientX - rect.left) / rect.width * 800, 800), y: clamp((value.clientY - rect.top) / rect.height * 300, 300),
        p: value.pointerType === 'pen' ? value.pressure > 0 ? value.pressure : currentStroke.current.at(-1)?.p || .5 : .5, t: Math.max(0, value.timeStamp - started.current) };
      const previous = currentStroke.current.at(-1);
      drawSamples(event.currentTarget.getContext('2d')!, previous ? [previous, point] : [point]);
      currentStroke.current.push(point);
    }
  }

  function endStroke(event: PointerEvent<HTMLCanvasElement>) {
    if (activePointer.current !== event.pointerId) return;
    record(event);
    const saved = currentStroke.current; currentStroke.current = []; activePointer.current = null;
    setStrokes(before => [...before, saved]);
  }

  return <Dialog title={mode === 'image' ? 'Learn from an image or Flexcil PDF' : 'Record a handwriting sample'} onClose={onClose} busy={busy} wide>
    <div className="dialog-content">
      <p className="muted">{mode === 'image' ? 'Upload a photo/scan or a Flexcil PDF page. Crop lines, symbols, or drawings, or auto-slice all text lines on the page.' : 'Write with a pen, finger, or mouse. A pressure-sensitive stylus also records pressure.'}</p>
      {mode === 'image' ? <>
        <label className="file-field">Reference image<input type="file" accept="image/png,image/jpeg,image/webp,application/pdf,.pdf" disabled={busy} onChange={event => void choose(event.target.files?.[0])} /></label>
        {pdfDoc && pdfDoc.pageCount > 1 && <div className="button-row">
          <button type="button" disabled={busy || pdfPage <= 1} onClick={() => { setBusy(true); void loadPdfPage(pdfDoc, pdfPage - 1, name.replace(/ p\d+$/, '')).finally(() => setBusy(false)); }}>Previous page</button>
          <span className="muted">Page {pdfPage} of {pdfDoc.pageCount}</span>
          <button type="button" disabled={busy || pdfPage >= pdfDoc.pageCount} onClick={() => { setBusy(true); void loadPdfPage(pdfDoc, pdfPage + 1, name.replace(/ p\d+$/, '')).finally(() => setBusy(false)); }}>Next page</button>
        </div>}
        {image && <>
          <div className="crop-stage" style={{ aspectRatio: `${size.width}/${size.height}`, maxWidth: Math.min(580, 340 * size.width / size.height) }}>
            <canvas ref={canvas} aria-label="Reference image" />
            <svg viewBox={`0 0 ${size.width} ${size.height}`} aria-label="Drag to crop your handwriting" role="img"
              onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); drag.current = cropPoint(event); }}
              onPointerMove={event => { if (!drag.current) return; const end = cropPoint(event); setBox({ x: Math.min(drag.current.x, end.x), y: Math.min(drag.current.y, end.y), width: Math.abs(end.x - drag.current.x), height: Math.abs(end.y - drag.current.y) }); }}
              onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
              {box && <><defs><mask id="crop-mask"><rect width="100%" height="100%" fill="white" /><rect {...box} fill="black" /></mask></defs><rect width="100%" height="100%" fill="#253044" opacity=".4" mask="url(#crop-mask)" /><rect {...box} fill="none" stroke="#385775" strokeWidth="3" vectorEffect="non-scaling-stroke" /></>}
            </svg>
          </div>
          <div className="button-row"><button type="button" onClick={() => setRotation(value => value - 90)}>Rotate left</button><button type="button" onClick={() => setRotation(value => value + 90)}>Rotate right</button><button type="button" onClick={() => setBox({ x: 0, y: 0, ...size })}>Use full image</button></div>
          <label>Straighten ({angle}°)<input type="range" min="-12" max="12" step=".5" value={angle} onChange={event => setAngle(Number(event.target.value))} /></label>
          {box && <div className="field-grid crop-fields">{(['x', 'y', 'width', 'height'] as const).map(key => <label key={key}>Crop {key}<input type="number" min={key === 'width' || key === 'height' ? 8 : 0} max={key === 'x' || key === 'width' ? size.width : size.height} value={Math.round(box[key])} onChange={event => {
            const next = { ...box, [key]: Number(event.target.value) }; next.x = clamp(next.x, size.width - 8); next.y = clamp(next.y, size.height - 8); next.width = Math.max(8, clamp(next.width, size.width - next.x)); next.height = Math.max(8, clamp(next.height, size.height - next.y)); setBox(next);
          }} /></label>)}</div>}
        </>}
        {!image && <canvas ref={canvas} hidden />}
      </> : <>
        <canvas ref={pad} className="writing-pad" width="800" height="300" aria-label="Write your handwriting sample here" role="img"
          onPointerDown={event => {
            if (activePointer.current !== null || strokes.length >= 200) return;
            event.currentTarget.setPointerCapture(event.pointerId); activePointer.current = event.pointerId;
            if (!strokes.length) started.current = event.timeStamp;
            if (event.pointerType === 'pen') setPressureSource('measured');
            currentStroke.current = []; record(event);
          }} onPointerMove={record} onPointerUp={endStroke} onPointerCancel={endStroke} />
        <div className="button-row"><button onClick={() => setStrokes([])} disabled={busy || !strokes.length}>Clear sample</button><span className="muted">{strokes.length} strokes recorded</span></div>
      </>}
      <div className="field-grid"><label>Reference name<input value={name} maxLength={200} onChange={event => setName(event.target.value)} /></label>
        <label>Reference type<select value={kind} onChange={event => setKind(event.target.value as typeof kind)}><option value="text">Handwritten text</option><option value="symbol">Math symbol</option><option value="drawing">Drawing</option></select></label></div>
      <label>What does it say? {kind !== 'symbol' && <span className="muted">(optional)</span>}<input value={label} maxLength={100} onChange={event => setLabel(event.target.value)} placeholder={kind === 'symbol' ? 'For example: ∫, θ, or →' : 'Transcription of this crop'} /></label>
      {kind === 'symbol' && <p className="helper">Use the actual character, such as ∫, rather than its LaTeX command.</p>}
      {kind === 'drawing' && <p className="helper">Drawing examples inform the pen profile. Add labeled symbols to reuse particular marks.</p>}
      {kind === 'text' && <label className="check"><input type="checkbox" checked={ruling} onChange={event => setRuling(event.target.checked)} />Remove isolated paper rules</label>}
      {mode === 'image' && kind === 'text' && <label className="check"><input type="checkbox" checked={batchLines} onChange={event => setBatchLines(event.target.checked)} />Auto-slice all detected lines in this crop</label>}
      <button onClick={() => void suggestLabel()} disabled={busy || (mode === 'image' ? !image : !strokes.length)}>Suggest label with local vision</button>
      {suggestion && <p role="status" className="helper">{suggestion}</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
    <footer className="dialog-footer"><span className="helper">Saved on this computer</span><button className="primary" disabled={busy || (mode === 'image' ? !image : !strokes.length) || (kind === 'symbol' && !label.trim())} onClick={() => void save()}>{busy ? 'Processing reference…' : 'Save reference'}</button></footer>
  </Dialog>;
}
