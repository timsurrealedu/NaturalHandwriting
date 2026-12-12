import { GlobalWorkerOptions, OPS, Util, getDocument, type PDFDocumentProxy } from 'pdfjs-dist';
import workerSrc from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

GlobalWorkerOptions.workerSrc = workerSrc;

const DrawOPS = { moveTo: 0, lineTo: 1, curveTo: 2, quadraticCurveTo: 3, closePath: 4 } as const;

export interface PdfRenderResult {
  dataUrl: string;
  width: number;
  height: number;
  scale: number;
}

export type VectorStroke = { x: number; y: number }[];

export interface LoadedPdf {
  pageCount: number;
  renderPage: (pageNumber: number) => Promise<PdfRenderResult>;
  extractVectorHints: (pageNumber: number, scale: number, crop?: { x: number; y: number; width: number; height: number }) => Promise<VectorStroke[]>;
  destroy: () => Promise<void>;
}

function applyTransform(m: number[], x: number, y: number): { x: number; y: number } {
  return { x: m[0] * x + m[2] * y + m[4], y: m[1] * x + m[3] * y + m[5] };
}

function sampleCubic(
  p0: { x: number; y: number },
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  p3: { x: number; y: number },
  steps = 6,
): { x: number; y: number }[] {
  const pts: { x: number; y: number }[] = [];
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const u = 1 - t;
    pts.push({
      x: u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x,
      y: u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y,
    });
  }
  return pts;
}

function clipToBox(strokes: VectorStroke[], crop?: { x: number; y: number; width: number; height: number }): VectorStroke[] {
  if (!crop) return strokes;
  const x1 = crop.x + crop.width;
  const y1 = crop.y + crop.height;
  return strokes
    .map(stroke => stroke.filter(pt => pt.x >= crop.x - 4 && pt.x <= x1 + 4 && pt.y >= crop.y - 4 && pt.y <= y1 + 4))
    .filter(stroke => stroke.length >= 2)
    .map(stroke => stroke.map(pt => ({ x: pt.x - crop.x, y: pt.y - crop.y })));
}

export async function loadPdfDocument(file: File): Promise<LoadedPdf> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const doc: PDFDocumentProxy = await getDocument({ data: bytes }).promise;

  async function renderPage(pageNumber: number): Promise<PdfRenderResult> {
    const page = await doc.getPage(pageNumber);
    const base = page.getViewport({ scale: 1 });
    const scale = Math.min(2.4, 1500 / Math.max(base.width, base.height, 1));
    const viewport = page.getViewport({ scale });
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(8, Math.round(viewport.width));
    canvas.height = Math.max(8, Math.round(viewport.height));
    const context = canvas.getContext('2d')!;
    context.fillStyle = '#fffefb';
    context.fillRect(0, 0, canvas.width, canvas.height);
    await page.render({ canvas, canvasContext: context, viewport }).promise;
    return { dataUrl: canvas.toDataURL('image/png'), width: canvas.width, height: canvas.height, scale };
  }

  async function extractVectorHints(
    pageNumber: number,
    scale: number,
    crop?: { x: number; y: number; width: number; height: number },
  ): Promise<VectorStroke[]> {
    const page = await doc.getPage(pageNumber);
    const viewport = page.getViewport({ scale });
    const strokes: VectorStroke[] = [];
    const opList = await page.getOperatorList();
    let ctm = [...viewport.transform];
    const stack: number[][] = [];

    for (let i = 0; i < opList.fnArray.length; i++) {
      const fn = opList.fnArray[i];
      const args = opList.argsArray[i];
      if (fn === OPS.save) {
        stack.push([...ctm]);
      } else if (fn === OPS.restore) {
        if (stack.length) ctm = stack.pop()!;
      } else if (fn === OPS.transform && Array.isArray(args)) {
        ctm = Util.transform(ctm, args as number[]);
      } else if (fn === OPS.constructPath && Array.isArray(args)) {
        const data = args[1]?.[0];
        if (!data || typeof data.length !== 'number') continue;
        let current: VectorStroke = [];
        let cursor = { x: 0, y: 0 };
        let j = 0;
        while (j < data.length) {
          const op = data[j++];
          if (op === DrawOPS.moveTo) {
            if (current.length >= 2) strokes.push(current);
            cursor = applyTransform(ctm, data[j++], data[j++]);
            current = [cursor];
          } else if (op === DrawOPS.lineTo) {
            cursor = applyTransform(ctm, data[j++], data[j++]);
            current.push(cursor);
          } else if (op === DrawOPS.curveTo) {
            const p1 = applyTransform(ctm, data[j++], data[j++]);
            const p2 = applyTransform(ctm, data[j++], data[j++]);
            const p3 = applyTransform(ctm, data[j++], data[j++]);
            current.push(...sampleCubic(cursor, p1, p2, p3));
            cursor = p3;
          } else if (op === DrawOPS.quadraticCurveTo) {
            const q1 = applyTransform(ctm, data[j++], data[j++]);
            const q2 = applyTransform(ctm, data[j++], data[j++]);
            const p1 = { x: cursor.x + (2 / 3) * (q1.x - cursor.x), y: cursor.y + (2 / 3) * (q1.y - cursor.y) };
            const p2 = { x: q2.x + (2 / 3) * (q1.x - q2.x), y: q2.y + (2 / 3) * (q1.y - q2.y) };
            current.push(...sampleCubic(cursor, p1, p2, q2, 4));
            cursor = q2;
          } else if (op === DrawOPS.closePath) {
            if (current.length >= 2) current.push(current[0]);
          } else {
            break;
          }
        }
        if (current.length >= 2) strokes.push(current);
        if (strokes.length >= 400) break;
      }
    }

    const annotations = await page.getAnnotations().catch(() => []);
    for (const ann of annotations) {
      if (Array.isArray(ann.inkLists)) {
        for (const list of ann.inkLists) {
          if (!Array.isArray(list) || list.length < 2) continue;
          const mapped: VectorStroke = [];
          for (const pt of list) {
            if (typeof pt?.x === 'number' && typeof pt?.y === 'number') {
              mapped.push(applyTransform(viewport.transform, pt.x, pt.y));
            }
          }
          if (mapped.length >= 2) strokes.push(mapped);
        }
      }
    }

    return clipToBox(strokes, crop).slice(0, 200);
  }

  return {
    pageCount: doc.numPages,
    renderPage,
    extractVectorHints,
    destroy: () => doc.destroy(),
  };
}
