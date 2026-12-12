// Read-only visual verification with PDF.js when system Poppler is unavailable.
// Called with an isolated page from the project's browser tests.
import { readFile, mkdir } from 'node:fs/promises';
import { resolve } from 'node:path';
export async function renderPdfPage(page, input = '.local/verification/export.pdf', source = '../Slate/node_modules/pdfjs-dist/build') {
  const pdf = await readFile(input);
  const library = resolve(source);
  await page.setViewportSize({ width: 1000, height: 1420 });
  await page.route('http://pdf-verification.test/**', async route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/pdf.mjs' || path === '/pdf.worker.mjs') return route.fulfill({ contentType: 'application/javascript', body: await readFile(resolve(library, path.slice(1))) });
    if (path === '/input.pdf') return route.fulfill({ contentType: 'application/pdf', body: pdf });
    return route.fulfill({ contentType: 'text/html', body: `<body style="margin:0;background:#f7f8fa"><canvas aria-label="Rendered PDF page" role="img"></canvas><script type="module">
      import * as pdfjs from '/pdf.mjs'; pdfjs.GlobalWorkerOptions.workerSrc='/pdf.worker.mjs';
      const pdf=await pdfjs.getDocument('/input.pdf').promise; const page=await pdf.getPage(1);
      const viewport=page.getViewport({scale:1.6}), canvas=document.querySelector('canvas');
      canvas.width=viewport.width;canvas.height=viewport.height;
      await page.render({canvasContext:canvas.getContext('2d'),viewport}).promise;canvas.dataset.ready='true';
    </script>` });
  });
  await page.goto('http://pdf-verification.test/');
  await page.waitForSelector('canvas[data-ready="true"]');
  await mkdir('.local/verification', { recursive: true });
  await page.getByRole('img', { name: 'Rendered PDF page' }).screenshot({ path: '.local/verification/pdf-render.png' });
}
