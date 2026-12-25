import type { Notebook, Page } from './model';
import { linedAccentColor, linedRuleYs, pageSvg, strokePath } from './ink';
import { saveBlob } from './api';

export async function pagePng(page: Page, scale = 2): Promise<Blob> {
  const blob = new Blob([pageSvg(page)], { type: 'image/svg+xml' });
  const url = URL.createObjectURL(blob), image = new Image();
  try {
    image.src = url; await image.decode();
    const canvas = document.createElement('canvas'); canvas.width = page.width*scale; canvas.height = page.height*scale;
    canvas.getContext('2d')!.drawImage(image,0,0,canvas.width,canvas.height);
    return await new Promise<Blob>((resolve,reject) => canvas.toBlob(value => value ? resolve(value) : reject(new Error('The page image could not be prepared.')), 'image/png'));
  } finally { URL.revokeObjectURL(url); }
}

export async function exportNotebook(notebook: Notebook, format: string, selectedPage: number) {
  const page = notebook.pages[selectedPage];
  if (format === 'svg') { saveBlob(new Blob([pageSvg(page)], { type: 'image/svg+xml' }), `${notebook.title}-${selectedPage+1}.svg`); return; }
  if (format === 'png') { saveBlob(await pagePng(page), `${notebook.title}-${selectedPage+1}.png`); return; }
  const { PDFDocument, rgb } = await import('pdf-lib');
  const pdf = await PDFDocument.create();
  pdf.setTitle(notebook.title);
  for (const source of notebook.pages) {
    const target = pdf.addPage([source.width*.75,source.height*.75]);
    const convert = (hex: string) => rgb(parseInt(hex.slice(1,3),16)/255,parseInt(hex.slice(3,5),16)/255,parseInt(hex.slice(5,7),16)/255);
    const scale = .75;
    target.drawRectangle({ x: 0,y:0,width:source.width*scale,height:source.height*scale,color:convert(source.paper.color) });
    const ink = convert(source.paper.lineColor);
    const { style, spacing } = source.paper;
    if (style === 'lined') {
      const accent = convert(linedAccentColor(source.paper.lineColor));
      const ys = linedRuleYs(source);
      ys.forEach((y, idx) => {
        const isTop = idx === 0;
        const isBottom = ys.length > 1 && idx === ys.length - 1;
        target.drawLine({
          start: { x: 52 * scale, y: (source.height - y) * scale },
          end: { x: (source.width - 52) * scale, y: (source.height - y) * scale },
          color: isTop || isBottom ? accent : ink,
          thickness: (isTop ? 1.15 : isBottom ? 0.85 : 0.65) * scale,
        });
      });
    } else if (style === 'grid') {
      for (let y = spacing; y < source.height; y += spacing)
        target.drawLine({ start:{x:0,y:(source.height-y)*scale},end:{x:source.width*scale,y:(source.height-y)*scale},color:ink,thickness:.65*scale });
      for (let x=spacing;x<source.width;x+=spacing) target.drawLine({start:{x:x*scale,y:0},end:{x:x*scale,y:source.height*scale},color:ink,thickness:.65*scale});
    } else if (style==='dot') for (let y=spacing;y<source.height;y+=spacing) for (let x=spacing;x<source.width;x+=spacing) target.drawCircle({x:x*scale,y:(source.height-y)*scale,size:scale,color:ink});
    for (const stroke of source.strokes) {
      // The same pressure-aware outlines used on screen are retained as vector paths in PDF.
      target.drawSvgPath(strokePath(stroke),{ x:0,y:source.height*scale,scale,color:convert(stroke.color) });
    }
  }
  saveBlob(new Blob([await pdf.save() as Uint8Array<ArrayBuffer>],{type:'application/pdf'}),notebook.title+'.pdf');
}
