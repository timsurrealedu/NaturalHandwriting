import type { Page, Stroke } from './model';

export function strokePath(stroke: Stroke, count = stroke.points.length): string {
  let path = '';
  for (let i = 0; i < Math.min(count, stroke.points.length); i++) {
    const point = stroke.points[i];
    const radius = stroke.width * (.65 + .7 * point.p);
    path += `M${point.x-radius},${point.y}a${radius},${radius} 0 1,0 ${radius*2},0a${radius},${radius} 0 1,0 ${-radius*2},0Z`;
    const before = stroke.points[i-1];
    if (!before) continue;
    const dx = point.x-before.x, dy = point.y-before.y, distance = Math.hypot(dx,dy);
    if (!distance) continue;
    const nx = -dy/distance, ny = dx/distance, previous = stroke.width*(.65+.7*before.p);
    path += `M${before.x+nx*previous},${before.y+ny*previous}L${point.x+nx*radius},${point.y+ny*radius}L${point.x-nx*radius},${point.y-ny*radius}L${before.x-nx*previous},${before.y-ny*previous}Z`;
  }
  return path;
}

export function paperLines(page: Page): string {
  let path = '';
  const { paper, width, height } = page;
  if (paper.style === 'lined' || paper.style === 'grid') {
    for (let y = paper.style === 'lined' ? 74 : paper.spacing; y < height; y += paper.spacing)
      path += `M${paper.style === 'lined' ? 52 : 0},${y}H${paper.style === 'lined' ? width-52 : width}`;
    if (paper.style === 'grid') for (let x = paper.spacing; x < width; x += paper.spacing) path += `M${x},0V${height}`;
  }
  return path;
}

export function pageSvg(page: Page, background = true): string {
  // Colors are validated at the API boundary; escape also protects imported/exported metadata.
  const escape = (value: string) => value.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' })[c]!);
  let paper = '';
  if (background) {
    paper = `<rect width="100%" height="100%" fill="${escape(page.paper.color)}"/>`;
    if (page.paper.style === 'dot') paper += `<defs><pattern id="dots" x="${page.paper.spacing/2}" y="${page.paper.spacing/2}" width="${page.paper.spacing}" height="${page.paper.spacing}" patternUnits="userSpaceOnUse"><circle cx="${page.paper.spacing/2}" cy="${page.paper.spacing/2}" r="1" fill="${escape(page.paper.lineColor)}"/></pattern></defs><rect x="${page.paper.spacing-1}" y="${page.paper.spacing-1}" width="${page.width-page.paper.spacing+1}" height="${page.height-page.paper.spacing+1}" fill="url(#dots)"/>`;
    else paper += `<path d="${paperLines(page)}" fill="none" stroke="${escape(page.paper.lineColor)}" stroke-width=".65"/>`;
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${page.width}" height="${page.height}" viewBox="0 0 ${page.width} ${page.height}">${paper}${page.strokes.map(stroke => `<path d="${strokePath(stroke)}" fill="${escape(stroke.color)}"/>`).join('')}</svg>`;
}

export function timelineCount(stroke: Stroke, time: number): number {
  let low = 0, high = stroke.points.length;
  while (low < high) { const middle = (low+high) >> 1; if (stroke.points[middle].t <= time) low = middle+1; else high = middle; }
  return low;
}
