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

export function linedAccentColor(hex: string): string {
  const clean = /^#[0-9a-fA-F]{6}$/.test(hex) ? hex : '#b4a36e';
  const channel = (start: number) => Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(start, start + 2), 16) * 0.78))).toString(16).padStart(2, '0');
  return `#${channel(1)}${channel(3)}${channel(5)}`;
}

export function linedRuleYs(page: Page): number[] {
  if (page.paper.style !== 'lined') return [];
  const ys: number[] = [];
  for (let y = 74; y <= page.height - 24; y += page.paper.spacing) ys.push(y);
  return ys;
}

export function linedAccentPaths(page: Page): { top: string; bottom: string } {
  const ys = linedRuleYs(page);
  if (!ys.length) return { top: '', bottom: '' };
  const right = page.width - 52;
  return {
    top: `M52,${ys[0]}H${right}`,
    bottom: ys.length > 1 ? `M52,${ys[ys.length - 1]}H${right}` : '',
  };
}

export function paperLines(page: Page): string {
  let path = '';
  const { paper, width, height } = page;
  if (paper.style === 'lined') {
    for (const y of linedRuleYs(page)) path += `M52,${y}H${width - 52}`;
  } else if (paper.style === 'grid') {
    for (let y = paper.spacing; y < height; y += paper.spacing) path += `M0,${y}H${width}`;
    for (let x = paper.spacing; x < width; x += paper.spacing) path += `M${x},0V${height}`;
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
    else {
      paper += `<path d="${paperLines(page)}" fill="none" stroke="${escape(page.paper.lineColor)}" stroke-width=".65"/>`;
      if (page.paper.style === 'lined') {
        const accent = escape(linedAccentColor(page.paper.lineColor));
        const { top, bottom } = linedAccentPaths(page);
        if (top) paper += `<path d="${top}" fill="none" stroke="${accent}" stroke-width="1.15"/>`;
        if (bottom) paper += `<path d="${bottom}" fill="none" stroke="${accent}" stroke-width=".85"/>`;
      }
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${page.width}" height="${page.height}" viewBox="0 0 ${page.width} ${page.height}">${paper}${page.strokes.map(stroke => `<path d="${strokePath(stroke)}" fill="${escape(stroke.color)}"/>`).join('')}</svg>`;
}

export function timelineCount(stroke: Stroke, time: number): number {
  let low = 0, high = stroke.points.length;
  while (low < high) { const middle = (low+high) >> 1; if (stroke.points[middle].t <= time) low = middle+1; else high = middle; }
  return low;
}
