import { describe, expect, it } from 'vitest';
import { paperLines, pageSvg, strokePath, timelineCount } from '../src/ink';
import { DEFAULT_PAPER, type Page, type Stroke } from '../src/model';
const stroke: Stroke = { id: 'sample', tool: 'pen', color: '#253044', width: 1, rendering: 'direct', pressureSensitive: true,
  points: [{ x: 20, y: 40, p: 0, t: 100 }, { x: 25, y: 43, p: 1, t: 250 }, { x: 29, y: 46, p: .4, t: 400 }] };
const page: Page = { id: 'page', width: 794, height: 1123, paper: DEFAULT_PAPER, strokes: [stroke] };
describe('Editable ink and export', () => {
  it('uses pressure discs and connected outlines compatible with Slate', () => {
    const result = strokePath(stroke);
    expect(result).toContain('a0.65,0.65'); expect(result).toContain('a1.35,1.35'); expect(result).toContain('L');
    expect(result).not.toMatch(/NaN|Infinity/); expect(strokePath(stroke, 1)).not.toContain('L');
  });
  it('plays samples in their saved temporal order, including edge times', () => {
    expect(timelineCount(stroke, 99)).toBe(0); expect(timelineCount(stroke, 250)).toBe(2); expect(timelineCount(stroke, Infinity)).toBe(3);
  });
  it('matches Slate line placement and creates all four paper styles', () => {
    expect(paperLines({ ...page, paper: { ...DEFAULT_PAPER, style: 'lined' } })).toContain('M52,74H742');
    expect(paperLines(page)).toContain('M24,0V1123');
    expect(paperLines({ ...page, paper: { ...DEFAULT_PAPER, style: 'blank' } })).toBe('');
    expect(pageSvg({ ...page, paper: { ...DEFAULT_PAPER, style: 'dot' } })).toContain('<pattern');
  });
  it('exports vector ink, with optional transparent paper and escaped metadata', () => {
    expect(pageSvg(page)).toContain(strokePath(stroke));
    expect(pageSvg(page, false)).not.toContain('<rect');
    expect(pageSvg({ ...page, strokes: [{ ...stroke, color: '"><script>' }] })).not.toContain('<script>');
  });
});
