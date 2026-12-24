"""Harvest Timothy's real personal math symbols from Flexcil vector bands with strict geometric verification."""
import json
import math
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw
from scripts.build_vector_training_data import cluster_strokes_by_gap

ROOT = Path('.local/timothy_run')
PROFILES = ('b2a22b97-bf03-4fbc-9687-143a20428fa6', '97af0145-8833-4041-9e49-ceb39a2cde8e')

SYMBOL_SPECS = {
    '=': (2, 2, 0.90, 4.50, 0.15, 0.75),
    '+': (2, 2, 0.65, 1.55, 0.40, 1.15),
    '-': (1, 1, 2.20, 12.0, 0.02, 0.30),
    '×': (2, 2, 0.60, 1.55, 0.40, 1.10),
    '(': (1, 1, 0.16, 0.52, 0.80, 2.20),
    ')': (1, 1, 0.16, 0.52, 0.80, 2.20),
    '<': (1, 1, 0.45, 1.35, 0.40, 1.10),
    '>': (1, 1, 0.45, 1.35, 0.40, 1.10),
    '≤': (2, 2, 0.45, 1.30, 0.50, 1.30),
    '≥': (2, 2, 0.45, 1.30, 0.50, 1.30),
    '≠': (3, 3, 0.55, 1.50, 0.50, 1.35),
    '≈': (2, 2, 0.95, 3.00, 0.25, 0.85),
    '≡': (3, 3, 0.75, 2.40, 0.40, 1.10),
    '∫': (1, 1, 0.16, 0.52, 1.10, 2.80),
    '√': (1, 1, 0.55, 2.20, 0.80, 2.40),
    '∈': (2, 2, 0.50, 1.30, 0.55, 1.35),
    '∧': (1, 1, 0.50, 1.40, 0.50, 1.30),
    '∨': (1, 1, 0.50, 1.40, 0.50, 1.30),
    '~': (1, 1, 1.40, 4.00, 0.12, 0.50),
    '∪': (1, 1, 0.50, 1.40, 0.50, 1.30),
    '∩': (1, 1, 0.50, 1.40, 0.50, 1.30),
    '|': (1, 1, 0.02, 0.20, 0.75, 2.40),
    '%': (3, 3, 0.55, 1.35, 0.65, 1.55),
}


def _box(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), max(xs), min(ys), max(ys), max(xs) - min(xs), max(ys) - min(ys)


def _check_symbol_shape(sym, sts, minx, maxx, miny, maxy, w, h):
    if sym == '=':
        for s in sts:
            _, _, _, _, sw, sh = _box(s)
            if sw <= sh * 1.8:
                return False
        ym0 = 0.5 * (min(p[1] for p in sts[0]) + max(p[1] for p in sts[0]))
        ym1 = 0.5 * (min(p[1] for p in sts[1]) + max(p[1] for p in sts[1]))
        return abs(ym0 - ym1) > 0.35 * h
    if sym == '+':
        s0, s1 = sts
        b0, b1 = _box(s0), _box(s1)
        if b0[4] > b0[5] * 1.8 and b1[5] > b1[4] * 1.8:
            hb, vb = b0, b1
        elif b1[4] > b1[5] * 1.8 and b0[5] > b0[4] * 1.8:
            hb, vb = b1, b0
        else:
            return False
        h_ymid = 0.5 * (hb[2] + hb[3])
        v_xmid = 0.5 * (vb[0] + vb[1])
        return (miny + 0.28 * h <= h_ymid <= maxy - 0.28 * h) and (minx + 0.28 * w <= v_xmid <= maxx - 0.28 * w)
    if sym == '-':
        pts = sts[0]
        return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) > 0.85 * w
    if sym == '×':
        for s in sts:
            _, _, _, _, sw, sh = _box(s)
            if sw < 0.55 * w or sh < 0.55 * h:
                return False
        d0 = (sts[0][-1][0] - sts[0][0][0]) * (sts[0][-1][1] - sts[0][0][1])
        d1 = (sts[1][-1][0] - sts[1][0][0]) * (sts[1][-1][1] - sts[1][0][1])
        return (d0 > 0 and d1 < 0) or (d0 < 0 and d1 > 0)
    if sym in ('(', ')'):
        pts = sts[0]
        if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 0.65 * h:
            return False
        if sym == '(':
            return pts[0][0] > minx + 0.30 * w and pts[-1][0] > minx + 0.30 * w
        return pts[0][0] < maxx - 0.30 * w and pts[-1][0] < maxx - 0.30 * w
    if sym == '|':
        pts = sts[0]
        return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) > 0.88 * h
    if sym in ('<', '>'):
        pts = sts[0]
        if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 0.55 * h:
            return False
        if sym == '<':
            return pts[0][0] > minx + 0.45 * w and pts[-1][0] > minx + 0.45 * w
        return pts[0][0] < maxx - 0.45 * w and pts[-1][0] < maxx - 0.45 * w
    if sym in ('≤', '≥'):
        b0, b1 = _box(sts[0]), _box(sts[1])
        if b0[4] > b0[5] * 2.0:
            bar_b, v_s, v_b = b0, sts[1], b1
        elif b1[4] > b1[5] * 2.0:
            bar_b, v_s, v_b = b1, sts[0], b0
        else:
            return False
        if 0.5 * (bar_b[2] + bar_b[3]) <= 0.5 * (v_b[2] + v_b[3]):
            return False
        if sym == '≤':
            return v_s[0][0] > v_b[0] + 0.45 * v_b[4] and v_s[-1][0] > v_b[0] + 0.45 * v_b[4]
        return v_s[0][0] < v_b[1] - 0.45 * v_b[4] and v_s[-1][0] < v_b[1] - 0.45 * v_b[4]
    if sym == '≠':
        bars = [s for s in sts if _box(s)[4] > _box(s)[5] * 2.0]
        slash = [s for s in sts if _box(s)[5] > 0.55 * h]
        return len(bars) == 2 and len(slash) == 1
    if sym == '≈':
        for s in sts:
            _, _, _, _, sw, sh = _box(s)
            if sw < 0.65 * w or sh < 0.08 * h or sw <= sh * 1.8:
                return False
        return True
    if sym == '≡':
        for s in sts:
            _, _, _, _, sw, sh = _box(s)
            if sw < 0.65 * w or sw <= sh * 2.2:
                return False
        return True
    if sym == '∫':
        pts = sts[0]
        if math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 0.72 * h:
            return False
        return (pts[0][1] < miny + 0.25 * h and pts[-1][1] > maxy - 0.25 * h) or (pts[-1][1] < miny + 0.25 * h and pts[0][1] > maxy - 0.25 * h)
    if sym == '√':
        pts = sts[0]
        bot = max(pts, key=lambda p: p[1])
        return pts[0][0] < minx + 0.28 * w and pts[-1][0] > maxx - 0.25 * w and pts[-1][1] < miny + 0.28 * h and minx + 0.18 * w <= bot[0] <= maxx - 0.25 * w
    if sym == '∈':
        b0, b1 = _box(sts[0]), _box(sts[1])
        if b0[4] > b0[5] * 2.0:
            bar_b, c_b = b0, b1
        elif b1[4] > b1[5] * 2.0:
            bar_b, c_b = b1, b0
        else:
            return False
        ym = 0.5 * (bar_b[2] + bar_b[3])
        return c_b[5] > 0.75 * h and miny + 0.30 * h <= ym <= maxy - 0.30 * h
    if sym in ('∧', '∩'):
        pts = sts[0]
        return pts[0][1] > miny + 0.55 * h and pts[-1][1] > miny + 0.55 * h
    if sym in ('∨', '∪'):
        pts = sts[0]
        return pts[0][1] < miny + 0.45 * h and pts[-1][1] < miny + 0.45 * h
    if sym == '%':
        slash = [s for s in sts if _box(s)[5] > 0.60 * h]
        dots = [s for s in sts if _box(s)[5] < 0.45 * h]
        return len(slash) == 1 and len(dots) == 2
    return True


def harvest(max_per_sym=8, write_to_profiles=False):
    raw_path = ROOT / 'vector_dataset' / 'raw_bands.jsonl'
    trans_path = ROOT / 'vector_dataset' / 'transcriptions.jsonl'
    raw_rows = [json.loads(l) for l in raw_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    trans_map = {r['id']: r['label'] for r in [json.loads(l) for l in trans_path.read_text(encoding='utf-8').splitlines() if l.strip()]}

    harvested = defaultdict(list)
    for row in raw_rows:
        lbl = trans_map.get(row['id'], '')
        if not lbl:
            continue
        present_syms = [s for s in SYMBOL_SPECS if s in lbl]
        if not present_syms:
            continue
        clusters = cluster_strokes_by_gap(row['strokes'], gap_thresh=2.2)
        if not clusters:
            continue
        hs_all = [max(p[1] for x in cl for p in x['pts']) - min(p[1] for x in cl for p in x['pts']) for cl in clusters]
        med_h = max(4.0, statistics.median(hs_all))

        for cl in clusters:
            sts = [x['pts'] for x in cl]
            pts = [p for st in sts for p in st]
            minx, maxx, miny, maxy, w, h = _box(pts)
            if h < 1.5 or w < 0.8:
                continue
            aspect = w / max(h, 0.5)
            rel_h = h / med_h
            for sym in present_syms:
                if len(harvested[sym]) >= max_per_sym:
                    continue
                min_s, max_s, min_a, max_a, min_rh, max_rh = SYMBOL_SPECS[sym]
                if not (min_s <= len(sts) <= max_s and min_a <= aspect <= max_a and min_rh <= rel_h <= max_rh):
                    continue
                if not _check_symbol_shape(sym, sts, minx, maxx, miny, maxy, w, h):
                    continue
                norm_sts = [[{'x': round(p[0] - minx, 3), 'y': round(p[1] - miny, 3), 'p': 0.5, 't': idx * 8.0}
                             for idx, p in enumerate(st)] for st in sts]
                harvested[sym].append({'strokes': norm_sts, 'w': w, 'h': h, 'src': row['id']})
                break

    KEEP_INDICES = {
        '%': [2],
        '(': [0, 1, 2, 3, 5, 6, 7],
        ')': [0, 1, 2, 3, 4, 5, 6],
        '+': [0, 1, 2, 3, 4, 5, 6],
        '-': [0],
        '<': [2, 5, 7],
        '=': [0, 1, 2, 3, 4, 5, 6, 7],
        '>': [0, 1, 2, 3, 4, 5, 6, 7],
        '|': [1, 2, 4, 5, 6],
        '~': [0, 1, 2, 3, 4, 5, 6],
        '×': [0, 1, 2, 3, 4, 5, 6],
        '∈': [0, 2, 4],
        '√': [0],
        '∧': [0, 1, 2, 3, 4, 5, 6, 7],
        '∨': [1, 2, 3, 4, 5, 6, 7],
        '∩': [0, 1, 2, 3, 4, 5],
        '∪': [1, 3, 4, 5],
        '∫': [0, 1, 5, 6],
        '≈': [1, 2, 3],
        '≠': [0, 1, 2, 3, 4],
        '≡': [0, 1, 2, 3, 4, 5, 6, 7],
        '≤': [0, 1, 2, 3, 4, 5, 6, 7],
    }
    for sym, keep in KEEP_INDICES.items():
        if sym in harvested:
            harvested[sym] = [harvested[sym][i] for i in keep if i < len(harvested[sym])]

    syms_found = sorted(harvested.keys())
    cols = max(1, max_per_sym)
    cw, ch = 56, 56
    im = Image.new('RGB', (120 + cols * cw, max(120, len(syms_found) * ch + 40)), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'Harvested Personal Math Symbols ({len(syms_found)} symbols)', fill='#193782')
    for r_idx, sym in enumerate(syms_found):
        y0 = 34 + r_idx * ch
        dr.text((12, y0 + 18), f'{sym} ({len(harvested[sym])})', fill='#35558a')
        for c_idx, item in enumerate(harvested[sym]):
            x0 = 100 + c_idx * cw
            sc = min((cw - 14) / max(1e-3, item['w']), (ch - 14) / max(1e-3, item['h']))
            ox = x0 + (cw - item['w'] * sc) * 0.5
            oy = y0 + (ch - item['h'] * sc) * 0.5
            for st in item['strokes']:
                if len(st) >= 2:
                    dr.line([(ox + p['x'] * sc, oy + p['y'] * sc) for p in st], fill='#1e293b', width=2)
    qa_out = ROOT / 'harvested_symbols_qa.png'
    im.save(qa_out)
    print(f'Harvested {len(syms_found)} symbols ({sum(len(v) for v in harvested.values())} variants). QA -> {qa_out}')

    if write_to_profiles:
        for pid in PROFILES:
            pdir = ROOT / 'profiles' / pid
            doc_path = pdir / 'document.json'
            if not doc_path.is_file():
                continue
            doc = json.loads(doc_path.read_text(encoding='utf-8'))
            syms_map = doc.setdefault('symbols', {})
            for sym, items in harvested.items():
                if not items:
                    continue
                code = ord(sym)
                for old_id in list(syms_map.get(sym, [])):
                    if old_id.startswith(f'harv_{code}_'):
                        shutil.rmtree(pdir / old_id, ignore_errors=True)
                ids = [x for x in syms_map.get(sym, []) if not x.startswith(f'harv_{code}_')]
                for idx_v, item in enumerate(items):
                    rid = f'harv_{code}_{idx_v:02d}'
                    rdir = pdir / rid
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / 'strokes.json').write_text(json.dumps(item['strokes']), encoding='utf-8')
                    ids.append(rid)
                syms_map[sym] = ids
            doc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'Updated profile {pid}: {len(syms_map)} total symbol keys')


if __name__ == '__main__':
    write = '--write' in sys.argv
    harvest(write_to_profiles=write)
