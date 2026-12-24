"""Build V19 dataset & harvest personal symbols from Copywrite-TimmyWrote.pdf (Flexcil /InkList)."""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from backend.marks import _resample_polyline
from backend.neural import CHARS
from scripts.build_v14_HEXi_dataset import _make_record, _polylines_to_seq_with_base
from scripts.build_v15_consistent_words_dataset import TARGET_XH, _soft_norm_word_xh, _stitch_v15_word
from scripts.build_vector_training_data import decode_luhman_sequence, level_raw_strokes

ALLOWED = set(CHARS)
PDF_PATH = Path('Copywrite-TimmyWrote.pdf')
ROOT = Path('.local/timothy_run')
PROFILES = ('b2a22b97-bf03-4fbc-9687-143a20428fa6', '97af0145-8833-4041-9e49-ceb39a2cde8e')
MEDIA_H = 1024.0


def parse_flexcil_inklist_pages(pdf_path: Path) -> list[list[list[tuple[float, float]]]]:
    """Extract ordered Y-down strokes from Flexcil /InkList PDF annotations per page."""
    raw = pdf_path.read_bytes()
    objs = {}
    for m in re.finditer(rb'(\d+)\s+0\s+obj\b(.*?)endobj', raw, re.S):
        objs[int(m.group(1))] = m.group(2)

    pages = []
    for oid, body in sorted(objs.items()):
        if not (re.search(rb'/Type\s*/Page\b', body) and not re.search(rb'/Type\s*/Pages\b', body)):
            continue
        annots = re.search(rb'/Annots\s*\[([^\]]+)\]', body)
        ann_refs = [int(x) for x in re.findall(rb'(\d+)\s+0\s+R', annots.group(1))] if annots else []
        strokes = []
        for aid in ann_refs:
            ab = objs.get(aid, b'')
            im = re.search(rb'/InkList\s*\[\s*\[([^\]]+)\]', ab, re.S)
            if not im:
                continue
            nums = [float(x) for x in im.group(1).split()]
            pts = [(nums[i], MEDIA_H - nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            if not pts:
                continue
            if len(pts) == 1 or (len(pts) >= 2 and all(math.hypot(p[0] - pts[0][0], p[1] - pts[0][1]) < 0.05 for p in pts[1:])):
                x0, y0 = pts[0]
                pts = [(x0, y0), (x0 + 0.35, y0 + 0.35)]
            strokes.append(pts)
        pages.append(strokes)
    return pages


def _stroke_meta(idx: int, pts: list[tuple[float, float]]) -> dict:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {
        'idx': idx,
        'pts': pts,
        'minx': min(xs),
        'maxx': max(xs),
        'miny': min(ys),
        'maxy': max(ys),
        'ymid': 0.5 * (min(ys) + max(ys)),
        'w': max(xs) - min(xs),
        'h': max(ys) - min(ys),
    }


def group_rows(strokes: list[list[tuple[float, float]]], y_min: float, y_thresh: float = 12.0) -> list[dict]:
    meta = []
    for idx, pts in enumerate(strokes):
        m = _stroke_meta(idx, pts)
        if m['ymid'] < y_min:
            continue
        meta.append(m)
    rows = []
    for m in sorted(meta, key=lambda x: x['ymid']):
        if not rows or m['ymid'] - rows[-1]['ymid'] > y_thresh:
            rows.append({'ymid': m['ymid'], 'items': [m]})
        else:
            r = rows[-1]
            r['items'].append(m)
            r['ymid'] = sum(x['ymid'] for x in r['items']) / len(r['items'])
    return rows


def cluster_row_x(items: list[dict], x_gap: float) -> list[list[list[tuple[float, float]]]]:
    by_x = sorted(items, key=lambda x: x['minx'])
    clusters = []
    for it in by_x:
        if not clusters or it['minx'] > clusters[-1]['maxx'] + x_gap:
            clusters.append({'minx': it['minx'], 'maxx': it['maxx'], 'items': [it]})
        else:
            cl = clusters[-1]
            cl['maxx'] = max(cl['maxx'], it['maxx'])
            cl['items'].append(it)
    out = []
    for cl in clusters:
        # Preserve original stroke writing order inside each character/token cluster
        sts = [x['pts'] for x in sorted(cl['items'], key=lambda x: x['idx'])]
        out.append(sts)
    return out


def cluster_row_x_meta(items: list[dict], x_gap: float) -> list[dict]:
    by_x = sorted(items, key=lambda x: x['minx'])
    clusters = []
    for it in by_x:
        if not clusters or it['minx'] > clusters[-1]['maxx'] + x_gap:
            clusters.append({'minx': it['minx'], 'maxx': it['maxx'], 'miny': it['miny'], 'maxy': it['maxy'], 'items': [it]})
        else:
            cl = clusters[-1]
            cl['maxx'] = max(cl['maxx'], it['maxx'])
            cl['miny'] = min(cl['miny'], it['miny'])
            cl['maxy'] = max(cl['maxy'], it['maxy'])
            cl['items'].append(it)
    return clusters


def _merge_adjacent_rows(rows: list[dict], idx_a: int, idx_b: int) -> list[dict]:
    merged_items = rows[idx_a]['items'] + rows[idx_b]['items']
    merged = {
        'ymid': sum(x['ymid'] for x in merged_items) / len(merged_items),
        'items': merged_items,
    }
    out = list(rows[:idx_a]) + [merged] + list(rows[idx_b + 1:])
    return out


def _bbox(sts: list[list[tuple[float, float]]]) -> tuple[float, float, float, float, float, float]:
    pts = [p for st in sts for p in st]
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    return minx, maxx, miny, maxy, maxx - minx, maxy - miny


def _normalize_symbol(sts: list[list[tuple[float, float]]]) -> dict:
    minx, _, miny, _, w, h = _bbox(sts)
    norm_sts = [
        [{'x': round(p[0] - minx, 3), 'y': round(p[1] - miny, 3), 'p': 0.5, 't': i * 8.0} for i, p in enumerate(st)]
        for st in sts
    ]
    return {'strokes': norm_sts, 'w': max(0.5, w), 'h': max(0.5, h)}


def _scale_and_encode_glyph(
    sts: list[list[tuple[float, float]]],
    scale: float,
    baseline_y_pdf: float | None = None,
    step: float = 0.72,
    fixed_base_off: float | None = None,
) -> tuple[np.ndarray, float]:
    """Scale strokes uniformly, resample, encode to Luhman (dx, dy, lift), return (arr, base_off)."""
    minx, _, miny, maxy, _, _ = _bbox(sts)
    origin_y = miny
    scaled = []
    for st in sts:
        s_pts = [((p[0] - minx) * scale, (p[1] - origin_y) * scale) for p in st]
        if len(s_pts) >= 2:
            total_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(s_pts, s_pts[1:]))
            if total_len < step * 1.1:
                rs = [s_pts[0], s_pts[-1]]
            else:
                rs = _resample_polyline(s_pts, step=step)
            if len(rs) >= 2:
                scaled.append(rs)
    if not scaled:
        raise ValueError('Empty glyph after scaling')
    base_y = (baseline_y_pdf - origin_y) * scale if baseline_y_pdf is not None else (maxy - origin_y) * scale
    arr, base_off, _ = _polylines_to_seq_with_base(scaled, base_y, 3.10)
    if fixed_base_off is not None:
        base_off = fixed_base_off
    return arr, base_off


def _scale_and_encode_token(
    sts: list[list[tuple[float, float]]],
    label: str,
    target_scale: float | None = None,
    step: float = 0.72,
    level: bool = True,
) -> np.ndarray:
    """Scale a multi-char word/number/line uniformly to V18 Luhman scale and resample."""
    if level and len(sts) >= 4:
        sts = level_raw_strokes(sts)
    minx, _, miny, maxy, _, h = _bbox(sts)
    if target_scale is None:
        # Fallback if needed
        target_scale = 5.7 / max(1.0, h)
    scaled = []
    for st in sts:
        s_pts = [((p[0] - minx) * target_scale, (p[1] - miny) * target_scale) for p in st]
        if len(s_pts) >= 2:
            total_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(s_pts, s_pts[1:]))
            rs = [s_pts[0], s_pts[-1]] if total_len < step * 1.1 else _resample_polyline(s_pts, step=step)
            if len(rs) >= 2:
                scaled.append(rs)
    arr, _, _ = _polylines_to_seq_with_base(scaled, (maxy - miny) * target_scale, TARGET_XH)
    return arr


def _make_record_custom_base(rid: str, label: str, arr: np.ndarray, base_off: float | None = None) -> dict:
    rec = _make_record(rid, label, arr)
    if base_off is not None:
        rec['base_off'] = round(float(base_off), 4)
    return rec


def _assert_chars_ok(label: str, ctx: str) -> None:
    bad = [c for c in label if c not in ALLOWED]
    if bad:
        raise ValueError(f'{ctx}: disallowed chars {bad!r} in label {label!r}')


def _check_finite_seq(seq, ctx: str) -> None:
    assert len(seq) >= 2, f'{ctx}: seq too short ({len(seq)})'
    for row in seq:
        assert len(row) == 3, f'{ctx}: bad row len'
        assert all(math.isfinite(float(v)) for v in row), f'{ctx}: non-finite value'


def _extract_math_x_from_token(sts: list[list[tuple[float, float]]], expected_sub: str) -> list[list[tuple[float, float]]] | None:
    """Extract Timothy's curved 2-stroke math 'x' from a small token cluster."""
    # Group individual strokes inside the token by tight X gap (0.8pt)
    metas = sorted([_stroke_meta(i, st) for i, st in enumerate(sts)], key=lambda m: m['minx'])
    sub_cls = cluster_row_x_meta(metas, x_gap=0.5)
    # Candidate 'x' has 2 strokes with roughly square aspect and balanced height
    for cl in sub_cls:
        if len(cl['items']) != 2:
            continue
        w = cl['maxx'] - cl['minx']
        h = cl['maxy'] - cl['miny']
        if h < 4.5 or w < 3.5:
            continue
        asp = w / max(h, 0.1)
        if not (0.62 <= asp <= 1.38):
            continue
        s0, s1 = cl['items'][0], cl['items'][1]
        # Both strokes should span most of the height (curved halves ')(' or crossing diagonals)
        if s0['h'] < 0.72 * h or s1['h'] < 0.72 * h:
            continue
        # Ensure it's not a digit/paren/bar
        pts = [x['pts'] for x in sorted(cl['items'], key=lambda x: x['idx'])]
        if expected_sub == 'dx' and cl is sub_cls[0]:
            continue
        if expected_sub == '2x' and cl is sub_cls[0]:
            continue
        if expected_sub in ('x1', 'x2') and cl is not sub_cls[0]:
            continue
        # For f(x) / q(x,y) skip outer parens and first letter
        if expected_sub == 'f(x)' and cl['minx'] < metas[0]['minx'] + 6.0:
            continue
        return pts
    return None


def _render_chars_qa(glyph_records: list[dict], out_path: Path) -> None:
    by_label = defaultdict(list)
    for r in glyph_records:
        by_label[r['label']].append(r)
    labels = list(by_label.keys())
    max_cols = max(len(v) for v in by_label.values())
    cw, ch = 64, 52
    im = Image.new('RGB', (80 + max_cols * cw, 44 + len(labels) * ch), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'V19 Isolated Chars QA ({len(labels)} labels, {len(glyph_records)} glyphs)', fill='#193782')
    for ri, lbl in enumerate(labels):
        y0 = 32 + ri * ch
        dr.text((10, y0 + 18), f'{lbl!r} ({len(by_label[lbl])})', fill='#35558a')
        for ci, rec in enumerate(by_label[lbl]):
            x0 = 76 + ci * cw
            dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline='#e2e8f0')
            pos = decode_luhman_sequence(rec['seq'])
            pts = [p for st in pos for p in st]
            if not pts:
                continue
            minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
            miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
            w, h = max(0.3, maxx - minx), max(0.3, maxy - miny)
            sc = min((cw - 16) / w, (ch - 14) / h, 6.2)
            ox = x0 + (cw - w * sc) * 0.5 - minx * sc
            oy = y0 + (ch - h * sc) * 0.5 - miny * sc
            for st in pos:
                if len(st) >= 2:
                    dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)
    im.save(out_path)


def _render_words_lines_qa(word_records: list[dict], line_records: list[dict], out_path: Path) -> None:
    cw_w, ch_w = 240, 48
    cols_w = 4
    n_wr = (len(word_records) + cols_w - 1) // cols_w
    line_h = 54
    total_h = 44 + n_wr * ch_w + 36 + len(line_records) * line_h
    im = Image.new('RGB', (cols_w * cw_w + 20, total_h), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'V19 Real Words ({len(word_records)}) & Page 5 Lines ({len(line_records)}) QA', fill='#193782')
    for idx, rec in enumerate(word_records):
        rr, cc = idx // cols_w, idx % cols_w
        x0, y0 = 10 + cc * cw_w, 34 + rr * ch_w
        dr.rectangle([x0 + 2, y0 + 2, x0 + cw_w - 2, y0 + ch_w - 2], outline='#e2e8f0')
        dr.text((x0 + 5, y0 + 3), f"{rec['label']}", fill='#2563eb')
        pos = decode_luhman_sequence(rec['seq'])
        pts = [p for st in pos for p in st]
        if not pts:
            continue
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        w, h = max(0.3, maxx - minx), max(0.3, maxy - miny)
        sc = min((cw_w - 16) / w, (ch_w - 20) / h, 4.5)
        ox = x0 + 8 - minx * sc
        oy = y0 + 18 + (ch_w - 22 - h * sc) * 0.5 - miny * sc
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)

    y_base = 44 + n_wr * ch_w
    dr.text((10, y_base), f'Page 5 Continuous & Sub-phrase Lines ({len(line_records)})', fill='#193782')
    for idx, rec in enumerate(line_records):
        y0 = y_base + 24 + idx * line_h
        dr.rectangle([10, y0, cols_w * cw_w + 10, y0 + line_h - 4], outline='#e2e8f0')
        dr.text((14, y0 + 2), f"{rec['id']}: {rec['label']}", fill='#0f766e')
        pos = decode_luhman_sequence(rec['seq'])
        pts = [p for st in pos for p in st]
        if not pts:
            continue
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        w, h = max(0.3, maxx - minx), max(0.3, maxy - miny)
        sc = min((cols_w * cw_w - 24) / w, (line_h - 24) / h, 4.2)
        ox = 16 - minx * sc
        oy = y0 + 18 + (line_h - 22 - h * sc) * 0.5 - miny * sc
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)
    im.save(out_path)


def _render_symbols_qa(symbols: dict[str, list[dict]], out_path: Path) -> None:
    keys = list(symbols.keys())
    max_cols = max(len(v) for v in symbols.values())
    cw, ch = 54, 48
    im = Image.new('RGB', (120 + max_cols * cw, 44 + len(keys) * ch), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'V19 Harvested Personal Symbols ({len(keys)} symbols, {sum(len(v) for v in symbols.values())} variants)', fill='#193782')
    for ri, sym in enumerate(keys):
        y0 = 32 + ri * ch
        dr.text((10, y0 + 16), f'U+{ord(sym):04X} {sym} ({len(symbols[sym])})', fill='#35558a')
        for ci, item in enumerate(symbols[sym]):
            x0 = 114 + ci * cw
            dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline='#e2e8f0')
            sc = min((cw - 14) / max(0.5, item['w']), (ch - 14) / max(0.5, item['h']), 3.2)
            ox = x0 + (cw - item['w'] * sc) * 0.5
            oy = y0 + (ch - item['h'] * sc) * 0.5
            for st in item['strokes']:
                if len(st) >= 2:
                    dr.line([(ox + p['x'] * sc, oy + p['y'] * sc) for p in st], fill='#1e293b', width=2)
    im.save(out_path)


def main() -> None:
    write_symbols = '--write-symbols' in sys.argv
    rng = random.Random(202619)

    pages = parse_flexcil_inklist_pages(PDF_PATH)
    assert len(pages) == 7, f'Expected 7 pages, got {len(pages)}'
    print(f'Parsed {PDF_PATH}: {[len(p) for p in pages]} strokes/page (total={sum(len(p) for p in pages)})')

    # --- Page 1: LOWERCASE (18 rows x 8) ---
    p1_rows = group_rows(pages[0], y_min=68.0, y_thresh=14.0)
    assert len(p1_rows) == 19, f'Expected 19 raw rows on p1 (with split j-dots), got {len(p1_rows)}'
    p1_rows = _merge_adjacent_rows(p1_rows, 1, 2)  # merge j dots + j stems
    p1_labels = ['q', 'j', 'z', 'g', 'p', 'l', 'o', 'm', 'w', 'x', 'k', 'y', 'f', 'v', 'n', 'e', 'c', 'i']
    assert len(p1_rows) == len(p1_labels)
    p1_clusters = {}
    for lbl, row in zip(p1_labels, p1_rows):
        cls = cluster_row_x(row['items'], x_gap=16.0)
        assert len(cls) == 8, f'P1 {lbl}: expected 8 clusters, got {len(cls)}'
        p1_clusters[lbl] = (cls, row['ymid'])

    # --- Page 1-4 V18-calibrated category scales (matching V18 p5..p95 med_h) ---
    def _p5_95_h(sts):
        ys = sorted(p[1] for st in sts for p in st)
        return max(0.5, ys[int(0.95 * (len(ys) - 1))] - ys[int(0.05 * (len(ys) - 1))])

    p1_med_h = statistics.median(_p5_95_h(sts) for lbl in p1_labels for sts in p1_clusters[lbl][0])
    lower_scale = 4.23 / p1_med_h
    punct_scale = lower_scale

    # --- Page 2: UPPERCASE (16 rows x 8) ---
    p2_rows = group_rows(pages[1], y_min=62.0, y_thresh=14.0)
    p2_labels = ['G', 'J', 'O', 'U', 'Q', 'H', 'A', 'P', 'K', 'W', 'Y', 'Z', 'E', 'C', 'I', 'T']
    assert len(p2_rows) == len(p2_labels), f'Expected {len(p2_labels)} rows on p2, got {len(p2_rows)}'
    p2_clusters = {}
    for lbl, row in zip(p2_labels, p2_rows):
        cls = cluster_row_x(row['items'], x_gap=16.0)
        assert len(cls) == 8, f'P2 {lbl}: expected 8 clusters, got {len(cls)}'
        p2_clusters[lbl] = (cls, row['ymid'])

    p2_med_h = statistics.median(_p5_95_h(sts) for lbl in p2_labels for sts in p2_clusters[lbl][0])
    upper_scale = 5.70 / p2_med_h
    print(f'Category scales: lower={lower_scale:.4f} (p1_med={p1_med_h:.2f}), upper={upper_scale:.4f} (p2_med={p2_med_h:.2f}), punct={punct_scale:.4f}')

    # --- Page 3: PUNCTUATIONS (10 rows: 7 for '?', 6 for rest) ---
    p3_rows = group_rows(pages[2], y_min=62.0, y_thresh=14.0)
    p3_labels = ['?', '!', ',', '.', "'", '"', '-', ':', ';', '/']
    assert len(p3_rows) == len(p3_labels), f'Expected {len(p3_labels)} rows on p3, got {len(p3_rows)}'
    p3_clusters = {}
    for lbl, row in zip(p3_labels, p3_rows):
        cls = cluster_row_x(row['items'], x_gap=18.0)
        exp = 7 if lbl == '?' else 6
        assert len(cls) == exp, f'P3 {lbl!r}: expected {exp} clusters, got {len(cls)}'
        p3_clusters[lbl] = (cls, row['ymid'])

    # --- Page 4: DIGITS, NUMBERS & STANDALONE WORDS (17 rows) ---
    p4_rows = group_rows(pages[3], y_min=92.0, y_thresh=13.0)
    assert len(p4_rows) == 17, f'Expected 17 rows on p4, got {len(p4_rows)}'
    p4_digit_labels = ['4', '7', '9', '2']
    p4_digit_clusters = {}
    for ri, lbl in enumerate(p4_digit_labels):
        cls = cluster_row_x(p4_rows[ri]['items'], x_gap=14.0)
        assert len(cls) == 9, f'P4 digit {lbl}: expected 9 clusters, got {len(cls)}'
        p4_digit_clusters[lbl] = (cls, p4_rows[ri]['ymid'])

    p4_token_map = {
        4: ['47', '68', '79', '84', '96', '105', '239', '468'],
        5: ['0,05', '0,75', '-3,14', '-9,04', '12,86', '2.468', '1.234.567'],
        7: ['quiz', 'equal', 'square', 'unique', 'opaque', 'sequence', 'jump', 'joint', 'object', 'adjust', 'project'],
        8: ['major', 'zero', 'size', 'fuzzy', 'analyze', 'horizon', 'maximize', 'graph', 'group', 'angle', 'sigma', 'mapping'],
        9: ['average', 'page', 'plot', 'proof', 'power', 'sample', 'approx', 'line', 'limit', 'value', 'model', 'normal', 'parallel'],
        10: ['Global', 'Gaussian', 'Gradient', 'Geometry', 'General', 'Jacobian', 'Joint', 'Java', 'Journal', 'Justify'],
        11: ['Output', 'Order', 'Origin', 'Optimal', 'Object', 'Uniform', 'Union', 'Upper', 'Usage', 'Unique', 'Quantum'],
        12: ['Quartile', 'Query', 'Queue', 'Quotient', 'Hypothesis', 'Height', 'Vector', 'Kernel', 'Weight', 'Yield', 'Zero'],
        13: ['pengujian', 'hipotesis', 'probabilitas', 'distribusi', 'varians', 'algoritma', 'kompleksitas', 'persamaan', 'turunan', 'integral', 'grafik'],
        14: ['kuadrat', 'konveks', 'kontinu', 'optimum', 'ringkasan', 'penjelasan', 'perbandingan', 'kesimpulan', 'catatan'],
        15: ['dx', 'dy', 'dz', 'dt', 'dq', 'dp', 'dj', None, None, None, None, None],
        16: [None, None, 'x1', 'x2', 'y0', 'z3', '2x', '-5y', '0,5z'],
    }
    p4_row_clusters = {}
    for ri, labels in p4_token_map.items():
        cls = cluster_row_x(p4_rows[ri]['items'], x_gap=8.0)
        assert len(cls) == len(labels), f'P4 row {ri}: expected {len(labels)} clusters, got {len(cls)}'
        p4_row_clusters[ri] = (cls, labels)

    p4_med_dig_h = statistics.median(_p5_95_h(sts) for lbl in p4_digit_labels for sts in p4_digit_clusters[lbl][0])
    digit_scale = 5.78 / p4_med_dig_h
    word_scale = 0.49
    print(f'Uniform digit_scale={digit_scale:.4f} (p4_dig_med={p4_med_dig_h:.2f}), word_scale={word_scale:.4f}')

    # Build isolated glyph records (Pages 1, 2, 3, 4 digits)
    raw_glyphs: dict[str, list[dict]] = defaultdict(list)

    def _add_glyphs(mapping, prefix, g_scale, is_punct=False):
        for lbl, (cls, row_ymid) in mapping.items():
            if lbl not in ALLOWED:
                continue
            for gi, sts in enumerate(cls):
                minx, _, miny, maxy, _, gh = _bbox(sts)
                # For small punctuation, compute base_off relative to the ruled line baseline
                if is_punct:
                    if lbl in ('.', ','):
                        # Bottom of period/comma sits on the baseline
                        fixed_bo = (maxy - miny) * g_scale
                    elif lbl == '-':
                        fixed_bo = 2.05
                    elif lbl in ("'", '"'):
                        fixed_bo = 4.30
                    else:
                        fixed_bo = None
                    arr, bo = _scale_and_encode_glyph(sts, g_scale, fixed_base_off=fixed_bo)
                else:
                    arr, bo = _scale_and_encode_glyph(sts, g_scale)
                rec = _make_record_custom_base(f'v19_glyph_{prefix}_{ord(lbl)}_{gi:02d}', lbl, arr, bo)
                _assert_chars_ok(lbl, rec['id'])
                _check_finite_seq(rec['seq'], rec['id'])
                raw_glyphs[lbl].append(rec)

    _add_glyphs(p1_clusters, 'p1', lower_scale)
    _add_glyphs(p2_clusters, 'p2', upper_scale)
    _add_glyphs(p3_clusters, 'p3', punct_scale, is_punct=True)
    _add_glyphs(p4_digit_clusters, 'p4', digit_scale)

    # Build Page 4 real word/number records
    p4_word_records = []
    for ri, (cls, labels) in p4_row_clusters.items():
        for wi, (sts, lbl) in enumerate(zip(cls, labels)):
            if not lbl:
                continue
            _assert_chars_ok(lbl, f'p4_r{ri}_{wi}')
            arr = _scale_and_encode_token(sts, lbl, target_scale=word_scale, level=(len(lbl) >= 4))
            rec = _make_record(f'v19_word_p4_r{ri:02d}_{wi:02d}_{re.sub(r"[^A-Za-z0-9]", "", lbl)}', lbl, arr)
            _check_finite_seq(rec['seq'], rec['id'])
            p4_word_records.append(rec)

    # --- Page 5: FULL & SUB-PHRASE LINES (15 rows) ---
    p5_rows = group_rows(pages[4], y_min=75.0, y_thresh=13.0)
    assert len(p5_rows) == 15, f'Expected 15 rows on p5, got {len(p5_rows)}'
    # Move opening/closing high quote marks that slightly sit above r03 midline back into r03
    moved_r02 = [it for it in p5_rows[2]['items'] if it['h'] < 6.0 and it['w'] < 6.0 and it['miny'] > 168.0 and it['maxy'] < 177.0]
    if moved_r02:
        p5_rows[2]['items'] = [it for it in p5_rows[2]['items'] if it not in moved_r02]
        p5_rows[3]['items'].extend(moved_r02)
    # Map (row_idx, start_cluster_inclusive, end_cluster_inclusive, label)
    # Verified visually from v19_page5_clusters.png & v19_words_lines_qa.png (x_gap=4.8)
    p5_slices = [
        (0, 0, 15, 'Quick jazz quizzes vexed grumpy folk by jumping over lazy brown dogs. Pack my box with'),
        (1, 0, 11, 'five dozen liquor jugs, then check the quiet zone. Justify why'),
        (1, 15, 20, 'equals 0,6789, or'),
        (2, 0, 1, 'Check if'),
        (2, 3, 4, '-4,25!'),
        (3, 0, 3, '"Wait, is it'),
        (3, 10, 11, 'she asked'),
        (3, 13, 23, "don't forget U, O, G, J, and Q."),
        (4, 11, 17, 'accurately. Geometry, Algebra, Quantum, Jacobian'),
        (5, 0, 15, 'Hypothesis, Output, and Usage. Does the upper quartile exceed 14,8? Yes, it reaches 16,9!'),
        (6, 0, 2, 'Check the logs'),
        (6, 10, 12, '-0,68, and 2.468,50.'),
        (7, 0, 7, 'Pengujian hipotesis memakai distribusi normal, varians, dan probabilitas.'),
        (8, 0, 3, 'Jelaskan mengapa grafik kuadrat'),
        (8, 5, 7, 'memotong sumbu di'),
        (9, 0, 10, 'Apakah nilai optimum selalu unik? Ya, jika fungsinya konveks dan kontinu.'),
        (10, 0, 1, 'Ringkasan kuliah'),
        (10, 3, 5, 'algoritma, kompleksitas'),
        (10, 7, 11, 'pohon biner, dan graf.'),
        (11, 0, 8, 'Perhatikan perbedaan antara sampel acak, populasi, serta galat baku.'),
        (12, 0, 12, 'Jika peluang kejadian A adalah 0,64, maka komplemennya sama dengan 0,36.'),
        (13, 0, 8, 'Gunakan metode eliminasi Gauss-Jordan untuk menyelesaikan sistem persamaan linear.'),
        (14, 0, 2, 'Catat hasil akhir'),
        (14, 10, 13, '0,025, dan galat maksimum'),
    ]

    p5_line_records = []
    # Scale full lines so median p5..p95 line height matches V18 train_lines (~5.71)
    full_line_hs = [_p5_95_h([x['pts'] for x in p5_rows[ri]['items']]) for ri in (0, 5, 7, 9, 11, 12, 13)]
    line_scale = 5.71 / statistics.median(full_line_hs)
    print(f'Uniform line_scale={line_scale:.4f} (median p5 full line p5..p95 h={statistics.median(full_line_hs):.2f}pt)')

    for s_idx, (ri, ci_a, ci_b, lbl) in enumerate(p5_slices):
        _assert_chars_ok(lbl, f'p5_r{ri:02d}_{ci_a}_{ci_b}')
        cls = cluster_row_x_meta(p5_rows[ri]['items'], x_gap=4.8)
        assert ci_b < len(cls), f'P5 r{ri:02d}: requested {ci_a}..{ci_b} but only {len(cls)} clusters'
        sts = [x['pts'] for c in cls[ci_a:ci_b + 1] for x in sorted(c['items'], key=lambda t: t['idx'])]
        arr = _scale_and_encode_token(sts, lbl, target_scale=line_scale, level=(len(lbl) >= 12))
        rid = f'v19_line_p5_r{ri:02d}_{s_idx:02d}'
        rec = {'id': rid, 'pdf': PDF_PATH.name, 'image_file': '', 'label': lbl,
               'seq': [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]}
        _check_finite_seq(rec['seq'], rid)
        p5_line_records.append(rec)

    # --- Page 6: MATH & GREEK SYMBOLS (33 rows x 8) ---
    p6_rows = group_rows(pages[5], y_min=80.0, y_thresh=11.5)
    p6_labels = (
        ['α', 'β', 'γ', 'δ', 'ε', 'θ', 'λ', 'μ', 'π', 'ρ', 'σ', 'τ', 'φ', 'ω']
        + ['Δ', 'Σ', 'Ω', 'Φ', 'Θ', 'ℝ', 'ℤ', 'ℕ', 'ℚ', 'ℂ']
        + ['∑', '∏', '∂', '√', '~', '±', ':', '·', '≥']
    )
    assert len(p6_rows) == len(p6_labels), f'Expected {len(p6_labels)} rows on p6, got {len(p6_rows)}'
    symbols: dict[str, list[dict]] = {}
    for lbl, row in zip(p6_labels, p6_rows):
        cls = cluster_row_x(row['items'], x_gap=18.0)
        assert len(cls) == 8, f'P6 {lbl}: expected 8 clusters, got {len(cls)}'
        symbols[lbl] = [_normalize_symbol(sts) for sts in cls]

    # --- Page 7: CONT. SYMBOLS (35 raw rows -> merge r19+r20 for ∵ -> 34 rows x 8) ---
    p7_rows = group_rows(pages[6], y_min=65.0, y_thresh=10.5)
    assert len(p7_rows) == 35, f'Expected 35 raw rows on p7 (with split ∵), got {len(p7_rows)}'
    p7_rows = _merge_adjacent_rows(p7_rows, 19, 20)
    p7_labels = (
        ['<', '∈', '∉', '≈', '%']
        + ['⇒', '⇔', '←', '↔', '∀', '∃', '∇', '∅', '⊂', '⊆', '⊥', '∥', '∠', '∴', '∵', '°', '′']
        + ['[', ']', '{', '}', '(', ')', '&', '$', '#', '★', '=', '@']
    )
    assert len(p7_rows) == len(p7_labels), f'Expected {len(p7_labels)} rows on p7, got {len(p7_rows)}'
    for lbl, row in zip(p7_labels, p7_rows):
        xg = 20.0 if lbl in ('∴', '∵') else 16.0
        cls = cluster_row_x(row['items'], x_gap=xg)
        assert len(cls) == 8, f'P7 {lbl}: expected 8 clusters, got {len(cls)}'
        symbols[lbl] = [_normalize_symbol(sts) for sts in cls]

    # Add punctuation symbols from Page 3 (not already covered by Page 6/7)
    for p_sym in ('!', ',', '.', '-', ';', '/'):
        symbols[p_sym] = [_normalize_symbol(sts) for sts in p3_clusters[p_sym][0]]

    # Useful aliases so math_layout.py maps cleanly to Timothy's drawn shapes
    aliases = {'φ': 'ϕ', 'Δ': '△', '~': '∼', '∏': 'Π', '-': '−', '★': '☆'}
    for src_s, dst_s in aliases.items():
        if src_s in symbols and dst_s not in symbols:
            symbols[dst_s] = symbols[src_s]

    # Harvest curved math 'x' from Page 4 math tokens (dx, f(x), q(x,y), x1, x2, 2x)
    math_x_samples = []
    raw_r15 = cluster_row_x(p4_rows[15]['items'], x_gap=8.0)
    raw_r16 = cluster_row_x(p4_rows[16]['items'], x_gap=8.0)
    for sts, tag in [
        (raw_r15[0], 'dx'),
        (raw_r15[8], 'f(x)'),
        (raw_r16[1], 'f(x)'),  # q(x,y)
        (raw_r16[2], 'x1'),
        (raw_r16[3], 'x2'),
        (raw_r16[6], '2x'),
    ]:
        mx = _extract_math_x_from_token(sts, tag)
        if mx:
            math_x_samples.append(_normalize_symbol(mx))
    if len(math_x_samples) >= 4:
        symbols['x'] = math_x_samples
        print(f'Harvested {len(math_x_samples)} curved math x variants')
    else:
        print(f'Only found {len(math_x_samples)} curved math x variants (< 4, skipping profile symbol x)')

    # Render QA contact sheets BEFORE writing profiles or finalizing
    all_glyph_list = [r for lst in raw_glyphs.values() for r in lst]
    _render_chars_qa(all_glyph_list, ROOT / 'v19_chars_qa.png')
    _render_words_lines_qa(p4_word_records, p5_line_records, ROOT / 'v19_words_lines_qa.png')
    _render_symbols_qa(symbols, ROOT / 'v19_symbols_qa.png')
    print(f'Rendered QA sheets: v19_chars_qa.png, v19_words_lines_qa.png, v19_symbols_qa.png')

    # --- Build V19 Dataset ---
    out_dir = ROOT / 'vector_dataset_v19'
    out_dir.mkdir(parents=True, exist_ok=True)
    restore_v18 = ROOT / 'restore_v18'
    restore_v18.mkdir(parents=True, exist_ok=True)
    v18_best = ROOT / 'vector_dataset_v18' / 'personal_stroke_denoiser_v18_best.pt'
    if v18_best.is_file():
        shutil.copy2(v18_best, restore_v18 / 'personal_stroke_denoiser.pt')

    # Split isolated glyphs: hold out 1 per char class for val_v19_copywrite
    train_glyphs, val_v19 = [], []
    for lbl, recs in raw_glyphs.items():
        if len(recs) >= 3:
            val_v19.append(recs[-1])
            train_glyphs.extend(recs[:-1])
        else:
            train_glyphs.extend(recs)

    # Split Page 4 real words: hold out ~18 diverse words/numbers
    holdout_labels = {
        'quiz', 'jump', 'zero', 'graph', 'page', 'limit',
        'Global', 'Jacobian', 'Output', 'Uniform', 'Quantum', 'Justify',
        'pengujian', 'konveks', 'integral', '0,75', '-9,04', '2.468',
    }
    train_p4_words = []
    seen_hold = set()
    for rec in p4_word_records:
        if rec['label'] in holdout_labels and rec['label'] not in seen_hold:
            val_v19.append(rec)
            seen_hold.add(rec['label'])
        else:
            train_p4_words.append(rec)

    # Synthesize ~180 stitched words combining Timothy's V19 glyphs for punctuation & rare letters
    v18_wb = [json.loads(l) for l in (ROOT / 'vector_dataset_v18' / 'word_bank_v18.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    glyph_pool = defaultdict(list)
    for r in v18_wb:
        if len(r['label']) == 1 and r['label'] in ALLOWED:
            glyph_pool[r['label']].append(r)
    # Strongly prefer V19 glyphs (add 3x copies to pool so stitched words use Timothy's fresh samples!)
    for lbl, recs in raw_glyphs.items():
        for rec in recs[:-1]:
            glyph_pool[lbl].extend([rec, rec, rec])

    syn_targets = [
        "don't", "isn't", "won't", "can't", "it's", "that's",
        'Yes!', 'No!', 'Wait!', 'Why?', 'How?', 'What?', 'Done!', 'Good!',
        '"Hi"', '"Yes"', '"No"', '"Wait"',
        '3,14', '0,75', '14,8?', '16,9!', '2.468', '9,04', '-3,14', '0,5',
        'quiz', 'jump', 'zero', 'Global', 'Query', 'Union', 'Justify', 'Output',
        'Quota', 'Jurnal', 'Grafik', 'Unique', 'Object', 'Quick', 'Jazz', 'Fuzzy',
    ]
    syn_train, syn_val = [], []
    for word in syn_targets:
        if any(not glyph_pool.get(c) for c in word):
            continue
        made = 0
        for _ in range(25):
            if made >= 4:
                break
            parts = []
            for ch in word:
                g = rng.choice(glyph_pool[ch])
                parts.append((ch, (np.array(g['seq'], dtype=np.float32), float(g.get('base_off', 0.0)), float(g.get('end_dy', 0.0)))))
            stitched = _stitch_v15_word(parts, rng)
            if stitched is None or len(stitched) < 4:
                continue
            if any(c.islower() and c not in 'gjpqy' for c in word) and not any(c in '\'".,?!' for c in word):
                stitched = _soft_norm_word_xh(stitched, word, rng)
            rec = _make_record(f'v19_syn_{re.sub(r"[^A-Za-z0-9]", "p", word)}_{made:02d}', word, stitched)
            try:
                _assert_chars_ok(word, rec['id'])
                _check_finite_seq(rec['seq'], rec['id'])
            except Exception:
                continue
            if made == 0 and len(syn_val) < 15 and any(c in '?\'"!' for c in word):
                syn_val.append(rec)
            else:
                syn_train.append(rec)
            made += 1

    val_v19.extend(syn_val)

    # Write combined V19 word bank, lines, and val splits
    all_wb = v18_wb + train_glyphs + train_p4_words + syn_train
    v18_lines = [json.loads(l) for l in (ROOT / 'vector_dataset_v18' / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    all_lines = v18_lines + p5_line_records

    for r in all_wb:
        _assert_chars_ok(r['label'], r['id'])
    for r in all_lines:
        _assert_chars_ok(r['label'], r['id'])
    for r in val_v19:
        _assert_chars_ok(r['label'], r['id'])

    (out_dir / 'word_bank_v19.jsonl').write_text('\n'.join(json.dumps(r) for r in all_wb) + '\n', encoding='utf-8')
    (out_dir / 'train_lines_v19.jsonl').write_text('\n'.join(json.dumps(r) for r in all_lines) + '\n', encoding='utf-8')
    (out_dir / 'val_v19_copywrite.jsonl').write_text('\n'.join(json.dumps(r) for r in val_v19) + '\n', encoding='utf-8')

    for fname in (
        'val_v18_x_and_e.jsonl', 'val_v17_math_vars.jsonl', 'val_v16_crossbars.jsonl',
        'val_v15_words.jsonl', 'val_v14_HEXi.jsonl', 'val_words_v13.jsonl', 'val_math_v12.jsonl',
    ):
        src = ROOT / 'vector_dataset_v18' / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    bundle = Path('/tmp/train_bundle_v19.zip')
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(restore_v18 / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v18.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(
        f'V19 dataset built: word_bank={len(all_wb)} (v18={len(v18_wb)}, glyphs={len(train_glyphs)}, '
        f'p4_words={len(train_p4_words)}, syn={len(syn_train)}), '
        f'lines={len(all_lines)} (v18={len(v18_lines)}, v19={len(p5_line_records)}), '
        f'val_v19={len(val_v19)}, symbols={len(symbols)} ({sum(len(v) for v in symbols.values())} variants)'
    )
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')

    if write_symbols:
        for pid in PROFILES:
            pdir = ROOT / 'profiles' / pid
            doc_path = pdir / 'document.json'
            if not doc_path.is_file():
                continue
            doc = json.loads(doc_path.read_text(encoding='utf-8'))
            syms_map = doc.setdefault('symbols', {})
            for sym, items in symbols.items():
                if not items:
                    continue
                code = ord(sym)
                # Remove older harvested/cw19 entries only for symbols freshly provided by Copywrite V19
                for old_id in list(syms_map.get(sym, [])):
                    if old_id.startswith((f'harv_{code}_', f'cw19_{code}_')):
                        shutil.rmtree(pdir / old_id, ignore_errors=True)
                ids = [x for x in syms_map.get(sym, []) if not x.startswith((f'harv_{code}_', f'cw19_{code}_'))]
                for vi, item in enumerate(items):
                    rid = f'cw19_{code}_{vi:02d}'
                    rdir = pdir / rid
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / 'strokes.json').write_text(json.dumps(item['strokes']), encoding='utf-8')
                    ids.append(rid)
                syms_map[sym] = ids
            doc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'Updated profile {pid}: {len(syms_map)} total symbol keys')


if __name__ == '__main__':
    main()
