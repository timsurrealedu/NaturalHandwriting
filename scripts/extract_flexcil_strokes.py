"""Extract chronological vector pen strokes per text line from Flexcil PDFs."""
import json
import math
import re
import zlib
from pathlib import Path
from PIL import Image, ImageDraw

UNIQUE_PDFS = [
    'Tugas Rangkuman.pdf',
    'Untitled note (1).pdf',
    'Untitled note (12).pdf',
    'GSLC-2-1.pdf',
    'Untitled note (7).pdf',
    'Untitled note (3).pdf',
    'lat tambahan kimia.pdf',
    'Basic Stats sesi 1-6.pdf',
]


def _cubic_bezier(p0, p1, p2, p3, steps=4):
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (u**3) * p0[0] + 3 * (u**2) * t * p1[0] + 3 * u * (t**2) * p2[0] + (t**3) * p3[0]
        y = (u**3) * p0[1] + 3 * (u**2) * t * p1[1] + 3 * u * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def parse_pdf_vector_pages(pdf_path: Path):
    raw = pdf_path.read_bytes()
    streams = re.findall(rb'stream\r?\n(.*?)\r?\nendstream', raw, re.S)
    pages = []
    for s in streams:
        try:
            d = zlib.decompress(s)
        except Exception:
            d = s
        lines = d.decode('latin1', errors='replace').splitlines()
        if sum(1 for ln in lines if ln.endswith(' S') or ln == 'S') < 10:
            continue
        strokes = []
        cur = []
        closed = False
        for ln in lines:
            parts = ln.split()
            if not parts:
                continue
            op = parts[-1]
            if op == 'm' and len(parts) >= 3:
                if len(cur) >= 2 and not closed:
                    strokes.append(cur)
                cur = [(float(parts[-3]), float(parts[-2]))]
                closed = False
            elif op == 'l' and len(parts) >= 3 and cur:
                cur.append((float(parts[-3]), float(parts[-2])))
            elif op == 'c' and len(parts) >= 7 and cur:
                p0 = cur[-1]
                p1 = (float(parts[-7]), float(parts[-6]))
                p2 = (float(parts[-5]), float(parts[-4]))
                p3 = (float(parts[-3]), float(parts[-2]))
                cur.extend(_cubic_bezier(p0, p1, p2, p3, steps=4))
            elif op == 'h':
                closed = True
            elif op == 'S':
                if len(cur) >= 2 and not closed:
                    strokes.append(cur)
                cur = []
                closed = False
            elif op in ('f', 'f*', 'B', 'b', 'n'):
                cur = []
                closed = False
        if strokes:
            pages.append(strokes)
    return pages


def _stroke_meta(idx, st):
    xs = [p[0] for p in st]
    ys = [p[1] for p in st]
    return {
        'idx': idx,
        'pts': st,
        'minx': min(xs),
        'maxx': max(xs),
        'miny': min(ys),
        'maxy': max(ys),
        'ymid': 0.5 * (min(ys) + max(ys)),
        'w': max(xs) - min(xs),
        'h': max(ys) - min(ys),
    }


def _order_band_strokes(items):
    """Preserve natural writing order while fixing large backward jumps (>45pt)."""
    if len(items) <= 1:
        return items
    clusters = [[items[0]]]
    for it in items[1:]:
        prev_max_x = max(x['maxx'] for x in clusters[-1])
        if it['minx'] < prev_max_x - 45.0:
            clusters.append([it])
        else:
            clusters[-1].append(it)
    if len(clusters) > 1:
        clusters.sort(key=lambda cl: min(x['minx'] for x in cl))
    return [it for cl in clusters for it in cl]


def extract_bands_from_page(strokes):
    items = []
    for idx, st in enumerate(strokes):
        m = _stroke_meta(idx, st)
        if m['h'] > 55.0 or m['w'] > 220.0:
            continue
        items.append(m)

    items_y = sorted(items, key=lambda t: t['ymid'])
    y_bands = []
    for it in items_y:
        if not y_bands or it['ymid'] - y_bands[-1]['ymid'] > 14.0:
            y_bands.append({'ymid': it['ymid'], 'items': [it]})
        else:
            b = y_bands[-1]
            b['items'].append(it)
            b['ymid'] = sum(x['ymid'] for x in b['items']) / len(b['items'])

    final_bands = []
    for b in y_bands:
        if len(b['items']) < 10:
            continue
        # Split on extreme horizontal gaps (>90pt) if both sides have >= 8 strokes (e.g. 2-column headers)
        by_x = sorted(b['items'], key=lambda x: x['minx'])
        splits = [0]
        cur_max_x = by_x[0]['maxx']
        for i in range(1, len(by_x)):
            if by_x[i]['minx'] - cur_max_x > 90.0:
                splits.append(i)
            cur_max_x = max(cur_max_x, by_x[i]['maxx'])
        splits.append(len(by_x))

        sub_groups = [by_x[a:c] for a, c in zip(splits, splits[1:])]
        if len(sub_groups) > 1 and all(len(g) >= 8 for g in sub_groups):
            for g in sub_groups:
                g_chrono = sorted(g, key=lambda x: x['idx'])
                final_bands.append(_order_band_strokes(g_chrono))
        else:
            g_chrono = sorted(b['items'], key=lambda x: x['idx'])
            final_bands.append(_order_band_strokes(g_chrono))

    # Sort bands top-to-bottom, left-to-right
    final_bands.sort(key=lambda g: (sum(x['ymid'] for x in g) / len(g), min(x['minx'] for x in g)))
    return final_bands


def render_band_png(band, out_path: Path, scale: float = 2.2, pad: int = 12):
    all_pts = [p for it in band for p in it['pts']]
    minx = min(p[0] for p in all_pts)
    maxx = max(p[0] for p in all_pts)
    miny = min(p[1] for p in all_pts)
    maxy = max(p[1] for p in all_pts)
    w = max(16, int(math.ceil((maxx - minx) * scale)) + 2 * pad)
    h = max(16, int(math.ceil((maxy - miny) * scale)) + 2 * pad)
    img = Image.new('L', (w, h), 255)
    draw = ImageDraw.Draw(img)
    width_px = max(2, int(round(1.3 * scale)))
    for it in band:
        pts = [((p[0] - minx) * scale + pad, (p[1] - miny) * scale + pad) for p in it['pts']]
        if len(pts) >= 2:
            draw.line(pts, fill=18, width=width_px, joint='curve')
    img.save(out_path)
    return w, h


def slugify(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', name.lower().replace('.pdf', '')).strip('_')


def main():
    out_dir = Path('.local/timothy_run/vector_dataset')
    img_dir = out_dir / 'line_images'
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pdf_name in UNIQUE_PDFS:
        pdf_path = Path(pdf_name)
        if not pdf_path.is_file():
            print(f'Missing {pdf_name}, skipping')
            continue
        slug = slugify(pdf_name)
        pages = parse_pdf_vector_pages(pdf_path)
        pdf_bands = 0
        for p_idx, strokes in enumerate(pages, start=1):
            bands = extract_bands_from_page(strokes)
            for b_idx, band in enumerate(bands, start=1):
                bid = f'{slug}_p{p_idx:02d}_b{b_idx:02d}'
                img_path = img_dir / f'{bid}.png'
                w, h = render_band_png(band, img_path)
                rows.append({
                    'id': bid,
                    'pdf': pdf_name,
                    'page': p_idx,
                    'band': b_idx,
                    'image_file': f'line_images/{bid}.png',
                    'img_w': w,
                    'img_h': h,
                    'strokes': [[[round(p[0], 3), round(p[1], 3)] for p in it['pts']] for it in band],
                })
                pdf_bands += 1
        print(f'{pdf_name}: {len(pages)} pages -> {pdf_bands} extracted bands')

    jsonl_path = out_dir / 'raw_bands.jsonl'
    with jsonl_path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f'Total extracted bands: {len(rows)} -> {jsonl_path}')


if __name__ == '__main__':
    main()
