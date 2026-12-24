"""Build V18 dataset: real mined 'x' + lowercase glyphs, x-context math tokens, and hardened 'e'/'d' words."""
import json
import random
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
from backend.ocr_verifier import get_verifier, stroke_neatness_score
from scripts.build_v14_HEXi_dataset import _make_record, _polylines_to_seq_with_base
from scripts.build_v15_consistent_words_dataset import _soft_norm_word_xh, _stitch_v15_word
from scripts.build_vector_training_data import cluster_strokes_by_gap, decode_luhman_sequence
from scripts.extract_flexcil_strokes import extract_bands_from_page, parse_pdf_vector_pages

ROOT = Path('.local/timothy_run')

V18_XWORDS = [
    'dx', 'dt', 'dy', 'fx', 'px', 'ax', 'bx', 'nx', 'kx', 'mx', 'rx', 'tx', 'ex',
    'x1', 'x2', 'x0', 'xy', 'xz', '2x', '3x',
    'max', 'min', 'exp', 'box', 'hex', 'Hex', 'axis', 'next', 'text', 'exact',
    'index', 'mixed', 'fixed', 'approx', 'Matrix', 'Vertex', 'Convex', 'Example', 'Exposure',
]

V18_EWORDS = [
    'Geometry', 'Algebra', 'Theorem', 'Degree', 'Sphere', 'General', 'Generate',
    'Segment', 'Sequence', 'Derivative', 'Integral', 'Equation', 'Exponent',
    'Median', 'Deviation', 'Density', 'Center', 'Height', 'Weight', 'Right',
    'Circle', 'Square', 'Triangle', 'Cylinder', 'Linear', 'Vector', 'Tensor',
]

MINE_TARGETS = {
    'x': (2, 2, 0.58, 1.32, 4.25),
    'e': (1, 1, 0.45, 1.25, 4.25),
    'd': (1, 2, 0.25, 0.72, 6.20),
    'c': (1, 1, 0.45, 1.25, 4.25),
    'o': (1, 1, 0.50, 1.30, 4.25),
    's': (1, 1, 0.45, 1.25, 4.25),
    'v': (1, 1, 0.50, 1.35, 4.25),
    'w': (1, 2, 0.75, 1.75, 4.25),
    'y': (1, 2, 0.40, 1.15, 5.80),
    'z': (1, 2, 0.55, 1.35, 4.25),
}


def _rescale_polylines_height(sts, target_h: float):
    pts = [p for st in sts for p in st]
    minx, miny = min(p[0] for p in pts), min(p[1] for p in pts)
    maxy = max(p[1] for p in pts)
    h = max(1e-4, maxy - miny)
    sc = target_h / h
    scaled = [[((p[0] - minx) * sc, (p[1] - miny) * sc) for p in st] for st in sts]
    return [_resample_polyline(st, step=0.80) for st in scaled if len(st) >= 2]


def _mine_real_glyphs(verifier, rng: random.Random):
    from scripts.build_vector_training_data import cluster_strokes_by_gap
    raw_rows = [json.loads(l) for l in (ROOT / 'vector_dataset' / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    trans_map = {r['id']: r['label'] for r in [json.loads(l) for l in (ROOT / 'vector_dataset' / 'transcriptions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]}

    # Also include unlabeled vector bands from Basic Stats Final.pdf & Untitled note (7).pdf for 'x', 'o', 'z'
    extra_bands = []
    for pdf_name in ('Basic Stats Final.pdf', 'Untitled note (7).pdf', 'Untitled note (12).pdf', 'GSLC-2-1.pdf'):
        p = Path(pdf_name)
        if p.is_file():
            for pg in parse_pdf_vector_pages(p):
                for b in extract_bands_from_page(pg):
                    extra_bands.append({'id': f'pdf_{pdf_name}', 'strokes': [x['pts'] for x in b]})

    mined = defaultdict(list)
    limits = {'x': 45, 'e': 24, 'd': 24, 'c': 20, 'o': 20, 's': 20, 'v': 20, 'w': 20, 'y': 20, 'z': 15}

    all_sources = [(row, trans_map.get(row['id'], ''), 2.2) for row in raw_rows]
    all_sources += [(row, '', 1.7) for row in extra_bands]

    for row, lbl, gap_t in all_sources:
        present = [
            ch for ch in MINE_TARGETS
            if len(mined[ch]) < limits[ch] and (not lbl or ch in lbl)
        ]
        if not lbl:
            present = [ch for ch in ('x', 'o', 'z', 'w') if len(mined[ch]) < limits[ch]]
        if not present:
            continue
        clusters = cluster_strokes_by_gap(row['strokes'], gap_thresh=gap_t)
        if not clusters:
            continue
        hs_all = [max(p[1] for x in cl for p in x['pts']) - min(p[1] for x in cl for p in x['pts']) for cl in clusters]
        med_h = max(4.0, statistics.median(hs_all))

        for cl in clusters:
            sts = [x['pts'] for x in cl]
            pts = [p for st in sts for p in st]
            if len(pts) < 4:
                continue
            w = max(p[0] for p in pts) - min(p[0] for p in pts)
            h = max(p[1] for p in pts) - min(p[1] for p in pts)
            if h < 1.8 or w < 0.9:
                continue
            asp = w / max(h, 0.1)
            rel_h = h / med_h
            for ch in present:
                if len(mined[ch]) >= limits[ch]:
                    continue
                min_s, max_s, min_a, max_a, tgt_h = MINE_TARGETS[ch]
                if not (min_s <= len(sts) <= max_s and min_a <= asp <= max_a):
                    continue
                if ch == 'd' and rel_h < 1.05:
                    continue
                if ch != 'd' and ch != 'y' and not (0.55 <= rel_h <= 1.35):
                    continue
                scaled = _rescale_polylines_height(sts, tgt_h * rng.uniform(0.95, 1.05))
                s_pts = [p for st in scaled for p in st]
                arr, _, _ = _polylines_to_seq_with_base(scaled, max(p[1] for p in s_pts), tgt_h)
                neat = stroke_neatness_score(arr, ch)
                if neat < (-0.10 if not lbl else -0.25):
                    continue
                ver = verifier.verify_batch([arr], ch)[0]
                if not ver.get('passed') or (not lbl and ver.get('mean_conf', 0.0) < 0.85):
                    continue
                mined[ch].append(_make_record(f'v18_mine_{ch}_{len(mined[ch]):03d}', ch, arr))
                break

    # Render QA contact sheet of mined real 'x'
    xs = mined['x']
    cols = 10
    rows_n = max(1, (len(xs) + cols - 1) // cols)
    im = Image.new('RGB', (cols * 72 + 20, rows_n * 68 + 36), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 8), f"V18 Mined Real 'x' Glyphs (n={len(xs)})", fill='#193782')
    for idx, rec in enumerate(xs):
        pos = decode_luhman_sequence(rec['seq'])
        pts = [p for st in pos for p in st]
        if not pts:
            continue
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        w, h = maxx - minx, maxy - miny
        rr, cc = idx // cols, idx % cols
        x0, y0 = 10 + cc * 72, 32 + rr * 68
        dr.text((x0 + 2, y0), f"{w/max(h,0.1):.2f}", fill='#64748b')
        sc = min(48 / max(w, 0.5), 38 / max(h, 0.5), 6.0)
        ox = x0 + (62 - w * sc) * 0.5 - minx * sc
        oy = y0 + 16 + (40 - h * sc) * 0.5 - miny * sc
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)
    im.save(ROOT / 'diag_v18_real_x.png')
    return mined


def main():
    rng = random.Random(202618)
    out_dir = ROOT / 'vector_dataset_v18'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Back up V17 checkpoint
    v17_best = ROOT / 'vector_dataset_v17' / 'personal_stroke_denoiser_v17_best.pt'
    restore_v17 = ROOT / 'restore_v17'
    restore_v17.mkdir(parents=True, exist_ok=True)
    if v17_best.is_file():
        shutil.copy2(v17_best, restore_v17 / 'personal_stroke_denoiser.pt')

    v17_rows = [json.loads(l) for l in (ROOT / 'vector_dataset_v17' / 'word_bank_v17.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    # Prune squashed single 'x' rows from v17
    kept_v17 = []
    pruned_x = 0
    for r in v17_rows:
        if r['label'] == 'x':
            pos = decode_luhman_sequence(r['seq'])
            pts = [p for st in pos for p in st]
            if not pts:
                pruned_x += 1
                continue
            w = max(p[0] for p in pts) - min(p[0] for p in pts)
            h = max(p[1] for p in pts) - min(p[1] for p in pts)
            if h < 3.4 or not (0.60 <= w / max(h, 0.1) <= 1.32):
                pruned_x += 1
                continue
        kept_v17.append(r)

    verifier = get_verifier()
    mined = _mine_real_glyphs(verifier, rng)
    print('Mined single glyphs:', {k: len(v) for k, v in sorted(mined.items())}, f'(pruned_x={pruned_x})')

    glyph_pool = defaultdict(list)
    for r in kept_v17:
        if len(r['label']) == 1:
            glyph_pool[r['label']].append(r)
    for ch, items in mined.items():
        glyph_pool[ch].extend(items)

    new_train = []
    new_val = []

    for ch, items in mined.items():
        for idx_i, rec in enumerate(items):
            if idx_i < 2 and ch in ('x', 'e', 'd', 'c', 'o', 's', 'v', 'w', 'y', 'z') and len(new_val) < 16:
                new_val.append(rec)
            else:
                rec_id = f"v18_x_{idx_i:03d}" if ch == 'x' else rec['id']
                new_train.append({**rec, 'id': rec_id})

    def _compose_word(word: str, tag: str, count_target: int):
        made = 0
        out = []
        if any(not glyph_pool.get(c) for c in word):
            return out
        for _ in range(count_target * 8):
            if made >= count_target:
                break
            parts = []
            for ch in word:
                row = rng.choice(glyph_pool[ch])
                parts.append((ch, (np.array(row['seq'], dtype=np.float32), float(row.get('base_off', 0.0)), float(row.get('end_dy', 0.0)))))
            stitched = _stitch_v15_word(parts, rng)
            if stitched is None:
                continue
            arr = _soft_norm_word_xh(stitched, word, rng)
            if arr is None:
                continue
            if stroke_neatness_score(arr, word) < -0.30:
                continue
            ver = verifier.verify_batch([arr], word)[0]
            if not ver.get('clean_pass'):
                continue
            out.append(_make_record(f'{tag}_{word}_{made:02d}', word, arr))
            made += 1
        return out

    xword_cnt, eword_cnt = 0, 0
    for w in V18_XWORDS:
        items = _compose_word(w, 'v18_xword', 5)
        for idx_i, rec in enumerate(items):
            if idx_i == 0 and len(new_val) < 32:
                new_val.append(rec)
            else:
                new_train.append(rec)
                xword_cnt += 1

    for w in V18_EWORDS:
        items = _compose_word(w, 'v18_eword', 5)
        for idx_i, rec in enumerate(items):
            if idx_i == 0 and len(new_val) < 48:
                new_val.append(rec)
            else:
                new_train.append(rec)
                eword_cnt += 1

    all_train = kept_v17 + new_train
    (out_dir / 'word_bank_v18.jsonl').write_text('\n'.join(json.dumps(r) for r in all_train) + '\n', encoding='utf-8')
    (out_dir / 'val_v18_x_and_e.jsonl').write_text('\n'.join(json.dumps(r) for r in new_val) + '\n', encoding='utf-8')

    for fname in ('train_lines.jsonl', 'val_v17_math_vars.jsonl', 'val_v16_crossbars.jsonl', 'val_v15_words.jsonl', 'val_v14_HEXi.jsonl', 'val_words_v13.jsonl', 'val_math_v12.jsonl'):
        src = ROOT / 'vector_dataset_v17' / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    bundle = Path('/tmp/train_bundle_v18.zip')
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(restore_v17 / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v17.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(f'V18 dataset built: train={len(all_train)} (new: xword={xword_cnt}, eword={eword_cnt}), val_v18={len(new_val)}')
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
