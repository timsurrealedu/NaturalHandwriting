"""Build V22 dataset: purge warped A/B/N single capitals and synthesize clean all-caps CS/math words."""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import string
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import _cap_glyph_abn_penalty, stroke_neatness_score
from scripts.build_v14_HEXi_dataset import _make_record
from scripts.build_v19_copywrite_dataset import ROOT
from scripts.build_vector_training_data import decode_luhman_sequence

ALLOWED = set(CHARS)

ALLCAPS_WORDS = [
    'CLIMBING', 'STAIRS', 'BINARY', 'SEARCH', 'SUBARRAY', 'MAX', 'MIN', 'PRODUCT',
    'DYNAMIC', 'KNAPSACK', 'SPANNING', 'BRANCH', 'BOUND', 'BALANCE', 'LINEAR', 'MATRIX',
    'GRAPH', 'BREADTH', 'DEPTH', 'NUMBER', 'NORMAL', 'RANDOM', 'SAMPLE', 'BAND',
    'BANK', 'BASE', 'NODE', 'NAME', 'NEXT', 'MAIN', 'PLAN', 'TABLE',
    'ARRAY', 'STACK', 'QUEUE', 'ALPHA', 'BETA', 'BAYES', 'CHAIN', 'MARKOV',
    'GAUSS', 'JORDAN', 'NEWTON', 'EULER', 'PRIME', 'FACTOR', 'MERGE', 'SORT',
    'QUICK', 'COUNT', 'INSERT', 'DELETE', 'BUILD', 'PRINT', 'CHECK', 'SOLVE',
    'VALUE', 'WEIGHT', 'HEAP', 'HASH', 'UNION', 'FIND', 'RANK', 'MEAN',
    'VARIANCE', 'POINT', 'PLANE', 'DFS', 'BFS', 'MST', 'DP', 'LCS', 'LIS', 'DAG', 'AND', 'NOT',
]

V19_PREFERRED_CAPS = frozenset('ACEGHIJKOPQTUWYZ')


def _check_finite_seq(seq, ctx: str) -> None:
    assert len(seq) >= 2, f'{ctx}: seq too short ({len(seq)})'
    for row in seq:
        assert len(row) == 3, f'{ctx}: bad row len'
        assert all(math.isfinite(float(v)) for v in row), f'{ctx}: non-finite value'


def _assert_chars_ok(label: str, ctx: str) -> None:
    bad = [c for c in label if c not in ALLOWED]
    if bad:
        raise ValueError(f'{ctx}: disallowed chars {bad!r} in {label!r}')


def _is_clean_single_cap(ch: str, rec: dict) -> bool:
    pos = decode_luhman_sequence(rec['seq'])
    if not pos:
        return False
    pts = [p for st in pos for p in st]
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    w, h = max(0.05, maxx - minx), max(0.05, maxy - miny)
    if ch == 'A':
        return rec['id'].startswith('v19_glyph_') and _cap_glyph_abn_penalty('A', pos) == 0.0
    if ch == 'B':
        return rec['id'] != 'v8_glyph_66_5' and len(pos) == 2 and _cap_glyph_abn_penalty('B', pos) == 0.0
    if ch == 'N':
        return (w / h) <= 0.90 and _cap_glyph_abn_penalty('N', pos) == 0.0
    if ch == 'M':
        top_xs = [p[0] for p in pts if p[1] <= miny + 0.28 * h]
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.25 * h]
        top_span = (max(top_xs) - min(top_xs)) / w if top_xs else 0.0
        bot_span = (max(bot_xs) - min(bot_xs)) / w if bot_xs else 0.0
        return top_span >= 0.70 and bot_span >= 0.70
    return True


def _stitch_v22_allcaps_word(parts: list[tuple[str, np.ndarray]], rng: random.Random) -> np.ndarray | None:
    """Stitch all-caps word with uniform cap height, level baseline, and open inter-letter spacing."""
    word_xh = rng.uniform(2.95, 3.20)
    target_bl = 6.0
    polys_all: list[list[tuple[float, float]]] = []
    cur_x = 0.0

    for idx, (ch, arr) in enumerate(parts):
        pos = decode_luhman_sequence(arr)
        if not pos:
            return None
        pts = [p for st in pos for p in st]
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        raw_h = max(0.3, maxy - miny)
        raw_w = max(0.2, maxx - minx)

        if ch == 'J':
            tgt_h = rng.uniform(2.02, 2.20) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = miny + 0.68 * raw_h
        else:
            tgt_h = rng.uniform(1.68, 1.84) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy

        if idx > 0:
            cur_x += rng.uniform(0.68, 0.95)

        slant = rng.uniform(-0.015, 0.015)
        for st in pos:
            nst = []
            for px, py in st:
                ny = target_bl + (py - ch_base_y) * sc
                nx = cur_x + (px - minx) * sc + slant * (target_bl - ny)
                nst.append((nx, ny))
            polys_all.append(nst)
        cur_x += raw_w * sc

    rows = []
    px_prev, py_prev = 0.0, 0.0
    for st in polys_all:
        for i_p, (nx, ny) in enumerate(st):
            rows.append([nx - px_prev, -(ny - py_prev), 1.0 if i_p == 0 else 0.0])
            px_prev, py_prev = nx, ny
    return np.array(rows, dtype=np.float32) if len(rows) >= 4 else None


def _render_v22_qa(single_glyphs: dict[str, list[dict]], records: list[dict], out_path: Path) -> None:
    cols = 4
    cw, ch = 225, 62

    # Section 1: Clean single A, B, N glyphs kept in the training pool
    singles_shown: list[tuple[str, dict]] = []
    for letter in ('A', 'B', 'N'):
        for rec in single_glyphs.get(letter, [])[:8]:
            singles_shown.append((f"{letter}: {rec['id']}", rec))

    # Section 2: 1 representative synthesized variant per all-caps word (up to 76 words)
    seen = set()
    words_shown: list[dict] = []
    for r in records:
        if r['label'] not in seen:
            words_shown.append(r)
            seen.add(r['label'])

    single_rows = max(1, (len(singles_shown) + cols - 1) // cols)
    word_rows = max(1, (len(words_shown) + cols - 1) // cols)
    header_h = 34
    sec2_top = header_h + single_rows * ch + 28
    total_h = sec2_top + word_rows * ch + 16

    im = Image.new('RGB', (cols * cw + 20, total_h), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'V22 Clean Single A/B/N Glyphs ({len(singles_shown)} shown)', fill='#193782')

    def _draw_cell(x0, y0, title, seq, draw_guides=True):
        dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline='#e2e8f0')
        dr.text((x0 + 5, y0 + 2), title[:28], fill='#2563eb')
        pos = decode_luhman_sequence(seq)
        pts = [p for st in pos for p in st]
        if not pts:
            return
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        w, h = max(0.3, maxx - minx), max(0.3, maxy - miny)
        sc = min((cw - 18) / w, (ch - 24) / h, 4.2)
        ox = x0 + 9 - minx * sc + max(0.0, ((cw - 18) - w * sc) * 0.5)
        oy = y0 + 19 + (ch - 24 - h * sc) * 0.5 - miny * sc
        if draw_guides:
            bl_y = oy + 6.0 * sc
            cap_y = oy + (6.0 - 5.4) * sc
            dr.line([(x0 + 4, bl_y), (x0 + cw - 4, bl_y)], fill='#cbd5e1', width=1)
            dr.line([(x0 + 4, cap_y), (x0 + cw - 4, cap_y)], fill='#dbeafe', width=1)
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)

    for idx, (title, rec) in enumerate(singles_shown):
        rr, cc = idx // cols, idx % cols
        _draw_cell(10 + cc * cw, header_h + rr * ch, title, rec['seq'], draw_guides=False)

    dr.text((10, sec2_top - 22), f'V22 Synthesized All-Caps Training Words with cap/baseline guides ({len(words_shown)}/{len(records)})', fill='#193782')
    for idx, rec in enumerate(words_shown):
        rr, cc = idx // cols, idx % cols
        _draw_cell(10 + cc * cw, sec2_top + rr * ch, rec['label'], rec['seq'], draw_guides=True)

    im.save(out_path)


def main() -> None:
    rng = random.Random(202622)

    v21_dir = ROOT / 'vector_dataset_v21'
    out_dir = ROOT / 'vector_dataset_v22'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Backup V21 checkpoint
    restore_v21 = ROOT / 'restore_v21'
    restore_v21.mkdir(parents=True, exist_ok=True)
    v21_best = v21_dir / 'personal_stroke_denoiser_v21_best.pt'
    if v21_best.is_file():
        shutil.copy2(v21_best, restore_v21 / 'personal_stroke_denoiser.pt')
    elif (ROOT / 'personal_stroke_denoiser.pt').is_file():
        shutil.copy2(ROOT / 'personal_stroke_denoiser.pt', restore_v21 / 'personal_stroke_denoiser.pt')
    assert (restore_v21 / 'personal_stroke_denoiser.pt').is_file(), 'Missing V21 checkpoint backup'

    # Load V21 word bank and purge warped single A, B, and N rows
    v21_wb = [json.loads(l) for l in (v21_dir / 'word_bank_v21.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    kept_wb = []
    purged_abn = []
    for r in v21_wb:
        lbl = r['label']
        if lbl in ('A', 'B', 'N') and not _is_clean_single_cap(lbl, r):
            purged_abn.append((r['id'], lbl))
            continue
        kept_wb.append(r)
    print(f'Purged {len(purged_abn)} warped single A/B/N rows: {purged_abn}')

    # Build clean capital glyph pools for all A-Z
    v19_cap_pool: dict[str, list[dict]] = defaultdict(list)
    clean_cap_pool: dict[str, list[dict]] = defaultdict(list)
    for r in kept_wb:
        lbl = r['label']
        if len(lbl) == 1 and lbl in string.ascii_uppercase:
            if not _is_clean_single_cap(lbl, r):
                continue
            if r['id'].startswith('v19_glyph_'):
                v19_cap_pool[lbl].append(r)
            clean_cap_pool[lbl].append(r)

    missing_caps = [ch for ch in string.ascii_uppercase if not clean_cap_pool.get(ch)]
    assert not missing_caps, f'Missing clean capital glyphs for: {missing_caps}'

    def _pick_cap(ch: str) -> dict:
        if ch in V19_PREFERRED_CAPS and v19_cap_pool.get(ch):
            return rng.choice(v19_cap_pool[ch])
        return rng.choice(clean_cap_pool[ch])

    # Reinforce clean single A/B/N slightly in the training pool (duplicates with unique IDs)
    reinforced_singles = []
    for ch in ('A', 'B', 'N'):
        pool = v19_cap_pool.get(ch) or clean_cap_pool[ch]
        for idx_r, rec in enumerate(pool):
            r_copy = dict(rec)
            r_copy['id'] = f'v22_cap_single_{ch}_{idx_r:02d}'
            reinforced_singles.append(r_copy)

    # Synthesize all-caps CS/math/general words
    v22_records = []
    rejected = 0
    for word in ALLCAPS_WORDS:
        target_n = 4 if any(c in word for c in 'ABN') else 3
        made = 0
        for _ in range(target_n * 40):
            if made >= target_n:
                break
            parts = [(ch, np.array(_pick_cap(ch)['seq'], dtype=np.float32)) for ch in word]
            stitched = _stitch_v22_allcaps_word(parts, rng)
            if stitched is None or len(stitched) < 4:
                rejected += 1
                continue
            neat = stroke_neatness_score(stitched, word)
            # Multi-stroke V19 'Y'/'E' have legitimate upper arms/bars above baseline; allow them when all glyphs pass clean checks.
            has_multistroke_upper = any(c in word for c in 'YE')
            if neat < (-6.5 if has_multistroke_upper else -1.2):
                rejected += 1
                continue
            rec = _make_record(f'v22_caps_{word}_{made:02d}', word, stitched)
            _assert_chars_ok(word, rec['id'])
            _check_finite_seq(rec['seq'], rec['id'])
            v22_records.append(rec)
            made += 1
        if made == 0:
            print(f'  WARNING: 0 accepted variants for {word!r}')
        elif made < target_n:
            print(f'  NOTE: {word!r} produced {made}/{target_n} variants')

    print(f'Synthesized V22 all-caps records: {len(v22_records)} (rejected={rejected}, reinforced_singles={len(reinforced_singles)})')

    # Render QA contact sheet BEFORE any training
    qa_path = ROOT / 'v22_allcaps_qa.png'
    _render_v22_qa(clean_cap_pool, v22_records, qa_path)
    print(f'QA contact sheet -> {qa_path}')

    # Hold out 1 clean variant per word into val_v22_allcaps.jsonl
    train_v22 = []
    val_v22 = []
    seen_val = set()
    for rec in v22_records:
        if rec['label'] not in seen_val:
            val_v22.append(rec)
            seen_val.add(rec['label'])
        else:
            train_v22.append(rec)

    all_wb = kept_wb + reinforced_singles + train_v22
    (out_dir / 'word_bank_v22.jsonl').write_text('\n'.join(json.dumps(r) for r in all_wb) + '\n', encoding='utf-8')
    (out_dir / 'val_v22_allcaps.jsonl').write_text('\n'.join(json.dumps(r) for r in val_v22) + '\n', encoding='utf-8')

    prior_files = (
        'train_lines_v19.jsonl',
        'val_v21_jqy.jsonl',
        'val_v20_qj.jsonl',
        'val_v19_copywrite.jsonl',
        'val_v18_x_and_e.jsonl',
        'val_v17_math_vars.jsonl',
        'val_v16_crossbars.jsonl',
        'val_v15_words.jsonl',
        'val_v14_HEXi.jsonl',
        'val_words_v13.jsonl',
        'val_math_v12.jsonl',
    )
    for fname in prior_files:
        src = v21_dir / fname
        assert src.is_file(), f'Missing prior file: {src}'
        shutil.copy2(src, out_dir / fname)

    bundle = out_dir / 'train_bundle_v22.zip'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(restore_v21 / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v21.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(f'V22 dataset built: word_bank={len(all_wb)} (kept={len(kept_wb)}, singles={len(reinforced_singles)}, new_v22={len(train_v22)}), val_v22={len(val_v22)}')
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
