"""Build V21 dataset: fix floating capital 'J', undersized capital 'Q', and aligned descending 'q'/'y'."""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import stroke_neatness_score
from scripts.build_v14_HEXi_dataset import _make_record
from scripts.build_v19_copywrite_dataset import ROOT
from scripts.build_vector_training_data import decode_luhman_sequence

ALLOWED = set(CHARS)

J_CAP_WORDS = [
    'Justify', 'Jacobian', 'Jika', 'Joint', 'Java', 'Journal', 'Jurnal',
    'July', 'Jump', 'Jarak', 'Jumlah',
]
Q_CAP_WORDS = [
    'Quick', 'Quantum', 'Query', 'Quartile', 'Quota', 'Quality', 'Quiet', 'Quote',
]
QY_WORDS = [
    'quizzes', 'quiz', 'quick', 'equal', 'query', 'square', 'unique',
    'why', 'Copywrite', 'fungsinya', 'system', 'analysis', 'style', 'type', 'lazy',
]


def _check_finite_seq(seq, ctx: str) -> None:
    assert len(seq) >= 2, f'{ctx}: seq too short ({len(seq)})'
    for row in seq:
        assert len(row) == 3, f'{ctx}: bad row len'
        assert all(math.isfinite(float(v)) for v in row), f'{ctx}: non-finite value'


def _assert_chars_ok(label: str, ctx: str) -> None:
    bad = [c for c in label if c not in ALLOWED]
    if bad:
        raise ValueError(f'{ctx}: disallowed chars {bad!r} in {label!r}')


def _render_v21_qa(records: list[dict], out_path: Path) -> None:
    cols = 4
    cw, ch = 220, 62
    seen = defaultdict(int)
    shown = []
    for r in records:
        if seen[r['label']] < 2:
            shown.append(r)
            seen[r['label']] += 1
    rows_n = max(1, (len(shown) + cols - 1) // cols)
    im = Image.new('RGB', (cols * cw + 20, 44 + rows_n * ch), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'V21 Synthesized J/Q/q/y Training QA with baseline guide ({len(shown)}/{len(records)})', fill='#193782')
    for idx, rec in enumerate(shown):
        rr, cc = idx // cols, idx % cols
        x0, y0 = 10 + cc * cw, 34 + rr * ch
        dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 2, y0 + ch - 2], outline='#e2e8f0')
        dr.text((x0 + 5, y0 + 2), f"{rec['label']}", fill='#2563eb')
        pos = decode_luhman_sequence(rec['seq'])
        pts = [p for st in pos for p in st]
        if not pts:
            continue
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        w, h = max(0.3, maxx - minx), max(0.3, maxy - miny)
        sc = min((cw - 16) / w, (ch - 24) / h, 4.0)
        ox = x0 + 8 - minx * sc
        oy = y0 + 18 + (ch - 24 - h * sc) * 0.5 - miny * sc
        # Draw baseline guide (y=6.0 in _stitch_v21_word coordinate space)
        bl_y = oy + 6.0 * sc
        dr.line([(x0 + 4, bl_y), (x0 + cw - 4, bl_y)], fill='#cbd5e1', width=1)
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)
    im.save(out_path)


def _stitch_v21_word(parts: list[tuple[str, np.ndarray]], rng: random.Random) -> np.ndarray | None:
    """Stitch glyphs with descending capital 'J', tall round 'Q', and level descending 'g/j/p/q/y'."""
    word_xh = rng.uniform(2.95, 3.25)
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
            tgt_h = rng.uniform(2.05, 2.25) * word_xh
            sc = tgt_h / raw_h
            # Capital 'J' spans full cap height above baseline AND loops ~32% below baseline
            ch_base_y = miny + 0.68 * raw_h
        elif ch == 'Q':
            tgt_h = rng.uniform(1.75, 1.95) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy
        elif ch.isupper():
            tgt_h = rng.uniform(1.62, 1.88) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy
        elif ch.isdigit():
            tgt_h = rng.uniform(1.52, 1.72) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy
        elif ch in 'bdfhklt':
            tgt_h = rng.uniform(1.50, 1.74) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy
        elif ch == 'i':
            stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            stem_h = max(0.3, max(p[1] for p in stem) - min(p[1] for p in stem))
            sc = (rng.uniform(0.95, 1.08) * word_xh) / stem_h
            ch_base_y = max(p[1] for p in stem)
        elif ch == 'j':
            stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            s_miny = min(p[1] for p in stem)
            s_maxy = max(p[1] for p in stem)
            s_h = max(0.4, s_maxy - s_miny)
            sc = (rng.uniform(1.75, 1.95) * word_xh) / s_h
            ch_base_y = s_miny + 0.52 * s_h
        elif ch in ('g', 'q', 'y'):
            # Level x-height bowl + clean descender below baseline
            sc = (rng.uniform(1.80, 2.02) * word_xh) / raw_h
            ch_base_y = miny + 0.52 * raw_h
        elif ch == 'p':
            sc = (rng.uniform(1.72, 1.95) * word_xh) / raw_h
            ch_base_y = miny + 0.50 * raw_h
        else:
            tgt_h = rng.uniform(0.94, 1.08) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy

        if idx > 0:
            prev_ch = parts[idx - 1][0]
            if ch == 'j':
                gap = rng.uniform(0.70, 0.98)
            elif prev_ch == 'j':
                gap = rng.uniform(0.50, 0.72)
            elif prev_ch.isupper():
                gap = rng.uniform(0.55, 0.85)
            else:
                gap = rng.uniform(0.42, 0.72)
            cur_x += gap

        slant = rng.uniform(-0.02, 0.02)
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


def main() -> None:
    rng = random.Random(202621)

    v20_dir = ROOT / 'vector_dataset_v20'
    out_dir = ROOT / 'vector_dataset_v21'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Backup V20 checkpoint
    restore_v20 = ROOT / 'restore_v20'
    restore_v20.mkdir(parents=True, exist_ok=True)
    v20_best = v20_dir / 'personal_stroke_denoiser_v20_best.pt'
    if v20_best.is_file():
        shutil.copy2(v20_best, restore_v20 / 'personal_stroke_denoiser.pt')
    elif (ROOT / 'personal_stroke_denoiser.pt').is_file():
        shutil.copy2(ROOT / 'personal_stroke_denoiser.pt', restore_v20 / 'personal_stroke_denoiser.pt')
    assert (restore_v20 / 'personal_stroke_denoiser.pt').is_file(), 'Missing V20 checkpoint backup'

    # Load V20 word bank and drop old floating-'J' synthetic rows
    v20_wb = [json.loads(l) for l in (v20_dir / 'word_bank_v20.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    kept_wb = []
    dropped_j = []
    for r in v20_wb:
        rid = r['id']
        lbl = r['label']
        if rid.startswith('v20_qj_Jz_') and 'J' in lbl:
            dropped_j.append((rid, lbl))
            continue
        kept_wb.append(r)
    print(f'Dropped {len(dropped_j)} old floating-J synthetic rows: {[x[0] for x in dropped_j[:12]]}')

    # Build clean glyph pools: EXCLUSIVELY V19 real glyphs for J, Q, q, y, j, z, G, O, U, P!
    v19_glyph_pool = defaultdict(list)
    other_glyph_pool = defaultdict(list)
    for r in kept_wb:
        if len(r['label']) == 1 and r['label'] in ALLOWED:
            if r['id'].startswith('v19_glyph_'):
                v19_glyph_pool[r['label']].append(r)
            else:
                other_glyph_pool[r['label']].append(r)

    def _pick_glyph(ch: str):
        if ch in ('J', 'Q', 'q', 'y', 'j', 'z', 'G', 'O', 'U', 'P'):
            pool = v19_glyph_pool.get(ch)
            if pool:
                return rng.choice(pool)
        if v19_glyph_pool.get(ch) and rng.random() < 0.72:
            return rng.choice(v19_glyph_pool[ch])
        pool = other_glyph_pool.get(ch) or v19_glyph_pool.get(ch)
        return rng.choice(pool) if pool else None

    v21_records = []

    def _build_group(words, count_target, tag):
        made_total = 0
        for word in words:
            if any((_pick_glyph(c) is None) for c in word):
                print(f'  WARNING: missing glyph for {word!r}')
                continue
            made = 0
            for _ in range(count_target * 16):
                if made >= count_target:
                    break
                parts = []
                ok_p = True
                for ch in word:
                    g = _pick_glyph(ch)
                    if g is None:
                        ok_p = False
                        break
                    parts.append((ch, np.array(g['seq'], dtype=np.float32)))
                if not ok_p:
                    continue
                stitched = _stitch_v21_word(parts, rng)
                if stitched is None or len(stitched) < 4:
                    continue
                neat = stroke_neatness_score(stitched, word)
                if neat < -2.5:
                    continue
                rec = _make_record(f'v21_jqy_{tag}_{re.sub(r"[^A-Za-z0-9]", "", word)}_{made:02d}', word, stitched)
                _assert_chars_ok(word, rec['id'])
                _check_finite_seq(rec['seq'], rec['id'])
                v21_records.append(rec)
                made += 1
                made_total += 1
        return made_total

    nj = _build_group(J_CAP_WORDS, 4, 'Jcap')
    nq = _build_group(Q_CAP_WORDS, 3, 'Qcap')
    nqy = _build_group(QY_WORDS, 3, 'qy')
    print(f'Synthesized V21 records: Jcap={nj}, Qcap={nq}, qy={nqy} (total={len(v21_records)})')

    # Render QA contact sheet with baseline guides BEFORE training!
    _render_v21_qa(v21_records, ROOT / 'v21_jqy_qa.png')

    # Hold out 1 clean variant per word into val_v21_jqy.jsonl
    train_v21 = []
    val_v21 = []
    seen_val = set()
    for rec in v21_records:
        if rec['label'] not in seen_val:
            val_v21.append(rec)
            seen_val.add(rec['label'])
        else:
            train_v21.append(rec)

    all_wb = kept_wb + train_v21
    (out_dir / 'word_bank_v21.jsonl').write_text('\n'.join(json.dumps(r) for r in all_wb) + '\n', encoding='utf-8')
    (out_dir / 'val_v21_jqy.jsonl').write_text('\n'.join(json.dumps(r) for r in val_v21) + '\n', encoding='utf-8')

    prior_files = (
        'train_lines_v19.jsonl',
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
        src = v20_dir / fname
        assert src.is_file(), f'Missing prior file: {src}'
        shutil.copy2(src, out_dir / fname)

    bundle = out_dir / 'train_bundle_v21.zip'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(restore_v20 / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v20.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(f'V21 dataset built: word_bank={len(all_wb)} (kept={len(kept_wb)}, new_v21={len(train_v21)}), val_v21={len(val_v21)}')
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
