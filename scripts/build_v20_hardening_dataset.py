"""Build V20 dataset: purge broken pre-V19 'Q' rows, harvest ?/'/", and synthesize clean V19 Q/j/J/z words."""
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
from scripts.build_v15_consistent_words_dataset import _soft_norm_word_xh, _stitch_v15_word
from scripts.build_v19_copywrite_dataset import (
    PDF_PATH,
    PROFILES,
    ROOT,
    _normalize_symbol,
    cluster_row_x,
    group_rows,
    parse_flexcil_inklist_pages,
)
from scripts.build_vector_training_data import decode_luhman_sequence

ALLOWED = set(CHARS)

Q_WORDS = [
    'Quick', 'Quantum', 'Quartile', 'Query', 'Queue', 'Quotient', 'Quota', 'Quality',
    'Quarter', 'Question', 'Quiet', 'Quote', 'Quad', 'Quadratic', 'Q1', 'Q2', 'Q3', 'Q0', 'QR', 'QA',
]
J_WORDS = [
    'Pengujian', 'pengujian', 'ujian', 'Kejadian', 'kejadian', 'objek', 'projek',
    'menjadi', 'tujuan', 'kajian', 'sejarah', 'jelas', 'jika', 'juga', 'jarak',
    'jumlah', 'jump', 'joint', 'object', 'adjust', 'project', 'major', 'just', 'jazz', 'jugs',
]
JZ_WORDS = [
    'Justify', 'Jacobian', 'Joint', 'Java', 'Journal', 'Jurnal',
    'zero', 'size', 'jazz', 'quiz', 'quizzes', 'lazy',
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


def _render_v20_qa(records: list[dict], out_path: Path) -> None:
    cols = 4
    cw, ch = 220, 52
    # Show up to 120 diverse records (2 per word)
    seen = defaultdict(int)
    shown = []
    for r in records:
        if seen[r['label']] < 2:
            shown.append(r)
            seen[r['label']] += 1
    rows_n = max(1, (len(shown) + cols - 1) // cols)
    im = Image.new('RGB', (cols * cw + 20, 44 + rows_n * ch), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((10, 10), f'V20 Synthesized Q/j/J/z Training QA (showing {len(shown)}/{len(records)})', fill='#193782')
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
        sc = min((cw - 16) / w, (ch - 22) / h, 4.4)
        ox = x0 + 8 - minx * sc
        oy = y0 + 18 + (ch - 22 - h * sc) * 0.5 - miny * sc
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)
    im.save(out_path)


def _stitch_v20_word(parts: list[tuple[str, np.ndarray]], rng: random.Random) -> np.ndarray | None:
    """Stitch glyphs with accurate descender drops (g,j,p,q,y) and non-overlapping gap before cursive 'j'."""
    word_xh = rng.uniform(2.95, 3.25)
    # Match each character's real visual height ratio relative to lowercase x-height (y-down coords).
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

        if ch.isupper():
            tgt_h = rng.uniform(1.62, 1.88) * word_xh
            sc = tgt_h / raw_h
            # Capitals rest directly on baseline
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
            # Isolate stem (deepest stroke) from dot; baseline is ~56% down the stem so bottom loop hangs below baseline!
            stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            s_miny = min(p[1] for p in stem)
            s_maxy = max(p[1] for p in stem)
            s_h = max(0.4, s_maxy - s_miny)
            # Stem spans ~1.0 * xh above baseline + ~0.85 * xh below baseline
            sc = (rng.uniform(1.75, 1.95) * word_xh) / s_h
            ch_base_y = s_miny + 0.54 * s_h
        elif ch in ('g', 'q', 'y'):
            # Total height spans ~1.0 * xh above baseline + ~0.80 * xh descender below baseline
            sc = (rng.uniform(1.72, 1.95) * word_xh) / raw_h
            ch_base_y = miny + 0.55 * raw_h
        elif ch == 'p':
            # p bowl sits at x-height, stem hangs ~0.85 * xh below baseline
            sc = (rng.uniform(1.72, 1.95) * word_xh) / raw_h
            ch_base_y = miny + 0.50 * raw_h
        else:
            # Standard lowercase x-height body letter
            tgt_h = rng.uniform(0.94, 1.08) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy

        if idx > 0:
            prev_ch = parts[idx - 1][0]
            if ch == 'j':
                # Extra breathing room before cursive 'j' so its left-sweeping tail never fuses into a 'd'!
                gap = rng.uniform(0.70, 0.98)
            elif prev_ch == 'j':
                gap = rng.uniform(0.50, 0.72)
            elif prev_ch.isupper():
                gap = rng.uniform(0.55, 0.85)
            else:
                gap = rng.uniform(0.42, 0.72)
            cur_x += gap

        # Apply tiny organic tilt/scale variation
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
    write_symbols = '--write-symbols' in sys.argv
    rng = random.Random(202620)

    out_dir = ROOT / 'vector_dataset_v20'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Backup V19 checkpoint
    restore_v19 = ROOT / 'restore_v19'
    restore_v19.mkdir(parents=True, exist_ok=True)
    v19_best = ROOT / 'vector_dataset_v19' / 'personal_stroke_denoiser_v19_best.pt'
    if v19_best.is_file():
        shutil.copy2(v19_best, restore_v19 / 'personal_stroke_denoiser.pt')

    # Harvest Page 3 '?', "'", '"' from Copywrite-TimmyWrote.pdf
    pages = parse_flexcil_inklist_pages(PDF_PATH)
    assert len(pages) == 7
    p3_rows = group_rows(pages[2], y_min=62.0, y_thresh=14.0)
    p3_labels = ['?', '!', ',', '.', "'", '"', '-', ':', ';', '/']
    assert len(p3_rows) == len(p3_labels)
    extra_syms: dict[str, list[dict]] = {}
    for target_ch in ('?', "'", '"'):
        ri = p3_labels.index(target_ch)
        cls = cluster_row_x(p3_rows[ri]['items'], x_gap=18.0)
        exp = 7 if target_ch == '?' else 6
        assert len(cls) == exp, f'P3 {target_ch!r}: expected {exp}, got {len(cls)}'
        extra_syms[target_ch] = [_normalize_symbol(sts) for sts in cls]
    print('Harvested extra punctuation symbols:', {k: len(v) for k, v in extra_syms.items()})

    if write_symbols:
        for pid in PROFILES:
            pdir = ROOT / 'profiles' / pid
            doc_path = pdir / 'document.json'
            if not doc_path.is_file():
                continue
            doc = json.loads(doc_path.read_text(encoding='utf-8'))
            syms_map = doc.setdefault('symbols', {})
            for sym, items in extra_syms.items():
                code = ord(sym)
                for old_id in list(syms_map.get(sym, [])):
                    if old_id.startswith(f'cw19_{code}_'):
                        shutil.rmtree(pdir / old_id, ignore_errors=True)
                ids = [x for x in syms_map.get(sym, []) if not x.startswith(f'cw19_{code}_')]
                for vi, item in enumerate(items):
                    rid = f'cw19_{code}_{vi:02d}'
                    rdir = pdir / rid
                    rdir.mkdir(parents=True, exist_ok=True)
                    (rdir / 'strokes.json').write_text(json.dumps(item['strokes']), encoding='utf-8')
                    ids.append(rid)
                syms_map[sym] = ids
            doc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f'Updated profile {pid}: {len(syms_map)} total symbol keys')

    # Load V19 word bank and PURGE all broken pre-V19 single 'Q' rows and pre-V19 synthetic 'Q' rows
    v19_wb = [json.loads(l) for l in (ROOT / 'vector_dataset_v19' / 'word_bank_v19.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    kept_wb = []
    purged_q = []
    syn_prefixes = tuple(f'v{k}_' for k in range(8, 19))
    for r in v19_wb:
        rid = r['id']
        lbl = r['label']
        is_old_single_Q = (lbl == 'Q' and not rid.startswith('v19_'))
        is_old_syn_Q = ('Q' in lbl and rid.startswith(syn_prefixes))
        if is_old_single_Q or is_old_syn_Q:
            purged_q.append((rid, lbl))
            continue
        kept_wb.append(r)
    print(f'Purged {len(purged_q)} broken/old Q rows: {[x[0] for x in purged_q[:15]]}')

    # Build clean glyph pools: EXCLUSIVELY Timothy's real V19 glyphs for Q, j, J, z, q!
    v19_glyph_pool = defaultdict(list)
    other_glyph_pool = defaultdict(list)
    for r in kept_wb:
        if len(r['label']) == 1 and r['label'] in ALLOWED:
            if r['id'].startswith('v19_glyph_'):
                v19_glyph_pool[r['label']].append(r)
            else:
                other_glyph_pool[r['label']].append(r)

    def _pick_glyph(ch: str):
        if ch in ('Q', 'j', 'J', 'z', 'q', 'G', 'O', 'U', 'P', 'y'):
            pool = v19_glyph_pool.get(ch)
            if pool:
                return rng.choice(pool)
        if v19_glyph_pool.get(ch) and rng.random() < 0.72:
            return rng.choice(v19_glyph_pool[ch])
        pool = other_glyph_pool.get(ch) or v19_glyph_pool.get(ch)
        return rng.choice(pool) if pool else None

    v20_records = []
    val_v20 = []

    def _build_group(words, count_target, tag):
        made_total = 0
        for word in words:
            if any((_pick_glyph(c) is None) for c in word):
                continue
            made = 0
            for _ in range(count_target * 14):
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
                stitched = _stitch_v20_word(parts, rng)
                if stitched is None or len(stitched) < 4:
                    continue
                # Geometric verification: no broken left-footed Q, no dotless j
                neat = stroke_neatness_score(stitched, word)
                if ('Q' in word and neat < -3.0) or ('j' in word and neat < -2.6):
                    continue
                rec = _make_record(f'v20_qj_{tag}_{re.sub(r"[^A-Za-z0-9]", "", word)}_{made:02d}', word, stitched)
                _assert_chars_ok(word, rec['id'])
                _check_finite_seq(rec['seq'], rec['id'])
                v20_records.append(rec)
                made += 1
                made_total += 1
        return made_total

    nq = _build_group(Q_WORDS, 4, 'Q')
    nj = _build_group(J_WORDS, 4, 'j')
    njz = _build_group(JZ_WORDS, 3, 'Jz')
    print(f'Synthesized V20 records: Q={nq}, j={nj}, Jz={njz} (total={len(v20_records)})')

    # Render QA contact sheet BEFORE finalizing!
    _render_v20_qa(v20_records, ROOT / 'v20_qj_qa.png')

    # Hold out ~28 diverse Q/j/J/z entries into val_v20_qj.jsonl
    holdout_targets = {
        'Quick', 'Quantum', 'Query', 'Quartile', 'Quota', 'Queue', 'Q1', 'Quality',
        'Pengujian', 'pengujian', 'ujian', 'Kejadian', 'objek', 'menjadi', 'tujuan', 'jelas',
        'jump', 'joint', 'object', 'adjust', 'project', 'major',
        'Justify', 'Jacobian', 'jazz', 'quizzes', 'zero', 'size',
    }
    train_v20 = []
    seen_val = set()
    for rec in v20_records:
        if rec['label'] in holdout_targets and rec['label'] not in seen_val:
            val_v20.append(rec)
            seen_val.add(rec['label'])
        else:
            train_v20.append(rec)
    # Also add 2 held-out V19 single 'Q' and 'j' glyphs from val_v19_copywrite
    for r in [json.loads(l) for l in (ROOT / 'vector_dataset_v19' / 'val_v19_copywrite.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]:
        if r['label'] in ('Q', 'j', 'J', 'z'):
            val_v20.append(r)

    all_wb = kept_wb + train_v20
    (out_dir / 'word_bank_v20.jsonl').write_text('\n'.join(json.dumps(r) for r in all_wb) + '\n', encoding='utf-8')
    (out_dir / 'val_v20_qj.jsonl').write_text('\n'.join(json.dumps(r) for r in val_v20) + '\n', encoding='utf-8')

    for fname in (
        'train_lines_v19.jsonl', 'val_v19_copywrite.jsonl', 'val_v18_x_and_e.jsonl',
        'val_v17_math_vars.jsonl', 'val_v16_crossbars.jsonl', 'val_v15_words.jsonl',
        'val_v14_HEXi.jsonl', 'val_words_v13.jsonl', 'val_math_v12.jsonl',
    ):
        src = ROOT / 'vector_dataset_v19' / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    bundle = Path('/tmp/train_bundle_v20.zip')
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(restore_v19 / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v19.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(f'V20 dataset built: word_bank={len(all_wb)} (kept={len(kept_wb)}, new_v20={len(train_v20)}), val_v20={len(val_v20)}')
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
