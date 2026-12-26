"""Build V23 clean dataset: whole-alphabet legacy purge (M/Y/m/S/V/D/L/I/K/f/t/P/T/F/X), elevated randomized V19 j, and M/Y/m/j/Indonesian synthesis."""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import statistics
import string
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import (
    _cap_glyph_abn_penalty,
    _cap_glyph_m_penalty,
    _cap_glyph_y_penalty,
    _lower_j_dot_penalty,
    _lower_m_penalty,
    stroke_neatness_score,
)
from scripts.build_v14_HEXi_dataset import _make_record
from scripts.build_v19_copywrite_dataset import ROOT
from scripts.build_vector_training_data import decode_luhman_sequence

ALLOWED = set(CHARS)

# Visually audited mislabeled legacy single-letter rows
BAD_SINGLE_IDS = frozenset({
    'v8_glyph_83_19',   # J/I mislabeled as S
    'v17_var_0076',     # J/I mislabeled as S
    'v8_glyph_83_21',   # broken S
    'v8_glyph_86_15',   # U mislabeled as V
    'v8_glyph_68_5',    # broken D
    'v8_glyph_76_7',    # curved C-like L
})

ALLCAPS_MY_WORDS = [
    'CLIMBING', 'MAX', 'MIN', 'MATRIX', 'DYNAMIC', 'NUMBER', 'NORMAL', 'RANDOM',
    'SAMPLE', 'NAME', 'MAIN', 'MARKOV', 'PRIME', 'MERGE', 'MEAN', 'MST',
    'SUM', 'FORM', 'TIME', 'MODE', 'ITEM', 'METHOD', 'MEMORY', 'SYSTEM',
    'MODEL', 'MAP', 'MATCH', 'MINIMUM', 'MAXIMUM',
    'BINARY', 'SUBARRAY', 'ARRAY', 'BAYES', 'QUERY', 'COPY', 'KEY', 'PYTHON',
]

LOWER_M_WORDS = [
    'sebelumnya', 'jumlah', 'sebelum', 'umumnya', 'semua', 'semuanya', 'minimum',
    'maksimum', 'membuat', 'memiliki', 'memahami', 'menemukan', 'menentukan',
    'menggunakan', 'kombinasi', 'implementasi', 'algoritma', 'parameter', 'numerik',
    'simulasi', 'estimasi', 'elemen', 'matriks', 'rumus', 'sistem', 'utama',
    'pertama', 'sama', 'dalam', 'nama', 'kembali', 'himpunan', 'domain', 'random',
    'sample', 'matrix', 'normal', 'number', 'summary', 'memory', 'common',
    'formula', 'problem', 'dynamic', 'maximum',
]

LOWER_J_WORDS = [
    'menjadi', 'Uji', 'uji', 'ujian', 'Pengujian', 'pengujian', 'menguji',
    'jika', 'juga', 'jarak', 'jelas', 'tujuan', 'Tujuan', 'objek', 'projek',
    'kajian', 'Kejadian', 'kejadian', 'sejarah', 'jump', 'joint', 'object',
    'adjust', 'project', 'major', 'just', 'jazz', 'jaringan', 'jenuh',
    'penjelasan', 'menjawab', 'menjaga', 'terjadi', 'dijelaskan', 'dijadikan',
]

ID_VOWEL_WORDS = [
    'Nilai', 'nilai', 'diisi', 'berisi', 'dimiliki', 'dipilih', 'posisi', 'kondisi',
    'inisialisasi', 'sesuai', 'mulai', 'sampai', 'selesai', 'selain', 'berbagai',
    'sebagai', 'saat', 'keadaan', 'perbedaan', 'permintaan', 'dibagi', 'diberikan',
    'diperoleh', 'digunakan', 'diubah',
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


def _polylines_to_rows(polys: list[list[tuple[float, float]]]) -> np.ndarray:
    rows = []
    px_prev, py_prev = 0.0, 0.0
    for st in polys:
        for i_p, (nx, ny) in enumerate(st):
            rows.append([nx - px_prev, -(ny - py_prev), 1.0 if i_p == 0 else 0.0])
            px_prev, py_prev = nx, ny
    return np.array(rows, dtype=np.float32)


def _normalize_j_glyph(seq, rng: random.Random) -> np.ndarray:
    """Enforce stem-first order with natural elevated dot matching Timothy's V19 'i' (0.45..0.65 * xh)."""
    pos = decode_luhman_sequence(seq)
    assert pos, 'Empty j glyph'
    stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    s_miny = min(p[1] for p in stem)
    s_maxy = max(p[1] for p in stem)
    s_h = max(0.4, s_maxy - s_miny)
    xh = 0.52 * s_h
    top_xs = [p[0] for p in stem if p[1] <= s_miny + 0.22 * s_h]
    top_x = statistics.mean(top_xs) if top_xs else statistics.mean(p[0] for p in stem)
    gap_xh = rng.uniform(0.45, 0.65)
    dx_xh = rng.uniform(-0.07, 0.07)
    dot_y = s_miny - gap_xh * xh - 0.07
    dot_x = top_x + dx_xh * xh
    dot = [(dot_x - 0.07, dot_y - 0.07), (dot_x + 0.07, dot_y + 0.07)]
    minx = min(min(p[0] for p in stem), min(p[0] for p in dot))
    miny = min(min(p[1] for p in stem), min(p[1] for p in dot))
    stem_n = [(px - minx, py - miny) for px, py in stem]
    dot_n = [(px - minx, py - miny) for px, py in dot]
    return _polylines_to_rows([stem_n, dot_n])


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
        return _cap_glyph_m_penalty(pos) == 0.0
    if ch == 'Y':
        return _cap_glyph_y_penalty(pos) == 0.0
    return True


def _j_penalty_for_seq(seq, label: str) -> float:
    pos = decode_luhman_sequence(seq)
    pts = [p for st in pos for p in st]
    if not pts:
        return 5.0
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    raw_w = max(0.1, maxx - minx)
    ys_all = sorted(p[1] for p in pts)
    core_h = max(0.6, ys_all[int(0.85 * (len(ys_all) - 1))] - ys_all[int(0.15 * (len(ys_all) - 1))])
    meta = []
    for idx_m, st in enumerate(pos):
        sxs = [p[0] for p in st]
        sys_ = [p[1] for p in st]
        meta.append({
            'idx': idx_m, 'minx': min(sxs), 'maxx': max(sxs),
            'miny': min(sys_), 'maxy': max(sys_),
            'h': max(sys_) - min(sys_), 'w': max(sxs) - min(sxs),
            'xmid': 0.5 * (min(sxs) + max(sxs)),
        })
    body = [m for m in meta if m['h'] >= 0.28 * core_h] or meta
    n_desc = sum(1 for c in label if c in 'gjpqyJ')
    n_norm = sum(1 for c in label if c.isalnum() and c not in 'gjpqyJ')
    if n_desc > 0 and n_norm > 0 and len(body) >= 2:
        ordered = sorted(body, key=lambda m: m['maxy'])
        drop_k = min(len(ordered) - 1, max(1, round(len(ordered) * n_desc / (n_norm + n_desc))))
        base_cands = ordered[:-drop_k]
    else:
        base_cands = body
    med_bottom = statistics.median(m['maxy'] for m in base_cands)
    return _lower_j_dot_penalty(pos, meta, label, minx, raw_w, core_h, med_bottom, base_cands)


def _stitch_v23_allcaps_word(parts: list[tuple[str, np.ndarray]], rng: random.Random) -> np.ndarray | None:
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
            cur_x += rng.uniform(0.72, 1.00)
        slant = rng.uniform(-0.012, 0.012)
        for st in pos:
            polys_all.append([
                (cur_x + (px - minx) * sc + slant * (target_bl - (target_bl + (py - ch_base_y) * sc)),
                 target_bl + (py - ch_base_y) * sc)
                for px, py in st
            ])
        cur_x += raw_w * sc
    return _polylines_to_rows(polys_all) if polys_all else None


def _stitch_v23_mixed_word(parts: list[tuple[str, np.ndarray]], rng: random.Random) -> np.ndarray | None:
    """Stitch mixed-case word with crisp m width, elevated randomized stem-first j dot, and clear vowel gaps."""
    word_xh = rng.uniform(2.95, 3.22)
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
            tgt_h = rng.uniform(2.05, 2.22) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = miny + 0.68 * raw_h
        elif ch.isupper():
            tgt_h = rng.uniform(1.66, 1.88) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy
        elif ch.isdigit():
            tgt_h = rng.uniform(1.52, 1.72) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy
        elif ch in 'bdfhklt':
            tgt_h = rng.uniform(1.52, 1.76) * word_xh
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
            sc = (rng.uniform(1.76, 1.94) * word_xh) / s_h
            ch_base_y = s_miny + 0.52 * s_h
        elif ch in ('g', 'q', 'y'):
            sc = (rng.uniform(1.78, 1.98) * word_xh) / raw_h
            ch_base_y = miny + 0.52 * raw_h
        elif ch == 'p':
            sc = (rng.uniform(1.72, 1.95) * word_xh) / raw_h
            ch_base_y = miny + 0.50 * raw_h
        else:
            tgt_h = rng.uniform(0.95, 1.08) * word_xh
            sc = tgt_h / raw_h
            ch_base_y = maxy

        if idx > 0:
            prev_ch = parts[idx - 1][0]
            if prev_ch.lower() == ch.lower() or (prev_ch in 'ilj' and ch in 'ilj'):
                gap = rng.uniform(0.88, 1.15)
            elif ch == 'm' or prev_ch == 'm':
                gap = rng.uniform(0.68, 0.94)
            elif ch == 'j':
                gap = rng.uniform(0.75, 1.02)
            elif prev_ch == 'j':
                gap = rng.uniform(0.55, 0.78)
            elif prev_ch.isupper():
                gap = rng.uniform(0.60, 0.88)
            else:
                gap = rng.uniform(0.48, 0.78)
            cur_x += gap

        slant = rng.uniform(-0.015, 0.015)
        for st in pos:
            polys_all.append([
                (cur_x + (px - minx) * sc + slant * (target_bl - (target_bl + (py - ch_base_y) * sc)),
                 target_bl + (py - ch_base_y) * sc)
                for px, py in st
            ])
        cur_x += raw_w * sc
    return _polylines_to_rows(polys_all) if polys_all else None


def _render_v23_qa(
    singles_M: list[dict],
    singles_Y: list[dict],
    singles_m: list[dict],
    singles_j: list[dict],
    records: list[dict],
    out_path: Path,
) -> None:
    cols = 4
    cw, ch = 225, 62

    singles_shown: list[tuple[str, dict]] = []
    for rec in singles_M[:4]:
        singles_shown.append((f"M: {rec['id']}", rec))
    for rec in singles_Y[:8]:
        singles_shown.append((f"Y: {rec['id']}", rec))
    for rec in singles_m[:6]:
        singles_shown.append((f"m: {rec['id']}", rec))
    for rec in singles_j[:6]:
        singles_shown.append((f"j: {rec['id']}", rec))

    seen = set()
    words_shown = []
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
    dr.text((10, 10), f'V23 Clean Whole-Alphabet Singles M/Y/m/Elevated-j ({len(singles_shown)} shown)', fill='#193782')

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
            dr.line([(x0 + 4, bl_y), (x0 + cw - 4, bl_y)], fill='#cbd5e1', width=1)
        for st in pos:
            if len(st) >= 2:
                dr.line([(ox + p[0] * sc, oy + p[1] * sc) for p in st], fill='#1e293b', width=2)

    for idx, (title, rec) in enumerate(singles_shown):
        rr, cc = idx // cols, idx % cols
        _draw_cell(10 + cc * cw, header_h + rr * ch, title, rec['seq'], draw_guides=False)

    dr.text((10, sec2_top - 22), f'V23 Synthesized M/Y/m/j/Indonesian Training Words ({len(words_shown)} unique)', fill='#193782')
    for idx, rec in enumerate(words_shown):
        rr, cc = idx // cols, idx % cols
        _draw_cell(10 + cc * cw, sec2_top + rr * ch, rec['label'], rec['seq'], draw_guides=True)

    im.save(out_path)


def main() -> None:
    rng = random.Random(202623)

    v22_dir = ROOT / 'vector_dataset_v22'
    out_dir = ROOT / 'vector_dataset_v23'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Backup V22 checkpoint
    restore_v22 = ROOT / 'restore_v22'
    restore_v22.mkdir(parents=True, exist_ok=True)
    v22_best = v22_dir / 'personal_stroke_denoiser_v22_best.pt'
    if v22_best.is_file():
        shutil.copy2(v22_best, restore_v22 / 'personal_stroke_denoiser.pt')
    elif (ROOT / 'personal_stroke_denoiser.pt').is_file():
        shutil.copy2(ROOT / 'personal_stroke_denoiser.pt', restore_v22 / 'personal_stroke_denoiser.pt')
    assert (restore_v22 / 'personal_stroke_denoiser.pt').is_file(), 'Missing V22 checkpoint backup'

    v22_wb = [json.loads(l) for l in (v22_dir / 'word_bank_v22.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    kept_wb = []
    purged_M, purged_Y, purged_m, purged_manual, purged_legacy = [], [], [], [], defaultdict(list)
    purged_old_j, purged_old_caps_MY, norm_j_count = 0, 0, 0
    raw_v19_j_seqs = []

    for r in v22_wb:
        rid = r['id']
        lbl = r['label']
        if rid in BAD_SINGLE_IDS:
            purged_manual.append((lbl, rid))
            continue
        if lbl == 'M':
            if _cap_glyph_m_penalty(decode_luhman_sequence(r['seq'])) > 0.0:
                purged_M.append(rid)
                continue
        elif lbl == 'Y':
            if _cap_glyph_y_penalty(decode_luhman_sequence(r['seq'])) > 0.0:
                purged_Y.append(rid)
                continue
        elif lbl == 'm':
            if _lower_m_penalty(decode_luhman_sequence(r['seq'])) > 0.0:
                purged_m.append(rid)
                continue
        elif rid.startswith('v20_qj_j_'):
            purged_old_j += 1
            continue
        elif rid.startswith('v22_caps_') and ('M' in lbl or 'Y' in lbl):
            purged_old_caps_MY += 1
            continue
        elif lbl == 'j' and rid.startswith('v19_glyph_'):
            raw_v19_j_seqs.append((rid, r['seq']))
            norm_arr = _normalize_j_glyph(r['seq'], rng)
            r = _make_record(rid, 'j', norm_arr)
            _check_finite_seq(r['seq'], rid)
            assert _j_penalty_for_seq(r['seq'], 'j') == 0.0, f'Normalized j failed penalty: {rid}'
            norm_j_count += 1
        elif (
            len(lbl) == 1
            and lbl.isalpha()
            and rid.startswith(('v8_glyph_', 'v17_var_', 'untitled_note_'))
        ):
            neat = stroke_neatness_score(np.array(r['seq'], dtype=np.float32), lbl)
            if neat < -0.60:
                purged_legacy[lbl].append(rid)
                continue
        kept_wb.append(r)

    print(
        f'Purged: M={len(purged_M)}, Y={len(purged_Y)}, m={len(purged_m)}, manual={purged_manual}, '
        f'old_v20_qj_j={purged_old_j}, old_v22_caps_MY={purged_old_caps_MY}; norm_v19_j={norm_j_count}'
    )
    if purged_legacy:
        print('Purged legacy (neat < -0.60):', {k: len(v) for k, v in sorted(purged_legacy.items())})

    # Build clean glyph pools & verify whole-alphabet minimums
    v19_pool: dict[str, list[dict]] = defaultdict(list)
    clean_cap_pool: dict[str, list[dict]] = defaultdict(list)
    clean_low_pool: dict[str, list[dict]] = defaultdict(list)
    for r in kept_wb:
        lbl = r['label']
        if len(lbl) != 1 or lbl not in ALLOWED:
            continue
        if lbl in string.ascii_uppercase:
            if not _is_clean_single_cap(lbl, r):
                continue
            clean_cap_pool[lbl].append(r)
            if r['id'].startswith('v19_glyph_'):
                v19_pool[lbl].append(r)
        elif lbl in string.ascii_lowercase:
            if lbl == 'm' and _lower_m_penalty(decode_luhman_sequence(r['seq'])) > 0.0:
                continue
            clean_low_pool[lbl].append(r)
            if r['id'].startswith('v19_glyph_'):
                v19_pool[lbl].append(r)

    low_letters = [
        (ch, len(clean_cap_pool[ch] if ch.isupper() else clean_low_pool[ch]))
        for ch in string.ascii_uppercase + string.ascii_lowercase
        if len(clean_cap_pool[ch] if ch.isupper() else clean_low_pool[ch]) < 4
    ]
    print('Pool sizes min A-Z:', min((ch, len(clean_cap_pool[ch])) for ch in string.ascii_uppercase),
          'min a-z:', min((ch, len(clean_low_pool[ch])) for ch in string.ascii_lowercase))
    assert not low_letters, f'Letters dropped below 4 clean glyphs: {low_letters}'
    print(
        f"Key pools: M={len(clean_cap_pool['M'])}, Y={len(clean_cap_pool['Y'])}, "
        f"V19 m={len(v19_pool['m'])}, V19 j={len(v19_pool['j'])}, "
        f"V19 I={len(v19_pool['I'])}, V19 K={len(v19_pool['K'])}"
    )

    def _pick_cap(ch: str) -> dict:
        if ch in V19_PREFERRED_CAPS and v19_pool.get(ch):
            return rng.choice(v19_pool[ch])
        return rng.choice(clean_cap_pool[ch])

    def _pick_mixed(ch: str) -> dict:
        if ch.isupper():
            return _pick_cap(ch)
        if ch == 'j':
            # Fresh elevated randomized j dot on every synthesized occurrence!
            _, raw_seq = rng.choice(raw_v19_j_seqs)
            arr = _normalize_j_glyph(raw_seq, rng)
            return {'seq': arr.tolist()}
        if ch in ('m', 'i', 'q', 'y', 'z', 'g', 'p', 'k', 'f', 'e', 'c', 'n', 'o', 'v', 'w', 'x', 'l'):
            if v19_pool.get(ch) and (ch in ('m', 'q', 'y', 'z') or rng.random() < 0.78):
                return rng.choice(v19_pool[ch])
        return rng.choice(clean_low_pool[ch])

    # Reinforce clean single M, Y, V19 m, V19 I, V19 K, and 2 organic elevated variants per V19 j
    reinforced_singles = []
    for ch, pool in (
        ('M', clean_cap_pool['M']),
        ('Y', clean_cap_pool['Y']),
        ('I', v19_pool['I']),
        ('K', v19_pool['K']),
        ('m', v19_pool['m']),
    ):
        for idx_r, rec in enumerate(pool):
            rc = dict(rec)
            rc['id'] = f'v23_single_{ch}_{idx_r:02d}'
            reinforced_singles.append(rc)
    for idx_r, (rid_j, raw_seq) in enumerate(raw_v19_j_seqs):
        for rep_i in range(2):
            arr = _normalize_j_glyph(raw_seq, rng)
            assert _j_penalty_for_seq(arr, 'j') == 0.0
            reinforced_singles.append(_make_record(f'v23_single_j_{idx_r:02d}_{rep_i}', 'j', arr))

    v23_records = []
    rejected = 0

    def _synth_group(words, tag, is_caps=False, target_n=4):
        nonlocal rejected
        made_total = 0
        for word in words:
            made = 0
            for _ in range(target_n * 40):
                if made >= target_n:
                    break
                if is_caps:
                    parts = [(ch, np.array(_pick_cap(ch)['seq'], dtype=np.float32)) for ch in word]
                    stitched = _stitch_v23_allcaps_word(parts, rng)
                else:
                    parts = [(ch, np.array(_pick_mixed(ch)['seq'], dtype=np.float32)) for ch in word]
                    stitched = _stitch_v23_mixed_word(parts, rng)
                if stitched is None or len(stitched) < 4:
                    rejected += 1
                    continue
                if ('j' in word or 'ii' in word) and _j_penalty_for_seq(stitched, word) > 0.0:
                    rejected += 1
                    continue
                neat = stroke_neatness_score(stitched, word)
                has_multistroke_upper = is_caps and any(c in word for c in 'YE')
                min_neat = -6.5 if has_multistroke_upper else (-2.6 if ('j' in word or 'm' in word) else -1.8)
                if neat < min_neat:
                    rejected += 1
                    continue
                rid = f'v23_{tag}_{re.sub(r"[^A-Za-z0-9]", "", word)}_{made:02d}'
                rec = _make_record(rid, word, stitched)
                _assert_chars_ok(word, rid)
                _check_finite_seq(rec['seq'], rid)
                v23_records.append(rec)
                made += 1
                made_total += 1
            if made == 0:
                print(f'  WARNING: 0 accepted variants for {tag}:{word!r}')
            elif made < target_n:
                print(f'  NOTE: {tag}:{word!r} produced {made}/{target_n}')
        return made_total

    n_cm = _synth_group(ALLCAPS_MY_WORDS, 'caps_M', is_caps=True, target_n=4)
    n_m = _synth_group(LOWER_M_WORDS, 'm', is_caps=False, target_n=4)
    n_j = _synth_group(LOWER_J_WORDS, 'j', is_caps=False, target_n=4)
    n_id = _synth_group(ID_VOWEL_WORDS, 'id', is_caps=False, target_n=4)
    print(f'Synthesized V23: caps_MY={n_cm}, m={n_m}, j={n_j}, id={n_id}, total={len(v23_records)} (rejected={rejected})')

    qa_path = ROOT / 'v23_hardening_qa.png'
    _render_v23_qa(clean_cap_pool['M'], clean_cap_pool['Y'], v19_pool['m'], v19_pool['j'], v23_records, qa_path)
    print(f'QA contact sheet -> {qa_path}')

    # Hold out 1 clean variant per word into val_v23_hardening.jsonl
    train_v23, val_v23 = [], []
    seen_val = set()
    for rec in v23_records:
        key = rec['label']
        if key not in seen_val:
            val_v23.append(rec)
            seen_val.add(key)
        else:
            train_v23.append(rec)

    all_wb = kept_wb + reinforced_singles + train_v23
    (out_dir / 'word_bank_v23.jsonl').write_text('\n'.join(json.dumps(r) for r in all_wb) + '\n', encoding='utf-8')
    (out_dir / 'val_v23_hardening.jsonl').write_text('\n'.join(json.dumps(r) for r in val_v23) + '\n', encoding='utf-8')

    prior_files = (
        'train_lines_v19.jsonl',
        'val_v22_allcaps.jsonl',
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
        src = v22_dir / fname
        assert src.is_file(), f'Missing prior file: {src}'
        shutil.copy2(src, out_dir / fname)

    bundle = out_dir / 'train_bundle_v23.zip'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(restore_v22 / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v22.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(
        f'V23 clean dataset built: word_bank={len(all_wb)} (kept={len(kept_wb)}, '
        f'singles={len(reinforced_singles)}, new_v23={len(train_v23)}), val_v23={len(val_v23)}'
    )
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
