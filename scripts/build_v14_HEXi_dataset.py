"""Build V14 dataset: clean H, E, X/x, organic dotted i, and true-baseline descenders (p, y, g)."""
import json
import random
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from backend.ocr_verifier import get_verifier, stroke_neatness_score
from backend.personal_pen import PersonalStrokePen
from scripts.build_v8_numbers_symbols_dataset import _is_pure_number
from scripts.build_vector_training_data import decode_luhman_sequence

ROOT = Path('.local/timothy_run')


def _polylines_to_seq_with_base(polylines: list[list[tuple[float, float]]], word_base: float, word_xh: float) -> tuple[np.ndarray, float, float]:
    """Encode polylines as (dx, dy, lift) and return (seq, rel_base_y, x_h) in y-down coords relative to seq[0] origin."""
    rows = []
    px, py = 0.0, 0.0
    for poly in polylines:
        for idx, (nx, ny) in enumerate(poly):
            rows.append([nx - px, -(ny - py), 1.0 if idx == 0 else 0.0])
            px, py = nx, ny
    # In decode_luhman_sequence, start is (0,0) and first point is (rows[0][0], -rows[0][1]), which equals polylines[0][0].
    # Therefore y=0 in decoded coords corresponds to y=0 in polylines coords, so word_base is directly comparable!
    return np.array(rows, dtype=np.float32), float(word_base), float(word_xh)


def _word_baseline_and_xh(pos: list[list[tuple[float, float]]], lbl: str) -> tuple[float, float]:
    pts = [p for st in pos for p in st]
    if not pts:
        return 0.0, 3.0
    ys = sorted(p[1] for p in pts)
    core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
    non_tiny = [st for st in pos if (max(p[1] for p in st) - min(p[1] for p in st)) >= 0.28 * core_h] or pos
    n_desc = sum(1 for c in lbl if c in 'gjpqy')
    n_norm = sum(1 for c in lbl if c.isalnum() and c not in 'gjpqy')
    if n_desc > 0 and n_norm > 0 and len(non_tiny) >= 2:
        ordered = sorted(non_tiny, key=lambda st: max(p[1] for p in st))
        drop_k = min(len(ordered) - 1, max(1, round(len(ordered) * n_desc / (n_norm + n_desc))))
        base_cands = ordered[:-drop_k]
    elif n_desc > 0 and n_norm == 0:
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        return miny + 0.56 * (maxy - miny), max(1.5, 0.56 * (maxy - miny))
    else:
        base_cands = non_tiny
    word_base = statistics.median(max(p[1] for p in st) for st in base_cands)
    xh_cands = [
        (max(p[1] for p in st) - min(p[1] for p in st))
        for st in base_cands
        if 0.25 * core_h <= (max(p[1] for p in st) - min(p[1] for p in st)) <= 0.72 * core_h
    ]
    word_xh = statistics.median(xh_cands) if xh_cands else max(1.5, 0.58 * core_h)
    return float(word_base), float(max(1.5, word_xh))


def _x_clusters_v14(arr: np.ndarray):
    pos = decode_luhman_sequence(arr)
    if not pos:
        return [], 1.0
    pts = [p for st in pos for p in st]
    ys = sorted(p[1] for p in pts)
    core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
    meta = []
    for i, st in enumerate(pos):
        sxs = [p[0] for p in st]
        sys_ = [p[1] for p in st]
        meta.append({
            'idx': i, 'st': st, 'minx': min(sxs), 'maxx': max(sxs),
            'miny': min(sys_), 'maxy': max(sys_),
            'w': max(sxs) - min(sxs), 'h': max(sys_) - min(sys_),
        })
    body = [m for m in meta if m['h'] >= 0.28 * core_h and not (m['h'] < 0.26 * core_h and m['w'] > 1.65 * max(m['h'], 0.02))]
    clusters = []
    for m in sorted(body, key=lambda item: item['minx']):
        if not clusters:
            clusters.append({'indices': [m['idx']], 'body_miny': m['miny'], 'body_maxy': m['maxy'], 'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w'])})
        else:
            prev = clusters[-1]
            ov = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
            if m['w'] < 0.22 * core_h:
                strict_in = (m['minx'] >= prev['minx'] + 0.08 * prev['w'] and m['maxx'] <= prev['maxx'] - 0.08 * prev['w'])
                both_narrow = (prev['w'] < 0.22 * core_h and ov >= 0.45 * min(prev['w'], max(0.05, m['w'])))
                same_char = (strict_in or both_narrow)
            else:
                contained = (m['minx'] >= prev['minx'] - 0.02 * core_h and m['maxx'] <= prev['maxx'] + 0.02 * core_h)
                same_char = (contained or ov >= 0.28 * min(prev['w'], max(0.05, m['w'])))
            if same_char:
                prev['indices'].append(m['idx'])
                prev['body_miny'] = min(prev['body_miny'], m['miny'])
                prev['body_maxy'] = max(prev['body_maxy'], m['maxy'])
                prev['minx'] = min(prev['minx'], m['minx'])
                prev['maxx'] = max(prev['maxx'], m['maxx'])
                prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
            else:
                clusters.append({'indices': [m['idx']], 'body_miny': m['miny'], 'body_maxy': m['maxy'], 'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w'])})

    if clusters:
        assigned = {i for c in clusters for i in c['indices']}
        horiz_bars = [m for m in meta if m['idx'] not in assigned and m['h'] < 0.28 * core_h and m['w'] >= 0.20 * core_h and m['w'] > 1.5 * max(m['h'], 0.02)]
        for bm in horiz_bars:
            if bm['idx'] in assigned:
                continue
            ymid_b = 0.5 * (bm['miny'] + bm['maxy'])
            for k in range(len(clusters) - 1):
                c1, c2 = clusters[k], clusters[k + 1]
                if c1['w'] < 0.45 * core_h and c2['w'] < 0.45 * core_h and (c2['minx'] - c1['maxx']) < 0.75 * core_h:
                    sy_lo = min(c1['body_miny'], c2['body_miny'])
                    sy_hi = max(c1['body_maxy'], c2['body_maxy'])
                    sh_span = max(1.0, sy_hi - sy_lo)
                    if (bm['minx'] <= c1['maxx'] + 0.18 * core_h and bm['maxx'] >= c2['minx'] - 0.18 * core_h
                            and sy_lo + 0.20 * sh_span <= ymid_b <= sy_lo + 0.80 * sh_span):
                        c1['indices'].extend(c2['indices'])
                        c1['indices'].append(bm['idx'])
                        c1['body_miny'] = sy_lo
                        c1['body_maxy'] = sy_hi
                        c1['minx'] = min(c1['minx'], c2['minx'], bm['minx'])
                        c1['maxx'] = max(c1['maxx'], c2['maxx'], bm['maxx'])
                        c1['w'] = max(0.05, c1['maxx'] - c1['minx'])
                        clusters.pop(k + 1)
                        assigned.add(bm['idx'])
                        break

        for m in meta:
            if m['idx'] in assigned:
                continue
            is_bar = (m['h'] < 0.26 * core_h and m['w'] > 1.65 * max(m['h'], 0.02))
            if is_bar:
                spine_cands = [cl for cl in clusters if cl['minx'] - 0.18 * core_h <= m['minx'] <= cl['maxx'] + 0.16 * core_h]
                host = min(spine_cands, key=lambda cl: cl['minx']) if spine_cands else min(clusters, key=lambda cl: abs(0.5 * (cl['minx'] + cl['maxx']) - 0.5 * (m['minx'] + m['maxx'])))
            else:
                xmid = 0.5 * (m['minx'] + m['maxx'])
                host = min(clusters, key=lambda cl: abs(0.5 * (cl['minx'] + cl['maxx']) - xmid))
            host['indices'].append(m['idx'])
            host['minx'] = min(host['minx'], m['minx'])
            host['maxx'] = max(host['maxx'], m['maxx'])
            host['w'] = max(0.05, host['maxx'] - host['minx'])
        clusters.sort(key=lambda cl: 0.5 * (cl['minx'] + cl['maxx']))
    return [(pos, cl) for cl in clusters], core_h


def _organic_vary_i(arr: np.ndarray, base_y: float, x_h: float, rng: random.Random) -> tuple[np.ndarray, float, float]:
    """Add subtle human variation (gentle slant, midpoint bow, height scale, dot offset) to dotted 'i'."""
    pos = decode_luhman_sequence(arr)
    if not pos:
        return arr, base_y, x_h
    stem_idx = max(range(len(pos)), key=lambda i: max(p[1] for p in pos[i]) - min(p[1] for p in pos[i]))
    stem = pos[stem_idx]
    s_miny, s_maxy = min(p[1] for p in stem), max(p[1] for p in stem)
    s_h = max(0.5, s_maxy - s_miny)
    slant = rng.uniform(-0.08, 0.09)
    bow = rng.uniform(-0.16, 0.16)
    sy = rng.uniform(0.93, 1.07)
    dot_dx = rng.uniform(-0.14, 0.14)
    dot_dy = rng.uniform(-0.14, 0.14)

    new_pos = []
    for idx_s, st in enumerate(pos):
        if idx_s == stem_idx:
            nst = []
            for px, py in st:
                u = (py - s_miny) / s_h
                bow_x = bow * 4.0 * u * (1.0 - u)
                nx = px + slant * (base_y - py) + bow_x
                ny = base_y + (py - base_y) * sy
                nst.append((nx, ny))
            new_pos.append(nst)
        else:
            new_pos.append([(px + dot_dx, base_y + (py - base_y) * sy + dot_dy) for px, py in st])
    return _polylines_to_seq_with_base(new_pos, base_y, x_h * sy)


def _stitch_with_baseline(parts: list[tuple[np.ndarray, float, float]], gaps: list[float], rng: random.Random, word: str = '') -> np.ndarray:
    """Stitch (seq, base_y, x_h) parts using true typographic baseline alignment (preserving descenders & tall capitals)."""
    anchor_xh = parts[0][2]
    all_polys = []
    cur_right = None
    target_base = None

    # Pre-measure lowercase x-height & ascender height when full letter parts are provided
    low_xh_meas = []
    asc_h_meas = []
    if word and len(word) == len(parts):
        for ch_w, (arr_w, _, _) in zip(word, parts):
            pos_w = decode_luhman_sequence(arr_w)
            pts_w = [p for st in pos_w for p in st]
            if not pts_w:
                continue
            h_w = max(p[1] for p in pts_w) - min(p[1] for p in pts_w)
            if ch_w in 'acemnorsuvwxz':
                low_xh_meas.append(h_w)
            elif ch_w in 'bdfhklt':
                asc_h_meas.append(h_w)
    ref_low_xh = statistics.median(low_xh_meas) if low_xh_meas else (anchor_xh * 0.65)
    ref_asc_h = max(asc_h_meas) if asc_h_meas else (ref_low_xh * 1.55)

    for idx_p, (arr, base_y, x_h) in enumerate(parts):
        pos = decode_luhman_sequence(arr)
        if not pos:
            continue
        pts_raw = [p for st in pos for p in st]
        raw_h = max(0.5, max(p[1] for p in pts_raw) - min(p[1] for p in pts_raw))
        ch_cur = word[idx_p] if (word and len(word) == len(parts)) else ''
        if ch_cur.isupper() and ref_low_xh > 0.5:
            min_cap = max(1.62 * ref_low_xh, 0.94 * ref_asc_h)
            tgt_cap = max(rng.uniform(1.65, 2.02) * ref_low_xh, 0.96 * ref_asc_h)
            sy = max(1.0, tgt_cap / raw_h) if raw_h < min_cap else 1.0
            sx = sy ** 0.65
        else:
            sc = max(0.88, min(1.12, anchor_xh / max(0.5, x_h))) if idx_p > 0 else 1.0
            sx, sy = sc, sc
        pos_s = [[(px * sx, py * sy) for px, py in st] for st in pos]
        b_s = base_y * sy
        pts_s = [p for st in pos_s for p in st]
        minx_s, maxx_s = min(p[0] for p in pts_s), max(p[0] for p in pts_s)
        if idx_p == 0:
            target_base = b_s
            dx = 0.0
            dy = 0.0
        else:
            gap = gaps[idx_p - 1]
            dx = (cur_right + gap) - minx_s
            dy = (target_base - b_s) + rng.uniform(-0.12, 0.12)
        shifted = [[(px + dx, py + dy) for px, py in st] for st in pos_s]
        all_polys.extend(shifted)
        cur_right = maxx_s + dx

    seq, _, _ = _polylines_to_seq_with_base(all_polys, target_base or 0.0, anchor_xh)
    return seq


def _is_clean_lower_f(arr: np.ndarray) -> bool:
    pos = decode_luhman_sequence(arr)
    if len(pos) != 2:
        return False
    pts = [p for st in pos for p in st]
    if not pts:
        return False
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    h = maxy - miny
    if h < 3.0:
        return False
    stem_st = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    stem_xs = [p[0] for p in stem_st if miny + 0.25 * h <= p[1] <= maxy - 0.15 * h]
    stem_x = statistics.mean(stem_xs) if stem_xs else 0.5 * (min(p[0] for p in stem_st) + max(p[0] for p in stem_st))
    has_top_hook = any(p[1] <= miny + 0.30 * h and p[0] > stem_x + 0.10 * h for p in pts)
    if not has_top_hook:
        return False
    if len(pos) == 2:
        bar_st = min(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
        b_minx, b_maxx = min(p[0] for p in bar_st), max(p[0] for p in bar_st)
        b_ymid = 0.5 * (min(p[1] for p in bar_st) + max(p[1] for p in bar_st))
        if not (miny + 0.20 * h <= b_ymid <= maxy - 0.18 * h):
            return False
        if not (b_minx < stem_x - 0.06 * h and b_maxx > stem_x + 0.12 * h):
            return False
    else:
        mid_pts = [p for p in pts if abs(p[1] - (miny + 0.50 * h)) <= 0.22 * h]
        if not mid_pts or max(p[0] for p in mid_pts) <= stem_x + 0.12 * h:
            return False
    return True


def _descenders_grounded(arr: np.ndarray, lbl: str) -> bool:
    pos = decode_luhman_sequence(arr)
    if not pos:
        return True
    word_base, word_xh = _word_baseline_and_xh(pos, lbl)
    pts = [p for st in pos for p in st]
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    raw_w = max(0.1, maxx - minx)
    desc_xs = [(i + 0.5) / max(1, len(lbl)) for i, c in enumerate(lbl) if c in 'gjpqy']
    desc_tol = max(0.16, 1.4 / max(1, len(lbl)))
    for du in desc_xs:
        d_sts = [
            st for st in pos
            if abs(((0.5 * (min(p[0] for p in st) + max(p[0] for p in st)) - minx) / raw_w) - du) <= desc_tol
        ]
        if not d_sts:
            return False
        d_maxy = max(p[1] for st in d_sts for p in st)
        d_miny = min(p[1] for st in d_sts for p in st)
        if d_maxy < word_base + 0.16 * word_xh:
            return False
        if d_miny < word_base - 1.35 * word_xh:
            return False
    return True


def _make_record(rid: str, label: str, arr: np.ndarray) -> dict:
    seq_l = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]
    _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(arr)
    return {
        'id': rid,
        'label': label,
        'seq': seq_l,
        'base_off': round(float(base_y), 4),
        'end_dy': round(float(end_y), 4),
        'end_dx': 0.0,
    }


def _render_preview(title: str, top_rows: list[tuple[str, list[tuple[str, np.ndarray]]]], word_rows: list[tuple[str, np.ndarray]], out_path: Path, draw_baseline: bool = False):
    cols = 6
    cw, ch = 185, 58
    n_top = sum(max(1, (len(items) + cols - 1) // cols) for _, items in top_rows)
    n_bot = max(1, (len(word_rows) + cols - 1) // cols)
    h = 36 + (n_top + n_bot) * ch + 20
    im = Image.new('RGB', (80 + cols * cw, h), '#fcfcf9')
    dr = ImageDraw.Draw(im)
    dr.text((12, 8), title, fill='#193782')
    cur_r = 0

    def _draw_cell(x0, y0, lbl, arr):
        dr.text((x0 + 4, y0 + 2), lbl[:16], fill='#35558a')
        pos = decode_luhman_sequence(arr)
        pts = [p for st in pos for p in st]
        if not pts:
            return
        minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
        miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
        sc = min((cw - 16) / max(1e-3, maxx - minx), (ch - 22) / max(1e-3, maxy - miny), 4.0)
        ox = x0 + 8 - minx * sc
        oy = y0 + 18 + (ch - 22 - (maxy - miny) * sc) * 0.5 - miny * sc
        if draw_baseline:
            wb, _ = _word_baseline_and_xh(pos, lbl)
            by = oy + wb * sc
            dr.line([(x0 + 6, by), (x0 + cw - 8, by)], fill='#d8e3f0', width=1)
        for st in pos:
            dr.line([(ox + px * sc, oy + py * sc) for px, py in st], fill='#222b3a', width=2)

    for tag, items in top_rows:
        for idx, (lbl, arr) in enumerate(items):
            rr = cur_r + idx // cols
            cc = idx % cols
            if cc == 0:
                dr.text((8, 34 + rr * ch + 20), tag, fill='#b03030')
            _draw_cell(80 + cc * cw, 34 + rr * ch, lbl, arr)
        cur_r += max(1, (len(items) + cols - 1) // cols)

    if top_rows:
        dr.line([(0, 32 + cur_r * ch), (80 + cols * cw, 32 + cur_r * ch)], fill='#cfd8e3', width=2)
    for idx, (lbl, arr) in enumerate(word_rows):
        rr = cur_r + idx // cols
        cc = idx % cols
        if cc == 0 and idx == 0:
            dr.text((8, 36 + rr * ch + 20), 'COMPOSED', fill='#1e642d')
        _draw_cell(80 + cc * cw, 36 + rr * ch, lbl, arr)
    im.save(out_path)
    print('Saved', out_path)


def main():
    v12_dir = ROOT / 'vector_dataset_v12'
    v13_dir = ROOT / 'vector_dataset_v13'
    out_dir = ROOT / 'vector_dataset_v14'
    out_dir.mkdir(parents=True, exist_ok=True)

    wb12 = [json.loads(l) for l in (v12_dir / 'word_bank_v12.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    wb13 = [json.loads(l) for l in (v13_dir / 'word_bank_v13.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v13_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    vl = [json.loads(l) for l in (v13_dir / 'val_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    vm = [json.loads(l) for l in (v13_dir / 'val_math_v12.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    vw13 = [json.loads(l) for l in (v13_dir / 'val_words_v13.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(202614)

    # 1. Clean base from wb13: purge broken HIM/H, curved X, AND ALL 167 flying-descender v13_w_* words
    base_rows = []
    purged_v13_desc = 0
    for r in wb13:
        lbl = r['label']
        arr = np.array(r['seq'], dtype=np.float32)
        if lbl in ('H', 'HIM') and stroke_neatness_score(arr, lbl) < -0.60:
            continue
        if lbl == 'X' and stroke_neatness_score(arr, 'X') < -0.50:
            continue
        if r['id'].startswith('v13_w_') and any(c in 'gjpqy' for c in lbl):
            purged_v13_desc += 1
            continue
        base_rows.append(r)

    # Filter val_words_v13 against flying descenders too
    clean_vw13 = [r for r in vw13 if not (r['id'].startswith('v13_') and any(c in 'gjpqy' for c in r['label']))]

    seen_ids = {r['id'] for r in base_rows}
    recovered = []
    for r in wb12:
        if r['id'] in seen_ids:
            continue
        lbl = r['label']
        if not lbl or _is_pure_number(lbl):
            continue
        if lbl.startswith(('i', 'H', 'E')) or 'x' in lbl:
            arr = np.array(r['seq'], dtype=np.float32)
            ver = verifier.verify_batch([arr], lbl)[0]
            if ver['passed'] and ver['exact_case'] and ver['neatness'] >= -0.75:
                recovered.append(r)
                seen_ids.add(r['id'])
    print(f'Base wb13 kept={len(base_rows)} (purged {purged_v13_desc} flying-descender v13_w_*), recovered={len(recovered)}')

    # 2. Extract complete clean H, E, X, x, dotted i, & true-baseline chunks/letters from real Flexcil words
    all_real = [r for r in (wb12 + wb13) if not r['id'].startswith(('v8_', 'v10_', 'v11_', 'v12_', 'v13_'))]
    glyph_cands: dict[str, list[tuple[np.ndarray, float, float, str]]] = defaultdict(list)
    chunk_cands: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    lower_letters: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)

    seen_i_src = set()
    for r in all_real:
        lbl = r['label']
        arr = np.array(r['seq'], dtype=np.float32)
        pos_full = decode_luhman_sequence(arr)
        if not pos_full:
            continue
        wb_y, w_xh = _word_baseline_and_xh(pos_full, lbl)
        if lbl in ('H', 'E', 'X'):
            glyph_cands[lbl].append((arr, wb_y, w_xh, r['id']))
            continue
        if lbl.islower() and lbl.isalpha() and 2 <= len(lbl) <= 9:
            chunk_cands[lbl].append((arr, wb_y, w_xh))
        cl_res, _ = _x_clusters_v14(arr)
        if len(cl_res) >= 2 and lbl.isalpha():
            pos, cl0 = cl_res[0]
            lead_seq, l_by, l_xh = _polylines_to_seq_with_base([pos[i] for i in sorted(cl0['indices'])], wb_y, w_xh)
            if lbl[0] in ('H', 'E', 'X') and len(lead_seq) >= 3:
                glyph_cands[lbl[0]].append((lead_seq, l_by, l_xh, r['id']))
            if len(cl_res) == len(lbl):
                for ch_c, (p_c, cl_c) in zip(lbl, cl_res):
                    c_polys = [p_c[i] for i in sorted(cl_c['indices'])]
                    c_seq, c_by, c_xh = _polylines_to_seq_with_base(c_polys, wb_y, w_xh)
                    if len(c_seq) < 3:
                        continue
                    if ch_c == 'x':
                        glyph_cands['x'].append((c_seq, c_by, c_xh, r['id']))
                    elif ch_c == 'i' and len(c_polys) == 2 and r['id'] not in seen_i_src:
                        # Require genuine 2-stroke dotted 'i' from distinct real Flexcil words
                        st_lengths = sorted([max(p[1] for p in s) - min(p[1] for p in s) for s in c_polys])
                        if st_lengths[0] < 0.65 and st_lengths[1] >= 1.4:
                            glyph_cands['i'].append((c_seq, c_by, c_xh, r['id']))
                            seen_i_src.add(r['id'])
                    elif ch_c == 'f' and _is_clean_lower_f(c_seq):
                        glyph_cands['f'].append((c_seq, c_by, c_xh, r['id']))
                    if ch_c.islower() and ch_c != 'f' and len(lower_letters[ch_c]) < 20:
                        lower_letters[ch_c].append((c_seq, c_by, c_xh))
            if len(lbl) >= 4 and lbl[0].isupper() and lbl[1:].islower():
                tail_idxs = sorted(i for _, c in cl_res[1:] for i in c['indices'])
                t_seq, t_by, t_xh = _polylines_to_seq_with_base([pos[i] for i in tail_idxs], wb_y, w_xh)
                if len(t_seq) >= 6:
                    chunk_cands[lbl[1:]].append((t_seq, t_by, t_xh))

    verified_glyphs: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    for ch in ('H', 'E', 'X', 'x'):
        cands = glyph_cands[ch][:60]
        if not cands:
            continue
        vers = verifier.verify_batch([c[0] for c in cands], ch)
        for (arr, by, xh, _), ver in zip(cands, vers):
            if ch in ('H', 'E', 'X'):
                pos_c = decode_luhman_sequence(arr)
                ys_c = [p[1] for st in pos_c for p in st]
                if not ys_c or (max(ys_c) - min(ys_c)) < 4.5:
                    continue
            if ver['pred'] == ch and ver['mean_conf'] >= 0.65 and ver['neatness'] >= -0.50:
                verified_glyphs[ch].append((arr, by, xh))
    # Keep up to 18 distinct dotted 'i' glyphs & verified clean lowercase 'f' glyphs
    verified_glyphs['i'] = [(arr, by, xh) for arr, by, xh, _ in glyph_cands['i'][:18]]
    verified_glyphs['f'] = [(arr, by, xh) for arr, by, xh, _ in glyph_cands['f'][:20]]
    lower_letters['f'] = list(verified_glyphs['f'])

    verified_chunks: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    for clbl, items in chunk_cands.items():
        sub = items[:8]
        vers = verifier.verify_batch([it[0] for it in sub], clbl)
        for it, ver in zip(sub, vers):
            if ver['passed'] and ver['neatness'] >= -0.60:
                verified_chunks[clbl].append(it)

    print('Verified clean V14 glyphs:', {k: len(v) for k, v in verified_glyphs.items()})

    # 3. Compose targeted H, E, X/x, airy i, & grounded p/y/g words
    h_words = [
        'Hashing', 'Hash', 'Hardware', 'Header', 'Hazard', 'Height', 'Helper', 'Hidden',
        'History', 'Holder', 'Host', 'Hosts', 'Hybrid', 'Hal', 'Hasil', 'Hukum',
        'Handle', 'Human', 'Home', 'Hour', 'Huge', 'Hint', 'Heap', 'Hook', 'Hold', 'Half',
        'Hand', 'Hard', 'Harm', 'Head', 'Heat', 'Help', 'Here', 'High', 'Hill', 'Hitung',
    ]
    e_words = [
        'Exposure', 'Example', 'Encrypt', 'Encryption', 'Element', 'Elements', 'Elemen',
        'Energy', 'Engine', 'Entropy', 'Equal', 'Equation', 'Error', 'Errors', 'Estimate',
        'Event', 'Events', 'Execute', 'Expected', 'Exponent', 'Exponential', 'Express',
        'Extract', 'Explain', 'Exact', 'Edge', 'Edit', 'Effect', 'Empty', 'Enable',
        'Encode', 'Entry', 'Epoch', 'Extra', 'Even', 'Ever', 'Each', 'Easy', 'Else',
    ]
    x_words = [
        'Exposure', 'Example', 'Explain', 'Express', 'Extract', 'Exact', 'Exactly',
        'Execute', 'Expected', 'Exponent', 'Matrix', 'Maximum', 'Index', 'Context',
        'Complex', 'Convex', 'Syntax', 'Prefix', 'Suffix', 'Vertex', 'Fixed', 'Mixed',
        'Next', 'Text', 'Axis', 'Box', 'Hex', 'Max', 'Mix', 'XOR', 'XML', 'Xmin', 'Xmax',
        'Xray', 'Xenon', 'Extra', 'Exit', 'Exam', 'Boxed', 'Pixel', 'Proxy',
    ]
    i_words = [
        'integer', 'integers', 'internal', 'interval', 'input', 'index', 'info', 'inform',
        'informasi', 'information', 'internet', 'integritas', 'integrity', 'identity',
        'image', 'impact', 'import', 'item', 'items', 'into', 'inside', 'install',
        'invalid', 'inverse', 'isopropil', 'initial', 'include', 'increase', 'independent',
        'init', 'ink', 'inner', 'issue', 'limit', 'limiting', 'mitigation', 'minimum',
        'positive', 'divisors', 'similar', 'simple', 'signal', 'single', 'matrix',
        'writing', 'hashing', 'finding', 'testing', 'training', 'timing', 'will',
    ]
    pyg_words = [
        'Entropy', 'Edge', 'Easy', 'Energy', 'Exposure', 'Example', 'Explain', 'Expected',
        'Exponent', 'Matrix', 'Complex', 'Syntax', 'Prefix', 'Suffix', 'Proxy', 'Hashing',
        'History', 'Hybrid', 'Helper', 'Heap', 'High', 'Graph', 'Group', 'Global',
        'Probability', 'Policy', 'Key', 'Design', 'Verify', 'Image', 'Update', 'Subject',
        'Output', 'Object', 'step', 'Open', 'Layer', 'Weight',
    ]
    f_words = [
        'Half', 'filter', 'fixed', 'from', 'for', 'finite', 'file', 'first', 'form',
        'frame', 'shift', 'soft', 'safe', 'left', 'after', 'factor', 'effect', 'offset',
        'define', 'verify', 'prefix', 'suffix', 'default', 'buffer', 'uniform', 'info',
        'inform', 'informasi', 'find', 'finding', 'if', 'of',
    ]

    def _pick_letter(ch: str, is_lead: bool) -> tuple[np.ndarray, float, float] | None:
        if ch in verified_glyphs and (is_lead or ch in ('x', 'i', 'f')):
            item = rng.choice(verified_glyphs[ch])
            if ch == 'i':
                return _organic_vary_i(item[0], item[1], item[2], rng)
            return item
        bank = lower_letters.get(ch)
        return rng.choice(bank) if bank else None

    def _stitch_letters_v14(word: str) -> np.ndarray | None:
        parts = []
        for idx_ch, ch in enumerate(word):
            picked = _pick_letter(ch, idx_ch == 0)
            if picked is None:
                return None
            parts.append((ch, picked))
        gaps = []
        for (c1, _), (c2, _) in zip(parts, parts[1:]):
            gaps.append(rng.uniform(0.68, 0.96) if (c1 == 'i' or c2 == 'i' or c1 in 'HE') else rng.uniform(0.48, 0.78))
        return _stitch_with_baseline([p for _, p in parts], gaps, rng, word=word)

    def _compose_target(word: str) -> list[np.ndarray]:
        cands = []
        lead, tail = word[0], word[1:]
        if lead in verified_glyphs and tail in verified_chunks and lead not in ('i', 'f') and 'f' not in tail:
            for _ in range(4):
                g_item = _pick_letter(lead, True)
                t_item = rng.choice(verified_chunks[tail])
                gap = rng.uniform(0.68, 0.96) if lead in ('H', 'E') else rng.uniform(0.50, 0.85)
                if g_item is not None:
                    # Enforce capital height > lowercase x-height on chunked words too
                    g_pos = decode_luhman_sequence(g_item[0])
                    t_pos = decode_luhman_sequence(t_item[0])
                    if g_pos and t_pos and lead.isupper():
                        gh = max(p[1] for st in g_pos for p in st) - min(p[1] for st in g_pos for p in st)
                        if gh < 1.60 * t_item[2]:
                            sy_g = rng.uniform(1.65, 1.95) * t_item[2] / max(0.5, gh)
                            sx_g = sy_g ** 0.65
                            g_scaled = [[(px * sx_g, py * sy_g) for px, py in st] for st in g_pos]
                            g_seq, g_by, g_xh = _polylines_to_seq_with_base(g_scaled, g_item[1] * sy_g, g_item[2] * sy_g)
                            g_item = (g_seq, g_by, g_xh)
                    cands.append(_stitch_with_baseline([g_item, t_item], [gap], rng))
        if len(cands) < 4 and len(word) <= 10:
            for _ in range(5 - len(cands)):
                st = _stitch_letters_v14(word)
                if st is not None:
                    cands.append(st)
        return cands

    composed_rows = []
    val_v14 = []
    buckets = [('H', h_words), ('E', e_words), ('X', x_words), ('i', i_words), ('f', f_words), ('pyg', pyg_words)]
    for b_tag, wlist in buckets:
        b_val = 0
        rng.shuffle(wlist)
        for w in wlist:
            cands = _compose_target(w)
            if not cands:
                continue
            vers = verifier.verify_batch(cands, w)
            passing = []
            for arr, ver in zip(cands, vers):
                if not (ver['passed'] and ver['exact_case'] and ver['neatness'] >= -0.55):
                    continue
                if any(c in 'gjpqy' for c in w) and not _descenders_grounded(arr, w):
                    continue
                passing.append((arr, ver))
            if not passing:
                continue
            passing.sort(key=lambda t: t[1]['neatness'], reverse=True)
            if b_tag != 'pyg' and b_val < 12 and len(passing) >= 2:
                val_v14.append(_make_record(f'v14_val_{b_tag}_{w}', w, passing[0][0]))
                b_val += 1
                for k, (arr, _) in enumerate(passing[1:5]):
                    composed_rows.append(_make_record(f'v14_{b_tag}_{w}_{k}', w, arr))
            else:
                for k, (arr, _) in enumerate(passing[:4]):
                    composed_rows.append(_make_record(f'v14_{b_tag}_{w}_{k}', w, arr))

    for ch in ('H', 'E', 'X'):
        for k, (arr, _, _) in enumerate(verified_glyphs[ch][:8]):
            composed_rows.append(_make_record(f'v14_g_{ch}_{k}', ch, arr))

    print(f'Composed V14 HEXi+pyg words={len(composed_rows)}, val_v14_HEXi={len(val_v14)}')

    wb_v14 = base_rows + recovered + composed_rows
    rng.shuffle(wb_v14)

    (out_dir / 'word_bank_v14.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in wb_v14) + '\n', encoding='utf-8')
    (out_dir / 'val_v14_HEXi.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_v14) + '\n', encoding='utf-8')
    (out_dir / 'val_words_v13.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in clean_vw13) + '\n', encoding='utf-8')
    (out_dir / 'val_math_v12.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in vm) + '\n', encoding='utf-8')
    (out_dir / 'train_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in tl) + '\n', encoding='utf-8')
    (out_dir / 'val_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in vl) + '\n', encoding='utf-8')

    # Render THREE preview PNGs for user review before Colab
    h_comp = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_rows if r['id'].startswith('v14_H_')][:18]
    e_comp = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_rows if r['id'].startswith('v14_E_')][:18]
    _render_preview(
        'V14 Dataset Preview 1/3: Extracted Source H & E + Composed H & E Training Words',
        [('SRC H', [('H', a) for a, _, _ in verified_glyphs['H'][:12]]), ('SRC E', [('E', a) for a, _, _ in verified_glyphs['E'][:12]])],
        h_comp + e_comp,
        out_dir / 'preview_v14_H_E.png',
    )

    x_comp = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_rows if r['id'].startswith('v14_X_')][:18]
    i_comp = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_rows if r['id'].startswith('v14_i_')][:18]
    # Show organic varied dotted 'i's in SRC i so user can inspect natural variation
    varied_i_src = [('i', _organic_vary_i(a, by, xh, rng)[0]) for a, by, xh in verified_glyphs['i'][:12]]
    _render_preview(
        'V14 Dataset Preview 2/3: Extracted Source X, x & Organic Dotted i + Composed Words',
        [
            ('SRC X', [('X', a) for a, _, _ in verified_glyphs['X'][:12]]),
            ('SRC x', [('x', a) for a, _, _ in verified_glyphs['x'][:12]]),
            ('SRC i', varied_i_src),
        ],
        x_comp + i_comp,
        out_dir / 'preview_v14_X_i.png',
    )

    f_comp = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_rows if r['id'].startswith('v14_f_') or 'f' in r['label']][:18]
    pyg_comp = [
        (r['label'], np.array(r['seq'], dtype=np.float32))
        for r in composed_rows
        if any(c in 'gjpqy' for c in r['label'])
    ][:18]
    _render_preview(
        'V14 Dataset Preview 3/3: Extracted Source f + Composed f Words & True-Baseline Descenders (p, y, g)',
        [('SRC f', [('f', a) for a, _, _ in verified_glyphs['f'][:12]])],
        f_comp + pyg_comp,
        out_dir / 'preview_v14_f_pyg.png',
        draw_baseline=True,
    )

    bundle = out_dir / 'train_bundle_v14.zip'
    v13_ckpt = v13_dir / 'personal_stroke_denoiser_v13_best.pt'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(v13_ckpt, 'personal_stroke_denoiser_v13_best.pt')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(Path('third_party/luhman/nn.py'), 'third_party/luhman/nn.py')
        zf.write(out_dir / 'word_bank_v14.jsonl', 'word_bank_v14.jsonl')
        zf.write(out_dir / 'val_v14_HEXi.jsonl', 'val_v14_HEXi.jsonl')
        zf.write(out_dir / 'val_words_v13.jsonl', 'val_words_v13.jsonl')
        zf.write(out_dir / 'val_math_v12.jsonl', 'val_math_v12.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
    print(f'Built {bundle} ({bundle.stat().st_size / (1024 * 1024):.2f} MB), word_bank_v14={len(wb_v14)}')


if __name__ == '__main__':
    main()
