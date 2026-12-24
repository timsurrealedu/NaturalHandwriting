"""Build V16 dataset: hardened horizontal-bar characters (t, f, 7, T, F, E, H, 5) without stolen bars."""
import json
import random
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.generation import _select_bar_host
from backend.ocr_verifier import get_verifier, stroke_neatness_score
from backend.personal_pen import PersonalStrokePen
from scripts.build_v11_spaced_numbers_dataset import _compose_v11_token
from scripts.build_v12_fix_5_7_dataset import _has_clean_5_roof, _refine_7_crossbar
from scripts.build_v14_HEXi_dataset import (
    _descenders_grounded,
    _is_clean_lower_f,
    _make_record,
    _organic_vary_i,
    _polylines_to_seq_with_base,
    _render_preview,
    _word_baseline_and_xh,
)
from scripts.build_v15_consistent_words_dataset import (
    _intra_word_body_stats,
    _soft_norm_word_xh,
    _stitch_v15_word,
)
from scripts.build_v8_numbers_symbols_dataset import _is_pure_number
from scripts.build_vector_training_data import decode_luhman_sequence

ROOT = Path('.local/timothy_run')


def _x_clusters_v16(arr: np.ndarray):
    """Cluster decoded word strokes using _select_bar_host so t/f crossbars stay on their own stems."""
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
            'xmid': 0.5 * (min(sxs) + max(sxs)),
        })
    body = [
        m for m in meta
        if m['h'] >= 0.28 * core_h
        and not (m['h'] < 0.30 * core_h and m['w'] >= 0.14 * core_h and m['w'] > 1.40 * max(m['h'], 0.02))
    ]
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
        horiz_bars = [
            m for m in meta
            if m['idx'] not in assigned and m['h'] < 0.28 * core_h and m['w'] >= 0.20 * core_h and m['w'] > 1.5 * max(m['h'], 0.02)
        ]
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
            is_bar = (m['h'] < 0.30 * core_h and m['w'] >= 0.14 * core_h and m['w'] > 1.40 * max(m['h'], 0.02))
            if is_bar:
                host, _, _ = _select_bar_host(m, clusters, pos, core_h)
            else:
                host = min(clusters, key=lambda cl: abs(0.5 * (cl['minx'] + cl['maxx']) - m['xmid']))
            host['indices'].append(m['idx'])
            host['minx'] = min(host['minx'], m['minx'])
            host['maxx'] = max(host['maxx'], m['maxx'])
            host['w'] = max(0.05, host['maxx'] - host['minx'])
        clusters.sort(key=lambda cl: 0.5 * (cl['minx'] + cl['maxx']))
    return [(pos, cl) for cl in clusters], core_h


def _is_clean_lower_t(arr: np.ndarray) -> bool:
    pos = decode_luhman_sequence(arr)
    if len(pos) != 2:
        return False
    pts = [p for st in pos for p in st]
    if not pts:
        return False
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    h = maxy - miny
    if h < 2.8:
        return False
    stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    bar = min(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    if stem is bar:
        return False
    bxs = [p[0] for p in bar]
    bys = [p[1] for p in bar]
    bw, bh = max(bxs) - min(bxs), max(bys) - min(bys)
    if bh > 0.30 * h or bw < 0.22 * h or bw <= 1.4 * max(bh, 0.02):
        return False
    bym = 0.5 * (min(bys) + max(bys))
    if not (miny + 0.22 * h <= bym <= maxy - 0.16 * h):
        return False
    near_x = [p[0] for p in stem if abs(p[1] - bym) <= 0.24 * h]
    sx = statistics.mean(near_x) if near_x else 0.5 * (min(p[0] for p in stem) + max(p[0] for p in stem))
    return min(bxs) < sx - 0.04 * h and max(bxs) > sx + 0.04 * h


def _is_clean_cap_T(arr: np.ndarray) -> bool:
    pos = decode_luhman_sequence(arr)
    if len(pos) != 2:
        return False
    pts = [p for st in pos for p in st]
    if not pts:
        return False
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    h = maxy - miny
    if h < 4.0:
        return False
    stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    bar = min(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    bxs = [p[0] for p in bar]
    bys = [p[1] for p in bar]
    bw, bh = max(bxs) - min(bxs), max(bys) - min(bys)
    if bh > 0.28 * h or bw < 0.45 * h:
        return False
    bym = 0.5 * (min(bys) + max(bys))
    if bym > miny + 0.28 * h:
        return False
    top_x = [p[0] for p in stem if p[1] <= min(p[1] for p in stem) + 0.25 * h]
    sx = statistics.mean(top_x) if top_x else 0.5 * (min(p[0] for p in stem) + max(p[0] for p in stem))
    return min(bxs) < sx - 0.08 * h and max(bxs) > sx + 0.08 * h


def _is_clean_cap_F(arr: np.ndarray) -> bool:
    pos = decode_luhman_sequence(arr)
    if len(pos) < 2:
        return False
    pts = [p for st in pos for p in st]
    if not pts:
        return False
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    w, h = maxx - minx, maxy - miny
    if h < 4.0 or w < 0.25 * h:
        return False
    has_top = any(p[1] <= miny + 0.28 * h and p[0] >= minx + 0.38 * w for p in pts)
    has_mid = any(miny + 0.28 * h <= p[1] <= maxy - 0.24 * h and p[0] >= minx + 0.30 * w for p in pts)
    return has_top and has_mid


def _has_no_stray_bar(arr: np.ndarray) -> bool:
    pos = decode_luhman_sequence(arr)
    if len(pos) <= 1:
        return True
    pts = [p for st in pos for p in st]
    ys = sorted(p[1] for p in pts)
    ch = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
    for st in pos:
        xs = [p[0] for p in st]
        ys_ = [p[1] for p in st]
        bw, bh = max(xs) - min(xs), max(ys_) - min(ys_)
        if bh < 0.28 * ch and bw >= 0.22 * ch and bw > 1.65 * max(bh, 0.02):
            return False
    return True


def main():
    v15_dir = ROOT / 'vector_dataset_v15'
    out_dir = ROOT / 'vector_dataset_v16'
    out_dir.mkdir(parents=True, exist_ok=True)

    wb15 = [json.loads(l) for l in (v15_dir / 'word_bank_v15.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_v15 = [json.loads(l) for l in (v15_dir / 'val_v15_words.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_hexi = [json.loads(l) for l in (v15_dir / 'val_v14_HEXi.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_words = [json.loads(l) for l in (v15_dir / 'val_words_v13.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_math = [json.loads(l) for l in (v15_dir / 'val_math_v12.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    train_lines = [json.loads(l) for l in (v15_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_lines = [json.loads(l) for l in (v15_dir / 'val_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(202616)

    # 1. Purge stolen-bar / barless synthetic entries from V15 using V16 neatness gate
    kept_rows = []
    purged_syn = 0
    purged_num7 = 0
    digit_bank: dict[str, list[np.ndarray]] = {d: [] for d in '0123456789'}
    sym_bank: dict[str, list[np.ndarray]] = {}

    for r in wb15:
        rid, lbl = r['id'], r['label']
        arr = np.array(r['seq'], dtype=np.float32)
        if rid.startswith('v10_dig_') and lbl in digit_bank:
            if lbl == '7':
                arr = _refine_7_crossbar(arr)
                if stroke_neatness_score(arr, '7') < -0.35:
                    continue
                r = _make_record(rid, lbl, arr)
            digit_bank[lbl].append(arr)
            kept_rows.append(r)
            continue

        is_syn_word = rid.startswith(('v13_w_', 'v14_', 'v15_cw_'))
        if is_syn_word and not _is_pure_number(lbl):
            if stroke_neatness_score(arr, lbl) < -0.55:
                purged_syn += 1
                continue
        if _is_pure_number(lbl) and '7' in lbl:
            if stroke_neatness_score(arr, lbl) < -0.35:
                purged_num7 += 1
                continue
        if len(lbl) == 1 and lbl in '.-':
            sym_bank.setdefault(lbl, []).append(arr)
        kept_rows.append(r)

    print(f'Kept from V15: {len(kept_rows)} (purged_syn={purged_syn}, purged_num7={purged_num7})')

    # 2. Extract clean letter banks from real Flexcil words using _x_clusters_v16
    all_real = [r for r in kept_rows if not r['id'].startswith(('v8_', 'v10_', 'v11_', 'v12_', 'v13_', 'v14_', 'v15_'))]
    raw_letters: dict[str, list[tuple[np.ndarray, float, float, str]]] = defaultdict(list)
    seen_i_src = set()
    stolen_check = [0, 0]

    for r in all_real:
        lbl = r['label']
        arr = np.array(r['seq'], dtype=np.float32)
        pos_full = decode_luhman_sequence(arr)
        if not pos_full:
            continue
        wb_y, w_xh = _word_baseline_and_xh(pos_full, lbl)
        if len(lbl) == 1 and lbl.isalpha():
            raw_letters[lbl].append((arr, wb_y, w_xh, r['id']))
            continue
        cl_res, _ = _x_clusters_v16(arr)
        if len(cl_res) >= 2 and lbl.isalpha() and len(cl_res) == len(lbl):
            for idx_c, (ch_c, (p_c, cl_c)) in enumerate(zip(lbl, cl_res)):
                c_polys = [p_c[i] for i in sorted(cl_c['indices'])]
                c_seq, c_by, c_xh = _polylines_to_seq_with_base(c_polys, wb_y, w_xh)
                if len(c_seq) < 3:
                    continue
                if ch_c == 't' and idx_c > 0:
                    if len(c_polys) >= 2:
                        stolen_check[0] += 1
                    else:
                        stolen_check[1] += 1
                if ch_c == 'i' and len(c_polys) == 2 and r['id'] not in seen_i_src:
                    st_lens = sorted(max(p[1] for p in s) - min(p[1] for p in s) for s in c_polys)
                    if st_lens[0] < 0.65 and st_lens[1] >= 1.4:
                        raw_letters['i'].append((c_seq, c_by, c_xh, r['id']))
                        seen_i_src.add(r['id'])
                elif ch_c == 't' and _is_clean_lower_t(c_seq):
                    raw_letters['t'].append((c_seq, c_by, c_xh, r['id']))
                elif ch_c == 'f' and _is_clean_lower_f(c_seq):
                    raw_letters['f'].append((c_seq, c_by, c_xh, r['id']))
                elif ch_c == 'T' and _is_clean_cap_T(c_seq):
                    raw_letters['T'].append((c_seq, c_by, c_xh, r['id']))
                elif ch_c == 'F' and _is_clean_cap_F(c_seq):
                    raw_letters['F'].append((c_seq, c_by, c_xh, r['id']))
                elif ch_c not in ('t', 'f', 'T', 'F', 'i') and len(raw_letters[ch_c]) < 55:
                    if ch_c not in ('E', 'H', 'A', 'I', 'L', 'X', 'x', 'z', 'j') and not _has_no_stray_bar(c_seq):
                        continue
                    raw_letters[ch_c].append((c_seq, c_by, c_xh, r['id']))

    print(f'V16 real-word non-initial t: 2+-stroke={stolen_check[0]}, 1-stroke={stolen_check[1]}')

    clean_letters: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    for ch, cands in raw_letters.items():
        if ch in ('i', 'f', 't', 'T', 'F'):
            scored = sorted(cands, key=lambda c: stroke_neatness_score(c[0], ch), reverse=True)
            clean_letters[ch] = [(a, b, x) for a, b, x, _ in scored[:28]]
            continue
        sub = cands[:45]
        vers = verifier.verify_batch([c[0] for c in sub], ch)
        for (a, b, x, _), ver in zip(sub, vers):
            if ver['pred'] == ch and ver['mean_conf'] >= 0.62 and ver['neatness'] >= -0.50:
                clean_letters[ch].append((a, b, x))
        if not clean_letters[ch]:
            scored = sorted(sub, key=lambda c: stroke_neatness_score(c[0], ch), reverse=True)
            clean_letters[ch] = [(a, b, x) for a, b, x, _ in scored[:6]]

    print('Clean V16 letter bank sizes:', {k: len(v) for k, v in sorted(clean_letters.items())})

    # 3. Compose rich horizontal-bar prose words (non-initial t, double t, initial/medial/final f, T, F, E, H)
    crossbar_words = [
        # Non-initial & double 't' (English + Indonesian)
        'atau', 'saat', 'catatan', 'Catatan', 'Authorization', 'Authentication', 'determines',
        'identitas', 'tersebut', 'terhadap', 'status', 'total', 'matrix', 'limit', 'limiting',
        'pattern', 'little', 'letter', 'statistics', 'satu', 'pengurutan', 'positive', 'integer',
        'Confidentiality', 'Integrity', 'Availability', 'Threat', 'Impact', 'Control', 'Rate',
        'Limiting', 'written', 'waktu', 'metode', 'latihan', 'sistem', 'tetapi', 'antara',
        'untuk', 'dapat', 'context', 'content', 'vector', 'center', 'matter', 'better',
        'setting', 'getting', 'fitting', 'written', 'bottom', 'button', 'atten', 'attempt',
        'output', 'input', 'target', 'object', 'struct', 'result', 'return', 'select',
        'detect', 'direct', 'strict', 'rotate', 'create', 'update', 'delete', 'status',
        'static', 'state', 'start', 'store', 'point', 'print', 'split', 'shift',
        'Catatan', 'Materi', 'Rantai', 'Batasan', 'Tingkat', 'Sifat', 'Syarat', 'Akibat',
        'Ketentuan', 'Pertanyaan', 'Perhitungan', 'Persentase', 'Statistik', 'Integritas',
        # Initial, medial, double, final 'f'
        'before', 'after', 'different', 'difference', 'filter', 'factor', 'faktor', 'grafik',
        'informasi', 'sensitif', 'efektif', 'definisi', 'fungsi', 'frekuensi', 'offset', 'buffer',
        'default', 'define', 'verify', 'prefix', 'suffix', 'left', 'half', 'Half', 'proof',
        'staff', 'safe', 'soft', 'form', 'from', 'for', 'file', 'find', 'first', 'finite',
        'frame', 'fixed', 'uniform', 'confirm', 'confirms', 'transfer', 'transform', 'refer',
        'prefer', 'offer', 'effort', 'effect', 'affect', 'office', 'profile', 'specific',
        'modify', 'of', 'if', 'off', 'format', 'float', 'flow', 'leaf', 'brief', 'chief',
        'daftar', 'sifat', 'manfaat', 'negatif', 'positif', 'relatif', 'kreatif', 'aktif',
        'efisien', 'konflik', 'refleksi', 'difusi', 'verifikasi', 'klasifikasi', 'identifikasi',
        # Capital T, F, E, H, A
        'The', 'Table', 'Tree', 'Time', 'Test', 'Text', 'Total', 'Target', 'Thread', 'Tensor',
        'Token', 'Topic', 'Tugas', 'Tabel', 'Teori', 'Function', 'Factor', 'Filter', 'Fixed',
        'Form', 'Frame', 'File', 'Find', 'First', 'Final', 'Faktor', 'Fungsi', 'Error',
        'Energy', 'Equation', 'Example', 'Exposure', 'Hashing', 'History', 'Access', 'After',
        'Axis', 'Analisis', 'Algoritma', 'Testing', 'Training', 'Timing', 'Title', 'Threshold',
        'Failure', 'Feature', 'Figure', 'Format', 'Formula', 'Forward', 'Frequency', 'Future',
    ]

    composed_v16 = []
    val_v16 = []
    seen_words = set()
    unique_words = [w for w in crossbar_words if not (w in seen_words or seen_words.add(w))]
    rng.shuffle(unique_words)

    for w in unique_words:
        if not all(c in clean_letters for c in w):
            continue
        cands = []
        for _ in range(8):
            parts = []
            for ch in w:
                item = rng.choice(clean_letters[ch])
                if ch == 'i':
                    item = _organic_vary_i(item[0], item[1], item[2], rng)
                parts.append((ch, item))
            cands.append(_stitch_v15_word(parts, rng))

        vers = verifier.verify_batch(cands, w)
        passing = []
        for arr, ver in zip(cands, vers):
            if not (ver['passed'] and ver['exact_case'] and ver['neatness'] >= -0.48):
                continue
            if any(c in 'gjpqy' for c in w) and not _descenders_grounded(arr, w):
                continue
            st = _intra_word_body_stats(arr, w)
            if st is not None and (st[0] > 0.21 or st[1] > 1.60):
                continue
            passing.append((arr, ver))
        if not passing:
            continue
        passing.sort(key=lambda t: t[1]['neatness'], reverse=True)
        if len(val_v16) < 48 and len(passing) >= 2:
            val_v16.append(_make_record(f'v16_val_{w}', w, passing[0][0]))
            for k, (arr, _) in enumerate(passing[1:5]):
                composed_v16.append(_make_record(f'v16_cb_{w}_{k}', w, arr))
        else:
            for k, (arr, _) in enumerate(passing[:4]):
                composed_v16.append(_make_record(f'v16_cb_{w}_{k}', w, arr))

    # 4. Compose crossed-7 numbers (including plot-axis decimals/negatives)
    full_bank = {**sym_bank, **digit_bank}
    full_bank['.'] = [np.array([[0.0, 0.0, 1.0], [0.22, 0.06, 0.0], [0.0, -0.22, 0.0], [-0.22, 0.0, 0.0], [0.0, 0.16, 0.0]], dtype=np.float32)]
    full_bank['-'] = [np.array([[0.0, 0.0, 1.0], [0.85, 0.03, 0.0], [0.85, -0.01, 0.0], [0.85, -0.03, 0.0]], dtype=np.float32)]
    num7_targets = [
        '7', '17', '27', '37', '47', '57', '67', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '87', '97',
        '0.997', '-0.997', '3.77', '-3.77', '0.0387', '18.67', '7.5', '7.25', '7.42', '1.75', '2.57', '4.75',
        '7542', '1475', '2457', '707', '770', '575', '757', '-7.5', '-1.75', '0.77', '0.75', '0.57',
        '702', '720', '270', '375', '675', '875', '975', '5.27', '7.12', '13.57', '45.75', '75.42',
    ] * 3
    num7_cands = []
    for idx_n, nt in enumerate(num7_targets):
        seq_arr = _compose_v11_token(nt, full_bank, rng)
        if seq_arr is None:
            continue
        num7_cands.append(_make_record(f'v16_num7_{idx_n}_{nt}', nt, seq_arr))
    composed_num7 = []
    by_nlbl = defaultdict(list)
    for r in num7_cands:
        by_nlbl[r['label']].append(r)
    for lbl, items in by_nlbl.items():
        vers = verifier.verify_batch([it['seq'] for it in items], lbl)
        for it, ver in zip(items, vers):
            if ver['passed'] and ver['exact_case'] and ver['neatness'] >= -0.30:
                composed_num7.append(it)

    print(f'Composed V16 words={len(composed_v16)}, val_v16={len(val_v16)}, num7={len(composed_num7)}')

    # Soft-norm kept_rows + add V16 composed items
    wb_v16 = []
    for r in kept_rows:
        arr = np.array(r['seq'], dtype=np.float32)
        arr_n = _soft_norm_word_xh(arr, r['label'], rng)
        wb_v16.append(_make_record(r['id'], r['label'], arr_n) if not np.array_equal(arr, arr_n) else r)
    wb_v16.extend(composed_v16)
    wb_v16.extend(composed_num7)
    rng.shuffle(wb_v16)

    (out_dir / 'word_bank_v16.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in wb_v16) + '\n', encoding='utf-8')
    (out_dir / 'val_v16_crossbars.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_v16) + '\n', encoding='utf-8')
    (out_dir / 'val_v15_words.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_v15) + '\n', encoding='utf-8')
    (out_dir / 'val_v14_HEXi.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_hexi) + '\n', encoding='utf-8')
    (out_dir / 'val_words_v13.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_words) + '\n', encoding='utf-8')
    (out_dir / 'val_math_v12.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_math) + '\n', encoding='utf-8')
    (out_dir / 'train_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in train_lines) + '\n', encoding='utf-8')
    (out_dir / 'val_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_lines) + '\n', encoding='utf-8')

    cnt = Counter(ch for r in wb_v16 for ch in r['label'])
    print(f'Total word_bank_v16: {len(wb_v16)} | counts: t={cnt["t"]}, f={cnt["f"]}, T={cnt["T"]}, F={cnt["F"]}, 7={cnt["7"]}, E={cnt["E"]}, H={cnt["H"]}')

    prev_items = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_v16[:30]]
    prev_nums = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_num7[:12]]
    _render_preview('V16 Crossbar Words & Crossed-7 Numbers Preview', [('NUM7', prev_nums)], prev_items, out_dir / 'preview_v16_crossbars.png', draw_baseline=True)

    bundle = out_dir / 'train_bundle_v16.zip'
    v15_ckpt = ROOT / 'restore_v15' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(v15_ckpt, 'personal_stroke_denoiser_v15.pt')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(Path('third_party/luhman/nn.py'), 'third_party/luhman/nn.py')
        zf.write(out_dir / 'word_bank_v16.jsonl', 'word_bank_v16.jsonl')
        zf.write(out_dir / 'val_v16_crossbars.jsonl', 'val_v16_crossbars.jsonl')
        zf.write(out_dir / 'val_v15_words.jsonl', 'val_v15_words.jsonl')
        zf.write(out_dir / 'val_v14_HEXi.jsonl', 'val_v14_HEXi.jsonl')
        zf.write(out_dir / 'val_words_v13.jsonl', 'val_words_v13.jsonl')
        zf.write(out_dir / 'val_math_v12.jsonl', 'val_math_v12.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
    print(f'Built {bundle} ({bundle.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
