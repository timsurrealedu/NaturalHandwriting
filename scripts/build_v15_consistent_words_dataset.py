"""Build V15 dataset: consistent intra-word letter size/shape with natural organic variation."""
import json
import random
import re
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.ocr_verifier import get_verifier, stroke_neatness_score
from backend.personal_pen import PersonalStrokePen
from scripts.build_v14_HEXi_dataset import (
    _descenders_grounded,
    _is_clean_lower_f,
    _make_record,
    _organic_vary_i,
    _polylines_to_seq_with_base,
    _render_preview,
    _word_baseline_and_xh,
    _x_clusters_v14,
)
from scripts.build_v8_numbers_symbols_dataset import _is_pure_number
from scripts.build_vector_training_data import decode_luhman_sequence

ROOT = Path('.local/timothy_run')
TARGET_XH = 3.10


def _intra_word_body_stats(arr: np.ndarray, lbl: str) -> tuple[float, float, float] | None:
    """Return (cv, max_min_ratio, med_xh) of lowercase body clusters, or None if < 3 body clusters."""
    pos = decode_luhman_sequence(arr)
    if not pos:
        return None
    pts = [p for st in pos for p in st]
    ys = sorted(p[1] for p in pts)
    core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
    meta = []
    for st in pos:
        sxs = [p[0] for p in st]
        sys_ = [p[1] for p in st]
        h = max(sys_) - min(sys_)
        w = max(sxs) - min(sxs)
        if h >= 0.25 * core_h and not (h < 0.26 * core_h and w > 1.65 * max(h, 0.02)):
            meta.append({'minx': min(sxs), 'maxx': max(sxs), 'miny': min(sys_), 'maxy': max(sys_), 'w': max(0.05, w), 'h': h})
    cl = []
    for m in sorted(meta, key=lambda x: x['minx']):
        if not cl:
            cl.append(dict(m))
        else:
            p = cl[-1]
            ov = min(p['maxx'], m['maxx']) - max(p['minx'], m['minx'])
            if ov >= 0.30 * min(p['w'], m['w']) or (m['minx'] >= p['minx'] - 0.02 * core_h and m['maxx'] <= p['maxx'] + 0.02 * core_h):
                p['minx'] = min(p['minx'], m['minx'])
                p['maxx'] = max(p['maxx'], m['maxx'])
                p['miny'] = min(p['miny'], m['miny'])
                p['maxy'] = max(p['maxy'], m['maxy'])
                p['w'] = max(0.05, p['maxx'] - p['minx'])
                p['h'] = p['maxy'] - p['miny']
            else:
                cl.append(dict(m))
    if len(cl) < 4:
        return None
    hs = sorted(c['h'] for c in cl)
    n_tall = sum(1 for c in lbl if c.isupper() or c in 'bdfhkltgjpqy')
    body_hs = hs[:max(2, len(hs) - n_tall)] if n_tall < len(hs) - 2 else hs
    if len(body_hs) < 3:
        return None
    med = statistics.median(body_hs)
    if med < 0.5:
        return None
    return statistics.stdev(body_hs) / med, max(body_hs) / max(0.1, min(body_hs)), med


def _soft_norm_word_xh(arr: np.ndarray, lbl: str, rng: random.Random) -> np.ndarray:
    """Softly normalize multi-letter word lowercase x-height into [0.92, 1.08] * TARGET_XH."""
    if not lbl or len(lbl) < 2 or _is_pure_number(lbl) or ' ' in lbl:
        return arr
    if not any(c.islower() and c not in 'gjpqy' for c in lbl):
        return arr
    pos = decode_luhman_sequence(arr)
    if not pos:
        return arr
    _, word_xh = _word_baseline_and_xh(pos, lbl)
    if word_xh < 1.0:
        return arr
    lo, hi = 0.91 * TARGET_XH, 1.09 * TARGET_XH
    if lo <= word_xh <= hi:
        return arr
    tgt = rng.uniform(0.93, 1.07) * TARGET_XH
    sc = max(0.76, min(1.32, tgt / word_xh))
    out = np.array(arr, dtype=np.float32, copy=True)
    out[:, :2] *= sc
    return out


def _apply_micro_slant_and_scale(arr: np.ndarray, base_y: float, x_h: float, sx: float, sy: float, slant: float) -> tuple[np.ndarray, float, float]:
    pos = decode_luhman_sequence(arr)
    if not pos:
        return arr, base_y, x_h
    new_pos = []
    for st in pos:
        nst = []
        for px, py in st:
            ny = base_y + (py - base_y) * sy
            nx = px * sx + slant * (base_y - ny)
            nst.append((nx, ny))
        new_pos.append(nst)
    return _polylines_to_seq_with_base(new_pos, base_y, max(1.0, x_h * sy))


def _stitch_v15_word(parts: list[tuple[str, tuple[np.ndarray, float, float]]], rng: random.Random) -> np.ndarray:
    """Stitch per-character glyphs with per-letter-class true x-height matching & subtle organic variation."""
    all_polys = []
    cur_right = None
    target_base = None
    word_tgt_xh = rng.uniform(0.94, 1.06) * TARGET_XH

    for idx_p, (ch, (arr, base_y, x_h)) in enumerate(parts):
        pos = decode_luhman_sequence(arr)
        if not pos:
            continue
        pts_raw = [p for st in pos for p in st]
        raw_h = max(0.5, max(p[1] for p in pts_raw) - min(p[1] for p in pts_raw))
        if ch.isupper():
            tgt_h = rng.uniform(1.62, 1.94) * word_tgt_xh
            sy = max(0.78, min(1.42, tgt_h / raw_h))
            sx = sy ** 0.60
        elif ch in 'bdfhklt':
            tgt_h = rng.uniform(1.48, 1.76) * word_tgt_xh
            sy = max(0.76, min(1.36, tgt_h / raw_h))
            sx = sy ** 0.45
        elif ch == 'i':
            stem = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            stem_h = max(0.5, max(p[1] for p in stem) - min(p[1] for p in stem))
            tgt_h = rng.uniform(0.93, 1.07) * word_tgt_xh
            sy = max(0.76, min(1.32, tgt_h / stem_h))
            sx = sy ** 0.45
        elif ch in 'gjpqy':
            # Match body x-height to word_tgt_xh while preserving descender drop
            sy = max(0.78, min(1.30, word_tgt_xh / max(1.2, x_h)))
            sx = sy ** 0.50
        else:
            tgt_h = rng.uniform(0.93, 1.07) * word_tgt_xh
            sy = max(0.75, min(1.35, tgt_h / raw_h))
            sx = sy ** 0.48

        slant = rng.uniform(-0.03, 0.03)
        arr_t, b_s, _ = _apply_micro_slant_and_scale(arr, base_y, x_h, sx, sy, slant)
        pos_s = decode_luhman_sequence(arr_t)
        pts_s = [p for st in pos_s for p in st]
        minx_s, maxx_s = min(p[0] for p in pts_s), max(p[0] for p in pts_s)
        if idx_p == 0:
            target_base = b_s
            dx, dy = 0.0, 0.0
        else:
            prev_ch = parts[idx_p - 1][0]
            if ch == 'i' or prev_ch == 'i' or prev_ch in 'HE':
                gap = rng.uniform(0.62, 0.88)
            else:
                gap = rng.uniform(0.48, 0.76)
            dx = (cur_right + gap) - minx_s
            dy = (target_base - b_s) + rng.uniform(-0.10, 0.10)
        shifted = [[(px + dx, py + dy) for px, py in st] for st in pos_s]
        all_polys.extend(shifted)
        cur_right = maxx_s + dx

    seq, _, _ = _polylines_to_seq_with_base(all_polys, target_base or 0.0, word_tgt_xh)
    return seq


def main():
    v14_dir = ROOT / 'vector_dataset_v14'
    out_dir = ROOT / 'vector_dataset_v15'
    out_dir.mkdir(parents=True, exist_ok=True)

    wb14 = [json.loads(l) for l in (v14_dir / 'word_bank_v14.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_hexi = [json.loads(l) for l in (v14_dir / 'val_v14_HEXi.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_words = [json.loads(l) for l in (v14_dir / 'val_words_v13.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_math = [json.loads(l) for l in (v14_dir / 'val_math_v12.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    train_lines = [json.loads(l) for l in (v14_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    val_lines = [json.loads(l) for l in (v14_dir / 'val_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(202615)

    # 1. Deduplicate real Flexcil word entries & purge inconsistent synthetic words
    seen_real_keys = set()
    kept_rows = []
    purged_dup = 0
    purged_inconsistent = 0

    for r in wb14:
        rid = r['id']
        lbl = r['label']
        arr = np.array(r['seq'], dtype=np.float32)
        is_syn = rid.startswith(('v8_', 'v10_', 'v11_', 'v12_', 'v13_', 'v14_'))
        if not is_syn:
            stem_id = re.sub(r'_(?:w\d+|[A-Za-z0-9]+)$', '', rid)
            dedup_key = (stem_id, lbl)
            if dedup_key in seen_real_keys:
                purged_dup += 1
                continue
            seen_real_keys.add(dedup_key)

        if (rid.startswith('v13_w_') or (rid.startswith('v14_') and not rid.startswith('v14_g_'))) and not _is_pure_number(lbl) and len(lbl) >= 4:
            stats = _intra_word_body_stats(arr, lbl)
            if stats is not None and (stats[0] > 0.24 or stats[1] > 1.75):
                purged_inconsistent += 1
                continue
            if stroke_neatness_score(arr, lbl) < -0.60:
                purged_inconsistent += 1
                continue

        arr_norm = _soft_norm_word_xh(arr, lbl, rng)
        kept_rows.append(_make_record(rid, lbl, arr_norm) if not np.array_equal(arr, arr_norm) else r)

    print(f'Kept={len(kept_rows)} (purged_dup={purged_dup}, purged_inconsistent={purged_inconsistent})')

    # 2. Extract clean letter banks (a-z, A-Z) from real Flexcil words
    all_real = [r for r in wb14 if not r['id'].startswith(('v8_', 'v10_', 'v11_', 'v12_', 'v13_', 'v14_'))]
    raw_letters: dict[str, list[tuple[np.ndarray, float, float, str]]] = defaultdict(list)
    seen_i_src = set()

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
        cl_res, _ = _x_clusters_v14(arr)
        if len(cl_res) >= 2 and lbl.isalpha() and len(cl_res) == len(lbl):
            for ch_c, (p_c, cl_c) in zip(lbl, cl_res):
                c_polys = [p_c[i] for i in sorted(cl_c['indices'])]
                c_seq, c_by, c_xh = _polylines_to_seq_with_base(c_polys, wb_y, w_xh)
                if len(c_seq) < 3:
                    continue
                if ch_c == 'i' and len(c_polys) == 2 and r['id'] not in seen_i_src:
                    st_lens = sorted(max(p[1] for p in s) - min(p[1] for p in s) for s in c_polys)
                    if st_lens[0] < 0.65 and st_lens[1] >= 1.4:
                        raw_letters['i'].append((c_seq, c_by, c_xh, r['id']))
                        seen_i_src.add(r['id'])
                elif ch_c == 'f' and _is_clean_lower_f(c_seq):
                    raw_letters['f'].append((c_seq, c_by, c_xh, r['id']))
                elif ch_c != 'f' and len(raw_letters[ch_c]) < 45:
                    raw_letters[ch_c].append((c_seq, c_by, c_xh, r['id']))

    clean_letters: dict[str, list[tuple[np.ndarray, float, float]]] = defaultdict(list)
    for ch, cands in raw_letters.items():
        if ch == 'i':
            clean_letters['i'] = [(a, b, x) for a, b, x, _ in cands[:24]]
            continue
        if ch == 'f':
            clean_letters['f'] = [(a, b, x) for a, b, x, _ in cands[:24]]
            continue
        sub = cands[:40]
        vers = verifier.verify_batch([c[0] for c in sub], ch)
        for (a, b, x, _), ver in zip(sub, vers):
            if ver['pred'] == ch and ver['mean_conf'] >= 0.62 and ver['neatness'] >= -0.55:
                clean_letters[ch].append((a, b, x))
        if not clean_letters[ch]:
            # Keep fallback from top neatness if PARSeq single-char was strict on a rare letter
            scored = sorted(sub, key=lambda c: stroke_neatness_score(c[0], ch), reverse=True)
            clean_letters[ch] = [(a, b, x) for a, b, x, _ in scored[:6]]

    print('Clean letter bank sizes:', {k: len(v) for k, v in sorted(clean_letters.items())})

    # 3. Compose diverse English + Indonesian prose words with strict intra-word consistency
    prose_words = [
        'Probability', 'Statistics', 'Permutasi', 'Konsekuensi', 'Authentication', 'Authorization',
        'Confidentiality', 'Integrity', 'Availability', 'Encryption', 'Mitigation', 'Security',
        'Exposure', 'Masquerade', 'Obstruction', 'Access', 'Control', 'Hashing', 'Limiting',
        'Summary', 'Catatan', 'Kuliah', 'Materi', 'Ringkasan', 'Rangkaian', 'Energi', 'Selama',
        'Smallest', 'Positive', 'Integer', 'Divisors', 'Determines', 'Confirms', 'Source',
        'Steady', 'Branch', 'Current', 'Initially', 'Uniform', 'Normal', 'Variance', 'Expected',
        'Matrix', 'Vector', 'Gradient', 'Function', 'Derivative', 'Integral', 'Equation',
        'polynomial', 'quadratic', 'exponential', 'logarithm', 'symmetric', 'orthogonal',
        'consistent', 'handwriting', 'generation', 'synthesis', 'diffusion', 'alignment',
        'baseline', 'pressure', 'thickness', 'spacing', 'natural', 'personal', 'notebook',
        'informasi', 'sensitif', 'terungkap', 'berwenang', 'pengurutan', 'tersebut', 'terhadap',
        'prinsip', 'kerahasiaan', 'keamanan', 'jaringan', 'sistem', 'komputer', 'analisis',
        'algoritma', 'struktur', 'hubungan', 'variabel', 'distribusi', 'peluang', 'kejadian',
        'percobaan', 'sampel', 'populasi', 'estimasi', 'hipotesis', 'koreksi', 'rata-rata',
        'session', 'review', 'objects', 'written', 'letters', 'shapes', 'strokes', 'curves',
        'hardware', 'software', 'protocol', 'endpoint', 'payload', 'storage', 'backup',
        'restore', 'profile', 'decimal', 'fraction', 'theorem', 'proof', 'lemma', 'domain',
        'range', 'limit', 'factor', 'simple', 'complex', 'direct', 'local', 'private',
        'between', 'through', 'without', 'before', 'after', 'during', 'within', 'around',
        'should', 'would', 'could', 'always', 'never', 'every', 'other', 'different',
        'measure', 'compare', 'verify', 'check', 'update', 'render', 'export', 'import',
        'diagram', 'table', 'graph', 'chart', 'arrow', 'circle', 'square', 'triangle',
        'berdasarkan', 'perhitungan', 'persamaan', 'grafik', 'tabel', 'diagram', 'contoh',
        'latihan', 'jawaban', 'langkah', 'metode', 'hasil', 'nilai', 'waktu', 'jarak',
        'kecepatan', 'percepatan', 'tegangan', 'arus', 'hambatan', 'kapasitor', 'induktor',
        'frekuensi', 'periode', 'gelombang', 'energi', 'daya', 'usaha', 'momentum',
        'Process', 'Memory', 'Thread', 'Kernel', 'Socket', 'Packet', 'Router', 'Switch',
        'Client', 'Server', 'Browser', 'Tablet', 'Canvas', 'Vector', 'Raster', 'Export',
        'Filter', 'Fixed', 'Global', 'Handle', 'Helper', 'Hidden', 'History', 'Holder',
        'Index', 'Input', 'Inside', 'Install', 'Internal', 'Interval', 'Invalid', 'Inverse',
        'Layer', 'Level', 'Linear', 'Margin', 'Method', 'Minimum', 'Maximum', 'Module',
        'Object', 'Offset', 'Output', 'Pattern', 'Prefix', 'Suffix', 'Random', 'Record',
        'Signal', 'Single', 'Syntax', 'Target', 'Tensor', 'Update', 'Vertex', 'Weight',
    ]

    composed_v15 = []
    val_v15 = []
    rng.shuffle(prose_words)
    for w in prose_words:
        if '-' in w or not all(c in clean_letters for c in w):
            continue
        cands = []
        for _ in range(7):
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
            if not (ver['passed'] and ver['exact_case'] and ver['neatness'] >= -0.45):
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
        if len(val_v15) < 48 and len(passing) >= 2:
            val_v15.append(_make_record(f'v15_val_{w}', w, passing[0][0]))
            for k, (arr, _) in enumerate(passing[1:4]):
                composed_v15.append(_make_record(f'v15_cw_{w}_{k}', w, arr))
        else:
            for k, (arr, _) in enumerate(passing[:3]):
                composed_v15.append(_make_record(f'v15_cw_{w}_{k}', w, arr))

    print(f'Composed V15 consistent words={len(composed_v15)}, val_v15_words={len(val_v15)}')

    wb_v15 = kept_rows + composed_v15
    rng.shuffle(wb_v15)

    (out_dir / 'word_bank_v15.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in wb_v15) + '\n', encoding='utf-8')
    (out_dir / 'val_v15_words.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_v15) + '\n', encoding='utf-8')
    (out_dir / 'val_v14_HEXi.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_hexi) + '\n', encoding='utf-8')
    (out_dir / 'val_words_v13.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_words) + '\n', encoding='utf-8')
    (out_dir / 'val_math_v12.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_math) + '\n', encoding='utf-8')
    (out_dir / 'train_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in train_lines) + '\n', encoding='utf-8')
    (out_dir / 'val_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_lines) + '\n', encoding='utf-8')

    # Print consistency metrics on V15 dataset
    for tag, pred in [
        ('all_multi_v15', lambda r: len(r['label']) >= 5 and r['label'].isalpha()),
        ('v15_cw', lambda r: r['id'].startswith('v15_cw_')),
    ]:
        cvs, ratios, meds = [], [], []
        for r in wb_v15:
            if not pred(r):
                continue
            res = _intra_word_body_stats(np.array(r['seq'], dtype=np.float32), r['label'])
            if res:
                cvs.append(res[0])
                ratios.append(res[1])
                meds.append(res[2])
        if cvs:
            print(
                f'  [{tag}] n={len(cvs)}, med_cv={statistics.median(cvs):.3f}, '
                f'p90_cv={np.percentile(cvs, 90):.3f}, med_max/min={statistics.median(ratios):.2f}, '
                f'med_xh={statistics.median(meds):.2f} (p10={np.percentile(meds, 10):.2f}, p90={np.percentile(meds, 90):.2f})'
            )

    prev_items = [(r['label'], np.array(r['seq'], dtype=np.float32)) for r in composed_v15[:36]]
    _render_preview('V15 Consistent Words Preview (Organic Intra-Word Consistency)', [], prev_items, out_dir / 'preview_v15_words.png', draw_baseline=True)

    bundle = out_dir / 'train_bundle_v15.zip'
    v14_ckpt = ROOT / 'restore_v14' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(v14_ckpt, 'personal_stroke_denoiser_v14.pt')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(Path('third_party/luhman/nn.py'), 'third_party/luhman/nn.py')
        zf.write(out_dir / 'word_bank_v15.jsonl', 'word_bank_v15.jsonl')
        zf.write(out_dir / 'val_v15_words.jsonl', 'val_v15_words.jsonl')
        zf.write(out_dir / 'val_v14_HEXi.jsonl', 'val_v14_HEXi.jsonl')
        zf.write(out_dir / 'val_words_v13.jsonl', 'val_words_v13.jsonl')
        zf.write(out_dir / 'val_math_v12.jsonl', 'val_math_v12.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
    print(f'Built {bundle} ({bundle.stat().st_size / (1024 * 1024):.2f} MB), word_bank_v15={len(wb_v15)}')


if __name__ == '__main__':
    main()
