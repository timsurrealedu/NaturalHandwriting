"""Build V12 dataset reinforcing clean-roof '5' and stem-crossing '7' inside airy multi-digit numbers."""
import json
import random
import shutil
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.ocr_verifier import get_verifier
from backend.personal_pen import PersonalStrokePen
from scripts.build_v8_numbers_symbols_dataset import (
    _is_pure_number,
    _measure_seq,
    _render_qa_sheet,
)
from scripts.build_v11_spaced_numbers_dataset import _compose_v11_token
from scripts.build_vector_training_data import decode_luhman_sequence

ROOT = Path('.local/timothy_run')


def _refine_7_crossbar(arr: np.ndarray) -> np.ndarray:
    """Softly center overly asymmetric '7' crossbar over its diagonal stem while keeping +-0.25 natural offset."""
    pos = decode_luhman_sequence(arr)
    if len(pos) != 2:
        return arr
    out = np.array(arr, dtype=np.float32, copy=True)
    # Identify which stroke is the crossbar (shorter height)
    h0 = max(p[1] for p in pos[0]) - min(p[1] for p in pos[0])
    h1 = max(p[1] for p in pos[1]) - min(p[1] for p in pos[1])
    bar_idx = 1 if h1 < h0 else 0
    main_st = pos[0] if bar_idx == 1 else pos[1]
    bar_st = pos[bar_idx]
    mid_yb = 0.5 * (min(p[1] for p in bar_st) + max(p[1] for p in bar_st))
    near_x = [p[0] for p in main_st if abs(p[1] - mid_yb) <= 1.2]
    stem_x = statistics.mean(near_x) if near_x else 0.5 * (min(p[0] for p in main_st) + max(p[0] for p in main_st))
    bar_mid_x = 0.5 * (min(p[0] for p in bar_st) + max(p[0] for p in bar_st))
    diff = bar_mid_x - stem_x
    if abs(diff) > 0.35:
        shift = -(diff - (0.25 if diff > 0 else -0.25))
        # Find row index where bar_idx starts (pen-lift row)
        lift_rows = [i for i, row in enumerate(out) if row[2] > 0.5]
        if len(lift_rows) >= 2:
            out[lift_rows[bar_idx], 0] += shift
            if bar_idx + 1 < len(lift_rows):
                out[lift_rows[bar_idx + 1], 0] -= shift
    return out


def _has_clean_5_roof(arr: np.ndarray) -> bool:
    pos = decode_luhman_sequence(arr)
    pts = [p for st in pos for p in st]
    if not pts:
        return False
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    w, h = max(0.1, maxx - minx), max(0.1, maxy - miny)
    top_xs = [p[0] for p in pts if p[1] <= miny + 0.24 * h]
    if not top_xs or (max(top_xs) - min(top_xs)) < 0.45 * w or max(top_xs) < minx + 0.60 * w:
        return False
    if len(pos) == 2:
        bar_st = min(pos, key=lambda st: min(p[1] for p in st))
        body_st = max(pos, key=lambda st: max(p[1] for p in st))
        gap_v = min(p[1] for p in body_st) - max(p[1] for p in bar_st)
        if gap_v > 0.14 * h:
            return False
    return True


def main():
    v11_dir = ROOT / 'vector_dataset_v11'
    raw_dir = ROOT / 'vector_dataset'
    out_dir = ROOT / 'vector_dataset_v12'
    out_dir.mkdir(parents=True, exist_ok=True)

    wb_v11 = [json.loads(l) for l in (v11_dir / 'word_bank_v11.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v11_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(2026)

    prose_wb = []
    digit_bank: dict[str, list[np.ndarray]] = {d: [] for d in '0123456789'}
    sym_bank: dict[str, list[np.ndarray]] = {}
    single_digit_rows = []
    existing_num_rows = []

    for r in wb_v11:
        rid, lbl = r['id'], r['label']
        if rid.startswith('v10_dig_') and lbl in digit_bank:
            arr = np.array(r['seq'], dtype=np.float32)
            if lbl == '5' and not _has_clean_5_roof(arr):
                continue
            if lbl == '7':
                arr = _refine_7_crossbar(arr)
                seq_l = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]
                _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(arr)
                r = {**r, 'seq': seq_l, 'base_off': round(base_y, 4), 'end_dy': round(end_y, 4)}
            digit_bank[lbl].append(arr)
            single_digit_rows.append(r)
        elif _is_pure_number(lbl):
            existing_num_rows.append(r)
        elif len(lbl) == 1:
            sym_bank.setdefault(lbl, []).append(np.array(r['seq'], dtype=np.float32))
            prose_wb.append(r)
        else:
            prose_wb.append(r)

    print(f"Refined single digits: 5={len(digit_bank['5'])}, 7={len(digit_bank['7'])}")

    # Re-verify existing V11 numbers under V12 multi-digit 5-roof & 7-crossbar neatness gate (>= -0.25)
    verified_existing = []
    by_lbl_ex: dict[str, list[dict]] = {}
    for r in existing_num_rows:
        by_lbl_ex.setdefault(r['label'], []).append(r)
    for lbl, items in by_lbl_ex.items():
        vers = verifier.verify_batch([it['seq'] for it in items], lbl)
        for it, v in zip(items, vers):
            if v['passed'] and v['neatness'] >= -0.25:
                verified_existing.append(it)
    print(f'V12-verified existing multi-digit numbers: {len(existing_num_rows)} -> {len(verified_existing)}')

    full_bank = {**sym_bank, **digit_bank}
    full_bank['.'] = [np.array([[0.0, 0.0, 1.0], [0.22, 0.06, 0.0], [0.0, -0.22, 0.0], [-0.22, 0.0, 0.0], [0.0, 0.16, 0.0]], dtype=np.float32)]
    full_bank['-'] = [np.array([[0.0, 0.0, 1.0], [0.85, 0.03, 0.0], [0.85, -0.01, 0.0], [0.85, -0.03, 0.0]], dtype=np.float32)]

    val_math_labels = [
        '7542', '18.67', '2.57', '4.75', '-0.459', '0.457', '2457', '0.0387',
        '7.12', '13.57', '570', '750', '5.10', '45.75', '75.42', '5.27', '7.42',
        '507', '705', '547', '745', '527', '725', '587', '785', '597', '795',
        '157', '175', '357', '375', '657', '675', '857', '875', '957', '975',
        '0.57', '0.75', '0.572', '0.752', '-2.57', '-4.75', '-5.27', '-7.42',
    ]
    val_math_set = set(val_math_labels)

    # Synthesize ~600 extra airy 5- & 7-rich multi-digit tokens across all digit positions
    extra_targets = [
        '57', '75', '50', '51', '52', '53', '54', '55', '56', '58', '59',
        '70', '71', '72', '73', '74', '76', '77', '78', '79',
        '15', '25', '35', '45', '65', '85', '95', '17', '27', '37', '47', '67', '87', '97',
        '500', '502', '504', '508', '510', '520', '530', '540', '550', '560', '580', '590',
        '700', '702', '704', '708', '710', '720', '730', '740', '760', '770', '780', '790',
        '150', '250', '350', '450', '650', '850', '950', '170', '270', '370', '470', '670', '870', '970',
        '105', '205', '305', '405', '605', '805', '905', '107', '207', '307', '407', '607', '807', '907',
        '1475', '1547', '2547', '2745', '3457', '3574', '4257', '4578', '4725', '4752',
        '5247', '5427', '5478', '5724', '5742', '6457', '6745', '7245', '7425', '7452', '7524', '8457', '9457',
        '0.55', '0.73', '0.75', '0.57', '0.45', '0.533', '1.07', '1.57', '1.75', '3.57', '3.77',
        '5.50', '5.74', '6.5', '6.70', '7.25', '7.54', '10.7', '15.7', '17.0', '24.75', '27.3',
        '45.80', '57.42', '74.25', '-0.533', '-0.57', '-0.75', '-1.07', '-1.57', '-1.75', '-3.77', '-5.74',
    ] * 3

    for _ in range(360):
        dset = '0123456789'
        focus = rng.choice('57')
        kind = rng.choice(['p3_0', 'p3_1', 'p3_2', 'p4', 'dec2', 'neg2'])
        if kind == 'p3_0':
            cand = f'{focus}{rng.choice(dset)}{rng.choice(dset)}'
        elif kind == 'p3_1':
            cand = f'{rng.choice("123456789")}{focus}{rng.choice(dset)}'
        elif kind == 'p3_2':
            cand = f'{rng.choice("123456789")}{rng.choice(dset)}{focus}'
        elif kind == 'p4':
            pos_i = rng.randrange(4)
            chars = [rng.choice('123456789')] + [rng.choice(dset) for _ in range(3)]
            chars[pos_i] = focus
            if chars[0] == '0':
                chars[0] = rng.choice('123456789')
            cand = ''.join(chars)
        elif kind == 'dec2':
            cand = f'{rng.choice("123456789")}{focus}.{rng.choice(dset)}{rng.choice("57")}'
        else:
            cand = f'-{rng.choice(dset)}.{focus}{rng.choice(dset)}'
        if cand not in val_math_set:
            extra_targets.append(cand)

    extra_targets = [t for t in extra_targets if t not in val_math_set]

    def _verify_synth(lbl_list: list[str], prefix: str) -> list[dict]:
        cands = []
        for idx_t, t in enumerate(lbl_list):
            seq_arr = _compose_v11_token(t, full_bank, rng)
            if seq_arr is None:
                continue
            seq_list = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in seq_arr]
            _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(seq_arr)
            cands.append({
                'id': f'{prefix}_{idx_t}_{t}',
                'label': t,
                'seq': seq_list,
                'base_off': round(base_y, 4),
                'end_dy': round(end_y, 4),
            })
        kept = []
        by_lbl: dict[str, list[dict]] = {}
        for c in cands:
            by_lbl.setdefault(c['label'], []).append(c)
        for lbl, items in by_lbl.items():
            vers = verifier.verify_batch([it['seq'] for it in items], lbl)
            for it, v in zip(items, vers):
                if v['passed'] and v['exact_case'] and v['neatness'] >= -0.25:
                    kept.append(it)
        return kept

    verified_extra = _verify_synth(extra_targets, 'v12_syn')
    val_rows = _verify_synth(val_math_labels * 2, 'v12_val')
    seen_val = set()
    val_unique = []
    for r in val_rows:
        if r['label'] not in seen_val:
            seen_val.add(r['label'])
            val_unique.append(r)

    filtered_existing = [r for r in verified_existing if r['label'] not in val_math_set]
    full_wb = prose_wb + single_digit_rows + filtered_existing + verified_extra

    cnt = Counter(ch for w in full_wb for ch in w['label'])
    n_57 = sum(1 for w in full_wb if _is_pure_number(w['label']) and ('5' in w['label'] or '7' in w['label']))
    print(f'Total word_bank_v12 entries: {len(full_wb)} (5/7 numbers: {n_57}) | val_math_v12: {len(val_unique)}')
    for ch in '0123456789.-':
        print(f'  {ch!r}: {cnt[ch]}', end=' ')
    print()

    (out_dir / 'word_bank_v12.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    (out_dir / 'val_math_v12.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in val_unique) + '\n', encoding='utf-8'
    )
    shutil.copy2(v11_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v11_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')

    _render_qa_sheet(verified_extra, out_dir / 'qa_v12_5_7_numbers.png')

    bundle_path = out_dir / 'train_bundle_v12.zip'
    models_dir = ROOT / 'models'
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    v11_ckpt = ROOT / 'restore_v11' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v12.jsonl', 'word_bank_v12.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(out_dir / 'val_math_v12.jsonl', 'val_math_v12.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        if v11_ckpt.is_file():
            zf.write(v11_ckpt, 'personal_stroke_denoiser_v11.pt')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
