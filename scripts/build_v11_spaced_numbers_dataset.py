"""Build V11 airy multi-digit numbers dataset reusing spotless V10 digits with unwarped, collision-free spacing."""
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

from backend.ocr_verifier import get_verifier, stroke_neatness_score
from backend.personal_pen import PersonalStrokePen
from scripts.build_v8_numbers_symbols_dataset import (
    _is_pure_number,
    _measure_seq,
    _render_qa_sheet,
    _rescale_seq_height,
)

ROOT = Path('.local/timothy_run')


def _compose_v11_token(tok_str: str, bank: dict[str, list[np.ndarray]], rng: random.Random) -> np.ndarray | None:
    is_num = _is_pure_number(tok_str)
    word_h = rng.uniform(5.90, 6.40)
    parts = []
    for ch in tok_str:
        cands = bank.get(ch)
        if not cands:
            return None
        raw = rng.choice(cands)
        m = _measure_seq(raw)
        if m and ch not in ('.', '-') and m['h'] > 0.5:
            is_tall = ch.isdigit() or ch.isupper() or ch in 'tbdhklyf'
            tgt_ch_h = word_h * (rng.uniform(0.96, 1.04) if is_tall else rng.uniform(0.62, 0.72))
            if is_num or abs(m['h'] - tgt_ch_h) > 0.8:
                rescaled, _, _ = _rescale_seq_height(raw.tolist(), tgt_ch_h)
                raw = np.array(rescaled, dtype=np.float32)
        parts.append((ch, raw))

    acc = np.array(parts[0][1], dtype=np.float32, copy=True)
    prev_ch = parts[0][0]
    for ch, arr in parts[1:]:
        if ch == '.' or prev_ch == '.':
            gap = rng.uniform(0.65, 0.95)
        elif prev_ch == '-':
            gap = rng.uniform(0.85, 1.20)
        elif is_num:
            gap = rng.uniform(1.05, 1.50)
        else:
            gap = rng.uniform(0.55, 0.85)

        if ch == '.':
            l_pos, _, _, lx_max, l_base, (lx_end, ly_end) = PersonalStrokePen._decode_polylines(acc)
            r_pos, (rx0, ry0), rx_min, _, r_base, _ = PersonalStrokePen._decode_polylines(arr)
            if l_pos:
                non_tiny = [st for st in l_pos if (max(p[1] for p in st) - min(p[1] for p in st)) >= 1.8] or l_pos
                true_base = statistics.median(max(p[1] for p in st) for st in non_tiny)
            else:
                true_base = l_base
            adj = np.array(arr, dtype=np.float32, copy=True)
            adj[0, 0] = (lx_max + gap) - rx_min - lx_end + rx0
            adj[0, 1] = ly_end - ry0 - ((true_base - 0.08) - r_base)
            adj[0, 2] = 1.0
            acc = np.concatenate([acc, adj], axis=0)
        else:
            acc = PersonalStrokePen._stitch_subwords(acc, arr, gap=gap)
            acc[-len(arr), 1] += rng.uniform(-0.08, 0.08)
        prev_ch = ch
    return acc


def main():
    v10_dir = ROOT / 'vector_dataset_v10'
    raw_dir = ROOT / 'vector_dataset'
    out_dir = ROOT / 'vector_dataset_v11'
    out_dir.mkdir(parents=True, exist_ok=True)

    wb_v10 = [json.loads(l) for l in (v10_dir / 'word_bank_v10.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v10_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(2026)

    prose_wb = []
    digit_bank: dict[str, list[np.ndarray]] = {d: [] for d in '0123456789'}
    sym_bank: dict[str, list[np.ndarray]] = {}
    single_digit_rows = []
    nat_num_rows = []

    for r in wb_v10:
        rid, lbl = r['id'], r['label']
        if rid.startswith('v10_dig_') and lbl in digit_bank:
            digit_bank[lbl].append(np.array(r['seq'], dtype=np.float32))
            single_digit_rows.append(r)
        elif rid.startswith('v10_syn_'):
            continue  # Re-synthesize all multi-digit tokens with airy V11 spacing
        elif _is_pure_number(lbl):
            nat_num_rows.append(r)
        elif len(lbl) == 1:
            sym_bank.setdefault(lbl, []).append(np.array(r['seq'], dtype=np.float32))
            prose_wb.append(r)
        else:
            prose_wb.append(r)

    # Re-verify real Flexcil multi-digit numbers under strict V11 spacing/collision neatness gate
    verified_nat = []
    by_lbl_nat: dict[str, list[dict]] = {}
    for r in nat_num_rows:
        by_lbl_nat.setdefault(r['label'], []).append(r)
    for lbl, items in by_lbl_nat.items():
        vers = verifier.verify_batch([it['seq'] for it in items], lbl)
        for it, v in zip(items, vers):
            if v['passed'] and v['neatness'] >= -0.30:
                verified_nat.append(it)
    print(f'Loaded V10 single digits: {len(single_digit_rows)} | V11-verified natural numbers: {len(nat_num_rows)} -> {len(verified_nat)}')

    full_bank = {**sym_bank, **digit_bank}
    full_bank['.'] = [np.array([[0.0, 0.0, 1.0], [0.22, 0.06, 0.0], [0.0, -0.22, 0.0], [-0.22, 0.0, 0.0], [0.0, 0.16, 0.0]], dtype=np.float32)]
    full_bank['-'] = [np.array([[0.0, 0.0, 1.0], [0.85, 0.03, 0.0], [0.85, -0.01, 0.0], [0.85, -0.03, 0.0]], dtype=np.float32)]

    val_math_labels = [
        '7542', '480', '2.57', '-0.459', '4.75', '1489', '9841', '2457',
        '0.245', '0.457', '0.572', '0.724', '0.992', '18.67', '219.3', '0.0387', '3.1416',
        '120', '240', '360', '540', '600', '720', '840', '960',
        '104', '208', '305', '407', '508', '609', '704', '802', '905',
        '1.48', '5.27', '7.42', '9.81', '-1.48', '-2.57', '-4.75', '-7.42',
        '24', '42', '45', '54', '57', '75', '48', '84',
    ]
    val_math_set = set(val_math_labels)

    train_targets = [
        '100', '102', '105', '108', '110', '125', '135', '140', '145', '150', '160', '175', '180', '190',
        '200', '204', '205', '207', '210', '220', '230', '245', '250', '260', '270', '275', '280', '290',
        '300', '304', '310', '320', '340', '350', '370', '380', '400', '402', '405', '410', '420', '430',
        '440', '450', '457', '460', '470', '475', '490', '500', '502', '504', '507', '510', '520', '530',
        '550', '560', '570', '580', '590', '602', '604', '605', '608', '620', '640', '650', '670', '680',
        '700', '702', '705', '710', '730', '740', '750', '752', '760', '780', '790', '800', '804', '805',
        '810', '820', '830', '850', '860', '870', '880', '890', '900', '904', '910', '920', '940', '950',
        '1024', '1245', '1475', '1580', '1742', '1840', '1945', '2048', '2145', '2348', '2480', '2547',
        '2745', '2840', '3145', '3457', '3648', '4096', '4257', '4578', '4725', '4850', '5247', '5478',
        '5742', '6248', '6457', '7245', '7452', '7840', '8245', '8457', '8742', '9245', '9457',
        '3.82', '38.2', '0.55', '5.10', '13.57', '223.6', '1.10', '0.82', '10.9', '27.3', '7.12', '0.461',
        '17.0', '228.0', '0.533', '1.07', '0.004', '6.28', '3.77', '6.70', '5.50', '6.00', '12.0', '20.0',
        '30.0', '1.602', '6.022', '8.854', '1.414', '1.732', '2.718', '4.25', '5.74', '7.25', '2.47', '5.47',
        '7.54', '0.25', '0.45', '0.57', '0.75', '0.48', '0.84', '0.85', '0.42', '0.54', '0.74', '12.45',
        '24.75', '45.80', '57.42', '74.25', '84.50', '-0.533', '-1.07', '-3.82', '-2.45', '-5.27', '-4.59',
        '-0.45', '-0.75', '-0.84', '-12.4', '-24.5', '-48.0',
        '20', '21', '22', '25', '27', '28', '40', '47', '50', '52', '55', '58', '70', '72', '74', '78', '80', '90',
    ] * 4

    for _ in range(520):
        dset = '0123456789'
        kind = rng.choice(['int3', 'int3', 'int4', 'int4', 'dec1', 'dec2', 'dec3', 'neg2', 'neg3'])
        if kind == 'int3':
            cand = f'{rng.choice("123456789")}{rng.choice(dset)}{rng.choice(dset)}'
        elif kind == 'int4':
            cand = f'{rng.choice("123456789")}{rng.choice(dset)}{rng.choice(dset)}{rng.choice(dset)}'
        elif kind == 'dec1':
            cand = f'{rng.choice(dset)}.{rng.choice(dset)}'
        elif kind == 'dec2':
            cand = f'{rng.choice("123456789")}{rng.choice(dset)}.{rng.choice(dset)}{rng.choice(dset)}'
        elif kind == 'dec3':
            cand = f'0.{rng.choice(dset)}{rng.choice(dset)}{rng.choice(dset)}'
        elif kind == 'neg2':
            cand = f'-{rng.choice(dset)}.{rng.choice(dset)}{rng.choice(dset)}'
        else:
            cand = f'-0.{rng.choice(dset)}{rng.choice(dset)}{rng.choice(dset)}'
        if cand not in val_math_set:
            train_targets.append(cand)

    math_tokens = [
        'R1', 'R2', 'R3', 'R4', 'E1', 'E2', 'i1', 'i2', 'i3', 'x1', 'x2', 'x4', 'x7', 'x9',
        'V2', 'V4', 'y1', 'n1', 'a1', 't1', 'Q1', 'Q3', '4x', '5x', '7x', '8x', '9x', '10x',
        'wd1', 'wd2', 'w0', 'VA', 'mA', 'uF', 'kV', 'Mohm', 'RL', 'RC', 'RLC', 'LC', 'UB', 'ln', 'rad',
    ] * 3
    train_targets.extend([t for t in math_tokens if t not in val_math_set])
    train_targets = [t for t in train_targets if t not in val_math_set]

    def _verify_synth_list(lbl_list: list[str], prefix: str) -> list[dict]:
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
                if v['passed'] and v['exact_case'] and v['neatness'] >= -0.30:
                    kept.append(it)
        return kept

    verified_synth = _verify_synth_list(train_targets, 'v11_syn')
    val_math_rows = _verify_synth_list(val_math_labels * 2, 'v11_val')
    seen_val_lbl = set()
    val_math_unique = []
    for r in val_math_rows:
        if r['label'] not in seen_val_lbl:
            seen_val_lbl.add(r['label'])
            val_math_unique.append(r)

    filtered_nat = [r for r in verified_nat if r['label'] not in val_math_set]
    full_wb = prose_wb + filtered_nat + single_digit_rows + verified_synth

    cnt = Counter(ch for w in full_wb for ch in w['label'])
    multi_cnt = sum(1 for w in full_wb if _is_pure_number(w['label']) and len(w['label']) >= 3)
    print(f'Total word_bank_v11 entries: {len(full_wb)} (multi-digit >=3: {multi_cnt}) | val_math_v11 entries: {len(val_math_unique)}')
    for ch in '0123456789.-':
        print(f'  {ch!r}: {cnt[ch]}', end=' ')
    print()

    (out_dir / 'word_bank_v11.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    (out_dir / 'val_math_v11.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in val_math_unique) + '\n', encoding='utf-8'
    )
    shutil.copy2(v10_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v10_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')

    _render_qa_sheet(verified_synth, out_dir / 'qa_v11_spaced_numbers.png')

    bundle_path = out_dir / 'train_bundle_v11.zip'
    models_dir = ROOT / 'models'
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    v10_ckpt = ROOT / 'restore_v10' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v11.jsonl', 'word_bank_v11.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(out_dir / 'val_math_v11.jsonl', 'val_math_v11.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        if v10_ckpt.is_file():
            zf.write(v10_ckpt, 'personal_stroke_denoiser_v10.pt')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
