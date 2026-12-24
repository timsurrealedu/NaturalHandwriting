"""Build V17 dataset: math variables, signed/decimal axis numbers, and table/math vocabulary."""
import hashlib
import json
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.neural import CHARS
from backend.ocr_verifier import get_verifier, match_target, render_strokes_for_ocr, stroke_neatness_score
from scripts.build_v11_spaced_numbers_dataset import _compose_v11_token
from scripts.build_v14_HEXi_dataset import _make_record, _polylines_to_seq_with_base, _word_baseline_and_xh
from scripts.build_v15_consistent_words_dataset import _soft_norm_word_xh, _stitch_v15_word
from scripts.build_vector_training_data import decode_luhman_sequence
from scripts.extract_flexcil_strokes import extract_bands_from_page, parse_pdf_vector_pages

ROOT = Path('.local/timothy_run')

V17_VARS = [
    'x', 'y', 'z', 'a', 'b', 'c', 'n', 'i', 'k', 't', 'p', 'q', 'r', 'f',
    'S', 'P', 'Q', 'X', 'Y', 'R', 'D', 'E', 'M', 'N', 'L', 'C', 'V',
    'sin', 'cos', 'tan', 'log', 'ln', 'lim', 'exp', 'dx', 'dt', 'fx',
    'Q1', 'Q2', 'Q3', 'x1', 'x2',
]

V17_NUMS = [
    '-6.28', '6.28', '-3.14', '3.14', '-0.6', '0.6', '-50', '-30', '-20', '-10',
    '-5', '-2', '-1', '0.05', '0.10', '0.25', '0.35', '0.0833', '0.3679',
    '39.6', '46.9', '13200', '2500', '100', '0.0036',
]

V17_TBL_WORDS = [
    'MFA', 'PDF', 'CDF', 'IQR', 'CV', 'SD', 'CIA',
    'Exposure', 'Integrity', 'Confidentiality', 'Availability', 'Mitigation',
    'Frequency', 'Midpoint', 'Variance', 'Median', 'Mean', 'Range',
    'Normal', 'Uniform', 'Binomial', 'Poisson', 'Linear',
    'Area', 'Volume', 'Radius', 'Angle', 'Table', 'Graph', 'Total',
]


def _band_sig(strokes):
    pts = [(round(p[0], 1), round(p[1], 1)) for st in strokes for p in st[:3]]
    return hashlib.sha1(json.dumps(pts).encode()).hexdigest()[:16]


def main():
    rng = random.Random(202617)
    out_dir = ROOT / 'vector_dataset_v17'
    out_dir.mkdir(parents=True, exist_ok=True)

    v15_rows = [json.loads(l) for l in (ROOT / 'vector_dataset_v15' / 'word_bank_v15.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    v16_rows = [json.loads(l) for l in (ROOT / 'vector_dataset_v16' / 'word_bank_v16.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    v16_cb = [r for r in v16_rows if r['id'].startswith('v16_cb_')]

    # Check unique bands in Basic Stats Final.pdf (deduped against raw_bands.jsonl)
    raw_bands = [json.loads(l) for l in (ROOT / 'vector_dataset' / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    seen_sigs = {_band_sig(r['strokes']) for r in raw_bands}
    pdf_path = Path('Basic Stats Final.pdf')
    unique_final_bands = 0
    if pdf_path.is_file():
        for pg in parse_pdf_vector_pages(pdf_path):
            for b in extract_bands_from_page(pg):
                sts = [x['pts'] for x in b]
                if _band_sig(sts) not in seen_sigs:
                    seen_sigs.add(_band_sig(sts))
                    unique_final_bands += 1
    print(f'Inherited v15={len(v15_rows)}, v16_cb={len(v16_cb)}, unique Basic Stats Final bands={unique_final_bands}')

    # Build glyph pool from v15 single-character entries
    glyph_pool = defaultdict(list)
    for r in v15_rows:
        if len(r['label']) == 1:
            glyph_pool[r['label']].append(r)

    # Also collect minus & dot from profile symbols or simple polylines if missing
    if '-' not in glyph_pool:
        arr_m, _, _ = _polylines_to_seq_with_base([[(0.0, 4.2), (4.6, 4.2)]], 7.2, 4.5)
        glyph_pool['-'].append(_make_record('syn_minus', '-', arr_m))
    if '.' not in glyph_pool:
        arr_d, _, _ = _polylines_to_seq_with_base([[(0.0, 6.8), (0.7, 7.2), (0.1, 7.4)]], 7.2, 4.5)
        glyph_pool['.'].append(_make_record('syn_dot', '.', arr_d))

    num_pool = {k: [np.array(r['seq'], dtype=np.float32) for r in v] for k, v in glyph_pool.items()}
    verifier = get_verifier()
    new_train = []
    new_val = []

    def _compose_and_verify(lbl: str, idx_seed: int, is_num: bool = False):
        if is_num:
            if lbl.startswith('-'):
                sub_arr = _compose_v11_token(lbl[1:], num_pool, rng)
                if sub_arr is None:
                    return None
                m_row = rng.choice(glyph_pool['-'])
                m_arr = np.array(m_row['seq'], dtype=np.float32)
                s_arr = np.array(sub_arr, dtype=np.float32, copy=True)
                _, _, _, _, sub_base, _ = __import__('backend.personal_pen', fromlist=['PersonalStrokePen']).PersonalStrokePen._decode_polylines(s_arr)
                s_arr[0, 0] = 1.6
                s_arr[0, 1] = -(sub_base - float(m_row.get('base_off', 0.0)) - float(m_row.get('end_dy', 0.0)))
                s_arr[0, 2] = 1.0
                arr = np.concatenate([m_arr, s_arr], axis=0)
            else:
                arr = _compose_v11_token(lbl, num_pool, rng)
                if arr is None:
                    return None
        else:
            if any(c not in glyph_pool for c in lbl):
                return None
            parts = []
            for ch in lbl:
                row = rng.choice(glyph_pool[ch])
                parts.append((ch, (np.array(row['seq'], dtype=np.float32), float(row.get('base_off', 0.0)), float(row.get('end_dy', 0.0)))))
            stitched = _stitch_v15_word(parts, rng)
            if stitched is None:
                return None
            arr = _soft_norm_word_xh(stitched, lbl, rng)
            if arr is None:
                return None

        neat = stroke_neatness_score(arr, lbl)
        if neat < -0.35:
            return None
        if len(lbl) >= 2:
            res = verifier.verify_batch([arr], lbl)[0]
            if not res.get('passed'):
                return None
        return _make_record(f'v17_{idx_seed}', lbl, arr)

    # 1. Single-letter & short math variables/functions
    cnt_var = 0
    for word in V17_VARS:
        if len(word) == 1 and word in glyph_pool:
            cands = glyph_pool[word]
            rng.shuffle(cands)
            for k, r in enumerate(cands[:8]):
                rec = {**r, 'id': f'v17_var_{cnt_var:04d}'}
                if k == 0 and len(new_val) < 16:
                    new_val.append(rec)
                else:
                    new_train.append(rec)
                cnt_var += 1
        else:
            made = 0
            for attempt in range(28):
                if made >= 5:
                    break
                rec = _compose_and_verify(word, cnt_var, is_num=False)
                if rec is not None:
                    rec['id'] = f'v17_var_{cnt_var:04d}'
                    if made == 0 and len(new_val) < 20:
                        new_val.append(rec)
                    else:
                        new_train.append(rec)
                    cnt_var += 1
                    made += 1

    # 2. Signed & decimal axis/table numbers
    cnt_num = 0
    for num_str in V17_NUMS:
        made = 0
        for attempt in range(30):
            if made >= 6:
                break
            rec = _compose_and_verify(num_str, cnt_num, is_num=True)
            if rec is not None:
                rec['id'] = f'v17_num_{cnt_num:04d}'
                if made == 0 and len(new_val) < 34:
                    new_val.append(rec)
                else:
                    new_train.append(rec)
                cnt_num += 1
                made += 1

    # 3. Table & math vocabulary + uppercase acronyms
    cnt_tbl = 0
    for word in V17_TBL_WORDS:
        made = 0
        for attempt in range(32):
            if made >= 6:
                break
            rec = _compose_and_verify(word, cnt_tbl, is_num=False)
            if rec is not None:
                rec['id'] = f'v17_tbl_{cnt_tbl:04d}'
                if made == 0 and len(new_val) < 48:
                    new_val.append(rec)
                else:
                    new_train.append(rec)
                cnt_tbl += 1
                made += 1

    all_train = v15_rows + v16_cb + new_train
    wb_path = out_dir / 'word_bank_v17.jsonl'
    wb_path.write_text('\n'.join(json.dumps(r) for r in all_train) + '\n', encoding='utf-8')
    val_path = out_dir / 'val_v17_math_vars.jsonl'
    val_path.write_text('\n'.join(json.dumps(r) for r in new_val) + '\n', encoding='utf-8')

    # Copy train_lines and existing val splits
    for fname in ('train_lines.jsonl', 'val_v16_crossbars.jsonl', 'val_v15_words.jsonl', 'val_v14_HEXi.jsonl', 'val_words_v13.jsonl', 'val_math_v12.jsonl'):
        src = ROOT / 'vector_dataset_v16' / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    bundle = Path('/tmp/train_bundle_v17.zip')
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write('backend/neural.py', 'neural.py')
        zf.write(ROOT / 'restore_v15' / 'personal_stroke_denoiser.pt', 'personal_stroke_denoiser_v15.pt')
        for p in sorted(out_dir.glob('*.jsonl')):
            zf.write(p, p.name)

    print(f'V17 dataset built: train={len(all_train)} (new: var={cnt_var}, num={cnt_num}, tbl={cnt_tbl}), val_v17={len(new_val)}')
    print(f'Bundle -> {bundle} ({bundle.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
