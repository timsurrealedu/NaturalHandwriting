"""Build V7 dataset boosting PARSeq-verified numbers (0-9, decimals, negatives) and w/W words."""
import json
import random
import shutil
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import get_verifier, render_strokes_for_ocr
from backend.personal_pen import PersonalStrokePen
from scripts.build_vector_training_data import (
    best_known_match,
    cluster_strokes_by_gap,
    decode_luhman_sequence,
    encode_luhman_sequence,
    is_clean_line,
    load_known_labels,
    normalize_text,
    strip_leading_artifacts,
)


def _extract_single_digits_and_dots(raw_dir: Path, wb_v6: list[dict]) -> dict[str, list[np.ndarray]]:
    bank: dict[str, list[np.ndarray]] = {str(d): [] for d in range(10)}
    bank['.'] = []
    bank['-'] = []

    for w in wb_v6:
        lbl = w['label']
        if lbl in bank:
            bank[lbl].append(np.array(w['seq'], dtype=np.float32))

    # Harvest extra verified single digits from raw_bands.jsonl
    known_labels = load_known_labels()
    trans_map = {
        r['id']: r['label']
        for r in map(json.loads, (raw_dir / 'transcriptions.jsonl').read_text(encoding='utf-8').splitlines())
    }
    raw_rows = [json.loads(l) for l in (raw_dir / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines()]
    heights_by_pdf = {}
    parsed = []
    for r in raw_rows:
        bid, pdf = r['id'], r['pdf']
        raw_lbl = normalize_text(trans_map.get(bid, 'SKIP'))
        if not raw_lbl or raw_lbl == 'SKIP':
            continue
        if pdf in ('Tugas Rangkuman.pdf', 'Untitled note (1).pdf', 'Untitled note (12).pdf'):
            raw_lbl = best_known_match(raw_lbl, known_labels)
        strokes, lbl = strip_leading_artifacts(r['strokes'], raw_lbl)
        if not lbl or len(strokes) < 2:
            continue
        parsed.append((bid, pdf, lbl, strokes))
        if all(c in set(CHARS) for c in lbl) and is_clean_line(strokes, lbl):
            ys = sorted(p[1] for st in strokes for p in st)
            if len(ys) >= 20:
                ch = ys[int(0.90 * len(ys))] - ys[int(0.10 * len(ys))]
                if ch > 2.0:
                    heights_by_pdf.setdefault(pdf, []).append(ch)
    med_h_global = statistics.median(h for hs in heights_by_pdf.values() for h in hs)
    scale_by_pdf = {pdf: 4.2 / statistics.median(hs) for pdf, hs in heights_by_pdf.items()}

    digit_cands = []
    for bid, pdf, lbl, strokes in parsed:
        sc = scale_by_pdf.get(pdf, 4.2 / med_h_global)
        for cl in cluster_strokes_by_gap(strokes, gap_thresh=2.8):
            if not cl or len(cl) > 3:
                continue
            cl_pts = [x['pts'] for x in cl]
            seq, _, _, _ = encode_luhman_sequence(cl_pts, sc, level=False)
            if 5 <= len(seq) <= 45:
                digit_cands.append(np.array(seq, dtype=np.float32))

    verifier = get_verifier()
    for i in range(0, len(digit_cands), 64):
        chunk = digit_cands[i:i + 64]
        imgs = [render_strokes_for_ocr(s) for s in chunk]
        valid = [(j, im) for j, im in enumerate(imgs) if im is not None]
        if not valid:
            continue
        tensors = []
        for _, im in valid:
            im_r = im.convert('RGB').resize((128, 32), Image.Resampling.BICUBIC)
            t = torch.from_numpy(np.array(im_r, dtype=np.float32)).permute(2, 0, 1) / 255.0
            tensors.append((t - 0.5) * 2.0)
        with torch.inference_mode():
            probs = verifier.model(torch.stack(tensors, 0)).softmax(-1)
            preds, confs = verifier.model.tokenizer.decode(probs)
        for (j, _), pred, conf_t in zip(valid, preds, confs):
            ps = pred.strip()
            mc = float(conf_t.mean()) if len(conf_t) else 0.0
            if ps in bank and ps.isdigit() and mc >= 0.85 and len(bank[ps]) < 24:
                bank[ps].append(chunk[j])

    # Synthesize clean '.' and '-' primitives if sparse
    if not bank['.']:
        bank['.'].append(np.array([[0.0, 0.0, 1.0], [0.18, 0.05, 0.0], [0.0, -0.18, 0.0], [-0.18, 0.0, 0.0], [0.0, 0.13, 0.0]], dtype=np.float32))
    if not bank['-']:
        bank['-'].append(np.array([[0.0, 0.0, 1.0], [0.8, 0.02, 0.0], [0.8, 0.0, 0.0], [0.8, -0.02, 0.0]], dtype=np.float32))
    return bank


def _compose_number(num_str: str, bank: dict[str, list[np.ndarray]], rng: random.Random) -> np.ndarray | None:
    parts = []
    for ch in num_str:
        cands = bank.get(ch)
        if not cands:
            return None
        parts.append((ch, rng.choice(cands)))
    acc = parts[0][1]
    prev_ch = parts[0][0]
    for ch, arr in parts[1:]:
        if ch == '.' or prev_ch == '.':
            gap = rng.uniform(0.38, 0.58)
        elif prev_ch == '-':
            gap = rng.uniform(0.50, 0.72)
        else:
            gap = rng.uniform(0.55, 0.85)
        if ch == '.':
            # Place dot at left's baseline
            _, _, _, lx_max, l_base, (lx_end, ly_end) = PersonalStrokePen._decode_polylines(acc)
            _, (rx0, ry0), rx_min, _, _, _ = PersonalStrokePen._decode_polylines(arr)
            adj = np.array(arr, dtype=np.float32, copy=True)
            adj[0, 0] = (lx_max + gap) - rx_min - lx_end + rx0
            adj[0, 1] = ly_end - ry0 - 0.1
            adj[0, 2] = 1.0
            acc = np.concatenate([acc, adj], axis=0)
        else:
            acc = PersonalStrokePen._stitch_subwords(acc, arr, gap=gap)
        prev_ch = ch
    return acc


def _render_qa(rows: list[dict], out_path: Path, count: int = 30):
    rng = random.Random(7)
    nums = [r for r in rows if any(c.isdigit() for c in r['label'])]
    ws = [r for r in rows if 'w' in r['label'].lower()]
    sample = rng.sample(nums, min(18, len(nums))) + rng.sample(ws, min(12, len(ws)))
    cols, col_w, row_h = 3, 420, 64
    n_rows = max(1, (len(sample) + cols - 1) // cols)
    img = Image.new('RGB', (cols * col_w, 32 + n_rows * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((12, 8), f'V7 Numbers & w/W QA ({len(sample)} samples)', fill=(20, 60, 140))
    for idx, r in enumerate(sample):
        c, rr = idx % cols, idx // cols
        x0, y0 = c * col_w + 10, 32 + rr * row_h
        draw.rectangle([x0, y0, x0 + col_w - 16, y0 + row_h - 6], outline=(225, 225, 225))
        draw.text((x0 + 6, y0 + 4), repr(r['label']), fill=(20, 110, 40))
        paths = decode_luhman_sequence(r['seq'])
        pts = [p for st in paths for p in st]
        if pts:
            minx, miny = min(p[0] for p in pts), min(p[1] for p in pts)
            maxx, maxy = max(p[0] for p in pts), max(p[1] for p in pts)
            sc = min(26.0 / max(maxy - miny, 0.5), (col_w - 40) / max(maxx - minx, 0.5))
            for st in paths:
                dpts = [((p[0] - minx) * sc + x0 + 8, (p[1] - miny) * sc + y0 + 24) for p in st]
                if len(dpts) >= 2:
                    draw.line(dpts, fill=(18, 24, 38), width=2)
    img.save(out_path)


def main():
    v6_dir = Path('.local/timothy_run/vector_dataset_v6')
    raw_dir = Path('.local/timothy_run/vector_dataset')
    out_dir = Path('.local/timothy_run/vector_dataset_v7')
    out_dir.mkdir(parents=True, exist_ok=True)

    wb_v6 = [json.loads(l) for l in (v6_dir / 'word_bank_v6.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v6_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    bank = _extract_single_digits_and_dots(raw_dir, wb_v6)
    print('Single digit/symbol bank counts:', {k: len(v) for k, v in bank.items()})

    rng = random.Random(42)
    targets = [
        '0.533', '-0.533', '1.07', '-1.07', '0.004', '-6.28', '6.28', '3.77', '-3.77', '1.26', '-1.26',
        '60', '30', '80', '20', '12', '24', '45', '75', '97', '107', '533',
    ] * 4
    for _ in range(180):
        kind = rng.choice(['int2', 'dec1', 'dec2', 'dec3', 'neg_dec2', 'neg_dec3'])
        if kind == 'int2':
            targets.append(f'{rng.randint(10, 99)}')
        elif kind == 'dec1':
            targets.append(f'{rng.randint(0, 9)}.{rng.randint(0, 9)}')
        elif kind == 'dec2':
            targets.append(f'{rng.randint(0, 9)}.{rng.randint(10, 99)}')
        elif kind == 'dec3':
            targets.append(f'0.{rng.randint(100, 999)}')
        elif kind == 'neg_dec2':
            targets.append(f'-{rng.randint(0, 9)}.{rng.randint(10, 99)}')
        else:
            targets.append(f'-0.{rng.randint(100, 999)}')

    synth_cands = []
    for idx_t, t in enumerate(targets):
        seq_arr = _compose_number(t, bank, rng)
        if seq_arr is None:
            continue
        seq_list = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in seq_arr]
        _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(seq_arr)
        synth_cands.append({
            'id': f'v7_num_{idx_t}_{t}',
            'label': t,
            'seq': seq_list,
            'base_off': round(base_y, 4),
            'end_dy': round(end_y, 4),
        })

    verifier = get_verifier()
    verified_nums = []
    for i in range(0, len(synth_cands), 64):
        chunk = synth_cands[i:i + 64]
        imgs = [render_strokes_for_ocr(c['seq']) for c in chunk]
        valid = [(j, im) for j, im in enumerate(imgs) if im is not None]
        if not valid:
            continue
        tensors = []
        for _, im in valid:
            im_r = im.convert('RGB').resize((128, 32), Image.Resampling.BICUBIC)
            t = torch.from_numpy(np.array(im_r, dtype=np.float32)).permute(2, 0, 1) / 255.0
            tensors.append((t - 0.5) * 2.0)
        with torch.inference_mode():
            probs = verifier.model(torch.stack(tensors, 0)).softmax(-1)
            preds, confs = verifier.model.tokenizer.decode(probs)
        for (j, _), pred, conf_t in zip(valid, preds, confs):
            c_list = conf_t.tolist()
            mc = sum(c_list) / len(c_list) if c_list else 0.0
            minc = min(c_list) if c_list else 0.0
            if pred.strip() == chunk[j]['label'] and mc >= 0.85 and minc >= 0.65:
                verified_nums.append(chunk[j])

    print(f'Synthesized {len(synth_cands)} numbers -> {len(verified_nums)} PARSeq-verified clean numbers')
    full_wb = wb_v6 + verified_nums
    cnt = Counter(ch for w in full_wb for ch in w['label'])
    for ch in 'wW0123456789.-':
        print(f'  {ch!r}: {cnt[ch]}')

    (out_dir / 'word_bank_v7.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    shutil.copy2(v6_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v6_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')
    _render_qa(full_wb, out_dir / 'qa_v7_numbers_w.png')

    bundle_path = out_dir / 'train_bundle_v7.zip'
    models_dir = Path('.local/timothy_run/models')
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v7.jsonl', 'word_bank_v7.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
