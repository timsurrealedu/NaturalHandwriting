"""Build V5 PARSeq-purified dataset and Colab training bundle."""
import json
import random
import shutil
import statistics
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import get_verifier, render_strokes_for_ocr
from scripts.build_vector_training_data import (
    align_tokens_to_strokes,
    decode_luhman_sequence,
    encode_luhman_sequence,
    is_clean_line,
    load_known_labels,
    best_known_match,
    normalize_text,
    strip_leading_artifacts,
)

ALLOWED = set(CHARS)
AMBIGUOUS_CASE = frozenset('cosuvwxzpk')


def _passes_clean_filter(pred: str, label: str, mean_conf: float) -> bool:
    p = (pred or '').strip()
    t = (label or '').strip()
    if not p or not t or (' ' not in t and ' ' in p):
        return False
    if p == t:
        return mean_conf >= 0.78
    if len(p) == len(t) and p.lower() == t.lower():
        for pc, tc in zip(p, t):
            if pc != tc and (not tc.isalpha() or tc.lower() not in AMBIGUOUS_CASE):
                return False
        return mean_conf >= 0.85
    return False


def _render_qa_grid(rows: list[dict], out_path: Path, count: int = 30):
    rng = random.Random(42)
    sample = rng.sample(rows, min(count, len(rows)))
    cols = 3
    col_w = 420
    row_h = 64
    n_rows = (len(sample) + cols - 1) // cols
    img = Image.new('RGB', (cols * col_w, 32 + n_rows * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((12, 8), f'V5 PARSeq-Purified Word Bank QA ({len(sample)} random of {len(rows)})', fill=(20, 60, 140))
    for idx, r in enumerate(sample):
        c, rr = idx % cols, idx // cols
        x0 = c * col_w + 10
        y0 = 32 + rr * row_h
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
    v3_dir = Path('.local/timothy_run/vector_dataset_v3')
    raw_dir = Path('.local/timothy_run/vector_dataset')
    out_dir = Path('.local/timothy_run/vector_dataset_v5')
    out_dir.mkdir(parents=True, exist_ok=True)

    wb = [json.loads(l) for l in (v3_dir / 'word_bank.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v3_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    vl = [json.loads(l) for l in (v3_dir / 'val_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    clean_wb = []
    for i in range(0, len(wb), 64):
        chunk = wb[i:i + 64]
        imgs = [render_strokes_for_ocr(w['seq']) for w in chunk]
        valid = [(j, im) for j, im in enumerate(imgs) if im is not None]
        if not valid:
            continue
        import numpy as np, torch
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
            w = chunk[j]
            if _passes_clean_filter(pred, w['label'], mc):
                clean_wb.append(w)

    print(f'word_bank.jsonl: kept {len(clean_wb)}/{len(wb)} PARSeq-verified clean words')

    # Scan raw_bands for clean isolated 1-2 char math/letter samples (x, y, 0-9, R, L, H, J, M, K, A, I)
    target_short = set('xy0123456789RLHJMKA I') - {' '}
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
        if all(c in ALLOWED for c in lbl) and is_clean_line(strokes, lbl):
            ys = sorted(p[1] for st in strokes for p in st)
            if len(ys) >= 20:
                ch = ys[int(0.90 * len(ys))] - ys[int(0.10 * len(ys))]
                if ch > 2.0:
                    heights_by_pdf.setdefault(pdf, []).append(ch)
    med_h_global = statistics.median(h for hs in heights_by_pdf.values() for h in hs)
    scale_by_pdf = {pdf: 4.2 / statistics.median(hs) for pdf, hs in heights_by_pdf.items()}

    short_cands = []
    for bid, pdf, lbl, strokes in parsed:
        aligned = align_tokens_to_strokes(strokes, lbl)
        if not aligned:
            continue
        sc = scale_by_pdf.get(pdf, 4.2 / med_h_global)
        for grp, tok in aligned:
            if 1 <= len(tok) <= 2 and all(c in ALLOWED for c in tok) and any(c in target_short for c in tok):
                seq, base_off, end_dy, _ = encode_luhman_sequence(grp, sc, level=False)
                if len(seq) >= 6:
                    short_cands.append({'id': f'{bid}_{tok}', 'label': tok, 'seq': seq, 'base_off': base_off, 'end_dy': end_dy})

    added_short = 0
    if short_cands:
        import numpy as np, torch
        for i in range(0, len(short_cands), 64):
            chunk = short_cands[i:i + 64]
            imgs = [render_strokes_for_ocr(w['seq']) for w in chunk]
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
                w = chunk[j]
                if pred.strip() == w['label'] and mc >= 0.85:
                    clean_wb.append(w)
                    added_short += 1
    print(f'Added {added_short} PARSeq-verified 1-2 char math/letter samples (total word_bank_clean={len(clean_wb)})')

    (out_dir / 'word_bank_clean.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in clean_wb) + '\n', encoding='utf-8'
    )
    shutil.copy2(v3_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v3_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')
    _render_qa_grid(clean_wb, out_dir / 'qa_v5_clean_words.png', count=30)

    # Build train_bundle_v5.zip
    bundle_path = out_dir / 'train_bundle_v5.zip'
    models_dir = Path('.local/timothy_run/models')
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_clean.jsonl', 'word_bank_clean.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB) with {len(img_files)} line images')


if __name__ == '__main__':
    main()
