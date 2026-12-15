"""Build V6 rich dataset by harvesting PARSeq-verified words & rare capitals (M/F/H/A/K/I/q) across all 699 bands."""
import json
import re
import shutil
import statistics
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import get_verifier, render_strokes_for_ocr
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

ALLOWED = set(CHARS)
RARE_CHARS = set('MFHAKIq')


def _extract_candidate_tokens(label: str) -> list[str]:
    out = []
    for raw in re.split(r'[\s/]+', label):
        tok = raw.strip('()[]{}')
        if tok and all(c in ALLOWED for c in tok):
            out.append(tok)
    return out


def _render_rare_qa(rows: list[dict], out_path: Path, limit: int = 36):
    sample = [r for r in rows if any(c in RARE_CHARS for c in r['label'])][-limit:]
    cols = 3
    col_w = 420
    row_h = 64
    n_rows = max(1, (len(sample) + cols - 1) // cols)
    img = Image.new('RGB', (cols * col_w, 32 + n_rows * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((12, 8), f'V6 Harvested Rare-Char Words QA ({len(sample)} shown)', fill=(20, 60, 140))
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
    v5_dir = Path('.local/timothy_run/vector_dataset_v5')
    raw_dir = Path('.local/timothy_run/vector_dataset')
    out_dir = Path('.local/timothy_run/vector_dataset_v6')
    out_dir.mkdir(parents=True, exist_ok=True)

    base_wb = [json.loads(l) for l in (v5_dir / 'word_bank_clean.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v5_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    before_cnt = Counter(ch for w in base_wb for ch in w['label'])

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

    # Build candidate stroke clusters across gap thresholds (3.0, 4.2, 5.5) for all 699 bands
    seen_existing = {(w.get('id', ''), w['label']) for w in base_wb}
    cands = []
    for bid, pdf, lbl, strokes in parsed:
        toks = set(_extract_candidate_tokens(lbl))
        if not toks:
            continue
        sc = scale_by_pdf.get(pdf, 4.2 / med_h_global)
        seen_spans = set()
        for gap_th in (3.0, 4.2, 5.5):
            for cl in cluster_strokes_by_gap(strokes, gap_thresh=gap_th):
                if not cl:
                    continue
                cl_pts = [x['pts'] for x in cl]
                sig = (len(cl_pts), round(cl[0]['minx'], 2), round(cl[-1]['maxx'], 2))
                if sig in seen_spans:
                    continue
                seen_spans.add(sig)
                seq, base_off, end_dy, _ = encode_luhman_sequence(cl_pts, sc, level=False)
                if len(seq) < 6:
                    continue
                cands.append({
                    'bid': bid,
                    'toks': toks,
                    'seq': seq,
                    'base_off': base_off,
                    'end_dy': end_dy,
                })

    print(f'Scanning {len(cands)} candidate clusters across all bands with PARSeq...')
    verifier = get_verifier()
    inner = getattr(verifier.model, 'model', None)
    if inner is not None and hasattr(inner, 'decode_ar'):
        inner.decode_ar = True
        inner.refine_iters = 1

    import numpy as np
    import torch

    harvested = []
    seen_pairs = set(seen_existing)
    for i in range(0, len(cands), 64):
        chunk = cands[i:i + 64]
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
            pred_s = pred.strip()
            c_list = conf_t.tolist()
            mc = sum(c_list) / len(c_list) if c_list else 0.0
            minc = min(c_list) if c_list else 0.0
            cand = chunk[j]
            if pred_s in cand['toks'] and mc >= 0.85 and minc >= 0.65:
                key = (cand['bid'], pred_s)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    harvested.append({
                        'id': f"{cand['bid']}_{pred_s}",
                        'label': pred_s,
                        'seq': cand['seq'],
                        'base_off': cand['base_off'],
                        'end_dy': cand['end_dy'],
                    })

    full_wb = base_wb + harvested
    after_cnt = Counter(ch for w in full_wb for ch in w['label'])
    print(f'Harvested {len(harvested)} new PARSeq-verified words (total word_bank_v6={len(full_wb)})')
    for ch in 'MFHAKIqgpy':
        print(f'  {ch!r}: before={before_cnt[ch]:3d} -> after={after_cnt[ch]:3d}')

    (out_dir / 'word_bank_v6.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    shutil.copy2(v5_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v5_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')
    _render_rare_qa(harvested, out_dir / 'qa_v6_rare_chars.png', limit=36)

    bundle_path = out_dir / 'train_bundle_v6.zip'
    models_dir = Path('.local/timothy_run/models')
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v6.jsonl', 'word_bank_v6.jsonl')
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
