"""Build V10 purified math & numbers dataset with strict 0-9 structural gates, medoid pruning, and zero legacy V7/V8 synthetic leaks."""
import hashlib
import json
import math
import random
import shutil
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from backend.neural import CHARS
from backend.ocr_verifier import (
    _digit_component_slant,
    get_verifier,
    render_digit_in_context,
    stroke_neatness_score,
)
from backend.personal_pen import PersonalStrokePen
from scripts.build_v8_numbers_symbols_dataset import (
    _is_pure_number,
    _measure_seq,
    _passes_glyph_geometry,
    _render_qa_sheet,
    _rescale_seq_height,
)
from scripts.build_v9_math_numbers_dataset import (
    _compose_v9_token,
    _has_enclosing_circle,
    _soft_deskew_digit,
)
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

ROOT = Path('.local/timothy_run')


def _passes_v10_digit_geometry(ch: str, seq, allow_1stroke_7: bool = False) -> bool:
    """Strict per-digit structural and slant geometry check for V10."""
    m = _measure_seq(seq)
    if not m or m['h'] < 1.2:
        return False
    pos = m['pos']
    if _has_enclosing_circle(pos):
        return False
    w, h = m['w'], m['h']
    minx, maxx, miny, maxy = m['minx'], m['maxx'], m['miny'], m['maxy']
    aspect = w / h
    pts = [p for st in pos for p in st]
    slant = _digit_component_slant(pos)

    if ch == '0':
        if len(pos) != 1 or not (0.32 <= aspect <= 0.78) or abs(slant) > 0.18:
            return False
        st0 = pos[0]
        return math.hypot(st0[0][0] - st0[-1][0], st0[0][1] - st0[-1][1]) <= 0.35 * h

    if ch == '1':
        if len(pos) != 1 or not (0.015 <= aspect <= 0.32) or abs(slant) > 0.14:
            return False
        bot_pts = [p[0] for p in pts if p[1] >= maxy - 0.30 * h]
        if bot_pts and (max(bot_pts) - min(bot_pts)) > 0.30 * h:
            return False
        mid_pts = [p[0] for p in pts if miny + 0.25 * h <= p[1] <= maxy - 0.25 * h]
        if mid_pts and (max(mid_pts) - min(mid_pts)) > 0.26 * h:
            return False
        main_span = max(p[1] for p in pos[0]) - min(p[1] for p in pos[0])
        return main_span >= 0.85 * h

    if ch == '2':
        if len(pos) != 1 or not (0.36 <= aspect <= 0.85) or abs(slant) > 0.18:
            return False
        st0 = pos[0]
        x0, y0 = st0[0]
        xe, ye = st0[-1]
        if y0 > miny + 0.38 * h:
            return False
        if ye < maxy - 0.25 * h or xe < minx + 0.50 * w:
            return False
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.20 * h]
        if not bot_xs or (max(bot_xs) - min(bot_xs)) < 0.50 * w:
            return False
        mid_xs = [p[0] for p in pts if miny + 0.25 * h <= p[1] <= miny + 0.55 * h]
        if not mid_xs or statistics.mean(mid_xs) < minx + 0.48 * w:
            return False
        return True

    if ch == '3':
        return (1 <= len(pos) <= 2) and (0.28 <= aspect <= 0.78) and (abs(slant) <= 0.18)

    if ch == '4':
        if not (1 <= len(pos) <= 2) or not (0.38 <= aspect <= 0.85) or abs(slant) > 0.20:
            return False
        # Upper-left leg reaches top 26% (kills '+'); upper-right stem reaches top 26%
        if not any(p[0] <= minx + 0.35 * w and p[1] <= miny + 0.26 * h for p in pts):
            return False
        if not any(p[0] >= minx + 0.55 * w and p[1] <= miny + 0.26 * h for p in pts):
            return False
        # Lower-left corner must be empty (kills '^', 'n', 'Δ', 'u')
        if any(p[0] <= minx + 0.35 * w and p[1] >= maxy - 0.30 * h for p in pts):
            return False
        right_ys = [p[1] for p in pts if p[0] >= minx + 0.45 * w]
        if not right_ys or (max(right_ys) - min(right_ys)) < 0.78 * h:
            return False
        mid_xs = [p[0] for p in pts if miny + 0.32 * h <= p[1] <= miny + 0.72 * h]
        if not mid_xs or (max(mid_xs) - min(mid_xs)) < 0.55 * w:
            return False
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.22 * h]
        if not bot_xs or (max(bot_xs) - min(bot_xs)) >= 0.42 * w:
            return False
        return statistics.mean(bot_xs) >= minx + 0.42 * w

    if ch == '5':
        if not (1 <= len(pos) <= 2) or not (0.36 <= aspect <= 0.86) or abs(slant) > 0.18:
            return False
        if not _passes_glyph_geometry('5', seq):
            return False
        top_xs = [p[0] for p in pts if p[1] <= miny + 0.22 * h]
        if not top_xs or (max(top_xs) - min(top_xs)) < 0.45 * w or max(top_xs) < minx + 0.62 * w:
            return False
        drop_xs = [p[0] for p in pts if miny + 0.15 * h <= p[1] <= miny + 0.55 * h]
        if not drop_xs or min(drop_xs) > minx + 0.28 * w:
            return False
        belly_xs = [p[0] for p in pts if miny + 0.45 * h <= p[1] <= miny + 0.88 * h]
        if not belly_xs or max(belly_xs) < minx + 0.72 * w:
            return False
        if len(pos) == 2:
            bar_st = min(pos, key=lambda st: min(p[1] for p in st))
            body_st = max(pos, key=lambda st: max(p[1] for p in st))
            bar_w = max(p[0] for p in bar_st) - min(p[0] for p in bar_st)
            gap_v = min(p[1] for p in body_st) - max(p[1] for p in bar_st)
            if bar_w > 0.90 * h or gap_v > 0.16 * h:
                return False
        return True

    if ch == '6':
        if len(pos) != 1 or not (0.30 <= aspect <= 0.74) or abs(slant) > 0.18:
            return False
        ur_pts = [p for p in pts if p[0] >= minx + 0.60 * w and p[1] <= miny + 0.38 * h]
        return len(ur_pts) <= 0.28 * len(pts)

    if ch == '7':
        if not (0.38 <= aspect <= 0.85) or abs(slant) > 0.20:
            return False
        if len(pos) == 2:
            main_st = max(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            bar_st = min(pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            h_main = max(p[1] for p in main_st) - min(p[1] for p in main_st)
            if h_main < 0.82 * h:
                return False
            bar_ys = [p[1] for p in bar_st]
            bar_xs = [p[0] for p in bar_st]
            bar_h = max(bar_ys) - min(bar_ys)
            bar_w = max(bar_xs) - min(bar_xs)
            bar_mid_y = 0.5 * (min(bar_ys) + max(bar_ys))
            if not (miny + 0.32 * h <= bar_mid_y <= miny + 0.72 * h):
                return False
            if bar_h > 0.25 * h or not (0.25 * w <= bar_w <= 0.85 * h):
                return False
        elif len(pos) == 1 and allow_1stroke_7:
            main_st = pos[0]
        else:
            return False
        top_xs = [p[0] for p in main_st if p[1] <= miny + 0.22 * h]
        bot_xs = [p[0] for p in main_st if p[1] >= maxy - 0.20 * h]
        if not top_xs or min(top_xs) > minx + 0.30 * w or (max(top_xs) - min(top_xs)) < 0.55 * w:
            return False
        rightmost = max(main_st, key=lambda p: p[0])
        if rightmost[1] > miny + 0.28 * h:
            return False
        if not bot_xs or (max(bot_xs) - min(bot_xs)) > 0.35 * w:
            return False
        return True

    if ch == '8':
        if not (1 <= len(pos) <= 2) or not (0.32 <= aspect <= 0.76) or abs(slant) > 0.16:
            return False
        mid_y = 0.5 * (miny + maxy)
        top_pts = [p for p in pts if p[1] <= mid_y]
        bot_pts = [p for p in pts if p[1] >= mid_y]
        if not top_pts or not bot_pts:
            return False
        w_top = max(0.05, max(p[0] for p in top_pts) - min(p[0] for p in top_pts))
        w_bot = max(0.05, max(p[0] for p in bot_pts) - min(p[0] for p in bot_pts))
        if not (0.60 <= w_top / w_bot <= 1.60):
            return False
        return abs(statistics.mean(p[0] for p in top_pts) - statistics.mean(p[0] for p in bot_pts)) / h <= 0.15

    if ch == '9':
        if not (1 <= len(pos) <= 2) or not (0.34 <= aspect <= 0.70) or abs(slant) > 0.18:
            return False
        top_xs = [p[0] for p in pts if p[1] <= miny + 0.55 * h]
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.30 * h]
        if not top_xs or not bot_xs:
            return False
        if (max(top_xs) - min(top_xs)) < 0.48 * w or (max(bot_xs) - min(bot_xs)) > 0.54 * w:
            return False
        return statistics.mean(bot_xs) >= minx + 0.36 * w

    return False


def _raster_vec_28(seq) -> np.ndarray:
    """Render a sequence to a centered, blurred 28x28 L2-normalized ink vector for medoid pruning."""
    pos = decode_luhman_sequence(seq)
    pts = [p for st in pos for p in st]
    im = Image.new('L', (28, 28), 0)
    if not pts:
        return np.zeros(28 * 28, dtype=np.float32)
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    sc = min(20.0 / max(maxx - minx, 0.25), 20.0 / max(maxy - miny, 0.25))
    ox = (28.0 - (maxx - minx) * sc) * 0.5
    oy = (28.0 - (maxy - miny) * sc) * 0.5
    draw = ImageDraw.Draw(im)
    for st in pos:
        dpts = [((p[0] - minx) * sc + ox, (p[1] - miny) * sc + oy) for p in st]
        if len(dpts) >= 2:
            draw.line(dpts, fill=255, width=2)
    im = im.filter(ImageFilter.GaussianBlur(radius=0.8))
    vec = np.asarray(im, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def _prune_digit_outliers(cands: list[np.ndarray], target_cap: int) -> list[np.ndarray]:
    """Keep up to target_cap specimens most consistent with the digit's top-50% nearest neighbors."""
    if len(cands) <= 6:
        return cands
    vecs = np.stack([_raster_vec_28(c) for c in cands], axis=0)
    sim_mat = vecs @ vecs.T
    k = max(2, len(cands) // 2)
    scores = []
    for i in range(len(cands)):
        row = np.delete(sim_mat[i], i)
        top_k = np.sort(row)[-k:]
        scores.append(float(top_k.mean()))
    med_sc = statistics.median(scores)
    thresh = max(0.72, med_sc - 0.10)
    kept = [(sc, c) for sc, c in zip(scores, cands) if sc >= thresh]
    if len(kept) < min(14, len(cands)):
        ranked = sorted(zip(scores, cands), key=lambda t: t[0], reverse=True)
        kept = ranked[:min(target_cap, max(14, len(cands) // 2))]
    else:
        kept.sort(key=lambda t: t[0], reverse=True)
        kept = kept[:target_cap]
    return [c for _, c in kept]


def _harvest_v10_digits(raw_rows: list[dict], trans_map: dict[str, str], verifier) -> dict[str, list[np.ndarray]]:
    """Harvest up to 48 clean real digits per class across all bands, then medoid-prune to ~28-32."""
    known_labels = load_known_labels()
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
        if not lbl or len(strokes) < 1:
            continue
        allowed_digits = {c for c in lbl if c.isdigit() and c in '0123456789'}
        if allowed_digits:
            parsed.append((bid, pdf, lbl, strokes, allowed_digits))
        if all(c in set(CHARS) for c in lbl) and is_clean_line(strokes, lbl):
            ys = sorted(p[1] for st in strokes for p in st)
            if len(ys) >= 20:
                ch = ys[int(0.90 * len(ys))] - ys[int(0.10 * len(ys))]
                if ch > 2.0:
                    heights_by_pdf.setdefault(pdf, []).append(ch)

    med_h_global = statistics.median(h for hs in heights_by_pdf.values() for h in hs)
    scale_by_pdf = {pdf: 4.2 / statistics.median(hs) for pdf, hs in heights_by_pdf.items()}

    cands = []
    seen_hashes = set()
    for bid, pdf, lbl, strokes, allowed_digits in parsed:
        sc = scale_by_pdf.get(pdf, 4.2 / med_h_global)
        for gap_th in (0.65, 1.3):
            for cl in cluster_strokes_by_gap(strokes, gap_thresh=gap_th):
                if not cl or len(cl) > 2:
                    continue
                cl_pts = [x['pts'] for x in cl]
                all_p = [p for s in cl_pts for p in s]
                raw_w = max(p[0] for p in all_p) - min(p[0] for p in all_p)
                raw_h = max(p[1] for p in all_p) - min(p[1] for p in all_p)
                if raw_h * sc < 1.8 or not (0.015 <= raw_w / max(raw_h, 0.1) <= 1.25):
                    continue
                seq, _, _, _ = encode_luhman_sequence(cl_pts, sc, level=False)
                if not (2 <= len(seq) <= 44):
                    continue
                sig = hashlib.sha1(np.array(seq, dtype=np.float32).tobytes()).hexdigest()[:12]
                if sig in seen_hashes:
                    continue
                seen_hashes.add(sig)
                cands.append((np.array(seq, dtype=np.float32), allowed_digits))

    print(f'V10 digit candidates (band-gated, <=2 strokes): {len(cands)}', flush=True)
    raw_bank: dict[str, list[np.ndarray]] = {d: [] for d in '0123456789'}
    fallback_1stroke_7: list[np.ndarray] = []
    rng = random.Random(2026)
    inner = getattr(verifier.model, 'model', None)

    for b_idx, i in enumerate(range(0, len(cands), 128)):
        if all(len(raw_bank[d]) >= 48 for d in '0123456789'):
            break
        chunk = cands[i:i + 128]
        imgs = [render_digit_in_context(s) for s, _ in chunk]
        valid = [(j, im) for j, im in enumerate(imgs) if im is not None]
        if not valid:
            continue
        tensors = []
        for _, im in valid:
            im_r = im.convert('RGB').resize((128, 32), Image.Resampling.BICUBIC)
            t = torch.from_numpy(np.array(im_r, dtype=np.float32)).permute(2, 0, 1) / 255.0
            tensors.append((t - 0.5) * 2.0)
        batch = torch.stack(tensors, 0)
        with torch.inference_mode():
            if inner is not None and hasattr(inner, 'decode_ar'):
                inner.decode_ar = True
                inner.refine_iters = 1
            ar_preds, confs = verifier.model.tokenizer.decode(verifier.model(batch).softmax(-1))
            nar_preds = list(ar_preds)
            if inner is not None and hasattr(inner, 'decode_ar'):
                try:
                    inner.decode_ar = False
                    inner.refine_iters = 0
                    nar_preds, _ = verifier.model.tokenizer.decode(verifier.model(batch).softmax(-1))
                finally:
                    inner.decode_ar = True
                    inner.refine_iters = 1

        for (j, _), ap, np_str, conf_t in zip(valid, ar_preds, nar_preds, confs):
            aps = ap.strip()
            nps = np_str.strip()
            if not (len(aps) == 3 and aps[0] == '2' and aps[2] == '5'):
                continue
            if not (len(nps) == 3 and nps[0] == '2' and nps[2] == '5'):
                continue
            seq_arr, allowed_digits = chunk[j]
            ap_mid, np_mid = aps[1], nps[1]
            c_list = conf_t.tolist()
            mid_c = float(c_list[1]) if len(c_list) >= 3 else 0.0

            if '1' in allowed_digits and ap_mid in ('1', '|', 'l', 'I') and np_mid in ('1', '|', 'l', 'I'):
                pos_s = decode_luhman_sequence(seq_arr)
                if len(pos_s) == 1:
                    pts_s = pos_s[0]
                    w_s = max(p[0] for p in pts_s) - min(p[0] for p in pts_s)
                    h_s = max(p[1] for p in pts_s) - min(p[1] for p in pts_s)
                    if h_s > 1.0 and w_s / h_s <= 0.28 and abs(_digit_component_slant(pos_s)) <= 0.14:
                        ap_mid, np_mid = '1', '1'

            if ap_mid not in raw_bank or ap_mid != np_mid or ap_mid not in allowed_digits:
                continue
            if len(raw_bank[ap_mid]) >= 48:
                continue
            thresh = 0.58 if (ap_mid == '1' and aps[1] in ('|', 'l', 'I')) else 0.80
            if mid_c < thresh:
                continue

            if ap_mid == '7' and not _passes_v10_digit_geometry('7', seq_arr, allow_1stroke_7=False):
                continue

            if not _passes_v10_digit_geometry(ap_mid, seq_arr):
                continue
            if stroke_neatness_score(seq_arr, ap_mid) < -0.35:
                continue
            deskewed = _soft_deskew_digit(seq_arr, rng)
            norm_list, _, _ = _rescale_seq_height(deskewed.tolist(), rng.uniform(5.90, 6.45))
            raw_bank[ap_mid].append(np.array(norm_list, dtype=np.float32))
        if (b_idx + 1) % 10 == 0:
            print(f'  scanned {min(len(cands), (b_idx + 1) * 128)}/{len(cands)} digit crops...', flush=True)

    pruned_bank: dict[str, list[np.ndarray]] = {}
    for d in '0123456789':
        cap = 32 if d in ('1', '2', '4', '5', '7', '8', '9') else 26
        pruned_bank[d] = _prune_digit_outliers(raw_bank[d], cap)
        print(f'  digit {d}: raw={len(raw_bank[d])} -> pruned={len(pruned_bank[d])}')
    return pruned_bank


def _render_v10_digits_qa(rows: list[dict], out_path: Path):
    by_d = {d: [r for r in rows if r['label'] == d] for d in '0123456789'}
    cols = 16
    cell_w, cell_h = 62, 72
    rows_total = sum(max(1, (len(by_d[d]) + cols - 1) // cols) for d in '0123456789')
    img = Image.new('RGB', (52 + cols * cell_w, 34 + rows_total * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), 'V10 Purified & Medoid-Pruned Single-Digit Bank QA (0-9)', fill=(20, 60, 140))
    cur_row = 0
    for d in '0123456789':
        items = by_d[d]
        draw.text((8, 34 + cur_row * cell_h + 22), f'{d} ({len(items)})', fill=(180, 30, 30))
        for i, r in enumerate(items):
            rr = cur_row + i // cols
            cc = i % cols
            x0, y0 = 52 + cc * cell_w, 34 + rr * cell_h
            draw.rectangle([x0, y0, x0 + cell_w - 2, y0 + cell_h - 2], outline=(230, 230, 230))
            draw.text((x0 + 2, y0 + 1), f'#{i}', fill=(140, 140, 150))
            strokes = decode_luhman_sequence(r['seq'])
            pts = [p for st in strokes for p in st]
            if pts:
                minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
                miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
                sc = min(42.0 / max(maxy - miny, 0.5), 42.0 / max(maxx - minx, 0.5))
                ox = x0 + (cell_w - (maxx - minx) * sc) * 0.5
                oy = y0 + 8 + (cell_h - 8 - (maxy - miny) * sc) * 0.5
                for st in strokes:
                    dpts = [((p[0] - minx) * sc + ox, (p[1] - miny) * sc + oy) for p in st]
                    if len(dpts) >= 2:
                        draw.line(dpts, fill=(15, 20, 35), width=2)
        cur_row += max(1, (len(items) + cols - 1) // cols)
    img.save(out_path)


def main():
    v8_dir = ROOT / 'vector_dataset_v8'
    raw_dir = ROOT / 'vector_dataset'
    out_dir = ROOT / 'vector_dataset_v10'
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(l) for l in (raw_dir / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    trans_map = {
        r['id']: r['label']
        for r in map(json.loads, (raw_dir / 'transcriptions.jsonl').read_text(encoding='utf-8').splitlines())
    }
    wb_v8 = [json.loads(l) for l in (v8_dir / 'word_bank_v8.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v8_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(2026)

    prose_wb = []
    sym_bank: dict[str, list[np.ndarray]] = {}
    natural_num_cands = []
    for r in wb_v8:
        lbl = r['label']
        rid = r['id']
        if _is_pure_number(lbl):
            if len(lbl) >= 2 and not rid.startswith(('v7_', 'v8_', 'v9_')):
                if not _has_enclosing_circle(decode_luhman_sequence(r['seq'])):
                    natural_num_cands.append(r)
        elif len(lbl) == 1:
            if not lbl.isdigit() and not _has_enclosing_circle(decode_luhman_sequence(r['seq'])):
                sym_bank.setdefault(lbl, []).append(np.array(r['seq'], dtype=np.float32))
                prose_wb.append(r)
        elif not rid.startswith(('v7_', 'v8_')):
            prose_wb.append(r)

    verified_natural_nums = []
    by_lbl_nat: dict[str, list[dict]] = {}
    for r in natural_num_cands:
        by_lbl_nat.setdefault(r['label'], []).append(r)
    for lbl, items in by_lbl_nat.items():
        vers = verifier.verify_batch([it['seq'] for it in items], lbl)
        for it, v in zip(items, vers):
            if v['passed'] and v['neatness'] >= -0.35:
                verified_natural_nums.append(it)
    print(f'Purified real Flexcil multi-digit numbers (zero legacy V7/V8 synthetic): {len(natural_num_cands)} -> {len(verified_natural_nums)}')

    digit_bank = _harvest_v10_digits(raw_rows, trans_map, verifier)
    harvested_entries = []
    for d in '0123456789':
        for k_i, arr in enumerate(digit_bank[d]):
            seq_l = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]
            _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(arr)
            harvested_entries.append({
                'id': f'v10_dig_{d}_{k_i}',
                'label': d,
                'seq': seq_l,
                'base_off': round(base_y, 4),
                'end_dy': round(end_y, 4),
            })

    full_bank = {**sym_bank, **digit_bank}
    full_bank['.'] = [np.array([[0.0, 0.0, 1.0], [0.22, 0.06, 0.0], [0.0, -0.22, 0.0], [-0.22, 0.0, 0.0], [0.0, 0.16, 0.0]], dtype=np.float32)]
    full_bank['-'] = [np.array([[0.0, 0.0, 1.0], [0.85, 0.03, 0.0], [0.85, -0.01, 0.0], [0.85, -0.03, 0.0]], dtype=np.float32)]

    val_math_labels = [
        '24', '42', '25', '52', '27', '72', '45', '54', '47', '74', '57', '75',
        '14', '41', '18', '81', '19', '91', '48', '84', '49', '94', '89', '98',
        '245', '257', '457', '752', '2475', '1489', '9841',
        '0.245', '0.457', '0.572', '0.724', '0.992', '-0.459',
        '2.57', '4.75', '5.27', '7.42', '18.67', '219.3', '0.0387', '3.1416',
        'R2', 'R4', 'V2', 'V4', 'x5', 'x7',
    ]
    val_math_set = set(val_math_labels)

    train_targets = [
        '20', '21', '22', '23', '26', '28', '29', '40', '43', '44', '46', '50', '51', '53', '55', '56', '58', '59',
        '70', '71', '73', '76', '77', '78', '79', '11', '12', '13', '15', '16', '17', '80', '82', '83', '85', '86', '87', '88',
        '90', '92', '93', '95', '96', '97', '99', '02', '04', '05', '07', '10',
        '204', '205', '207', '240', '250', '270', '400', '402', '405', '407', '420', '450', '470', '480',
        '500', '502', '504', '507', '520', '540', '570', '700', '702', '704', '705', '720', '740', '750',
        '140', '180', '190', '360', '600', '800', '900', '2048', '4096', '1024',
        '3.82', '38.2', '0.55', '5.10', '13.57', '223.6', '1.10', '0.82', '10.9', '27.3',
        '7.12', '0.461', '17.0', '228.0', '0.533', '1.07', '0.004', '6.28', '3.77', '6.70',
        '5.50', '6.00', '12.0', '20.0', '30.0', '1.602', '6.022', '8.854', '1.414', '1.732',
        '2.718', '9.81', '4.25', '5.74', '7.25', '2.47', '5.47', '7.54', '0.25', '0.45', '0.57', '0.75',
        '-2.45', '-4.75', '-5.27', '-7.42', '-0.533', '-1.07', '-3.82',
    ] * 3

    for _ in range(360):
        def _pick_d():
            return rng.choice('24572457189036')
        kind = rng.choice(['int2', 'int3', 'dec1', 'dec2', 'dec3', 'neg2'])
        if kind == 'int2':
            cand = f'{rng.choice("2457189")}{_pick_d()}'
        elif kind == 'int3':
            cand = f'{rng.choice("2457189")}{_pick_d()}{_pick_d()}'
        elif kind == 'dec1':
            cand = f'{_pick_d()}.{_pick_d()}'
        elif kind == 'dec2':
            cand = f'{_pick_d()}{_pick_d()}.{_pick_d()}{_pick_d()}'
        elif kind == 'dec3':
            cand = f'0.{_pick_d()}{_pick_d()}{_pick_d()}'
        else:
            cand = f'-{_pick_d()}.{_pick_d()}{_pick_d()}'
        if cand not in val_math_set:
            train_targets.append(cand)

    math_tokens = [
        'R1', 'R3', 'E1', 'E2', 'i1', 'i2', 'i3', 'x1', 'x2', 'x4', 'x9',
        'y1', 'n1', 'a1', 't1', 'Q1', 'Q3', '4x', '5x', '7x', '8x', '9x', '10x', 'wd1', 'wd2', 'w0',
        'VA', 'mA', 'uF', 'kV', 'Mohm', 'RL', 'RC', 'RLC', 'LC', 'UB', 'ln', 'rad',
    ] * 3
    train_targets.extend([t for t in math_tokens if t not in val_math_set])
    train_targets = [t for t in train_targets if t not in val_math_set]

    def _verify_synth_list(lbl_list: list[str], prefix: str) -> list[dict]:
        cands = []
        for idx_t, t in enumerate(lbl_list):
            seq_arr = _compose_v9_token(t, full_bank, rng)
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
                if v['passed'] and v['exact_case'] and v['neatness'] >= -0.35:
                    kept.append(it)
        return kept

    verified_synth = _verify_synth_list(train_targets, 'v10_syn')
    val_math_rows = _verify_synth_list(val_math_labels * 2, 'v10_val')
    seen_val_lbl = set()
    val_math_unique = []
    for r in val_math_rows:
        if r['label'] not in seen_val_lbl:
            seen_val_lbl.add(r['label'])
            val_math_unique.append(r)

    filtered_nat = [r for r in verified_natural_nums if r['label'] not in val_math_set]
    full_wb = prose_wb + filtered_nat + harvested_entries + verified_synth

    cnt = Counter(ch for w in full_wb for ch in w['label'])
    print(f'Total word_bank_v10 entries: {len(full_wb)} | val_math_v10 entries: {len(val_math_unique)}')
    for ch in '0123456789.-':
        print(f'  {ch!r}: {cnt[ch]}', end=' ')
    print()

    (out_dir / 'word_bank_v10.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    (out_dir / 'val_math_v10.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in val_math_unique) + '\n', encoding='utf-8'
    )
    shutil.copy2(v8_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v8_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')

    _render_v10_digits_qa(harvested_entries, out_dir / 'qa_v10_single_digits.png')
    _render_qa_sheet(harvested_entries + verified_synth, out_dir / 'qa_v10_numbers_math.png')

    bundle_path = out_dir / 'train_bundle_v10.zip'
    models_dir = ROOT / 'models'
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    v9_ckpt = ROOT / 'restore_v9' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v10.jsonl', 'word_bank_v10.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(out_dir / 'val_math_v10.jsonl', 'val_math_v10.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        if v9_ckpt.is_file():
            zf.write(v9_ckpt, 'personal_stroke_denoiser_v9.pt')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
