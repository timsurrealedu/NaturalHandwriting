"""Build V9 math & numbers dataset with purified 0-9 digits (focus 1, 4, 8, 9), held-out val_math, and strict neatness gates."""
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
from PIL import Image, ImageDraw

from backend.neural import CHARS
from backend.ocr_verifier import (
    _digit_component_slant,
    get_verifier,
    match_target,
    render_digit_in_context,
    render_strokes_for_ocr,
    stroke_neatness_score,
)
from backend.personal_pen import PersonalStrokePen
from scripts.build_v8_numbers_symbols_dataset import (
    _is_pure_number,
    _measure_seq,
    _passes_glyph_geometry,
    _rescale_seq_height,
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


def _has_enclosing_circle(pos: list[list[tuple[float, float]]]) -> bool:
    """Reject circled list numbers (e.g. ②, ③, ⑤, ⑧) where an outer stroke encloses an inner stroke."""
    if len(pos) < 2:
        return False
    boxes = []
    for st in pos:
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        boxes.append((min(xs), max(xs), min(ys), max(ys), max(xs) - min(xs), max(ys) - min(ys)))
    for i, (ax0, ax1, ay0, ay1, aw, ah) in enumerate(boxes):
        for j, (bx0, bx1, by0, by1, bw, bh) in enumerate(boxes):
            if i == j:
                continue
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            if ax0 <= cx <= ax1 and ay0 <= cy <= ay1 and aw >= 1.15 * max(bw, 0.1) and ah >= 1.15 * max(bh, 0.1):
                return True
    return False


def _passes_v9_digit_geometry(ch: str, seq) -> bool:
    """Strict structural and slant geometry check per digit 0-9."""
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

    if ch == '1':
        if not (0.015 <= aspect <= 0.40) or len(pos) > 2 or abs(slant) > 0.15:
            return False
        bot_pts = [p[0] for p in pts if p[1] >= maxy - 0.30 * h]
        if bot_pts and (max(bot_pts) - min(bot_pts)) > 0.38 * h:
            return False
        # Reject '+' crossbars in middle band
        mid_pts = [p[0] for p in pts if miny + 0.25 * h <= p[1] <= maxy - 0.25 * h]
        if mid_pts and (max(mid_pts) - min(mid_pts)) > 0.32 * h:
            return False
        main_span = max(max(p[1] for p in st) - min(p[1] for p in st) for st in pos)
        return main_span >= 0.80 * h

    if ch == '4':
        if not (0.36 <= aspect <= 0.88) or len(pos) > 3 or abs(slant) > 0.20:
            return False
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.22 * h]
        if not bot_xs or (max(bot_xs) - min(bot_xs)) >= 0.42 * w:
            return False
        if statistics.mean(bot_xs) < minx + 0.42 * w:
            return False
        mid_xs = [p[0] for p in pts if miny + 0.28 * h <= p[1] <= miny + 0.78 * h]
        if not mid_xs or (max(mid_xs) - min(mid_xs)) < 0.45 * w:
            return False
        # Require left-side upper corner (kills '+' and '^') and right-side full vertical stem
        left_top = [p for p in pts if p[0] <= minx + 0.32 * w and p[1] <= miny + 0.58 * h]
        right_stem_ys = [p[1] for p in pts if p[0] >= minx + 0.45 * w]
        if not left_top or not right_stem_ys or (max(right_stem_ys) - min(right_stem_ys)) < 0.75 * h:
            return False
        return True

    if ch == '8':
        if not (0.32 <= aspect <= 0.78) or len(pos) > 2 or abs(slant) > 0.16:
            return False
        mid_y = 0.5 * (miny + maxy)
        top_pts = [p for p in pts if p[1] <= mid_y]
        bot_pts = [p for p in pts if p[1] >= mid_y]
        if not top_pts or not bot_pts:
            return False
        w_top = max(0.05, max(p[0] for p in top_pts) - min(p[0] for p in top_pts))
        w_bot = max(0.05, max(p[0] for p in bot_pts) - min(p[0] for p in bot_pts))
        if not (0.58 <= w_top / w_bot <= 1.65):
            return False
        misalign = abs(statistics.mean(p[0] for p in top_pts) - statistics.mean(p[0] for p in bot_pts)) / h
        return misalign <= 0.16

    if ch == '9':
        if not (0.34 <= aspect <= 0.72) or len(pos) > 2 or abs(slant) > 0.18:
            return False
        top_xs = [p[0] for p in pts if p[1] <= miny + 0.55 * h]
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.30 * h]
        if not top_xs or not bot_xs:
            return False
        if (max(top_xs) - min(top_xs)) < 0.48 * w:
            return False
        if (max(bot_xs) - min(bot_xs)) > 0.56 * w:
            return False
        return statistics.mean(bot_xs) >= minx + 0.34 * w

    if ch == '7':
        if not (0.35 <= aspect <= 0.92) or len(pos) > 2 or abs(slant) > 0.20:
            return False
        top_xs = [p[0] for p in pts if p[1] <= miny + 0.22 * h]
        bot_xs = [p[0] for p in pts if p[1] >= maxy - 0.22 * h]
        if not top_xs or (max(top_xs) - min(top_xs)) < 0.55 * w or min(top_xs) > minx + 0.28 * w:
            return False
        if not bot_xs or (max(bot_xs) - min(bot_xs)) > 0.48 * w:
            return False
        if max(bot_xs) < minx + 0.22 * w:
            return False
        return True

    if ch == '0':
        if not (0.30 <= aspect <= 0.80) or len(pos) != 1 or abs(slant) > 0.18:
            return False
        st0 = pos[0]
        return math.hypot(st0[0][0] - st0[-1][0], st0[0][1] - st0[-1][1]) <= 0.38 * h

    if ch == '2':
        if not (0.34 <= aspect <= 0.88) or len(pos) > 2 or abs(slant) > 0.22:
            return False
        if len(pos) == 2:
            for st in pos:
                sy0, sy1 = min(p[1] for p in st), max(p[1] for p in st)
                sx0, sx1 = min(p[0] for p in st), max(p[0] for p in st)
                if miny + 0.28 * h <= sy0 and sy1 <= maxy - 0.28 * h and (sy1 - sy0) < 0.25 * h and (sx1 - sx0) > 0.35 * w:
                    return False
        return True

    if ch == '6':
        if not (0.30 <= aspect <= 0.76) or len(pos) > 2 or abs(slant) > 0.22:
            return False
        ur_pts = [p for p in pts if p[0] >= minx + 0.60 * w and p[1] <= miny + 0.38 * h]
        if len(ur_pts) > 0.32 * len(pts):
            return False
        return True

    if ch == '5':
        if not _passes_glyph_geometry('5', seq):
            return False
    return (0.26 <= aspect <= 0.88) and (abs(slant) <= 0.20)


def _soft_deskew_digit(seq, rng: random.Random) -> np.ndarray:
    """Partially deskew only overly slanted digits down to +-0.06..0.08, preserving organic variation."""
    arr = np.array(seq, dtype=np.float32, copy=True)
    pos = decode_luhman_sequence(arr)
    slant = _digit_component_slant(pos)
    if abs(slant) <= 0.10:
        return arr
    target_abs = rng.uniform(0.055, 0.085)
    target_slant = math.copysign(target_abs, slant)
    corr = max(-0.18, min(0.18, slant - target_slant))
    # In Luhman deltas [dx, dy_up, lift], screen y_down = -y_up, so px_new = px + corr * (-y_up) => dx_new = dx - corr * dy_up
    pen_down = arr[:, 2] < 0.5
    arr[pen_down, 0] = arr[pen_down, 0] - corr * arr[pen_down, 1]
    return arr


def _harvest_v9_digits(raw_rows: list[dict], trans_map: dict[str, str], verifier) -> dict[str, list[np.ndarray]]:
    """Harvest clean real digits 0-9 from raw_bands.jsonl gated by band transcription & 2-X-5 context OCR."""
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
                if not cl or len(cl) > 3:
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

    print(f'V9 digit candidates (band-gated, aspect>=0.015): {len(cands)}', flush=True)
    bank: dict[str, list[np.ndarray]] = {d: [] for d in '0123456789'}
    rng = random.Random(2026)
    inner = getattr(verifier.model, 'model', None)

    for b_idx, i in enumerate(range(0, len(cands), 128)):
        if all(len(bank[d]) >= 34 for d in '0123456789'):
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

            # Clean upright stick '1' mapping from '|'/'l'/'I' when '1' is in band label
            if '1' in allowed_digits and ap_mid in ('1', '|', 'l', 'I') and np_mid in ('1', '|', 'l', 'I'):
                pos_s = decode_luhman_sequence(seq_arr)
                if len(pos_s) == 1:
                    pts_s = pos_s[0]
                    w_s = max(p[0] for p in pts_s) - min(p[0] for p in pts_s)
                    h_s = max(p[1] for p in pts_s) - min(p[1] for p in pts_s)
                    if h_s > 1.0 and w_s / h_s <= 0.28 and abs(_digit_component_slant(pos_s)) <= 0.15:
                        ap_mid, np_mid = '1', '1'

            if ap_mid not in bank or ap_mid != np_mid or ap_mid not in allowed_digits:
                continue
            cap = 36 if ap_mid in ('1', '4', '8', '9') else 28
            if len(bank[ap_mid]) >= cap:
                continue
            thresh = 0.58 if (ap_mid == '1' and aps[1] in ('|', 'l', 'I')) else 0.80
            if mid_c < thresh:
                continue
            if not _passes_v9_digit_geometry(ap_mid, seq_arr):
                continue
            if stroke_neatness_score(seq_arr, ap_mid) < -0.35:
                continue
            deskewed = _soft_deskew_digit(seq_arr, rng)
            norm_list, _, _ = _rescale_seq_height(deskewed.tolist(), rng.uniform(5.90, 6.45))
            bank[ap_mid].append(np.array(norm_list, dtype=np.float32))
        if (b_idx + 1) % 10 == 0:
            print(f'  scanned {min(len(cands), (b_idx + 1) * 128)}/{len(cands)} digit crops...', flush=True)

    return bank


def _compose_v9_token(tok_str: str, bank: dict[str, list[np.ndarray]], rng: random.Random) -> np.ndarray | None:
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
            gap = rng.uniform(0.38, 0.52)
        elif prev_ch == '-':
            gap = rng.uniform(0.45, 0.65)
        elif is_num:
            gap = rng.uniform(0.48, 0.72)
        else:
            gap = rng.uniform(0.44, 0.68)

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
            # Add tiny organic baseline micro-jitter (+-0.08) so synthesized numbers look natural
            acc[-len(arr), 1] += rng.uniform(-0.08, 0.08)
        prev_ch = ch
    return acc


def _render_single_digits_qa(rows: list[dict], out_path: Path):
    by_d = {d: [r for r in rows if r['label'] == d] for d in '0123456789'}
    cols = 18
    cell_w, cell_h = 56, 66
    rows_total = sum(max(1, (len(by_d[d]) + cols - 1) // cols) for d in '0123456789')
    img = Image.new('RGB', (48 + cols * cell_w, 34 + rows_total * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), 'V9 Purified Single-Digit Training Bank QA (0-9)', fill=(20, 60, 140))
    cur_row = 0
    for d in '0123456789':
        items = by_d[d]
        draw.text((8, 34 + cur_row * cell_h + 18), f'{d} ({len(items)})', fill=(180, 30, 30))
        for i, r in enumerate(items):
            rr = cur_row + i // cols
            cc = i % cols
            x0, y0 = 48 + cc * cell_w, 34 + rr * cell_h
            draw.rectangle([x0, y0, x0 + cell_w - 2, y0 + cell_h - 2], outline=(230, 230, 230))
            strokes = decode_luhman_sequence(r['seq'])
            pts = [p for st in strokes for p in st]
            if pts:
                minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
                miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
                sc = min(40.0 / max(maxy - miny, 0.5), 40.0 / max(maxx - minx, 0.5))
                ox = x0 + (cell_w - (maxx - minx) * sc) * 0.5
                oy = y0 + (cell_h - (maxy - miny) * sc) * 0.5
                for st in strokes:
                    dpts = [((p[0] - minx) * sc + ox, (p[1] - miny) * sc + oy) for p in st]
                    if len(dpts) >= 2:
                        draw.line(dpts, fill=(15, 20, 35), width=2)
        cur_row += max(1, (len(items) + cols - 1) // cols)
    img.save(out_path)


def main():
    v8_dir = ROOT / 'vector_dataset_v8'
    raw_dir = ROOT / 'vector_dataset'
    out_dir = ROOT / 'vector_dataset_v9'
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
    existing_num_cands = []
    for r in wb_v8:
        lbl = r['label']
        if _is_pure_number(lbl):
            if not _has_enclosing_circle(decode_luhman_sequence(r['seq'])):
                existing_num_cands.append(r)
        elif len(lbl) == 1:
            if not lbl.isdigit() and not _has_enclosing_circle(decode_luhman_sequence(r['seq'])):
                sym_bank.setdefault(lbl, []).append(np.array(r['seq'], dtype=np.float32))
                prose_wb.append(r)
        else:
            prose_wb.append(r)

    # Re-verify existing multi-digit numbers from V8 with stricter V9 neatness >= -0.35
    verified_existing_nums = []
    for i in range(0, len(existing_num_cands), 64):
        chunk = existing_num_cands[i:i + 64]
        by_lbl: dict[str, list[dict]] = {}
        for r in chunk:
            by_lbl.setdefault(r['label'], []).append(r)
        for lbl, items in by_lbl.items():
            vers = verifier.verify_batch([it['seq'] for it in items], lbl)
            for it, v in zip(items, vers):
                if v['passed'] and v['neatness'] >= -0.35:
                    verified_existing_nums.append(it)
    print(f'Purified V8 pure numbers: {len(existing_num_cands)} -> {len(verified_existing_nums)}')

    # Harvest fresh clean 0-9 digits directly from raw_bands.jsonl
    digit_bank = _harvest_v9_digits(raw_rows, trans_map, verifier)
    print('Harvested V9 single digits:', {d: len(digit_bank[d]) for d in '0123456789'})

    harvested_entries = []
    for d in '0123456789':
        for k_i, arr in enumerate(digit_bank[d]):
            seq_l = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]
            _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(arr)
            harvested_entries.append({
                'id': f'v9_dig_{d}_{k_i}',
                'label': d,
                'seq': seq_l,
                'base_off': round(base_y, 4),
                'end_dy': round(end_y, 4),
            })

    # Combine digit_bank with sym_bank and crisp '.' / '-' primitives
    full_bank = {**sym_bank, **digit_bank}
    full_bank['.'] = [np.array([[0.0, 0.0, 1.0], [0.22, 0.06, 0.0], [0.0, -0.22, 0.0], [-0.22, 0.0, 0.0], [0.0, 0.16, 0.0]], dtype=np.float32)]
    full_bank['-'] = [np.array([[0.0, 0.0, 1.0], [0.85, 0.03, 0.0], [0.85, -0.01, 0.0], [0.85, -0.03, 0.0]], dtype=np.float32)]

    # Build held-out validation labels (never included in train word_bank_v9.jsonl)
    val_math_labels = [
        '14', '41', '18', '81', '19', '91', '48', '84', '49', '94', '89', '98',
        '148', '194', '489', '918', '149', '819', '1984', '4096',
        '0.14', '0.48', '0.89', '0.91', '1.48', '4.91', '8.14', '9.81',
        '0.992', '-0.459', '18.67', '219.3', '0.0387', '0.821', '3.1416',
        'R4', 'V1', 'V4', 'x9', '4x',
    ]
    val_math_set = set(val_math_labels)

    # Synthesize dense, balanced math & number bank focusing on 1, 4, 8, 9
    train_targets = [
        '11', '44', '88', '99', '10', '40', '80', '90', '01', '04', '08', '09',
        '12', '13', '15', '16', '17', '21', '24', '28', '29', '31', '34', '38', '39',
        '42', '43', '45', '46', '47', '51', '54', '58', '59', '61', '64', '68', '69',
        '71', '74', '78', '79', '82', '83', '85', '86', '87', '92', '93', '95', '96', '97',
        '100', '104', '108', '109', '140', '180', '190', '204', '208', '240', '280', '290',
        '304', '340', '380', '400', '408', '410', '418', '420', '450', '480', '481', '490',
        '540', '580', '600', '640', '680', '740', '800', '801', '804', '810', '814', '840',
        '841', '890', '900', '901', '904', '908', '940', '941', '980', '981', '2048', '1024',
        '3.82', '38.2', '0.55', '5.10', '13.57', '223.6', '1.10', '0.82', '10.9', '27.3',
        '7.12', '0.461', '17.0', '228.0', '0.533', '1.07', '0.004', '6.28', '3.77', '6.70',
        '5.50', '6.00', '12.0', '20.0', '30.0', '1.602', '6.022', '8.854', '1.414', '1.732',
        '2.718', '9.41', '8.41', '4.18', '1.84', '1.98', '4.89', '9.18', '0.18', '0.49',
        '-1.48', '-4.98', '-9.81', '-0.533', '-1.07', '-3.82', '-1.26', '-4.19', '-8.91',
    ] * 3

    for _ in range(320):
        # Bias random generation toward 1, 4, 8, 9
        def _pick_d():
            return rng.choice('14891489023567')
        kind = rng.choice(['int2', 'int3', 'dec1', 'dec2', 'dec3', 'neg2'])
        if kind == 'int2':
            cand = f'{rng.choice("1489123456789")}{_pick_d()}'
        elif kind == 'int3':
            cand = f'{rng.choice("1489123456789")}{_pick_d()}{_pick_d()}'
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
        'R1', 'R2', 'R3', 'E1', 'E2', 'i1', 'i2', 'i3', 'x1', 'x4', 'x8', 'x9',
        'y1', 'n1', 'a1', 't1', 'Q1', 'Q3', '8x', '9x', '10x', 'wd1', 'wd2', 'w0',
        'VA', 'V2', 'mA', 'uF', 'kV', 'Mohm', 'RL', 'RC', 'RLC', 'LC', 'UB', 'ln', 'rad',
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

    verified_synth = _verify_synth_list(train_targets, 'v9_syn')
    val_math_rows = _verify_synth_list(val_math_labels * 2, 'v9_val')
    # Keep at most 1 per label in val_math_rows so it's a clean 40-item held-out set
    seen_val_lbl = set()
    val_math_unique = []
    for r in val_math_rows:
        if r['label'] not in seen_val_lbl:
            seen_val_lbl.add(r['label'])
            val_math_unique.append(r)

    # Exclude any existing V8 entry whose label is in val_math_set
    filtered_existing = [r for r in verified_existing_nums if r['label'] not in val_math_set]
    full_wb = prose_wb + filtered_existing + harvested_entries + verified_synth

    cnt = Counter(ch for w in full_wb for ch in w['label'])
    print(f'Total word_bank_v9 entries: {len(full_wb)} | val_math entries: {len(val_math_unique)}')
    for ch in '0123456789.-':
        print(f'  {ch!r}: {cnt[ch]}', end=' ')
    print()

    (out_dir / 'word_bank_v9.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    (out_dir / 'val_math.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in val_math_unique) + '\n', encoding='utf-8'
    )
    shutil.copy2(v8_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v8_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')

    _render_single_digits_qa(harvested_entries, out_dir / 'qa_v9_single_digits.png')
    # Reuse QA sheet renderer for synthesized numbers & math tokens
    from scripts.build_v8_numbers_symbols_dataset import _render_qa_sheet
    _render_qa_sheet(harvested_entries + verified_synth, out_dir / 'qa_v9_numbers_math.png')

    bundle_path = out_dir / 'train_bundle_v9.zip'
    models_dir = ROOT / 'models'
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    v8_ckpt = ROOT / 'restore_v8' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v9.jsonl', 'word_bank_v9.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(out_dir / 'val_math.jsonl', 'val_math.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        if v8_ckpt.is_file():
            zf.write(v8_ckpt, 'personal_stroke_denoiser_v8.pt')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
