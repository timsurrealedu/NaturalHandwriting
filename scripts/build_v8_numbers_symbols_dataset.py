"""Build V8 dataset with clean height-normalized numbers, capitals, physics tokens, and aspect-true arrows."""
import hashlib
import json
import math
import random
import re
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
from backend.ocr_verifier import get_verifier, match_target, render_strokes_for_ocr, stroke_neatness_score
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

ROOT = Path('.local/timothy_run')
PROFILES = ('b2a22b97-bf03-4fbc-9687-143a20428fa6', '97af0145-8833-4041-9e49-ceb39a2cde8e')


def _is_pure_number(lbl: str) -> bool:
    return bool(lbl) and any(c.isdigit() for c in lbl) and all(c in '0123456789.-,' for c in lbl)


def _measure_seq(seq):
    pos = decode_luhman_sequence(seq)
    pts = [p for st in pos for p in st]
    if not pts:
        return None
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    return {'pos': pos, 'w': maxx - minx, 'h': maxy - miny, 'minx': minx, 'maxx': maxx, 'miny': miny, 'maxy': maxy}


def _rescale_seq_height(seq, target_h: float) -> tuple[list, float, float]:
    m = _measure_seq(seq)
    if not m or m['h'] < 1e-4:
        return seq, 0.0, 0.0
    sc = target_h / m['h']
    out = [[round(float(dx) * sc, 4), round(float(dy) * sc, 4), float(lift)] for dx, dy, lift in seq]
    _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(np.array(out, dtype=np.float32))
    return out, round(base_y, 4), round(end_y, 4)


def _passes_glyph_geometry(ch: str, seq) -> bool:
    m = _measure_seq(seq)
    if not m or m['h'] < 1.2:
        return False
    w, h = m['w'], m['h']
    aspect = w / h
    if ch in ('i', 'l', 'I', '1'):
        if aspect > 0.85:
            return False
    elif ch == '8':
        if not (0.28 <= aspect <= 1.05):
            return False
    elif not (0.18 <= aspect <= 1.28):
        return False

    sts = m['pos']
    if ch == '5':
        # Reject detached wide flying horizontal top bars or headless stubs
        top_bars = [st for st in sts if min(p[1] for p in st) <= m['miny'] + 0.28 * h and (max(p[1] for p in st) - min(p[1] for p in st)) < 0.30 * h]
        for tb in top_bars:
            if (max(p[0] for p in tb) - min(p[0] for p in tb)) > 1.08 * h:
                return False
        body_span = max(max(p[1] for p in st) - min(p[1] for p in st) for st in sts)
        if body_span < 0.50 * h:
            return False
    elif ch == 'R':
        pts = [p for st in sts for p in st]
        left_pts = [p[1] for p in pts if p[0] <= m['minx'] + 0.35 * max(w, 0.1)]
        if not left_pts or (max(left_pts) - min(left_pts)) < 0.72 * h:
            return False
    elif ch == 'V':
        pts = [p for st in sts for p in st]
        midx = m['minx'] + 0.5 * w
        left_y = [p[1] for p in pts if p[0] <= midx]
        right_y = [p[1] for p in pts if p[0] >= midx]
        if not left_y or not right_y:
            return False
        if abs(min(left_y) - min(right_y)) > 0.28 * h:
            return False
        bot_pt = max(pts, key=lambda p: p[1])
        if not (m['minx'] + 0.20 * w <= bot_pt[0] <= m['maxx'] - 0.20 * w):
            return False
    return True


def _extract_and_fix_arrows(raw_rows: list[dict], trans_map: dict[str, str], qa_path: Path):
    """Harvest clean un-squashed rightward arrow strokes from raw_bands.jsonl for vec_8594."""
    cands = []
    for r in raw_rows:
        lbl = trans_map.get(r['id'], '')
        if '→' not in lbl:
            continue
        clusters = cluster_strokes_by_gap(r['strokes'], gap_thresh=2.8)
        for cl in clusters:
            if not (1 <= len(cl) <= 2):
                continue
            pts_list = [x['pts'] for x in cl]
            all_pts = [p for st in pts_list for p in st]
            if len(all_pts) < 6:
                continue
            minx, maxx = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
            miny, maxy = min(p[1] for p in all_pts), max(p[1] for p in all_pts)
            w, h = maxx - minx, maxy - miny
            if h < 1.5 or not (1.6 <= w / h <= 3.8):
                continue
            # Shaft stroke must advance clearly left -> right
            shafts = [st for st in pts_list if (st[-1][0] - st[0][0]) >= 0.65 * w and abs(st[-1][1] - st[0][1]) <= 0.35 * w]
            if not shafts:
                continue
            # Arrowhead points on right third reach top & bottom; left half stays narrow around middle
            right_ys = [p[1] for p in all_pts if p[0] >= minx + 0.65 * w]
            left_ys = [p[1] for p in all_pts if p[0] <= minx + 0.50 * w]
            if not right_ys or not left_ys:
                continue
            if min(right_ys) > miny + 0.32 * h or max(right_ys) < maxy - 0.32 * h:
                continue
            if (max(left_ys) - min(left_ys)) > 0.55 * h:
                continue
            straight_err = abs(shafts[0][-1][1] - shafts[0][0][1]) / max(w, 1.0)
            cands.append((straight_err, w / h, pts_list, (minx, miny, w, h)))

    cands.sort(key=lambda t: (t[0], abs(t[1] - 2.5)))
    chosen = cands[:8]

    # Render QA image comparing extracted arrows
    img = Image.new('RGB', (480, max(90, 28 + max(len(chosen), 1) * 52)), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((12, 6), f'V8 Extracted Personal Arrows: {len(chosen)} valid', fill=(20, 60, 140))

    if len(chosen) >= 4:
        for pid in PROFILES:
            pdir = ROOT / 'profiles' / pid
            doc_path = pdir / 'document.json'
            if not doc_path.is_file():
                continue
            doc = json.loads(doc_path.read_text(encoding='utf-8'))
            vec_ids = []
            for idx, (_, aspect, pts_list, (minx, miny, w, h)) in enumerate(chosen):
                vid = f'vec_8594_{idx:02d}'
                vdir = pdir / vid
                vdir.mkdir(parents=True, exist_ok=True)
                sc = 32.0 / max(w, h)
                strokes_json = []
                for st in pts_list:
                    strokes_json.append([
                        {'x': round((p[0] - minx) * sc, 3), 'y': round((p[1] - miny) * sc, 3), 'p': 0.5, 't': round(pi * 8.0, 1)}
                        for pi, p in enumerate(st)
                    ])
                (vdir / 'strokes.json').write_text(json.dumps(strokes_json))
                vec_ids.append(vid)
            doc.setdefault('symbols', {})['→'] = vec_ids
            doc_path.write_text(json.dumps(doc, ensure_ascii=False))
        for idx, (_, aspect, pts_list, (minx, miny, w, h)) in enumerate(chosen):
            y0 = 28 + idx * 52
            sc = min(80.0 / w, 28.0 / h)
            draw.text((12, y0 + 6), f'#{idx} aspect={aspect:.2f}', fill=(20, 110, 40))
            for st in pts_list:
                dpts = [((p[0] - minx) * sc + 140, (p[1] - miny) * sc + y0 + 10) for p in st]
                if len(dpts) >= 2:
                    draw.line(dpts, fill=(18, 24, 38), width=2)
    else:
        for pid in PROFILES:
            doc_path = ROOT / 'profiles' / pid / 'document.json'
            if doc_path.is_file():
                doc = json.loads(doc_path.read_text(encoding='utf-8'))
                doc.get('symbols', {}).pop('→', None)
                doc_path.write_text(json.dumps(doc, ensure_ascii=False))
        draw.text((16, 36), 'Fewer than 4 valid arrows -> fallback to constructed symbol_paths', fill=(180, 40, 40))

    img.save(qa_path)
    print(f'Arrows extracted: {len(chosen)} (QA saved to {qa_path})')


def _harvest_clean_glyphs(raw_rows: list[dict], trans_map: dict[str, str], verifier) -> dict[str, list[np.ndarray]]:
    targets = set(CHARS) - set("_.?!,'\"- ")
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

    # Prioritize bands that actually contain digits or capitals
    def _band_prio(item):
        lbl = item[2]
        has_dig = any(c.isdigit() for c in lbl)
        has_cap = any(c in 'RVAECLMIWKFHBGJNOPQSTUWXYZ' for c in lbl)
        return (0 if has_dig else (1 if has_cap else 2), len(lbl))

    parsed.sort(key=_band_prio)

    cands = []
    seen_hashes = set()
    for bid, pdf, lbl, strokes in parsed:
        sc = scale_by_pdf.get(pdf, 4.2 / med_h_global)
        for gap_th in (0.7, 1.4):
            for cl in cluster_strokes_by_gap(strokes, gap_thresh=gap_th):
                if not cl or len(cl) > 3:
                    continue
                cl_pts = [x['pts'] for x in cl]
                all_p = [p for s in cl_pts for p in s]
                raw_w = max(p[0] for p in all_p) - min(p[0] for p in all_p)
                raw_h = max(p[1] for p in all_p) - min(p[1] for p in all_p)
                if raw_h * sc < 1.8 or not (0.14 <= raw_w / max(raw_h, 0.1) <= 1.35):
                    continue
                seq, _, _, _ = encode_luhman_sequence(cl_pts, sc, level=False)
                if not (4 <= len(seq) <= 44):
                    continue
                sig = hashlib.sha1(np.array(seq, dtype=np.float32).tobytes()).hexdigest()[:12]
                if sig in seen_hashes:
                    continue
                seen_hashes.add(sig)
                cands.append(np.array(seq, dtype=np.float32))
    print(f'Candidate single-glyph crops (aspect-filtered): {len(cands)}', flush=True)

    bank: dict[str, list[np.ndarray]] = {ch: [] for ch in targets}
    rng = random.Random(101)
    core_needed = list('0123456789RVAECLMIWKFHB')

    inner = getattr(verifier.model, 'model', None)
    for b_idx, i in enumerate(range(0, len(cands), 128)):
        if all(len(bank[c]) >= 22 for c in core_needed):
            break
        chunk = cands[i:i + 128]
        imgs = [render_strokes_for_ocr(s) for s in chunk]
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
            probs = verifier.model(batch).softmax(-1)
            ar_preds, confs = verifier.model.tokenizer.decode(probs)

        ar_hits = []
        for v_pos, ((j, _), ap, conf_t) in enumerate(zip(valid, ar_preds, confs)):
            aps = ap.strip()
            mc = float(conf_t.mean()) if len(conf_t) else 0.0
            cap = 30 if (aps.isdigit() or aps.isupper()) else 12
            if len(aps) == 1 and aps in bank and mc >= 0.88 and len(bank[aps]) < cap:
                ar_hits.append((v_pos, j, aps))

        if not ar_hits:
            continue

        nar_preds = [h[2] for h in ar_hits]
        if inner is not None and hasattr(inner, 'decode_ar'):
            sub = torch.stack([tensors[h[0]] for h in ar_hits], 0)
            try:
                inner.decode_ar = False
                inner.refine_iters = 0
                with torch.inference_mode():
                    nar_probs = verifier.model(sub).softmax(-1)
                    nar_preds, _ = verifier.model.tokenizer.decode(nar_probs)
            finally:
                inner.decode_ar = True
                inner.refine_iters = 1

        for (_, j, aps), np_str in zip(ar_hits, nar_preds):
            nps = np_str.strip()
            if aps != nps:
                continue
            cap = 30 if (aps.isdigit() or aps.isupper()) else 12
            if len(bank[aps]) >= cap:
                continue
            seq_arr = chunk[j]
            if not _passes_glyph_geometry(aps, seq_arr):
                continue
            is_tall = aps.isdigit() or aps.isupper() or aps in 'tbdhklyf'
            th = rng.uniform(5.85, 6.55) if is_tall else rng.uniform(3.95, 4.45)
            norm_list, _, _ = _rescale_seq_height(seq_arr.tolist(), th)
            bank[aps].append(np.array(norm_list, dtype=np.float32))
        if (b_idx + 1) % 8 == 0:
            print(f'  scanned {min(len(cands), (b_idx + 1) * 128)}/{len(cands)} crops...', flush=True)

    # Harvest clean real '.' and '-' from word_bank_v7 if present, else crisp primitives
    bank['.'] = []
    bank['-'] = []
    return bank


def _compose_token(tok_str: str, bank: dict[str, list[np.ndarray]], rng: random.Random) -> np.ndarray | None:
    is_num = _is_pure_number(tok_str)
    word_h = rng.uniform(5.85, 6.45)
    parts = []
    for ch in tok_str:
        cands = bank.get(ch)
        if not cands:
            return None
        raw = rng.choice(cands)
        m = _measure_seq(raw)
        if m and ch not in ('.', '-') and m['h'] > 0.5:
            is_tall = ch.isdigit() or ch.isupper() or ch in 'tbdhklyf'
            tgt_ch_h = word_h * (rng.uniform(0.94, 1.06) if is_tall else rng.uniform(0.62, 0.72))
            if is_num or abs(m['h'] - tgt_ch_h) > 0.8:
                rescaled, _, _ = _rescale_seq_height(raw.tolist(), tgt_ch_h)
                raw = np.array(rescaled, dtype=np.float32)
        parts.append((ch, raw))

    acc = np.array(parts[0][1], dtype=np.float32, copy=True)
    prev_ch = parts[0][0]
    for ch, arr in parts[1:]:
        if ch == '.' or prev_ch == '.':
            gap = rng.uniform(0.36, 0.52)
        elif prev_ch == '-':
            gap = rng.uniform(0.45, 0.65)
        else:
            gap = rng.uniform(0.42, 0.70) if ch.isalnum() and prev_ch.isalnum() else rng.uniform(0.48, 0.75)

        if ch == '.':
            l_pos, _, _, lx_max, l_base, (lx_end, ly_end) = PersonalStrokePen._decode_polylines(acc)
            r_pos, (rx0, ry0), rx_min, _, r_base, _ = PersonalStrokePen._decode_polylines(arr)
            # Median bottom of non-tiny digit strokes (never hang dot off tall trailing stem)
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
        prev_ch = ch
    return acc


def _verify_v8_candidates(verifier, candidates: list[dict]) -> list[dict]:
    """Verify candidates through strict V8 AR + NAR PARSeq + geometric neatness gates."""
    kept = []
    inner = getattr(verifier.model, 'model', None)
    for i in range(0, len(candidates), 64):
        chunk = candidates[i:i + 64]
        imgs = [render_strokes_for_ocr(c['seq']) for c in chunk]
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
            ar_probs = verifier.model(batch).softmax(-1)
            ar_preds, confs = verifier.model.tokenizer.decode(ar_probs)
            nar_preds = ar_preds
            if inner is not None and hasattr(inner, 'decode_ar'):
                inner.decode_ar = False
                inner.refine_iters = 0
                nar_probs = verifier.model(batch).softmax(-1)
                nar_preds, _ = verifier.model.tokenizer.decode(nar_probs)
                inner.decode_ar = True
                inner.refine_iters = 1

        for (j, _), ap, np_str, conf_t in zip(valid, ar_preds, nar_preds, confs):
            lbl = chunk[j]['label']
            aps, nps = ap.strip(), np_str.strip()
            c_list = conf_t.tolist()
            mc = sum(c_list) / len(c_list) if c_list else 0.0
            minc = min(c_list) if c_list else 0.0
            passed, exact_case, _ = match_target(aps, lbl, mc, minc)
            if not passed or not exact_case:
                continue
            if _is_pure_number(lbl):
                if nps != lbl:
                    continue
                if stroke_neatness_score(chunk[j]['seq'], lbl) < -0.45:
                    continue
            else:
                if len(lbl) <= 4 and nps.lower() != lbl.lower():
                    continue
                if stroke_neatness_score(chunk[j]['seq'], lbl) < -0.65:
                    continue
            kept.append(chunk[j])
    return kept


def _render_qa_sheet(rows: list[dict], out_path: Path):
    rng = random.Random(2026)
    nums = [r for r in rows if _is_pure_number(r['label'])]
    syms = [r for r in rows if len(r['label']) == 1 or (any(c.isdigit() for c in r['label']) and any(c.isalpha() for c in r['label'])) or (len(r['label']) <= 4 and any(c.isupper() for c in r['label']))]
    sample = rng.sample(nums, min(27, len(nums))) + rng.sample(syms, min(18, len(syms)))
    cols, col_w, row_h = 3, 420, 68
    n_rows = max(1, (len(sample) + cols - 1) // cols)
    img = Image.new('RGB', (cols * col_w, 36 + n_rows * row_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((12, 8), f'V8 Numbers & Physics Tokens QA ({len(sample)} samples)', fill=(20, 60, 140))
    for idx, r in enumerate(sample):
        c, rr = idx % cols, idx // cols
        x0, y0 = c * col_w + 10, 36 + rr * row_h
        draw.rectangle([x0, y0, x0 + col_w - 16, y0 + row_h - 6], outline=(225, 225, 225))
        draw.text((x0 + 6, y0 + 4), repr(r['label']), fill=(20, 110, 40))
        paths = decode_luhman_sequence(r['seq'])
        pts = [p for st in paths for p in st]
        if pts:
            minx, miny = min(p[0] for p in pts), min(p[1] for p in pts)
            maxx, maxy = max(p[0] for p in pts), max(p[1] for p in pts)
            sc = min(28.0 / max(maxy - miny, 0.5), (col_w - 40) / max(maxx - minx, 0.5))
            for st in paths:
                dpts = [((p[0] - minx) * sc + x0 + 8, (p[1] - miny) * sc + y0 + 24) for p in st]
                if len(dpts) >= 2:
                    draw.line(dpts, fill=(18, 24, 38), width=2)
    img.save(out_path)


def main():
    v7_dir = ROOT / 'vector_dataset_v7'
    v6_dir = ROOT / 'vector_dataset_v6'
    raw_dir = ROOT / 'vector_dataset'
    out_dir = ROOT / 'vector_dataset_v8'
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = [json.loads(l) for l in (raw_dir / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    trans_map = {
        r['id']: r['label']
        for r in map(json.loads, (raw_dir / 'transcriptions.jsonl').read_text(encoding='utf-8').splitlines())
    }

    # 1. Re-extract un-squashed personal arrows into profile symbols
    _extract_and_fix_arrows(raw_rows, trans_map, out_dir / 'qa_v8_arrows.png')

    # 2. Load V7 dataset and purify existing numeric / single-char entries
    wb_v7 = [json.loads(l) for l in (v7_dir / 'word_bank_v7.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v7_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(2026)

    prose_wb = []
    num_single_cands = []
    for r in wb_v7:
        lbl = r['label']
        if _is_pure_number(lbl) or len(lbl) == 1:
            num_single_cands.append(r)
        else:
            prose_wb.append(r)

    normed_existing = []
    for r in num_single_cands:
        lbl = r['label']
        m = _measure_seq(r['seq'])
        if not m or m['h'] < 1.5:
            continue
        if len(lbl) == 1 and not _passes_glyph_geometry(lbl, r['seq']):
            continue
        seq_use, base_off, end_dy = r['seq'], r.get('base_off', 0.0), r.get('end_dy', 0.0)
        is_tall = _is_pure_number(lbl) or lbl.isupper() or lbl in 'tbdhklyf'
        if is_tall and not (5.2 <= m['h'] <= 7.2):
            seq_use, base_off, end_dy = _rescale_seq_height(seq_use, rng.uniform(5.8, 6.6))
        elif not is_tall and not (3.4 <= m['h'] <= 5.0):
            seq_use, base_off, end_dy = _rescale_seq_height(seq_use, rng.uniform(3.9, 4.5))
        normed_existing.append({**r, 'seq': seq_use, 'base_off': base_off, 'end_dy': end_dy})

    verified_existing = _verify_v8_candidates(verifier, normed_existing)
    print(f'Purified existing numeric/single-char: {len(num_single_cands)} -> {len(verified_existing)}')

    # 3. Harvest clean single digits, capitals & short math vars directly from raw_bands.jsonl
    bank = _harvest_clean_glyphs(raw_rows, trans_map, verifier)
    # Seed crisp '.' and '-' primitives + fill any sparse letters from wb_v7 prose fallback
    bank['.'].append(np.array([[0.0, 0.0, 1.0], [0.22, 0.06, 0.0], [0.0, -0.22, 0.0], [-0.22, 0.0, 0.0], [0.0, 0.16, 0.0]], dtype=np.float32))
    bank['-'].append(np.array([[0.0, 0.0, 1.0], [0.85, 0.03, 0.0], [0.85, -0.01, 0.0], [0.85, -0.03, 0.0]], dtype=np.float32))
    for r in verified_existing:
        lbl = r['label']
        if len(lbl) == 1 and lbl in bank and len(bank[lbl]) < 30:
            bank[lbl].append(np.array(r['seq'], dtype=np.float32))
    print('Harvested single digits:', {d: len(bank[d]) for d in '0123456789'})
    print('Harvested key caps/vars:', {c: len(bank[c]) for c in 'RVAECLMIWKwudmnsx'})

    harvested_entries = []
    for ch, arrs in bank.items():
        if ch in ('.', '-'):
            continue
        for k_i, arr in enumerate(arrs[:24]):
            seq_l = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]
            _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(arr)
            harvested_entries.append({
                'id': f'v8_glyph_{ord(ch)}_{k_i}',
                'label': ch,
                'seq': seq_l,
                'base_off': round(base_y, 4),
                'end_dy': round(end_y, 4),
            })

    # 4. Synthesize diverse numbers, decimals, negatives, and physics tokens from Timothy's clean glyphs
    key_numbers = [
        '3.82', '38.2', '0.55', '5.10', '18.67', '13.57', '223.6', '0.0387', '1.10', '0.82',
        '10.9', '27.3', '7.12', '0.461', '17.0', '219.3', '228.0', '0.533', '1.07', '0.004',
        '6.28', '3.77', '6.70', '5.50', '6.00', '12.0', '20.0', '30.0', '100', '200', '300',
        '400', '600', '60', '30', '80', '12', '24', '3.00', '2.00', '0.821', '0.73', '6.5',
        '1.2', '1.00', '5.00', '16.0', '-0.533', '-1.07', '-6.28', '-3.77', '-1.26', '-3.82',
    ]
    targets = key_numbers * 5
    for d in range(10):
        targets.extend([f'{d}.{d}', f'{d}{(d+3)%10}', f'0.{d}{(d+5)%10}'] * 2)
    for _ in range(360):
        kind = rng.choice(['int2', 'int3', 'dec1', 'dec2', 'dec3', 'dec4', 'neg2', 'neg3'])
        if kind == 'int2':
            targets.append(f'{rng.randint(10, 99)}')
        elif kind == 'int3':
            targets.append(f'{rng.randint(100, 999)}')
        elif kind == 'dec1':
            targets.append(f'{rng.randint(0, 9)}.{rng.randint(0, 9)}')
        elif kind == 'dec2':
            targets.append(f'{rng.randint(0, 99)}.{rng.randint(10, 99)}')
        elif kind == 'dec3':
            targets.append(f'0.{rng.randint(100, 999)}')
        elif kind == 'dec4':
            targets.append(f'{rng.randint(10, 99)}.{rng.randint(1, 9)}')
        elif kind == 'neg2':
            targets.append(f'-{rng.randint(0, 9)}.{rng.randint(10, 99)}')
        else:
            targets.append(f'-0.{rng.randint(100, 999)}')

    physics_tokens = [
        'VA', 'V2', 'R1', 'R2', 'R3', 'E1', 'E2', 'Em', 'i1', 'i2', 'i3',
        'wd1', 'wd2', 'w0', 'Imax', 'mA', 'uF', 'kV', 'ohm', 'Mohm',
        'CCW', 'LC', 'RL', 'RC', 'RLC', 'UB', 'Eb', 'ln', 'cm', 'rad',
        'flux', 'Term', 'Peak',
    ] * 4
    targets.extend(physics_tokens)

    synth_cands = []
    for idx_t, t in enumerate(targets):
        seq_arr = _compose_token(t, bank, rng)
        if seq_arr is None:
            continue
        seq_list = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in seq_arr]
        _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(seq_arr)
        synth_cands.append({
            'id': f'v8_syn_{idx_t}_{t}',
            'label': t,
            'seq': seq_list,
            'base_off': round(base_y, 4),
            'end_dy': round(end_y, 4),
        })

    verified_synth = _verify_v8_candidates(verifier, synth_cands)
    print(f'Synthesized {len(synth_cands)} numbers/tokens -> {len(verified_synth)} strictly verified (V8 AR+NAR+neatness)')

    full_wb = prose_wb + verified_existing + harvested_entries + verified_synth
    cnt = Counter(ch for w in full_wb for ch in w['label'])
    print(f'Total word_bank_v8 entries: {len(full_wb)}')
    for ch in '0123456789.-RVAECLMIWKw':
        print(f'  {ch!r}: {cnt[ch]}', end=' ')
    print()

    (out_dir / 'word_bank_v8.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in full_wb) + '\n', encoding='utf-8'
    )
    shutil.copy2(v6_dir / 'train_lines.jsonl', out_dir / 'train_lines.jsonl')
    shutil.copy2(v6_dir / 'val_lines.jsonl', out_dir / 'val_lines.jsonl')
    _render_qa_sheet(verified_existing + harvested_entries + verified_synth, out_dir / 'qa_v8_numbers_symbols.png')

    bundle_path = out_dir / 'train_bundle_v8.zip'
    models_dir = ROOT / 'models'
    if not (models_dir / 'model_weights.h5').is_file():
        models_dir = Path('models')
    img_files = sorted({r['image_file'] for r in tl if r.get('image_file')})
    v7_ckpt = ROOT / 'restore_v7' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir / 'word_bank_v8.jsonl', 'word_bank_v8.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(models_dir / 'model_weights.h5', 'model_weights.h5')
        zf.write(models_dir / 'mobilenet_v2.h5', 'mobilenet_v2.h5')
        if v7_ckpt.is_file():
            zf.write(v7_ckpt, 'personal_stroke_denoiser_v7.pt')
        for rel in img_files:
            p = raw_dir / rel
            if p.is_file():
                zf.write(p, rel)
    print(f'Built {bundle_path} ({bundle_path.stat().st_size / (1024 * 1024):.2f} MB)')


if __name__ == '__main__':
    main()
