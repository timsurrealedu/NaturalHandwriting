"""Build V3 Luhman-calibrated leveled line & full-coverage word-bank datasets."""
import json
import math
import random
import re
import statistics
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from PIL import Image, ImageDraw
from backend.neural import CHARS

ALLOWED = set(CHARS)


def load_known_labels():
    text = Path('.local/timothy_run/build_labeled_dataset.py').read_text(encoding='utf-8')
    labels = []
    for m in re.finditer(r"^\s*'[^']+'\s*:\s*'((?:[^'\\]|\\.)*)'", text, re.M):
        labels.append(m.group(1).replace("\\'", "'"))
    return labels


def normalize_text(s: str) -> str:
    s = s.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    s = s.replace('–', '-').replace('—', '-').replace('\n', ' ')
    return re.sub(r'\s+', ' ', s).strip()


def best_known_match(ocr_label: str, known_labels: list[str]) -> str:
    ocr_norm = normalize_text(ocr_label)
    best_r, best_l = 0.0, ocr_norm
    for kl in known_labels:
        kn = normalize_text(kl)
        r = SequenceMatcher(None, ocr_norm.lower(), kn.lower()).ratio()
        if r > best_r:
            best_r, best_l = r, kn
    if best_r >= 0.72 and abs(len(best_l) - len(ocr_norm)) <= max(8, int(0.25 * len(best_l))):
        return best_l
    return ocr_norm


def cluster_strokes_by_gap(strokes, gap_thresh=4.0):
    if not strokes:
        return []
    meta = []
    for st in strokes:
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        meta.append({'pts': st, 'minx': min(xs), 'maxx': max(xs), 'miny': min(ys), 'maxy': max(ys),
                     'xmid': 0.5 * (min(xs) + max(xs)), 'h': max(ys) - min(ys)})
    clusters = [[meta[0]]]
    cur_max_x = meta[0]['maxx']
    for m in meta[1:]:
        if m['minx'] - cur_max_x > gap_thresh:
            clusters.append([m])
            cur_max_x = m['maxx']
        else:
            clusters[-1].append(m)
            cur_max_x = max(cur_max_x, m['maxx'])
    return clusters


def strip_leading_artifacts(strokes, label):
    """Strip leading ↳ / L-arrow / circled-number OCR artifacts."""
    m = re.match(r'^(?:↳|→|->|L[,\.\-_7zs]|L\s+|[①②③④⑤⑥⑦⑧⑨])\s*(.+)$', label)
    if m:
        rest_label = m.group(1).strip()
        clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.0)
        if len(clusters) >= 2 and len(clusters[0]) <= 3:
            first_w = max(x['maxx'] for x in clusters[0]) - min(x['minx'] for x in clusters[0])
            if first_w < 26.0:
                return [x['pts'] for cl in clusters[1:] for x in cl], rest_label
    first_word = label.split(' ')[0] if label else ''
    if len(first_word) >= 3 and first_word.isalpha():
        clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
        if len(clusters) >= 2 and len(clusters[0]) <= 2:
            c0_w = max(x['maxx'] for x in clusters[0]) - min(x['minx'] for x in clusters[0])
            gap = min(x['minx'] for x in clusters[1]) - max(x['maxx'] for x in clusters[0])
            if c0_w < 18.0 and gap > 4.0:
                return [x['pts'] for cl in clusters[1:] for x in cl], label
    return strokes, label


def level_raw_strokes(strokes):
    """Apply Theil-Sen global slope removal (0.90 * slope) on raw PDF strokes before encoding."""
    if len(strokes) < 3:
        return strokes
    all_pts = [p for st in strokes for p in st]
    minx = min(p[0] for p in all_pts)
    maxx = max(p[0] for p in all_pts)
    if maxx - minx < 6.0:
        return strokes
    ys_all = sorted(p[1] for p in all_pts)
    core_h = max(1.0, ys_all[int(0.85 * (len(ys_all) - 1))] - ys_all[int(0.15 * (len(ys_all) - 1))])
    meta = []
    for st in strokes:
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        h = max(ys) - min(ys)
        if h >= 0.28 * core_h:
            meta.append((0.5 * (min(xs) + max(xs)), max(ys)))
    if len(meta) < 3:
        return strokes
    meta.sort(key=lambda t: t[0])
    slopes = []
    for i in range(len(meta)):
        for j in range(i + 1, len(meta)):
            dx = meta[j][0] - meta[i][0]
            if dx > 2.0:
                slopes.append((meta[j][1] - meta[i][1]) / dx)
    if not slopes:
        return strokes
    g_slope = max(-0.45, min(0.45, statistics.median(slopes)))
    return [[(p[0], p[1] - 0.90 * g_slope * (p[0] - minx)) for p in st] for st in strokes]


def _rdp(pts, eps=0.14):
    if len(pts) <= 2:
        return list(pts)
    ax, ay = pts[0]
    bx, by = pts[-1]
    abx, aby = bx - ax, by - ay
    ab_len = math.hypot(abx, aby)
    max_d, idx = -1.0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        d = math.hypot(px - ax, py - ay) if ab_len < 1e-6 else abs(abx * (ay - py) - (ax - px) * aby) / ab_len
        if d > max_d:
            max_d, idx = d, i
    if max_d > eps:
        return _rdp(pts[:idx + 1], eps)[:-1] + _rdp(pts[idx:], eps)
    return [pts[0], pts[-1]]


def resample_stroke(pts, eps=0.14, max_step=0.85):
    if len(pts) < 2:
        return pts
    simplified = _rdp(pts, eps=eps)
    out = [simplified[0]]
    for a, b in zip(simplified, simplified[1:]):
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        if dist > max_step:
            n_sub = int(math.ceil(dist / max_step))
            for k in range(1, n_sub):
                t = k / n_sub
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        out.append(b)
    return out


def encode_luhman_sequence(strokes, scale, level=True):
    """Encode raw PDF strokes (y-down) into Luhman (dx, dy, lift) with upward-positive dy."""
    st_use = level_raw_strokes(strokes) if level else strokes
    scaled = [[(p[0] * scale, p[1] * scale) for p in st] for st in st_use]
    resampled = [resample_stroke(st) for st in scaled]
    origin_x, origin_y = resampled[0][0]
    seq = []
    px, py = origin_x, origin_y
    for st in resampled:
        for p_idx, (nx, ny) in enumerate(st):
            dx = nx - px
            dy = -(ny - py)  # upward-positive dy
            lift = 1.0 if p_idx == 0 else 0.0
            seq.append([round(dx, 4), round(dy, 4), lift])
            px, py = nx, ny
    # Also compute baseline offset from origin_y (in Luhman y-down units) for clean word stitching
    all_y = [p[1] for st in resampled for p in st]
    base_y = statistics.median(max(p[1] for p in st) for st in resampled) if resampled else origin_y
    end_x, end_y = resampled[-1][-1]
    return seq, round(base_y - origin_y, 4), round(end_y - origin_y, 4), round(end_x - origin_x, 4)


def decode_luhman_sequence(seq):
    positions = []
    x, y = 0.0, 0.0
    current = []
    for dx, dy, lift in seq:
        x, y = x + float(dx), y - float(dy)
        if lift > 0.5:
            if len(current) > 1:
                positions.append(current)
            current = [(x, y)]
        else:
            current.append((x, y))
    if len(current) > 1:
        positions.append(current)
    return positions


def align_tokens_to_strokes(strokes, label):
    """Align whitespace-separated tokens to horizontal stroke groups when gaps are clean."""
    tokens = [t for t in label.split(' ') if t]
    if not tokens:
        return None
    if len(tokens) == 1:
        return [(strokes, tokens[0])]
    clusters = cluster_strokes_by_gap(strokes, gap_thresh=3.0)
    if len(clusters) < len(tokens):
        return None
    gaps = []
    for i in range(len(clusters) - 1):
        g = min(x['minx'] for x in clusters[i + 1]) - max(x['maxx'] for x in clusters[i])
        gaps.append((g, i))
    if len(gaps) < len(tokens) - 1:
        return None
    top_gaps = sorted(gaps, key=lambda t: t[0], reverse=True)[:len(tokens) - 1]
    other_gaps = [g for g, _ in gaps if (g, _) not in top_gaps]
    min_word_gap = min(g for g, _ in top_gaps)
    med_intra = statistics.median(other_gaps) if other_gaps else 1.0
    if min_word_gap < max(3.2, 1.50 * max(0.4, med_intra)):
        return None
    split_indices = sorted(idx for _, idx in top_gaps)
    bounds = [0] + [i + 1 for i in split_indices] + [len(clusters)]
    groups = [[x['pts'] for cl in clusters[a:b] for x in cl] for a, b in zip(bounds, bounds[1:])]
    if len(groups) != len(tokens):
        return None
    # Verify per-token stroke density so a shifted non-CHARS token never misaligns the rest of the line,
    # while allowing mixed math/symbol tokens in the same line not to block clean CHARS words.
    valid_count = 0
    for grp, tok in zip(groups, tokens):
        spc = len(grp) / max(1, len(tok))
        if 0.30 <= spc <= 4.0:
            valid_count += 1
        elif all(c in ALLOWED for c in tok):
            return None
    if valid_count < max(1, int(math.ceil(0.60 * len(tokens)))):
        return None
    return list(zip(groups, tokens))


def render_contact_sheet(samples, out_path: Path, title: str):
    row_h = 68
    w = 1280
    h = 36 + len(samples) * row_h
    sheet = Image.new('RGB', (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), title, fill=(30, 60, 140))
    for i, (seq, label) in enumerate(samples):
        y0 = 32 + i * row_h
        draw.line([(0, y0), (w, y0)], fill=(230, 230, 230), width=1)
        paths = decode_luhman_sequence(seq)
        pts = [p for path in paths for p in path]
        if pts:
            minx, miny = min(p[0] for p in pts), min(p[1] for p in pts)
            maxx, maxy = max(p[0] for p in pts), max(p[1] for p in pts)
            sc = min(32.0 / max(maxy - miny, 0.5), 540.0 / max(maxx - minx, 1.0))
            for path in paths:
                dpts = [((p[0] - minx) * sc + 16, (p[1] - miny) * sc + y0 + 26) for p in path]
                if len(dpts) >= 2:
                    draw.line(dpts, fill=(18, 24, 38), width=2)
        draw.text((16, y0 + 4), f'[{len(label):2d}ch, {len(seq):3d}pts] {label}', fill=(20, 90, 40))
    sheet.save(out_path)


BAD_LINE_SUBSTRINGS = (
    'Shirman', 'Jiangguan', 'pernofosor', 'n-1 x smallest',
    'Number of ways in which the event occurs', 'Ranks 1 2 3',
    'total number of possible outcomes', 'Jumlah permutasi dari set n elemen sama dengan n!',
    'Pemilihan tahu terurut',
)


def is_clean_line(strokes, label):
    if not (5 <= len(label) <= 95 and len(strokes) >= 4):
        return False
    if label.strip() == 'Access' or any(b in label for b in BAD_LINE_SUBSTRINGS):
        return False
    if '*' in label:
        return False
    max_h = max(max(p[1] for p in st) - min(p[1] for p in st) for st in strokes)
    if max_h > 30.0:
        return False
    if re.match(r'^\d+\s+[A-Za-z]', label):
        c0_h = max(p[1] for p in strokes[0]) - min(p[1] for p in strokes[0])
        c0_w = max(p[0] for p in strokes[0]) - min(p[0] for p in strokes[0])
        if c0_h > 15.0 or c0_w > 15.0:
            return False
    spc = len(strokes) / max(1, len(label.replace(' ', '')))
    return 0.50 <= spc <= 2.6


def main():
    raw_dir = Path('.local/timothy_run/vector_dataset')
    out_dir = Path('.local/timothy_run/vector_dataset_v3')
    out_dir.mkdir(parents=True, exist_ok=True)

    known_labels = load_known_labels()
    trans_map = {
        r['id']: r['label']
        for r in map(json.loads, (raw_dir / 'transcriptions.jsonl').read_text(encoding='utf-8').splitlines())
    }
    raw_rows = [json.loads(l) for l in (raw_dir / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines()]

    # Measure per-PDF median core height across clean bands
    heights_by_pdf = {}
    parsed_bands = []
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
        parsed_bands.append({'id': bid, 'pdf': pdf, 'image_file': r['image_file'], 'label': lbl, 'strokes': strokes})
        if all(c in ALLOWED for c in lbl) and is_clean_line(strokes, lbl):
            ys = sorted(p[1] for st in strokes for p in st)
            if len(ys) >= 20:
                core_h = ys[int(0.90 * len(ys))] - ys[int(0.10 * len(ys))]
                if core_h > 2.0:
                    heights_by_pdf.setdefault(pdf, []).append(core_h)

    global_med_h = statistics.median(h for hs in heights_by_pdf.values() for h in hs)
    scale_by_pdf = {pdf: 4.2 / statistics.median(hs) for pdf, hs in heights_by_pdf.items()}
    print('Parsed non-SKIP bands:', len(parsed_bands), '| global_med_h:', round(global_med_h, 2))

    # Hold out 20 diverse full CHARS lines for val_lines.jsonl BEFORE building train_lines or word_bank
    rng = random.Random(42)
    full_candidates = [
        b for b in parsed_bands
        if all(c in ALLOWED for c in b['label']) and is_clean_line(b['strokes'], b['label']) and len(b['label']) >= 14
    ]
    rng.shuffle(full_candidates)
    val_bands = full_candidates[:20]
    val_ids = {b['id'] for b in val_bands}

    val_lines = []
    for b in val_bands:
        sc = scale_by_pdf.get(b['pdf'], 4.2 / global_med_h)
        seq, _, _, _ = encode_luhman_sequence(b['strokes'], sc, level=True)
        ppc = len(seq) / max(1, len(b['label']))
        if 4.5 <= ppc <= 15.5:
            val_lines.append({'id': b['id'], 'pdf': b['pdf'], 'image_file': b['image_file'], 'label': b['label'], 'seq': seq})

    train_lines = []
    word_bank = []
    seen_words = set()

    for b in parsed_bands:
        if b['id'] in val_ids:
            continue
        sc = scale_by_pdf.get(b['pdf'], 4.2 / global_med_h)
        lbl = b['label']
        strokes = b['strokes']

        # Full clean line
        if all(c in ALLOWED for c in lbl) and is_clean_line(strokes, lbl):
            seq, _, _, _ = encode_luhman_sequence(strokes, sc, level=True)
            ppc = len(seq) / max(1, len(lbl))
            if 4.5 <= ppc <= 15.5:
                train_lines.append({'id': b['id'], 'pdf': b['pdf'], 'image_file': b['image_file'], 'label': lbl, 'seq': seq})

        # Token-level alignment across ALL non-SKIP bands
        aligned = align_tokens_to_strokes(strokes, lbl)
        if not aligned:
            continue

        # 1) Extract clean single words & numbers into word_bank
        for t_idx, (w_strokes, tok) in enumerate(aligned):
            if len(tok) < 2 or not all(c in ALLOWED for c in tok):
                continue
            if any(bad in tok for bad in ('*', 'Shirman', 'Jiangguan', 'pernofosor')):
                continue
            if not (0.50 <= len(w_strokes) / len(tok) <= 3.0):
                continue
            # Check bounding-box proportions
            all_pts = [p for st in w_strokes for p in st]
            w_luh = (max(p[0] for p in all_pts) - min(p[0] for p in all_pts)) * sc
            h_luh = (max(p[1] for p in all_pts) - min(p[1] for p in all_pts)) * sc
            if h_luh > 13.0 or not (1.0 <= w_luh / len(tok) <= 6.8):
                continue
            seq, base_off, end_dy, end_dx = encode_luhman_sequence(w_strokes, sc, level=False)
            ppc = len(seq) / len(tok)
            if not (4.5 <= ppc <= 15.5):
                continue
            key = (b['id'], t_idx, tok)
            if key not in seen_words:
                seen_words.add(key)
                word_bank.append({
                    'id': f"{b['id']}_w{t_idx:02d}",
                    'label': tok,
                    'seq': seq,
                    'base_off': base_off,
                    'end_dy': end_dy,
                    'end_dx': end_dx,
                })

        # 2) Extract contiguous multi-word CHARS-only runs (2..8 tokens) from mixed bands
        n_tok = len(aligned)
        if n_tok >= 2 and not all(c in ALLOWED for c in lbl):
            i = 0
            while i < n_tok:
                if all(c in ALLOWED for c in aligned[i][1]):
                    j = i
                    while j < n_tok and all(c in ALLOWED for c in aligned[j][1]) and (j - i) < 8:
                        j += 1
                    if j - i >= 2:
                        sub_lbl = ' '.join(aligned[k][1] for k in range(i, j))
                        sub_st = [st for k in range(i, j) for st in aligned[k][0]]
                        if 6 <= len(sub_lbl) <= 85 and is_clean_line(sub_st, sub_lbl):
                            seq, _, _, _ = encode_luhman_sequence(sub_st, sc, level=True)
                            ppc = len(seq) / len(sub_lbl)
                            if 4.5 <= ppc <= 15.5:
                                train_lines.append({
                                    'id': f"{b['id']}_r{i}_{j}",
                                    'pdf': b['pdf'],
                                    'image_file': b['image_file'],
                                    'label': sub_lbl,
                                    'seq': seq,
                                })
                    i = j + 1
                else:
                    i += 1

    print(f'V3 base -> train_lines={len(train_lines)}, word_bank={len(word_bank)}, val_lines={len(val_lines)}')

    # Synthesize period-decimal numbers from Timothy's comma-decimals (e.g. 0,54 -> 0.54, -0,947 -> -0.947)
    # and negative-number variants by prepending Timothy's real minus '-' stroke
    synth_decimals = []
    minus_strokes = None
    for w in word_bank:
        if w['label'].startswith('-') and len(w['label']) >= 2 and w['label'][1].isdigit():
            # First stroke of '-1' or '-30' is Timothy's real horizontal minus bar
            pts0 = []
            x, y = 0.0, 0.0
            for dx, dy, lift in w['seq']:
                x += dx; y -= dy
                if lift > 0.5 and pts0:
                    break
                pts0.append((x, y))
            if len(pts0) >= 2 and (max(p[0] for p in pts0) - min(p[0] for p in pts0)) > 0.8:
                minus_strokes = pts0
                break

    for w in list(word_bank):
        lbl = w['label']
        if re.match(r'^-?\d+,\d+$', lbl):
            dot_lbl = lbl.replace(',', '.')
            # Convert comma stroke (a short near-vertical stroke after integer digits) into a crisp dot
            # by trimming its vertical tail to 0.18 of its height at its top point
            seq_copy = [list(s) for s in w['seq']]
            # Find stroke boundaries
            stroke_starts = [idx for idx, s in enumerate(seq_copy) if s[2] > 0.5]
            if len(stroke_starts) >= 2:
                # Locate the comma stroke by finding the lowest-starting small stroke
                best_si = None
                best_score = -1e9
                for si_i, start_idx in enumerate(stroke_starts):
                    end_idx = stroke_starts[si_i + 1] if si_i + 1 < len(stroke_starts) else len(seq_copy)
                    if 2 <= (end_idx - start_idx) <= 8:
                        # Compute y-center relative to origin
                        cy = -sum(s[1] for s in seq_copy[:start_idx + 1])
                        if cy > best_score:
                            best_score = cy
                            best_si = (start_idx, end_idx)
                if best_si is not None:
                    s_i, e_i = best_si
                    for k in range(s_i + 1, e_i):
                        seq_copy[k][0] *= 0.25
                        seq_copy[k][1] *= 0.20
                    synth_decimals.append({
                        'id': w['id'] + '_dot',
                        'label': dot_lbl,
                        'seq': seq_copy,
                        'base_off': w['base_off'],
                        'end_dy': w['end_dy'],
                        'end_dx': w['end_dx'],
                    })

    word_bank.extend(synth_decimals)

    synth_neg = []
    if minus_strokes is not None:
        m_minx = min(p[0] for p in minus_strokes)
        m_maxx = max(p[0] for p in minus_strokes)
        m_midy = 0.5 * (min(p[1] for p in minus_strokes) + max(p[1] for p in minus_strokes))
        m_pts = [(p[0] - m_minx, p[1] - m_midy) for p in minus_strokes]
        m_w = max(0.8, m_maxx - m_minx)
        for w in list(word_bank):
            lbl = w['label']
            if re.match(r'^\d+(?:\.\d+)?$', lbl) and len(synth_neg) < 25:
                # Prepend minus bar at mid-height (base_off - 1.8) with a pen-lift jump to the number
                mid_y_off = max(1.0, float(w.get('base_off', 3.5)) * 0.52)
                m_seq = []
                px, py = 0.0, 0.0
                for idx_p, (mx, my) in enumerate(m_pts):
                    m_seq.append([round(mx - px, 4), round(-(my - py), 4), 1.0 if idx_p == 0 else 0.0])
                    px, py = mx, my
                # Jump from end of minus to start of number
                w_seq = [list(s) for s in w['seq']]
                w_seq[0][0] = round(m_w + 0.9 - px, 4)
                w_seq[0][1] = round(-(-mid_y_off - py), 4)
                w_seq[0][2] = 1.0
                synth_neg.append({
                    'id': w['id'] + '_neg',
                    'label': '-' + lbl,
                    'seq': m_seq + w_seq,
                    'base_off': round(mid_y_off + float(w.get('base_off', 3.5)), 4),
                    'end_dy': w['end_dy'],
                    'end_dx': round(m_w + 0.9 + float(w['end_dx']), 4),
                })
    word_bank.extend(synth_neg)

    print(f'V3 after decimal/neg synth -> train_lines={len(train_lines)}, word_bank={len(word_bank)} (+{len(synth_decimals)} dot-dec, +{len(synth_neg)} neg), val_lines={len(val_lines)}')

    cov = Counter(ch for r in (train_lines + word_bank) for ch in r['label'])
    print('UPPERCASE coverage:', {u: cov[u] for u in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'})
    print('DIGIT/PUNCT coverage:', {d: cov[d] for d in '0123456789.-?!,\'"'})
    print('RARE lowercase:', {c: cov[c] for c in 'qxzjvwk'})

    (out_dir / 'train_lines.jsonl').write_text('\n'.join(json.dumps(r) for r in train_lines) + '\n', encoding='utf-8')
    (out_dir / 'word_bank.jsonl').write_text('\n'.join(json.dumps(r) for r in word_bank) + '\n', encoding='utf-8')
    (out_dir / 'val_lines.jsonl').write_text('\n'.join(json.dumps(r) for r in val_lines) + '\n', encoding='utf-8')

    # Render QA contact sheets
    rare_words = [w for w in word_bank if any(c.isupper() or c.isdigit() or c in '.-' for c in w['label'])]
    qa_w = rng.sample(rare_words, min(30, len(rare_words)))
    render_contact_sheet([(w['seq'], w['label']) for w in qa_w], out_dir / 'qa_v3_words.png', 'V3 Word Bank QA (Capitals & Numbers)')
    qa_p = rng.sample(train_lines, min(25, len(train_lines)))
    render_contact_sheet([(p['seq'], p['label']) for p in qa_p], out_dir / 'qa_v3_phrases.png', 'V3 Train Lines & Sub-Phrases QA')
    target_words = [
        w for w in word_bank
        if any(w['label'].startswith(c) for c in ('M', 'K', 'A', 'I'))
        or '.' in w['label']
        or w['label'].startswith('-')
    ]
    qa_t = rng.sample(target_words, min(25, len(target_words)))
    render_contact_sheet([(w['seq'], w['label']) for w in qa_t], out_dir / 'qa_v3_targets.png', 'V3 Targets QA (M, K, A, I, Decimals, Dashes)')
    print('Rendered qa_v3_words.png, qa_v3_phrases.png, and qa_v3_targets.png')


if __name__ == '__main__':
    main()
