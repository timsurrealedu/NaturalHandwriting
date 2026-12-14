"""Build Luhman-calibrated vector stroke training/val datasets and personal symbols."""
import json
import math
import random
import re
import statistics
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


def cluster_strokes_by_gap(strokes, gap_thresh=5.0):
    if not strokes:
        return []
    meta = []
    for st in strokes:
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        meta.append({'pts': st, 'minx': min(xs), 'maxx': max(xs), 'miny': min(ys), 'maxy': max(ys)})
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
    m = re.match(r'^(?:↳|→|->|L[,\.\-_7zs]|L\s+|[①②③④⑤])\s*(.+)$', label)
    if m:
        rest_label = m.group(1).strip()
        clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.0)
        if len(clusters) >= 2 and len(clusters[0]) <= 3:
            first_w = max(x['maxx'] for x in clusters[0]) - min(x['minx'] for x in clusters[0])
            if first_w < 26.0:
                return [x['pts'] for cl in clusters[1:] for x in cl], rest_label
    # Also strip an unlabelled leading small arrow/bullet if first word is >= 3 chars and cluster[0] is tiny & isolated
    first_word = label.split(' ')[0] if label else ''
    if len(first_word) >= 3 and first_word.isalpha():
        clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
        if len(clusters) >= 2 and len(clusters[0]) <= 2:
            c0_w = max(x['maxx'] for x in clusters[0]) - min(x['minx'] for x in clusters[0])
            gap = min(x['minx'] for x in clusters[1]) - max(x['maxx'] for x in clusters[0])
            if c0_w < 18.0 and gap > 4.0:
                return [x['pts'] for cl in clusters[1:] for x in cl], label
    return strokes, label


def split_clean_sublines(strokes, label):
    """Extract CHARS-only segments when a line has a clear delimiter like ' -> ' or ' → ' or ': '."""
    if all(c in ALLOWED for c in label):
        return [(strokes, label)]

    results = []
    for delim in (' → ', ' -> '):
        if delim in label:
            parts = label.split(delim, 1)
            left_lbl, right_lbl = parts[0].strip(), parts[1].strip()
            clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
            if len(clusters) >= 3:
                frac = len(left_lbl) / max(1, len(label))
                tmin = min(x['minx'] for cl in clusters for x in cl)
                tmax = max(x['maxx'] for cl in clusters for x in cl)
                target_x = tmin + frac * (tmax - tmin)
                best_idx, best_dist = None, 1e9
                for i in range(1, len(clusters) - 1):
                    if len(clusters[i]) <= 3:
                        cx = 0.5 * (min(x['minx'] for x in clusters[i]) + max(x['maxx'] for x in clusters[i]))
                        w = max(x['maxx'] for x in clusters[i]) - min(x['minx'] for x in clusters[i])
                        if w < 28.0 and abs(cx - target_x) < best_dist:
                            best_dist = abs(cx - target_x)
                            best_idx = i
                if best_idx is not None and best_dist < 85.0:
                    if len(left_lbl) >= 5 and all(c in ALLOWED for c in left_lbl):
                        results.append(([x['pts'] for cl in clusters[:best_idx] for x in cl], left_lbl))
                    if len(right_lbl) >= 5 and all(c in ALLOWED for c in right_lbl):
                        # Guard against arrow split into 2 clusters
                        r_start = best_idx + 1
                        if r_start + 1 < len(clusters) and len(clusters[r_start]) == 1:
                            w_next = max(x['maxx'] for x in clusters[r_start]) - min(x['minx'] for x in clusters[r_start])
                            if w_next < 12.0:
                                r_start += 1
                        results.append(([x['pts'] for cl in clusters[r_start:] for x in cl], right_lbl))
                    if results:
                        return results

    m = re.match(r'^([A-Za-z]{2,15})\s*:\s*(.+)$', label)
    if m:
        rest = m.group(2).strip()
        if len(rest) >= 8 and all(c in ALLOWED for c in rest):
            clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
            if len(clusters) >= 3:
                if len(clusters[1]) <= 2 and (max(x['maxx'] for x in clusters[1]) - min(x['minx'] for x in clusters[1])) < 10.0:
                    return [([x['pts'] for cl in clusters[2:] for x in cl], rest)]
                elif len(clusters[0]) <= 8:
                    last_two = clusters[0][-2:]
                    if all((x['maxx'] - x['minx']) < 6.0 and (x['maxy'] - x['miny']) < 6.0 for x in last_two):
                        return [([x['pts'] for cl in clusters[1:] for x in cl], rest)]

    # Extract clean prefix before '(' AND clean interior of '(...)' when horizontal clusters align
    if '(' in label and ')' in label:
        m_paren = re.match(r'^([^(]*?)\(([^)]+)\)(.*)$', label)
        if m_paren:
            prefix = m_paren.group(1).strip()
            inside = m_paren.group(2).strip()
            clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
            if len(clusters) >= 4:
                tmin = min(x['minx'] for cl in clusters for x in cl)
                tmax = max(x['maxx'] for cl in clusters for x in cl)
                def find_paren_cluster(target_char_pos, min_i=0):
                    tx = tmin + (target_char_pos / max(1, len(label))) * (tmax - tmin)
                    best_i, best_d = None, 1e9
                    for i in range(min_i, len(clusters)):
                        if len(clusters[i]) <= 2:
                            w = max(x['maxx'] for x in clusters[i]) - min(x['minx'] for x in clusters[i])
                            cx = 0.5 * (min(x['minx'] for x in clusters[i]) + max(x['maxx'] for x in clusters[i]))
                            if w < 12.0 and abs(cx - tx) < best_d:
                                best_d = abs(cx - tx)
                                best_i = i
                    return best_i if best_d < 70.0 else None

                open_pos = label.find('(')
                close_pos = label.find(')', open_pos)
                open_i = find_paren_cluster(open_pos, 1)
                close_i = find_paren_cluster(close_pos, (open_i + 1) if open_i is not None else 2)
                if open_i is not None and len(prefix) >= 10 and all(c in ALLOWED for c in prefix):
                    results.append(([x['pts'] for cl in clusters[:open_i] for x in cl], prefix))
                if open_i is not None and close_i is not None and close_i > open_i + 1 and len(inside) >= 10 and all(c in ALLOWED for c in inside):
                    results.append(([x['pts'] for cl in clusters[open_i + 1:close_i] for x in cl], inside))
                if results:
                    return results

    # Split on '/' when surrounded by words (e.g. 'terungkap/diakses' or 'sistem / layanan')
    if '/' in label and label.count('/') == 1:
        left_lbl, right_lbl = [p.strip() for p in label.split('/', 1)]
        clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.0)
        if len(clusters) >= 3:
            slash_pos = label.find('/')
            tmin = min(x['minx'] for cl in clusters for x in cl)
            tmax = max(x['maxx'] for cl in clusters for x in cl)
            tx = tmin + (slash_pos / max(1, len(label))) * (tmax - tmin)
            best_i, best_d = None, 1e9
            for i in range(1, len(clusters) - 1):
                if len(clusters[i]) <= 2:
                    w = max(x['maxx'] for x in clusters[i]) - min(x['minx'] for x in clusters[i])
                    cx = 0.5 * (min(x['minx'] for x in clusters[i]) + max(x['maxx'] for x in clusters[i]))
                    if w < 14.0 and abs(cx - tx) < best_d:
                        best_d = abs(cx - tx)
                        best_i = i
            if best_i is not None and best_d < 65.0:
                if len(left_lbl) >= 10 and all(c in ALLOWED for c in left_lbl):
                    results.append(([x['pts'] for cl in clusters[:best_i] for x in cl], left_lbl))
                if len(right_lbl) >= 10 and all(c in ALLOWED for c in right_lbl):
                    results.append(([x['pts'] for cl in clusters[best_i + 1:] for x in cl], right_lbl))
                if results:
                    return results
    return results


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
        if ab_len < 1e-6:
            d = math.hypot(px - ax, py - ay)
        else:
            d = abs(abx * (ay - py) - (ax - px) * aby) / ab_len
        if d > max_d:
            max_d, idx = d, i
    if max_d > eps:
        left = _rdp(pts[:idx + 1], eps)
        right = _rdp(pts[idx:], eps)
        return left[:-1] + right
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


def encode_luhman_sequence(strokes, scale):
    scaled = [[(p[0] * scale, p[1] * scale) for p in st] for st in strokes]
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
    return seq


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
            minx = min(p[0] for p in pts)
            maxx = max(p[0] for p in pts)
            miny = min(p[1] for p in pts)
            maxy = max(p[1] for p in pts)
            sc = min(32.0 / max(maxy - miny, 0.5), 540.0 / max(maxx - minx, 1.0))
            for path in paths:
                dpts = [((p[0] - minx) * sc + 16, (p[1] - miny) * sc + y0 + 26) for p in path]
                if len(dpts) >= 2:
                    draw.line(dpts, fill=(18, 24, 38), width=2)
        draw.text((16, y0 + 4), f'[{len(label):2d}ch, {len(seq):3d}pts] {label}', fill=(20, 90, 40))
    sheet.save(out_path)


def extract_word_spans(strokes, label, min_chars=4):
    words = label.split(' ')
    if len(words) < 2:
        return []
    clusters = cluster_strokes_by_gap(strokes, gap_thresh=3.5)
    if len(clusters) < len(words):
        return []
    gaps = []
    for i in range(len(clusters) - 1):
        g = min(x['minx'] for x in clusters[i + 1]) - max(x['maxx'] for x in clusters[i])
        gaps.append((g, i))
    if len(gaps) < len(words) - 1:
        return []
    top_gaps = sorted(gaps, key=lambda t: t[0], reverse=True)[:len(words) - 1]
    other_gaps = [g for g, _ in gaps if (g, _) not in top_gaps]
    min_word_gap = min(g for g, _ in top_gaps)
    med_intra = statistics.median(other_gaps) if other_gaps else 1.0
    if min_word_gap < max(4.2, 1.65 * max(0.5, med_intra)):
        return []
    split_indices = sorted(idx for _, idx in top_gaps)
    bounds = [0] + [i + 1 for i in split_indices] + [len(clusters)]
    word_groups = [[x['pts'] for cl in clusters[a:b] for x in cl] for a, b in zip(bounds, bounds[1:])]
    if len(word_groups) != len(words):
        return []
    spans = []
    for i in range(len(words)):
        for j in range(i + 1, len(words) + 1):
            if i == 0 and j == len(words):
                continue
            sub_lbl = ' '.join(words[i:j])
            if len(sub_lbl) < min_chars:
                continue
            sub_strokes = [st for wg in word_groups[i:j] for st in wg]
            if len(sub_strokes) >= max(2, len(sub_lbl.replace(' ', '')) // 2):
                spans.append((sub_strokes, sub_lbl))
    return spans


def harvest_personal_symbols(raw_rows, trans_map):
    symbols = {}
    for r in raw_rows:
        lbl = normalize_text(trans_map.get(r['id'], ''))
        if not lbl or lbl == 'SKIP':
            continue
        strokes = r['strokes']
        for delim in (' → ', ' -> '):
            if delim in lbl:
                parts = lbl.split(delim, 1)
                clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
                if len(clusters) >= 3:
                    frac = len(parts[0]) / max(1, len(lbl))
                    tmin = min(x['minx'] for cl in clusters for x in cl)
                    tmax = max(x['maxx'] for cl in clusters for x in cl)
                    tx = tmin + frac * (tmax - tmin)
                    for cl in clusters[1:-1]:
                        if 1 <= len(cl) <= 2:
                            cx = 0.5 * (min(x['minx'] for x in cl) + max(x['maxx'] for x in cl))
                            w = max(x['maxx'] for x in cl) - min(x['minx'] for x in cl)
                            h = max(x['maxy'] for x in cl) - min(x['miny'] for x in cl)
                            if 8.0 <= w <= 26.0 and 3.0 <= h <= 16.0 and abs(cx - tx) < 40.0:
                                symbols.setdefault('→', []).append([x['pts'] for x in cl])
        if re.match(r'^[A-Za-z]{2,12}\s*:', lbl):
            clusters = cluster_strokes_by_gap(strokes, gap_thresh=4.5)
            if len(clusters) >= 3 and len(clusters[1]) == 2:
                w = max(x['maxx'] for x in clusters[1]) - min(x['minx'] for x in clusters[1])
                h = max(x['maxy'] for x in clusters[1]) - min(x['miny'] for x in clusters[1])
                if w < 6.0 and 4.0 <= h <= 14.0:
                    symbols.setdefault(':', []).append([x['pts'] for x in clusters[1]])
    normed = {}
    for sym, variants in symbols.items():
        normed[sym] = []
        for v in variants[:8]:
            pts = [p for st in v for p in st]
            minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
            miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
            w, h = max(1e-3, maxx - minx), max(1e-3, maxy - miny)
            normed[sym].append([[[round((p[0] - minx) / w, 4), round((p[1] - miny) / h, 4)] for p in st] for st in v])
    return normed


BAD_SUBSTRINGS = (
    'Shirman', 'Jiangguan', 'pernofosor', 'n-1 x smallest',
    'Number of ways in which the event occurs', 'Ranks 1 2 3',
    'total number of possible outcomes', 'Jumlah permutasi dari set n elemen sama dengan n!',
    'Pemilihan tahu terurut',
)


def is_clean_text_pair(strokes, label):
    """Filter out obvious OCR/symbol mismatches (e.g. equation remnants or circled headers)."""
    if not (5 <= len(label) <= 95 and len(strokes) >= 4):
        return False
    if label.strip() == 'Access' or any(b in label for b in BAD_SUBSTRINGS):
        return False
    if '*' in label:
        return False
    # Reject lines with circled numbers or boxed section numbers (large tall/wide stroke)
    max_h = max(max(p[1] for p in st) - min(p[1] for p in st) for st in strokes)
    if max_h > 30.0:
        return False
    # Reject leading circled digit (e.g. "2 Authorization" where first stroke is a big circle > 15pt)
    if re.match(r'^\d+\s+[A-Za-z]', label):
        c0_h = max(p[1] for p in strokes[0]) - min(p[1] for p in strokes[0])
        c0_w = max(p[0] for p in strokes[0]) - min(p[0] for p in strokes[0])
        if c0_h > 15.0 or c0_w > 15.0:
            return False
    # Reject stroke-to-char ratio anomalies
    spc = len(strokes) / max(1, len(label.replace(' ', '')))
    if not (0.55 <= spc <= 2.4):
        return False
    if sum(c.isalpha() for c in label) < 4:
        return False
    return True


def main():
    out_dir = Path('.local/timothy_run/vector_dataset')
    known_labels = load_known_labels()
    trans_map = {
        r['id']: r['label']
        for r in map(json.loads, (out_dir / 'transcriptions.jsonl').read_text(encoding='utf-8').splitlines())
    }
    raw_rows = [json.loads(l) for l in (out_dir / 'raw_bands.jsonl').read_text(encoding='utf-8').splitlines()]

    personal_syms = harvest_personal_symbols(raw_rows, trans_map)
    (out_dir / 'personal_symbols.json').write_text(json.dumps(personal_syms, ensure_ascii=False, indent=2))
    print('Harvested personal symbols:', {k: len(v) for k, v in personal_syms.items()})

    clean_lines = []
    for r in raw_rows:
        bid, pdf = r['id'], r['pdf']
        raw_lbl = normalize_text(trans_map.get(bid, 'SKIP'))
        if not raw_lbl or raw_lbl == 'SKIP':
            continue
        if pdf in ('Tugas Rangkuman.pdf', 'Untitled note (1).pdf', 'Untitled note (12).pdf'):
            raw_lbl = best_known_match(raw_lbl, known_labels)

        strokes, lbl = strip_leading_artifacts(r['strokes'], raw_lbl)
        for seg_strokes, seg_lbl in split_clean_sublines(strokes, lbl):
            seg_lbl = seg_lbl.strip()
            if all(c in ALLOWED for c in seg_lbl) and is_clean_text_pair(seg_strokes, seg_lbl):
                clean_lines.append({
                    'id': bid,
                    'pdf': pdf,
                    'image_file': r['image_file'],
                    'label': seg_lbl,
                    'strokes': seg_strokes,
                })

    print(f'Clean CHARS-only full lines/segments: {len(clean_lines)}')

    heights_by_pdf = {}
    for item in clean_lines:
        ys = sorted(p[1] for st in item['strokes'] for p in st)
        if len(ys) >= 20:
            core_h = ys[int(0.90 * len(ys))] - ys[int(0.10 * len(ys))]
            if core_h > 2.0:
                heights_by_pdf.setdefault(item['pdf'], []).append(core_h)
    global_med_h = statistics.median(h for hs in heights_by_pdf.values() for h in hs)
    scale_by_pdf = {pdf: 4.2 / statistics.median(hs) for pdf, hs in heights_by_pdf.items()}
    print('Global median core height (pt):', round(global_med_h, 2))

    rng = random.Random(42)
    shuffled = list(clean_lines)
    rng.shuffle(shuffled)
    val_items, train_items = [], []
    for item in shuffled:
        if len(val_items) < 20 and len(item['label']) >= 14:
            val_items.append(item)
        else:
            train_items.append(item)

    def to_record(item, strokes_override=None, label_override=None, suffix=''):
        st = strokes_override if strokes_override is not None else item['strokes']
        lbl = label_override if label_override is not None else item['label']
        sc = scale_by_pdf.get(item['pdf'], 4.2 / global_med_h)
        seq = encode_luhman_sequence(st, sc)
        pts_per_char = len(seq) / max(1, len(lbl))
        if not (4.0 <= pts_per_char <= 15.5):
            return None
        return {'id': item['id'] + suffix, 'pdf': item['pdf'], 'image_file': item['image_file'], 'label': lbl, 'seq': seq}

    val_records = [rec for it in val_items if (rec := to_record(it)) is not None]
    train_records = []
    aug_count = 0
    for it in train_items:
        rec = to_record(it)
        if rec is not None:
            train_records.append(rec)
        spans = extract_word_spans(it['strokes'], it['label'], min_chars=4)
        if len(spans) > 8:
            spans = rng.sample(spans, 8)
        for s_idx, (sub_st, sub_lbl) in enumerate(spans):
            srec = to_record(it, sub_st, sub_lbl, suffix=f'_sp{s_idx}')
            if srec is not None:
                train_records.append(srec)
                aug_count += 1

    print(f'Train records: {len(train_records)} ({len(train_items)} base + {aug_count} word-span augmentations)')
    print(f'Val records:   {len(val_records)}')

    all_dx = [s[0] for r in train_records for s in r['seq']]
    all_dy = [s[1] for r in train_records for s in r['seq']]
    mean_ppc = statistics.mean(len(r['seq']) / len(r['label']) for r in train_records)
    print(f'Encoded stats: mean pts/char={mean_ppc:.2f}, dx std={statistics.pstdev(all_dx):.3f}, dy std={statistics.pstdev(all_dy):.3f}')

    (out_dir / 'train_strokes.jsonl').write_text('\n'.join(json.dumps(r) for r in train_records) + '\n', encoding='utf-8')
    (out_dir / 'val_strokes.jsonl').write_text('\n'.join(json.dumps(r) for r in val_records) + '\n', encoding='utf-8')

    full_train = [r for r in train_records if '_sp' not in r['id']]
    qa_sample = rng.sample(full_train, min(50, len(full_train)))
    render_contact_sheet([(r['seq'], r['label']) for r in qa_sample[:25]], out_dir / 'qa_sheet_1.png', 'QA Sheet 1 (Cleaned)')
    render_contact_sheet([(r['seq'], r['label']) for r in qa_sample[25:50]], out_dir / 'qa_sheet_2.png', 'QA Sheet 2 (Cleaned)')
    render_contact_sheet([(r['seq'], r['label']) for r in val_records[:10]], out_dir / 'roundtrip_check.png', 'Round-Trip Check (Val)')
    print('Rendered updated QA sheets')


if __name__ == '__main__':
    main()
