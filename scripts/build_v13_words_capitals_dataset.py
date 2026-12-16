"""Build V13 dataset: clean capitals (P, H, E, F, ...) & evenly spaced multi-letter prose words, preserving V12 numbers."""
import json
import random
import shutil
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.ocr_verifier import get_verifier, stroke_neatness_score
from backend.personal_pen import PersonalStrokePen
from scripts.build_v8_numbers_symbols_dataset import _is_pure_number, _render_qa_sheet
from scripts.build_vector_training_data import decode_luhman_sequence

ROOT = Path('.local/timothy_run')


def _polylines_to_seq(polylines: list[list[tuple[float, float]]]) -> np.ndarray:
    rows = []
    px, py = 0.0, 0.0
    for poly in polylines:
        for idx, (nx, ny) in enumerate(poly):
            rows.append([nx - px, -(ny - py), 1.0 if idx == 0 else 0.0])
            px, py = nx, ny
    return np.array(rows, dtype=np.float32)


def _x_clusters(arr: np.ndarray):
    pos = decode_luhman_sequence(arr)
    if not pos:
        return [], 1.0
    pts = [p for st in pos for p in st]
    ys = sorted(p[1] for p in pts)
    core_h = max(0.5, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
    meta = []
    for i, st in enumerate(pos):
        sxs = [p[0] for p in st]
        sys_ = [p[1] for p in st]
        meta.append({
            'idx': i, 'st': st, 'minx': min(sxs), 'maxx': max(sxs),
            'miny': min(sys_), 'maxy': max(sys_),
            'w': max(sxs) - min(sxs), 'h': max(sys_) - min(sys_),
        })
    body = [m for m in meta if m['h'] >= 0.28 * core_h and not (m['h'] < 0.26 * core_h and m['w'] > 1.65 * max(m['h'], 0.02))]
    clusters = []
    for m in sorted(body, key=lambda item: item['minx']):
        if not clusters:
            clusters.append({'indices': [m['idx']], 'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w'])})
        else:
            prev = clusters[-1]
            ov = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
            contained = (m['minx'] >= prev['minx'] - 0.02 * core_h and m['maxx'] <= prev['maxx'] + 0.02 * core_h)
            if contained or ov >= 0.28 * min(prev['w'], max(0.05, m['w'])):
                prev['indices'].append(m['idx'])
                prev['minx'] = min(prev['minx'], m['minx'])
                prev['maxx'] = max(prev['maxx'], m['maxx'])
                prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
            else:
                clusters.append({'indices': [m['idx']], 'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w'])})
    if clusters:
        assigned = {i for c in clusters for i in c['indices']}
        for m in meta:
            if m['idx'] in assigned:
                continue
            xmid = 0.5 * (m['minx'] + m['maxx'])
            host = min(clusters, key=lambda c: abs(0.5 * (c['minx'] + c['maxx']) - xmid))
            host['indices'].append(m['idx'])
            host['minx'] = min(host['minx'], m['minx'])
            host['maxx'] = max(host['maxx'], m['maxx'])
            host['w'] = max(0.05, host['maxx'] - host['minx'])
        clusters.sort(key=lambda c: 0.5 * (c['minx'] + c['maxx']))
    return [(pos, cl) for cl in clusters], core_h


def _make_record(rid: str, label: str, arr: np.ndarray) -> dict:
    seq_l = [[round(float(a), 4), round(float(b), 4), float(c)] for a, b, c in arr]
    _, _, _, _, base_y, (_, end_y) = PersonalStrokePen._decode_polylines(arr)
    return {
        'id': rid,
        'label': label,
        'seq': seq_l,
        'base_off': round(float(base_y), 4),
        'end_dy': round(float(end_y), 4),
        'end_dx': 0.0,
    }


def main():
    v12_dir = ROOT / 'vector_dataset_v12'
    out_dir = ROOT / 'vector_dataset_v13'
    out_dir.mkdir(parents=True, exist_ok=True)

    wb_v12 = [json.loads(l) for l in (v12_dir / 'word_bank_v12.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    tl = [json.loads(l) for l in (v12_dir / 'train_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    vl = [json.loads(l) for l in (v12_dir / 'val_lines.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    vm = [json.loads(l) for l in (v12_dir / 'val_math_v12.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]

    verifier = get_verifier()
    rng = random.Random(202613)

    num_rows = []
    real_prose = []
    for r in wb_v12:
        rid, lbl = r['id'], r['label']
        if rid.startswith(('v8_', 'v10_', 'v11_', 'v12_')) or _is_pure_number(lbl):
            num_rows.append(r)
        elif lbl and any(c.isalpha() for c in lbl):
            real_prose.append(r)
        else:
            num_rows.append(r)

    # Filter real Flexcil prose words through PARSeq + V13 neatness (>= -0.95)
    clean_real = []
    dropped_real = 0
    seen_real = {}
    for r in real_prose:
        seen_real.setdefault(r['label'], []).append(r)

    for lbl, recs in seen_real.items():
        seqs = [np.array(r['seq'], dtype=np.float32) for r in recs]
        vers = verifier.verify_batch(seqs, lbl)
        for rec, ver in zip(recs, vers):
            if len(lbl) >= 2 and (not ver['passed'] or not ver['exact_case'] or ver['neatness'] < -0.95):
                dropped_real += 1
                continue
            if len(lbl) == 1 and ver['neatness'] < -0.80:
                dropped_real += 1
                continue
            clean_real.append(rec)

    print(f'Real prose kept: {len(clean_real)} (dropped {dropped_real} noisy/mislabeled)')

    # Extract clean single capital & lowercase glyphs and tails from verified clean words
    cap_bank: dict[str, list[np.ndarray]] = defaultdict(list)
    lower_char_bank: dict[str, list[np.ndarray]] = defaultdict(list)
    lower_bank: dict[str, list[np.ndarray]] = defaultdict(list)
    tail_bank: dict[str, list[np.ndarray]] = defaultdict(list)

    for rec in clean_real:
        lbl = rec['label']
        arr = np.array(rec['seq'], dtype=np.float32)
        if len(lbl) == 1 and lbl.isupper():
            cap_bank[lbl].append(arr)
            continue
        if lbl.islower() and lbl.isalpha():
            lower_bank[lbl].append(arr)
        if lbl.isalpha() and len(lbl) >= 2:
            cl_res, _ = _x_clusters(arr)
            if len(cl_res) == len(lbl) and len(lower_char_bank) <= 26:
                for ch_c, (pos, cl_c) in zip(lbl, cl_res):
                    if ch_c.islower() and len(lower_char_bank[ch_c]) < 24:
                        c_seq = _polylines_to_seq([pos[i] for i in sorted(cl_c['indices'])])
                        if len(c_seq) >= 3:
                            lower_char_bank[ch_c].append(c_seq)
        if len(lbl) >= 2 and lbl[0].isupper() and lbl[1:].islower() and lbl.isalpha():
            cl_res, _ = _x_clusters(arr)
            if len(cl_res) >= 2:
                pos, cl0 = cl_res[0]
                cap_seq = _polylines_to_seq([pos[i] for i in sorted(cl0['indices'])])
                if len(cap_seq) >= 3:
                    cap_bank[lbl[0]].append(cap_seq)
                tail_lbl = lbl[1:]
                if len(tail_lbl) >= 3:
                    tail_idxs = sorted(i for _, c in cl_res[1:] for i in c['indices'])
                    tail_seq = _polylines_to_seq([pos[i] for i in tail_idxs])
                    if len(tail_seq) >= 6:
                        tail_bank[tail_lbl].append(tail_seq)

    # Verify extracted single capitals with PARSeq
    verified_caps: dict[str, list[np.ndarray]] = defaultdict(list)
    for ch, arrs in sorted(cap_bank.items()):
        cands = arrs[:40]
        vers = verifier.verify_batch(cands, ch)
        for arr, ver in zip(cands, vers):
            if ver['pred'] == ch and ver['mean_conf'] >= 0.65 and ver['neatness'] >= -0.65:
                verified_caps[ch].append(arr)
        if not verified_caps[ch] and arrs:
            verified_caps[ch].extend(arrs[:3])
    print('Verified single capitals:', {ch: len(v) for ch, v in sorted(verified_caps.items())})

    # Verify extracted tails
    verified_tails: dict[str, list[np.ndarray]] = defaultdict(list)
    for tlbl, arrs in tail_bank.items():
        vers = verifier.verify_batch(arrs[:6], tlbl)
        for arr, ver in zip(arrs[:6], vers):
            if ver['passed'] and ver['neatness'] >= -0.60:
                verified_tails[tlbl].append(arr)
    for llbl, arrs in lower_bank.items():
        verified_tails[llbl].extend(arrs[:6])

    # Curated diverse word list (English + Indonesian) that can be composed from (cap + tail) or (subword + subword)
    target_cap_words = [
        # P (heavy coverage for P -> Prob, Perm, Pak, Pas, Poh, Pub, Pri, Pro, Pol, ...)
        'Probability', 'Permutasi', 'Peretas', 'Possibility', 'Possible', 'Positive', 'Perkalian',
        'Pengungkapan', 'Perusahaan', 'Password', 'Pihak', 'Pohon', 'Pake', 'Packet', 'Packets',
        'Process', 'Processes', 'Protocol', 'Policy', 'Policies', 'Public', 'Private', 'Problem',
        'Problems', 'Program', 'Programs', 'Project', 'Projects', 'Property', 'Properties',
        'Provide', 'Provides', 'Pattern', 'Patterns', 'Percent', 'Period', 'Point', 'Points',
        'Power', 'Powers', 'Practice', 'Predict', 'Present', 'Primary', 'Prime', 'Principle',
        'Priority', 'Product', 'Profile', 'Protect', 'Protection', 'Proves', 'Parameter',
        'Peluang', 'Perbandingan', 'Perbedaan', 'Perhitungan', 'Pertanyaan', 'Persamaan', 'Prinsip',
        # H
        'Hashing', 'Hash', 'Hardware', 'Hazard', 'Header', 'Height', 'Helper', 'Hidden',
        'History', 'Holder', 'Host', 'Hosts', 'Hybrid', 'Hypothesis', 'Hal', 'Hasil', 'Hukum',
        # E
        'Exposure', 'Encrypt', 'Encryption', 'Element', 'Elements', 'Elemen', 'Energy', 'Energi',
        'Engine', 'Entropy', 'Equal', 'Equation', 'Error', 'Errors', 'Estimate', 'Event', 'Events',
        'Example', 'Examples', 'Execute', 'Expected', 'Exponent', 'Exponential', 'Express',
        # F
        'False', 'Factor', 'Factors', 'Failure', 'Feature', 'Features', 'Field', 'Fields',
        'File', 'Files', 'Filter', 'Filters', 'Finite', 'Flow', 'Focus', 'Force', 'Forces',
        'Format', 'Formula', 'Formulas', 'Frame', 'Frequency', 'Function', 'Functions', 'Fungsi',
        # G, B, K, W, U, V
        'General', 'Given', 'Global', 'Graph', 'Graphs', 'Group', 'Groups', 'Guard', 'Galat',
        'Basic', 'Binary', 'Binomial', 'Block', 'Blocks', 'Border', 'Bound', 'Bounds', 'Branch', 'Buffer',
        'Kernel', 'Key', 'Keys', 'Konsekuensi', 'Kuartil', 'Kurtosis', 'Kalkulator', 'Kontrol', 'Kejadian',
        'Wire', 'Wireless', 'Window', 'Work', 'Worker', 'Weight', 'Weights', 'Width', 'Write',
        'User', 'Users', 'Uniform', 'Unique', 'Unit', 'Units', 'Update', 'Upper', 'Usage', 'Utility',
        'Value', 'Values', 'Variable', 'Variables', 'Variance', 'Vector', 'Vectors', 'Verify', 'Version',
        # A, C, D, I, L, M, N, O, R, S, T
        'Access', 'Active', 'Address', 'Agent', 'Algorithm', 'Alpha', 'Analysis', 'Answer', 'Array', 'Attack', 'Aturan',
        'Authentication', 'Authorization', 'Availability', 'Average',
        'Channel', 'Check', 'Choices', 'Cipher', 'Class', 'Client', 'Closed', 'Code', 'Column', 'Common', 'Compare', 'Complete', 'Compute', 'Condition', 'Confidentiality', 'Constant', 'Continuous', 'Control', 'Counter', 'Counting', 'Cycle',
        'Data', 'Decimal', 'Decode', 'Default', 'Define', 'Degree', 'Delta', 'Density', 'Design', 'Detect', 'Device', 'Diagram', 'Digital', 'Direct', 'Discrete', 'Distance', 'Domain', 'Double',
        'Image', 'Impact', 'Index', 'Info', 'Inform', 'Information', 'Informasi', 'Input', 'Insert', 'Integer', 'Integrity', 'Interval', 'Inverse', 'Item', 'Items',
        'Label', 'Layer', 'Length', 'Level', 'Limit', 'Linear', 'Local', 'Logic', 'Loop', 'Lower',
        'Machine', 'Malware', 'Margin', 'Matrix', 'Maximum', 'Mean', 'Measure', 'Median', 'Memory', 'Message', 'Method', 'Metric', 'Minimum', 'Mitigation', 'Model', 'Module', 'Moment', 'Monitor', 'Multiple',
        'Name', 'Native', 'Natural', 'Negative', 'Network', 'Node', 'Nodes', 'Noise', 'Normal', 'Notation', 'Number', 'Numbers',
        'Object', 'Objects', 'Observe', 'Obstruction', 'Offset', 'Online', 'Open', 'Operator', 'Optimal', 'Order', 'Output', 'Overlap',
        'Random', 'Range', 'Rate', 'Ratio', 'Record', 'Reduce', 'Region', 'Remote', 'Repeat', 'Report', 'Request', 'Result', 'Return', 'Review', 'Risk', 'Root', 'Route', 'Ruang', 'Rule', 'Rules',
        'Safe', 'Sampel', 'Sample', 'Samples', 'Scale', 'Schema', 'Score', 'Search', 'Second', 'Secret', 'Section', 'Secure', 'Security', 'Seed', 'Select', 'Selisih', 'Sender', 'Series', 'Server', 'Session', 'Signal', 'Simple', 'Single', 'Size', 'Slope', 'Smallest', 'Source', 'Space', 'Span', 'Sparse', 'Stable', 'Stack', 'Standard', 'State', 'Static', 'Status', 'Step', 'Steps', 'Store', 'Stream', 'String', 'Stroke', 'Strokes', 'Struct', 'Subject', 'Subset', 'Sum', 'Symbol', 'System',
        'Table', 'Target', 'Task', 'Term', 'Test', 'Text', 'Theory', 'Thread', 'Threat', 'Threshold', 'Time', 'Token', 'Tokens', 'Total', 'Trace', 'Track', 'Train', 'Tree', 'Trees', 'Trend', 'True', 'Type',
    ]

    # Build lookup of clean lowercase chunks/words that we can stitch for any target word
    chunk_bank: dict[str, list[np.ndarray]] = defaultdict(list)
    for w, arrs in verified_tails.items():
        chunk_bank[w].extend(arrs[:6])
    for w in lower_bank:
        if len(w) <= 8:
            chunk_bank[w].extend(lower_bank[w][:6])

    def _stitch_letters(chars_str: str) -> np.ndarray | None:
        parts = []
        for idx_ch, ch in enumerate(chars_str):
            bank = verified_caps.get(ch) if (idx_ch == 0 and ch.isupper()) else lower_char_bank.get(ch)
            if not bank:
                return None
            parts.append(rng.choice(bank))
        cur = parts[0]
        for nxt in parts[1:]:
            cur = PersonalStrokePen._stitch_subwords(cur, nxt, gap=rng.uniform(0.45, 0.78))
        return cur

    def _compose_word(word: str) -> list[np.ndarray]:
        cands = []
        if word[0].isupper() and word[0] in verified_caps:
            cap_list = verified_caps[word[0]]
            tail = word[1:]
            # 1) Direct cap + tail
            if tail in chunk_bank:
                for _ in range(4):
                    c_arr = rng.choice(cap_list)
                    t_arr = rng.choice(chunk_bank[tail])
                    cands.append(PersonalStrokePen._stitch_subwords(c_arr, t_arr, gap=rng.uniform(0.50, 0.85)))
            # 2) Cap + 2 lowercase chunks
            for split_k in range(2, len(tail) - 1):
                p1, p2 = tail[:split_k], tail[split_k:]
                if p1 in chunk_bank and p2 in chunk_bank:
                    for _ in range(2):
                        c_arr = rng.choice(cap_list)
                        a1 = rng.choice(chunk_bank[p1])
                        a2 = rng.choice(chunk_bank[p2])
                        j1 = PersonalStrokePen._stitch_subwords(c_arr, a1, gap=rng.uniform(0.50, 0.85))
                        cands.append(PersonalStrokePen._stitch_subwords(j1, a2, gap=rng.uniform(0.45, 0.80)))
                    break
            # 3) Clean letter-by-letter fallback (only kept if PARSeq AR+NAR & neatness >= -0.55 pass)
            if len(cands) < 4 and len(word) <= 10:
                for _ in range(4 - len(cands)):
                    stitched = _stitch_letters(word)
                    if stitched is not None:
                        cands.append(stitched)
        elif word.islower() and len(word) <= 10:
            for _ in range(4):
                stitched = _stitch_letters(word)
                if stitched is not None:
                    cands.append(stitched)
        return cands

    lower_targets = [
        'will', 'with', 'when', 'where', 'which', 'while', 'into', 'from', 'that', 'this',
        'they', 'them', 'then', 'there', 'what', 'each', 'more', 'some', 'such', 'only',
        'also', 'used', 'make', 'most', 'many', 'time', 'form', 'line', 'data', 'code',
        'node', 'tree', 'test', 'step', 'rate', 'risk', 'rule', 'user', 'work', 'word',
        'part', 'page', 'path', 'note', 'name', 'list', 'case', 'base', 'mean', 'mode',
        'unit', 'size', 'side', 'view', 'show', 'find', 'give', 'take', 'keep', 'have',
        'akan', 'atau', 'bisa', 'cara', 'dalam', 'dari', 'dengan', 'hasil', 'jenis', 'jika',
        'juga', 'kali', 'karena', 'kata', 'kelas', 'kode', 'nilai', 'pada', 'pihak', 'proses',
        'ruang', 'saat', 'sama', 'satu', 'sebuah', 'sistem', 'sudah', 'tidak', 'untuk', 'yang',
        'access', 'integer', 'confirm', 'confirms', 'determines', 'terungkap', 'berwenang',
        'informasi', 'sensitif', 'diakses', 'keamanan', 'peluang', 'jaringan', 'komputer',
    ]
    all_targets = target_cap_words + lower_targets

    composed_rows = []
    val_words = []
    rng.shuffle(all_targets)
    for w in all_targets:
        cands = _compose_word(w)
        if not cands:
            continue
        vers = verifier.verify_batch(cands, w)
        passing = [(arr, ver) for arr, ver in zip(cands, vers) if ver['passed'] and ver['exact_case'] and ver['neatness'] >= -0.55]
        if not passing:
            continue
        passing.sort(key=lambda t: t[1]['neatness'], reverse=True)
        # Hold out up to 1 sample for val_words_v13 on diverse capitals (capped at 48)
        if len(val_words) < 48 and len(passing) >= 2:
            val_words.append(_make_record(f'v13_val_{w}', w, passing[0][0]))
            for k, (arr, _) in enumerate(passing[1:4]):
                composed_rows.append(_make_record(f'v13_w_{w}_{k}', w, arr))
        else:
            for k, (arr, _) in enumerate(passing[:4]):
                composed_rows.append(_make_record(f'v13_w_{w}_{k}', w, arr))

    # Add held-out verified real words if val_words < 48
    val_lbls = {r['label'] for r in val_words}
    for rec in clean_real:
        if len(val_words) >= 48:
            break
        lbl = rec['label']
        if len(lbl) >= 5 and lbl[0].isupper() and lbl not in val_lbls:
            val_words.append({**rec, 'id': f'v13_val_real_{lbl}'})
            val_lbls.add(lbl)

    print(f'Composed V13 capital/prose words: {len(composed_rows)}, val_words_v13: {len(val_words)}')

    # Combine word bank: clean real prose + composed V13 words + V12 numbers
    wb_v13 = clean_real + composed_rows + num_rows
    rng.shuffle(wb_v13)

    (out_dir / 'word_bank_v13.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in wb_v13) + '\n', encoding='utf-8')
    (out_dir / 'val_words_v13.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in val_words) + '\n', encoding='utf-8')
    (out_dir / 'train_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in tl) + '\n', encoding='utf-8')
    (out_dir / 'val_lines.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in vl) + '\n', encoding='utf-8')
    (out_dir / 'val_math_v12.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in vm) + '\n', encoding='utf-8')

    # Render QA preview sheet of composed V13 words
    qa_samples = []
    for ch in 'PHEFGBKMWU':
        for r in composed_rows:
            if r['label'].startswith(ch) and sum(1 for l, _ in qa_samples if l.startswith(ch)) < 3:
                qa_samples.append((r['label'], np.array(r['seq'], dtype=np.float32)))
    if qa_samples:
        from PIL import Image, ImageDraw
        cols = 5
        rows_n = (len(qa_samples[:30]) + cols - 1) // cols
        cw, ch_px = 210, 60
        im = Image.new('RGB', (cols * cw + 20, rows_n * ch_px + 20), '#fcfcf9')
        dr = ImageDraw.Draw(im)
        for idx_q, (lbl_q, arr_q) in enumerate(qa_samples[:30]):
            r_i, c_i = divmod(idx_q, cols)
            x0, y0 = 10 + c_i * cw, 10 + r_i * ch_px
            dr.text((x0 + 4, y0 + 2), lbl_q[:18], fill='#35558a')
            pos_q = decode_luhman_sequence(arr_q)
            pts_q = [p for st in pos_q for p in st]
            if pts_q:
                minx = min(p[0] for p in pts_q); maxx = max(p[0] for p in pts_q)
                miny = min(p[1] for p in pts_q); maxy = max(p[1] for p in pts_q)
                sc = min((cw - 16) / max(1e-3, maxx - minx), (ch_px - 22) / max(1e-3, maxy - miny), 4.0)
                ox = x0 + 8 - minx * sc
                oy = y0 + 18 + (ch_px - 22 - (maxy - miny) * sc) * 0.5 - miny * sc
                for st in pos_q:
                    dr.line([(ox + px * sc, oy + py * sc) for px, py in st], fill='#222b3a', width=2)
        im.save(out_dir / 'qa_v13_words_capitals.png')
        print('Saved', out_dir / 'qa_v13_words_capitals.png')

    # Build train_bundle_v13.zip
    bundle = out_dir / 'train_bundle_v13.zip'
    v12_ckpt = ROOT / 'restore_v12' / 'personal_stroke_denoiser.pt'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(v12_ckpt, 'personal_stroke_denoiser_v12_best.pt')
        zf.write(Path('backend/neural.py'), 'neural.py')
        zf.write(Path('third_party/luhman/nn.py'), 'third_party/luhman/nn.py')
        zf.write(out_dir / 'word_bank_v13.jsonl', 'word_bank_v13.jsonl')
        zf.write(out_dir / 'val_words_v13.jsonl', 'val_words_v13.jsonl')
        zf.write(out_dir / 'train_lines.jsonl', 'train_lines.jsonl')
        zf.write(out_dir / 'val_lines.jsonl', 'val_lines.jsonl')
        zf.write(out_dir / 'val_math_v12.jsonl', 'val_math_v12.jsonl')
    print(f'Built {bundle} ({bundle.stat().st_size / (1024 * 1024):.2f} MB), total word_bank_v13={len(wb_v13)}')


if __name__ == '__main__':
    main()
