"""Optional lazy-loaded PARSeq OCR verifier for closed-loop handwriting rejection sampling."""
import importlib.util
import os
import statistics
import threading
from pathlib import Path

_AMBIGUOUS_CASE_CHARS = frozenset('cosuvwxzk')
_VERIFIER_LOCK = threading.Lock()
_VERIFIER_SINGLETON = None


def _cpu_bf16_supported(torch_mod) -> bool:
    """Return True if PyTorch CPU MKLDNN bfloat16 autocast is supported."""
    try:
        return bool(hasattr(torch_mod.ops, 'mkldnn') and torch_mod.ops.mkldnn._is_mkldnn_bf16_supported())
    except Exception:
        return False


def _cuda_native_bf16(torch_mod) -> bool:
    """Return True only for hardware-native CUDA bfloat16 (sm_80+), excluding software emulation on T4."""
    try:
        return bool(torch_mod.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        try:
            return bool(torch_mod.cuda.get_device_capability()[0] >= 8)
        except Exception:
            return False


def is_available() -> bool:
    """Return True if optional PARSeq verifier dependencies are importable without loading them."""
    try:
        return all(
            importlib.util.find_spec(mod) is not None
            for mod in ('torch', 'timm', 'numpy', 'PIL', 'nltk')
        )
    except Exception:
        return False


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _is_mixed_alnum(s: str) -> bool:
    return len(s) >= 2 and any(c.isalpha() for c in s) and any(c.isdigit() for c in s)


def is_all_caps_word(text: str) -> bool:
    """Return True for single-token all-uppercase words of 2+ letters without digits."""
    s = (text or '').strip()
    alphas = [c for c in s if c.isalpha()]
    return (' ' not in s) and len(alphas) >= 2 and all(c.isupper() for c in alphas) and not any(c.isdigit() for c in s)


def _cluster_min_dist2(c1: dict, c2: dict, positions) -> float:
    """Minimum squared 2D Euclidean distance between any points in two stroke clusters."""
    best = float('inf')
    for i in c1['indices']:
        s1 = positions[i]
        for j in c2['indices']:
            s2 = positions[j]
            for ax, ay in s1:
                for bx, by in s2:
                    dx = ax - bx
                    dy = ay - by
                    d2 = dx * dx + dy * dy
                    if d2 < best:
                        best = d2
    return best


def _clusters_touch(c1: dict, c2: dict, positions, tol: float) -> bool:
    """Return True if two stroke clusters come within `tol` in 2D Euclidean distance."""
    c1_lo = c1['body_miny'] if 'body_miny' in c1 else c1['miny']
    c1_hi = c1['body_maxy'] if 'body_maxy' in c1 else c1['maxy']
    c2_lo = c2['body_miny'] if 'body_miny' in c2 else c2['miny']
    c2_hi = c2['body_maxy'] if 'body_maxy' in c2 else c2['maxy']
    if (c1['maxx'] + tol < c2['minx'] or c2['maxx'] + tol < c1['minx']
            or c1_hi + tol < c2_lo or c2_hi + tol < c1_lo):
        return False
    return _cluster_min_dist2(c1, c2, positions) <= tol * tol


def _alnum_equiv(a: str, b: str) -> bool:
    return ({a, b} <= {'1', 'I', 'l', 'i'}) or ({a, b} <= {'0', 'O', 'o'})


def match_target(pred: str, target: str, mean_conf: float, min_conf: float) -> tuple[bool, bool, float]:
    """Check whether OCR prediction matches target with strict typo/digit/case rules.

    Returns (passed, exact_case, edit_similarity).
    """
    pred_clean = (pred or '').strip()
    target_clean = (target or '').strip()
    sim = 1.0 - _edit_distance(pred_clean, target_clean) / max(len(pred_clean), len(target_clean), 1)
    if not target_clean or not pred_clean:
        return False, False, sim
    if ' ' not in target_clean and ' ' in pred_clean:
        return False, False, sim

    if len(target_clean) == 1:
        mean_thresh, min_thresh = (0.70, 0.70) if target_clean.isalnum() else (0.45, 0.45)
    elif len(target_clean) <= 3:
        mean_thresh, min_thresh = 0.78, 0.55
    else:
        mean_thresh, min_thresh = 0.78, 0.56
    is_numeric = any(c.isdigit() for c in target_clean) and all(c in '0123456789.-,' for c in target_clean)
    is_caps = is_all_caps_word(target_clean)
    if is_numeric and len(target_clean) >= 2:
        mean_thresh = max(mean_thresh, 0.82)
        min_thresh = max(min_thresh, 0.68)
    elif is_caps:
        mean_thresh = max(mean_thresh, 0.82)
        min_thresh = max(min_thresh, 0.60)

    if pred_clean == target_clean:
        passed = (mean_conf >= mean_thresh) and (min_conf >= min_thresh)
        return passed, True, 1.0

    if len(pred_clean) != len(target_clean):
        return False, False, sim

    if pred_clean.lower() == target_clean.lower():
        # Digits and punctuation must match verbatim; only visually identical print case pairs are allowed.
        for p_ch, t_ch in zip(pred_clean, target_clean):
            if p_ch == t_ch:
                continue
            if not t_ch.isalpha() or t_ch.lower() not in _AMBIGUOUS_CASE_CHARS:
                return False, False, sim
        m_add, mn_add = (0.06, 0.08) if is_caps else (0.04, 0.05)
        passed = (mean_conf >= mean_thresh + m_add) and (min_conf >= min_thresh + mn_add)
        return passed, False, sim

    if not _is_mixed_alnum(target_clean):
        return False, False, sim

    for p_ch, t_ch in zip(pred_clean, target_clean):
        if p_ch == t_ch:
            continue
        if t_ch.isalpha() and t_ch.lower() in _AMBIGUOUS_CASE_CHARS and p_ch.lower() == t_ch.lower():
            continue
        if _alnum_equiv(p_ch, t_ch):
            continue
        return False, False, sim

    passed = (mean_conf >= mean_thresh + 0.04) and (min_conf >= min_thresh + 0.05)
    return passed, False, sim


def _decode_clean_polylines(rows):
    positions = []
    x, y = 0.0, 0.0
    current = []
    for dx, dy, lift in rows:
        x, y = x + float(dx), y - float(dy)
        if lift > 0.5:
            if len(current) > 1:
                positions.append(current)
            current = [(x, y)]
        else:
            current.append((x, y))
    if len(current) > 1:
        positions.append(current)

    if len(positions) >= 2 and len(positions[0]) <= 3:
        xs0 = [p[0] for p in positions[0]]
        ys0 = [p[1] for p in positions[0]]
        xs1 = [p[0] for p in positions[1]]
        if (max(xs0) - min(xs0)) < 1.0 and (max(ys0) - min(ys0)) < 1.0 and (min(xs1) - max(xs0)) > 3.5:
            positions = positions[1:]
    return positions


def _digit_component_slant(strokes) -> float:
    """Return signed slant (x_top - x_bot) / h in y-down coords (+ = top leans right)."""
    pts = [p for st in strokes for p in st]
    if len(pts) < 2:
        return 0.0
    ys = [p[1] for p in pts]
    miny, maxy = min(ys), max(ys)
    h = maxy - miny
    if h < 0.5:
        return 0.0
    top_x = [p[0] for p in pts if p[1] <= miny + 0.30 * h]
    bot_x = [p[0] for p in pts if p[1] >= maxy - 0.30 * h]
    if not top_x or not bot_x:
        return 0.0
    return (statistics.mean(top_x) - statistics.mean(bot_x)) / h


def _weighted_desc_xs(text: str, charset: str = 'gjpqyJ') -> list[float]:
    """Return width-weighted expected horizontal slot centers in [0, 1] for characters in charset."""
    if not text:
        return []
    ws = [0.55 if c in "iljt1I.,!|'-" else (1.25 if c in 'mwMW' else (1.15 if c.isupper() else 1.0)) for c in text]
    tot = sum(ws) or 1.0
    acc = 0.0
    out = []
    for c, w in zip(text, ws):
        if c in charset:
            out.append((acc + 0.5 * w) / tot)
        acc += w
    return out


def _lower_p_penalty(cl_positions) -> float:
    """Geometric quality penalty rejecting b-like lowercase 'p' (high stem towering above lower bowl)."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 0.0
    p_minx = min(p[0] for p in pts)
    p_maxx = max(p[0] for p in pts)
    p_miny = min(p[1] for p in pts)
    p_maxy = max(p[1] for p in pts)
    p_w = max(0.05, p_maxx - p_minx)
    p_h = max(0.05, p_maxy - p_miny)
    right_ys = [p[1] for p in pts if p[0] >= p_minx + 0.40 * p_w]
    if not right_ys:
        return 0.0
    bowl_miny = min(right_ys)
    bowl_maxy = max(right_ys)
    bowl_mid_y = 0.5 * (bowl_miny + bowl_maxy)
    if bowl_miny > p_miny + 0.36 * p_h:
        return 1.8
    if bowl_mid_y > p_miny + 0.56 * p_h:
        return 1.8
    if (p_maxy - bowl_maxy) < 0.14 * p_h and bowl_miny > p_miny + 0.24 * p_h:
        return 1.6
    return 0.0


def _cap_glyph_k_penalty(cl_positions) -> float:
    """Geometric quality penalty for broken/warped capital K (e.g. stemless 人 shape)."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 1.8
    c_minx = min(p[0] for p in pts)
    c_maxx = max(p[0] for p in pts)
    c_miny = min(p[1] for p in pts)
    c_maxy = max(p[1] for p in pts)
    c_w = max(0.05, c_maxx - c_minx)
    c_h = max(0.05, c_maxy - c_miny)
    dense = []
    step_len = max(0.05, 0.08 * c_h)
    for st in cl_positions:
        if len(st) == 1:
            dense.append(st[0])
            continue
        for (ax, ay), (bx, by) in zip(st, st[1:]):
            steps = max(2, int(max(abs(bx - ax), abs(by - ay)) / step_len) + 1)
            for k in range(steps + 1):
                t = k / steps
                dense.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    left_ys = [py for px, py in dense if px <= c_minx + 0.30 * c_w]
    if (len(left_ys) < 2
            or (max(left_ys) - min(left_ys)) < 0.58 * c_h
            or min(left_ys) > c_miny + 0.30 * c_h
            or max(left_ys) < c_maxy - 0.28 * c_h):
        return 1.8
    has_upper_arm = any(px >= c_minx + 0.45 * c_w and py <= c_miny + 0.50 * c_h for px, py in dense)
    has_lower_leg = any(px >= c_minx + 0.45 * c_w and py >= c_maxy - 0.44 * c_h for px, py in dense)
    if not has_upper_arm or not has_lower_leg:
        return 1.8
    asp = c_w / c_h
    if asp < 0.28:
        return (0.28 - asp) * 4.0
    if asp > 1.25:
        return (asp - 1.25) * 3.5
    return 0.0


def _cap_glyph_i_penalty(cl_positions) -> float:
    """Geometric quality penalty for slanted '/', curved '}', middle-crossed, or half-serif capital I."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 1.8
    c_minx = min(p[0] for p in pts)
    c_maxx = max(p[0] for p in pts)
    c_miny = min(p[1] for p in pts)
    c_maxy = max(p[1] for p in pts)
    c_w = max(0.05, c_maxx - c_minx)
    c_h = max(0.05, c_maxy - c_miny)
    if len(cl_positions) == 1 and (c_w / c_h) > 0.24:
        return 1.8
    stems = []
    bars = []
    for st in cl_positions:
        sxs = [p[0] for p in st]
        sys_ = [p[1] for p in st]
        bw, bh = max(sxs) - min(sxs), max(sys_) - min(sys_)
        if bh >= 0.45 * c_h:
            stems.append((bh, st, min(sxs), max(sxs), min(sys_), max(sys_)))
        elif bh < 0.32 * c_h and bw > 1.35 * max(bh, 0.02):
            bars.append((st, min(sxs), max(sxs), min(sys_), max(sys_)))
    if not stems:
        return 1.8
    stems.sort(key=lambda t: t[0], reverse=True)
    _, stem_st, _, _, _, _ = stems[0]
    sl = abs(_digit_component_slant([stem_st]))
    if sl > 0.20:
        return 1.8 + (sl - 0.20) * 4.0
    stem_xmid = statistics.mean(p[0] for p in stem_st)
    for _, b_minx, b_maxx, b_miny, b_maxy in bars:
        ym_b = 0.5 * (b_miny + b_maxy)
        if c_miny + 0.30 * c_h <= ym_b <= c_maxy - 0.30 * c_h:
            return 1.8
        if not (ym_b <= c_miny + 0.28 * c_h or ym_b >= c_maxy - 0.28 * c_h):
            return 1.6
        near_xs = [p[0] for p in stem_st if abs(p[1] - ym_b) <= 0.30 * c_h]
        sx = statistics.mean(near_xs) if near_xs else stem_xmid
        if b_minx > sx + 0.14 * c_h or b_maxx < sx - 0.14 * c_h:
            return 1.6
    if len(bars) == 1:
        return 1.2
    return 0.0


def _cap_max_aspect(ch: str) -> float:
    """Maximum natural width/height aspect ratio for uppercase print capitals A-Z."""
    if ch in 'MW':
        return 1.16
    if ch in 'AGOQTXZ':
        return 1.06
    if ch in 'BPILS':
        return 0.85
    return 0.98


def _cap_glyph_abn_penalty(ch: str, cl_positions) -> float:
    """Geometric quality penalty for commonly warped capital glyphs A, B, and N."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 0.0
    c_minx = min(p[0] for p in pts)
    c_maxx = max(p[0] for p in pts)
    c_miny = min(p[1] for p in pts)
    c_maxy = max(p[1] for p in pts)
    c_w = max(0.05, c_maxx - c_minx)
    c_h = max(0.05, c_maxy - c_miny)
    if ch == 'A':
        for st in cl_positions:
            sxs = [p[0] for p in st]
            sys_ = [p[1] for p in st]
            bw, bh = max(sxs) - min(sxs), max(sys_) - min(sys_)
            ym = 0.5 * (min(sys_) + max(sys_))
            if bh < 0.25 * c_h and bw > 0.45 * c_w and ym > c_miny + 0.78 * c_h:
                return 1.8
        if c_w / c_h > 1.06:
            return 1.4 + (c_w / c_h - 1.06) * 4.0
    elif ch == 'B':
        y_lo = c_miny + 0.22 * c_h
        y_hi = c_maxy - 0.22 * c_h
        x_lim = c_minx + 0.24 * c_w
        left_ys = []
        for st in cl_positions:
            for (ax, ay), (bx, by) in zip(st, st[1:]):
                steps = max(2, int(max(abs(bx - ax), abs(by - ay)) / max(0.05, 0.08 * c_h)) + 1)
                for k in range(steps + 1):
                    t = k / steps
                    px = ax + (bx - ax) * t
                    py = ay + (by - ay) * t
                    if px <= x_lim and y_lo <= py <= y_hi:
                        left_ys.append(py)
        if len(left_ys) < 2 or (max(left_ys) - min(left_ys)) < 0.40 * c_h:
            return 1.8
    elif ch == 'N':
        if c_w / c_h > 1.05:
            return (c_w / c_h - 1.05) * 3.5
    return 0.0


def _cap_glyph_m_penalty(cl_positions) -> float:
    """Geometric quality penalty rejecting Greek mu (empty top-left/slanted leg) or u/y as capital M."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 2.0
    c_minx = min(p[0] for p in pts)
    c_maxx = max(p[0] for p in pts)
    c_miny = min(p[1] for p in pts)
    c_maxy = max(p[1] for p in pts)
    c_w = max(0.05, c_maxx - c_minx)
    c_h = max(0.05, c_maxy - c_miny)
    dense = []
    step_len = max(0.05, 0.08 * c_h)
    for st in cl_positions:
        if len(st) == 1:
            dense.append(st[0])
            continue
        for (ax, ay), (bx, by) in zip(st, st[1:]):
            steps = max(2, int(max(abs(bx - ax), abs(by - ay)) / step_len) + 1)
            for k in range(steps + 1):
                t = k / steps
                dense.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    if not any(px <= c_minx + 0.25 * c_w and py <= c_miny + 0.30 * c_h for px, py in dense):
        return 2.0
    has_bl = any(px <= c_minx + 0.25 * c_w and py >= c_maxy - 0.28 * c_h for px, py in dense)
    has_tr = any(px >= c_maxx - 0.25 * c_w and py <= c_miny + 0.35 * c_h for px, py in dense)
    has_br = any(px >= c_maxx - 0.28 * c_w and py >= c_maxy - 0.35 * c_h for px, py in dense)
    if not (has_bl and has_tr and has_br):
        return 1.8
    left_pts = [(px, py) for px, py in dense if px <= c_minx + 0.34 * c_w]
    l_top = [px for px, py in left_pts if py <= c_miny + 0.30 * c_h]
    l_bot = [px for px, py in left_pts if py >= c_maxy - 0.30 * c_h]
    if l_top and l_bot and (statistics.mean(l_top) - statistics.mean(l_bot)) > 0.32 * c_h:
        return 1.8
    if not any(c_minx + 0.30 * c_w <= px <= c_maxx - 0.30 * c_w and py >= c_miny + 0.32 * c_h for px, py in dense):
        return 1.6
    left_bot_y = max((py for _, py in left_pts), default=c_miny)
    right_bot_y = max((py for px, py in dense if px >= c_maxx - 0.34 * c_w), default=c_miny)
    if left_bot_y < c_maxy - 0.16 * c_h or right_bot_y < c_maxy - 0.16 * c_h:
        return 1.6
    asp = c_w / c_h
    if asp < 0.55:
        return (0.55 - asp) * 3.5
    if asp > 1.16:
        return 1.4 + (asp - 1.16) * 4.0
    return 0.0


def _cap_glyph_y_penalty(cl_positions) -> float:
    """Geometric quality penalty rejecting broken 1-stroke r-shaped or vertical-left-stem capital Y."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 1.8
    c_minx = min(p[0] for p in pts)
    c_maxx = max(p[0] for p in pts)
    c_miny = min(p[1] for p in pts)
    c_maxy = max(p[1] for p in pts)
    c_w = max(0.05, c_maxx - c_minx)
    c_h = max(0.05, c_maxy - c_miny)
    asp = c_w / c_h
    if asp < 0.35 or asp > 1.25:
        return 1.8
    dense = []
    step_len = max(0.05, 0.08 * c_h)
    for st in cl_positions:
        if len(st) == 1:
            dense.append(st[0])
            continue
        for (ax, ay), (bx, by) in zip(st, st[1:]):
            steps = max(2, int(max(abs(bx - ax), abs(by - ay)) / step_len) + 1)
            for k in range(steps + 1):
                t = k / steps
                dense.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    top_xs = [px for px, py in dense if py <= c_miny + 0.25 * c_h]
    bot_xs = [px for px, py in dense if py >= c_maxy - 0.30 * c_h]
    if not top_xs or not bot_xs:
        return 1.8
    top_span = (max(top_xs) - min(top_xs)) / c_w
    bot_mid = (statistics.mean(bot_xs) - c_minx) / c_w
    left_reach = bot_mid - (min(top_xs) - c_minx) / c_w
    right_reach = (max(top_xs) - c_minx) / c_w - bot_mid
    if top_span < 0.65 or left_reach < 0.24 or right_reach < 0.24:
        return 1.8
    return 0.0


def _lower_m_penalty(cl_positions) -> float:
    """Geometric quality penalty rejecting narrow single-arch 'n' or split 'nn' as lowercase 'm'."""
    pts = [p for st in cl_positions for p in st]
    if not pts:
        return 1.8
    c_minx = min(p[0] for p in pts)
    c_maxx = max(p[0] for p in pts)
    c_miny = min(p[1] for p in pts)
    c_maxy = max(p[1] for p in pts)
    c_w = max(0.05, c_maxx - c_minx)
    c_h = max(0.05, c_maxy - c_miny)
    dense = []
    step_len = max(0.05, 0.06 * c_h)
    for st in cl_positions:
        if len(st) == 1:
            dense.append(st[0])
            continue
        for (ax, ay), (bx, by) in zip(st, st[1:]):
            steps = max(2, int(max(abs(bx - ax), abs(by - ay)) / step_len) + 1)
            for k in range(steps + 1):
                t = k / steps
                dense.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    asp = c_w / c_h
    mid_ys = [py for px, py in dense if c_minx + 0.34 * c_w <= px <= c_minx + 0.66 * c_w]
    valley = ((max(mid_ys) - c_miny) / c_h) if mid_ys else 0.0
    if asp < 0.95 or not mid_ys or valley < 0.28:
        return 1.8
    if len(cl_positions) >= 2:
        spans = sorted((min(p[0] for p in st), max(p[0] for p in st)) for st in cl_positions if st)
        comps = [list(spans[0])]
        for s_lo, s_hi in spans[1:]:
            if s_lo <= comps[-1][1] + 0.05 * c_h:
                comps[-1][1] = max(comps[-1][1], s_hi)
            else:
                comps.append([s_lo, s_hi])
        for a, b in zip(comps, comps[1:]):
            if (b[0] - a[1]) > 0.30 * c_h:
                return 1.6
    return 0.0


def _lower_j_dot_penalty(positions, meta, target, minx, raw_w, core_h, med_bottom, base_cands) -> float:
    """Reject missing, shared, touching/too-low, sky-high, or duplicate i/j dots and y-like j tops."""
    all_dots = [m for m in meta if m['h'] < 0.28 * core_h and m['w'] < 0.30 * core_h]
    expected_ij_dots = sum(1 for c in target if c in 'ij')
    max_expected_dots = sum(1 for c in target if c in 'ij.:;!?')
    pen = 1.6 * (len(all_dots) - max_expected_dots) if len(all_dots) > max_expected_dots else 0.0
    all_dot_idxs = {m['idx'] for m in all_dots}
    tgt_stripped = target.strip()

    if tgt_stripped == 'j':
        non_dots = [positions[m['idx']] for m in meta if m['idx'] not in all_dot_idxs]
        if not non_dots:
            return pen + 1.8
        stem = max(non_dots, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
        stem_miny = min(p[1] for p in stem)
        stem_maxy = max(p[1] for p in stem)
        stem_h = max(0.4, stem_maxy - stem_miny)
        stem_top_xs = [p[0] for p in stem if p[1] <= stem_miny + 0.28 * stem_h]
        stem_top_x = statistics.mean(stem_top_xs) if stem_top_xs else statistics.mean(p[0] for p in stem)
        top_xs_25 = [p[0] for p in stem if p[1] <= stem_miny + 0.25 * stem_h]
        if top_xs_25 and (max(top_xs_25) - min(top_xs_25)) > 0.52 * stem_h:
            pen += 1.4
        has_dot = any(
            abs(d['xmid'] - stem_top_x) <= max(0.36 * core_h, 0.28 * stem_h)
            and stem_miny - 0.65 * stem_h <= d['maxy'] <= stem_miny - 0.12 * stem_h
            for d in all_dots
        )
        if not has_dot:
            pen += 1.8
        return pen

    x_tops_j = [m['miny'] for m in base_cands if 0.25 * core_h <= m['h'] <= 0.72 * core_h]
    med_xtop_j = statistics.median(x_tops_j) if x_tops_j else (med_bottom - 0.58 * core_h)
    upper_dots = [d for d in all_dots if d['miny'] < med_xtop_j + 0.08 * core_h]
    if len(upper_dots) < expected_ij_dots:
        pen += 1.8 * (expected_ij_dots - len(upper_dots))
    if 'j' not in target:
        return pen

    body_j = [m for m in meta if m['idx'] not in all_dot_idxs and m['h'] >= 0.35 * core_h]
    j_tol = min(0.28, max(0.10, 0.85 / max(1, len(target))))
    i_stem_xs = []
    for iu in _weighted_desc_xs(target, 'i'):
        icands = [m for m in body_j if abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - iu) <= j_tol and m['h'] <= 0.85 * core_h]
        if icands:
            im = min(icands, key=lambda m: abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - iu))
            ist = positions[im['idx']]
            i_miny = min(p[1] for p in ist)
            i_h = max(0.4, max(p[1] for p in ist) - i_miny)
            itop = [p[0] for p in ist if p[1] <= i_miny + 0.28 * i_h]
            i_stem_xs.append(statistics.mean(itop) if itop else im['xmid'])
    used_dot_idxs = set()
    for ju in _weighted_desc_xs(target, 'j'):
        cands = [m for m in body_j if abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - ju) <= j_tol]
        if not cands and body_j:
            cands = [min(body_j, key=lambda m: abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - ju))]
        if not cands:
            pen += 1.8
            continue
        stem_m = max(cands, key=lambda m: m['maxy'])
        stem = positions[stem_m['idx']]
        stem_miny = min(p[1] for p in stem)
        stem_maxy = max(p[1] for p in stem)
        stem_h = max(0.4, stem_maxy - stem_miny)
        stem_top_xs = [p[0] for p in stem if p[1] <= stem_miny + 0.28 * stem_h]
        stem_top_x = statistics.mean(stem_top_xs) if stem_top_xs else statistics.mean(p[0] for p in stem)
        top_xs_25 = [p[0] for p in stem if p[1] <= stem_miny + 0.25 * stem_h]
        if top_xs_25 and (max(top_xs_25) - min(top_xs_25)) > 0.52 * stem_h:
            pen += 1.4
        matching = [
            d for d in upper_dots
            if d['idx'] not in used_dot_idxs
            and abs(d['xmid'] - stem_top_x) <= max(0.36 * core_h, 0.28 * stem_h)
            and stem_miny - 0.65 * stem_h <= d['maxy'] <= stem_miny - 0.12 * stem_h
            and all(abs(d['xmid'] - stem_top_x) <= abs(d['xmid'] - ix) for ix in i_stem_xs)
        ]
        if matching:
            best_d = min(matching, key=lambda d: abs(d['xmid'] - stem_top_x))
            used_dot_idxs.add(best_d['idx'])
        else:
            pen += 1.8
    remaining_dots = [d for d in upper_dots if d['idx'] not in used_dot_idxs]
    i_count = target.count('i')
    if len(remaining_dots) < i_count:
        pen += 1.8 * (i_count - len(remaining_dots))
    return pen


def _estimate_x_band(target: str, base_cands: list[dict], med_bottom: float, core_h: float) -> tuple[bool, float, float]:
    """Estimate (has_xtop, med_xtop, x_h) by dropping expected ascenders/capitals instead of a fixed 0.72*core_h cutoff."""
    n_low = sum(1 for c in target if c.islower() and c not in 'bdfhkltgjpqy')
    n_tall_nd = sum(1 for c in target if (c.isupper() and c != 'J') or c in 'bdfhklt')
    cands = sorted([m for m in base_cands if m['h'] >= 0.25 * core_h], key=lambda m: m['h'])
    if n_low == 0 or not cands:
        return False, med_bottom - 0.58 * core_h, max(0.5, 0.58 * core_h)
    drop_k = min(len(cands) - 1, round(len(cands) * n_tall_nd / max(1, n_low + n_tall_nd))) if (n_tall_nd > 0 and len(cands) > 1) else 0
    x_cands = cands[:len(cands) - drop_k] if drop_k > 0 else cands
    med_xtop = statistics.median(m['miny'] for m in x_cands)
    return True, med_xtop, max(0.5, med_bottom - med_xtop)


def stroke_neatness_score(rows, target: str) -> float:
    """Return geometric neatness score (0 is ideal, negative penalizes floating/canyons/wavy strokes)."""
    positions = _decode_clean_polylines(rows)
    pts = [p for st in positions for p in st]
    if not pts:
        return -5.0
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    raw_w = max(0.1, maxx - minx)
    ys_all = sorted(p[1] for p in pts)
    core_h = max(0.6, ys_all[int(0.85 * (len(ys_all) - 1))] - ys_all[int(0.15 * (len(ys_all) - 1))])
    meta = []
    for idx_m, st in enumerate(positions):
        sxs = [p[0] for p in st]
        sys_ = [p[1] for p in st]
        meta.append({'idx': idx_m, 'minx': min(sxs), 'maxx': max(sxs), 'miny': min(sys_), 'maxy': max(sys_), 'h': max(sys_) - min(sys_), 'w': max(sxs) - min(sxs), 'xmid': 0.5 * (min(sxs) + max(sxs))})

    body = [
        m for m in meta
        if m['h'] >= 0.28 * core_h and not ((m['maxx'] - m['minx']) > 1.65 * max(m['h'], 0.05) and m['h'] < 0.42 * core_h)
    ] or meta
    n_desc = sum(1 for c in target if c in 'gjpqyJ')
    n_norm = sum(1 for c in target if c.isalnum() and c not in 'gjpqyJ')
    if n_desc > 0 and n_norm > 0 and len(body) >= 2:
        ordered = sorted(body, key=lambda m: m['maxy'])
        drop_k = min(len(ordered) - 1, max(1, round(len(ordered) * n_desc / (n_norm + n_desc))))
        base_cands = ordered[:-drop_k]
    else:
        base_cands = body
    med_bottom = statistics.median(m['maxy'] for m in base_cands)

    desc_xs = _weighted_desc_xs(target, 'gjpqyJ')
    desc_tol = min(0.28, max(0.08, 0.78 / max(1, len(target))))
    non_desc_devs = []
    float_pen = 0.0
    for idx_b, m in enumerate(body):
        u = (m['xmid'] - minx) / max(raw_w, 1.0)
        in_desc = any(abs(u - du) <= desc_tol for du in desc_xs)
        has_base_parent = any(
            idx_o != idx_b
            and o['maxy'] >= med_bottom - 0.18 * core_h
            and (
                (o['minx'] >= m['minx'] - 0.05 * core_h and o['maxx'] <= m['maxx'] + 0.05 * core_h)
                or min(o['maxx'], m['maxx']) - max(o['minx'], m['minx']) >= 0.15 * min(max(0.05, o['w']), max(0.05, m['w']))
                or (
                    o['maxy'] >= med_bottom - 0.20 * core_h
                    and _clusters_touch({**m, 'indices': [m['idx']]}, {**o, 'indices': [o['idx']]}, positions, 0.24 * core_h)
                )
            )
            for idx_o, o in enumerate(body)
        )
        if not in_desc and not has_base_parent:
            non_desc_devs.append(abs(m['maxy'] - med_bottom) / core_h)
        if m['maxy'] < med_bottom - 0.18 * core_h and not has_base_parent:
            float_pen += (med_bottom - m['maxy']) / core_h - 0.18

    baseline_mad = statistics.mean(non_desc_devs) if non_desc_devs else 0.0

    is_numeric = any(c.isdigit() for c in target) and all(c in '0123456789.-,' for c in target)
    canyon_pen = 0.0
    if ' ' not in target and len(meta) >= 2:
        sorted_m = sorted(meta, key=lambda m: m['minx'])
        comps = [[sorted_m[0]['minx'], sorted_m[0]['maxx']]]
        for m in sorted_m[1:]:
            if m['minx'] <= comps[-1][1] + 0.05 * core_h:
                comps[-1][1] = max(comps[-1][1], m['maxx'])
            else:
                comps.append([m['minx'], m['maxx']])
        canyon_thresh = 0.46 if is_numeric else 0.30
        for a, b in zip(comps, comps[1:]):
            gap = (b[0] - a[1]) / core_h
            if gap > canyon_thresh:
                canyon_pen += gap - canyon_thresh

    width_pen = 0.0
    is_short_sym = (
        not is_numeric
        and ' ' not in target
        and 2 <= len(target) <= 4
        and any(c.isdigit() or c.isupper() for c in target)
    )
    eff_chars = sum(0.55 if c in "iljt1I.,!|'-" else (1.25 if c in 'mwMW' else 1.0) for c in target)
    aspect = raw_w / core_h
    if len(target) >= 3 or (len(target) == 2 and (is_numeric or is_short_sym)):
        min_ratio = 0.56 if is_numeric else (0.48 if is_short_sym else 0.56)
        max_ratio = 1.55 if (is_numeric or is_short_sym) else 1.38
        if aspect < min_ratio * eff_chars:
            width_pen = (min_ratio * eff_chars - aspect) * (1.8 if (is_numeric or is_short_sym) else 1.0)
        elif aspect > max_ratio * eff_chars:
            width_pen = aspect - max_ratio * eff_chars

    digit_h_pen = 0.0
    if is_numeric and len(target) >= 2:
        lead_minus = target.lstrip().startswith('-')
        num_span = max(0.1, raw_w)
        num_body = [
            m for m in meta
            if not (m['h'] < 0.28 * core_h and m['w'] < 0.35 * core_h)
            and not (lead_minus and m['h'] < 0.30 * core_h and m['minx'] <= minx + 0.22 * num_span)
        ]
        # Penalize detached flying wide horizontal roof strokes
        for m in num_body:
            if m['h'] < 0.30 * core_h and m['w'] > 1.18 * core_h:
                digit_h_pen += 2.5
        dcomps = []
        for m in sorted([mb for mb in num_body if mb['h'] >= 0.28 * core_h], key=lambda item: item['minx']):
            if not dcomps or m['minx'] > dcomps[-1]['maxx'] + 0.06 * core_h:
                dcomps.append({'minx': m['minx'], 'maxx': m['maxx'], 'miny': m['miny'], 'maxy': m['maxy']})
            else:
                dcomps[-1]['maxx'] = max(dcomps[-1]['maxx'], m['maxx'])
                dcomps[-1]['miny'] = min(dcomps[-1]['miny'], m['miny'])
                dcomps[-1]['maxy'] = max(dcomps[-1]['maxy'], m['maxy'])
        tall = [c['maxy'] - c['miny'] for c in dcomps if (c['maxy'] - c['miny']) >= 0.30 * core_h]
        if len(tall) >= 2:
            med_dh = statistics.median(tall)
            if med_dh > 0.2:
                for dh in tall:
                    r = dh / med_dh
                    if r < 0.74:
                        digit_h_pen += (0.74 - r) * 2.8
                    elif r > 1.30:
                        digit_h_pen += (r - 1.30) * 2.8

    collision_pen = 0.0
    n_digits = sum(c.isdigit() for c in target)
    if (is_numeric and n_digits >= 2) or is_short_sym:
        lead_minus = target.lstrip().startswith('-')
        c_body = [
            m for m in meta
            if m['h'] >= 0.28 * core_h
            and not (m['h'] < 0.28 * core_h and m['w'] < 0.35 * core_h)
            and not (lead_minus and m['h'] < 0.30 * core_h and m['minx'] <= minx + 0.22 * raw_w)
            and not (m['h'] < 0.28 * core_h and m['w'] > 1.15 * core_h)
        ]
        clusters = []
        for m in sorted(c_body, key=lambda item: item['minx']):
            if not clusters:
                clusters.append({'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w'])})
            else:
                prev = clusters[-1]
                overlap = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
                contained = (m['minx'] >= prev['minx'] - 0.02 * core_h and m['maxx'] <= prev['maxx'] + 0.02 * core_h)
                if contained or overlap >= 0.32 * min(prev['w'], max(0.05, m['w'])):
                    prev['minx'] = min(prev['minx'], m['minx'])
                    prev['maxx'] = max(prev['maxx'], m['maxx'])
                    prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
                else:
                    clusters.append({'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w'])})
        for a, b in zip(clusters, clusters[1:]):
            gap_x = (b['minx'] - a['maxx']) / core_h
            if is_numeric:
                if gap_x < 0.13:
                    collision_pen += (0.14 - gap_x) * 6.5
            elif gap_x < 0.04:
                collision_pen += (0.06 - gap_x) * 6.0
        if is_numeric and len(clusters) < n_digits and (
            any((c['maxx'] - c['minx']) / core_h > 0.88 for c in clusters)
            or (n_digits >= 3 and aspect < 0.62 * eff_chars)
        ):
            collision_pen += 1.6 * (n_digits - len(clusters))

    upright_pen = 0.0
    tgt_stripped = target.strip()
    if len(tgt_stripped) == 1 and tgt_stripped in ('J', 'I', 'L', 'F', 'T'):
        raw_h = max(0.1, max(p[1] for p in pts) - min(p[1] for p in pts))
        if raw_h / raw_w < 1.25:
            upright_pen = (1.28 - raw_h / raw_w) * 2.4
        if tgt_stripped == 'I':
            upright_pen += _cap_glyph_i_penalty(positions)
    elif len(tgt_stripped) == 1 and tgt_stripped in ('A', 'B', 'N'):
        upright_pen += _cap_glyph_abn_penalty(tgt_stripped, positions)
    elif len(tgt_stripped) == 1 and tgt_stripped == 'K':
        upright_pen += _cap_glyph_k_penalty(positions)
    elif len(tgt_stripped) == 1 and tgt_stripped == 'M':
        upright_pen += _cap_glyph_m_penalty(positions)
    elif len(tgt_stripped) == 1 and tgt_stripped == 'Y':
        upright_pen += _cap_glyph_y_penalty(positions)
    if len(tgt_stripped) == 1 and tgt_stripped.isupper() and tgt_stripped not in ('A', 'M', 'N', 'K'):
        raw_hu = max(0.1, max(p[1] for p in pts) - min(p[1] for p in pts))
        max_au = _cap_max_aspect(tgt_stripped)
        if raw_w / raw_hu > max_au:
            upright_pen += 1.2 + (raw_w / raw_hu - max_au) * 3.5

    slant_pen = 0.0
    if is_numeric:
        raw_h = max(0.1, max(p[1] for p in pts) - min(p[1] for p in pts))
        lead_minus_s = target.lstrip().startswith('-')
        s_body = [
            (i, m) for i, m in enumerate(meta)
            if m['h'] >= 0.30 * core_h
            and not (lead_minus_s and m['h'] < 0.30 * core_h and m['minx'] <= minx + 0.22 * raw_w)
            and not (m['h'] < 0.28 * core_h and m['w'] > 1.15 * core_h)
        ]
        s_clusters = []
        for idx_p, m in sorted(s_body, key=lambda item: item[1]['minx']):
            if not s_clusters:
                s_clusters.append({'indices': [idx_p], 'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w']), 'miny': m['miny'], 'maxy': m['maxy']})
            else:
                prev = s_clusters[-1]
                overlap = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
                contained = (m['minx'] >= prev['minx'] - 0.02 * core_h and m['maxx'] <= prev['maxx'] + 0.02 * core_h)
                if contained or overlap >= 0.32 * min(prev['w'], max(0.05, m['w'])):
                    prev['indices'].append(idx_p)
                    prev['minx'] = min(prev['minx'], m['minx'])
                    prev['maxx'] = max(prev['maxx'], m['maxx'])
                    prev['miny'] = min(prev['miny'], m['miny'])
                    prev['maxy'] = max(prev['maxy'], m['maxy'])
                    prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
                else:
                    s_clusters.append({'indices': [idx_p], 'minx': m['minx'], 'maxx': m['maxx'], 'w': max(0.05, m['w']), 'miny': m['miny'], 'maxy': m['maxy']})
        comp_slants = []
        for cl in s_clusters:
            if cl['maxy'] - cl['miny'] >= 0.30 * core_h:
                d_sl = _digit_component_slant([positions[i] for i in cl['indices']])
                comp_slants.append(d_sl)
                if abs(d_sl) > 0.16:
                    slant_pen += (abs(d_sl) - 0.16) * 4.5
        if len(comp_slants) >= 2:
            spread = max(comp_slants) - min(comp_slants)
            if spread > 0.24:
                slant_pen += (spread - 0.24) * 3.0

        # Auxiliary horizontal bars (5 roof, 7 crossbar) and per-digit 5/7 structural gates
        s_assigned = {idx_p for cl in s_clusters for idx_p in cl['indices']}
        aux_bars = []
        for idx_p, m in enumerate(meta):
            if idx_p in s_assigned:
                continue
            if lead_minus_s and m['h'] < 0.30 * core_h and m['minx'] <= minx + 0.22 * raw_w:
                continue
            is_tiny_dot = (m['h'] < 0.28 * core_h and m['w'] < 0.24 * core_h) or (
                m['h'] < 0.24 * core_h and m['w'] < 0.35 * core_h and (0.5 * (m['miny'] + m['maxy']) >= med_bottom - 0.26 * core_h)
            )
            if is_tiny_dot:
                continue
            if m['h'] < 0.34 * core_h and 0.16 * core_h <= m['w'] <= 1.15 * core_h and m['w'] > 1.30 * max(m['h'], 0.02):
                aux_bars.append((idx_p, m))

        for idx_p, m in aux_bars:
            if not s_clusters:
                slant_pen += 1.5
                continue
            ymid_m = 0.5 * (m['miny'] + m['maxy'])
            nearest = None
            best_cd = 1e9
            for cl in s_clusters:
                pts_cl = [p for idx_s in cl['indices'] for p in positions[idx_s]]
                near_x = [p[0] for p in pts_cl if abs(p[1] - ymid_m) <= 0.28 * core_h]
                if near_x:
                    sx = statistics.mean(near_x)
                    if m['minx'] - 0.06 * core_h <= sx <= m['maxx'] + 0.06 * core_h:
                        d_c = abs(sx - m['xmid'])
                        if d_c < best_cd:
                            best_cd = d_c
                            nearest = cl
            if nearest is None:
                nearest = min(
                    s_clusters,
                    key=lambda cl: max(0.0, cl['minx'] - m['maxx'], m['minx'] - cl['maxx']),
                )
            gap_to_cl = max(0.0, nearest['minx'] - m['maxx'], m['minx'] - nearest['maxx'])
            if gap_to_cl > 0.45 * core_h:
                slant_pen += 1.5
            else:
                nearest['indices'].append(idx_p)
                nearest['minx'] = min(nearest['minx'], m['minx'])
                nearest['maxx'] = max(nearest['maxx'], m['maxx'])
                nearest['miny'] = min(nearest['miny'], m['miny'])
                nearest['maxy'] = max(nearest['maxy'], m['maxy'])

        def _check_7_crossbar(cl_positions, c_miny, c_maxy, c_h) -> float:
            if len(cl_positions) < 2:
                return 1.5
            main_st = max(cl_positions, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
            found_mid_bar = False
            for st in cl_positions:
                if st is main_st:
                    continue
                sxs = [p[0] for p in st]
                sys_ = [p[1] for p in st]
                bw, bh = max(sxs) - min(sxs), max(sys_) - min(sys_)
                mid_yb = 0.5 * (min(sys_) + max(sys_))
                if bh < 0.34 * c_h and bw >= 0.16 * c_h and bw > 1.30 * max(bh, 0.02) and c_miny + 0.20 * c_h <= mid_yb <= c_maxy - 0.18 * c_h:
                    found_mid_bar = True
                    near_x = [p[0] for p in main_st if abs(p[1] - mid_yb) <= 0.24 * c_h]
                    stem_x = statistics.mean(near_x) if near_x else 0.5 * (min(p[0] for p in main_st) + max(p[0] for p in main_st))
                    if min(sxs) > stem_x - 0.03 * c_h or max(sxs) < stem_x + 0.03 * c_h:
                        return 1.6
            return 0.0 if found_mid_bar else 1.5

        digits_only = [c for c in target if c.isdigit()]
        if len(digits_only) >= 2 and len(s_clusters) == len(digits_only):
            for d_ch, cl in zip(digits_only, s_clusters):
                cl_pos = [positions[i] for i in cl['indices']]
                cl_pts = [p for st in cl_pos for p in st]
                if not cl_pts:
                    continue
                c_minx, c_maxx = min(p[0] for p in cl_pts), max(p[0] for p in cl_pts)
                c_miny, c_maxy = min(p[1] for p in cl_pts), max(p[1] for p in cl_pts)
                c_w, c_h = max(0.1, c_maxx - c_minx), max(0.1, c_maxy - c_miny)
                if d_ch == '5':
                    top_xs_c = [p[0] for p in cl_pts if p[1] <= c_miny + 0.28 * c_h]
                    if not top_xs_c or (max(top_xs_c) - min(top_xs_c)) < 0.36 * c_w or max(top_xs_c) < c_minx + 0.56 * c_w:
                        slant_pen += 1.4
                elif d_ch == '7':
                    slant_pen += _check_7_crossbar(cl_pos, c_miny, c_maxy, c_h)
                    main_7 = max(cl_pos, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
                    rm_7 = max(main_7, key=lambda p: p[0])
                    if rm_7[1] > c_miny + 0.34 * c_h:
                        slant_pen += 0.9

        if len(tgt_stripped) == 1:
            asp = raw_w / raw_h
            miny_s = min(p[1] for p in pts)
            maxy_s = max(p[1] for p in pts)
            if tgt_stripped == '1' and asp > 0.52:
                slant_pen += (asp - 0.52) * 3.5
            elif tgt_stripped == '2':
                bot_xs_2 = [p[0] for p in pts if p[1] >= maxy_s - 0.22 * raw_h]
                mid_xs_2 = [p[0] for p in pts if miny_s + 0.25 * raw_h <= p[1] <= miny_s + 0.55 * raw_h]
                if (not bot_xs_2 or (max(bot_xs_2) - min(bot_xs_2)) < 0.42 * raw_w) or (
                    not mid_xs_2 or statistics.mean(mid_xs_2) < minx + 0.42 * raw_w
                ):
                    slant_pen += 0.9
            elif tgt_stripped == '5':
                top_xs_5 = [p[0] for p in pts if p[1] <= miny_s + 0.24 * raw_h]
                if not top_xs_5 or (max(top_xs_5) - min(top_xs_5)) < 0.38 * raw_w or max(top_xs_5) < minx + 0.56 * raw_w:
                    slant_pen += 0.9
            elif tgt_stripped == '7':
                tallest_7 = max(positions, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
                rightmost_7 = max(tallest_7, key=lambda p: p[0])
                if rightmost_7[1] > miny_s + 0.32 * raw_h:
                    slant_pen += 0.9
                slant_pen += _check_7_crossbar(positions, miny_s, maxy_s, raw_h)
            elif tgt_stripped == '8':
                mid_y = 0.5 * (miny_s + maxy_s)
                top_pts = [p for p in pts if p[1] <= mid_y]
                bot_pts = [p for p in pts if p[1] >= mid_y]
                if top_pts and bot_pts:
                    misalign = abs(statistics.mean(p[0] for p in top_pts) - statistics.mean(p[0] for p in bot_pts)) / raw_h
                    if misalign > 0.18:
                        slant_pen += (misalign - 0.18) * 5.0
                    w_top = max(0.05, max(p[0] for p in top_pts) - min(p[0] for p in top_pts))
                    w_bot = max(0.05, max(p[0] for p in bot_pts) - min(p[0] for p in bot_pts))
                    lobe_ratio = w_top / w_bot
                    if lobe_ratio < 0.48:
                        slant_pen += (0.48 - lobe_ratio) * 3.0
                    elif lobe_ratio > 2.05:
                        slant_pen += (lobe_ratio - 2.05) * 2.0
            elif tgt_stripped in ('4', '9'):
                d_sl = _digit_component_slant(positions)
                if abs(d_sl) > 0.15:
                    slant_pen += (abs(d_sl) - 0.15) * 4.5
                if asp > 0.92:
                    slant_pen += (asp - 0.92) * 3.0
                elif asp < 0.26:
                    slant_pen += (0.26 - asp) * 3.0
                if tgt_stripped == '4':
                    has_tl = any(p[0] <= minx + 0.38 * raw_w and p[1] <= miny_s + 0.28 * raw_h for p in pts)
                    has_ll = any(p[0] <= minx + 0.32 * raw_w and p[1] >= maxy_s - 0.25 * raw_h for p in pts)
                    if not has_tl or has_ll:
                        slant_pen += 0.9

    word_pen = 0.0
    if not is_numeric and ' ' not in target and (tgt_stripped == 'P' or (len(target) >= 2 and target[0] == 'P')):
        p_strokes = [
            st for st, m in zip(positions, meta)
            if m['minx'] <= minx + 0.48 * core_h
            and not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)
        ]
        p_pts = [p for st in p_strokes for p in st]
        if p_pts:
            p_minx, p_maxx = min(p[0] for p in p_pts), max(p[0] for p in p_pts)
            p_miny, p_maxy = min(p[1] for p in p_pts), max(p[1] for p in p_pts)
            p_w, p_h = max(0.1, p_maxx - p_minx), max(0.1, p_maxy - p_miny)
            right_ys = [p[1] for p in p_pts if p[0] >= p_minx + 0.45 * p_w]
            if (p_w < 0.28 * p_h or not right_ys
                    or min(right_ys) > p_miny + 0.26 * p_h
                    or max(right_ys) > p_miny + 0.72 * p_h):
                word_pen += 2.0

    if not is_numeric and ' ' not in target and len(target) >= 2:

        if target[0] == 'H':
            h_tall = [
                m for m in meta
                if m['minx'] <= minx + 1.25 * core_h and m['h'] >= 0.40 * core_h
            ]
            h_bars = [
                m for m in meta
                if m['minx'] <= minx + 1.25 * core_h and m['h'] < 0.30 * core_h
                and m['w'] >= 0.18 * core_h
            ]
            if len(h_tall) >= 2:
                h_tall_sorted = sorted(h_tall, key=lambda m: m['minx'])
                s1, s2 = h_tall_sorted[0], h_tall_sorted[1]
                h_miny = min(s1['miny'], s2['miny'])
                h_maxy = max(s1['maxy'], s2['maxy'])
                h_span_y = max(0.1, h_maxy - h_miny)
                if (s2['minx'] - s1['maxx']) > 0.28 * core_h:
                    has_bridge = any(
                        b['minx'] <= s1['maxx'] + 0.18 * core_h
                        and b['maxx'] >= s2['minx'] - 0.18 * core_h
                        and h_miny + 0.22 * h_span_y <= 0.5 * (b['miny'] + b['maxy']) <= h_maxy - 0.22 * h_span_y
                        for b in h_bars
                    )
                    if not has_bridge:
                        word_pen += 1.4
                has_bot_bar = any(
                    b['minx'] <= s1['maxx'] + 0.20 * core_h
                    and b['maxx'] >= s2['minx'] - 0.20 * core_h
                    and 0.5 * (b['miny'] + b['maxy']) > h_maxy - 0.25 * h_span_y
                    for b in h_bars
                )
                if has_bot_bar:
                    word_pen += 1.6
            if len(target) >= 2 and target[1] not in 'bdfhklt':
                n_lead_stems = sum(
                    1 for m in meta
                    if m['minx'] <= minx + 1.25 * core_h and m['h'] >= 0.50 * core_h
                )
                if n_lead_stems >= 3:
                    word_pen += 1.5

        if target[0] == 'E':
            e_meta = [m for m in meta if m['minx'] <= minx + 0.62 * core_h]
            e_pts = [
                p for st, m in zip(positions, meta)
                if m['minx'] <= minx + 0.62 * core_h
                and not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)
                for p in st
            ]
            if e_pts:
                e_minx, e_maxx = min(p[0] for p in e_pts), max(p[0] for p in e_pts)
                e_miny, e_maxy = min(p[1] for p in e_pts), max(p[1] for p in e_pts)
                e_w, e_h = max(0.1, e_maxx - e_minx), max(0.1, e_maxy - e_miny)
                has_tr = any(p[1] <= e_miny + 0.30 * e_h and p[0] >= e_minx + 0.35 * e_w for p in e_pts)
                has_br = any(p[1] >= e_maxy - 0.30 * e_h and p[0] >= e_minx + 0.35 * e_w for p in e_pts)
                if not has_tr or not has_br:
                    word_pen += 1.6
            if any(m['h'] < 0.26 * core_h and m['w'] > 1.15 * core_h for m in e_meta):
                word_pen += 1.3

        if any(c in 'EFTH' for c in target):
            tall_w = [m for m in meta if m['h'] >= 0.35 * core_h]
            if tall_w:
                for m in meta:
                    if m['h'] < 0.24 * core_h and m['w'] >= 0.22 * core_h and m['w'] > 1.8 * max(m['h'], 0.02):
                        nearest = min(tall_w, key=lambda b: abs(b['xmid'] - m['xmid']))
                        if m['maxy'] < nearest['miny'] - 0.22 * core_h:
                            word_pen += 1.3

        if not is_short_sym and not is_all_caps_word(target) and len(target) >= 4:
            w_body = [
                m for m in meta
                if m['h'] >= 0.28 * core_h
                and not (m['h'] < 0.26 * core_h and m['w'] > 1.65 * max(m['h'], 0.02))
            ]
            w_cl = []
            for m in sorted(w_body, key=lambda item: item['minx']):
                if not w_cl:
                    w_cl.append({'indices': [m.get('idx', -1)], 'minx': m['minx'], 'maxx': m['maxx'], 'miny': m['miny'], 'maxy': m['maxy'], 'w': max(0.05, m['w'])})
                else:
                    prev = w_cl[-1]
                    overlap = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
                    contained = (m['minx'] >= prev['minx'] - 0.02 * core_h and m['maxx'] <= prev['maxx'] + 0.02 * core_h)
                    if contained or overlap >= 0.30 * min(prev['w'], max(0.05, m['w'])):
                        prev['indices'].append(m.get('idx', -1))
                        prev['minx'] = min(prev['minx'], m['minx'])
                        prev['maxx'] = max(prev['maxx'], m['maxx'])
                        prev['miny'] = min(prev['miny'], m['miny'])
                        prev['maxy'] = max(prev['maxy'], m['maxy'])
                        prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
                    else:
                        w_cl.append({'indices': [m.get('idx', -1)], 'minx': m['minx'], 'maxx': m['maxx'], 'miny': m['miny'], 'maxy': m['maxy'], 'w': max(0.05, m['w'])})
            if len(w_cl) >= 2:
                gaps = [(b['minx'] - a['maxx']) / core_h for a, b in zip(w_cl, w_cl[1:])]
                for g in gaps:
                    if g < -0.04:
                        word_pen += (-0.04 - g) * 3.5
                if len(gaps) >= 3:
                    sd = statistics.stdev(gaps)
                    if sd > 0.14:
                        word_pen += (sd - 0.14) * 3.5
            if core_h >= 2.0 and eff_chars > 0.5:
                w_per_eff = raw_w / eff_chars
                if w_per_eff < 2.15:
                    word_pen += (2.15 - w_per_eff) * 0.75
                elif w_per_eff > 3.75:
                    word_pen += (w_per_eff - 3.75) * 0.55

            if target[0] == 'i' and w_cl and w_cl[0]['w'] > 0.65 * core_h:
                has_narrow_lead = any(
                    m['w'] < 0.28 * core_h and m['minx'] <= minx + 0.15 * core_h
                    for m in w_body
                )
                if not has_narrow_lead:
                    word_pen += 1.5

            if target[0].isupper() and any(c in 'acemnorsuvwxz' for c in target[1:]) and len(w_cl) >= 2:
                cap_h_w = w_cl[0]['maxy'] - w_cl[0]['miny']
                sorted_hs = sorted(c['maxy'] - c['miny'] for c in w_cl[1:])
                low_xh = sorted_hs[len(sorted_hs) // 3]
                if low_xh > 0.5 and cap_h_w < 1.28 * low_xh:
                    word_pen += (1.32 - cap_h_w / low_xh) * 4.5
                if low_xh > 0.5 and cap_h_w > 2.45 * low_xh:
                    word_pen += (cap_h_w / low_xh - 2.45) * 1.8

            # Deadband intra-word x-height consistency (preserves natural variation, penalizes 2x jumps & tail shrink)
            xh_cands_w = w_cl[1:] if target[0].isupper() else w_cl
            body_chars_w = target[1:] if target[0].isupper() else target
            n_tall_exp = sum(1 for c in body_chars_w if c.isupper() or c in 'bdfhkltgjpqy')
            if len(xh_cands_w) >= 3:
                by_h = sorted(xh_cands_w, key=lambda c: c['maxy'] - c['miny'])
                keep_n = max(3, len(by_h) - n_tall_exp) if len(by_h) > 3 else len(by_h)
                body_cls = by_h[:keep_n]
                body_hs = [c['maxy'] - c['miny'] for c in body_cls]
                med_bh = statistics.median(body_hs)
                if len(body_cls) >= 3 and med_bh > 0.5:
                    cv = statistics.stdev(body_hs) / med_bh
                    mm_ratio = max(body_hs) / max(0.1, min(body_hs))
                    if cv > 0.21:
                        word_pen += (cv - 0.21) * 4.5
                    if mm_ratio > 1.62:
                        word_pen += (mm_ratio - 1.62) * 1.8
                    if len(body_cls) >= 4:
                        lr_cls = sorted(body_cls, key=lambda c: c['minx'])
                        half_n = len(lr_cls) // 2
                        med_left = statistics.median(c['maxy'] - c['miny'] for c in lr_cls[:half_n])
                        med_right = statistics.median(c['maxy'] - c['miny'] for c in lr_cls[half_n:])
                        if med_left > 0.3:
                            lr = med_right / med_left
                            if lr < 0.76 or lr > 1.32:
                                word_pen += min(2.0, abs(lr - 1.0) - 0.24) * 3.0

            # Deadband intra-word slant spread
            w_slants = []
            for c in w_cl:
                if (c['maxy'] - c['miny']) >= 0.35 * core_h:
                    c_idxs = [i for i in c['indices'] if 0 <= i < len(positions)]
                    if c_idxs:
                        w_slants.append(_digit_component_slant([positions[i] for i in c_idxs]))
            if len(w_slants) >= 2:
                sl_spread = max(w_slants) - min(w_slants)
                if sl_spread > 0.28:
                    word_pen += (sl_spread - 0.28) * 2.2
                sl_mean = abs(statistics.mean(w_slants))
                if sl_mean > 0.22:
                    word_pen += (sl_mean - 0.22) * 2.5

    if not is_numeric and ' ' not in target and (tgt_stripped == 'T' or (len(target) >= 2 and target[0] == 'T')):
        t_cands = [m for m in meta if m['minx'] <= minx + 0.95 * core_h and not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)]
        t_tall = [m for m in t_cands if m['h'] >= 0.45 * core_h]
        t_bars = [m for m in t_cands if m['h'] < 0.30 * core_h and m['w'] >= 0.24 * core_h]
        if t_tall:
            stem_t = max(t_tall, key=lambda m: m['h'])
            t_h = max(0.5, stem_t['h'])
            top_pts_t = [p[0] for p in positions[stem_t['idx']] if p[1] <= stem_t['miny'] + 0.25 * t_h]
            stem_top_x = statistics.mean(top_pts_t) if top_pts_t else stem_t['xmid']
            has_top_t = any(
                0.5 * (b['miny'] + b['maxy']) <= stem_t['miny'] + 0.30 * t_h
                and b['maxy'] >= stem_t['miny'] - 0.22 * core_h
                and b['w'] >= 0.35 * t_h
                and b['minx'] <= stem_top_x + 0.08 * t_h
                and b['maxx'] >= stem_top_x - 0.08 * t_h
                for b in t_bars
            )
            if not has_top_t:
                t_pts = positions[stem_t['idx']]
                top_xs_1 = [p[0] for p in t_pts if p[1] <= stem_t['miny'] + 0.25 * t_h]
                if not top_xs_1 or (max(top_xs_1) - min(top_xs_1)) < 0.38 * t_h:
                    word_pen += 1.4

    if not is_numeric and ' ' not in target and (tgt_stripped == 'F' or (len(target) >= 2 and target[0] == 'F')):
        f_pts_c = [
            p for st, m in zip(positions, meta)
            if m['minx'] <= minx + 0.42 * core_h and not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)
            for p in st
        ]
        if f_pts_c:
            fc_minx, fc_maxx = min(p[0] for p in f_pts_c), max(p[0] for p in f_pts_c)
            fc_miny, fc_maxy = min(p[1] for p in f_pts_c), max(p[1] for p in f_pts_c)
            fc_w, fc_h = max(0.1, fc_maxx - fc_minx), max(0.1, fc_maxy - fc_miny)
            has_top_f = any(p[1] <= fc_miny + 0.30 * fc_h and p[0] >= fc_minx + 0.32 * fc_w for p in f_pts_c)
            has_mid_f = any(fc_miny + 0.28 * fc_h <= p[1] <= fc_maxy - 0.24 * fc_h and p[0] >= fc_minx + 0.28 * fc_w for p in f_pts_c)
            if not has_top_f or not has_mid_f:
                word_pen += 1.4

    if not is_numeric and ' ' not in target and len(target) >= 1:
        word_bars = [
            m for m in meta
            if m['h'] < 0.32 * core_h and m['w'] >= 0.15 * core_h and m['w'] > 1.38 * max(m['h'], 0.02)
        ]
        word_stems = [m for m in meta if m['h'] >= 0.38 * core_h]
        if '-' not in target and '=' not in target and word_stems:
            for bm in word_bars:
                if bm['w'] < 0.20 * core_h or bm['w'] <= 1.55 * max(bm['h'], 0.02):
                    continue
                ym_b = 0.5 * (bm['miny'] + bm['maxy'])
                crosses_any = False
                for sm in word_stems:
                    near_x = [p[0] for p in positions[sm['idx']] if abs(p[1] - ym_b) <= 0.28 * core_h]
                    if near_x:
                        sx = statistics.mean(near_x)
                        if bm['minx'] - 0.05 * core_h <= sx <= bm['maxx'] + 0.05 * core_h:
                            crosses_any = True
                            break
                if crosses_any:
                    continue
                anchors_spine = any(
                    sm['h'] >= 0.55 * core_h
                    and abs(bm['minx'] - min(p[0] for p in positions[sm['idx']])) <= 0.18 * core_h
                    and sm['miny'] - 0.24 * core_h <= ym_b <= sm['maxy'] + 0.15 * core_h
                    for sm in word_stems
                )
                if anchors_spine:
                    continue
                sits_over_top = any(
                    sm['h'] >= 0.55 * core_h
                    and bm['minx'] - 0.10 * core_h <= sm['xmid'] <= bm['maxx'] + 0.10 * core_h
                    and sm['miny'] - 0.22 * core_h <= bm['maxy'] <= sm['miny'] + 0.25 * core_h
                    for sm in word_stems
                )
                sits_under_bot = any(
                    sm['h'] >= 0.55 * core_h
                    and bm['minx'] - 0.10 * core_h <= sm['xmid'] <= bm['maxx'] + 0.10 * core_h
                    and sm['maxy'] - 0.25 * core_h <= bm['miny'] <= sm['maxy'] + 0.22 * core_h
                    for sm in word_stems
                )
                if not sits_over_top and not sits_under_bot:
                    word_pen += 1.4

        n_tf = target.count('t') + target.count('f')
        if n_tf > 0 and word_stems:
            n_crossed_tf = 0
            for sm in word_stems:
                if sm['h'] < 0.42 * core_h:
                    continue
                s_h = max(0.5, sm['h'])
                s_pts = positions[sm['idx']]
                has_bar_cross = False
                for bm in word_bars:
                    ym_b = 0.5 * (bm['miny'] + bm['maxy'])
                    if not (sm['miny'] + 0.12 * s_h <= ym_b <= sm['maxy'] - 0.08 * s_h):
                        continue
                    near_x = [p[0] for p in s_pts if abs(p[1] - ym_b) <= 0.28 * core_h]
                    sx = statistics.mean(near_x) if near_x else sm['xmid']
                    if bm['minx'] <= sx + 0.03 * core_h and bm['maxx'] >= sx - 0.03 * core_h:
                        has_bar_cross = True
                        break
                if has_bar_cross:
                    n_crossed_tf += 1
            if n_crossed_tf < n_tf:
                word_pen += 1.35 * (n_tf - n_crossed_tf)
        if (not is_all_caps_word(target)
                and any(c in target for c in 'tf')
                and not any(p in target for p in ('tt', 'ff', 'ft', 'tf'))
                and '-' not in target and '=' not in target and word_stems):
            for bm in word_bars:
                if bm['w'] < 0.20 * core_h:
                    continue
                ym_b = 0.5 * (bm['miny'] + bm['maxy'])
                crossed_xs = []
                for sm in word_stems:
                    if target[0] == 'H' and sm['minx'] <= minx + 1.25 * core_h:
                        continue
                    if not (sm['miny'] + 0.08 * sm['h'] <= ym_b <= sm['maxy'] - 0.08 * sm['h']):
                        continue
                    near_x = [p[0] for p in positions[sm['idx']] if abs(p[1] - ym_b) <= 0.28 * core_h]
                    sx = statistics.mean(near_x) if near_x else sm['xmid']
                    if bm['minx'] - 0.03 * core_h <= sx <= bm['maxx'] + 0.03 * core_h:
                        crossed_xs.append(sx)
                if len(crossed_xs) >= 2 and (max(crossed_xs) - min(crossed_xs)) >= 0.25 * core_h:
                    word_pen += 1.5

    if not is_numeric and ' ' not in target and (tgt_stripped == 'f' or (len(target) >= 2 and (target[0] == 'f' or target[-1] == 'f'))):
        if tgt_stripped == 'f' or target[0] == 'f':
            f_cands = [m for m in meta if m['minx'] <= minx + 0.85 * core_h]
        else:
            f_cands = [m for m in meta if m['maxx'] >= maxx - 0.85 * core_h]
        f_tall = [m for m in f_cands if m['h'] >= 0.45 * core_h]
        f_bars = [m for m in f_cands if m['h'] < 0.26 * core_h and m['w'] >= 0.16 * core_h]
        if f_tall:
            stem_f = max(f_tall, key=lambda m: m['h'])
            f_h = max(0.5, stem_f['h'])
            stem_x = stem_f['xmid']
            if f_bars:
                has_cross_f = any(b['minx'] < stem_x - 0.04 * f_h and b['maxx'] > stem_x + 0.08 * f_h for b in f_bars)
                if not has_cross_f:
                    word_pen += 1.4
            elif len(f_tall) == 1:
                f_idx = meta.index(stem_f)
                f_pts = positions[f_idx]
                f_mid_y = 0.5 * (stem_f['miny'] + stem_f['maxy'])
                has_top_r = any(p[1] <= stem_f['miny'] + 0.30 * f_h and p[0] > stem_x + 0.08 * f_h for p in f_pts)
                has_mid_r = any(abs(p[1] - f_mid_y) <= 0.24 * f_h and p[0] > stem_x + 0.08 * f_h for p in f_pts)
                if not (has_top_r and has_mid_r):
                    word_pen += 1.4

    if tgt_stripped in ('X', 'x'):
        raw_hx = max(0.1, max(p[1] for p in pts) - min(p[1] for p in pts))
        miny_x = min(p[1] for p in pts)
        xmid_x = minx + 0.5 * raw_w
        ymid_x = miny_x + 0.5 * raw_hx
        aspect_x = raw_w / raw_hx
        if aspect_x < 0.58 or aspect_x > 1.38:
            word_pen += 2.2
        if raw_hx < 3.0:
            word_pen += 1.8
        q_tl = any(p[0] <= xmid_x - 0.12 * raw_w and p[1] <= ymid_x - 0.12 * raw_hx for p in pts)
        q_tr = any(p[0] >= xmid_x + 0.12 * raw_w and p[1] <= ymid_x - 0.12 * raw_hx for p in pts)
        q_bl = any(p[0] <= xmid_x - 0.12 * raw_w and p[1] >= ymid_x + 0.12 * raw_hx for p in pts)
        q_br = any(p[0] >= xmid_x + 0.12 * raw_w and p[1] >= ymid_x + 0.12 * raw_hx for p in pts)
        q_cross = any(abs(p[0] - xmid_x) <= 0.18 * raw_w and abs(p[1] - ymid_x) <= 0.22 * raw_hx for p in pts)
        if not q_cross:
            for st in positions:
                for a, b in zip(st, st[1:]):
                    mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                    if abs(mx - xmid_x) <= 0.18 * raw_w and abs(my - ymid_x) <= 0.22 * raw_hx:
                        q_cross = True
                        break
                if q_cross:
                    break
        if not (q_tl and q_tr and q_bl and q_br and q_cross):
            word_pen += 1.4
        elif len(positions) >= 2:
            main_two = sorted(positions, key=lambda st: (max(p[0] for p in st) - min(p[0] for p in st)) + (max(p[1] for p in st) - min(p[1] for p in st)), reverse=True)[:2]
            s0, s1 = main_two[0], main_two[1]
            dx0, dy0 = s0[-1][0] - s0[0][0], s0[-1][1] - s0[0][1]
            dx1, dy1 = s1[-1][0] - s1[0][0], s1[-1][1] - s1[0][1]
            w0, h0 = max(p[0] for p in s0) - min(p[0] for p in s0), max(p[1] for p in s0) - min(p[1] for p in s0)
            w1, h1 = max(p[0] for p in s1) - min(p[0] for p in s1), max(p[1] for p in s1) - min(p[1] for p in s1)
            opp_slopes = ((dx0 * dy0 > 0 and dx1 * dy1 < 0) or (dx0 * dy0 < 0 and dx1 * dy1 > 0))
            if min(w0, w1) < 0.50 * raw_w or min(h0, h1) < 0.50 * raw_hx or not opp_slopes:
                word_pen += 1.6

    if tgt_stripped in ('a', 'c', 'e', 'm', 'n', 'o', 'r', 's', 'u', 'v', 'w', 'z'):
        raw_hl = max(0.1, max(p[1] for p in pts) - min(p[1] for p in pts))
        max_asp = 1.95 if tgt_stripped in ('m', 'w') else 1.48
        if raw_w / raw_hl > max_asp:
            word_pen += 1.6
        if raw_hl < 1.65:
            word_pen += 1.6
        if tgt_stripped == 'm':
            word_pen += _lower_m_penalty(positions)

    if tgt_stripped == 'd' or (len(tgt_stripped) == 2 and tgt_stripped[0] == 'd'):
        d_cands = [m for m in meta if m['minx'] <= minx + 0.65 * core_h and m['h'] >= 0.45 * core_h]
        if d_cands:
            dm = d_cands[0]
            d_pts = positions[dm['idx']]
            d_w, d_h = max(0.1, dm['w']), max(0.1, dm['h'])
            has_bowl_mid = any(p[0] <= dm['minx'] + 0.45 * d_w and dm['miny'] + 0.42 * d_h <= p[1] <= dm['maxy'] - 0.15 * d_h for p in d_pts)
            if not has_bowl_mid:
                word_pen += 1.5

    if not is_numeric and ' ' not in target and len(target) >= 3 and target[0].isupper() and len(target) >= 2 and target[1] in 'acemnorsuvwxz':
        c_ord = sorted(
            [m for m in body if m['h'] >= 0.25 * core_h],
            key=lambda m: m['minx'],
        )
        if len(c_ord) >= 3:
            body_hs = sorted(m['h'] for m in c_ord[1:] if m['h'] <= 0.72 * core_h)
            ov_01 = min(c_ord[0]['maxx'], c_ord[1]['maxx']) - max(c_ord[0]['minx'], c_ord[1]['minx'])
            touch_01 = (
                ov_01 > 0.0
                or _clusters_touch(
                    {**c_ord[0], 'indices': [c_ord[0]['idx']]},
                    {**c_ord[1], 'indices': [c_ord[1]['idx']]},
                    positions,
                    0.20 * max(core_h, c_ord[0]['h']),
                )
            )
            if body_hs and not touch_01:
                med_xh_e = statistics.median(body_hs)
                if c_ord[1]['h'] > 1.60 * max(0.8, med_xh_e):
                    word_pen += 1.6

    if not is_numeric and ' ' not in target and len(target) >= 2 and n_desc > 0 and n_norm > 0:
        has_xtop, med_xtop, x_h = _estimate_x_band(target, base_cands, med_bottom, core_h)
        ref_h_d = x_h if has_xtop else core_h
        for du in _weighted_desc_xs(target, 'gjpqy'):
            d_strokes = [
                m for m in body
                if abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - du) <= desc_tol
            ]
            if d_strokes:
                deepest = max(d_strokes, key=lambda m: m['maxy'])
                grp = [
                    m for m in d_strokes
                    if min(m['maxx'], deepest['maxx']) - max(m['minx'], deepest['minx'])
                    >= 0.25 * min(max(0.05, m['w']), max(0.05, deepest['w']))
                ] or [deepest]
                d_maxy = max(m['maxy'] for m in grp)
                d_miny = min(m['miny'] for m in grp)
            else:
                slot_pts = [p for p in pts if abs(((p[0] - minx) / max(raw_w, 1.0)) - du) <= desc_tol]
                if not slot_pts:
                    continue
                d_maxy = max(p[1] for p in slot_pts)
                d_miny = min(p[1] for p in slot_pts)
            if d_maxy < med_bottom + 0.34 * ref_h_d:
                word_pen += 1.6
            if has_xtop and (d_maxy - d_miny) < 1.30 * x_h:
                word_pen += 1.5
            if has_xtop and d_miny > med_xtop + 0.22 * x_h:
                word_pen += 1.5
        for du in _weighted_desc_xs(target, 'J'):
            d_strokes = [
                m for m in body
                if abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - du) <= desc_tol
            ]
            if d_strokes:
                deepest = max(d_strokes, key=lambda m: m['maxy'])
                grp = [
                    m for m in d_strokes
                    if min(m['maxx'], deepest['maxx']) - max(m['minx'], deepest['minx'])
                    >= 0.25 * min(max(0.05, m['w']), max(0.05, deepest['w']))
                ] or [deepest]
                d_maxy = max(m['maxy'] for m in grp)
                d_miny = min(m['miny'] for m in grp)
                if d_maxy < med_bottom + 0.16 * ref_h_d:
                    word_pen += 1.6
                if has_xtop and d_miny > med_xtop + 0.22 * x_h:
                    word_pen += 1.5

    # Systemic lowercase ascender height gate (b/d/f/h/k/l must rise clearly above x-height)
    if (not is_numeric and ' ' not in target and not is_all_caps_word(target)
            and len(target) >= 3 and any(c in target for c in 'bdfhkl')
            and any(c in target for c in 'acemnorsuvwxz')):
        has_xtop_a, med_xtop_a, x_h_a = _estimate_x_band(target, base_cands, med_bottom, core_h)
        if has_xtop_a:
            asc_tol = min(0.28, max(0.08, 0.78 / max(1, len(target))))
            for au in _weighted_desc_xs(target, 'bdfhkl'):
                a_strokes = [
                    m for m in body
                    if abs(((m['xmid'] - minx) / max(raw_w, 1.0)) - au) <= asc_tol
                ]
                if a_strokes:
                    a_miny = min(m['miny'] for m in a_strokes)
                else:
                    slot_pts_a = [p for p in pts if abs(((p[0] - minx) / max(raw_w, 1.0)) - au) <= asc_tol]
                    if not slot_pts_a:
                        continue
                    a_miny = min(p[1] for p in slot_pts_a)
                if med_bottom - a_miny < 1.35 * x_h_a:
                    word_pen += 1.6

    # Lowercase 'p'-vs-'b' guard (single 'p' and multi-char non-numeric single words like 'Up', 'dp', 'pre')
    if not is_numeric and ' ' not in target:
        if tgt_stripped == 'p':
            word_pen += _lower_p_penalty(positions)
        elif 'p' in target and len(target) >= 2 and body:
            p_cls = []
            for m_p in sorted(body, key=lambda item: item['minx']):
                if not p_cls:
                    p_cls.append({'indices': [m_p['idx']], 'minx': m_p['minx'], 'maxx': m_p['maxx'], 'miny': m_p['miny'], 'maxy': m_p['maxy'], 'w': max(0.05, m_p['w'])})
                else:
                    prev_p = p_cls[-1]
                    ov_p = min(prev_p['maxx'], m_p['maxx']) - max(prev_p['minx'], m_p['minx'])
                    touch_p = (
                        prev_p['w'] <= 0.45 * core_h
                        and m_p['w'] <= 0.65 * core_h
                        and (m_p['maxx'] - prev_p['minx']) <= 0.85 * core_h
                        and _clusters_touch(prev_p, {**m_p, 'indices': [m_p['idx']]}, positions, 0.18 * core_h)
                    )
                    if ov_p >= 0.28 * min(prev_p['w'], max(0.05, m_p['w'])) or touch_p:
                        prev_p['indices'].append(m_p['idx'])
                        prev_p['minx'] = min(prev_p['minx'], m_p['minx'])
                        prev_p['maxx'] = max(prev_p['maxx'], m_p['maxx'])
                        prev_p['miny'] = min(prev_p['miny'], m_p['miny'])
                        prev_p['maxy'] = max(prev_p['maxy'], m_p['maxy'])
                        prev_p['w'] = max(0.05, prev_p['maxx'] - prev_p['minx'])
                    else:
                        p_cls.append({'indices': [m_p['idx']], 'minx': m_p['minx'], 'maxx': m_p['maxx'], 'miny': m_p['miny'], 'maxy': m_p['maxy'], 'w': max(0.05, m_p['w'])})
            for du_p in _weighted_desc_xs(target, 'p'):
                cands_p = [
                    cl for cl in p_cls
                    if abs(((0.5 * (cl['minx'] + cl['maxx']) - minx) / max(raw_w, 1.0)) - du_p) <= desc_tol
                ]
                if cands_p:
                    best_p_cl = min(cands_p, key=lambda cl: abs(((0.5 * (cl['minx'] + cl['maxx']) - minx) / max(raw_w, 1.0)) - du_p))
                    word_pen += _lower_p_penalty([positions[i] for i in best_p_cl['indices']])

    # Broken left-footed 'Q' guard (penalize bottom foot sticking far left of the oval)
    if not is_numeric and ' ' not in target and (tgt_stripped == 'Q' or (len(tgt_stripped) >= 2 and tgt_stripped[0] == 'Q')):
        q_pts = [
            p for st, m in zip(positions, meta)
            if m['minx'] <= minx + 0.85 * core_h
            and not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)
            for p in st
        ]
        if len(q_pts) >= 4:
            q_minx = min(p[0] for p in q_pts)
            q_maxx = max(p[0] for p in q_pts)
            q_miny = min(p[1] for p in q_pts)
            q_maxy = max(p[1] for p in q_pts)
            q_w, q_h = max(0.2, q_maxx - q_minx), max(0.5, q_maxy - q_miny)
            upper_xs = [p[0] for p in q_pts if p[1] <= q_miny + 0.65 * q_h]
            bot_xs = [p[0] for p in q_pts if p[1] >= q_maxy - 0.30 * q_h]
            if upper_xs and bot_xs and min(bot_xs) < min(upper_xs) - 0.18 * q_w:
                word_pen += 1.8

    # Initial capital 'K' guard in multi-char non-numeric words (2D-touch cluster from leftmost stroke)
    if not is_numeric and ' ' not in target and len(target) >= 2 and target[0] == 'K':
        k_body = sorted(
            [m for m in meta if not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)],
            key=lambda item: item['minx'],
        )
        if k_body:
            k_cl = {'indices': [k_body[0]['idx']], 'minx': k_body[0]['minx'], 'maxx': k_body[0]['maxx'], 'miny': k_body[0]['miny'], 'maxy': k_body[0]['maxy']}
            cap_h_est = max(core_h, k_cl['maxy'] - k_cl['miny'])
            for m_k in k_body[1:]:
                comb_w = max(k_cl['maxx'], m_k['maxx']) - min(k_cl['minx'], m_k['minx'])
                if comb_w > 1.25 * cap_h_est:
                    continue
                if _clusters_touch(k_cl, {**m_k, 'indices': [m_k['idx']]}, positions, 0.16 * cap_h_est):
                    k_cl['indices'].append(m_k['idx'])
                    k_cl['minx'] = min(k_cl['minx'], m_k['minx'])
                    k_cl['maxx'] = max(k_cl['maxx'], m_k['maxx'])
                    k_cl['miny'] = min(k_cl['miny'], m_k['miny'])
                    k_cl['maxy'] = max(k_cl['maxy'], m_k['maxy'])
                    cap_h_est = max(core_h, k_cl['maxy'] - k_cl['miny'])
            word_pen += _cap_glyph_k_penalty([positions[i] for i in k_cl['indices']])

    # Initial capital 'M' guard in multi-char non-numeric words (reject Greek mu / u / y)
    if not is_numeric and ' ' not in target and len(target) >= 2 and target[0] == 'M':
        m_body = sorted(
            [m for m in meta if not (m['h'] < 0.22 * core_h and m['w'] < 0.22 * core_h)],
            key=lambda item: item['minx'],
        )
        if m_body:
            m_cl = {'indices': [m_body[0]['idx']], 'minx': m_body[0]['minx'], 'maxx': m_body[0]['maxx'], 'miny': m_body[0]['miny'], 'maxy': m_body[0]['maxy']}
            cap_h_est = max(core_h, m_cl['maxy'] - m_cl['miny'])
            for m_k in m_body[1:]:
                if (m_cl['maxx'] - m_cl['minx']) >= 0.55 * cap_h_est:
                    break
                if m_k['miny'] > m_cl['miny'] + 0.35 * cap_h_est:
                    continue
                if _clusters_touch(m_cl, {**m_k, 'indices': [m_k['idx']]}, positions, 0.16 * cap_h_est):
                    m_cl['indices'].append(m_k['idx'])
                    m_cl['minx'] = min(m_cl['minx'], m_k['minx'])
                    m_cl['maxx'] = max(m_cl['maxx'], m_k['maxx'])
                    m_cl['miny'] = min(m_cl['miny'], m_k['miny'])
                    m_cl['maxy'] = max(m_cl['maxy'], m_k['maxy'])
                    cap_h_est = max(core_h, m_cl['maxy'] - m_cl['miny'])
            word_pen += _cap_glyph_m_penalty([positions[i] for i in m_cl['indices']])

    # Lowercase 'm' guard in multi-char words when clusters are well separated (reject narrow 'n' at 'm' slot)
    if not is_numeric and ' ' not in target and 'm' in target and len(target) >= 2 and body:
        m_cls = []
        for m_m in sorted(body, key=lambda item: item['minx']):
            if not m_cls:
                m_cls.append({'indices': [m_m['idx']], 'minx': m_m['minx'], 'maxx': m_m['maxx'], 'w': max(0.05, m_m['w'])})
            else:
                prev_m = m_cls[-1]
                ov_m = min(prev_m['maxx'], m_m['maxx']) - max(prev_m['minx'], m_m['minx'])
                if ov_m >= 0.28 * min(prev_m['w'], max(0.05, m_m['w'])):
                    prev_m['indices'].append(m_m['idx'])
                    prev_m['minx'] = min(prev_m['minx'], m_m['minx'])
                    prev_m['maxx'] = max(prev_m['maxx'], m_m['maxx'])
                    prev_m['w'] = max(0.05, prev_m['maxx'] - prev_m['minx'])
                else:
                    m_cls.append({'indices': [m_m['idx']], 'minx': m_m['minx'], 'maxx': m_m['maxx'], 'w': max(0.05, m_m['w'])})
        if len(m_cls) >= max(2, len(target) - 2):
            m_tol = min(0.28, max(0.08, 0.78 / max(1, len(target))))
            for du_m in _weighted_desc_xs(target, 'm'):
                cands_m = [
                    cl for cl in m_cls
                    if abs(((0.5 * (cl['minx'] + cl['maxx']) - minx) / max(raw_w, 1.0)) - du_m) <= m_tol
                ]
                if cands_m:
                    best_m_cl = min(cands_m, key=lambda cl: abs(((0.5 * (cl['minx'] + cl['maxx']) - minx) / max(raw_w, 1.0)) - du_m))
                    if best_m_cl['w'] < 1.85 * core_h and _lower_m_penalty([positions[i] for i in best_m_cl['indices']]) > 0.0:
                        word_pen += 1.6

    # All-caps geometry gate: uniform cap height, level baseline/top-line, anti-collision, and aspect ratio.
    is_caps_tgt = not is_numeric and is_all_caps_word(target)
    if is_caps_tgt:
        alphas_cap = [c for c in target if c.isalpha()]
        cap_body = [
            m for m in meta
            if m['h'] >= 0.28 * core_h
            and not (m['h'] < 0.26 * core_h and m['w'] > 1.65 * max(m['h'], 0.02))
        ]
        cap_cl = []
        for m in sorted(cap_body, key=lambda item: item['minx']):
            if not cap_cl:
                cap_cl.append({'indices': [m['idx']], 'minx': m['minx'], 'maxx': m['maxx'], 'miny': m['miny'], 'maxy': m['maxy'], 'w': max(0.05, m['w'])})
            else:
                prev = cap_cl[-1]
                overlap = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
                contained = (m['minx'] >= prev['minx'] - 0.02 * core_h and m['maxx'] <= prev['maxx'] + 0.02 * core_h)
                if contained or overlap >= 0.30 * min(prev['w'], max(0.05, m['w'])):
                    prev['indices'].append(m['idx'])
                    prev['minx'] = min(prev['minx'], m['minx'])
                    prev['maxx'] = max(prev['maxx'], m['maxx'])
                    prev['miny'] = min(prev['miny'], m['miny'])
                    prev['maxy'] = max(prev['maxy'], m['maxy'])
                    prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
                else:
                    cap_cl.append({'indices': [m['idx']], 'minx': m['minx'], 'maxx': m['maxx'], 'miny': m['miny'], 'maxy': m['maxy'], 'w': max(0.05, m['w'])})
        if cap_cl:
            attached_cap = {idx_s for cl in cap_cl for idx_s in cl['indices']}
            cap_bars = [
                m for m in meta
                if m['idx'] not in attached_cap
                and m['h'] < 0.30 * core_h and m['w'] >= 0.20 * core_h and m['w'] > 1.45 * max(m['h'], 0.02)
            ]
            for bm in cap_bars:
                ym_b = 0.5 * (bm['miny'] + bm['maxy'])
                for k in range(len(cap_cl) - 1):
                    c1, c2 = cap_cl[k], cap_cl[k + 1]
                    if c1['w'] < 0.45 * core_h and c2['w'] < 0.45 * core_h and (c2['minx'] - c1['maxx']) < 0.75 * core_h:
                        sy_lo, sy_hi = min(c1['miny'], c2['miny']), max(c1['maxy'], c2['maxy'])
                        sh_sp = max(1.0, sy_hi - sy_lo)
                        if (bm['minx'] <= c1['maxx'] + 0.18 * core_h and bm['maxx'] >= c2['minx'] - 0.18 * core_h
                                and sy_lo + 0.20 * sh_sp <= ym_b <= sy_lo + 0.80 * sh_sp):
                            c1['indices'].extend(c2['indices'])
                            c1['indices'].append(bm['idx'])
                            c1['miny'], c1['maxy'] = sy_lo, sy_hi
                            c1['minx'] = min(c1['minx'], c2['minx'], bm['minx'])
                            c1['maxx'] = max(c1['maxx'], c2['maxx'], bm['maxx'])
                            c1['w'] = max(0.05, c1['maxx'] - c1['minx'])
                            cap_cl.pop(k + 1)
                            break
            # Merge 2D-touching multi-stroke capitals (D, P, Y, B, R, K) before spacing/CV gates
            k_m = 0
            while k_m < len(cap_cl) - 1 and len(cap_cl) > len(alphas_cap):
                if _clusters_touch(cap_cl[k_m], cap_cl[k_m + 1], positions, 0.22 * core_h):
                    c1, c2 = cap_cl[k_m], cap_cl[k_m + 1]
                    c1['indices'].extend(c2['indices'])
                    c1['miny'] = min(c1['miny'], c2['miny'])
                    c1['maxy'] = max(c1['maxy'], c2['maxy'])
                    c1['minx'] = min(c1['minx'], c2['minx'])
                    c1['maxx'] = max(c1['maxx'], c2['maxx'])
                    c1['w'] = max(0.05, c1['maxx'] - c1['minx'])
                    cap_cl.pop(k_m + 1)
                else:
                    k_m += 1
            while len(cap_cl) > len(alphas_cap) and len(cap_cl) >= 2:
                best_k = min(
                    range(len(cap_cl) - 1),
                    key=lambda k: (
                        _cluster_min_dist2(cap_cl[k], cap_cl[k + 1], positions),
                        max(0.0, cap_cl[k + 1]['minx'] - cap_cl[k]['maxx']),
                    ),
                )
                c1, c2 = cap_cl[best_k], cap_cl[best_k + 1]
                c1['indices'].extend(c2['indices'])
                c1['miny'] = min(c1['miny'], c2['miny'])
                c1['maxy'] = max(c1['maxy'], c2['maxy'])
                c1['minx'] = min(c1['minx'], c2['minx'])
                c1['maxx'] = max(c1['maxx'], c2['maxx'])
                c1['w'] = max(0.05, c1['maxx'] - c1['minx'])
                cap_cl.pop(best_k + 1)
            # Attach remaining horizontal serif/top/bottom bars (I serifs, T bar, E/F/L bars) to their stem cluster
            attached_cap_post = {idx_s for cl in cap_cl for idx_s in cl['indices']}
            for bm in meta:
                if bm['idx'] in attached_cap_post:
                    continue
                if not (bm['h'] < 0.32 * core_h and bm['w'] >= 0.16 * core_h and bm['w'] > 1.35 * max(bm['h'], 0.02)):
                    continue
                ym_b = 0.5 * (bm['miny'] + bm['maxy'])
                best_cl = None
                best_dist = float('inf')
                for cl in cap_cl:
                    if bm['minx'] <= cl['maxx'] + 0.18 * core_h and bm['maxx'] >= cl['minx'] - 0.18 * core_h:
                        if cl['miny'] - 0.35 * core_h <= ym_b <= cl['maxy'] + 0.35 * core_h:
                            cl_xm = 0.5 * (cl['minx'] + cl['maxx'])
                            d = abs(bm['xmid'] - cl_xm)
                            if d < best_dist:
                                best_dist = d
                                best_cl = cl
                if best_cl is not None:
                    best_cl['indices'].append(bm['idx'])
                    best_cl['miny'] = min(best_cl['miny'], bm['miny'])
                    best_cl['maxy'] = max(best_cl['maxy'], bm['maxy'])
                    best_cl['minx'] = min(best_cl['minx'], bm['minx'])
                    best_cl['maxx'] = max(best_cl['maxx'], bm['maxx'])
                    best_cl['w'] = max(0.05, best_cl['maxx'] - best_cl['minx'])
                    attached_cap_post.add(bm['idx'])
            cap_cl.sort(key=lambda cl: 0.5 * (cl['minx'] + cl['maxx']))
            for a, b in zip(cap_cl, cap_cl[1:]):
                gap_c = (b['minx'] - a['maxx']) / core_h
                if gap_c < 0.08:
                    word_pen += (0.09 - gap_c) * 6.0
            wide_lim = (1.35 if any(c in 'MW' for c in target) else 1.05) * core_h
            if len(cap_cl) < len(alphas_cap) and any(c['w'] > wide_lim for c in cap_cl):
                word_pen += 1.5 * (len(alphas_cap) - len(cap_cl))
            if len(cap_cl) >= 2:
                cap_hs = [max(0.1, c['maxy'] - c['miny']) for c in cap_cl]
                med_ch = statistics.median(cap_hs)
                if med_ch > 0.5:
                    cv_c = statistics.stdev(cap_hs) / med_ch
                    mm_c = max(cap_hs) / max(0.1, min(cap_hs))
                    if cv_c > 0.17:
                        word_pen += (cv_c - 0.17) * 5.0
                    if mm_c > 1.32:
                        word_pen += (mm_c - 1.32) * 3.5
                    for h_c in cap_hs:
                        if h_c < 0.78 * med_ch:
                            word_pen += (0.80 - h_c / med_ch) * 5.0
                    # Level baseline & top cap-line (excluding J if present)
                    base_cls = cap_cl
                    if 'J' in target and len(cap_cl) > target.count('J'):
                        base_cls = sorted(cap_cl, key=lambda c: c['maxy'])[:-target.count('J')]
                    med_bot_c = statistics.median(c['maxy'] for c in base_cls)
                    med_top_c = statistics.median(c['miny'] for c in base_cls)
                    for c in base_cls:
                        if abs(c['maxy'] - med_bot_c) > 0.14 * med_ch:
                            word_pen += (abs(c['maxy'] - med_bot_c) / med_ch - 0.14) * 3.0
                        if abs(c['miny'] - med_top_c) > 0.18 * med_ch:
                            word_pen += (abs(c['miny'] - med_top_c) / med_ch - 0.18) * 2.5
            if len(cap_cl) == len(alphas_cap):
                for ch_c, cl_c in zip(alphas_cap, cap_cl):
                    cl_pos = [positions[i] for i in cl_c['indices']]
                    if ch_c in ('A', 'B', 'N'):
                        word_pen += _cap_glyph_abn_penalty(ch_c, cl_pos)
                    elif ch_c == 'K':
                        word_pen += _cap_glyph_k_penalty(cl_pos)
                    elif ch_c == 'I':
                        word_pen += _cap_glyph_i_penalty(cl_pos)
                    elif ch_c == 'M':
                        word_pen += _cap_glyph_m_penalty(cl_pos)
                    elif ch_c == 'Y':
                        word_pen += _cap_glyph_y_penalty(cl_pos)
                    if ch_c not in ('A', 'M', 'N', 'K'):
                        cl_pts = [p for st in cl_pos for p in st]
                        if cl_pts:
                            cl_w = max(p[0] for p in cl_pts) - min(p[0] for p in cl_pts)
                            cl_h = max(0.1, max(p[1] for p in cl_pts) - min(p[1] for p in cl_pts))
                            max_ac = _cap_max_aspect(ch_c)
                            if cl_w / cl_h > max_ac:
                                word_pen += 1.2 + (cl_w / cl_h - max_ac) * 3.5
        cap_eff = sum(0.55 if c == 'I' else (1.28 if c in 'MW' else 1.12) for c in target)
        if cap_eff > 0.5 and (raw_w / core_h) < 0.45 * cap_eff:
            word_pen += (0.45 * cap_eff - (raw_w / core_h)) * 1.4

    # Lowercase 'i'/'j' dot count, alignment, extra-dot, and y-like top guard
    if not is_numeric and ' ' not in target and ('j' in target or 'ii' in target):
        word_pen += _lower_j_dot_penalty(positions, meta, target, minx, raw_w, core_h, med_bottom, base_cands)

    return -(1.5 * baseline_mad + 1.2 * float_pen + 1.2 * canyon_pen + 0.8 * width_pen + digit_h_pen + collision_pen + upright_pen + slant_pen + word_pen)


_GLYPH_2 = [[(0.12, 0.22), (0.32, 0.04), (0.68, 0.04), (0.88, 0.22), (0.82, 0.44), (0.12, 0.96), (0.90, 0.96)]]
_GLYPH_5 = [[(0.84, 0.06), (0.18, 0.06), (0.14, 0.44), (0.64, 0.40), (0.88, 0.58), (0.84, 0.84), (0.54, 0.96), (0.14, 0.90)]]
_GLYPH_U = [[(0.10, 0.05), (0.12, 0.85), (0.35, 0.96), (0.75, 0.85), (0.88, 0.05), (0.90, 0.95)]]
_GLYPH_A = [[(0.82, 0.25), (0.55, 0.04), (0.20, 0.22), (0.10, 0.60), (0.25, 0.94), (0.65, 0.90), (0.85, 0.50), (0.86, 0.08), (0.88, 0.96)]]


def render_j_in_context(rows, pad: int = 16, img_h: int = 48, stroke_w: int = 3):
    """Render an isolated lowercase 'j' flanked by canonical 'u' and 'a' to eliminate 4:1 PARSeq stretch bias."""
    from PIL import Image, ImageDraw

    positions = _decode_clean_polylines(rows)
    pts = [p for st in positions for p in st]
    if not pts:
        return None
    stem = max(positions, key=lambda st: max(p[1] for p in st) - min(p[1] for p in st))
    s_miny = min(p[1] for p in stem)
    s_maxy = max(p[1] for p in stem)
    s_h = max(0.5, s_maxy - s_miny)
    base_y = s_miny + 0.52 * s_h
    xh = max(0.4, base_y - s_miny)
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    tot_h = max(maxy - miny, 1.5 * xh)
    flank_w = 0.85 * xh
    gap = 0.35 * xh
    raw_w = max(maxx - minx, 0.3 * xh)
    tot_w = flank_w + gap + raw_w + gap + flank_w
    scale = (img_h - 14) / tot_h
    w = max(int(round(tot_w * scale)) + 2 * pad, img_h)
    img = Image.new('RGB', (w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    oy = (img_h - tot_h * scale) * 0.5
    r = stroke_w * 0.5

    def _draw_flank(glyph, x_left):
        for st in glyph:
            spts = [((x_left + gx * flank_w) * scale + pad, (s_miny - miny + gy * xh) * scale + oy) for gx, gy in st]
            for i in range(1, len(spts)):
                draw.line([spts[i - 1], spts[i]], fill=(0, 0, 0), width=stroke_w)

    _draw_flank(_GLYPH_U, 0.0)
    x_off = flank_w + gap
    for st in positions:
        spts = [((px - minx + x_off) * scale + pad, (py - miny) * scale + oy) for px, py in st]
        for i, (cx, cy) in enumerate(spts):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0))
            if i > 0:
                draw.line([spts[i - 1], spts[i]], fill=(0, 0, 0), width=stroke_w)
    _draw_flank(_GLYPH_A, flank_w + gap + raw_w + gap)
    return img


def render_digit_in_context(rows, pad: int = 16, img_h: int = 48, stroke_w: int = 3):
    """Render an isolated digit flanked by canonical '2' and '5' to eliminate 4:1 PARSeq stretch bias."""
    from PIL import Image, ImageDraw

    positions = _decode_clean_polylines(rows)
    pts = [p for st in positions for p in st]
    if not pts:
        return None
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    raw_h = max(maxy - miny, 0.5)
    raw_w = max(maxx - minx, 0.20)
    flank_w = 0.54 * raw_h
    gap = 0.34 * raw_h
    tot_w = flank_w + gap + raw_w + gap + flank_w
    scale = (img_h - 14) / raw_h
    w = max(int(round(tot_w * scale)) + 2 * pad, img_h)
    img = Image.new('RGB', (w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    oy = (img_h - raw_h * scale) * 0.5
    r = stroke_w * 0.5

    def _draw_norm(glyph, x_left):
        for st in glyph:
            spts = [((x_left + gx * flank_w) * scale + pad, (gy * raw_h) * scale + oy) for gx, gy in st]
            for i in range(1, len(spts)):
                draw.line([spts[i - 1], spts[i]], fill=(0, 0, 0), width=stroke_w)

    _draw_norm(_GLYPH_2, 0.0)
    x_off = flank_w + gap
    for st in positions:
        spts = [((px - minx + x_off) * scale + pad, (py - miny) * scale + oy) for px, py in st]
        for i, (cx, cy) in enumerate(spts):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0))
            if i > 0:
                draw.line([spts[i - 1], spts[i]], fill=(0, 0, 0), width=stroke_w)
    _draw_norm(_GLYPH_5, flank_w + gap + raw_w + gap)
    return img


def render_strokes_for_ocr(rows, pad: int = 18, img_h: int = 48, stroke_w: int = 3):
    """Decode (T, 3) [dx, dy, lift] Luhman strokes into a crisp white-background RGB PIL Image."""
    from PIL import Image, ImageDraw

    positions = _decode_clean_polylines(rows)
    pts = [p for st in positions for p in st]
    if not pts:
        return None
    minx, maxx = min(p[0] for p in pts), max(p[0] for p in pts)
    miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
    raw_h = max(maxy - miny, 0.5)
    raw_w = max(maxx - minx, 0.5)

    scale = (img_h - 14) / raw_h
    w = max(int(round(raw_w * scale)) + 2 * pad, img_h)
    img = Image.new('RGB', (w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    oy = (img_h - raw_h * scale) * 0.5
    r = stroke_w * 0.5
    for st in positions:
        spts = [((px - minx) * scale + pad, (py - miny) * scale + oy) for px, py in st]
        for i, (cx, cy) in enumerate(spts):
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0))
            if i > 0:
                draw.line([spts[i - 1], spts[i]], fill=(0, 0, 0), width=stroke_w)
    return img


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_hub_dir() -> Path | None:
    env_hub = os.environ.get('NH_TORCH_HUB_DIR', '').strip()
    if env_hub:
        return Path(env_hub).expanduser().resolve()
    candidates: list[Path] = []
    env_data = os.environ.get('NATURAL_HANDWRITING_DATA', '').strip()
    if env_data:
        candidates.append((Path(env_data).expanduser() / 'models' / 'torch_hub').resolve())
    candidates.append(_REPO_ROOT / '.local' / 'timothy_run' / 'models' / 'torch_hub')
    candidates.append(_REPO_ROOT / 'models' / 'torch_hub')
    candidates.append(Path('.local/timothy_run/models/torch_hub'))
    for path in candidates:
        if path.exists() and (any(path.glob('checkpoints/parseq*.pt')) or any(path.glob('parseq*.pt'))):
            return path
    for path in candidates:
        if path.exists():
            return path
    return candidates[0] if candidates else None


class WordVerifier:
    """Batched PARSeq recognizer for verifying synthesized neural word candidates."""

    def __init__(self, hub_dir=None):
        import torch

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        target_hub = Path(hub_dir) if hub_dir is not None else _default_hub_dir()
        if target_hub is not None:
            target_hub.mkdir(parents=True, exist_ok=True)
            torch.hub.set_dir(str(target_hub))
        self.model = torch.hub.load('baudm/parseq', 'parseq', pretrained=True, trust_repo=True).to(self.device).eval()

    def verify_batch(self, rows_list, target: str) -> list[dict]:
        import numpy as np
        from PIL import Image

        tgt_str = target.strip()
        is_single_digit = len(tgt_str) == 1 and tgt_str.isdigit()
        is_single_j = (tgt_str == 'j')
        imgs = []
        valid_indices = []
        for idx, rows in enumerate(rows_list):
            if is_single_digit:
                img = render_digit_in_context(rows)
            elif is_single_j:
                img = render_j_in_context(rows)
            else:
                img = render_strokes_for_ocr(rows)
            if img is not None:
                imgs.append(img)
                valid_indices.append(idx)

        results = [
            {
                'pred': '', 'mean_conf': 0.0, 'min_conf': 0.0, 'passed': False,
                'exact_case': False, 'edit_sim': 0.0, 'nar_sim': 0.0, 'neatness': -5.0, 'clean_pass': False,
            }
            for _ in rows_list
        ]
        if not imgs:
            return results

        tensors = []
        for img in imgs:
            im = img.convert('RGB').resize((128, 32), Image.Resampling.BICUBIC)
            t = self.torch.from_numpy(np.array(im, dtype=np.float32)).permute(2, 0, 1) / 255.0
            tensors.append((t - 0.5) * 2.0)
        device = getattr(self, 'device', 'cpu')
        batch = self.torch.stack(tensors, dim=0).to(device)

        import contextlib
        if device == 'cuda':
            bf16_ctx = self.torch.amp.autocast(
                'cuda',
                dtype=self.torch.bfloat16 if _cuda_native_bf16(self.torch) else self.torch.float16,
            )
        else:
            bf16_ctx = (
                self.torch.amp.autocast('cpu', dtype=self.torch.bfloat16)
                if _cpu_bf16_supported(self.torch)
                else contextlib.nullcontext()
            )
        inner = getattr(self.model, 'model', None)
        if inner is not None and hasattr(inner, 'decode_ar'):
            inner.decode_ar = True
            inner.refine_iters = 1
        with self.torch.inference_mode(), bf16_ctx:
            logits = self.model(batch)
            probs = logits.float().softmax(-1)
            preds, confs = self.model.tokenizer.decode(probs)

        if is_single_digit:
            nar_preds = list(preds)
            if inner is not None and hasattr(inner, 'decode_ar'):
                try:
                    inner.decode_ar = False
                    inner.refine_iters = 0
                    with self.torch.inference_mode(), bf16_ctx:
                        nar_probs = self.model(batch).float().softmax(-1)
                        nar_preds, _ = self.model.tokenizer.decode(nar_probs)
                finally:
                    inner.decode_ar = True
                    inner.refine_iters = 1

            conf_thresh = 0.80 if tgt_str in ('1', '4', '8', '9') else 0.78
            for idx, pred_str, nar_str, conf_tensor in zip(valid_indices, preds, nar_preds, confs):
                c_list = conf_tensor.tolist()
                ap = pred_str.strip()
                np_str = nar_str.strip()
                mid_c = float(c_list[1]) if len(c_list) >= 3 else (sum(c_list) / len(c_list) if c_list else 0.0)
                min_c = min(c_list) if c_list else 0.0

                def _clean_stick_one(rows_cand) -> bool:
                    pos = _decode_clean_polylines(rows_cand)
                    if len(pos) != 1:
                        return False
                    pts_c = pos[0]
                    xs_c = [p[0] for p in pts_c]
                    ys_c = [p[1] for p in pts_c]
                    w_c = max(xs_c) - min(xs_c)
                    h_c = max(ys_c) - min(ys_c)
                    if h_c < 0.8:
                        return False
                    return (w_c / h_c <= 0.28) and (abs(_digit_component_slant(pos)) <= 0.15)

                is_stick_1 = (tgt_str == '1') and _clean_stick_one(rows_list[idx])
                ap_mid = ap[1] if (len(ap) == 3 and ap[0] == '2' and ap[2] == '5') else ''
                np_mid = np_str[1] if (len(np_str) == 3 and np_str[0] == '2' and np_str[2] == '5') else ''
                if is_stick_1 and ap_mid in ('|', 'l', 'I'):
                    ap_mid = '1'
                if is_stick_1 and np_mid in ('|', 'l', 'I'):
                    np_mid = '1'

                ar_ok = (ap_mid == tgt_str) and (mid_c >= (0.55 if is_stick_1 else conf_thresh))
                nar_ok = (np_mid == tgt_str)
                passed = ar_ok and nar_ok
                neat = stroke_neatness_score(rows_list[idx], target)
                sim = 1.0 if ap_mid == tgt_str else 0.0
                nar_sim = 1.0 if np_mid == tgt_str else 0.0
                results[idx] = {
                    'pred': ap_mid or ap,
                    'mean_conf': mid_c,
                    'min_conf': min_c,
                    'passed': passed,
                    'exact_case': passed,
                    'edit_sim': sim,
                    'nar_sim': nar_sim,
                    'neatness': neat,
                    'clean_pass': passed and (neat >= -0.60),
                }
            return results

        if is_single_j:
            nar_preds = list(preds)
            if inner is not None and hasattr(inner, 'decode_ar'):
                try:
                    inner.decode_ar = False
                    inner.refine_iters = 0
                    with self.torch.inference_mode(), bf16_ctx:
                        nar_probs = self.model(batch).float().softmax(-1)
                        nar_preds, _ = self.model.tokenizer.decode(nar_probs)
                finally:
                    inner.decode_ar = True
                    inner.refine_iters = 1
            for idx, pred_str, nar_str, conf_tensor in zip(valid_indices, preds, nar_preds, confs):
                c_list = conf_tensor.tolist()
                ap = pred_str.strip()
                np_str = nar_str.strip()
                mid_c = float(c_list[1]) if len(c_list) >= 3 else (sum(c_list) / len(c_list) if c_list else 0.0)
                min_c = min(c_list) if c_list else 0.0
                ap_mid = ap[1] if (len(ap) == 3 and ap[0].lower() == 'u' and ap[2].lower() == 'a') else ''
                np_mid = np_str[1] if (len(np_str) == 3 and np_str[0].lower() == 'u' and np_str[2].lower() == 'a') else ''
                passed = (ap_mid == 'j') and (np_mid == 'j') and (mid_c >= 0.72)
                neat = stroke_neatness_score(rows_list[idx], target)
                sim = 1.0 if ap_mid == 'j' else 0.0
                nar_sim = 1.0 if np_mid == 'j' else 0.0
                results[idx] = {
                    'pred': ap_mid or ap,
                    'mean_conf': mid_c,
                    'min_conf': min_c,
                    'passed': passed,
                    'exact_case': passed,
                    'edit_sim': sim,
                    'nar_sim': nar_sim,
                    'neatness': neat,
                    'clean_pass': passed and (neat >= -0.60),
                }
            return results

        is_num_tgt = any(c.isdigit() for c in tgt_str) and all(c in '0123456789.-,' for c in tgt_str)
        is_caps_tgt = not is_num_tgt and is_all_caps_word(tgt_str)
        is_short_sym_tgt = (
            not is_num_tgt
            and not is_caps_tgt
            and ' ' not in tgt_str
            and 2 <= len(tgt_str) <= 4
            and any(c.isdigit() or c.isupper() for c in tgt_str)
        )
        clean_floor = -0.60 if (
            (is_num_tgt and len(tgt_str) >= 2)
            or is_caps_tgt
            or is_short_sym_tgt
            or (len(tgt_str) == 1 and tgt_str.isalnum())
        ) else -0.85

        ar_pass_positions = []
        for pos_i, (idx, pred_str, conf_tensor) in enumerate(zip(valid_indices, preds, confs)):
            c_list = conf_tensor.tolist()
            mean_c = sum(c_list) / len(c_list) if c_list else 0.0
            min_c = min(c_list) if c_list else 0.0
            passed, exact_case, sim = match_target(pred_str, target, mean_c, min_c)
            neat = stroke_neatness_score(rows_list[idx], target)
            results[idx] = {
                'pred': pred_str.strip(),
                'mean_conf': mean_c,
                'min_conf': min_c,
                'passed': passed,
                'exact_case': exact_case,
                'edit_sim': sim,
                'nar_sim': sim,
                'neatness': neat,
                'clean_pass': passed and (neat >= clean_floor),
            }
            if passed and (
                len(tgt_str) >= 3
                or (len(tgt_str) == 1 and tgt_str.isalnum())
                or (len(tgt_str) == 2 and (is_num_tgt or is_caps_tgt or is_short_sym_tgt))
            ):
                ar_pass_positions.append((pos_i, idx))

        # Run fast non-AR check on AR-passing candidates (>= 3 chars, 2-char num/caps/sym, or single alnum) to prevent LM hallucination
        if ar_pass_positions and inner is not None and hasattr(inner, 'decode_ar'):
            sub_batch = self.torch.stack([tensors[p] for p, _ in ar_pass_positions], dim=0).to(device)
            try:
                inner.decode_ar = False
                inner.refine_iters = 0
                with self.torch.inference_mode(), bf16_ctx:
                    nar_probs = self.model(sub_batch).float().softmax(-1)
                    nar_preds, _ = self.model.tokenizer.decode(nar_probs)
            finally:
                inner.decode_ar = True
                inner.refine_iters = 1
            tgt_low = tgt_str.lower()
            if is_caps_tgt:
                nar_thresh = 0.99 if len(tgt_low) <= 4 else 0.90
            elif len(tgt_low) <= 2:
                nar_thresh = 0.99
            elif is_num_tgt:
                nar_thresh = 0.90
            elif len(tgt_low) == 3:
                nar_thresh = 0.67
            elif len(tgt_low) <= 6:
                nar_thresh = 0.80
            else:
                nar_thresh = 0.90
            for (_, orig_idx), nar_pred in zip(ar_pass_positions, nar_preds):
                np_clean = nar_pred.strip().lower()
                if _is_mixed_alnum(tgt_str) and len(np_clean) == len(tgt_low):
                    diff = sum(0 if (p == t or _alnum_equiv(p, t)) else 1 for p, t in zip(np_clean, tgt_low))
                    nar_sim = 1.0 - diff / max(len(tgt_low), 1)
                else:
                    nar_sim = 1.0 - _edit_distance(np_clean, tgt_low) / max(len(np_clean), len(tgt_low), 1)
                results[orig_idx]['nar_sim'] = nar_sim
                nar_fail = (nar_sim < nar_thresh)
                if not is_num_tgt:
                    if is_caps_tgt:
                        if len(np_clean) != len(tgt_low):
                            nar_fail = True
                    elif 4 <= len(tgt_low) <= 6 and len(np_clean) != len(tgt_low):
                        nar_fail = True
                    elif len(tgt_low) >= 7 and abs(len(np_clean) - len(tgt_low)) > 1:
                        nar_fail = True
                    if len(tgt_str) >= 3 and tgt_str[0].isalpha():
                        if not np_clean or (
                            np_clean[0] != tgt_low[0]
                            and not (_is_mixed_alnum(tgt_str) and _alnum_equiv(np_clean[0], tgt_low[0]))
                        ):
                            nar_fail = True
                    if len(np_clean) == len(tgt_low):
                        for t_ch, p_ch in zip(tgt_low, np_clean):
                            if (
                                (t_ch in ('t', 'f') and p_ch in ('l', 'i', '1', '|', 'j'))
                                or (t_ch == 'e' and p_ch in ('c', 'o', 'l', 'i', '1'))
                                or (t_ch == 'd' and p_ch in ('j', 'u', 'l', 'i', '1'))
                                or (t_ch == 'a' and p_ch in ('c', 'u'))
                                or (t_ch == 'o' and p_ch in ('c', 'u'))
                                or (t_ch == 'p' and p_ch in ('b', 'h', 'd', 'n'))
                                or (t_ch == 'x' and p_ch in ('-', '=', 'z', 'c', 's', 'v'))
                                or (t_ch == 'm' and p_ch in ('n', 'u', 'r', 'h', 'w', 'v'))
                                or (t_ch == 'j' and p_ch in ('y', 'g', 'i', 'l', '1', 'f'))
                                or (is_caps_tgt and (
                                    (t_ch in ('u', 'y') and p_ch == '4')
                                    or (t_ch == 's' and p_ch in ('5', '$'))
                                    or (t_ch == 'b' and p_ch in ('3', '8', '6', '5'))
                                    or (t_ch == 'n' and p_ch in ('w', 'm', 'h', 'u'))
                                    or (t_ch == 'm' and p_ch in ('u', 'n', 'w', 'h', 'v', '4'))
                                    or (t_ch == 'a' and p_ch in ('4', 'd', 'o', 'v'))
                                    or (t_ch == 'i' and p_ch in ('/', '\\', '}', ')', '(', 't', '+'))
                                    or (t_ch == 'k' and p_ch in ('h', 'r', 'x', 'n', 'a'))
                                ))
                            ):
                                nar_fail = True
                                break
                    if not nar_fail and 'm' in tgt_low and len(np_clean) == len(tgt_low) + 1:
                        for mi, ch_m in enumerate(tgt_low):
                            if ch_m == 'm' and any(tgt_low[:mi] + rep + tgt_low[mi + 1:] == np_clean for rep in ('nn', 'rn', 'ri', 'ir', 'ii', 'nr')):
                                nar_fail = True
                                break
                if nar_fail:
                    results[orig_idx]['passed'] = False
                    results[orig_idx]['clean_pass'] = False
        return results


def get_verifier(hub_dir=None) -> WordVerifier:
    """Return process-wide cached WordVerifier instance."""
    global _VERIFIER_SINGLETON
    with _VERIFIER_LOCK:
        if _VERIFIER_SINGLETON is None:
            _VERIFIER_SINGLETON = WordVerifier(hub_dir=hub_dir)
        return _VERIFIER_SINGLETON
