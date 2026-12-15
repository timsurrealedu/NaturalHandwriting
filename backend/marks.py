"""Geometric stroke constructions and sampled personal symbol trajectories."""
import math
import random


def line(a, b, count=None):
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    if count is None:
        count = max(12, min(64, int(dist / 5) + 2))
    return [(a[0] + (b[0] - a[0]) * i / (count - 1), a[1] + (b[1] - a[1]) * i / (count - 1)) for i in range(count)]


def polyline(points):
    if len(points) < 2:
        return list(points)
    out = []
    for idx, (a, b) in enumerate(zip(points, points[1:])):
        seg = line(a, b)
        out.extend(seg if idx == 0 else seg[1:])
    return out


def arc(cx, cy, rx, ry, start=0, end=math.tau, count=64):
    return [(cx + rx * math.cos(start + (end - start) * i / (count - 1)), cy + ry * math.sin(start + (end - start) * i / (count - 1))) for i in range(count)]


def sketchy_ellipse(cx, cy, rx, ry, rng, overshoot=1.0, count=64):
    """Organic hand-drawn closed ellipse with slight radius asymmetry and overlap/gap."""
    tilt = rng.uniform(-0.08, 0.08)
    start = rng.uniform(0, math.tau)
    end = start + math.tau + rng.uniform(-0.06, 0.14) * max(0.2, overshoot)
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    p1, p2 = rng.uniform(0, math.tau), rng.uniform(0, math.tau)
    pts = []
    for i in range(count):
        frac = i / (count - 1)
        theta = start + (end - start) * frac
        mod = 1.0 + 0.045 * math.sin(theta * 2 + p1) + 0.025 * math.cos(theta * 3 + p2)
        lx, ly = rx * mod * math.cos(theta), ry * mod * math.sin(theta)
        pts.append((cx + lx * cos_t - ly * sin_t, cy + lx * sin_t + ly * cos_t))
    return pts


def sketchy_polygon(corners, rng, overshoot=1.2, closed=True):
    """Hand-drawn polygon edges with per-corner jitter and optional slight line overshoot."""
    jittered = [(px + rng.uniform(-overshoot, overshoot), py + rng.uniform(-overshoot, overshoot)) for px, py in corners]
    pairs = list(zip(jittered, jittered[1:] + ([jittered[0]] if closed else [])))
    segments = []
    for a, b in pairs:
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / length, dy / length
        ext_a = rng.uniform(-0.4 * overshoot, 0.9 * overshoot)
        ext_b = rng.uniform(-0.4 * overshoot, 0.9 * overshoot)
        segments.append(line((a[0] - ux * ext_a, a[1] - uy * ext_a), (b[0] + ux * ext_b, b[1] + uy * ext_b)))
    return segments


def sketchy_rounded_rect(x, y, w, h, r, rng, overshoot=1.0):
    r = max(2.0, min(r, abs(w) * 0.35, abs(h) * 0.35))
    pts = []
    pts.extend(line((x + r, y), (x + w - r, y)))
    pts.extend(arc(x + w - r, y + r, r, r, -math.pi / 2, 0, 10))
    pts.extend(line((x + w, y + r), (x + w, y + h - r)))
    pts.extend(arc(x + w - r, y + h - r, r, r, 0, math.pi / 2, 10))
    pts.extend(line((x + w - r, y + h), (x + r, y + h)))
    pts.extend(arc(x + r, y + h - r, r, r, math.pi / 2, math.pi, 10))
    pts.extend(line((x, y + h - r), (x, y + r)))
    pts.extend(arc(x + r, y + r, r, r, math.pi, math.tau * 0.75, 10))
    return [(px + rng.uniform(-overshoot * 0.4, overshoot * 0.4), py + rng.uniform(-overshoot * 0.4, overshoot * 0.4)) for px, py in pts]


def quadratic_curve(p0, p1, p2, count=28):
    pts = []
    for i in range(count):
        t = i / (count - 1)
        u = 1 - t
        pts.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0], u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
    return pts


def symbol_paths(char):
    horizontal = line((.1,.5),(.9,.5))
    vertical = line((.5,.08),(.5,.92))
    diagonal = line((.1,.1),(.9,.9))
    other = line((.1,.9),(.9,.1))
    paths = {
        '-':[horizontal], '−':[horizontal], '=':[line((.12,.38),(.88,.38)),line((.12,.64),(.88,.64))],
        '+':[line((.14,.52),(.86,.52)),line((.50,.18),(.50,.86))], '×':[diagonal,other], '÷':[horizontal,arc(.5,.2,.025,.025),arc(.5,.8,.025,.025)],
        '·':[arc(.5,.5,.025,.025)], '.':[arc(.5,.85,.025,.025)], ',':[line((.55,.75),(.45,1))],
        '/':[other], '\\':[diagonal], '|':[vertical], '(':[arc(.8,.5,.5,.53,math.pi*.62,math.pi*1.38)],
        ')':[arc(.2,.5,.5,.53,-math.pi*.38,math.pi*.38)], '[':[polyline([(.75,.05),(.3,.05),(.3,.95),(.75,.95)])],
        ']':[polyline([(.25,.05),(.7,.05),(.7,.95),(.25,.95)])],
        '{':[polyline([(.75,.05),(.55,.05),(.35,.25),(.5,.45),(.25,.5),(.5,.55),(.35,.75),(.55,.95),(.75,.95)])],
        '}':[polyline([(.25,.05),(.45,.05),(.65,.25),(.5,.45),(.75,.5),(.5,.55),(.65,.75),(.45,.95),(.25,.95)])],
        '<':[polyline([(.85,.15),(.15,.5),(.85,.85)])], '>':[polyline([(.15,.15),(.85,.5),(.15,.85)])],
        '≤':[polyline([(.85,.1),(.15,.4),(.85,.7)]),line((.1,.9),(.9,.9))],
        '≥':[polyline([(.15,.1),(.85,.4),(.15,.7)]),line((.1,.9),(.9,.9))],
        '≠':[line((.1,.35),(.9,.35)),line((.1,.65),(.9,.65)),other],
        '≈':[[(i/30,.35+.08*math.sin(i/30*math.tau)) for i in range(31)],[(i/30,.65+.08*math.sin(i/30*math.tau)) for i in range(31)]],
        '∞':[[(.5+.45*math.cos(t),.5+.2*math.sin(2*t)) for t in [i/80*math.tau for i in range(81)]]],
        '√':[polyline([(.04,.55),(.18,.48),(.38,.92),(.66,.08),(.98,.08)])],
        '∫':[[(.5+.24*math.cos(t*math.pi),t+.06*math.sin(t*math.tau)) for t in [i/80 for i in range(81)]]],
        '∑':[polyline([(.9,.05),(.1,.05),(.6,.5),(.1,.95),(.9,.95)])],
        '∏':[line((.1,.1),(.9,.1)),line((.25,.1),(.25,.95)),line((.75,.1),(.75,.95))],
        'π':[quadratic_curve((.08,.30),(.50,.26),(.92,.29),16),line((.32,.29),(.26,.86)),polyline([(.68,.29),(.68,.78),(.84,.85)])],
        'θ':[arc(.5,.5,.27,.45),horizontal], 'φ':[arc(.5,.5,.38,.28),vertical],
        'α':[arc(.45,.55,.3,.25),polyline([(.85,.3),(.7,.5),(.7,.8),(.9,.85)])],
        'β':[line((.2,1),(.25,.15)),arc(.35,.3,.32,.2,-math.pi*.5,math.pi*.5),arc(.35,.66,.4,.23,-math.pi*.5,math.pi*.6)],
        'γ':[polyline([(.1,.2),(.4,.45),(.65,.95),(.5,.7),(.65,.3),(.9,.1)])],
        'δ':[arc(.45,.65,.3,.25),polyline([(.65,.45),(.3,.1),(.6,.08)])],
        'λ':[polyline([(.2,.05),(.5,.45),(.85,.95)]),line((.5,.45),(.15,.95))],
        'μ':[line((.22,.32),(.18,1.02)),polyline([(.22,.62),(.36,.82),(.60,.76),(.68,.34),(.70,.78),(.86,.84)])],
        'σ':[arc(.45,.62,.3,.27),line((.35,.35),(.95,.35))],
        'ω':[quadratic_curve((.16,.36),(.10,.92),(.48,.66),18)[:-1]+quadratic_curve((.48,.66),(.50,.42),(.52,.66),10)[:-1]+quadratic_curve((.52,.66),(.90,.92),(.84,.36),18)],
        'Δ':[polyline([(.50,.12),(.12,.86),(.88,.86),(.50,.12)])],
        '∂':[arc(.4,.65,.3,.27),polyline([(.7,.6),(.75,.25),(.5,.05),(.2,.1)])],
        '∈':[arc(.6,.5,.4,.4,math.pi*.5,math.pi*1.5),line((.2,.5),(.8,.5))],
        '∅':[arc(.5,.5,.35,.4),other], '→':[line((.06,.52),(.92,.52)),polyline([(.66,.30),(.92,.52),(.66,.74)])],
        '←':[line((.08,.52),(.94,.52)),polyline([(.34,.30),(.08,.52),(.34,.74)])],
        '↔':[line((.08,.52),(.92,.52)),polyline([(.68,.30),(.92,.52),(.68,.74)]),polyline([(.32,.30),(.08,.52),(.32,.74)])],
        '%':[other,arc(.25,.25,.14,.14),arc(.75,.75,.14,.14)],
        '^':[polyline([(.2,.5),(.5,.2),(.8,.5)])], '_':[line((.1,.95),(.9,.95))],
        ':':[arc(.5,.3,.025,.025),arc(.5,.7,.025,.025)],
        '±':[horizontal,line((.5,.15),(.5,.65)),line((.1,.9),(.9,.9))],
        '∓':[line((.1,.2),(.9,.2)),line((.1,.65),(.9,.65)),line((.5,.4),(.5,.9))],
        '∪':[arc(.5,.45,.36,.45,0,math.pi)], '∩':[arc(.5,.55,.36,.45,math.pi,math.tau)],
        '⊂':[arc(.65,.5,.5,.35,math.pi*.5,math.pi*1.5)],
        '⊃':[arc(.35,.5,.5,.35,-math.pi*.5,math.pi*.5)],
        '∧':[polyline([(.1,.9),(.5,.1),(.9,.9)])], '∨':[polyline([(.1,.1),(.5,.9),(.9,.1)])],
        '¬':[polyline([(.1,.3),(.9,.3),(.9,.7)])],
        '∀':[polyline([(.1,.1),(.5,.9),(.9,.1)]),line((.25,.4),(.75,.4))],
        '∃':[polyline([(.1,.1),(.9,.1),(.9,.9),(.1,.9)]),line((.3,.5),(.9,.5))],
        '∇':[polyline([(.1,.1),(.9,.1),(.5,.9),(.1,.1)])],
        'ε':[quadratic_curve((.80,.22),(.08,.24),(.48,.50),20)[:-1]+quadratic_curve((.48,.50),(.08,.76),(.82,.82),20)],
        'τ':[quadratic_curve((.10,.33),(.50,.27),(.90,.31),16),polyline([(.50,.30),(.48,.76),(.58,.88),(.74,.84)])],
        'ρ':[line((.2,.55),(.15,1)),arc(.5,.4,.32,.32)],
        'η':[polyline([(.15,.3),(.2,.85),(.2,.45),(.45,.25),(.7,.35),(.7,1)])],
        'κ':[line((.2,.2),(.2,.9)),polyline([(.8,.2),(.25,.6),(.8,.9)])],
        'ζ':[polyline([(.2,.15),(.8,.15),(.3,.6),(.2,.8),(.65,.9),(.7,1)])],
        'ψ':[vertical,polyline([(.1,.25),(.2,.65),(.5,.75),(.8,.65),(.9,.25)])],
        'Γ':[polyline([(.2,.95),(.2,.1),(.85,.1)])],
        'Λ':[polyline([(.1,.95),(.5,.05),(.9,.95)])],
        'Ω':[arc(.50,.48,.34,.36,math.pi*.72,math.pi*2.28),line((.10,.86),(.36,.86)),line((.64,.86),(.90,.86))],
        'Π':[polyline([(.15,.95),(.15,.1),(.85,.1),(.85,.95)])],
        'Σ':[polyline([(.9,.1),(.1,.1),(.55,.5),(.1,.9),(.9,.9)])],
        'Φ':[arc(.50,.50,.34,.26),line((.52,.10),(.48,.92))], 'Θ':[arc(.5,.5,.35,.45),horizontal],
        '°':[arc(.5,.3,.2,.2)], '′':[line((.35,.4),(.65,.1))],
    }
    if char in ('∬','∭'):
        count=2 if char=='∬' else 3
        return [[(px/count+i/count,py) for px,py in paths['∫'][0]] for i in range(count)]
    if char=='∮':return paths['∫']+[arc(.5,.5,.25,.15)]
    if char in ('⇒','⇐','⇔'):
        base=paths[{'⇒':'→','⇐':'←','⇔':'↔'}[char]]
        return [line((.1,.4),(.9,.4)),line((.1,.6),(.9,.6))]+base[1:]
    return paths.get(char)


def make_stroke(path, rng, style, x=0, y=0, width=1, height=1, time=0, color='#253044',
                variation=True, pin=False, dynamics=None, overshoot=0.0, pressure_variation=1.0):
    phase1 = rng.uniform(0, math.tau)
    phase2 = rng.uniform(0, math.tau)
    phase3 = rng.uniform(0, math.tau)
    tremor = (dynamics or {}).get('micro_tremor_rad', 0.06)
    p_std = (dynamics or {}).get('pressure_std', 0.08)
    var_scale = style.get('variation', .65)
    amplitude = var_scale * rng.uniform(.45, .95) * (0.65 + 4.5 * tremor) if variation else 0.0
    bow = var_scale * rng.uniform(-1.0, 1.0) * 1.15 if (variation and not pin) else 0.0
    duration = 0.0
    points = []
    scaled = [((s['x'] * width + x, s['y'] * height + y) if isinstance(s, dict) else (s[0] * width + x, s[1] * height + y)) for s in path]
    total_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(scaled, scaled[1:])) if len(scaled) > 1 else 0.0
    bow_amp = bow * min(2.8, total_len * 0.012)
    overshoot_start = rng.uniform(-0.3 * overshoot, 0.8 * overshoot) if (variation and not pin and overshoot > 0) else 0.0
    overshoot_end = rng.uniform(-0.3 * overshoot, 0.9 * overshoot) if (variation and not pin and overshoot > 0) else 0.0

    for index, sample in enumerate(path):
        is_recorded = isinstance(sample, dict)
        nx, ny = scaled[index]
        fraction = index / max(1, len(path) - 1)
        if not is_recorded and amplitude > 0 and len(scaled) > 1:
            prev_pt = scaled[max(0, index - 1)]
            next_pt = scaled[min(len(scaled) - 1, index + 1)]
            tdx, tdy = next_pt[0] - prev_pt[0], next_pt[1] - prev_pt[1]
            tlen = math.hypot(tdx, tdy) or 1.0
            tx, ty = tdx / tlen, tdy / tlen
            norm_x, norm_y = -ty, tx
            envelope = math.sin(math.pi * fraction) if pin else (0.35 + 0.65 * math.sin(math.pi * fraction))
            wave = (0.55 * math.sin(fraction * math.tau * 1.6 + phase1)
                    + 0.30 * math.sin(fraction * math.tau * 4.7 + phase2)
                    + 0.15 * math.sin(fraction * math.tau * 9.3 + phase3))
            offset = amplitude * envelope * wave + bow_amp * math.sin(math.pi * fraction)
            nx += norm_x * offset
            ny += norm_y * offset
            if index == 0 and overshoot_start:
                nx -= tx * overshoot_start
                ny -= ty * overshoot_start
            elif index == len(path) - 1 and overshoot_end:
                nx += tx * overshoot_end
                ny += ty * overshoot_end

        if points:
            distance = math.hypot(nx - points[-1]['x'], ny - points[-1]['y'])
            duration += max(3, distance / max(.02, style.get('speed', .11)))
        else:
            distance = 0.0
        if is_recorded:
            duration = sample['t'] - path[0]['t']
            pressure = sample['p']
        else:
            taper = 0.78 + 0.22 * (math.sin(math.pi * fraction) ** 0.35) if len(path) > 3 else 1.0
            # Subtle velocity-aware modulation: slower corners/turns press slightly firmer
            vel_factor = 1.0 + 0.08 * max(-1.0, min(1.0, 1.0 - distance / 2.2)) if len(path) > 3 else 1.0
            base_p = style.get('pressure', .5) * taper * vel_factor
            jitter_amp = max(0.04, p_std * (1.2 if variation else 0.55)) * pressure_variation
            jitter_p = (jitter_amp * math.sin(fraction * math.tau * 1.3 + phase1)
                        + 0.025 * pressure_variation * math.cos(fraction * math.tau * 3.1 + phase2)
                        + (0.05 * (pressure_variation - 1.0) * math.sin(fraction * math.tau * 6.4 + phase3) if pressure_variation > 1.0 else 0.0))
            pressure = max(.08, min(1.0, base_p + jitter_p))
        points.append({'x': nx, 'y': ny, 'p': pressure, 't': time + duration})
    # Identifiers follow the request's RNG so a fixed seed also reproduces its exported document.
    import uuid
    return {'id': str(uuid.UUID(int=rng.getrandbits(128), version=4)), 'tool': 'pen', 'color': color,
            'width': max(.1, style.get('width', 1.1)), 'points': points, 'rendering': 'direct', 'pressureSensitive': True}


def _resample_polyline(points, step=4.5):
    """Resample a polyline at approximately uniform arc-length intervals."""
    if len(points) < 2:
        return list(points)
    cum = [0.0]
    for a, b in zip(points, points[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]
    if total < 1e-6:
        return [points[0], points[-1]]
    n = max(2, int(math.ceil(total / max(0.5, step))) + 1)
    out = [points[0]]
    seg = 0
    for i in range(1, n - 1):
        target = total * i / (n - 1)
        while seg < len(cum) - 2 and cum[seg + 1] < target:
            seg += 1
        d0, d1 = cum[seg], cum[seg + 1]
        t = (target - d0) / max(1e-9, d1 - d0)
        a, b = points[seg], points[seg + 1]
        out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    out.append(points[-1])
    return out


def _catmull_rom_1d(knots, u):
    """Evaluate C1 cubic Catmull-Rom spline at continuous knot index u."""
    n = len(knots)
    if n == 0:
        return 0.0
    if n == 1:
        return knots[0]
    u = max(0.0, min(float(n - 1), u))
    i = min(n - 2, int(math.floor(u)))
    t = u - i
    p0 = knots[max(0, i - 1)]
    p1 = knots[i]
    p2 = knots[i + 1]
    p3 = knots[min(n - 1, i + 2)]
    t2 = t * t
    t3 = t2 * t
    return 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)


def _smooth_1d_noise(s_vals, knot_spacing, amp, rng):
    """Generate smooth C1 Gaussian noise evaluated at arc-length positions s_vals."""
    if not s_vals or amp <= 0.0:
        return [0.0] * len(s_vals)
    total = s_vals[-1]
    if total <= 1e-6:
        return [0.0] * len(s_vals)
    n_knots = max(3, int(math.ceil(total / max(2.0, knot_spacing))) + 2)
    knots = [max(-1.7 * amp, min(1.7 * amp, rng.gauss(0.0, amp * 0.62))) for _ in range(n_knots)]
    return [_catmull_rom_1d(knots, (s / total) * (n_knots - 1)) for s in s_vals]


def sketchy_axis(p0, p1, rng, variation=0.65, overshoot=1.4, bounds=None):
    """Hand-drawn graph axis with asymmetric overshoot, subtle tilt, and multi-scale C1 wrist drift."""
    intensity = max(0.0, min(1.6, variation / 0.65))
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if intensity <= 0.01 or length < 2.0:
        return line(p0, p1)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    len_s = min(1.0, length / 220.0)
    ov_s = max(0.6, overshoot / 1.4)
    ext_start = min(9.5, length * 0.04, rng.uniform(2.0, 7.5) * intensity * ov_s)
    ext_end = min(13.0, length * 0.05, rng.uniform(3.0, 10.5) * intensity * ov_s)
    tilt_start = max(-3.2, min(3.2, rng.gauss(0.0, 1.3))) * intensity * len_s
    tilt_end = max(-4.8, min(4.8, rng.gauss(0.0, 2.3))) * intensity * len_s

    start = (p0[0] - ux * ext_start + nx * tilt_start, p0[1] - uy * ext_start + ny * tilt_start)
    end = (p1[0] + ux * ext_end + nx * tilt_end, p1[1] + uy * ext_end + ny * tilt_end)
    pts = _resample_polyline([start, end], step=6.0)
    s_vals = [0.0]
    for a, b in zip(pts, pts[1:]):
        s_vals.append(s_vals[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    macro = _smooth_1d_noise(s_vals, rng.uniform(165.0, 260.0), 2.8 * intensity * len_s, rng)
    wrist = _smooth_1d_noise(s_vals, rng.uniform(65.0, 110.0), 1.55 * intensity, rng)
    grain = _smooth_1d_noise(s_vals, rng.uniform(20.0, 34.0), 0.45 * intensity, rng)

    out = []
    for (px, py), d_m, d_w, d_g in zip(pts, macro, wrist, grain):
        off = d_m + d_w + d_g
        ox, oy = px + nx * off, py + ny * off
        if bounds is not None:
            ox = max(bounds[0], min(bounds[1], ox))
            oy = max(bounds[2], min(bounds[3], oy))
        out.append((ox, oy))
    return out


def sample_axis(axis_path, coord, axis=0):
    """Interpolate perpendicular coordinate of axis_path at coord (axis=0: y(x), axis=1: x(y))."""
    if not axis_path:
        return 0.0
    if len(axis_path) == 1:
        return axis_path[0][1 - axis]
    pts = axis_path if axis_path[0][axis] <= axis_path[-1][axis] else list(reversed(axis_path))
    if coord <= pts[0][axis]:
        return pts[0][1 - axis]
    if coord >= pts[-1][axis]:
        return pts[-1][1 - axis]
    for a, b in zip(pts, pts[1:]):
        ca, cb = a[axis], b[axis]
        if (ca <= coord <= cb) or (cb <= coord <= ca):
            span = cb - ca
            if abs(span) < 1e-9:
                return 0.5 * (a[1 - axis] + b[1 - axis])
            t = (coord - ca) / span
            return a[1 - axis] + (b[1 - axis] - a[1 - axis]) * t
    return pts[-1][1 - axis]


def sketchy_tick(cx, cy, is_x_tick, rng, variation=0.65):
    """Organic hand-drawn axis tick with asymmetric half-lengths, slight slant, and bow."""
    intensity = max(0.0, min(1.6, variation / 0.65))
    neg = 3.4 + (rng.uniform(1.8, 5.2) - 3.4) * intensity
    pos = 3.4 + (rng.uniform(2.0, 5.8) - 3.4) * intensity
    lean = max(-2.4, min(2.4, rng.gauss(0.0, 1.1))) * intensity
    bow = rng.uniform(-0.9, 0.9) * intensity
    if is_x_tick:
        p0 = (cx - lean * 0.5, cy - neg)
        p2 = (cx + lean * 0.5, cy + pos)
        p1 = (0.5 * (p0[0] + p2[0]) + bow, 0.5 * (p0[1] + p2[1]))
    else:
        p0 = (cx - neg, cy - lean * 0.5)
        p2 = (cx + pos, cy + lean * 0.5)
        p1 = (0.5 * (p0[0] + p2[0]), 0.5 * (p0[1] + p2[1]) + bow)
    return quadratic_curve(p0, p1, p2, count=10)


def sketchy_curve(points, rng, variation=0.65, bounds=None):
    """Transform a mathematical polyline into a freehand curve with C1 drift and turn asymmetry."""
    if len(points) < 2:
        return list(points)
    intensity = max(0.0, min(1.6, variation / 0.65))
    if intensity <= 0.01:
        return list(points)

    pts = _resample_polyline(points, step=4.5)
    n = len(pts)
    s_vals = [0.0]
    for a, b in zip(pts, pts[1:]):
        s_vals.append(s_vals[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = s_vals[-1]
    len_scale = min(1.0, total / 55.0)

    tangents = []
    for i in range(n):
        a = pts[max(0, i - 1)]
        b = pts[min(n - 1, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        d = math.hypot(dx, dy) or 1.0
        tangents.append((dx / d, dy / d))

    curv_raw = [0.0] * n
    for i in range(n):
        a = tangents[max(0, i - 3)]
        b = tangents[min(n - 1, i + 3)]
        dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
        curv_raw[i] = min(1.0, math.acos(dot) / 0.55)
    curv_w = []
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        curv_w.append(sum(curv_raw[lo:hi]) / max(1, hi - lo))

    gx = rng.gauss(0.0, 1.3) * intensity * len_scale
    gy = rng.gauss(0.0, 1.3) * intensity * len_scale
    n_macro = _smooth_1d_noise(s_vals, rng.uniform(55.0, 88.0), 4.4 * intensity * len_scale, rng)
    t_macro = _smooth_1d_noise(s_vals, rng.uniform(62.0, 100.0), 3.6 * intensity * len_scale, rng)
    n_med = _smooth_1d_noise(s_vals, rng.uniform(24.0, 40.0), 2.0 * intensity * len_scale, rng)
    n_fine = _smooth_1d_noise(s_vals, rng.uniform(10.0, 16.0), 0.48 * intensity * len_scale, rng)

    max_disp = 7.8 * intensity
    out = []
    for i, (px, py) in enumerate(pts):
        tx, ty = tangents[i]
        nx, ny = -ty, tx
        amp_boost = 1.0 + 0.55 * curv_w[i]
        dn = (n_macro[i] + n_med[i]) * amp_boost + n_fine[i]
        dt = t_macro[i] * amp_boost
        dx = gx + nx * dn + tx * dt
        dy = gy + ny * dn + ty * dt
        mag = math.hypot(dx, dy)
        if mag > max_disp and mag > 1e-6:
            scale = max_disp / mag
            dx *= scale
            dy *= scale
        ox, oy = px + dx, py + dy
        if bounds is not None:
            ox = max(bounds[0], min(bounds[1], ox))
            oy = max(bounds[2], min(bounds[3], oy))
        out.append((ox, oy))
    return out


def humanize_neural_paths(paths, rng, style, dynamics=None, allow_tilt=True, subtle=False):
    """Apply subtle organic baseline tilt, drift, slant jitter, and scale variation to neural lines."""
    if not paths:
        return paths
    variation = style.get('variation', 0.65)
    if variation <= 0.01:
        return paths
    all_pts = [pt for path in paths for pt in path]
    if not all_pts:
        return paths
    minx = min(p[0] for p in all_pts)
    maxx = max(p[0] for p in all_pts)
    miny = min(p[1] for p in all_pts)
    maxy = max(p[1] for p in all_pts)
    mid_y = (miny + maxy) * 0.5
    drift_strength = (dynamics or {}).get('baseline_drift', 0.35)
    if subtle:
        tilt = 0.0
        slant_jitter = 0.0
        scale_x = 1.0 + rng.uniform(-0.015, 0.015) * variation
        scale_y = 1.0
        wave_amp = 0.0
        wave_phase = 0.0
    else:
        tilt = rng.gauss(0.0, 0.008 * variation * (0.5 + drift_strength)) if allow_tilt else 0.0
        tilt = max(-0.018, min(0.018, tilt))
        slant_jitter = rng.gauss(0.0, (dynamics or {}).get('slant_std', 0.06) * variation * 0.35)
        scale_x = 1.0 + rng.uniform(-0.025, 0.025) * variation
        scale_y = 1.0 + rng.uniform(-0.025, 0.025) * variation
        wave_phase = rng.uniform(0, math.tau)
        wave_amp = (1.1 * variation * drift_strength) if allow_tilt else 0.0
    cos_t, sin_t = math.cos(tilt), math.sin(tilt)
    out = []
    for path in paths:
        converted = []
        for px, py in path:
            lx = (px - minx) * scale_x + minx + slant_jitter * (py - mid_y)
            ly = (py - miny) * scale_y + miny
            dx, dy = lx - minx, ly - mid_y
            rx = minx + dx * cos_t - dy * sin_t
            ry = mid_y + dx * sin_t + dy * cos_t
            if wave_amp and maxx > minx:
                ry += wave_amp * math.sin((px - minx) / 110.0 * math.tau + wave_phase)
            converted.append((rx, ry))
        out.append(converted)
    return out


def personal_paths(store,profile,char,rng,target_w=None,target_h=None):
    variants = profile.get('symbols',{}).get(char,[])
    if not variants:
        return None
    import json
    reference_id = rng.choice(variants)
    directory = store.root/'profiles'/profile['id']/reference_id
    if (directory/'strokes.json').is_file():
        strokes = json.loads((directory/'strokes.json').read_text())
        all_points = [p for stroke in strokes for p in stroke]
        minx,miny = min(p['x'] for p in all_points),min(p['y'] for p in all_points)
        w,h = max(p['x'] for p in all_points)-minx,max(p['y'] for p in all_points)-miny
        if target_w and target_h and target_w>0 and target_h>0 and (w>1.0 or h>1.0):
            scale=min(target_w/max(w,1e-6),target_h/max(h,1e-6))
            ox=0.5*(1.0-(w*scale)/target_w)
            oy=0.5*(1.0-(h*scale)/target_h)
            return [[{**p,'x':ox+((p['x']-minx)*scale)/target_w,'y':oy+((p['y']-miny)*scale)/target_h} for p in stroke] for stroke in strokes]
        return [[{**p,'x':(p['x']-minx)/max(w,1),'y':(p['y']-miny)/max(h,1)} for p in stroke] for stroke in strokes]
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    reference = next(r for r in profile['references'] if r['id']==reference_id)
    pixels = np.frombuffer((directory/'gray.bin').read_bytes(),dtype=np.uint8).reshape(reference['height'],reference['width'])
    ys,xs = np.where(pixels<155)
    if not len(xs):
        return None
    crop = (pixels[ys.min():ys.max()+1,xs.min():xs.max()+1]<155).astype('uint8')*255
    skeleton = cv2.ximgproc.thinning(crop)
    nodes = set(zip(*np.where(skeleton>0)))
    w,h = max(1,crop.shape[1]-1),max(1,crop.shape[0]-1)
    paths=[]
    while nodes:
        candidates = sorted(nodes)
        neighbors = lambda p: sorted((p[0]+dy,p[1]+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and (p[0]+dy,p[1]+dx) in nodes)
        current = next((p for p in candidates if len(neighbors(p))<=1),candidates[0])
        path=[]
        while current in nodes:
            path.append((current[1]/w,current[0]/h))
            nodes.remove(current)
            options=neighbors(current)
            if not options:
                break
            current=options[0]
        if path:
            paths.append(path)
    return paths
