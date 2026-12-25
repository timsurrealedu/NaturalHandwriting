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


def sketchy_square(x, y, size, rng, overshoot=1.2):
    return sketchy_polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)], rng, overshoot)


def sketchy_circle(cx, cy, r, rng, overshoot=1.0, count=64):
    return sketchy_ellipse(cx, cy, r, r, rng, overshoot=overshoot, count=count)


def sketchy_regular_polygon(cx, cy, rx, ry, sides, rng, overshoot=1.2, rotation=-math.pi / 2):
    n = max(3, int(sides))
    corners = [(cx + rx * math.cos(rotation + math.tau * i / n), cy + ry * math.sin(rotation + math.tau * i / n)) for i in range(n)]
    return sketchy_polygon(corners, rng, overshoot, closed=True)


def sketchy_right_angle(vx, vy, ux, uy, vx2, vy2, size=12.0, rng=None):
    """Draw a small perpendicular right-angle corner mark along unit rays (ux, uy) and (vx2, vy2)."""
    p1 = (vx + ux * size, vy + uy * size)
    p2 = (vx + ux * size + vx2 * size, vy + uy * size + vy2 * size)
    p3 = (vx + vx2 * size, vy + vy2 * size)
    if rng is not None:
        p1 = (p1[0] + rng.uniform(-0.4, 0.4), p1[1] + rng.uniform(-0.4, 0.4))
        p2 = (p2[0] + rng.uniform(-0.4, 0.4), p2[1] + rng.uniform(-0.4, 0.4))
        p3 = (p3[0] + rng.uniform(-0.4, 0.4), p3[1] + rng.uniform(-0.4, 0.4))
    return polyline([p1, p2, p3])


def sketchy_right_triangle(x, y, w, h, rng, overshoot=1.2):
    segs = sketchy_polygon([(x, y), (x + w, y + h), (x, y + h)], rng, overshoot)
    mark_sz = max(7.0, min(14.0, min(abs(w), abs(h)) * 0.18))
    segs.append(sketchy_right_angle(x, y + h, 1.0, 0.0, 0.0, -1.0, size=mark_sz, rng=rng))
    return segs


def sketchy_parallelogram(x, y, w, h, skew, rng, overshoot=1.2):
    sk = max(-abs(w) * 0.45, min(abs(w) * 0.45, skew))
    return sketchy_polygon([(x + sk, y), (x + w, y), (x + w - sk, y + h), (x, y + h)], rng, overshoot)


def sketchy_trapezoid(x, y, w, h, top_inset, rng, overshoot=1.2):
    ins = max(0.0, min(abs(w) * 0.42, top_inset))
    return sketchy_polygon([(x + ins, y), (x + w - ins, y), (x + w, y + h), (x, y + h)], rng, overshoot)


def sketchy_dashed_line(a, b, dash=8.0, gap=6.0):
    dx, dy = b[0] - a[0], b[1] - a[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return [line(a, b)]
    ux, uy = dx / dist, dy / dist
    segs = []
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        segs.append(line((a[0] + ux * pos, a[1] + uy * pos), (a[0] + ux * end, a[1] + uy * end), count=6))
        pos += dash + gap
    return segs


def sketchy_arrow_head(tip, angle, rng):
    a_len = rng.uniform(10.0, 13.0)
    b_len = rng.uniform(10.0, 13.0)
    pa = (tip[0] - a_len * math.cos(angle - rng.uniform(0.38, 0.52)), tip[1] - a_len * math.sin(angle - rng.uniform(0.38, 0.52)))
    pb = (tip[0] - b_len * math.cos(angle + rng.uniform(0.38, 0.52)), tip[1] - b_len * math.sin(angle + rng.uniform(0.38, 0.52)))
    return polyline([pa, tip, pb])


def sketchy_double_arrow(p0, p1, rng):
    angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    return [line(p0, p1), sketchy_arrow_head(p1, angle, rng), sketchy_arrow_head(p0, angle + math.pi, rng)]


def sketchy_arc(cx, cy, rx, ry, start_deg, end_deg, rng, count=48):
    s = math.radians(start_deg)
    e = math.radians(end_deg)
    if abs(e - s) < 1e-4:
        e = s + math.pi * 0.5
    pts = []
    p1 = rng.uniform(0, math.tau)
    for i in range(count):
        th = s + (e - s) * i / (count - 1)
        mod = 1.0 + 0.025 * math.sin(th * 3 + p1)
        pts.append((cx + rx * mod * math.cos(th), cy + ry * mod * math.sin(th)))
    return pts


def _clip_line_to_polygon(x0, y0, x1, y1, poly):
    """Return sorted intersection t-intervals along segment (x0,y0)->(x1,y1) inside simple polygon."""
    dx, dy = x1 - x0, y1 - y0
    ts = []
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-9:
            continue
        t = ((ax - x0) * ey - (ay - y0) * ex) / denom
        u = ((ax - x0) * dy - (ay - y0) * dx) / denom
        if 0.0 <= u < 1.0:
            ts.append(t)
    ts.sort()
    segs = []
    for k in range(0, len(ts) - 1, 2):
        ta, tb = max(0.0, ts[k]), min(1.0, ts[k + 1])
        if tb - ta > 1e-4:
            segs.append(((x0 + dx * ta, y0 + dy * ta), (x0 + dx * tb, y0 + dy * tb)))
    return segs


def sketchy_hatch(shape_kind, geom, rng, spacing=7.0, cross=False):
    """Generate hand-drawn diagonal (or crosshatch) lines clipped inside a rect, ellipse, or polygon."""
    angles = [math.pi * 0.25, -math.pi * 0.25] if cross else [math.pi * 0.25]
    out = []
    if shape_kind == 'ellipse':
        cx, cy, rx, ry = geom
        rx, ry = max(2.0, abs(rx)), max(2.0, abs(ry))
        poly = [(cx + rx * 0.94 * math.cos(math.tau * i / 36), cy + ry * 0.94 * math.sin(math.tau * i / 36)) for i in range(36)]
    elif shape_kind == 'rect':
        x, y, w, h = geom
        pad = 2.0
        poly = [(x + pad, y + pad), (x + w - pad, y + pad), (x + w - pad, y + h - pad), (x + pad, y + h - pad)]
    else:
        poly = list(geom)
    if len(poly) < 3:
        return out
    minx = min(p[0] for p in poly)
    maxx = max(p[0] for p in poly)
    miny = min(p[1] for p in poly)
    maxy = max(p[1] for p in poly)
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    diag = math.hypot(maxx - minx, maxy - miny) + spacing * 2.0
    for ang in angles:
        ca, sa = math.cos(ang), math.sin(ang)
        nx, ny = -sa, ca
        offset = -diag * 0.5
        while offset <= diag * 0.5:
            jit = rng.uniform(-0.8, 0.8)
            mx, my = cx + nx * (offset + jit), cy + ny * (offset + jit)
            p0 = (mx - ca * diag, my - sa * diag)
            p1 = (mx + ca * diag, my + sa * diag)
            for a, b in _clip_line_to_polygon(p0[0], p0[1], p1[0], p1[1], poly):
                out.append(line(a, b, count=8))
            offset += max(3.5, spacing + rng.uniform(-0.6, 0.6))
    return out


def sketchy_cube(x, y, w, h, rng, overshoot=1.0):
    dx = max(8.0, w * 0.28)
    dy = max(8.0, h * 0.25)
    fw, fh = max(12.0, w - dx), max(12.0, h - dy)
    fx, fy = x, y + dy
    bx, by = x + dx, y
    segs = sketchy_polygon([(fx, fy), (fx + fw, fy), (fx + fw, fy + fh), (fx, fy + fh)], rng, overshoot)
    segs.append(line((fx, fy), (bx, by)))
    segs.append(line((fx + fw, fy), (bx + fw, by)))
    segs.append(line((fx + fw, fy + fh), (bx + fw, by + fh)))
    segs.append(line((bx, by), (bx + fw, by)))
    segs.append(line((bx + fw, by), (bx + fw, by + fh)))
    segs.extend(sketchy_dashed_line((fx, fy + fh), (bx, by + fh), dash=6.0, gap=5.0))
    segs.extend(sketchy_dashed_line((bx, by), (bx, by + fh), dash=6.0, gap=5.0))
    segs.extend(sketchy_dashed_line((bx, by + fh), (bx + fw, by + fh), dash=6.0, gap=5.0))
    return segs


def sketchy_cylinder(x, y, w, h, rng, overshoot=1.0):
    rx = max(8.0, w * 0.5)
    ry = max(5.0, min(h * 0.16, rx * 0.36))
    cx = x + rx
    top_y = y + ry
    bot_y = y + h - ry
    segs = [sketchy_ellipse(cx, top_y, rx, ry, rng, overshoot * 0.7, count=48)]
    segs.append(line((x, top_y), (x, bot_y)))
    segs.append(line((x + w, top_y), (x + w, bot_y)))
    segs.append(arc(cx, bot_y, rx, ry, 0.0, math.pi, count=32))
    # Back hidden half of bottom ellipse dashed
    back_pts = arc(cx, bot_y, rx, ry, math.pi, math.tau, count=24)
    for k in range(0, len(back_pts) - 1, 3):
        segs.append(back_pts[k:k + 2])
    return segs


def sketchy_cone(x, y, w, h, rng, overshoot=1.0):
    rx = max(8.0, w * 0.5)
    ry = max(5.0, min(h * 0.16, rx * 0.36))
    cx = x + rx
    bot_y = y + h - ry
    apex = (cx + rng.uniform(-1.0, 1.0), y)
    segs = [line(apex, (x, bot_y)), line(apex, (x + w, bot_y))]
    segs.append(arc(cx, bot_y, rx, ry, 0.0, math.pi, count=32))
    back_pts = arc(cx, bot_y, rx, ry, math.pi, math.tau, count=24)
    for k in range(0, len(back_pts) - 1, 3):
        segs.append(back_pts[k:k + 2])
    return segs


def sketchy_freehand_polyline(points, rng, closed=False, smooth=False, overshoot=0.6):
    if len(points) < 2:
        return list(points)
    pts = list(points)
    if closed and (abs(pts[0][0] - pts[-1][0]) > 1.0 or abs(pts[0][1] - pts[-1][1]) > 1.0):
        pts.append(pts[0])
    if smooth and len(pts) >= 3:
        res = []
        n = len(pts)
        for i in range(n - 1):
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(n - 1, i + 2)]
            for s in range(6):
                t = s / 6.0
                t2, t3 = t * t, t * t * t
                cx = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
                cy = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
                res.append((cx, cy))
        res.append(pts[-1])
        return sketchy_curve(res, rng, variation=0.45)
    return sketchy_curve(polyline(pts), rng, variation=0.40)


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
        '∉':[arc(.6,.5,.4,.4,math.pi*.5,math.pi*1.5),line((.2,.5),(.8,.5)),line((.22,.88),(.78,.12))],
        '⊆':[arc(.62,.42,.42,.30,math.pi*.5,math.pi*1.5),line((.18,.86),(.84,.86))],
        '⊇':[arc(.38,.42,.42,.30,-math.pi*.5,math.pi*.5),line((.16,.86),(.82,.86))],
        '≡':[line((.12,.30),(.88,.30)),line((.12,.50),(.88,.50)),line((.12,.70),(.88,.70))],
        '∝':[arc(.34,.50,.24,.22,0,math.tau),polyline([(.88,.30),(.58,.50),(.88,.70)])],
        '⊥':[line((.12,.84),(.88,.84)),line((.50,.14),(.50,.84))],
        '∥':[line((.34,.12),(.34,.88)),line((.66,.12),(.66,.88))],
        '∠':[polyline([(.86,.20),(.16,.80),(.88,.80)]),arc(.16,.80,.30,.30,-0.65,0.0,16)],
        '△':[polyline([(.50,.12),(.12,.86),(.88,.86),(.50,.12)])],
        '□':[polyline([(.14,.14),(.86,.14),(.86,.86),(.14,.86),(.14,.14)])],
        '○':[arc(.50,.50,.36,.36)],
        '∴':[arc(.50,.26,.04,.04),arc(.26,.74,.04,.04),arc(.74,.74,.04,.04)],
        '∵':[arc(.26,.26,.04,.04),arc(.74,.26,.04,.04),arc(.50,.74,.04,.04)],
        '•':[arc(.50,.50,.06,.06)],
        '∘':[arc(.50,.50,.16,.16)],
        '⟨':[polyline([(.72,.08),(.28,.50),(.72,.92)])],
        '⟩':[polyline([(.28,.08),(.72,.50),(.28,.92)])],
        '⌈':[polyline([(.72,.08),(.30,.08),(.30,.92)])],
        '⌉':[polyline([(.28,.08),(.70,.08),(.70,.92)])],
        '⌊':[polyline([(.30,.08),(.30,.92),(.72,.92)])],
        '⌋':[polyline([(.70,.08),(.70,.92),(.28,.92)])],
        'ℝ':[line((.18,.10),(.18,.90)),line((.32,.10),(.32,.90)),polyline([(.18,.10),(.66,.10),(.80,.28),(.66,.48),(.32,.48)]),line((.46,.48),(.82,.90))],
        'ℤ':[polyline([(.16,.14),(.84,.14),(.16,.86),(.84,.86)]),line((.62,.14),(.22,.86))],
        'ℕ':[line((.18,.90),(.18,.10)),line((.18,.10),(.76,.90)),line((.28,.10),(.82,.90)),line((.82,.10),(.82,.90))],
        'ℚ':[arc(.50,.50,.34,.38),line((.28,.22),(.28,.78)),line((.54,.72),(.84,.94))],
        'ℂ':[arc(.54,.50,.34,.38,math.pi*.25,math.pi*1.75),line((.36,.20),(.36,.80))],
        '⊕':[arc(.50,.50,.36,.36),line((.14,.50),(.86,.50)),line((.50,.14),(.50,.86))],
        '⊗':[arc(.50,.50,.36,.36),line((.24,.24),(.76,.76)),line((.24,.76),(.76,.24))],
        '∼':[[(i/30,.50+.10*math.sin(i/30*math.tau)) for i in range(31)]],
        '~':[[(i/30,.50+.10*math.sin(i/30*math.tau)) for i in range(31)]],
        '≃':[[(i/30,.40+.08*math.sin(i/30*math.tau)) for i in range(31)],line((.12,.68),(.88,.68))],
        '≅':[[(i/30,.32+.07*math.sin(i/30*math.tau)) for i in range(31)],line((.12,.54),(.88,.54)),line((.12,.74),(.88,.74))],
        '≪':[polyline([(.48,.20),(.12,.50),(.48,.80)]),polyline([(.88,.20),(.52,.50),(.88,.80)])],
        '≫':[polyline([(.12,.20),(.48,.50),(.12,.80)]),polyline([(.52,.20),(.88,.50),(.52,.80)])],
        '↦':[line((.10,.36),(.10,.68)),line((.10,.52),(.92,.52)),polyline([(.66,.30),(.92,.52),(.66,.74)])],
        '↑':[line((.50,.92),(.50,.08)),polyline([(.28,.34),(.50,.08),(.72,.34)])],
        '↓':[line((.50,.08),(.50,.92)),polyline([(.28,.66),(.50,.92),(.72,.66)])],
        '↗':[line((.14,.86),(.86,.14)),polyline([(.54,.14),(.86,.14),(.86,.46)])],
        '↘':[line((.14,.14),(.86,.86)),polyline([(.54,.86),(.86,.86),(.86,.54)])],
        'ℓ':[polyline([(.22,.82),(.58,.46),(.66,.16),(.48,.10),(.36,.24),(.40,.80),(.64,.88),(.82,.74)])],
        '…':[arc(.20,.82,.03,.03),arc(.50,.82,.03,.03),arc(.80,.82,.03,.03)],
        '⋯':[arc(.20,.50,.03,.03),arc(.50,.50,.03,.03),arc(.80,.50,.03,.03)],
        '⋮':[arc(.50,.20,.03,.03),arc(.50,.50,.03,.03),arc(.50,.80,.03,.03)],
        '!':[line((.50,.12),(.50,.66)),arc(.50,.84,.03,.03)],
        ';':[arc(.50,.36,.03,.03),line((.54,.72),(.44,.94))],
        'ν':[polyline([(.18,.26),(.42,.82),(.78,.24)])],
        'ξ':[polyline([(.62,.10),(.36,.24),(.64,.40),(.34,.56),(.62,.76),(.44,.92),(.62,.98)])],
        'υ':[polyline([(.18,.30),(.26,.76),(.54,.84),(.78,.68),(.74,.30)])],
        'ϕ':[arc(.50,.54,.30,.24),line((.62,.12),(.38,.94))],
        'Ψ':[vertical,polyline([(.14,.22),(.22,.56),(.50,.64),(.78,.56),(.86,.22)]),line((.36,.88),(.64,.88))],
        'Ξ':[line((.16,.16),(.84,.16)),line((.24,.50),(.76,.50)),line((.16,.84),(.84,.84))],
        '✓':[polyline([(.16,.54),(.42,.84),(.88,.18)])],
        '✗':[line((.18,.20),(.82,.82)),line((.18,.82),(.82,.20))],
        '⇌':[line((.08,.40),(.92,.40)),polyline([(.70,.24),(.92,.40)]),line((.08,.62),(.92,.62)),polyline([(.30,.78),(.08,.62)])],
        '*':[line((.50,.14),(.50,.86)),line((.18,.32),(.82,.68)),line((.18,.68),(.82,.32))],
        '&':[polyline([(.80,.84),(.22,.28),(.36,.12),(.56,.16),(.52,.36),(.18,.62),(.22,.82),(.48,.86),(.80,.52)])],
        '$':[polyline([(.72,.24),(.54,.16),(.32,.20),(.24,.34),(.34,.46),(.66,.54),(.76,.68),(.66,.82),(.42,.86),(.24,.76)]),line((.50,.08),(.50,.92))],
        '#':[line((.36,.14),(.26,.86)),line((.72,.14),(.62,.86)),line((.16,.38),(.84,.38)),line((.14,.64),(.82,.64))],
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


def sketchy_table_line(p0, p1, rng, variation=0.65, overshoot=1.4, bounds=None):
    """Hand-drawn table rule with asymmetric overshoot, subtle tilt, and noticeable C1 wrist drift."""
    intensity = max(0.0, min(1.6, variation / 0.65))
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if intensity <= 0.01 or length < 2.0:
        return line(p0, p1)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    len_s = min(1.0, length / 160.0)
    ov_s = max(0.6, overshoot / 1.4)
    ext_start = min(5.5, length * 0.04, rng.uniform(1.5, 5.5) * intensity * ov_s)
    ext_end = min(5.5, length * 0.04, rng.uniform(1.5, 5.5) * intensity * ov_s)
    tilt_start = max(-3.0, min(3.0, rng.gauss(0.0, 1.4))) * intensity * len_s
    tilt_end = max(-3.0, min(3.0, rng.gauss(0.0, 2.0))) * intensity * len_s

    start = (p0[0] - ux * ext_start + nx * tilt_start, p0[1] - uy * ext_start + ny * tilt_start)
    end = (p1[0] + ux * ext_end + nx * tilt_end, p1[1] + uy * ext_end + ny * tilt_end)
    pts = _resample_polyline([start, end], step=6.0)
    s_vals = [0.0]
    for a, b in zip(pts, pts[1:]):
        s_vals.append(s_vals[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    macro = _smooth_1d_noise(s_vals, rng.uniform(120.0, 200.0), 2.4 * intensity * len_s, rng)
    wrist = _smooth_1d_noise(s_vals, rng.uniform(48.0, 85.0), 1.45 * intensity, rng)
    grain = _smooth_1d_noise(s_vals, rng.uniform(18.0, 30.0), 0.45 * intensity, rng)

    max_off = 4.2 * intensity
    out = []
    for (px, py), d_m, d_w, d_g in zip(pts, macro, wrist, grain):
        off = max(-max_off, min(max_off, d_m + d_w + d_g))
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
        if not all_points:
            return None
        is_dict = isinstance(all_points[0], dict)
        ref = next((r for r in profile.get('references', []) if r.get('id') == reference_id), {})
        inferred = (not is_dict) or (ref.get('motionSource') == 'inferred')
        get_x = (lambda p: p['x']) if is_dict else (lambda p: p[0])
        get_y = (lambda p: p['y']) if is_dict else (lambda p: p[1])
        minx, miny = min(get_x(p) for p in all_points), min(get_y(p) for p in all_points)
        w, h = max(get_x(p) for p in all_points) - minx, max(get_y(p) for p in all_points) - miny
        if target_w and target_h and target_w > 0 and target_h > 0 and (w > 1.0 or h > 1.0):
            scale = min(target_w / max(w, 1e-6), target_h / max(h, 1e-6))
            ox = 0.5 * (1.0 - (w * scale) / target_w)
            oy = 0.5 * (1.0 - (h * scale) / target_h)
            if inferred:
                return [[(ox + ((get_x(p) - minx) * scale) / target_w, oy + ((get_y(p) - miny) * scale) / target_h) for p in stroke] for stroke in strokes]
            return [[{**p, 'x': ox + ((p['x'] - minx) * scale) / target_w, 'y': oy + ((p['y'] - miny) * scale) / target_h} for p in stroke] for stroke in strokes]
        if inferred:
            return [[((get_x(p) - minx) / max(w, 1.0), (get_y(p) - miny) / max(h, 1.0)) for p in stroke] for stroke in strokes]
        return [[{**p, 'x': (p['x'] - minx) / max(w, 1.0), 'y': (p['y'] - miny) / max(h, 1.0)} for p in stroke] for stroke in strokes]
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
