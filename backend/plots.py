"""A bounded expression evaluator. Model-generated source code is never executed."""
import ast
import math
import operator
from .schema import InvalidInput

FUNCTIONS = {name:getattr(math,name) for name in ('sin','cos','tan','exp','sqrt','log','log10','asin','acos','atan','sinh','cosh','tanh','floor','ceil')}
FUNCTIONS['ln'] = math.log
FUNCTIONS['abs'] = abs
OPERATORS = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow}


def expression(source):
    if not source or len(source)>300:
        raise InvalidInput('Enter a mathematical function of x.')
    try:
        root = ast.parse(source.replace('^','**'),mode='eval').body
    except SyntaxError:
        raise InvalidInput('The graph function could not be parsed.') from None
    if len(list(ast.walk(root)))>100:
        raise InvalidInput('The graph function is too complex.')

    def validate(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float) and abs(node.value)<=1e8:
            return
        if isinstance(node,ast.Name) and node.id in ('x','pi','e'):
            return
        if isinstance(node,ast.BinOp) and type(node.op) in OPERATORS:
            validate(node.left);validate(node.right);return
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            validate(node.operand);return
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and len(node.args)==1 and not node.keywords:
            validate(node.args[0]);return
        raise InvalidInput('Use x, numbers, arithmetic, and common math functions in a graph.')

    validate(root)

    def evaluate(node,x):
        if isinstance(node,ast.Constant):return float(node.value)
        if isinstance(node,ast.Name):return {'x':x,'pi':math.pi,'e':math.e}[node.id]
        if isinstance(node,ast.UnaryOp):return evaluate(node.operand,x)*(1 if isinstance(node.op,ast.UAdd) else -1)
        if isinstance(node,ast.Call):return FUNCTIONS[node.func.id](evaluate(node.args[0],x))
        a,b=evaluate(node.left,x),evaluate(node.right,x)
        if isinstance(node.op,ast.Pow) and (abs(b)>100 or abs(a)>1e6):raise ValueError('Exponent outside plotting bounds.')
        return OPERATORS[type(node.op)](a,b)
    return lambda x:evaluate(root,x)


def nice_ticks(vmin, vmax, max_ticks=6):
    span = vmax - vmin
    if span <= 1e-12:
        return [vmin]
    raw_step = span / max(1, max_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.5:
        step = 1.0 * mag
    elif norm <= 3.0:
        step = 2.0 * mag
    elif norm <= 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.ceil((vmin - 1e-9) / step) * step
    ticks = []
    val = start
    while val <= vmax + 1e-9 and len(ticks) < 16:
        ticks.append(0.0 if abs(val) < step * 1e-6 else round(val, 8))
        val += step
    return ticks or [vmin, vmax]


def _eval_expr_points(expr_str, xmin, xmax, steps=600):
    fn = expression(expr_str)
    vals = []
    for index in range(steps + 1):
        x = xmin + (xmax - xmin) * index / steps
        try:
            y = fn(x)
            if not math.isfinite(y) or abs(y) > 1e8:
                raise ValueError()
            vals.append((x, y))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            vals.append(None)
    return vals


def plot_segments(block, width=600, height=250):
    xmin, xmax = block['xmin'], block['xmax']
    expr_specs = []
    if block.get('expressions'):
        for item in block['expressions']:
            if isinstance(item, str):
                expr_specs.append({'expression': item, 'label': '', 'style': 'solid', 'color': None})
            else:
                expr_specs.append({'expression': item['expression'], 'label': item.get('label', ''),
                                   'style': item.get('style', 'solid'), 'color': item.get('color')})
    elif block.get('expression'):
        expr_specs.append({'expression': block['expression'], 'label': '', 'style': 'solid', 'color': None})

    raw_curves = [_eval_expr_points(spec['expression'], xmin, xmax) for spec in expr_specs]
    series_vals = [tuple(point) for point in (block.get('series') or [])]
    all_ys = [v[1] for vals in raw_curves for v in vals if v is not None and xmin <= v[0] <= xmax]
    all_ys.extend(v[1] for v in series_vals if xmin <= v[0] <= xmax)
    for pt in block.get('points') or []:
        if xmin <= pt['x'] <= xmax:
            all_ys.append(pt['y'])
    if block.get('mode') == 'bar' and all_ys:
        all_ys.append(0.0)
    ys = sorted(all_ys)
    if not ys:
        raise InvalidInput('This function has no finite values in the chosen range.')
    lower, upper = ys[int((len(ys) - 1) * 0.03)], ys[int((len(ys) - 1) * 0.97)]
    padding = max(0.5, (upper - lower) * 0.12)
    ymin, ymax = block.get('ymin', lower - padding), block.get('ymax', upper + padding)
    if ymin >= ymax:
        ymax = ymin + 1.0
    project = lambda x, y: ((x - xmin) / (xmax - xmin) * width, height - (y - ymin) / (ymax - ymin) * height)

    def split_paths(vals, is_fn=True):
        out_paths, current = [], []
        for value in vals:
            if value is None or not xmin <= value[0] <= xmax or not ymin <= value[1] <= ymax:
                if current:
                    out_paths.append(current)
                current = []
                continue
            point = project(*value)
            if is_fn and current and abs(current[-1][1] - point[1]) > height * 0.3:
                out_paths.append(current)
                current = []
            current.append(point)
        if current:
            out_paths.append(current)
        return out_paths

    curves = []
    for spec, vals in zip(expr_specs, raw_curves):
        curves.append({**spec, 'paths': split_paths(vals, is_fn=True)})
    series_paths = split_paths(series_vals, is_fn=False) if series_vals else []
    paths = [p for c in curves for p in c['paths']] + series_paths

    axes = []
    if ymin <= 0 <= ymax:
        axes.append([project(xmin, 0), project(xmax, 0)])
    else:
        axes.append([(0, height), (width, height)])
    if xmin <= 0 <= xmax:
        axes.append([project(0, ymin), project(0, ymax)])
    else:
        axes.append([(0, 0), (0, height)])

    bars = []
    if block.get('mode') == 'bar' and series_vals:
        xs_sorted = sorted(v[0] for v in series_vals)
        min_dx = min((xs_sorted[i + 1] - xs_sorted[i] for i in range(len(xs_sorted) - 1) if xs_sorted[i + 1] > xs_sorted[i]), default=(xmax - xmin) / max(2, len(series_vals)))
        bar_w = max(8.0, min(48.0, (min_dx / (xmax - xmin)) * width * 0.65))
        y0_px = project(xmin, max(ymin, min(ymax, 0.0)))[1]
        for bx, by in series_vals:
            px, py = project(bx, max(ymin, min(ymax, by)))
            bars.append({'x': px - bar_w * 0.5, 'y': min(py, y0_px), 'w': bar_w, 'h': max(2.0, abs(y0_px - py))})

    shaded = []
    for sh in block.get('shade') or []:
        idx = int(sh.get('exprIndex', 0))
        if 0 <= idx < len(raw_curves):
            s0, s1 = max(xmin, float(sh['xmin'])), min(xmax, float(sh['xmax']))
            pts_in = [v for v in raw_curves[idx] if v is not None and s0 <= v[0] <= s1 and ymin <= v[1] <= ymax]
            if len(pts_in) >= 2:
                y_base = max(ymin, min(ymax, 0.0))
                poly = [project(pts_in[0][0], y_base)] + [project(vx, vy) for vx, vy in pts_in] + [project(pts_in[-1][0], y_base)]
                shaded.append(poly)

    markers = [
        {'px': project(pt['x'], pt['y'])[0], 'py': project(pt['x'], pt['y'])[1], 'label': pt.get('label', '')}
        for pt in (block.get('points') or [])
        if xmin <= pt['x'] <= xmax and ymin <= pt['y'] <= ymax
    ]
    vlines = [
        {'px': project(vl['value'], ymin)[0], 'label': vl.get('label', '')}
        for vl in (block.get('vlines') or [])
        if xmin <= vl['value'] <= xmax
    ]
    hlines = [
        {'py': project(xmin, hl['value'])[1], 'label': hl.get('label', '')}
        for hl in (block.get('hlines') or [])
        if ymin <= hl['value'] <= ymax
    ]

    return {
        'paths': paths, 'axes': axes, 'range': [xmin, xmax, ymin, ymax],
        'curves': curves, 'seriesPaths': series_paths, 'bars': bars,
        'shaded': shaded, 'markers': markers, 'vlines': vlines, 'hlines': hlines,
        'xticks': nice_ticks(xmin, xmax, 6), 'yticks': nice_ticks(ymin, ymax, 5),
    }
