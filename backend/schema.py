"""Small, explicit trust boundary shared by the HTTP adapters and composer."""
import math
import re
import json
import uuid

COLOR = re.compile(r'^#[0-9a-fA-F]{6}$')
PAPER_THEMES = {
    'yellow': {'style': 'lined', 'color': '#fef4c3', 'lineColor': '#b4a36e', 'spacing': 28},
    'white': {'style': 'lined', 'color': '#fffefb', 'lineColor': '#dce3e8', 'spacing': 28},
}
DEFAULT_PAPER = PAPER_THEMES['yellow'].copy()
PAGE_LAYOUTS = ('auto', 'compact', 'flow')
BLOCK_ROLES = ('auto', 'prose', 'calculation', 'given', 'figure', 'summary', 'aside')
BLOCK_SPANS = ('auto', 'full', 'two-thirds', 'half', 'third')
BLOCK_ALIGNS = ('left', 'center', 'right')


class InvalidInput(ValueError):
    pass


def _block_layout(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise InvalidInput('Block layout must be an object.')
    cleaned = {}
    if 'role' in raw and raw['role'] is not None:
        role = raw['role']
        if role not in BLOCK_ROLES:
            raise InvalidInput('Unsupported block layout role.')
        cleaned['role'] = role
    if 'span' in raw and raw['span'] is not None:
        span = raw['span']
        if span not in BLOCK_SPANS:
            raise InvalidInput('Unsupported block layout span.')
        cleaned['span'] = span
    if 'align' in raw and raw['align'] is not None:
        align = raw['align']
        if align not in BLOCK_ALIGNS:
            raise InvalidInput('Unsupported block alignment.')
        cleaned['align'] = align
    if 'group' in raw and raw['group'] is not None:
        group = text(raw['group'], 40).strip()
        if group:
            cleaned['group'] = group
    if 'breakBefore' in raw and raw['breakBefore'] is not None:
        if not isinstance(raw['breakBefore'], bool):
            raise InvalidInput('Block breakBefore must be true or false.')
        cleaned['breakBefore'] = raw['breakBefore']
    if 'divider' in raw and raw['divider'] is not None:
        if not isinstance(raw['divider'], bool):
            raise InvalidInput('Block divider must be true or false.')
        cleaned['divider'] = raw['divider']
    return cleaned or None


def identifier(value):
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        raise InvalidInput('Invalid document or profile identifier.') from None


def text(value, limit=10000):
    if not isinstance(value, str) or len(value) > limit:
        raise InvalidInput(f'Text must contain at most {limit:,} characters.')
    return value


def number(value, low, high, name='Value'):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
        raise InvalidInput(f'{name} must be a number between {low} and {high}.')
    return value


def paper(value=None):
    if value is not None and not isinstance(value, dict):
        raise InvalidInput('Paper settings must be an object.')
    raw = value or {}
    theme = raw.get('theme')
    if theme is not None:
        if theme not in PAPER_THEMES:
            raise InvalidInput('Choose yellow or white paper theme.')
        base = PAPER_THEMES[theme]
    else:
        base = DEFAULT_PAPER
    result = {**base, **{k: v for k, v in raw.items() if k != 'theme'}}
    if result['style'] not in ('blank', 'lined', 'grid', 'dot'):
        raise InvalidInput('Choose blank, lined, grid, or dotted paper.')
    for field in ('color', 'lineColor'):
        if not isinstance(result[field], str) or not COLOR.fullmatch(result[field]):
            raise InvalidInput('Paper colors must be six-digit hex colors.')
    number(result['spacing'], 8, 100, 'Line spacing')
    return {key: result[key] for key in DEFAULT_PAPER}


def _validate_tree_node(node, depth=0, count=None):
    if count is None:
        count = [0]
    if depth > 8:
        raise InvalidInput('A tree can be at most 8 levels deep.')
    if not isinstance(node, dict):
        raise InvalidInput('Each tree node must be an object.')
    count[0] += 1
    if count[0] > 80:
        raise InvalidInput('A tree can contain at most 80 nodes.')
    label = text(node.get('label', ''), 120).strip()
    if not label:
        raise InvalidInput('Every tree node needs a label.')
    raw_children = node.get('children') or []
    if not isinstance(raw_children, list):
        raise InvalidInput('Tree children must be a list.')
    children = [_validate_tree_node(child, depth + 1, count) for child in raw_children]
    return {'label': label, 'children': children}


def page_spec(value, layout_required=True):
    if not isinstance(value, dict):
        raise InvalidInput('The page draft must be an object.')
    blocks = value.get('blocks')
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 200:
        raise InvalidInput('A draft needs between 1 and 200 blocks.')
    clean = []
    for index,item in enumerate(blocks):
        if not isinstance(item, dict):
            raise InvalidInput('Each block must be an object.')
        kind = item.get('kind')
        semantic={key:value for key,value in item.items() if key not in ('id','tokens','height','width')}
        block = {'id': identifier(item['id']) if item.get('id') else str(uuid.uuid5(uuid.NAMESPACE_URL,f'nh-block:{index}:{json.dumps(semantic,sort_keys=True)}')), 'kind': kind}
        if kind in ('text', 'heading'):
            block['text'] = text(item.get('text', ''))
            if not block['text'].strip():
                raise InvalidInput('Text blocks cannot be empty.')
        elif kind == 'math':
            block['latex'] = text(item.get('latex', ''), 2000)
            if not block['latex'].strip():
                raise InvalidInput('An equation cannot be empty.')
            tokens = item.get('tokens', [])
            if not layout_required and not tokens:
                clean.append(block)
                continue
            if not tokens:
                from .math_layout import measure_latex
                measured = measure_latex(block['latex'])
                tokens = measured['tokens']
                item = {**item, 'width': measured['width'], 'height': measured['height']}
            if not isinstance(tokens, list) or not tokens or len(tokens) > 500:
                raise InvalidInput('Render the formula preview before generating its strokes.')
            block['tokens'] = []
            for token in tokens:
                if not isinstance(token, dict):
                    raise InvalidInput('Invalid formula layout.')
                block['tokens'].append({
                    'text': text(token.get('text', ''), 20),
                    **{k: number(token.get(k), 0, 5000, 'Formula layout') for k in ('x', 'y', 'width', 'height')},
                    'rule': bool(token.get('rule', False)),
                })
            block['height'] = number(item.get('height', 40), 1, 5000, 'Formula height')
            block['width'] = number(item.get('width', 200), 1, 5000, 'Formula width')
            if any(t['x']+t['width']>block['width']+.1 or t['y']+t['height']>block['height']+.1 for t in block['tokens']):
                raise InvalidInput('Formula marks must fit within the measured layout.')
        elif kind == 'plot':
            block['expression'] = text(item.get('expression', ''), 300)
            xmin_raw = item.get('xmin', item.get('xMin', -5))
            xmax_raw = item.get('xmax', item.get('xMax', 5))
            block['xmin'] = number(xmin_raw, -10000, 10000, 'Minimum x')
            block['xmax'] = number(xmax_raw, -10000, 10000, 'Maximum x')
            if block['xmin'] >= block['xmax']:
                raise InvalidInput('The graph maximum must be greater than its minimum.')
            for key, alias in (('ymin', 'yMin'), ('ymax', 'yMax')):
                val = item.get(key, item.get(alias))
                if val is not None:
                    block[key] = number(val, -1e8, 1e8, 'Graph range')
            if 'ymin' in block and 'ymax' in block and block['ymin'] >= block['ymax']:
                raise InvalidInput('The graph y maximum must exceed its minimum.')
            series = item.get('series', [])
            if not isinstance(series, list) or len(series) > 500:
                raise InvalidInput('A graph accepts at most 500 data points.')
            block['series'] = [[number(p[0], -1e8, 1e8), number(p[1], -1e8, 1e8)] for p in series if isinstance(p, list) and len(p) == 2]
            if len(block['series']) != len(series):
                raise InvalidInput('Graph data points need x and y coordinates.')
            block['mode'] = item.get('mode', 'line')
            if not isinstance(item.get('labels',False),bool):raise InvalidInput('Graph labels must be enabled or disabled.')
            block['labels']=item.get('labels',False)
            if block['mode'] not in ('line', 'scatter', 'bar'):
                raise InvalidInput('Choose a line, scatter, or bar graph.')
            if item.get('xLabel') is not None:
                block['xLabel'] = text(str(item['xLabel']), 40).strip()
            if item.get('yLabel') is not None:
                block['yLabel'] = text(str(item['yLabel']), 40).strip()
            block['arrows'] = bool(item.get('arrows', True))
            block['grid'] = bool(item.get('grid', False))
            if item.get('expressions') is not None:
                exprs = item['expressions']
                if not isinstance(exprs, list) or len(exprs) > 6:
                    raise InvalidInput('A graph accepts at most 6 overlaid expressions.')
                clean_exprs = []
                for ex in exprs:
                    if isinstance(ex, str):
                        clean_exprs.append({'expression': text(ex, 300), 'label': '', 'style': 'solid'})
                    elif isinstance(ex, dict) and ex.get('expression'):
                        st = ex.get('style', 'solid')
                        if st not in ('solid', 'dashed'):
                            raise InvalidInput('Plot curve style must be solid or dashed.')
                        ce = {'expression': text(str(ex['expression']), 300), 'label': text(str(ex.get('label', '')), 40).strip(), 'style': st}
                        if ex.get('color') and COLOR.fullmatch(str(ex['color'])):
                            ce['color'] = str(ex['color'])
                        clean_exprs.append(ce)
                    else:
                        raise InvalidInput('Invalid graph expression entry.')
                block['expressions'] = clean_exprs
            if item.get('shade') is not None:
                sh_list = item['shade']
                if not isinstance(sh_list, list) or len(sh_list) > 6:
                    raise InvalidInput('A graph accepts at most 6 shaded intervals.')
                block['shade'] = [
                    {'xmin': float(number(s['xmin'], -10000, 10000)), 'xmax': float(number(s['xmax'], -10000, 10000)), 'exprIndex': int(s.get('exprIndex', 0))}
                    for s in sh_list if isinstance(s, dict) and 'xmin' in s and 'xmax' in s
                ]
            if item.get('points') is not None:
                pts_list = item['points']
                if not isinstance(pts_list, list) or len(pts_list) > 30:
                    raise InvalidInput('A graph accepts at most 30 annotated points.')
                block['points'] = [
                    {'x': float(number(p['x'], -1e8, 1e8)), 'y': float(number(p['y'], -1e8, 1e8)), 'label': text(str(p.get('label', '')), 40).strip()}
                    for p in pts_list if isinstance(p, dict) and 'x' in p and 'y' in p
                ]
            for line_key in ('vlines', 'hlines'):
                if item.get(line_key) is not None:
                    l_list = item[line_key]
                    if not isinstance(l_list, list) or len(l_list) > 12:
                        raise InvalidInput('Too many reference lines on graph.')
                    block[line_key] = [
                        {'value': float(number(ln['value'], -1e8, 1e8)), 'label': text(str(ln.get('label', '')), 40).strip()}
                        for ln in l_list if isinstance(ln, dict) and 'value' in ln
                    ]
            if not block['expression'] and not block['series'] and not block.get('expressions'):
                raise InvalidInput('Provide a function or data points for the graph.')
        elif kind == 'table':
            raw_headers = item.get('headers') or []
            if not isinstance(raw_headers, list) or len(raw_headers) > 12:
                raise InvalidInput('A table supports up to 12 header columns.')
            block['headers'] = [text(str(cell), 200).strip() for cell in raw_headers]
            raw_rows = item.get('rows')
            if not isinstance(raw_rows, list) or not 1 <= len(raw_rows) <= 40:
                raise InvalidInput('A table needs between 1 and 40 rows.')
            col_count = max(len(block['headers']), max((len(r) for r in raw_rows if isinstance(r, list)), default=0))
            if not 1 <= col_count <= 12:
                raise InvalidInput('A table needs between 1 and 12 columns.')
            clean_rows = []
            for row in raw_rows:
                if not isinstance(row, list) or len(row) > 12:
                    raise InvalidInput('Each table row must be a list of up to 12 cells.')
                cells = [text(str(cell), 300).strip() for cell in row]
                while len(cells) < col_count:
                    cells.append('')
                clean_rows.append(cells)
            if block['headers']:
                while len(block['headers']) < col_count:
                    block['headers'].append('')
            block['rows'] = clean_rows
            borders = item.get('borders', 'open')
            if borders not in ('open', 'full', 'horizontal', 'minimal'):
                raise InvalidInput('Choose open, full, horizontal, or minimal table borders.')
            block['borders'] = borders
            if item.get('columnWidths') is not None:
                cw = item['columnWidths']
                if not isinstance(cw, list) or len(cw) != col_count:
                    raise InvalidInput('Column widths must match the number of columns.')
                block['columnWidths'] = [float(number(w, 0.05, 1000, 'Column width')) for w in cw]
            if item.get('columnAlign') is not None:
                ca = item['columnAlign']
                if not isinstance(ca, list) or len(ca) != col_count or any(a not in ('auto', 'left', 'center', 'right') for a in ca):
                    raise InvalidInput('Column alignments must match column count (auto, left, center, or right).')
                block['columnAlign'] = list(ca)
            if item.get('footer') is not None:
                ft = item['footer']
                if not isinstance(ft, list) or len(ft) > 12:
                    raise InvalidInput('Table footer must be a list of up to 12 cells.')
                cells = [text(str(cell), 200).strip() for cell in ft]
                while len(cells) < col_count:
                    cells.append('')
                block['footer'] = cells[:col_count]
        elif kind == 'tree':
            block['root'] = _validate_tree_node(item.get('root'))
            orientation = item.get('orientation', 'top-down')
            if orientation not in ('top-down', 'left-right'):
                raise InvalidInput('Choose top-down or left-right tree orientation.')
            block['orientation'] = orientation
            node_shape = item.get('nodeShape', 'underline')
            if node_shape not in ('none', 'underline', 'box', 'pill', 'circle'):
                raise InvalidInput('Choose none, underline, box, pill, or circle for tree nodes.')
            block['nodeShape'] = node_shape
            edge_style = item.get('edgeStyle', 'curved')
            if edge_style not in ('straight', 'curved', 'elbow'):
                raise InvalidInput('Choose straight, curved, or elbow for tree edges.')
            block['edgeStyle'] = edge_style
        elif kind == 'diagram':
            elements = item.get('elements', [])
            if not isinstance(elements, list) or not 1 <= len(elements) <= 100:
                raise InvalidInput('A diagram needs between 1 and 100 elements.')
            block['elements'] = []
            for element in elements:
                if not isinstance(element, dict):
                    raise InvalidInput('Each drawing element must be an object.')
                shape = element.get('shape')
                valid_shapes = (
                    'line', 'arrow', 'curved_arrow', 'rectangle', 'rounded', 'circle', 'triangle', 'diamond', 'brace', 'label',
                    'square', 'ellipse', 'right_triangle', 'parallelogram', 'trapezoid', 'polygon', 'polyline', 'freehand',
                    'arc', 'right_angle', 'double_arrow', 'dashed_line', 'dashed_arrow', 'point', 'cube', 'cylinder', 'cone', 'number_line',
                )
                if shape not in valid_shapes:
                    raise InvalidInput('Unsupported drawing shape.')
                signed_w = shape in ('line', 'arrow', 'curved_arrow', 'double_arrow', 'dashed_line', 'dashed_arrow')
                checked = {'shape': shape,
                    'x': number(element.get('x', 0), 0, 600), 'y': number(element.get('y', 0), 0, 600),
                    'width': number(element.get('width', 100), -600 if signed_w else 0, 600), 'height': number(element.get('height', 50), -600, 600),
                    'label': text(element.get('label', ''), 110)}
                if not 0<=checked['x']+checked['width']<=650 or not 0<=checked['y']+checked['height']<=650:
                    raise InvalidInput('Drawing endpoints must fit within 650 × 650 coordinates.')
                if shape in ('rectangle','rounded','circle','triangle','diamond','brace','square','ellipse','right_triangle','parallelogram','trapezoid','polygon','cube','cylinder','cone') and checked['height']<0:
                    raise InvalidInput('Shape height must be nonnegative. Lines and arrows accept negative height.')
                if element.get('fill') is not None:
                    if element['fill'] not in ('none', 'hatch', 'crosshatch'):
                        raise InvalidInput('Shape fill must be none, hatch, or crosshatch.')
                    checked['fill'] = element['fill']
                if element.get('dashed') is not None:
                    checked['dashed'] = bool(element['dashed'])
                if element.get('labelPos') is not None:
                    if element['labelPos'] not in ('auto', 'center', 'top', 'bottom', 'left', 'right'):
                        raise InvalidInput('Invalid diagram labelPos.')
                    checked['labelPos'] = element['labelPos']
                if element.get('sides') is not None:
                    checked['sides'] = int(number(element['sides'], 3, 12, 'Polygon sides'))
                if element.get('points') is not None:
                    pts = element['points']
                    if not isinstance(pts, list) or len(pts) > 200:
                        raise InvalidInput('Diagram points must be a list of up to 200 coordinates.')
                    checked['points'] = [[float(number(p[0], 0, 650)), float(number(p[1], 0, 650))] for p in pts if isinstance(p, (list, tuple)) and len(p) == 2]
                    if len(checked['points']) != len(pts):
                        raise InvalidInput('Each diagram point needs x and y coordinates.')
                for bk in ('closed', 'smooth'):
                    if element.get(bk) is not None:
                        checked[bk] = bool(element[bk])
                for ak in ('startAngle', 'endAngle'):
                    if element.get(ak) is not None:
                        checked[ak] = float(number(element[ak], -720, 720, 'Arc angle'))
                if shape == 'number_line':
                    checked['min'] = float(number(element.get('min', -5), -1e6, 1e6, 'Number line min'))
                    checked['max'] = float(number(element.get('max', 5), -1e6, 1e6, 'Number line max'))
                    if element.get('ticks') is not None:
                        checked['ticks'] = [float(number(t, -1e6, 1e6)) for t in element['ticks'][:25]]
                    if element.get('markers') is not None:
                        checked['markers'] = [
                            {'value': float(number(m['value'], -1e6, 1e6)), 'style': m.get('style', 'closed'), 'label': text(str(m.get('label', '')), 20)}
                            for m in element['markers'][:16] if isinstance(m, dict) and 'value' in m
                        ]
                block['elements'].append(checked)
        else:
            raise InvalidInput('Choose text, heading, math, plot, table, tree, or diagram blocks.')
        block_layout = _block_layout(item.get('layout'))
        if block_layout is not None:
            block['layout'] = block_layout
        clean.append(block)
    if len({block['id'] for block in clean})!=len(clean):
        raise InvalidInput('Each content block needs a distinct identifier.')
    page_layout = value.get('layout', 'auto')
    if page_layout is None:
        page_layout = 'auto'
    if page_layout not in PAGE_LAYOUTS:
        raise InvalidInput('Choose auto, compact, or flow page layout.')
    return {'title': text(value.get('title', 'Untitled notebook'), 200).strip() or 'Untitled notebook',
            'paper': paper(value.get('paper')), 'layout': page_layout, 'blocks': clean}
