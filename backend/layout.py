"""Context-aware 2D spatial layout planner for A4 Slate pages."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import textwrap

PAGE_W = 794.0
PAGE_H = 1123.0
MARGIN_L = 52.0
CONTENT_W = 690.0
TOP_Y = 74.0
BOTTOM_Y = 1071.0
GUTTER_AUTO = 22.0
GUTTER_COMPACT = 18.0

_KV_RE = re.compile(
    r'(=|\b(?:V|mA|uA|ohm|Ω|Hz|kHz|MHz|kW|kJ|ms|cm|mm|km|kg|mol|uF|Pa|rad|deg|min|jam|hari|kWh|Rp)\b|\d\s*(?::|A|W|J|s|m|g|K|C|F|H|T|N)\b)'
)
_PROSE_LEAD_RE = re.compile(r'^\s*(?:step\s*\d+|langkah\s*\d+|note\s*:|catatan\s*:|summary\s*:|conclusion\s*:)', re.I)
_HARD_MATH_OP_RE = re.compile(r'(=|->|=>|≈|≤|≥|\^|\*|/)')
_CALC_RE = re.compile(r'(=|->|=>|≈|≤|≥|\^|\*|/|^\s*(?:[a-zA-Z0-9]+[.)]|\([a-zA-Z0-9]+\)))', re.M)

_NAMED_ITEM_RE = re.compile(
    r'^\s*(?:problem|soal|question|no\.?|nomor|part|bagian|exercise|latihan|task|q)\s*#?\s*(\d+)(?:\s*[.:)\-]|$)',
    re.I,
)
_HASH_ITEM_RE = re.compile(r'^\s*#(\d+)(?:\s*[.:)\-]|$)')
_NUM_PREFIX_RE = re.compile(r'^\s*(\d+)[a-z]?(?:[.)])(?:\s+|$)')


def extract_item_number(text: str) -> str | None:
    """Return top-level item number from a heading or line, or None if not a numbered item."""
    for raw in (text or '').splitlines():
        line = raw.strip()
        if not line:
            continue
        for pat in (_NAMED_ITEM_RE, _HASH_ITEM_RE, _NUM_PREFIX_RE):
            m = pat.match(line)
            if m:
                return m.group(1)
        return None
    return None


def block_item_number(block: dict, has_numbered_headings: bool) -> str | None:
    """Return the top-level item number introduced by a block, if any."""
    kind = block.get('kind')
    if kind == 'heading':
        return extract_item_number(block.get('text', ''))
    if kind == 'text' and not has_numbered_headings:
        return extract_item_number(block.get('text', ''))
    return None


@dataclass
class BlockProfile:
    index: int
    kind: str
    role: str
    span: str
    align: str
    group: str | None
    break_before: bool
    min_w: float
    pref_w: float
    standalone_w: float
    est_h: float
    is_visual: bool
    multipage_table: bool
    content_bbox: tuple[float, float, float, float] | None = None


@dataclass
class LayoutSlot:
    block_index: int
    x: float
    width: float
    align: str = 'left'
    role: str = 'prose'
    span: str = 'auto'
    plot_classic: bool = False
    compact: bool = False
    content_bbox: tuple[float, float, float, float] | None = None


@dataclass
class Column:
    x: float
    width: float
    align: str
    block_indices: list[int]
    est_h: float


@dataclass
class Band:
    columns: list[Column]
    est_h: float
    keep_with_next: bool = False
    divider: bool = False


def diagram_bbox(block: dict) -> tuple[float, float, float, float]:
    """Return tight (min_x, min_y, max_x, max_y) bounding box across diagram elements."""
    min_x, min_y = float('inf'), float('inf')
    max_x, max_y = float('-inf'), float('-inf')
    for el in block.get('elements') or []:
        px, py = float(el['x']), float(el['y'])
        w, h = float(el['width']), float(el['height'])
        shape = el['shape']
        if el.get('points'):
            pts = el['points']
            x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
            y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
        elif shape in ('line', 'arrow', 'curved_arrow', 'double_arrow', 'dashed_line', 'dashed_arrow'):
            x0, x1 = min(px, px + w), max(px, px + w)
            y0, y1 = min(py, py + h), max(py, py + h)
            if shape == 'curved_arrow':
                mx, my = px + w * 0.5 - h * 0.18, py + h * 0.5 + w * 0.18
                x0, x1 = min(x0, mx), max(x1, mx)
                y0, y1 = min(y0, my), max(y1, my)
        elif shape == 'square':
            s = max(w, abs(h))
            x0, x1, y0, y1 = px, px + s, py, py + s
        elif shape == 'point':
            x0, x1, y0, y1 = px - 6.0, px + 6.0, py - 6.0, py + 6.0
        elif shape == 'number_line':
            x0, x1, y0, y1 = px - 12.0, px + w + 12.0, py - 18.0, py + max(32.0, abs(h))
        else:
            x0, x1 = px, px + w
            y0, y1 = py, py + abs(h)
        lbl = (el.get('label') or '').strip()
        if lbl:
            if shape in ('rectangle', 'rounded', 'circle', 'diamond', 'square', 'ellipse', 'polygon', 'parallelogram', 'trapezoid', 'cube', 'cylinder'):
                est_w = len(lbl) * 13.0 * 0.52 + 12.0
                if est_w > (x1 - x0):
                    cx = 0.5 * (x0 + x1)
                    x0, x1 = min(x0, cx - est_w * 0.5), max(x1, cx + est_w * 0.5)
            else:
                est_w = min(240.0, len(lbl) * 14.0 * 0.54)
                x1 = max(x1, px + 5.0 + est_w)
                y1 = max(y1, py + 24.0)
        min_x, min_y = min(min_x, x0), min(min_y, y0)
        max_x, max_y = max(max_x, x1), max(max_y, y1)
    if not math.isfinite(min_x):
        return (0.0, 0.0, 100.0, 50.0)
    return (min_x, min_y, max(min_x + 1.0, max_x), max(min_y + 1.0, max_y))


def word_visual_units(word: str) -> float:
    """Estimate relative horizontal advance units of a word accounting for narrow/wide and math glyphs."""
    cleaned = word.strip('$') if (len(word) >= 3 and word.startswith('$') and word.endswith('$')) else word
    return sum(
        0.58 if c in "iljt1I.,!|'-′" else (1.28 if c in 'mwMW∑∏Ωℝℤℕℚℂ' else (1.12 if (c.isupper() or c in '≤≥≠≈≡→←↔⇒⇐⇔') else 1.0))
        for c in cleaned
    )


_NUMBERED_INDENT_RE = re.compile(r'^(\s*)(\d+[.)]?)( {2,})(.+)$')
_NUMBERED_LINE_RE = re.compile(r'^(\s*)(\d+[.)]?)( +)(.+)$')
_PSEUDO_LINE_RE = re.compile(
    r'^\s*(?:\d+[.)]?\s+)?(?:'
    r'(?:for|while|if|else\s+if|elseif|elif|else|repeat|until|return|let|end|endif|endfor|endwhile|procedure|function|algorithm)\b'
    r'|[A-Za-z][A-Za-z0-9]*\s*\[[^\]]+\]\s*='
    r')',
    re.I,
)
_PSEUDO_CLOSE_RE = re.compile(r'^(?:end|endif|endfor|endwhile|until)\b', re.I)
_PSEUDO_ELSE_RE = re.compile(r'^(?:else\s+if|elseif|elif|else)\b', re.I)
_PSEUDO_LOOP_RE = re.compile(r'^(?:for|while|repeat)\b', re.I)
_PSEUDO_IF_RE = re.compile(r'^if\b', re.I)
_PSEUDO_RETURN_RE = re.compile(r'^return\b', re.I)
_PSEUDO_HEADER_RE = re.compile(r'^(?:procedure|function|algorithm)\b|^[A-Z][A-Z0-9-]+\s*\(', re.I)


def split_numbered_indent(line: str) -> tuple[str, str | None, int, str]:
    """Parse CLRS-style numbered indented line into (lead_ws, num_tok, post_num_spaces, body)."""
    expanded = line.replace('\t', '    ')
    m = _NUMBERED_INDENT_RE.match(expanded)
    if not m:
        stripped = expanded.lstrip(' ')
        return expanded[:len(expanded) - len(stripped)], None, 0, stripped
    return m.group(1), m.group(2), len(m.group(3)), m.group(4)


def _strip_line_number(line: str) -> tuple[str, str]:
    m = _NUMBERED_LINE_RE.match(line)
    if m:
        return m.group(2), m.group(4).strip()
    return '', line.strip()


def is_pseudocode_block(raw_lines: list[str]) -> bool:
    """Return True for multi-line blocks (>=3 non-empty lines) with >=2 pseudocode lines."""
    non_empty = [ln for ln in raw_lines if ln.strip()]
    if len(non_empty) < 3:
        return False
    hits = 0
    for ln in non_empty:
        if re.match(r'^\s*\d+[.)]\s+[A-Z]', ln) and not re.search(r'[=\[\]()<>]', ln):
            continue
        if _PSEUDO_LINE_RE.match(ln):
            hits += 1
    return hits >= 2


def normalize_pseudocode_indentation(raw_lines: list[str]) -> list[str]:
    """Auto-indent unindented pseudocode blocks with 4 spaces per nesting level."""
    lines = [ln.replace('\t', '    ') for ln in raw_lines]
    if not is_pseudocode_block(lines):
        return lines
    for ln in lines:
        if not ln.strip():
            continue
        if re.match(r'^ {2,}\S', ln) or _NUMBERED_INDENT_RE.match(ln):
            return lines

    non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
    has_explicit_end = any(
        _PSEUDO_CLOSE_RE.match(_strip_line_number(lines[i])[1]) for i in non_empty_indices
    )
    out = list(lines)
    stack: list[list] = []
    for pos, idx in enumerate(non_empty_indices):
        num_tok, body = _strip_line_number(lines[idx])
        is_last = (pos == len(non_empty_indices) - 1)
        next_is_header = (
            not is_last
            and bool(_PSEUDO_HEADER_RE.match(_strip_line_number(lines[non_empty_indices[pos + 1]])[1]))
        )
        if _PSEUDO_CLOSE_RE.match(body):
            if stack:
                stack.pop()
            level = len(stack)
        elif _PSEUDO_ELSE_RE.match(body):
            while stack and stack[-1][0] != 'if':
                stack.pop()
            if stack and stack[-1][0] == 'if':
                stack.pop()
            level = len(stack)
            if re.match(r'^(?:else\s+if|elseif|elif)\b', body, re.I):
                if not re.search(r'\breturn\b', body, re.I):
                    stack.append(['if', 0])
            else:
                stack.append(['else', 0])
        elif (
            _PSEUDO_RETURN_RE.match(body)
            and stack
            and stack[-1][0] in ('for', 'while', 'else', 'if')
            and stack[-1][1] >= 1
            and not has_explicit_end
            and (is_last or next_is_header)
        ):
            while stack and stack[-1][0] in ('for', 'while', 'else', 'if'):
                stack.pop()
            level = len(stack)
        elif _PSEUDO_HEADER_RE.match(body) and not _PSEUDO_LOOP_RE.match(body) and not _PSEUDO_IF_RE.match(body):
            stack.clear()
            level = 0
        else:
            level = len(stack)
            if stack:
                stack[-1][1] += 1
            if _PSEUDO_LOOP_RE.match(body):
                if not re.search(r'\breturn\b', body, re.I):
                    stack.append([body.split()[0].lower(), 0])
            elif _PSEUDO_IF_RE.match(body):
                has_inline_return = bool(re.search(r'\breturn\b', body, re.I))
                has_inline_then_body = bool(re.search(r'\bthen\s+\S', body, re.I))
                if not has_inline_return and not has_inline_then_body:
                    stack.append(['if', 0])

        indent_str = '    ' * level
        if num_tok:
            out[idx] = f'{num_tok} {indent_str}{body}'
        else:
            out[idx] = f'{indent_str}{body}'
    return out


def _split_math_aware_tokens(text: str) -> list[str]:
    """Split text on whitespace outside $...$ segments, keeping glued prefixes/suffixes attached."""
    tokens: list[str] = []
    cur = ''
    for part in re.split(r'(\$[^$\n]+?\$)', text):
        if not part:
            continue
        if len(part) >= 3 and part.startswith('$') and part.endswith('$'):
            cur += part
        else:
            for pc in re.split(r'(\s+)', part):
                if not pc:
                    continue
                if pc.isspace():
                    if cur:
                        tokens.append(cur)
                        cur = ''
                else:
                    cur += pc
    if cur:
        tokens.append(cur)
    return tokens


def wrap_words_for_width(text: str, avail_w: float, size: float, char_factor: float = 0.48) -> list[str]:
    """Wrap text onto whole-word lines fitting avail_w without ever splitting a word or $...$ math."""
    if not text:
        return []
    text = text.replace('\t', '    ')
    leading = len(text) - len(text.lstrip(' '))
    indent_prefix = text[:leading]
    words = _split_math_aware_tokens(text.lstrip(' '))
    if not words:
        return []
    space_w = size * 0.66
    lines: list[str] = []
    cur_words: list[str] = []
    cur_w = leading * size * 0.55
    for w in words:
        ww = word_visual_units(w) * size * char_factor
        if not cur_words:
            cur_words.append(w)
            cur_w = (leading * size * 0.55 if not lines else 0.0) + ww
        elif cur_w + space_w + ww <= avail_w:
            cur_words.append(w)
            cur_w += space_w + ww
        else:
            prefix = indent_prefix if not lines else ''
            lines.append(prefix + ' '.join(cur_words))
            cur_words = [w]
            cur_w = ww
    if cur_words:
        prefix = indent_prefix if not lines else ''
        lines.append(prefix + ' '.join(cur_words))
    return lines


def table_column_widths(block: dict, table_w: float, style: dict) -> list[float]:
    """Allocate table column widths proportional to longest whole word and cell length."""
    headers = block.get('headers') or []
    rows = block.get('rows') or [[]]
    col_count = max(1, len(rows[0]))
    weights = block.get('columnWidths')
    if not weights:
        weights = []
        for c in range(col_count):
            col_cells = ([headers[c]] if c < len(headers) else []) + [r[c] for r in rows if c < len(r)]
            max_word_u = max((word_visual_units(w) for cell in col_cells for w in cell.split()), default=4.0)
            max_cell_u = max((word_visual_units(cell) for cell in col_cells), default=4.0)
            weights.append(max(4.5, max_word_u * 1.18, max_cell_u * 0.88))
    tot = sum(weights) or 1.0
    return [table_w * w / tot for w in weights]


def table_natural_width(block: dict, style: dict) -> float:
    """Compute natural table width from longest whole word and cell per column, capped at 684px."""
    headers = block.get('headers') or []
    rows = block.get('rows') or [[]]
    col_count = max(1, len(rows[0]))
    text_size = max(12.0, min(17.0, style.get('height', 18.0) * 0.88))
    total = 0.0
    for c in range(col_count):
        col_cells = ([headers[c]] if c < len(headers) else []) + [r[c] for r in rows if c < len(r)]
        max_word_u = max((word_visual_units(w) for cell in col_cells for w in cell.split()), default=4.0)
        max_cell_u = max((word_visual_units(cell) for cell in col_cells), default=4.0)
        total += max(58.0, max(max_word_u * 1.05, max_cell_u) * text_size * 0.56 + 22.0)
    return min(684.0, total)


def _measure_tree(node: dict) -> tuple[int, int, int]:
    children = node.get('children') or []
    lbl_len = len((node.get('label') or '').strip())
    if not children:
        return 1, 1, lbl_len
    leaves = 0
    depth = 0
    max_lbl = lbl_len
    for c in children:
        cl, cd, cm = _measure_tree(c)
        leaves += cl
        depth = max(depth, cd)
        max_lbl = max(max_lbl, cm)
    return leaves, depth + 1, max_lbl


def tree_natural_size(block: dict, layout_style: dict) -> tuple[float, float]:
    """Compute compact natural (width, height) for a tree block."""
    leaves, depth, max_lbl = _measure_tree(block['root'])
    orientation = block.get('orientation') or layout_style.get('tree_orientation', 'top-down')
    if orientation == 'top-down':
        level_h = min(84.0, max(56.0, 420.0 / max(1, depth)))
        node_w = min(132.0, max(62.0, max_lbl * 7.8 + 18.0))
        nat_w = min(680.0, max(200.0, leaves * (node_w + 18.0)))
        nat_h = max(120.0, depth * level_h + 24.0)
        return nat_w, nat_h
    row_h = min(60.0, max(40.0, 620.0 / max(1, leaves)))
    level_w = min(172.0, max(96.0, max_lbl * 7.8 + 38.0))
    nat_w = min(680.0, max(220.0, depth * level_w + 20.0))
    nat_h = max(110.0, leaves * row_h + 24.0)
    return nat_w, nat_h


_STEP_OR_OP_RE = re.compile(r'(->|=>|\*|/|\^|\s[+-]\s|^\s*(?:\d+[.)]|[a-zA-Z]\)))', re.M)


def _text_role(content: str) -> str:
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return 'prose'
    max_line = max(len(ln) for ln in lines)
    total = sum(len(ln) for ln in lines)
    has_kv = bool(_KV_RE.search(content))
    has_calc = bool(_CALC_RE.search(content))
    has_step_or_op = bool(_STEP_OR_OP_RE.search(content))
    if _PROSE_LEAD_RE.match(lines[0]) and not _HARD_MATH_OP_RE.search(content):
        return 'prose'
    if max_line <= 46 and total <= 150 and len(lines) <= 4 and has_step_or_op:
        return 'calculation'
    if max_line <= 38 and total <= 180 and len(lines) <= 4 and has_kv and not has_step_or_op:
        return 'given'
    if max_line <= 46 and total <= 150 and len(lines) <= 4 and (has_calc or has_kv):
        return 'calculation'
    if max_line <= 48 and total <= 140 and len(lines) <= 3:
        return 'aside'
    return 'prose'


_MULTILINE_MATH_RE = re.compile(
    r'(\\d?frac|\\tfrac|\\cfrac|\\d?binom|\\tbinom|\\choose'
    r'|\\begin\{(?:pmatrix|bmatrix|vmatrix|Bmatrix|matrix|cases|aligned|align\*?|array|gather\*?|split)\}'
    r'|\\\\|\\sum|\\prod|\\iiint|\\iint|\\oint|\\int)'
)
_BIG_OP_TEXTS = frozenset('∑∏∫∬∭∮')


def is_multiline_math(block: dict) -> bool:
    """Return True for math requiring 2+ vertical lines (fractions, matrices, cases, sums, integrals)."""
    latex = block.get('latex') or ''
    if _MULTILINE_MATH_RE.search(latex):
        return True
    if any((t.get('text') or '').strip() in _BIG_OP_TEXTS for t in (block.get('tokens') or [])):
        return True
    return float(block.get('height', 24.0)) > 39.0


def estimate_block_height(block: dict, width: float, paper: dict, style: dict, layout_style: dict) -> float:
    """Conservative height estimate for a block rendered inside `width`."""
    kind = block['kind']
    if kind in ('text', 'heading'):
        body_size = style.get('height', 18.0)
        size = body_size * (1.45 if kind == 'heading' else 1.0)
        is_lined = paper.get('style') == 'lined'
        rule = paper.get('spacing', 24.0)
        body_step = max(rule, body_size * (1.32 if is_lined else 1.48))
        spacing = max(rule, size * (1.32 if is_lined else 1.48))
        if is_lined or (paper.get('style') == 'grid' and body_step <= 28.0):
            body_step = math.ceil(body_step / rule) * rule
        if is_lined or (paper.get('style') == 'grid' and spacing <= 28.0):
            spacing = math.ceil(spacing / rule) * rule
        total_lines = 0
        for para in block['text'].split('\n'):
            if not para:
                total_lines += 1
            else:
                total_lines += max(1, len(wrap_words_for_width(para, max(40.0, width), size, char_factor=0.48)))
        if kind == 'heading':
            last_step = body_step if is_lined else max(body_step, size * 1.15)
            return max(0, total_lines - 1) * spacing + last_step
        return total_lines * spacing
    if kind == 'math':
        if paper.get('style') == 'lined' and not is_multiline_math(block):
            rule = paper.get('spacing', 24.0)
            body_step = max(rule, style.get('height', 18.0) * 1.32)
            return math.ceil(body_step / rule) * rule
        scale = min(1.0, width / max(1.0, block.get('width', 200.0)), 900.0 / max(1.0, block.get('height', 40.0)))
        return block.get('height', 40.0) * scale + max(16.0, style.get('height', 18.0) * 0.90)
    if kind == 'plot':
        labels = bool(block.get('labels', False))
        plot_w = max(180.0, min(620.0, width - (28.0 if labels else 14.0)))
        plot_h = max(125.0, min(230.0, round(plot_w * (0.56 if plot_w <= 380.0 else 0.46))))
        return plot_h + (40.0 if labels else 26.0)
    if kind == 'diagram':
        x0, y0, x1, y1 = diagram_bbox(block)
        cw, ch = max(1.0, x1 - x0), max(1.0, y1 - y0)
        scale = min(1.0, width / cw)
        return ch * scale + 22.0
    if kind == 'table':
        text_size = max(12.0, min(17.0, style.get('height', 18.0) * 0.88))
        headers = block.get('headers') or []
        footer = block.get('footer') or []
        rows = block['rows']
        col_ws = table_column_widths(block, width, style)
        total_h = 0.0
        for row in ([headers] if headers else []) + rows + ([footer] if footer else []):
            max_lines = 1
            for ci, cell in enumerate(row):
                if cell:
                    max_lines = max(max_lines, len(wrap_words_for_width(cell, max(24.0, col_ws[ci] - 14.0), text_size, char_factor=0.52)))
            total_h += max(30.0, max_lines * (text_size * 1.32) + 12.0)
        return total_h + 22.0
    if kind == 'tree':
        _, nat_h = tree_natural_size(block, layout_style)
        return nat_h
    return 60.0


def analyze_block(index: int, block: dict, paper: dict, style: dict, layout_style: dict) -> BlockProfile:
    """Classify block context and estimate natural/minimum widths and height."""
    bl = block.get('layout') or {}
    explicit_role = bl.get('role', 'auto')
    span = bl.get('span', 'auto')
    align = bl.get('align', 'left')
    group = bl.get('group')
    break_before = bool(bl.get('breakBefore', False))
    kind = block['kind']
    bbox: tuple[float, float, float, float] | None = None
    multipage_table = False

    if kind == 'heading':
        role = 'heading'
        min_w, pref_w, standalone_w = 240.0, CONTENT_W, CONTENT_W
        is_visual = False
    elif kind == 'text':
        role = explicit_role if explicit_role != 'auto' else _text_role(block['text'])
        lines = [ln.strip() for ln in block['text'].splitlines() if ln.strip()]
        max_len = max((len(ln) for ln in lines), default=20)
        size = style.get('height', 18.0)
        if role in ('given', 'calculation', 'aside'):
            est_w = max(140.0, min(335.0, max_len * size * 0.58 + 20.0))
            min_w, pref_w, standalone_w = min(est_w, 175.0), est_w, CONTENT_W
        else:
            min_w, pref_w, standalone_w = 260.0, CONTENT_W, CONTENT_W
        is_visual = False
    elif kind == 'math':
        mw = float(block.get('width', 200.0))
        if explicit_role != 'auto':
            role = explicit_role
        else:
            role = 'calculation' if mw <= 340.0 else 'wide_math'
        pref_w = min(CONTENT_W, max(120.0, mw + 24.0))
        min_w = min(pref_w, max(120.0, mw * 0.85 + 16.0))
        standalone_w = CONTENT_W
        is_visual = False
    elif kind == 'plot':
        role = explicit_role if explicit_role != 'auto' else 'figure'
        dense = len(block.get('series') or []) > 35 or span == 'full'
        if dense:
            min_w, pref_w, standalone_w = 420.0, 560.0, 620.0
        else:
            min_w, pref_w, standalone_w = 270.0, 340.0, 460.0
        is_visual = True
    elif kind == 'diagram':
        role = explicit_role if explicit_role != 'auto' else 'figure'
        bbox = diagram_bbox(block)
        cw = max(40.0, bbox[2] - bbox[0])
        pref_w = min(CONTENT_W, cw + 12.0)
        min_w = min(pref_w, max(180.0, cw * 0.72))
        standalone_w = CONTENT_W if (bbox[0] <= 40.0 and bbox[1] <= 40.0 and bbox[2] <= CONTENT_W) else min(CONTENT_W, max(pref_w, 220.0))
        is_visual = True
    elif kind == 'table':
        nat_w = table_natural_width(block, style)
        headers = block.get('headers') or []
        rows = block['rows']
        multipage_table = len(rows) > 8
        if explicit_role != 'auto':
            role = explicit_role
        else:
            role = 'summary' if (not multipage_table and nat_w <= 460.0) else 'table'
        pref_w = max(190.0, nat_w)
        col_count = max(1, len(rows[0]))
        min_word_total = sum(
            max(52.0, max((word_visual_units(w) for cell in ([headers[c]] if c < len(headers) else []) + [r[c] for r in rows if c < len(r)] for w in cell.split()), default=4.0) * 11.5 * 0.54 + 18.0)
            for c in range(col_count)
        )
        min_w = min(CONTENT_W, max(180.0, nat_w * 0.82, min_word_total))
        standalone_w = CONTENT_W if multipage_table else pref_w
        is_visual = not multipage_table
    elif kind == 'tree':
        role = explicit_role if explicit_role != 'auto' else 'figure'
        nat_w, _ = tree_natural_size(block, layout_style)
        pref_w = nat_w
        min_w = min(pref_w, max(200.0, nat_w * 0.80))
        standalone_w = nat_w
        is_visual = True
    else:
        role = 'prose'
        min_w, pref_w, standalone_w = CONTENT_W, CONTENT_W, CONTENT_W
        is_visual = False

    est_h = estimate_block_height(block, pref_w, paper, style, layout_style)
    return BlockProfile(
        index=index, kind=kind, role=role, span=span, align=align, group=group,
        break_before=break_before, min_w=min_w, pref_w=pref_w, standalone_w=standalone_w,
        est_h=est_h, is_visual=is_visual, multipage_table=multipage_table, content_bbox=bbox,
    )


def _aligned_x(region_x: float, region_w: float, item_w: float, align: str) -> float:
    slack = max(0.0, region_w - item_w)
    if align == 'center':
        return region_x + slack * 0.5
    if align == 'right':
        return region_x + slack
    return region_x


def _span_target(span: str, fallback: float) -> float:
    return {'third': 215.0, 'half': 334.0, 'two-thirds': 453.0, 'full': CONTENT_W}.get(span, fallback)


def _is_pairable_context(p: BlockProfile, block: dict) -> bool:
    if p.span != 'auto' or p.group or p.break_before or p.kind == 'heading':
        return False
    if p.kind == 'math':
        return p.min_w <= 360.0
    if p.kind == 'text':
        return p.role in ('given', 'calculation', 'aside') or len(block['text']) <= 260
    return False


def _stack_height(indices: list[int], blocks: list[dict], width: float, paper: dict, style: dict, layout_style: dict) -> float:
    return sum(estimate_block_height(blocks[idx], width, paper, style, layout_style) + 10.0 for idx in indices)


def _balance_contiguous(run: list[BlockProfile], blocks: list[dict], col_w: float, cols: int, paper: dict, style: dict, layout_style: dict) -> list[list[int]]:
    heights = [estimate_block_height(blocks[p.index], col_w, paper, style, layout_style) + 10.0 for p in run]
    n = len(run)
    if cols == 2:
        best_split = 1
        best_diff = float('inf')
        for mid in range(1, n):
            diff = abs(sum(heights[:mid]) - sum(heights[mid:]))
            if diff < best_diff:
                best_diff = diff
                best_split = mid
        return [[p.index for p in run[:best_split]], [p.index for p in run[best_split:]]]
    best_pair = (1, 2)
    best_span = float('inf')
    for a in range(1, n - 1):
        for b in range(a + 1, n):
            hs = (sum(heights[:a]), sum(heights[a:b]), sum(heights[b:]))
            span_h = max(hs) - min(hs) + 0.1 * max(hs)
            if span_h < best_span:
                best_span = span_h
                best_pair = (a, b)
    a, b = best_pair
    return [
        [p.index for p in run[:a]],
        [p.index for p in run[a:b]],
        [p.index for p in run[b:]],
    ]


_CAPTION_RE = re.compile(r'^\s*(?:ex|cth|example|contoh|proof|bukti|given|diketahui|ditanya|jawab|figure|fig\.?|table|tabel|graph|grafik)\b', re.I)


def _is_caption_lead_in(block: dict, next_block: dict | None) -> bool:
    if next_block is None or block.get('kind') != 'text':
        return False
    if next_block.get('kind') not in ('math', 'plot', 'table', 'tree', 'diagram'):
        return False
    txt = (block.get('text') or '').strip()
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    if not lines or len(lines) > 2 or len(txt) > 140:
        return False
    return txt.endswith(':') or bool(_CAPTION_RE.search(txt))


def _group_wants_divider(grp: list[BlockProfile], blocks: list[dict], mode: str) -> bool:
    if mode == 'compact':
        return True
    return any(bool((blocks[g.index].get('layout') or {}).get('divider', False)) for g in grp)


def _single_column_band(p: BlockProfile, blocks: list[dict], paper: dict, style: dict, layout_style: dict, classic_plot: bool = False, next_block: dict | None = None) -> Band:
    if classic_plot:
        w = CONTENT_W
        x = MARGIN_L
    elif p.span in ('third', 'half', 'two-thirds'):
        w = _span_target(p.span, p.standalone_w)
        x = _aligned_x(MARGIN_L, CONTENT_W, w, p.align)
    elif p.is_visual and p.span == 'auto':
        w = min(CONTENT_W, p.standalone_w)
        x = _aligned_x(MARGIN_L, CONTENT_W, w, p.align)
    else:
        w = CONTENT_W
        x = MARGIN_L
    est_h = estimate_block_height(blocks[p.index], w, paper, style, layout_style)
    keep_next = (p.kind == 'heading') or _is_caption_lead_in(blocks[p.index], next_block)
    return Band([Column(x, w, p.align, [p.index], est_h)], est_h, keep_with_next=keep_next)


def plan_bands(spec: dict, style: dict, layout_style: dict) -> list[Band]:
    """Plan reading-order bands and columns for a validated PageSpec."""
    blocks = spec['blocks']
    paper = spec['paper']
    mode = spec.get('layout', 'auto')
    gutter = GUTTER_COMPACT if mode == 'compact' else GUTTER_AUTO
    profiles = [analyze_block(i, b, paper, style, layout_style) for i, b in enumerate(blocks)]

    if mode == 'flow':
        return [_single_column_band(p, blocks, paper, style, layout_style, classic_plot=True, next_block=blocks[idx + 1] if idx + 1 < len(blocks) else None) for idx, p in enumerate(profiles)]

    bands: list[Band] = []
    i = 0
    n = len(profiles)

    while i < n:
        p = profiles[i]

        # 1. Explicit group
        if p.group:
            grp = [p]
            j = i + 1
            while j < n and profiles[j].group == p.group and not profiles[j].break_before:
                grp.append(profiles[j])
                j += 1
            if len(grp) >= 2 and not any(g.multipage_table for g in grp):
                visuals = [g for g in grp if g.is_visual]
                non_vis = [g for g in grp if not g.is_visual]
                if len(visuals) == 1 and non_vis:
                    vis = visuals[0]
                    vis_first = grp[0].index == vis.index
                    vis_w = _span_target(vis.span, vis.pref_w) if vis.span != 'auto' else vis.pref_w
                    other_min = max(180.0, max(g.min_w for g in non_vis))
                    vis_w = min(max(vis.min_w, vis_w), CONTENT_W - gutter - other_min)
                    other_w = CONTENT_W - gutter - vis_w
                    vis_col = Column(
                        MARGIN_L if vis_first else MARGIN_L + other_w + gutter,
                        vis_w, vis.align, [vis.index],
                        estimate_block_height(blocks[vis.index], vis_w, paper, style, layout_style),
                    )
                    other_col = Column(
                        MARGIN_L + vis_w + gutter if vis_first else MARGIN_L,
                        other_w, non_vis[0].align, [g.index for g in non_vis],
                        _stack_height([g.index for g in non_vis], blocks, other_w, paper, style, layout_style),
                    )
                    cols = [vis_col, other_col] if vis_first else [other_col, vis_col]
                    bands.append(Band(cols, max(c.est_h for c in cols), divider=_group_wants_divider(grp, blocks, mode)))
                else:
                    col_count = 3 if (mode == 'compact' and len(grp) >= 3 and all(g.min_w <= 218.0 for g in grp)) else 2
                    if len(grp) <= col_count:
                        raw_ws = [_span_target(g.span, g.pref_w) for g in grp]
                        avail = CONTENT_W - gutter * (len(grp) - 1)
                        tot = sum(raw_ws) or 1.0
                        ws = [avail * w / tot for w in raw_ws]
                        cx = MARGIN_L
                        cols = []
                        for g, cw in zip(grp, ws):
                            eh = estimate_block_height(blocks[g.index], cw, paper, style, layout_style)
                            cols.append(Column(cx, cw, g.align, [g.index], eh))
                            cx += cw + gutter
                        bands.append(Band(cols, max(c.est_h for c in cols), divider=_group_wants_divider(grp, blocks, mode)))
                    else:
                        cw = (CONTENT_W - gutter * (col_count - 1)) / col_count
                        slices = _balance_contiguous(grp, blocks, cw, col_count, paper, style, layout_style)
                        cx = MARGIN_L
                        cols = []
                        for sl in slices:
                            eh = _stack_height(sl, blocks, cw, paper, style, layout_style)
                            cols.append(Column(cx, cw, 'left', sl, eh))
                            cx += cw + gutter
                        bands.append(Band(cols, max(c.est_h for c in cols), divider=_group_wants_divider(grp, blocks, mode)))
                i = j
                continue

        # 2. Explicit narrow span
        if p.span in ('third', 'half', 'two-thirds'):
            row = [p]
            used = _span_target(p.span, p.pref_w)
            j = i + 1
            while j < n and profiles[j].span in ('third', 'half', 'two-thirds') and not profiles[j].break_before and not profiles[j].group:
                nw = _span_target(profiles[j].span, profiles[j].pref_w)
                if used + gutter + nw <= CONTENT_W + 4.0:
                    row.append(profiles[j])
                    used += gutter + nw
                    j += 1
                else:
                    break
            if len(row) >= 2:
                avail = CONTENT_W - gutter * (len(row) - 1)
                raw_ws = [_span_target(r.span, r.pref_w) for r in row]
                scale = min(1.0, avail / sum(raw_ws))
                cx = MARGIN_L
                cols = []
                for r, rw in zip(row, raw_ws):
                    cw = rw * scale
                    eh = estimate_block_height(blocks[r.index], cw, paper, style, layout_style)
                    cols.append(Column(cx, cw, r.align, [r.index], eh))
                    cx += cw + gutter
                bands.append(Band(cols, max(c.est_h for c in cols)))
                i = j
                continue

        # 3. Heading
        if p.kind == 'heading':
            bands.append(_single_column_band(p, blocks, paper, style, layout_style))
            i += 1
            continue

        # 4. Visual + adjacent context or adjacent visual
        if p.is_visual and not p.multipage_table and p.span != 'full':
            # 4a: Visual followed by 1..3 pairable context blocks
            if i + 1 < n and _is_pairable_context(profiles[i + 1], blocks[i + 1]) and p.min_w <= 360.0:
                vis_w = min(max(p.min_w, p.pref_w), CONTENT_W - gutter - 230.0)
                right_w = CONTENT_W - gutter - vis_w
                vis_h = estimate_block_height(blocks[p.index], vis_w, paper, style, layout_style)
                ctx_indices = []
                j = i + 1
                while j < n and len(ctx_indices) < 3 and _is_pairable_context(profiles[j], blocks[j]):
                    cand = ctx_indices + [j]
                    if _stack_height(cand, blocks, right_w, paper, style, layout_style) <= max(vis_h + 55.0, 240.0) or not ctx_indices:
                        ctx_indices = cand
                        j += 1
                    else:
                        break
                if ctx_indices:
                    right_h = _stack_height(ctx_indices, blocks, right_w, paper, style, layout_style)
                    cols = [
                        Column(MARGIN_L, vis_w, p.align, [p.index], vis_h),
                        Column(MARGIN_L + vis_w + gutter, right_w, 'left', ctx_indices, right_h),
                    ]
                    bands.append(Band(cols, max(vis_h, right_h)))
                    i = j
                    continue

            # 4b: Two adjacent compact visuals
            if i + 1 < n:
                q = profiles[i + 1]
                if q.is_visual and not q.multipage_table and q.span != 'full' and not q.break_before and not q.group:
                    if p.min_w + q.min_w + gutter <= CONTENT_W:
                        avail = CONTENT_W - gutter
                        w1 = avail * p.pref_w / max(1.0, p.pref_w + q.pref_w)
                        w1 = max(p.min_w, min(avail - q.min_w, w1))
                        w2 = avail - w1
                        h1 = estimate_block_height(blocks[p.index], w1, paper, style, layout_style)
                        h2 = estimate_block_height(blocks[q.index], w2, paper, style, layout_style)
                        cols = [
                            Column(MARGIN_L, w1, p.align, [p.index], h1),
                            Column(MARGIN_L + w1 + gutter, w2, q.align, [q.index], h2),
                        ]
                        bands.append(Band(cols, max(h1, h2)))
                        i += 2
                        continue

        # 4c: 1..3 pairable context blocks followed immediately by a compact visual
        if _is_pairable_context(p, blocks[i]) and p.role in ('given', 'calculation', 'aside', 'prose'):
            ctx_indices = [i]
            j = i + 1
            while j < n and len(ctx_indices) < 3 and _is_pairable_context(profiles[j], blocks[j]) and profiles[j].role in ('given', 'calculation', 'aside'):
                ctx_indices.append(j)
                j += 1
            if j < n:
                v = profiles[j]
                if v.is_visual and not v.multipage_table and v.span != 'full' and not v.break_before and not v.group and v.min_w <= 360.0:
                    vis_w = min(max(v.min_w, v.pref_w), CONTENT_W - gutter - 230.0)
                    left_w = CONTENT_W - gutter - vis_w
                    vis_h = estimate_block_height(blocks[v.index], vis_w, paper, style, layout_style)
                    left_h = _stack_height(ctx_indices, blocks, left_w, paper, style, layout_style)
                    if left_h <= max(vis_h + 55.0, 240.0):
                        cols = [
                            Column(MARGIN_L, left_w, 'left', ctx_indices, left_h),
                            Column(MARGIN_L + left_w + gutter, vis_w, v.align, [v.index], vis_h),
                        ]
                        bands.append(Band(cols, max(left_h, vis_h)))
                        i = j + 1
                        continue

        # 5. Multi-column calculation / given / narrow math run (never plain prose/aside runs)
        if p.role in ('calculation', 'given') and p.pref_w <= 340.0 and p.span == 'auto' and not p.group:
            run = [p]
            j = i + 1
            while j < n:
                nxt = profiles[j]
                if nxt.role in ('calculation', 'given') and nxt.pref_w <= 340.0 and nxt.span == 'auto' and not nxt.group and not nxt.break_before:
                    run.append(nxt)
                    j += 1
                else:
                    break
            if len(run) >= 2:
                col_count = 3 if (mode == 'compact' and len(run) >= 3 and all(item.pref_w <= 218.0 for item in run)) else 2
                cw = (CONTENT_W - gutter * (col_count - 1)) / col_count
                slices = _balance_contiguous(run, blocks, cw, col_count, paper, style, layout_style)
                cx = MARGIN_L
                cols = []
                for sl in slices:
                    eh = _stack_height(sl, blocks, cw, paper, style, layout_style)
                    cols.append(Column(cx, cw, 'left', sl, eh))
                    cx += cw + gutter
                bands.append(Band(cols, max(c.est_h for c in cols)))
                i = j
                continue

        # 6. Standalone block
        nxt_b = blocks[i + 1] if i + 1 < n else None
        bands.append(_single_column_band(p, blocks, paper, style, layout_style, next_block=nxt_b))
        i += 1

    # 7. Safety guard: demote oversized or multipage-table multi-column bands
    safe: list[Band] = []
    for band in bands:
        if len(band.columns) > 1:
            has_multipage = any(profiles[idx].multipage_table for c in band.columns for idx in c.block_indices)
            if has_multipage or max(c.est_h for c in band.columns) > 880.0:
                for c in band.columns:
                    for idx in c.block_indices:
                        safe.append(_single_column_band(profiles[idx], blocks, paper, style, layout_style, next_block=blocks[idx + 1] if idx + 1 < n else None))
                continue
        safe.append(band)
    return safe


def slot_for_profile(p: BlockProfile, col: Column, mode: str) -> LayoutSlot:
    """Construct a LayoutSlot for rendering a block inside `col`."""
    return LayoutSlot(
        block_index=p.index,
        x=col.x,
        width=col.width,
        align=p.align,
        role=p.role,
        span=p.span,
        plot_classic=(mode == 'flow' or p.span == 'full'),
        compact=(mode == 'compact' or col.width < 420.0),
        content_bbox=p.content_bbox,
    )
