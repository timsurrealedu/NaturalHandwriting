"""Pure-Python headless LaTeX box layout measurer compatible with Builder.equation()."""
from __future__ import annotations

from dataclasses import dataclass
import re

SYMBOL_MAP = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ε', 'varepsilon': 'ε',
    'zeta': 'ζ', 'eta': 'η', 'theta': 'θ', 'vartheta': 'θ', 'iota': 'i', 'kappa': 'κ',
    'lambda': 'λ', 'mu': 'μ', 'nu': 'ν', 'xi': 'ξ', 'pi': 'π', 'varpi': 'π',
    'rho': 'ρ', 'varrho': 'ρ', 'sigma': 'σ', 'varsigma': 'σ', 'tau': 'τ', 'upsilon': 'υ',
    'phi': 'φ', 'varphi': 'ϕ', 'chi': 'χ', 'psi': 'ψ', 'omega': 'ω',
    'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ', 'Xi': 'Ξ',
    'Pi': 'Π', 'Sigma': 'Σ', 'Upsilon': 'Υ', 'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω',
    'sum': '∑', 'prod': '∏', 'int': '∫', 'iint': '∬', 'iiint': '∭', 'oint': '∮',
    'infty': '∞', 'pm': '±', 'mp': '∓', 'times': '×', 'cdot': '·', 'div': '÷',
    'le': '≤', 'leq': '≤', 'ge': '≥', 'geq': '≥', 'ne': '≠', 'neq': '≠',
    'approx': '≈', 'equiv': '≡', 'propto': '∝', 'sim': '∼', 'simeq': '≃', 'cong': '≅',
    'll': '≪', 'gg': '≫', 'to': '→', 'rightarrow': '→', 'leftarrow': '←',
    'leftrightarrow': '↔', 'Rightarrow': '⇒', 'Leftarrow': '⇐', 'Leftrightarrow': '⇔',
    'mapsto': '↦', 'uparrow': '↑', 'downarrow': '↓', 'nearrow': '↗', 'searrow': '↘',
    'forall': '∀', 'exists': '∃', 'in': '∈', 'notin': '∉',
    'subset': '⊂', 'supset': '⊃', 'subseteq': '⊆', 'supseteq': '⊇',
    'cup': '∪', 'cap': '∩', 'emptyset': '∅', 'varnothing': '∅',
    'land': '∧', 'wedge': '∧', 'lor': '∨', 'vee': '∨', 'lnot': '¬', 'neg': '¬',
    'partial': '∂', 'nabla': '∇', 'angle': '∠', 'perp': '⊥', 'parallel': '∥',
    'triangle': '△', 'square': '□', 'therefore': '∴', 'because': '∵',
    'circ': '∘', 'bullet': '•', 'oplus': '⊕', 'otimes': '⊗',
    'langle': '⟨', 'rangle': '⟩', 'lceil': '⌈', 'rceil': '⌉', 'lfloor': '⌊', 'rfloor': '⌋',
    'ell': 'ℓ', 'dots': '…', 'ldots': '…', 'cdots': '⋯', 'vdots': '⋮',
    'prime': '′', 'degree': '°', 'checkmark': '✓', 'ast': '*',
    'lvert': '|', 'rvert': '|', 'lVert': '∥', 'rVert': '∥', 'mid': '|',
}

BLACKBOARD_MAP = {'R': 'ℝ', 'Z': 'ℤ', 'N': 'ℕ', 'Q': 'ℚ', 'C': 'ℂ'}
FUNC_NAMES = {'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'arcsin', 'arccos', 'arctan',
              'sinh', 'cosh', 'tanh', 'log', 'ln', 'exp', 'lim', 'max', 'min', 'sup', 'inf', 'det', 'gcd', 'mod'}
LIMIT_OPS = {'∑', '∏', 'lim', 'max', 'min', 'sup', 'inf'}
INTEGRAL_OPS = {'∫', '∬', '∭', '∮'}
BINARY_OPS = set('+-=<>≤≥≠≈≡∼≃≅∝×÷·±∓→←↔⇒⇐⇔↦∈∉⊂⊃⊆⊇∪∩∧∨⊕⊗')


@dataclass
class _Box:
    w: float
    asc: float
    desc: float
    tokens: list[dict]


def _char_advance(ch: str, size: float) -> float:
    if ch == ',':
        return size * 0.28
    if ch in "iljt1I.!|':;′":
        return size * 0.34
    if ch in '⇒⇔←→↔':
        return size * 0.78
    if ch in 'Δ∇Ω':
        return size * 0.68
    if ch in 'μ':
        return size * 0.60
    if ch in 'mwMW∑∏ℝℤℕℚℂ':
        return size * 0.72
    if ch in '∫∬∭∮':
        return size * 0.48
    if ch in 'x':
        return size * 0.56
    if ch.isupper() or ch in '+-=<>≤≥≠≈≡×÷±':
        return size * 0.58
    if ch.isdigit():
        return size * 0.54
    return size * 0.52


def _text_advance(txt: str, size: float) -> float:
    return sum(_char_advance(c, size) for c in txt) if txt else 0.0


def _tokenize_latex(src: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c == '\\':
            if i + 1 < n and not src[i + 1].isalpha():
                tokens.append(src[i:i + 2])
                i += 2
            else:
                j = i + 1
                while j < n and src[j].isalpha():
                    j += 1
                tokens.append(src[i:j])
                i = j
        elif c.isdigit():
            j = i
            while j < n and (src[j].isdigit() or (src[j] == '.' and j + 1 < n and src[j + 1].isdigit())):
                j += 1
            tokens.append(src[i:j])
            i = j
        else:
            tokens.append(c)
            i += 1
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> str | None:
        idx = self.pos + offset
        return self.tokens[idx] if 0 <= idx < len(self.tokens) else None

    def pop(self) -> str | None:
        tok = self.peek()
        if tok is not None:
            self.pos += 1
        return tok

    def parse_group_or_atom(self):
        tok = self.peek()
        if tok is None:
            return ('seq', [])
        if tok == '{':
            self.pop()
            items = self._parse_until({'}'})
            if self.peek() == '}':
                self.pop()
            return ('seq', items)
        return self._parse_atom()

    def _parse_until(self, stops: set[str]):
        items = []
        while self.peek() is not None and self.peek() not in stops:
            items.append(self._parse_scripted())
        return items

    def _parse_scripted(self):
        base = self._parse_atom()
        sub = None
        sup = None
        while self.peek() in ('_', '^'):
            op = self.pop()
            arg = self.parse_group_or_atom()
            if op == '_':
                sub = arg
            else:
                sup = arg
        if sub is not None or sup is not None:
            return ('script', base, sub, sup)
        return base

    def _parse_atom(self):
        tok = self.pop()
        if tok is None:
            return ('text', '')
        if tok == '{':
            items = self._parse_until({'}'})
            if self.peek() == '}':
                self.pop()
            return ('seq', items)
        if tok in ('\\frac', '\\dfrac', '\\tfrac'):
            num = self.parse_group_or_atom()
            den = self.parse_group_or_atom()
            return ('frac', num, den, tok == '\\tfrac')
        if tok == '\\binom':
            num = self.parse_group_or_atom()
            den = self.parse_group_or_atom()
            return ('binom', num, den)
        if tok == '\\sqrt':
            idx = None
            if self.peek() == '[':
                self.pop()
                idx_items = self._parse_until({']'})
                if self.peek() == ']':
                    self.pop()
                idx = ('seq', idx_items)
            rad = self.parse_group_or_atom()
            return ('sqrt', rad, idx)
        if tok in ('\\bar', '\\overline', '\\underline', '\\hat', '\\vec', '\\tilde'):
            inner = self.parse_group_or_atom()
            return ('accent', tok[1:], inner)
        if tok in ('\\text', '\\mathrm', '\\mathbf', '\\operatorname'):
            arg = self.parse_group_or_atom()
            return ('textnode', self._flatten_text(arg))
        if tok == '\\mathbb':
            arg = self.parse_group_or_atom()
            ch = self._flatten_text(arg).strip()
            return ('sym', BLACKBOARD_MAP.get(ch, ch))
        if tok == '\\left':
            ldelim = self._read_delim()
            inner = self._parse_until({'\\right'})
            rdelim = '.'
            if self.peek() == '\\right':
                self.pop()
                rdelim = self._read_delim()
            return ('delim', ldelim, ('seq', inner), rdelim)
        if tok == '\\begin':
            env = self._flatten_text(self.parse_group_or_atom()).strip()
            rows = []
            cur_row = []
            cur_cell = []
            while self.peek() is not None:
                nxt = self.peek()
                if nxt == '\\end':
                    self.pop()
                    self.parse_group_or_atom()
                    break
                if nxt == '\\\\':
                    self.pop()
                    cur_row.append(('seq', cur_cell))
                    rows.append(cur_row)
                    cur_row = []
                    cur_cell = []
                elif nxt == '&':
                    self.pop()
                    cur_row.append(('seq', cur_cell))
                    cur_cell = []
                else:
                    cur_cell.append(self._parse_scripted())
            if cur_cell or cur_row:
                cur_row.append(('seq', cur_cell))
                rows.append(cur_row)
            return ('env', env, rows)
        if tok == '\\\\':
            return ('newline',)
        if tok in ('\\,', '\\;', '\\:', '\\ ', '\\quad', '\\qquad'):
            return ('space', 0.45 if 'quad' in tok else 0.18)
        if tok == '\\!':
            return ('space', -0.10)
        if tok in ('\\{', '\\}', '\\|', '\\%', '\\$', '\\_'):
            return ('sym', '∥' if tok == '\\|' else tok[1:])
        if tok.startswith('\\'):
            name = tok[1:]
            if name in FUNC_NAMES:
                return ('func', name)
            if name in SYMBOL_MAP:
                return ('sym', SYMBOL_MAP[name])
            return ('textnode', name)
        return ('sym', tok)

    def _read_delim(self) -> str:
        tok = self.pop() or '.'
        if tok in ('\\{', '\\}'):
            return tok[1]
        if tok in ('\\|', '\\lVert', '\\rVert'):
            return '∥'
        if tok in ('\\langle', '\\rangle', '\\lceil', '\\rceil', '\\lfloor', '\\rfloor', '\\lvert', '\\rvert'):
            return SYMBOL_MAP[tok[1:]]
        return tok

    def _flatten_text(self, node) -> str:
        kind = node[0]
        if kind in ('sym', 'func', 'textnode', 'text'):
            return node[1]
        if kind == 'seq':
            return ''.join(self._flatten_text(c) for c in node[1])
        return ''

    def parse_document(self):
        rows = []
        cur_row = []
        cur_cell = []
        has_rows = False
        while self.peek() is not None:
            nxt = self.peek()
            if nxt == '\\\\':
                self.pop()
                has_rows = True
                cur_row.append(('seq', cur_cell))
                rows.append(cur_row)
                cur_row = []
                cur_cell = []
            elif nxt == '&':
                self.pop()
                has_rows = True
                cur_row.append(('seq', cur_cell))
                cur_cell = []
            else:
                cur_cell.append(self._parse_scripted())
        if has_rows:
            if cur_cell or cur_row:
                cur_row.append(('seq', cur_cell))
                rows.append(cur_row)
            return ('env', 'aligned', rows)
        return ('seq', cur_cell)


def _shift_box(box: _Box, dx: float, dy: float) -> list[dict]:
    out = []
    for tok in box.tokens:
        out.append({**tok, 'x': tok['x'] + dx, 'y': tok['y'] + dy})
    return out


def _node_edge_text(node, side: str = 'left') -> str:
    kind = node[0]
    if kind in ('sym', 'func', 'textnode', 'text'):
        txt = node[1]
        if not txt:
            return ''
        return txt[0] if side == 'left' else txt[-1]
    if kind == 'delim':
        ld, inner, rd = node[1], node[2], node[3]
        if side == 'left':
            return ld if ld != '.' else _node_edge_text(inner, 'left')
        return rd if rd != '.' else _node_edge_text(inner, 'right')
    if kind == 'script':
        _, base_n, sub_n, sup_n = node
        if side == 'left':
            return _node_edge_text(base_n, 'left')
        tail = sub_n if sub_n is not None else sup_n
        return _node_edge_text(tail, 'right') if tail is not None else _node_edge_text(base_n, 'right')
    if kind == 'seq':
        items = node[1]
        if not items:
            return ''
        return _node_edge_text(items[0] if side == 'left' else items[-1], side)
    return ''


def _layout_node(node, size: float) -> _Box:
    kind = node[0]
    if kind == 'space':
        return _Box(max(0.0, node[1] * size), size * 0.72, size * 0.20, [])
    if kind in ('sym', 'func', 'textnode', 'text'):
        txt = node[1]
        if not txt:
            return _Box(0.0, size * 0.72, size * 0.20, [])
        w = max(size * 0.28, _text_advance(txt, size))
        is_big = txt in ('∫', '∬', '∭', '∮', '∑', '∏')
        asc = size * (0.98 if is_big else 0.76)
        desc = size * (0.42 if is_big else 0.24)
        h = asc + desc
        pad = size * 0.14 if txt in BINARY_OPS else 0.0
        tok = {'text': txt, 'x': pad, 'y': -asc, 'width': w, 'height': h, 'rule': False}
        return _Box(w + 2.0 * pad, asc, desc, [tok])

    if kind == 'seq':
        raw_nodes = node[1]
        merged = []
        idx_n = 0
        while idx_n < len(raw_nodes):
            cur = raw_nodes[idx_n]
            if (
                idx_n + 1 < len(raw_nodes)
                and cur[0] == 'sym' and cur[1] == 'd'
                and raw_nodes[idx_n + 1][0] == 'sym' and raw_nodes[idx_n + 1][1] in ('x', 'y', 't', 'u', 'v', 's', 'r', 'z')
                and (idx_n == 0 or raw_nodes[idx_n - 1][0] in ('space', 'frac', 'script') or (raw_nodes[idx_n - 1][0] == 'sym' and raw_nodes[idx_n - 1][1] in BINARY_OPS))
            ):
                merged.append(('textnode', 'd' + raw_nodes[idx_n + 1][1]))
                idx_n += 2
            else:
                merged.append(cur)
                idx_n += 1
        children = [_layout_node(c, size) for c in merged]
        if not children:
            return _Box(0.0, size * 0.72, size * 0.20, [])
        cx = 0.0
        max_asc = size * 0.72
        max_desc = size * 0.20
        tokens: list[dict] = []
        gap = size * 0.06
        for idx, b in enumerate(children):
            tokens.extend(_shift_box(b, cx, 0.0))
            if idx < len(children) - 1 and b.w > 0:
                left_ch = _node_edge_text(merged[idx], 'right')
                right_ch = _node_edge_text(merged[idx + 1], 'left')
                if right_ch == '[' and left_ch and left_ch not in '([{' and left_ch not in BINARY_OPS:
                    pair_gap = size * 0.22
                elif right_ch in '({' and left_ch and left_ch not in '([{' and left_ch not in BINARY_OPS:
                    pair_gap = size * 0.16
                elif left_ch == '[' or right_ch == ']':
                    pair_gap = size * 0.22
                elif left_ch in '({' or right_ch in ')}':
                    pair_gap = size * 0.12
                else:
                    pair_gap = gap
                cx += b.w + pair_gap
            else:
                cx += b.w
            max_asc = max(max_asc, b.asc)
            max_desc = max(max_desc, b.desc)
        return _Box(cx, max_asc, max_desc, tokens)

    if kind == 'frac':
        _, num_n, den_n, is_tiny = node
        sub_sz = max(11.0, size * (0.72 if is_tiny else 0.82))
        num_b = _layout_node(num_n, sub_sz)
        den_b = _layout_node(den_n, sub_sz)
        inner_w = max(num_b.w, den_b.w, size * 0.7) + size * 0.28
        mid_y = -size * 0.30
        gap = size * 0.14
        num_dy = mid_y - gap - num_b.desc
        den_dy = mid_y + gap + den_b.asc
        tokens = []
        tokens.extend(_shift_box(num_b, (inner_w - num_b.w) * 0.5, num_dy))
        tokens.append({'text': '', 'x': 0.0, 'y': mid_y - 0.75, 'width': inner_w, 'height': 1.5, 'rule': True})
        tokens.extend(_shift_box(den_b, (inner_w - den_b.w) * 0.5, den_dy))
        asc = max(size * 0.76, -(num_dy - num_b.asc))
        desc = max(size * 0.24, den_dy + den_b.desc)
        return _Box(inner_w, asc, desc, tokens)

    if kind == 'binom':
        _, num_n, den_n = node
        sub_sz = max(11.0, size * 0.82)
        num_b = _layout_node(num_n, sub_sz)
        den_b = _layout_node(den_n, sub_sz)
        inner_w = max(num_b.w, den_b.w, size * 0.7) + size * 0.20
        mid_y = -size * 0.30
        gap = size * 0.12
        num_dy = mid_y - gap - num_b.desc
        den_dy = mid_y + gap + den_b.asc
        inner_asc = max(size * 0.76, -(num_dy - num_b.asc))
        inner_desc = max(size * 0.24, den_dy + den_b.desc)
        total_h = inner_asc + inner_desc
        dw = max(size * 0.34, total_h * 0.22)
        tokens = [{'text': '(', 'x': 0.0, 'y': -inner_asc, 'width': dw, 'height': total_h, 'rule': False}]
        tokens.extend(_shift_box(num_b, dw + (inner_w - num_b.w) * 0.5, num_dy))
        tokens.extend(_shift_box(den_b, dw + (inner_w - den_b.w) * 0.5, den_dy))
        tokens.append({'text': ')', 'x': dw + inner_w, 'y': -inner_asc, 'width': dw, 'height': total_h, 'rule': False})
        return _Box(2 * dw + inner_w, inner_asc, inner_desc, tokens)

    if kind == 'sqrt':
        _, rad_n, idx_n = node
        rad_b = _layout_node(rad_n, size)
        pad_top = size * 0.22
        rad_h = rad_b.asc + rad_b.desc + pad_top
        sw = max(14.0, rad_h * 0.45)
        idx_w = 0.0
        tokens: list[dict] = []
        if idx_n is not None:
            idx_b = _layout_node(idx_n, max(10.0, size * 0.55))
            idx_w = idx_b.w + 2.0
            tokens.extend(_shift_box(idx_b, 0.0, -rad_b.asc * 0.55))
        sx = idx_w
        sy = -(rad_b.asc + pad_top)
        tokens.append({'text': '√', 'x': sx, 'y': sy, 'width': sw, 'height': rad_h, 'rule': False})
        rx = sx + sw * 0.72
        rw = rad_b.w + size * 0.22
        tokens.append({'text': '', 'x': rx, 'y': sy + max(1.0, rad_h * 0.08), 'width': rw, 'height': 1.5, 'rule': True})
        tokens.extend(_shift_box(rad_b, rx + size * 0.08, 0.0))
        return _Box(rx + rw, rad_b.asc + pad_top, rad_b.desc, tokens)

    if kind == 'accent':
        _, acc, inner_n = node
        inner_b = _layout_node(inner_n, size)
        w = max(inner_b.w, size * 0.45)
        dx = (w - inner_b.w) * 0.5
        tokens = _shift_box(inner_b, dx, 0.0)
        if acc in ('bar', 'overline'):
            is_xheight = (inner_n[0] in ('sym', 'textnode') and len(inner_n[1]) == 1 and inner_n[1] in 'aceimnorsuvwxz')
            bar_asc = (size * 0.50) if (acc == 'bar' and is_xheight) else inner_b.asc
            by = -(bar_asc + size * 0.10)
            tokens.append({'text': '', 'x': 0.0, 'y': by, 'width': w, 'height': 1.5, 'rule': True})
            return _Box(w, max(inner_b.asc, bar_asc + size * 0.16), inner_b.desc, tokens)
        if acc == 'underline':
            by = inner_b.desc + size * 0.08
            tokens.append({'text': '', 'x': 0.0, 'y': by, 'width': w, 'height': 1.5, 'rule': True})
            return _Box(w, inner_b.asc, inner_b.desc + size * 0.16, tokens)
        mark = '^' if acc == 'hat' else ('~' if acc == 'tilde' else '→')
        mh = size * (0.34 if acc == 'tilde' else 0.42)
        tokens.append({'text': mark, 'x': (w - size * 0.45) * 0.5, 'y': -(inner_b.asc + mh * 0.78), 'width': size * 0.45, 'height': mh, 'rule': False})
        return _Box(w, inner_b.asc + mh * 0.82, inner_b.desc, tokens)

    if kind == 'script':
        _, base_n, sub_n, sup_n = node
        base_b = _layout_node(base_n, size)
        sub_sz = max(10.5, size * 0.64)
        sub_b = _layout_node(sub_n, sub_sz) if sub_n is not None else None
        sup_b = _layout_node(sup_n, sub_sz) if sup_n is not None else None
        base_txt = base_n[1] if base_n[0] in ('sym', 'func') else ''
        if base_txt in LIMIT_OPS:
            total_w = max(base_b.w, sub_b.w if sub_b else 0.0, sup_b.w if sup_b else 0.0)
            tokens = _shift_box(base_b, (total_w - base_b.w) * 0.5, 0.0)
            asc, desc = base_b.asc, base_b.desc
            if sup_b is not None:
                sup_dy = -(base_b.asc + size * 0.10 + sup_b.desc)
                tokens.extend(_shift_box(sup_b, (total_w - sup_b.w) * 0.5, sup_dy))
                asc = max(asc, -(sup_dy - sup_b.asc))
            if sub_b is not None:
                sub_dy = base_b.desc + size * 0.10 + sub_b.asc
                tokens.extend(_shift_box(sub_b, (total_w - sub_b.w) * 0.5, sub_dy))
                desc = max(desc, sub_dy + sub_b.desc)
            return _Box(total_w, asc, desc, tokens)
        tokens = list(base_b.tokens)
        is_int = base_txt in INTEGRAL_OPS
        sx = base_b.w + size * 0.04
        max_sw = 0.0
        asc, desc = base_b.asc, base_b.desc
        if sup_b is not None:
            sup_dy = -(base_b.asc * (0.72 if is_int else 0.52) + sup_b.desc * 0.35)
            tokens.extend(_shift_box(sup_b, sx, sup_dy))
            asc = max(asc, -(sup_dy - sup_b.asc))
            max_sw = max(max_sw, sup_b.w)
        if sub_b is not None:
            sub_dy = base_b.desc * (0.72 if is_int else 0.45) + sub_b.asc * 0.45
            tokens.extend(_shift_box(sub_b, sx, sub_dy))
            desc = max(desc, sub_dy + sub_b.desc)
            max_sw = max(max_sw, sub_b.w)
        return _Box(sx + max_sw, asc, desc, tokens)

    if kind == 'delim':
        _, ldelim, inner_n, rdelim = node
        inner_b = _layout_node(inner_n, size)
        total_h = max(size, inner_b.asc + inner_b.desc)
        cx = 0.0
        tokens: list[dict] = []
        if ldelim != '.':
            dw = max(size * 0.30, total_h * 0.20)
            tokens.append({'text': ldelim, 'x': cx, 'y': -inner_b.asc, 'width': dw, 'height': total_h, 'rule': False})
            cx += dw + (size * 0.20 if ldelim == '[' else size * 0.11)
        tokens.extend(_shift_box(inner_b, cx, 0.0))
        cx += inner_b.w
        if rdelim != '.':
            cx += (size * 0.20 if rdelim == ']' else size * 0.11)
            dw = max(size * 0.30, total_h * 0.20)
            tokens.append({'text': rdelim, 'x': cx, 'y': -inner_b.asc, 'width': dw, 'height': total_h, 'rule': False})
            cx += dw
        return _Box(cx, inner_b.asc, inner_b.desc, tokens)

    if kind == 'env':
        _, env, rows = node
        if not rows:
            return _Box(0.0, size * 0.72, size * 0.20, [])
        grid = [[_layout_node(cell, size) for cell in row] for row in rows]
        ncols = max(len(r) for r in grid)
        col_ws = [max((r[c].w if c < len(r) else 0.0) for r in grid) for c in range(ncols)]
        col_gap = size * 0.65
        row_gap = size * 0.36
        row_heights = [(max(c.asc for c in r), max(c.desc for c in r)) for r in grid]
        total_inner_h = sum(a + d for a, d in row_heights) + row_gap * max(0, len(grid) - 1)
        inner_w = sum(col_ws) + col_gap * max(0, ncols - 1)
        top_y = -total_inner_h * 0.5 - size * 0.26
        cur_y = top_y
        tokens: list[dict] = []
        centered = env in ('pmatrix', 'bmatrix', 'vmatrix', 'Bmatrix', 'matrix')
        for r, (r_asc, r_desc) in zip(grid, row_heights):
            bl_y = cur_y + r_asc
            cx = 0.0
            for c_idx in range(ncols):
                if c_idx < len(r):
                    b = r[c_idx]
                    ox = cx + (col_ws[c_idx] - b.w) * 0.5 if centered else cx
                    tokens.extend(_shift_box(b, ox, bl_y))
                cx += col_ws[c_idx] + col_gap
            cur_y += r_asc + r_desc + row_gap
        asc = max(size * 0.72, -top_y)
        desc = max(size * 0.20, (top_y + total_inner_h))
        ldelim, rdelim = {
            'pmatrix': ('(', ')'),
            'bmatrix': ('[', ']'),
            'vmatrix': ('|', '|'),
            'Bmatrix': ('{', '}'),
            'cases': ('{', '.'),
        }.get(env, ('.', '.'))
        if ldelim == '.' and rdelim == '.':
            return _Box(inner_w, asc, desc, tokens)
        dw = max(size * 0.34, total_inner_h * 0.18)
        out_tokens = []
        cx = 0.0
        if ldelim != '.':
            out_tokens.append({'text': ldelim, 'x': 0.0, 'y': top_y, 'width': dw, 'height': total_inner_h, 'rule': False})
            cx = dw + size * 0.08
        for t in tokens:
            out_tokens.append({**t, 'x': t['x'] + cx})
        cx += inner_w
        if rdelim != '.':
            cx += size * 0.08
            out_tokens.append({'text': rdelim, 'x': cx, 'y': top_y, 'width': dw, 'height': total_inner_h, 'rule': False})
            cx += dw
        return _Box(cx, asc, desc, out_tokens)

    return _Box(0.0, size * 0.72, size * 0.20, [])


def measure_latex(latex: str, base_size: float = 24.0) -> dict:
    """Measure a LaTeX expression into schema-compatible tokens, width, and height."""
    src = (latex or '').strip()
    if src.startswith('$') and src.endswith('$') and len(src) >= 2:
        src = src.strip('$').strip()
    tokens_raw = _tokenize_latex(src)
    ast = _Parser(tokens_raw).parse_document()
    box = _layout_node(ast, base_size)
    if not box.tokens:
        w = max(16.0, base_size * 0.6)
        h = max(16.0, base_size)
        return {'tokens': [{'text': src[:20] or '?', 'x': 0.0, 'y': 0.0, 'width': w, 'height': h, 'rule': False}], 'width': w, 'height': h}
    minx = min(0.0, min(t['x'] for t in box.tokens))
    miny = min(-box.asc, min(t['y'] for t in box.tokens))
    maxx = max(box.w, max(t['x'] + t['width'] for t in box.tokens))
    maxy = max(box.desc, max(t['y'] + t['height'] for t in box.tokens))
    norm_tokens = [
        {
            'text': t['text'],
            'x': round(t['x'] - minx, 3),
            'y': round(t['y'] - miny, 3),
            'width': round(max(0.8, t['width']), 3),
            'height': round(max(1.0, t['height']), 3),
            'rule': bool(t.get('rule', False)),
        }
        for t in box.tokens
    ]
    w = round(max(1.0, maxx - minx, max(t['x'] + t['width'] for t in norm_tokens)), 3)
    h = round(max(1.0, maxy - miny, max(t['y'] + t['height'] for t in norm_tokens)), 3)
    return {'tokens': norm_tokens, 'width': w, 'height': h}
