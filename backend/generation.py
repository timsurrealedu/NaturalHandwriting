"""Semantic page layout followed by personalized, seeded stroke synthesis."""
import hashlib
from collections import deque
import copy
import math
import os
import random
import re
import statistics
import threading
import time
import textwrap
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import marks
from .layout import (
    LayoutSlot,
    analyze_block,
    block_item_number,
    diagram_bbox,
    extract_item_number,
    is_multiline_math,
    normalize_pseudocode_indentation,
    plan_bands,
    slot_for_profile,
    split_numbered_indent,
    table_column_widths,
    table_natural_width,
    tree_natural_size,
    word_visual_units,
    wrap_words_for_width,
)
from .neural import CHARS, EngineUnavailable, NeuralPen
from .ocr_verifier import _cluster_min_dist2, _clusters_touch, _weighted_desc_xs, is_all_caps_word
from .personal_pen import PersonalStrokePen, has_personal_checkpoint, personal_checkpoint_path
from .plots import plot_segments
from .references import DEFAULT_DYNAMICS, DEFAULT_LAYOUT_STYLE, image_lines
from .schema import InvalidInput, page_spec


def _cluster_stem_x_at_y(cl, positions, y_target, tol, core_h):
    """Return mean x of a cluster's body strokes near y_target (interpolating segments), or None."""
    xs = []
    body_miny = cl['body_miny'] if 'body_miny' in cl else cl['miny']
    near_top = y_target <= body_miny + 0.25 * core_h
    for idx_s in cl['indices']:
        st = positions[idx_s]
        sys_ = [p[1] for p in st]
        if max(sys_) - min(sys_) < 0.32 * core_h:
            continue
        for px, py in st:
            if abs(py - y_target) <= tol or (near_top and py <= body_miny + 0.30 * core_h):
                xs.append(px)
        for (ax, ay), (bx, by) in zip(st, st[1:]):
            lo_y, hi_y = (ay, by) if ay <= by else (by, ay)
            if lo_y <= y_target <= hi_y and abs(by - ay) > 1e-6:
                t = (y_target - ay) / (by - ay)
                xs.append(ax + t * (bx - ax))
    return statistics.mean(xs) if xs else None


def _select_bar_host(m, clusters, positions, core_h):
    """Select the host cluster for a horizontal bar stroke without stealing t/f bars onto preceding letters.

    Returns (host_cluster, match_kind, ref_x) where match_kind is 'spine', 'cross', or 'fallback'.
    """
    ymid_m = 0.5 * (m['miny'] + m['maxy'])

    # Tier 1: Genuine right-extending left-spine bar (E, F, L)
    spine_matches = []
    for cl in clusters:
        c_miny = cl['body_miny'] if 'body_miny' in cl else cl['miny']
        c_maxy = cl['body_maxy'] if 'body_maxy' in cl else cl['maxy']
        body_h = c_maxy - c_miny
        if body_h < 0.62 * core_h:
            continue
        if not (c_miny - 0.32 * core_h <= ymid_m <= c_maxy + 0.20 * core_h):
            continue
        if cl['w'] < 0.45 * core_h:
            spine_x = cl['minx']
        else:
            tall_sts = [
                positions[idx_s] for idx_s in cl['indices']
                if max(p[1] for p in positions[idx_s]) - min(p[1] for p in positions[idx_s]) >= 0.32 * core_h
            ]
            if tall_sts:
                left_st = min(tall_sts, key=lambda st: min(p[0] for p in st))
                st_minx = min(p[0] for p in left_st)
                left_pts = [p[0] for p in left_st if p[0] <= st_minx + 0.18 * core_h]
                spine_x = statistics.mean(left_pts) if left_pts else st_minx
            else:
                spine_x = cl['minx']
        if abs(m['minx'] - spine_x) <= 0.16 * core_h and (m['maxx'] - spine_x) >= 0.78 * max(m['w'], 1e-6):
            spine_matches.append((abs(m['minx'] - spine_x), cl, spine_x))
    if spine_matches:
        _, best_cl, sp_x = min(spine_matches, key=lambda t: t[0])
        return best_cl, 'spine', sp_x

    # Tier 2: True stem-crossing bar (t, f, T, A, I)
    cross_matches = []
    for cl in clusters:
        sx = _cluster_stem_x_at_y(cl, positions, ymid_m, 0.28 * core_h, core_h)
        if sx is None:
            continue
        if m['minx'] - 0.06 * core_h <= sx <= m['maxx'] + 0.06 * core_h:
            strict_straddle = (m['minx'] < sx - 0.02 * core_h) and (m['maxx'] > sx + 0.02 * core_h)
            c_miny = cl['body_miny'] if 'body_miny' in cl else cl['miny']
            c_maxy = cl['body_maxy'] if 'body_maxy' in cl else cl['maxy']
            is_tall = (c_maxy - c_miny) >= 0.58 * core_h
            score = abs(sx - m['xmid']) - (0.20 * core_h if strict_straddle else 0.0) - (0.16 * core_h if is_tall else 0.0)
            cross_matches.append((score, cl, sx))
    if cross_matches:
        _, best_cl, sx = min(cross_matches, key=lambda t: t[0])
        return best_cl, 'cross', sx

    # Tier 3: Drifted bar fallback
    med_bot = statistics.median(cl['body_maxy'] if 'body_maxy' in cl else cl['maxy'] for cl in clusters)
    if ymid_m < med_bot - 0.35 * core_h:
        cands = [
            cl for cl in clusters
            if ((cl['body_maxy'] if 'body_maxy' in cl else cl['maxy']) - (cl['body_miny'] if 'body_miny' in cl else cl['miny'])) >= 0.55 * core_h
        ] or clusters
    else:
        cands = clusters
    best_cl = min(cands, key=lambda cl: abs(0.5 * (cl['minx'] + cl['maxx']) - m['xmid']))
    return best_cl, 'fallback', None


_TWO_CHAR_OPS = {
    '==': ('=', '='),
    '<=': ('≤',),
    '>=': ('≥',),
    '!=': ('≠',),
    '->': ('→',),
    '<-': ('←',),
}


def split_word_punct_pieces(word, has_sym):
    """Peel outer punctuation and split 2-char operators, internal delimiters, and non-CHARS symbols."""
    lead_set = '"\'(['
    trail_set = ',.!?:;"\')]'
    lead = []
    s = word
    while len(s) > 1 and s[0] in lead_set and has_sym(s[0]):
        lead.append(s[0])
        s = s[1:]
    trail = []
    while len(s) > 1 and (
        (s[-1] in trail_set and has_sym(s[-1]))
        or (s[-1] == '-' and s[-2].isalnum() and has_sym('-'))
    ):
        trail.append(s[-1])
        s = s[:-1]
    trail.reverse()
    if not s:
        return [], [word], []

    delim_set = '-()[]:;/+=<>'
    has_two_char = any(op in s for op in _TWO_CHAR_OPS)
    has_non_chars_sym = any(ch not in CHARS and has_sym(ch) for ch in s)
    needs_split = (
        has_two_char
        or has_non_chars_sym
        or ("'" in s and has_sym("'") and re.search(r"[A-Za-z0-9]'[A-Za-z0-9]", s))
        or (',' in s and has_sym(',') and re.search(r'\S,\S', s))
        or any(ch in s[1:-1] and has_sym(ch) for ch in delim_set)
    )
    if not needs_split:
        return lead, [s], trail

    pieces = []
    cur = ''
    ci = 0
    n = len(s)
    while ci < n:
        if ci + 1 < n:
            pair = s[ci:ci + 2]
            mapped = _TWO_CHAR_OPS.get(pair)
            if mapped and all(has_sym(m) for m in mapped):
                if cur:
                    pieces.append(cur)
                    cur = ''
                pieces.extend(mapped)
                ci += 2
                continue
        ch = s[ci]
        is_mid = (0 < ci < n - 1)
        is_int_apos = (is_mid and ch == "'" and has_sym("'") and s[ci - 1].isalnum() and s[ci + 1].isalnum())
        is_int_comma = (is_mid and ch == ',' and has_sym(',') and not s[ci - 1].isspace() and not s[ci + 1].isspace())
        is_int_delim = (is_mid and ch in delim_set and has_sym(ch) and not s[ci - 1].isspace() and not s[ci + 1].isspace())
        is_ext_sym = (ch not in CHARS and has_sym(ch))
        if is_int_apos or is_int_comma or is_int_delim or is_ext_sym:
            if cur:
                pieces.append(cur)
                cur = ''
            pieces.append(ch)
        else:
            cur += ch
        ci += 1
    if cur:
        pieces.append(cur)
    return lead, pieces, trail


def _collect_spec_texts(spec):
    """Yield (block_index_1based, field_label, text) for every non-math text field in a PageSpec."""
    for idx, blk in enumerate(spec.get('blocks') or [], 1):
        kind = blk.get('kind')
        if kind in ('text', 'heading'):
            yield idx, kind, blk.get('text', '')
        elif kind == 'table':
            for ci, cell in enumerate(blk.get('headers') or []):
                if cell:
                    yield idx, f'table.headers[{ci}]', str(cell)
            for ri, row in enumerate(blk.get('rows') or []):
                for ci, cell in enumerate(row or []):
                    if cell:
                        yield idx, f'table.rows[{ri}][{ci}]', str(cell)
            for ci, cell in enumerate(blk.get('footer') or []):
                if cell:
                    yield idx, f'table.footer[{ci}]', str(cell)
        elif kind == 'tree':
            def _walk_tree(node, path):
                if node.get('label'):
                    yield idx, path, str(node['label'])
                for ci, ch in enumerate(node.get('children') or []):
                    yield from _walk_tree(ch, f'{path}.children[{ci}]')
            if blk.get('root'):
                yield from _walk_tree(blk['root'], 'tree.root')
        elif kind == 'diagram':
            for ei, el in enumerate(blk.get('elements') or []):
                if el.get('label'):
                    yield idx, f'diagram.elements[{ei}].label', str(el['label'])
        elif kind == 'plot':
            for fk in ('xLabel', 'yLabel'):
                if blk.get(fk):
                    yield idx, f'plot.{fk}', str(blk[fk])
            for lk in ('points', 'vlines', 'hlines', 'expressions'):
                for li, entry in enumerate(blk.get(lk) or []):
                    if isinstance(entry, dict) and entry.get('label'):
                        yield idx, f'plot.{lk}[{li}].label', str(entry['label'])


def validate_spec_for_render(spec, store=None, profile=None):
    """Fast (<1s, no torch) pre-flight check for unsupported chars, '_' pad tokens, and broken inline LaTeX."""
    from .math_layout import measure_latex

    rng = random.Random(0)
    def has_sym(ch):
        if ch == '.':
            return True
        if store is not None and profile is not None and profile.get('references'):
            try:
                if marks.personal_paths(store, profile, ch, rng) is not None:
                    return True
            except Exception:
                pass
        return ch not in CHARS and marks.symbol_paths(ch) is not None

    errors = []
    for idx, label, txt in _collect_spec_texts(spec):
        if not txt:
            continue
        parts = re.split(r'(\$[^$\n]+?\$)', txt)
        for part in parts:
            if not part:
                continue
            if len(part) >= 3 and part.startswith('$') and part.endswith('$'):
                try:
                    measure_latex(part[1:-1])
                except Exception as exc:
                    errors.append(f'Block {idx} ({label}): inline math {part!r} failed: {exc}')
                continue
            cleaned = part.replace('\u0304', '')
            for word in cleaned.split():
                _, pieces, _ = split_word_punct_pieces(word, has_sym)
                for piece in pieces:
                    if '_' in piece:
                        errors.append(
                            f"Block {idx} ({label}): token {word!r} contains '_' (pad token in handwriting checkpoint); "
                            f"use camelCase or wrap in $...$"
                        )
                    if len(piece) == 1 and (piece in CHARS or has_sym(piece)):
                        continue
                    bad = [c for c in piece if c not in CHARS]
                    if bad:
                        errors.append(
                            f"Block {idx} ({label}): token {word!r} has unsupported symbol(s) {bad!r} in piece {piece!r}"
                        )
                    if len(piece) > 110:
                        errors.append(
                            f"Block {idx} ({label}): token {piece[:24]!r}... exceeds 110-char handwriting run limit"
                        )
    return errors


class Builder:
    def __init__(self,store,profile,spec,seed,cancel=None,progress=None,block_seeds=None,fast_mode=None):
        self.store,self.profile,self.spec,self.seed = store,profile,spec,seed
        self.cancel,self.progress = cancel or (lambda:False),progress or (lambda *args:None)
        self.fast_mode=(os.environ.get('NH_FAST_MODE')=='1') if fast_mode is None else bool(fast_mode)
        self.pages,self.mapping,self.warnings=[],[],[]
        self.clock=0
        self.pen,self.personal_pen,self.styles=None,None,None
        self.style=profile['style']
        self.dynamics={**DEFAULT_DYNAMICS,**profile.get('dynamics',{})}
        self.layout_style={**DEFAULT_LAYOUT_STYLE,**profile.get('layoutStyle',{})}
        self.block_seeds=block_seeds or {}
        self.anchor_style_idx=self.seed%1024
        self.rng=random.Random(seed)
        self._prefetched_words={}
        self._token_var_cache={}
        self._token_var_idx={}
        self._doc_prefetched=False
        self.new_page()

    def new_page(self):
        self.page={'id':str(uuid.uuid5(uuid.NAMESPACE_URL,f'nh:{self.seed}:page:{len(self.pages)}')),
                   'paper':self.spec['paper'].copy(),'width':794,'height':1123,'strokes':[]}
        self.pages.append(self.page)
        self.y=74

    def check(self):
        if self.cancel():raise InterruptedError('Generation canceled. Your saved notebook is unchanged.')

    def _lined_last_rule_y(self):
        rule=self.spec['paper']['spacing']
        return 74.0+math.floor((1123.0-24.0-74.0)/rule)*rule

    def ensure_space(self,height):
        if height>997:
            raise InvalidInput('This block is taller than a page. Split it into smaller blocks.')
        if self.y+height>1071:self.new_page()

    def ensure_line_space(self,step):
        if self.spec['paper']['style']=='lined':
            if self.y>self._lined_last_rule_y()+0.5:
                self.new_page()
            return
        self.ensure_space(step)

    def emit(self,path,x=0,y=0,width=1,height=1,variation=True,pin=False,overshoot=0.0,stroke_width=None,variation_override=None,pressure_variation=1.0,color=None):
        if not path:return
        style=self.style if stroke_width is None else {**self.style,'width':stroke_width}
        if variation_override is not None:
            style={**style,'variation':variation_override}
        stroke=marks.make_stroke(path,self.rng,style,x,y,width,height,self.clock,
                                 color=color or self.style.get('color','#253044'),
                                 variation=variation,pin=pin,dynamics=self.dynamics,overshoot=overshoot,
                                 pressure_variation=pressure_variation)
        if any(not math.isfinite(p[k]) for p in stroke['points'] for k in ('x','y','p','t')):
            raise InvalidInput('This block produced invalid ink. Adjust its content and try again.')
        for p in stroke['points']:
            if p['x']<-8 or p['x']>802 or p['y']<-8 or p['y']>1131:
                raise InvalidInput('This block extends beyond the paper. Reduce its size or adjust its coordinates.')
            p['x']=min(794.0,max(0.0,p['x']))
            p['y']=min(1123.0,max(0.0,p['y']))
        self.page['strokes'].append(stroke)
        self.clock=stroke['points'][-1]['t']+self.rng.uniform(65,140)

    _INTERNAL_PUNCT = frozenset("',-()[]:;/+=<>≤≥≠→←")
    _PUNCT_TABLE_CHARS = frozenset(',.!?:;"\'()[]-/+=<>≤≥≠→←')

    def _period_dot_paths(self):
        return [marks.sketchy_ellipse(0.5, 0.5, 0.34, 0.34, self.rng, overshoot=0.12, count=10)]

    def _has_prose_sym(self, ch):
        if ch == '.':
            return True
        return (marks.personal_paths(self.store, self.profile, ch, self.rng) is not None
                or (ch not in CHARS and marks.symbol_paths(ch) is not None))

    def _prose_sym_paths(self, ch, pw, ph):
        if ch == '.':
            return self._period_dot_paths(), None
        p = marks.personal_paths(self.store, self.profile, ch, self.rng, target_w=pw, target_h=ph)
        if p is not None:
            return p, None
        s = marks.symbol_paths(ch)
        if s is not None:
            if ch not in CHARS:
                warning = f'Provisional symbol: {ch}. Add your own example to refine its shape.'
                if warning not in self.warnings:
                    self.warnings.append(warning)
            return s, min(0.45, self.style.get('variation', 0.65) * 0.72)
        return None, None

    def _split_word_punct_pieces(self,word):
        """Peel outer punctuation and split 2-char operators, internal delimiters, and non-CHARS symbols."""
        return split_word_punct_pieces(word, self._has_prose_sym)

    @staticmethod
    def _punct_metrics(ch, size):
        """Return (width, height, dy_from_baseline, gap_before, gap_after) for peeled prose punctuation."""
        table = {
            ',': (0.20, 0.24, -0.11, 0.05, 0.04),
            '.': (0.13, 0.13, -0.14, 0.08, 0.04),
            '!': (0.20, 0.66, -0.68, 0.08, 0.05),
            '?': (0.36, 0.66, -0.68, 0.08, 0.05),
            ':': (0.18, 0.44, -0.48, 0.07, 0.05),
            ';': (0.20, 0.50, -0.42, 0.07, 0.05),
            "'": (0.16, 0.24, -0.80, 0.09, 0.09),
            '"': (0.32, 0.24, -0.84, 0.11, 0.14),
            '(': (0.26, 0.72, -0.66, 0.15, 0.09),
            ')': (0.26, 0.72, -0.66, 0.09, 0.08),
            '[': (0.26, 0.72, -0.66, 0.16, 0.19),
            ']': (0.26, 0.72, -0.66, 0.16, 0.08),
            '-': (0.28, 0.14, -0.31, 0.16, 0.16),
            '/': (0.30, 0.72, -0.68, 0.11, 0.11),
            '+': (0.42, 0.42, -0.48, 0.13, 0.13),
            '=': (0.44, 0.30, -0.42, 0.13, 0.13),
            '<': (0.38, 0.44, -0.48, 0.13, 0.13),
            '>': (0.38, 0.44, -0.48, 0.13, 0.13),
            '≤': (0.42, 0.48, -0.50, 0.13, 0.13),
            '≥': (0.42, 0.48, -0.50, 0.13, 0.13),
            '≠': (0.44, 0.44, -0.48, 0.13, 0.13),
            '→': (0.56, 0.34, -0.44, 0.13, 0.13),
            '←': (0.56, 0.34, -0.44, 0.13, 0.13),
        }
        if ch in table:
            wf, hf, dyf, gb, ga = table[ch]
        elif ch in 'αβγδεζηθικλμνξπρστυφϕχψωΓΔΘΛΞΠΣΦΨΩ':
            wf, hf, dyf, gb, ga = (0.54, 0.68, -0.52, 0.06, 0.10)
        else:
            wf, hf, dyf, gb, ga = (0.24, 0.30, -0.25, 0.05, 0.05)
        return size * wf, size * hf, size * dyf, size * gb, size * ga

    @staticmethod
    def _measure_paths_xh(paths, text):
        """Measure lowercase body x-height (px) from x-clustered rendered paths."""
        if not paths:
            return 0.0
        n_low = sum(1 for c in text if c.islower() and c not in 'bdfhkltgjpqy')
        if n_low < 2:
            return 0.0
        all_pts = [p for st in paths for p in st]
        if not all_pts:
            return 0.0
        ys = sorted(p[1] for p in all_pts)
        core = max(1.0, ys[int(0.85 * (len(ys) - 1))] - ys[int(0.15 * (len(ys) - 1))])
        meta = []
        for st in paths:
            sxs = [p[0] for p in st]
            sys_ = [p[1] for p in st]
            h = max(sys_) - min(sys_)
            w = max(sxs) - min(sxs)
            if h >= 0.28 * core and not (h < 0.26 * core and w > 1.65 * max(h, 0.02)):
                meta.append({'minx': min(sxs), 'maxx': max(sxs), 'miny': min(sys_), 'maxy': max(sys_), 'w': max(0.05, w)})
        if not meta:
            return 0.0
        cls = []
        for m in sorted(meta, key=lambda t: t['minx']):
            if not cls:
                cls.append(dict(m))
            else:
                prev = cls[-1]
                ov = min(prev['maxx'], m['maxx']) - max(prev['minx'], m['minx'])
                if ov >= 0.28 * min(prev['w'], m['w']):
                    prev['minx'] = min(prev['minx'], m['minx'])
                    prev['maxx'] = max(prev['maxx'], m['maxx'])
                    prev['miny'] = min(prev['miny'], m['miny'])
                    prev['maxy'] = max(prev['maxy'], m['maxy'])
                    prev['w'] = max(0.05, prev['maxx'] - prev['minx'])
                else:
                    cls.append(dict(m))
        hs = sorted(c['maxy'] - c['miny'] for c in cls if (c['maxy'] - c['miny']) > 0.35)
        if not hs:
            return 0.0
        n_tall = sum(1 for c in text if c.isupper() or c in 'bdfhkltgjpqy')
        if n_tall > 0 and len(hs) > n_tall:
            drop_k = min(len(hs) - 1, max(1, round(len(hs) * n_tall / max(1, n_low + n_tall))))
            body_hs = hs[:-drop_k]
        else:
            body_hs = hs
        return float(statistics.median(body_hs)) if body_hs else 0.0

    def _ensure_personal_pen(self):
        models_dir=self.store.root/'models'
        if self.personal_pen is None and has_personal_checkpoint(models_dir,self.profile['id']):
            self.personal_pen=PersonalStrokePen(personal_checkpoint_path(models_dir,self.profile['id']),fast_mode=self.fast_mode)
            if hasattr(self.personal_pen,'pin_to_device'):
                self.personal_pen.pin_to_device()

    def _queue_luhman_piece(self,piece,pairs,queued_counts,occ_key):
        is_sym_piece=(len(piece)==1 and piece in self._INTERNAL_PUNCT and self._has_prose_sym(piece))
        if is_sym_piece or not (1<=len(piece)<=110 and all(c in CHARS for c in piece)):
            return
        is_short_tok=(1<=len(piece)<=3 and piece.isalnum())
        if is_short_tok and queued_counts.get(piece,0)>=3:
            return
        queued_counts[piece]=queued_counts.get(piece,0)+1
        h=hashlib.sha256(f'{self.seed}:{occ_key}:{len(pairs)}:{piece}'.encode()).digest()
        pairs.append((piece,int.from_bytes(h[:4],'big')))

    def _prefetch_document_words(self):
        if self._doc_prefetched:
            return
        self._ensure_personal_pen()
        if self.personal_pen is None or not getattr(self.personal_pen,'is_luhman',False) or not hasattr(self.personal_pen,'write_words_batch'):
            return
        from .math_layout import measure_latex
        pairs=[]
        queued_counts={}
        for idx,_,txt in _collect_spec_texts(self.spec):
            if not txt:
                continue
            parts=re.split(r'(\$[^$\n]+?\$)',txt)
            for p_i,part in enumerate(parts):
                if not part:
                    continue
                if len(part)>=3 and part.startswith('$') and part.endswith('$'):
                    try:
                        measured=measure_latex(part[1:-1])
                    except Exception:
                        continue
                    for t_i,tok in enumerate(measured.get('tokens') or []):
                        if tok.get('rule'):
                            continue
                        val=(tok.get('text') or '').strip()
                        if val and all(c in CHARS and not c.isspace() for c in val):
                            self._queue_luhman_piece(val,pairs,queued_counts,f'doc:{idx}:im{p_i}:{t_i}')
                    continue
                cleaned=part.replace('\u0304','')
                for word in cleaned.split():
                    _,pieces,_=self._split_word_punct_pieces(word)
                    for pc_i,piece in enumerate(pieces):
                        self._queue_luhman_piece(piece,pairs,queued_counts,f'doc:{idx}:tx{p_i}:{pc_i}')
        for idx,blk in enumerate(self.spec.get('blocks') or [],1):
            if blk.get('kind')!='math':
                continue
            for t_i,tok in enumerate(blk.get('tokens') or []):
                if tok.get('rule'):
                    continue
                val=(tok.get('text') or '').strip()
                if val and all(c in CHARS and not c.isspace() for c in val):
                    self._queue_luhman_piece(val,pairs,queued_counts,f'doc:{idx}:m:{t_i}')
        self._doc_prefetched=True
        if len(pairs)<2:
            return
        rows_list=self.personal_pen.write_words_batch(
            pairs,
            cancel=self.cancel,
            style_index=self.anchor_style_idx,
            progress=(lambda msg: self.progress(0, msg, 0.0)) if self.progress else None,
        )
        for (word,_),rows in zip(pairs,rows_list):
            self._prefetched_words.setdefault(word,deque()).append(rows)

    def _prefetch_luhman_words(self,texts):
        if self._doc_prefetched:
            return
        self._ensure_personal_pen()
        if self.personal_pen is None or not getattr(self.personal_pen,'is_luhman',False) or not hasattr(self.personal_pen,'write_words_batch'):
            return
        pairs=[]
        chars_re=re.compile(r'['+re.escape(CHARS)+r']+')
        for occ_i,txt in enumerate(texts):
            for run in chars_re.findall(txt or ''):
                for word in run.split(' '):
                    if not word:
                        continue
                    _,pieces,_=self._split_word_punct_pieces(word)
                    for piece in pieces:
                        is_sym_piece=(len(piece)==1 and piece in self._INTERNAL_PUNCT and self._has_prose_sym(piece))
                        if not is_sym_piece and 1<=len(piece)<=110 and all(c in CHARS for c in piece):
                            h=hashlib.sha256(f'{self.seed}:{self.block_index}:{occ_i}:{len(pairs)}:{piece}'.encode()).digest()
                            pairs.append((piece,int.from_bytes(h[:4],'big')))
        if len(pairs)<2:
            return
        rows_list=self.personal_pen.write_words_batch(
            pairs,
            cancel=self.cancel,
            style_index=self.anchor_style_idx,
            progress=(lambda msg: self.progress(0, msg, 0.0)) if self.progress else None,
        )
        for (word,_),rows in zip(pairs,rows_list):
            self._prefetched_words.setdefault(word,deque()).append(rows)

    def _run_pen(self,content,seed,progress_cb):
        is_short_tok=(1<=len(content)<=3 and content.isalnum())
        if is_short_tok:
            cached=self._token_var_cache.get(content)
            if cached and len(cached)>=3:
                c_idx=self._token_var_idx.get(content,0)%len(cached)
                self._token_var_idx[content]=c_idx+1
                return cached[c_idx]
        if content in self._prefetched_words and self._prefetched_words[content]:
            rows=self._prefetched_words[content].popleft()
            if is_short_tok and self.personal_pen is not None:
                bucket=self._token_var_cache.setdefault(content,[])
                if len(bucket)<3:
                    bucket.append(rows)
            return rows
        self._ensure_personal_pen()
        if self.personal_pen is not None:
            if getattr(self.personal_pen,'is_luhman',False):
                rows=self.personal_pen.write(content,seed,self.cancel,progress_cb,style_index=self.anchor_style_idx)
            else:
                rows=self.personal_pen.write(content,seed,self.cancel,progress_cb)
            if is_short_tok:
                bucket=self._token_var_cache.setdefault(content,[])
                if len(bucket)<3:
                    bucket.append(rows)
            return rows
        models_dir=self.store.root/'models'
        if self.pen is None:
            self.pen=NeuralPen(models_dir)
            self.styles=self.pen.styles(image_lines(self.store,self.profile))
        style=self.styles[self.anchor_style_idx%len(self.styles)]
        if len(self.styles)>1 and self.style.get('variation',.65)>.2:
            other=self.rng.choice(self.styles)
            if style.shape==other.shape:
                alpha=self.rng.uniform(.04,.12)
                style=style*(1-alpha)+other*alpha
        return self.pen.write(content,style,seed,self.cancel,progress_cb)

    def _neural_aligned(self,content,height,row_spacing=None):
        self.check()
        rows=self._run_pen(content,self.rng.randrange(2**31),
                           lambda p:self.progress(self.block_index,f'Writing block {self.block_index+1}',p))
        positions=[]
        x,y=0.,0.
        current=[]
        for dx,dy,lift in rows:
            x,y=x+float(dx),y-float(dy)
            if lift>.5:
                if len(current)>1:positions.append(current)
                current=[(x,y)]
            else:current.append((x,y))
        if len(current)>1:positions.append(current)
        if len(positions)>=2 and len(positions[0])<=3:
            xs0=[p[0] for p in positions[0]]; ys0=[p[1] for p in positions[0]]
            xs1=[p[0] for p in positions[1]]
            if (max(xs0)-min(xs0))<1.0 and (max(ys0)-min(ys0))<1.0 and (min(xs1)-max(xs0))>3.5:
                positions=positions[1:]
        points=[p for path in positions for p in path]
        if not points:raise EngineUnavailable('The handwriting engine returned an empty line. Try another reference crop.')

        # Descender-aware baseline helper: exclude deepest g/j/p/q/y/J stroke(s) when fitting baseline
        n_desc=sum(1 for c in content if c in 'gjpqyJ')
        n_norm=sum(1 for c in content if c.isalnum() and c not in 'gjpqyJ')
        def _baseline_strokes(items,key_fn):
            if n_desc>0 and n_norm>0 and len(items)>=2:
                ordered=sorted(items,key=key_fn)
                drop_k=min(len(ordered)-1,max(1,round(len(ordered)*n_desc/(n_norm+n_desc))))
                return ordered[:-drop_k]
            return items

        # 1. Pass 1: Global Theil-Sen slope removal FIRST so high/low ends aren't dropped from anchors
        minx=min(p[0] for p in points); maxx=max(p[0] for p in points)
        span_x=maxx-minx
        ys_init=sorted(p[1] for p in points)
        core_h=max(1.0,ys_init[int(.85*(len(ys_init)-1))]-ys_init[int(.15*(len(ys_init)-1))])
        def _meta(paths):
            out=[]
            for st in paths:
                sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                out.append({'pts':st,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                            'xmid':0.5*(min(sxs)+max(sxs)),'h':max(sys_)-min(sys_)})
            return out

        stroke_meta=_meta(positions)
        non_tiny=[s for s in stroke_meta if s['h']>=0.28*core_h] or stroke_meta
        is_short_word=(' ' not in content and len(content)<=5)
        is_single_word=(' ' not in content)
        slope_strokes=_baseline_strokes(non_tiny,lambda s:s['maxy'])
        min_slope_strokes=4 if is_single_word else 3
        if not is_short_word and len(slope_strokes)>=min_slope_strokes and span_x>4.0:
            nt_sorted=sorted(slope_strokes,key=lambda s:s['xmid'])
            slopes=[]
            for i in range(len(nt_sorted)):
                a=nt_sorted[i]
                for j in range(i+1,len(nt_sorted)):
                    b=nt_sorted[j]
                    dx_pair=b['xmid']-a['xmid']
                    if dx_pair>2.0:
                        slopes.append((b['maxy']-a['maxy'])/dx_pair)
            if slopes:
                max_g=0.18 if is_single_word else 0.50
                g_slope=max(-max_g,min(max_g,statistics.median(slopes)))
                positions=[[(px,py-0.95*g_slope*(px-minx)) for px,py in st] for st in positions]

        # 2. Pass 2a: Per-stroke floating & sinking non-descender repair (single words >= 2 chars)
        points=[p for path in positions for p in path]
        minx=min(p[0] for p in points); maxx=max(p[0] for p in points); span_x=maxx-minx
        ys_det=sorted(p[1] for p in points)
        core_h=max(1.0,ys_det[int(.85*(len(ys_det)-1))]-ys_det[int(.15*(len(ys_det)-1))])
        stroke_meta=_meta(positions)
        non_tiny=[s for s in stroke_meta if s['h']>=0.28*core_h] or stroke_meta
        base_cands=_baseline_strokes(non_tiny,lambda s:s['maxy'])
        med_bottom=statistics.median(s['maxy'] for s in base_cands)
        if is_single_word and len(content)>=2 and len(stroke_meta)>=2 and span_x>1.0:
            _cw=[0.55 if c in "iljt1I.,!|'-" else (1.25 if c in 'mwMW' else (1.15 if c.isupper() else 1.0)) for c in content]
            _ctot=sum(_cw) or 1.0
            _cacc=0.0
            desc_xs=[]
            for c,w in zip(content,_cw):
                if c in 'gjpqyJ':
                    desc_xs.append((_cacc+0.5*w)/_ctot)
                _cacc+=w
            desc_tol=min(0.28,max(0.08,0.78/max(1,len(content))))
            has_quotes=("'" in content or '"' in content)
            is_aux_list=[
                (s['h']<0.28*core_h)
                or ((s['maxx']-s['minx'])>1.65*max(s['h'],0.05) and s['h']<0.42*core_h)
                or (s['h']<0.36*core_h and (s['maxx']-s['minx'])>1.25*max(s['h'],0.05) and s['maxy']<med_bottom-0.16*core_h)
                or (has_quotes and s['h']<0.42*core_h and s['maxy']<med_bottom-0.30*core_h)
                for s in stroke_meta
            ]
            # Protect at most len(desc_xs) true descender groups (deepest non-aux stroke per slot + overlaps).
            protected_desc=set()
            for du in desc_xs:
                cands_d=[
                    (s['maxy'],idx_s,s)
                    for idx_s,(s,is_aux) in enumerate(zip(stroke_meta,is_aux_list))
                    if not is_aux and idx_s not in protected_desc
                    and abs(((s['xmid']-minx)/max(span_x,1.0))-du)<=desc_tol
                    and s['maxy']>med_bottom+0.10*core_h
                ]
                if not cands_d:
                    continue
                _,best_i,best_s=max(cands_d,key=lambda t:t[0])
                protected_desc.add(best_i)
                for oi,(os_,o_aux) in enumerate(zip(stroke_meta,is_aux_list)):
                    if not o_aux and oi not in protected_desc:
                        ov=min(best_s['maxx'],os_['maxx'])-max(best_s['minx'],os_['minx'])
                        if ov>=0.25*min(max(0.05,best_s['maxx']-best_s['minx']),max(0.05,os_['maxx']-os_['minx'])):
                            protected_desc.add(oi)
            # Also protect unclaimed deep descender stems & 2-stroke 'p' stems touching an upper bowl on their right.
            if desc_xs:
                for idx_s,(s,is_aux) in enumerate(zip(stroke_meta,is_aux_list)):
                    if is_aux or idx_s in protected_desc:
                        continue
                    s_h=max(0.05,s['maxy']-s['miny'])
                    if 'p' in content and s['maxy']>med_bottom+0.18*core_h and (s['maxx']-s['minx'])<=0.48*core_h:
                        has_upper_bowl=any(
                            bi!=idx_s and not b_aux
                            and b['maxy']<=med_bottom+0.25*core_h
                            and b['miny']<=s['miny']+0.40*s_h
                            and b['maxy']<s['maxy']-0.22*s_h
                            and b['maxx']>=s['minx']
                            and _clusters_touch({**s,'indices':[idx_s]},{**b,'indices':[bi]},positions,0.22*core_h)
                            for bi,(b,b_aux) in enumerate(zip(stroke_meta,is_aux_list))
                        )
                        if has_upper_bowl:
                            protected_desc.add(idx_s)
                    elif len(protected_desc)<len(desc_xs) and s['maxy']>med_bottom+0.24*core_h:
                        protected_desc.add(idx_s)
            shifts=[0.0]*len(stroke_meta)
            for idx_s,(s,is_aux) in enumerate(zip(stroke_meta,is_aux_list)):
                if is_aux:
                    continue
                if s['maxy']<med_bottom-0.11*core_h:
                    has_base_parent=any(
                        bi!=idx_s and not b_aux
                        and b['maxy']>=med_bottom-0.22*core_h
                        and (
                            (
                                b['miny']<=s['maxy']-0.15*core_h
                                and b['minx']-0.22*core_h<=s['maxx']
                                and b['maxx']+0.22*core_h>=s['minx']
                            )
                            or (
                                _clusters_touch({**s,'indices':[idx_s]},{**b,'indices':[bi]},positions,0.24*core_h)
                                and (
                                    (b['maxx']-b['minx'])<=0.55*core_h
                                    or s['maxy']<=b['miny']+0.30*core_h
                                )
                            )
                        )
                        for bi,(b,b_aux) in enumerate(zip(stroke_meta,is_aux_list))
                    )
                    if not has_base_parent:
                        excess=(med_bottom-s['maxy'])-0.06*core_h
                        shifts[idx_s]=0.80*excess
                elif s['maxy']>med_bottom+0.11*core_h:
                    if idx_s not in protected_desc:
                        excess=(s['maxy']-med_bottom)-0.06*core_h
                        shifts[idx_s]=-0.80*excess
            for idx_s,(s,is_aux) in enumerate(zip(stroke_meta,is_aux_list)):
                if not is_aux:
                    continue
                cands_ov=[
                    (abs(s['xmid']-b['xmid']),shifts[bi])
                    for bi,(b,b_aux) in enumerate(zip(stroke_meta,is_aux_list))
                    if not b_aux and (b['minx']-0.35)<=s['xmid']<=(b['maxx']+0.35)
                ]
                if cands_ov:
                    shifts[idx_s]=min(cands_ov,key=lambda t:t[0])[1]
            if any(abs(sh)>1e-6 for sh in shifts):
                positions=[[(px,py+sh) for px,py in st] for st,sh in zip(positions,shifts)]

        # Pass 2b: Intra-word horizontal gap compression (eliminates canyons like M asquerade; gentler on numbers & all-caps)
        is_numeric=any(c.isdigit() for c in content) and all(c in '0123456789.-,' for c in content)
        is_all_caps=is_single_word and not is_numeric and is_all_caps_word(content)
        is_short_sym=(not is_numeric and not is_all_caps and ' ' not in content and len(content)<=4 and any(c.isdigit() or c.isupper() for c in content))
        if is_single_word and len(content)>=2 and len(positions)>=2:
            stroke_meta=_meta(positions)
            indexed=sorted(enumerate(stroke_meta),key=lambda t:t[1]['minx'])
            comps=[]
            for orig_i,m in indexed:
                if not comps or m['minx']>comps[-1]['maxx']+0.05*core_h:
                    comps.append({'indices':[orig_i],'minx':m['minx'],'maxx':m['maxx']})
                else:
                    comps[-1]['indices'].append(orig_i)
                    comps[-1]['maxx']=max(comps[-1]['maxx'],m['maxx'])
            if len(comps)>=2:
                comp_shift=[0.0]*len(positions)
                cum_shift=0.0
                prev_maxx=comps[0]['maxx']
                gap_thresh_2b=(0.45 if is_numeric else (0.42 if is_all_caps else 0.26))*core_h
                gap_target_2b=(0.28 if is_numeric else (0.25 if is_all_caps else 0.18))*core_h
                for comp in comps[1:]:
                    gap_x=comp['minx']-prev_maxx
                    if gap_x>gap_thresh_2b:
                        cum_shift+=(gap_x-gap_target_2b)
                    for orig_i in comp['indices']:
                        comp_shift[orig_i]=cum_shift
                    prev_maxx=comp['maxx']
                if cum_shift>1e-6:
                    positions=[[(px-sh,py) for px,py in st] for st,sh in zip(positions,comp_shift)]

        # Pass 2c: Tighter Local Gaussian baseline ribbon
        points=[p for path in positions for p in path]
        minx=min(p[0] for p in points); maxx=max(p[0] for p in points); span_x=maxx-minx
        ys_det=sorted(p[1] for p in points)
        core_h=max(1.0,ys_det[int(.85*(len(ys_det)-1))]-ys_det[int(.15*(len(ys_det)-1))])
        stroke_meta=_meta(positions)
        non_tiny=[s for s in stroke_meta if s['h']>=0.28*core_h] or stroke_meta
        base_cands=_baseline_strokes(non_tiny,lambda s:s['maxy'])
        med_bottom=statistics.median(s['maxy'] for s in base_cands)
        anchors=[s for s in base_cands if abs(s['maxy']-med_bottom)<=0.30*core_h]
        if len(anchors)<2:anchors=base_cands

        if len(anchors)>=3 and span_x>4.0:
            sigma_x=max(3.5,min(10.0,core_h*1.6))
            b_ref=statistics.median(a['maxy'] for a in anchors)
            level_strength=0.94 if self.spec['paper']['style']=='lined' else 0.91
            max_resid=0.09*core_h
            def local_b(px):
                num,den=0.0,0.0
                for a in anchors:
                    w=math.exp(-0.5*((px-a['xmid'])/sigma_x)**2)
                    num+=w*a['maxy']; den+=w
                return num/den if den>1e-9 else b_ref
            leveled=[]
            for st in positions:
                nst=[]
                for px,py in st:
                    delta=local_b(px)-b_ref
                    keep=max(-max_resid,min(max_resid,(1.0-level_strength)*delta))
                    nst.append((px,py-delta+keep))
                leveled.append(nst)
            positions=leveled

        # 3. Soft global slant stabilization on near-vertical stems (skip single letters so diagonals like X/V/W/Y/Z aren't sheared)
        if not (len(content.strip())==1 and content.strip().isalpha()):
            b_ref_post=statistics.median(max(p[1] for p in st) for st in positions)
            stems=[]
            for st in positions:
                for a,b in zip(st,st[1:]):
                    dx,dy=b[0]-a[0],b[1]-a[1]
                    if abs(dy)>0.35 and abs(dx)<abs(dy)*0.9:
                        stems.append(dx/dy)
            if len(stems)>=6:
                obs_slant=statistics.median(stems)
                target_slant=-self.style.get('slant',0.0)
                if abs(obs_slant-target_slant)>0.05:
                    corr=0.85*(obs_slant-target_slant)
                    positions=[[(px-corr*(py-b_ref_post),py) for px,py in st] for st in positions]

        # Pass 2d: Per-digit vertical harmonization, flying top-bar clamp, soft slant damping & decimal dot snap
        if is_numeric and len(positions)>=1:
            pts_d=[p for st in positions for p in st]
            ys_d=sorted(p[1] for p in pts_d)
            core_d=max(1.0,ys_d[int(.85*(len(ys_d)-1))]-ys_d[int(.15*(len(ys_d)-1))])
            minx_d,maxx_d=min(p[0] for p in pts_d),max(p[0] for p in pts_d)
            span_d=max(1.0,maxx_d-minx_d)
            def _sboxes(paths):
                out=[]
                for idx_p,st in enumerate(paths):
                    sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                    out.append({'idx':idx_p,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                                'w':max(sxs)-min(sxs),'h':max(sys_)-min(sys_)})
                return out
            smeta=_sboxes(positions)
            dig_st=[m for m in smeta if m['h']>=0.30*core_d] or smeta
            med_dh_pre=statistics.median(m['h'] for m in dig_st)
            lead_minus=content.lstrip().startswith('-')
            # Clamp detached wide horizontal bars (e.g., flying roof on '5') and align over parent digit
            roof_idxs=set()
            if len(positions)>=2:
                for m in smeta:
                    if lead_minus and m['minx']<=minx_d+0.20*span_d and m['h']<0.30*med_dh_pre:
                        continue
                    if m['h']<0.28*med_dh_pre and m['w']>1.15*med_dh_pre:
                        under=[b for b in smeta if b['idx']!=m['idx'] and b['h']>=0.35*med_dh_pre
                               and b['minx']-0.18*med_dh_pre<=m['maxx'] and b['maxx']+0.18*med_dh_pre>=m['minx']
                               and b['miny']>=m['maxy']-0.20*med_dh_pre]
                        if under:
                            parent=min(under,key=lambda b:abs(b['minx']-m['minx']))
                            x0=m['minx']
                            target_bar_w=min(0.78*med_dh_pre,max(parent['w']*1.05,0.55*med_dh_pre))
                            sw_scale=target_bar_w/max(m['w'],1e-6)
                            dy_bar=(parent['miny']-0.08*med_dh_pre)-m['maxy'] if m['maxy']<parent['miny']-0.15*med_dh_pre else 0.0
                            positions[m['idx']]=[(parent['minx']+(px-x0)*sw_scale,py+dy_bar) for px,py in positions[m['idx']]]
                            roof_idxs.add(m['idx'])
            # Group vertical digit bodies into x-separated components (ignore dots, lead '-', & flat roofs)
            smeta=_sboxes(positions)
            tall_strokes=[
                m for m in smeta
                if m['idx'] not in roof_idxs
                and m['h']>=0.28*core_d
                and not (m['h']<0.34*core_d and m['w']>1.35*max(m['h'],0.02) and m['w']<=1.15*core_d)
                and not (lead_minus and m['h']<0.30*core_d and m['minx']<=minx_d+0.22*span_d)
            ]
            comps=[]
            for m in sorted(tall_strokes,key=lambda item:item['minx']):
                if not comps or m['minx']>comps[-1]['maxx']+0.06*core_d:
                    comps.append({'indices':[m['idx']],'minx':m['minx'],'maxx':m['maxx'],'miny':m['miny'],'maxy':m['maxy']})
                else:
                    comps[-1]['indices'].append(m['idx'])
                    comps[-1]['maxx']=max(comps[-1]['maxx'],m['maxx'])
                    comps[-1]['miny']=min(comps[-1]['miny'],m['miny'])
                    comps[-1]['maxy']=max(comps[-1]['maxy'],m['maxy'])
            for r_idx in roof_idxs:
                rm=smeta[r_idx]
                if comps:
                    rm_mid=0.5*(rm['minx']+rm['maxx'])
                    host=min(comps,key=lambda c:abs(0.5*(c['minx']+c['maxx'])-rm_mid))
                    host['indices'].append(r_idx)
                    host['miny']=min(host['miny'],rm['miny'])
                    host['maxy']=max(host['maxy'],rm['maxy'])
            # Attach auxiliary horizontal bars (normal 5 roof, 7 crossbar) to parent digit BEFORE scaling/slanting
            if comps:
                attached_d=set(idx_s for c in comps for idx_s in c['indices'])
                med_bot_d=statistics.median(c['maxy'] for c in comps)
                for m in smeta:
                    if m['idx'] in attached_d:
                        continue
                    if lead_minus and m['h']<0.30*core_d and m['minx']<=minx_d+0.22*span_d:
                        continue
                    ymid_m=0.5*(m['miny']+m['maxy'])
                    is_dot_m=(m['w']<0.30*core_d and ymid_m>med_bot_d-0.28*core_d and m['w']<=1.8*max(m['h'],0.02))
                    if m['h']<0.34*core_d and m['w']>=0.16*core_d and m['w']>1.30*max(m['h'],0.02) and not is_dot_m:
                        rm_mid=0.5*(m['minx']+m['maxx'])
                        cross_host=None
                        best_cross_dist=1e9
                        for c in comps:
                            pts_c_st=[p for idx_st in c['indices'] for p in positions[idx_st]]
                            near_x=[p[0] for p in pts_c_st if abs(p[1]-ymid_m)<=0.28*core_d]
                            if near_x:
                                sx=statistics.mean(near_x)
                                if m['minx']-0.06*core_d<=sx<=m['maxx']+0.06*core_d:
                                    d_c=abs(sx-rm_mid)
                                    if d_c<best_cross_dist:
                                        best_cross_dist=d_c
                                        cross_host=c
                        host=cross_host if cross_host is not None else min(comps,key=lambda c:max(0.0,c['minx']-m['maxx'],m['minx']-c['maxx'])+0.15*abs(0.5*(c['minx']+c['maxx'])-rm_mid))
                        host['indices'].append(m['idx'])
                        host['miny']=min(host['miny'],m['miny'])
                        host['maxy']=max(host['maxy'],m['maxy'])
            for c in comps:
                c['h']=c['maxy']-c['miny']
            digit_comps=[c for c in comps if c['h']>=0.30*core_d]
            if len(digit_comps)>=2:
                med_dh=statistics.median(c['h'] for c in digit_comps)
                bl_c=statistics.median(c['maxy'] for c in digit_comps)
                for c in digit_comps:
                    dy_base=0.75*(bl_c-c['maxy'])
                    sy=1.0
                    if c['h']<0.90*med_dh or c['h']>1.10*med_dh:
                        target_h=0.22*c['h']+0.78*med_dh
                        sy=target_h/max(c['h'],1e-6)
                    if abs(dy_base)>1e-4 or abs(sy-1.0)>1e-4:
                        cur_bot=c['maxy']+dy_base
                        for idx_st in c['indices']:
                            positions[idx_st]=[(px,cur_bot+((py+dy_base)-cur_bot)*sy) for px,py in positions[idx_st]]
                        c['miny']=cur_bot+((c['miny']+dy_base)-cur_bot)*sy
                        c['maxy']=cur_bot
                        c['h']=c['maxy']-c['miny']
            # Deadband-preserving soft per-digit slant damping (leaves |d_slant - t_slant| <= 0.09 untouched)
            t_slant=max(-0.06,min(0.06,-self.style.get('slant',0.0)))
            for c in digit_comps:
                c_pts=[p for idx_st in c['indices'] for p in positions[idx_st]]
                if len(c_pts)<2 or c['h']<1.0:
                    continue
                top_xs=[p[0] for p in c_pts if p[1]<=c['miny']+0.30*c['h']]
                bot_xs=[p[0] for p in c_pts if p[1]>=c['maxy']-0.30*c['h']]
                if not top_xs or not bot_xs:
                    continue
                d_slant=(statistics.mean(top_xs)-statistics.mean(bot_xs))/c['h']
                diff=d_slant-t_slant
                if abs(diff)>0.09:
                    excess=diff-math.copysign(0.07,diff)
                    corr=max(-0.22,min(0.22,0.75*excess))
                    mid_y=0.5*(c['miny']+c['maxy'])
                    for idx_st in c['indices']:
                        positions[idx_st]=[(px+corr*(py-mid_y),py) for px,py in positions[idx_st]]
            # Soft '7' crossbar stem-crossing repair when a middle bar drifted off its stem
            if '7' in content and digit_comps:
                for c in digit_comps:
                    if len(c['indices'])<2 or c['h']<1.0:
                        continue
                    main_idx=max(c['indices'],key=lambda i:max(p[1] for p in positions[i])-min(p[1] for p in positions[i]))
                    main_st=positions[main_idx]
                    c_miny_7=min(p[1] for idx_st in c['indices'] for p in positions[idx_st])
                    c_maxy_7=max(p[1] for idx_st in c['indices'] for p in positions[idx_st])
                    c_h_7=max(1.0,c_maxy_7-c_miny_7)
                    for idx_st in c['indices']:
                        if idx_st==main_idx:
                            continue
                        st=positions[idx_st]
                        sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                        bw,bh=max(sxs)-min(sxs),max(sys_)-min(sys_)
                        mid_yb=0.5*(min(sys_)+max(sys_))
                        if bh<0.32*c_h_7 and bw>=0.16*c_h_7 and c_miny_7+0.20*c_h_7<=mid_yb<=c_maxy_7-0.20*c_h_7:
                            near_x=[p[0] for p in main_st if abs(p[1]-mid_yb)<=0.22*c_h_7]
                            stem_x=statistics.mean(near_x) if near_x else 0.5*(min(p[0] for p in main_st)+max(p[0] for p in main_st))
                            if min(sxs)>stem_x-0.04*c_h_7 or max(sxs)<stem_x+0.04*c_h_7:
                                dx_7=stem_x-0.5*(min(sxs)+max(sxs))
                                positions[idx_st]=[(px+dx_7,py) for px,py in st]
            # Snap interior decimal dots cleanly near digit baseline
            smeta=_sboxes(positions)
            if digit_comps and len(positions)>=2:
                dig_minx=min(min(p[0] for idx_st in c['indices'] for p in positions[idx_st]) for c in digit_comps)
                dig_maxx=max(max(p[0] for idx_st in c['indices'] for p in positions[idx_st]) for c in digit_comps)
                bl_dot=statistics.median(max(p[1] for idx_st in c['indices'] for p in positions[idx_st]) for c in digit_comps)
                for m in smeta:
                    if (m['h']<0.28*core_d and m['w']<0.35*core_d
                            and not (m['w']>0.26*core_d and m['w']>1.8*max(m['h'],0.02))
                            and 0.5*(m['miny']+m['maxy'])>=bl_dot-0.35*core_d):
                        xmid=0.5*(m['minx']+m['maxx'])
                        if dig_minx+0.05*core_d<xmid<dig_maxx-0.05*core_d:
                            dy_dot=(bl_dot-0.04*core_d)-m['maxy']
                            if abs(dy_dot)>0.05*core_d:
                                positions[m['idx']]=[(px,py+dy_dot) for px,py in positions[m['idx']]]

        # Pass 2d-b: Enforce minimum inter-character and decimal-dot clearance for numeric & short symbol tokens
        if (is_numeric or (is_short_sym and not is_all_caps)) and len(content)>=2 and len(positions)>=2:
            pts_c=[p for st in positions for p in st]
            ys_c=sorted(p[1] for p in pts_c)
            core_c=max(1.0,ys_c[int(.85*(len(ys_c)-1))]-ys_c[int(.15*(len(ys_c)-1))])
            minx_c,maxx_c=min(p[0] for p in pts_c),max(p[0] for p in pts_c)
            span_c=max(1.0,maxx_c-minx_c)
            lead_minus_c=content.lstrip().startswith('-')
            cmeta=[]
            for idx_p,st in enumerate(positions):
                sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                cmeta.append({'idx':idx_p,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                              'w':max(sxs)-min(sxs),'h':max(sys_)-min(sys_),'xmid':0.5*(min(sxs)+max(sxs))})
            dig_bounds=[m for m in cmeta if m['h']>=0.28*core_c]
            bl_est=statistics.median(m['maxy'] for m in dig_bounds) if dig_bounds else max(m['maxy'] for m in cmeta)
            dots_c=[
                m for m in cmeta
                if m['h']<0.28*core_c and m['w']<0.35*core_c
                and not (m['w']>0.26*core_c and m['w']>1.8*max(m['h'],0.02))
                and 0.5*(m['miny']+m['maxy'])>=bl_est-0.30*core_c
            ]
            dot_idxs=set()
            if is_numeric and dig_bounds:
                d_lo=min(m['minx'] for m in dig_bounds); d_hi=max(m['maxx'] for m in dig_bounds)
                for dm in dots_c:
                    if d_lo+0.05*core_c<dm['xmid']<d_hi-0.05*core_c:
                        dot_idxs.add(dm['idx'])
            minus_idxs=set()
            if is_numeric and lead_minus_c:
                for m in cmeta:
                    if m['idx'] not in dot_idxs and m['h']<0.30*core_c and m['minx']<=minx_c+0.22*span_c:
                        minus_idxs.add(m['idx'])
            main_strokes=[
                m for m in cmeta
                if m['idx'] not in dot_idxs
                and m['idx'] not in minus_idxs
                and m['h']>=0.28*core_c
                and not (m['h']<0.34*core_c and m['w']>1.35*max(m['h'],0.02) and m['w']<=1.15*core_c)
                and not (m['h']<0.28*core_c and m['w']>1.15*core_c)
            ]
            c_clusters=[]
            for m in sorted(main_strokes,key=lambda item:item['minx']):
                if not c_clusters:
                    c_clusters.append({'indices':[m['idx']],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w']),'is_dot':False,'is_minus':False})
                else:
                    prev_cl=c_clusters[-1]
                    overlap=min(prev_cl['maxx'],m['maxx'])-max(prev_cl['minx'],m['minx'])
                    contained=(m['minx']>=prev_cl['minx']-0.02*core_c and m['maxx']<=prev_cl['maxx']+0.02*core_c)
                    if contained or overlap>=0.32*min(prev_cl['w'],max(0.05,m['w'])):
                        prev_cl['indices'].append(m['idx'])
                        prev_cl['minx']=min(prev_cl['minx'],m['minx'])
                        prev_cl['maxx']=max(prev_cl['maxx'],m['maxx'])
                        prev_cl['w']=max(0.05,prev_cl['maxx']-prev_cl['minx'])
                    else:
                        c_clusters.append({'indices':[m['idx']],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w']),'is_dot':False,'is_minus':False})
            if c_clusters:
                assigned=set(idx_s for cl in c_clusters for idx_s in cl['indices'])|dot_idxs|minus_idxs
                for m in cmeta:
                    if m['idx'] in assigned:
                        continue
                    ymid_m=0.5*(m['miny']+m['maxy'])
                    is_bar_c=(m['h']<0.34*core_c and m['w']>=0.16*core_c and m['w']>1.30*max(m['h'],0.02))
                    host=None
                    if is_bar_c:
                        best_cd=1e9
                        for cl in c_clusters:
                            pts_cl=[p for idx_s in cl['indices'] for p in positions[idx_s]]
                            near_x=[p[0] for p in pts_cl if abs(p[1]-ymid_m)<=0.28*core_c]
                            if near_x:
                                sx=statistics.mean(near_x)
                                if m['minx']-0.06*core_c<=sx<=m['maxx']+0.06*core_c:
                                    d_c=abs(sx-m['xmid'])
                                    if d_c<best_cd:
                                        best_cd=d_c
                                        host=cl
                    if host is None:
                        host=min(c_clusters,key=lambda cl:abs(0.5*(cl['minx']+cl['maxx'])-m['xmid']))
                    host['indices'].append(m['idx'])
                    host['minx']=min(host['minx'],m['minx'])
                    host['maxx']=max(host['maxx'],m['maxx'])
                    host['w']=max(0.05,host['maxx']-host['minx'])
                for di in dot_idxs:
                    dm=cmeta[di]
                    c_clusters.append({'indices':[di],'minx':dm['minx'],'maxx':dm['maxx'],'w':max(0.05,dm['w']),'is_dot':True,'is_minus':False})
                for mi in minus_idxs:
                    mm=cmeta[mi]
                    c_clusters.append({'indices':[mi],'minx':mm['minx'],'maxx':mm['maxx'],'w':max(0.05,mm['w']),'is_dot':False,'is_minus':True})
                c_clusters.sort(key=lambda cl:0.5*(cl['minx']+cl['maxx']))
                if len(c_clusters)>=2:
                    cl_shift=[0.0]*len(positions)
                    cum_dx=0.0
                    prev_cl=c_clusters[0]
                    for curr_cl in c_clusters[1:]:
                        gap_x=curr_cl['minx']-prev_cl['maxx']
                        if curr_cl['is_dot'] or prev_cl['is_dot']:
                            if gap_x<0.10*core_c:
                                cum_dx+=(0.13*core_c-gap_x)
                        elif curr_cl['is_minus'] or prev_cl['is_minus']:
                            if gap_x<0.13*core_c:
                                cum_dx+=(0.15*core_c-gap_x)
                        elif is_numeric:
                            if gap_x<0.16*core_c:
                                cum_dx+=(0.19*core_c-gap_x)
                        elif gap_x<0.09*core_c:
                            cum_dx+=(0.11*core_c-gap_x)
                        for idx_s in curr_cl['indices']:
                            cl_shift[idx_s]=cum_dx
                        prev_cl=curr_cl
                    if cum_dx>1e-6:
                        positions=[[(px+sh,py) for px,py in st] for st,sh in zip(positions,cl_shift)]

        # Pass 2e: Anti-crush letter clearance & floating-bar pull-down for multi-letter words & all-caps
        if is_single_word and not is_numeric and (is_all_caps or (not is_short_sym and len(content)>=3) or ('j' in content and len(content)>=2)) and len(positions)>=2:
            pts_w=[p for st in positions for p in st]
            ys_w=sorted(p[1] for p in pts_w)
            core_w=max(1.0,ys_w[int(.85*(len(ys_w)-1))]-ys_w[int(.15*(len(ys_w)-1))])
            wmeta=[]
            for idx_p,st in enumerate(positions):
                sxs=[p[0] for p in st]; sys_=[p[1] for p in st]
                wmeta.append({'idx':idx_p,'minx':min(sxs),'maxx':max(sxs),'miny':min(sys_),'maxy':max(sys_),
                              'w':max(sxs)-min(sxs),'h':max(sys_)-min(sys_),'xmid':0.5*(min(sxs)+max(sxs))})
            w_body=[
                m for m in wmeta
                if m['h']>=0.28*core_w
                and not (m['h']<0.26*core_w and m['w']>1.65*max(m['h'],0.02))
            ]
            w_cl=[]
            for m in sorted(w_body,key=lambda item:item['minx']):
                if not w_cl:
                    w_cl.append({'indices':[m['idx']],'body_miny':m['miny'],'body_maxy':m['maxy'],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w'])})
                else:
                    prev_cl=w_cl[-1]
                    overlap=min(prev_cl['maxx'],m['maxx'])-max(prev_cl['minx'],m['minx'])
                    if m['w']<0.22*core_w:
                        strict_in=(m['minx']>=prev_cl['minx']+0.08*prev_cl['w'] and m['maxx']<=prev_cl['maxx']-0.08*prev_cl['w'])
                        both_narrow=(prev_cl['w']<0.22*core_w and overlap>=0.45*min(prev_cl['w'],max(0.05,m['w'])))
                        left_stem_touch=(
                            m['minx']<=prev_cl['minx']+0.22*core_w
                            and _clusters_touch(prev_cl,{**m,'indices':[m['idx']]},positions,0.18*core_w)
                        )
                        same_char=(strict_in or both_narrow or left_stem_touch)
                    else:
                        contained=(m['minx']>=prev_cl['minx']-0.02*core_w and m['maxx']<=prev_cl['maxx']+0.02*core_w)
                        upper_bowl=(
                            prev_cl['w']<0.38*core_w
                            and (prev_cl['body_maxy']-prev_cl['body_miny'])>=0.60*core_w
                            and m['minx']<=prev_cl['maxx']+0.16*core_w
                            and m['maxy']<prev_cl['body_maxy']-0.22*core_w
                            and m['miny']>=prev_cl['body_miny']-0.18*core_w
                        )
                        same_char=(contained or upper_bowl or overlap>=0.28*min(prev_cl['w'],max(0.05,m['w'])))
                    if same_char:
                        prev_cl['indices'].append(m['idx'])
                        prev_cl['body_miny']=min(prev_cl['body_miny'],m['miny'])
                        prev_cl['body_maxy']=max(prev_cl['body_maxy'],m['maxy'])
                        prev_cl['minx']=min(prev_cl['minx'],m['minx'])
                        prev_cl['maxx']=max(prev_cl['maxx'],m['maxx'])
                        prev_cl['w']=max(0.05,prev_cl['maxx']-prev_cl['minx'])
                    else:
                        w_cl.append({'indices':[m['idx']],'body_miny':m['miny'],'body_maxy':m['maxy'],'minx':m['minx'],'maxx':m['maxx'],'w':max(0.05,m['w'])})
            if w_cl:
                attached_w=set(idx_s for cl in w_cl for idx_s in cl['indices'])
                # Merge two narrow vertical stems bridged by a middle crossbar (e.g., 'H' or shared 'tt'/'ff'/'ft'/'tf')
                horiz_bars=[
                    m for m in wmeta
                    if m['idx'] not in attached_w
                    and m['h']<0.30*core_w and m['w']>=0.20*core_w and m['w']>1.45*max(m['h'],0.02)
                ]
                has_tf_pair=any(pair in content for pair in ('tt','ff','ft','tf'))
                for bm in horiz_bars:
                    if bm['idx'] in attached_w:
                        continue
                    ymid_b=0.5*(bm['miny']+bm['maxy'])
                    for k in range(len(w_cl)-1):
                        c1,c2=w_cl[k],w_cl[k+1]
                        gap_max=(0.75 if not has_tf_pair else 0.60)*core_w
                        if c1['w']<0.45*core_w and c2['w']<0.45*core_w and (c2['minx']-c1['maxx'])<gap_max:
                            sy_lo=min(c1['body_miny'],c2['body_miny'])
                            sy_hi=max(c1['body_maxy'],c2['body_maxy'])
                            sh_span=max(1.0,sy_hi-sy_lo)
                            lo_frac=0.14 if has_tf_pair else 0.20
                            hi_frac=0.80
                            straddles=(bm['minx']<=c1['maxx']+0.18*core_w and bm['maxx']>=c2['minx']-0.18*core_w)
                            if straddles and sy_lo+lo_frac*sh_span<=ymid_b<=sy_lo+hi_frac*sh_span:
                                c1_sx=_cluster_stem_x_at_y(c1,positions,ymid_b,0.28*core_w,core_w)
                                c2_sx=_cluster_stem_x_at_y(c2,positions,ymid_b,0.28*core_w,core_w)
                                if c1_sx is None or c2_sx is None or not (bm['minx']-0.06*core_w<=c1_sx<=bm['maxx'] and bm['minx']<=c2_sx<=bm['maxx']+0.06*core_w):
                                    continue
                                c1['indices'].extend(c2['indices'])
                                c1['indices'].append(bm['idx'])
                                c1['body_miny']=sy_lo
                                c1['body_maxy']=sy_hi
                                c1['minx']=min(c1['minx'],c2['minx'],bm['minx'])
                                c1['maxx']=max(c1['maxx'],c2['maxx'],bm['maxx'])
                                c1['w']=max(0.05,c1['maxx']-c1['minx'])
                                w_cl.pop(k+1)
                                attached_w.add(bm['idx'])
                                break
                has_tf_char=any(c in content for c in 'tfT')
                for m in wmeta:
                    if m['idx'] in attached_w:
                        continue
                    is_bar=(m['h']<0.30*core_w and m['w']>=0.14*core_w and m['w']>1.40*max(m['h'],0.02))
                    if is_bar:
                        host,match_kind,ref_x=_select_bar_host(m,w_cl,positions,core_w)
                        if match_kind=='spine' and m['w']>0.72*core_w:
                            x0_b=m['minx']
                            max_right=max(x0_b+0.35*core_w,ref_x+0.72*core_w)
                            if m['maxx']>max_right and (m['maxx']-x0_b)>1e-6:
                                sx_b=(max_right-x0_b)/(m['maxx']-x0_b)
                                positions[m['idx']]=[(x0_b+(px-x0_b)*sx_b,py) for px,py in positions[m['idx']]]
                                m['maxx']=max_right
                                m['w']=max_right-x0_b
                        elif (not has_tf_pair and match_kind=='cross' and ref_x is not None and m['w']>0.72*core_w):
                            lo_b=max(m['minx'],ref_x-0.36*core_w)
                            hi_b=min(m['maxx'],ref_x+0.36*core_w)
                            if hi_b>lo_b+0.08*core_w and (m['maxx']-m['minx'])>1e-6:
                                sx_b=(hi_b-lo_b)/(m['maxx']-m['minx'])
                                positions[m['idx']]=[(lo_b+(px-m['minx'])*sx_b,py) for px,py in positions[m['idx']]]
                                m['minx']=lo_b
                                m['maxx']=hi_b
                                m['w']=hi_b-lo_b
                                m['xmid']=0.5*(lo_b+hi_b)
                        elif (has_tf_char and match_kind=='fallback' and m['w']>=0.16*core_w
                              and (host['body_maxy']-host['body_miny'])>=0.55*core_w):
                            host_body_w=max(0.05,max(p[0] for idx_s in host['indices'] for p in positions[idx_s])
                                            -min(p[0] for idx_s in host['indices'] for p in positions[idx_s]))
                            host_body_h=host['body_maxy']-host['body_miny']
                            if host_body_w<=0.55*host_body_h:
                                ymid_m=0.5*(m['miny']+m['maxy'])
                                stem_x=_cluster_stem_x_at_y(host,positions,ymid_m,0.32*core_w,core_w)
                                if stem_x is not None:
                                    dx_rec=max(-0.45*core_w,min(0.45*core_w,stem_x-m['xmid']))
                                    if abs(dx_rec)>0.02*core_w:
                                        positions[m['idx']]=[(px+dx_rec,py) for px,py in positions[m['idx']]]
                                        m['minx']+=dx_rec; m['maxx']+=dx_rec; m['xmid']+=dx_rec
                    else:
                        if m['h']<0.28*core_w and m['w']<0.30*core_w:
                            def _upper_stem_x(cl):
                                up_xs=[]
                                for idx_s in cl['indices']:
                                    st=positions[idx_s]
                                    sys_s=[p[1] for p in st]
                                    sh=max(sys_s)-min(sys_s)
                                    if sh<0.32*core_w:
                                        continue
                                    y_cut=min(sys_s)+0.35*sh
                                    up_xs.extend(p[0] for p in st if p[1]<=y_cut)
                                return statistics.mean(up_xs) if up_xs else 0.5*(cl['minx']+cl['maxx'])
                            host=min(w_cl,key=lambda cl:abs(_upper_stem_x(cl)-m['xmid']))
                        else:
                            host=min(w_cl,key=lambda cl:abs(0.5*(cl['minx']+cl['maxx'])-m['xmid']))
                    if (m['h']<0.24*core_w and m['w']>=0.22*core_w
                            and m['w']>1.8*max(m['h'],0.02)
                            and m['maxy']<host['body_miny']-0.16*core_w):
                        dy_bar=(host['body_miny']-0.04*core_w)-m['maxy']
                        positions[m['idx']]=[(px,py+dy_bar) for px,py in positions[m['idx']]]
                    host['indices'].append(m['idx'])
                    host['minx']=min(host['minx'],m['minx'])
                    host['maxx']=max(host['maxx'],m['maxx'])
                    host['w']=max(0.05,host['maxx']-host['minx'])
                w_cl.sort(key=lambda cl:0.5*(cl['minx']+cl['maxx']))
                if is_all_caps and len(w_cl)>=2:
                    n_alpha_cap=len([c for c in content if c.isalpha()])
                    k_m=0
                    while k_m<len(w_cl)-1 and len(w_cl)>n_alpha_cap:
                        if _clusters_touch(w_cl[k_m],w_cl[k_m+1],positions,0.22*core_w):
                            c1,c2=w_cl[k_m],w_cl[k_m+1]
                            c1['indices'].extend(c2['indices'])
                            c1['body_miny']=min(c1['body_miny'],c2['body_miny'])
                            c1['body_maxy']=max(c1['body_maxy'],c2['body_maxy'])
                            c1['minx']=min(c1['minx'],c2['minx'])
                            c1['maxx']=max(c1['maxx'],c2['maxx'])
                            c1['w']=max(0.05,c1['maxx']-c1['minx'])
                            w_cl.pop(k_m+1)
                        else:
                            k_m+=1
                    while len(w_cl)>n_alpha_cap and len(w_cl)>=2:
                        best_k=min(
                            range(len(w_cl)-1),
                            key=lambda k:(
                                _cluster_min_dist2(w_cl[k],w_cl[k+1],positions),
                                max(0.0,w_cl[k+1]['minx']-w_cl[k]['maxx']),
                            ),
                        )
                        c1,c2=w_cl[best_k],w_cl[best_k+1]
                        c1['indices'].extend(c2['indices'])
                        c1['body_miny']=min(c1['body_miny'],c2['body_miny'])
                        c1['body_maxy']=max(c1['body_maxy'],c2['body_maxy'])
                        c1['minx']=min(c1['minx'],c2['minx'])
                        c1['maxx']=max(c1['maxx'],c2['maxx'])
                        c1['w']=max(0.05,c1['maxx']-c1['minx'])
                        w_cl.pop(best_k+1)
                elif content[0].isupper() and len(w_cl)>=2:
                    n_alpha_word=len([c for c in content if c.isalpha()])
                    cap_merges=0
                    while cap_merges<2 and len(w_cl)>n_alpha_word and len(w_cl)>=2:
                        c0,c1=w_cl[0],w_cl[1]
                        cap_ref_h=max(core_w,c0['body_maxy']-c0['body_miny'])
                        comb_w=max(c0['maxx'],c1['maxx'])-min(c0['minx'],c1['minx'])
                        if comb_w>1.05*cap_ref_h:
                            break
                        if not _clusters_touch(c0,c1,positions,0.14*core_w):
                            break
                        med_bl_w=statistics.median(cl['body_maxy'] for cl in w_cl)
                        if content[0]!='J' and c1['body_maxy']>med_bl_w+0.20*core_w:
                            break
                        is_stem_left=(c0['w']<=0.35*core_w)
                        c1_h=c1['body_maxy']-c1['body_miny']
                        if c1_h<=0.65*cap_ref_h and c1['body_miny']>=c0['body_miny']+0.30*cap_ref_h and not is_stem_left:
                            break
                        is_upper_arm=(c1['body_maxy']<max(c0['body_maxy'],med_bl_w)-0.16*core_w)
                        is_kxy_extra=(content[0] in 'KXY' and len(w_cl)>n_alpha_word)
                        if not (is_stem_left or is_upper_arm or is_kxy_extra):
                            break
                        c0['indices'].extend(c1['indices'])
                        c0['body_miny']=min(c0['body_miny'],c1['body_miny'])
                        c0['body_maxy']=max(c0['body_maxy'],c1['body_maxy'])
                        c0['minx']=min(c0['minx'],c1['minx'])
                        c0['maxx']=max(c0['maxx'],c1['maxx'])
                        c0['w']=max(0.05,c0['maxx']-c0['minx'])
                        w_cl.pop(1)
                        cap_merges+=1
                # Deadband-preserving soft per-cluster x-height harmonization
                def _cl_box(cl):
                    c_pts=[p for idx_s in cl['indices'] for p in positions[idx_s]]
                    if not c_pts:
                        return 0.0,0.0,0.0,0.0,0.0,0.0
                    c_minx=min(p[0] for p in c_pts); c_maxx=max(p[0] for p in c_pts)
                    c_miny=min(p[1] for p in c_pts); c_maxy=max(p[1] for p in c_pts)
                    return c_minx,c_maxx,c_miny,c_maxy,max(0.0,c_maxy-c_miny),0.5*(c_minx+c_maxx)
                def _cl_body_box(cl):
                    body_idxs=[
                        idx_s for idx_s in cl['indices']
                        if not (
                            (max(p[1] for p in positions[idx_s])-min(p[1] for p in positions[idx_s]))<0.28*core_w
                            and (max(p[0] for p in positions[idx_s])-min(p[0] for p in positions[idx_s]))<0.30*core_w
                        )
                    ] or cl['indices']
                    c_pts=[p for idx_s in body_idxs for p in positions[idx_s]]
                    if not c_pts:
                        return 0.0,0.0,0.0,0.0,0.0,0.0
                    c_minx=min(p[0] for p in c_pts); c_maxx=max(p[0] for p in c_pts)
                    c_miny=min(p[1] for p in c_pts); c_maxy=max(p[1] for p in c_pts)
                    return c_minx,c_maxx,c_miny,c_maxy,max(0.0,c_maxy-c_miny),0.5*(c_minx+c_maxx)
                non_cap_w=w_cl[1:] if content[0].isupper() else w_cl
                body_chars_w=content[1:] if content[0].isupper() else content
                n_tall_c=sum(1 for c in body_chars_w if c.isupper() or c in 'bdfhkltgjpqy')
                n_low_c=sum(1 for c in body_chars_w if c.islower() and c not in 'bdfhkltgjpqy')
                med_xh_cap=None
                med_bot_cap=None
                if n_low_c>=2 and len(non_cap_w)>=3:
                    measured_w=[(cl,_cl_body_box(cl)) for cl in non_cap_w]
                    by_h_w=sorted(measured_w,key=lambda item:item[1][4])
                    k_tall=min(len(by_h_w)-2,round(len(by_h_w)*n_tall_c/max(1,n_low_c+n_tall_c)))
                    body_pair=by_h_w[:len(by_h_w)-k_tall] if k_tall>0 else by_h_w
                    tall_pair=by_h_w[len(by_h_w)-k_tall:] if k_tall>0 else []
                    med_xh=statistics.median(b[4] for _,b in body_pair)
                    med_bot_pre=statistics.median(b[3] for _,b in body_pair) if body_pair else 0.0
                    has_desc_w=any(c in 'gjpqy' for c in body_chars_w)
                    if med_xh>0.5:
                        med_xh_cap=med_xh
                        for cl,(c_minx,c_maxx,c_miny,c_maxy,c_h,c_xmid) in body_pair:
                            if c_h<=0.4:
                                continue
                            # Never stretch small internal punctuation (commas, apostrophes) into dotless 'i's.
                            if c_h<0.42*med_xh and (c_maxx-c_minx)<0.35*med_xh:
                                continue
                            if has_desc_w and c_maxy>med_bot_pre+0.14*med_xh:
                                continue
                            if c_h<0.87*med_xh:
                                tgt_h=c_h+0.65*(0.89*med_xh-c_h)
                            elif c_h>1.13*med_xh:
                                tgt_h=c_h-0.65*(c_h-1.11*med_xh)
                            else:
                                continue
                            sy_b=max(0.78,min(1.32,tgt_h/c_h))
                            sx_b=sy_b**0.35
                            for idx_s in cl['indices']:
                                positions[idx_s]=[(c_xmid+(px-c_xmid)*sx_b,c_maxy+(py-c_maxy)*sy_b) for px,py in positions[idx_s]]
                            nb=_cl_box(cl)
                            cl['minx'],cl['maxx'],cl['body_miny'],cl['body_maxy'],cl['w']=nb[0],nb[1],nb[2],nb[3],max(0.05,nb[1]-nb[0])
                        body_pair=[(cl,_cl_body_box(cl)) for cl,_ in body_pair]
                        med_bot_w=statistics.median(b[3] for _,b in body_pair)
                        med_xtop_w=statistics.median(b[2] for _,b in body_pair)
                        med_xh_w=max(0.5,med_bot_w-med_xtop_w)
                        med_xh_cap=med_xh_w
                        med_bot_cap=med_bot_w
                        # Deadband-preserving per-cluster baseline alignment (protects only n_desc true descenders + capital 'J').
                        is_cap_j=(content[0]=='J' and bool(w_cl))
                        n_desc_cl=sum(1 for c in (content[1:] if is_cap_j else content) if c in 'gjpqy')
                        all_cl_b=[(cl,_cl_body_box(cl)) for cl in w_cl]
                        desc_cl_ids=set()
                        if is_cap_j:
                            desc_cl_ids.add(id(w_cl[0]))
                        cand_cl_b=all_cl_b[1:] if is_cap_j else all_cl_b
                        if n_desc_cl>0 and len(cand_cl_b)>n_desc_cl:
                            deep_sorted=sorted(cand_cl_b,key=lambda item:item[1][3],reverse=True)
                            for d_cl,d_b in deep_sorted[:n_desc_cl]:
                                if d_b[3]>med_bot_w+0.12*med_xh_w:
                                    desc_cl_ids.add(id(d_cl))
                        for cl,(_,_,c_miny,c_maxy,c_h,_) in all_cl_b:
                            if id(cl) in desc_cl_ids:
                                if is_cap_j and cl is w_cl[0]:
                                    continue
                                main_idx=max(cl['indices'],key=lambda i:max(p[1] for p in positions[i])-min(p[1] for p in positions[i]))
                                stem_miny=min(p[1] for p in positions[main_idx])
                                if stem_miny>med_xtop_w+0.14*med_xh_w:
                                    dy_desc=0.88*(med_xtop_w-stem_miny)
                                    for idx_s in cl['indices']:
                                        positions[idx_s]=[(px,py+dy_desc) for px,py in positions[idx_s]]
                                    cl['body_miny']+=dy_desc
                                    cl['body_maxy']+=dy_desc
                                elif stem_miny<med_xtop_w-0.32*med_xh_w:
                                    dy_desc=0.55*(med_xtop_w-stem_miny)
                                    for idx_s in cl['indices']:
                                        positions[idx_s]=[(px,py+dy_desc) for px,py in positions[idx_s]]
                                    cl['body_miny']+=dy_desc
                                    cl['body_maxy']+=dy_desc
                                continue
                            if c_h<0.32*core_w:
                                continue
                            if abs(c_maxy-med_bot_w)>0.08*core_w:
                                dy_cl=0.78*(med_bot_w-c_maxy)
                                for idx_s in cl['indices']:
                                    positions[idx_s]=[(px,py+dy_cl) for px,py in positions[idx_s]]
                                cl['body_miny']+=dy_cl
                                cl['body_maxy']+=dy_cl
                        for cl,(c_minx,c_maxx,c_miny,c_maxy,c_h,c_xmid) in tall_pair:
                            if c_h>2.15*med_xh and c_maxy<=med_bot_w+0.20*core_w:
                                tgt_h=1.95*med_xh+0.40*(c_h-1.95*med_xh)
                                sy_a=max(0.74,tgt_h/c_h)
                                sx_a=sy_a**0.35
                                for idx_s in cl['indices']:
                                    positions[idx_s]=[(c_xmid+(px-c_xmid)*sx_a,c_maxy+(py-c_maxy)*sy_a) for px,py in positions[idx_s]]
                                nb=_cl_box(cl)
                                cl['minx'],cl['maxx'],cl['body_miny'],cl['body_maxy'],cl['w']=nb[0],nb[1],nb[2],nb[3],max(0.05,nb[1]-nb[0])
                elif is_all_caps and len(w_cl)>=2:
                    cap_pairs=[(cl,_cl_box(cl)) for cl in w_cl]
                    cap_hs=[b[4] for _,b in cap_pairs if b[4]>0.4]
                    if cap_hs:
                        med_cap_h=statistics.median(cap_hs)
                        for cl,(_,_,_,c_maxy,c_h,c_xmid) in cap_pairs:
                            if c_h<=0.4:
                                continue
                            if c_h<0.90*med_cap_h or c_h>1.10*med_cap_h:
                                tgt_h=0.10*c_h+0.90*med_cap_h
                                sy_c=max(0.72,min(1.65,tgt_h/c_h))
                                sx_c=sy_c**0.50
                                for idx_s in cl['indices']:
                                    positions[idx_s]=[(c_xmid+(px-c_xmid)*sx_c,c_maxy+(py-c_maxy)*sy_c) for px,py in positions[idx_s]]
                                nb=_cl_box(cl)
                                cl['minx'],cl['maxx'],cl['body_miny'],cl['body_maxy'],cl['w']=nb[0],nb[1],nb[2],nb[3],max(0.05,nb[1]-nb[0])
                        cap_pairs=[(cl,_cl_box(cl)) for cl in w_cl]
                        base_cap_pairs=cap_pairs
                        n_j=content.count('J')
                        if n_j>0 and len(cap_pairs)>n_j:
                            base_cap_pairs=sorted(cap_pairs,key=lambda item:item[1][3])[:-n_j]
                        base_cap_ids={id(cl) for cl,_ in base_cap_pairs}
                        med_bot_c=statistics.median(b[3] for _,b in base_cap_pairs)
                        for cl,(_,_,_,c_maxy,c_h,_) in cap_pairs:
                            if id(cl) not in base_cap_ids or c_h<0.32*core_w:
                                continue
                            if abs(c_maxy-med_bot_c)>0.06*core_w:
                                dy_c=0.85*(med_bot_c-c_maxy)
                                for idx_s in cl['indices']:
                                    positions[idx_s]=[(px,py+dy_c) for px,py in positions[idx_s]]
                                cl['body_miny']+=dy_c
                                cl['body_maxy']+=dy_c
                        alphas_cap_al=[c for c in content if c.isalpha()]
                        if len(w_cl)==len(alphas_cap_al):
                            for ch_c,cl in zip(alphas_cap_al,w_cl):
                                c_minx,c_maxx,_,_,c_h,c_xmid=_cl_box(cl)
                                c_w=c_maxx-c_minx
                                max_asp_c=1.08 if ch_c in 'MW' else (0.96 if ch_c in 'AGOQTXZ' else 0.88)
                                if c_h>0.4 and c_w/c_h>max_asp_c:
                                    sx_w=max(0.74,(max_asp_c*c_h)/c_w)
                                    for idx_s in cl['indices']:
                                        positions[idx_s]=[(c_xmid+(px-c_xmid)*sx_w,py) for px,py in positions[idx_s]]
                                    nb=_cl_box(cl)
                                    cl['minx'],cl['maxx'],cl['w']=nb[0],nb[1],max(0.05,nb[1]-nb[0])
                # Soft capital-height guard: run after body x-height harmonization so Q/caps scale cleanly vs true x-height
                drop_dot_idxs=set()
                if content[0].isupper() and any(c in 'acemnorsuvwxz' for c in content[1:]) and len(w_cl)>=2:
                    cap_cl=w_cl[0]
                    cap_body_idxs=[
                        idx_s for idx_s in cap_cl['indices']
                        if not (
                            (max(p[1] for p in positions[idx_s])-min(p[1] for p in positions[idx_s]))<0.28*core_w
                            and (max(p[0] for p in positions[idx_s])-min(p[0] for p in positions[idx_s]))<0.30*core_w
                        )
                    ] or cap_cl['indices']
                    cap_pts=[p for idx_s in cap_body_idxs for p in positions[idx_s]]
                    cap_miny=min(p[1] for p in cap_pts)
                    cap_maxy=max(p[1] for p in cap_pts)
                    cap_h=max(0.5,cap_maxy-cap_miny)
                    low_xh=med_xh_cap if (med_xh_cap is not None and med_xh_cap>0.5) else 0.0
                    if low_xh<=0.5:
                        low_hs=[]
                        for oc in w_cl[1:]:
                            o_pts=[p for idx_s in oc['indices'] for p in positions[idx_s]]
                            if o_pts:
                                low_hs.append(max(p[1] for p in o_pts)-min(p[1] for p in o_pts))
                        if low_hs:
                            low_hs.sort()
                            low_xh=low_hs[len(low_hs)//3]
                    if content[0]=='J' and low_xh>0.5:
                        if med_bot_cap is not None:
                            j_base=med_bot_cap
                        else:
                            rest_bs=sorted(max(p[1] for idx_s in oc['indices'] for p in positions[idx_s]) for oc in w_cl[1:] if oc['indices'])
                            n_d_rest=sum(1 for c in content[1:] if c in 'gjpqy')
                            if n_d_rest>0 and len(rest_bs)>n_d_rest:
                                rest_bs=rest_bs[:-n_d_rest]
                            j_base=statistics.median(rest_bs) if rest_bs else cap_maxy
                        tgt_j_bot=j_base+0.48*low_xh
                        tgt_j_top=j_base-1.55*low_xh
                        if cap_maxy<j_base+0.36*low_xh:
                            dy_j=tgt_j_bot-cap_maxy
                            if cap_miny+dy_j<=j_base-1.38*low_xh:
                                for idx_s in cap_body_idxs:
                                    positions[idx_s]=[(px,py+dy_j) for px,py in positions[idx_s]]
                                cap_cl['body_miny']+=dy_j
                                cap_cl['body_maxy']+=dy_j
                            else:
                                top_j=min(cap_miny,tgt_j_top)
                                sy_j=min(1.55,(tgt_j_bot-top_j)/max(0.5,cap_h))
                                sx_j=sy_j**0.55
                                x0_c=cap_cl['minx']
                                for idx_s in cap_body_idxs:
                                    positions[idx_s]=[(x0_c+(px-x0_c)*sx_j,top_j+(py-cap_miny)*sy_j) for px,py in positions[idx_s]]
                                nb=_cl_box(cap_cl)
                                cap_cl['minx'],cap_cl['maxx'],cap_cl['body_miny'],cap_cl['body_maxy'],cap_cl['w']=nb[0],nb[1],nb[2],nb[3],max(0.05,nb[1]-nb[0])
                    elif low_xh>0.5 and cap_h<1.65*low_xh:
                        sy_cap=min(1.90,(1.82*low_xh)/cap_h)
                        sx_cap=sy_cap**0.72
                        x0_c=cap_cl['minx']
                        for idx_s in cap_body_idxs:
                            positions[idx_s]=[(x0_c+(px-x0_c)*sx_cap,cap_maxy+(py-cap_maxy)*sy_cap) for px,py in positions[idx_s]]
                        cap_cl['maxx']=x0_c+cap_cl['w']*sx_cap
                        cap_cl['w']=max(0.05,cap_cl['maxx']-cap_cl['minx'])
                    elif low_xh>0.5 and cap_h>2.25*low_xh:
                        sy_cap=max(0.68,(2.05*low_xh)/cap_h)
                        sx_cap=sy_cap**0.72
                        x0_c=cap_cl['minx']
                        for idx_s in cap_body_idxs:
                            positions[idx_s]=[(x0_c+(px-x0_c)*sx_cap,cap_maxy+(py-cap_maxy)*sy_cap) for px,py in positions[idx_s]]
                        cap_cl['maxx']=x0_c+cap_cl['w']*sx_cap
                        cap_cl['w']=max(0.05,cap_cl['maxx']-cap_cl['minx'])
                # Targeted lowercase 'j' dot dedup & natural elevated/randomized snap (matching Timothy's 'i')
                if 'j' in content and len(w_cl)>=2:
                    all_w_pts=[p for st in positions for p in st]
                    w_minx_j=min(p[0] for p in all_w_pts)
                    w_span_j=max(0.5,max(p[0] for p in all_w_pts)-w_minx_j)
                    all_word_dots=[
                        i_d for i_d,st_d in enumerate(positions)
                        if (max(p[1] for p in st_d)-min(p[1] for p in st_d))<0.28*core_w
                        and (max(p[0] for p in st_d)-min(p[0] for p in st_d))<0.30*core_w
                    ]
                    max_expected_dots=sum(1 for c in content if c in 'ij.:;!?')
                    med_bot_j=med_bot_cap if med_bot_cap is not None else statistics.median(cl['body_maxy'] for cl in w_cl)
                    j_used=set()
                    for ju in _weighted_desc_xs(content,'j'):
                        cands_jcl=[
                            cl for cl in w_cl
                            if id(cl) not in j_used
                            and (cl['body_maxy']-cl['body_miny'])>=0.55*core_w
                        ]
                        desc_jcl=[cl for cl in cands_jcl if cl['body_maxy']>med_bot_j+0.14*core_w]
                        pool_jcl=desc_jcl or cands_jcl
                        if not pool_jcl:
                            continue
                        jcl=min(
                            pool_jcl,
                            key=lambda cl:abs(((0.5*(cl['minx']+cl['maxx'])-w_minx_j)/w_span_j)-ju),
                        )
                        j_used.add(id(jcl))
                        dot_idxs_j=[
                            idx_s for idx_s in jcl['indices']
                            if (max(p[1] for p in positions[idx_s])-min(p[1] for p in positions[idx_s]))<0.28*core_w
                            and (max(p[0] for p in positions[idx_s])-min(p[0] for p in positions[idx_s]))<0.30*core_w
                        ]
                        stem_idxs_j=[idx_s for idx_s in jcl['indices'] if idx_s not in dot_idxs_j]
                        if not stem_idxs_j or not dot_idxs_j:
                            continue
                        main_j=max(stem_idxs_j,key=lambda i:max(p[1] for p in positions[i])-min(p[1] for p in positions[i]))
                        stem_pts_j=positions[main_j]
                        s_miny_j=min(p[1] for p in stem_pts_j)
                        s_maxy_j=max(p[1] for p in stem_pts_j)
                        s_h_j=max(0.4,s_maxy_j-s_miny_j)
                        top_xs_j=[p[0] for p in stem_pts_j if p[1]<=s_miny_j+0.25*s_h_j]
                        stem_top_x_j=statistics.mean(top_xs_j) if top_xs_j else statistics.mean(p[0] for p in stem_pts_j)
                        xh_j=med_xh_cap if (med_xh_cap is not None and med_xh_cap>0.5) else 0.52*s_h_j
                        tgt_dot_y=s_miny_j-0.54*xh_j
                        def _dot_dist(idx_d):
                            pts_d=positions[idx_d]
                            dx_d=0.5*(min(p[0] for p in pts_d)+max(p[0] for p in pts_d))-stem_top_x_j
                            dy_d=0.5*(min(p[1] for p in pts_d)+max(p[1] for p in pts_d))-tgt_dot_y
                            return dx_d*dx_d+dy_d*dy_d
                        keep_d=min(dot_idxs_j,key=_dot_dist)
                        if len(dot_idxs_j)>1 and (len(all_word_dots)-len(drop_dot_idxs))>max_expected_dots:
                            for extra_d in dot_idxs_j:
                                if extra_d!=keep_d and (len(all_word_dots)-len(drop_dot_idxs))>max_expected_dots:
                                    drop_dot_idxs.add(extra_d)
                            jcl['indices']=[i for i in jcl['indices'] if i not in drop_dot_idxs]
                        d_pts=positions[keep_d]
                        d_xmid=0.5*(min(p[0] for p in d_pts)+max(p[0] for p in d_pts))
                        d_maxy=max(p[1] for p in d_pts)
                        gap_j=s_miny_j-d_maxy
                        dx_j=d_xmid-stem_top_x_j
                        # Leave dots inside Timothy's natural 'i'-like band untouched; gently nudge only outliers
                        if not (0.36*xh_j<=gap_j<=0.80*xh_j and abs(dx_j)<=0.24*xh_j):
                            tgt_gap=self.rng.uniform(0.45,0.64)*xh_j
                            tgt_x=stem_top_x_j+self.rng.uniform(-0.07,0.07)*xh_j
                            dx_snap=0.80*(tgt_x-d_xmid) if abs(dx_j)>0.24*xh_j else 0.0
                            dy_snap=(s_miny_j-tgt_gap-d_maxy) if (gap_j<0.36*xh_j or gap_j>0.80*xh_j) else 0.0
                            if abs(dx_snap)>1e-4 or abs(dy_snap)>1e-4:
                                positions[keep_d]=[(px+dx_snap,py+dy_snap) for px,py in d_pts]
                                nb=_cl_box(jcl)
                                jcl['minx'],jcl['maxx'],jcl['w']=nb[0],nb[1],max(0.05,nb[1]-nb[0])
                # Deadband-preserving soft per-cluster slant damping (leaves |slant - target| <= 0.11 untouched)
                t_slant_w=max(-0.08,min(0.08,-self.style.get('slant',0.0)))
                for cl in w_cl:
                    c_minx,c_maxx,c_miny,c_maxy,c_h,_=_cl_box(cl)
                    if c_h<max(0.8,0.35*core_w):
                        continue
                    c_pts=[p for idx_s in cl['indices'] for p in positions[idx_s]]
                    top_xs=[p[0] for p in c_pts if p[1]<=c_miny+0.30*c_h]
                    bot_xs=[p[0] for p in c_pts if p[1]>=c_maxy-0.30*c_h]
                    if not top_xs or not bot_xs:
                        continue
                    c_sl=(statistics.mean(top_xs)-statistics.mean(bot_xs))/c_h
                    diff_sl=c_sl-t_slant_w
                    if abs(diff_sl)>0.11:
                        excess=diff_sl-math.copysign(0.09,diff_sl)
                        corr=max(-0.18,min(0.18,0.60*excess))
                        mid_y=0.5*(c_miny+c_maxy)
                        for idx_s in cl['indices']:
                            positions[idx_s]=[(px+corr*(py-mid_y),py) for px,py in positions[idx_s]]
                        nb=_cl_box(cl)
                        cl['minx'],cl['maxx'],cl['w']=nb[0],nb[1],max(0.05,nb[1]-nb[0])
                if len(w_cl)>=2:
                    has_cap_init=content[0].isupper()
                    w_shift=[0.0]*len(positions)
                    cum_wx=0.0
                    prev_cl=w_cl[0]
                    for cl_i,curr_cl in enumerate(w_cl[1:],start=1):
                        gap_x=curr_cl['minx']-prev_cl['maxx']
                        is_after_cap=(cl_i==1 and has_cap_init)
                        has_narrow_stem=(prev_cl['w']<0.22*core_w or curr_cl['w']<0.22*core_w)
                        if is_all_caps:
                            min_gap=(0.10 if has_narrow_stem else 0.13)*core_w
                            tgt_gap=(0.15 if has_narrow_stem else 0.19)*core_w
                        elif has_narrow_stem:
                            min_gap=0.075*core_w
                            tgt_gap=0.115*core_w
                        else:
                            min_gap=(0.06 if is_after_cap else 0.035)*core_w
                            tgt_gap=(0.10 if is_after_cap else 0.075)*core_w
                        if gap_x<min_gap:
                            cum_wx+=(tgt_gap-gap_x)
                        for idx_s in curr_cl['indices']:
                            w_shift[idx_s]=cum_wx
                        prev_cl=curr_cl
                    if cum_wx>1e-6:
                        positions=[[(px+sh,py) for px,py in st] for st,sh in zip(positions,w_shift)]
                if drop_dot_idxs:
                    positions=[st for idx_s,st in enumerate(positions) if idx_s not in drop_dot_idxs]

        # 4. Consistent core-height scaling + soft ascender/descender guards + open X spacing
        points=[p for path in positions for p in path]
        minx,miny=min(p[0] for p in points),min(p[1] for p in points)
        maxx,maxy=max(p[0] for p in points),max(p[1] for p in points)
        raw_h=max(maxy-miny,.01)
        ys_all=sorted(p[1] for p in points)
        core_post=max(1.0,ys_all[int(.85*(len(ys_all)-1))]-ys_all[int(.15*(len(ys_all)-1))])
        post_non_tiny=[st for st in positions if (max(p[1] for p in st)-min(p[1] for p in st))>=0.28*core_post] or positions
        post_base_cands=_baseline_strokes(post_non_tiny,lambda st:max(p[1] for p in st))
        post_med_bot=statistics.median(max(p[1] for p in st) for st in post_base_cands)
        post_anchors=[max(p[1] for p in st) for st in post_base_cands if abs(max(p[1] for p in st)-post_med_bot)<=0.30*core_post]
        true_baseline=statistics.median(post_anchors) if post_anchors else post_med_bot

        unit_h=getattr(self.personal_pen,'unit_height',None) if self.personal_pen is not None else None
        ch_single=content.strip()
        is_single_char=(len(ch_single)==1 and ch_single.isalpha())
        if is_single_char and ch_single in 'gjpqyJ':
            if ch_single=='j' and len(positions)>=2:
                main_st=max(positions,key=lambda st:max(p[1] for p in st)-min(p[1] for p in st))
                s_miny=min(p[1] for p in main_st)
                s_maxy=max(p[1] for p in main_st)
                true_baseline=s_miny+0.52*max(0.5,s_maxy-s_miny)
            elif ch_single=='J':
                true_baseline=miny+0.68*max(0.5,maxy-miny)
            else:
                true_baseline=miny+0.52*max(0.5,maxy-miny)
        if unit_h:
            has_asc=any(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789bdfhklt' for c in content)
            stroke_tops=sorted(min(p[1] for p in st) for st in post_non_tiny)
            s_fixed=(height*0.68)/(unit_h*0.56)
            if is_single_char:
                raw_box_h=max(0.8,maxy-miny)
                if ch_single in 'gjpqy':
                    target_h_px=height*0.88
                elif ch_single=='J':
                    target_h_px=height*0.96
                elif ch_single in 'acemnorsuvwxz':
                    target_h_px=height*0.48
                else:
                    target_h_px=height*0.66
                s_meas=target_h_px/raw_box_h
                scale_y=max(0.65*s_fixed,min(1.85*s_fixed,s_meas))
            elif is_all_caps:
                by_x_p=sorted(post_non_tiny,key=lambda st:min(p[0] for p in st))
                p_cls=[]
                for st in by_x_p:
                    sminx,smaxx=min(p[0] for p in st),max(p[0] for p in st)
                    sminy,smaxy=min(p[1] for p in st),max(p[1] for p in st)
                    if not p_cls:
                        p_cls.append({'minx':sminx,'maxx':smaxx,'miny':sminy,'maxy':smaxy})
                    else:
                        prev_p=p_cls[-1]
                        ov=min(prev_p['maxx'],smaxx)-max(prev_p['minx'],sminx)
                        if ov>=0.30*min(max(0.05,prev_p['maxx']-prev_p['minx']),max(0.05,smaxx-sminx)):
                            prev_p['minx']=min(prev_p['minx'],sminx); prev_p['maxx']=max(prev_p['maxx'],smaxx)
                            prev_p['miny']=min(prev_p['miny'],sminy); prev_p['maxy']=max(prev_p['maxy'],smaxy)
                        else:
                            p_cls.append({'minx':sminx,'maxx':smaxx,'miny':sminy,'maxy':smaxy})
                top_ref=stroke_tops[int(0.15*(len(stroke_tops)-1))]
                med_cap_h_post=statistics.median(c['maxy']-c['miny'] for c in p_cls) if p_cls else max(1.0,true_baseline-top_ref)
                s_meas=(height*0.62)/max(1.0,med_cap_h_post)
                scale_y=max(0.72*s_fixed,min(1.38*s_fixed,0.75*s_meas+0.25*s_fixed))
            elif is_numeric or is_short_sym:
                top_ref=statistics.median(stroke_tops) if is_numeric else stroke_tops[int(0.15*(len(stroke_tops)-1))]
                body_h=max(1.0,true_baseline-top_ref)
                target_body_px=height*(0.62 if (is_numeric or has_asc) else 0.40)
                s_meas=target_body_px/body_h
                scale_y=max(0.65*s_fixed,min(1.48*s_fixed,0.72*s_meas+0.28*s_fixed))
            else:
                n_low_body=sum(1 for c in content if c in 'aceimnorsuvwxz')
                if n_low_body>=2 and len(post_base_cands)>=2:
                    med_body_xh=self._measure_paths_xh(positions,content)
                    if med_body_xh<=0.5:
                        n_tall_all=sum(1 for c in content if c.isupper() or c in 'bdfhkltgjpqy')
                        bc_hs=sorted(max(p[1] for p in st)-min(p[1] for p in st) for st in post_base_cands)
                        drop_t=min(len(bc_hs)-1,round(len(bc_hs)*n_tall_all/max(1,n_low_body+n_tall_all))) if (n_tall_all>0 and len(bc_hs)>1) else 0
                        med_body_xh=statistics.median(bc_hs[:-drop_t] if drop_t>0 else bc_hs)
                    s_xh=(height*0.39)/max(1.0,med_body_xh)
                    scale_y=max(0.65*s_fixed,min(1.60*s_fixed,0.82*s_xh+0.18*s_fixed))
                else:
                    top_ref=stroke_tops[int(0.15*(len(stroke_tops)-1))] if has_asc else statistics.median(stroke_tops)
                    body_h=max(1.0,true_baseline-top_ref)
                    target_body_px=height*(0.64 if has_asc else 0.39)
                    s_meas=target_body_px/body_h
                    scale_y=max(0.92*s_fixed,min(1.08*s_fixed,0.25*s_meas+0.75*s_fixed))
        else:
            body_h=max(1.0,true_baseline-ys_all[int(.12*(len(ys_all)-1))])
            scale_y=(height*0.58)/body_h
            scale_y=min(height*1.35/raw_h,max(height*0.50/raw_h,scale_y))

        eff_row=row_spacing if (row_spacing and height<=row_spacing*1.05) else None
        max_asc_px=(eff_row-4.0) if eff_row is not None else (height*0.95)
        if (true_baseline-miny)*scale_y>max_asc_px and (true_baseline-miny)>1e-6:
            asc_thresh=true_baseline-(max_asc_px*0.78)/scale_y
            max_asc_units=max_asc_px/scale_y
            top_cap=true_baseline-max_asc_units
            if asc_thresh>miny+1e-6:
                asc_ratio=(max_asc_units*0.22)/(asc_thresh-miny)
                positions=[[(px,(asc_thresh-(asc_thresh-py)*asc_ratio) if py<asc_thresh else py) for px,py in st] for st in positions]
                miny=top_cap

        if eff_row is not None:
            max_desc_px=eff_row*(0.26 if getattr(self,'_in_single_line_math',False) else 0.32)
        elif row_spacing and height>row_spacing*1.05:
            # Heading 1 ruled line above body text: keep descenders (g/j/p/q/y) clear of next line's ascenders
            max_desc_px=min(row_spacing*0.26,height*0.32)
        else:
            max_desc_px=height*(0.44 if (is_single_char and ch_single in 'gjpqyJ') else 0.38)
        if (maxy-true_baseline)*scale_y>max_desc_px and (maxy-true_baseline)>1e-6:
            max_desc=max_desc_px/scale_y
            ratio=max_desc/(maxy-true_baseline)
            positions=[[(px,(true_baseline+(py-true_baseline)*ratio) if py>true_baseline else py) for px,py in st] for st in positions]

        raw_w=max(maxx-minx,.01)
        is_numeric=any(c.isdigit() for c in content) and all(c in '0123456789.-,' for c in content)
        if is_single_char:
            scale_x=scale_y
        elif is_all_caps:
            scale_x=scale_y*1.04
            eff_chars=sum(0.55 if c=='I' else (1.28 if c in 'MW' else 1.12) for c in content)
            if raw_w>0.5 and eff_chars>0.5:
                ideal_adv=eff_chars*height*0.48
                cur_adv=raw_w*scale_x
                lo_band,hi_band=0.88*ideal_adv,1.16*ideal_adv
                if cur_adv<lo_band:
                    target_adv=cur_adv+0.72*(lo_band-cur_adv)
                    scale_x=max(0.92*scale_y,min(1.08*scale_y,target_adv/raw_w))
                elif cur_adv>hi_band:
                    target_adv=cur_adv-0.70*(cur_adv-hi_band)
                    scale_x=max(0.92*scale_y,min(1.08*scale_y,target_adv/raw_w))
            min_adv=eff_chars*height*0.40
            if raw_w*scale_x<min_adv and raw_w>0.5:
                scale_x=min(scale_y*1.08,min_adv/raw_w)
        else:
            scale_x=scale_y*(1.16 if is_numeric else 1.12)
            eff_chars=sum(0.55 if c in "iljt1I.,!|'-" else (1.25 if c in 'mwMW' else 1.0) for c in content)
            if not is_numeric and len(content)>=3 and raw_w>0.5 and eff_chars>0.5:
                ideal_adv=eff_chars*height*0.43
                cur_adv=raw_w*scale_x
                lo_band,hi_band=0.86*ideal_adv,1.14*ideal_adv
                if cur_adv<lo_band:
                    target_adv=cur_adv+0.70*(lo_band-cur_adv)
                    scale_x=max(0.88*scale_y,min(1.32*scale_y,target_adv/raw_w))
                elif cur_adv>hi_band:
                    target_adv=cur_adv-0.70*(cur_adv-hi_band)
                    scale_x=max(0.88*scale_y,min(1.32*scale_y,target_adv/raw_w))
            min_adv=eff_chars*height*(0.42 if is_numeric else 0.36)
            if raw_w*scale_x<min_adv and raw_w>0.5:
                scale_x=min(scale_y*(1.35 if is_numeric else 1.32),min_adv/raw_w)

        scaled_paths=[[((px-minx)*scale_x,(py-miny)*scale_y) for px,py in path] for path in positions]
        if content.strip()=='-':
            baseline_y=(maxy-miny)*scale_y*0.5+height*0.30
        else:
            baseline_y=(true_baseline-miny)*scale_y
        return scaled_paths,raw_w*scale_x,baseline_y

    def neural(self,content,height):
        paths,advance,_=self._neural_aligned(content,height)
        return paths,advance

    @staticmethod
    def _math_baseline_offset(tokens, height):
        non_rule = [t for t in (tokens or []) if not t.get('rule') and t.get('height', 0) > 0]
        if not non_rule:
            return height * 0.76
        max_h = max(t['height'] for t in non_rule)
        med_h = statistics.median(t['height'] for t in non_rule)
        main = [t for t in non_rule if t['height'] >= 0.72 * max_h and t['height'] <= 1.35 * max(med_h, 1.0)]
        if not main:
            main = [t for t in non_rule if t['height'] >= 0.72 * max_h] or non_rule
        return float(statistics.median(t['y'] + t['height'] * 0.76 for t in main))

    def glyph(self,char,x,y,width,height,row_spacing=None):
        super_map={'⁰':'0','¹':'1','²':'2','³':'3','⁴':'4','⁵':'5','⁶':'6','⁷':'7','⁸':'8','⁹':'9','ⁿ':'n','⁻':'-','⁺':'+','ⁱ':'i'}
        sub_map={'₀':'0','₁':'1','₂':'2','₃':'3','₄':'4','₅':'5','₆':'6','₇':'7','₈':'8','₉':'9','ᵢ':'i','ⱼ':'j','ₓ':'x','ₙ':'n'}
        if char in super_map:
            self.glyph(super_map[char],x,y-height*0.10,max(4.0,width*0.95),height*0.62,row_spacing=row_spacing)
            return
        if char in sub_map:
            self.glyph(sub_map[char],x,y+height*0.38,max(4.0,width*0.95),height*0.62,row_spacing=row_spacing)
            return
        if char == '.':
            sh=height*0.13; sy=y+height*0.63; sw=min(width,height*0.13)
            sx=x+0.5*(width-sw)
            for path in self._period_dot_paths():
                self.emit(path,sx,sy,sw,sh,variation=False)
            return
        tall_delim = char in ('(',')','[',']','{','}','|') and height > max(1.0, width) * 2.2
        personal_raw=None if tall_delim else marks.personal_paths(self.store,self.profile,char,self.rng)
        if personal_raw:
            sx,sy,sw,sh=x,y,width,height
            if char==',':
                sh=height*0.28; sy=y+height*0.72; sw=min(width,height*0.26)
            elif char=='.':
                sh=height*0.14; sy=y+height*0.66; sw=min(width,height*0.18)
            elif char==':':
                sh=height*0.46; sy=y+height*0.30; sw=min(width,height*0.24)
            elif char==';':
                sh=height*0.54; sy=y+height*0.34; sw=min(width,height*0.26)
            elif char in ('·','∘','•'):
                sh=height*0.16; sy=y+height*0.42; sw=min(width,height*0.20)
            elif char in ('°','′'):
                sh=height*0.30; sy=y+height*0.04; sw=min(width,height*0.26)
            elif char in ('x','α','ε','π','σ','τ','ω','ν','κ','υ','~','∼'):
                sh=height*0.50; sy=y+height*0.28; sw=width
            elif char in ('γ','μ','ρ','φ','ϕ','η','ζ'):
                sh=height*0.70; sy=y+height*0.28; sw=width
            elif char in ('(',')','[',']','{','}'):
                sh=height*0.72; sy=y+height*0.04; sw=width
            elif char in ('⇒','⇔','←','→','↔','≈','≤','≥','≠','≡','±','⊂','⊆','⊃','⊇','∈','∉','∧','∨','∩','∪','∴','∵','=','+','-','−','×'):
                sh=height*0.54; sy=y+height*0.16; sw=width
            else:
                sh=height*0.80; sy=y+height*0.04; sw=width
            sx=x+0.5*(width-sw)
            personal=marks.personal_paths(self.store,self.profile,char,self.rng,target_w=sw,target_h=sh) or personal_raw
            for path in personal:self.emit(path,sx,sy,sw,sh,variation_override=None)
            return
        elif (not tall_delim) and char in CHARS and not char.isspace() and (char.isalnum() or marks.symbol_paths(char) is None):
            paths,advance,ink_bl=self._neural_aligned(char,height,row_spacing=row_spacing)
            factor=min(1.0,(width*1.25)/max(advance,.01))
            paths=marks.humanize_neural_paths(paths,self.rng,self.style,self.dynamics,allow_tilt=self.spec['paper']['style']!='lined',subtle=True)
            draw_x=x+max(0.0,0.5*(width-advance*factor))
            target_bl=y+height*0.76
            draw_y=max(y-height*0.10,min(y+height*0.90,target_bl-ink_bl*factor))
            sw=self.style.get('width',1.15)*max(0.78,min(1.15,(height/18.0)**0.55))
            for path in paths:self.emit(path,draw_x,draw_y,factor,factor,variation=False,stroke_width=sw)
            return
        else:
            paths=marks.symbol_paths(char)
            if paths is None:
                raise InvalidInput(f'Add a labeled reference for the symbol “{char}” to generate this equation.')
            var_ovr=min(0.45,self.style.get('variation',0.65)*0.72)
            if char not in CHARS:
                warning=f'Provisional symbol: {char}. Add your own example to refine its shape.'
                if warning not in self.warnings:self.warnings.append(warning)
        if not tall_delim and char in '()[]{}':
            for path in paths:self.emit(path,x,y+height*0.04,width,height*0.72,variation_override=var_ovr)
        else:
            for path in paths:self.emit(path,x,y,width,height,variation_override=var_ovr)

    def _emit_math_tokens(self,tokens,base_x,y,scale,overshoot,row_spacing=None):
        consumed_rules=set()
        paired_rules={}
        for idx_s,tok in enumerate(tokens):
            if tok['rule'] or tok['text'].strip()!='√':
                continue
            sx,sy=base_x+tok['x']*scale,y+tok['y']*scale
            sw,sh=max(.8,tok['width']*scale),max(1,tok['height']*scale)
            best_r=None
            for idx_r,rtok in enumerate(tokens):
                if idx_r in consumed_rules or not rtok['rule']:
                    continue
                rx,ry=base_x+rtok['x']*scale,y+rtok['y']*scale
                rw=max(.8,rtok['width']*scale)
                if (sx+sw*0.40)<=rx<=(sx+sw+8.0) and (sy-4.0)<=ry<=(sy+sh*0.30) and rw>1.0:
                    if best_r is None or abs(rx-(sx+sw))<abs((base_x+tokens[best_r]['x']*scale)-(sx+sw)):
                        best_r=idx_r
            if best_r is not None:
                consumed_rules.add(best_r)
                paired_rules[idx_s]=best_r
        sqrt_var=min(0.45,self.style.get('variation',0.65)*0.72)
        for idx_t,token in enumerate(tokens):
            self.check()
            if idx_t in consumed_rules:
                continue
            x,top=base_x+token['x']*scale,y+token['y']*scale
            w,h=max(.8,token['width']*scale),max(1,token['height']*scale)
            if idx_t in paired_rules:
                rtok=tokens[paired_rules[idx_t]]
                rx,ry=base_x+rtok['x']*scale,y+rtok['y']*scale
                rw=max(.8,rtok['width']*scale)
                rule_right=max(x+w*0.95,rx+rw)
                bar_y=min(top+0.22*h,max(top,ry))
                if not marks.personal_paths(self.store,self.profile,'√',self.rng):
                    warning='Provisional symbol: √. Add your own example to refine its shape.'
                    if warning not in self.warnings:self.warnings.append(warning)
                radical=marks.polyline([
                    (x+0.04*w,top+0.55*h),(x+0.18*w,top+0.48*h),
                    (x+0.38*w,top+0.92*h),(x+0.66*w,bar_y),
                    (rule_right,bar_y),(rule_right+1.5,bar_y+2.2),
                ])
                self.emit(radical,0,0,variation=True,pin=False,overshoot=overshoot*0.4,variation_override=sqrt_var)
                continue
            if token['rule']:
                self.emit(marks.line((0,0),(w,0)),x,top,pin=False,overshoot=overshoot)
            else:
                value=token['text'].strip()
                if len(value)>=2 and all(c in CHARS and not c.isspace() for c in value):
                    self.write_run(value,x,top,h,w,baseline_y=top+h*0.76,row_spacing=row_spacing,center=True)
                else:
                    for index,char in enumerate(value):
                        self.glyph(char,x+w*index/max(1,len(value)),top,w/max(1,len(value)),h,row_spacing=row_spacing)

    def _body_line_step(self):
        body_size=self.style.get('height',18)
        is_lined=self.spec['paper']['style']=='lined'
        rule=self.spec['paper']['spacing']
        step=max(rule,body_size*(1.32 if is_lined else 1.48))
        if is_lined or (self.spec['paper']['style']=='grid' and step<=28):
            step=math.ceil(step/rule)*rule
        return step

    def _prepare_luhman_word(self,word,size,row_spacing,allow_tilt,variation):
        bl_jit=(self.rng.uniform(-0.55,0.55)*variation if allow_tilt else 0.0)
        lead_p,pieces,trail_p=self._split_word_punct_pieces(word)
        piece_recs=[]
        for piece in pieces:
            is_sym_piece=(len(piece)==1 and piece in self._INTERNAL_PUNCT and self._has_prose_sym(piece))
            if is_sym_piece or (len(piece)==1 and piece not in CHARS and self._has_prose_sym(piece)):
                pw,ph,dy_bl,gb,ga=self._punct_metrics(piece,size)
                p_paths,var_ovr=self._prose_sym_paths(piece,pw,ph)
                piece_recs.append(('punct',piece,p_paths,(pw,ph,dy_bl,gb,ga,var_ovr),0.0))
            else:
                paths,advance,ink_bl=self._neural_aligned(piece,size,row_spacing=row_spacing)
                paths=marks.humanize_neural_paths(paths,self.rng,self.style,self.dynamics,allow_tilt=allow_tilt,subtle=True)
                ren_xh=self._measure_paths_xh(paths,piece) if (len(piece)>=3 and any(c.islower() for c in piece) and all(c.isalpha() for c in piece)) else 0.0
                piece_recs.append(('word',piece,paths,(advance,ink_bl),ren_xh))
        tw=0.0
        for ch in lead_p:
            pw,_,_,gb,ga=self._punct_metrics(ch,size); tw+=gb+pw+ga
        for kind,_,_,meta_p,_ in piece_recs:
            if kind=='punct':
                pw,_,_,gb,ga=meta_p[:5]; tw+=gb+pw+ga
            else:
                tw+=meta_p[0]
        for ch in trail_p:
            pw,_,_,gb,ga=self._punct_metrics(ch,size); tw+=gb+pw+ga
        return (lead_p,piece_recs,trail_p,bl_jit,tw)

    def _emit_luhman_line(self,word_items,gaps,x,target_bl,size,max_width):
        sw=self.style.get('width',1.15)*max(0.78,min(1.15,(size/18.0)**0.55))
        # Sentence-level alpha word x-height harmonization before width fitting
        line_xhs=[xh for _,precs,_,_,_ in word_items for kind,_,_,_,xh in precs if kind=='word' and xh>1.0]
        if len(line_xhs)>=2:
            line_med_xh=statistics.median(line_xhs)
            for _,precs,_,_,_ in word_items:
                for pi,rec in enumerate(precs):
                    kind,piece,paths,meta_p,ren_xh=rec
                    if kind!='word' or ren_xh<=1.0:
                        continue
                    if ren_xh<0.88*line_med_xh or ren_xh>1.12*line_med_xh:
                        w_sc=max(0.75,min(1.38,(0.20*ren_xh+0.80*line_med_xh)/ren_xh))
                        adv_p,ibl_p=meta_p
                        new_paths=[[(px*w_sc,py*w_sc) for px,py in st] for st in paths]
                        precs[pi]=(kind,piece,new_paths,(adv_p*w_sc,ibl_p*w_sc),ren_xh*w_sc)
        # Compute total line width including peeled punctuation & clearances
        word_widths=[]
        for lead_p,precs,trail_p,_,_ in word_items:
            tw=0.0
            for ch in lead_p:
                pw,_,_,gb,ga=self._punct_metrics(ch,size); tw+=gb+pw+ga
            for kind,_,_,meta_p,_ in precs:
                if kind=='punct':
                    pw,_,_,gb,ga=meta_p[:5]; tw+=gb+pw+ga
                else:
                    tw+=meta_p[0]
            for ch in trail_p:
                pw,_,_,gb,ga=self._punct_metrics(ch,size); tw+=gb+pw+ga
            word_widths.append(tw)
        total_w=sum(word_widths)+sum(gaps)
        line_scale=min(1.0,max_width/max(total_w,.01)) if total_w>max_width else 1.0
        cx=x
        for idx_w,(lead_p,precs,trail_p,bl_jit,_) in enumerate(word_items):
            word_bl=target_bl+bl_jit
            for ch in lead_p:
                pw,ph,dy_bl,gb,ga=self._punct_metrics(ch,size)
                p_paths,var_ovr=self._prose_sym_paths(ch,pw,ph)
                cx+=gb*line_scale
                if p_paths:
                    for path in p_paths:
                        self.emit(path,cx,(word_bl-1.2)+dy_bl*line_scale,pw*line_scale,ph*line_scale,variation=(ch!='.'),variation_override=var_ovr,stroke_width=sw)
                cx+=(pw+ga)*line_scale
            for kind,piece_txt,paths,meta_p,_ in precs:
                if kind=='punct':
                    pw,ph,dy_bl,gb,ga,var_ovr=meta_p
                    cx+=gb*line_scale
                    if paths:
                        for path in paths:
                            self.emit(path,cx,(word_bl-1.2)+dy_bl*line_scale,pw*line_scale,ph*line_scale,variation=(piece_txt!='.'),variation_override=var_ovr,stroke_width=sw)
                    cx+=(pw+ga)*line_scale
                else:
                    adv_p,ibl_p=meta_p
                    draw_y=(word_bl-1.2)-ibl_p*line_scale
                    for path in paths:
                        self.emit(path,cx,draw_y,line_scale,line_scale,variation=False,stroke_width=sw)
                    cx+=adv_p*line_scale
            for ch in trail_p:
                pw,ph,dy_bl,gb,ga=self._punct_metrics(ch,size)
                p_paths,var_ovr=self._prose_sym_paths(ch,pw,ph)
                cx+=gb*line_scale
                if p_paths:
                    for path in p_paths:
                        self.emit(path,cx,(word_bl-1.2)+dy_bl*line_scale,pw*line_scale,ph*line_scale,variation=(ch!='.'),variation_override=var_ovr,stroke_width=sw)
                cx+=(pw+ga)*line_scale
            if idx_w<len(gaps):
                cx+=gaps[idx_w]*line_scale
        return cx-x

    def write_run(self,content,x,y,size=18,max_width=690,baseline_y=None,row_spacing=None,center=False):
        if not content.strip():return 0.0
        # Inline $...$ LaTeX segments inside prose, table cells, or labels
        if '$' in content and re.search(r'(?<!\\)\$[^$\n]+?\$',content):
            from .math_layout import measure_latex
            start_x=x
            rem_w=max_width
            cur_bl=baseline_y if baseline_y is not None else (y+size*0.74)
            parts=re.split(r'(\$[^$\n]+?\$)',content)
            for p_i,part in enumerate(parts):
                if not part:continue
                if len(part)>=3 and part.startswith('$') and part.endswith('$'):
                    measured=measure_latex(part[1:-1],base_size=size*1.05)
                    sc=min(1.0,rem_w/max(1.0,measured['width']))
                    inline_single=(row_spacing is not None and not is_multiline_math({'latex':part[1:-1],**measured}))
                    if inline_single:
                        raw_bl=self._math_baseline_offset(measured['tokens'],measured['height'])
                        raw_desc=max(0.0,measured['height']-raw_bl)
                        sc=min(sc,(row_spacing*0.76)/max(1.0,raw_bl))
                        if raw_desc>1.0:
                            sc=min(sc,(row_spacing*0.28)/raw_desc)
                        top_y=cur_bl-raw_bl*sc
                        prev_flag=getattr(self,'_in_single_line_math',False)
                        self._in_single_line_math=True
                        try:
                            self._emit_math_tokens(measured['tokens'],x,top_y,sc,self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)*.4,row_spacing=row_spacing)
                        finally:
                            self._in_single_line_math=prev_flag
                    else:
                        mh=measured['height']*sc
                        top_y=cur_bl-mh*0.62 if mh>size*1.4 else (cur_bl-mh*0.76)
                        self._emit_math_tokens(measured['tokens'],x,top_y,sc,self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)*.4)
                    mw=measured['width']*sc
                    next_part=next((np_ for np_ in parts[p_i+1:] if np_),'')
                    adv=mw+(size*0.03 if (next_part and next_part[0] in '-,.!?:;)]') else size*0.10)
                elif part.strip():
                    lead_sp=len(part)-len(part.lstrip(' '))
                    trail_sp=len(part)-len(part.rstrip(' '))
                    if lead_sp:
                        sp_w=min(rem_w,size*0.48*lead_sp)
                        x+=sp_w;rem_w=max(1.0,rem_w-sp_w)
                    w_adv=self.write_run(part.strip(),x,y,size,rem_w,baseline_y=cur_bl,row_spacing=row_spacing)
                    adv=w_adv+size*0.48*trail_sp
                else:
                    adv=min(rem_w,size*0.48*len(part))
                x+=adv
                rem_w=max(1.0,rem_w-adv)
            return x-start_x
        # Handle combining macron (e.g. x̄) cleanly
        if '\u0304' in content:
            start_x=x
            rem_w=max_width
            cur_bl=baseline_y if baseline_y is not None else (y+size*0.74)
            idx=0
            while idx<len(content):
                if idx+1<len(content) and content[idx+1]=='\u0304':
                    base_ch=content[idx]
                    adv=self.write_run(base_ch,x,y,size,rem_w,baseline_y=cur_bl,row_spacing=row_spacing)
                    bar_y=cur_bl-size*0.72
                    self.emit(marks.line((x+1.0,bar_y),(x+max(size*0.42,adv-1.0),bar_y)),0,0,pin=False,overshoot=0.4)
                    x+=adv
                    rem_w=max(1.0,rem_w-adv)
                    idx+=2
                else:
                    j=idx
                    while j<len(content) and not (j+1<len(content) and content[j+1]=='\u0304'):
                        j+=1
                    seg=content[idx:j]
                    adv=self.write_run(seg,x,y,size,rem_w,baseline_y=cur_bl,row_spacing=row_spacing) if seg.strip() else min(rem_w,size*0.35*len(seg))
                    x+=adv
                    rem_w=max(1.0,rem_w-adv)
                    idx=j
            return x-start_x
        if len(content)==1 and content in self._PUNCT_TABLE_CHARS and self._has_prose_sym(content):
            pw,ph,dy_bl,gb,ga=self._punct_metrics(content,size)
            p_paths,var_ovr=self._prose_sym_paths(content,pw,ph)
            target_bl=baseline_y if baseline_y is not None else (y+size*0.74)
            sw=self.style.get('width',1.15)*max(0.78,min(1.15,(size/18.0)**0.55))
            if p_paths:
                for path in p_paths:
                    self.emit(path,x+gb,(target_bl-1.2)+dy_bl,pw,ph,variation=(content!='.'),variation_override=var_ovr,stroke_width=sw)
            return min(max_width,gb+pw+ga)
        personal=marks.personal_paths(self.store,self.profile,content,self.rng)
        if personal:
            w=min(max_width,size*len(content)*.55)
            draw_y=(baseline_y-size) if baseline_y is not None else y
            for path in personal:self.emit(path,x,draw_y,w,size)
            return w
        unsupported=[c for c in content if c not in CHARS]
        if not unsupported:
            allow_tilt=self.spec['paper']['style']!='lined'
            variation=self.style.get('variation',.65)
            self._ensure_personal_pen()
            # Word-by-word synthesis for personal Luhman pen gives consistent x-height, peeled punctuation & even spacing
            if self.personal_pen is not None and getattr(self.personal_pen,'is_luhman',False):
                words=[w for w in content.split(' ') if w]
                if len(words)>1 or any(self._split_word_punct_pieces(w)[0] or self._split_word_punct_pieces(w)[2] or len(self._split_word_punct_pieces(w)[1])>1 for w in words):
                    target_bl=baseline_y if baseline_y is not None else (y+size*.74)
                    word_items=[self._prepare_luhman_word(word,size,row_spacing,allow_tilt,variation) for word in words]
                    gaps=[size*(.66+self.rng.uniform(-.04,.05)*variation) for _ in range(max(0,len(words)-1))]
                    return self._emit_luhman_line(word_items,gaps,x,target_bl,size,max_width)
            # Balanced 16-24 char phrase windowing for base NeuralPen fallback
            if len(content)>26 and ' ' in content:
                target_len=max(16,min(24,math.ceil(len(content)/max(2,round(len(content)/20)))))
                words=content.split(' ')
                chunks,buf=[],''
                for w in words:
                    cand=(buf+' '+w).strip()
                    if buf and len(cand)>target_len:
                        chunks.append(buf);buf=w
                    else:
                        buf=cand
                if buf:chunks.append(buf)
                if len(chunks)>1:
                    cx=x
                    rem=max_width
                    target_bl=baseline_y if baseline_y is not None else (y+size*.74)
                    for chunk in chunks:
                        used_w=self.write_run(chunk,cx,y,size,rem,baseline_y=target_bl,row_spacing=row_spacing)
                        gap=size*(.54+self.rng.uniform(-.04,.06)*variation)
                        cx+=used_w+gap
                        rem=max(8,max_width-(cx-x))
                        if rem<=12:break
                    return cx-x
            paths,advance,ink_bl=self._neural_aligned(content,size,row_spacing=row_spacing)
            scale=min(1,max_width/max(advance,.01))
            paths=marks.humanize_neural_paths(paths,self.rng,self.style,self.dynamics,allow_tilt=allow_tilt,subtle=True)
            draw_x=(x+max(0.0,0.45*(max_width-advance*scale))) if center else x
            draw_y=((baseline_y-1.2)-ink_bl*scale) if baseline_y is not None else y
            sw=self.style.get('width',1.15)*max(0.78,min(1.15,(size/18.0)**0.55))
            for path in paths:self.emit(path,draw_x,draw_y,scale,scale,variation=False,stroke_width=sw)
            return advance*scale
        # Split only at unsupported symbols; letter connections within each run remain generative.
        start_x=x
        portions=re.findall(r'['+re.escape(CHARS)+r']+|[^'+re.escape(CHARS)+r']',content)
        for portion in portions:
            if len(portion)==1 and portion not in CHARS:
                pad=size*.12
                sym_w=min(max_width,size*.58)
                mid_op = portion in '=+-×÷<>≤≥≠≈≡→←↔⇒⇐⇔±∓·∘'
                sym_h = size * (0.68 if mid_op else 0.86)
                sym_y=(baseline_y-size*(0.70 if mid_op else 0.86)) if baseline_y is not None else y
                self.glyph(portion,x+pad,sym_y,max(4.0,sym_w-pad),sym_h)
                portion_width=sym_w+pad
            elif portion.strip():
                lead_sp=len(portion)-len(portion.lstrip(' '))
                trail_sp=len(portion)-len(portion.rstrip(' '))
                if lead_sp:
                    sp_w=min(max_width,size*0.48*lead_sp)
                    x+=sp_w
                    max_width=max(1,max_width-sp_w)
                w_adv=self.write_run(portion.strip(),x,y,size,max_width,baseline_y=baseline_y,row_spacing=row_spacing)
                portion_width=w_adv+size*0.48*trail_sp
            else:
                portion_width=min(max_width,size*.48*len(portion))
            x+=portion_width
            max_width=max(1,max_width-portion_width)
        return x-start_x

    def paragraph(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        base_x=slot.x
        avail_w=slot.width
        is_heading=(block['kind']=='heading')
        size=self.style.get('height',18)*(1.45 if is_heading else 1)
        is_lined=self.spec['paper']['style']=='lined'
        rule=self.spec['paper']['spacing']
        body_step=self._body_line_step()
        spacing=max(rule,size*(1.32 if is_lined else 1.48))
        if is_lined:
            self.y=74+math.ceil(max(0,self.y-74)/rule)*rule
            spacing=math.ceil(spacing/rule)*rule
        elif self.spec['paper']['style']=='grid' and spacing<=28:
            spacing=math.ceil(spacing/rule)*rule
        heading_end_step=body_step if is_lined else max(body_step,size*1.15)
        use_jit=(not is_lined) and avail_w>=500.0
        variation=self.style.get('variation',.65)
        margin_jit=self.layout_style.get('margin_jitter',4.0)*variation if use_jit else 0.0
        line_jit=0.0 if is_lined else self.layout_style.get('line_spacing_jitter',2.0)*variation
        line_avail_w=max(40.0,avail_w-(margin_jit if use_jit else 0.0))
        row_sp=rule if self.spec['paper']['style'] in ('lined','grid') else None
        allow_tilt=not is_lined
        self._prefetch_luhman_words([block['text']])
        use_luhman=(self.personal_pen is not None and getattr(self.personal_pen,'is_luhman',False))

        raw_paras=normalize_pseudocode_indentation(block['text'].split('\n'))
        active_num=getattr(self,'_active_item_num',None)
        if active_num is None:
            for rp in raw_paras:
                if rp.strip():
                    active_num=extract_item_number(rp)
                    break

        p_idx=0
        n_paras=len(raw_paras)
        while p_idx<n_paras:
            paragraph=raw_paras[p_idx]
            if not paragraph.strip():
                k_empty=0
                while p_idx<n_paras and not raw_paras[p_idx].strip():
                    k_empty+=1
                    p_idx+=1
                if p_idx>=n_paras:
                    break
                next_num=extract_item_number(raw_paras[p_idx])
                if next_num is not None and active_num is not None and next_num!=active_num:
                    self.y+=min(1,k_empty)*spacing
                    active_num=next_num
                elif active_num is not None:
                    pass
                else:
                    self.y+=min(1,k_empty)*spacing
                continue

            para_num=extract_item_number(paragraph)
            if para_num is not None:
                active_num=para_num
            is_last_para=all(not rp.strip() for rp in raw_paras[p_idx+1:])
            p_idx+=1

            can_measure=(
                use_luhman
                and '$' not in paragraph
                and '\u0304' not in paragraph
                and all(c in CHARS or self._has_prose_sym(c) for c in paragraph)
            )
            lead_ws,num_tok,post_sp,num_body=split_numbered_indent(paragraph)
            if can_measure:
                if num_tok is not None:
                    lead_w=len(lead_ws)*size*.55
                    num_item=self._prepare_luhman_word(num_tok,size,row_sp,allow_tilt,variation)
                    num_col_w=max(size*1.15,num_item[4]+size*0.50)
                    extra_indent_w=max(0.0,min(max(0.0,line_avail_w-80.0-lead_w-num_col_w),(post_sp-1)*size*0.48))
                    body_off=lead_w+num_col_w+extra_indent_w
                    body_avail_w=max(40.0,line_avail_w-body_off)
                    words=[w for w in num_body.split(' ') if w]
                    if not words:
                        continue
                    prepared=[self._prepare_luhman_word(w,size,row_sp,allow_tilt,variation) for w in words]
                    packed=[]
                    cur_items,cur_gaps,cur_w=[],[],0.0
                    for item in prepared:
                        w_px=item[4]
                        if not cur_items:
                            cur_items.append(item)
                            cur_w=w_px
                        else:
                            gap=size*(.66+self.rng.uniform(-.04,.05)*variation)
                            if cur_w+gap+w_px<=body_avail_w:
                                cur_gaps.append(gap)
                                cur_items.append(item)
                                cur_w+=gap+w_px
                            else:
                                packed.append((cur_items,cur_gaps,len(packed)==0))
                                cur_items=[item]
                                cur_gaps=[]
                                cur_w=w_px
                    if cur_items:
                        packed.append((cur_items,cur_gaps,len(packed)==0))
                    for l_i,(w_items,w_gaps,is_first) in enumerate(packed):
                        self.check()
                        is_last_line=(is_last_para and l_i==len(packed)-1)
                        step=heading_end_step if (is_heading and is_last_line) else spacing
                        self.ensure_line_space(step if not is_heading else spacing)
                        dx=self.rng.uniform(-margin_jit*.5,margin_jit) if margin_jit else 0.0
                        dy=self.rng.uniform(-line_jit*.4,line_jit*.6) if line_jit else 0.0
                        target_bl=self.y if is_lined else (self.y-size*.15+dy)
                        if is_first:
                            self._emit_luhman_line([num_item],[],max(24.0,base_x+dx+lead_w),target_bl,size,max(40.0,num_col_w))
                        start_x=max(24.0,base_x+dx+body_off)
                        self._emit_luhman_line(w_items,w_gaps,start_x,target_bl,size,max(40.0,avail_w-dx-body_off))
                        self.y+=step+(self.rng.uniform(-line_jit*.35,line_jit*.35) if line_jit else 0.0)
                else:
                    indent=len(lead_ws)
                    indent_w=indent*size*.55
                    words=[w for w in paragraph.lstrip(' ').split(' ') if w]
                    if not words:
                        continue
                    prepared=[self._prepare_luhman_word(w,size,row_sp,allow_tilt,variation) for w in words]
                    packed=[]
                    cur_items,cur_gaps,cur_w=[],[],indent_w
                    for item in prepared:
                        w_px=item[4]
                        if not cur_items:
                            cur_items.append(item)
                            cur_w+=w_px
                        else:
                            gap=size*(.66+self.rng.uniform(-.04,.05)*variation)
                            if cur_w+gap+w_px<=line_avail_w:
                                cur_gaps.append(gap)
                                cur_items.append(item)
                                cur_w+=gap+w_px
                            else:
                                packed.append((cur_items,cur_gaps,len(packed)==0))
                                cur_items=[item]
                                cur_gaps=[]
                                cur_w=indent_w+w_px
                    if cur_items:
                        packed.append((cur_items,cur_gaps,len(packed)==0))
                    for l_i,(w_items,w_gaps,is_first) in enumerate(packed):
                        self.check()
                        is_last_line=(is_last_para and l_i==len(packed)-1)
                        step=heading_end_step if (is_heading and is_last_line) else spacing
                        self.ensure_line_space(step if not is_heading else spacing)
                        dx=self.rng.uniform(-margin_jit*.5,margin_jit) if margin_jit else 0.0
                        dy=self.rng.uniform(-line_jit*.4,line_jit*.6) if line_jit else 0.0
                        lead_off=indent_w
                        start_x=max(24.0,base_x+dx+lead_off)
                        target_bl=self.y if is_lined else (self.y-size*.15+dy)
                        self._emit_luhman_line(w_items,w_gaps,start_x,target_bl,size,max(40.0,avail_w-dx-lead_off))
                        self.y+=step+(self.rng.uniform(-line_jit*.35,line_jit*.35) if line_jit else 0.0)
            else:
                if num_tok is not None:
                    lead_w=len(lead_ws)*size*.55
                    num_est_w=max(size*1.15,len(num_tok)*size*0.58+size*0.50)
                    extra_indent_w=max(0.0,min(max(0.0,line_avail_w-80.0-lead_w-num_est_w),(post_sp-1)*size*0.48))
                    body_off=lead_w+num_est_w+extra_indent_w
                    body_avail_w=max(40.0,line_avail_w-body_off)
                    lines=wrap_words_for_width(num_body,body_avail_w,size,char_factor=0.46)
                    for l_i,content in enumerate(lines):
                        self.check()
                        is_last_line=(is_last_para and l_i==len(lines)-1)
                        step=heading_end_step if (is_heading and is_last_line) else spacing
                        self.ensure_line_space(step if not is_heading else spacing)
                        dx=self.rng.uniform(-margin_jit*.5,margin_jit) if margin_jit else 0.0
                        dy=self.rng.uniform(-line_jit*.4,line_jit*.6) if line_jit else 0.0
                        target_bl=self.y if is_lined else (self.y-size*.15+dy)
                        if l_i==0:
                            self.write_run(num_tok,max(24.0,base_x+dx+lead_w),self.y-size+dy,size,max(40.0,num_est_w),baseline_y=target_bl,row_spacing=row_sp)
                        start_x=max(24.0,base_x+dx+body_off)
                        self.write_run(content.lstrip(' '),start_x,self.y-size+dy,size,max(40.0,avail_w-dx-body_off),baseline_y=target_bl,row_spacing=row_sp)
                        self.y+=step+(self.rng.uniform(-line_jit*.35,line_jit*.35) if line_jit else 0.0)
                else:
                    indent_w=len(lead_ws)*size*.55
                    lines=wrap_words_for_width(paragraph,line_avail_w,size,char_factor=0.46)
                    for l_i,content in enumerate(lines):
                        self.check()
                        is_last_line=(is_last_para and l_i==len(lines)-1)
                        step=heading_end_step if (is_heading and is_last_line) else spacing
                        self.ensure_line_space(step if not is_heading else spacing)
                        line_indent=max(indent_w,(len(content)-len(content.lstrip(' ')))*size*.55)
                        dx=self.rng.uniform(-margin_jit*.5,margin_jit) if margin_jit else 0.0
                        dy=self.rng.uniform(-line_jit*.4,line_jit*.6) if line_jit else 0.0
                        start_x=max(24.0,base_x+dx+line_indent)
                        target_bl=self.y if is_lined else (self.y-size*.15+dy)
                        self.write_run(content.lstrip(' '),start_x,self.y-size+dy,size,max(40.0,avail_w-dx-line_indent),baseline_y=target_bl,row_spacing=row_sp)
                        self.y+=step+(self.rng.uniform(-line_jit*.35,line_jit*.35) if line_jit else 0.0)

    def equation(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        base_scale=min(1,slot.width/max(1,block['width']),900/max(1,block['height']))
        is_lined=self.spec['paper']['style']=='lined'
        single_line=is_lined and not is_multiline_math(block)
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)*.5
        if single_line:
            rule=self.spec['paper']['spacing']
            body_size=self.style.get('height',18.0)
            body_step=self._body_line_step()
            self.y=74+math.ceil(max(0,self.y-74)/rule)*rule
            self.ensure_line_space(body_step)
            baseline_y=self.y
            raw_bl=self._math_baseline_offset(block['tokens'],block['height'])
            raw_desc=max(0.0,block['height']-raw_bl)
            non_rule=[t for t in block['tokens'] if not t.get('rule') and t.get('height',0)>0]
            max_h=max((t['height'] for t in non_rule),default=block['height'])
            main_hs=[t['height'] for t in non_rule if t['height']>=0.72*max_h]
            main_tok_h=statistics.median(main_hs) if main_hs else block['height']
            scale=min(base_scale,(body_size*1.15)/max(1.0,main_tok_h),(rule*0.76)/max(1.0,raw_bl))
            if raw_desc>1.0:
                scale=min(scale,(rule*0.28)/raw_desc)
            eq_w=block['width']*scale
            base_x=slot.x
            if slot.align=='center':
                base_x+=max(0.0,(slot.width-eq_w)*0.5)
            elif slot.align=='right':
                base_x+=max(0.0,slot.width-eq_w)
            top_y=baseline_y-raw_bl*scale
            prev_flag=getattr(self,'_in_single_line_math',False)
            self._in_single_line_math=True
            try:
                self._emit_math_tokens(block['tokens'],base_x,top_y,scale,overshoot,row_spacing=rule)
            finally:
                self._in_single_line_math=prev_flag
            self.y=baseline_y+body_step
            return
        scale=base_scale
        height=block['height']*scale
        eq_w=block['width']*scale
        base_x=slot.x
        if slot.align=='center':
            base_x+=max(0.0,(slot.width-eq_w)*0.5)
        elif slot.align=='right':
            base_x+=max(0.0,slot.width-eq_w)
        eq_pad=max(16.0,self.style.get('height',18.0)*0.90)
        self.ensure_space(height+eq_pad)
        y=self.y
        self._emit_math_tokens(block['tokens'],base_x,y,scale,overshoot)
        self.y+=height+eq_pad

    def plot(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0,plot_classic=True)
        labels=bool(block.get('labels'))
        if slot.plot_classic:
            plot_w,plot_h=620.0,240.0
            x=64.0
            label_size=12.5
            end_gap=45.0
        else:
            plot_w=max(180.0,min(620.0,slot.width-(28.0 if labels else 14.0)))
            plot_h=max(125.0,min(230.0,round(plot_w*(0.56 if plot_w<=380.0 else 0.46))))
            x_pad=14.0 if labels else 7.0
            slack=max(0.0,slot.width-(plot_w+2.0*x_pad))
            align_off=slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0)
            x=slot.x+x_pad+align_off
            label_size=11.0 if plot_w<380.0 else 12.5
            end_gap=40.0 if labels else 26.0
        self.ensure_space(plot_h+end_gap)
        geometry=plot_segments(block,plot_w,plot_h)
        y=self.y
        var=self.style.get('variation',.65)
        intensity=max(0.0,min(1.6,var/0.65))
        base_w=self.style.get('width',1.1)
        overshoot=self.layout_style.get('overshoot',1.4)*var
        if slot.plot_classic:
            local_bounds=(-x+8.0,786.0-x,-y+8.0,1115.0-y)
        else:
            local_bounds=(max(8.0,slot.x-6.0)-x,min(786.0,slot.x+slot.width+6.0)-x,-y+8.0,1115.0-y)
        xmin,xmax,ymin,ymax=geometry['range']
        axis_y=plot_h-(0-ymin)/(ymax-ymin)*plot_h if ymin<=0<=ymax else plot_h
        axis_x=(0-xmin)/(xmax-xmin)*plot_w if xmin<=0<=xmax else 0.0
        xticks=geometry.get('xticks') or []
        yticks=geometry.get('yticks') or []

        if block.get('grid'):
            for xv in xticks:
                px=(xv-xmin)/(xmax-xmin)*plot_w
                if abs(px-axis_x)>6.0:
                    for seg in marks.sketchy_dashed_line((px,0),(px,plot_h),dash=5.0,gap=7.0):
                        self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.55)
            for yv in yticks:
                py=plot_h-(yv-ymin)/(ymax-ymin)*plot_h
                if abs(py-axis_y)>6.0:
                    for seg in marks.sketchy_dashed_line((0,py),(plot_w,py),dash=5.0,gap=7.0):
                        self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.55)

        for poly in geometry.get('shaded') or []:
            for seg in marks.sketchy_hatch('poly',poly,self.rng,spacing=8.0,cross=False):
                self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.72)

        x_axis_raw,y_axis_raw=geometry['axes'][0],geometry['axes'][1]
        x_axis_path=marks.sketchy_axis(x_axis_raw[0],x_axis_raw[-1],self.rng,variation=var,overshoot=overshoot,bounds=local_bounds)
        y_axis_path=marks.sketchy_axis(y_axis_raw[0],y_axis_raw[-1],self.rng,variation=var,overshoot=overshoot,bounds=local_bounds)
        self.emit(x_axis_path,x,y,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(0.90,1.08),pressure_variation=2.3)
        self.emit(y_axis_path,x,y,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(0.90,1.08),pressure_variation=2.3)

        if block.get('arrows',True):
            self.emit(marks.sketchy_arrow_head(x_axis_path[-1],0.0,self.rng),x,y,variation=False,pin=True,stroke_width=base_w*0.95)
            y_top_pt=min(y_axis_path,key=lambda pt:pt[1])
            self.emit(marks.sketchy_arrow_head(y_top_pt,-math.pi*0.5,self.rng),x,y,variation=False,pin=True,stroke_width=base_w*0.95)

        for vl in geometry.get('vlines') or []:
            for seg in marks.sketchy_dashed_line((vl['px'],0),(vl['px'],plot_h),dash=6.0,gap=5.0):
                self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.75)
            if vl.get('label'):
                self.write_run(vl['label'],x+vl['px']+4.0,y+4.0,11.5,64)
        for hl in geometry.get('hlines') or []:
            for seg in marks.sketchy_dashed_line((0,hl['py']),(plot_w,hl['py']),dash=6.0,gap=5.0):
                self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.75)
            if hl.get('label'):
                self.write_run(hl['label'],x+6.0,y+hl['py']-14.0,11.5,84)

        for xv in xticks:
            px=(xv-xmin)/(xmax-xmin)*plot_w
            if abs(px-axis_x)<=4.0 and xmin<=0<=xmax:
                continue
            ay=marks.sample_axis(x_axis_path,px,axis=0)
            self.emit(marks.sketchy_tick(px,ay,True,self.rng,var),x,y,variation=False,pin=False,
                      stroke_width=base_w*self.rng.uniform(0.85,1.12),pressure_variation=1.6)
        for yv in yticks:
            py=plot_h-(yv-ymin)/(ymax-ymin)*plot_h
            if abs(py-axis_y)<=4.0 and ymin<=0<=ymax:
                continue
            ax=marks.sample_axis(y_axis_path,py,axis=1)
            self.emit(marks.sketchy_tick(ax,py,False,self.rng,var),x,y,variation=False,pin=False,
                      stroke_width=base_w*self.rng.uniform(0.85,1.12),pressure_variation=1.6)

        for bar in geometry.get('bars') or []:
            for seg in marks.sketchy_polygon([(bar['x'],bar['y']),(bar['x']+bar['w'],bar['y']),(bar['x']+bar['w'],bar['y']+bar['h']),(bar['x'],bar['y']+bar['h'])],self.rng,overshoot*0.4):
                self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.95)
            for seg in marks.sketchy_hatch('rect',(bar['x'],bar['y'],bar['w'],bar['h']),self.rng,spacing=7.5):
                self.emit(seg,x,y,variation=False,pin=True,stroke_width=base_w*0.68)

        curve_pts_all=[pt for p in geometry.get('paths',[]) for pt in p]
        for curve in geometry.get('curves') or []:
            c_color=curve.get('color') or self.style.get('color','#253044')
            is_dashed=curve.get('style')=='dashed'
            for path in curve.get('paths') or []:
                if len(path)<=1:continue
                curved=marks.sketchy_curve(path,self.rng,variation=var,bounds=local_bounds)
                if is_dashed:
                    for k in range(0,len(curved)-1,4):
                        self.emit(curved[k:k+3],x,y,color=c_color,variation=False,pin=True,stroke_width=base_w*1.05,pressure_variation=2.0)
                else:
                    self.emit(curved,x,y,color=c_color,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(1.02,1.15),pressure_variation=2.4)

        for path in geometry.get('seriesPaths') or []:
            if block.get('mode')=='scatter':
                for px,py in path:
                    jx=px+self.rng.uniform(-1.3,1.3)*intensity
                    jy=py+self.rng.uniform(-1.3,1.3)*intensity
                    rx=self.rng.uniform(1.5,2.6) if intensity>0.01 else 1.9
                    ry=self.rng.uniform(1.4,2.5) if intensity>0.01 else 1.9
                    self.emit(marks.sketchy_ellipse(jx,jy,rx,ry,self.rng,overshoot*.4,16),x,y,variation=True,
                              stroke_width=base_w*self.rng.uniform(0.88,1.15),pressure_variation=1.8)
            elif block.get('mode')!='bar' and len(path)>1:
                raw_path=marks.polyline(path) if len(path)<30 else path
                curved=marks.sketchy_curve(raw_path,self.rng,variation=var,bounds=local_bounds)
                self.emit(curved,x,y,variation=False,pin=False,
                          stroke_width=base_w*self.rng.uniform(1.02,1.15),pressure_variation=2.4)

        for mk in geometry.get('markers') or []:
            self.emit(marks.sketchy_ellipse(mk['px'],mk['py'],3.2,3.2,self.rng,0.2,16),x,y,variation=False,pin=True,stroke_width=base_w*1.1)
            if mk.get('label'):
                self.write_run(mk['label'],x+mk['px']+6.0,y+mk['py']-14.0,11.5,72)

        def _curve_near(cx_p,cy_p,rx_tol=14.0,ry_tol=9.0):
            return any(abs(pt[0]-cx_p)<=rx_tol and abs(pt[1]-cy_p)<=ry_tol for pt in curve_pts_all)

        legend_curves=[c for c in (geometry.get('curves') or []) if c.get('label') and len(geometry.get('curves') or [])>1]
        if legend_curves:
            ly_leg=y+2.0
            right_hits=sum(1 for pt in curve_pts_all if plot_w-115.0<=pt[0]<=plot_w and 0.0<=pt[1]<=len(legend_curves)*18.0+8.0)
            left_hits=sum(1 for pt in curve_pts_all if 8.0<=pt[0]<=115.0 and 0.0<=pt[1]<=len(legend_curves)*18.0+8.0)
            lx_leg=(x+8.0) if left_hits<right_hits else (x+plot_w-110.0)
            for idx_l,c in enumerate(legend_curves):
                c_col=c.get('color') or self.style.get('color','#253044')
                y_l=ly_leg+idx_l*16.0
                if c.get('style')=='dashed':
                    for seg in marks.sketchy_dashed_line((lx_leg,y_l+6.0),(lx_leg+18.0,y_l+6.0),dash=5.0,gap=4.0):
                        self.emit(seg,0,0,color=c_col,variation=False,pin=True,stroke_width=base_w)
                else:
                    self.emit(marks.line((lx_leg,y_l+6.0),(lx_leg+18.0,y_l+6.0)),0,0,color=c_col,variation=False,pin=True,stroke_width=base_w)
                self.write_run(c['label'],lx_leg+23.0,y_l,11.5,85,baseline_y=y_l+10.0)

        if labels:
            x_end_x=x+x_axis_path[-1][0]
            x_end_y=y+x_axis_path[-1][1]
            max_lbl_x=772.0 if slot.plot_classic else min(772.0,slot.x+slot.width-14.0)
            xlbl=block.get('xLabel') or 'x'
            ylbl=block.get('yLabel') or 'y'
            self.write_run(xlbl,min(max_lbl_x,x_end_x+self.rng.uniform(4.0,8.0)*intensity),
                           x_end_y-10.0,13.5,max(24.0,min(80.0,782.0-x_end_x)))
            y_top_pt=min(y_axis_path,key=lambda pt:pt[1])
            self.write_run(ylbl,x+y_top_pt[0]+10.0,
                           max(10.0,y+y_top_pt[1]-14.0),13.5,80)
            if xmin<=0<=xmax and ymin<=0<=ymax:
                ox_px=axis_x-12.0 if not _curve_near(axis_x-10.0,axis_y+12.0) else axis_x+8.0
                self.write_run('0',x+ox_px,y+axis_y+4.0,label_size,24)
            for xv in xticks:
                px=(xv-xmin)/(xmax-xmin)*plot_w
                if abs(px-axis_x)<=10.0 and xmin<=0<=xmax:
                    continue
                ay=marks.sample_axis(x_axis_path,px,axis=0)
                lh=label_size+self.rng.uniform(-0.5,0.6)*intensity
                lx=x+px-10.0
                if not slot.plot_classic:
                    lx=max(slot.x,min(slot.x+slot.width-34.0,lx))
                below_y=ay+12.0
                ly=(y+ay-16.0) if (_curve_near(px,below_y) and not _curve_near(px,ay-12.0)) else (y+below_y)
                self.write_run(f'{xv:.3g}',lx,ly,lh,48)
            for yv in yticks:
                py=plot_h-(yv-ymin)/(ymax-ymin)*plot_h
                if abs(py-axis_y)<=12.0 and ymin<=0<=ymax:
                    continue
                ax=marks.sample_axis(y_axis_path,py,axis=1)
                lh=label_size+self.rng.uniform(-0.5,0.6)*intensity
                right_x=ax+10.0
                lx=(x+ax-32.0) if (_curve_near(right_x+8.0,py) and ax>=28.0) else (x+right_x)
                ly=y+py-6.0
                self.write_run(f'{yv:.3g}',lx,ly,lh,48)
        self.mapping[self.block_index]['plotRange']=geometry['range']
        self.y+=plot_h+end_gap

    def diagram(self,block,slot=None):
        self._prefetch_luhman_words([e.get('label','') for e in block.get('elements',[]) if e.get('label')])
        slot=slot or LayoutSlot(0,52.0,690.0)
        min_x,min_y,max_x,max_y=slot.content_bbox or diagram_bbox(block)
        cw,ch=max(1.0,max_x-min_x),max(1.0,max_y-min_y)
        native=(slot.x<=52.1 and slot.width>=680.0 and min_x<=40.0 and min_y<=40.0 and max_x<=690.0 and slot.align=='left')
        if native:
            required=max(max(e['y'],e['y']+e['height']) for e in block['elements'])+32
            self.ensure_space(required)
            x,y,s,dx_shift,dy_shift=52.0,self.y,1.0,0.0,0.0
            draw_w=690.0
        else:
            s=min(1.0,slot.width/cw)
            draw_w=cw*s
            required=ch*s+22.0
            self.ensure_space(required)
            slack=max(0.0,slot.width-draw_w)
            align_off=slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0)
            x,y=slot.x+align_off,self.y
            dx_shift,dy_shift=-min_x,-min_y
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)
        roundness=self.layout_style.get('corner_roundness',.25)
        for element in block['elements']:
            self.check()
            px,py=(element['x']+dx_shift)*s,(element['y']+dy_shift)*s
            w,h=element['width']*s,element['height']*s
            shape=element['shape']
            fill_mode=element.get('fill','none')
            is_dashed=bool(element.get('dashed',False))
            paths=[]
            hatch_geom=None
            if shape=='circle':
                r=min(w,abs(h))/2
                paths=[marks.sketchy_circle(px+w/2,py+abs(h)/2,r,self.rng,overshoot)]
                hatch_geom=('ellipse',(px+w/2,py+abs(h)/2,r,r))
            elif shape=='ellipse':
                paths=[marks.sketchy_ellipse(px+w/2,py+abs(h)/2,w/2,abs(h)/2,self.rng,overshoot)]
                hatch_geom=('ellipse',(px+w/2,py+abs(h)/2,w/2,abs(h)/2))
            elif shape=='square':
                sz=max(w,abs(h))
                paths=marks.sketchy_square(px,py,sz,self.rng,overshoot)
                hatch_geom=('rect',(px,py,sz,sz))
                w,h=sz,sz
            elif shape=='rectangle':
                paths=marks.sketchy_polygon([(px,py),(px+w,py),(px+w,py+h),(px,py+h)],self.rng,overshoot)
                hatch_geom=('rect',(px,py,w,h))
            elif shape=='rounded':
                paths=[marks.sketchy_rounded_rect(px,py,w,abs(h),max(4,min(w,abs(h))*roundness),self.rng,overshoot)]
                hatch_geom=('rect',(px,py,w,abs(h)))
            elif shape=='triangle':
                pts_tri=[(px+w/2,py),(px+w,py+h),(px,py+h)]
                paths=marks.sketchy_polygon(pts_tri,self.rng,overshoot)
                hatch_geom=('poly',pts_tri)
            elif shape=='right_triangle':
                paths=marks.sketchy_right_triangle(px,py,w,h,self.rng,overshoot)
                hatch_geom=('poly',[(px,py),(px+w,py+h),(px,py+h)])
            elif shape=='parallelogram':
                sk=w*0.20
                pts_p=[(px+sk,py),(px+w,py),(px+w-sk,py+h),(px,py+h)]
                paths=marks.sketchy_polygon(pts_p,self.rng,overshoot)
                hatch_geom=('poly',pts_p)
            elif shape=='trapezoid':
                ins=w*0.18
                pts_t=[(px+ins,py),(px+w-ins,py),(px+w,py+h),(px,py+h)]
                paths=marks.sketchy_polygon(pts_t,self.rng,overshoot)
                hatch_geom=('poly',pts_t)
            elif shape=='diamond':
                pts_d=[(px+w/2,py),(px+w,py+h/2),(px+w/2,py+h),(px,py+h/2)]
                paths=marks.sketchy_polygon(pts_d,self.rng,overshoot)
                hatch_geom=('poly',pts_d)
            elif shape=='polygon':
                if element.get('points'):
                    pts_g=[((p[0]+dx_shift)*s,(p[1]+dy_shift)*s) for p in element['points']]
                    paths=marks.sketchy_polygon(pts_g,self.rng,overshoot,closed=element.get('closed',True))
                    hatch_geom=('poly',pts_g)
                else:
                    sides=int(element.get('sides',5))
                    paths=marks.sketchy_regular_polygon(px+w/2,py+h/2,w/2,abs(h)/2,sides,self.rng,overshoot)
            elif shape in ('polyline','freehand'):
                if element.get('points'):
                    pts_f=[((p[0]+dx_shift)*s,(p[1]+dy_shift)*s) for p in element['points']]
                    paths=[marks.sketchy_freehand_polyline(pts_f,self.rng,closed=element.get('closed',False),smooth=element.get('smooth',shape=='freehand'),overshoot=overshoot*0.4)]
            elif shape=='arc':
                paths=[marks.sketchy_arc(px+w/2,py+abs(h)/2,w/2,abs(h)/2,element.get('startAngle',0.0),element.get('endAngle',180.0),self.rng)]
            elif shape=='right_angle':
                sz=max(8.0,min(w,abs(h)))
                paths=[marks.sketchy_right_angle(px,py+sz,1.0,0.0,0.0,-1.0,size=sz,rng=self.rng)]
            elif shape=='point':
                paths=[marks.sketchy_ellipse(px,py,3.2,3.2,self.rng,0.2,16)]
            elif shape=='cube':
                paths=marks.sketchy_cube(px,py,w,abs(h),self.rng,overshoot)
            elif shape=='cylinder':
                paths=marks.sketchy_cylinder(px,py,w,abs(h),self.rng,overshoot)
            elif shape=='cone':
                paths=marks.sketchy_cone(px,py,w,abs(h),self.rng,overshoot)
            elif shape=='number_line':
                vmin,vmax=float(element.get('min',-5.0)),float(element.get('max',5.0))
                if vmax<=vmin:vmax=vmin+1.0
                nl_y=py+abs(h)*0.45
                paths=[marks.line((px,nl_y),(px+w,nl_y)),marks.sketchy_arrow_head((px+w,nl_y),0.0,self.rng),marks.sketchy_arrow_head((px,nl_y),math.pi,self.rng)]
                ticks=element.get('ticks')
                if not ticks:
                    step_nl=max(1.0,round((vmax-vmin)/6.0))
                    ticks=[]
                    tv=math.ceil(vmin/step_nl)*step_nl
                    while tv<=vmax+1e-9 and len(ticks)<15:
                        ticks.append(tv);tv+=step_nl
                for tv in ticks:
                    tx=px+(tv-vmin)/(vmax-vmin)*w
                    if px+8.0<=tx<=px+w-8.0:
                        paths.append(marks.sketchy_tick(tx,nl_y,True,self.rng,self.style.get('variation',0.65)))
                        self.write_run(f'{tv:g}',x+tx-8.0,y+nl_y+9.0,11.0,32)
                for mk in element.get('markers') or []:
                    mx=px+(mk['value']-vmin)/(vmax-vmin)*w
                    paths.append(marks.sketchy_ellipse(mx,nl_y,3.8,3.8,self.rng,0.2,16))
                    if mk.get('label'):
                        self.write_run(mk['label'],x+mx-6.0,y+nl_y-18.0,11.5,36)
            elif shape=='brace':
                mx=px+w*.5
                paths=[marks.polyline([(px+w,py),(mx,py+h*.12),(mx,py+h*.42),(px,py+h*.5),(mx,py+h*.58),(mx,py+h*.88),(px+w,py+h)])]
            elif shape in ('line','arrow','curved_arrow','double_arrow','dashed_line','dashed_arrow'):
                if shape=='curved_arrow':
                    mx,my=px+w*.5-h*.18,py+h*.5+w*.18
                    paths=[marks.quadratic_curve((px,py),(mx,my),(px+w,py+h))]
                    angle=math.atan2(py+h-my,px+w-mx)
                elif shape in ('dashed_line','dashed_arrow') or is_dashed:
                    paths=marks.sketchy_dashed_line((px,py),(px+w,py+h),dash=8.0,gap=6.0)
                    angle=math.atan2(h,w)
                elif shape=='double_arrow':
                    paths=marks.sketchy_double_arrow((px,py),(px+w,py+h),self.rng)
                    angle=math.atan2(h,w)
                else:
                    paths=[marks.line((px,py),(px+w,py+h))]
                    angle=math.atan2(h,w)
                if shape in ('arrow','curved_arrow','dashed_arrow'):
                    paths.append(marks.sketchy_arrow_head((px+w,py+h),angle,self.rng))

            is_connector = shape in ('line','arrow','curved_arrow','double_arrow','dashed_line','dashed_arrow','number_line')
            for path in paths:
                self.emit(path,x,y,pin=is_connector,overshoot=0.0 if is_connector else overshoot*.7)
            if fill_mode in ('hatch','crosshatch') and hatch_geom is not None:
                for h_path in marks.sketchy_hatch(hatch_geom[0],hatch_geom[1],self.rng,spacing=8.0,cross=(fill_mode=='crosshatch')):
                    self.emit(h_path,x,y,variation=False,pin=True,stroke_width=self.style.get('width',1.1)*0.72)

            if element.get('label'):
                lbl=element['label']
                lpos=element.get('labelPos','auto')
                avail_lbl=max(36.0,(slot.x+slot.width)-(x+px)) if not native else max(40.0,685-px)
                if lpos=='top':
                    self.write_run(lbl,x+px+max(0.0,w*0.5-len(lbl)*3.5),y+py-18.0,12.5,max(60.0,avail_lbl))
                elif lpos=='bottom':
                    self.write_run(lbl,x+px+max(0.0,w*0.5-len(lbl)*3.5),y+py+abs(h)+6.0,12.5,max(60.0,avail_lbl))
                elif lpos=='left':
                    self.write_run(lbl,max(12.0,x+px-len(lbl)*7.5-8.0),y+py+abs(h)*0.4,12.5,80.0)
                elif lpos=='right':
                    self.write_run(lbl,x+px+w+8.0,y+py+abs(h)*0.4,12.5,max(50.0,avail_lbl))
                elif shape in ('rectangle','rounded','circle','diamond','square','ellipse','parallelogram','trapezoid','polygon','cube','cylinder'):
                    l_size=min(15.0,max(10.5,abs(h)*0.36))
                    est_w=min(max(30.0,w-16.0),len(lbl)*l_size*0.52)
                    lx=x+px+max(8.0,(w-est_w)*0.5)
                    bl_y=y+py+abs(h)*0.5+l_size*0.30
                    self.write_run(lbl,lx,bl_y-l_size,l_size,min(avail_lbl,max(40,w-16)),baseline_y=bl_y)
                elif shape in ('triangle','right_triangle','cone'):
                    l_size=min(14.0,max(10.5,abs(h)*0.28))
                    lx=x+px+(w*0.24 if shape=='right_triangle' else w*0.35)
                    bl_y=y+py+abs(h)*0.68
                    self.write_run(lbl,lx,bl_y-l_size,l_size,max(40.0,w*0.55),baseline_y=bl_y)
                elif shape in ('line','arrow','curved_arrow','double_arrow','dashed_line','dashed_arrow'):
                    mx_l,my_l=x+px+w*0.5,y+py+h*0.5
                    ang=math.atan2(h,w)
                    nx_l,ny_l=-math.sin(ang),math.cos(ang)
                    self.write_run(lbl,mx_l+nx_l*12.0-len(lbl)*3.0,my_l+ny_l*12.0-6.0,12.0,max(60.0,avail_lbl))
                elif shape=='point':
                    self.write_run(lbl,x+px+6.0,y+py-14.0,12.5,max(60.0,avail_lbl))
                else:
                    self.write_run(lbl,x+px+5,y+py+5,max(11.0,min(14.0,14.0*s if s<0.85 else 14.0)),min(avail_lbl,max(50,w-10)))
        self.y+=required

    def table(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        headers=block.get('headers') or []
        rows=block['rows']
        col_count=len(rows[0])
        borders=block.get('borders') or self.layout_style.get('table_borders','open')
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)
        nat_w=table_natural_width(block,self.style)
        if slot.plot_classic or slot.span=='full' or len(rows)>8:
            table_w=min(684.0,slot.width)
        else:
            table_w=min(slot.width,max(190.0,nat_w))
        slack=max(0.0,slot.width-table_w)
        left_x=slot.x+(slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0))
        col_widths=table_column_widths(block,table_w,self.style)
        col_xs=[left_x]
        for cw in col_widths[:-1]:col_xs.append(col_xs[-1]+cw)
        text_size=max(12.0,min(17.0,self.style.get('height',18)*.88))
        for c_idx in range(col_count):
            col_cells=([headers[c_idx]] if c_idx<len(headers) else [])+[r[c_idx] for r in rows if c_idx<len(r)]
            max_word_u=max((word_visual_units(w) for cell in col_cells for w in cell.split()),default=0.0)
            if max_word_u>0.0:
                needed_w=max_word_u*text_size*0.54
                avail_cell_w=max(24.0,col_widths[c_idx]-14.0)
                if needed_w>avail_cell_w:
                    text_size=max(11.5,min(text_size,text_size*(avail_cell_w/needed_w)))

        col_align_spec=block.get('columnAlign') or ['auto']*col_count
        resolved_align=[]
        for c_idx in range(col_count):
            ca=col_align_spec[c_idx] if c_idx<len(col_align_spec) else 'auto'
            if ca!='auto':
                resolved_align.append(ca)
            else:
                body_cells=[r[c_idx].strip() for r in rows if c_idx<len(r) and r[c_idx].strip()]
                is_num_col=bool(body_cells) and all(len(c)<=18 and (any(ch.isdigit() for ch in c) or c.startswith('$')) for c in body_cells)
                resolved_align.append('center' if is_num_col else 'left')

        def measure_row(cells):
            wrapped=[]
            max_lines=1
            for c_idx,cell in enumerate(cells):
                lines=wrap_words_for_width(cell,max(24.0,col_widths[c_idx]-14.0),text_size,char_factor=0.52) if cell else []
                wrapped.append(lines)
                max_lines=max(max_lines,len(lines))
            return wrapped,max(30.0,max_lines*(text_size*1.32)+12.0)

        def draw_row_text(wrapped,row_y):
            for c_idx,lines in enumerate(wrapped):
                avail_c=max(20.0,col_widths[c_idx]-14.0)
                al=resolved_align[c_idx]
                for l_idx,line_text in enumerate(lines):
                    if line_text.strip():
                        est_w=min(avail_c,word_visual_units(line_text)*text_size*0.50)
                        if al=='center':
                            cx=col_xs[c_idx]+max(7.0,(col_widths[c_idx]-est_w)*0.5)
                        elif al=='right':
                            cx=col_xs[c_idx]+max(7.0,col_widths[c_idx]-est_w-7.0)
                        else:
                            cx=col_xs[c_idx]+7.0+self.rng.uniform(-1.0,1.0)
                        ly_top=row_y+6.0+l_idx*(text_size*1.32)
                        self.write_run(line_text,cx,ly_top,text_size,avail_c,baseline_y=ly_top+text_size*0.76)

        var=self.style.get('variation',.65)
        base_w=self.style.get('width',1.15)
        rule_bounds=(6.0,788.0,6.0,1117.0)

        def draw_h_rule(y_pos):
            path=marks.sketchy_table_line((left_x,y_pos),(left_x+table_w,y_pos),self.rng,variation=var,overshoot=overshoot,bounds=rule_bounds)
            self.emit(path,0,0,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(0.88,1.12),pressure_variation=2.0)

        def draw_v_rules(y_top,y_bot,include_outer):
            indices=range(col_count+1) if include_outer else range(1,col_count)
            for idx in indices:
                vx=left_x+table_w if idx==col_count else col_xs[idx]
                vx+=self.rng.uniform(-1.5,1.5)
                y0_j=self.rng.uniform(-2.0,2.0)
                y1_j=self.rng.uniform(-2.0,2.0)
                path=marks.sketchy_table_line((vx,y_top+y0_j),(vx,y_bot+y1_j),self.rng,variation=var,overshoot=overshoot,bounds=rule_bounds)
                self.emit(path,0,0,variation=False,pin=False,stroke_width=base_w*self.rng.uniform(0.88,1.12),pressure_variation=2.0)

        footer=block.get('footer') or []
        self._prefetch_luhman_words([c for r in ([headers] if headers else [])+rows+([footer] if footer else []) for c in r if c])
        header_measured=measure_row(headers) if headers else None
        footer_measured=measure_row(footer) if footer else None
        first_row_measured=measure_row(rows[0])
        min_needed=(header_measured[1] if header_measured else 0)+first_row_measured[1]+16.0
        self.ensure_space(min(min_needed,980.0))

        section_top=self.y
        if borders=='full':
            draw_h_rule(section_top)
        if header_measured:
            draw_row_text(header_measured[0],self.y)
            self.y+=header_measured[1]
            draw_h_rule(self.y)
            if borders in ('open','minimal'):self.y+=4.0

        for r_idx,row in enumerate(rows):
            self.check()
            wrapped,row_h=measure_row(row)
            if self.y+row_h>1068.0:
                if borders in ('open','full'):
                    draw_v_rules(section_top,self.y,borders=='full')
                if borders=='full':draw_h_rule(self.y)
                self.new_page()
                section_top=self.y
                if borders=='full':draw_h_rule(section_top)
                if header_measured:
                    draw_row_text(header_measured[0],self.y)
                    self.y+=header_measured[1]
                    draw_h_rule(self.y)
                    if borders in ('open','minimal'):self.y+=4.0
            draw_row_text(wrapped,self.y)
            self.y+=row_h
            if borders in ('full','horizontal') and (r_idx<len(rows)-1 or borders=='full'):
                draw_h_rule(self.y)

        if footer_measured:
            draw_h_rule(self.y)
            draw_row_text(footer_measured[0],self.y+3.0)
            self.y+=footer_measured[1]+3.0
        if borders in ('open','full'):
            draw_v_rules(section_top,self.y,borders=='full')
        self.y+=14.0

    def tree(self,block,slot=None):
        slot=slot or LayoutSlot(0,52.0,690.0)
        root=copy.deepcopy(block['root'])
        orientation=block.get('orientation') or self.layout_style.get('tree_orientation','top-down')
        node_shape=block.get('nodeShape') or self.layout_style.get('tree_node_shape','underline')
        edge_style=block.get('edgeStyle','curved')
        overshoot=self.layout_style.get('overshoot',1.4)*self.style.get('variation',.65)

        def measure(node):
            children=node.get('children') or []
            if not children:
                node['_leaves']=1;node['_depth']=1;return
            for child in children:measure(child)
            node['_leaves']=sum(c['_leaves'] for c in children)
            node['_depth']=1+max(c['_depth'] for c in children)

        measure(root)
        total_leaves=max(1,root['_leaves'])
        max_depth=max(1,root['_depth'])
        nat_w,_=tree_natural_size(block,self.layout_style)
        span_w=min(680.0,slot.width) if (slot.plot_classic or slot.span=='full') else min(slot.width,nat_w)
        slack=max(0.0,slot.width-span_w)
        left_x=slot.x+(slack*0.5 if slot.align=='center' else (slack if slot.align=='right' else 0.0))

        if orientation=='top-down':
            level_h=min(84.0,max(56.0,420.0/max(1,max_depth)))
            total_h=max(120.0,max_depth*level_h+20.0)
            self.ensure_space(min(980.0,total_h))
            origin_y=self.y+26.0
            node_w=min(138.0,max(60.0,span_w/max(1.4,total_leaves*1.08)))
            node_h=30.0
            def place(node,x0,x1,depth):
                cx=(x0+x1)*.5+self.rng.uniform(-4.0,4.0)*self.style.get('variation',.65)
                cy=origin_y+depth*level_h+self.rng.uniform(-2.5,2.5)*self.style.get('variation',.65)
                node['_pos']=(max(left_x+node_w*.5,min(left_x+span_w-node_w*.5,cx)),min(1055.0,cy))
                cur=x0
                for child in node.get('children') or []:
                    cw=(x1-x0)*(child['_leaves']/node['_leaves'])
                    place(child,cur,cur+cw,depth+1)
                    cur+=cw
            place(root,left_x,left_x+span_w,0)
            used_h=max_depth*level_h+24.0
        else:
            row_h=min(60.0,max(40.0,620.0/total_leaves))
            total_h=max(110.0,total_leaves*row_h+20.0)
            self.ensure_space(min(980.0,total_h))
            origin_y=self.y+18.0
            level_w=min(172.0,max(70.0,(span_w-20.0)/max(1,max_depth)))
            node_w=min(134.0,max(58.0,level_w*.78))
            node_h=28.0
            def place_lr(node,y0,y1,depth):
                cx=left_x+node_w*.5+depth*level_w+self.rng.uniform(-3.0,3.0)*self.style.get('variation',.65)
                cy=(y0+y1)*.5+self.rng.uniform(-3.0,3.0)*self.style.get('variation',.65)
                node['_pos']=(min(left_x+span_w-node_w*.5,cx),min(1055.0,cy))
                cur=y0
                for child in node.get('children') or []:
                    ch=(y1-y0)*(child['_leaves']/node['_leaves'])
                    place_lr(child,cur,cur+ch,depth+1)
                    cur+=ch
            place_lr(root,origin_y,origin_y+total_leaves*row_h,0)
            used_h=total_leaves*row_h+24.0

        label_size=max(11.0,min(15.0,node_h*.52))

        def render_node(node):
            self.check()
            nx,ny=node['_pos']
            for child in node.get('children') or []:
                cx,cy=child['_pos']
                if orientation=='top-down':
                    p0,p1=(nx,ny+node_h*.52),(cx,cy-node_h*.52)
                    ctrl=((p0[0]+p1[0])*.5+self.rng.uniform(-8,8),(p0[1]+p1[1])*.5)
                    elbow=[(p0[0],(p0[1]+p1[1])*.5),(p1[0],(p0[1]+p1[1])*.5)]
                else:
                    p0,p1=(nx+node_w*.5,ny),(cx-node_w*.5,cy)
                    ctrl=((p0[0]+p1[0])*.5,(p0[1]+p1[1])*.5+self.rng.uniform(-8,8))
                    elbow=[((p0[0]+p1[0])*.5,p0[1]),((p0[0]+p1[0])*.5,p1[1])]
                if edge_style=='straight':
                    self.emit(marks.line(p0,p1),0,0,pin=False,overshoot=overshoot*.5)
                elif edge_style=='elbow':
                    self.emit(marks.polyline([p0,*elbow,p1]),0,0,pin=False,overshoot=overshoot*.4)
                else:
                    self.emit(marks.quadratic_curve(p0,ctrl,p1),0,0,pin=False,overshoot=overshoot*.5)

            bx,by=nx-node_w*.5,ny-node_h*.5
            if node_shape=='underline':
                self.emit(marks.line((bx+4,ny+node_h*.45),(bx+node_w-4,ny+node_h*.45)),0,0,pin=False,overshoot=overshoot*.8)
            elif node_shape=='box':
                for seg in marks.sketchy_polygon([(bx,by),(bx+node_w,by),(bx+node_w,by+node_h),(bx,by+node_h)],self.rng,overshoot):
                    self.emit(seg,0,0,pin=False)
            elif node_shape=='pill':
                self.emit(marks.sketchy_rounded_rect(bx,by,node_w,node_h,node_h*.45,self.rng,overshoot),0,0,pin=False)
            elif node_shape=='circle':
                self.emit(marks.sketchy_ellipse(nx,ny,node_w*.54,node_h*.68,self.rng,overshoot),0,0,pin=False)

            text_w=max(24.0,node_w-10.0)
            est_w=min(text_w,len(node['label'])*label_size*0.50)
            lx=bx+max(5.0,(node_w-est_w)*0.5)
            bl_y=(ny+node_h*0.32) if node_shape=='underline' else (ny+label_size*0.30)
            self.write_run(node['label'],lx,bl_y-label_size,label_size,text_w,baseline_y=bl_y)
            for child in node.get('children') or []:
                render_node(child)

        def _collect_tree_labels(node,out):
            if node.get('label'):out.append(node['label'])
            for ch in node.get('children') or []:_collect_tree_labels(ch,out)
        tree_lbls=[]
        _collect_tree_labels(root,tree_lbls)
        self._prefetch_luhman_words(tree_lbls)
        render_node(root)
        self.y+=used_h

    def _render_block(self,index,block,slot):
        self.check()
        self.block_index=index
        derived=int.from_bytes(hashlib.sha256(f'{self.seed}:{block["id"]}'.encode()).digest()[:4],'big')
        block_seed=self.block_seeds.setdefault(block['id'],derived)
        self.rng=random.Random(block_seed)
        if self.spec['paper']['style']=='lined' and (
            block['kind'] in ('text','heading')
            or (block['kind']=='math' and not is_multiline_math(block))
        ):
            rule=self.spec['paper']['spacing']
            self.y=74+math.ceil(max(0,self.y-74)/rule)*rule
        entry={'id':block['id'],'kind':block['kind'],'pages':[],'strokeIds':[],
               'layoutStart':{'page':len(self.pages)-1,'x':slot.x,'width':slot.width,'y':self.y,'t':self.clock,
                              'align':slot.align,'plotClassic':slot.plot_classic,'compact':slot.compact}}
        self.mapping[index]=entry
        before={page['id']:len(page['strokes']) for page in self.pages}
        self.progress(index,f'Preparing block {index+1}',0)
        if block['kind'] in ('text','heading'):self.paragraph(block,slot)
        elif block['kind']=='math':self.equation(block,slot)
        elif block['kind']=='plot':self.plot(block,slot)
        elif block['kind']=='table':self.table(block,slot)
        elif block['kind']=='tree':self.tree(block,slot)
        else:self.diagram(block,slot)
        for page in self.pages:
            created=page['strokes'][before.get(page['id'],0):]
            if created:
                entry['pages'].append(page['id'])
                entry['strokeIds'].extend(stroke['id'] for stroke in created)
        return entry

    def build(self,forced_slot=None):
        blocks=self.spec['blocks']
        self.mapping=[None]*len(blocks)
        try:
            if forced_slot is not None:
                entry=self._render_block(0,blocks[0],forced_slot)
                entry['layoutEnd']={'page':len(self.pages)-1,'y':self.y,'maxY':self.y,'t':self.clock}
                self.progress(0,'Completed block 1',1)
                return self.pages,self.mapping,self.warnings
            self._prefetch_document_words()
            mode=self.spec.get('layout','auto')
            is_lined=self.spec['paper']['style']=='lined'
            rule=self.spec['paper']['spacing']
            body_step=self._body_line_step()
            has_numbered_headings=any(b['kind']=='heading' and extract_item_number(b.get('text','')) is not None for b in blocks)
            active_num=None
            prev_band_kind=None
            prev_band_page=0
            prev_band_y=self.y
            profiles=[analyze_block(i,b,self.spec['paper'],self.style,self.layout_style) for i,b in enumerate(blocks)]
            bands=plan_bands(self.spec,self.style,self.layout_style)
            for b_idx,band in enumerate(bands):
                self.check()
                first_b=blocks[band.columns[0].block_indices[0]]
                band_num=block_item_number(first_b,has_numbered_headings)
                if b_idx>0 and self.y>74.0:
                    if band_num is not None and active_num is not None and band_num!=active_num:
                        extra_bl=1
                    elif (band_num is not None and active_num is None) or (first_b['kind']=='heading' and prev_band_kind is not None):
                        extra_bl=1
                    else:
                        extra_bl=0
                    if extra_bl>0:
                        if is_lined:
                            snapped_y=74+math.ceil(max(0,self.y-74)/rule)*rule
                            target_y=snapped_y+extra_bl*rule
                            max_y=prev_band_y+min(2,extra_bl+1)*rule if prev_band_page==len(self.pages)-1 else target_y
                            self.y=min(target_y,max(snapped_y,max_y))
                        else:
                            target_y=self.y+extra_bl*body_step
                            max_y=prev_band_y+min(2,extra_bl+1)*body_step if prev_band_page==len(self.pages)-1 else target_y
                            self.y=min(target_y,max(self.y,max_y))
                    elif not is_lined:
                        padded_prev=prev_band_kind in ('math','plot','table','diagram')
                        self.y+=2.0 if padded_prev else (4.0 if mode=='compact' else 6.0)
                if band.keep_with_next and self.y>74.0:
                    if is_lined:
                        if self.y+rule>self._lined_last_rule_y()+0.5:
                            self.new_page()
                    elif self.y+band.est_h+60.0>1071.0:
                        self.new_page()
                elif len(band.columns)>1 and self.y+band.est_h>1071.0 and self.y>74.0:
                    self.new_page()
                row_start_page=len(self.pages)-1
                row_start_y=self.y
                col_end_states=[]
                for col in band.columns:
                    self.page=self.pages[row_start_page]
                    self.y=row_start_y
                    for bi_pos,idx in enumerate(col.block_indices):
                        blk=blocks[idx]
                        blk_num=block_item_number(blk,has_numbered_headings)
                        if blk_num is not None:
                            active_num=blk_num
                        self._active_item_num=active_num
                        if bi_pos>0 and not is_lined:
                            prev_kind=blocks[col.block_indices[bi_pos-1]]['kind']
                            self.y+=2.0 if prev_kind in ('math','plot','table','diagram') else (4.0 if mode=='compact' else 6.0)
                        slot=slot_for_profile(profiles[idx],col,mode)
                        entry=self._render_block(idx,blk,slot)
                        entry['layoutEnd']={'page':len(self.pages)-1,'y':self.y,'maxY':self.y,'t':self.clock}
                        self.progress(idx,f'Completed block {idx+1}',1)
                    col_end_states.append((len(self.pages)-1,self.y))
                max_page=max(p for p,_ in col_end_states)
                self.page=self.pages[max_page]
                self.y=max(y for p,y in col_end_states if p==max_page)
                prev_band_page=max_page
                prev_band_y=self.y
                prev_band_kind=blocks[band.columns[-1].block_indices[-1]]['kind']
                if getattr(band,'divider',False) and len(band.columns)==2 and all(p==row_start_page for p,_ in col_end_states):
                    div_x=0.5*((band.columns[0].x+band.columns[0].width)+band.columns[1].x)
                    div_y1=max(row_start_y+4.0,self.y-4.0)
                    if div_y1>row_start_y+18.0:
                        self.page=self.pages[row_start_page]
                        self.emit(marks.line((div_x,row_start_y+2.0),(div_x,div_y1)),0,0,pin=False,overshoot=0.4,stroke_width=self.style.get('width',1.1)*0.78)
            return self.pages,self.mapping,self.warnings
        finally:
            if self.personal_pen is not None and hasattr(self.personal_pen,'release_device'):
                self.personal_pen.release_device()


def regenerate_block(store,profile,previous,spec,selected,seed,cancel,progress):
    """Replace one allocated block, preserving every other stored stroke exactly."""
    old=next(block for block in previous['blocks'] if block['id']==selected)
    if 'layoutStart' not in old:
        raise InvalidInput('This notebook predates block regeneration. Write a new revision first.')
    if spec['paper']!=previous['spec']['paper']:
        raise InvalidInput('Keep the original paper when regenerating a selected block.')
    if [b['id'] for b in spec['blocks']]!=[b['id'] for b in previous['spec']['blocks']]:
        raise InvalidInput('Regenerating one block cannot reorder, add, or remove other blocks.')
    for new,prior in zip(spec['blocks'],previous['spec']['blocks']):
        if new['id']!=selected and new!=prior:
            raise InvalidInput('Regenerating one block cannot change other content. Write a new notebook instead.')
    block=next(b for b in spec['blocks'] if b['id']==selected)
    start,end=old['layoutStart'],old['layoutEnd']
    forced_slot=LayoutSlot(
        block_index=0,
        x=float(start.get('x',52.0)),
        width=float(start.get('width',690.0)),
        align=start.get('align','left'),
        plot_classic=bool(start.get('plotClassic','x' not in start)),
        compact=bool(start.get('compact',False)),
    )
    builder=Builder(store,profile,{**spec,'blocks':[block]},seed,cancel,progress,{selected:seed})
    builder.y,builder.clock=start['y'],start['t']
    generated,mapping,warnings=builder.build(forced_slot=forced_slot)
    last_page=start['page']+len(generated)-1
    max_y=end.get('maxY',end['y'])
    if last_page>end['page'] or last_page==end['page'] and builder.y>max_y+.1:
        raise InvalidInput('The new block needs more space. Write a new notebook to reflow the page.')
    pages=copy.deepcopy(previous['pages'])
    removed=set(old['strokeIds'])
    for page in pages:page['strokes']=[stroke for stroke in page['strokes'] if stroke['id'] not in removed]
    duration=max(1,builder.clock-start['t'])
    ratio=min(1,max(1,end['t']-start['t'])/duration)
    replacement={**mapping[0],'pages':[],'layoutStart':start.copy(),'layoutEnd':end.copy()}
    for local,page in enumerate(generated):
        destination=pages[start['page']+local]
        if page['strokes']:replacement['pages'].append(destination['id'])
        for stroke in page['strokes']:
            for point in stroke['points']:point['t']=start['t']+(point['t']-start['t'])*ratio
        destination['strokes'].extend(page['strokes'])
        destination['strokes'].sort(key=lambda stroke:stroke['points'][0]['t'])
    blocks=[replacement if b['id']==selected else copy.deepcopy(b) for b in previous['blocks']]
    seeds={**previous['generation']['blockSeeds'],selected:seed}
    return pages,blocks,list(dict.fromkeys(previous['generation']['warnings']+warnings)),seeds


class Jobs:
    def __init__(self,store,model_lock):
        self.store,self.model_lock=store,model_lock
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='handwriting')
        self.items={}
        self.lock=threading.Lock()

    def start(self,payload):
        spec=page_spec(payload.get('spec'))
        profile=self.store.get('profiles',payload.get('profileId'))
        if not profile['references']:
            raise InvalidInput('Add a reference image or digital sample before generating a page.')
        seed=payload.get('seed',random.SystemRandom().randrange(2**31))
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
            raise InvalidInput('The variation seed must be a 32-bit nonnegative integer.')
        previous=self.store.get('notebooks',payload['notebookId']) if payload.get('notebookId') else None
        block_seeds=previous['generation']['blockSeeds'].copy() if previous else {}
        selected=payload.get('blockId')
        if selected:
            if not previous or selected not in block_seeds:
                raise InvalidInput('Select a block from the saved notebook to regenerate.')
            block_seeds[selected]=seed
        elif previous:
            raise InvalidInput('Specify a block to regenerate, or write a new notebook.')
        with self.lock:
            if sum(item['state'] in ('queued','running') for item in self.items.values())>=4:
                raise InvalidInput('The local engine already has four queued pages. Wait or cancel one.')
            key=str(uuid.uuid4())
            self.items[key]={'id':key,'state':'queued','progress':0,'message':'Waiting for the local engine',
                             'createdAt':time.time(),'cancel':threading.Event()}
        self.executor.submit(self.run,key,profile,spec,seed,previous,block_seeds,selected)
        return self.status(key)

    def status(self,key):
        with self.lock:
            if key not in self.items:raise FileNotFoundError('This generation job could not be found.')
            return {k:v for k,v in self.items[key].items() if k!='cancel'}

    def cancel(self,key):
        with self.lock:
            if key not in self.items:raise FileNotFoundError('This generation job could not be found.')
            if self.items[key]['state'] in ('queued','running'):self.items[key]['cancel'].set()
        return self.status(key)

    def update(self,key,**value):
        with self.lock:self.items[key].update(value)

    def run(self,key,profile,spec,seed,previous,block_seeds,selected=None):
        started=time.monotonic()
        event=self.items[key]['cancel']
        try:
            with self.model_lock:
                if event.is_set():raise InterruptedError('Generation canceled.')
                self.update(key,state='running',message='Starting the local pen')
                def progress(index,message,fraction):
                    self.update(key,progress=(index+fraction)/len(spec['blocks']),message=message)
                if previous:
                    if profile['id']!=previous['generation']['profileId']:
                        raise InvalidInput('Use the original handwriting profile for block regeneration.')
                    pages,mapping,warnings,seeds=regenerate_block(self.store,profile,previous,spec,selected,seed,event.is_set,
                                                                lambda i,m,f:progress(0,m,f))
                else:
                    builder=Builder(self.store,profile,spec,seed,event.is_set,progress,block_seeds)
                    pages,mapping,warnings=builder.build()
                    seeds=builder.block_seeds
                if event.is_set():raise InterruptedError('Generation canceled.')
                now=int(time.time()*1000)
                notebook={'id':previous['id'] if previous else str(uuid.uuid4()),'title':spec['title'],
                          'kind':'notebook','folderId':None,'content':'','pages':pages,
                          'createdAt':previous['createdAt'] if previous else now,'updatedAt':now,'openedAt':now,
                          'revision':previous['revision']+1 if previous else 1,'starred':False,'trashedAt':None,'tags':[],
                          'spec':spec,'blocks':mapping,
                          'generation':{'seed':seed,'blockSeeds':seeds,'profileId':profile['id'],
                                        'profileRevision':profile['revision'],'motionSource':profile['motionSource'],
                                        'engine':'luhman-pytorch','warnings':warnings,'seconds':round(time.monotonic()-started,2)}}
                if previous:self.store.write(self.store.root/'notebooks'/previous['id']/'revisions'/f'{previous["revision"]}.json',previous)
                self.store.put('notebooks',notebook)
                self.update(key,state='completed',progress=1,message='Notebook saved',notebookId=notebook['id'],warnings=warnings)
        except InterruptedError as error:self.update(key,state='canceled',message=str(error))
        except Exception as error:self.update(key,state='failed',message=str(error),error=type(error).__name__)
        finally:
            self.update(key,seconds=round(time.monotonic()-started,2))
            with self.lock:
                finished=[(k,v) for k,v in self.items.items() if v['state'] not in ('queued','running')]
                for old,_ in sorted(finished,key=lambda item:item[1]['createdAt'])[:-40]:self.items.pop(old,None)


def slate_document(notebook):
    fields=('id','title','kind','folderId','content','pages','createdAt','updatedAt','openedAt','revision','starred','trashedAt','tags')
    return {key:notebook[key] for key in fields}
