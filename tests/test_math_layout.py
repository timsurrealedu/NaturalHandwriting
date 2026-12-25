"""Tests for headless LaTeX layout measurement, inline $...$ math, and Unicode super/subscripts."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path

from backend.generation import Builder, regenerate_block
from backend.layout import is_multiline_math
from backend.math_layout import measure_latex
from backend.schema import InvalidInput, page_spec
from backend.storage import Store


class MathLayoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(self.tmp.name)
        self.profile = {
            'id': self.store.new_id(),
            'name': 'Math Test',
            'revision': 1,
            'references': [],
            'motionSource': 'inferred',
            'style': {'height': 18.0, 'width': 1.0, 'variation': 0.5, 'pressure': 0.5, 'speed': 0.11},
            'symbols': {},
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_measure_latex_produces_bounded_tokens_for_core_constructs(self):
        cases = [
            r'\frac{dy}{dx} = 2x + \sqrt{x^2 + 1}',
            r'\sum_{i=1}^{n} x_i^2 \le \int_0^\infty f(t)\,dt',
            r'\begin{pmatrix} a & b \\ c & d \end{pmatrix}',
            r'\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}',
            r'\begin{cases} x^2 & x \ge 0 \\ -x & x < 0 \end{cases}',
            r'\bar{x} = \frac{1}{n} \sum_{i=1}^n x_i',
            r'\binom{n}{k} = \frac{n!}{k!(n-k)!}',
            r'a = 1 \\ b = 2',
        ]
        for latex in cases:
            measured = measure_latex(latex)
            self.assertGreater(len(measured['tokens']), 0, latex)
            self.assertGreater(measured['width'], 1.0, latex)
            self.assertGreater(measured['height'], 1.0, latex)
            for tok in measured['tokens']:
                self.assertGreaterEqual(tok['x'], 0.0, latex)
                self.assertGreaterEqual(tok['y'], 0.0, latex)
                self.assertLessEqual(tok['x'] + tok['width'], measured['width'] + 0.05, latex)
                self.assertLessEqual(tok['y'] + tok['height'], measured['height'] + 0.05, latex)

    @staticmethod
    def _fake_run_pen(self, content, seed, cb):
        n = max(1, len(content))
        rows = [[0.0, 0.0, 1.0]]
        for _ in range(n):
            rows.extend([[2.0, -3.0, 0.0], [2.0, 3.0, 0.0], [1.5, 0.0, 1.0]])
        return np.array(rows, dtype=np.float32)

    def test_page_spec_auto_measures_math_without_precomputed_tokens(self):
        spec = page_spec({'blocks': [{'kind': 'math', 'latex': r'\frac{1}{2} + \sqrt{4}'}]})
        blk = spec['blocks'][0]
        self.assertTrue(any(t['rule'] for t in blk['tokens']))
        self.assertTrue(any(t['text'] == '√' for t in blk['tokens']))
        with patch.object(Builder, '_run_pen', self._fake_run_pen):
            pages, _, _ = Builder(self.store, self.profile, spec, seed=3).build()
        self.assertGreater(len(pages[0]['strokes']), 4)

    def test_inline_math_macron_and_unicode_scripts_render_without_error(self):
        spec = page_spec({
            'blocks': [
                {'kind': 'text', 'text': 'Mean x̄ and $x^2 + y_1$ plus a² + bₙ.'},
            ]
        })
        with patch.object(Builder, '_run_pen', self._fake_run_pen):
            pages, _, _ = Builder(self.store, self.profile, spec, seed=5).build()
        self.assertGreater(len(pages[0]['strokes']), 5)

    def test_unknown_chi_still_requires_reference(self):
        spec = page_spec({'blocks': [{'kind': 'math', 'latex': r'\chi'}]})
        with self.assertRaisesRegex(InvalidInput, 'labeled reference'):
            Builder(self.store, self.profile, spec, seed=1).build()

    def test_differential_dx_paired_as_continuous_token(self):
        measured = measure_latex(r'\int_0^\infty e^{-\lambda x}\,dx')
        texts = [t['text'] for t in measured['tokens'] if not t['rule']]
        self.assertIn('dx', texts)

    def test_tilde_accent_emits_wave_not_literal_word(self):
        measured = measure_latex(r'\tilde{x}')
        texts = [t['text'] for t in measured['tokens'] if not t['rule']]
        self.assertIn('~', texts)
        self.assertNotIn('tilde', texts)

    def test_personal_math_comma_renders_small_at_baseline(self):
        # Register a personal ',' symbol so Builder.glyph uses typographic sub-box sizing
        import json
        rid = 'sym_comma_test'
        rdir = self.store.root / 'profiles' / self.profile['id'] / rid
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / 'strokes.json').write_text(json.dumps([[{'x': 2.0, 'y': 0.0, 'p': 0.5, 't': 0.0}, {'x': 0.0, 'y': 6.0, 'p': 0.5, 't': 10.0}]]), encoding='utf-8')
        self.profile.setdefault('symbols', {})[','] = [rid]
        spec = page_spec({'blocks': [{'kind': 'math', 'latex': '3,14'}]})
        with patch.object(Builder, '_run_pen', self._fake_run_pen):
            import random
            builder = Builder(self.store, self.profile, spec, seed=3)
            builder.rng = random.Random(3)
            builder.glyph(',', 100.0, 100.0, 8.0, 24.0)
        pts = builder.pages[0]['strokes'][0]['points']
        ys = [p['y'] for p in pts]
        self.assertLessEqual(max(ys) - min(ys), 24.0 * 0.38)
        self.assertGreaterEqual(min(ys), 100.0 + 24.0 * 0.60)

    def test_single_line_math_stays_within_lined_paper_band_and_multiline_excluded(self):
        # 1. Classification
        for single in (
            r'dp[i] = dp[i-1] + dp[i-2] \quad (i \ge 2)',
            r'x^2 + y_1 = z',
            r'S = \sqrt{x^2 + 1}',
        ):
            self.assertFalse(is_multiline_math({'latex': single, **measure_latex(single)}), single)
        for multi in (
            r'\frac{1}{2}',
            r'\binom{n}{k}',
            r'\sum_{i=1}^n x_i',
            r'\begin{cases} x & x \ge 0 \\ -x & x < 0 \end{cases}',
            r'a = 1 \\ b = 2',
        ):
            self.assertTrue(is_multiline_math({'latex': multi, **measure_latex(multi)}), multi)

        # 2. Single-line equation on rule=24 lined paper stays strictly inside one ruled band
        def _fake_desc_pen(_self, content, seed, cb):
            # Include deep 'p' descender so the clamp path is exercised
            if 'p' in content:
                pts = [[(0.0, 2.0), (0.0, 10.5)], [(0.0, 2.0), (1.8, 2.0), (1.8, 4.8), (0.0, 5.0)]]
            else:
                pts = [[(i * 1.8, 2.0), (i * 1.8, 5.0)] for i in range(max(1, len(content)))]
            out, px, py = [], 0.0, 0.0
            for st in pts:
                for i, (nx, ny) in enumerate(st):
                    out.append([nx - px, -(ny - py), 1.0 if i == 0 else 0.0])
                    px, py = nx, ny
            return np.array(out, dtype=np.float32)

        spec = page_spec({
            'paper': {'style': 'lined', 'spacing': 24},
            'layout': 'flow',
            'blocks': [
                {'kind': 'math', 'latex': r'dp[i] = dp[i-1] + dp[i-2] \quad (i \ge 2)'},
                {'kind': 'text', 'text': 'Step 3 (Bottom-up pseudocode)'},
            ],
        })
        with patch.object(Builder, '_run_pen', _fake_desc_pen):
            pages, mapping, warnings = Builder(self.store, self.profile, spec, seed=7).build()
        math_bl = mapping[0]['layoutStart']['y']
        next_bl = mapping[1]['layoutStart']['y']
        self.assertEqual(math_bl, 74.0)
        self.assertEqual(next_bl, 98.0)

        math_ids = set(mapping[0]['strokeIds'])
        math_strokes = [s for s in pages[0]['strokes'] if s['id'] in math_ids]
        self.assertTrue(math_strokes)
        min_y = min(p['y'] for s in math_strokes for p in s['points'])
        max_y = max(p['y'] for s in math_strokes for p in s['points'])
        self.assertGreater(min_y, math_bl - 24.0 + 2.0)
        self.assertLessEqual(max_y, math_bl + 7.0)

        # 3. Multi-line fraction is NOT squeezed into 1 ruled line
        frac_spec = page_spec({
            'paper': {'style': 'lined', 'spacing': 24},
            'layout': 'flow',
            'blocks': [{'kind': 'math', 'latex': r'\frac{dp[i-1] + dp[i-2]}{2}'}],
        })
        with patch.object(Builder, '_run_pen', _fake_desc_pen):
            fpages, fmapping, _ = Builder(self.store, self.profile, frac_spec, seed=7).build()
        f_pts = [p['y'] for s in fpages[0]['strokes'] for p in s['points']]
        self.assertGreater(max(f_pts) - min(f_pts), 30.0)

        # 4. regenerate_block works cleanly on single-line math on lined paper
        prev = {
            'id': '00000000-0000-4000-8000-000000000099',
            'pages': pages,
            'spec': spec,
            'blocks': mapping,
            'generation': {
                'seed': 7,
                'blockSeeds': {m['id']: 7 for m in mapping},
                'warnings': warnings,
            },
        }
        with patch.object(Builder, '_run_pen', _fake_desc_pen):
            new_pages, new_blocks, _, _ = regenerate_block(
                self.store, self.profile, prev, spec, mapping[0]['id'], 21, lambda: False, lambda *a: None
            )
        kept = set(mapping[1]['strokeIds'])
        self.assertEqual(
            [s for s in pages[0]['strokes'] if s['id'] in kept],
            [s for s in new_pages[0]['strokes'] if s['id'] in kept],
        )
        self.assertEqual(new_blocks[0]['layoutStart']['y'], 74.0)

    def test_bracket_spacing_before_and_inside_square_brackets(self):
        for expr, lead_tok in ((r'\mu[1]', 'μ'), (r'dp[1]', 'p'), (r'A[i]', 'A')):
            measured = measure_latex(expr, base_size=24.0)
            toks = measured['tokens']
            lb = next(t for t in toks if t['text'] == '[')
            rb = next(t for t in toks if t['text'] == ']')
            prev_t = next(t for t in toks if t['text'].endswith(lead_tok) and t['x'] < lb['x'])
            inner_t = next(t for t in toks if t['x'] > lb['x'] and t['x'] < rb['x'])
            gap_before = lb['x'] - (prev_t['x'] + prev_t['width'])
            gap_inside_left = inner_t['x'] - (lb['x'] + lb['width'])
            gap_inside_right = rb['x'] - (inner_t['x'] + inner_t['width'])
            self.assertGreaterEqual(gap_before, 4.5, expr)
            self.assertGreaterEqual(gap_inside_left, 4.5, expr)
            self.assertGreaterEqual(gap_inside_right, 4.5, expr)
            for tok in toks:
                self.assertGreaterEqual(tok['x'], 0.0, expr)
                self.assertLessEqual(tok['x'] + tok['width'], measured['width'] + 0.05, expr)


if __name__ == '__main__':
    unittest.main()
