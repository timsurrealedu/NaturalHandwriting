"""Tests for headless LaTeX layout measurement, inline $...$ math, and Unicode super/subscripts."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path

from backend.generation import Builder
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


if __name__ == '__main__':
    unittest.main()
