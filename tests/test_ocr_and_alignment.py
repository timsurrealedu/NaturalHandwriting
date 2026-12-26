"""Unit tests for PARSeq OCR matching, subword stitching, and descender-aware alignment."""
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend import ocr_verifier, references
from backend.generation import Builder
from backend.ocr_verifier import match_target, render_digit_in_context, stroke_neatness_score
from backend.personal_pen import PersonalStrokePen
from backend.schema import page_spec
from backend.storage import Store


def _strokes_to_deltas(polylines):
    rows = []
    px, py = 0.0, 0.0
    for poly in polylines:
        for idx, (nx, ny) in enumerate(poly):
            rows.append([nx - px, -(ny - py), 1.0 if idx == 0 else 0.0])
            px, py = nx, ny
    return np.array(rows, dtype=np.float32)


class OcrAndAlignmentTests(unittest.TestCase):
    def test_match_target_rejects_typos_and_case_mismatches(self):
        rejected = [
            ('Kliah', 'Kuliah', 0.95, 0.85),
            ('dtermines', 'determines', 0.99, 0.95),
            ('Asccess', 'Access', 0.97, 0.88),
            ('Awailability', 'Availability', 0.96, 0.85),
            ('M4', 'MFA', 0.90, 0.80),
            ('tashing', 'Hashing', 0.95, 0.85),
            ('-107', '-1.07', 0.99, 0.98),
            ('0,553', '0.533', 0.95, 0.85),
            ('-3.7', '-3.77', 0.95, 0.85),
            ('0.7004', '0.004', 0.95, 0.85),
            ('11', '1', 0.97, 0.95),
            ('0, 04', '0.004', 0.95, 0.85),
            ('hashing', 'Hashing', 0.95, 0.90),
            ('mfa', 'MFA', 0.95, 0.90),
            ('R', 'R', 0.65, 0.65),
            ('0.55', '0.55', 0.80, 0.65),
        ]
        for pred, target, mc, minc in rejected:
            passed, _, _ = match_target(pred, target, mc, minc)
            self.assertFalse(passed, f'Expected rejection for {pred!r} vs {target!r}')

    def test_match_target_accepts_exact_and_ambiguous_case_pairs(self):
        accepted = [
            ('1', '1', 0.75, 0.72, True),
            ('MFA', 'MFA', 0.85, 0.60, True),
            ('Kuliah', 'Kuliah', 0.90, 0.75, True),
            ('-0.533', '-0.533', 0.92, 0.72, True),
            ('Konsekuensi', 'Konsekuensi', 0.95, 0.80, True),
            ('Satu', 'satu', 0.92, 0.80, False),
        ]
        for pred, target, mc, minc, exp_exact in accepted:
            passed, exact_case, _ = match_target(pred, target, mc, minc)
            self.assertTrue(passed, f'Expected acceptance for {pred!r} vs {target!r}')
            self.assertEqual(exact_case, exp_exact)

    def test_match_target_mixed_alnum_equiv(self):
        for pred, target, mc, minc in [
            ('RI', 'R1', 0.94, 0.85),
            ('tl', 't1', 0.88, 0.78),
            ('10', 'I0', 0.96, 0.90),
        ]:
            passed, exact_case, _ = match_target(pred, target, mc, minc)
            self.assertTrue(passed, f'Expected mixed-alnum acceptance for {pred!r} vs {target!r}')
            self.assertFalse(exact_case)
        for pred, target, mc, minc in [
            ('IO', '10', 0.98, 0.95),
            ('1n', 'In', 0.98, 0.95),
        ]:
            passed, _, _ = match_target(pred, target, mc, minc)
            self.assertFalse(passed, f'Expected rejection for {pred!r} vs {target!r}')

    def test_split_point(self):
        self.assertEqual(PersonalStrokePen._split_point('-1.07'), ('-1', '.07'))
        self.assertEqual(PersonalStrokePen._split_point('0.533'), ('0', '.533'))
        self.assertEqual(PersonalStrokePen._split_point('MFA'), ('MF', 'A'))
        self.assertEqual(PersonalStrokePen._split_point('Kuliah'), ('Kul', 'iah'))

    def test_stitch_subwords_aligns_baseline_and_strips_stray_dot(self):
        left = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (2.0, 4.0), (2.0, 0.0)],
            [(3.0, 0.0), (3.0, 4.0), (5.0, 4.0)],
        ])
        # Right starts with a tiny stray dot at (-5, -5) far left of actual letter at (1, 10..14)
        right = _strokes_to_deltas([
            [(-5.0, -5.0), (-4.9, -4.9)],
            [(1.0, 10.0), (1.0, 14.0), (3.0, 14.0), (3.0, 10.0)],
        ])
        joined = PersonalStrokePen._stitch_subwords(left, right, gap=0.55)
        pos, _, _, _, _, _ = PersonalStrokePen._decode_polylines(joined)
        self.assertEqual(len(pos), 3)  # stray dot stripped
        left_maxx = max(p[0] for st in pos[:2] for p in st)
        right_minx = min(p[0] for p in pos[2])
        self.assertAlmostEqual(right_minx - left_maxx, 0.55, delta=0.15)
        left_base = max(p[1] for p in pos[1])
        right_base = max(p[1] for p in pos[2])
        self.assertAlmostEqual(left_base, right_base, delta=0.15)

    def test_short_descender_word_stays_level_and_dash_centers(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'you'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # Synthetic 'you': 'y' dips to y=9.0 on left, 'o' and 'u' sit flat at y=4.0
            you_deltas = _strokes_to_deltas([
                [(0.0, 0.0), (1.0, 4.0), (2.0, 0.0), (1.0, 9.0)],
                [(3.5, 0.0), (3.5, 4.0), (5.5, 4.0), (5.5, 0.0), (3.5, 0.0)],
                [(7.0, 0.0), (7.0, 4.0), (9.0, 4.0), (9.0, 0.0)],
            ])
            builder._run_pen = lambda content, seed, cb: you_deltas
            paths, _, _ = builder._neural_aligned('you', 18)
            y_bot = max(p[1] for p in paths[0])
            o_bot = max(p[1] for p in paths[1])
            u_bot = max(p[1] for p in paths[2])
            self.assertLess(abs(o_bot - u_bot), 0.5)
            self.assertGreater(y_bot, o_bot + 2.0)

            dash_deltas = _strokes_to_deltas([[(0.0, 0.0), (4.0, 0.05)]])
            builder._run_pen = lambda content, seed, cb: dash_deltas
            d_paths, _, d_bl = builder._neural_aligned('-', 18)
            d_h = max(p[1] for p in d_paths[0]) - min(p[1] for p in d_paths[0])
            self.assertGreater(d_bl, d_h * 0.5)

    def test_pass2a_repairs_floating_and_sinking_non_descenders_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'berwenang'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # Synthetic 'berwenang': 'b' at y=4.0, sunken 'e' at y=6.0 (non-descender!),
            # floating 'n' at y=2.0, 'a' at y=4.0, true descender 'g' at y=8.5 on right
            bw_deltas = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 4.0), (1.5, 4.0), (1.5, 2.5), (0.0, 2.5)],   # b (bot=4.0)
                [(2.5, 2.5), (3.5, 2.5), (2.5, 6.0), (3.8, 6.0)],               # sunken e (bot=6.0)
                [(5.0, 0.5), (5.0, 2.0), (6.2, 0.5), (6.2, 2.0)],               # floating n (bot=2.0)
                [(7.5, 2.2), (7.5, 4.0), (8.8, 4.0), (8.8, 2.2)],               # a (bot=4.0)
                [(10.0, 2.2), (10.0, 4.0), (11.2, 4.0), (11.2, 8.5), (10.0, 8.5)],  # g (bot=8.5)
            ])
            builder._run_pen = lambda content, seed, cb: bw_deltas
            paths, _, _ = builder._neural_aligned('berwenang', 18)
            bots = [max(p[1] for p in st) for st in paths]
            # Sunken 'e' and floating 'n' pulled close to 'b'/'a' baseline, while 'g' stays deep
            self.assertLess(abs(bots[1] - bots[0]), 1.8)
            self.assertLess(abs(bots[2] - bots[0]), 1.8)
            self.assertGreater(bots[4], bots[0] + 3.0)

    def test_pass2b_compresses_internal_canyon_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Masquerade'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # 'M' at x=[0, 2], huge canyon gap of 6.0 units before 'as' at x=[8, 12]
            masq_deltas = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 4.0), (1.0, 2.0), (2.0, 4.0), (2.0, 0.0)],
                [(8.0, 2.0), (8.0, 4.0), (9.5, 4.0), (9.5, 2.0)],
                [(10.5, 2.0), (10.5, 4.0), (12.0, 4.0), (12.0, 2.0)],
            ])
            builder._run_pen = lambda content, seed, cb: masq_deltas
            paths, _, _ = builder._neural_aligned('Masquerade', 18)
            m_maxx = max(p[0] for p in paths[0])
            a_minx = min(p[0] for p in paths[1])
            core_h = max(p[1] for st in paths for p in st) - min(p[1] for st in paths for p in st)
            self.assertLess((a_minx - m_maxx) / max(core_h, 1.0), 0.35)

    def test_stroke_neatness_score_prefers_level_even_strokes(self):
        clean_word = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (1.5, 4.0), (1.5, 0.0)],
            [(2.1, 0.0), (2.1, 4.0), (3.6, 4.0), (3.6, 0.0)],
            [(4.2, 0.0), (4.2, 4.0), (5.7, 4.0), (5.7, 0.0)],
        ])
        messy_word = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (1.5, 4.0), (1.5, 0.0)],
            [(6.5, -2.0), (6.5, 1.8), (8.0, 1.8), (8.0, -2.0)],  # canyon + floating
            [(8.6, 0.0), (8.6, 4.0), (10.1, 4.0), (10.1, 0.0)],
        ])
        self.assertGreater(stroke_neatness_score(clean_word, 'abc'), stroke_neatness_score(messy_word, 'abc'))

    def test_stitch_dash_centers_vertically_without_shrinking_digits(self):
        dash = _strokes_to_deltas([[(0.0, 2.0), (2.2, 2.0)]])
        digits = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (1.8, 4.0), (1.8, 0.0), (0.0, 0.0)],
            [(2.5, 0.0), (2.5, 4.0), (4.2, 4.0), (4.2, 0.0)],
        ])
        joined = PersonalStrokePen._stitch_subwords(dash, digits, gap=0.55)
        pos, _, _, _, _, _ = PersonalStrokePen._decode_polylines(joined)
        self.assertEqual(len(pos), 3)
        dash_mid_y = 0.5 * (min(p[1] for p in pos[0]) + max(p[1] for p in pos[0]))
        dig_mid_y = 0.5 * (min(p[1] for p in pos[1]) + max(p[1] for p in pos[1]))
        dig_h = max(p[1] for p in pos[1]) - min(p[1] for p in pos[1])
        self.assertAlmostEqual(dash_mid_y, dig_mid_y, delta=0.25)
        self.assertAlmostEqual(dig_h, 4.0, delta=0.1)

    def test_numeric_neatness_penalizes_mismatched_digit_heights(self):
        even_nums = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (1.6, 4.0), (1.6, 0.0), (0.0, 0.0)],
            [(2.2, 0.0), (2.2, 4.0), (3.8, 4.0), (3.8, 0.0)],
            [(4.4, 0.0), (4.4, 4.0), (6.0, 4.0), (6.0, 0.0)],
        ])
        squished_nums = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.0), (1.6, 5.0), (1.6, 0.0), (0.0, 0.0)],
            [(2.2, 3.0), (2.2, 5.0), (3.4, 5.0), (3.4, 3.0)],
            [(4.0, 3.0), (4.0, 5.0), (5.2, 5.0), (5.2, 3.0)],
        ])
        self.assertGreater(stroke_neatness_score(even_nums, '0.533'), stroke_neatness_score(squished_nums, '0.533'))

    def test_glyph_routes_punctuation_symbols_without_neural_or_provisional_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'a'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            called = []
            builder._neural_aligned = lambda c, h: called.append(c) or ([], 0.0, 0.0)
            for sym in ('.', ',', '-'):
                builder.glyph(sym, 60.0, 100.0, 12.0, 20.0)
            self.assertEqual(called, [])
            self.assertEqual(builder.warnings, [])
            self.assertGreaterEqual(len(builder.page['strokes']), 3)

    def test_equation_writes_multichar_alnum_tokens_via_single_write_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({
                'title': 'Test',
                'paper': {'style': 'grid', 'spacing': 24},
                'blocks': [{
                    'kind': 'math',
                    'latex': '3.82',
                    'width': 80,
                    'height': 26,
                    'tokens': [{'text': '3.82', 'x': 2, 'y': 2, 'width': 44, 'height': 20, 'rule': False}],
                }],
            })
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            write_calls, glyph_calls = [], []
            builder.write_run = lambda content, *args, **kwargs: write_calls.append(content) or 40.0
            builder.glyph = lambda char, *args, **kwargs: glyph_calls.append(char)
            builder.equation(spec['blocks'][0])
            self.assertEqual(write_calls, ['3.82'])
            self.assertEqual(glyph_calls, [])

    def test_equation_pairs_sqrt_with_full_vinculum_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({
                'title': 'Test',
                'paper': {'style': 'grid', 'spacing': 24},
                'blocks': [{
                    'kind': 'math',
                    'latex': r'\sqrt{LC}',
                    'width': 90,
                    'height': 36,
                    'tokens': [
                        {'text': '√', 'x': 4, 'y': 2, 'width': 16, 'height': 24, 'rule': False},
                        {'text': '', 'x': 18, 'y': 3, 'width': 44, 'height': 1, 'rule': True},
                        {'text': 'LC', 'x': 22, 'y': 6, 'width': 36, 'height': 20, 'rule': False},
                    ],
                }],
            })
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            builder.write_run = lambda content, *args, **kwargs: 30.0
            builder.equation(spec['blocks'][0])
            self.assertEqual(len(builder.page['strokes']), 1)
            pts = builder.page['strokes'][0]['points']
            # Continuous stroke spans from left of '√' (52+4=56) across full vinculum past right edge (52+18+44=114)
            self.assertLess(min(p['x'] for p in pts), 58.0)
            self.assertGreater(max(p['x'] for p in pts), 114.0)
            self.assertIn('Provisional symbol: √', builder.warnings[0])

    def test_personal_paths_preserves_wide_arrow_aspect_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            wide_arrow = [
                [{'x': 10.0, 'y': 14.0}, {'x': 46.0, 'y': 14.0}],
                [{'x': 38.0, 'y': 8.0}, {'x': 46.0, 'y': 14.0}, {'x': 38.0, 'y': 20.0}],
            ]
            ref_dir = store.root / 'profiles' / profile['id'] / 'vec_arrow_00'
            ref_dir.mkdir(parents=True, exist_ok=True)
            (ref_dir / 'strokes.json').write_text(__import__('json').dumps(wide_arrow))
            profile['symbols'] = {'→': ['vec_arrow_00']}

            from backend import marks
            paths = marks.personal_paths(store, profile, '→', random.Random(1), target_w=14.0, target_h=20.0)
            pts = [p for st in paths for p in st]
            rendered_w = (max(p['x'] for p in pts) - min(p['x'] for p in pts)) * 14.0
            rendered_h = (max(p['y'] for p in pts) - min(p['y'] for p in pts)) * 20.0
            self.assertAlmostEqual(rendered_w / max(rendered_h, 1e-6), 36.0 / 12.0, delta=0.15)

    def test_pass2d_harmonizes_digit_heights_dots_and_flying_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '5.82'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # Digit '5' belly (h=3.0) + wide flying roof (w=7.0 above) + tiny sunken dot + giant '8' (h=5.2) + '2' (h=4.6)
            noisy_num = _strokes_to_deltas([
                [(0.0, 2.0), (0.0, 5.0), (1.8, 5.0), (1.8, 3.2), (0.0, 3.2)],          # small '5' belly y=[2..5]
                [(-0.2, 0.3), (6.8, 0.3)],                                             # huge flying bar w=7.0 at y=0.3
                [(2.2, 6.2), (2.3, 6.3)],                                              # sunken tiny dot
                [(3.2, -0.2), (3.2, 5.0), (5.0, 5.0), (5.0, -0.2), (3.2, -0.2)],       # giant '8' h=5.2
                [(5.6, 0.4), (5.6, 5.0), (7.4, 5.0), (7.4, 0.4)],                      # '2' h=4.6
            ])
            self.assertLess(stroke_neatness_score(noisy_num, '5.82'), -1.5)
            builder._run_pen = lambda content, seed, cb: noisy_num
            paths, _, _ = builder._neural_aligned('5.82', 18)
            hs = [max(p[1] for p in st) - min(p[1] for p in st) for st in paths]
            # Flying bar (paths[1]) compressed narrower than giant 7.0 span; digit 5 and 8 closer in height; dot not sunken
            bar_w = max(p[0] for p in paths[1]) - min(p[0] for p in paths[1])
            dig_hs = [hs[0], hs[3], hs[4]]
            self.assertLess(max(dig_hs) / max(min(dig_hs), 0.1), 1.35)
            self.assertLess(bar_w, max(dig_hs) * 1.1)
            dot_bot = max(p[1] for p in paths[2])
            bl_med = sorted(max(p[1] for p in paths[i]) for i in (0, 3, 4))[1]
            self.assertAlmostEqual(dot_bot, bl_med, delta=max(dig_hs) * 0.25)

    def test_neatness_penalizes_collisions_crushed_2char_and_squat_j(self):
        colliding_82 = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (2.2, 4.0), (2.2, 0.0), (0.0, 0.0)],
            [(2.0, 0.0), (4.0, 0.0), (2.0, 4.0), (4.0, 4.0)],  # overlaps '8' at x=[2.0..2.2]
        ])
        clean_82 = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 4.0), (2.0, 4.0), (2.0, 0.0), (0.0, 0.0)],
            [(2.6, 0.0), (4.4, 0.0), (2.6, 4.0), (4.4, 4.0)],
        ])
        self.assertLess(stroke_neatness_score(colliding_82, '82'), -0.5)
        self.assertGreater(stroke_neatness_score(clean_82, '82'), stroke_neatness_score(colliding_82, '82'))

        crushed_ub = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.0), (1.8, 5.0), (1.8, 0.0)],
            [(1.7, 0.0), (1.7, 5.0), (3.4, 5.0), (3.4, 0.0)],
        ])
        clean_ub = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.0), (2.2, 5.0), (2.2, 0.0)],
            [(2.9, 0.0), (2.9, 5.0), (5.2, 5.0), (5.2, 0.0)],
        ])
        self.assertLess(stroke_neatness_score(crushed_ub, 'UB'), -0.6)
        self.assertGreater(stroke_neatness_score(clean_ub, 'UB'), -0.2)

        squat_j = _strokes_to_deltas([[(0.0, 0.0), (3.7, 0.0), (3.7, 4.2), (1.5, 4.2)]])
        upright_j = _strokes_to_deltas([[(1.2, 0.0), (2.8, 0.0), (2.8, 5.2), (0.6, 5.2), (0.2, 4.2)]])
        self.assertLess(stroke_neatness_score(squat_j, 'J'), -0.3)
        self.assertGreater(stroke_neatness_score(upright_j, 'J'), -0.05)

    def test_pass2d_separates_colliding_digits_and_2char_symbols_keeping_multistroke_digits(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '0.821'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # 0, dot, 8, colliding 2 (overlaps 8 by 0.25), 1
            colliding_0821 = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 4.0), (1.8, 4.0), (1.8, 0.0), (0.0, 0.0)],
                [(2.1, 3.8), (2.2, 3.9)],
                [(2.6, 0.0), (2.6, 4.0), (4.4, 4.0), (4.4, 0.0), (2.6, 0.0)],
                [(4.15, 0.0), (6.0, 0.0), (4.15, 4.0), (6.0, 4.0)],
                [(6.6, 0.0), (6.6, 4.0)],
            ])
            builder._run_pen = lambda content, seed, cb: colliding_0821
            paths, _, _ = builder._neural_aligned('0.821', 18)
            max_8 = max(p[0] for p in paths[2])
            min_2 = min(p[0] for p in paths[3])
            self.assertGreater(min_2 - max_8, 0.5)

            # Multi-stroke '4' followed by colliding '5' should keep '4' strokes together and separate '5'
            four_five = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 2.5), (2.0, 2.5)],
                [(1.5, 0.0), (1.5, 4.0)],
                [(1.85, 0.0), (1.85, 4.0), (3.8, 4.0)],
            ])
            builder._run_pen = lambda content, seed, cb: four_five
            p45, _, _ = builder._neural_aligned('45', 18)
            self.assertLess(min(p[0] for p in p45[1]), max(p[0] for p in p45[0]))
            self.assertGreater(min(p[0] for p in p45[2]), max(p[0] for p in p45[0]))

    def test_glyph_uniform_scaling_and_equation_centering(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({
                'title': 'Test',
                'paper': {'style': 'grid', 'spacing': 24},
                'blocks': [{
                    'kind': 'math',
                    'latex': 'UB + J',
                    'width': 120,
                    'height': 30,
                    'tokens': [
                        {'text': 'UB', 'x': 0, 'y': 5, 'width': 48, 'height': 20, 'rule': False},
                        {'text': 'J', 'x': 60, 'y': 5, 'width': 30, 'height': 20, 'rule': False},
                    ],
                }],
            })
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            # Mock _neural_aligned: advance=16, ink_bl=16, glyph width=8..24
            builder._neural_aligned = lambda content, height, row_spacing=None: (
                [[(0.0, 0.0), (0.0, 16.0), (16.0, 16.0)]], 16.0, 16.0
            )
            builder.equation(spec['blocks'][0])
            self.assertEqual(len(builder.page['strokes']), 2)
            ub_pts = builder.page['strokes'][0]['points']
            j_pts = builder.page['strokes'][1]['points']
            # 'UB' centered in [52, 100]: advance=16, width=48 -> draw_x = 52 + 0.45*(48-16) = 66.4
            self.assertAlmostEqual(min(p['x'] for p in ub_pts), 66.4, delta=1.5)
            # 'J' centered in [112, 142]: advance=16, width=30 -> draw_x = 112 + 0.5*(30-16) = 119.0; uniform height=16
            self.assertAlmostEqual(min(p['x'] for p in j_pts), 119.0, delta=1.5)
            j_h = max(p['y'] for p in j_pts) - min(p['y'] for p in j_pts)
            self.assertAlmostEqual(j_h, 16.0, delta=1.5)

    def test_single_digit_context_ocr_accepts_upright_1_4_8_9_and_rejects_malformed(self):
        upright_1 = _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0)]])
        tick_1 = _strokes_to_deltas([[(-0.6, 0.8), (0.0, 0.0), (0.0, 6.0)]])
        bad_7_as_1 = _strokes_to_deltas([[(0.0, 0.0), (3.2, 0.0), (1.0, 6.0)]])
        clean_4 = _strokes_to_deltas([[(0.0, 0.0), (0.0, 3.2), (3.0, 3.2)], [(2.2, 0.0), (2.2, 6.0)]])
        bad_tri_4 = _strokes_to_deltas([[(1.8, 0.0), (0.0, 5.5), (3.6, 5.5), (1.8, 0.0)]])
        clean_8 = _strokes_to_deltas([[(1.5, 0.0), (0.3, 1.2), (1.5, 2.8), (2.7, 4.4), (1.5, 6.0), (0.2, 4.5), (1.5, 2.8), (2.6, 1.3), (1.5, 0.0)]])
        clean_9 = _strokes_to_deltas([[(2.4, 1.2), (1.3, 0.0), (0.2, 1.2), (1.2, 2.6), (2.5, 1.6), (2.3, 6.0)]])
        bad_gt_7 = _strokes_to_deltas([[(0.0, 0.0), (3.0, 2.5), (0.0, 5.0)]])

        for seq in (upright_1, tick_1, clean_4, clean_8, clean_9):
            im = render_digit_in_context(seq)
            self.assertIsNotNone(im)
            self.assertGreater(im.width, im.height)

        if not ocr_verifier.is_available():
            self.skipTest('PARSeq dependencies unavailable')
        try:
            verifier = ocr_verifier.get_verifier()
        except Exception as exc:
            self.skipTest(f'PARSeq model unavailable: {exc}')

        res_1 = verifier.verify_batch([upright_1, tick_1, bad_7_as_1], '1')
        self.assertTrue(res_1[0]['passed'])
        self.assertTrue(res_1[1]['passed'])
        self.assertFalse(res_1[2]['passed'])

        res_4 = verifier.verify_batch([clean_4, bad_tri_4], '4')
        self.assertTrue(res_4[0]['passed'])
        self.assertFalse(res_4[1]['passed'])

        self.assertTrue(verifier.verify_batch([clean_8], '8')[0]['passed'])
        self.assertTrue(verifier.verify_batch([clean_9], '9')[0]['passed'])
        self.assertFalse(verifier.verify_batch([bad_gt_7], '7')[0]['passed'])

    def test_neatness_penalizes_slanted_lopsided_digits_preserving_natural_variance(self):
        # Natural slight slant (~0.06) on '4' gets zero slant penalty (vs extreme slant ~0.30)
        natural_4 = _strokes_to_deltas([[(0.3, 0.0), (0.1, 3.2), (2.5, 3.2)], [(2.5, 0.0), (2.2, 1.5), (1.8, 3.0), (1.5, 4.5), (1.1, 6.0)]])
        slanted_4 = _strokes_to_deltas([[(2.4, 0.0), (1.4, 3.2), (3.8, 3.2)], [(4.4, 0.0), (3.7, 1.5), (3.0, 3.0), (2.3, 4.5), (1.6, 6.0)]])
        self.assertGreater(stroke_neatness_score(natural_4, '4'), stroke_neatness_score(slanted_4, '4') + 0.35)

        # Wide L/T-base '1' and lopsided '8' are penalized
        wide_1 = _strokes_to_deltas([[(2.0, 0.0), (2.0, 5.0)], [(0.0, 5.0), (4.0, 5.0)]])
        upright_1 = _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0)]])
        self.assertGreater(stroke_neatness_score(upright_1, '1'), -0.05)
        self.assertLess(stroke_neatness_score(wide_1, '1'), -0.30)

        lopsided_8 = _strokes_to_deltas([[(2.8, 0.0), (1.6, 1.5), (2.2, 3.0), (1.0, 4.5), (0.2, 6.0), (0.0, 4.5), (2.0, 3.0), (3.6, 1.5), (2.8, 0.0)]])
        balanced_8 = _strokes_to_deltas([[(1.5, 0.0), (0.3, 1.2), (1.5, 2.8), (2.7, 4.4), (1.5, 6.0), (0.2, 4.5), (1.5, 2.8), (2.6, 1.3), (1.5, 0.0)]])
        self.assertGreater(stroke_neatness_score(balanced_8, '8'), -0.05)
        self.assertLess(stroke_neatness_score(lopsided_8, '8'), stroke_neatness_score(balanced_8, '8'))

        # Opposing slants inside a multi-digit number ('14') are penalized
        opposing_14 = _strokes_to_deltas([
            [(1.5, 0.0), (0.0, 6.0)],
            [(2.4, 0.0), (3.0, 3.2), (5.5, 3.2)],
            [(4.4, 0.0), (5.6, 6.0)],
        ])
        aligned_14 = _strokes_to_deltas([
            [(0.2, 0.0), (0.0, 6.0)],
            [(1.5, 0.0), (1.5, 3.2), (4.2, 3.2)],
            [(3.6, 0.0), (3.5, 6.0)],
        ])
        self.assertLess(stroke_neatness_score(opposing_14, '14'), stroke_neatness_score(aligned_14, '14'))

    def test_pass2d_damps_extreme_digit_slant_with_natural_deadband_and_preserves_clearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '4'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            def _slant_of(paths):
                pts = [p for st in paths for p in st]
                miny, maxy = min(p[1] for p in pts), max(p[1] for p in pts)
                h = maxy - miny
                tx = [p[0] for p in pts if p[1] <= miny + 0.30 * h]
                bx = [p[0] for p in pts if p[1] >= maxy - 0.30 * h]
                return (sum(tx) / len(tx) - sum(bx) / len(bx)) / h

            # 1. Subtle natural slant (+0.05) is left untouched
            subtle_4 = _strokes_to_deltas([[(0.3, 0.0), (0.1, 3.0), (2.5, 3.0)], [(2.5, 0.0), (1.1, 6.0)]])
            builder._run_pen = lambda content, seed, cb: subtle_4
            p_sub, _, _ = builder._neural_aligned('4', 18)
            self.assertAlmostEqual(_slant_of(p_sub), 0.05, delta=0.03)

            # 2. Extreme positive slant (+0.25) and negative slant (-0.25) are damped cleanly in the right direction
            pos_4 = _strokes_to_deltas([[(1.8, 0.0), (1.2, 3.0), (3.2, 3.0)], [(3.4, 0.0), (2.6, 3.0), (1.8, 6.0)]])
            builder._run_pen = lambda content, seed, cb: pos_4
            p_pos, _, _ = builder._neural_aligned('4', 18)
            self.assertLess(abs(_slant_of(p_pos)), 0.14)

            neg_4 = _strokes_to_deltas([[(0.3, 0.0), (0.9, 3.0), (3.2, 3.0)], [(1.8, 0.0), (2.2, 3.0), (2.55, 6.0)]])
            builder._run_pen = lambda content, seed, cb: neg_4
            p_neg, _, _ = builder._neural_aligned('4', 18)
            self.assertLess(abs(_slant_of(p_neg)), 0.22)
            self.assertGreater(_slant_of(p_neg), -0.22)

            # 3. Multi-digit slanted '49' damps slant without creating neighbor collision
            slanted_49 = _strokes_to_deltas([
                [(1.5, 0.0), (0.8, 3.0), (3.0, 3.0)],
                [(3.2, 0.0), (2.8, 1.5), (2.4, 3.0), (2.0, 4.5), (1.7, 6.0)],
                [(6.0, 1.2), (5.0, 0.0), (4.0, 1.2), (5.0, 2.5), (6.1, 1.4), (5.4, 3.8), (4.6, 6.0)],
            ])
            builder._run_pen = lambda content, seed, cb: slanted_49
            p_49, _, _ = builder._neural_aligned('49', 18)
            max_4_x = max(p[0] for st in p_49[:2] for p in st)
            min_9_x = min(p[0] for p in p_49[2])
            self.assertGreater(min_9_x - max_4_x, 0.4)

    def test_neatness_penalizes_malformed_2_4_5_7_and_accepts_clean(self):
        clean_2 = _strokes_to_deltas([[(0.2, 0.8), (1.2, 0.0), (2.4, 0.8), (1.8, 3.0), (0.2, 5.8), (2.6, 5.8)]])
        e_as_2 = _strokes_to_deltas([[(0.3, 2.6), (1.4, 1.8), (1.2, 0.2), (0.2, 1.8), (0.3, 2.8), (0.4, 5.2), (1.0, 5.6)]])
        self.assertGreater(stroke_neatness_score(clean_2, '2'), -0.05)
        self.assertLess(stroke_neatness_score(e_as_2, '2'), -0.70)

        plus_as_4 = _strokes_to_deltas([[(1.8, 0.0), (1.8, 6.0)], [(0.2, 3.0), (3.4, 3.0)]])
        clean_4 = _strokes_to_deltas([[(0.3, 0.0), (0.1, 3.2), (2.6, 3.2), (2.6, 0.0), (2.2, 6.0)]])
        self.assertGreater(stroke_neatness_score(clean_4, '4'), -0.05)
        self.assertLess(stroke_neatness_score(plus_as_4, '4'), -0.70)

        barless_5 = _strokes_to_deltas([[(0.6, 0.2), (0.2, 2.8), (2.2, 3.4), (2.0, 5.6), (0.2, 5.8)]])
        clean_5 = _strokes_to_deltas([[(2.4, 0.0), (0.3, 0.0), (0.2, 2.6), (2.2, 3.2), (2.4, 5.2), (0.4, 5.8)]])
        self.assertGreater(stroke_neatness_score(clean_5, '5'), -0.05)
        self.assertLess(stroke_neatness_score(barless_5, '5'), -0.70)

        gt_as_7 = _strokes_to_deltas([[(0.2, 0.0), (3.0, 2.8), (0.2, 5.8)]])
        clean_7 = _strokes_to_deltas([[(0.2, 0.2), (2.8, 0.2), (1.4, 5.8)], [(0.8, 3.0), (2.4, 3.0)]])
        self.assertGreater(stroke_neatness_score(clean_7, '7'), stroke_neatness_score(gt_as_7, '7') + 0.60)

    def test_neatness_penalizes_tight_and_fused_multidigit_allowing_airy_spacing(self):
        # Airy gap ~0.24*h gets zero canyon/collision penalty
        airy_48 = _strokes_to_deltas([
            [(0.2, 0.0), (0.1, 3.0), (2.6, 3.0), (2.6, 0.0), (2.4, 6.0)],
            [(4.04, 0.0), (3.94, 1.5), (4.8, 3.0), (5.8, 4.5), (4.8, 6.0), (3.94, 4.5), (4.8, 3.0), (5.7, 1.5), (4.04, 0.0)],
        ])
        tight_48 = _strokes_to_deltas([
            [(0.2, 0.0), (0.1, 3.0), (2.6, 3.0), (2.6, 0.0), (2.4, 6.0)],
            [(2.96, 0.0), (2.86, 1.5), (3.8, 3.0), (4.8, 4.5), (3.8, 6.0), (2.86, 4.5), (3.8, 3.0), (4.7, 1.5), (2.96, 0.0)],
        ])
        fused_48 = _strokes_to_deltas([
            [(0.2, 0.0), (0.1, 3.0), (2.6, 3.0), (2.6, 0.0), (2.4, 6.0), (3.4, 0.0), (6.0, 3.0), (3.4, 6.0)],
        ])
        self.assertGreater(stroke_neatness_score(airy_48, '48'), -0.05)
        self.assertLess(stroke_neatness_score(tight_48, '48'), -0.45)
        self.assertLess(stroke_neatness_score(fused_48, '48'), -1.5)

    def test_pass2b_and_pass2db_preserve_airy_number_spacing_and_expand_tight_digits(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '-0.45'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # Airy 0.25*h spacing between '4' and '8' is preserved (not crushed by Pass 2b)
            airy_48 = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 3.0), (2.4, 3.0), (2.4, 0.0), (2.4, 6.0)],
                [(3.9, 0.0), (3.9, 6.0), (5.9, 6.0), (5.9, 0.0), (3.9, 0.0)],
            ])
            builder._run_pen = lambda content, seed, cb: airy_48
            p_airy, _, _ = builder._neural_aligned('48', 18)
            h_4 = max(p[1] for p in p_airy[0]) - min(p[1] for p in p_airy[0])
            gap_airy = min(p[0] for p in p_airy[1]) - max(p[0] for p in p_airy[0])
            self.assertGreater(gap_airy / h_4, 0.20)

            # Cramped '-0.45' expands minus, dot, and '4'/'5' cleanly
            cramped = _strokes_to_deltas([
                [(0.0, 3.0), (1.2, 3.0)],                                              # '-'
                [(1.25, 0.0), (1.25, 6.0), (3.25, 6.0), (3.25, 0.0), (1.25, 0.0)],     # '0'
                [(3.30, 5.8), (3.45, 5.9)],                                            # '.'
                [(3.50, 0.0), (3.50, 3.0), (5.50, 3.0), (5.50, 0.0), (5.50, 6.0)],     # '4'
                [(5.55, 0.0), (5.55, 3.0), (7.55, 3.0), (7.55, 6.0), (5.55, 6.0)],     # '5'
            ])
            builder._run_pen = lambda content, seed, cb: cramped
            p_exp, _, _ = builder._neural_aligned('-0.45', 18)
            h_0 = max(p[1] for p in p_exp[1]) - min(p[1] for p in p_exp[1])
            self.assertGreater((min(p[0] for p in p_exp[1]) - max(p[0] for p in p_exp[0])) / h_0, 0.12)
            self.assertGreater((min(p[0] for p in p_exp[4]) - max(p[0] for p in p_exp[3])) / h_0, 0.15)

    def test_numeric_step_length_scales_for_complex_multidigit_numbers(self):
        self.assertGreaterEqual(PersonalStrokePen._numeric_step_length('480'), 72)
        self.assertGreaterEqual(PersonalStrokePen._numeric_step_length('7542'), 92)

    def test_neatness_rejects_multidigit_barless_5_and_detached_7_crossbar(self):
        clean_75 = _strokes_to_deltas([
            [(0.2, 0.2), (2.8, 0.2), (1.4, 5.8)],
            [(0.8, 3.0), (2.4, 3.0)],
            [(4.2, 0.2), (4.0, 2.8), (6.2, 3.2), (6.0, 5.6), (4.2, 5.8)],
            [(4.1, 0.2), (6.5, 0.2)],
        ])
        barless_5_in_75 = _strokes_to_deltas([
            [(0.2, 0.2), (2.8, 0.2), (1.4, 5.8)],
            [(0.8, 3.0), (2.4, 3.0)],
            [(4.2, 0.2), (4.0, 2.8), (6.2, 3.2), (6.0, 5.6), (4.2, 5.8)],
        ])
        detached_7_in_75 = _strokes_to_deltas([
            [(0.2, 0.2), (2.8, 0.2), (1.4, 5.8)],
            [(2.6, 3.0), (4.0, 3.0)],
            [(5.2, 0.2), (5.0, 2.8), (7.2, 3.2), (7.0, 5.6), (5.2, 5.8)],
            [(5.1, 0.2), (7.5, 0.2)],
        ])
        clean_score = stroke_neatness_score(clean_75, '75')
        self.assertGreater(clean_score, -0.15)
        self.assertLess(stroke_neatness_score(barless_5_in_75, '75'), clean_score - 0.8)
        self.assertLess(stroke_neatness_score(detached_7_in_75, '75'), clean_score - 0.8)

    def test_pass2d_preserves_5_roof_and_centers_drifted_7_crossbar(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '75'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # '7' with right-drifted crossbar + '5' with separate top roof stroke
            raw_75 = _strokes_to_deltas([
                [(0.2, 0.2), (2.8, 0.2), (2.1, 3.0), (1.4, 5.8)],  # '7' main
                [(2.3, 3.0), (3.8, 3.0)],                          # '7' drifted crossbar (right of stem x=2.1)
                [(4.5, 0.4), (4.3, 2.8), (6.4, 3.3), (6.2, 5.6), (4.4, 5.8)],  # '5' body
                [(4.4, 0.2), (6.6, 0.2)],                          # '5' separate top roof
            ])
            builder._run_pen = lambda content, seed, cb: raw_75
            pts_75, _, _ = builder._neural_aligned('75', 18)
            self.assertEqual(len(pts_75), 4)

            # '7' crossbar must cross the '7' stem horizontally
            y7_min = min(p[1] for p in pts_75[0])
            y7_max = max(p[1] for p in pts_75[0])
            stem_mid_xs = [p[0] for p in pts_75[0] if y7_min + 0.2 * (y7_max - y7_min) <= p[1] <= y7_min + 0.8 * (y7_max - y7_min)]
            bar7_min_x = min(p[0] for p in pts_75[1])
            bar7_max_x = max(p[0] for p in pts_75[1])
            stem_mid_x = sum(stem_mid_xs) / len(stem_mid_xs)
            self.assertLess(bar7_min_x, stem_mid_x)
            self.assertGreater(bar7_max_x, stem_mid_x)

            # '5' roof must remain aligned over the '5' body (not treated as decimal dot)
            body5_min_x = min(p[0] for p in pts_75[2])
            body5_max_x = max(p[0] for p in pts_75[2])
            body5_min_y = min(p[1] for p in pts_75[2])
            roof5_mid_x = 0.5 * (min(p[0] for p in pts_75[3]) + max(p[0] for p in pts_75[3]))
            roof5_mid_y = 0.5 * (min(p[1] for p in pts_75[3]) + max(p[1] for p in pts_75[3]))
            self.assertGreaterEqual(roof5_mid_x, body5_min_x - 2.0)
            self.assertLessEqual(roof5_mid_x, body5_max_x + 2.0)
            self.assertLessEqual(roof5_mid_y, body5_min_y + 3.0)

    def test_pass2db_preserves_decimal_dot_order_before_overhanging_7(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '4.75'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # '.' at x=3.5..3.65; '7' top hook overhangs left to x=3.2 while its stem/center is at x=4.6
            raw_475 = _strokes_to_deltas([
                [(0.2, 0.2), (0.1, 3.0), (2.6, 3.0), (2.6, 0.2), (2.4, 5.8)],   # '4'
                [(3.50, 5.75), (3.65, 5.85)],                                   # '.'
                [(3.2, 0.4), (3.6, 0.2), (5.8, 0.2), (4.4, 5.8)],               # '7' main (overhangs dot minx)
                [(4.0, 3.0), (5.5, 3.0)],                                       # '7' crossbar
                [(6.6, 0.2), (6.5, 2.8), (8.6, 3.3), (8.4, 5.6), (6.6, 5.8)],   # '5' body
                [(6.5, 0.2), (8.7, 0.2)],                                       # '5' roof
            ])
            builder._run_pen = lambda content, seed, cb: raw_475
            pts, _, _ = builder._neural_aligned('4.75', 18)
            self.assertEqual(len(pts), 6)
            xmid = lambda i: 0.5 * (min(p[0] for p in pts[i]) + max(p[0] for p in pts[i]))
            x_4, x_dot, x_7, x_5 = xmid(0), xmid(1), xmid(2), xmid(4)
            self.assertLess(x_4, x_dot)
            self.assertLess(x_dot, x_7)
            self.assertLess(x_7, x_5)

    def test_neatness_penalizes_b_shaped_P_split_H_floating_F_and_uneven_word_spacing(self):
        # 1. 'P' with tall stem sticking far above a low bowl ('b'-like) vs clean 'P'
        clean_Pr = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)],
            [(0.2, 0.3), (2.2, 0.3), (2.4, 2.5), (0.2, 2.9)],
            [(3.6, 2.6), (3.6, 5.8)],
            [(3.6, 3.2), (4.8, 2.6)],
        ])
        b_shaped_Pr = _strokes_to_deltas([
            [(0.2, 0.0), (0.2, 5.8)],
            [(0.2, 3.0), (2.2, 3.0), (2.4, 5.4), (0.2, 5.6)],
            [(3.6, 2.6), (3.6, 5.8)],
            [(3.6, 3.2), (4.8, 2.6)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Pr, 'Pr'), stroke_neatness_score(b_shaped_Pr, 'Pr') + 1.2)

        # 2. 'H' split into two stems with no middle crossbar vs bridged 'H'
        clean_Ha = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)],
            [(2.4, 0.2), (2.4, 5.8)],
            [(0.2, 3.0), (2.4, 3.0)],
            [(3.8, 2.8), (3.6, 5.6), (5.4, 5.6), (5.4, 2.8)],
        ])
        split_Ha = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)],
            [(2.4, 0.2), (2.4, 5.8)],
            [(3.8, 2.8), (3.6, 5.6), (5.4, 5.6), (5.4, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Ha, 'Ha'), stroke_neatness_score(split_Ha, 'Ha') + 1.0)

        # 3. Floating top bar on 'F' vs attached 'F'
        clean_Fa = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)],
            [(0.2, 0.3), (2.4, 0.3)],
            [(0.2, 2.8), (1.8, 2.8)],
            [(3.6, 2.8), (3.5, 5.6), (5.2, 5.6), (5.2, 2.8)],
        ])
        float_Fa = _strokes_to_deltas([
            [(0.2, 1.8), (0.2, 5.8)],
            [(0.2, 0.0), (2.4, 0.0)],
            [(0.2, 3.4), (1.8, 3.4)],
            [(3.6, 2.8), (3.5, 5.6), (5.2, 5.6), (5.2, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Fa, 'Fa'), stroke_neatness_score(float_Fa, 'Fa') + 0.9)

        # 4. Highly uneven / crushed multi-letter word vs evenly spaced word
        even_word = _strokes_to_deltas([
            [(0.0, 2.0), (0.0, 5.8), (1.6, 5.8), (1.6, 2.0)],
            [(2.4, 2.0), (2.4, 5.8), (4.0, 5.8), (4.0, 2.0)],
            [(4.8, 2.0), (4.8, 5.8), (6.4, 5.8), (6.4, 2.0)],
            [(7.2, 2.0), (7.2, 5.8), (8.8, 5.8), (8.8, 2.0)],
            [(9.6, 2.0), (9.6, 5.8), (11.2, 5.8), (11.2, 2.0)],
        ])
        uneven_word = _strokes_to_deltas([
            [(0.0, 2.0), (0.0, 5.8), (1.6, 5.8), (1.6, 2.0)],
            [(1.2, 2.0), (1.2, 5.8), (2.8, 5.8), (2.8, 2.0)],
            [(5.5, 2.0), (5.5, 5.8), (7.1, 5.8), (7.1, 2.0)],
            [(7.3, 2.0), (7.3, 5.8), (8.9, 5.8), (8.9, 2.0)],
            [(9.1, 2.0), (9.1, 5.8), (10.7, 5.8), (10.7, 2.0)],
        ])
        self.assertGreater(stroke_neatness_score(even_word, 'audit'), stroke_neatness_score(uneven_word, 'audit') + 0.5)

    def test_word_step_length_scales_by_letter_complexity(self):
        self.assertLess(PersonalStrokePen._word_step_length('will'), PersonalStrokePen._word_step_length('MMMM'))
        self.assertLess(PersonalStrokePen._word_step_length('data'), PersonalStrokePen._word_step_length('Probability'))

    def test_pass2e_opens_crushed_word_letters_and_normalizes_sentence_rhythm(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Pake'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # Crushed 'P' + 'a' overlapping horizontally, plus a floating top bar over 'F'-style lead
            crushed = _strokes_to_deltas([
                [(0.0, 0.2), (0.0, 5.8), (2.0, 2.8), (0.0, 0.2)],  # 'P'
                [(1.8, 2.6), (1.8, 5.8), (3.6, 5.8), (3.6, 2.6)],  # 'a' crushed into 'P'
                [(4.2, 2.6), (4.2, 5.8), (5.8, 5.8), (5.8, 2.6)],  # 'k'
                [(6.4, 2.6), (6.4, 5.8), (8.0, 5.8), (8.0, 2.6)],  # 'e'
            ])
            builder._run_pen = lambda content, seed, cb: crushed
            pts_pake, adv_pake, _ = builder._neural_aligned('Pake', 18)
            self.assertEqual(len(pts_pake), 4)
            gap_pa = min(p[0] for p in pts_pake[1]) - max(p[0] for p in pts_pake[0])
            self.assertGreater(gap_pa, 0.5)
            # Normalized advance stays near sentence rhythm (~4 * 18 * 0.43 = 31px)
            self.assertGreater(adv_pake, 22.0)
            self.assertLess(adv_pake, 45.0)

    def test_pass2e_keeps_H_intact_E_bottom_bar_attached_and_separates_leading_i(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Exposure'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # 1. 'Exposure': long bottom bar on 'E' must stay with 'E' (clamped), not jump onto 'x'
            exp_raw = _strokes_to_deltas([
                [(0.2, 0.2), (0.2, 5.8)],                               # 'E' spine
                [(0.2, 0.3), (2.2, 0.3)],                               # 'E' top bar
                [(0.2, 2.8), (1.8, 2.8)],                               # 'E' mid bar
                [(0.2, 5.7), (8.2, 5.7)],                               # 'E' over-long bottom bar
                [(3.8, 2.6), (5.4, 5.8)], [(5.4, 2.6), (3.8, 5.8)],     # 'x'
                [(6.2, 2.6), (6.2, 7.6), (7.6, 5.2), (6.2, 3.0)],       # 'p'
            ])
            builder._run_pen = lambda content, seed, cb: exp_raw
            pts_exp, _, _ = builder._neural_aligned('Exp', 18)
            self.assertLess(max(p[0] for p in pts_exp[3]), min(p[0] for p in pts_exp[6]))

            # 2. 'integer': narrow leading 'i' stem next to 'n' must not be swallowed
            int_raw = _strokes_to_deltas([
                [(0.2, 2.6), (0.2, 5.8)],                               # 'i' stem
                [(0.2, 1.4), (0.3, 1.6)],                               # 'i' dot
                [(0.4, 2.6), (0.4, 5.8), (1.8, 2.6), (1.8, 5.8)],       # 'n' touching 'i'
                [(2.8, 1.2), (2.8, 5.8)], [(2.2, 2.8), (3.4, 2.8)],     # 't'
            ])
            builder._run_pen = lambda content, seed, cb: int_raw
            pts_int, _, _ = builder._neural_aligned('int', 18)
            gap_in = min(p[0] for p in pts_int[2]) - max(p[0] for p in pts_int[0])
            self.assertGreater(gap_in, 0.8)

            # 3. 'Hash': two 'H' stems + middle crossbar stay merged without over-separating
            hash_raw = _strokes_to_deltas([
                [(0.2, 0.2), (0.2, 5.8)],
                [(2.2, 0.2), (2.2, 5.8)],
                [(0.2, 3.0), (2.2, 3.0)],
                [(3.2, 2.6), (3.2, 5.8), (4.8, 5.8), (4.8, 2.6)],
            ])
            builder._run_pen = lambda content, seed, cb: hash_raw
            pts_hash, _, _ = builder._neural_aligned('Ha', 18)
            h_gap = min(p[0] for p in pts_hash[1]) - max(p[0] for p in pts_hash[0])
            self.assertLess(h_gap, 12.0)

    def test_neatness_penalizes_bottom_bar_H_bottomless_E_fused_leading_i_and_split_X(self):
        # 1. Bottom-bar H ('⊥'-like) vs clean H
        clean_Ha = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(2.4, 0.2), (2.4, 5.8)], [(0.2, 3.0), (2.4, 3.0)],
            [(3.8, 2.8), (3.6, 5.6), (5.4, 5.6), (5.4, 2.8)],
        ])
        bot_Ha = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(2.4, 0.2), (2.4, 5.8)], [(0.2, 5.5), (2.4, 5.5)],
            [(3.8, 2.8), (3.6, 5.6), (5.4, 5.6), (5.4, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Ha, 'Ha'), stroke_neatness_score(bot_Ha, 'Ha') + 1.0)

        # 2. Bottomless E ('F'-like) vs clean E
        clean_Ex = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(0.2, 0.3), (2.2, 0.3)], [(0.2, 2.8), (1.8, 2.8)], [(0.2, 5.7), (2.2, 5.7)],
            [(3.8, 2.6), (5.4, 5.8)], [(5.4, 2.6), (3.8, 5.8)],
        ])
        bad_Ex = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(0.2, 0.3), (2.2, 0.3)], [(0.2, 2.8), (1.8, 2.8)],
            [(3.8, 2.6), (5.4, 5.8)], [(5.4, 2.6), (3.8, 5.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Ex, 'Ex'), stroke_neatness_score(bad_Ex, 'Ex') + 1.0)

        # 3. Fused leading 'i' vs separated leading 'i'
        clean_into = _strokes_to_deltas([
            [(0.2, 2.6), (0.2, 5.8)], [(0.2, 1.4), (0.3, 1.6)],
            [(1.2, 2.6), (1.2, 5.8), (2.8, 2.6), (2.8, 5.8)],
            [(3.8, 1.0), (3.8, 5.8)], [(3.2, 2.6), (4.4, 2.6)],
            [(5.4, 2.6), (5.4, 5.8), (7.0, 5.8), (7.0, 2.6), (5.4, 2.6)],
        ])
        fused_into = _strokes_to_deltas([
            [(0.2, 2.6), (0.2, 5.8), (2.8, 2.6), (2.8, 5.8)],
            [(3.8, 1.0), (3.8, 5.8)], [(3.2, 2.6), (4.4, 2.6)],
            [(5.4, 2.6), (5.4, 5.8), (7.0, 5.8), (7.0, 2.6), (5.4, 2.6)],
        ])
        self.assertGreater(stroke_neatness_score(clean_into, 'into'), stroke_neatness_score(fused_into, 'into') + 1.0)

        # 4. Crossed 'X' vs uncrossed ')('
        good_X = _strokes_to_deltas([[(0.2, 0.2), (2.8, 5.8)], [(2.8, 0.2), (0.2, 5.8)]])
        split_X = _strokes_to_deltas([[(0.2, 0.2), (0.9, 3.0), (0.2, 5.8)], [(2.8, 0.2), (2.1, 3.0), (2.8, 5.8)]])
        self.assertGreater(stroke_neatness_score(good_X, 'X'), stroke_neatness_score(split_X, 'X') + 1.0)

    def test_stitch_subwords_descender_alignment_and_neatness_rejects_flying_pyg(self):
        # 1. Stitching 'Entro' + 'py' keeps 'py' descender tails below 'Entro' baseline
        left = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.0), (2.0, 5.0)],
            [(3.0, 2.0), (3.0, 5.0), (5.0, 5.0), (5.0, 2.0)],
        ])
        right = _strokes_to_deltas([
            [(0.0, 2.0), (0.0, 8.0)], [(0.0, 2.2), (1.8, 2.2), (1.8, 5.0), (0.0, 5.0)],
            [(2.8, 2.0), (3.6, 5.0), (4.4, 2.0), (3.4, 8.0)],
        ])
        joined = PersonalStrokePen._stitch_subwords(left, right, gap=0.55, left_text='Entro', right_text='py')
        pos, _, _, _, _, _ = PersonalStrokePen._decode_polylines(joined)
        left_base = max(p[1] for p in pos[1])
        py_tail = max(p[1] for st in pos[2:] for p in st)
        self.assertGreater(py_tail, left_base + 1.5)

        # 2. Neatness penalizes flying 'g' in 'Edge' and flying 'y' in 'Easy'
        clean_Edge = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(0.2, 0.3), (2.0, 0.3)], [(0.2, 2.8), (1.6, 2.8)], [(0.2, 5.7), (2.0, 5.7)],
            [(3.8, 0.2), (3.8, 5.8), (2.6, 5.8), (2.6, 3.0), (3.8, 3.0)],
            [(4.8, 3.0), (6.0, 3.0), (6.0, 8.0), (4.8, 8.0)],
            [(7.0, 4.2), (8.2, 4.2), (7.0, 5.8), (8.2, 5.8)],
        ])
        flying_Edge = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(0.2, 0.3), (2.0, 0.3)], [(0.2, 2.8), (1.6, 2.8)], [(0.2, 5.7), (2.0, 5.7)],
            [(3.8, 0.2), (3.8, 5.8), (2.6, 5.8), (2.6, 3.0), (3.8, 3.0)],
            [(4.8, 0.2), (6.0, 0.2), (6.0, 5.6), (4.8, 5.6)],
            [(7.0, 4.2), (8.2, 4.2), (7.0, 5.8), (8.2, 5.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Edge, 'Edge'), stroke_neatness_score(flying_Edge, 'Edge') + 1.0)

    def test_capital_height_guard_and_lowercase_f_crossbar_check(self):
        # 1. Neatness penalizes tiny capital 'E' (same height as lowercase) in 'Encode'
        tall_Encode = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(0.2, 0.3), (2.0, 0.3)], [(0.2, 2.8), (1.6, 2.8)], [(0.2, 5.7), (2.0, 5.7)],
            [(3.0, 3.0), (3.0, 5.8), (4.4, 3.0), (4.4, 5.8)],
            [(5.4, 3.0), (5.4, 5.8), (6.8, 5.8)],
            [(7.8, 3.0), (7.8, 5.8), (9.2, 5.8), (9.2, 3.0), (7.8, 3.0)],
            [(10.2, 3.0), (10.2, 5.8), (11.6, 5.8)],
        ])
        tiny_Encode = _strokes_to_deltas([
            [(0.2, 3.0), (0.2, 5.8)], [(0.2, 3.1), (1.6, 3.1)], [(0.2, 4.4), (1.4, 4.4)], [(0.2, 5.7), (1.6, 5.7)],
            [(2.6, 3.0), (2.6, 5.8), (4.0, 3.0), (4.0, 5.8)],
            [(5.0, 3.0), (5.0, 5.8), (6.4, 5.8)],
            [(7.4, 3.0), (7.4, 5.8), (8.8, 5.8), (8.8, 3.0), (7.4, 3.0)],
            [(9.8, 3.0), (9.8, 5.8), (11.2, 5.8)],
        ])
        self.assertGreater(stroke_neatness_score(tall_Encode, 'Encode'), stroke_neatness_score(tiny_Encode, 'Encode') + 0.8)

        # 2. Neatness penalizes left-only crossbar 'f' in 'Half'
        clean_Half = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(1.6, 0.2), (1.6, 5.8)], [(0.2, 3.0), (1.6, 3.0)],
            [(2.4, 3.0), (2.4, 5.8), (3.6, 5.8), (3.6, 3.0)],
            [(4.4, 0.4), (4.4, 5.8)],
            [(6.4, 0.8), (5.9, 0.3), (5.4, 0.8), (5.4, 5.8)], [(4.8, 3.0), (6.4, 3.0)],
        ])
        bad_Half = _strokes_to_deltas([
            [(0.2, 0.2), (0.2, 5.8)], [(1.6, 0.2), (1.6, 5.8)], [(0.2, 3.0), (1.6, 3.0)],
            [(2.4, 3.0), (2.4, 5.8), (3.6, 5.8), (3.6, 3.0)],
            [(4.4, 0.4), (4.4, 5.8)],
            [(6.2, 0.4), (6.2, 5.8)], [(5.0, 3.0), (6.2, 3.0)],
        ])
        self.assertGreater(stroke_neatness_score(clean_Half, 'Half'), stroke_neatness_score(bad_Half, 'Half') + 1.0)

        # 3. Pass 2e lifts a tiny 'E' in 'Encode' cleanly taller than lowercase letters
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Encode'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            builder._run_pen = lambda content, seed, cb: tiny_Encode
            pts_enc, _, _ = builder._neural_aligned('Encode', 18)
            e_h = max(p[1] for st in pts_enc[:4] for p in st) - min(p[1] for st in pts_enc[:4] for p in st)
            n_h = max(p[1] for p in pts_enc[4]) - min(p[1] for p in pts_enc[4])
            self.assertGreater(e_h, n_h * 1.30)

    def test_v15_intra_word_consistency_deadband_and_penalties(self):
        # Natural +-10% height variation across lowercase letters should stay at 0 penalty
        natural_word = _strokes_to_deltas([
            [(0.2, 3.0), (0.2, 5.8), (2.0, 5.8), (2.0, 3.0), (0.2, 3.0)],
            [(2.6, 2.85), (2.6, 5.8), (4.4, 5.8), (4.4, 2.85), (2.6, 2.85)],
            [(5.0, 3.15), (5.0, 5.8), (6.8, 5.8), (6.8, 3.15), (5.0, 3.15)],
            [(7.4, 2.95), (7.4, 5.8), (9.2, 5.8), (9.2, 2.95), (7.4, 2.95)],
            [(9.8, 3.10), (9.8, 5.8), (11.6, 5.8), (11.6, 3.10), (9.8, 3.10)],
        ])
        # Severe 2x jump in one letter + right-tail shrinking
        jumpy_word = _strokes_to_deltas([
            [(0.2, 3.0), (0.2, 5.8), (1.3, 5.8), (1.3, 3.0), (0.2, 3.0)],
            [(2.0, 0.2), (2.0, 5.8), (3.1, 5.8), (3.1, 0.2), (2.0, 0.2)],
            [(3.8, 3.0), (3.8, 5.8), (4.9, 5.8), (4.9, 3.0), (3.8, 3.0)],
            [(5.6, 4.4), (5.6, 5.8), (6.7, 5.8), (6.7, 4.4), (5.6, 4.4)],
            [(7.4, 4.5), (7.4, 5.8), (8.5, 5.8), (8.5, 4.5), (7.4, 4.5)],
        ])
        self.assertGreater(stroke_neatness_score(natural_word, 'cases'), -0.05)
        self.assertGreater(stroke_neatness_score(natural_word, 'cases'), stroke_neatness_score(jumpy_word, 'cases') + 1.5)

        # Over-tall capital (> 2.45x lowercase) is penalized vs balanced capital
        balanced_Cap = _strokes_to_deltas([
            [(0.2, 0.4), (0.2, 5.8), (1.5, 5.8)],
            [(2.2, 3.0), (2.2, 5.8), (3.3, 5.8), (3.3, 3.0), (2.2, 3.0)],
            [(4.0, 3.0), (4.0, 5.8), (5.1, 5.8), (5.1, 3.0), (4.0, 3.0)],
            [(5.8, 3.0), (5.8, 5.8), (6.9, 5.8), (6.9, 3.0), (5.8, 3.0)],
        ])
        giant_Cap = _strokes_to_deltas([
            [(0.2, -3.5), (0.2, 5.8), (1.5, 5.8)],
            [(2.2, 3.0), (2.2, 5.8), (3.3, 5.8), (3.3, 3.0), (2.2, 3.0)],
            [(4.0, 3.0), (4.0, 5.8), (5.1, 5.8), (5.1, 3.0), (4.0, 3.0)],
            [(5.8, 3.0), (5.8, 5.8), (6.9, 5.8), (6.9, 3.0), (5.8, 3.0)],
        ])
        self.assertGreater(stroke_neatness_score(balanced_Cap, 'Cases'), stroke_neatness_score(giant_Cap, 'Cases') + 0.8)

        # Erratic intra-word slant spread is penalized
        erratic_slant = _strokes_to_deltas([
            [(0.2, 3.0), (1.4, 5.8)],
            [(3.4, 3.0), (2.2, 5.8)],
            [(4.2, 3.0), (5.4, 5.8)],
            [(7.4, 3.0), (6.2, 5.8)],
        ])
        self.assertLess(stroke_neatness_score(erratic_slant, 'noon'), -0.8)

    def test_v15_stitch_subwords_matches_lowercase_xheight(self):
        # Left 'Confi' has tall 'C' (6.0) and 'f' (5.4) plus lowercase 'o','n','i' (3.0)
        left = _strokes_to_deltas([
            [(0.2, 0.0), (0.2, 6.0), (1.8, 6.0)],
            [(2.4, 3.0), (2.4, 6.0), (3.8, 6.0), (3.8, 3.0), (2.4, 3.0)],
            [(4.4, 3.0), (4.4, 6.0), (5.8, 6.0), (5.8, 3.0)],
            [(6.4, 0.6), (6.4, 6.0)],
            [(7.2, 3.0), (7.2, 6.0)],
        ])
        # Right 'dence' was sampled 1.4x too large (lowercase body = 4.2 instead of 3.0)
        right = _strokes_to_deltas([
            [(0.2, 0.0), (0.2, 7.2), (1.8, 7.2)],
            [(2.4, 3.0), (2.4, 7.2), (4.0, 7.2), (4.0, 3.0), (2.4, 3.0)],
            [(4.6, 3.0), (4.6, 7.2), (6.2, 7.2), (6.2, 3.0)],
            [(6.8, 3.0), (6.8, 7.2), (8.4, 7.2)],
            [(9.0, 3.0), (9.0, 7.2), (10.6, 7.2), (10.6, 3.0), (9.0, 3.0)],
        ])
        joined = PersonalStrokePen._stitch_subwords(left, right, gap=0.55, left_text='Confi', right_text='dence')
        pos, _, _, _, _, _ = PersonalStrokePen._decode_polylines(joined)
        left_o_h = max(p[1] for p in pos[1]) - min(p[1] for p in pos[1])
        right_e_h = max(p[1] for p in pos[6]) - min(p[1] for p in pos[6])
        self.assertAlmostEqual(left_o_h, right_e_h, delta=0.45)

    def test_v15_pass2e_soft_harmonizes_outliers_while_preserving_natural_variance(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'ocean'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # 'o','c','e','a','n' with 'e' being 2x taller outlier and 'a' having extreme slant, while 'o','n' have gentle +-8% natural diff
            ocean_deltas = _strokes_to_deltas([
                [(0.2, 3.0), (0.2, 6.0), (1.4, 6.0), (1.4, 3.0), (0.2, 3.0)],
                [(2.2, 2.8), (2.2, 6.0), (3.4, 6.0), (3.4, 2.8)],
                [(4.2, 0.2), (4.2, 6.0), (5.4, 6.0), (5.4, 0.2), (4.2, 0.2)],
                [(7.4, 3.0), (6.2, 6.0), (7.6, 6.0)],
                [(8.4, 3.2), (8.4, 6.0), (9.6, 6.0), (9.6, 3.2)],
            ])
            builder._run_pen = lambda content, seed, cb: ocean_deltas
            paths, _, _ = builder._neural_aligned('ocean', 18)
            hs = [max(p[1] for p in st) - min(p[1] for p in st) for st in paths]
            med_h = sorted(hs)[2]
            # Outlier 'e' (hs[2]) should be pulled down closer to med_h (clamped at 0.78x -> ~1.51x instead of ~1.93x)
            self.assertLess(hs[2] / med_h, 1.55)
            # Natural +-8% letters 'o' (hs[0]) and 'n' (hs[4]) should still retain slight natural height difference
            self.assertNotAlmostEqual(hs[0], hs[4], places=2)

    def test_v15_thickness_calibration_and_png_pdf_parity(self):
        from PIL import Image, ImageDraw
        import base64
        import io
        from scripts.render_handwriting import export_vector_pdf, render_page_png

        # 1. references.prepare keeps realistic ink width (>= 0.78) instead of halving to 0.4
        im = Image.new('L', (120, 48), 255)
        dr = ImageDraw.Draw(im)
        dr.line([(12, 24), (108, 24)], fill=20, width=3)
        buf = io.BytesIO()
        im.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        raw_b64 = base64.b64encode(im.tobytes()).decode('ascii')
        _, _, _, _, style = references.prepare({
            'width': 120, 'height': 48, 'pixels': raw_b64, 'original': f'data:image/png;base64,{b64}',
            'preview': f'data:image/png;base64,{b64}', 'kind': 'text',
        })
        self.assertGreaterEqual(style['width'], 0.78)

        # 2. render_page_png and export_vector_pdf run cleanly with Slate-matched thickness
        page = {
            'id': 'p1', 'width': 794, 'height': 1123,
            'paper': {'style': 'lined', 'spacing': 24, 'color': '#fcfcf9', 'lineColor': '#dce3ec'},
            'strokes': [{'id': 's1', 'tool': 'pen', 'color': '#1e293b', 'width': 1.0, 'points': [
                {'x': 100.0, 'y': 200.0, 'p': 0.5, 't': 0.0},
                {'x': 160.0, 'y': 200.0, 'p': 0.5, 't': 10.0},
            ]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            png_p = Path(tmp) / 't.png'
            pdf_p = Path(tmp) / 't.pdf'
            render_page_png(page, png_p, scale=2.0)
            export_vector_pdf([page], pdf_p)
            self.assertTrue(png_p.is_file() and png_p.stat().st_size > 1000)
            self.assertTrue(pdf_p.is_file() and pdf_p.stat().st_size > 500)

    def test_v16_pass2e_keeps_tf_crossbars_on_stems_and_preserves_shared_tt_while_clamping_E(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'atau'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # 1. 'atau': 't' crossbar starts near 'a' maxx; Pass 2e must keep it crossing 't' stem (not steal onto 'a')
            atau_raw = _strokes_to_deltas([
                [(0.2, 2.8), (0.2, 5.8), (1.6, 5.8), (1.6, 2.8), (0.2, 2.8)],  # 'a'
                [(2.3, 0.4), (2.3, 5.8), (3.0, 5.6)],                          # 't' stem
                [(1.5, 2.4), (3.2, 2.4)],                                      # 't' crossbar starting near 'a' maxx
                [(3.6, 2.8), (3.6, 5.8), (5.0, 5.8), (5.0, 2.8), (3.6, 2.8)],  # 'a'
                [(5.6, 2.8), (5.6, 5.8), (7.0, 5.8), (7.0, 2.8)],              # 'u'
            ])
            builder._run_pen = lambda content, seed, cb: atau_raw
            pts_atau, _, _ = builder._neural_aligned('atau', 18)
            t_stem_x = sum(p[0] for p in pts_atau[1]) / len(pts_atau[1])
            t_bar_minx = min(p[0] for p in pts_atau[2])
            t_bar_maxx = max(p[0] for p in pts_atau[2])
            self.assertLess(t_bar_minx, t_stem_x)
            self.assertGreater(t_bar_maxx, t_stem_x)

            # 2. 'little': shared single bar across 'tt' merges both stems so anti-crush spacing keeps bar over both
            little_raw = _strokes_to_deltas([
                [(0.2, 0.4), (0.2, 5.8)],                                      # 'l'
                [(1.0, 2.8), (1.0, 5.8)], [(1.0, 1.4), (1.1, 1.6)],            # 'i'
                [(1.8, 0.4), (1.8, 5.8)],                                      # 't1'
                [(3.1, 0.4), (3.1, 5.8)],                                      # 't2'
                [(1.3, 2.2), (3.7, 2.2)],                                      # shared 'tt' crossbar
                [(4.4, 0.4), (4.4, 5.8)],                                      # 'l'
                [(5.2, 2.8), (5.2, 5.8), (6.6, 5.8), (6.6, 2.8)],              # 'e'
            ])
            builder._run_pen = lambda content, seed, cb: little_raw
            pts_lit, _, _ = builder._neural_aligned('little', 18)
            t1_x = sum(p[0] for p in pts_lit[3]) / len(pts_lit[3])
            t2_x = sum(p[0] for p in pts_lit[4]) / len(pts_lit[4])
            tt_bar = pts_lit[5]
            self.assertLess(min(p[0] for p in tt_bar), t1_x)
            self.assertGreater(max(p[0] for p in tt_bar), t2_x)

    def test_v16_pass2a_and_pass2d_preserve_slanted_crossbars_and_center_drifted_7(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': '7'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)

            # Single '7' with slightly slanted/shorter crossbar drifted right of stem
            raw_7 = _strokes_to_deltas([
                [(0.2, 0.2), (2.8, 0.2), (2.0, 3.0), (1.4, 5.8)],
                [(2.3, 3.2), (3.5, 2.7)],
            ])
            builder._run_pen = lambda content, seed, cb: raw_7
            pts_7, _, _ = builder._neural_aligned('7', 18)
            self.assertEqual(len(pts_7), 2)
            y_min, y_max = min(p[1] for p in pts_7[0]), max(p[1] for p in pts_7[0])
            stem_xs = [p[0] for p in pts_7[0] if y_min + 0.25 * (y_max - y_min) <= p[1] <= y_max - 0.25 * (y_max - y_min)]
            stem_x = sum(stem_xs) / len(stem_xs)
            self.assertLess(min(p[0] for p in pts_7[1]), stem_x)
            self.assertGreater(max(p[0] for p in pts_7[1]), stem_x)

    def test_v16_neatness_rejects_missing_or_drifted_crossbars_on_t_f_7_T_F(self):
        # 1. 'atau' clean vs barless 't' vs drifted 't' bar
        clean_atau = _strokes_to_deltas([
            [(0.2, 2.8), (0.2, 5.8), (1.5, 5.8), (1.5, 2.8), (0.2, 2.8)],
            [(2.4, 0.4), (2.4, 5.8)], [(1.8, 2.4), (3.0, 2.4)],
            [(3.6, 2.8), (3.6, 5.8), (4.9, 5.8), (4.9, 2.8), (3.6, 2.8)],
            [(5.5, 2.8), (5.5, 5.8), (6.8, 5.8), (6.8, 2.8)],
        ])
        barless_atau = _strokes_to_deltas([
            [(0.2, 2.8), (0.2, 5.8), (1.5, 5.8), (1.5, 2.8), (0.2, 2.8)],
            [(2.4, 0.4), (2.4, 5.8)],
            [(3.6, 2.8), (3.6, 5.8), (4.9, 5.8), (4.9, 2.8), (3.6, 2.8)],
            [(5.5, 2.8), (5.5, 5.8), (6.8, 5.8), (6.8, 2.8)],
        ])
        drifted_atau = _strokes_to_deltas([
            [(0.2, 2.8), (0.2, 5.8), (1.5, 5.8), (1.5, 2.8), (0.2, 2.8)],
            [(2.8, 0.4), (2.8, 5.8)], [(0.8, 2.4), (1.9, 2.4)],
            [(3.8, 2.8), (3.8, 5.8), (5.1, 5.8), (5.1, 2.8), (3.8, 2.8)],
            [(5.7, 2.8), (5.7, 5.8), (7.0, 5.8), (7.0, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_atau, 'atau'), -0.35)
        self.assertGreater(stroke_neatness_score(clean_atau, 'atau'), stroke_neatness_score(barless_atau, 'atau') + 1.0)
        self.assertLess(stroke_neatness_score(barless_atau, 'atau'), -1.0)
        self.assertLess(stroke_neatness_score(drifted_atau, 'atau'), -1.0)

        # 2. Medial barless 'f' in 'after' vs clean 'after'
        clean_after = _strokes_to_deltas([
            [(0.2, 2.8), (0.2, 5.8), (1.5, 5.8), (1.5, 2.8), (0.2, 2.8)],
            [(3.2, 0.6), (2.7, 0.2), (2.4, 0.8), (2.4, 5.8)], [(1.9, 2.8), (3.0, 2.8)],
            [(3.8, 0.4), (3.8, 5.8)], [(3.2, 2.4), (4.4, 2.4)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8)],
            [(7.0, 2.8), (7.0, 5.8), (8.0, 2.8)],
        ])
        barless_after = _strokes_to_deltas([
            [(0.2, 2.8), (0.2, 5.8), (1.5, 5.8), (1.5, 2.8), (0.2, 2.8)],
            [(3.2, 0.6), (2.7, 0.2), (2.4, 0.8), (2.4, 5.8)],
            [(3.8, 0.4), (3.8, 5.8)], [(3.2, 2.4), (4.4, 2.4)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8)],
            [(7.0, 2.8), (7.0, 5.8), (8.0, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_after, 'after'), stroke_neatness_score(barless_after, 'after') + 1.0)

        # 3. Barless '7' vs crossed '7'
        clean_7 = _strokes_to_deltas([[(0.2, 0.2), (2.8, 0.2), (1.4, 5.8)], [(0.8, 3.0), (2.4, 3.0)]])
        barless_7 = _strokes_to_deltas([[(0.2, 0.2), (2.8, 0.2), (1.4, 5.8)]])
        self.assertGreater(stroke_neatness_score(clean_7, '7'), stroke_neatness_score(barless_7, '7') + 1.0)

        # 4. Floating/missing 'T' and missing mid-bar 'F'
        clean_The = _strokes_to_deltas([
            [(1.2, 0.4), (1.2, 5.8)], [(0.2, 0.3), (2.2, 0.3)],
            [(3.0, 0.4), (3.0, 5.8), (4.2, 3.0), (4.2, 5.8)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8)],
        ])
        bad_The = _strokes_to_deltas([
            [(1.2, 0.4), (1.2, 5.8)],
            [(3.0, 0.4), (3.0, 5.8), (4.2, 3.0), (4.2, 5.8)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_The, 'The'), stroke_neatness_score(bad_The, 'The') + 1.0)

        clean_For = _strokes_to_deltas([
            [(0.2, 0.3), (0.2, 5.8)], [(0.2, 0.4), (2.2, 0.4)], [(0.2, 2.8), (1.6, 2.8)],
            [(3.0, 2.8), (3.0, 5.8), (4.2, 5.8), (4.2, 2.8), (3.0, 2.8)],
            [(5.0, 2.8), (5.0, 5.8), (6.0, 2.8)],
        ])
        bad_For = _strokes_to_deltas([
            [(0.2, 0.3), (0.2, 5.8)], [(0.2, 0.4), (2.2, 0.4)],
            [(3.0, 2.8), (3.0, 5.8), (4.2, 5.8), (4.2, 2.8), (3.0, 2.8)],
            [(5.0, 2.8), (5.0, 5.8), (6.0, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_For, 'For'), stroke_neatness_score(bad_For, 'For') + 1.0)

        # 5. Barless 'f' in 'before' with wide 'b' bowl must still be penalized
        clean_before = _strokes_to_deltas([
            [(0.2, 0.4), (0.2, 5.8), (1.4, 5.8), (1.4, 3.0), (0.2, 3.0)],
            [(2.0, 2.8), (2.0, 5.8), (3.2, 5.8), (3.2, 2.8), (2.0, 2.8)],
            [(4.4, 0.6), (3.9, 0.2), (3.6, 0.8), (3.6, 5.8)], [(3.2, 2.8), (4.4, 2.8)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8), (5.0, 2.8)],
            [(6.8, 2.8), (6.8, 5.8), (7.8, 2.8)],
            [(8.4, 2.8), (8.4, 5.8), (9.6, 5.8), (9.6, 2.8), (8.4, 2.8)],
        ])
        barless_before = _strokes_to_deltas([
            [(0.2, 0.4), (0.2, 5.8), (1.4, 5.8), (1.4, 3.0), (0.2, 3.0)],
            [(2.0, 2.8), (2.0, 5.8), (3.2, 5.8), (3.2, 2.8), (2.0, 2.8)],
            [(4.4, 0.6), (3.9, 0.2), (3.6, 0.8), (3.6, 5.8)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8), (5.0, 2.8)],
            [(6.8, 2.8), (6.8, 5.8), (7.8, 2.8)],
            [(8.4, 2.8), (8.4, 5.8), (9.6, 5.8), (9.6, 2.8), (8.4, 2.8)],
        ])
        self.assertGreater(stroke_neatness_score(clean_before, 'before'), stroke_neatness_score(barless_before, 'before') + 1.0)

    def test_v16_nar_tf_guard_and_word_step_length(self):
        from backend.ocr_verifier import WordVerifier

        self.assertGreater(PersonalStrokePen._word_step_length('tttt'), PersonalStrokePen._word_step_length('llll'))
        self.assertGreater(PersonalStrokePen._word_step_length('ffff'), PersonalStrokePen._word_step_length('llll'))
        verifier = WordVerifier.__new__(WordVerifier)
        verifier.torch = __import__('torch')

        class _Tok:
            def decode(self, probs):
                # First call (AR): exact 'after'; Second call (NAR): 'aller' (f->l, t->l)
                if getattr(verifier.model, 'decode_ar', True):
                    return ['after'], [verifier.torch.tensor([0.95, 0.95, 0.95, 0.95, 0.95])]
                return ['alier'], [verifier.torch.tensor([0.90, 0.90, 0.90, 0.90, 0.90])]

        class _FakeModel:
            def __init__(self):
                self.model = self

            decode_ar = True
            refine_iters = 1
            tokenizer = _Tok()

            def __call__(self, batch):
                return verifier.torch.zeros((batch.shape[0], 6, 10))

        verifier.model = _FakeModel()
        clean_after = _strokes_to_deltas([
            [(0.2, 2.8), (0.2, 5.8), (1.5, 5.8), (1.5, 2.8), (0.2, 2.8)],
            [(3.2, 0.6), (2.7, 0.2), (2.4, 0.8), (2.4, 5.8)], [(1.9, 2.8), (3.0, 2.8)],
            [(3.8, 0.4), (3.8, 5.8)], [(3.2, 2.4), (4.4, 2.4)],
            [(5.0, 2.8), (5.0, 5.8), (6.2, 5.8), (6.2, 2.8)],
            [(7.0, 2.8), (7.0, 5.8), (8.0, 2.8)],
        ])
        res = verifier.verify_batch([clean_after], 'after')
        self.assertFalse(res[0]['passed'])

    def test_write_words_batch_preserves_order_and_handles_repeated_words(self):
        ckpt = Path('.local/timothy_run/restore_v15/personal_stroke_denoiser.pt')
        if not ckpt.is_file():
            self.skipTest('Personal checkpoint not present in .local/timothy_run/restore_v15')
        pen = PersonalStrokePen(ckpt)
        out = pen.write_words_batch([('atau', 101), ('Catatan', 202), ('atau', 303)])
        self.assertEqual(len(out), 3)
        for arr in out:
            self.assertGreater(len(arr), 8)
        self.assertNotEqual(out[0].shape, out[1].shape) if out[0].shape != out[1].shape else None
        self.assertFalse((out[0] == out[2]).all())

    def test_pass2a_and_pass2e_keep_2stroke_P_upper_bowl_at_top_not_b(self):
        # 1. 'p' is no longer in _AMBIGUOUS_CASE_CHARS
        self.assertFalse(match_target('probability', 'Probability', 0.95, 0.90)[0])

        # 2. 2-stroke 'P' (vertical stem + upper bowl) in 'Probability' must NOT be dragged down to baseline by Pass 2a
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Probability'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            prob_raw = _strokes_to_deltas([
                [(0.2, 0.2), (0.2, 5.8)],                                      # 'P' vertical stem
                [(0.2, 0.3), (2.2, 0.3), (2.2, 2.7), (0.2, 2.9)],              # 'P' upper bowl
                [(3.0, 2.8), (3.0, 5.8)],                                      # 'r'
                [(4.2, 2.8), (4.2, 5.8), (5.6, 5.8), (5.6, 2.8), (4.2, 2.8)],  # 'o'
            ])
            builder._run_pen = lambda content, seed, cb: prob_raw
            pts_prob, _, _ = builder._neural_aligned('Probability', 18)
            p_miny = min(p[1] for st in pts_prob[:2] for p in st)
            p_maxy = max(p[1] for st in pts_prob[:2] for p in st)
            p_h = p_maxy - p_miny
            bowl_maxy = max(p[1] for p in pts_prob[1])
            self.assertLess(bowl_maxy, p_miny + 0.68 * p_h)

        # 3. Neatness accepts clean upper-bowl 'P' (standalone & word) and rejects sagging 'b'-shaped 'P'
        clean_P = _strokes_to_deltas([[(0.2, 0.2), (0.2, 5.8)], [(0.2, 0.3), (2.2, 0.3), (2.2, 2.6), (0.2, 2.9)]])
        sag_P = _strokes_to_deltas([[(0.2, 0.2), (0.2, 5.8)], [(0.2, 2.6), (2.2, 2.6), (2.2, 5.4), (0.2, 5.6)]])
        self.assertGreater(stroke_neatness_score(clean_P, 'P'), stroke_neatness_score(sag_P, 'P') + 1.0)
        self.assertLess(stroke_neatness_score(sag_P, 'P'), -1.5)

        # 4. Wider word spacing: wrap_words_for_width accounts for space_w = size * 0.66
        from backend.layout import wrap_words_for_width
        self.assertEqual(len(wrap_words_for_width('one two three four', 85.0, 18.0)), 3)

    def test_v18_hardens_single_x_aspect_height_geometry_and_symbol_spacing(self):
        # 1. Proportional 'x' passes neatness; squashed pancake 'x' and tiny 'x' are penalized
        good_x = _strokes_to_deltas([[(0.0, 0.0), (3.8, 4.2)], [(3.8, 0.0), (0.0, 4.2)]])
        flat_x = _strokes_to_deltas([[(0.0, 0.0), (6.0, 2.0)], [(6.0, 0.0), (0.0, 2.0)]])
        tiny_x = _strokes_to_deltas([[(0.0, 0.0), (1.8, 2.0)], [(1.8, 0.0), (0.0, 2.0)]])
        self.assertGreater(stroke_neatness_score(good_x, 'x'), -0.5)
        self.assertLess(stroke_neatness_score(flat_x, 'x'), -1.5)
        self.assertLess(stroke_neatness_score(tiny_x, 'x'), -1.5)

        # 2. _neural_aligned('x', height) preserves 1:1 aspect ratio and scales to x-height
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'grid', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Graphs & Geometry'}]})
            builder = Builder(store, profile, spec, seed=42)
            builder.rng = random.Random(42)
            builder._run_pen = lambda content, seed, cb: good_x
            pts_x, adv_x, _ = builder._neural_aligned('x', 24.0)
            xs = [p[0] for st in pts_x for p in st]
            ys = [p[1] for st in pts_x for p in st]
            self.assertAlmostEqual((max(xs) - min(xs)) / (max(ys) - min(ys)), 3.8 / 4.2, delta=0.04)

            # 3. write_run preserves spaces around '&' in 'Graphs & Geometry'
            builder._run_pen = lambda content, seed, cb: _strokes_to_deltas([[(0.2, 0.2), (0.2 + len(content) * 2.5, 4.2)]])
            total_adv = builder.write_run('Graphs & Geometry', 52.0, 100.0, size=20.0, baseline_y=115.0)
            self.assertGreater(total_adv, 80.0)
            strokes = builder.pages[0]['strokes']
            self.assertGreaterEqual(len(strokes), 3)
            s_boxes = [(min(p['x'] for p in s['points']), max(p['x'] for p in s['points'])) for s in strokes]
            s_boxes.sort()
            self.assertGreater(s_boxes[1][0] - s_boxes[0][1], 5.0)
            self.assertGreater(s_boxes[2][0] - s_boxes[1][1], 5.0)

    def test_v20_prose_punct_peeling_sentence_sizing_copywrite_baseline_and_qj_gates(self):
        import json
        import statistics
        from types import SimpleNamespace

        # 1. Outer punctuation peeling + internal apostrophe splitting (raised quotes/apostrophe + small baseline comma)
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            pdir = store.root / 'profiles' / profile['id']
            syms = {',': [[{'x': 2.0, 'y': 0.0, 'p': 0.5, 't': 0.0}, {'x': 0.0, 'y': 5.0, 'p': 0.5, 't': 8.0}]],
                    "'": [[{'x': 1.0, 'y': 0.0, 'p': 0.5, 't': 0.0}, {'x': 0.0, 'y': 4.0, 'p': 0.5, 't': 8.0}]],
                    '?': [[{'x': 0.0, 'y': 1.0, 'p': 0.5, 't': 0.0}, {'x': 3.0, 'y': 1.0, 'p': 0.5, 't': 8.0}, {'x': 1.5, 'y': 5.0, 'p': 0.5, 't': 16.0}]],
                    '"': [[{'x': 0.0, 'y': 0.0, 'p': 0.5, 't': 0.0}, {'x': 0.0, 'y': 4.0, 'p': 0.5, 't': 8.0}],
                          [{'x': 3.0, 'y': 0.0, 'p': 0.5, 't': 12.0}, {'x': 3.0, 'y': 4.0, 'p': 0.5, 't': 20.0}]]}
            for ch, sts in syms.items():
                rid = f'sym_{ord(ch)}'
                (pdir / rid).mkdir(parents=True, exist_ok=True)
                (pdir / rid / 'strokes.json').write_text(json.dumps(sts), encoding='utf-8')
                profile.setdefault('symbols', {})[ch] = [rid]
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 30}, 'blocks': [{'kind': 'text', 'text': '"Wait, don\'t'}]})
            builder = Builder(store, profile, spec, seed=7)
            builder.rng = random.Random(7)
            builder.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            lead, pieces, trail = builder._split_word_punct_pieces('"Wait,')
            self.assertEqual((lead, pieces, trail), (['"'], ['Wait'], [',']))
            lead2, pieces2, trail2 = builder._split_word_punct_pieces("don't")
            self.assertEqual((lead2, pieces2, trail2), ([], ['don', "'", 't'], []))
            lead3, pieces3, trail3 = builder._split_word_punct_pieces('-9,04?"')
            self.assertEqual((lead3, pieces3, trail3), ([], ['-9', ',', '04'], ['?', '"']))
            lead4, pieces4, trail4 = builder._split_word_punct_pieces('x,y')
            self.assertEqual((lead4, pieces4, trail4), ([], ['x', ',', 'y'], []))

            def _fake_word(content, seed, cb):
                return _strokes_to_deltas([[(0.2 + i * 1.6, 2.2), (0.2 + i * 1.6, 5.2)] for i in range(max(1, len(content)))])

            builder._run_pen = _fake_word
            builder.write_run('"Wait, don\'t', 52.0, 100.0, size=20.0, baseline_y=120.0)
            st_boxes = [(min(p['x'] for p in s['points']), max(p['x'] for p in s['points']),
                         min(p['y'] for p in s['points']), max(p['y'] for p in s['points']))
                        for s in builder.pages[0]['strokes']]
            # First two strokes are opening '"' — clearly raised above baseline (max_y < baseline - 9px)
            self.assertLess(max(st_boxes[0][3], st_boxes[1][3]), 120.0 - 9.0)
            # Clear horizontal gap between opening '"' and 'W'
            wait_minx = min(b[0] for b in st_boxes[2:6])
            self.assertGreater(wait_minx - max(st_boxes[0][1], st_boxes[1][1]), 1.5)
            # Comma after 'Wait' is small and anchored near baseline
            comma_box = st_boxes[6]
            self.assertLessEqual(comma_box[3] - comma_box[2], 6.0)
            self.assertGreaterEqual(comma_box[3], 118.0)

            # 2. Sentence-level word x-height harmonization (hipotesis small vs memakai normal)
            builder2 = Builder(store, profile, spec, seed=8)
            builder2.rng = random.Random(8)
            builder2.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            def _small_hipo(content, seed, cb):
                if content == 'hipotesis':
                    return _strokes_to_deltas([[(0.2 + i * 1.3, 3.6), (0.2 + i * 1.3, 5.4)] for i in range(len(content))])
                return _strokes_to_deltas([[(0.2 + i * 1.5, 2.0), (0.2 + i * 1.5, 5.4)] for i in range(len(content))])
            builder2._run_pen = _small_hipo
            builder2.write_run('hipotesis memakai distribusi', 52.0, 100.0, size=20.0, baseline_y=120.0)
            # Verify all 3 words render near uniform x-height (within 18% of median)
            sts = builder2.pages[0]['strokes']
            h_hipo = statistics.median(max(p['y'] for p in s['points']) - min(p['y'] for p in s['points']) for s in sts[:9])
            h_mem = statistics.median(max(p['y'] for p in s['points']) - min(p['y'] for p in s['points']) for s in sts[9:16])
            self.assertGreater(h_hipo / h_mem, 0.85)
            self.assertLess(h_hipo / h_mem, 1.15)

            # 3. Copywrite sunken 'w' next to 'y' lifts back to baseline while keeping 'p' and 'y' descending
            builder3 = Builder(store, profile, spec, seed=9)
            builder3.rng = random.Random(9)
            copywrite_raw = _strokes_to_deltas([
                [(0.2, 1.0), (0.2, 5.0), (1.4, 5.0)],  # C
                [(1.9, 2.4), (1.9, 5.0), (3.0, 5.0), (3.0, 2.4)],  # o
                [(3.5, 2.4), (3.5, 7.6)],  # p (descender)
                [(4.9, 2.4), (5.5, 5.0), (6.0, 2.4), (5.2, 7.8)],  # y (descender)
                [(6.5, 3.6), (6.9, 6.2), (7.3, 4.4), (7.7, 6.2), (8.1, 3.6)],  # w (sunken next to y!)
                [(8.6, 2.4), (8.6, 5.0), (9.2, 2.6)],  # r
                [(9.7, 2.4), (9.7, 5.0)],  # i
                [(10.3, 1.2), (10.3, 5.0)],  # t
                [(11.0, 2.4), (11.0, 5.0), (12.1, 5.0)],  # e
            ])
            builder3._run_pen = lambda content, seed, cb: copywrite_raw
            cw_pts, _, _ = builder3._neural_aligned('Copywrite', 20.0)
            o_bot = max(p[1] for p in cw_pts[1])
            w_bot = max(p[1] for p in cw_pts[4])
            y_bot = max(p[1] for p in cw_pts[3])
            self.assertLess(abs(w_bot - o_bot), 1.8)
            self.assertGreater(y_bot - o_bot, 2.5)

            # 3b. Sunken 'q' at start of 'quizzes' lifts so its top aligns with 'u' while tail stays below baseline
            quizzes_raw = _strokes_to_deltas([
                [(0.2, 3.8), (0.2, 5.4), (1.3, 5.4), (1.3, 3.8), (1.3, 9.2)],  # sunken q (top=3.8 vs u top=2.4)
                [(1.9, 2.4), (1.9, 5.0), (3.0, 5.0), (3.0, 2.4)],  # u
                [(3.6, 2.4), (3.6, 5.0)],  # i
                [(3.6, 1.3), (3.7, 1.4)],  # dot on i
                [(4.2, 2.4), (5.3, 2.4), (4.2, 5.0), (5.3, 5.0)],  # z
                [(5.9, 2.4), (7.0, 2.4), (5.9, 5.0), (7.0, 5.0)],  # z
                [(7.6, 3.7), (8.7, 3.7), (8.7, 2.4), (7.6, 2.4), (7.6, 5.0), (8.7, 5.0)],  # e
                [(10.2, 2.4), (9.3, 2.4), (9.3, 3.7), (10.2, 3.7), (10.2, 5.0), (9.3, 5.0)],  # s
            ])
            builder3._run_pen = lambda content, seed, cb: quizzes_raw
            qz_pts, _, _ = builder3._neural_aligned('quizzes', 20.0)
            q_top = min(p[1] for p in qz_pts[0])
            q_bot = max(p[1] for p in qz_pts[0])
            u_top = min(p[1] for p in qz_pts[1])
            u_bot = max(p[1] for p in qz_pts[1])
            u_xh = max(1.0, u_bot - u_top)
            self.assertLessEqual(abs(q_top - u_top), 0.18 * u_xh)
            self.assertGreater(q_bot - u_bot, 0.5 * u_xh)

            # 3c. Undersized initial 'Q' in 'Quantum' scales up to >= 1.65 * xh preserving round aspect ratio
            quantum_abs = [
                [(1.2, 1.88), (0.2, 3.44), (1.2, 5.0), (2.2, 3.44), (1.2, 1.88)],  # undersized Q (h=3.12 = 1.2 * xh)
                [(1.4, 4.1), (2.4, 5.0)],  # Q tail
                [(3.0, 2.4), (3.0, 5.0), (4.0, 5.0), (4.0, 2.4)],  # u
                [(4.6, 2.4), (4.6, 5.0), (5.6, 5.0), (5.6, 2.4), (4.6, 2.4)],  # a
                [(6.2, 5.0), (6.2, 2.4), (7.2, 2.4), (7.2, 5.0)],  # n
                [(7.8, 1.0), (7.8, 5.0)],  # t
                [(8.4, 2.4), (8.4, 5.0), (9.4, 5.0), (9.4, 2.4)],  # u
                [(10.0, 5.0), (10.0, 2.4), (10.6, 5.0), (11.2, 2.4), (11.2, 5.0)],  # m
            ]
            q_raw_pts = [p for st in quantum_abs[:2] for p in st]
            q_raw_h = max(p[1] for p in q_raw_pts) - min(p[1] for p in q_raw_pts)
            q_raw_w = max(p[0] for p in q_raw_pts) - min(p[0] for p in q_raw_pts)
            quantum_raw = _strokes_to_deltas(quantum_abs)
            builder3._run_pen = lambda content, seed, cb: quantum_raw
            qt_pts, _, _ = builder3._neural_aligned('Quantum', 20.0, row_spacing=30.0)
            q_out_pts = [p for st in qt_pts[:2] for p in st]
            q_out_h = max(p[1] for p in q_out_pts) - min(p[1] for p in q_out_pts)
            q_out_w = max(p[0] for p in q_out_pts) - min(p[0] for p in q_out_pts)
            a_xh = max(p[1] for p in qt_pts[3]) - min(p[1] for p in qt_pts[3])
            self.assertGreaterEqual(q_out_h, 1.65 * a_xh)
            self.assertGreater(q_out_w / q_out_h, 0.72 * (q_raw_w / q_raw_h))

        # 4. Broken left-footed 'Q' and dotless y-like 'j' penalties
        clean_Q = _strokes_to_deltas([[(2.0, 0.2), (0.4, 2.2), (2.0, 4.8), (3.6, 2.2), (2.0, 0.2)], [(2.2, 3.4), (3.8, 5.0)]])
        broken_Q = _strokes_to_deltas([[(2.0, 0.2), (1.0, 2.2), (2.4, 4.8), (3.6, 2.2), (2.0, 0.2)], [(2.2, 3.8), (-0.8, 5.0)]])
        self.assertGreater(stroke_neatness_score(clean_Q, 'Q'), stroke_neatness_score(broken_Q, 'Q') + 1.0)

        dotted_j = _strokes_to_deltas([
            [(0.2, 2.4), (0.2, 5.0)], [(1.2, 2.4), (1.2, 7.2)], [(1.2, 1.2), (1.3, 1.3)], [(2.2, 2.4), (2.2, 5.0)],
        ])
        dotless_j = _strokes_to_deltas([
            [(0.2, 2.4), (0.2, 5.0)], [(1.2, 2.4), (1.2, 7.2)], [(2.2, 2.4), (2.2, 5.0)],
        ])
        self.assertGreater(stroke_neatness_score(dotted_j, 'aja'), stroke_neatness_score(dotless_j, 'aja') + 1.0)

        # 5. Single-char 'y' and 'J' descend below baseline; multi-letter 'Justify' keeps both 'J' and 'y' descending
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Test pen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 30}, 'blocks': [{'kind': 'text', 'text': 'Justify'}]})
            builder4 = Builder(store, profile, spec, seed=11)
            builder4.rng = random.Random(11)
            builder4.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)

            y_raw = _strokes_to_deltas([[(0.2, 1.0), (1.0, 3.6), (2.0, 1.0), (1.2, 6.2), (0.4, 5.4)]])
            builder4._run_pen = lambda content, seed, cb: y_raw
            y_pts, _, y_bl = builder4._neural_aligned('y', 22.0)
            y_maxy = max(p[1] for st in y_pts for p in st)
            self.assertGreaterEqual(y_maxy - y_bl, 0.32 * 22.0)
            self.assertGreaterEqual(y_bl, 0.38 * 22.0)
            self.assertLessEqual(y_bl, 0.56 * 22.0)

            j_cap_raw = _strokes_to_deltas([[(0.2, 0.6), (2.2, 0.6)], [(1.6, 0.6), (1.6, 6.4), (0.4, 6.4), (0.2, 5.2)]])
            builder4._run_pen = lambda content, seed, cb: j_cap_raw
            j_pts, _, j_bl = builder4._neural_aligned('J', 22.0)
            j_maxy = max(p[1] for st in j_pts for p in st)
            self.assertGreaterEqual(j_maxy - j_bl, 0.24 * 22.0)

            justify_raw = _strokes_to_deltas([
                [(0.2, 1.0), (1.8, 1.0)], [(1.3, 1.0), (1.3, 5.0), (0.4, 5.0)],  # floating J (maxy=5.0)
                [(2.3, 2.4), (2.3, 5.0), (3.3, 5.0), (3.3, 2.4)],  # u
                [(4.7, 2.4), (3.9, 2.4), (3.9, 3.7), (4.7, 3.7), (4.7, 5.0), (3.9, 5.0)],  # s
                [(5.4, 1.2), (5.4, 5.0)],  # t
                [(6.2, 2.4), (6.2, 5.0)], [(6.2, 1.4), (6.3, 1.5)],  # i
                [(7.5, 1.2), (7.0, 1.2), (7.0, 5.0)],  # f
                [(8.1, 2.4), (8.6, 5.0), (9.2, 2.4), (8.4, 7.6)],  # y (descending)
            ])
            builder4._run_pen = lambda content, seed, cb: justify_raw
            ju_pts, _, _ = builder4._neural_aligned('Justify', 20.0, row_spacing=30.0)
            j_all = [p for st in ju_pts[:2] for p in st]
            j_top, j_bot = min(p[1] for p in j_all), max(p[1] for p in j_all)
            u_top = min(p[1] for p in ju_pts[2])
            u_bot = max(p[1] for p in ju_pts[2])
            u_xh = max(1.0, u_bot - u_top)
            y_bot = max(p[1] for p in ju_pts[8])
            self.assertGreaterEqual(j_bot - u_bot, 0.32 * u_xh)
            self.assertGreaterEqual(y_bot - u_bot, 0.32 * u_xh)
            self.assertGreaterEqual(u_bot - j_top, 1.35 * u_xh)

        # 6. Neatness prefers descending 'J' over floating 'J' in 'Jacobian'
        def _jacobian(j_bot_y):
            return _strokes_to_deltas([
                [(0.2, 0.6), (1.8, 0.6)], [(1.3, 0.6), (1.3, j_bot_y), (0.3, j_bot_y)],
                [(2.3, 2.4), (2.3, 5.0), (3.3, 5.0), (3.3, 2.4), (2.3, 2.4)],
                [(4.8, 2.4), (3.8, 2.4), (3.8, 5.0), (4.8, 5.0)],
                [(5.4, 2.4), (5.4, 5.0), (6.4, 5.0), (6.4, 2.4), (5.4, 2.4)],
                [(7.0, 0.8), (7.0, 5.0), (8.0, 5.0), (8.0, 2.4), (7.0, 2.4)],
                [(8.6, 2.4), (8.6, 5.0)], [(8.6, 1.4), (8.7, 1.5)],
                [(9.3, 2.4), (9.3, 5.0), (10.3, 5.0), (10.3, 2.4), (9.3, 2.4)],
                [(10.9, 5.0), (10.9, 2.4), (11.9, 2.4), (11.9, 5.0)],
            ])
        self.assertGreater(stroke_neatness_score(_jacobian(7.2), 'Jacobian'), stroke_neatness_score(_jacobian(5.0), 'Jacobian') + 1.0)

    def test_all_caps_hardening_splits_ocr_neatness_step_budget_and_alignment(self):
        import json
        import statistics
        from types import SimpleNamespace
        from backend.ocr_verifier import _cluster_min_dist2, is_all_caps_word

        # 1. Classification
        self.assertTrue(is_all_caps_word('MAX'))
        self.assertTrue(is_all_caps_word('SUBARRAY'))
        self.assertTrue(is_all_caps_word('DP'))
        self.assertFalse(is_all_caps_word('Max'))
        self.assertFalse(is_all_caps_word('A1'))
        self.assertFalse(is_all_caps_word('MAX PRODUCT'))

        # 2. Delimiter splitting preserves negative numbers
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'CapsPen')
            pdir = store.root / 'profiles' / profile['id']
            for ch in ('-', '(', ')', '[', ']', ',', '?', '"', "'"):
                rid = f'sym_{ord(ch)}'
                (pdir / rid).mkdir(parents=True, exist_ok=True)
                (pdir / rid / 'strokes.json').write_text(
                    json.dumps([[{'x': 0.0, 'y': 0.0, 'p': 0.5, 't': 0.0}, {'x': 2.0, 'y': 2.0, 'p': 0.5, 't': 8.0}]]),
                    encoding='utf-8',
                )
                profile.setdefault('symbols', {})[ch] = [rid]
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'MAX'}]})
            builder = Builder(store, profile, spec, seed=3)
            builder.rng = random.Random(3)
            self.assertEqual(
                builder._split_word_punct_pieces('MAX-PRODUCT-SUBARRAY(A,'),
                ([], ['MAX', '-', 'PRODUCT', '-', 'SUBARRAY', '(', 'A'], [',']),
            )
            self.assertEqual(
                builder._split_word_punct_pieces('i-1,'),
                ([], ['i', '-', '1'], [',']),
            )
            self.assertEqual(
                builder._split_word_punct_pieces('-9,04?"'),
                ([], ['-9', ',', '04'], ['?', '"']),
            )
            self.assertEqual(
                builder._split_word_punct_pieces('dp[i-1]'),
                ([], ['dp', '[', 'i', '-', '1'], [']']),
            )

        # 3. Step budget & _estimate_xh on all-caps
        self.assertGreater(
            PersonalStrokePen._word_step_length('PRODUCT'),
            PersonalStrokePen._word_step_length('product'),
        )
        cap_pos = [
            [(0.0, 0.0), (0.0, 6.0)], [(2.0, 0.0), (2.0, 6.0)], [(0.0, 3.0), (2.0, 3.0)],  # H (short crossbar!)
            [(3.0, 0.0), (3.0, 6.0), (5.0, 6.0)],  # L
        ]
        self.assertAlmostEqual(PersonalStrokePen._estimate_xh(cap_pos, 'HL'), 6.0, delta=0.5)

        # 4. Strict all-caps OCR matching & Non-AR rejection
        self.assertFalse(match_target('MAX', 'MAX', 0.79, 0.75)[0])
        self.assertTrue(match_target('MAX', 'MAX', 0.85, 0.70)[0])

        # 5. Neatness rewards uniform spaced all-caps over crushed/uneven all-caps
        clean_caps = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 6.0), (2.0, 0.0), (2.0, 6.0)],           # N
            [(3.5, 6.0), (4.5, 0.0), (5.5, 6.0)], [(3.8, 3.5), (5.2, 3.5)],  # A
            [(7.0, 0.0), (7.0, 6.0), (9.0, 6.0), (9.0, 0.0), (7.0, 0.0)],    # O
        ])
        crushed_uneven = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 6.0), (2.0, 0.0), (2.0, 6.0)],           # N (tall=6)
            [(2.1, 3.0), (2.8, 6.0), (3.5, 3.0)],                       # cramped tiny letter (h=3)
            [(3.6, 1.0), (3.6, 8.5), (5.0, 8.5), (5.0, 1.0), (3.6, 1.0)],    # sunken oversized (h=7.5)
        ])
        self.assertGreater(stroke_neatness_score(clean_caps, 'NAO'), stroke_neatness_score(crushed_uneven, 'NAO') + 1.5)

        # 6. _neural_aligned harmonizes heights, levels baselines, and enforces open spacing on 'DP' and 'MAX'
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'CapsAlign')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'DP MAX'}]})
            b = Builder(store, profile, spec, seed=4)
            b.rng = random.Random(4)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            dp_raw = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 6.0), (2.0, 6.0), (2.0, 0.0), (0.0, 0.0)],  # D (h=6, bot=6)
                [(2.1, 3.0), (2.1, 7.2), (3.5, 7.2), (3.5, 3.0), (2.1, 3.0)],  # P (crushed gap=0.1, h=4.2, sunken bot=7.2)
            ])
            b._run_pen = lambda content, seed, cb: dp_raw
            out_dp, _, _ = b._neural_aligned('DP', 18.0)
            h0 = max(p[1] for p in out_dp[0]) - min(p[1] for p in out_dp[0])
            h1 = max(p[1] for p in out_dp[1]) - min(p[1] for p in out_dp[1])
            b0 = max(p[1] for p in out_dp[0])
            b1 = max(p[1] for p in out_dp[1])
            gap = min(p[0] for p in out_dp[1]) - max(p[0] for p in out_dp[0])
            self.assertLess(abs(h0 - h1) / max(h0, h1), 0.16)
            self.assertLess(abs(b0 - b1), 1.5)
            self.assertGreater(gap, 1.0)

        # 7. 2-stroke DP, 2-stroke AY (touching capitals), and heading descender clamp on lined paper
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'Caps2Stroke')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'DP AY'}]})
            b = Builder(store, profile, spec, seed=5)
            b.rng = random.Random(5)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)

            # 2-stroke D + 2-stroke P
            dp2_raw = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 6.0)],
                [(0.0, 0.0), (2.2, 1.5), (2.2, 4.5), (0.0, 6.0)],
                [(3.2, 0.0), (3.2, 6.0)],
                [(3.5, 0.2), (5.4, 0.6), (5.4, 2.8), (3.4, 3.0)],
            ])
            b._run_pen = lambda content, seed, cb: dp2_raw
            out_dp2, _, _ = b._neural_aligned('DP', 18.0)
            d_stem_maxx = max(p[0] for p in out_dp2[0])
            d_belly_minx = min(p[0] for p in out_dp2[1])
            p_stem_maxx = max(p[0] for p in out_dp2[2])
            p_stem_miny = min(p[1] for p in out_dp2[2])
            p_stem_maxy = max(p[1] for p in out_dp2[2])
            p_bowl_minx = min(p[0] for p in out_dp2[3])
            p_bowl_maxy = max(p[1] for p in out_dp2[3])
            self.assertLessEqual(d_belly_minx, d_stem_maxx + 1.0)
            self.assertLessEqual(p_bowl_minx, p_stem_maxx + 1.0)
            self.assertLess(p_bowl_maxy, p_stem_miny + 0.65 * (p_stem_maxy - p_stem_miny))
            self.assertGreater(min(p[0] for p in out_dp2[2]) - max(p[0] for p in out_dp2[1]), 0.8)

            # 2-stroke A + 2-stroke Y (left arm touches right diagonal stem)
            ay_raw = _strokes_to_deltas([
                [(0.0, 6.0), (1.2, 0.0), (2.4, 6.0)],
                [(0.4, 3.6), (2.0, 3.6)],
                [(3.6, 0.0), (4.8, 3.0)],
                [(6.0, 0.0), (4.8, 3.0), (4.4, 6.0)],
            ])
            b._run_pen = lambda content, seed, cb: ay_raw
            out_ay, _, ay_bl = b._neural_aligned('AY', 18.0)
            y_left_maxy = max(p[1] for p in out_ay[2])
            y_h = max(p[1] for p in out_ay[3]) - min(p[1] for p in out_ay[3])
            self.assertLess(y_left_maxy, ay_bl - 0.30 * y_h)
            self.assertLessEqual(_cluster_min_dist2({'indices': [2]}, {'indices': [3]}, out_ay), 1.5 ** 2)

            # Heading descender clamp on lined paper (row_spacing=24.0, height=26.1)
            sub_raw = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 5.0), (1.4, 5.0)],
                [(2.0, 2.0), (2.0, 5.0), (3.2, 5.0), (3.2, 2.0)],
                [(3.8, 2.0), (4.4, 5.0), (5.0, 2.0), (4.2, 10.5)],  # deep 'y' descender
            ])
            b._run_pen = lambda content, seed, cb: sub_raw
            out_sub, _, sub_bl = b._neural_aligned('Subarray', 26.1, row_spacing=24.0)
            sub_maxy = max(p[1] for st in out_sub for p in st)
            self.assertLessEqual(sub_maxy - sub_bl, 24.0 * 0.26 + 0.5)

    def test_single_char_diagonal_X_is_not_sheared_by_slant_stabilizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'DiagPen')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'X'}]})
            b = Builder(store, profile, spec, seed=1)
            b.rng = random.Random(1)
            # 8 segments per diagonal so len(stems) >= 6 would trigger global slant shear without the guard
            slash = [(0.07 + (5.15 - 0.07) * i / 8.0, 5.21 + (1.24 - 5.21) * i / 8.0) for i in range(9)]
            bslash = [(0.16 + (3.81 - 0.16) * i / 8.0, 0.98 + (6.40 - 0.98) * i / 8.0) for i in range(9)]
            raw_x = _strokes_to_deltas([slash, bslash])
            b._run_pen = lambda content, seed, cb: raw_x
            out_x, _, _ = b._neural_aligned('X', 24.0)
            s0, s1 = out_x[0], out_x[1]
            slope0 = (s0[-1][0] - s0[0][0]) / (s0[-1][1] - s0[0][1])
            slope1 = (s1[-1][0] - s1[0][0]) / (s1[-1][1] - s1[0][1])
            self.assertGreaterEqual(slope0, -1.6)
            self.assertLessEqual(slope0, -0.5)
            self.assertGreaterEqual(slope1, 0.45)

    def test_period_hardening_renders_compact_baseline_dot_even_with_noisy_personal_symbol(self):
        import json
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'PeriodPen')
            pdir = store.root / 'profiles' / profile['id']
            # Deliberately register noisy L-hook '.' matching cw19_46_05 and a clean ')'
            noisy_dot = [[
                {'x': 0.52, 'y': 0.295, 'p': 0.5, 't': 0.0},
                {'x': 0.08, 'y': 0.344, 'p': 0.5, 't': 8.0},
                {'x': 0.0, 'y': 0.246, 'p': 0.5, 't': 16.0},
                {'x': 0.014, 'y': 0.063, 'p': 0.5, 't': 24.0},
            ]]
            (pdir / 'dot_bad').mkdir(parents=True, exist_ok=True)
            (pdir / 'dot_bad' / 'strokes.json').write_text(json.dumps(noisy_dot), encoding='utf-8')
            (pdir / 'rparen').mkdir(parents=True, exist_ok=True)
            (pdir / 'rparen' / 'strokes.json').write_text(
                json.dumps([[{'x': 0.0, 'y': 0.0, 'p': 0.5, 't': 0.0}, {'x': 2.0, 'y': 5.0, 'p': 0.5, 't': 8.0}, {'x': 0.0, 'y': 10.0, 'p': 0.5, 't': 16.0}]]),
                encoding='utf-8',
            )
            profile['symbols'] = {'.': ['dot_bad'], ')': ['rparen']}
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'step).'}]})
            b = Builder(store, profile, spec, seed=3)
            b.rng = random.Random(3)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            b._run_pen = lambda content, seed, cb: _strokes_to_deltas([[(0.2 + i * 1.5, 2.0), (0.2 + i * 1.5, 5.0)] for i in range(max(1, len(content)))])

            self.assertEqual(b._split_word_punct_pieces('3.14'), ([], ['3.14'], []))
            self.assertEqual(b._split_word_punct_pieces('step).'), ([], ['step'], [')', '.']))

            def _assert_dot(stroke, bl_y):
                xs = [p['x'] for p in stroke['points']]
                ys = [p['y'] for p in stroke['points']]
                w, h = max(xs) - min(xs), max(ys) - min(ys)
                self.assertLessEqual(w, 3.5)
                self.assertLessEqual(h, 3.5)
                self.assertGreaterEqual(max(ys), bl_y - 3.0)
                self.assertLessEqual(max(ys), bl_y + 1.5)
                self.assertGreaterEqual(w / max(h, 1e-6), 0.5)
                self.assertLessEqual(w / max(h, 1e-6), 2.0)

            # 1. Standalone write_run('.', ...)
            b.write_run('.', 100.0, 100.0, size=18.0, baseline_y=122.0)
            _assert_dot(b.pages[0]['strokes'][-1], 122.0)

            # 2. Trailing 'step).' via _emit_luhman_line
            b.write_run('step).', 100.0, 100.0, size=18.0, baseline_y=122.0)
            _assert_dot(b.pages[0]['strokes'][-1], 122.0)

            # 3. Math glyph('.', ...) anchored near y + 0.76 * height
            b.glyph('.', 100.0, 100.0, 6.0, 20.0)
            _assert_dot(b.pages[0]['strokes'][-1], 115.2)

    def test_cap_abn_penalties_and_trailing_hyphen_peel(self):
        from backend.generation import split_word_punct_pieces
        from backend.ocr_verifier import _cap_glyph_abn_penalty

        # Triangle-like 'A' with bar in bottom 22%
        tri_a = [[(0.0, 6.0), (2.5, 0.0), (5.0, 6.0)], [(0.5, 5.5), (4.5, 5.5)]]
        self.assertGreater(_cap_glyph_abn_penalty('A', tri_a), 1.0)
        good_a = [[(0.0, 6.0), (2.5, 0.0)], [(2.5, 0.0), (5.0, 6.0)], [(1.2, 3.7), (3.8, 3.7)]]
        self.assertEqual(_cap_glyph_abn_penalty('A', good_a), 0.0)

        # Stemless '3'-like 'B'
        three_b = [[(1.5, 0.0), (3.0, 1.5), (1.5, 3.0), (3.0, 4.5), (1.5, 6.0)]]
        self.assertGreater(_cap_glyph_abn_penalty('B', three_b), 1.0)
        good_b = [[(0.0, 0.0), (0.0, 3.0), (0.0, 6.0)], [(0.0, 0.0), (2.8, 1.5), (0.0, 3.0), (2.8, 4.5), (0.0, 6.0)]]
        self.assertEqual(_cap_glyph_abn_penalty('B', good_b), 0.0)

        # Over-wide 'W'-like 'N'
        wide_n = [[(0.0, 6.0), (0.0, 0.0), (8.0, 6.0), (8.0, 0.0)]]
        self.assertGreater(_cap_glyph_abn_penalty('N', wide_n), 0.5)
        good_n = [[(0.0, 6.0), (0.0, 0.0), (4.0, 6.0), (4.0, 0.0)]]
        self.assertEqual(_cap_glyph_abn_penalty('N', good_n), 0.0)

        # Trailing hyphen peel for 'ke-' (before inline $i$), keeping '-9,04' untouched
        self.assertEqual(split_word_punct_pieces('ke-', lambda ch: ch == '-'), ([], ['ke'], ['-']))
        self.assertEqual(split_word_punct_pieces('-9,04', lambda ch: ch == '-'), ([], ['-9,04'], []))

        # Undersized initial 'c' in an all-caps word (e.g. cLIMBING) fails neatness and gets scaled up by _neural_aligned
        import statistics
        from types import SimpleNamespace
        tiny_c_raw = _strokes_to_deltas([
            [(2.0, 2.7), (0.2, 2.7), (0.2, 6.0), (2.0, 6.0)],          # tiny C (h=3.3 = 0.55x of 6.0)
            [(3.0, 0.0), (3.0, 6.0), (5.0, 6.0)],                       # L (h=6.0)
            [(6.0, 0.0), (6.0, 6.0)],                                   # I (h=6.0)
            [(7.2, 6.0), (7.2, 0.0), (8.6, 3.0), (10.0, 0.0), (10.0, 6.0)],  # M (h=6.0)
        ])
        self.assertLess(stroke_neatness_score(tiny_c_raw, 'CLIM'), -0.8)
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'TinyC')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'CLIM'}]})
            b = Builder(store, profile, spec, seed=5)
            b.rng = random.Random(5)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            b._run_pen = lambda content, seed, cb: tiny_c_raw
            out_clim, _, _ = b._neural_aligned('CLIM', 18.0)
            hs = [max(p[1] for p in st) - min(p[1] for p in st) for st in out_clim]
            self.assertGreaterEqual(hs[0], 0.85 * statistics.median(hs))

    def test_cap_ki_guards_serifed_allcaps_and_multistroke_alignment(self):
        import statistics
        from types import SimpleNamespace
        from backend.ocr_verifier import _cap_glyph_i_penalty, _cap_glyph_k_penalty

        # 1. K guard: reject stemless 人-shaped K, accept clean 2-stroke and 3-stroke K
        broken_k = [[(0.0, 6.0), (1.8, 0.5), (3.6, 6.0)], [(1.8, 0.5), (4.0, 0.2)]]
        good_k3 = [[(0.0, 0.0), (0.0, 6.0)], [(0.2, 3.2), (3.4, 0.2)], [(0.8, 2.8), (3.6, 5.9)]]
        good_k2 = [[(0.0, 0.0), (0.0, 6.0)], [(3.5, 0.2), (0.2, 3.0), (3.6, 6.0)]]
        self.assertGreater(_cap_glyph_k_penalty(broken_k), 1.5)
        self.assertEqual(_cap_glyph_k_penalty(good_k3), 0.0)
        self.assertEqual(_cap_glyph_k_penalty(good_k2), 0.0)

        # 2. I guard: reject '/', '}', middle-crossed, and half-serif I; accept serifed and straight I
        slash_i = [[(0.0, 6.0), (2.4, 0.0)]]
        brace_i = [[(0.5, 0.0), (2.1, 1.5), (0.6, 3.0), (2.2, 4.5), (0.5, 6.0)]]
        mid_cross_i = [[(1.2, 0.0), (1.2, 6.0)], [(0.0, 3.0), (2.4, 3.0)]]
        half_serif_i = [[(1.2, 0.0), (1.2, 6.0)], [(0.0, 0.2), (2.4, 0.2)]]
        good_i_serif = [[(0.0, 0.2), (2.4, 0.2)], [(1.2, 0.2), (1.2, 5.8)], [(0.0, 5.8), (2.4, 5.8)]]
        good_i_plain = [[(0.2, 0.0), (0.2, 6.0)]]
        self.assertGreater(_cap_glyph_i_penalty(slash_i), 1.5)
        self.assertGreater(_cap_glyph_i_penalty(brace_i), 1.5)
        self.assertGreater(_cap_glyph_i_penalty(mid_cross_i), 1.5)
        self.assertGreater(_cap_glyph_i_penalty(half_serif_i), 0.8)
        self.assertEqual(_cap_glyph_i_penalty(good_i_serif), 0.0)
        self.assertEqual(_cap_glyph_i_penalty(good_i_plain), 0.0)

        # 3. Serifed I inside CLIMBING and STAIRS stitched via _stitch_allcaps_letters gets clean neatness
        def _glyph_rows(ch):
            if ch == 'C':
                return _strokes_to_deltas([[(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.4)]])
            if ch == 'L':
                return _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0), (3.0, 6.0)]])
            if ch == 'I':
                return _strokes_to_deltas([[(0.0, 0.2), (2.4, 0.2)], [(1.2, 0.2), (1.2, 5.8)], [(0.0, 5.8), (2.4, 5.8)]])
            if ch == 'M':
                return _strokes_to_deltas([[(0.0, 6.0), (0.0, 0.0), (2.0, 3.2), (4.0, 0.0), (4.0, 6.0)]])
            if ch == 'B':
                return _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (2.8, 1.4), (0.0, 3.0), (3.0, 4.5), (0.0, 6.0)]])
            if ch == 'N':
                return _strokes_to_deltas([[(0.0, 6.0), (0.0, 0.0), (3.2, 6.0), (3.2, 0.0)]])
            if ch == 'G':
                return _strokes_to_deltas([[(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.0), (3.2, 3.2), (1.8, 3.2)]])
            if ch == 'S':
                return _strokes_to_deltas([[(3.0, 0.8), (1.4, 0.0), (0.2, 1.5), (2.8, 4.2), (1.4, 6.0), (0.0, 5.0)]])
            if ch == 'T':
                return _strokes_to_deltas([[(0.0, 0.2), (3.2, 0.2)], [(1.6, 0.2), (1.6, 6.0)]])
            if ch == 'A':
                return _strokes_to_deltas([[(0.0, 6.0), (1.6, 0.0), (3.2, 6.0)], [(0.7, 3.7), (2.5, 3.7)]])
            if ch == 'R':
                return _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (2.8, 1.5), (0.0, 3.2), (3.0, 6.0)]])
            raise ValueError(ch)

        for word in ('CLIMBING', 'STAIRS'):
            stitched = PersonalStrokePen._stitch_allcaps_letters([(c, _glyph_rows(c)) for c in word], seed=42)
            self.assertIsNotNone(stitched)
            self.assertGreaterEqual(stroke_neatness_score(stitched, word), -0.60)

        # 4. _neural_aligned preserves 3-stroke initial K (upper arm stays high & attached) and 3-stroke Y
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'AlignK')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': 'Kasus'}]})
            b = Builder(store, profile, spec, seed=7)
            b.rng = random.Random(7)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            # 3-stroke K (with upper arm slightly left of stem like real Kasus) + 'asus'
            kasus_raw = _strokes_to_deltas([
                [(-0.04, 0.0), (0.10, 6.2)],                                 # stem |
                [(-0.14, 3.6), (2.90, 0.8)],                                 # upper arm /
                [(0.95, 3.3), (3.20, 6.2)],                                  # lower leg \
                [(5.2, 4.1), (4.0, 4.6), (4.2, 6.0), (5.3, 5.2), (5.4, 6.0)], # a
                [(7.0, 4.1), (6.0, 4.5), (7.0, 5.5), (6.0, 6.0)],            # s
                [(7.8, 4.2), (7.8, 5.9), (9.0, 5.9), (9.0, 4.2)],            # u
                [(10.6, 4.1), (9.6, 4.5), (10.6, 5.5), (9.6, 6.0)],          # s
            ])
            b._run_pen = lambda content, seed, cb: kasus_raw
            out_k, _, k_bl = b._neural_aligned('Kasus', 18.0, row_spacing=28.0)
            k_stem = out_k[0]
            k_arm = out_k[1]
            k_h = max(p[1] for p in k_stem) - min(p[1] for p in k_stem)
            self.assertLess(max(p[1] for p in k_arm), k_bl - 0.25 * k_h)
            self.assertLess(min(p[0] for p in k_arm), max(p[0] for p in k_stem) + 1.5)

            # 3-stroke Y in all-caps BINARY: upper arms stay in upper half
            bin_raw = _strokes_to_deltas([
                [(0.0, 0.4), (0.0, 6.0)], [(0.0, 0.4), (2.4, 1.8), (0.0, 3.1), (2.6, 4.6), (0.0, 6.0)],  # B
                [(3.5, 0.4), (5.7, 0.4)], [(4.6, 0.4), (4.6, 5.9)], [(3.5, 5.9), (5.7, 5.9)],            # I
                [(6.7, 6.0), (6.7, 0.4), (9.9, 6.0), (9.9, 0.4)],                                        # N
                [(11.0, 6.0), (12.6, 0.4), (14.2, 6.0)], [(11.6, 3.8), (13.6, 3.8)],                     # A
                [(15.3, 0.4), (15.3, 6.0)], [(15.3, 0.4), (18.0, 1.8), (15.3, 3.3), (18.2, 6.0)],        # R
                [(19.5, 0.4), (21.0, 3.0)], [(22.5, 0.4), (21.0, 3.0)], [(21.0, 3.0), (21.0, 6.0)],      # Y
            ])
            b._run_pen = lambda content, seed, cb: bin_raw
            out_bin, _, bin_bl = b._neural_aligned('BINARY', 18.0, row_spacing=28.0)
            y_left_arm = out_bin[10]
            y_stem = out_bin[12]
            y_h = max(p[1] for p in y_stem) - min(p[1] for p in y_left_arm)
            self.assertLess(max(p[1] for p in y_left_arm), bin_bl - 0.30 * y_h)
            self.assertGreater(min(p[0] for p in y_stem) - max(p[0] for p in out_bin[9]), 0.5)

    def test_lower_p_vs_b_guard_and_pass2a_descender_protection(self):
        from types import SimpleNamespace
        from backend.ocr_verifier import _lower_p_penalty

        # 1. _lower_p_penalty rejects b-like p (tall stem above bottom bowl), accepts clean 1- & 2-stroke p
        b_like_p = [[(0.0, 0.0), (0.0, 6.0)], [(0.0, 3.2), (2.2, 4.5), (0.0, 5.9)]]
        good_p2 = [[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.2), (2.2, 1.5), (0.0, 3.0)]]
        good_p1 = [[(0.0, 6.0), (0.0, 0.0), (2.2, 1.4), (0.0, 3.0)]]
        self.assertGreater(_lower_p_penalty(b_like_p), 1.5)
        self.assertEqual(_lower_p_penalty(good_p2), 0.0)
        self.assertEqual(_lower_p_penalty(good_p1), 0.0)

        # 2. _neural_aligned preserves 'p' as a true descender (never pushed up into 'b') in Up, dp, and pre
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'AlignP')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'heading', 'text': 'Up'}]})
            b = Builder(store, profile, spec, seed=9)
            b.rng = random.Random(9)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)

            # Up (heading height 26.1, matching Bottom-Up where stem previously shoved up above bowl -> Ub!)
            up_raw = _strokes_to_deltas([
                [(0.0, -0.5), (0.1, 5.5), (2.4, 5.5), (4.0, -0.5)],   # U
                [(5.7, 3.0), (5.9, 10.2)],                             # p stem (u_stem ~ 0.90!)
                [(5.5, 4.4), (6.8, 5.2), (5.5, 6.9)],                  # p bowl
            ])
            b._run_pen = lambda content, seed, cb: up_raw
            out_up, _, up_bl = b._neural_aligned('Up', 26.1, row_spacing=28.0)
            p_stem_miny, p_stem_maxy = min(p[1] for p in out_up[1]), max(p[1] for p in out_up[1])
            p_bowl_miny = min(p[1] for p in out_up[2])
            self.assertGreater(p_stem_maxy, up_bl + 1.5)
            self.assertLessEqual(p_bowl_miny - p_stem_miny, 0.30 * (p_stem_maxy - p_stem_miny))

            # pre (stem at left edge u_stem ~ 0.02!)
            pre_raw = _strokes_to_deltas([
                [(0.1, 0.0), (0.1, 7.6)],                              # p stem
                [(0.1, 0.1), (2.2, 1.5), (0.1, 3.3)],                  # p bowl
                [(3.2, 3.4), (3.4, 0.3), (4.6, 0.5)],                  # r
                [(5.2, 2.0), (6.8, 1.2), (5.2, 0.6), (5.2, 3.4), (6.9, 3.1)],  # e
            ])
            b._run_pen = lambda content, seed, cb: pre_raw
            out_pre, _, pre_bl = b._neural_aligned('pre', 18.0, row_spacing=28.0)
            self.assertGreater(max(p[1] for p in out_pre[0]), pre_bl + 1.5)
            self.assertGreaterEqual(min(p[1] for p in out_pre[0]), min(p[1] for p in out_pre[1]) - 2.0)

            # dp (2-char descender protection)
            dp_raw = _strokes_to_deltas([
                [(1.5, 4.0), (0.0, 5.2), (1.5, 6.2), (1.6, 0.2), (1.6, 6.3)],  # d
                [(2.7, 3.5), (2.7, 10.0)],                                     # p stem
                [(2.7, 3.7), (4.2, 4.8), (2.7, 6.3)],                          # p bowl
            ])
            b._run_pen = lambda content, seed, cb: dp_raw
            out_dp, _, dp_bl = b._neural_aligned('dp', 18.0, row_spacing=28.0)
            self.assertGreater(max(p[1] for p in out_dp[1]), dp_bl + 1.5)
            self.assertGreaterEqual(min(p[1] for p in out_dp[1]), min(p[1] for p in out_dp[2]) - 2.0)

    def test_dynamic_does_not_swallow_yn_and_estimate_xh_handles_tall_only_subword(self):
        import statistics
        from types import SimpleNamespace

        # 1. _estimate_xh returns 0.0 when a mixed word has <= n_tall strokes (e.g. merged 'Dyn')
        tall_only_dyn = [
            [(0.0, 0.0), (0.0, 7.0), (3.0, 3.5), (0.0, 0.0)],
            [(3.8, 2.0), (4.8, 6.0), (5.8, 2.0), (4.0, 9.5), (6.2, 6.0), (7.6, 2.0), (7.6, 6.0)],
        ]
        self.assertEqual(PersonalStrokePen._estimate_xh(tall_only_dyn, 'Dyn'), 0.0)

        # 2. Builder._neural_aligned('Dynamic', 26.1) must keep 'D' separate from 'y'/'n' (never shrink 'Dyn')
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'AlignDyn')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'heading', 'text': 'Dynamic'}]})
            b = Builder(store, profile, spec, seed=11)
            b.rng = random.Random(11)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            dyn_raw = _strokes_to_deltas([
                [(0.0, 0.0), (0.0, 7.5)],                                 # D stem
                [(0.0, 0.0), (3.4, 2.5), (3.4, 5.5), (0.0, 7.5)],         # D belly
                [(4.2, 3.8), (5.0, 7.0), (5.9, 3.8), (4.4, 10.2)],        # y (close to D!)
                [(6.5, 4.0), (6.5, 7.4), (8.0, 4.2), (8.0, 7.4)],         # n
                [(10.2, 4.0), (8.8, 4.6), (8.9, 7.4), (10.3, 6.2), (10.4, 7.4)],  # a
                [(11.2, 4.0), (11.2, 7.4), (12.4, 4.2), (12.4, 7.4), (13.6, 4.2), (13.6, 7.4)],  # m
                [(14.5, 4.2), (14.5, 7.4)],                               # i stem
                [(14.5, 2.6), (14.6, 2.8)],                               # i dot
                [(17.0, 4.2), (15.5, 5.0), (15.6, 7.2), (17.1, 7.2)],     # c
            ])
            b._run_pen = lambda content, seed, cb: dyn_raw
            out_dyn, _, _ = b._neural_aligned('Dynamic', 26.1, row_spacing=28.0)
            n_h = max(p[1] for p in out_dyn[3]) - min(p[1] for p in out_dyn[3])
            a_h = max(p[1] for p in out_dyn[4]) - min(p[1] for p in out_dyn[4])
            m_h = max(p[1] for p in out_dyn[5]) - min(p[1] for p in out_dyn[5])
            med_am = statistics.median([a_h, m_h])
            self.assertGreaterEqual(n_h, 0.80 * med_am)
            self.assertLessEqual(n_h, 1.25 * med_am)
            # D must stay clearly taller than lowercase n/a/m
            d_h = max(p[1] for p in out_dyn[1]) - min(p[1] for p in out_dyn[1])
            self.assertGreater(d_h, 1.45 * med_am)

    def test_cuda_native_bf16_excludes_emulated_t4(self):
        from types import SimpleNamespace
        from backend.ocr_verifier import _cuda_native_bf16

        t4_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_bf16_supported=lambda including_emulation=True: bool(including_emulation),
                get_device_capability=lambda: (7, 5),
            )
        )
        self.assertFalse(_cuda_native_bf16(t4_torch))

        ampere_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_bf16_supported=lambda including_emulation=True: True,
                get_device_capability=lambda: (8, 0),
            )
        )
        self.assertTrue(_cuda_native_bf16(ampere_torch))

        legacy_t4 = SimpleNamespace(
            cuda=SimpleNamespace(
                is_bf16_supported=lambda: True,
                get_device_capability=lambda: (7, 5),
            )
        )
        self.assertFalse(_cuda_native_bf16(legacy_t4))

        legacy_a100 = SimpleNamespace(
            cuda=SimpleNamespace(
                is_bf16_supported=lambda: True,
                get_device_capability=lambda: (8, 0),
            )
        )
        self.assertTrue(_cuda_native_bf16(legacy_a100))

    def test_write_words_batch_runs_batched_round2_before_fallback(self):
        from unittest.mock import patch
        import numpy as np
        from backend import ocr_verifier
        from backend.personal_pen import PersonalStrokePen

        pen = object.__new__(PersonalStrokePen)
        pen.is_luhman = True
        pen.device = 'cpu'
        pen.fast_mode = True
        pen.cfg_scale = 1.7
        pen.styles = [None, None]
        pen.steps_per_char = 16.5
        pen._resident = True
        pen.stats = {'total': 0, 'r1_pass': 0, 'r2_pass': 0, 'r3_split_pass': 0, 'r4_pass': 0, 'fallback': []}
        pen.pin_to_device = lambda: None
        pen.release_device = lambda: None
        pen._ensure_on_device = lambda: None

        batch_calls = []

        def fake_multi(items, cfg_scale=None, style_index=None, cancel=None):
            batch_calls.append((len(items), style_index, cfg_scale))
            return {
                i: [(np.zeros((4, 3), dtype=np.float32) + (i + 1 + style_index * 10), 1.0, True) for _ in range(4)]
                for i in range(len(items))
            }

        def fake_verify(rows_list, target):
            # Fail R1 (style_index=0 -> values < 10), pass R2 (style_index=1 -> values >= 10)
            ok = float(rows_list[0][0, 0]) >= 10.0
            return [{
                'pred': target if ok else 'bad',
                'mean_conf': 0.99 if ok else 0.1,
                'min_conf': 0.99 if ok else 0.1,
                'passed': ok,
                'exact_case': ok,
                'edit_sim': 1.0 if ok else 0.0,
                'nar_sim': 1.0 if ok else 0.0,
                'neatness': 0.0,
                'clean_pass': ok,
            } for _ in rows_list]

        class FakeVerifier:
            verify_batch = staticmethod(fake_verify)

        fallback_calls = []
        pen._sample_multi_word_batch = fake_multi
        pen._write_luhman = lambda *a, **kw: fallback_calls.append(a[0])
        msgs = []
        with (
            patch.object(ocr_verifier, 'is_available', return_value=True),
            patch.object(ocr_verifier, 'get_verifier', return_value=FakeVerifier),
        ):
            out = pen.write_words_batch([('alpha', 0), ('bravo', 2)], progress=msgs.append)

        self.assertEqual(len(out), 2)
        self.assertEqual(fallback_calls, [])
        self.assertEqual(len(batch_calls), 2)
        self.assertEqual(batch_calls[0][1], 0)  # R1 base_idx = 0 % 2
        self.assertEqual(batch_calls[1][1], 1)  # R2 shifted style_index = (0+1) % 2
        self.assertEqual(pen.stats['r2_pass'], 2)
        self.assertTrue(any('Batch R1:' in m for m in msgs))
        self.assertTrue(any('Batch R2:' in m for m in msgs))

    def test_v23_cap_m_rejects_mu_and_uy(self):
        from backend.ocr_verifier import _cap_glyph_m_penalty

        # Clean upright 1-stroke and 2-stroke capital M
        good_m1 = [[(0.0, 6.0), (0.0, 0.0), (2.2, 3.2), (4.4, 0.0), (4.4, 6.0)]]
        good_m2 = [[(0.0, 6.0), (0.0, 0.0)], [(0.0, 0.0), (2.2, 3.0), (4.4, 0.0), (4.4, 6.0)]]
        self.assertEqual(_cap_glyph_m_penalty(good_m1), 0.0)
        self.assertEqual(_cap_glyph_m_penalty(good_m2), 0.0)

        # Slanted Greek mu (empty top-left quadrant) and mislabeled u/y (empty bottom-left)
        greek_mu = [[(0.0, 6.0), (2.0, 0.2), (2.6, 3.4), (4.8, 0.2), (4.8, 6.0)]]
        mislabeled_u = [[(0.0, 0.0), (0.5, 3.2), (3.0, 3.2), (3.4, 0.0), (3.4, 6.0)]]
        self.assertGreaterEqual(_cap_glyph_m_penalty(greek_mu), 1.8)
        self.assertGreaterEqual(_cap_glyph_m_penalty(mislabeled_u), 1.8)

        # Greek mu inside all-caps CLIMBING must be penalized by stroke_neatness_score
        def _cap_rows(ch, use_mu=False):
            if ch == 'C':
                return _strokes_to_deltas([[(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.4)]])
            if ch == 'L':
                return _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0), (3.0, 6.0)]])
            if ch == 'I':
                return _strokes_to_deltas([[(0.0, 0.2), (2.4, 0.2)], [(1.2, 0.2), (1.2, 5.8)], [(0.0, 5.8), (2.4, 5.8)]])
            if ch == 'M':
                return _strokes_to_deltas(greek_mu if use_mu else good_m1)
            if ch == 'B':
                return _strokes_to_deltas([[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (2.8, 1.4), (0.0, 3.0), (3.0, 4.5), (0.0, 6.0)]])
            if ch == 'N':
                return _strokes_to_deltas([[(0.0, 6.0), (0.0, 0.0), (3.2, 6.0), (3.2, 0.0)]])
            if ch == 'G':
                return _strokes_to_deltas([[(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.0), (3.2, 3.2), (1.8, 3.2)]])
            raise ValueError(ch)

        good_cl = PersonalStrokePen._stitch_allcaps_letters([(c, _cap_rows(c, False)) for c in 'CLIMBING'], seed=1)
        bad_cl = PersonalStrokePen._stitch_allcaps_letters([(c, _cap_rows(c, True)) for c in 'CLIMBING'], seed=1)
        self.assertGreaterEqual(stroke_neatness_score(good_cl, 'CLIMBING'), -0.60)
        self.assertLess(stroke_neatness_score(bad_cl, 'CLIMBING'), -1.5)

    def test_v23_lower_m_and_nar_guards(self):
        from unittest.mock import patch
        import torch
        from backend.ocr_verifier import WordVerifier, _lower_m_penalty

        # Clean wide 2-arch 'm' (including high center valley like Timothy's V19 'm')
        good_m = [[(0.0, 3.0), (0.0, 0.0), (1.6, 0.0), (1.8, 1.4), (2.0, 0.0), (3.6, 0.0), (3.6, 3.0)]]
        # Narrow single-arch 'n' mislabeled as 'm'
        bad_n = [[(0.0, 3.0), (0.0, 0.0), (1.8, 0.2), (1.9, 3.0)]]
        # Split 'nn' with wide gap
        split_nn = [
            [(0.0, 3.0), (0.0, 0.0), (1.6, 0.2), (1.6, 3.0)],
            [(2.9, 3.0), (2.9, 0.0), (4.5, 0.2), (4.5, 3.0)],
        ]
        self.assertEqual(_lower_m_penalty(good_m), 0.0)
        self.assertGreaterEqual(_lower_m_penalty(bad_n), 1.6)
        self.assertGreaterEqual(_lower_m_penalty(split_nn), 1.5)

        # NAR must reject m->n ('junlah' for 'jumlah') and m->nn ('sebelunnnya' for 'sebelumnya' / 'sebelunnya')
        class _DummyTok:
            def __init__(self, preds):
                self._preds = preds
                self._i = 0

            def decode(self, probs):
                out = self._preds[self._i]
                self._i += 1
                confs = [torch.tensor([0.96] * len(p)) for p in out]
                return out, confs

        class _DummyInner:
            decode_ar = True
            refine_iters = 1

        class _DummyModel:
            def __init__(self):
                self.model = _DummyInner()
                self.tokenizer = None

            def __call__(self, batch):
                return torch.zeros((batch.shape[0], 4, 2))

        rows_ok = _strokes_to_deltas([[(0.0, 0.0), (0.0, 4.0), (1.6, 4.0), (1.6, 0.0)]])
        for tgt, nar_bad in [('jumlah', 'junlah'), ('sebelumnya', 'sebelunnya'), ('sebelumnya', 'sebelumnnya'), ('menjadi', 'meyadi')]:
            # Wait: for 'sebelumnya' -> len+1 split 'm' -> 'nn' is 'sebelunnnya' (11 chars)
            if nar_bad == 'sebelumnnya':
                nar_bad = 'sebelunnnya'
            v = object.__new__(WordVerifier)
            v.torch = torch
            v.device = 'cpu'
            v.model = _DummyModel()
            v.model.tokenizer = _DummyTok([[tgt], [nar_bad]])
            res = v.verify_batch([rows_ok], tgt)[0]
            self.assertFalse(res['passed'], f'Expected NAR rejection for {nar_bad!r} vs {tgt!r}')

    def test_v23_lower_j_dot_penalty_context_and_alignment(self):
        from types import SimpleNamespace
        from backend.ocr_verifier import render_j_in_context

        # Clean Uji (dot centered right above j stem top and i stem top)
        clean_uji = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.2), (3.0, 5.2), (3.2, 0.0)],            # U
            [(5.4, 2.5), (5.4, 7.6), (4.2, 8.2), (4.4, 6.2)],            # j stem
            [(5.35, 1.1), (5.45, 1.3)],                                  # j dot
            [(7.0, 2.6), (7.0, 5.2)],                                    # i stem
            [(6.95, 1.2), (7.05, 1.4)],                                  # i dot
        ])
        self.assertGreaterEqual(stroke_neatness_score(clean_uji, 'Uji'), -0.85)
        self.assertIsNotNone(render_j_in_context(_strokes_to_deltas([
            [(1.4, 2.0), (1.4, 7.5), (0.2, 8.0), (0.3, 6.2)],
            [(1.35, 0.6), (1.45, 0.8)],
        ])))

        # 3-dot Uji (extra low stray dot) must be rejected by neatness
        three_dot_uji = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.2), (3.0, 5.2), (3.2, 0.0)],
            [(5.4, 2.5), (5.4, 7.6), (4.2, 8.2), (4.4, 6.2)],
            [(4.5, 0.2), (4.6, 0.4)],                                    # drifted high dot
            [(6.1, 3.8), (6.2, 4.0)],                                    # low stray dot
            [(7.0, 2.6), (7.0, 5.2)],
            [(6.95, 1.2), (7.05, 1.4)],
        ])
        self.assertLess(stroke_neatness_score(three_dot_uji, 'Uji'), -1.5)

        # Dotless y-like menjadi must be rejected
        dotless_menjadi = _strokes_to_deltas([
            [(0.0, 5.2), (0.0, 2.6), (1.4, 2.6), (1.5, 3.8), (1.6, 2.6), (3.0, 2.6), (3.0, 5.2)],  # m
            [(3.8, 3.8), (5.0, 3.2), (3.9, 2.6), (3.9, 5.2), (5.1, 5.0)],                          # e
            [(5.8, 5.2), (5.8, 2.6), (7.1, 2.6), (7.1, 5.2)],                                      # n
            [(8.5, 2.6), (8.5, 7.6), (7.3, 8.2), (7.5, 6.2)],                                      # j (NO dot!)
            [(10.6, 2.8), (9.4, 3.6), (9.6, 5.2), (10.7, 4.2), (10.8, 5.2)],                       # a
            [(12.8, 2.8), (11.5, 3.6), (11.6, 5.2), (12.9, 4.4), (12.9, 0.2), (12.9, 5.2)],        # d
            [(13.8, 2.6), (13.8, 5.2)],                                                            # i stem
            [(13.75, 1.2), (13.85, 1.4)],                                                          # i dot
        ])
        self.assertLess(stroke_neatness_score(dotless_menjadi, 'menjadi'), -1.5)

        # Builder._neural_aligned('Uji') must drop the stray 3rd dot and snap j's dot cleanly over j's stem
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'AlignJ')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'text', 'text': 'Uji'}]})
            b = Builder(store, profile, spec, seed=13)
            b.rng = random.Random(13)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            b._run_pen = lambda content, seed, cb: three_dot_uji
            out_uji, _, _ = b._neural_aligned('Uji', 18.0, row_spacing=28.0)
            self.assertEqual(len(out_uji), 5)  # U, j stem, j dot, i stem, i dot (stray dot dropped)
            j_stem = out_uji[1]
            j_dot = out_uji[2]
            j_miny = min(p[1] for p in j_stem)
            j_h = max(p[1] for p in j_stem) - j_miny
            top_xs = [p[0] for p in j_stem if p[1] <= j_miny + 0.25 * j_h]
            stem_top_x = sum(top_xs) / len(top_xs)
            dot_x = 0.5 * (min(p[0] for p in j_dot) + max(p[0] for p in j_dot))
            dot_maxy = max(p[1] for p in j_dot)
            self.assertLess(abs(dot_x - stem_top_x), 0.30 * j_h)
            self.assertLess(dot_maxy, j_miny)

    def test_v23_fast_mode_and_doubled_char_spelling_protection(self):
        from unittest.mock import patch
        from backend import ocr_verifier
        from backend.personal_pen import PersonalStrokePen

        pen = object.__new__(PersonalStrokePen)
        pen.is_luhman = True
        pen.device = 'cpu'
        pen.fast_mode = True
        pen.cfg_scale = 1.7
        pen.styles = [None, None, None]
        pen.steps_per_char = 16.5
        pen._resident = True
        pen.stats = {'total': 0, 'r1_pass': 0, 'r2_pass': 0, 'r3_split_pass': 0, 'r4_pass': 0, 'fallback': []}
        pen.pin_to_device = lambda: None
        pen.release_device = lambda: None
        pen._ensure_on_device = lambda: None

        # 1. Step budget bumps for doubled adjacent chars (diisi > dilsi)
        self.assertGreater(PersonalStrokePen._word_step_length('diisi'), PersonalStrokePen._word_step_length('dilsi'))

        # 2. fast_mode must reject a passing prose candidate with neatness < -1.35 and retry;
        #    and for 'diisi', R3 splits at ('di', 'isi') first with wider seam gap and prefers verified stitch over 'disi'.
        sample_log = []
        stitch_gaps = []

        def fake_sample(text, seeds, cfg_scale=None, steps_mult=1.0, cancel=None, progress=None, style_index=None):
            sample_log.append((text, style_index))
            tag = 1.0 if text == 'di' else (2.0 if text == 'isi' else (3.0 if text == 'diisi' else 4.0))
            return [(np.zeros((4, 3), dtype=np.float32) + tag, 1.0, True) for _ in seeds]

        def fake_stitch(left_rows, right_rows, gap=0.55, left_text='', right_text=''):
            stitch_gaps.append((left_text, right_text, gap))
            return np.zeros((4, 3), dtype=np.float32) + 9.0

        def fake_verify(rows_list, target):
            out = []
            for r in rows_list:
                tag = float(r[0, 0])
                if target == 'menjadi':
                    # R1 (style 0) has dotless neatness -2.5; R2 (style 1) is clean!
                    is_clean = len(sample_log) >= 2
                    out.append({
                        'pred': 'menjadi', 'mean_conf': 0.96, 'min_conf': 0.85,
                        'passed': True, 'exact_case': True, 'edit_sim': 1.0, 'nar_sim': 1.0,
                        'neatness': -0.2 if is_clean else -2.5, 'clean_pass': is_clean,
                    })
                elif target == 'diisi' and tag == 3.0:
                    # Raw 'diisi' collapses to 'disi'
                    out.append({
                        'pred': 'disi', 'mean_conf': 0.99, 'min_conf': 0.96,
                        'passed': False, 'exact_case': False, 'edit_sim': 0.80, 'nar_sim': 0.80,
                        'neatness': -0.3, 'clean_pass': False,
                    })
                elif target in ('di', 'isi'):
                    out.append({
                        'pred': target, 'mean_conf': 0.96, 'min_conf': 0.90,
                        'passed': True, 'exact_case': True, 'edit_sim': 1.0, 'nar_sim': 1.0,
                        'neatness': -0.1, 'clean_pass': True,
                    })
                elif target == 'diisi' and tag == 9.0:
                    # Verified stitch reads as 'diisi' with neatness -0.4
                    out.append({
                        'pred': 'diisi', 'mean_conf': 0.92, 'min_conf': 0.80,
                        'passed': False, 'exact_case': False, 'edit_sim': 1.0, 'nar_sim': 0.80,
                        'neatness': -0.4, 'clean_pass': False,
                    })
                else:
                    out.append({
                        'pred': 'bad', 'mean_conf': 0.2, 'min_conf': 0.1,
                        'passed': False, 'exact_case': False, 'edit_sim': 0.0, 'nar_sim': 0.0,
                        'neatness': -0.5, 'clean_pass': False,
                    })
            return out

        class FakeVerifier:
            verify_batch = staticmethod(fake_verify)

        pen._sample_batch = fake_sample
        pen._stitch_subwords = fake_stitch
        with (
            patch.object(ocr_verifier, 'is_available', return_value=True),
            patch.object(ocr_verifier, 'get_verifier', return_value=FakeVerifier),
        ):
            pen._write_luhman('menjadi', 10)
            self.assertEqual(pen.stats['r2_pass'], 1)
            sample_log.clear()
            stitch_gaps.clear()
            out_diisi = pen._write_luhman('diisi', 20)

        self.assertEqual(stitch_gaps[0][:2], ('di', 'isi'))
        self.assertGreaterEqual(stitch_gaps[0][2], 0.78)
        self.assertEqual(float(out_diisi[0, 0]), 9.0)  # verified stitch preferred over raw 'disi'

    def test_v23_systemic_cap_y_dot_count_and_r2_neatness_gate(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from backend import ocr_verifier
        from backend.ocr_verifier import _cap_glyph_y_penalty
        from backend.personal_pen import PersonalStrokePen

        # 1. _cap_glyph_y_penalty: reject 1-stroke r-shaped Y and slash, accept clean 3-stroke print Y
        good_y = [[(0.0, 0.0), (1.8, 3.0)], [(3.6, 0.0), (1.8, 3.0)], [(1.8, 3.0), (1.8, 6.2)]]
        broken_r_y = [[(0.2, 6.2), (0.3, 0.2), (1.0, 2.5), (3.4, 0.4)]]
        slash_y = [[(0.2, 6.2), (1.0, 3.0), (0.3, 0.0)]]
        self.assertEqual(_cap_glyph_y_penalty(good_y), 0.0)
        self.assertGreater(_cap_glyph_y_penalty(broken_r_y), 1.5)
        self.assertGreater(_cap_glyph_y_penalty(slash_y), 1.5)

        # Broken r-shaped Y inside all-caps DYNAMIC must be rejected by stroke_neatness_score
        def _dyn_rows(use_bad_y):
            return [
                [(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (3.0, 1.8), (3.0, 4.2), (0.0, 6.0)],  # D
                *(broken_r_y if use_bad_y else good_y),                                       # Y
                [(0.0, 6.0), (0.0, 0.0), (3.2, 6.0), (3.2, 0.0)],                             # N
                [(0.0, 6.0), (1.6, 0.0), (3.2, 6.0)], [(0.7, 3.6), (2.5, 3.6)],               # A
                [(0.0, 6.0), (0.0, 0.0), (2.0, 3.2), (4.0, 0.0), (4.0, 6.0)],                 # M
                [(0.0, 0.2), (2.4, 0.2)], [(1.2, 0.2), (1.2, 5.8)], [(0.0, 5.8), (2.4, 5.8)], # I
                [(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.4)],                 # C
            ]

        dyn_map = [('D', [[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (3.0, 1.8), (3.0, 4.2), (0.0, 6.0)]]),
                   ('Y', good_y),
                   ('N', [[(0.0, 6.0), (0.0, 0.0), (3.2, 6.0), (3.2, 0.0)]]),
                   ('A', [[(0.0, 6.0), (1.6, 0.0), (3.2, 6.0)], [(0.7, 3.6), (2.5, 3.6)]]),
                   ('M', [[(0.0, 6.0), (0.0, 0.0), (2.0, 3.2), (4.0, 0.0), (4.0, 6.0)]]),
                   ('I', [[(0.0, 0.2), (2.4, 0.2)], [(1.2, 0.2), (1.2, 5.8)], [(0.0, 5.8), (2.4, 5.8)]]),
                   ('C', [[(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.4)]])]
        good_dyn = PersonalStrokePen._stitch_allcaps_letters([(c, _strokes_to_deltas(p)) for c, p in dyn_map], seed=1)
        bad_map = [(c, broken_r_y if c == 'Y' else p) for c, p in dyn_map]
        bad_dyn = PersonalStrokePen._stitch_allcaps_letters([(c, _strokes_to_deltas(p)) for c, p in bad_map], seed=1)
        self.assertGreaterEqual(stroke_neatness_score(good_dyn, 'DYNAMIC'), -0.60)
        self.assertLess(stroke_neatness_score(bad_dyn, 'DYNAMIC'), -1.5)

        # 2. Total i+j dot count & elevated dot band: 1-dot Uji and touching j dot must be rejected
        one_dot_uji = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.2), (3.0, 5.2), (3.2, 0.0)],            # U
            [(5.4, 2.5), (5.4, 7.6), (4.2, 8.2), (4.4, 6.2)],            # j stem (no dot!)
            [(7.0, 2.6), (7.0, 5.2)],                                    # i stem
            [(6.95, 1.0), (7.05, 1.2)],                                  # i dot only
        ])
        touching_dot_uji = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.2), (3.0, 5.2), (3.2, 0.0)],
            [(5.4, 2.5), (5.4, 7.6), (4.2, 8.2), (4.4, 6.2)],
            [(5.35, 2.2), (5.45, 2.4)],                                  # touching/too-low j dot
            [(7.0, 2.6), (7.0, 5.2)],
            [(6.95, 1.0), (7.05, 1.2)],
        ])
        elevated_uji = _strokes_to_deltas([
            [(0.0, 0.0), (0.0, 5.2), (3.0, 5.2), (3.2, 0.0)],
            [(5.4, 2.5), (5.4, 7.6), (4.2, 8.2), (4.4, 6.2)],
            [(5.35, 0.8), (5.45, 1.0)],                                  # elevated j dot (gap = 1.5 ~ 0.56*xh)
            [(7.0, 2.6), (7.0, 5.2)],
            [(6.95, 1.0), (7.05, 1.2)],
        ])
        self.assertLess(stroke_neatness_score(one_dot_uji, 'Uji'), -1.5)
        self.assertLess(stroke_neatness_score(touching_dot_uji, 'Uji'), -1.5)
        self.assertGreaterEqual(stroke_neatness_score(elevated_uji, 'Uji'), -0.85)

        # 3. Builder._neural_aligned lifts too-close j dot into [0.42, 0.68]*xh and never deletes i's dot
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'AlignDotElev')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'text', 'text': 'pengujian'}]})
            b = Builder(store, profile, spec, seed=17)
            b.rng = random.Random(17)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            peng_2dots = _strokes_to_deltas([
                [(0.0, 2.6), (0.0, 7.8)], [(0.0, 2.7), (1.8, 3.8), (0.0, 5.2)],                   # p
                [(2.6, 3.9), (4.0, 3.3), (2.7, 2.6), (2.7, 5.2), (4.1, 5.0)],                     # e
                [(4.9, 5.2), (4.9, 2.6), (6.3, 2.6), (6.3, 5.2)],                                 # n
                [(8.5, 2.6), (7.2, 3.4), (7.4, 5.2), (8.6, 4.0), (8.6, 7.8), (7.3, 8.2)],         # g
                [(9.5, 2.6), (9.5, 5.2), (10.9, 5.2), (10.9, 2.6)],                               # u
                [(12.5, 2.6), (12.5, 7.8), (11.3, 8.2), (11.5, 6.2)],                             # j stem (s_miny=2.6)
                [(12.45, 2.2), (12.55, 2.35)],                                                    # j dot TOO CLOSE (gap=0.25)
                [(13.8, 2.6), (13.8, 5.2)],                                                       # i stem
                [(13.75, 1.0), (13.85, 1.2)],                                                     # i dot (must NOT be dropped!)
                [(14.9, 5.2), (14.9, 2.6), (16.2, 2.6), (16.2, 5.2)],                             # n
            ])
            b._run_pen = lambda content, seed, cb: peng_2dots
            out_p, _, _ = b._neural_aligned('pengujian', 18.0, row_spacing=28.0)
            self.assertEqual(len(out_p), 11)  # p(2)+e+n+g+u+j_stem+j_dot+i_stem+i_dot+n (both dots preserved!)
            j_stem, j_dot = out_p[6], out_p[7]
            e_xh = max(p[1] for p in out_p[2]) - min(p[1] for p in out_p[2])
            gap_after = min(p[1] for p in j_stem) - max(p[1] for p in j_dot)
            self.assertGreaterEqual(gap_after / max(e_xh, 1.0), 0.36)
            self.assertLessEqual(gap_after / max(e_xh, 1.0), 0.72)

        # 4. personal_pen._write_luhman must NOT accept neatness < -1.35 in Round 2/2b and must continue to Round 3
        pen = object.__new__(PersonalStrokePen)
        pen.is_luhman = True
        pen.device = 'cpu'
        pen.fast_mode = True
        pen.cfg_scale = 1.7
        pen.styles = [None, None, None]
        pen.steps_per_char = 16.5
        pen._resident = True
        pen.stats = {'total': 0, 'r1_pass': 0, 'r2_pass': 0, 'r3_split_pass': 0, 'r4_pass': 0, 'fallback': []}
        pen.pin_to_device = lambda: None
        pen.release_device = lambda: None
        pen._ensure_on_device = lambda: None

        def fake_sample2(text, seeds, cfg_scale=None, steps_mult=1.0, cancel=None, progress=None, style_index=None):
            tag = 1.0 if text == 'pengujian' else 2.0
            return [(np.zeros((4, 3), dtype=np.float32) + tag, 1.0, True) for _ in seeds]

        def fake_verify2(rows_list, target):
            out = []
            for r in rows_list:
                tag = float(r[0, 0])
                if tag == 9.0:
                    out.append({
                        'pred': target, 'mean_conf': 0.96, 'min_conf': 0.88,
                        'passed': True, 'exact_case': True, 'edit_sim': 1.0, 'nar_sim': 1.0,
                        'neatness': -0.2, 'clean_pass': True,
                    })
                else:
                    # Raw R1/R2/R2b passes OCR verbatim but has broken dot neatness -3.72!
                    out.append({
                        'pred': target, 'mean_conf': 0.95, 'min_conf': 0.85,
                        'passed': True, 'exact_case': True, 'edit_sim': 1.0, 'nar_sim': 1.0,
                        'neatness': -3.72, 'clean_pass': False,
                    })
            return out

        class FakeVerifier2:
            verify_batch = staticmethod(fake_verify2)

        pen._sample_batch = fake_sample2
        pen._stitch_subwords = lambda l, r, gap=0.55, left_text='', right_text='': np.zeros((4, 3), dtype=np.float32) + 9.0
        with (
            patch.object(ocr_verifier, 'is_available', return_value=True),
            patch.object(ocr_verifier, 'get_verifier', return_value=FakeVerifier2),
        ):
            res_peng = pen._write_luhman('pengujian', 42)
        self.assertEqual(pen.stats['r3_split_pass'], 1)
        self.assertEqual(float(res_peng[0, 0]), 9.0)

    def test_v23_cap_aspect_ratio_and_m_baseline_grounding(self):
        from types import SimpleNamespace
        from backend.ocr_verifier import _cap_glyph_abn_penalty, _cap_glyph_m_penalty, _cap_max_aspect
        from backend.personal_pen import PersonalStrokePen

        # 1. Verifier: reject fat A (1.45), fat M (1.40), floating-left-leg M, fat universal C (1.25); accept clean A (0.85) & M (0.95)
        good_a = [[(0.0, 6.0), (2.55, 0.0), (5.10, 6.0)], [(1.2, 3.6), (3.9, 3.6)]]
        fat_a_145 = [[(0.0, 6.0), (4.35, 0.0), (8.70, 6.0)], [(2.0, 3.6), (6.7, 3.6)]]
        fat_a_130 = [[(0.0, 6.0), (3.90, 0.0), (7.80, 6.0)], [(1.8, 3.6), (6.0, 3.6)]]
        good_m = [[(0.0, 6.0), (0.0, 0.0), (2.85, 3.2), (5.70, 0.0), (5.70, 6.0)]]
        fat_m_140 = [[(0.0, 6.0), (0.0, 0.0), (4.20, 3.2), (8.40, 0.0), (8.40, 6.0)]]
        float_m = [[(0.0, 4.5), (0.0, 0.0), (2.85, 3.0), (5.70, 0.0), (5.70, 6.0)]]
        fat_c = [[(7.5, 0.6), (3.6, 0.0), (0.0, 3.0), (3.6, 6.0), (7.5, 5.4)]]

        self.assertEqual(_cap_max_aspect('M'), 1.16)
        self.assertEqual(_cap_max_aspect('A'), 1.06)
        self.assertEqual(_cap_max_aspect('B'), 0.85)
        self.assertEqual(_cap_max_aspect('C'), 0.98)
        self.assertEqual(_cap_glyph_abn_penalty('A', good_a), 0.0)
        self.assertGreater(_cap_glyph_abn_penalty('A', fat_a_145), 2.5)
        self.assertEqual(_cap_glyph_m_penalty(good_m), 0.0)
        self.assertGreater(_cap_glyph_m_penalty(fat_m_140), 2.0)
        self.assertGreaterEqual(_cap_glyph_m_penalty(float_m), 1.6)
        self.assertLess(stroke_neatness_score(_strokes_to_deltas(fat_a_145), 'A'), -2.0)
        self.assertLess(stroke_neatness_score(_strokes_to_deltas(fat_m_140), 'M'), -2.0)
        self.assertLess(stroke_neatness_score(_strokes_to_deltas(fat_c), 'C'), -2.0)

        # 2. _stitch_allcaps_letters softly caps wide A in SUBARRAY (<= 1.02) and wide M in CLIMBING (<= 1.14)
        base_caps = {
            'S': [[(3.0, 0.8), (1.4, 0.0), (0.2, 1.4), (2.8, 3.8), (1.6, 6.0), (0.0, 5.4)]],
            'U': [[(0.0, 0.0), (0.2, 5.2), (1.6, 6.0), (3.0, 5.2), (3.2, 0.0)]],
            'B': [[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (2.6, 1.2), (0.0, 3.0), (2.8, 4.5), (0.0, 6.0)]],
            'A': fat_a_130,
            'R': [[(0.0, 0.0), (0.0, 6.0)], [(0.0, 0.0), (2.6, 1.4), (0.0, 3.0), (2.8, 6.0)]],
            'Y': [[(0.0, 0.0), (1.6, 3.0)], [(3.2, 0.0), (1.6, 3.0)], [(1.6, 3.0), (1.6, 6.0)]],
            'C': [[(3.2, 0.6), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.4)]],
            'L': [[(0.0, 0.0), (0.0, 6.0), (3.0, 6.0)]],
            'I': [[(0.0, 0.2), (2.4, 0.2)], [(1.2, 0.2), (1.2, 5.8)], [(0.0, 5.8), (2.4, 5.8)]],
            'M': fat_m_140,
            'N': [[(0.0, 6.0), (0.0, 0.0), (3.2, 6.0), (3.2, 0.0)]],
            'G': [[(3.2, 0.8), (1.4, 0.0), (0.0, 3.0), (1.4, 6.0), (3.2, 5.0), (3.2, 3.2), (1.8, 3.2)]],
        }
        stitched_sub = PersonalStrokePen._stitch_allcaps_letters(
            [(c, _strokes_to_deltas(base_caps[c])) for c in 'SUBARRAY'], seed=7
        )
        pos_sub, _, _, _, _, _ = PersonalStrokePen._decode_polylines(stitched_sub)
        # In SUBARRAY: S(1), U(1), B(2), A(2 strokes: idx 4,5), R(2), R(2), A(2 strokes: idx 10,11), Y(3)
        for a_pair in ((pos_sub[4], pos_sub[5]), (pos_sub[10], pos_sub[11])):
            apts = [p for st in a_pair for p in st]
            asp_a = (max(p[0] for p in apts) - min(p[0] for p in apts)) / (max(p[1] for p in apts) - min(p[1] for p in apts))
            self.assertLessEqual(asp_a, 1.02)

        stitched_clm = PersonalStrokePen._stitch_allcaps_letters(
            [(c, _strokes_to_deltas(base_caps[c])) for c in 'CLIMBING'], seed=7
        )
        pos_clm, _, _, _, _, _ = PersonalStrokePen._decode_polylines(stitched_clm)
        # In CLIMBING: C(1), L(1), I(3), M(1 stroke: idx 5)
        mpts = pos_clm[5]
        asp_m = (max(p[0] for p in mpts) - min(p[0] for p in mpts)) / (max(p[1] for p in mpts) - min(p[1] for p in mpts))
        self.assertLessEqual(asp_m, 1.14)

        # 3. Builder._neural_aligned Pass 2e softly caps wide A in SUBARRAY (<= 1.02) and wide M in CLIMBING (<= 1.14)
        def _lay_word(word):
            out_s = []
            ox = 0.0
            for ch in word:
                g = base_caps[ch]
                gmin = min(p[0] for st in g for p in st)
                gmax = max(p[0] for st in g for p in st)
                for st in g:
                    out_s.append([(ox + (px - gmin), py) for px, py in st])
                ox += (gmax - gmin) + 1.8
            return _strokes_to_deltas(out_s)

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'AlignCapAsp')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'text', 'text': 'SUBARRAY'}]})
            b = Builder(store, profile, spec, seed=19)
            b.rng = random.Random(19)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)

            b._run_pen = lambda content, seed, cb: _lay_word('SUBARRAY')
            out_sub, _, _ = b._neural_aligned('SUBARRAY', 18.0, row_spacing=28.0)
            for a_pair in ((out_sub[4], out_sub[5]), (out_sub[10], out_sub[11])):
                apts = [p for st in a_pair for p in st]
                asp_a = (max(p[0] for p in apts) - min(p[0] for p in apts)) / (max(p[1] for p in apts) - min(p[1] for p in apts))
                self.assertLessEqual(asp_a, 1.02)

            b._run_pen = lambda content, seed, cb: _lay_word('CLIMBING')
            out_clm, _, _ = b._neural_aligned('CLIMBING', 18.0, row_spacing=28.0)
            mpts_al = out_clm[5]
            asp_m_al = (max(p[0] for p in mpts_al) - min(p[0] for p in mpts_al)) / (max(p[1] for p in mpts_al) - min(p[1] for p in mpts_al))
            self.assertLessEqual(asp_m_al, 1.14)

    def test_v23_descender_ascender_crossbar_and_hyphen_spacing(self):
        from types import SimpleNamespace

        def _make_justify(y_bot=7.4, f_bar_right=11.1):
            return _strokes_to_deltas([
                [(0.0, 0.8), (2.2, 0.8)], [(1.5, 0.8), (1.5, 6.4), (0.2, 6.4)],              # J (desc)
                [(3.2, 2.4), (3.2, 5.0), (4.6, 5.0), (4.6, 2.4)],                           # u
                [(6.8, 2.5), (5.5, 2.4), (5.5, 3.7), (6.8, 3.7), (6.8, 5.0), (5.5, 5.0)],   # s
                [(7.8, 0.8), (7.8, 5.0)], [(7.2, 2.4), (8.4, 2.4)],                         # t + bar
                [(9.2, 2.4), (9.2, 5.0)], [(9.15, 1.3), (9.25, 1.4)],                       # i + dot
                [(11.0, 0.8), (10.3, 0.8), (10.3, 5.0)], [(9.9, 2.4), (f_bar_right, 2.4)],  # f + bar
                [(12.0, 2.4), (12.8, 5.0), (13.6, 2.4), (12.4, y_bot)],                     # y
            ])

        # 1. Shallow/non-descending y in Justify rejected (< -1.5); full descending y passes (>= -0.80)
        self.assertLess(stroke_neatness_score(_make_justify(y_bot=5.47, f_bar_right=11.1), 'Justify'), -1.5)
        self.assertGreaterEqual(stroke_neatness_score(_make_justify(y_bot=7.4, f_bar_right=11.1), 'Justify'), -0.80)

        # 2. Crossbar bleed across adjacent i stem in Justify rejected (< -1.5)
        bleed_j = _strokes_to_deltas([
            [(0.0, 0.8), (2.2, 0.8)], [(1.5, 0.8), (1.5, 6.4), (0.2, 6.4)],
            [(3.2, 2.4), (3.2, 5.0), (4.6, 5.0), (4.6, 2.4)],
            [(6.8, 2.5), (5.5, 2.4), (5.5, 3.7), (6.8, 3.7), (6.8, 5.0), (5.5, 5.0)],
            [(7.8, 0.8), (7.8, 5.0)], [(7.2, 2.4), (8.4, 2.4)],
            [(9.2, 2.4), (9.2, 5.0)], [(9.15, 1.3), (9.25, 1.4)],
            [(11.0, 0.8), (10.3, 0.8), (10.3, 5.0)], [(8.9, 3.2), (11.1, 3.2)],             # f bar shoots over i!
            [(12.0, 2.4), (12.8, 5.0), (13.6, 2.4), (12.4, 7.4)],
        ])
        self.assertLess(stroke_neatness_score(bleed_j, 'Justify'), -1.5)

        # 3. Shrunk lowercase l in 'total' rejected (< -1.5); tall ascender l passes (>= -0.80)
        def _make_total(l_top=0.2):
            return _strokes_to_deltas([
                [(0.6, 0.8), (0.6, 5.0)], [(0.0, 2.4), (1.2, 2.4)],                         # t
                [(2.0, 2.4), (2.0, 5.0), (3.8, 5.0), (3.8, 2.4), (2.0, 2.4)],               # o
                [(4.9, 0.8), (4.9, 5.0)], [(4.3, 2.4), (5.5, 2.4)],                         # t
                [(7.8, 2.4), (6.3, 2.4), (6.3, 5.0), (7.9, 5.0), (7.9, 2.4)],               # a
                [(9.0, l_top), (9.0, 5.0)],                                                 # l
            ])

        self.assertLess(stroke_neatness_score(_make_total(l_top=2.4), 'total'), -1.5)
        self.assertGreaterEqual(stroke_neatness_score(_make_total(l_top=0.2), 'total'), -0.80)

        # 4. Hyphen spacing metrics and Pass 2e descender preservation in Justify
        _, _, _, gb_h, ga_h = Builder._punct_metrics('-', 18.0)
        self.assertGreaterEqual(gb_h, 2.5)
        self.assertGreaterEqual(ga_h, 2.5)

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            profile = references.new_profile(store, 'JustifyDesc')
            spec = page_spec({'title': 'Test', 'paper': {'style': 'lined', 'spacing': 30}, 'blocks': [{'kind': 'text', 'text': 'Justify'}]})
            b = Builder(store, profile, spec, seed=23)
            b.rng = random.Random(23)
            b.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            # Moderate y descender: 0.22 * xh (0.57 below med_bot=5.0), smaller than 0.12*core_w when J is tall!
            b._run_pen = lambda content, seed, cb: _make_justify(y_bot=5.57, f_bar_right=11.1)
            out_j, _, _ = b._neural_aligned('Justify', 20.0, row_spacing=30.0)
            u_bot = max(p[1] for p in out_j[2])
            u_xh = max(1.0, u_bot - min(p[1] for p in out_j[2]))
            y_bot_out = max(p[1] for p in out_j[-1])
            self.assertGreaterEqual(y_bot_out - u_bot, 0.18 * u_xh)

        # 5. Exact task-528 regressions: short l in 'total'/'tal' and small sunken y in 'Justify'/'tify'
        bad_total_528 = _strokes_to_deltas([
            [(-0.42, 0.37), (0.58, 5.59)], [(-1.46, 3.42), (0.76, 3.42)],              # t
            [(1.30, 3.82), (1.30, 5.58), (2.94, 5.58), (2.94, 3.82), (1.30, 3.82)],    # o (shrunk)
            [(3.95, 0.99), (5.84, 5.75)], [(3.34, 3.21), (5.17, 3.21)],                # t
            [(8.87, 2.79), (6.39, 2.79), (6.39, 5.80), (8.87, 5.80), (8.87, 2.79)],    # a
            [(9.47, 3.01), (9.83, 5.54)],                                              # l (shorter than a!)
        ])
        bad_tal_528 = _strokes_to_deltas([
            [(3.95, 0.99), (5.84, 5.75)], [(3.34, 3.21), (5.17, 3.21)],
            [(8.87, 2.79), (6.39, 2.79), (6.39, 5.80), (8.87, 5.80), (8.87, 2.79)],
            [(9.47, 3.01), (9.83, 5.54)],
        ])
        bad_justify_528 = _strokes_to_deltas([
            [(0.11, 0.37), (4.83, 0.37)], [(3.4, 0.37), (3.4, 7.76), (0.11, 7.0)],     # J
            [(4.90, 2.56), (4.90, 5.16), (7.64, 5.16), (7.64, 2.56)],                  # u
            [(9.15, 2.15), (8.28, 2.15), (8.28, 3.7), (9.15, 3.7), (9.15, 5.19), (8.28, 5.19)],  # s
            [(10.35, 0.66), (11.43, 5.04)], [(9.62, 3.08), (11.15, 3.08)],             # t
            [(12.24, 2.36), (12.34, 5.18)], [(12.34, 1.04), (12.36, 1.10)],            # i
            [(14.16, 1.92), (13.30, 1.92), (13.30, 4.99)], [(12.72, 3.96), (14.06, 3.96)],  # f
            [(14.56, 3.82), (15.2, 5.1), (15.95, 3.82), (14.9, 6.64)],                 # y (tiny/sunken!)
        ])
        bad_tify_528 = _strokes_to_deltas([
            [(10.35, 0.66), (11.43, 5.04)], [(9.62, 3.08), (11.15, 3.08)],
            [(12.24, 2.36), (12.34, 5.18)], [(12.34, 1.04), (12.36, 1.10)],
            [(14.16, 1.92), (13.30, 1.92), (13.30, 4.99)], [(12.72, 3.96), (14.06, 3.96)],
            [(14.56, 3.82), (15.2, 5.1), (15.95, 3.82), (14.9, 6.64)],
        ])
        self.assertLess(stroke_neatness_score(bad_total_528, 'total'), -1.5)
        self.assertLess(stroke_neatness_score(bad_tal_528, 'tal'), -1.5)
        self.assertLess(stroke_neatness_score(bad_justify_528, 'Justify'), -1.5)
        self.assertLess(stroke_neatness_score(bad_tify_528, 'tify'), -1.5)


if __name__ == '__main__':
    unittest.main()
