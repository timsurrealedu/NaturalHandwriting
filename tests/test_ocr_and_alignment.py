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


if __name__ == '__main__':
    unittest.main()
