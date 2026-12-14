"""Unit tests for PARSeq OCR matching, subword stitching, and descender-aware alignment."""
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend import references
from backend.generation import Builder
from backend.ocr_verifier import match_target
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
        ]
        for pred, target, mc, minc in rejected:
            passed, _, _ = match_target(pred, target, mc, minc)
            self.assertFalse(passed, f'Expected rejection for {pred!r} vs {target!r}')

    def test_match_target_accepts_exact_and_ambiguous_case_pairs(self):
        accepted = [
            ('1', '1', 0.50, 0.50, True),
            ('MFA', 'MFA', 0.80, 0.46, True),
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


if __name__ == '__main__':
    unittest.main()
