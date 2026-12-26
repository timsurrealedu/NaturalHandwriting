import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path

from backend import composer, references
from backend.generation import Builder, regenerate_block
from backend.layout import analyze_block, extract_item_number, plan_bands, wrap_words_for_width
from backend.references import DEFAULT_LAYOUT_STYLE, DEFAULT_STYLE
from backend.schema import DEFAULT_PAPER, InvalidInput, page_spec
from backend.storage import Store

ROOT = Path(__file__).resolve().parent
FIXTURE = json.loads((ROOT / 'fixtures' / 'reference.json').read_text())


def _sym_profile(store):
    profile = references.new_profile(store, 'Layout pen')
    pts = [{'x': 10, 'y': 10, 'p': .5, 't': 0}, {'x': 40, 'y': 45, 'p': .6, 't': 25}]
    return references.add_reference(store, profile['id'], {**FIXTURE, 'kind': 'symbol', 'label': '∫', 'strokes': [pts]})


class LayoutSchemaTests(unittest.TestCase):
    def test_layout_validation_aliases_and_id_preservation(self):
        legacy = page_spec({'blocks': [{'kind': 'text', 'text': 'Hello'}]})
        self.assertEqual(legacy['layout'], 'auto')
        self.assertNotIn('layout', legacy['blocks'][0])

        # Exact deterministic IDs preserved when layout is omitted
        legacy_again = page_spec({'blocks': [{'kind': 'text', 'text': 'Hello'}]})
        self.assertEqual(legacy['blocks'][0]['id'], legacy_again['blocks'][0]['id'])

        with self.assertRaises(InvalidInput):
            page_spec({'layout': 'invalid', 'blocks': [{'kind': 'text', 'text': 'x'}]})
        with self.assertRaises(InvalidInput):
            page_spec({'blocks': [{'kind': 'text', 'text': 'x', 'layout': {'span': 'quarter'}}]})

        aliased = page_spec({
            'layout': 'compact',
            'blocks': [{
                'kind': 'plot',
                'expression': 'x^2',
                'xMin': -3,
                'xMax': 3,
                'yMin': 0,
                'yMax': 9,
                'layout': {'role': 'figure', 'span': 'half', 'align': 'center', 'group': 'g1'},
            }],
        })
        b = aliased['blocks'][0]
        self.assertEqual((b['xmin'], b['xmax'], b['ymin'], b['ymax']), (-3, 3, 0, 9))
        self.assertEqual(b['layout'], {'role': 'figure', 'span': 'half', 'align': 'center', 'group': 'g1'})


class SpatialPlannerTests(unittest.TestCase):
    def test_context_classification(self):
        given = {'kind': 'text', 'text': 'V = 12 V\nR = 100 ohm\nI = 0.5 A'}
        calc = {'kind': 'text', 'text': '1) I = V / R\n2) I = 12 / 100 = 0.12 A'}
        prose = {'kind': 'text', 'text': 'Authentication confirms who you are, while authorization determines how much access you will be given in the system.'}
        small_tbl = {'kind': 'table', 'headers': ['Part', 'Val'], 'rows': [['R1', '100'], ['R2', '200']]}
        tall_tbl = {'kind': 'table', 'headers': ['A', 'B'], 'rows': [[str(i), str(i * 2)] for i in range(10)]}

        self.assertEqual(analyze_block(0, given, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).role, 'given')
        self.assertEqual(analyze_block(1, calc, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).role, 'calculation')
        self.assertEqual(analyze_block(2, prose, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).role, 'prose')
        self.assertEqual(analyze_block(3, small_tbl, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).role, 'summary')
        self.assertFalse(analyze_block(3, small_tbl, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).multipage_table)
        self.assertTrue(analyze_block(4, tall_tbl, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).multipage_table)

    def test_visual_context_pairing_and_no_overlap(self):
        spec = page_spec({
            'layout': 'auto',
            'blocks': [
                {'kind': 'diagram', 'elements': [
                    {'shape': 'rectangle', 'x': 0, 'y': 0, 'width': 120, 'height': 60},
                    {'shape': 'arrow', 'x': 120, 'y': 30, 'width': 70, 'height': 0},
                ]},
                {'kind': 'math', 'latex': 'V = I R', 'tokens': [{'text': 'V', 'x': 0, 'y': 0, 'width': 120, 'height': 24}], 'width': 120, 'height': 24},
                {'kind': 'text', 'text': 'I = 12 / 6 = 2 A'},
            ],
        })
        bands = plan_bands(spec, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertEqual(len(bands), 1)
        self.assertEqual(len(bands[0].columns), 2)
        c0, c1 = bands[0].columns
        self.assertEqual(c0.block_indices, [0])
        self.assertEqual(c1.block_indices, [1, 2])
        self.assertLessEqual(c0.x + c0.width, c1.x)
        self.assertGreaterEqual(c0.x, 52.0)
        self.assertLessEqual(c1.x + c1.width, 742.0)

    def test_compact_table_and_plot_pair_side_by_side(self):
        spec = page_spec({
            'layout': 'auto',
            'blocks': [
                {'kind': 'table', 'headers': ['x', 'y'], 'rows': [['0', '0'], ['1', '1'], ['2', '4']]},
                {'kind': 'plot', 'expression': 'x^2', 'xmin': 0, 'xmax': 3},
            ],
        })
        bands = plan_bands(spec, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertEqual(len(bands), 1)
        self.assertEqual(len(bands[0].columns), 2)
        c0, c1 = bands[0].columns
        self.assertLessEqual(c0.x + c0.width, c1.x)

    def test_calculation_columns_and_plain_text_preservation(self):
        # 2-col in auto, 3-col in compact
        calc_blocks = [{'kind': 'text', 'text': f'x{i} = {i} * 2 = {i * 2}'} for i in range(1, 7)]
        auto_bands = plan_bands(page_spec({'layout': 'auto', 'blocks': calc_blocks}), DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        compact_bands = plan_bands(page_spec({'layout': 'compact', 'blocks': calc_blocks}), DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertEqual(len(auto_bands), 1)
        self.assertEqual(len(auto_bands[0].columns), 2)
        self.assertEqual(len(compact_bands), 1)
        self.assertEqual(len(compact_bands[0].columns), 3)

        # Plain text without math cues stays single-column
        plain = page_spec({'paper': {'style': 'lined'}, 'blocks': [{'kind': 'text', 'text': 'First note'}, {'kind': 'text', 'text': 'Second note'}]})
        plain_bands = plan_bands(plain, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertEqual(len(plain_bands), 2)
        self.assertTrue(all(len(b.columns) == 1 for b in plain_bands))

    def test_explicit_group_span_break_and_flow(self):
        spec = page_spec({
            'layout': 'auto',
            'blocks': [
                {'kind': 'text', 'text': 'Left note', 'layout': {'group': 'pair1'}},
                {'kind': 'text', 'text': 'Right note', 'layout': {'group': 'pair1'}},
                {'kind': 'text', 'text': 'Forced new row', 'layout': {'group': 'pair1', 'breakBefore': True}},
            ],
        })
        bands = plan_bands(spec, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertEqual(len(bands), 2)
        self.assertEqual(len(bands[0].columns), 2)
        self.assertEqual(bands[1].columns[0].block_indices, [2])

        flow_spec = page_spec({
            'layout': 'flow',
            'blocks': [
                {'kind': 'plot', 'expression': 'sin(x)', 'xmin': -3, 'xmax': 3},
                {'kind': 'plot', 'expression': 'cos(x)', 'xmin': -3, 'xmax': 3},
            ],
        })
        flow_bands = plan_bands(flow_spec, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertEqual(len(flow_bands), 2)
        self.assertEqual(flow_bands[0].columns[0].width, 690.0)


class MultiColumnRegenerationTests(unittest.TestCase):
    def test_regenerate_block_inside_multicolumn_band_preserves_siblings(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = _sym_profile(store)
            spec = page_spec({
                'layout': 'auto',
                'blocks': [
                    {'kind': 'plot', 'expression': 'sin(x)', 'xmin': -3, 'xmax': 3, 'labels': False},
                    {'kind': 'plot', 'expression': 'cos(x)', 'xmin': -3, 'xmax': 3, 'labels': False},
                ],
            })
            pages, mapping, warnings = Builder(store, profile, spec, 10).build()
            self.assertEqual(len(pages), 1)
            self.assertGreater(mapping[1]['layoutStart']['x'], mapping[0]['layoutStart']['x'])

            prev = {
                'id': '00000000-0000-4000-8000-000000000001',
                'pages': pages,
                'spec': spec,
                'blocks': mapping,
                'generation': {
                    'seed': 10,
                    'blockSeeds': {m['id']: 10 for m in mapping},
                    'warnings': warnings,
                },
            }
            new_pages, new_blocks, _, _ = regenerate_block(
                store, profile, prev, spec, mapping[1]['id'], 77, lambda: False, lambda *a: None
            )
            kept_ids = set(mapping[0]['strokeIds'])
            orig_left = [s for s in pages[0]['strokes'] if s['id'] in kept_ids]
            new_left = [s for s in new_pages[0]['strokes'] if s['id'] in kept_ids]
            self.assertEqual(orig_left, new_left)
            self.assertEqual(new_blocks[1]['layoutStart']['x'], mapping[1]['layoutStart']['x'])

            # All strokes on page stay inside [0, 794] x [0, 1123]
            for s in new_pages[0]['strokes']:
                for pt in s['points']:
                    self.assertTrue(0.0 <= pt['x'] <= 794.0 and 0.0 <= pt['y'] <= 1123.0)

    def test_wrap_words_never_splits_long_words_and_table_keeps_cells_intact(self):
        lines = wrap_words_for_width('Confidentiality Integrity Availability', 95.0, 14.0)
        self.assertEqual(lines, ['Confidentiality', 'Integrity', 'Availability'])

        # Security table alongside a plot must keep enough width/wrapping that no word breaks mid-word
        spec = page_spec({
            'layout': 'auto',
            'blocks': [
                {'kind': 'plot', 'expression': 'sin(x)', 'xmin': -6.28, 'xmax': 6.28, 'ymin': -1.2, 'ymax': 1.2, 'labels': True},
                {'kind': 'table', 'headers': ['Threat', 'Impact', 'Mitigation'], 'rows': [
                    ['Exposure', 'Confidentiality', 'Access Control'],
                    ['Masquerade', 'Integrity', 'MFA and Hashing'],
                    ['Obstruction', 'Availability', 'Rate Limiting'],
                ]},
            ],
        })
        bands = plan_bands(spec, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        tbl_prof = analyze_block(1, spec['blocks'][1], DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertGreaterEqual(tbl_prof.min_w, 240.0)
        self.assertTrue(len(bands) >= 1)

    def test_composer_schema_exposes_spatial_layout(self):
        self.assertIn('layout', composer.FORMAT['properties'])
        self.assertIn('layout', composer.FORMAT['properties']['blocks']['items']['properties'])
        self.assertIn('layout.group', composer.SYSTEM)

    def test_caption_lead_in_sets_keep_with_next_and_math_wrap_keeps_inline_latex_intact(self):
        lines = wrap_words_for_width('Compute $x^2 + 1$ for all values', 110.0, 14.0)
        self.assertTrue(any('$x^2 + 1$' in ln for ln in lines))
        spec = page_spec({
            'layout': 'flow',
            'blocks': [
                {'kind': 'text', 'text': 'Example 1:'},
                {'kind': 'math', 'latex': r'\frac{1}{2} + x'},
            ],
        })
        bands = plan_bands(spec, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE)
        self.assertTrue(bands[0].keep_with_next)

    def test_extended_shapes_multicurve_plot_and_math_table_render_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = {
                'id': store.new_id(), 'name': 'Shapes', 'revision': 1, 'references': [],
                'motionSource': 'inferred', 'style': DEFAULT_STYLE, 'symbols': {},
            }
            spec = page_spec({
                'layout': 'compact',
                'blocks': [
                    {
                        'kind': 'diagram',
                        'elements': [
                            {'shape': 'square', 'x': 10, 'y': 10, 'width': 60, 'height': 60, 'fill': 'hatch', 'label': 'S'},
                            {'shape': 'right_triangle', 'x': 90, 'y': 10, 'width': 70, 'height': 60, 'label': 'ABC'},
                            {'shape': 'cube', 'x': 180, 'y': 10, 'width': 60, 'height': 60},
                            {'shape': 'cylinder', 'x': 260, 'y': 10, 'width': 50, 'height': 70},
                            {'shape': 'number_line', 'x': 10, 'y': 100, 'width': 260, 'height': 40, 'min': -2, 'max': 2},
                        ],
                    },
                    {
                        'kind': 'plot',
                        'expression': '',
                        'expressions': [
                            {'expression': 'sin(x)', 'label': 'sin'},
                            {'expression': 'cos(x)', 'label': 'cos', 'style': 'dashed'},
                        ],
                        'xmin': -3.14, 'xmax': 3.14, 'ymin': -1.2, 'ymax': 1.2,
                        'grid': True, 'arrows': True, 'labels': True,
                        'xLabel': 't', 'yLabel': 'f(t)',
                        'shade': [{'xmin': 0.0, 'xmax': 1.5, 'exprIndex': 0}],
                    },
                    {
                        'kind': 'table',
                        'headers': ['Item', 'Value'],
                        'rows': [['Area', '12.5'], ['Radius', '2.0']],
                        'footer': ['Total', '14.5'],
                        'columnAlign': ['left', 'center'],
                    },
                ],
            })
            fake_pen = lambda _s, content, _seed, _cb: np.array([[0.0, 0.0, 1.0]] + [[2.0, -3.0, 0.0], [2.0, 3.0, 0.0], [1.5, 0.0, 1.0]] * max(1, len(content)), dtype=np.float32)
            with patch.object(Builder, '_run_pen', fake_pen):
                pages, _, _ = Builder(store, profile, spec, seed=11).build()
            self.assertGreater(len(pages[0]['strokes']), 20)

    def test_item_number_extraction_and_prose_lead_in_role(self):
        self.assertEqual(extract_item_number('1. Climbing Stairs'), '1')
        self.assertEqual(extract_item_number('2) House Robber'), '2')
        self.assertEqual(extract_item_number('Problem 3: Knapsack'), '3')
        self.assertEqual(extract_item_number('Soal 4 - Graf'), '4')
        self.assertEqual(extract_item_number('#5. Tree'), '5')
        self.assertEqual(extract_item_number('1a. Grammar'), '1')
        self.assertIsNone(extract_item_number('Step 1 (Structure): Reaching step i'))
        self.assertIsNone(extract_item_number('Langkah 2: Hitung nilai'))
        self.assertIsNone(extract_item_number('Session 15: DP Intro & Kadane'))
        self.assertIsNone(extract_item_number('Example 1: Base case'))
        self.assertIsNone(extract_item_number('a) subitem'))
        self.assertIsNone(extract_item_number('3.14 is pi'))

        step_note = {'kind': 'text', 'text': 'Step 1: Base case'}
        note_lbl = {'kind': 'text', 'text': 'Note: check bounds'}
        self.assertEqual(analyze_block(0, step_note, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).role, 'prose')
        self.assertEqual(analyze_block(1, note_lbl, DEFAULT_PAPER, DEFAULT_STYLE, DEFAULT_LAYOUT_STYLE).role, 'prose')

    def test_vertical_gap_discipline_same_number_and_max_one_line_between_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = {
                'id': store.new_id(), 'name': 'GapPen', 'revision': 1, 'references': [],
                'motionSource': 'inferred', 'style': {**DEFAULT_STYLE, 'height': 18.0}, 'symbols': {},
            }
            spec = page_spec({
                'paper': {'style': 'lined', 'spacing': 24},
                'layout': 'auto',
                'blocks': [
                    {'kind': 'heading', 'text': 'Session 15: DP Intro & Kadane'},
                    {'kind': 'heading', 'text': '1. Climbing Stairs'},
                    {'kind': 'text', 'text': 'Step 1 (Structure): Base case'},
                    {'kind': 'text', 'text': 'Step 2 (Recurrence): Combine choices'},
                    {'kind': 'math', 'latex': 'f(n) = f(n-1) + f(n-2)'},
                    {'kind': 'text', 'text': 'Step 3: Return f(n)'},
                    {'kind': 'heading', 'text': '2. House Robber'},
                    {'kind': 'text', 'text': 'Step 1: Choose rob or skip'},
                ],
            })
            fake_pen = lambda _s, content, _seed, _cb: np.array(
                [[0.0, 0.0, 1.0]] + [[2.0, -3.0, 0.0], [2.0, 3.0, 0.0], [1.5, 0.0, 1.0]] * max(1, len(content)),
                dtype=np.float32,
            )
            with patch.object(Builder, '_run_pen', fake_pen):
                _, mapping, _ = Builder(store, profile, spec, seed=12).build()

            # Heading 1 -> Step 1: 0 blank lines (24px step)
            self.assertEqual(mapping[2]['layoutStart']['y'] - mapping[1]['layoutStart']['y'], 24.0)
            # Step 1 -> Step 2: 0 blank lines (24px step)
            self.assertEqual(mapping[3]['layoutStart']['y'] - mapping[2]['layoutStart']['y'], 24.0)
            # End of #1 (Step 3, single line at y_s -> ends at y_s + 24) -> #2 heading: max 1 blank line (24px gap, 48px baseline delta)
            delta_1_to_2 = mapping[6]['layoutStart']['y'] - mapping[5]['layoutStart']['y']
            self.assertEqual(delta_1_to_2, 48.0)
            # Heading 2 -> Step 1: 0 blank lines (24px step)
            self.assertEqual(mapping[7]['layoutStart']['y'] - mapping[6]['layoutStart']['y'], 24.0)

            # Compact and flow modes also cap inter-number gap at 1 blank line (48px baseline delta)
            for mode in ('compact', 'flow'):
                mode_spec = page_spec({**spec, 'layout': mode})
                with patch.object(Builder, '_run_pen', fake_pen):
                    _, mmap, _ = Builder(store, profile, mode_spec, seed=12).build()
                self.assertEqual(mmap[6]['layoutStart']['y'] - mmap[5]['layoutStart']['y'], 48.0)

            # Multiple blank lines inside a single text block collapse to 0 (same number) or <=1 (new number)
            inner_spec = page_spec({
                'paper': {'style': 'lined', 'spacing': 24},
                'blocks': [{'kind': 'text', 'text': '1. First\n\n\n\nSame item\n\n\n\n2. Second'}],
            })
            captured_ys = []
            real_wr = Builder.write_run
            def spy_wr(bself, content, x, y, *args, **kwargs):
                captured_ys.append((content, kwargs.get('baseline_y', y)))
                return real_wr(bself, content, x, y, *args, **kwargs)
            with patch.object(Builder, '_run_pen', fake_pen), patch.object(Builder, 'write_run', spy_wr):
                Builder(store, profile, inner_spec, seed=13).build()
            self.assertEqual(len(captured_ys), 3)
            self.assertEqual(captured_ys[1][1] - captured_ys[0][1], 24.0)
            self.assertEqual(captured_ys[2][1] - captured_ys[1][1], 48.0)

    def test_lined_paper_fills_all_rules_down_to_1082_before_page_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = {
                'id': store.new_id(), 'name': 'FullPagePen', 'revision': 1, 'references': [],
                'motionSource': 'inferred', 'style': {**DEFAULT_STYLE, 'height': 18.0}, 'symbols': {},
            }
            fake_pen = lambda _s, content, _seed, _cb: np.array(
                [[0.0, 0.0, 1.0]] + [[2.0, -3.0, 0.0], [2.0, 3.0, 0.0], [1.5, 0.0, 1.0]] * max(1, len(content)),
                dtype=np.float32,
            )
            # 28px spacing: y=74 + 36*28 = 1082 -> exactly 37 lines fit on Page 1.
            text_37 = '\n'.join(f'line {i}' for i in range(1, 38))
            spec_37 = page_spec({'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'text', 'text': text_37}]})
            with patch.object(Builder, '_run_pen', fake_pen):
                pages_37, _, _ = Builder(store, profile, spec_37, seed=21).build()
            self.assertEqual(len(pages_37), 1)

            text_38 = '\n'.join(f'line {i}' for i in range(1, 39))
            spec_38 = page_spec({'paper': {'style': 'lined', 'spacing': 28}, 'blocks': [{'kind': 'text', 'text': text_38}]})
            with patch.object(Builder, '_run_pen', fake_pen):
                pages_38, _, _ = Builder(store, profile, spec_38, seed=21).build()
            self.assertEqual(len(pages_38), 2)

    def test_full_line_measured_wrapping_and_divided_page_columns(self):
        from types import SimpleNamespace

        sentence = 'Step 1 (Structure): Reaching step i happens either by taking 1 step from i-1, or 2 steps from i-2.'
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = {
                'id': store.new_id(), 'name': 'WrapPen', 'revision': 1, 'references': [],
                'motionSource': 'inferred', 'style': {**DEFAULT_STYLE, 'height': 18.0}, 'symbols': {},
            }
            spec = page_spec({
                'paper': {'style': 'lined', 'spacing': 24},
                'blocks': [{'kind': 'text', 'text': sentence}],
            })
            builder = Builder(store, profile, spec, seed=5)
            builder.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)

            def _fake_word(content, seed, cb):
                # Deterministic ~0.43 * height advance per char matching real _neural_aligned proportions
                pts = []
                cx = 0.0
                for _ in content:
                    pts.append([(cx, 2.0), (cx, 5.2), (cx + 1.4, 5.2)])
                    cx += 2.0
                out = []
                px, py = 0.0, 0.0
                for st in pts:
                    for i, (nx, ny) in enumerate(st):
                        out.append([nx - px, -(ny - py), 1.0 if i == 0 else 0.0])
                        px, py = nx, ny
                return np.array(out, dtype=np.float32)

            builder._run_pen = _fake_word
            pages, _, _ = builder.build()
            # Group strokes by their baseline max(y)
            row_ys = sorted({round(max(p['y'] for p in s['points']), 0) for s in pages[0]['strokes']})
            distinct_lines = []
            for ry in row_ys:
                if not distinct_lines or ry - distinct_lines[-1] > 14:
                    distinct_lines.append(ry)
            # With measured-width packing (including '(' ')' ':' symbols), the entire sentence fits on 1 line!
            self.assertEqual(len(distinct_lines), 1)
            line1_max_x = max(
                p['x'] for s in pages[0]['strokes'] for p in s['points']
                if abs(max(pt['y'] for pt in s['points']) - distinct_lines[0]) < 14
            )
            self.assertGreaterEqual(line1_max_x, 52.0 + 0.85 * 690.0)

            # A longer sentence wraps strictly near the right margin (>= 88% of 690px)
            long_sentence = sentence + ' Therefore the total number of distinct ways equals the sum of both previous values.'
            long_spec = page_spec({'paper': {'style': 'lined', 'spacing': 24}, 'blocks': [{'kind': 'text', 'text': long_sentence}]})
            blong = Builder(store, profile, long_spec, seed=5)
            blong.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            blong._run_pen = _fake_word
            lpages, _, _ = blong.build()
            lrows = sorted({round(max(p['y'] for p in s['points']), 0) for s in lpages[0]['strokes']})
            llines = []
            for ry in lrows:
                if not llines or ry - llines[-1] > 14:
                    llines.append(ry)
            self.assertGreaterEqual(len(llines), 2)
            long_line1_max_x = max(
                p['x'] for s in lpages[0]['strokes'] for p in s['points']
                if abs(max(pt['y'] for pt in s['points']) - llines[0]) < 14
            )
            self.assertGreaterEqual(long_line1_max_x, 52.0 + 0.88 * 690.0)

            # Divided 2-column page (left & right group) still wraps inside each column with zero overlap
            div_spec = page_spec({
                'paper': {'style': 'lined', 'spacing': 24},
                'blocks': [
                    {'kind': 'text', 'text': 'Left column text wraps cleanly inside the left half of the page.', 'layout': {'group': 'split'}},
                    {'kind': 'text', 'text': 'Right column text wraps cleanly inside the right half of the page.', 'layout': {'group': 'split'}},
                ],
            })
            b2 = Builder(store, profile, div_spec, seed=6)
            b2.personal_pen = SimpleNamespace(is_luhman=True, unit_height=8.64)
            b2._run_pen = _fake_word
            dpages, dmap, _ = b2.build()
            self.assertLessEqual(dmap[0]['layoutStart']['x'] + dmap[0]['layoutStart']['width'], dmap[1]['layoutStart']['x'])
            left_ids = set(dmap[0]['strokeIds'])
            right_ids = set(dmap[1]['strokeIds'])
            left_max_x = max(p['x'] for s in dpages[0]['strokes'] if s['id'] in left_ids for p in s['points'])
            right_min_x = min(p['x'] for s in dpages[0]['strokes'] if s['id'] in right_ids for p in s['points'])
            self.assertLess(left_max_x, right_min_x)

    def test_math_aware_tokens_preserve_glued_prefix_and_pseudocode_indent(self):
        from backend.layout import _split_math_aware_tokens, normalize_pseudocode_indentation

        self.assertEqual(_split_math_aware_tokens('elemen ke-$i$ adalah'), ['elemen', 'ke-$i$', 'adalah'])
        self.assertEqual(_split_math_aware_tokens('($x$) dan $O(1)$,'), ['($x$)', 'dan', '$O(1)$,'])

        clrs = [
            'CLIMBING-STAIRS(n)',
            '1 if n = 1 return 1',
            '2 let dp[1 to n] be a new array',
            '3 dp[1] = 1, dp[2] = 2',
            '4 for i = 3 to n',
            '5 dp[i] = dp[i-1] + dp[i-2]',
            '6 return dp[n]',
        ]
        indented = normalize_pseudocode_indentation(clrs)
        self.assertEqual(indented[1], '1 if n = 1 return 1')
        self.assertEqual(indented[2], '2 let dp[1 to n] be a new array')
        self.assertEqual(indented[4], '4 for i = 3 to n')
        self.assertEqual(indented[5], '5     dp[i] = dp[i-1] + dp[i-2]')
        self.assertEqual(indented[6], '6 return dp[n]')

        # Explicit indentation is preserved untouched
        explicit = ['1 for i = 1 to n', '2   x = x + 1', '3 return x']
        self.assertEqual(normalize_pseudocode_indentation(explicit), explicit)

        # Prose numbered list is untouched
        prose = ['1. Jelaskan konsep dasar', '2. Sebutkan contoh nyata', '3. Bandingkan kedua metode']
        self.assertEqual(normalize_pseudocode_indentation(prose), prose)

    def test_table_single_header_rule_and_organic_non_straight_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = {
                'id': store.new_id(), 'name': 'Tbl', 'revision': 1, 'references': [],
                'motionSource': 'inferred', 'style': {**DEFAULT_STYLE, 'variation': 0.8}, 'symbols': {},
            }
            spec = page_spec({
                'blocks': [{
                    'kind': 'table',
                    'headers': ['i', 'A[i]', 'best'],
                    'rows': [['1', '-1', '-1'], ['2', '3', '3']],
                    'borders': 'open',
                }],
            })
            fake_pen = lambda _s, content, _seed, _cb: np.array(
                [[0.0, 0.0, 1.0]] + [[2.0, -3.0, 0.0], [2.0, 3.0, 0.0], [1.5, 0.0, 1.0]] * max(1, len(content)),
                dtype=np.float32,
            )
            with patch.object(Builder, '_run_pen', fake_pen):
                pages, _, _ = Builder(store, profile, spec, seed=13).build()
            strokes = pages[0]['strokes']
            h_rules = []
            v_rules = []
            for s in strokes:
                xs = [p['x'] for p in s['points']]
                ys = [p['y'] for p in s['points']]
                span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
                if span_x > 120.0 and span_y < 15.0:
                    h_rules.append(s)
                elif span_y > 60.0 and span_x < 15.0:
                    v_rules.append(s)
            # Single header horizontal rule (not doubled)
            self.assertEqual(len(h_rules), 1)
            self.assertEqual(len(v_rules), 2)
            # Lines must have organic non-zero perpendicular wobble (not strictly straight)
            h_ys = [p['y'] for p in h_rules[0]['points']]
            self.assertGreater(max(h_ys) - min(h_ys), 0.3)
            for vs in v_rules:
                v_xs = [p['x'] for p in vs['points']]
                self.assertGreater(max(v_xs) - min(v_xs), 0.3)


if __name__ == '__main__':
    unittest.main()
