import json
import tempfile
import unittest
from pathlib import Path

from backend import composer, references
from backend.generation import Builder, regenerate_block
from backend.layout import analyze_block, plan_bands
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

    def test_composer_schema_exposes_spatial_layout(self):
        self.assertIn('layout', composer.FORMAT['properties'])
        self.assertIn('layout', composer.FORMAT['properties']['blocks']['items']['properties'])
        self.assertIn('layout.group', composer.SYSTEM)


if __name__ == '__main__':
    unittest.main()
