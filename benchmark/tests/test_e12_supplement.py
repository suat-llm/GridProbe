"""Fixture-only E12 supplemental counts; no experiment/model execution."""
import copy
import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONDITIONS = [f'img_{skin}_{grid}{ruler}' for skin in ('flat', 'warehouse')
              for grid in ('line', 'noline') for ruler in ('', '_ruler')] + ['text', 'text_ruler']


class Supplement(unittest.TestCase):
    def setUp(self):
        try:
            self.module = importlib.import_module('runtime.e12_supplement')
        except ModuleNotFoundError:
            self.fail('pure E12 supplement has not been implemented')
        self.public, self.index = [], {}
        for board, k, quadrant in (('a', 1, 'TL'), ('b', 2, 'TR')):
            for condition in CONDITIONS:
                sid = board + '-' + condition
                self.public.append(dict(sample_id=sid, base_case_id=board + '-case', task='E12',
                    condition=dict(name=condition, modality='image' if condition.startswith('img_') else 'text')))
                self.index[sid] = dict(sample_id=sid, base_case_id=board + '-case', board_id=board,
                    n=6, m=6, k=k, quadrant=quadrant, category='floor', query_quadrant='BR', d0=3)

    def row(self, condition='img_flat_line', board='a', pred=(3, 3), obj=1, **changes):
        sid = board + '-' + condition
        reference = self.index[sid]
        pos = int(pred == (3, 3))
        row = dict(reference, condition=condition, object=obj, position=pos, joint=obj * pos,
            pred_position=list(pred) if pred is not None else None,
            pred_object='floor' if obj else 'box', truth=dict(object='floor', position=[3, 3]),
            invalid=pred is None, truncated=False, parse_error=None, repeat=0,
            response_status='COMPLETED')
        row.update(changes)
        return row

    def summarize(self, rows, effects=None):
        return self.module.summarize_e12(rows, self.public, self.index, effects or {})

    def test_thirteen_groups_include_absent_conditions(self):
        summary, tables = self.summarize([self.row(), self.row('text')])
        self.assertEqual(len(summary['groups']), 13)
        by = {g['group']: g for g in summary['groups']}
        self.assertEqual((by['IMAGE_ALL']['expected'], by['TEXT_ALL']['expected'], by['ALL']['expected']), (16, 4, 20))
        self.assertEqual((by['IMAGE_ALL']['observed'], by['TEXT_ALL']['observed'], by['ALL']['observed']), (1, 1, 2))
        self.assertEqual(by['text_ruler']['observed'], 0)
        self.assertIsNone(by['text_ruler']['distance_one_share_all_errors']['value'])
        self.assertEqual(tables['e12_error_breakdown.csv'], summary['groups'])

    def test_one_cell_denominators_include_invalid_truncated_and_refusal_once(self):
        rows = [self.row(pred=(2, 3)), self.row('img_flat_noline', pred=None, obj=0),
                self.row('text', pred=None, obj=0, truncated=True, parse_error='TRUNCATED'),
                self.row('text_ruler', pred=None, obj=0, response_status='REFUSAL')]
        summary, _ = self.summarize(rows)
        g = next(g for g in summary['groups'] if g['group'] == 'ALL')
        self.assertEqual((g['coordinate_errors_total'], g['valid_coordinate_errors'], g['distance_one']), (4, 1, 1))
        self.assertEqual(g['distance_one_share_all_errors'], dict(numerator=1, denominator=4, value=.25))
        self.assertEqual(g['distance_one_share_valid_errors'], dict(numerator=1, denominator=1, value=1.))
        self.assertEqual((g['invalid_coordinate_answers'], g['truncated'], g['refusal']), (3, 1, 1))

    def test_signed_errors_and_diagonal_distance(self):
        rows = [self.row(condition, pred=p) for condition, p in zip(CONDITIONS, ((2, 3), (4, 3), (3, 2), (3, 4), (4, 4), (5, 3)))]
        summary, _ = self.summarize(rows)
        g = next(g for g in summary['groups'] if g['group'] == 'ALL')
        self.assertEqual(g['distance_one'], 4)
        self.assertEqual(g['manhattan_histogram'], {'1': 4, '2': 2})
        self.assertEqual((g['row_only'], g['column_only'], g['both_axes']), (3, 2, 1))
        self.assertEqual(g['directions'], dict(up=1, down=3, left=1, right=2))

    def test_full_design_deduplicates_with_no_observations_and_flags_confound(self):
        summary, tables = self.summarize([])
        design = summary['design']
        self.assertEqual((design['unique_boards'], design['unique_cases']), (2, 2))
        self.assertEqual(sum(r['n_boards'] for r in design['board_size_k_player_quadrant']), 2)
        self.assertEqual(sum(r['n_cases'] for r in design['case_size_category_query_quadrant']), 2)
        self.assertTrue(any(r['n_boards'] == 0 for r in design['board_size_k_player_quadrant']))
        self.assertTrue(design['k_player_quadrant_confound']['detected'])
        self.assertEqual(tables['e12_board_design.csv'], design['board_size_k_player_quadrant'])
        self.assertEqual(summary['status'], 'NOT_RUN')

    def test_balanced_design_does_not_claim_empirical_confound(self):
        for row in self.index.values():
            row['k'] = 1
        summary, _ = self.summarize([])
        self.assertFalse(summary['design']['k_player_quadrant_confound']['detected'])

    def test_pair_is_original_two_term_effect_and_deterministic(self):
        rows = [self.row('img_flat_line', board=board) for board in ('b', 'a')]
        rows += [self.row('img_flat_noline', board=board, pred=(3, 2)) for board in ('b', 'a')]
        effect = {'joint': {'coefficients': {'img_flat_line': 1, 'img_flat_noline': -1}}}
        interaction = {'joint': {'coefficients': {'img_flat_line': 1, 'img_flat_noline': -1, 'text': 1, 'text_ruler': -1}}}
        effects = {'grid:flat': effect, 'grid-ruler-interaction:flat': interaction}
        summary, _ = self.summarize(rows, effects)
        pair = summary['gallery']['paired_example']
        self.assertEqual((pair['count'], pair['base_case_id'], pair['effect_name']), (1, 'a-case', 'grid:flat'))
        self.assertEqual(pair['sample_ids'], ['a-img_flat_line', 'a-img_flat_noline'])
        self.assertEqual(pair['coefficients'], effect['joint']['coefficients'])
        self.assertEqual(self.summarize(rows, {'grid-ruler-interaction:flat': interaction})[0]['gallery']['paired_example']['count'], 0)
        self.assertEqual(self.summarize(list(reversed(rows)), effects)[0]['gallery'], summary['gallery'])

    def test_five_exclusive_buckets_and_object_confusion(self):
        rows = [self.row(CONDITIONS[0], obj=0), self.row(CONDITIONS[1], pred=(3, 2)),
                self.row(CONDITIONS[2], pred=(5, 3)), self.row(CONDITIONS[3], pred=(4, 4), obj=0),
                self.row(CONDITIONS[4], pred=None, obj=0)]
        summary, _ = self.summarize(rows)
        buckets = summary['gallery']['buckets']
        self.assertEqual(len(buckets), 5)
        self.assertTrue(all(b['count'] == 1 for b in buckets.values()))
        self.assertEqual(sum(r['count'] for r in summary['object_confusion']), 5)

    def test_truncated_parsed_answers_bucket_by_content(self):
        # A truncated reply that still parsed is scored normally; only a missing coordinate is a format failure.
        rows = [self.row(CONDITIONS[0], truncated=True), self.row(CONDITIONS[1], pred=(3, 2), truncated=True),
                self.row(CONDITIONS[2], pred=None, obj=0, truncated=True, parse_error='TRUNCATED')]
        buckets = self.summarize(rows)[0]['gallery']['buckets']
        self.assertEqual({k: b['count'] for k, b in buckets.items() if b['count']},
                         {'object_right_distance_one': 1, 'coordinate_format_or_truncated': 1})
        self.assertEqual(buckets['coordinate_format_or_truncated']['sample_ids'], [rows[2]['sample_id']])

    def test_error_examples_bucket_truncated_rows_by_content(self):
        import tempfile
        from runtime.analysis import examples
        rows = [dict(self.row(CONDITIONS[0], truncated=True), sample_id='a-' + CONDITIONS[0], manhattan=0)]
        with tempfile.TemporaryDirectory() as directory:
            examples('E12', self.public, self.index, {}, rows, Path(directory), 'fixture')
            page = (Path(directory)/'examples/index.html').read_text()
        self.assertIn('坐标格式或截断失败：共0例', page)
        self.assertIn('未观察到错误', page)

    def test_rejects_unknown_duplicate_repeat_and_metadata_mismatch(self):
        for rows in ([self.row(), self.row()], [self.row(sample_id='unknown')],
                     [self.row(repeat=1)], [self.row(board_id='wrong')]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.summarize(rows)

    def test_inconsistent_full_design_is_rejected(self):
        self.index['a-text']['k'] = 9
        with self.assertRaisesRegex(ValueError, 'DEDUPLICATION'):
            self.summarize([])

    def test_no_input_mutation(self):
        rows = [self.row()]
        before = copy.deepcopy((rows, self.public, self.index))
        self.summarize(rows)
        self.assertEqual((rows, self.public, self.index), before)


if __name__ == '__main__':
    unittest.main()
