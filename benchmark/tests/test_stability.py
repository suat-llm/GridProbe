"""Offline stability contracts: planned triples, strict scores, fixed selection."""
import copy
import importlib
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.common import fingerprint
from runtime.run_plan import stability_selected


class Stability(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('runtime.stability')
        self.sid = next('fixture-' + str(i) for i in range(100) if stability_selected('fixture-' + str(i)))
        self.public = [dict(sample_id=self.sid, task='E12', protocol_id='sokostate-v06-integrated-1',
                            base_case_id='case', condition={'name': 'text'}, prompt='fixture', images=[])]
        self.index = {self.sid: dict(board_id='board', n=5, rows=['#####', '#@__#', '#__$#', '#__.#', '#####'])}
        self.truth = {self.sid: dict(object='floor', position=[2, 3])}

    def record(self, repeat, answer=None, **changes):
        row = dict(source='real', run_id='same-run', model_id='frozen-model', revision='revision',
                   input_freeze_sha256='freeze', input_manifest_version=self.public[0]['protocol_id'],
                   input_fingerprint=fingerprint(self.public[0]), sample_id=self.sid, repeat=repeat,
                   response_status='COMPLETED', independent_final=True,
                   final=json.dumps(self.truth[self.sid] if answer is None else answer))
        row.update(changes)
        return row

    def summarize(self, rows, **kwargs):
        return self.module.summarize_stability('E12', self.public, self.index, self.truth, rows, **kwargs)

    def test_api_exists(self):
        self.assertTrue(callable(self.module.summarize_stability))

    def test_101_scores_exclude_primary_from_extra_totals(self):
        wrong = dict(object='wall', position=[1, 1])
        summary, tables = self.summarize([self.record(0), self.record(1, wrong), self.record(2)])
        self.assertEqual(summary['saved_repeats'], 2)
        self.assertFalse(summary['included_in_primary'])
        self.assertEqual(summary['planned_extra_records'], 2)
        self.assertEqual(summary['complete_triples'], 1)
        self.assertEqual(summary['metrics']['joint']['formal_accuracy'], 2 / 3)
        item = tables['stability_per_item.csv'][0]
        self.assertEqual(item['joint_scores'], [1, 0, 1])
        self.assertEqual(item['joint_score_agreement'], 0)
        self.assertEqual(item['joint_range'], 1)
        self.assertAlmostEqual(item['joint_population_std'], math.sqrt(2 / 9))
        self.assertEqual(summary['by_repeat']['1']['metrics']['joint']['mean'], 0)
        self.assertEqual(summary['by_repeat']['1']['metrics']['joint']['correct_count'], 0)
        self.assertEqual(summary['by_repeat']['1']['metrics']['joint']['incorrect_count'], 1)
        self.assertEqual(summary['differences']['2-1']['joint']['mean'], 1)
        self.assertEqual(summary['differences']['2-1']['joint']['bootstrap_replicates'], 10000)
        self.assertEqual(summary['differences']['2-1']['joint']['sample_n'], 1)

    def test_missing_repeat_keeps_planned_denominator_and_null_final(self):
        summary, tables = self.summarize([self.record(0), self.record(1)])
        self.assertEqual(summary['status'], 'PARTIAL')
        self.assertEqual(summary['missing_extra_records'], 1)
        self.assertEqual(summary['metrics']['joint']['planned']['mean'], 2 / 3)
        self.assertIsNone(summary['metrics']['joint']['formal_accuracy'])
        self.assertEqual(summary['by_repeat']['2']['metrics']['joint']['mean'], 0)
        self.assertEqual(summary['by_repeat']['2']['metrics']['joint']['sample_n'], 1)
        self.assertEqual(tables['stability_per_item.csv'][0]['missing_repeats'], [2])
        self.assertEqual(summary['complete_triple_rate']['mean'], 0)

    def test_invalid_truncated_and_refusal_are_saved_zero_scores(self):
        cut = '{"object": "floor", "posi'
        for changes in ({'final': 'invalid'}, {'response_status': 'TRUNCATED', 'final': cut},
                        {'finish_reason': 'length', 'final': cut}, {'response_status': 'REFUSAL'}):
            with self.subTest(changes=changes):
                summary, tables = self.summarize([self.record(0), self.record(1, **changes), self.record(2)])
                item = tables['stability_per_item.csv'][0]
                self.assertEqual(item['joint_scores'], [1, 0, 1])
                self.assertEqual(item['semantic_answer_agreement'], 0)
                self.assertEqual(summary['complete_triples'], 1)

    def test_truncated_complete_answer_scores_like_source(self):
        # Source scorers parse final_text whatever the finish reason; only the truncation count records it.
        for changes in ({'response_status': 'TRUNCATED'}, {'finish_reason': 'length'}):
            with self.subTest(changes=changes):
                summary, tables = self.summarize([self.record(0), self.record(1, **changes), self.record(2)])
                item = tables['stability_per_item.csv'][0]
                self.assertEqual(item['joint_scores'], [1, 1, 1])
                self.assertEqual(item['semantic_answer_agreement'], 1)

    def test_duplicate_and_mixed_identity_rejected(self):
        baseline = [self.record(i) for i in range(3)]
        with self.assertRaisesRegex(ValueError, 'DUPLICATE'):
            self.summarize(baseline + [self.record(1)])
        for field in ('run_id', 'model_id', 'revision', 'input_freeze_sha256', 'input_manifest_version', 'input_fingerprint'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'IDENTITY|MIXED'):
                rows = copy.deepcopy(baseline)
                rows[1][field] = 'different'
                self.summarize(rows)

    def test_real_unselected_repeat_rejected_and_mock_override_explicit(self):
        old_sid = self.sid
        self.sid = next('not-selected-' + str(i) for i in range(100) if not stability_selected('not-selected-' + str(i)))
        self.public[0]['sample_id'] = self.sid
        self.index[self.sid] = self.index.pop(old_sid)
        self.truth[self.sid] = self.truth.pop(old_sid)
        with self.assertRaisesRegex(ValueError, 'UNSELECTED'):
            self.summarize([self.record(i) for i in range(3)])
        with self.assertRaisesRegex(ValueError, 'MOCK_ONLY'):
            self.summarize([self.record(i) for i in range(3)], selected_sample_ids=[self.sid])
        summary, _ = self.summarize([self.record(i, source='mock') for i in range(3)], selected_sample_ids=[self.sid])
        self.assertEqual(summary['selection_rule'], 'EXPLICIT_MOCK_FIXTURE')
        self.assertIsNone(summary['metrics']['joint']['formal_accuracy'])

    def test_semantic_normalization_and_extra_keys(self):
        rows = [self.record(0), self.record(1, dict(object=' EMPTY ', position=[2, 3], note='ignored')),
                self.record(2, dict(position=[2, 3], object='floor'))]
        summary, tables = self.summarize(rows)
        self.assertEqual(tables['stability_per_item.csv'][0]['semantic_answer_agreement'], 1)
        self.assertEqual(summary['semantic_answer_agreement']['mean'], 1)

    def test_empty_observations_still_preserve_selected_planned_n(self):
        summary, tables = self.summarize([])
        self.assertEqual(summary['status'], 'NOT_RUN')
        self.assertEqual(summary['planned_triples'], 1)
        self.assertEqual(summary['complete_triples'], 0)
        self.assertEqual(summary['by_repeat']['1']['metrics']['joint']['sample_n'], 1)
        self.assertIsNone(summary['metrics']['joint']['formal_accuracy'])
        self.assertEqual(tables['stability_per_item.csv'][0]['missing_repeats'], [0, 1, 2])

    def test_does_not_mutate_inputs(self):
        rows = [self.record(i) for i in range(3)]
        before = copy.deepcopy((self.public, self.index, self.truth, rows))
        self.summarize(rows)
        self.assertEqual((self.public, self.index, self.truth, rows), before)

    def test_e0_distinct_valid_solutions_differ_only_in_answer_agreement(self):
        self.public[0].update(task='E0', protocol_id='sokostate-html-v06-1')
        self.index[self.sid].update(rows=['#####', '#@$.#', '#___#', '#___#', '#####'], cap=5)
        self.truth[self.sid] = dict(actions='R', cap=5)
        rows = [self.record(0), self.record(1, dict(actions='RR')), self.record(2)]
        summary, tables = self.module.summarize_stability('E0', self.public, self.index, self.truth, rows)
        self.assertEqual(tables['stability_per_item.csv'][0]['success_scores'], [1, 1, 1])
        self.assertEqual(summary['metrics']['success']['score_agreement']['mean'], 1)
        self.assertEqual(summary['semantic_answer_agreement']['mean'], 0)

    def test_e3_normalized_fields_and_e4_truncation(self):
        self.public[0]['task'] = 'E3'
        self.index[self.sid]['action'] = 'R'
        self.truth[self.sid] = dict(start=[2, 2], type='walk', end=[2, 3])
        rows = [self.record(0), self.record(1, dict(start=[2, 2], type=' WALK ', end=[2, 3])), self.record(2)]
        summary, _ = self.module.summarize_stability('E3', self.public, self.index, self.truth, rows)
        self.assertEqual(summary['semantic_answer_agreement']['mean'], 1)
        self.assertEqual(summary['metrics']['joint']['planned']['mean'], 1)
        self.public[0].update(task='E4', protocol_id='sokostate-html-v06-1')
        self.index[self.sid].update(actions='R', h=1)
        self.truth[self.sid] = dict(trajectory=[[2, 2], [2, 3]])
        rows = [self.record(0), self.record(1, response_status='TRUNCATED', final='{"trajectory": [[2, 2], [2,'), self.record(2)]
        summary, tables = self.module.summarize_stability('E4', self.public, self.index, self.truth, rows)
        self.assertEqual(tables['stability_per_item.csv'][0]['strict_trajectory_exact_scores'], [1, 0, 1])
        self.assertEqual(tables['stability_per_item.csv'][0]['strict_start_scores'], [1, 0, 1])
        rows[1] = self.record(1, response_status='TRUNCATED')
        summary, tables = self.module.summarize_stability('E4', self.public, self.index, self.truth, rows)
        self.assertEqual(tables['stability_per_item.csv'][0]['strict_trajectory_exact_scores'], [1, 1, 1])

    def test_same_invalid_answer_is_not_semantic_agreement(self):
        summary, _ = self.summarize([self.record(i, final='invalid') for i in range(3)])
        self.assertEqual(summary['metrics']['joint']['score_agreement']['mean'], 1)
        self.assertEqual(summary['semantic_answer_agreement']['mean'], 0)

    def test_unknown_after_dispatch_cannot_unlock_formal_accuracy(self):
        summary, tables = self.summarize([self.record(0), self.record(1, response_status='UNKNOWN_AFTER_DISPATCH'), self.record(2)])
        self.assertEqual(summary['complete_triples'], 0)
        self.assertIsNone(summary['metrics']['joint']['formal_accuracy'])
        self.assertEqual(tables['stability_per_item.csv'][0]['joint_scores'], [1, 0, 1])

    def test_ci_clusters_boards_and_counts_planned_questions(self):
        second = dict(self.public[0], sample_id='second-fixture', base_case_id='second-case')
        self.public.append(second)
        self.index[second['sample_id']] = dict(self.index[self.sid])
        self.truth[second['sample_id']] = dict(self.truth[self.sid])
        rows = [self.record(i, source='mock') for i in range(3)]
        summary, _ = self.summarize(rows, selected_sample_ids=[self.sid, second['sample_id']])
        ci = summary['by_repeat']['1']['metrics']['joint']
        self.assertEqual(ci['clusters'], 1)
        self.assertEqual(ci['sample_n'], 2)
        self.assertEqual(ci['rows'], 2)
        self.assertEqual(ci['mean'], .5)
        self.assertEqual((ci['low'], ci['high']), (.5, .5))

    def test_zero_extra_repeats_cannot_invent_observed_variability(self):
        summary, tables = self.summarize([self.record(0)])
        self.assertEqual(summary['planned_slots']['missing_count'], 2)
        self.assertEqual(summary['metrics']['joint']['planned']['statistic_scope'], 'planned_zero_fill_not_observed_accuracy')
        for statistic in ('score_agreement', 'range', 'population_std'):
            ci = summary['metrics']['joint'][statistic]
            self.assertIsNone(ci['mean'])
            self.assertEqual(ci['sample_n'], 0)
        self.assertIsNone(summary['semantic_answer_agreement']['mean'])
        for difference in ('1-0', '2-0', '2-1'):
            self.assertIsNone(summary['differences'][difference]['joint']['mean'])
            self.assertEqual(summary['differences'][difference]['joint']['sample_n'], 0)
        for repeat in ('1', '2'):
            observed = summary['by_repeat'][repeat]['observed_metrics']['joint']
            self.assertIsNone(observed['mean'])
            self.assertEqual(observed['sample_n'], 0)
            self.assertEqual(summary['by_repeat'][repeat]['metrics']['joint']['statistic_scope'], 'planned_zero_fill_not_observed_accuracy')
        self.assertEqual(summary['by_repeat']['0']['observed_metrics']['joint']['mean'], 1)
        item = tables['stability_per_item.csv'][0]
        self.assertIsNone(item['joint_range'])
        self.assertIsNone(item['joint_population_std'])
        self.assertIsNone(item['joint_score_agreement'])
        self.assertIsNone(item['semantic_answer_agreement'])
        self.assertEqual(item['joint_observed_scores'], [1, None, None])

    def test_missing_third_repeat_retains_only_existing_terminal_pair_difference(self):
        wrong = dict(object='wall', position=[1, 1])
        summary, tables = self.summarize([self.record(0), self.record(1, wrong)])
        self.assertIsNone(summary['metrics']['joint']['range']['mean'])
        self.assertEqual(summary['differences']['1-0']['joint']['mean'], -1)
        self.assertEqual(summary['differences']['1-0']['joint']['sample_n'], 1)
        self.assertIsNone(summary['differences']['2-0']['joint']['mean'])
        self.assertIsNone(summary['differences']['2-1']['joint']['mean'])
        item = tables['stability_per_item.csv'][0]
        self.assertIsNone(item['joint_difference_2-1'])
        self.assertIsNone(summary['metrics']['joint']['formal_accuracy'])

    def test_nonterminal_slot_does_not_enter_observed_rates_or_differences(self):
        summary, _ = self.summarize([self.record(0), self.record(1, response_status='UNKNOWN_AFTER_DISPATCH'), self.record(2)])
        self.assertIsNone(summary['by_repeat']['1']['observed_metrics']['joint']['mean'])
        self.assertIsNone(summary['differences']['1-0']['joint']['mean'])
        self.assertEqual(summary['differences']['2-0']['joint']['mean'], 0)
        self.assertEqual(summary['differences']['2-0']['joint']['sample_n'], 1)
        self.assertIsNone(summary['semantic_answer_agreement']['mean'])


if __name__ == '__main__':
    unittest.main()
