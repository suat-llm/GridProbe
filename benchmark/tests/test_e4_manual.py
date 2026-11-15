import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.e4_manual import aggregate_e4_manual, regression, score_e4_manual, score_e4_observed_prefix
from soko_engine import Level

ROWS = ['########', '#@_$___#', '#______#', '#...___#', '########']


def oracle(rows, actions):
    level = Level(rows)
    player, boxes = level.player, level.boxes
    trajectory = [list(player)]
    for action in actions:
        player, boxes, _ = level.step(player, boxes, action)
        trajectory.append(list(player))
    return trajectory


def record(case, condition, replay, family='f0'):
    return dict(sample_id=case + '-' + condition, base_case_id=case, board_id='b-' + case,
                wall_family_id=family, condition=condition, model='fixture', e4_manual=replay)


class ModelEyeReplay(unittest.TestCase):
    def test_oracle_all_zero_and_no_mutation(self):
        actions = 'RRRRLLUD'
        trajectory = oracle(ROWS, actions)
        before = json.dumps(trajectory)
        scored = score_e4_manual(ROWS, actions, trajectory)
        self.assertTrue(scored['strict_valid'])
        self.assertEqual(scored['final_exact'], 1)
        self.assertTrue(all(s['new_error'] == s['deviation'] == 0 for s in scored['steps']))
        self.assertEqual(json.dumps(trajectory), before)

    def test_previous_reported_position_and_evolving_boxes(self):
        scored = score_e4_manual(ROWS, 'RRRLRR', [[2, 2], [2, 2], [2, 3], [2, 4], [2, 3], [2, 4], [2, 5]])
        self.assertEqual([s['new_error'] for s in scored['steps']], [1, 0, 0, 0, 0, 0])
        self.assertEqual([s['type_model'] for s in scored['steps']], ['walk', 'walk', 'push', 'walk', 'walk', 'push'])
        self.assertEqual(scored['steps'][1]['type_true'], 'push')
        self.assertEqual(scored['steps'][2]['model_boxes_after'], [[2, 5]])
        self.assertEqual(scored['steps'][-1]['model_boxes_after'], [[2, 6]])
        self.assertTrue(all(s['deviation'] >= 1 for s in scored['steps']))

    def test_incorrect_box_landing_preserves_original_scorer_convention(self):
        rows = ['########', '#______#', '#@_$___#', '#...___#', '########']
        scored = score_e4_manual(rows, 'RR', [[3, 2], [3, 4], [3, 5]])
        self.assertEqual([s['new_error'] for s in scored['steps']], [1, 0])
        self.assertEqual(scored['steps'][0]['model_boxes_after'], [[3, 5]])
        self.assertEqual(scored['steps'][1]['model_boxes_after'], [[3, 6]])
        self.assertEqual(scored['steps'][0]['pos_model'], [3, 4])

    def test_html_example_distances_and_two_errors_including_wall_prediction(self):
        # Exact action/output coordinates from HTML. This board realizes all its
        # stated local movement constraints, including wall [2,6] and box [5,4].
        rows = ['########', '#____#_#', '#___#@_#', '#______#', '#__$___#', '#______#', '#...___#', '########']
        traj = [[3, 6], [4, 6], [4, 6], [3, 6], [4, 6], [4, 7], [4, 6], [4, 5], [4, 6], [3, 6], [2, 6]]
        scored = score_e4_manual(rows, 'DLUDRLLRUU', traj)
        self.assertEqual([s['t'] for s in scored['steps'] if s['new_error']], [2, 10])
        self.assertEqual([s['deviation'] for s in scored['steps']], [0, 1, 2, 2, 2, 2, 2, 2, 2, 3])
        self.assertFalse(scored['strict_valid'])
        self.assertTrue(scored['diagnostic_valid'])
        self.assertEqual(scored['format_error'], 'WALL')
        self.assertTrue(scored['steps'][-1]['wall_prediction'])
        self.assertEqual(scored['steps'][-1]['pos_model'], [2, 6])
        self.assertEqual(scored['steps'][-1]['type_model'], 'wall')

    def test_strict_format_rejects_without_repaired_path(self):
        valid = oracle(ROWS, 'RR')
        examples = [(valid[:-1], 'MISSING_ITEMS'), (valid + [[2, 4]], 'EXTRA_ITEMS')]
        for coordinate, error in [([2., 3], 'NONINTEGER_FLOAT'), ([True, 3], 'NONINTEGER_BOOL'),
                                  (['2', 3], 'NONINTEGER_STRING'), ([0, 3], 'OUT_OF_RANGE'),
                                  ([2, 99], 'OUT_OF_RANGE'), ([2], 'COORDINATE_LENGTH')]:
            examples.append(([valid[0], coordinate, valid[2]], error))
        for trajectory, error in examples:
            with self.subTest(error=error):
                scored = score_e4_manual(ROWS, 'RR', trajectory)
                self.assertEqual(scored['format_error'], error)
                self.assertTrue(scored['start_ok'])
                self.assertFalse(scored['tracking_eligible'])
                self.assertEqual(scored['steps'], [])
                self.assertEqual(scored['final_exact'], 0)

    def test_start_and_parser_gates(self):
        scored = score_e4_manual(ROWS, 'R', [[2, 3], [2, 4]])
        self.assertTrue(scored['diagnostic_valid'])
        self.assertFalse(scored['start_ok'])
        self.assertEqual(scored['steps'], [])
        scored = score_e4_manual(ROWS, 'R', oracle(ROWS, 'R'), parse_error='TRUNCATED')
        self.assertFalse(scored['start_ok'])
        self.assertEqual(scored['steps'], [])

    def test_observed_prefix_short_extra_and_bad_coordinates(self):
        short = score_e4_observed_prefix(ROWS, 'RR', [[2, 2], [2, 3]])
        self.assertEqual(short['n_tracked'], 1)
        self.assertEqual(short['n_missing'], 1)
        self.assertFalse(short['steps'][0]['missing'])
        self.assertTrue(short['steps'][1]['missing'])
        self.assertEqual(short['steps'][0]['new_error'], 0)
        self.assertEqual(short['final_exact'], 0)
        self.assertEqual(short['diagnostic_final_exact'], 0)
        extra = score_e4_observed_prefix(ROWS, 'RR', oracle(ROWS, 'RR') + [['ignored', 'extra']])
        self.assertEqual(extra['n_tracked'], 2)
        self.assertEqual(extra['extra_coordinates'], 1)
        self.assertEqual(extra['diagnostic_final_exact'], 1)
        self.assertEqual(extra['final_exact'], 0)
        # Source as_pos: floats truncate and off-board cells are kept; both are replayed.
        coerced = score_e4_observed_prefix(ROWS, 'RR', [[2, 2], [2., 3]])
        self.assertEqual((coerced['n_tracked'], coerced['steps'][0]['new_error']), (1, 0))
        off_board = score_e4_observed_prefix(ROWS, 'RR', [[2, 2], [99, 3]])
        self.assertEqual((off_board['n_tracked'], off_board['steps'][0]['new_error']), (1, 1))
        self.assertEqual(off_board['steps'][0]['deviation'], 97)
        truncated = score_e4_observed_prefix(ROWS, 'RR', oracle(ROWS, 'RR'), parse_error='TRUNCATED')
        self.assertFalse(truncated['tracking_eligible'])
        self.assertEqual(truncated['n_tracked'], 0)

    def test_observed_undecodable_coordinate_misses_only_adjacent_steps(self):
        trajectory = oracle(ROWS, 'RRRD')
        trajectory[2] = 'bad'
        scored = score_e4_observed_prefix(ROWS, 'RRRD', trajectory)
        self.assertEqual([s['missing'] for s in scored['steps']], [False, True, True, False])
        self.assertEqual([s.get('missing_reason') for s in scored['steps'][1:3]],
                         ['UNPARSEABLE_COORDINATE', 'PREVIOUS_COORDINATE_UNAVAILABLE'])
        self.assertEqual((scored['steps'][3]['new_error'], scored['steps'][3]['deviation']), (0, 0))
        self.assertEqual((scored['diagnostic_error'], scored['diagnostic_final_exact']), ('UNPARSEABLE_COORDINATE', 1))
        self.assertEqual(scored['final_exact'], 0)
        wrong_start = score_e4_observed_prefix(ROWS, 'R', [[2, 3], [2, 4]])
        self.assertFalse(wrong_start['tracking_eligible'])
        self.assertEqual(wrong_start['steps'][0]['missing_reason'], 'START_INCORRECT')

    def test_middle_wall_does_not_receive_strict_final_credit(self):
        scored = score_e4_manual(ROWS, 'UD', [[2, 2], [1, 2], [3, 2]])
        self.assertTrue(scored['diagnostic_valid'])
        self.assertEqual(scored['diagnostic_final_exact'], 1)
        self.assertEqual(scored['final_exact'], 0)


class ManualTables(unittest.TestCase):
    def test_rates_by_time_length_type_pairing_and_coverage(self):
        exact = score_e4_manual(ROWS, 'RRRLRR', oracle(ROWS, 'RRRLRR'))
        wrong = score_e4_manual(ROWS, 'RRRLRR', [[2, 2], [2, 2], [2, 3], [2, 4], [2, 3], [2, 4], [2, 5]])
        bad = score_e4_manual(ROWS, 'RRRLRR', [[2, 2]])
        rows = []
        for c in range(2):
            rows += [record(str(c), 'image_ruler', wrong, 'f' + str(c)), record(str(c), 'text_ruler', exact, 'f' + str(c))]
        rows += [record('invalid', 'image_ruler', bad), record('invalid', 'text_ruler', exact)]
        rows += [record('missing', 'image_ruler', exact)]
        output = aggregate_e4_manual(rows, expected_cases=['0', '1', 'invalid', 'missing', 'absent'], n_boot=200)
        first = next(r for r in output['e4_curve_newerror'] if r['condition'] == 'image_ruler' and r['t'] == 1 and r['h'] is None)
        self.assertAlmostEqual(first['mean'], 2 / 3)
        self.assertEqual(first['rows'], 3)
        self.assertEqual(first['metric'], 'empirical_new_error_rate')
        self.assertTrue(any(r['h'] == 6 for r in output['e4_curve_newerror']))
        types = [r for r in output['e4_by_type'] if r['condition'] == 'image_ruler']
        self.assertEqual(len(types), 5)
        push = next(r for r in types if r['type_model'] == 'push')
        self.assertEqual(push['mean'], 0)
        walk = next(r for r in types if r['type_model'] == 'walk')
        self.assertEqual(walk['n_new_errors'], 2)
        pair = output['e4_paired'][0]
        self.assertEqual((pair['paired_cases'], pair['missing_cases'], pair['excluded_start_or_format']), (2, 2, 1))
        difference = next(r for r in output['e4_paired'] if r['metric'] == 'new_error_difference' and r['t'] == 1)
        self.assertEqual(difference['mean'], 1)
        start = next(r for r in output['e4_start'] if r['condition'] == 'image_ruler')
        self.assertEqual((start['n_items'], start['start_acc'], start['wrong_length'], start['n_tracking']), (4, 1, 1, 3))
        self.assertFalse(any('conditional_hazard' in r for r in output['e4_curve_newerror']))
        json.dumps(output, allow_nan=False)

    def test_manual_final_recovers_after_literal_wall_prediction_strict_stays_zero(self):
        wall = score_e4_manual(ROWS, 'UD', [[2, 2], [1, 2], [3, 2]])
        exact = score_e4_manual(ROWS, 'UD', oracle(ROWS, 'UD'))
        malformed = score_e4_manual(ROWS, 'UD', [[2, 2], [3, 2]])
        self.assertEqual(wall['final_exact'], 0)
        self.assertEqual(wall['diagnostic_final_exact'], 1)
        rows = [record('recovered', 'image_ruler', wall), record('recovered', 'text_ruler', exact)]
        result = aggregate_e4_manual(rows, n_boot=20)
        image_final = next(r for r in result['e4_final'] if r['condition'] == 'image_ruler')
        self.assertEqual(image_final['mean'], 1)
        paired = next(r for r in result['e4_paired'] if r['metric'] == 'manual_final_exact_difference')
        self.assertEqual(paired['mean'], 0)
        self.assertFalse(any(r['metric'] == 'strict_final_exact_difference' for r in result['e4_paired']))
        bad = aggregate_e4_manual([record('malformed', 'image_ruler', malformed)], n_boot=20)
        self.assertEqual(bad['e4_final'][0]['mean'], 0)

    def test_schema_retains_prefix_diagnostic_but_no_strict_short_trajectory_credit(self):
        from runtime.schemas import score
        index=dict(rows=ROWS,h=2,actions='RR')
        truth={'trajectory':oracle(ROWS,'RR')}
        response={'independent_final':True,'final_text':json.dumps({'trajectory':[[2,2],[2,3]]})}
        result=score('E4',truth,index,response)
        self.assertEqual(result['strict_trajectory_exact'],0)
        self.assertEqual(result['strict_final_exact'],0)
        self.assertEqual(result['e4_manual']['steps'],[])
        self.assertEqual(result['e4_observed_prefix']['n_tracked'],1)
        self.assertTrue(result['e4_observed_prefix']['steps'][1]['missing'])

    def test_observed_prefix_aggregates_missing_counts_without_padding(self):
        short = score_e4_observed_prefix(ROWS, 'RR', [[2, 2], [2, 3]])
        extra = score_e4_observed_prefix(ROWS, 'RR', oracle(ROWS, 'RR') + [[2, 7]])
        result = aggregate_e4_manual([record('short', 'image_ruler', short), record('extra', 'image_ruler', extra)], n_boot=10)
        self.assertEqual(len(result['e4_steps']), 3)
        self.assertEqual(len(result['e4_missing_steps']), 1)
        second = next(r for r in result['e4_curve_deviation'] if r['t']==2)
        self.assertEqual((second['n_tracked'],second['n_missing']), (1,1))
        self.assertEqual(result['e4_final'][0]['mean'], .5)
        self.assertEqual(result['e4_final'][0]['n_missing'], 1)

    def test_paired_length_specific_counts_are_120_not_global_480(self):
        rows=[]
        for h in (5,10,15,20):
            replay=score_e4_observed_prefix(ROWS,'U'*h,[[2,2]]*(h+1))
            for board in range(120):
                for condition in ('image_ruler','text_ruler'):
                    rows.append(dict(record(str(h)+'-'+str(board),condition,replay),board_id='b'+str(board)))
        result=aggregate_e4_manual(rows,n_boot=10)
        final=[r for r in result['e4_paired'] if r['metric']=='manual_final_exact_difference']
        self.assertEqual(len(final),4)
        self.assertTrue(all(r['paired_cases']==120 and r['all_matched_cases']==480 for r in final))
        steps=[r for r in result['e4_paired'] if r['metric']=='new_error_difference']
        self.assertTrue(all(r['paired_cases']==120 and r['all_matched_cases']==480 for r in steps))

    def test_pair_duplicates_raise_and_missing_cannot_forge_pairs(self):
        exact = score_e4_manual(ROWS, 'R', oracle(ROWS, 'R'))
        row = record('0', 'image_ruler', exact)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE'):
            aggregate_e4_manual([row, row], n_boot=10)
        result = aggregate_e4_manual([row], n_boot=10)
        self.assertEqual(result['e4_paired'][0]['paired_cases'], 0)
        self.assertIsNone(result['e4_curve_deviation'][0]['low'])

    def test_regressions_constant_separated_singular_and_known_ols_slope(self):
        steps = [dict(t=t, h=5 + 5 * c, wall_family_id='f' + str(c), new_error=0, deviation=1 + 2 * t + c)
                 for c in range(3) for t in range(1, 5)]
        perfect = regression(steps, 'new_error', logistic=True)
        self.assertEqual(perfect['status'], 'CONSTANT_OUTCOME')
        self.assertIsNone(perfect['coef_t'])
        drift = regression(steps, 'deviation')
        self.assertAlmostEqual(drift['coef_t'], 2)
        self.assertIsNotNone(drift['ci_low'])
        for s in steps:
            s['new_error'] = int(s['t'] >= 3)
        separated = regression(steps, 'new_error', logistic=True)
        self.assertEqual(separated['status'], 'SEPARATED_OR_NONCONVERGENT')
        self.assertIsNone(separated['coef_t'])
        one_cluster = regression([dict(s, wall_family_id='only') for s in steps], 'deviation')
        self.assertEqual(one_cluster['status'], 'ESTIMATED_NO_CLUSTER_UNCERTAINTY')
        self.assertIsNone(one_cluster['ci_low'])

    def test_board_bootstrap_and_quota_level_one_robustness(self):
        exact = score_e4_manual(ROWS, 'RR', oracle(ROWS, 'RR'))
        rows = [dict(record(str(c), condition, exact, family='shared-wall-family'), quota_level=c + 1)
                for c in range(2) for condition in ('image_ruler', 'text_ruler')]
        result = aggregate_e4_manual(rows, n_boot=20)
        self.assertEqual(result['e4_curve_deviation'][0]['clusters'], 2)
        self.assertEqual(result['e4_curve_deviation'][0]['cluster_basis'], 'board_id')
        robust = result['quota_level_1_robustness']
        self.assertEqual(robust['e4_start'][0]['n_items'], 1)
        self.assertEqual(robust['e4_paired'][0]['paired_cases'], 1)
        self.assertNotIn('quota_level_1_robustness', robust)
        self.assertEqual({r['quota_level'] for r in robust['e4_steps']}, {1})
        json.dumps(result, allow_nan=False)

    def test_regression_uses_board_clusters_and_singular_design_is_null(self):
        steps = [dict(t=t, h=5 + c, board_id=str(c), wall_family_id='same', deviation=t + c)
                 for c in range(3) for t in range(1, 5)]
        fit = regression(steps, 'deviation')
        self.assertEqual(fit['clusters'], 3)
        self.assertEqual(fit['cluster_basis'], 'board_id')
        singular = regression([dict(s, h=s['t']) for s in steps], 'deviation')
        self.assertEqual(singular['status'], 'INSUFFICIENT_OR_SINGULAR_DESIGN')
        self.assertIsNone(singular['coef_t'])

    def test_nonseparated_logistic_slope_is_estimated_with_cluster_interval(self):
        # At every t there are failures and successes; t changes their fraction.
        steps = [dict(t=t, h=8 + (c % 2) * 4, wall_family_id=str(c), new_error=int(c < t))
                 for c in range(8) for t in range(1, 7)]
        fit = regression(steps, 'new_error', logistic=True)
        self.assertEqual(fit['status'], 'ESTIMATED')
        self.assertGreater(fit['coef_t'], 0)
        self.assertLessEqual(fit['ci_low'], fit['coef_t'])
        self.assertGreaterEqual(fit['ci_high'], fit['coef_t'])
        json.dumps(fit, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
