import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime.manual_reports import _ladder


def row(case='a', condition='text', **extra):
    return dict(base_case_id=case, board_id=case, condition=condition,
                success=extra.pop('success', 1), type=1, **extra)


def run(model, rows, run_id=None, **extra):
    metadata = dict(run_id=run_id or model+'-run', model_id=model, revision='pinned',
                    actual_generation={'temperature': 0},
                    comparison_config={'protocol':'v06', 'dataset':'same', 'scorer':'v06', 'temperature':0})
    metadata.update(extra)
    return dict(metadata=metadata, rows=rows)

REGISTRY = {
    'language': dict(role='pure_text', confirmed=True, family_id='family', pairing_id='pair'),
    'vision': dict(role='vlm', confirmed=True, family_id='family', pairing_id='pair'),
}


def aggregate(*args, **kwargs):
    from runtime.model_reports import aggregate_model_reports
    return aggregate_model_reports(*args, **kwargs)


class ModelReports(unittest.TestCase):
    def test_legacy_pure_text_must_not_be_vlm(self):
        rows=[row(model_role='pure_text', model_role_confirmed=True)]
        ladder={r['tier']:r for r in _ladder(rows,'success','img_warehouse_line')}
        self.assertEqual(ladder['text_model_text']['mean'],1)
        self.assertIsNone(ladder['vlm_text']['mean'])

    def test_legacy_unknown_does_not_guess_role(self):
        ladder={r['tier']:r for r in _ladder([row(model_id='Unknown-VL')],'success','image')}
        self.assertIsNone(ladder['vlm_text']['mean'])
        self.assertEqual(ladder['vlm_text']['status'],'UNCONFIRMED_ROLE')

    def test_four_tiers_and_errors_retained(self):
        runs=[run('language',[row(success=0,response_status='PARSE_ERROR')]),
              run('vision',[row(),row(condition='img_warehouse_line',success=0)])]
        tables, summary=aggregate('E0',runs,{'a'},model_registry=REGISTRY)
        ladder={r['tier']:r for r in tables['model_score_ladder.csv']}
        self.assertEqual(ladder['algorithm']['mean'],1)
        self.assertEqual(ladder['text_model_text']['mean'],0)
        self.assertEqual(ladder['vlm_text']['mean'],1)
        self.assertEqual(ladder['vlm_image']['mean'],0)
        self.assertEqual(ladder['text_model_text']['error_rows'],1)
        self.assertEqual(summary['bootstrap_replicates'],10000)
        self.assertEqual(ladder['vlm_text']['revision'],'pinned')

    def test_models_and_runs_never_pool(self):
        runs=[run('vision',[row(success=0)],run_id='one'),run('vision',[row(success=1)],run_id='two')]
        tables,_=aggregate('E0',runs,{'a'},model_registry=REGISTRY)
        observed=[r for r in tables['model_scores.csv'] if r['condition']=='text']
        self.assertEqual({r['run_id']:r['mean'] for r in observed},{'one':0,'two':1})
        self.assertTrue(all(r['n_items']==1 for r in observed))

    def test_incomplete_is_observed_only(self):
        tables,_=aggregate('E0',[run('vision',[row()])],{'a','b'},model_registry=REGISTRY)
        score=next(r for r in tables['model_scores.csv'] if r['condition']=='text')
        self.assertEqual(score['observed_mean'],1)
        self.assertIsNone(score['final_mean'])
        self.assertEqual(score['status'],'PARTIAL')
        missing=next(r for r in tables['model_score_ladder.csv'] if r['tier']=='text_model_text')
        self.assertEqual(missing['status'],'NOT_RUN')
        self.assertIsNone(missing['mean'])

    def test_unconfirmed_and_family_missing(self):
        tables,_=aggregate('E0',[run('vision',[row()])],{'a'})
        self.assertEqual(tables['model_runs.csv'][0]['role_status'],'UNCONFIRMED_ROLE')
        registry={'vision':dict(role='vlm',confirmed=True)}
        tables,_=aggregate('E0',[run('vision',[row(),row(condition='img_warehouse_line')])],{'a'},model_registry=registry)
        self.assertTrue(all(r['comparison_status']=='NOT_COMPARABLE_MISSING_FAMILY' for r in tables['model_comparisons.csv']))

    def test_different_config_is_not_comparable(self):
        runs=[run('language',[row()]),run('vision',[row(),row(condition='img_warehouse_line')], comparison_config={'temperature':1})]
        tables,_=aggregate('E0',runs,{'a'},model_registry=REGISTRY)
        cross=[r for r in tables['model_comparisons.csv'] if r['left_run_id']!=r['right_run_id']]
        self.assertTrue(cross)
        self.assertTrue(all(r['comparison_status']=='NOT_COMPARABLE_CONFIG' and r['mean'] is None for r in cross))

    def test_e4_conditions_and_distinct_metric_fields(self):
        rows=[row(condition=c,strict_final_exact=0,manual_final_exact=1) for c in ('text','text_ruler','image','image_ruler')]
        tables,_=aggregate('E4',[run('vision',rows)],{'a'},model_registry=REGISTRY,
                           metrics=['strict_final_exact','manual_final_exact'])
        scores=tables['model_scores.csv']
        self.assertEqual({r['condition'] for r in scores},{'text','text_ruler','image','image_ruler'})
        self.assertTrue(all(r['mean']==int(r['metric']=='manual_final_exact') for r in scores))
        ladder=tables['model_score_ladder.csv']
        self.assertEqual({r['ruler'] for r in ladder},{False,True})
        self.assertTrue(any(r['condition']=='text_ruler' and r['tier']=='vlm_text' for r in ladder))
        self.assertTrue(any(r['condition']=='image_ruler' and r['tier']=='vlm_image' for r in ladder))

    def test_duplicate_case_and_run_rejected(self):
        with self.assertRaisesRegex(ValueError,'DUPLICATE_MODEL_CASE_CONDITION'):
            aggregate('E0',[run('vision',[row(),row()])],{'a'},model_registry=REGISTRY)
        with self.assertRaisesRegex(ValueError,'DUPLICATE_MODEL_RUN_ID'):
            aggregate('E0',[run('vision',[]),run('vision',[])],{'a'},model_registry=REGISTRY)

    def test_cluster_and_metadata_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,'MISSING_MODEL_BOARD_ID'):
            aggregate('E0',[run('vision',[dict(row(),board_id=None)])],{'a'},model_registry=REGISTRY)
        with self.assertRaisesRegex(ValueError,'MODEL_ROW_METADATA_MISMATCH'):
            aggregate('E0',[run('vision',[row(model_id='other')])],{'a'},model_registry=REGISTRY)

    def test_actual_generation_difference_blocks_even_equal_comparison_config(self):
        runs=[run('language',[row()]),run('vision',[row()],actual_generation={'temperature':1})]
        tables,_=aggregate('E0',runs,{'a'},model_registry=REGISTRY)
        comparison=next(r for r in tables['model_comparisons.csv'] if r['comparison']=='vlm_text-minus-pure_text')
        self.assertEqual(comparison['comparison_status'],'NOT_COMPARABLE_CONFIG')
        self.assertIsNone(comparison['mean'])

    def test_partial_matched_case_difference_and_board_bootstrap(self):
        runs=[run('language',[row('a',success=0),row('b',success=1)]),
              run('vision',[row('a',success=1),row('b',success=0)])]
        tables,_=aggregate('E0',runs,{'a','b','c'},model_registry=REGISTRY)
        comparison=next(r for r in tables['model_comparisons.csv'] if r['comparison']=='vlm_text-minus-pure_text')
        self.assertEqual(comparison['paired_cases'],2)
        self.assertEqual(comparison['clusters'],2)
        self.assertEqual(comparison['bootstrap_replicates'],10000)
        self.assertEqual(comparison['observed_mean'],0)
        self.assertEqual((comparison['low'],comparison['high']),(-1,1))
        self.assertIsNone(comparison['final_mean'])
        self.assertEqual(comparison['status'],'PARTIAL')

    def test_missing_score_is_not_zero_or_complete(self):
        missing=row();missing.pop('success')
        tables,_=aggregate('E0',[run('vision',[missing])],{'a'},model_registry=REGISTRY)
        score=next(r for r in tables['model_scores.csv'] if r['condition']=='text')
        self.assertEqual(score['status'],'PARTIAL')
        self.assertEqual(score['unscored_cases'],1)
        self.assertIsNone(score['mean'])
        self.assertIsNone(score['final_mean'])

    def test_primary_only_and_pure_image_invalid(self):
        with self.assertRaisesRegex(ValueError,'MODEL_REPORT_PRIMARY_REPEAT_ONLY'):
            aggregate('E0',[run('vision',[row(repeat=1)])],{'a'},model_registry=REGISTRY)
        with self.assertRaisesRegex(ValueError,'PURE_TEXT_MODEL_IMAGE_CONDITION'):
            aggregate('E0',[run('language',[row(condition='img_warehouse_line')])],{'a'},model_registry=REGISTRY)

    def test_default_e4_strict_metric(self):
        tables,_=aggregate('E4',[run('vision',[row(strict_final_exact=1)])],{'a'},model_registry=REGISTRY)
        self.assertEqual({r['metric'] for r in tables['model_scores.csv']},{'strict_final_exact'})


if __name__=='__main__':unittest.main()
