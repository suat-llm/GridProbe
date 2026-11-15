import csv
import json
import io
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

REGISTRY={'language':dict(confirmed=True,role='pure_text',family_id='f',pairing_id='p'),
          'vision':dict(confirmed=True,role='vlm',family_id='f',pairing_id='p')}


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8')


def saved(root,task='E0',name=None,model='vision',rows=None,run_id='run',source='real'):
    directory=root/'reports/real'/task
    if name:directory=directory/'runs'/name
    write_json(directory/'metrics.json',dict(task=task,source=source,execution_state='PARTIAL_SNAPSHOT',
        analysis_provenance=dict(source=source,run_ids=[run_id],model_ids=[model],revisions=['rev'])))
    if rows is None:rows=[dict(sample_id='a__text',base_case_id='a',board_id='a',condition='text',success=0)]
    rows=[dict(row,run_id=run_id,model_id=model,revision='rev',repeat=row.get('repeat',0),source=source) for row in rows]
    fields=list(dict.fromkeys(k for row in rows for k in row)) or ['sample_id']
    with (directory/'per-item.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    return directory


def dataset(root,task='E0',cases=('a','b')):
    p=root/'data/public'/f'{task}.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(dict(sample_id=c+'__text',base_case_id=c,condition={'name':'text'}))+'\n' for c in cases))


def aggregate(*args,**kwargs):
    from runtime.model_aggregation import aggregate_saved_reports
    return aggregate_saved_reports(*args,**kwargs)


class SavedModelAggregation(unittest.TestCase):
    def test_outputs_full_dataset_coverage_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root);directory=saved(root)
            before={p.name:p.read_bytes() for p in directory.iterdir()}
            result=aggregate(root,'E0',model_registry=REGISTRY)
            out=directory/'models'
            self.assertEqual(result['expected_cases'],2)
            self.assertEqual(result['run_count'],1)
            self.assertEqual({p.name for p in out.iterdir()}, {'model_runs.csv','model_scores.csv','model_score_ladder.csv','model_comparisons.csv','summary.json','index.html'})
            score=next(r for r in csv.DictReader(io.StringIO((out/'model_scores.csv').read_text(encoding='utf-8-sig'))) if r['condition']=='text')
            self.assertEqual(score['observed_mean'],'0.0');self.assertEqual(score['final_mean'],'')
            html=(out/'index.html').read_text();self.assertIn('纯文本模型',html);self.assertIn('NOT_RUN',html)
            for name,value in before.items():self.assertEqual((directory/name).read_bytes(),value)

    def test_saved_runs_stay_separate_and_json_config_is_decoded(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root)
            rows=[dict(sample_id='a__text',base_case_id='a',board_id='a',condition='text',success=1,
                       actual_generation={'temperature':0},comparison_config={'protocol':'frozen'})]
            saved(root,rows=rows,run_id='first');saved(root,name='second',model='language',rows=rows,run_id='second')
            result=aggregate(root,'E0',model_registry=REGISTRY)
            self.assertEqual(result['run_count'],2)
            runs=list(csv.DictReader(io.StringIO((root/'reports/real/E0/models/model_runs.csv').read_text(encoding='utf-8-sig'))))
            self.assertEqual(json.loads(runs[0]['actual_generation']),{'temperature':0})
            self.assertEqual(json.loads(runs[0]['comparison_config']),{'protocol':'frozen'})

    def test_mock_duplicate_and_repeats_rejected(self):
        for kind,expected_error in [('mock','MOCK'),('duplicate','DUPLICATE_SAVED_SAMPLE'),('repeat','PRIMARY_REPEAT')]:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
                root=Path(d);dataset(root)
                r=dict(sample_id='a__text',base_case_id='a',board_id='a',condition='text',success=1)
                saved(root,source='mock' if kind=='mock' else 'real',rows=[r,r] if kind=='duplicate' else [dict(r,repeat=1)] if kind=='repeat' else [r])
                with self.assertRaisesRegex(ValueError,expected_error):aggregate(root,'E0')
                self.assertFalse((root/'reports/real/E0/models').exists())

    def test_identical_run_alias_deduplicated_conflicting_alias_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root);saved(root);saved(root,name='archive')
            result=aggregate(root,'E0');self.assertEqual(result['run_count'],1)
            self.assertEqual(len(result['duplicate_report_aliases']),1)
            saved(root,name='archive',rows=[])
            with self.assertRaisesRegex(ValueError,'CONFLICTING_SAVED_RUN'):aggregate(root,'E0')

    def test_unknown_role_is_unconfirmed_legacy_only_exact_thinking(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root);saved(root,model='Unknown-VL')
            aggregate(root,'E0')
            p=root/'reports/real/E0/models/model_runs.csv'
            self.assertEqual(next(csv.DictReader(io.StringIO(p.read_text(encoding='utf-8-sig'))))['role_status'],'UNCONFIRMED_ROLE')
            saved(root,model='Qwen/Qwen3-VL-8B-Thinking');aggregate(root,'E0')
            self.assertEqual(next(csv.DictReader(io.StringIO(p.read_text(encoding='utf-8-sig'))))['model_role'],'vlm')

    def test_config_registry_and_missing_config_not_comparable(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root);saved(root)
            write_json(root/'configs/models.json',{'models':REGISTRY})
            aggregate(root,'E0')
            p=root/'reports/real/E0/models/model_comparisons.csv'
            self.assertEqual(next(csv.DictReader(io.StringIO(p.read_text(encoding='utf-8-sig'))))['comparison_status'],'NOT_COMPARABLE_MISSING_CONFIG')

    def test_e4_reads_actual_observed_prefix_field_not_exact_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root,'E4',('a',))
            r=dict(sample_id='a__text',base_case_id='a',board_id='a',condition='text',strict_final_exact=0,
                strict_trajectory_exact=0,e4_manual={'diagnostic_final_exact':0},
                e4_observed_prefix={'diagnostic_final_exact':1,'endpoint_observed':True})
            directory=saved(root,'E4',rows=[r]);aggregate(root,'E4',model_registry=REGISTRY)
            scores=list(csv.DictReader(io.StringIO((directory/'models/model_scores.csv').read_text(encoding='utf-8-sig'))))
            by={r['metric']:r for r in scores if r['condition']=='text'}
            self.assertEqual(by['strict_final_exact']['observed_mean'],'0.0')
            self.assertEqual(by['manual_final_exact']['observed_mean'],'1.0')
            self.assertEqual(by['manual_trajectory_exact']['observed_mean'],'')

    def test_mixed_run_identity_and_dataset_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root);directory=saved(root)
            metrics=json.loads((directory/'metrics.json').read_text())
            metrics['analysis_provenance']['run_ids']=['different-run']
            write_json(directory/'metrics.json',metrics)
            with self.assertRaisesRegex(ValueError,'MIXED_SAVED_RUN_METADATA:run_id'):
                aggregate(root,'E0')
            saved(root,rows=[dict(sample_id='a__text',base_case_id='b',board_id='a',condition='text',success=1)])
            with self.assertRaisesRegex(ValueError,'SAVED_SAMPLE_DATASET_MISMATCH'):
                aggregate(root,'E0')

    def test_no_saved_models_still_shows_missing_without_fake_runs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root)
            summary=aggregate(root,'E0',model_registry=REGISTRY)
            self.assertEqual(summary['run_count'],0)
            page=(root/'reports/real/E0/models/index.html').read_text()
            self.assertIn('NOT_RUN',page)

    def test_json_column_rejects_python_expression(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dataset(root)
            saved(root,rows=[dict(sample_id='a__text',base_case_id='a',board_id='a',condition='text',success=1,
                                 actual_generation="__import__('os').getcwd()")])
            with self.assertRaisesRegex(ValueError,'INVALID_SAVED_JSON'):aggregate(root,'E0')


if __name__=='__main__':unittest.main()
