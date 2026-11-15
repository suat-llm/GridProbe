import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def report(task, rows, expected):
    from runtime.manual_reports import summarize_manual
    return summarize_manual(task, rows, expected)


def row(case, condition, **values):
    defaults = dict(sample_id=case+'__'+condition, base_case_id=case,
                    board_id=case, wall_family_id='one-wall-family', condition=condition,
                    n=6, k=1, p_star=2, d0=2, category='floor', true_type='walk',
                    object=1, position=1, joint=1, row=1, column=1, dr=0, dc=0,
                    manhattan=0, pred_object='floor', pred_type='walk',
                    start=1, type=1, end=1, consistent=1, success=1, invalid=False)
    return dict(defaults, **values)


class ManualReports(unittest.TestCase):
    def test_api_present(self):
        self.assertIsNotNone(importlib.util.find_spec('runtime.manual_reports'))

    def test_e12_conditional_denominator_and_condition_size(self):
        rows = [row('a','text'), row('b','text',object=0,position=0,joint=0),
                row('a','img_flat_line',object=1,position=0,joint=0,manhattan=1,dr=1),
                row('b','img_flat_line',object=0,position=1,joint=0)]
        tables, summary = report('E12',rows,{'a','b','entirely-missing'})
        cross = {r['condition']:r for r in tables['e2_cross_e1.csv']}
        self.assertEqual(cross['text']['position_also_correct'],1)
        self.assertEqual(cross['text']['joint_accuracy'],.5)
        self.assertEqual(cross['img_flat_line']['position_also_correct'],0)
        sizes = [r for r in tables['e2_by_size.csv'] if r['condition']=='text']
        self.assertEqual(sizes[0]['n_items'],2)
        self.assertEqual(sizes[0]['exact'],.5)
        effect = next(r for r in tables['e2_effects.csv'] if r['comparison']=='grid:flat')
        self.assertEqual(effect['missing_cases'],3)

    def test_off_by_one_share_excludes_parse_failures_like_reference(self):
        # score_e2.py: wrong = not exact and not parse_fail; the all-errors share keeps its own name.
        rows=[row('a','text',position=0,joint=0,manhattan=1,dr=1),
              row('b','text',position=0,joint=0,manhattan=None,dr=None,dc=None,invalid=True)]
        tables,_=report('E12',rows,{'a','b'})
        accuracy=next(r for r in tables['e2_accuracy.csv'] if r['condition']=='text')
        self.assertEqual(accuracy['off1_share_of_errors'],1)
        self.assertEqual((accuracy['off1_share_of_errors_ci_low'],accuracy['off1_share_of_errors_ci_high']),(1,1))
        self.assertEqual(accuracy['off1_share_all_errors'],.5)
        self.assertEqual((accuracy['off1_share_all_errors_ci_low'],accuracy['off1_share_all_errors_ci_high']),(0,1))
        self.assertEqual(accuracy['parse_fail'],1)
        for removed in ('off1_share_ci_low','off1_share_valid_coordinate_errors'):
            self.assertNotIn(removed,accuracy)
        coordinate=next(r for r in tables['e2_coordinate_errors.csv'] if r['condition']=='text')
        self.assertEqual(coordinate['off1_share_of_errors'],1)

    def test_e0_average_requires_four_matched_skins(self):
        skins = ['img_flat_line','img_flat_noline','img_warehouse_line','img_warehouse_noline']
        rows = [row('a',c,success=int(j==0)) for j,c in enumerate(skins)]
        rows += [row('b',skins[0],success=1)]
        tables,_=report('E0',rows,{'a','b'})
        avg=next(r for r in tables['e0_success.csv'] if r['condition']=='image_four_skin_average')
        self.assertEqual(avg['success'],.25)
        self.assertEqual(avg['n_items'],1)
        self.assertEqual(avg['missing_cases'],1)
        llm=next(r for r in tables['e0_score_ladder.csv'] if r['tier']=='text_model_text')
        self.assertIsNone(llm['mean'])
        self.assertEqual(llm['status'],'NOT_RUN')
        self.assertEqual(len(tables['e0_success_grid.csv']),45)

    def test_e3_conditions_confusion_combinations_and_missing_pair(self):
        rows=[row('a','image',type=0,pred_type='wall',start=0,end=1,joint=0,consistent=0),
              row('a','text'),row('b','image',pred_type='INVALID',type=0)]
        tables,_=report('E3',rows,{'a','b','c'})
        self.assertEqual(len(tables['e3_confusion.csv']),60)
        self.assertEqual(len(tables['e3_combos.csv']),16)
        image=next(r for r in tables['e3_type_acc.csv'] if r['condition']=='image' and r['true_type']=='ALL')
        text=next(r for r in tables['e3_type_acc.csv'] if r['condition']=='text' and r['true_type']=='ALL')
        self.assertEqual(image['type_acc'],0)
        self.assertEqual(text['type_acc'],1)
        paired=next(r for r in tables['e3_effects.csv'] if r['metric']=='type')
        self.assertEqual(paired['paired_cases'],1)
        self.assertEqual(paired['missing_cases'],2)
        conf=next(r for r in tables['e3_confusion_diff.csv'] if r['truth']=='walk' and r['pred']=='wall')
        self.assertEqual(conf['image_minus_text'],.5)

    def test_empty_output_has_null_rates(self):
        for task,filename in [('E0','e0_success.csv'),('E12','e2_accuracy.csv'),('E3','e3_type_acc.csv')]:
            tables,_=report(task,[],{'a'})
            self.assertTrue(tables[filename])
            self.assertTrue(all(r['mean'] is None for r in tables[filename]))

    def test_cluster_unit_board(self):
        rows=[row('a','text',success=1),row('b','text',success=0)]
        tables,_=report('E0',rows,{'a','b'})
        value=next(r for r in tables['e0_success.csv'] if r['condition']=='text')
        self.assertEqual(value['clusters'],2)
        self.assertEqual(value['low'],0)
        self.assertEqual(value['high'],1)

    def test_plots_use_report_tables_and_label_missing(self):
        from runtime.manual_plots import render_manual
        tables,_=report('E3',[],{'a'})
        with tempfile.TemporaryDirectory() as directory:
            paths=render_manual('E3',tables,Path(directory),'mock')
            self.assertIn('manual-charts.html',paths)
            text=(Path(directory)/'manual-charts.html').read_text()
            self.assertIn('MOCK',text)
            self.assertGreaterEqual(len(list(Path(directory).glob('*.svg'))),5)
            self.assertIn('NOT_RUN',(Path(directory)/'e3-score-ladder.svg').read_text())

if __name__=='__main__':unittest.main()

class AnalysisIntegration(unittest.TestCase):
    def _fixture(self, directory, task='E12'):
        import json
        root=Path(directory);(root/'data/public').mkdir(parents=True)
        (root/'data/public'/f'{task}.jsonl').touch()
        pub=[];ix={};truth={}
        for case in ('a','b'):
            sid=case+'__text';pub.append(dict(sample_id=sid,base_case_id=case,condition=dict(name='text',modality='text'),images=[],prompt='Offline test'))
            ix[sid]=dict(rows=['#####','#@__#','#__$#','#__.#','#####'],n=5,m=5,board_id=case,wall_family_id='shared',category='floor',d0=2,constructed=False)
            truth[sid]={'object':'floor','position':[2,3]}
        response=dict(run_id='chosen-run',model_id='FIXTURE',revision='rev',sample_id='a__text',repeat=0,source='real',response_status='COMPLETED',final=json.dumps(truth['a__text']),independent_final=True,output_tokens=12,input_tokens=30,elapsed_seconds=None)
        (root/'manifests').mkdir();(root/'manifests/e12-import-latest.json').write_text(json.dumps(dict(remote_state='STOPPED_BY_USER',snapshot_time='fixed-snapshot')))
        return root,pub,ix,truth,response

    def test_stopped_partial_repeats_and_runtime_missingness(self):
        import json
        from unittest.mock import patch
        from runtime import analysis
        with tempfile.TemporaryDirectory() as directory:
            root,pub,ix,truth,response=self._fixture(directory)
            repeated=dict(response,repeat=1)
            with patch.object(analysis,'ROOT',root),patch.object(analysis,'load_task',return_value=(pub,ix,truth)),patch.object(analysis,'load_responses',return_value=[response,repeated]):
                analysis.analyze('real','E12')
            dest=root/'reports/real/E12';value=json.loads((dest/'metrics.json').read_text())
            self.assertEqual(value['coverage']['observed_count'],1)
            self.assertEqual(value['execution_state'],'STOPPED_BY_USER')
            self.assertEqual(value['stability']['saved_repeats'],1)
            self.assertEqual(value['stability']['status'],'BLOCKED_PROVENANCE')
            self.assertIsNone(value['coverage']['formal_accuracy'])
            self.assertIsNone(value['runtime']['recorded_elapsed_seconds'])
            self.assertEqual(value['runtime']['elapsed_seconds_missing_count'],1)
            self.assertEqual(value['runtime']['input_tokens'],30)
            self.assertTrue((dest/'e2_cross_e1.csv').exists())
            self.assertTrue((dest/'manual-charts.html').exists())
            self.assertIn('chosen-run',(dest/'per-item.csv').read_text())

    def test_explicit_run_directory_all_tasks(self):
        from unittest.mock import patch
        from runtime import analysis
        with tempfile.TemporaryDirectory() as directory:
            root,pub,ix,truth,_=self._fixture(directory,'E3')
            with patch.object(analysis,'ROOT',root),patch.object(analysis,'load_task',return_value=(pub,ix,truth)),patch.object(analysis,'load_responses',return_value=[]) as loader:
                analysis.analyze('real','E3',run_id='my-e3')
            self.assertEqual(loader.call_args.args[0],root/'runs/formal/my-e3')
            text=(root/'reports/real/E3/runs/my-e3/examples/index.html').read_text()
            self.assertFalse((root/'reports/real/E3/metrics.json').exists())
            self.assertIn('未观察到错误',text)
            self.assertNotIn('对象对但坐标偏',text)

class E4AnalysisIntegration(unittest.TestCase):
    def test_strict_and_model_eye_families_are_separate(self):
        import json
        from unittest.mock import patch
        from runtime import analysis
        from soko_engine import Level
        board=['#####','#@__#','#__$#','#__.#','#####']
        actions='RRDDD';player=Level(board).player;boxes=Level(board).boxes;trajectory=[list(player)];level=Level(board)
        for action in actions:
            player,boxes,_=level.step(player,boxes,action);trajectory.append(list(player))
        pub=[];ix={};truth={};responses=[]
        for condition in ('image_ruler','text_ruler'):
            sid='case__'+condition;pub.append(dict(sample_id=sid,base_case_id='case',condition=dict(name=condition),images=[],prompt='Offline synthetic test'))
            ix[sid]=dict(rows=board,n=5,m=5,board_id='board',wall_family_id='wall',h=5,actions=actions,quota_level=1)
            truth[sid]={'trajectory':trajectory}
            responses.append(dict(source='mock',run_id='mock-e4',model_id='MOCK_FIXTURE',sample_id=sid,repeat=0,independent_final=True,final=json.dumps(truth[sid]),response_status='COMPLETED'))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'data/public').mkdir(parents=True);(root/'data/public/E4.jsonl').touch()
            with patch.object(analysis,'ROOT',root),patch.object(analysis,'load_task',return_value=(pub,ix,truth)),patch.object(analysis,'load_responses',return_value=responses):analysis.analyze('mock','E4')
            dest=root/'reports/mock/E4';value=json.loads((dest/'metrics.json').read_text())
            self.assertIn('strict_trajectory_exact',value['metrics'])
            self.assertIn('e4_manual',value)
            self.assertTrue((dest/'e4_curve_newerror.csv').exists())
            self.assertTrue((dest/'e4-manual.json').exists())
            self.assertTrue((dest/'e4-t5-by-length.svg').exists())
            self.assertTrue((dest/'e4-quota-level-1-robustness.json').exists())
            self.assertIsNone(value['coverage']['formal_accuracy'])
            self.assertIn('actions',(dest/'per-item.csv').read_text())
