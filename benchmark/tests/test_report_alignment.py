"""Report tables and figures aligned with the HTML v0.6 manual and the sokobench reference scorers."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime import analysis
from runtime.manual_reports import summarize_manual, d0_bin
from runtime.manual_plots import (render_manual, render_from_reports, load_report_tables, _e4_deviation_facets, _facet_lines,
                                  _e4_newerror_pooled, _e1_skin_facets)


def row(case, condition, **values):
    defaults = dict(sample_id=case+'__'+condition, base_case_id=case, board_id=case, wall_family_id='w',
                    condition=condition, n=6, k=1, p_star=2, d0=2, category='floor', true_type='walk',
                    object=1, position=1, joint=1, row=1, column=1, dr=0, dc=0, manhattan=0,
                    pred_object='floor', pred_type='walk', start=1, type=1, end=1, consistent=1,
                    success=1, invalid=False, outcome='success', dead_at=None, dead_type=None)
    return dict(defaults, **values)


def e2_row(case, condition, dr, dc, d0=2):
    """dr/dc None is a parse failure (score_e2.py pos is None)."""
    if dr is None:
        return row(case, condition, position=0, joint=0, row=0, column=0, dr=None, dc=None, manhattan=None, d0=d0, invalid=True)
    exact = int(dr == 0 and dc == 0)
    return row(case, condition, position=exact, joint=exact, row=int(dr == 0), column=int(dc == 0),
               dr=dr, dc=dc, manhattan=abs(dr)+abs(dc), d0=d0)


def export(directory, tables, source):
    """Write tables exactly as analysis.analyze does, provenance columns included."""
    for name, table in tables.items():
        exported = [dict(r, report_source=source, analysis_time='fixed', report_run_ids=['run'], report_model_ids=['model'],
                         execution_state='MOCK', task_formal_complete=False) for r in table]
        analysis.csv_write(Path(directory)/name, exported,
                           fields=None if exported else ['report_source', 'analysis_time', 'execution_state', 'task_formal_complete'])


def svgs(directory):
    return {p.name: p.read_text() for p in sorted(Path(directory).glob('*.svg'))}


class E2OffByOneShare(unittest.TestCase):
    def test_matches_reference_denominator_per_condition(self):
        errors = {'text': [(0, 0), (1, 0), (0, -1), (2, 1), (None, None), (None, None)],
                  'img_flat_line': [(0, 0), (0, 0), (3, 0), (None, None)],
                  'img_warehouse_line': [(0, 0), (None, None)]}
        rows = [e2_row(f'c{j}', condition, dr, dc) for condition, values in errors.items() for j, (dr, dc) in enumerate(values)]
        tables, _ = summarize_manual('E12', rows, {f'c{j}' for j in range(6)})
        accuracy = {r['condition']: r for r in tables['e2_accuracy.csv']}
        for condition, values in errors.items():
            with self.subTest(condition=condition):
                # score_e2.py: wrong = [d for d in rows if not d['exact'] and not d['parse_fail']]
                wrong = [(dr, dc) for dr, dc in values if dr is not None and (dr, dc) != (0, 0)]
                expected = sum(abs(dr)+abs(dc) == 1 for dr, dc in wrong)/len(wrong) if wrong else None
                everything = [(dr, dc) for dr, dc in values if (dr, dc) != (0, 0)]
                all_errors = sum(dr is not None and abs(dr)+abs(dc) == 1 for dr, dc in everything)/len(everything)
                self.assertAlmostEqual(accuracy[condition]['off1_share_of_errors'], expected)
                self.assertAlmostEqual(accuracy[condition]['off1_share_all_errors'], all_errors)
                self.assertEqual(accuracy[condition]['parse_fail'], sum(dr is None for dr, _ in values))
                self.assertEqual(accuracy[condition]['valid_coordinate_errors'], len(wrong))
        self.assertIsNone(accuracy['img_warehouse_line']['off1_share_of_errors'])


class E2DistanceBins(unittest.TestCase):
    def test_reference_bins_of_two_capped_at_sixteen(self):
        d0s = [0, 1, 2, 3, 5, 15, 16, 17, 22]
        rows = [e2_row(f'c{d0}', 'text', 0 if d0 % 3 else 1, 0, d0=d0) for d0 in d0s]
        tables, _ = summarize_manual('E12', rows, {f'c{d0}' for d0 in d0s})
        binned = {r['d0']: r for r in tables['e2_by_d0.csv'] if r['condition'] == 'text'}
        self.assertEqual(sorted(binned), list(range(0, 17, 2)))
        for bin_start, r in binned.items():
            members = [d0 for d0 in d0s if min(d0//2*2, 16) == bin_start]
            with self.subTest(bin=bin_start):
                self.assertEqual(r['n_items'], len(members))
                self.assertAlmostEqual(r['exact'], sum(1 for d0 in members if d0 % 3)/len(members) if members else None)
        self.assertEqual(binned[16]['d0_bin'], '16+')
        self.assertEqual(binned[2]['d0_bin'], '2-3')
        self.assertEqual(binned[16]['n_items'], 3)
        self.assertEqual([d0_bin(d) for d in (0, 1, 15, 16, 30)], [0, 0, 14, 16, 16])
        raw = {r['d0']: r for r in tables['e2_by_d0_raw.csv'] if r['condition'] == 'text'}
        self.assertEqual(sorted(raw), list(range(23)))
        self.assertEqual(raw[22]['n_items'], 1)
        self.assertEqual(raw[4]['n_items'], 0)

    def test_figure_uses_binned_table(self):
        rows = [e2_row('a', 'text', 0, 0, d0=17)]
        tables, _ = summarize_manual('E12', rows, {'a'})
        with tempfile.TemporaryDirectory() as directory:
            render_manual('E12', tables, Path(directory), 'mock')
            text = (Path(directory)/'e2-by-d0.svg').read_text()
        self.assertIn('16+', text)
        self.assertIn('bins of 2', text)


class E0OutcomeTables(unittest.TestCase):
    def test_long_outcomes_do_not_claim_wide_filename(self):
        rows = [row('a', 'text', success=0, outcome='deadlock', dead_at=3, dead_type='wall'), row('b', 'text')]
        tables, _ = summarize_manual('E0', rows, {'a', 'b'})
        self.assertNotIn('e0_outcomes.csv', tables)
        long = [r for r in tables['e0_outcomes_long.csv'] if r['condition'] == 'text']
        self.assertEqual({r['outcome']: r['count'] for r in long},
                         dict(success=1, deadlock=1, unfinished=0, no_push=0, no_output=0))
        with tempfile.TemporaryDirectory() as directory:
            render_manual('E0', tables, Path(directory), 'mock')
            self.assertIn('deadlock: 1', (Path(directory)/'e0-outcome-stacks.svg').read_text())


class E0OutcomeColumns(unittest.TestCase):
    def test_wide_table_follows_reference_score_py(self):
        import csv
        from collections import Counter, defaultdict
        outcomes = ('success', 'deadlock', 'unfinished', 'no_push', 'no_output')
        rows = [dict(model='M', condition=c, outcome=o, dead_at=2 if o == 'deadlock' else None,
                     dead_type=t if o == 'deadlock' else None, first_deadlock_step_known=True)
                for c, spec in (('text', [('success', None), ('deadlock', 'wall'), ('deadlock', 'corner'), ('no_push', None)]),
                                ('img_warehouse_line', [('deadlock', 'freeze'), ('no_output', None), ('unfinished', None)]))
                for o, t in spec]
        rows[-1]['outcome_status'] = 'ORACLE_LIMIT_ASSUMED_SOLVABLE'
        with tempfile.TemporaryDirectory() as directory:
            analysis.e0_outcomes(rows, Path(directory))
            with (Path(directory)/'e0_outcomes.csv').open(encoding='utf-8-sig') as f:
                table = list(csv.DictReader(f))
        self.assertEqual(list(table[0])[:8], ['model', 'condition', *outcomes, 'deadlock_types'])
        # E0/score.py: oc[(model, condition)][outcome] += 1; rate = c[o] / sum(c.values()); Counter of truthy dead_type.
        oc = defaultdict(Counter)
        for d in rows: oc[(d['model'], d['condition'])][d['outcome']] += 1
        for r in table:
            key = (r['model'], r['condition'])
            with self.subTest(key=key):
                for o in outcomes:
                    self.assertAlmostEqual(float(r[o]), oc[key][o]/sum(oc[key].values()))
                self.assertEqual(json.loads(r['deadlock_types']),
                                 dict(Counter(d['dead_type'] for d in rows if (d['model'], d['condition']) == key and d['dead_type'])))
        image = next(r for r in table if r['condition'] == 'img_warehouse_line')
        self.assertEqual((image['total'], image['no_output_count'], image['unfinished_count'], image['oracle_limit_unfinished_count']), ('3', '1', '1', '1'))


class E4DeviationFacets(unittest.TestCase):
    def curve(self, model, condition, h, t, mean):
        return dict(model=model, condition=condition, h=h, t=t, mean=mean, low=None, high=None)

    def test_vlm_only_leaves_text_only_facet_not_run(self):
        rows = [self.curve('VLM', c, h, t, .1*t) for c in ('image_ruler', 'text_ruler') for h in (5, 10, 15, 20) for t in range(1, h+1)]
        facets = _e4_deviation_facets(rows)
        self.assertEqual([label.split(' ')[0] for label, _ in facets], ['image', 'text', 'text-only'])
        image, text, text_only = (facet_rows for _, facet_rows in facets)
        self.assertEqual({r['series'] for r in image}, {'length 5', 'length 10', 'length 15', 'length 20'})
        self.assertTrue(all(r['condition'] == 'text_ruler' for r in text))
        self.assertEqual(text_only, [])
        svg = _facet_lines('E4', facets, 't', 'mean', 'series', False, 'note')
        self.assertEqual(svg.count('NOT_RUN / no eligible rows'), 1)
        self.assertIn('text-only model', svg)
        self.assertIn('length 20', svg)

    def test_text_only_model_needs_a_role(self):
        vlm = [self.curve('VLM', c, 5, 1, .5) for c in ('image_ruler', 'text_ruler')]
        llm = [self.curve('LLM', 'text_ruler', 5, 1, .2)]
        facets = dict((label.split(' ')[0], rows) for label, rows in _e4_deviation_facets(vlm+llm, {'LLM': 'pure_text'}))
        self.assertEqual([r['model'] for r in facets['text-only']], ['LLM'])
        self.assertEqual([r['model'] for r in facets['text']], ['VLM'])
        self.assertEqual({r['series'] for r in facets['image']}, {'VLM length 5'})
        confirmed = [dict(llm[0], model_role='pure_text', role_confirmed=True)]
        facets = dict((label.split(' ')[0], rows) for label, rows in _e4_deviation_facets(vlm+confirmed))
        self.assertEqual([r['model'] for r in facets['text-only']], ['LLM'])
        unknown = _e4_deviation_facets(vlm+llm)
        self.assertEqual(len(unknown), 4)
        self.assertIn('unconfirmed', unknown[3][0])
        self.assertEqual(unknown[2][1], [])


class ManualFigureLists(unittest.TestCase):
    def test_e1_size_figure_one_line_per_skin(self):
        rows = [dict(condition=c, n=n, accuracy=.5, low=None, high=None)
                for c in ('img_flat_line', 'img_warehouse_line_ruler', 'text', 'text_ruler') for n in (6, 8)]
        facets = _e1_skin_facets(rows)
        self.assertEqual([label for label, _ in facets], ['image, no row/column numbers', 'image, with row/column numbers'])
        self.assertEqual({r['series'] for r in facets[0][1]}, {'flat · grid'})
        self.assertEqual({r['series'] for r in facets[1][1]}, {'warehouse · grid (main skin)'})
        self.assertFalse(any(r['condition'].startswith('text') for _, rs in facets for r in rs))

    def test_e1_and_e2_render_separately(self):
        rows = [e2_row('a', 'img_flat_line', 1, 0), e2_row('b', 'img_warehouse_noline', -1, 2), e2_row('a', 'img_flat_line_ruler', 3, 0),
                e2_row('a', 'text', 0, 0), e2_row('b', 'text', None, None)]
        tables, _ = summarize_manual('E12', rows, {'a', 'b'})
        with tempfile.TemporaryDirectory() as e1, tempfile.TemporaryDirectory() as e2:
            e1_paths = render_manual('E1', tables, Path(e1), 'mock'); e2_paths = render_manual('E2', tables, Path(e2), 'mock')
            self.assertEqual(e1_paths[-1], 'manual-charts-e1.html'); self.assertEqual(e2_paths[-1], 'manual-charts-e2.html')
            self.assertTrue(all(name.startswith('e1-') for name in e1_paths[:-1]))
            self.assertTrue(all(name.startswith('e2-') for name in e2_paths[:-1]))
            self.assertIn('(main skin)', (Path(e1)/'e1-confusion-img_warehouse_line.svg').read_text())
            rows_svg = (Path(e2)/'e2-signed-row-errors.svg').read_text()
        # Image without ruler pools both no-ruler skins (2 valid records); the ruler condition is excluded.
        self.assertIn('image, no row/column numbers (4 skins pooled)', rows_svg)
        self.assertEqual(rows_svg.count('valid coordinate records=2'), 1)
        self.assertEqual(rows_svg.count('valid coordinate records=1'), 1)
        for name in ('e2-signed-column-errors.svg', 'e2-signed-row-errors-by-condition.svg', 'e2-by-d0.svg', 'e2-by-size.svg'):
            self.assertIn(name, e2_paths)

    def test_e4_newerror_pools_lengths_and_marks_slope(self):
        curves = [dict(model='VLM', condition=c, h=h, t=t, mean=.1, low=None, high=None)
                  for c in ('image_ruler', 'text_ruler') for h in (None, 5) for t in (1, 2)]
        slopes = [dict(model='VLM', condition='image_ruler', metric='new_error_logistic_t_coefficient', coef_t=.25, ci_low=.1, ci_high=.4, status='ESTIMATED'),
                  dict(model='VLM', condition='image_ruler', metric='deviation_drift_OLS_t_coefficient', coef_t=9, ci_low=None, ci_high=None, status='ESTIMATED')]
        series, notes = _e4_newerror_pooled(curves, slopes)
        self.assertTrue(all(r['h'] is None for r in series))
        self.assertEqual({r['series'] for r in series}, {'image (VLM) · image_ruler', 'text (VLM) · text_ruler'})
        self.assertEqual(notes, ['image (VLM) · image_ruler: logistic new_error ~ t + length, coef_t=0.25, 95% CI [0.1, 0.4], ESTIMATED'])
        self.assertIn('NOT_RUN', _e4_newerror_pooled(curves, [])[1][0])


def e4_fixture():
    from soko_engine import Level
    board = ['#####', '#@__#', '#__$#', '#__.#', '#####']
    actions = 'RRDDD'; level = Level(board); player, boxes = level.player, level.boxes; trajectory = [list(player)]
    for action in actions:
        player, boxes, _ = level.step(player, boxes, action); trajectory.append(list(player))
    pub = []; ix = {}; truth = {}; responses = []
    for condition in ('image_ruler', 'text_ruler'):
        for case, wrong in (('one', False), ('two', True)):
            sid = case+'__'+condition
            pub.append(dict(sample_id=sid, base_case_id=case, condition=dict(name=condition), images=[], prompt='Offline synthetic test'))
            ix[sid] = dict(rows=board, n=5, m=5, board_id=case, wall_family_id='wall', h=5, actions=actions, quota_level=1)
            truth[sid] = {'trajectory': trajectory}
            answer = [trajectory[0]]+[[r, c+1] for r, c in trajectory[1:]] if wrong else trajectory
            responses.append(dict(source='mock', run_id='mock-e4', model_id='MOCK_FIXTURE', sample_id=sid, repeat=0,
                                  independent_final=True, final=json.dumps({'trajectory': answer}), response_status='COMPLETED'))
    return pub, ix, truth, responses


class PlotsFromReportCsvs(unittest.TestCase):
    def assert_same_figures(self, task, tables, source):
        with tempfile.TemporaryDirectory() as reports, tempfile.TemporaryDirectory() as memory, tempfile.TemporaryDirectory() as from_csv:
            export(reports, tables, source)
            render_manual(task, tables, Path(memory), source)
            render_from_reports(task, reports, from_csv)
            self.assertTrue(svgs(memory))
            self.assertEqual(svgs(memory), svgs(from_csv))
            self.assertIn('MOCK' if source == 'mock' else 'SAVED OBSERVATIONS', (Path(from_csv)/'manual-charts.html').read_text())

    def test_e0_e12_e3_csv_figures_equal_in_memory_figures(self):
        e0 = [row('a', c, success=int(c == 'text'), outcome='success' if c == 'text' else 'deadlock',
                  dead_at=None if c == 'text' else 2, dead_type=None if c == 'text' else 'corner', n=8, k=2, p_star=3)
              for c in ('img_warehouse_line', 'img_flat_line', 'text')]
        e12 = [e2_row('a', 'text', 0, 0, d0=3), e2_row('b', 'text', 1, 0, d0=17), e2_row('a', 'img_flat_line', None, None),
               e2_row('b', 'img_flat_line', 0, -2, d0=5)]
        e3 = [row('a', 'image', type=0, pred_type='wall', start=0), row('a', 'text'), row('b', 'text', true_type='push', pred_type='INVALID', type=0)]
        for task, rows, source in (('E0', e0, 'mock'), ('E12', e12, 'real'), ('E3', e3, 'mock')):
            with self.subTest(task=task):
                tables, _ = summarize_manual(task, rows, {'a', 'b'})
                self.assert_same_figures(task, tables, source)
        tables, _ = summarize_manual('E12', e12, {'a', 'b'})
        with tempfile.TemporaryDirectory() as reports, tempfile.TemporaryDirectory() as memory, tempfile.TemporaryDirectory() as split:
            export(reports, tables, 'real')
            render_manual('E12', tables, Path(memory), 'real')
            for script in ('plot_e1.py', 'plot_e2.py'):
                done = subprocess.run([sys.executable, '-B', str(ROOT/'scripts'/script), reports, '--out', split], capture_output=True, text=True, cwd=split)
                self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(svgs(memory), svgs(split))
            self.assertTrue((Path(split)/'manual-charts-e1.html').exists() and (Path(split)/'manual-charts-e2.html').exists())

    def test_e4_analysis_figures_reproduce_from_csvs_and_cli(self):
        pub, ix, truth, responses = e4_fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'data/public').mkdir(parents=True); (root/'data/public/E4.jsonl').touch()
            with patch.object(analysis, 'ROOT', root), patch.object(analysis, 'load_task', return_value=(pub, ix, truth)), \
                    patch.object(analysis, 'load_responses', return_value=responses):
                analysis.analyze('mock', 'E4')
            dest = root/'reports/mock/E4'
            figure = (dest/'e4-curve-deviation.svg').read_text()
            for label in ('image (VLM', 'text (VLM', 'text-only model', 'length 5'):
                self.assertIn(label, figure)
            self.assertEqual(figure.count('NOT_RUN / no eligible rows'), 1)
            out = root/'replot'
            done = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/plot_e4.py'), str(dest), '--out', str(out)],
                                  capture_output=True, text=True, cwd=directory)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn('e4-curve-deviation.svg', done.stdout)
            original = {name: text for name, text in svgs(dest).items() if (out/name).exists()}
            self.assertEqual(set(original), set(svgs(out)))
            self.assertEqual(original, svgs(out))
            roles = render_from_reports('E4', dest, root/'roles', model_roles={'MOCK_FIXTURE': 'pure_text'})
            self.assertIn('e4-curve-deviation.svg', roles)

    def test_missing_csv_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_report_tables('E0', directory)


if __name__ == '__main__':
    unittest.main()
