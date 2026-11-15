"""Owned-run analysis regressions: temporary evidence, no model/network imports."""
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from runtime import analysis
from runtime.common import PROTOCOL, fingerprint, read_json, sha, write_json, write_jsonl
from runtime.run_plan import stability_selected


class AnalysisRunIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        sid = next('fixture-' + str(i) for i in range(1000) if stability_selected('fixture-' + str(i)))
        self.public = [self.question(sid), self.question('unselected')]
        self.index = {q['sample_id']: dict(sample_id=q['sample_id'], board_id=q['base_case_id'],
                      wall_family_id='family', n=4, rows=['####', '#@.#', '#..#', '####'],
                      action='D') for q in self.public}
        self.truth = {q['sample_id']: dict(start=[2, 2], type='walk', end=[3, 2]) for q in self.public}
        write_jsonl(self.root / 'data/public/E3.jsonl', self.public)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(analysis, 'ROOT', self.root))
        stack.enter_context(patch.object(analysis, 'load_task', return_value=(self.public, self.index, self.truth)))
        # Real scoring and denominators remain live. Presentation is unrelated to
        # these identity checks and would create unnecessary plotting work.
        stack.enter_context(patch('runtime.manual_reports.summarize_manual', return_value=({}, {})))
        stack.enter_context(patch('runtime.manual_plots.render_manual', return_value={}))
        stack.enter_context(patch('runtime.visual_reports.render'))
        stack.enter_context(patch.object(analysis, 'examples'))

    @staticmethod
    def question(sid):
        return dict(sample_id=sid, task='E3', protocol_id=PROTOCOL, base_case_id=sid,
                    condition=dict(name='text', modality='text', skin=None, line=None,
                                   ruler=False, assistance=None), prompt='A fixed fixture question.',
                    images=[], max_new_tokens=dict(instruct=1024, thinking=16384))

    def make_run(self, parent='output-a', model='model-a', repeats=(0,)):
        directory = self.root / parent / 'same-name'
        q = self.public[0]
        items = [dict(task='E3', sample_id=q['sample_id'], repeat=r) for r in repeats]
        manifest = dict(source='real', execution_enabled=True, run_id='same-name',
                        model_id=model, revision='pinned-revision',
                        plan=dict(task='E3', model_id=model, items=items),
                        inputs=[dict(i, protocol_id=PROTOCOL, public_fingerprint=fingerprint(q)) for i in items])
        write_json(directory / 'run-manifest.json', manifest)
        for repeat in repeats:
            row = dict(source='real', run_id='same-name', model_id=model,
                       revision='pinned-revision', sample_id=q['sample_id'], repeat=repeat,
                       response_status='COMPLETED', final=json.dumps(self.truth[q['sample_id']]),
                       independent_final=True, input_fingerprint=fingerprint(q),
                       input_manifest_version=PROTOCOL)
            write_json(self.raw_path(directory, repeat), row)
        return directory

    @staticmethod
    def raw_path(directory, repeat=0):
        location = directory if repeat == 0 else directory / f'repeat-{repeat}'
        return location / 'raw/fixture.json'

    def reports(self):
        return [read_json(p) for p in sorted((self.root / 'reports').rglob('metrics.json'))]

    def test_complete_subset_has_selected_accuracy_but_no_task_formal_score(self):
        directory = self.make_run()
        analysis.analyze('real', 'E3', run_directory=directory)
        report = self.reports()[0]
        self.assertEqual(report['coverage']['expected_count'], 1)
        self.assertEqual(report['coverage']['observed_count'], 1)
        self.assertEqual(report['coverage']['selected_run_accuracy'], 1)
        self.assertIsNone(report['coverage']['formal_accuracy'])
        self.assertEqual(report['metrics']['type']['selected_run_accuracy'], 1)
        self.assertIsNone(report['metrics']['type']['formal_accuracy'])
        self.assertFalse(report['task_full_quota'])
        self.assertEqual(report['execution_state'], 'SUBSET_RESPONSES_SAVED')
        self.assertNotEqual(report['interpretation'], '完整正式成绩')

    def test_manifest_and_raw_identity_mismatch_rejected_before_report(self):
        directory = self.make_run()
        path = self.raw_path(directory)
        original = read_json(path)
        for field in ('run_id', 'model_id', 'revision', 'input_fingerprint', 'input_manifest_version'):
            with self.subTest(field=field):
                write_json(path, dict(original, **{field: 'wrong-identity'}))
                with self.assertRaisesRegex(ValueError, 'IDENTITY_MISMATCH'):
                    analysis.analyze('real', 'E3', run_directory=directory)
                self.assertFalse((self.root / 'reports').exists())
        write_json(path, original)

    def test_same_run_name_in_two_roots_keeps_both_model_reports(self):
        first = self.make_run('output-a', 'model-a')
        second = self.make_run('output-b', 'model-b')
        for directory in (first, second):
            analysis.analyze('real', 'E3', run_directory=directory)
        reports = self.reports()
        self.assertEqual(len(reports), 2)
        self.assertEqual({r['analysis_provenance']['model_ids'][0] for r in reports}, {'model-a', 'model-b'})
        self.assertEqual({r['analysis_provenance']['run_directory'] for r in reports},
                         {'output-a/same-name', 'output-b/same-name'})

    def test_extra_repeats_do_not_change_main_denominator_or_mutate_raw(self):
        directory = self.make_run(repeats=(0, 1, 2))
        for repeat in (1, 2):
            path = self.raw_path(directory, repeat)
            write_json(path, dict(read_json(path), final='a retained parse error'))
        evidence = {str(p): sha(p) for p in directory.rglob('*') if p.is_file()}
        analysis.analyze('real', 'E3', run_directory=directory)
        report = self.reports()[0]
        self.assertEqual(report['coverage']['expected_count'], 1)
        self.assertEqual(report['coverage']['observed_count'], 1)
        self.assertEqual(report['metrics']['type']['selected_run_accuracy'], 1)
        self.assertEqual(report['real_model_generations'], 3)
        self.assertEqual(report['stability']['saved_repeats'], 2)
        self.assertEqual(evidence, {str(p): sha(p) for p in directory.rglob('*') if p.is_file()})


if __name__ == '__main__':
    unittest.main()
