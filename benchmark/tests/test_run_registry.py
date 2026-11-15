import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime import workflow
from runtime.common import write_json


class RunRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        write_json(self.root / 'configs/run-scope.json', {'runtime_enabled': False})

    def make_run(self, directory, run_id='run-a', model='model-a', items=None):
        directory = directory / run_id
        items = items or [{'task': 'E0', 'sample_id': 'a', 'repeat': 0},
                          {'task': 'E0', 'sample_id': 'b', 'repeat': 0},
                          {'task': 'E0', 'sample_id': 'a', 'repeat': 1},
                          {'task': 'E0', 'sample_id': 'a', 'repeat': 2}]
        write_json(directory / 'run-manifest.json', dict(run_id=run_id, source='real',
                   execution_enabled=True, model_id=model, revision='rev',
                   plan=dict(task='E0', model_id=model, items=items), inputs=items))
        return directory

    def save(self, directory, sample='a', repeat=0, name=None, model='model-a', run_id=None):
        dest = directory if repeat == 0 else directory / f'repeat-{repeat}'
        row = dict(run_id=run_id or directory.name, model_id=model, revision='rev',
                   sample_id=sample, repeat=repeat, source='real', response_status='COMPLETED')
        write_json(dest / 'raw' / (name or sample + '.json'), row)

    def discover(self, **kwargs):
        from runtime.run_registry import discover_runs
        return discover_runs(self.root, **kwargs)

    def test_default_discovery_is_read_only_and_keeps_repeats_separate(self):
        directory = self.make_run(self.root / 'runs/formal')
        self.save(directory)
        self.save(directory, repeat=1)
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*'))
        result = self.discover()
        self.assertIsNone(result['active_run'])
        run = result['runs'][0]
        self.assertEqual((run['main']['saved'], run['main']['planned'], run['main']['missing']), (1, 2, 1))
        self.assertEqual((run['stability']['saved'], run['stability']['planned']), (1, 2))
        self.assertEqual(run['dispatch_status'], 'STOPPED_BY_SCOPE')
        self.assertEqual(run['analysis_status'], 'NOT_CHECKED')
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*')))

    def test_registered_external_root_surfaces_and_explicit_pointer_selects(self):
        from runtime.run_registry import register_run
        directory = self.make_run(self.root / 'external')
        register_run(self.root, directory)
        result = self.discover()
        self.assertEqual(result['active_run_directory'], str(directory))
        self.assertEqual(result['active_run']['run_id'], directory.name)
        self.assertEqual(len(result['runs']), 1)

    def test_same_id_across_paths_and_models_is_never_summed_or_selected(self):
        a = self.make_run(self.root / 'one')
        b = self.make_run(self.root / 'two', model='model-b')
        self.save(a)
        self.save(b, model='model-b')
        result = self.discover(output_roots=[self.root / 'one', self.root / 'two'])
        self.assertIsNone(result['active_run'])
        self.assertEqual([x['main']['saved'] for x in result['runs']], [1, 1])
        chosen = self.discover(run_directory=b, output_roots=[self.root / 'one'])
        self.assertEqual(chosen['active_run']['model_id'], 'model-b')

    def test_duplicate_or_mixed_records_surface_invalid_without_double_counting(self):
        directory = self.make_run(self.root / 'runs/formal')
        self.save(directory)
        self.save(directory, name='duplicate.json')
        run = self.discover()['runs'][0]
        self.assertEqual(run['status'], 'INVALID_RUN')
        self.assertIn('DUPLICATE', run['error'])
        (directory / 'raw/duplicate.json').unlink()
        self.save(directory, sample='b', model='different')
        self.assertIn('IDENTITY_MISMATCH', self.discover()['runs'][0]['error'])

    def test_completed_raw_is_responses_saved_and_unknown_events_preserved(self):
        directory = self.make_run(self.root / 'runs/formal', items=[{'task':'E0','sample_id':'a','repeat':0}])
        self.save(directory)
        write_json(self.root / 'configs/run-scope.json', {'runtime_enabled': True})
        self.assertEqual(self.discover()['runs'][0]['status'], 'RESPONSES_SAVED')
        self.assertEqual(self.discover()['runs'][0]['analysis_status'], 'NOT_CHECKED')
        (directory / 'raw/a.json').unlink()
        (directory / 'events.jsonl').write_text(json.dumps({'event':'STARTED','sample_id':'a','repeat':0})+'\n')
        self.assertEqual(self.discover()['runs'][0]['dispatch_status'], 'UNKNOWN_AFTER_DISPATCH')
        self.assertIn('STARTED', (directory / 'events.jsonl').read_text())

    def test_explicit_directory_validation_and_portable_paths(self):
        directory = self.make_run(self.root / 'portable')
        result = self.discover(run_directory=directory.relative_to(self.root))
        self.assertEqual(result['active_run_directory'], str(directory))
        with self.assertRaisesRegex(ValueError, 'RUN_MANIFEST_REQUIRED'):
            self.discover(run_directory=self.root / 'missing')

    def test_configured_roots_overlap_without_duplicate_paths(self):
        directory = self.make_run(self.root / 'configured')
        write_json(self.root / 'configs/run-scope.json',
                   {'runtime_enabled': False, 'output_root': 'configured'})
        result = self.discover(output_roots=[self.root / 'configured', directory])
        self.assertEqual(len(result['runs']), 1)
        self.assertEqual(result['runs'][0]['directory'], str(directory))

    def test_unknown_dispatch_remains_visible_under_global_stop(self):
        directory = self.make_run(self.root / 'runs/formal')
        (directory / 'events.jsonl').write_text(json.dumps(
            {'event': 'UNKNOWN', 'sample_id': 'a', 'repeat': 0}) + '\n')
        run = self.discover()['runs'][0]
        self.assertEqual(run['dispatch_status'], 'STOPPED_BY_SCOPE')
        self.assertEqual(run['observed_dispatch_status'], 'UNKNOWN_AFTER_DISPATCH')
        self.assertEqual(run['unknown_after_dispatch'], [{'sample_id': 'a', 'repeat': 0}])

    def test_workflow_surfaces_new_run_without_changing_legacy_denominators(self):
        directory = self.make_run(self.root / 'runs/formal')
        self.save(directory)
        with patch.object(workflow, 'ROOT', self.root), patch.object(workflow, 'load_task', return_value=([], {}, {})):
            status = workflow.status()
        self.assertEqual(status['planned_unique_inputs'], 5085)
        self.assertEqual(status['runs'][0]['main']['saved'], 1)
        self.assertFalse((self.root / 'status.json').exists())


if __name__ == '__main__':
    unittest.main()
