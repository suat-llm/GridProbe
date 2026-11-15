"""Entire execution suite uses temporary files and injected fake backends."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import local_runner as runner
from runtime.common import PROTOCOL, fingerprint, sha, write_json
from runtime.records import event
from runtime.run_plan import THINKING_MODEL, build_run_plan


def text_question(sid='sample-0'):
    return dict(sample_id=sid, task='E4', protocol_id='sokostate-html-v06-1', base_case_id=sid,
                condition=dict(name='text_ruler', modality='text', skin=None, line=None, ruler=True, assistance=None),
                prompt='Fixed text question.', images=[], max_new_tokens=dict(instruct=1024, thinking=16384))


class FakeBackend:
    def __init__(self, *, error=None, status='COMPLETED', missing_metadata=False):
        self.calls = []
        self.loads = 0
        self.error = error
        self.status = status
        self.missing_metadata = missing_metadata

    def load(self):
        self.loads += 1

    def generate(self, q, stage, repeat):
        self.calls.append((q['sample_id'], stage, repeat))
        if self.error:
            raise self.error
        result = dict(response_status=self.status, raw='bad answer retained', final='bad answer retained',
                      final_text='bad answer retained', thinking='', finish_reason='eos', truncated=False,
                      model_id=THINKING_MODEL, revision='fixed-revision', actual_generation={'max_new_tokens': 16384},
                      output_tokens=7, input_tokens=20, visual_tokens=0, processed_image_sizes=[],
                      image_grid_thw=[], seed=123, elapsed_seconds=.01)
        if self.missing_metadata:
            result.pop('visual_tokens')
        return result


class LocalRunner(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / 'configuration'
        self.config.mkdir()
        self.output = self.root / 'output'
        self.lock = self.root / 'global-worker.lock'
        self.benchmark = self.root / 'benchmark'
        self.benchmark.mkdir()
        (self.benchmark / 'frozen-input.txt').write_text('fixed input')
        self.freeze = self.root / 'active-freeze.json'
        write_json(self.freeze, dict(fingerprint='fixed-freeze', files={'frozen-input.txt': sha(self.benchmark / 'frozen-input.txt')}))
        self.scope = dict(runtime_enabled=True, stop_requested=False, explicit_user_resume=True,
                          offline_passed=True, preflight_passed=True, deployment_verified=True, allowed_tasks=['E4'])
        self.write_scope(self.scope)
        write_json(self.config / 'model.e12-thinking.resolved.json',
                   dict(model_id=THINKING_MODEL, revision='fixed-revision', generation={'do_sample': True},
                        checkpoint_metadata_hashes={'config.json': 'fixture-only'}))
        self.questions = [text_question()]
        self.plan = build_run_plan('E4', self.questions, {'sample-0': {'board_id': 'b0'}})
        self.backend = FakeBackend()
        self.factory_calls = 0

    def write_scope(self, scope):
        write_json(self.config / 'run-scope.json', scope)

    def factory(self, config):
        self.factory_calls += 1
        return self.backend

    def execute(self, **kwargs):
        values = dict(run_id='new-explicit-run', output_root=self.output, config_root=self.config,
                      backend_factory=self.factory, lock_path=self.lock, input_freeze_path=self.freeze)
        values.update(kwargs)
        with patch.object(runner, 'ROOT', self.benchmark):
            return runner.execute_plan(self.plan, self.questions, **values)

    @property
    def directory(self):
        return self.output / 'new-explicit-run'

    def test_each_resume_flag_is_required_before_factory_or_model_import(self):
        for key in ('runtime_enabled', 'stop_requested', 'explicit_user_resume', 'offline_passed', 'preflight_passed', 'deployment_verified'):
            for value in (None, 0 if key != 'stop_requested' else True):
                with self.subTest(key=key, value=value):
                    scope = dict(self.scope, **{key: value})
                    self.write_scope(scope)
                    with self.assertRaisesRegex(ValueError, 'USER_STOP'):
                        self.execute()
        self.assertEqual(self.factory_calls, 0)
        self.assertFalse(self.output.exists())
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('transformers', sys.modules)

    def test_saved_invalid_quality_answer_is_atomic_and_never_retried(self):
        first = self.execute()
        raw = list(self.directory.glob('raw/*.json'))
        self.assertEqual(len(raw), 1)
        record = json.loads(raw[0].read_text())
        self.assertEqual(record['final'], 'bad answer retained')
        self.assertEqual(record['input_manifest_version'], 'sokostate-html-v06-1')
        self.assertEqual(record['attempt'], 1)
        self.assertEqual(record['input_freeze_sha256'], sha(self.freeze))
        self.assertEqual(record['run_manifest_sha256'], sha(self.directory / 'run-manifest.json'))
        second = self.execute()
        self.assertEqual(first['new_generations'], 1)
        self.assertEqual(second['new_generations'], 0)
        self.assertEqual(second['skipped'], 1)
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual(self.factory_calls, 1)
        events = [json.loads(line)['event'] for line in (self.directory / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events, ['STARTED', 'SAVED'])

    def test_unknown_after_dispatch_blocks_new_factory_and_blind_resume(self):
        self.backend.error = TimeoutError('fixture interruption')
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'UNKNOWN_AFTER_DISPATCH'):
            self.execute()
        self.backend.error = None
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'UNKNOWN_AFTER_DISPATCH'):
            self.execute()
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual(self.factory_calls, 1)
        events = [json.loads(line)['event'] for line in (self.directory / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events, ['STARTED', 'UNKNOWN'])

    def test_started_without_saved_raw_blocks_and_torn_event_blocks(self):
        self.execute()
        raw = next(self.directory.glob('raw/*.json'))
        raw.unlink()
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'SAVED_EVENT_WITHOUT'):
            self.execute()
        (self.directory / 'events.jsonl').write_text('{torn')
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'UNREADABLE_EVENT_LOG'):
            self.execute()
        self.assertEqual(len(self.backend.calls), 1)

    def test_atomic_raw_recovers_missing_saved_event_without_regeneration(self):
        self.execute()
        path = self.directory / 'events.jsonl'
        path.write_text(path.read_text().splitlines()[0] + '\n')
        result = self.execute()
        self.assertEqual(result['new_generations'], 0)
        events = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(events[-1]['event'], 'SAVED')
        self.assertIn('atomic terminal raw', events[-1]['recovery'])
        self.assertEqual(len(self.backend.calls), 1)

    def test_global_lock_blocks_another_output_root(self):
        with runner.worker_lock(self.lock, {'run_id': 'other-owner'}):
            with self.assertRaisesRegex(RuntimeError, 'GLOBAL_WORKER_ALREADY_RUNNING'):
                self.execute(output_root=self.root / 'second-output')
        self.assertEqual(self.factory_calls, 0)
        self.execute()
        self.assertEqual(len(self.backend.calls), 1)

    def test_freeze_and_existing_ownership_cannot_be_changed(self):
        (self.benchmark / 'frozen-input.txt').write_text('modified')
        with self.assertRaisesRegex(ValueError, 'FROZEN_INPUT_CHANGED'):
            self.execute()
        self.assertEqual(self.factory_calls, 0)
        (self.benchmark / 'frozen-input.txt').write_text('fixed input')
        self.directory.mkdir(parents=True)
        (self.directory / 'legacy.txt').write_text('owned elsewhere')
        with self.assertRaisesRegex(ValueError, 'EXISTING_RUN_DIRECTORY_UNOWNED'):
            self.execute()
        self.assertEqual((self.directory / 'legacy.txt').read_text(), 'owned elsewhere')
        with self.assertRaisesRegex(ValueError, 'RESERVED_RUN_OWNERSHIP'):
            self.execute(run_id='qwen-thinking-e12-formal-v1')

    def test_model_manifest_and_immutable_plan_identity(self):
        self.execute()
        manifest = json.loads((self.directory / 'run-manifest.json').read_text())
        self.assertEqual(manifest['revision'], 'fixed-revision')
        self.assertEqual(manifest['generation_by_task']['E4']['max_new_tokens'], 16384)
        self.assertEqual(manifest['input_freeze_sha256'], sha(self.freeze))
        self.assertEqual(manifest['inputs'][0]['public_fingerprint'], fingerprint(self.questions[0]))
        self.assertEqual(manifest['inputs'][0]['protocol_id'], 'sokostate-html-v06-1')
        self.plan['selection']['limit'] = 99
        with self.assertRaisesRegex(ValueError, 'IMMUTABLE_CONFLICT'):
            self.execute()
        self.assertEqual(len(self.backend.calls), 1)

    def test_saved_raw_input_identity_mismatch_blocks_skipping(self):
        self.execute()
        path = next(self.directory.glob('raw/*.json'))
        row = json.loads(path.read_text())
        row['input_fingerprint'] = 'different-input'
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, 'SAVED_INPUT_IDENTITY_MISMATCH'):
            self.execute()
        self.assertEqual(len(self.backend.calls), 1)

    def test_missing_metadata_and_nonterminal_result_are_unknown_not_retried(self):
        self.backend.missing_metadata = True
        with self.assertRaises(runner.UnknownAfterDispatch):
            self.execute()
        self.assertEqual(len(self.backend.calls), 1)
        self.assertFalse(list(self.directory.glob('raw/*.json')))

    def test_truncated_and_refusal_are_terminal_quality_outcomes(self):
        for status in ('TRUNCATED', 'REFUSAL'):
            with self.subTest(status=status):
                self.backend.status = status
                result = self.execute(run_id='terminal-' + status)
                self.assertEqual(result['new_generations'], 1)
                again = self.execute(run_id='terminal-' + status)
                self.assertEqual(again['new_generations'], 0)
        self.assertEqual(len(self.backend.calls), 2)

    def test_repeat_one_and_two_records_stay_separate_from_main_raw(self):
        from runtime.run_plan import repeat_selected
        sid = next('sample-' + str(n) for n in range(100) if repeat_selected('sample-' + str(n)))
        self.questions = [text_question(sid)]
        self.plan = build_run_plan('E4', self.questions, {sid: {'board_id': 'b0'}}, stability=True)
        result = self.execute()
        self.assertEqual(result['new_generations'], 3)
        paths = [self.directory / 'raw', self.directory / 'repeat-1/raw', self.directory / 'repeat-2/raw']
        for number, path in enumerate(paths):
            records = list(path.glob('*.json'))
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(records[0].read_text())['repeat'], number)
        self.assertEqual(self.execute()['new_generations'], 0)
        self.assertEqual(len(self.backend.calls), 3)

    def test_default_freeze_uses_active_release_pointer(self):
        manifests=self.benchmark/'manifests'
        manifests.mkdir()
        active=manifests/'input-freeze-002.json'
        active.write_bytes(self.freeze.read_bytes())
        write_json(manifests/'active-input-freeze.json',dict(manifest='manifests/input-freeze-002.json',sha256=sha(active)))
        self.execute(input_freeze_path=None)
        manifest=json.loads((self.directory/'run-manifest.json').read_text())
        self.assertEqual(manifest['input_freeze_path'],str(active.resolve()))
        self.assertEqual(manifest['input_freeze_sha256'],sha(active))

    def test_new_e12_run_cannot_regenerate_existing_legacy_response(self):
        from runtime.records import save_response
        q=dict(text_question(),task='E12',protocol_id=PROTOCOL)
        self.questions=[q]
        self.plan=build_run_plan('E12',self.questions,{q['sample_id']:{'board_id':'b0'}})
        self.write_scope(dict(self.scope,allowed_tasks=['E12']))
        legacy=self.benchmark/'runs/formal/qwen-thinking-e12-formal-v1'
        save_response(legacy,[q['sample_id']],dict(source='real',run_id='original-owner',model_id=THINKING_MODEL,
                      revision='fixed-revision',sample_id=q['sample_id'],repeat=0,response_status='COMPLETED'))
        with self.assertRaisesRegex(ValueError,'EXISTING_E12_RESPONSES_REQUIRE_ORIGINAL_CONTINUATION'):
            self.execute()
        self.assertEqual(self.factory_calls,0)
        self.assertFalse(self.output.exists())
        self.assertEqual(len(list((legacy/'raw').glob('*.json'))),1)

    def test_analysis_reads_separate_repeat_subdirectories(self):
        from runtime.analysis import load_run_responses
        self.test_repeat_one_and_two_records_stay_separate_from_main_raw()
        records=load_run_responses(self.directory,'real','E4',self.benchmark)
        self.assertEqual(len(records),3)
        self.assertEqual({r['repeat'] for r in records},{0,1,2})

    def test_cli_real_wires_explicit_roots_to_gated_runner_without_execution(self):
        import contextlib
        import importlib.util
        import io
        spec = importlib.util.spec_from_file_location('gated_run_model_test', ROOT / 'run_model.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        index = {'sample-0': {'board_id': 'b0'}}
        with patch('runtime.analysis.load_task', return_value=(self.questions, index, {})), \
             patch.object(runner, 'load_execution_config', return_value=(self.config, self.scope, {})), \
             patch.object(runner, 'execute_plan', return_value={'status': 'FAKE_ONLY'}) as execute, \
             contextlib.redirect_stdout(io.StringIO()):
            result = module.main(['--exp', 'E4', '--mode', 'real', '--run-id', 'new-run',
                                  '--output-root', str(self.output), '--config-root', str(self.config)])
        self.assertEqual(result['status'], 'FAKE_ONLY')
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(execute.call_args.kwargs['run_id'], 'new-run')
        self.assertEqual(execute.call_args.kwargs['config_root'], str(self.config))
        self.assertEqual(self.factory_calls, 0)

    def test_scope_stop_between_requests_prevents_next_dispatch(self):
        questions = [text_question('sample-0'), text_question('sample-1')]
        self.questions = questions
        self.plan = build_run_plan('E4', questions, {q['sample_id']: {'board_id': 'b'} for q in questions})
        original = self.backend.generate
        def generate(*args, **kwargs):
            result = original(*args, **kwargs)
            self.write_scope(dict(self.scope, stop_requested=True))
            return result
        self.backend.generate = generate
        with self.assertRaisesRegex(ValueError, 'USER_STOP'):
            self.execute()
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual(len(list(self.directory.glob('raw/*.json'))), 1)


if __name__ == '__main__':
    unittest.main()
