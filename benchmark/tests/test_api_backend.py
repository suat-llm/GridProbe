"""OpenAI-compatible API backend: budget class, transport retries only when nothing was generated, concurrent
dispatch with per-item failure isolation. Offline: urlopen is faked, no key or network is used."""
import json
import socket
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import local_runner as runner
from runtime import model_backends as backends
from runtime.common import write_json
from runtime.run_plan import build_run_plan
from tests import test_local_runner as lr
from tests.test_local_runner import FakeBackend, text_question

BODY = {'choices': [{'message': {'content': '{"type": "walk"}', 'reasoning_content': 'thought'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 900, 'completion_tokens': 3000}, 'model': 'fixture-api'}


def http_error(code):
    return HTTPError('https://example.invalid/chat', code, 'fixture', {}, BytesIO(b'{}'))


class Fixture(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); (self.root / 'data/public/images').mkdir(parents=True)
        Image.new('RGB', (768, 768)).save(self.root / 'data/public/images/board.png')
        write_json(self.root / 'scope.json', dict(runtime_enabled=True, stop_requested=False, explicit_user_resume=True, offline_passed=True,
                                                  preflight_passed=True, deployment_verified=True, allowed_models=['fixture-api'], allowed_tasks=['E4']))
        self.cfg = dict(model_id='fixture-api', revision='fixed', model_role='vlm', backend='openai_compatible', decode_kind='provider_default',
                        endpoint='https://example.invalid/chat', api_key_env='V06_FAKE_TEST_KEY', api_budget_field='max_completion_tokens',
                        api_budget_kind='thinking', api_generation={}, concurrency=4, transport_backoff_seconds=0)
        self.q = dict(text_question(), images=['images/board.png'],
                      condition=dict(name='image_ruler', modality='image', skin='warehouse', line=True, ruler=True, assistance=None))
        for p in (patch.object(backends, 'ROOT', self.root), patch.dict('os.environ', {'V06_FAKE_TEST_KEY': 'offline-dummy'}), patch('time.sleep')):
            p.start(); self.addCleanup(p.stop)

    def backend(self, **overrides):
        return backends.APIBackend(dict(self.cfg, **overrides), self.root / 'scope.json')


class Budget(Fixture):
    def test_declared_thinking_budget_caps_provider_default_model(self):
        payload = backends.api_payload(self.q, self.cfg, [b'png'])
        self.assertEqual(payload['max_completion_tokens'], self.q['max_new_tokens']['thinking'])
        self.assertNotIn('temperature', payload)
        self.assertEqual(backends.effective_generation(self.cfg, self.q)['max_completion_tokens'], self.q['max_new_tokens']['thinking'])

    def test_default_budget_follows_decode_kind(self):
        cfg = dict(self.cfg); cfg.pop('api_budget_kind')
        self.assertEqual(backends.api_payload(self.q, cfg, [b'png'])['max_completion_tokens'], self.q['max_new_tokens']['instruct'])
        with self.assertRaisesRegex(ValueError, 'API_BUDGET_KIND_INVALID'):
            backends.api_payload(self.q, dict(self.cfg, api_budget_kind='long'), [b'png'])


class Transport(Fixture):
    def test_rate_limit_is_retried_and_recorded(self):
        with patch('urllib.request.urlopen', side_effect=[http_error(429), BytesIO(json.dumps(BODY).encode())]) as http:
            record = self.backend().generate(self.q, 'formal')
        self.assertEqual(http.call_count, 2)
        self.assertEqual([r['reason'] for r in record['transport_retries']], ['HTTP 429'])
        self.assertEqual((record['final'], record['thinking'], record['output_tokens']), ('{"type": "walk"}', 'thought', 3000))

    def test_refused_connection_is_retried(self):
        with patch('urllib.request.urlopen', side_effect=[URLError(ConnectionRefusedError()), URLError(socket.gaierror()),
                                                          BytesIO(json.dumps(BODY).encode())]) as http:
            record = self.backend().generate(self.q, 'formal')
        self.assertEqual(http.call_count, 3); self.assertEqual(len(record['transport_retries']), 2)

    def test_relay_server_error_is_resent_once_and_recorded(self):
        with patch('urllib.request.urlopen', side_effect=[http_error(503), BytesIO(json.dumps(BODY).encode())]) as http:
            record = self.backend().generate(self.q, 'formal')
        self.assertEqual(http.call_count, 2)
        self.assertEqual([r['reason'] for r in record['transport_retries']], ['HTTP 503 (no answer received; re-sent once)'])
        for errors in ([http_error(503), http_error(502)], [http_error(500), http_error(429), http_error(504)]):
            with self.subTest(errors=[e.code for e in errors]), patch('urllib.request.urlopen', side_effect=errors) as http:
                with self.assertRaises(HTTPError):
                    self.backend().generate(self.q, 'formal')
                self.assertEqual(http.call_count, len(errors))

    def test_client_errors_and_timeouts_are_never_retried(self):
        for error in (http_error(400), http_error(401), TimeoutError('read timed out'), URLError(socket.timeout())):
            with self.subTest(error=repr(error)), patch('urllib.request.urlopen', side_effect=error) as http:
                with self.assertRaises(type(error)):
                    self.backend().generate(self.q, 'formal')
                self.assertEqual(http.call_count, 1)

    def test_rate_limit_retries_are_bounded(self):
        with patch('urllib.request.urlopen', side_effect=[http_error(429)] * 3) as http, self.assertRaises(HTTPError):
            self.backend(transport_max_attempts=3).generate(self.q, 'formal')
        self.assertEqual(http.call_count, 3)

    def test_missing_key_fails_at_load_before_any_request(self):
        with patch.dict('os.environ', {'V06_FAKE_TEST_KEY': ''}), patch('urllib.request.urlopen') as http:
            with self.assertRaisesRegex(ValueError, 'API_KEY_UNAVAILABLE'):
                self.backend().load()
        http.assert_not_called()


class Concurrent(Fixture):
    def test_generate_many_keeps_order_and_isolates_one_failure(self):
        backend = self.backend()
        questions = [dict(self.q, sample_id='s%d' % i) for i in range(6)]
        def fake(q, stage, repeat=0):
            if q['sample_id'] == 's3':
                raise TimeoutError('fixture timeout')
            return dict(sample=q['sample_id'], repeat=repeat)
        with patch.object(backend, 'generate', side_effect=fake):
            results = backend.generate_many(questions, 'formal', [0, 0, 0, 0, 0, 1])
        self.assertEqual([r['sample'] if isinstance(r, dict) else 'ERR' for r in results], ['s0', 's1', 's2', 'ERR', 's4', 's5'])
        self.assertIsInstance(results[3], TimeoutError); self.assertEqual(results[5]['repeat'], 1)


class ItemFailureBackend(FakeBackend):
    def __init__(self, fail=()):
        super().__init__(); self.fail = set(fail); self.batches = []

    def generate_many(self, questions, stage, repeats):
        self.batches.append([q['sample_id'] for q in questions])
        return [TimeoutError('fixture item timeout') if q['sample_id'] in self.fail else FakeBackend.generate(self, q, stage, r)
                for q, r in zip(questions, repeats)]


class RunnerItemFailures(unittest.TestCase):
    setUp = lr.LocalRunner.setUp
    write_scope = lr.LocalRunner.write_scope
    factory = lr.LocalRunner.factory
    execute = lr.LocalRunner.execute
    directory = lr.LocalRunner.directory

    def prepare(self, backend):
        from runtime.run_plan import THINKING_MODEL
        write_json(self.config / 'model.e12-thinking.resolved.json',
                   dict(model_id=THINKING_MODEL, revision='fixed-revision', generation={'do_sample': True}, batch_size=2,
                        checkpoint_metadata_hashes={'config.json': 'fixture-only'}))
        self.questions = [text_question('sample-%d' % i) for i in range(5)]
        self.plan = build_run_plan('E4', self.questions, {q['sample_id']: {'board_id': 'b%d' % i} for i, q in enumerate(self.questions)})
        self.backend = backend

    def events(self):
        return [json.loads(line)['event'] for line in (self.directory / 'events.jsonl').read_text().splitlines()]

    def test_one_failed_item_is_unknown_others_saved_and_run_continues(self):
        self.prepare(ItemFailureBackend(fail={'sample-1'}))
        result = self.execute()
        self.assertEqual((result['status'], result['new_generations'], result['unknown']), ('INCOMPLETE_UNKNOWN', 4, 1))
        self.assertEqual(self.events(), ['STARTED', 'STARTED', 'SAVED', 'UNKNOWN'] + ['STARTED', 'STARTED', 'SAVED', 'SAVED'] + ['STARTED', 'SAVED'])
        self.assertEqual(len(list(self.directory.glob('raw/*.json'))), 4)
        # The UNKNOWN item is never re-sent by a plain rerun.
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'manual reconciliation'):
            self.execute()
        self.assertEqual(len(self.backend.batches), 3)

    def test_whole_failed_batch_stops_the_run(self):
        self.prepare(ItemFailureBackend(fail={'sample-2', 'sample-3'}))
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'UNKNOWN_AFTER_DISPATCH'):
            self.execute()
        self.assertEqual(self.events(), ['STARTED', 'STARTED', 'SAVED', 'SAVED', 'STARTED', 'STARTED', 'UNKNOWN', 'UNKNOWN'])
        self.assertEqual(len(self.backend.batches), 2)


if __name__ == '__main__':
    unittest.main()
