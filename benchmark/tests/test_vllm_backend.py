"""vLLM backend helpers and batched dispatch; offline, no vllm/torch import."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import local_runner as runner
from runtime.common import write_json
from runtime.run_plan import THINKING_MODEL, build_run_plan
from runtime.vllm_backend import sampling_args, split_output
from tests import test_local_runner as lr
from tests.test_local_runner import FakeBackend, text_question

Q = dict(max_new_tokens=dict(instruct=1024, thinking=32768))


class Sampling(unittest.TestCase):
    def test_instruct_is_greedy_with_instruct_budget(self):
        args = sampling_args(dict(decode_kind='instruct'), Q, 7)
        self.assertEqual((args['temperature'], args['max_tokens'], args['seed']), (0.0, 1024, 7))
        self.assertNotIn('top_p', args)

    def test_thinking_uses_checkpoint_sampling_and_thinking_budget(self):
        args = sampling_args(dict(decode_kind='thinking', generation=dict(temperature=0.8, top_p=0.6, top_k=2)), Q, 1)
        self.assertEqual((args['temperature'], args['top_p'], args['top_k'], args['repetition_penalty'], args['max_tokens']), (0.8, 0.6, 2, 1.0, 32768))
        self.assertEqual(sampling_args(dict(decode_kind='thinking', generation=dict(temperature=1.0, top_p=1.0, top_k=0)), Q, 1)['top_k'], -1)

    def test_thinking_without_sampling_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'THINKING_GENERATION_REQUIRED'):
            sampling_args(dict(decode_kind='thinking', generation=dict(temperature=1.0)), Q, 1)

    def test_checkpoint_suppression_becomes_logit_bias(self):
        args = sampling_args(dict(decode_kind='instruct', checkpoint_generation_config=dict(suppress_tokens=[258882, 258883])), Q, 1)
        self.assertEqual(args['logit_bias'], {258882: -100.0, 258883: -100.0})


class Split(unittest.TestCase):
    decode = staticmethod(lambda s: str(list(s)))

    def test_eos_is_stripped_and_stop_maps_to_eos(self):
        r = split_output([5, 6, 2], 'stop', {2}, self.decode)
        self.assertEqual((r['final'], r['finish_reason'], r['truncated']), ('[5, 6]', 'eos', False))

    def test_length_is_truncated(self):
        r = split_output([5, 6], 'length', {2}, self.decode)
        self.assertEqual((r['truncated'], r['finish_reason']), (True, 'length'))

    def test_thinking_boundary_splits_and_missing_boundary_has_no_final(self):
        r = split_output([1, 9, 5, 2], 'stop', {2}, self.decode, thinking=True, closing_ids=[9])
        self.assertEqual((r['thinking'], r['final'], r['has_native_final_boundary']), ('[1]', '[5]', True))
        r = split_output([1, 5], 'length', {2}, self.decode, thinking=True, closing_ids=[9])
        self.assertEqual((r['final'], r['has_native_final_boundary'], r['truncated']), ('', False, True))


class FakeBatchBackend(FakeBackend):
    def __init__(self, fail_at=None):
        super().__init__()
        self.batches = []
        self.fail_at = fail_at

    def generate_many(self, questions, stage, repeats):
        self.batches.append([q['sample_id'] for q in questions])
        if self.fail_at == len(self.batches):
            raise TimeoutError('fixture batch failure')
        return [FakeBackend.generate(self, q, stage, r) for q, r in zip(questions, repeats)]


class BatchDispatch(unittest.TestCase):
    setUp = lr.LocalRunner.setUp
    write_scope = lr.LocalRunner.write_scope
    factory = lr.LocalRunner.factory
    execute = lr.LocalRunner.execute
    directory = lr.LocalRunner.directory

    def prepare(self, backend):
        write_json(self.config / 'model.e12-thinking.resolved.json',
                   dict(model_id=THINKING_MODEL, revision='fixed-revision', generation={'do_sample': True}, batch_size=2,
                        checkpoint_metadata_hashes={'config.json': 'fixture-only'}))
        self.questions = [text_question('sample-%d' % i) for i in range(5)]
        self.plan = build_run_plan('E4', self.questions, {q['sample_id']: {'board_id': 'b%d' % i} for i, q in enumerate(self.questions)})
        self.backend = backend

    def events(self):
        return [json.loads(line)['event'] for line in (self.directory / 'events.jsonl').read_text().splitlines()]

    def test_chunks_of_batch_size_each_with_own_started_and_saved(self):
        self.prepare(FakeBatchBackend())
        result = self.execute()
        self.assertEqual(result['new_generations'], 5)
        self.assertEqual(self.backend.batches, [['sample-0', 'sample-1'], ['sample-2', 'sample-3'], ['sample-4']])
        self.assertEqual(self.events(), ['STARTED', 'STARTED', 'SAVED', 'SAVED'] * 2 + ['STARTED', 'SAVED'])
        self.assertEqual(len(list(self.directory.glob('raw/*.json'))), 5)

    def test_failed_batch_marks_unsaved_unknown_and_is_never_retried(self):
        self.prepare(FakeBatchBackend(fail_at=2))
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'UNKNOWN_AFTER_DISPATCH'):
            self.execute()
        self.assertEqual(self.events(), ['STARTED', 'STARTED', 'SAVED', 'SAVED', 'STARTED', 'STARTED', 'UNKNOWN', 'UNKNOWN'])
        self.assertEqual(len(list(self.directory.glob('raw/*.json'))), 2)
        with self.assertRaisesRegex(runner.UnknownAfterDispatch, 'UNKNOWN_AFTER_DISPATCH'):
            self.execute()
        self.assertEqual(len(self.backend.batches), 2)


if __name__ == '__main__':
    unittest.main()
