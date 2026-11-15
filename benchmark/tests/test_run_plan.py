"""Offline fixtures only: no model packages, checkpoints, GPU or network."""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.common import PROTOCOL
from runtime.public_input import messages
from runtime import qwen_adapter
from runtime.run_plan import THINKING_MODEL, build_run_plan, canonical_task, repeat_selected


def question(sid, task='E4', condition='image_ruler'):
    image = condition.startswith('image')
    return dict(sample_id=sid, protocol_id=PROTOCOL, task=task, base_case_id=sid.split('__')[0],
                condition=dict(name=condition, modality='image' if image else 'text',
                               skin='warehouse' if image else None, line=True if image else None,
                               ruler=True, assistance=None), prompt='Frozen prompt.',
                images=['images/original.png'] if image else [],
                max_new_tokens=dict(instruct=1024, thinking=32768 if task == 'E0' else 16384))


def fixtures(task='E4'):
    questions, index = [], {}
    for board in ('b3', 'b1', 'b2', 'b4'):
        for condition in ('image_ruler', 'text_ruler'):
            sid = board + '__' + condition
            questions.append(question(sid, task, condition))
            index[sid] = dict(board_id=board, answer='PRIVATE_MUST_NOT_BE_EXPORTED')
    return questions, index


def runner_module():
    spec = importlib.util.spec_from_file_location('offline_run_model', ROOT / 'run_model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Planning(unittest.TestCase):
    def test_alias_and_independent_e2_rejection(self):
        self.assertEqual(canonical_task('E1'), 'E12')
        for name in ('E0', 'E12', 'E3', 'E4'):
            self.assertEqual(canonical_task(name), name)
        with self.assertRaisesRegex(ValueError, 'E2_SHARED'):
            canonical_task('E2')
        with self.assertRaisesRegex(ValueError, 'OUT_OF_BENCHMARK_SCOPE'):
            canonical_task('E5')

    def test_half_is_board_grouped_and_filters_then_limit(self):
        questions, index = fixtures()
        plan = build_run_plan('E4', questions, index, half=True, only_text=True, limit=1)
        self.assertEqual(plan['selected_sample_ids'], ['b1__text_ruler'])
        self.assertEqual(plan['items'][0]['board_id'], 'b1')
        all_half = build_run_plan('E4', questions, index, half=True)
        self.assertEqual({r['board_id'] for r in all_half['items']}, {'b1', 'b2'})
        self.assertEqual(len(all_half['items']), 4)
        self.assertFalse(plan['runtime_enabled'])
        self.assertNotIn('answer', json.dumps(plan))

    def test_e0_uses_original_level_id_if_present(self):
        questions, index = fixtures('E0')
        for sid, row in index.items():
            row['level_id'] = 'level-' + sid.split('__')[0]
            row['board_id'] = 'same-normalized-fixture'
        plan = build_run_plan('E0', questions, index, half=True)
        self.assertEqual({r['board_id'] for r in plan['items']}, {'level-b1', 'level-b2'})

    def test_stability_exact_md5_question_selection_not_boards(self):
        questions, index = [], {}
        for number in range(100):
            sid = 'fixture-' + str(number)
            questions.append(question(sid))
            index[sid] = dict(board_id='shared-board')
            self.assertEqual(repeat_selected(sid), int(hashlib.md5(sid.encode()).hexdigest(), 16) % 10 == 0)
        selected = {q['sample_id'] for q in questions if repeat_selected(q['sample_id'])}
        self.assertTrue(0 < len(selected) < len(questions))
        plan = build_run_plan('E4', questions, index, stability=True)
        for repeat in (1, 2):
            self.assertEqual({r['sample_id'] for r in plan['items'] if r['repeat'] == repeat}, selected)
        self.assertEqual(sum(r['repeat'] == 0 for r in plan['items']), 100)
        one = build_run_plan('E4', questions, index, repeat=1)
        self.assertEqual({r['repeat'] for r in one['items']}, {1})
        self.assertEqual({r['sample_id'] for r in one['items']}, selected)
        self.assertEqual(len({(r['sample_id'], r['repeat']) for r in plan['items']}), len(plan['items']))

    def test_model_candidates_and_bad_options_are_explicit(self):
        questions, index = fixtures()
        unconfirmed = build_run_plan('E4', questions, index, model='unconfirmed/example')
        self.assertEqual(unconfirmed['model_status'], 'NOT_RUN_UNCONFIRMED')
        for kwargs, error in [({'conditions': ['invented']}, 'UNKNOWN_CONDITION'),
                              ({'limit': 0}, 'INVALID_LIMIT'), ({'repeat': True}, 'INVALID_REPEAT'),
                              ({'repeat': 1, 'stability': True}, 'STABILITY_REQUIRES'),
                              ({'sample_ids': ['missing']}, 'INVALID_SAMPLE_LIST')]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, error):
                    build_run_plan('E4', questions, index, **kwargs)

    def test_cli_export_alias_original_image_first_and_no_private_answers(self):
        runner = runner_module()
        questions, index = fixtures('E12')
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'export.jsonl'
            with patch('runtime.analysis.load_task', return_value=(questions, index, {})), contextlib.redirect_stdout(io.StringIO()):
                result = runner.main(['--exp', 'E1', '--model', 'thinking', '--half', '--limit', '1', '--out', str(out)])
            row = json.loads(out.read_text().splitlines()[0])
            content = row['messages'][0]['content']
            self.assertEqual([c['type'] for c in content], ['image', 'text'])
            self.assertTrue(content[0]['image'].endswith('images/original.png'))
            self.assertEqual(result['requests'], 1)
            self.assertEqual(row['repeat'], 0)
            self.assertEqual(row['task'], 'E12')
            self.assertNotIn('PRIVATE_MUST_NOT_BE_EXPORTED', out.read_text())
            self.assertEqual(result['real_generations'], 0)

    def test_real_cli_always_blocks_before_dataset_or_adapter_loading(self):
        runner = runner_module()
        with patch('runtime.analysis.load_task', side_effect=AssertionError('must not load data')):
            with self.assertRaisesRegex(ValueError, 'EXISTING_FROZEN_RUN_OWNS_DISPATCH.*USER_STOP'):
                runner.main(['--exp', 'E0', '--mode', 'real'])

    def test_mock_repeats_are_separate_synthetic_records_and_resume_skips(self):
        runner = runner_module()
        sid = next('fixture-' + str(n) for n in range(100) if repeat_selected('fixture-' + str(n)))
        questions = [question(sid)]
        plan = build_run_plan('E4', questions, {sid: dict(board_id='b')}, stability=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = runner.mock_plan(plan, questions, {sid: {'trajectory': [[2, 2]]}}, root=root)
            second = runner.mock_plan(plan, questions, {sid: {'trajectory': [[2, 2]]}}, root=root)
            self.assertEqual(first, second)
            raw = list(root.rglob('raw/*.json'))
            self.assertEqual(len(raw), 3)
            self.assertEqual({json.loads(p.read_text())['repeat'] for p in raw}, {0, 1, 2})
            self.assertTrue(all(json.loads(p.read_text())['source'] == 'mock' for p in raw))
            self.assertIn('not model scores', first['interpretation'])


class NativeOfflineGuards(unittest.TestCase):
    def test_e0_and_other_thinking_budgets_and_context_guard(self):
        self.assertEqual(qwen_adapter.thinking_budget(question('x', 'E0')), 32768)
        for task in ('E12', 'E3', 'E4'):
            self.assertEqual(qwen_adapter.thinking_budget(question('x', task)), 16384)
        with self.assertRaisesRegex(ValueError, 'BUDGET_MISMATCH'):
            qwen_adapter.thinking_budget(question('x', 'E0'), input_length=262144)

    def test_direct_load_and_generate_stop_before_model_import_or_load(self):
        adapter = qwen_adapter.QwenAdapter(dict(model_id=THINKING_MODEL))
        with patch.object(qwen_adapter, 'read_json', return_value={'runtime_enabled': False}):
            with self.assertRaisesRegex(ValueError, 'REAL_DISABLED'):
                adapter.load()
            with patch.object(adapter, 'load', side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(ValueError, 'REAL_DISABLED'):
                    adapter.generate(question('x'), 'formal')
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('transformers', sys.modules)

    def test_only_confirmed_thinking_can_pass_future_gates(self):
        scope = dict(runtime_enabled=True, stop_requested=False, explicit_user_resume=True, allowed_tasks=['E0', 'E4'],
                     offline_passed=True, preflight_passed=True, deployment_verified=True)
        self.assertTrue(qwen_adapter.guard_native(dict(model_id=THINKING_MODEL), scope, 'E0'))
        with self.assertRaisesRegex(ValueError, 'UNCONFIRMED_MODEL'):
            qwen_adapter.guard_native(dict(model_id='instruct'), scope, 'E0')
        with self.assertRaisesRegex(ValueError, 'TASK_NOT_ALLOWED'):
            qwen_adapter.guard_native(dict(model_id=THINKING_MODEL), scope, 'E12')
        with self.assertRaisesRegex(ValueError, 'REAL_DISABLED'):
            qwen_adapter.guard_native(dict(model_id=THINKING_MODEL), dict(scope, user_stop=True), 'E0')

    def test_original_png_is_decoded_at_original_size_without_resize(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'original.png'
            Image.new('RGB', (320, 256), '#123456').save(path)
            image = qwen_adapter.original_png(path)
            self.assertEqual(image.size, (320, 256))
            self.assertEqual(image.getpixel((0, 0)), (18, 52, 86))
            jpeg = Path(directory) / 'wrong.png'
            Image.new('RGB', (320, 256)).save(jpeg, format='JPEG')
            with self.assertRaisesRegex(ValueError, 'INPUT_IMAGE_CONTRACT'):
                qwen_adapter.original_png(jpeg)

    def test_actual_visual_tokens_and_processor_sizes_from_fake_tensors(self):
        class Tensor:
            def __init__(self, values): self.values = values
            def tolist(self): return self.values
        processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, merge_size=2, size={'shortest_edge': 65536}))
        inputs = dict(image_grid_thw=Tensor([[1, 48, 48]]), input_ids=Tensor([[1] + [77] * 576 + [2]]))
        metadata = qwen_adapter.processor_metadata(inputs, processor, 77)
        self.assertEqual(metadata['visual_tokens'], 576)
        self.assertEqual(metadata['processed_image_sizes'], [[768, 768]])
        self.assertEqual(metadata['visual_tokens_by_image'], [576])
        self.assertEqual(metadata['processor_image_size_settings'], {'shortest_edge': 65536})
        with self.assertRaisesRegex(ValueError, 'VISUAL_TOKEN_GRID_MISMATCH'):
            qwen_adapter.processor_metadata(dict(inputs, input_ids=Tensor([[1, 77, 2]])), processor, 77)
        text = qwen_adapter.processor_metadata(dict(input_ids=Tensor([[1, 2]])), processor, 77)
        self.assertEqual(text['visual_tokens'], 0)
        self.assertEqual(text['processed_image_sizes'], [])

    def test_seed_task_and_repeat_separation_preserve_legacy_e12(self):
        self.assertEqual(qwen_adapter.sample_seed('formal', 'b', 0), qwen_adapter.sample_seed('formal', 'b', 0, task='E12'))
        self.assertNotEqual(qwen_adapter.sample_seed('formal', 'b', 0, task='E0'), qwen_adapter.sample_seed('formal', 'b', 0, task='E4'))
        self.assertNotEqual(qwen_adapter.sample_seed('formal', 'b', 0), qwen_adapter.sample_seed('formal', 'b', 1))


if __name__ == '__main__':
    unittest.main()
