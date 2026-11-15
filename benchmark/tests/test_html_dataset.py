"""Prospective HTML-v0.6 repair; these tests never change the active dataset."""
import importlib
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile


class HtmlDatasetRepair(unittest.TestCase):
    def module(self):
        self.assertIsNotNone(importlib.util.find_spec('runtime.html_dataset_repair'),
                             'HTML dataset repair implementation is missing')
        return importlib.import_module('runtime.html_dataset_repair')

    def test_e0_lower_bound_uses_box_count(self):
        m = self.module()
        self.assertFalse(m.e0_compliant({'n': 6, 'k': 3, 'p_star': 5}))
        self.assertTrue(m.e0_compliant({'n': 10, 'k': 1, 'p_star': 2}))
        self.assertFalse(m.e0_compliant({'n': 8, 'k': 2, 'p_star': 21}))

    def test_e0_dataset_retains_measured_baseline_or_complies_after_promotion(self):
        m = self.module()
        rows = m.read_lines(m.SOURCE_ROOT / 'data/private/boards/E0.jsonl')
        violations = sum(not m.e0_compliant(b) for b in rows)
        promoted = all(b['board_id'].startswith('HTML06') for b in rows)
        self.assertEqual(violations, 0 if promoted else 52)
        self.assertEqual(len(rows), 225)

    def test_original_quota_levels(self):
        m = self.module()
        self.assertTrue(m.quota_ok(5, 1, 1, 1))
        self.assertFalse(m.quota_ok(10, 4, 1, 1))
        self.assertTrue(m.quota_ok(10, 4, 1, 2))
        self.assertFalse(m.quota_ok(10, 5, 1, 2))
        self.assertTrue(m.quota_ok(20, 1, 0, 3))

    def test_sequence_seed_separates_board_and_length(self):
        m = self.module()
        seeds = {m.sequence_seed(b, h) for b in ('B1', 'B2') for h in (5, 10, 15, 20)}
        self.assertEqual(len(seeds), 8)
        self.assertEqual(m.sequence_seed('B1', 5), m.sequence_seed('B1', 5))

    def test_independent_random_sequences_replay_and_are_reproducible(self):
        m = self.module()
        rows = ['######', '#____#', '#_@$_#', '#__._#', '#____#', '######']
        for h in (5, 10, 15, 20):
            a = m.make_sequence(rows, h, m.sequence_seed('fixture', h), tries=1000)
            b = m.make_sequence(rows, h, m.sequence_seed('fixture', h), tries=1000)
            self.assertIsNotNone(a)
            self.assertEqual(a, b)
            self.assertEqual(len(a['actions']), h)
            self.assertEqual(len(a['trajectory']), h + 1)
            self.assertEqual(len(a['boxes_trajectory']), h + 1)
            self.assertTrue(m.quota_ok(h, a['n_blocked'], a['n_push'], a['quota_level']))

    def test_exhausted_sequence_search_is_explicit(self):
        m = self.module()
        rows = ['######', '#____#', '#_@$_#', '#__._#', '#____#', '######']
        self.assertIsNone(m.make_sequence(rows, 5, 1, tries=0))

    def test_draft_path_cannot_be_active_root(self):
        m = self.module()
        with self.assertRaisesRegex(ValueError, 'DRAFT_PATH'):
            m.require_draft_path(m.SOURCE_ROOT, m.SOURCE_ROOT)

    def test_active_generator_e0_uses_box_bound(self):
        from runtime import dataset
        class StopBeforeGeneration(Exception):
            pass
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(dataset, 'ROOT', Path(tmp)), \
                 patch.object(dataset, 'slot_specs', return_value=[(3, None)]), \
                 patch.object(dataset, 'generate_by_pushes', side_effect=StopBeforeGeneration) as generate:
                with self.assertRaises(StopBeforeGeneration):
                    dataset.generate_bank('E0', 6, 0, 0)
                self.assertEqual(generate.call_args.args[3:5], (6, 20))

    def test_active_emit_keeps_original_e0_prompt(self):
        from runtime import dataset
        rows = ['######', '#____#', '#_@$_#', '#__._#', '#____#', '######']
        board = {'board_id':'fixture', 'rows':rows, 'n':6, 'm':6, 'cap':99}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(dataset, 'ROOT', Path(tmp)), \
                 patch.object(dataset, 'conditions', return_value=[('text',None,None,False)]):
                dataset.emit('E0', [board], [(board,'case',{}, {'actions':'UD'})])
                public = dataset.lines(Path(tmp)/'data/public/E0.jsonl')
                self.assertEqual(public[0]['prompt'], dataset.prompt_e0('text',text=dataset.to_text(rows)))

    def test_active_e4_validation_accepts_independent_sequence_metadata(self):
        from runtime import dataset
        m = self.module()
        rows = ['######', '#____#', '#_@$_#', '#__._#', '#____#', '######']
        board = {'board_id':'B1', 'rows':rows, 'n':6, 'k':1, 'quadrant':'TL', 'layout_hash':'one'}
        cases = []
        for h in (5,10,15,20):
            seq = m.make_sequence(rows,h,m.sequence_seed('B1',h),tries=1000)
            cases.append(dict(seq,board_id='B1'))
        try:
            errors = dataset.validate_quotas('E4',[board],cases)
        except KeyError as exc:
            self.fail('Independent E4 records must not require shared roots: '+str(exc))
        self.assertFalse([e for e in errors if e.startswith(('E4_SEQUENCE','E4_QUOTA','E4_SHARED','E4_BLOCK','E4_PREFIX'))])
        cases[0]['n_push'] = 999
        errors = dataset.validate_quotas('E4',[board],cases)
        self.assertIn('E4_SEQUENCE_TYPE_COUNTS',errors)


if __name__ == '__main__':
    unittest.main()
