"""Merge mode of the analysis: one model's answers spread over several runs, each item answered exactly once."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import analysis


def rec(sid, repeat=0, run='run-a'):
    return dict(sample_id=sid, repeat=repeat, run_id=run, model_id='m')


class MergeResponses(unittest.TestCase):
    def merge(self, by_dir):
        dirs = [Path('/fixture') / name for name in by_dir]
        with patch.object(analysis, 'load_run_responses', side_effect=lambda d, *a, **k: by_dir[d.name]):
            return analysis.merge_run_responses(dirs, 'real', 'E0')

    def test_disjoint_runs_are_combined_in_order(self):
        out = self.merge({'base': [rec('s1'), rec('s2')], 'base-r2': [rec('s3', run='r2')], 'base-p1': [rec('s4'), rec('s4', 1)]})
        self.assertEqual([(r['sample_id'], r['repeat']) for r in out], [('s1', 0), ('s2', 0), ('s3', 0), ('s4', 0), ('s4', 1)])

    def test_an_item_answered_twice_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'MERGE_DUPLICATE_ANSWER'):
            self.merge({'base': [rec('s1')], 'base-r2': [rec('s1', run='r2')]})

    def test_same_sample_other_repeat_is_not_a_duplicate(self):
        out = self.merge({'base': [rec('s1', 0)], 'base-p1': [rec('s1', 1), rec('s1', 2)]})
        self.assertEqual(len(out), 3)


class MergedCoverage(unittest.TestCase):
    def test_relabelled_merged_records_pass_the_single_run_coverage_check(self):
        from runtime.records import coverage
        merged = [dict(r, source_run_id=r['run_id'], run_id='base-merged') for r in (rec('s1', run='base'), rec('s2', run='base-r2'))]
        self.assertEqual(coverage(['s1', 's2', 's3'], merged)['observed_count'], 2)
        with self.assertRaisesRegex(ValueError, 'MIXED_RUN_MODEL_REPEAT'):
            coverage(['s1', 's2'], [rec('s1', run='base'), rec('s2', run='base-r2')])


class MergedFields(unittest.TestCase):
    def test_differing_field_records_every_value(self):
        rows = analysis.mark_merged_fields([dict(resolved_config_fingerprint='b', protocol_id='p'), dict(resolved_config_fingerprint='a', protocol_id='p')])
        self.assertEqual({r['resolved_config_fingerprint'] for r in rows}, {'merged:a,b'})
        self.assertEqual({r['protocol_id'] for r in rows}, {'p'})

    def test_missing_values_do_not_count_as_a_difference(self):
        rows = analysis.mark_merged_fields([dict(code_build_sha256=None), dict(code_build_sha256='x')])
        self.assertEqual([r['code_build_sha256'] for r in rows], [None, 'x'])


class RunOrder(unittest.TestCase):
    def test_original_then_resends_then_pieces(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        from final_analysis import run_order
        base = 'formal-m-E0'
        names = ['formal-m-E0-p2', 'formal-m-E0-r10', 'formal-m-E0', 'formal-m-E0-p1', 'formal-m-E0-r2']
        self.assertEqual(sorted(names, key=lambda n: run_order(n, base)), ['formal-m-E0', 'formal-m-E0-r2', 'formal-m-E0-r10', 'formal-m-E0-p1', 'formal-m-E0-p2'])


if __name__ == '__main__':
    unittest.main()
