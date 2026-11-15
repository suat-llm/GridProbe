import json, unittest
from collections import Counter
from runtime.common import ROOT, EXPECTED, V07_PROTOCOL, read_jsonl
from runtime.public_input import validate
from runtime.schemas import score
from runtime.e5 import score_board


class V07Inputs(unittest.TestCase):
    def test_counts_protocol_and_public_fields(self):
        for task, n in EXPECTED.items():
            pub = read_jsonl(ROOT / f'data/public/{task}.jsonl')
            self.assertEqual(len(pub), n)
            self.assertEqual(len({q['sample_id'] for q in pub}), n)
            for q in pub:
                validate(q); self.assertEqual(q['protocol_id'], V07_PROTOCOL)

    def test_answers_equal_v06_source_answers(self):
        for task in ('E0', 'E12', 'E3', 'E4'):
            v06 = {r['sample_id']: r['answer'] for r in read_jsonl(ROOT / f'data/v06/private/{task}-answers.jsonl')}
            ans = {r['sample_id']: r['answer'] for r in read_jsonl(ROOT / f'data/private/{task}-answers.jsonl')}
            for r in read_jsonl(ROOT / f'data/private/{task}-index.jsonl'):
                self.assertEqual(ans[r['sample_id']], v06[r['v06_source_sample_id']])

    def test_conditions(self):
        names = Counter(q['condition']['name'] for t in EXPECTED for q in read_jsonl(ROOT / f'data/public/{t}.jsonl'))
        self.assertEqual(names['text_reason'], 225); self.assertEqual(names['image_ruler'], 300)
        self.assertEqual(sum(v for k, v in names.items() if k.startswith('cell')), 1920)
        self.assertEqual(names['e0_board'] + names['e3_board'], 525)


class E5Scoring(unittest.TestCase):
    T = ['######', '#._$_#', '##_$@#', '#_._##', '#____#', '######']

    def test_exact_and_partial(self):
        self.assertEqual(score_board(self.T, self.T)['board_exact'], 1)
        r = score_board(self.T, ['######', '#.__$#', '##_$@#', '#_._##', '#____#', '######'])
        self.assertEqual(r['board_exact'], 0); self.assertAlmostEqual(r['cell_acc'], 34 / 36)
        self.assertEqual(score_board(self.T, None)['parsed_board'], 0)

    def test_shifted_copy_detected(self):
        shifted = [r[1:] + '#' for r in self.T]
        self.assertEqual(score_board(self.T, shifted)['best_shift'], [0, -1])  # copy drawn one column to the left

    def test_score_entry_point(self):
        out = score('E5', {'board': self.T}, {'rows': self.T, 'n': 6, 'm': 6},
                    {'final': json.dumps({'board': self.T}), 'truncated': False})
        self.assertEqual(out['board_exact'], 1); self.assertFalse(out['invalid'])
