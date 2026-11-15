import json, tempfile, unittest
from pathlib import Path
from runtime import e0plus
from runtime.schemas import e0_replay
from soko_engine import Level


class Fixed:
    """Answers a fixed list of replies in order (same reply to every episode in a turn)."""
    def __init__(self, replies): self.replies = list(replies); self.calls = 0
    def generate_many(self, qs, stage, repeats):
        r = self.replies[min(self.calls, len(self.replies) - 1)]; self.calls += 1
        return [dict(model_id='T', response_status='COMPLETED', independent_final=True, final=r, final_text=r, raw=r, output_tokens=1) for _ in qs]


def run(replies, case='HTML06E0B0001C01', condition='text'):
    d = Path(tempfile.mkdtemp())
    e0plus.run(dict(model_id='T', revision=None, batch_size=8), Fixed(replies), condition=condition, run_id='t', directory=d / 't',
               config_root=None, scope_check=lambda: None, sample_ids=[case])
    return json.loads((d / 't/episodes-summary.json').read_text())['episodes'][0], json.loads((d / f't/episodes/{case}.json').read_text())


class E0Plus(unittest.TestCase):
    # HTML06E0B0001C01: reference LLDLDR (6 actions, cap 18)
    def test_solves_in_two_turns_and_matches_e0_scoring(self):
        s, ep = run(['{"actions": "LLD"}', '{"actions": "LDR"}'])
        self.assertEqual((s['success'], s['turns'], s['executed']), (1, 2, 'LLDLDR'))
        self.assertEqual(e0_replay(Level(ep['rows']), 'LLDLDR', 18)['success'], 1)

    def test_only_three_actions_per_turn(self):
        s, ep = run(['{"actions": "LLDLDR"}', '{"actions": "LDR"}'])
        self.assertEqual(ep['turns'][0]['executed'], 'LLD'); self.assertTrue(ep['turns'][0]['truncated_to_three']); self.assertEqual(s['success'], 1)

    def test_invalid_answer_costs_a_turn_and_turn_limit_ends_episode(self):
        s, ep = run(['no json here'])
        self.assertEqual(s['status'], 'TURN_LIMIT'); self.assertEqual(s['turns'], e0plus.turn_limit(18)); self.assertEqual(s['outcome'], 'no_output')

    def test_image_condition_renders_current_position(self):
        s, ep = run(['{"actions": "LLD"}', '{"actions": "LDR"}'], condition='img_warehouse_line')
        self.assertEqual(s['success'], 1)


class E0PlusControl(unittest.TestCase):
    def test_text_current_differs_only_in_board_label(self):
        ep = e0plus.new_episode(e0plus.levels('text_current')[0]); ep['executed'] = 'LL'
        a, _ = e0plus.question(ep, 'text_current', 't', 2); b, _ = e0plus.question(ep, 'text', 't', 2)
        diff = [(x, y) for x, y in zip(a['prompt'].split('\n'), b['prompt'].split('\n')) if x != y]
        self.assertEqual(len(diff), 1); self.assertTrue(diff[0][0].startswith('Current board')); self.assertEqual(diff[0][1], 'Board:')
        self.assertEqual(len(e0plus.levels('text_current')), 225)

    def test_text_current_plays_like_text(self):
        s, ep = run(['{"actions": "LLD"}', '{"actions": "LDR"}'], condition='text_current')
        self.assertEqual((s['success'], s['executed']), (1, 'LLDLDR'))


class StepSize(unittest.TestCase):
    def test_k3_prompts_unchanged(self):
        import prompts as P
        self.assertEqual(P.prompt_e0plus('text', text='#', done='L'), P.prompt_e0plus('text', text='#', done='L', k=3))
        self.assertIn('1 to 3 actions', P.prompt_e0plus('text', text='#')); self.assertIn('"<1 to 7 letters>"', P.prompt_e0plus_current(text='#', k=7))
        ep = e0plus.new_episode(e0plus.levels('text')[0])
        self.assertEqual(e0plus.question(ep, 'text', 't', 1)[0]['sample_id'], 'HTML06E0B0001C01__e0plus_text__t01')
        self.assertEqual(e0plus.question(ep, 'text_current', 't', 1, 5)[0]['sample_id'], 'HTML06E0B0001C01__e0plus5_text_current__t01')

    def test_k_limits_moves_and_turns(self):
        d = Path(tempfile.mkdtemp())
        e0plus.run(dict(model_id='T', revision=None, batch_size=8), Fixed(['{"actions": "LLDLDR"}']), condition='text_current', run_id='t', directory=d / 't',
                   config_root=None, scope_check=lambda: None, sample_ids=['HTML06E0B0001C01'], k=5)
        ep = json.loads((d / 't/episodes/HTML06E0B0001C01.json').read_text())
        self.assertEqual(ep['turns'][0]['executed'], 'LLDLD')
        self.assertEqual(e0plus.turn_limit(18, 5), 7); self.assertEqual(e0plus.turn_limit(18, 7), 6); self.assertEqual(e0plus.turn_limit(18), 9)
