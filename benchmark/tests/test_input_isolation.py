import unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime import public_input
class InputIsolation(unittest.TestCase):
 def q(self):return dict(sample_id='x',protocol_id='sokostate-v06-integrated-1',task='E12',base_case_id='b',condition=dict(name='text',modality='text',skin=None,line=False,ruler=False,assistance=None),prompt='map 3 4',images=[],max_new_tokens={'instruct':1024,'thinking':16384})
 def test_exact_fields(self):
  q=self.q();self.assertEqual(public_input.messages(q),[{'role':'user','content':[{'type':'text','text':'map 3 4'}]}]);q['answer']={'position':[3,4]}
  with self.assertRaisesRegex(ValueError,'PUBLIC_FIELDS'):public_input.messages(q)
 def test_order(self):
  q=self.q();q['images']=['images/x.png'];q['condition']['modality']='image';self.assertEqual([x['type'] for x in public_input.messages(q,image_values=['pixels'])[0]['content']],['image','text'])
 def test_disabled_real_before_model(self):
  with self.assertRaisesRegex(ValueError,'REAL_DISABLED'):public_input.guard_real(self.q(),{'runtime_enabled':False},True)
  for task in ('E0','E3','E4','E2_PLAYER','E3_BRIDGE','U_STATE_LEGACY','D_SOLVABILITY_LEGACY','E2'):
   q=self.q();q['task']=task
   with self.assertRaisesRegex(ValueError,'TASK_NOT_ALLOWED'):public_input.guard_real(q,{'runtime_enabled':True,'allowed_tasks':['E12']},True)
