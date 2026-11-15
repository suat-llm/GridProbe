import unittest,json
from collections import Counter
from runtime.common import ROOT
class Workflow(unittest.TestCase):
 def test_manifests_exact(self):
  from runtime.workflow import manifests
  m=manifests(write=False)
  self.assertEqual(len(m['compat.json']['items']),20)
  self.assertEqual(len(m['formal-e12-thinking.json']['items']),2400)
  self.assertEqual(len(m['compat-e12-thinking.json']['items']),20)
  from runtime.analysis import load_task
  p,ix,t=load_task('E12');q={r['sample_id']:r for r in p}
  ids=[r['sample_id'] for r in m['compat-e12-thinking.json']['items']]
  self.assertEqual(set(Counter(q[s]['condition']['name'] for s in ids).values()),{2})
  self.assertEqual(set(Counter(ix[s]['category'] for s in ids).values()),{4})
 def test_public_export_has_no_private_fields(self):
  from runtime.workflow import export_rows
  from runtime.analysis import load_task
  q=load_task('E12')[0][0]
  exported=export_rows('E12',[q])[0]
  self.assertEqual(exported['messages'][-1]['content'][-1],{'type':'text','text':q['prompt']})
  self.assertNotIn('truth',exported);self.assertNotIn('answer',exported)
 def test_e2_rejected(self):
  from runtime.workflow import check_task
  with self.assertRaisesRegex(ValueError,'E2_SHARED_WITH_E12'):check_task('E2')
