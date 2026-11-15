import json,subprocess,sys,unittest
from pathlib import Path
from runtime.common import ROOT,TASKS,EXPECTED,read_json,read_jsonl,sha
from runtime import workflow,schemas,public_input

REMOVED=('E2_PLAYER','E3_BRIDGE','U_STATE_LEGACY','D_SOLVABILITY_LEGACY')

class ScopeContract(unittest.TestCase):
 def test_task_registry_and_unique_counts(self):
  self.assertEqual(TASKS,('E0','E12','E3','E4'))
  self.assertEqual(sum(EXPECTED.values()),5085)
  self.assertEqual(set(p.stem for p in (ROOT/'data/public').glob('*.jsonl')),set(TASKS))
  self.assertEqual(set(read_json(ROOT/'configs/pipeline.json')['input_groups']),set(TASKS))
 def test_all_removed_inputs_rejected(self):
  from runtime.dataset import build,verify
  from runtime.analysis import analyze,load_task
  for task in REMOVED:
   for fn in (workflow.check_task,load_task,lambda t:build([t]),lambda t:verify([t]),lambda t:analyze('mock',t),lambda t:schemas.score(t,{}, {}, {})):
    with self.subTest(task=task,entry=fn):
     with self.assertRaisesRegex(ValueError,'OUT_OF_BENCHMARK_SCOPE'):fn(task)
   q=dict(read_jsonl(ROOT/'data/public/E12.jsonl')[0],task=task)
   with self.assertRaisesRegex(ValueError,'PUBLIC_TASK'):public_input.validate(q)
 def test_cli_does_not_reenable_removed_tasks(self):
  for task in REMOVED:
   for args in (['bench.py','mock','--task',task],['run_model.py','--exp',task,'--mode','export']):
    p=subprocess.run([sys.executable,'-B',*args],cwd=ROOT,capture_output=True,text=True)
    self.assertNotEqual(p.returncode,0);self.assertIn('OUT_OF_BENCHMARK_SCOPE',p.stderr)
 def test_e1_e2_no_duplicate_generation(self):
  self.assertEqual(read_json(ROOT/'configs/pipeline.json')['shared_outputs'],{'E1':'E12','E2':'E12'})
  with self.assertRaisesRegex(ValueError,'E2_SHARED_WITH_E12'):workflow.check_task('E2')
  p=subprocess.run([sys.executable,'-B','run_model.py','--exp','E12','--mode','real'],cwd=ROOT,capture_output=True,text=True)
  self.assertNotEqual(p.returncode,0);self.assertIn('EXISTING_FROZEN_RUN_OWNS_DISPATCH',p.stderr)
 def test_manifest_and_status_scope(self):
  manifests=workflow.manifests(write=False)
  self.assertEqual(len(manifests['formal-e12-thinking.json']['items']),2400)
  for manifest in manifests.values():self.assertTrue({x['task'] for x in manifest['items']}<=set(TASKS))
  status=workflow.status();self.assertEqual(set(status['tasks']),set(TASKS));self.assertEqual(status['planned_unique_inputs'],5085)
 def test_no_old_task_implementation(self):
  for name in ('bridges.py','bridge_reports.py','legacy_adapter.py','legacy_reports.py'):
   self.assertFalse((ROOT/'runtime'/name).exists())
  self.assertFalse((ROOT/'data/legacy').exists())
 def test_frozen_questions_unchanged(self):
  source=read_json(ROOT/'manifests/migration-source.json')
  from runtime.release import preserved_source_file
  for name,h in source['files'].items():self.assertEqual(sha(preserved_source_file(name,h)),h,name)
