"""Offline wiring checks: fake models/HTTP only, in temporary directories."""
import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from runtime import local_runner as runner,model_backends as backends
from runtime.common import PROTOCOL,fingerprint,write_json,sha
from runtime.run_plan import build_run_plan,stability_selected,THINKING_MODEL
from tests.test_local_runner import text_question,FakeBackend

class RuntimeIntegration(unittest.TestCase):
 def test_confirmed_text_backend_records_role_budget_and_registry(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);cfg=root/'configs';cfg.mkdir();(root/'input.txt').write_text('immutable')
   write_json(root/'freeze.json',{'files':{'input.txt':sha(root/'input.txt')}})
   write_json(cfg/'run-scope.json',dict(runtime_enabled=True,stop_requested=False,explicit_user_resume=True,offline_passed=True,preflight_passed=True,deployment_verified=True,allowed_models=['fixture-text'],allowed_tasks=['E4']))
   write_json(cfg/'models.json',{'models':{'fixture-text':dict(confirmed=True,role='pure_text',backend='transformers_text',config='text.json',family_id='fixture')}})
   write_json(cfg/'text.json',dict(model_id='fixture-text',revision='fixture-revision',backend='transformers_text',model_role='pure_text',decode_kind='instruct'))
   q=text_question();plan=build_run_plan('E4',[q],{q['sample_id']:{'board_id':'b'}},model='fixture-text')
   fake=FakeBackend();generate=fake.generate
   def response(*a,**kw):return dict(generate(*a,**kw),model_id='fixture-text',revision='fixture-revision',actual_generation=dict(do_sample=False,num_beams=1,max_new_tokens=1024))
   fake.generate=response
   with patch.object(runner,'ROOT',root):
    result=runner.execute_plan(plan,[q],run_id='text-test',output_root=root/'output',config_root=cfg,backend_factory=lambda c:fake,input_freeze_path=root/'freeze.json')
   self.assertEqual(result['new_generations'],1)
   manifest=json.loads((root/'output/text-test/run-manifest.json').read_text())
   self.assertEqual(manifest['generation_by_task']['E4']['max_new_tokens'],1024)
   record=json.loads(next((root/'output/text-test/raw').glob('*.json')).read_text())
   self.assertEqual(record['model_role'],'pure_text');self.assertTrue(record['role_confirmed'])
   self.assertEqual(json.loads((root/'runs/registry.json').read_text())['active_run_directory'],'output/text-test')
 def test_real_thinking_cli_automatically_plans_selected_extra_repeats(self):
  path=Path(__file__).resolve().parents[1]/'run_model.py';spec=importlib.util.spec_from_file_location('wiring_runner',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  sid=next('test-'+str(i) for i in range(1000) if stability_selected('test-'+str(i)));q=text_question(sid);ix={sid:{'board_id':'b'}}
  with patch('runtime.local_runner.load_execution_config',return_value=(None,None,{'decode_kind':'thinking'})),patch('runtime.analysis.load_task',return_value=([q],ix,{})),patch('runtime.local_runner.execute_plan',return_value={'fake':True}) as execute,patch('builtins.print'):
   module.main(['--exp','E4','--mode','real','--config-root','fixture','--output-root','fixture','--run-id','fixture'])
  self.assertEqual([i['repeat'] for i in execute.call_args.args[0]['items']],[0,1,2])
 def test_api_generate_uses_fake_http_and_original_message_only(self):
  from PIL import Image
  from io import BytesIO
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'data/public/images').mkdir(parents=True);Image.new('RGB',(768,768)).save(root/'data/public/images/board.png')
   write_json(root/'scope.json',dict(runtime_enabled=True,stop_requested=False,explicit_user_resume=True,offline_passed=True,preflight_passed=True,deployment_verified=True,allowed_models=['fixture-api'],allowed_tasks=['E4']))
   cfg=dict(model_id='fixture-api',revision='fixed',model_role='vlm',backend='openai_compatible',decode_kind='provider_default',endpoint='https://example.invalid/chat',api_key_env='V06_FAKE_TEST_KEY',api_budget_field='max_tokens',api_generation={})
   q=dict(text_question(),images=['images/board.png'],condition=dict(name='image_ruler',modality='image',skin='warehouse',line=True,ruler=True,assistance=None))
   body=json.dumps({'choices':[{'message':{'content':'bad answer kept'},'finish_reason':'stop'}]}).encode()
   with patch.object(backends,'ROOT',root),patch.dict('os.environ',{'V06_FAKE_TEST_KEY':'offline-dummy'}),patch('urllib.request.urlopen',return_value=BytesIO(body)) as http:
    record=backends.APIBackend(cfg,root/'scope.json').generate(q,'formal')
   payload=json.loads(http.call_args.args[0].data)
   self.assertEqual(record['original_image_sizes'],[[768,768]]);self.assertEqual(record['final'],'bad answer kept')
   self.assertEqual(len(payload['messages']),1);self.assertEqual(payload['messages'][0]['content'][0]['type'],'image_url');self.assertEqual(payload['messages'][0]['content'][1]['text'],q['prompt']);self.assertNotIn('truth',payload)
   write_json(root/'scope.json',dict(runtime_enabled=False))
   with patch('urllib.request.urlopen') as http, self.assertRaisesRegex(ValueError,'REAL_DISABLED'):
    backends.APIBackend(cfg,root/'scope.json').generate(q,'formal')
   http.assert_not_called()
