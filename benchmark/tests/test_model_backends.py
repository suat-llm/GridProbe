import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from runtime.common import write_json
from runtime import model_backends as b

class BackendContracts(unittest.TestCase):
 def scope(self):return dict(runtime_enabled=True,stop_requested=False,explicit_user_resume=True,offline_passed=True,preflight_passed=True,deployment_verified=True,allowed_tasks=['E0','E12','E3','E4'],allowed_models=['fixture-model'])
 def test_disabled_scope_before_configuration_or_import(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'run-scope.json';write_json(p,dict(runtime_enabled=False))
   with self.assertRaisesRegex(ValueError,'REAL_DISABLED'):b.generic_guard({'model_id':'fixture-model'},p,'E0')
 def test_unconfirmed_model_is_not_enabled_by_cli_argument(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);write_json(r/'models.json',dict(models={'fixture-model':dict(confirmed=False)}))
   with self.assertRaisesRegex(ValueError,'UNCONFIRMED_MODEL'):b.resolve_configuration(r,'fixture-model')
 def test_explicit_confirmed_model_configuration(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);write_json(r/'models.json',dict(models={'fixture-model':dict(confirmed=True,role='pure_text',backend='transformers_text',config='fixture.json')}));write_json(r/'fixture.json',dict(model_id='fixture-model',revision='fixed',backend='transformers_text',model_role='pure_text',decode_kind='instruct'))
   self.assertEqual(b.resolve_configuration(r,'fixture-model')['model_role'],'pure_text')
 def test_api_payload_image_first_budget_and_no_private_fields(self):
  q={'task':'E0','prompt':'Question only','images':['images/x.png'],'max_new_tokens':{'instruct':1024,'thinking':32768}}
  cfg=dict(model_id='fixture-model',decode_kind='instruct',api_budget_field='max_tokens',api_generation={'temperature':0})
  payload=b.api_payload(q,cfg,[b'PNG fixture'])
  self.assertEqual(payload['max_tokens'],1024);self.assertEqual(len(payload['messages']),1)
  self.assertEqual([v['type'] for v in payload['messages'][0]['content']],['image_url','text'])
  self.assertNotIn('answer',payload);self.assertEqual(payload['messages'][0]['content'][-1]['text'],'Question only')
 def test_api_final_and_reasoning_remain_separate_and_missing_tokens_null(self):
  body={'choices':[{'message':{'content':'{"object":"wall","position":[1,1]}','reasoning_content':'thought'},'finish_reason':'stop'}]}
  r=b.api_response(body,dict(model_id='fixture-model',revision='20261017'),{},0.2)
  self.assertIn('"wall"',r['final']);self.assertEqual(r['thinking'],'thought');self.assertIsNone(r['output_tokens']);self.assertTrue(r['independent_final']);self.assertIsNone(r['visual_tokens'])
 def test_api_truncation_and_refusal_saved_as_outcomes(self):
  cfg=dict(model_id='fixture-model',revision='x')
  r=b.api_response({'choices':[{'message':{'content':'{'},'finish_reason':'length'}],'usage':{'completion_tokens':1024,'prompt_tokens':9}},cfg,{},0.1)
  self.assertEqual(r['response_status'],'TRUNCATED');self.assertEqual(r['output_tokens'],1024)
  r=b.api_response({'choices':[{'message':{'content':None,'refusal':'no'},'finish_reason':'stop'}]},cfg,{},0.1)
  self.assertEqual(r['response_status'],'REFUSAL');self.assertEqual(r['final'],'')
 def test_local_instruct_is_greedy_with_original_budget(self):
  self.assertEqual(b.local_generation(dict(decode_kind='instruct'),{'task':'E4','max_new_tokens':{'instruct':1024,'thinking':16384}}),dict(do_sample=False,num_beams=1,max_new_tokens=1024))
 def test_thinking_requires_frozen_parameters_not_guessed_defaults(self):
  with self.assertRaisesRegex(ValueError,'THINKING_GENERATION_REQUIRED'):b.local_generation(dict(decode_kind='thinking'),{'task':'E0','max_new_tokens':{'instruct':1024,'thinking':32768}})
 def test_text_only_backend_rejects_image_questions(self):
  with self.assertRaisesRegex(ValueError,'TEXT_MODEL_IMAGE_INPUT'):b.validate_backend_question(dict(backend='transformers_text',model_role='pure_text'),{'images':['image.png']})
 def test_no_model_or_network_is_loaded_by_module_import(self):
  import sys
  self.assertNotIn('torch',sys.modules);self.assertNotIn('transformers',sys.modules)

class LocalTokenContracts(unittest.TestCase):
 def test_template_tokenization_never_adds_second_special_token(self):
  class FakeTokenizer:
   def __call__(self,text,**kwargs):return kwargs
  args=b.tokenize_local_prompt(FakeTokenizer(),'already templated',[],text_only=True)
  self.assertFalse(args['add_special_tokens'])
 def test_generation_uses_effective_eos_set_not_tokenizer_single_id(self):
  result=b.decode_completion([9,9,2],lambda v:str(v),3,[1,2],thinking=False)
  self.assertFalse(result['truncated']);self.assertEqual(result['finish_reason'],'eos');self.assertEqual(result['final'],'[9, 9]')
 def test_missing_thinking_boundary_is_not_recovered_from_reasoning(self):
  result=b.decode_completion([9,2],lambda v:str(v),3,[1,2],thinking=True,closing_ids=[7])
  self.assertEqual(result['final'],'');self.assertEqual(result['thinking'],'[9]')

class GenericVLMContracts(unittest.TestCase):
 class Tensor:
  def __init__(self,value,shape=None):self.value=value;self.shape=shape
  def tolist(self):return self.value
 def test_registry_accepts_generic_vlm_backend(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);write_json(r/'models.json',dict(models={'fixture-vlm':dict(confirmed=True,role='vlm',backend='transformers_vlm',config='vlm.json')}));write_json(r/'vlm.json',dict(model_id='fixture-vlm',revision='fixed',backend='transformers_vlm',model_role='vlm',decode_kind='instruct'))
   self.assertEqual(b.resolve_configuration(r,'fixture-vlm')['backend'],'transformers_vlm')
 def test_image_token_from_config_then_processor_token(self):
  class Cfg:image_token_index=42
  self.assertEqual(b.image_token_id(object(),Cfg()),42)
  class Tok:
   unk_token_id=0
   def convert_tokens_to_ids(self,t):return 77 if t=='<IMG>' else 0
  class Proc:image_token='<IMG>';tokenizer=Tok()
  self.assertEqual(b.image_token_id(Proc(),object()),77)
  class Unknown:image_token='<none>';tokenizer=Tok()
  self.assertIsNone(b.image_token_id(Unknown(),object()))
 def test_tile_processor_counts_placeholders_and_records_tiles(self):
  class Cfg:image_token_id=5
  inputs={'input_ids':self.Tensor([[1,5,5,5,2]]),'pixel_values':self.Tensor(None,(3,3,448,448))}
  meta=b.generic_image_metadata(inputs,object(),Cfg())
  self.assertEqual((meta['visual_tokens'],meta['visual_token_source']),(3,'image_token_count'))
  self.assertEqual(meta['processed_image_sizes'],[[448,448]]*3);self.assertIsNone(meta['image_grid_thw'])

class GenerationConstraintContracts(unittest.TestCase):
 def test_unset_minimums_from_either_transformers_major_pass(self):
  from runtime.qwen_adapter import validate_generation_config
  settings=dict(do_sample=False,num_beams=1,max_new_tokens=1024)
  for unset in (dict(min_length=0,min_new_tokens=None,max_time=None),dict(min_length=None,min_new_tokens=None,max_time=None)):
   self.assertEqual(validate_generation_config(dict(unset,temperature=0.7),{'temperature':0.7},settings)['max_new_tokens'],1024)
 def test_real_minimums_and_time_limits_still_rejected(self):
  from runtime.qwen_adapter import validate_generation_config
  for hidden in (dict(min_length=5),dict(min_new_tokens=3),dict(max_time=10.0)):
   with self.assertRaisesRegex(ValueError,'HIDDEN_GENERATION_CONSTRAINT'):validate_generation_config(hidden,{},dict(max_new_tokens=8))

class PackedPatchContracts(unittest.TestCase):
 def test_target_sizes_give_per_slice_processed_sizes(self):
  T=GenericVLMContracts.Tensor
  class IP:patch_size=14
  class Proc:image_processor=IP()
  class Cfg:image_token_id=5
  inputs={'input_ids':T([[5,5,1]]),'pixel_values':T(None,(1,3,14,71680)),'target_sizes':T([[32,32],[23,23]])}
  meta=b.generic_image_metadata(inputs,Proc(),Cfg())
  self.assertEqual(meta['processed_image_sizes'],[[448,448],[322,322]]);self.assertEqual(meta['visual_tokens'],2)

class DeclaredConstraintContracts(unittest.TestCase):
 def test_checkpoint_declared_suppression_is_allowed_undeclared_is_not(self):
  from runtime.qwen_adapter import validate_generation_config
  actual=dict(suppress_tokens=[258882,258883],min_length=None)
  self.assertEqual(validate_generation_config(actual,{'suppress_tokens':[258882,258883]},dict(max_new_tokens=8))['suppress_tokens'],[258882,258883])
  with self.assertRaisesRegex(ValueError,'HIDDEN_GENERATION_CONSTRAINT:suppress_tokens'):validate_generation_config(actual,{},dict(max_new_tokens=8))
 def test_pooled_patch_positions_give_processed_size(self):
  T=GenericVLMContracts.Tensor
  class IP:patch_size=16;pooling_kernel_size=3
  class Proc:image_processor=IP()
  class Cfg:image_token_id=5
  grid=[[x,y] for y in range(16) for x in range(16)]+[[-1,-1]]*24
  meta=b.generic_image_metadata({'input_ids':T([[5]*256]),'pixel_values':T(None,(1,280,6912)),'image_position_ids':T([grid])},Proc(),Cfg())
  self.assertEqual(meta['processed_image_sizes'],[[768,768]]);self.assertEqual(meta['visual_tokens'],256)

class SettingsSerialization(unittest.TestCase):
 def test_processor_size_objects_become_json(self):
  import dataclasses
  from runtime.qwen_adapter import plain_settings
  @dataclasses.dataclass
  class SizeDict:
   height:int=None;width:int=None;shortest_edge:int=65536;longest_edge:int=16777216
  value=plain_settings(SizeDict())
  self.assertEqual(value,{'shortest_edge':65536,'longest_edge':16777216});json.dumps(value)
  self.assertEqual(plain_settings({'a':[SizeDict(height=1)]}),{'a':[{'height':1,'shortest_edge':65536,'longest_edge':16777216}]})
