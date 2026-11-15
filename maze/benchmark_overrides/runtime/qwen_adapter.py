"""Native boundary and config helpers reused from frozen legacy qwen_local; new public contract."""
import hashlib,random,time,json
from .common import ROOT,PROTOCOL,sha,read_json,write_json,fingerprint
from .public_input import messages,validate
from .run_plan import THINKING_MODEL

def split_thinking_output(token_ids,decode,max_new_tokens,eos_ids=(151645,151643)):
 ids=[int(x) for x in token_ids];stopped=bool(ids and ids[-1] in eos_ids)
 body=ids[:-1] if stopped else ids
 truncated=len(ids)>=max_new_tokens and not stopped
 close=body.index(151668) if 151668 in body else None
 final=decode(body[close+1:]) if close is not None else ''
 protocol='MISSING_FINAL_BOUNDARY' if close is None else 'FINAL_PRESENT' if final.strip() else 'EMPTY_FINAL'
 return dict(response_status='TRUNCATED' if truncated else 'COMPLETED',finish_reason='length' if truncated else 'eos' if stopped else 'other',final_text=final,protocol_status=protocol,raw_generated_text=decode(ids),reasoning_text=decode(body[:close] if close is not None else body),generated_token_ids=ids,output_tokens=len(ids),has_native_final_boundary=close is not None,answer_start_token_index=close+1 if close is not None else None,answer_end_token_index=len(body) if close is not None else None,engine_status='ENGINE_STOP_OTHER' if not stopped and not truncated else 'NORMAL')

def generation_kwargs(config):
 if config.get('presence_penalty',0)!=0:raise ValueError('UNSUPPORTED_PRESENCE_PENALTY')
 return {k:config[k] for k in ('do_sample','temperature','top_p','top_k','max_new_tokens','repetition_penalty','use_cache','num_beams','eos_token_id','pad_token_id')}

def validate_native_protocol(processor,template_text):
 tokenizer=processor.tokenizer
 if tokenizer.encode('<think>',add_special_tokens=False)!=[151667] or tokenizer.encode('</think>',add_special_tokens=False)!=[151668]:raise ValueError('ADAPTER_PROTOCOL_MISMATCH:TOKEN_IDS')
 if not template_text.endswith('<|im_start|>assistant\n<think>\n'):raise ValueError('ADAPTER_PROTOCOL_MISMATCH:GENERATION_PROMPT')
 if tokenizer.pad_token_id!=151643 or tokenizer.eos_token_id!=151645:raise ValueError('ADAPTER_PROTOCOL_MISMATCH:EOS_PAD')

def validate_device_map(mapping):
 values={str(x).replace('cuda:','') for x in mapping.values()}
 if values!={'0','1'}:raise RuntimeError('FIXED_TWO_GPU_MAP_MISMATCH')
 return True

def reset_sample_rng(torch,seed,numpy_module=None,random_module=None):
 if numpy_module is None:
  import numpy as numpy_module
 random_module=random_module or random
 random_module.seed(seed);numpy_module.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def validate_generation_config(actual,checkpoint,settings):
 """Check checkpoint-specified defaults before applying the frozen overrides."""
 for key,value in checkpoint.items():
  if key in ('transformers_version','_from_model_config'):continue
  if actual.get(key)!=value:raise ValueError('GENERATION_CONFIG_MISMATCH:'+key)
 for key in ('stop_strings','suppress_tokens','begin_suppress_tokens','forced_bos_token_id','forced_eos_token_id','force_words_ids','constraints','bad_words_ids'):
  # A constraint the checkpoint itself declares (already matched above) is official, not hidden.
  if actual.get(key) not in (None,[],{}) and checkpoint.get(key)!=actual.get(key):raise ValueError('HIDDEN_GENERATION_CONSTRAINT:'+key)
 effective=dict(actual);effective.update(settings)
 # transformers 5 reports unset minimums as None (4.x: min_length 0); both mean no constraint.
 if effective.get('max_time') is not None or effective.get('min_new_tokens') not in (None,0) or effective.get('min_length') not in (None,0):raise ValueError('HIDDEN_GENERATION_CONSTRAINT:time_or_minimum')
 return effective

def sample_seed(stage,base_case_id,repeat=0,task='E12'):
 return int.from_bytes(hashlib.sha256(f'{PROTOCOL}|{task}|{stage}|{base_case_id}|{repeat}'.encode()).digest()[:8],'big')%(2**32)


def guard_native(config,scope,task=None):
 """STOP gate precedes torch/transformers imports, including direct load()."""
 if scope.get('runtime_enabled') is not True or scope.get('user_stop') is True or scope.get('stop_requested') is not False or scope.get('explicit_user_resume') is not True:raise ValueError('REAL_DISABLED:USER_STOP')
 if config.get('model_id')!=THINKING_MODEL:raise ValueError('UNCONFIRMED_MODEL')
 allowed=scope.get('allowed_tasks',[])
 if not allowed or any(t not in ('E0','E12','E3','E4','M0','M12','M3','M4') for t in allowed) or (task is not None and task not in allowed):raise ValueError('TASK_NOT_ALLOWED')
 if not all(scope.get(k) is True for k in ('offline_passed','preflight_passed','deployment_verified')):raise ValueError('REAL_GATES_INCOMPLETE')
 return True

def thinking_budget(q,input_length=0,context_limit=262144):
 validate(q)
 budget=q['max_new_tokens']['thinking']
 if budget!=(32768 if q['task'] in ('E0','M0') else 16384) or input_length+budget>context_limit:raise ValueError('BUDGET_MISMATCH')
 return budget

def original_png(path):
 """Decode an RGB PNG at its stored size; never resize or convert it."""
 from PIL import Image
 with Image.open(path) as image:
  if image.mode!='RGB' or image.format!='PNG':raise ValueError('INPUT_IMAGE_CONTRACT')
  return image.copy()

def processor_metadata(inputs,processor,image_token_id):
 """Count actual expanded image tokens, checking their processor-grid origin."""
 grid=inputs.get('image_grid_thw');grid=grid.tolist() if grid is not None else []
 patch=int(processor.image_processor.patch_size);merge=int(processor.image_processor.merge_size)
 if patch<=0 or merge<=0:raise ValueError('INVALID_PROCESSOR_GEOMETRY')
 counts=[];processed=[]
 for entry in grid:
  if len(entry)!=3 or any(type(v) is not int or v<=0 for v in entry):raise ValueError('INVALID_IMAGE_GRID')
  temporal,height,width=entry;raw=temporal*height*width
  if raw%(merge*merge):raise ValueError('INVALID_IMAGE_GRID_MERGE')
  counts.append(raw//(merge*merge));processed.append([width*patch,height*patch])
 ids=inputs['input_ids'].tolist()
 if len(ids)!=1:raise ValueError('SINGLE_SAMPLE_PROCESSOR_REQUIRED')
 if grid and image_token_id is None:raise ValueError('MISSING_IMAGE_TOKEN_ID')
 actual=sum(token==image_token_id for token in ids[0]) if image_token_id is not None else 0
 if actual!=sum(counts):raise ValueError('VISUAL_TOKEN_GRID_MISMATCH')
 return dict(visual_tokens=actual,visual_tokens_by_image=counts,image_grid_thw=grid,
             processed_image_sizes=processed,processor_patch_size=patch,processor_merge_size=merge,
             processor_image_size_settings=plain_settings(getattr(processor.image_processor,'size',None)))

def plain_settings(value):
 """JSON-safe copy of processor settings (transformers 5 uses SizeDict objects)."""
 if value is None or isinstance(value,(bool,int,float,str)):return value
 if isinstance(value,dict):return {str(k):plain_settings(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [plain_settings(v) for v in value]
 fields=getattr(value,'__dataclass_fields__',None) or {k:None for k in vars(value) if not k.startswith('_')} if hasattr(value,'__dict__') else None
 return {k:plain_settings(getattr(value,k)) for k in fields if getattr(value,k,None) is not None} if fields else str(value)

class QwenAdapter:
 def __init__(self,config,scope_path=None,metadata_root=None):self.config=config;self.model=None;self.scope_path=scope_path or ROOT/'configs/run-scope.json';self.metadata_root=__import__('pathlib').Path(metadata_root) if metadata_root is not None else ROOT/'manifests'
 def load(self):
  guard_native(self.config,read_json(self.scope_path))
  if self.model is not None:return
  candidate=read_json(ROOT/'configs/model-candidates.json')['thinking']
  if self.config.get('revision')!=candidate['revision']:raise ValueError('UNCONFIRMED_MODEL_REVISION')
  import torch,transformers
  self.torch=torch;c=self.config;model_dir=c['model_path'];candidate=read_json(ROOT/'configs/model-candidates.json')['thinking']
  for name,h in candidate['checkpoint_metadata_hashes'].items():
   if sha(__import__('pathlib').Path(model_dir)/name)!=h:raise ValueError('MODEL_METADATA_CHANGED:'+name)
  kw=dict(local_files_only=True,trust_remote_code=False)
  self.processor=transformers.AutoProcessor.from_pretrained(model_dir,**kw)
  cfg=transformers.AutoConfig.from_pretrained(model_dir,**kw)
  if getattr(cfg,'quantization_config',None):raise ValueError('QUANTIZATION_FORBIDDEN')
  self.model=transformers.Qwen3VLForConditionalGeneration.from_pretrained(model_dir,torch_dtype=torch.bfloat16,device_map='balanced',max_memory={0:'20GiB',1:'20GiB'},attn_implementation='sdpa',**kw)
  validate_device_map(self.model.hf_device_map)
  if any(p.dtype!=torch.bfloat16 for p in self.model.parameters() if p.is_floating_point()):raise ValueError('MODEL_DTYPE_MISMATCH')
  self.model.eval()
  mapping={k:str(v) for k,v in self.model.hf_device_map.items()}
  path=self.metadata_root/'actual-device-map.json'
  if path.exists() and read_json(path)['hf_device_map']!=mapping:raise ValueError('DEVICE_MAP_CHANGED')
  write_json(path,dict(hf_device_map=mapping,device_uuids=c['device_uuids']),immutable=True)
 def generate(self,q,stage,repeat=0):
  scope=read_json(self.scope_path);guard_native(self.config,scope,q['task']);validate(q)
  self.load();torch=self.torch
  from .common import relative_file
  ims=[]
  for p in q['images']:
   ims.append(original_png(relative_file(ROOT/'data/public',p)))
  msg=messages(q,ims);text=self.processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True);validate_native_protocol(self.processor,text)
  args=dict(text=[text],return_tensors='pt')
  if ims:args['images']=ims
  inputs=self.processor(**args);length=int(inputs['input_ids'].shape[-1]);budget=thinking_budget(q,length)
  image_metadata=processor_metadata(inputs,self.processor,getattr(self.model.config,'image_token_id',None))
  grid=image_metadata['image_grid_thw'];processed=image_metadata['processed_image_sizes']
  inputs=inputs.to(self.model.get_input_embeddings().weight.device)
  seed=sample_seed(stage,q['base_case_id'],repeat,task=q['task']);reset_sample_rng(torch,seed)
  settings=dict(self.config['generation'],max_new_tokens=budget)
  effective=validate_generation_config(self.model.generation_config.to_dict(),self.config['checkpoint_generation_config'],settings)
  start=time.monotonic()
  with torch.inference_mode():generated=self.model.generate(**inputs,**settings)
  ids=generated[0][length:].tolist();r=split_thinking_output(ids,lambda t:self.processor.decode(t,skip_special_tokens=False,clean_up_tokenization_spaces=False),budget)
  r.update(model_id=self.config['model_id'],revision=self.config['revision'],backend='qwen_native',independent_final=False,rendered_prompt=text,final=r['final_text'],thinking=r['reasoning_text'],raw=r['raw_generated_text'],truncated=r['response_status']=='TRUNCATED',seed=seed,repeat=repeat,input_tokens=length,elapsed_seconds=time.monotonic()-start,original_image_sizes=[list(i.size) for i in ims],processed_image_sizes=processed,image_grid_thw=grid,hf_device_map={k:str(v) for k,v in self.model.hf_device_map.items()},actual_generation=effective,unavailable_reason=None)
  r.update(image_metadata)
  return r
