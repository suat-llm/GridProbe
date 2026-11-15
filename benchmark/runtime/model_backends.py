"""v0.6 configurable backends. Importing this module never loads a model or key.

All implementations remain behind an explicitly enabled, verified run scope.
Unsupported/unconfirmed models cannot be made runnable merely with --model.
"""
import base64,json,os,time
from pathlib import Path
from .common import ROOT,read_json,relative_file,sha
from .run_plan import THINKING_MODEL
# transformers_vlm: any checkpoint natively served by AutoModelForImageTextToText (no remote code).
LOCAL_BACKENDS=('transformers_text','transformers_qwen_vl','transformers_vlm')

def generic_guard(config,scope_path,task=None):
 scope=read_json(scope_path)
 if any(scope.get(k) is not True for k in ('runtime_enabled','explicit_user_resume','offline_passed','preflight_passed','deployment_verified')) or scope.get('stop_requested') is not False or scope.get('user_stop') is True:raise ValueError('REAL_DISABLED:USER_STOP')
 if config['model_id'] not in scope.get('allowed_models',[THINKING_MODEL]):raise ValueError('UNCONFIRMED_MODEL')
 if task is not None and task not in scope.get('allowed_tasks',[]):raise ValueError('TASK_NOT_ALLOWED')
 return scope

def resolve_configuration(config_root,model_id):
 root=Path(config_root)
 path=root/'models.json'
 registry=read_json(path).get('models',{}) if path.exists() else {}
 # An explicit registry entry (e.g. a vLLM configuration) takes precedence over the legacy native Thinking config.
 if model_id==THINKING_MODEL and model_id not in registry:
  return dict(read_json(root/'model.e12-thinking.resolved.json'),model_role='vlm',role_confirmed=True,decode_kind='thinking')
 entry=registry.get(model_id,{})
 if entry.get('confirmed') is not True:raise ValueError('UNCONFIRMED_MODEL')
 if entry.get('role') not in ('pure_text','vlm'):raise ValueError('MODEL_ROLE_REQUIRED')
 config=read_json(relative_file(root,entry['config']))
 if config.get('model_id')!=model_id or not config.get('revision'):raise ValueError('UNCONFIRMED_MODEL_CONFIGURATION')
 if config.get('backend')!=entry.get('backend') or config.get('model_role')!=entry['role']:raise ValueError('MODEL_REGISTRY_MISMATCH')
 if config['backend'] not in LOCAL_BACKENDS+('vllm','openai_compatible'):raise ValueError('UNSUPPORTED_BACKEND')
 if config.get('decode_kind') not in ('instruct','thinking','provider_default'):raise ValueError('DECODE_KIND_REQUIRED')
 return dict(config,role_confirmed=True,family_id=entry.get('family_id'),pairing_id=entry.get('pairing_id'))

def validate_backend_question(config,q):
 if (config.get('backend')=='transformers_text' or config.get('model_role')=='pure_text') and q.get('images'):raise ValueError('TEXT_MODEL_IMAGE_INPUT')

def local_generation(config,q):
 kind=config.get('decode_kind')
 if kind=='instruct':return dict(do_sample=False,num_beams=1,max_new_tokens=q['max_new_tokens']['instruct'])
 generation=config.get('generation')
 if kind!='thinking' or not generation or not all(k in generation for k in ('do_sample','temperature','top_p','top_k')):raise ValueError('THINKING_GENERATION_REQUIRED')
 return dict(generation,max_new_tokens=int((config.get('max_tokens_by_task') or {}).get(q['task'],q['max_new_tokens']['thinking'])))  # v0.11

def api_budget_kind(config):
 """Token budget class for API models: decode_kind's by default; providers whose default decoding reasons
 (reasoning tokens count against the cap) may declare api_budget_kind='thinking'."""
 kind=config.get('api_budget_kind') or ('thinking' if config['decode_kind']=='thinking' else 'instruct')
 if kind not in ('instruct','thinking'):raise ValueError('API_BUDGET_KIND_INVALID')
 return kind

def effective_generation(config,q):
 if config.get('backend','qwen_native')=='qwen_native':
  return dict(config['generation'],max_new_tokens=q['max_new_tokens']['thinking'])
 if config.get('backend')=='openai_compatible':
  generation=dict(config.get('api_generation',{}));field=config.get('api_budget_field')
  if field not in ('max_tokens','max_completion_tokens'):raise ValueError('API_BUDGET_FIELD_REQUIRED')
  generation[field]=q['max_new_tokens'][api_budget_kind(config)]
  return dict(generation,stream=False)
 return local_generation(config,q)

def api_payload(q,config,image_bytes):
 validate_backend_question(config,q)
 if len(image_bytes)!=len(q.get('images',[])):raise ValueError('IMAGE_COUNT')
 content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(blob).decode('ascii'))) for blob in image_bytes]
 content.append(dict(type='text',text=q['prompt']))
 generation=dict(config.get('api_generation',{}))
 if any(k in generation for k in ('messages','model','stream')):raise ValueError('API_GENERATION_RESERVED_FIELD')
 budget_field=config.get('api_budget_field')
 if budget_field not in ('max_tokens','max_completion_tokens'):raise ValueError('API_BUDGET_FIELD_REQUIRED')
 generation[budget_field]=q['max_new_tokens'][api_budget_kind(config)]
 return dict(model=config['model_id'],messages=[dict(role='user',content=content)],stream=False,**generation)

def api_response(body,config,payload,elapsed):
 choices=body.get('choices',[])
 if len(choices)!=1:raise ValueError('ONE_API_CHOICE_REQUIRED')
 choice=choices[0];message=choice.get('message',{});content=message.get('content');refusal=message.get('refusal')
 if isinstance(content,list):
  if any(v.get('type')!='text' for v in content):raise ValueError('UNSUPPORTED_API_FINAL_CONTENT')
  content=''.join(v.get('text','') for v in content)
 if content is not None and not isinstance(content,str):raise ValueError('INVALID_API_FINAL_CONTENT')
 finish=choice.get('finish_reason');truncated=finish in ('length','max_tokens');status='TRUNCATED' if truncated else 'REFUSAL' if refusal or finish=='content_filter' else 'COMPLETED'
 usage=body.get('usage') or {};final=content or ''
 return dict(model_id=config['model_id'],revision=config['revision'],backend='openai_compatible',response_status=status,finish_reason=finish,truncated=truncated,independent_final=True,final=final,final_text=final,thinking=message.get('reasoning_content',message.get('reasoning','')) or '',raw=json.dumps(body,ensure_ascii=False),raw_response=body,output_tokens=usage.get('completion_tokens'),input_tokens=usage.get('prompt_tokens'),visual_tokens=None,processed_image_sizes=None,image_grid_thw=None,seed=payload.get('seed'),actual_generation={k:v for k,v in payload.items() if k not in ('messages','model')},elapsed_seconds=elapsed,provider_refusal=refusal,unavailable_reason='Provider image processor size and visual tokens are unavailable unless reported; not inferred',provider_usage=usage,provider_model=body.get('model'))

class APIBackend:
 """OpenAI-compatible chat endpoint. Each question is one independent request; generate_many only sends several
 at once. Transport retries cover requests that provably produced no generation (HTTP 429 rate limiting, connection
 refused, unresolvable host). A relay server error (HTTP 500/502/503/504) returns no answer at all; by the user's
 decision (2026-10-19, "完成的越快越好，你看着安排") such a request is re-sent once, and every failed attempt stays in
 the item's transport_retries. Anything else, including timeouts or a second server error, is that item's UNKNOWN."""
 RETRY_HTTP=(429,)
 RESEND_ONCE_HTTP=(500,502,503,504)
 def __init__(self,config,scope_path):self.config=config;self.scope_path=scope_path
 def load(self):
  generic_guard(self.config,self.scope_path)
  from urllib.parse import urlparse
  parsed=urlparse(self.config.get('endpoint',''))
  if parsed.scheme!='https' or not parsed.netloc or parsed.username or parsed.password:raise ValueError('EXPLICIT_HTTPS_ENDPOINT_REQUIRED')
  if not isinstance(self.config.get('api_key_env'),str) or not self.config['api_key_env']:raise ValueError('API_KEY_ENV_REQUIRED')
  # Checked before any STARTED event, so a missing key never turns a batch into UNKNOWN items.
  if not os.environ.get(self.config['api_key_env']):raise ValueError('API_KEY_UNAVAILABLE')
 def _post(self,payload):
  import random,socket
  from urllib.request import Request,urlopen
  from urllib.error import HTTPError,URLError
  # Only this real, gated method reads the explicitly named environment variable.
  key=os.environ.get(self.config['api_key_env'])
  if not key:raise ValueError('API_KEY_UNAVAILABLE')
  data=json.dumps(payload,ensure_ascii=False).encode();retries=[];attempts=int(self.config.get('transport_max_attempts',6));resent=0
  for attempt in range(1,attempts+1):
   request=Request(self.config['endpoint'],data=data,headers={'Content-Type':'application/json','Authorization':'Bearer '+key},method='POST')
   start=time.monotonic()
   try:
    with urlopen(request,timeout=float(self.config.get('timeout_seconds',7200))) as response:
     return json.loads(response.read()),time.monotonic()-start,retries
   except HTTPError as exc:
    once=exc.code in self.RESEND_ONCE_HTTP and not resent
    if (exc.code not in self.RETRY_HTTP and not once) or attempt==attempts:raise
    reason='HTTP %d'%exc.code+(' (no answer received; re-sent once)' if once else '');resent+=once
   except URLError as exc:
    if not isinstance(exc.reason,(ConnectionRefusedError,socket.gaierror)) or attempt==attempts:raise
    reason=type(exc.reason).__name__
   wait=min(300.0,float(self.config.get('transport_backoff_seconds',10))*2**(attempt-1))*(0.5+random.random()/2)
   retries.append(dict(attempt=attempt,reason=reason,wait_seconds=round(wait,1)));time.sleep(wait)
 def generate(self,q,stage,repeat=0):
  generic_guard(self.config,self.scope_path,q['task']);self.load()
  from .public_input import validate
  validate(q)
  blobs=[relative_file(ROOT/'data/public',p).read_bytes() for p in q['images']]
  payload=api_payload(q,self.config,blobs)
  body,elapsed,retries=self._post(payload)
  result=api_response(body,self.config,payload,elapsed)
  from PIL import Image
  sizes=[]
  for p in q['images']:
   with Image.open(relative_file(ROOT/'data/public',p)) as im:sizes.append(list(im.size))
  result.update(original_image_sizes=sizes,repeat=repeat,model_role=self.config['model_role'],transport_retries=retries)
  return result
 def generate_many(self,questions,stage,repeats):
  """Results in input order; an item whose request failed carries its exception instead of a result."""
  from concurrent.futures import ThreadPoolExecutor
  self.load()
  def one(item):
   try:return self.generate(item[0],stage,item[1])
   except Exception as exc:return exc
  with ThreadPoolExecutor(max_workers=max(1,int(self.config.get('concurrency',1)))) as pool:
   return list(pool.map(one,zip(questions,repeats)))

def tokenize_local_prompt(processor,text,images,*,text_only=False):
 # apply_chat_template already inserted all BOS/chat boundary tokens.
 args=dict(return_tensors='pt',add_special_tokens=False)
 if text_only:return processor(text,**args)
 args['text']=[text]
 if images:args['images']=images
 return processor(**args)

def image_token_id(processor,model_config):
 for owner,name in ((model_config,'image_token_id'),(model_config,'image_token_index'),(processor,'image_token_id')):
  value=getattr(owner,name,None)
  if isinstance(value,int):return value
 token=getattr(processor,'image_token',None);tokenizer=getattr(processor,'tokenizer',None)
 if isinstance(token,str) and tokenizer is not None:
  value=tokenizer.convert_tokens_to_ids(token)
  if isinstance(value,int) and value!=getattr(tokenizer,'unk_token_id',None):return value
 return None

def generic_image_metadata(inputs,processor,model_config):
 """Processor-side image facts for any AutoProcessor; Qwen-style grids keep the strict grid check."""
 from .qwen_adapter import processor_metadata,plain_settings
 token=image_token_id(processor,model_config)
 if inputs.get('image_grid_thw') is not None and hasattr(getattr(processor,'image_processor',None),'merge_size'):
  return dict(processor_metadata(inputs,processor,token),image_token_id=token,visual_token_source='image_grid_thw')
 ids=inputs['input_ids'].tolist()
 if len(ids)!=1:raise ValueError('SINGLE_SAMPLE_PROCESSOR_REQUIRED')
 pixels=inputs.get('pixel_values');shape=list(pixels.shape) if pixels is not None else None
 tiles=shape[0] if shape and len(shape)==4 else 1
 processed=[[shape[-1],shape[-2]]]*tiles if shape else []
 # Packed-patch processors (MiniCPM-V) report each slice's patch grid as target_sizes (h, w).
 targets=inputs.get('target_sizes');patch=getattr(getattr(processor,'image_processor',None),'patch_size',None)
 if targets is not None and isinstance(patch,int):processed=[[int(w)*patch,int(h)*patch] for h,w in targets.tolist()]
 # Pooled-patch processors (Gemma 4) give each real patch's (x, y) grid position; padding slots are negative.
 positions=inputs.get('image_position_ids');pool=getattr(getattr(processor,'image_processor',None),'pooling_kernel_size',None)
 if positions is not None and isinstance(patch,int) and isinstance(pool,int):
  processed=[]
  for image in positions.tolist():
   real=[p for p in image if min(p)>=0]
   processed.append([(max(p[0] for p in real)+1)*patch*pool,(max(p[1] for p in real)+1)*patch*pool] if real else None)
 return dict(visual_tokens=sum(t==token for t in ids[0]) if token is not None else None,image_token_id=token,
             visual_token_source='image_token_count' if token is not None else 'unavailable',
             image_grid_thw=None,pixel_values_shape=shape,processed_image_sizes=processed,
             processor_image_size_settings=plain_settings(getattr(getattr(processor,'image_processor',None),'size',None)))

def decode_completion(ids,decode,budget,eos_ids,*,thinking=False,closing_ids=None):
 eos_ids=eos_ids if isinstance(eos_ids,(list,tuple,set)) else [eos_ids]
 stopped=bool(ids and ids[-1] in eos_ids);body=ids[:-1] if stopped else ids
 truncated=len(ids)>=budget and not stopped
 final=decode(body);reasoning='';boundary=False
 if thinking:
  closing=list(closing_ids or [])
  at=next((j for j in range(len(body)-len(closing)+1) if body[j:j+len(closing)]==closing),None) if closing else None
  reasoning=decode(body[:at] if at is not None else body);final=decode(body[at+len(closing):]) if at is not None else '';boundary=at is not None
 return dict(final=final,thinking=reasoning,truncated=truncated,has_native_final_boundary=boundary,finish_reason='length' if truncated else 'eos' if stopped else 'other')

class TransformersBackend:
 def __init__(self,config,scope_path,metadata_root):self.config=config;self.scope_path=scope_path;self.metadata_root=Path(metadata_root);self.model=None
 def load(self):
  generic_guard(self.config,self.scope_path)
  if self.model is not None:return
  cfg=self.config
  for name,digest in cfg.get('checkpoint_metadata_hashes',{}).items():
   if sha(relative_file(Path(cfg['model_path']),name))!=digest:raise ValueError('MODEL_METADATA_CHANGED:'+name)
  if not cfg.get('checkpoint_metadata_hashes'):raise ValueError('VERIFIED_CHECKPOINT_METADATA_REQUIRED')
  import torch,transformers
  self.torch=torch;kwargs=dict(local_files_only=True,trust_remote_code=False)
  if cfg['backend']=='transformers_text':
   self.processor=transformers.AutoTokenizer.from_pretrained(cfg['model_path'],**kwargs);model_class=transformers.AutoModelForCausalLM
  elif cfg['backend']=='transformers_qwen_vl':
   self.processor=transformers.AutoProcessor.from_pretrained(cfg['model_path'],**kwargs);model_class=transformers.Qwen3VLForConditionalGeneration
  elif cfg['backend']=='transformers_vlm':
   self.processor=transformers.AutoProcessor.from_pretrained(cfg['model_path'],**kwargs);model_class=transformers.AutoModelForImageTextToText
  else:raise ValueError('UNSUPPORTED_LOCAL_BACKEND')
  dtype_key='dtype' if int(transformers.__version__.split('.')[0])>=5 else 'torch_dtype'
  load_args={dtype_key:torch.bfloat16,'device_map':cfg.get('device_map','balanced'),'attn_implementation':cfg.get('attn_implementation','sdpa'),**kwargs}
  if cfg.get('max_memory'):load_args['max_memory']={int(k):v for k,v in cfg['max_memory'].items()}
  self.model=model_class.from_pretrained(cfg['model_path'],**load_args);self.model.eval()
  if getattr(self.model.config,'quantization_config',None):raise ValueError('QUANTIZATION_NOT_AUTHORIZED')
 def generate(self,q,stage,repeat=0):
  generic_guard(self.config,self.scope_path,q['task']);validate_backend_question(self.config,q);self.load()
  from .qwen_adapter import original_png,processor_metadata,reset_sample_rng,sample_seed
  from .public_input import messages,validate
  validate(q);torch=self.torch;cfg=self.config
  ims=[original_png(relative_file(ROOT/'data/public',p)) for p in q['images']]
  msg=[dict(role='user',content=q['prompt'])] if cfg['backend']=='transformers_text' else messages(q,ims);template_args=dict(tokenize=False,add_generation_prompt=True,**cfg.get('chat_template_kwargs',{}))
  if cfg['backend']=='transformers_text':template_args.setdefault('enable_thinking',cfg['decode_kind']=='thinking')
  text=self.processor.apply_chat_template(msg,**template_args)
  device=self.model.get_input_embeddings().weight.device
  if cfg['backend']=='transformers_text':inputs=tokenize_local_prompt(self.processor,text,[],text_only=True);image_meta=dict(visual_tokens=0,processed_image_sizes=[],image_grid_thw=[])
  elif cfg['backend']=='transformers_vlm':
   # The processor's own chat path inserts image placeholders and special tokens exactly once.
   inputs=self.processor.apply_chat_template(msg,**dict(template_args,tokenize=True,return_dict=True,return_tensors='pt'))
   image_meta=generic_image_metadata(inputs,self.processor,self.model.config)
  else:
   inputs=tokenize_local_prompt(self.processor,text,ims);image_meta=processor_metadata(inputs,self.processor,getattr(self.model.config,'image_token_id',None))
  length=int(inputs['input_ids'].shape[-1])
  if cfg['backend']=='transformers_vlm':inputs={k:(v.to(device,dtype=torch.bfloat16) if hasattr(v,'is_floating_point') and v.is_floating_point() else v.to(device) if hasattr(v,'to') else v) for k,v in inputs.items()}
  else:inputs=inputs.to(device)
  seed=sample_seed(stage,q['base_case_id'],repeat,task=q['task']);reset_sample_rng(torch,seed)
  generation=local_generation(cfg,q)
  if cfg.get('stop_on_tokenizer_eos'):
   # Checkpoints without generation_config.json stop only on the config eos; the chat turn ends at the tokenizer eos.
   base=self.model.generation_config.eos_token_id;base=[base] if isinstance(base,int) else list(base or [])
   generation['eos_token_id']=sorted(set(base)|{getattr(self.processor,'tokenizer',self.processor).eos_token_id})
  from .qwen_adapter import validate_generation_config
  effective=validate_generation_config(self.model.generation_config.to_dict(),cfg.get('checkpoint_generation_config',{}),generation)
  start=time.monotonic()
  with torch.inference_mode():generated=self.model.generate(**inputs,**generation)
  ids=generated[0][length:].tolist();tokenizer=getattr(self.processor,'tokenizer',self.processor)
  eos_ids=effective.get('eos_token_id') or tokenizer.eos_token_id
  decode=lambda seq:tokenizer.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False)
  closing=cfg.get('thinking_close','</think>')
  decoded=decode_completion(ids,decode,generation['max_new_tokens'],eos_ids,thinking=cfg['decode_kind']=='thinking',closing_ids=tokenizer.encode(closing,add_special_tokens=False) if cfg['decode_kind']=='thinking' else None)
  final=decoded.pop('final');truncated=decoded['truncated']
  return dict(model_id=cfg['model_id'],revision=cfg['revision'],model_role=cfg['model_role'],backend=cfg['backend'],response_status='TRUNCATED' if truncated else 'COMPLETED',independent_final=cfg['decode_kind']=='instruct',final=final,final_text=final,raw=decode(ids),rendered_prompt=text,output_tokens=len(ids),input_tokens=length,seed=seed,actual_generation=effective,generation_overrides=generation,elapsed_seconds=time.monotonic()-start,original_image_sizes=[list(i.size) for i in ims],unavailable_reason=None,**decoded,**image_meta)


def create_backend(config,scope_path,metadata_root):
 backend=config.get('backend','qwen_native')
 if backend=='qwen_native':
  from .qwen_adapter import QwenAdapter
  return QwenAdapter(config,scope_path=scope_path,metadata_root=metadata_root)
 if backend=='openai_compatible':return APIBackend(config,scope_path)
 if backend in LOCAL_BACKENDS:return TransformersBackend(config,scope_path,metadata_root)
 if backend=='vllm':
  from .vllm_backend import VLLMBackend
  return VLLMBackend(config,scope_path,metadata_root)
 raise ValueError('UNSUPPORTED_BACKEND')
