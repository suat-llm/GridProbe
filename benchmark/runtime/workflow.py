"""Frozen selection, offline integration and local evidence orchestration."""
import json,hashlib,math
from collections import Counter
from .common import ROOT,PROTOCOL,TASKS,EXPECTED,now,read_json,read_jsonl,write_json,write_jsonl,sha,fingerprint
from .analysis import load_task
from .public_input import messages,validate
from .records import save_response,load_responses,reconcile,event,coverage
def check_task(task):
 if task=='E2':raise ValueError('E2_SHARED_WITH_E12: E1/E2 use one E12 output')
 if task not in TASKS:raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+task)
 return task
def load(task):return load_task(check_task(task))
def manifest(task,items,**metadata):return dict(protocol_id=PROTOCOL,status='COMPLETE',task=task,items=[dict(task=task,sample_id=s) for s in items],**metadata)
def manifests(write=True):
 out={};allitems=[]
 for task in ('E0','E12','E3','E4'):
  p,ix,t=load_task(task);by={q['sample_id']:q for q in p}
  if task=='E0':
   first=min(ix.values(),key=lambda i:(i['p_star'],i['n'],i['k'],i['board_id']))['base_case_id'];ids=sorted(q['sample_id'] for q in p if q['base_case_id']==first)
  elif task=='E12':
   ids=[]
   for cat,cond in zip(('wall','floor','goal','box','player'),('img_warehouse_line',)*3+('text','text_ruler')):
    ids.append(min(q['sample_id'] for q in p if q['condition']['name']==cond and ix[q['sample_id']]['category']==cat))
  elif task=='E3':
   ids=[]
   for kind in ('walk','wall','push','box_wall','box_box'):
    cond='image' if kind in ('walk','push','box_box') else 'text'
    ids.append(min(q['sample_id'] for q in p if q['condition']['name']==cond and ix[q['sample_id']]['type']==kind))
  else:
   board=min(i['board_id'] for i in ix.values());ids=[]
   for h,cond in ((5,'image_ruler'),(5,'text_ruler'),(10,'image_ruler'),(15,'text_ruler'),(20,'image_ruler')):
    ids.append(next(q['sample_id'] for q in p if ix[q['sample_id']]['board_id']==board and ix[q['sample_id']]['h']==h and q['condition']['name']==cond))
  out[f'compat-{task.lower()}.json']=manifest(task,ids,dispatch='EXPORT_MOCK_ONLY');allitems+=out[f'compat-{task.lower()}.json']['items']
 out['compat.json']=dict(protocol_id=PROTOCOL,status='COMPLETE',items=allitems,dispatch='EXPORT_MOCK_ONLY')
 p,ix,_=load_task('E12');ids=[]
 matrix=[('img_flat_line',('wall','floor')),('img_flat_line_ruler',('goal','box')),('img_flat_noline',('player','wall')),('img_flat_noline_ruler',('floor','goal')),('img_warehouse_line',('box','player')),('img_warehouse_line_ruler',('wall','floor')),('img_warehouse_noline',('goal','box')),('img_warehouse_noline_ruler',('player','wall')),('text',('floor','goal')),('text_ruler',('box','player'))]
 for cond,cats in matrix:
  for cat in cats:ids.append(min(q['sample_id'] for q in p if q['condition']['name']==cond and ix[q['sample_id']]['category']==cat))
 out['compat-e12-thinking.json']=manifest('E12',ids,selection='section17.3 fixed condition/category matrix; first base_case_id',stage='compat',repeat=0)
 order=sorted((q['sample_id'] for q in p),key=lambda s:(hashlib.sha256((PROTOCOL+'|formal-order|'+s).encode()).hexdigest(),s))
 out['formal-e12-thinking.json']=manifest('E12',order,order_rule='SHA256(protocol_id|formal-order|sample_id),sample_id',stage='formal',repeat=0)
 repeats=[]
 from .run_plan import repeat_selected
 for task in TASKS:
  p,ix,_=load_task(task)
  for q in p:
   if repeat_selected(q['sample_id']):
    repeats.extend(dict(task=task,sample_id=q['sample_id'],board_id=ix[q['sample_id']]['board_id'],repeat=r) for r in (1,2))
 out['future-stability-repeats.json']=dict(protocol_id=PROTOCOL,status='EXPORT_ONLY',runtime_enabled=False,selection='sample_id MD5 integer modulo 10 == 0; extra repeats 1 and 2; main repeat 0',items=repeats)

 if write:
  for name,value in out.items():write_json(ROOT/'manifests'/name,value)
 return out
def export_rows(task,questions):
 check_task(task)
 return [dict(sample_id=q['sample_id'],task=task,source='EXPORT_ONLY',model_generation=False,messages=messages(q),max_new_tokens=q.get('max_new_tokens'),public_fingerprint=fingerprint(q)) for q in questions]
def select_questions(task,sample_list=None,conditions=None,only_text=False):
 p,_,_=load(task)
 if sample_list:
  path=ROOT/sample_list;spec=read_json(path);ids=[r['sample_id'] for r in spec['items'] if r.get('task',task)==task];by={q['sample_id']:q for q in p}
  if len(ids)!=len(set(ids)) or not set(ids)<=set(by):raise ValueError('INVALID_SAMPLE_LIST')
  p=[by[s] for s in ids]
 existing={q['condition']['name'] for q in p}
 if conditions and not set(conditions)<=existing:raise ValueError('UNKNOWN_CONDITION')
 p=[q for q in p if (not conditions or q['condition']['name'] in conditions) and (not only_text or q['condition']['modality']=='text')]
 if not p:raise ValueError('EMPTY_SELECTION')
 return p
def mock(task,questions=None):
 p,ix,truth=load(task);expected=[q['sample_id'] for q in p];p=questions or p;ids=[q['sample_id'] for q in p];dest=ROOT/'runs/mock'/task
 existing=load_responses(dest,'mock');known={r['sample_id'] for r in existing}
 for q in p:
  sid=q['sample_id']
  if sid in known:continue
  final=json.dumps(truth[sid],ensure_ascii=False);r=dict(source='mock',run_id='mock-'+task,model_id='MOCK_TRUTH',revision=None,sample_id=sid,repeat=0,seed=None,attempt=1,input_manifest_version=q['protocol_id'],input_fingerprint=fingerprint(q),raw=final,thinking='',final=final,final_text=final,independent_final=True,response_status='COMPLETED',finish_reason='mock',truncated=False,input_tokens=None,output_tokens=None,started_at=now(),finished_at=now(),elapsed_seconds=None,processed_image_sizes=None,error_category=None,unavailable_reason='Synthetic truth fixture; no model, tokenizer, GPU, or network invoked')
  save_response(dest,expected,r)
 return reconcile(dest,expected,'mock')
def input_inventory():
 files=[p for folder in ('data/public','data/private','shared','skins') for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.tmp')]
 files += [ROOT/'configs/protocol.json',ROOT/'configs/pipeline.json']
 files += [ROOT/'manifests'/name for name in manifests(write=False)]
 return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}
def freeze():
 accepted=read_json(ROOT/'reports/offline/scope-acceptance.json')
 if accepted.get('status')!='PASS':raise ValueError('SCOPE_ACCEPTANCE_REQUIRED')
 files=input_inventory()
 if accepted['input_inventory']!=files:raise ValueError('ACCEPTANCE_INPUTS_CHANGED')
 content=dict(protocol_id=PROTOCOL,scope_id='sokostate-e0-e4-v1',files=files)
 content['fingerprint']=fingerprint(content)
 from .release import active_freeze
 original=ROOT/'manifests/input-freeze.json'
 if not original.exists():
  path_input=original;write_json(path_input,content,immutable=True)
 elif read_json(active_freeze())['files']==files:
  path_input=active_freeze();content=read_json(path_input)
 else:
  previous_inputs=[original]+sorted((ROOT/'manifests').glob('input-freeze-*.json'))
  number=len(previous_inputs)+1;path_input=ROOT/'manifests'/f'input-freeze-{number:03d}.json'
  content['previous_input_freeze_sha256']=sha(active_freeze())
  content['fingerprint']=fingerprint({k:v for k,v in content.items() if k!='fingerprint'})
  write_json(path_input,content,immutable=True)
 write_json(ROOT/'manifests/active-input-freeze.json',dict(manifest=str(path_input.relative_to(ROOT)),sha256=sha(path_input)))
 code_files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*.py')) if not any(x in p.parts for x in ('runs','deliverables','revisions','__pycache__'))}
 previous=sorted((ROOT/'manifests').glob('code-build-scope-*.json'))
 if previous and read_json(previous[-1])['files']==code_files:
  path=previous[-1];build=read_json(path)
 else:
  number=int(previous[-1].stem.rsplit('-',1)[1])+1 if previous else 1
  path=ROOT/'manifests'/f'code-build-scope-{number:03d}.json'
  build=dict(scope_id='sokostate-e0-e4-v1',build_id=f'scope-build-{number:03d}',files=code_files,input_freeze_sha256=sha(path_input),input_freeze_manifest=str(path_input.relative_to(ROOT)),previous_build_sha256=sha(previous[-1]) if previous else None)
  build['fingerprint']=fingerprint(build);write_json(path,build,immutable=True)
 return dict(input_files=len(files),fingerprint=content['fingerprint'],code_files=len(code_files),code_fingerprint=build['fingerprint'],code_manifest=str(path.relative_to(ROOT)))
def status(*, run_directory=None, output_roots=None, write=False):
 from .run_registry import discover_runs
 imported=read_json(ROOT/'manifests/e12-import-latest.json') if (ROOT/'manifests/e12-import-latest.json').exists() else {}
 tasks={}
 for task in TASKS:
  directory=ROOT/'runs/formal/qwen-thinking-e12-formal-v1' if task=='E12' else ROOT/'runs/formal'/('NOT_RUN-'+task)
  responses=load_responses(directory,'real');c=coverage([q['sample_id'] for q in load_task(task)[0]],responses)
  tasks[task]=dict(planned=EXPECTED[task],saved=len(responses),missing=c['missing_count'],status='RESPONSES_SAVED' if c['status']=='COMPLETE' else imported.get('remote_state','PARTIAL_SNAPSHOT') if responses else 'NOT_RUN',formal_accuracy=None)
 compat={p.name:len(load_responses(p,'real')) for p in (ROOT/'runs/compat/qwen-thinking-e12').glob('round-*')}
 result=dict(scope_id='sokostate-e0-e4-v1',protocol_id=PROTOCOL,checked_at=now(),experiments=['E0','E1','E2','E3','E4'],tasks=tasks,planned_unique_inputs=sum(EXPECTED.values()),saved_unique_inputs=sum(x['saved'] for x in tasks.values()),E1_E2_shared=True,compatibility=dict(expected_per_round=20,saved_by_round=compat),source_snapshot=imported,local_dispatch_enabled=False)
 result.update(discover_runs(ROOT, output_roots=output_roots, run_directory=run_directory))
 retired=ROOT/'manifests/legacy-e12-retired.json'
 if retired.exists():
  result['tasks_scope']='no formal responses yet; legacy E12 responses retired 2026-10-18 (manifests/legacy-e12-retired.json); see runs and active_run for explicit new runs'
  result['legacy_e12_retired']=read_json(retired)['raw_responses']
 else:result['tasks_scope']='legacy imported baseline; see runs and active_run for explicit new runs'
 result['legacy_import']=dict(tasks=tasks, source_snapshot=imported)
 if write:write_json(ROOT/'status.json',result)
 return result
