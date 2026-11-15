"""Task-separated reports with explicit observed/complete coverage contracts."""
import csv,json,html,os
from collections import defaultdict,Counter
from .common import ROOT,TASKS,EXPECTED,fingerprint,read_jsonl,read_json,write_json,write_bytes,now
from .records import load_responses,coverage
from .schemas import score,CATS,parse_response,E0_OUTCOMES,E0_DEADLOCK_TYPES,E0_VERSION
from .statistics import grouped,paired
METRICS={'E0':['success'],'E12':['object','position','joint'],'E3':['type','start','end','joint','consistent'],'E4':['strict_trajectory_exact','strict_final_exact','start','strict_start']}
def csv_write(p,rows,fields=None):
 p.parent.mkdir(parents=True,exist_ok=True)
 fields=fields if fields is not None else list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def load_task(task):
 if task not in TASKS:raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+task)
 p=read_jsonl(ROOT/'data/public'/f'{task}.jsonl');ix={r['sample_id']:r for r in read_jsonl(ROOT/'data/private'/f'{task}-index.jsonl')};truth={r['sample_id']:r['answer'] for r in read_jsonl(ROOT/'data/private'/f'{task}-answers.jsonl')};return p,ix,truth

def e0_outcomes(rows,out):
 """Five terminal bins, as E0/score.py. A solver limit counts as still solvable (unfinished); the count of rows that
 rely on that assumption (outcome_status ORACLE_LIMIT_ASSUMED_SOLVABLE) is reported as a note, never a sixth bin."""
 limited=lambda rs:sum(r.get('outcome_status')=='ORACLE_LIMIT_ASSUMED_SOLVABLE' for r in rs)
 counts={o:sum(r['outcome']==o for r in rows) for o in E0_OUTCOMES}
 bad={r['outcome'] for r in rows if r['outcome'] not in E0_OUTCOMES}
 if bad:raise ValueError('UNKNOWN_E0_OUTCOME:'+str(bad))
 by_condition={};table=[];deadlocks=[r for r in rows if r['outcome']=='deadlock']
 for cond in sorted({r['condition'] for r in rows}):
  rs=[r for r in rows if r['condition']==cond];c={o:sum(r['outcome']==o for r in rs) for o in E0_OUTCOMES}
  subtypes={kind:sum(r['outcome']=='deadlock' and r['dead_type']==kind for r in rs) for kind in E0_DEADLOCK_TYPES}
  by_condition[cond]=dict(total=len(rs),counts=c,rates={o:c[o]/len(rs) for o in E0_OUTCOMES},deadlock_types=subtypes,oracle_limit_unfinished_count=limited(rs))
 # E0/score.py columns first: model, condition, the five outcome rates under their bare names, and
 # deadlock_types as the Counter of observed subtypes; counts and the solver-limit note follow.
 for model,cond in sorted({(r.get('model'),r['condition']) for r in rows},key=lambda k:(str(k[0]),k[1])):
  rs=[r for r in rows if (r.get('model'),r['condition'])==(model,cond)];c={o:sum(r['outcome']==o for r in rs) for o in E0_OUTCOMES}
  observed={kind:n for kind in E0_DEADLOCK_TYPES if (n:=sum(r['outcome']=='deadlock' and r['dead_type']==kind for r in rs))}
  table.append(dict(model=model,condition=cond,**{o:c[o]/len(rs) for o in E0_OUTCOMES},deadlock_types=observed,
                    total=len(rs),**{o+'_count':c[o] for o in E0_OUTCOMES},oracle_limit_unfinished_count=limited(rs)))
 types={kind:sum(r['dead_type']==kind for r in deadlocks) for kind in E0_DEADLOCK_TYPES}
 steps=[dict(step=t,count=sum(r['dead_at']==t for r in deadlocks),known_first_count=sum(r['dead_at']==t and r['first_deadlock_step_known'] for r in deadlocks)) for t in sorted({r['dead_at'] for r in deadlocks})]
 csv_write(out/'e0_outcomes.csv',table,fields=['model','condition',*E0_OUTCOMES,'deadlock_types','total',*[o+'_count' for o in E0_OUTCOMES],'oracle_limit_unfinished_count'])
 csv_write(out/'e0_deadlocks.csv',[dict(sample_id=r.get('sample_id'),condition=r['condition'],dead_at=r['dead_at'],dead_type=r['dead_type'],first_deadlock_step_known=r['first_deadlock_step_known']) for r in deadlocks],fields=['sample_id','condition','dead_at','dead_type','first_deadlock_step_known'])
 return dict(outcomes=counts,outcomes_by_condition=by_condition,oracle_limit_unfinished_count=limited(rows),deadlock_types=types,deadlock_steps=steps,scoring_version=E0_VERSION)
def e12_effects(rows,expected_cases=None):
 effects={}
 def add(name,coeff):
  effects[name]={metric:paired(rows,coeff,metric,expected_cases=expected_cases) for metric in METRICS['E12']}
 for skin in ('flat','warehouse'):
  for ruler in ('','_ruler'):add('grid:'+skin+ruler,{f'img_{skin}_line{ruler}':1,f'img_{skin}_noline{ruler}':-1})
  for grid in ('line','noline'):
   add('ruler:'+skin+':'+grid,{f'img_{skin}_{grid}_ruler':1,f'img_{skin}_{grid}':-1})
   for ruler in ('','_ruler'):add('image-text:'+skin+':'+grid+ruler,{f'img_{skin}_{grid}{ruler}':1,'text'+ruler:-1})
  add('grid-ruler-interaction:'+skin,{f'img_{skin}_line_ruler':1,f'img_{skin}_noline_ruler':-1,f'img_{skin}_line':-1,f'img_{skin}_noline':1})
 for grid in ('line','noline'):
  for ruler in ('','_ruler'):add('whole-skin:'+grid+ruler,{f'img_warehouse_{grid}{ruler}':1,f'img_flat_{grid}{ruler}':-1})
 add('ruler:text',{'text_ruler':1,'text':-1});return effects

def e4_curves(rows,out):
 curves=[];intersections=[]
 bycase=defaultdict(list)
 for r in rows:bycase[r['base_case_id']].append(r)
 both={c for c,rs in bycase.items() if len(rs)==2 and all(r['start'] for r in rs)}
 for c in sorted(both):intersections.append(dict(base_case_id=c,sample_ids=[r['sample_id'] for r in bycase[c]]))
 write_json(out/'both-start-correct.json',intersections)
 for subset in ('all','condition_start_correct','both_start_correct'):
  selected=[r for r in rows if subset=='all' or subset=='condition_start_correct' and r['start'] or subset=='both_start_correct' and r['base_case_id'] in both]
  for cond,h in sorted({(r['condition'],r['h']) for r in selected}):
   rs=[r for r in selected if r['condition']==cond and r['h']==h]
   for t in range(h+1):
    risk=[r for r in rs if not r['invalid'] and all(r['step_exact'][:t])];failure=sum(r['first_error_step']==t for r in risk)
    curves.append(dict(subset=subset,condition=cond,h=h,t=t,n=len(rs),step_exact=sum(r['step_exact'][t] for r in rs)/len(rs),prefix_survival=sum(r['prefix_survival'][t] for r in rs)/len(rs),conditional_hazard=failure/len(risk) if risk else None,at_risk=len(risk),format_invalid=sum(r['invalid'] for r in rs),hazard_scope='格式合规输出中的条件风险'))
 csv_write(out/'curves-by-h.csv',curves)
 return curves

def _card(q,index,truth,r,base):
 esc=lambda v:html.escape(str(v));parts=[]
 for p in q['images']:
  src=os.path.relpath(ROOT/'data/public'/p,base)
  parts.append(f'<div class="board"><img loading="lazy" width="768" height="768" src="{esc(src)}" alt="模型原图" /></div>')
 pred=r.get('pred_position');loc='无法落在有效格'
 if pred:
  row,col=pred;n=index['n'];m=index.get('m',n)
  if 1<=row<=n and 1<=col<=m:loc=f'第{row}行第{col}列，原格字符 {index["rows"][row-1][col-1]}'
 if pred:
  dr=r.get('dr');dc=r.get('dc');loc+=f'；行偏差{dr}，列偏差{dc}，Manhattan={r.get("manhattan")}'
  if dr is not None and dc is not None:
   loc+='；'+(('向下' if dr>0 else '向上')+str(abs(dr))+'格' if dr else '行不偏')+'、'+(('向右' if dc>0 else '向左')+str(abs(dc))+'格' if dc else '列不偏')
 if pred and q['images'] and 'position' in truth:
  import math
  x0=32*math.floor((768-48*index.get('m',index['n']))/64);y0=32*math.floor((768-48*index['n'])/64)
  image_src=esc(os.path.relpath(ROOT/'data/public'/q['images'][0],base));rects=[]
  for cell,color in ((truth['position'],'#18a558'),(pred,'#0080ff')):
   rr,cc=cell;rects.append(f'<rect x="{x0+(cc-1)*48+3}" y="{y0+(rr-1)*48+3}" width="42" height="42" fill="none" stroke="{color}" stroke-width="4"/>')
  parts.append(f'<details><summary>报告标注副本：绿色真值，蓝色预测（不进入模型输入）</summary><svg viewBox="0 0 768 768" width="768" style="max-width:100%"><image href="{image_src}" width="768" height="768"/>'+''.join(rects)+'</svg></details>')
 parts.append('<pre>'+esc(q['prompt'])+'</pre><p>标准答案：'+esc(json.dumps(truth,ensure_ascii=False))+'</p>')
 if r:
  parts.append(('<p>预测位置：'+esc(loc)+'</p>' if pred is not None else '')+'<pre>'+esc(r.get('final',''))+'</pre>')
 else:parts.append('<details><summary>程序回放（人工核对，不进入模型输入）</summary><pre>'+esc(json.dumps({k:index.get(k) for k in ('reference','actions','trajectory','boxes_trajectory') if k in index},ensure_ascii=False))+'</pre></details>')
 return '<article><h3>'+esc(q['sample_id'])+'</h3>'+''.join(parts)+'</article>'
STYLE='<style>body{font:16px system-ui;margin:24px;max-width:1100px}article{border:1px solid #aaa;padding:16px;margin:20px 0}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f5;padding:12px}.notice{background:#fff3bf;padding:14px}</style>'
def examples(task,public,ix,truth,rows,out,label):
 dest=out/'examples';dest.mkdir(parents=True,exist_ok=True);pub={r['sample_id']:r for r in public};buckets=defaultdict(list)
 names={'E12':['对象错但坐标对','对象对但坐标偏一格','对象对但坐标偏多格','对象与坐标均错','坐标格式或截断失败'],
        'E0':['deadlock','unfinished','no_push','no_output'],
        'E3':['输出格式失败','步类型错误','起点或终点错误','字段不自洽'],
        'E4':['轨迹格式失败','起点错误','完整轨迹错误']}[task]
 for r in sorted(rows,key=lambda x:x['sample_id']):
  cat=None
  if task=='E12':
   # A truncated reply that still parsed is scored like any other; only a missing coordinate is a format failure.
   if r['pred_position'] is None:cat=names[4]
   elif not r['object'] and r['position']:cat=names[0]
   elif r['object'] and r['manhattan']==1:cat=names[1]
   elif r['object'] and r['manhattan']>1:cat=names[2]
   elif not r['object'] and not r['position']:cat=names[3]
  elif task=='E0':cat=None if r['outcome']=='success' else r['outcome']
  elif task=='E3':
   if r['invalid']:cat=names[0]
   elif not r['type']:cat=names[1]
   elif not r['start'] or not r['end']:cat=names[2]
   elif not r['consistent']:cat=names[3]
  elif task=='E4':
   if r['invalid']:cat=names[0]
   elif not r['start']:cat=names[1]
   elif not r['strict_trajectory_exact']:cat=names[2]
  if cat:buckets[cat].append(r)
 parts=[]
 for cat in names:
  rs=buckets[cat];parts.append(f'<h2>{html.escape(cat)}：共{len(rs)}例，展示{min(3,len(rs))}例</h2>')
  for r in rs[:3]:parts.append(_card(pub[r['sample_id']],ix[r['sample_id']],truth[r['sample_id']],r,dest))
 if not any(buckets.values()):parts.append('<p>当前保存的输出中未观察到错误；未运行不代表全量正确。</p>')
 text='<!doctype html><meta charset="utf-8">'+STYLE+f'<h1>{label} {task} 错题图册</h1><p class="notice">原图与标准答案分别展示；报告中的标注不进入模型输入。</p>'+''.join(parts)
 write_bytes(dest/'index.html',text.encode())

def _by_condition(rows,metric,field):
 return {cond:grouped([r for r in rows if r['condition']==cond],metric,field) for cond in sorted({r['condition'] for r in rows})}

def _runtime_summary(rows,split_conditions=True):
 result={}
 for field,alias in [('output_tokens','output_tokens'),('input_tokens','input_tokens'),('visual_tokens','visual_tokens'),('elapsed_seconds','recorded_elapsed_seconds')]:
  values=[r[field] for r in rows if type(r.get(field)) in (int,float)]
  result[alias]=sum(values) if values else None
  result[field+'_available_count']=len(values);result[field+'_missing_count']=len(rows)-len(values)
 result.update(processed_image_sizes=dict(Counter(json.dumps(r.get('processed_image_sizes')) for r in rows)),
               invalid_rate=sum(r['invalid'] for r in rows)/len(rows) if rows else None,
               truncation_rate=sum(r['truncated'] for r in rows)/len(rows) if rows else None)
 if split_conditions:result['by_condition']={condition:_runtime_summary([r for r in rows if r['condition']==condition],False) for condition in sorted({r['condition'] for r in rows})}
 return result

def _record_metadata(response,q,index,merge_size):
 fields=('model_id','revision','run_id','repeat','attempt','seed','source','started_at','finished_at','input_tokens','output_tokens','elapsed_seconds','wall_seconds','processed_image_sizes','original_image_sizes','image_grid_thw','visual_tokens','input_freeze_sha256','input_manifest_sha256','input_manifest_version','code_build_sha256','resolved_config_fingerprint','actual_generation','model_role','role_confirmed','model_family_id','pairing_id','comparison_config','response_status','finish_reason','protocol_id')
 data={key:response.get(key) for key in fields};data['model']=response.get('model_id',response.get('model'))
 for key in ('base_board_id','state_id','constructed','quota_level','actions','action','types','type_counts','prefix_counts','root_actions','quadrant','query_quadrant','source','generation','attempts_by_level','action_generation','sequence_seed','sequence_seed_rule','seq_id','n_blocked','n_push'):
  if key in index:data['dataset_source' if key=='source' else key]=index[key]
 if data.get('visual_tokens') is None:
  if not q.get('images'):data.update(visual_tokens=0,visual_tokens_provenance='text input has no image tokens')
  elif data.get('image_grid_thw') and merge_size:
   data.update(visual_tokens=sum(int(g[0])*int(g[1])*int(g[2])//(merge_size**2) for g in data['image_grid_thw']),visual_tokens_provenance='derived from recorded image_grid_thw / frozen merge_size squared')
  else:data['visual_tokens_provenance']='unavailable: image token count or verified processor grid absent'
 return data

def load_run_responses(directory,source,task,root=ROOT):
 """Read primary raw plus separately stored stability repeat streams."""
 responses=load_responses(directory,source)
 for repeat_dir in sorted(directory.glob('repeat-*')):
  if repeat_dir.is_dir():responses.extend(load_responses(repeat_dir,source))
 if source=='mock':
  for repeat_dir in sorted((root/'runs/mock-stability'/task).glob('repeat-*')):
   if repeat_dir.is_dir():responses.extend(load_responses(repeat_dir,source))
 return responses

MERGE_UNIQUE_FIELDS=('input_freeze_sha256','code_build_sha256','protocol_id','input_manifest_version','resolved_config_fingerprint','score_version')

def merge_run_responses(directories,source,task,root=ROOT):
 """One model's answers spread over several runs (re-sends of never-answered items, or the never-dispatched part of a
 paused run split into pieces). Every (sample_id, repeat) must be answered by exactly one run; an overlap is an error."""
 responses=[];seen={}
 for directory in directories:
  for r in load_run_responses(directory,source,task,root):
   key=(r['sample_id'],r['repeat'])
   if key in seen:raise ValueError('MERGE_DUPLICATE_ANSWER:'+repr(key)+' in '+seen[key]+' and '+directory.name)
   seen[key]=directory.name;responses.append(r)
 return responses

def mark_merged_fields(rows,fields=MERGE_UNIQUE_FIELDS):
 """A per-run field that differs between merged runs is recorded as every value, never as one of them."""
 for field in fields:
  values=sorted({str(r.get(field)) for r in rows if r.get(field) is not None})
  if len(values)>1:
   for r in rows:r[field]='merged:'+','.join(values)
 return rows

def analyze(source='mock',task=None,run_id=None,run_directory=None,run_directories=None):
 if source not in ('mock','real'):raise ValueError('ANALYSIS_SOURCE')
 summaries={};snapshot_time=now();candidate=ROOT/'configs/model-candidates.json';merge_size=None
 if candidate.exists():merge_size=read_json(candidate).get('thinking',{}).get('image_processing',{}).get('config',{}).get('merge_size')
 imported=read_json(ROOT/'manifests/e12-import-latest.json') if (ROOT/'manifests/e12-import-latest.json').exists() else {}
 for t in ([task] if task else TASKS):
  if t not in TASKS:raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+t)
  if not (ROOT/'data/public'/f'{t}.jsonl').exists():continue
  pub,ix,truth=load_task(t);full_public=list(pub);expected=[q['sample_id'] for q in pub];expected_cases={q['base_case_id'] for q in pub}
  directory=ROOT/'runs/mock'/t if source=='mock' else ROOT/'runs/formal'/(run_id or ('qwen-thinking-e12-formal-v1' if t=='E12' else 'NOT_RUN-'+t))
  from pathlib import Path
  dirs=[directory]
  if run_directory is not None or run_directories:
   dirs=[Path(d).expanduser().resolve() for d in (run_directories or [run_directory])];directory=dirs[0]
   if source!='real':raise ValueError('EXPLICIT_RUN_DIRECTORY_REAL_ONLY')
  merged=len(dirs)>1
  report_run_id=run_id;manifest=None
  owned_manifest=directory/'run-manifest.json'
  if source=='real' and owned_manifest.exists():
   manifest=read_json(owned_manifest)
   from .run_registry import run_status
   for d in dirs:run_status(d)  # Reject raw/run/model/revision/input identity mismatches before scoring.
   if manifest['plan']['task']!=t or manifest['run_id']!=(run_id or manifest['run_id']):raise ValueError('ANALYSIS_RUN_IDENTITY_MISMATCH')
   report_run_id=manifest['run_id'];selected={i['sample_id'] for i in manifest['plan']['items'] if i['repeat']==0}
   if merged:
    # The first directory is the original run; the others may only hold part of its plan, for the same model and inputs.
    base_items={(i['sample_id'],i['repeat']) for i in manifest['plan']['items']}
    for d in dirs[1:]:
     other=read_json(d/'run-manifest.json')
     if other['plan']['task']!=t or other['model_id']!=manifest['model_id'] or other['revision']!=manifest['revision'] or other.get('input_freeze_sha256')!=manifest.get('input_freeze_sha256'):
      raise ValueError('MERGE_RUN_IDENTITY_MISMATCH:'+d.name)
     if not {(i['sample_id'],i['repeat']) for i in other['plan']['items']}<=base_items:raise ValueError('MERGE_PLAN_NOT_SUBSET:'+d.name)
    report_run_id=manifest['run_id']+'-merged'
   if not selected or not selected<=set(expected):raise ValueError('ANALYSIS_MAIN_PLAN_REQUIRED')
   pub=[q for q in pub if q['sample_id'] in selected];expected=[q['sample_id'] for q in pub];expected_cases={q['base_case_id'] for q in pub}
  if merged:
   # Every record is read under the merged run identity from here on; its own run stays in source_run_id.
   responses=[dict(r,source_run_id=r['run_id'],run_id=report_run_id) for r in merge_run_responses(dirs,source,t,ROOT)]
  else:responses=load_run_responses(directory,source,t,ROOT)
  repeats=defaultdict(list)
  context_rows=responses if source=='real' else [r for r in responses if r['repeat']==0]
  if (not merged and len({(r['run_id'],r['model_id']) for r in context_rows})>1) or len({r['model_id'] for r in responses})>1:raise ValueError('MIXED_RUN_MODEL')
  for r in responses:repeats[r['repeat']].append(r)
  for repeat,records in repeats.items():
   if type(repeat) is not int or repeat<0:raise ValueError('INVALID_REPEAT')
   coverage(expected,records)
  primary_responses=repeats.get(0,[]);rows=[];e0_score_cache={};qs={q['sample_id']:q for q in pub}
  for r in primary_responses:
   sid=r['sample_id'];i=ix[sid];q=qs[sid]
   if t=='E0':
    cache_key=json.dumps([i['rows'],i.get('cap',truth[sid].get('cap')),parse_response(r)],sort_keys=True,ensure_ascii=False)
    if cache_key not in e0_score_cache:e0_score_cache[cache_key]=score(t,truth[sid],i,r)
    scored=e0_score_cache[cache_key]
   else:scored=score(t,truth[sid],i,r)
   row=dict(sample_id=sid,base_case_id=q['base_case_id'],board_id=i['board_id'],wall_family_id=i['wall_family_id'],condition=q['condition']['name'],n=i['n'],k=i.get('k'),p_star=i.get('p_star'),category=i.get('category'),query_quadrant=i.get('query_quadrant'),d0=i.get('d0'),h=i.get('h'),true_type=truth[sid].get('type'),truth=truth[sid],final=r.get('final',r.get('final_text','')))
   row.update(_record_metadata(r,q,i,merge_size));row.update(scored)
   if merged:row['source_run_id']=r['source_run_id']
   if t=='E4':row['strict_start']=row['step_exact'][0]
   rows.append(row)
  if merged:mark_merged_fields(rows)
  primary=METRICS[t][0];c=coverage(expected,primary_responses,{r['sample_id']:r[primary] for r in rows});complete=c['status']=='COMPLETE'
  coverage_state=c['status'];execution_state='MOCK' if source=='mock' else 'NOT_RUN' if not primary_responses else 'COMPLETED' if complete else 'PARTIAL_SNAPSHOT'
  if source=='real' and t=='E12' and (not run_id or run_id=='qwen-thinking-e12-formal-v1'):execution_state=imported.get('remote_state',execution_state)
  full_task_quota=len(pub)==EXPECTED[t]
  run_accuracy=c.get('formal_accuracy') if source=='real' and complete else None
  if source=='real' and complete and not full_task_quota:execution_state='SUBSET_RESPONSES_SAVED'
  c['selected_run_accuracy']=run_accuracy
  c['task_full_quota']=full_task_quota
  c['coverage_state']=coverage_state;c['execution_state']=execution_state
  if execution_state.startswith(('STOPPED','PAUSED')) and not complete:c['status']=execution_state
  if source!='real' or not complete or not full_task_quota:c['formal_accuracy']=None
  all_boards={ix[q['sample_id']]['board_id'] for q in pub};observed_boards={r['board_id'] for r in rows}
  provenance=dict(analysis_time=snapshot_time,source=source,run_directory=str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory),source_snapshot_time=imported.get('snapshot_time') if t=='E12' and source=='real' else None,
                  run_ids=sorted({r['run_id'] for r in responses}),model_ids=sorted({r['model_id'] for r in responses}),revisions=sorted({str(r.get('revision')) for r in responses}),
                  input_freezes=sorted({str(r.get('input_freeze_sha256')) for r in responses}),code_builds=sorted({str(r.get('code_build_sha256')) for r in responses}))
  if merged:
   provenance.update(merged_run_ids=sorted({r['source_run_id'] for r in responses}),merged_run_directories=[str(d) for d in dirs],run_ids=[report_run_id],
                     merge_rule='one model; every (sample_id, repeat) answered by exactly one run; later runs hold only items of the first run plan')
  result=dict(task=t,source=source,coverage=c,execution_state=execution_state,analysis_provenance=provenance,
              stability=dict(saved_repeats=sum(len(v) for k,v in repeats.items() if k!=0),by_repeat={str(k):len(v) for k,v in sorted(repeats.items()) if k!=0},included_in_primary=False),
              real_model_generations=len(responses) if source=='real' else 0,metrics={},invalid=sum(r['invalid'] for r in rows),truncated=sum(r['truncated'] for r in rows),
              bases=len(all_boards),clusters=len(all_boards),wall_families=len({ix[q['sample_id']]['wall_family_id'] for q in pub}),planned_boards=len(all_boards),observed_boards=len(observed_boards),observed_clusters=len(observed_boards),bootstrap_unit='board_id',
              interpretation='完整正式成绩' if complete and full_task_quota and source=='real' else '所选子集响应完整；全量正式成绩未完成' if complete and source=='real' else 'MOCK 合成链路检查，非模型成绩' if source=='mock' else '尚未完成，正式准确率为 null')
  for metric in METRICS[t]:
   g=grouped(rows,metric);result['metrics'][metric]=dict(formal_accuracy=g.get('ALL',{}).get('mean') if complete and full_task_quota and source=='real' else None,selected_run_accuracy=g.get('ALL',{}).get('mean') if complete and source=='real' else None,observed=g,by_condition=grouped(rows,metric,'condition'),by_size=_by_condition(rows,metric,'n'))
  out=ROOT/'reports'/source/t
  if source=='real' and report_run_id and report_run_id!='qwen-thinking-e12-formal-v1':
   import re
   if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',report_run_id):raise ValueError('UNSAFE_REPORT_RUN_ID')
   # Directory/manifest identity avoids collisions between same-named runs.
   report_identity=fingerprint(dict(directory=str(directory.resolve()),manifest=manifest,run_ids=provenance['run_ids'],model_ids=provenance['model_ids'],revisions=provenance['revisions']))[:12] if manifest is not None or responses else None
   out=out/'runs'/(report_run_id+('--'+report_identity if report_identity else ''))
  out.mkdir(parents=True,exist_ok=True)
  result['task_full_quota']=len(pub)==EXPECTED[t]
  from .stability import summarize_stability
  try:
   if source=='real' and responses and manifest is None and not any(r['repeat'] for r in responses):
    from .run_plan import stability_selected,STABILITY_RULE
    selected_ids=sorted(q['sample_id'] for q in pub if stability_selected(q['sample_id']))
    stability=dict(status='NOT_RUN',source='real',selection_rule=STABILITY_RULE,selected_sample_ids=selected_ids,planned_triples=len(selected_ids),planned_extra_records=2*len(selected_ids),saved_repeats=0,missing_extra_records=2*len(selected_ids),included_in_primary=False,formal_accuracy=None,reason='Legacy main snapshot only; no repeat1/2 outputs. Historical raw lacks native per-item fingerprint/version fields; never synthesize them or alter raw.')
    stability_tables={}
   elif source=='real' and manifest and manifest.get('model_configuration',{}).get('decode_kind') in ('instruct','provider_default') and not any(r['repeat'] for r in responses):
    stability=dict(status='NOT_REQUIRED',saved_repeats=0,included_in_primary=False,formal_accuracy=None);stability_tables={}
   else:stability,stability_tables=summarize_stability(t,pub,ix,truth,responses)
  except ValueError as exc:
   # Main scores remain analyzable when historical repeat provenance is absent.
   # A blocked stability analysis is explicit and never a stability result.
   stability=dict(status='BLOCKED_PROVENANCE',error=str(exc),saved_repeats=sum(r['repeat']!=0 for r in responses),included_in_primary=False,formal_accuracy=None)
   stability_tables={}
  result['stability']=stability
  result['stability']['interpretation']='Repeat 0 is the comparison baseline; triples 0/1/2 describe stability only. Extra generations count repeats 1/2 only and never enter main scores.'
  for name,table in stability_tables.items():csv_write(out/name,table,fields=None if table else ['status'])
  write_json(out/'stability.json',stability)
  if t=='E12':
   result['effects']=e12_effects(rows,expected_cases)
   result['confusion']=[dict(truth=k[0],pred=k[1],condition=k[2],count=v) for k,v in sorted(Counter((r['category'],r['pred_object'],r['condition']) for r in rows).items())]
   for field in ('category','query_quadrant','d0'):result['by_'+field]={metric:_by_condition(rows,metric,field) for metric in METRICS[t]}
   result['row_column_accuracy']={m:grouped(rows,m,'condition') for m in ('row','column')}
   result['coordinate_errors']={};result['signed_error_histogram']=[]
   for cond in sorted({r['condition'] for r in rows}):
    subset=[r for r in rows if r['condition']==cond];wrong=[r for r in subset if not r['position']];valid_wrong=[r for r in wrong if r['pred_position'] is not None]
    result['coordinate_errors'][cond]=dict(wrong=len(wrong),valid_wrong=len(valid_wrong),distance_one=sum(r['manhattan']==1 for r in wrong),distance_one_share_all_errors=sum(r['manhattan']==1 for r in wrong)/len(wrong) if wrong else None,distance_one_share_valid_errors=sum(r['manhattan']==1 for r in valid_wrong)/len(valid_wrong) if valid_wrong else None)
    result['signed_error_histogram'].extend(dict(condition=cond,dr=k[0],dc=k[1],count=v) for k,v in sorted(Counter((r['dr'],r['dc']) for r in subset if r['pred_position'] is not None).items()))
  if t=='E3':
   result['by_type']={m:_by_condition(rows,m,'true_type') for m in METRICS[t]}
   result['start_conditioned']={cond:{str(flag):dict(n=sum(r['start']==flag and r['condition']==cond for r in rows),metrics={m:grouped([r for r in rows if r['start']==flag and r['condition']==cond],m) for m in METRICS[t]}) for flag in (0,1)} for cond in ('image','text')}
   result['confusion']=[dict(condition=k[0],truth=k[1],pred=k[2],count=v) for k,v in sorted(Counter((r['condition'],r['true_type'],r['pred_type']) for r in rows).items())]
   result['image_minus_text']={m:paired(rows,{'image':1,'text':-1},m,expected_cases=expected_cases) for m in METRICS[t]}
  if t=='E0':
   result.update(e0_outcomes(rows,out));result['solvability_diagnostics']=dict(Counter(str(r['solvability']) for r in rows));result['unknown_steps_total']=sum(len(r['unknown_steps']) for r in rows);result['by_p_star']=_by_condition(rows,'success','p_star');result['unique_replays']=len(e0_score_cache)
  if t=='E4':
   result['curves']=e4_curves(rows,out);result['by_h']={m:_by_condition(rows,m,'h') for m in METRICS[t]}
   from .e4_manual import aggregate_e4_manual
   exact_manual=aggregate_e4_manual(rows,expected_cases=expected_cases)
   write_json(out/'e4-exact-length-diagnostics.json',exact_manual)
   prefix_rows=[dict(r,e4_manual=r.get('e4_observed_prefix',r['e4_manual'])) for r in rows]
   manual=aggregate_e4_manual(prefix_rows,expected_cases=expected_cases)
   manual['diagnostic_policy']='HTML source-compatible observed prefix; no padding; strict integer/in-bounds correction'
   result['e4_exact_length_diagnostics_path']='e4-exact-length-diagnostics.json'
   for entry in manual['e4_start']:
    stat=grouped([r for r in rows if r['condition']==entry['condition'] and r.get('model')==entry['model']],'start').get('ALL',{})
    entry.update(low=stat.get('low'),high=stat.get('high'),clusters=stat.get('clusters',0),bootstrap_replicates=10000)
   result['e4_manual']=manual;result['strict_metric_names']=['strict_trajectory_exact','strict_final_exact','strict_start'];result['independent_start_metric']='start';write_json(out/'e4-manual.json',manual)
   tables={name+'.csv':value for name,value in manual.items() if name.startswith('e4_') and isinstance(value,list)}
   tables['e4_t5_comparison.csv']=[r for r in manual['e4_curve_deviation'] if r['t']==5]
   if 'quota_level_1_robustness' in manual:
    write_json(out/'e4-quota-level-1-robustness.json',manual['quota_level_1_robustness'])
    for name,value in manual['quota_level_1_robustness'].items():
     if name.startswith('e4_') and isinstance(value,list):tables[name+'_quota1.csv']=value
  else:
   from .manual_reports import summarize_manual
   tables,manual_summary=summarize_manual(t,rows,expected_cases);result['manual_report']=manual_summary
  for name,table in tables.items():
   exported=[dict(row,report_source=source,analysis_time=snapshot_time,report_run_ids=provenance['run_ids'],report_model_ids=provenance['model_ids'],execution_state=execution_state,task_formal_complete=bool(complete and full_task_quota and source=='real')) for row in table]
   csv_write(out/name,exported,fields=None if exported else ['report_source','analysis_time','execution_state','task_formal_complete'])
  from .manual_plots import render_manual
  result['manual_plots']=render_manual(t,tables,out,source)
  result['runtime']=_runtime_summary(rows)
  if t=='E12':
   from .e12_supplement import summarize_e12
   try:
    supplement,extra_tables=summarize_e12(rows,full_public,ix,result['effects'])
   except (ValueError,KeyError) as exc:
    supplement=dict(status='BLOCKED_REFERENCE',error=str(exc));extra_tables={}
   supplement.update(source=source,analysis_provenance=provenance,formal_accuracy=result['metrics']['joint']['formal_accuracy'])
   result['e12_supplement']=dict(status=supplement['status'],path='e12-supplement.json')
   write_json(out/'e12-supplement.json',supplement)
   for name,table in extra_tables.items():csv_write(out/name,table,fields=None if table else ['status'])
  from .visual_reports import render
  render(t,result,out,source)
  csv_write(out/'per-item.csv',rows);write_json(out/'metrics.json',result);examples(t,pub,ix,truth,rows,out,'MOCK 非模型结果' if source=='mock' else '真实已保存输出')
  if t=='E12' and 'gallery' in supplement:
   pair=supplement['gallery']['paired_example']
   if pair['count']:
    paired_html='<!doctype html><meta charset="utf-8">'+STYLE+'<h1>同一逻辑案例的条件配对</h1><p>原两条件效应 '+html.escape(pair['effect_name'])+'；固定按案例与效应排序选择，展示正误差异，不作为总体因果结论。</p>'
    scored_by_id={r['sample_id']:r for r in rows};public_by_id={q['sample_id']:q for q in full_public}
    for sid in pair['sample_ids']:paired_html+=_card(public_by_id[sid],ix[sid],truth[sid],scored_by_id[sid],out/'examples')
    write_bytes(out/'examples/paired.html',paired_html.encode())
  lines=[f'# {t} '+('MOCK 合成测试（非模型结果）' if source=='mock' else '真实评测快照'),'',f'执行状态：{execution_state}；覆盖状态：{coverage_state}；保存 {c["observed_count"]}/{c["expected_count"]}；缺失 {c["missing_count"]}。',f'观测棋盘/聚类 {len(observed_boards)}；计划棋盘/聚类 {len(all_boards)}；墙家族 {result["wall_families"]}。',f'无效 {result["invalid"]}；截断 {result["truncated"]}；额外重复保存 {result["stability"]["saved_repeats"]}（不进入主分母）。','', '| 指标 | 观测准确率 | 正式准确率 |','|---|---:|---:|']
  for m,res in result['metrics'].items():lines.append(f'| {m} | {res["observed"].get("ALL",{}).get("mean")} | {res["formal_accuracy"]} |')
  if t=='E0':
   lines+=['','## 五类结局','', '|结局|条数|','|---|---:|']
   for outcome in E0_OUTCOMES:lines.append(f'|{outcome}|{result["outcomes"][outcome]}|')
   lines+=['',f'求解器达到状态上限、按“仍可解”计入 unfinished：{result["oracle_limit_unfinished_count"]}；死锁子类型：{result["deadlock_types"]}；确认死锁步分布：{result["deadlock_steps"]}。']
  if t=='E12':lines+=['','E1 对象识别与 E2 坐标定位共享同次响应；文字识别作为检查对照；整套皮肤差不等于纯纹理因果效应。']
  if t=='E12' and 'design' in supplement:
   confound=supplement['design']['k_player_quadrant_confound']['detected']
   lines+=['',f'完整题库设计交叉检查：箱子数与玩家象限关联 detected={confound}。分组成绩只能描述关联，不分别解释成独立因果作用；十条件同案例配对仍有效。', '[13组错误统计与完整设计](e12-supplement.json) · [同案例正误配对图](examples/paired.html)']
   lines+=['','| 组 | 已保存/计划 | 坐标错误 | 合法坐标错误 | 一格/全部错误 | 一格/合法错误 |','|---|---:|---:|---:|---:|---:|']
   for group in supplement['groups']:
    a=group['distance_one_share_all_errors'];v=group['distance_one_share_valid_errors']
    lines.append(f'| {group["group"]} | {group["observed"]}/{group["expected"]} | {group["coordinate_errors_total"]} | {group["valid_coordinate_errors"]} | {a["numerator"]}/{a["denominator"]} | {v["numerator"]}/{v["denominator"]} |')
  if t=='E4':lines+=['','HTML 模型眼中状态诊断、每步新错误率和回归系数见 e4-manual.json；严格轨迹分数独立列出。新错误率与首次错误风险、偏离随步数斜率具有不同分母和含义。']
  lines+=['',f'重复稳定性状态：{stability["status"]}；主响应与额外重复分开计数，三次比较不作为主成绩。详见 stability.json。']
  lines+=['','[逐题数据](per-item.csv) · [统计快照](metrics.json) · [严格指标图表](charts.html) · [手册要求图表](manual-charts.html) · [错题图册](examples/index.html)','', '以上响应是程序真值生成的合成数据，不是模型输出。' if source=='mock' else '本报告只分析已有响应；不启动、恢复或补发任何实验。']
  write_bytes(out/'report.md',('\n'.join(lines)+'\n').encode());summaries[t]=result
 return {t:r['coverage'] for t,r in summaries.items()}

def gallery():
 parts=['<!doctype html><meta charset="utf-8">'+STYLE+'<h1>v0.6 离线样例核对</h1><p class="notice">模型原图、实际提示词、标准答案和程序回放分开展示。真实模型成绩不在此页。</p>']
 for t in TASKS:
  if not (ROOT/'data/public'/f'{t}.jsonl').exists():continue
  pub,ix,truth=load_task(t);selected=set();groups={}
  for q in pub:
   i=ix[q['sample_id']]
   k=(i['n'],i['k']) if t=='E0' else (i['n'],i['category']) if t=='E12' else (i['n'],i['type']) if t=='E3' else (i['n'],) if t=='E4' else (i['n'],bool(i.get('player_on_goal')))
   board=i['board_id'] if t=='E4' else q['base_case_id']
   groups.setdefault(k,board)
   if groups[k]==board:selected.add(q['sample_id'])
  parts.append(f'<h2>{t}</h2>')
  for q in pub:
   if q['sample_id'] in selected:parts.append(_card(q,ix[q['sample_id']],truth[q['sample_id']],{},ROOT/'review'))
 write_bytes(ROOT/'review/gallery.html',''.join(parts).encode())
