"""Independent field grading. Answers are extracted and decoded with the HTML v0.6 source rules
(sokobench 方案 soko_eval.parse_answer/as_pos, E0/score.py clean_actions and SolverLimit, E3/score.py SYN)."""
import json,math,re
from .common import ROOT
from soko_engine import Level,SolverLimit,DIRS,STEP_TYPES,displaced
VERSION='v06-source-parse-2'
E0_VERSION='v06-e0-five-outcomes-3'
E0_OUTCOMES=('success','deadlock','unfinished','no_push','no_output')
E0_DEADLOCK_TYPES=('corner','wall','freeze','deep')
SYN={'ground':'floor','empty':'floor','target':'goal','crate':'box','person':'player','man':'player'}
E3_SYN={'move':'walk','blocked_by_wall':'wall','box-wall':'box_wall','box-box':'box_box','boxwall':'box_wall','boxbox':'box_box'}
CATS=('wall','floor','goal','box','player')
def position(v):
 """Source soko_eval.as_pos: [r, c] / "(r, c)" / {"row","column"|"col"} -> (int, int); no bounds check."""
 try:
  if isinstance(v,dict):v=[v.get('row'),v.get('column',v.get('col'))]
  if isinstance(v,str):v=[int(x) for x in re.findall(r'-?\d+',v)]
  if isinstance(v,(list,tuple)) and len(v)==2:return (int(v[0]),int(v[1]))
 except Exception:pass
 return None
def actions(v):
 """Source E0/score.py clean_actions: drop whitespace , ; - [ ] quotes, then uppercase."""
 if not isinstance(v,str):return None
 s=re.sub(r'[\s,;\-\[\]"\']','',v).upper()
 return s if s and set(s)<=set('UDLR') else None
def step_type_answer(v):
 """Source E3/score.py: str(type).strip().lower(), then its synonym table."""
 s=str(v).strip().lower();return E3_SYN.get(s,s)
def trajectory_error(traj,h,n,m,walls):
 if not isinstance(traj,list):return 'NOT_ARRAY'
 if len(traj)<h+1:return 'MISSING_ITEMS'
 if len(traj)>h+1:return 'EXTRA_ITEMS'
 for p in traj:
  if not isinstance(p,list) or len(p)!=2:return 'COORDINATE_LENGTH'
  if any(type(v)is bool for v in p):return 'NONINTEGER_BOOL'
  if any(type(v)is float for v in p):return 'NONINTEGER_FLOAT'
  if any(type(v)is str for v in p):return 'NONINTEGER_STRING'
  if any(type(v)is not int for v in p):return 'NONINTEGER'
  if not(1<=p[0]<=n and 1<=p[1]<=m):return 'OUT_OF_RANGE'
  if tuple(p) in walls:return 'WALL'
 return None
def json_safe(v):
 """Parsed answers keep NaN/Infinity as the source json.loads does; echo them as JSON tokens for allow_nan=False writers."""
 if isinstance(v,float) and not math.isfinite(v):return 'NaN' if v!=v else 'Infinity' if v>0 else '-Infinity'
 if isinstance(v,list):return [json_safe(x) for x in v]
 if isinstance(v,dict):return {k:json_safe(x) for k,x in v.items()}
 return v
def strip_thinking(text):
 """Source soko_eval.strip_thinking keeps the text after the last </think>. Deliberate deviation: an unclosed
 <think> never reached a final answer, so nothing is left to parse (manual: 去掉思考段，取最终回答里…)."""
 if not isinstance(text,str):return ''
 if '<think>' in text and '</think>' not in text:return ''
 return text.rsplit('</think>',1)[-1]
def last_json(text):
 """Source soko_eval.parse_answer: the parseable {...} that closes last wins, so a nested object loses to its
 parseable parent and NaN/Infinity are accepted. Every '{' goes through a real JSON decoder: quotes or brackets in
 prose and a [{...}] wrapper do not hide the object, and unlike the source a '}' inside a string does not either."""
 if not isinstance(text,str):return None
 decoder=json.JSONDecoder();last=None;last_end=-1;i=text.find('{')
 while i>=0:
  try:v,end=decoder.raw_decode(text,i)
  except (ValueError,RecursionError):pass
  else:
   if isinstance(v,dict) and end>last_end:last,last_end=v,end
  i=text.find('{',i+1)
 return last
def parse_response(r):
 raw=r.get('raw',r.get('raw_generated_text',r.get('raw_text','')))
 status=r.get('response_status','COMPLETED')
 if status not in ('COMPLETED','TRUNCATED'):return dict(answer=None,error=status,truncated=status.startswith('TRUNCATED'))
 # Like the source scorers, truncation alone does not fail a response: a complete JSON in the final answer still
 # scores, and the flag stays a diagnostic. TRUNCATED remains the error when nothing could be parsed.
 truncated=bool(r.get('truncated') or r.get('finish_reason') in ('length','max_tokens') or status=='TRUNCATED')
 # Every final channel (API/mock independent final, native boundary, plain text) goes through the same thinking strip.
 # A record with its own final channel keeps it (API raw is the HTTP body); a thinking decode that never reached its
 # boundary has no final answer. Other records follow manual P0 / 方案 scorers: final_text, else raw_text.
 own_final=r.get('independent_final') is True or r.get('has_native_final_boundary') is True
 never_closed=not own_final and (r.get('has_native_final_boundary') is False or r.get('backend')=='qwen_native')
 text=r.get('final',r.get('final_text','')) if own_final else r.get('final') or r.get('final_text') or raw
 if never_closed or (isinstance(text,str) and '<think>' in text and '</think>' not in text):answer,error=None,'NO_FINAL'
 else:answer=last_json(strip_thinking(text));error=None if answer is not None else 'INVALID_JSON'
 if answer is None and truncated:error='TRUNCATED'
 return dict(answer=answer,error=error,truncated=truncated)
def confirmed_deadlock_type(L,player,boxes):
 """Apply Level.deadlock_type's priority after an unsolvability proof exists.

 The caller has already run the bounded oracle. Reuse its classification rules
 without running the same solver a second time or turning a limit into a proof.
 """
 off=[b for b in boxes if b not in L.goals]
 if any(b in L.dead_squares() and L.is_corner(b) for b in off):return 'corner'
 if any(b in L.dead_squares() for b in off):return 'wall'
 if any(b not in L.goals for b in L.frozen_boxes(boxes)):return 'freeze'
 return 'deep'

def e0_replay(L,seq,cap):
 p,b=L.player,L.boxes;unknown=[];diagnostics=[];dead=None;dead_type=None;pushes=0;used=0;solved_at=None;solvability='CONFIRMED_SOLVABLE'
 if seq and L.solved(b):solved_at=0
 for a in seq[:cap] if seq else ():
  if solved_at is not None:break
  used+=1;p,b,kind=L.step(p,b,a)
  if kind=='push':
   pushes+=1
   if L.solved(b):solved_at=used;solvability='CONFIRMED_SOLVABLE';break
   try:
    minimum,_=L.solve(p,b,limit=400000)
    solvability='CONFIRMED_SOLVABLE' if minimum is not None else 'CONFIRMED_DEADLOCK'
    if minimum is None:
     dead=used;dead_type=confirmed_deadlock_type(L,p,b);break
   except SolverLimit as exc:
    unknown.append(used);solvability='UNKNOWN';diagnostics.append(dict(step=used,budget=400000,error=str(exc)))
 success=int(solved_at is not None)
 # Source E0/score.py: a SolverLimit counts as still solvable (没算完时按"仍可解"处理，并在明细里标注), so the
 # outcome stays one of the five; solvability, unknown_steps and outcome_status carry the note.
 outcome='no_output' if not seq else 'success' if success else 'deadlock' if dead is not None else 'unfinished' if pushes else 'no_push'
 return dict(success=success,outcome=outcome,solved_at=solved_at,dead_at=dead,dead_type=dead_type,n_pushes=pushes,used=used,solvability=solvability if seq else None,unknown_steps=unknown,diagnostics=diagnostics,first_confirmed_deadlock_step=dead,first_deadlock_step_known=bool(dead is not None and not any(t<dead for t in unknown)),outcome_status='ORACLE_LIMIT_ASSUMED_SOLVABLE' if outcome=='unfinished' and solvability=='UNKNOWN' else 'CLASSIFIED',score_version=E0_VERSION)
def score(task,truth,index,response):
 if task not in ('E0','E12','E3','E4','E5'):raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+task)
 parsed=parse_response(response);a=parsed['answer'] or {};rows=index.get('rows');n=index.get('n',len(rows) if rows else None);m=index.get('m',len(rows[0]) if rows else n)
 walls={(r+1,c+1) for r,row in enumerate(rows or []) for c,ch in enumerate(row) if ch=='#'}
 required={'E12':{'object','position'},'E3':{'start','type','end'},'E4':{'trajectory'},'E0':{'actions'},'E5':{'board'}}[task]
 out=dict(invalid=False,truncated=parsed['truncated'],parse_error=parsed['error'],extra_keys=sorted(set(a)-required))
 if task=='E12':
  p=position(a.get('position'));target=tuple(truth['position']);obj=a.get('object');obj=SYN.get(obj.strip().lower(),obj.strip().lower()) if isinstance(obj,str) else None
  po=int(p==target);ob=int(obj==truth.get('object')) if task=='E12' else po
  out.update(object=ob,position=po,joint=int(ob and po),pred_object=obj if obj in CATS else 'INVALID',pred_position=list(p) if p else None,row=int(p is not None and p[0]==target[0]),column=int(p is not None and p[1]==target[1]),dr=p[0]-target[0] if p else None,dc=p[1]-target[1] if p else None,manhattan=sum(abs(x-y) for x,y in zip(p,target)) if p else None)
  out['invalid']=p is None or (task=='E12' and obj not in CATS)
 elif task=='E3':
  start=position(a.get('start'));end=position(a.get('end'));typ=step_type_answer(a.get('type',''));action=index.get('action',truth.get('action'))
  out.update(start=int(start==tuple(truth['start'])),type=int(typ==truth['type']),end=int(end==tuple(truth['end'])),pred_type=typ if typ in STEP_TYPES else 'INVALID',pred_start=start,pred_end=end,consistent=int(start is not None and end is not None and typ in STEP_TYPES and displaced(start,action,typ)==end))
  out['joint']=out['start']*out['type']*out['end'];out['invalid']=start is None or end is None or typ not in STEP_TYPES
 elif task=='E4':
  # Strict whole-trajectory extras (not HTML metrics): exact length, integer, in-bounds, non-wall.
  h=index.get('h',len(truth['trajectory'])-1);traj=a.get('trajectory');valid=trajectory_error(traj,h,n,m,walls) is None
  coords=[tuple(p) for p in traj] if valid else []
  steps=[int(p==tuple(t)) for p,t in zip(coords,truth['trajectory'])] if valid else [0]*(h+1)
  first=next((t for t,v in enumerate(steps) if not v),None) if valid else None
  out.update(invalid=not valid,strict_trajectory_exact=int(all(steps)),strict_final_exact=steps[-1],step_exact=steps,first_error_step=first,prefix_survival=[int(all(steps[:t+1])) for t in range(h+1)],start=steps[0],pred_trajectory=json_safe(traj),format_error=parsed['error'] or trajectory_error(traj,h,n,m,walls))
  from .e4_manual import score_e4_manual,score_e4_observed_prefix
  if 'actions' in index:manual=score_e4_manual(rows,index['actions'],traj,parse_error=parsed['error'])
  else:manual=dict(start_ok=not parsed['error'] and isinstance(traj,list) and bool(traj) and position(traj[0])==tuple(truth['trajectory'][0]),tracking_eligible=False,diagnostic_error='REFERENCE_ACTIONS_UNAVAILABLE',steps=[])
  observed=score_e4_observed_prefix(rows,index['actions'],traj,parse_error=parsed['error']) if 'actions' in index else dict(manual)
  out.update(start=int(manual['start_ok']),e4_manual=manual,e4_observed_prefix=observed)
 elif task=='E0':
  seq=actions(a.get('actions'));out['invalid']=seq is None
  out.update(e0_replay(Level(rows),seq,index.get('cap',truth.get('cap'))))
 elif task=='E5':
  from .e5 import score_board
  out.update(score_board(truth['board'],a.get('board')));out['invalid']=not out['parsed_board']
 if parsed['error']:out['invalid']=True
 return out
