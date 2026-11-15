"""Frozen v0.6 deterministic bounded generation using original reverse-push generator."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,hashlib,random,time,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'shared'))
from soko_engine import Level,SolverLimit,generate_by_pushes,layout_hash,quadrant,step_type,DIRS,STEP_TYPES
from soko_map import to_text,to_text_ruler,mark_layer,load_levels
from skin_maker import render_map,legend_for,hotspot_candidates,CATEGORIES
from prompts import prompt_e0,prompt_e12,prompt_e3,prompt_e4,MAX_NEW_TOKENS
from runtime.independent_validation import rows_to_state,verify_replay,wall_family,verify_rendering
from runtime.flow import Flow
PROTOCOL='sokostate-v06-integrated-1'
QUADS=('TL','TR','BL','BR');SEEDS={'E0':20261015,'E12':20261012,'E3':20261016,'E4':20261018}
EXPECTED={'E0':1125,'E12':2400,'E3':600,'E4':960}
E12_CONDITIONS=[f'img_{skin}_{line}'+('_ruler' if ruler else '') for skin in ('flat','warehouse') for line in ('line','noline') for ruler in (False,True)]+['text','text_ruler']

def read(path):
 p=Path(path);return json.loads(p.read_text()) if p.exists() else None

def lines(path):
 p=Path(path);return [json.loads(x) for x in p.read_text().splitlines() if x] if p.exists() else []

def save(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n');tmp.replace(p)

def write_lines(path,values):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n' for x in values));tmp.replace(p)

def derived_seed(base_seed,task,size,box_count,bank_attempt,slot,attempt):
 return int.from_bytes(hashlib.sha256(f'{base_seed}|{task}|{size}|{box_count}|{bank_attempt}|{slot}|{attempt}'.encode()).digest()[:8],'big')

def cell_quad(cell,n):return ('T' if cell[0]<=n/2 else 'B')+('L' if cell[1]<=n/2 else 'R')

def status(task,**kw):
 current=read(ROOT/'reports/offline/build-status.json') or {};current[task]=dict(kw,updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));save(ROOT/'reports/offline/build-status.json',current)

class DataShortage(RuntimeError):pass

def search_root(rows,rng,node_limit=100000):
 L=Level(rows);nodes=0;failed=set()
 def dfs(p,b,depth,counts):
  nonlocal nodes
  if nodes>=node_limit:return None
  nodes+=1
  if depth==20:return ('',[])
  key=(p,tuple(sorted(b)),depth,counts)
  if key in failed:return None
  order=list('UDLR');rng.shuffle(order)
  for a in order:
   kind=step_type(L,p,b,a);group=0 if kind=='walk' else 1 if kind=='push' else 2
   nc=list(counts);nc[group]+=1
   if any(nc[j]>(3,1,1)[j] for j in range(3)):continue
   if depth%5==4 and tuple(nc)!=(3,1,1):continue
   np,nb,_=L.step(p,b,a)
   child=dfs(np,nb,depth+1,(0,0,0) if depth%5==4 else tuple(nc))
   if child is not None:return a+child[0],[kind]+child[1]
  failed.add(key);return None
 result=dfs(L.player,L.boxes,0,(0,0,0))
 return None if result is None else (result[0],result[1],nodes)

def slot_specs(task,n):
 if task=='E0':return [(k,None) for k in (1,2,3) for _ in range(25)]
 if task=='E12':
  qs={6:(8,8,7,7),8:(7,8,8,7),10:(7,7,8,8),12:(8,7,7,8)}[n]
  quadrants=[q for q,num in zip(QUADS,qs) for _ in range(num)]
  ks=[k for k in ((1,2) if n==6 else (1,2,3)) for _ in range(15 if n==6 else 10)]
  return list(zip(ks,quadrants))
 if task=='E3':return [(k,None) for k in (2,3) for _ in range(10)]
 if task=='E4':
  matrix=[(5,5,0)]*4 if n==6 else [(4,3,3),(4,3,3),(3,4,3),(3,3,4)]
  return [(k,q) for q,counts in zip(QUADS,matrix) for k,count in enumerate(counts,1) for _ in range(count)]
 raise ValueError(task)

def generate_bank(task,n,bank,offset):
 slots=slot_specs(task,n);path=ROOT/f'data/private/boards/{task}-n{n}-bank{bank}.json';checkpoint=read(path) or {'task':task,'n':n,'bank_attempt':bank,'boards':[],'attempts':[],'status':'BUILDING'}
 boards=checkpoint['boards'];seen={x['layout_hash'] for x in boards};k_slots=Counter()
 for i,(k,target_q) in enumerate(slots):
  slot=k_slots[k];k_slots[k]+=1
  if i<len(boards):continue
  lo=(2*k if task=='E0' else 2 if task=='E3' else 1);hi=20 if task=='E0' else 15;reverse=150000 if task=='E0' else 40000 if task=='E12' else 60000
  prior=[x for x in checkpoint['attempts'] if x['slot']==slot and x['box_count']==k]
  for attempt in range(len(prior),300):
   seed=derived_seed(SEEDS[task],task,n,k,bank,slot,attempt);rng=random.Random(seed);wr=rng.choice([0.0,0.1] if task=='E0' and n==6 else [0.1,0.2])
   record={'base_seed':SEEDS[task],'task':task,'size':n,'box_count':k,'bank_attempt':bank,'slot':slot,'attempt':attempt,'seed':seed,'quadrant_target':target_q,'reverse_generation_node_limit':reverse,'forward_verification_node_limit':400000,'wall_ratio':wr}
   status(task,state='GENERATING',n=n,bank_attempt=bank,accepted=len(boards),expected=len(slots),slot=slot,box_count=k,attempt=attempt)
   candidate=generate_by_pushes(n,k,wr,lo,hi,rng,node_limit=reverse)
   rejection=None
   if candidate is None:rejection='NO_REVERSE_CANDIDATE'
   else:
    rows,reverse_p=candidate;lh=layout_hash(rows)
    if lh in seen:rejection='EXACT_WALL_LAYOUT_DUPLICATE'
    else:
     L=Level(rows)
     if target_q:
      cells=[x for x in sorted(L.reach(L.player,L.boxes)) if cell_quad(x,n)==target_q]
      if not cells:rejection='PLAYER_QUADRANT_UNREACHABLE'
      else:rows=L.rows(player=cells[rng.randrange(len(cells))]);L=Level(rows)
     if rejection is None:
      try:pstar,reference=L.solve(limit=400000)
      except SolverLimit:rejection='UNKNOWN_FORWARD_LIMIT'
      else:
       if pstar is None or not(lo<=pstar<=hi):rejection='FORWARD_PUSH_RANGE'
       else:
        verify_replay(rows,reference,True)
        if rejection is None:
         m,s=rows_to_state(rows);board={'board_id':f'{task}B{offset+i+1:04d}','n':n,'m':n,'k':k,'rows':rows,'static':m,'initial':s,'p_star':pstar,'reference':reference,'moves':len(reference),'cap':3*len(reference),'source':'v06_reverse_push','wall_ratio':wr,'quadrant':quadrant(rows),'layout_hash':lh,'wall_family_id':wall_family(rows),'generation':record,'solvability':'SOLVABLE','reference_independently_verified':True}
         boards.append(board);seen.add(lh)
   checkpoint['attempts'].append(dict(record,result=rejection or 'ACCEPTED'));save(path,checkpoint)
   if rejection is None:break
  else:
   checkpoint['status']='INCOMPLETE_DATA';checkpoint['missing_slots']=len(slots)-len(boards);save(path,checkpoint);raise DataShortage(f'{task} n={n} k={k} slot={slot}:300 candidates exhausted')
 checkpoint['status']='CANDIDATES_COMPLETE';save(path,checkpoint);return boards

def e12_assignment(boards):
 f=Flow();edges=[]
 for b in sorted(boards,key=lambda x:x['board_id']):
  bid=b['board_id'];f.add('source',('b',bid),2)
  for category in CATEGORIES:
   f.add(('b',bid),('bc',bid,category),1)
   cells=hotspot_candidates(b['rows'],category)
   for q in QUADS:
    cand=sorted(x for x in cells if cell_quad(x,b['n'])==q)
    if cand:
     edge=f.add(('bc',bid,category),('cq',category,q),1);edges.append((b,category,q,cand,edge))
 for c in CATEGORIES:
  for q in QUADS:f.add(('cq',c,q),'sink',3)
 value=f.maxflow('source','sink');plan=[(b,c,q,cells) for b,c,q,cells,e in edges if e[3]-e[1]==1]
 missing={f'{c}/{q}':3-sum(1 for _,cc,qq,_ in plan if cc==c and qq==q) for c in CATEGORIES for q in QUADS}
 return value,plan,missing

def conditions(task):
 if task=='E12':return [(f'img_{s}_{"line" if l else "noline"}'+('_ruler' if r else ''),s,l,r) for s in ('flat','warehouse') for l in (True,False) for r in (False,True)]+[('text',None,None,False),('text_ruler',None,None,True)]
 if task=='E0':return [('img_warehouse_line','warehouse',True,False),('img_warehouse_noline','warehouse',False,False),('img_flat_line','flat',True,False),('img_flat_noline','flat',False,False),('text',None,None,False)]
 if task=='E4':return [('image_ruler','warehouse',True,True),('text_ruler',None,None,True)]
 return [('image','warehouse',True,False),('text',None,None,False)]

def item(task,case,condition,prompt,images):
 name,skin,line,ruler=condition
 return {'sample_id':f'{case}__{name}','protocol_id':'sokostate-html-v06-1' if task in ('E0','E4') else PROTOCOL,'task':task,'base_case_id':case,'condition':{'name':name,'modality':'image' if skin else 'text','skin':skin,'line':line,'ruler':ruler,'assistance':None},'prompt':prompt,'images':images,'max_new_tokens':MAX_NEW_TOKENS[task]}

def emit(task,boards,cases):
 public=[];index=[];answers=[]
 for count,(board,case_id,extra,answer) in enumerate(cases):
  rows=extra.get('rows',board['rows']);n=board['n'];m=board['m']
  for cond in conditions(task):
   name,skin,line,ruler=cond;images=[]
   if skin:
    image=f'images/{case_id}__{name}.png';render_map(rows,str(ROOT/'data/public'/image),skin=skin,line=line,ruler=ruler,hotspot_cell=extra.get('dot'));images=[image]
   legend=legend_for(skin) if skin else None;text=to_text(rows)
   if task=='E12':
    marks=mark_layer(rows,{tuple(extra['dot']):'X'});prompt=prompt_e12('image' if skin else 'text',n=n,m=m,ruler=ruler,legend=legend,text=to_text_ruler(text) if ruler else text,marks=to_text_ruler(marks) if ruler else marks)
   elif task=='E0':
    prompt=prompt_e0('image' if skin else 'text',legend=legend,text=text)
   elif task=='E3':prompt=prompt_e3('image' if skin else 'text',action=extra['action'],n=n,m=m,legend=legend,text=text)
   elif task=='E4':prompt=prompt_e4('image' if skin else 'text',actions=extra['actions'],n=n,m=m,legend=legend,text_ruler=to_text_ruler(text))
   else:raise ValueError(task)
   pub=item(task,case_id,cond,prompt,images);public.append(pub)
   private=dict(board,**extra);private.update(sample_id=pub['sample_id'],task=task,base_case_id=case_id,condition=pub['condition']);index.append(private);answers.append({'sample_id':pub['sample_id'],'answer':answer})
  if count%20==0:status(task,state='RENDERING',cases=count+1,total_cases=len(cases))
 write_lines(ROOT/f'data/public/{task}.jsonl',public);write_lines(ROOT/f'data/private/{task}-index.jsonl',index);write_lines(ROOT/f'data/private/{task}-answers.jsonl',answers);write_lines(ROOT/f'data/private/boards/{task}.jsonl',boards)
 status(task,state='COMPLETE',boards=len(boards),cases=len(cases),inputs=len(public),expected=EXPECTED[task]);return {'state':'COMPLETE','boards':len(boards),'cases':len(cases),'inputs':len(public)}

def build_e12():
 boards=[];assignment=[]
 for n in (6,8,10,12):
  for bank in range(20):
   try:pool=generate_bank('E12',n,bank,len(boards))
   except DataShortage:continue
   value,plan,missing=e12_assignment(pool)
   save(ROOT/f'data/private/boards/E12-n{n}-bank{bank}-allocation.json',{'flow':value,'required':60,'missing':missing,'bank_attempt':bank})
   if value==60:boards.extend(pool);assignment.extend(plan);break
  else:raise DataShortage(f'E12 n={n}:20 complete pool attempts exhausted')
 rng=random.Random(20261013);cases=[];wall_count=Counter();dot_count=Counter()
 for b,cat,q,cells in assignment:
  if cat=='wall':
   inner=[c for c in cells if 1<c[0]<b['n'] and 1<c[1]<b['m']];outer=[c for c in cells if c not in inner];preferred=inner if wall_count[b['n']]%2==0 else outer;cells=preferred or cells;wall_count[b['n']]+=1
  cell=cells[rng.randrange(len(cells))];dot_count[b['board_id']]+=1;case=f"{b['board_id']}C{dot_count[b['board_id']]:02d}"
  extra={'dot':list(cell),'category':cat,'query_quadrant':q,'d0':sum(cell)-2,'interior_wall':cat=='wall' and 1<cell[0]<b['n'] and 1<cell[1]<b['m']}
  cases.append((b,case,extra,{'object':cat,'position':list(cell)}))
 return emit('E12',boards,cases)

def build_e0():
 boards=[]
 for n in (6,8,10):boards.extend(generate_bank('E0',n,0,len(boards)))
 return emit('E0',boards,[(b,b['board_id']+'C01',{}, {'actions':b['reference']}) for b in boards])

def build_e4():
 from runtime.html_dataset_repair import make_sequence,sequence_seed
 boards=[]
 for n in (6,8,10):boards.extend(generate_bank('E4',n,0,len(boards)))
 cases=[];missing=[]
 for b in boards:
  for key in list(b):
   if key.startswith('root_'):del b[key]
  b['action_generation']='independent_uniform_UDLR_proposals_rejection_sampled'
  for h in (5,10,15,20):
   seed=sequence_seed(b['board_id'],h);sequence=make_sequence(b['rows'],h,seed)
   if sequence is None:
    missing.append({'board_id':b['board_id'],'h':h,'sequence_seed':seed,'attempts_by_level':{'1':20000,'2':5000,'3':5000},'reason':'ALL_QUOTA_LEVELS_EXHAUSTED'});continue
   cid=b['board_id']+f'H{h:02d}';extra=dict(sequence,seq_id=cid)
   cases.append((b,cid,extra,{'trajectory':sequence['trajectory']}))
 if missing:
  save(ROOT/'reports/offline/E4-sequence-shortfalls.json',{'state':'INCOMPLETE_DATA','expected_cases':480,'accepted_cases':len(cases),'missing':missing})
  raise DataShortage(f'E4 independent sequences: {len(missing)} board/length slots exhausted; see reports/offline/E4-sequence-shortfalls.json')
 return emit('E4',boards,cases)

def build(tasks=None):
 tasks=tasks or list(EXPECTED);tasks=tasks.split(',') if isinstance(tasks,str) else list(tasks)
 for task in tasks:
  if task not in EXPECTED:raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+task)
 if (ROOT/'manifests/input-freeze.json').exists():return verify(tasks)
 out={}
 for task in tasks:
  if len(lines(ROOT/f'data/public/{task}.jsonl'))==EXPECTED[task]:out[task]={'state':'EXISTING','inputs':EXPECTED[task]};continue
  try:
   if task=='E12':out[task]=build_e12()
   elif task=='E0':out[task]=build_e0()
   elif task=='E4':out[task]=build_e4()
   elif task=='E3':out[task]=build_e3()
   else:raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+task)
  except DataShortage as exc:out[task]={'state':'INCOMPLETE_DATA','error':str(exc)};status(task,**out[task])
 return out

def verify(tasks=None):
 from PIL import Image
 tasks=list(EXPECTED) if tasks is None else tasks.split(',') if isinstance(tasks,str) else list(tasks);out={}
 for task in tasks:
  if task not in EXPECTED:raise ValueError('OUT_OF_BENCHMARK_SCOPE:'+task)
  pub=lines(ROOT/f'data/public/{task}.jsonl');idx=lines(ROOT/f'data/private/{task}-index.jsonl');ans=lines(ROOT/f'data/private/{task}-answers.jsonl');errors=[]
  if len(pub)!=EXPECTED[task]:errors.append(f'EXPECTED_{EXPECTED[task]}_GOT_{len(pub)}')
  ids=[x['sample_id'] for x in pub]
  if len(set(ids))!=len(ids):errors.append('DUPLICATE_ID')
  if set(ids)!={x['sample_id'] for x in idx} or set(ids)!={x['sample_id'] for x in ans} or len(idx)!=len(ids) or len(ans)!=len(ids):errors.append('INDEX_ANSWER_MISMATCH')
  allowed={'sample_id','protocol_id','task','base_case_id','condition','prompt','images','max_new_tokens'}
  image_paths=set()
  for p in pub:
   if set(p)!=allowed:errors.append('PUBLIC_KEYS')
   if set(p['condition'])!={'name','modality','skin','line','ruler','assistance'}:errors.append('CONDITION_KEYS')
   if p['task']!=task or not __import__('runtime.common',fromlist=['valid_protocol']).valid_protocol(task,p['protocol_id']):errors.append('PROTOCOL_TASK')
   for image in p['images']:
    path=ROOT/'data/public'/image
    if not path.is_file() or '..' in Path(image).parts or Path(image).is_absolute():errors.append('MISSING_OR_UNSAFE_IMAGE')
    image_paths.add(path)
  for path in image_paths:
   if path.is_file():
    with Image.open(path) as im:
     if im.size!=(768,768):errors.append('IMAGE_DIMENSIONS')
  cases={x['base_case_id']:x for x in idx};replayed=0;steps=0;truth={x['sample_id']:x['answer'] for x in ans}
  expected_names=[x[0] for x in conditions(task)]
  for cid,v in cases.items():
   family=[p for p in pub if p['base_case_id']==cid]
   if Counter(p['condition']['name'] for p in family)!=Counter(expected_names):errors.append('CONDITION_PAIRING')
   if len({json.dumps(truth.get(p['sample_id']),sort_keys=True) for p in family})!=1:errors.append('PAIRED_ANSWER_DIFFERS')
   try:
    m,initial=rows_to_state(v['rows'])
    if m!=v['static'] or initial!=v['initial']:errors.append('PRIVATE_GEOMETRY_MISMATCH')
    actions=v.get('actions',v.get('action',v['reference']));trace=verify_replay(v['rows'],actions,task in ('E0','E12'));replayed+=1;steps+=len(trace)
    target=truth[v['sample_id']]
    if task=='E12':
     cell=v['dot'];cat=v['category']
     if tuple(cell) not in hotspot_candidates(v['rows'],cat) or cell_quad(cell,v['n'])!=v['query_quadrant'] or target!={'object':cat,'position':cell}:errors.append('E12_DOT_TRUTH')
    elif task=='E0':
     if target!={'actions':v['reference']} or v['cap']!=3*len(v['reference']):errors.append('E0_REFERENCE_CAP')
    elif task=='E3':
     if target!={'start':initial['player'],'type':trace[0]['type'],'end':trace[0]['player']}:errors.append('E3_TRUTH')
     if v['constructed'] and (v['p_star'] is not None or v['solvability']!='NOT_LABELLED'):errors.append('CONSTRUCTED_SOLVABILITY_INHERITANCE')
    elif task=='E4':
     actual=[initial['player']]+[x['player'] for x in trace];boxes=[initial['boxes']]+[x['boxes'] for x in trace]
     if target!={'trajectory':actual} or actual!=v['trajectory'] or boxes!=v['boxes_trajectory'] or [x['type'] for x in trace]!=v['types']:errors.append('E4_INDEPENDENT_TRAJECTORY')
   except Exception as exc:errors.append(str(exc))
  boards=lines(ROOT/f'data/private/boards/{task}.jsonl')
  forward_verified=0
  for board in boards:
   try:
    minimum,_=Level(board['rows']).solve(limit=400000)
    lo=2*board['k'] if task=='E0' else 2 if task=='E3' else 1
    if minimum!=board['p_star'] or minimum is None or not lo<=minimum<=(20 if task=='E0' else 15):errors.append('MINIMUM_PUSH_VERIFICATION')
    else:forward_verified+=1
    verify_replay(board['rows'],board['reference'],True)
   except Exception as exc:errors.append('FORWARD_VERIFICATION_'+str(exc))
  errors.extend(validate_quotas(task,boards,list(cases.values())))
  out[task]={'passed':not errors,'expected':EXPECTED[task],'actual':len(pub),'logical_cases':len(cases),'boards':len({v['board_id'] for v in idx}),'base_pool_boards':len(boards),'minimum_pushes_reverified':forward_verified,'independent_replayed_cases':replayed,'independent_steps':steps,'images':len(image_paths),'errors':sorted(set(errors))[:50]}
 return out

def state_action_key(rows,action):
 m,s=rows_to_state(rows)
 return json.dumps({'n':m['n'],'m':m['m'],'walls':m['walls'],'goals':m['goals'],'player':s['player'],'boxes':s['boxes'],'action':action},sort_keys=True,separators=(',',':'))

def e3_candidates(board,constructed=False):
 L=Level(board['rows']);out=[]
 if not constructed:
  for q in sorted(L.floor-set(L.boxes)):
   rows=L.rows(player=q)
   for a in 'UDLR':out.append({'board':board,'rows':rows,'action':a,'type':step_type(L,q,L.boxes,a),'constructed':False,'boxes_before':list(map(list,L.boxes)),'boxes_after':list(map(list,L.boxes)),'key':state_action_key(rows,a)})
 else:
  for b1 in sorted(L.boxes):
   for a,(dr,dc) in DIRS.items():
    q=(b1[0]-dr,b1[1]-dc);front=(b1[0]+dr,b1[1]+dc)
    if q not in L.floor or q in L.boxes or front not in L.floor or front in L.boxes or front==L.player:continue
    for b2 in sorted(L.boxes):
     if b2==b1:continue
     boxes=tuple(front if b==b2 else b for b in L.boxes);rows=L.rows(player=q,boxes=boxes)
     if step_type(L,q,boxes,a)!='box_box':continue
     verify_replay(rows,a)
     out.append({'board':board,'rows':rows,'action':a,'type':'box_box','constructed':True,'boxes_before':list(map(list,L.boxes)),'boxes_after':list(map(list,sorted(boxes))),'key':state_action_key(rows,a)})
 return out

def candidate_order(candidate):
 state=json.loads(state_action_key(candidate['rows'],candidate['action']))
 del state['action']
 return json.dumps(state,sort_keys=True,separators=(',',':')),'UDLR'.index(candidate['action'])

def select_e3_type(boards,kind,bank,include_constructed=False):
 n=boards[0]['n'];rng=random.Random(derived_seed(20261017,'E3',n,0,bank,STEP_TYPES.index(kind),0));seen=set();byboard={}
 for b in sorted(boards,key=lambda x:x['board_id']):
  candidates=e3_candidates(b)+(e3_candidates(b,True) if include_constructed else [])
  selected=[]
  for c in sorted(candidates,key=candidate_order):
   if c['type']!=kind or c['key'] in seen:continue
   seen.add(c['key']);selected.append(c)
  rng.shuffle(selected);byboard[b['board_id']]=selected
 f=Flow();edges=[]
 for bid,cands in byboard.items():
  f.add('source',('board',bid),2)
  for j,c in enumerate(cands):
   node=('candidate',bid,j);edge=f.add(('board',bid),node,1);f.add(node,('direction',c['action']),1);edges.append((c,edge))
 for direction in 'UDLR':f.add(('direction',direction),'sink',5)
 value=f.maxflow('source','sink');chosen=[c for c,e in edges if e[3]-e[1]==1]
 return value,chosen

def build_e3():
 boards=[];allchosen=[]
 for n in (6,8,10):
  for bank in range(20):
   try:pool=generate_bank('E3',n,bank,len(boards))
   except DataShortage:continue
   chosen=[];evidence=[]
   for kind in STEP_TYPES:
    value,selected=select_e3_type(pool,kind,bank)
    natural_flow=value;used_constructed=False
    if value<20 and kind=='box_box':value,selected=select_e3_type(pool,kind,bank,True);used_constructed=True
    evidence.append({'type':kind,'flow':value,'natural_flow':natural_flow,'constructed_candidates_added':used_constructed,'constructed_selected':sum(x['constructed'] for x in selected)})
    if value==20:chosen.extend(selected)
   save(ROOT/f'data/private/boards/E3-n{n}-bank{bank}-allocation.json',evidence)
   if len(chosen)==100:boards.extend(pool);allchosen.extend(chosen);break
  else:raise DataShortage(f'E3 n={n}:20 candidate banks exhausted')
 cases=[]
 for i,c in enumerate(allchosen,1):
  b=c['board'];rows=c['rows'];m,s=rows_to_state(rows);trace=verify_replay(rows,c['action']);cid=f'E3C{i:04d}'
  extra={'rows':rows,'static':m,'initial':s,'base_board_id':b['board_id'],'state_id':cid,'action':c['action'],'type':c['type'],'constructed':c['constructed'],'boxes_before':c['boxes_before'],'boxes_after':c['boxes_after'],'base_p_star':b['p_star'],'base_reference':b['reference'],'p_star':None,'reference':None,'solvability':'NOT_LABELLED','trace':trace}
  cases.append((b,cid,extra,{'start':s['player'],'type':c['type'],'end':trace[-1]['player']}))
 return emit('E3',boards,cases)

def import_public(source,dataset_name,license_reference):
 """Provenance-preserving idempotent import; never appends to formal225."""
 if not dataset_name or not license_reference:raise ValueError('SOURCE_DATASET_AND_LICENSE_REQUIRED')
 source=Path(source).resolve();digest=hashlib.sha256(source.read_bytes()).hexdigest();path=ROOT/'data/private/boards/imported-public.jsonl';old=lines(path);existing={x['import_key'] for x in old};added=[]
 for ordinal,level in enumerate(load_levels(str(source))):
  identity=f'{dataset_name}|{source}|{digest}|{ordinal}|{level["name"]}';key=hashlib.sha256(identity.encode()).hexdigest()
  if key in existing:continue
  rows=level['rows'];m,s=rows_to_state(rows)
  record={'board_id':'IMPORTED'+key[:20],'import_key':key,'rows':rows,'static':m,'initial':s,'source_dataset':dataset_name,'source_file':str(source),'source_file_sha256':digest,'source_level_id':level['name'],'source_ordinal':ordinal,'license_reference':license_reference,'conversion_record':{'parser':'v06_soko_map.parse_level','canonical_symbols':'#_.$*@+','rectangular_dimensions_preserved':[m['n'],m['m']]},'formal_member':False}
  added.append(record)
 write_lines(path,old+added);return {'added':len(added),'total':len(old)+len(added),'path':str(path)}

def validate_quotas(task,boards,cases):
 errors=[]
 if task in ('E0','E12','E3','E4'):
  if len({b['layout_hash'] for b in boards})!=len(boards):errors.append('EXACT_LAYOUT_DUPLICATE')
  for n in ((6,8,10,12) if task=='E12' else (6,8,10)):
   expected=Counter(k for k,q in slot_specs(task,n));actual=Counter(b['k'] for b in boards if b['n']==n)
   if actual!=expected:errors.append(f'{task}_BOX_SIZE_QUOTA_{n}')
   if task in ('E12','E4'):
    target=Counter(q for k,q in slot_specs(task,n))
    if Counter(b['quadrant'] for b in boards if b['n']==n)!=target:errors.append(f'{task}_PLAYER_QUADRANT_{n}')
   if task=='E4':
    if Counter((b['k'],b['quadrant']) for b in boards if b['n']==n)!=Counter(slot_specs(task,n)):errors.append(f'E4_BOX_QUADRANT_{n}')
 if task=='E12':
  for n in (6,8,10,12):
   if Counter((v['category'],v['query_quadrant']) for v in cases if v['n']==n)!=Counter({(c,q):3 for c in CATEGORIES for q in QUADS}):errors.append(f'E12_QUERY_QUOTA_{n}')
  byboard=defaultdict(list)
  for c in cases:
   if 'board_id' in c:byboard[c['board_id']].append(c['category'])
  if any(len(c)!=2 or len(set(c))!=2 for c in byboard.values()):errors.append('E12_TWO_DISTINCT_CATEGORIES')
 if task=='E3':
  for n in (6,8,10):
   if Counter((v['type'],v['action']) for v in cases if v['n']==n)!=Counter({(k,a):5 for k in STEP_TYPES for a in 'UDLR'}):errors.append(f'E3_TYPE_DIRECTION_QUOTA_{n}')
  cap=Counter((v['board_id'],v['type']) for v in cases)
  if any(v>2 for v in cap.values()):errors.append('E3_PER_BOARD_TYPE_CAP')
  keys=[state_action_key(v['rows'],v['action']) for v in cases if 'rows' in v]
  if len(set(keys))!=len(keys):errors.append('E3_DUPLICATE_STATE_ACTION')
 if task=='E4':
  from runtime.html_dataset_repair import quota_ok,sequence_seed
  byboard=defaultdict(list)
  for c in cases:byboard[c['board_id']].append(c)
  for b in boards:
   family=byboard[b['board_id']]
   if Counter(c['h'] for c in family)!=Counter((5,10,15,20)):errors.append('E4_SEQUENCE_LENGTH_COVERAGE')
   if any(key.startswith('root_') for key in b):errors.append('E4_SEQUENCE_STALE_ROOT_METADATA')
   seeds=[]
   for c in family:
    h=c['h'];actions=c.get('actions');level=c.get('quota_level');seed=c.get('sequence_seed');seeds.append(seed)
    if not isinstance(actions,str) or len(actions)!=h or any(a not in 'UDLR' for a in actions):errors.append('E4_SEQUENCE_ACTIONS');continue
    if type(level) is not int or level not in (1,2,3):errors.append('E4_QUOTA_LEVEL');continue
    if seed!=sequence_seed(b['board_id'],h):errors.append('E4_SEQUENCE_SEED')
    if any(key.startswith('root_') for key in c):errors.append('E4_SEQUENCE_STALE_ROOT_METADATA')
    trace=verify_replay(c.get('rows',b['rows']),actions);types=[s['type'] for s in trace]
    nb=sum(t in ('wall','box_wall','box_box') for t in types);np=types.count('push')
    if types!=c.get('types') or c.get('n_blocked')!=nb or c.get('n_push')!=np:errors.append('E4_SEQUENCE_TYPE_COUNTS')
    if not quota_ok(h,nb,np,level):errors.append('E4_QUOTA_VIOLATION')
   if len(seeds)!=len(set(seeds)):errors.append('E4_SEQUENCE_SEED_REUSE')
 return sorted(set(errors))
