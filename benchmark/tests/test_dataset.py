import sys,unittest,random,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'shared'))
from soko_engine import Level,step_type

class EngineRegression(unittest.TestCase):
 def test_source_engine_blocks_only_walls(self):
  # sokobench 方案 soko_engine: only '#' blocks, so an open edge is walkable (off-board claims in E4 replay).
  level=Level(['@__','_$.' ,'___'])
  self.assertEqual(level.step(level.player,level.boxes,'U')[0],(0,1))
  self.assertEqual(step_type(level,level.player,level.boxes,'U'),'walk')
 def test_benchmark_boards_have_closed_outer_walls(self):
  # Why the open-edge rule never changes ground truth: every item's board is walled in.
  import json
  for task in ('E0','E12','E3','E4'):
   for line in (ROOT/'data/private'/f'{task}-index.jsonl').open(encoding='utf-8'):
    rows=json.loads(line)['rows']
    self.assertEqual(set(rows[0]+rows[-1]+''.join(r[0]+r[-1] for r in rows)),{'#'})
 def test_independent_blocked_and_goal_roundtrip(self):
  from runtime.independent_validation import verify_replay,rows_to_state,state_to_rows
  rows=['######','#_+__#','#_*__#','#_$_##','######','######']
  m,s=rows_to_state(rows)
  self.assertEqual(rows,state_to_rows(m,s))
  trace=verify_replay(rows,'UU',require_solved=False)
  self.assertFalse(trace[-1]['legal'])
 def test_rectangular_roundtrip(self):
  from runtime.independent_validation import rows_to_state,state_to_rows
  rows=['#######','#@_$_.#','#######']
  self.assertEqual(rows,state_to_rows(*rows_to_state(rows)))
 def test_seed_contract(self):
  from runtime.dataset import derived_seed
  import hashlib
  self.assertEqual(derived_seed(20261012,'E12',6,1,0,0,0),int.from_bytes(hashlib.sha256(b'20261012|E12|6|1|0|0|0').digest()[:8],'big'))
 def test_flow_requires_rerouting(self):
  from runtime.flow import Flow
  f=Flow()
  for u,v,c in [('s','a',1),('s','b',1),('a','x',1),('a','y',1),('b','x',1),('x','t',1),('y','t',1)]:f.add(u,v,c)
  self.assertEqual(f.maxflow('s','t'),2)
 def test_root_blocks_exact(self):
  from runtime.dataset import search_root
  rows=['######','#____#','#_@$_#','#__._#','#____#','######']
  result=search_root(rows,random.Random(5))
  self.assertIsNotNone(result)
  seq,kinds,nodes=result
  self.assertEqual(len(seq),20)
  for s in range(0,20,5):
   block=kinds[s:s+5]
   self.assertEqual(block.count('walk'),3)
   self.assertEqual(block.count('push'),1)
   self.assertEqual(sum(x in ('wall','box_wall','box_box') for x in block),1)
 def test_render_differences(self):
  from runtime.independent_validation import verify_rendering
  rows=['######','#@_$.#','#____#','#____#','#____#','######']
  self.assertTrue(verify_rendering(rows)['passed'])
if __name__=='__main__':unittest.main()

class QuotaValidation(unittest.TestCase):
 def test_e12_quota_rejects_missing_joint_cell(self):
  from runtime.dataset import validate_quotas
  cases=[{'n':6,'category':c,'query_quadrant':q} for c in ('wall','floor','goal','box','player') for q in ('TL','TR','BL','BR') for _ in range(3)]
  self.assertIn('E12_QUERY_QUOTA_6',validate_quotas('E12',[],cases[:-1]))
 def test_e3_cap_counts_constructed_together(self):
  from runtime.dataset import validate_quotas
  cases=[{'n':6,'type':'box_box','action':a,'board_id':'same','constructed':a=='L'} for a in 'UDL']
  self.assertIn('E3_PER_BOARD_TYPE_CAP',validate_quotas('E3',[],cases))
 def test_import_twice_same_ids(self):
  import runtime.dataset as data
  from unittest.mock import patch
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'source.xsb';p.write_text('; original-7\n#####\n#@$.#\n#####\n')
   with patch.object(data,'ROOT',Path(tmp)):
    first=data.import_public(p,'fixture','CC0 fixture');second=data.import_public(p,'fixture','CC0 fixture')
    self.assertEqual(first['added'],1);self.assertEqual(second['added'],0)
    saved=data.lines(Path(tmp)/'data/private/boards/imported-public.jsonl')[0]
    self.assertEqual(saved['source_level_id'],'original-7');self.assertEqual(saved['conversion_record']['rectangular_dimensions_preserved'],[3,5])
 def test_constructed_one_box_only(self):
  from runtime.dataset import e3_candidates
  from runtime.independent_validation import rows_to_state
  b={'board_id':'B1','n':6,'rows':['######','#____#','#_@$_#','#__._#','#$.__#','######']}
  candidates=e3_candidates(b,True)
  self.assertTrue(candidates)
  for c in candidates:
   before=set(map(tuple,c['boxes_before']));after=set(map(tuple,c['boxes_after']))
   self.assertEqual(len(before-after),1);self.assertEqual(len(after-before),1)
   m,s=rows_to_state(c['rows']);self.assertNotIn(s['player'],s['boxes'])

class ReverseCapRegression(unittest.TestCase):
 def test_e3_sort_state_before_action(self):
  from runtime.dataset import candidate_order
  rows=['######','#@___#','#_$_$#','#__..#','#____#','######']
  later=['######','#_@__#','#_$_$#','#__..#','#____#','######']
  a={'rows':rows,'action':'R'};b={'rows':later,'action':'D'}
  self.assertLess(candidate_order(a),candidate_order(b))
  same=[{'rows':rows,'action':x} for x in 'DLRU']
  self.assertEqual([x['action'] for x in sorted(same,key=candidate_order)],list('UDLR'))
 def test_reverse_node_limit_exact(self):
  from soko_engine import generate_by_pushes
  observed=[]
  def trace(frame,event,arg):
   if frame.f_code is generate_by_pushes.__code__ and event=='return':observed.append(len(frame.f_locals.get('depth',{})))
   return trace
  before=sys.gettrace();sys.settrace(trace)
  try:
   for seed in range(10):generate_by_pushes(8,2,0.1,1,15,random.Random(seed),node_limit=20)
  finally:sys.settrace(before)
  self.assertLessEqual(max(observed),20)
