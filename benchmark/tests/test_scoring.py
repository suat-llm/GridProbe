import unittest,json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'shared'))
from runtime import schemas
from soko_engine import Level,SolverLimit
R=['#####','#@__#','#__$#','#__.#','#####']
def response(x,**kw):return {'final':json.dumps(x),'independent_final':True,'finish_reason':'eos',**kw}
class Scoring(unittest.TestCase):
 def test_source_positions(self):
  # sokobench 方案 soko_eval.as_pos: int() coercion, no bounds or wall check.
  for v,p in (([3,4],(3,4)),([3.99,4.9],(3,4)),([True,False],(1,0)),(['3','4'],(3,4)),({'row':3,'column':4},(3,4)),({'row':3,'col':4},(3,4)),('(3, 2)',(3,2)),('3,2',(3,2)),([0,2],(0,2)),([6,2],(6,2)),((1,1),(1,1))):
   self.assertEqual(schemas.position(v),p)
  for v in (None,[1],[1,2,3],'abc','3',{'row':3},[None,2],['x',2],5):self.assertIsNone(schemas.position(v))
 def test_off_board_position_is_scored_not_invalid(self):
  s=schemas.score('E12',{'object':'wall','position':[1,1]},{'rows':R,'n':5,'m':5},response({'object':'wall','position':[0,2]}))
  self.assertEqual((s['position'],s['invalid'],s['pred_position'],s['dr'],s['dc'],s['manhattan']),(0,False,[0,2],-1,1,2))
 def test_independent_dimensions(self):
  a={'object':'wall','position':[1,1]};i={'rows':R,'n':5,'m':5}
  s=schemas.score('E12',a,i,response({'object':'floor','position':[1,1]}));self.assertEqual((s['object'],s['position'],s['joint']),(0,1,0))
  s=schemas.score('E12',a,i,response({'object':'wall','position':[1,2]}));self.assertEqual((s['object'],s['position'],s['joint']),(1,0,0))
 def test_no_thinking_credit_but_truncation_parses_like_source(self):
  self.assertIsNone(schemas.parse_response({'raw':'<think>{"position":[3,4]}'} )['answer'])
  self.assertEqual(schemas.parse_response(response({'position':[3,4]},raw='<think>incomplete'))['answer'],{'position':[3,4]})
  # Source scorers parse final_text whatever the finish reason; the flag is kept, the error only when nothing parses.
  for extra in (dict(finish_reason='length'),dict(finish_reason='max_tokens'),dict(truncated=True),dict(response_status='TRUNCATED')):
   with self.subTest(extra=extra):
    self.assertEqual(schemas.parse_response(response({'position':[3,4]},**extra)),dict(answer={'position':[3,4]},error=None,truncated=True))
    self.assertEqual(schemas.parse_response(dict(final='{"position":[3,',independent_final=True,**extra)),dict(answer=None,error='TRUNCATED',truncated=True))
  native=dict(backend='qwen_native',has_native_final_boundary=False,final='',final_text='',raw='thinking {"position":[3,4]}')
  self.assertEqual(schemas.parse_response(native),dict(answer=None,error='NO_FINAL',truncated=False))
  self.assertEqual(schemas.parse_response(dict(native,truncated=True,response_status='TRUNCATED')),dict(answer=None,error='TRUNCATED',truncated=True))
 def test_every_final_channel_strips_thinking(self):
  # Source soko_eval.parse_answer strips thinking from final_text, also for API/mock independent finals.
  inline='<think>maybe {"position":[1,1]}</think>Not sure.'
  for channel in (dict(independent_final=True),dict(backend='qwen_native',has_native_final_boundary=True),{}):
   with self.subTest(channel=channel):
    self.assertEqual(schemas.parse_response(dict(final=inline,**channel)),dict(answer=None,error='INVALID_JSON',truncated=False))
    self.assertEqual(schemas.parse_response(dict(final='<think>5" wide</think>{"position":[3,4]}',**channel))['answer'],{'position':[3,4]})
    self.assertEqual(schemas.parse_response(dict(final='<think>{"position":[3,4]}',**channel))['error'],'NO_FINAL')
  self.assertEqual(schemas.parse_response(dict(final=None,independent_final=True))['error'],'INVALID_JSON')
 def test_final_text_then_raw_text_like_source(self):
  # Manual P0: 评分脚本读 final_text（没有时读 raw_text，会自动去掉 </think> 之前的内容）.
  a={'position':[3,4]};after='<think>x {"position":[1,1]}</think>'+json.dumps(a)
  for r in (dict(final_text='',raw_text=after),dict(raw_text=after),dict(final_text=None,raw=after),dict(final='',raw_generated_text=after)):
   with self.subTest(r=r):self.assertEqual(schemas.parse_response(r),dict(answer=a,error=None,truncated=False))
  self.assertEqual(schemas.parse_response(dict(final_text='no answer',raw_text=json.dumps(a)))['error'],'INVALID_JSON')
  self.assertEqual(schemas.parse_response(dict(final_text='',raw_text='<think>'+json.dumps(a)))['error'],'NO_FINAL')
  # Records with their own final channel keep it: API raw is the HTTP body, a native final is already post-boundary.
  body=json.dumps({'choices':[{'message':{'content':''}}],'position':[3,4]})
  self.assertEqual(schemas.parse_response(dict(backend='openai_compatible',independent_final=True,final='',final_text='',raw=body))['error'],'INVALID_JSON')
  self.assertIsNone(schemas.parse_response(dict(backend='qwen_native',has_native_final_boundary=True,final='',raw='t</think>'))['answer'])
  # A thinking decode that never reached its boundary has no final answer, whatever the backend name.
  for backend in ('qwen_native','transformers'):
   with self.subTest(backend=backend):
    r=dict(backend=backend,has_native_final_boundary=False,independent_final=False,final='',final_text='',raw='thinking '+json.dumps(a))
    self.assertEqual(schemas.parse_response(r),dict(answer=None,error='NO_FINAL',truncated=False))
  self.assertEqual(schemas.parse_response(dict(independent_final=True,has_native_final_boundary=False,final=json.dumps(a)))['answer'],a)
 def test_last_json_finds_objects_like_source(self):
  # Source parse_answer scans for the last closing brace, so prose quotes/brackets and array wrappers do not hide it.
  a={'object':'box','position':[3,4]};s=json.dumps(a)
  for text in ('The tile is 5" wide. '+s,'Options [wall, floor. Answer: '+s,'['+s+']','```json\n'+s+'\n```','{"position":[1,1]} then '+s,
               '{"wrapper":'+s+'} junk '+s):
   with self.subTest(text=text):self.assertEqual(schemas.last_json(text),a)
  self.assertEqual(schemas.last_json('{"outer":'+s+'}'),{'outer':a})
  self.assertEqual(schemas.last_json('{"position":[3,4], "note": {"object":"box"} oops}'),{'object':'box'})
  self.assertEqual(schemas.last_json('{"note":"}","position":[3,4]}'),{'note':'}','position':[3,4]})
  for text in ('','no json','[1,2]','{"position":[3,4]','{'*5000):self.assertIsNone(schemas.last_json(text))
 def test_last_json_string_escapes(self):
  self.assertEqual(schemas.last_json('{"a":1} stuff {"note":"\\\"}","position":[3,4]}')['position'],[3,4])
 def test_e4_exact_length(self):
  for t in ([[2,2],[2,2]],[[2,2]]*4,[[2,2],[1,2],[0,2]]):
   s=schemas.score('E4',{'trajectory':[[2,2]]*3},{'rows':R,'h':2},response({'trajectory':t}));self.assertEqual(s['strict_final_exact'],0);self.assertEqual(s['step_exact'],[0]*3)
 def test_e4_final_different_from_full(self):
  s=schemas.score('E4',{'trajectory':[[2,2]]*3},{'rows':R,'h':2},response({'trajectory':[[2,3],[2,2],[2,2]]}));self.assertEqual(s['strict_final_exact'],1);self.assertEqual(s['strict_trajectory_exact'],0);self.assertEqual(s['first_error_step'],0)
 def test_unknown_and_later_success(self):
  L=Level(['######','#@$.##','#____#','#____#','#____#','######'])
  with patch.object(L,'solve',side_effect=SolverLimit('fixture')):
   # First push completes; never needs oracle to invent certainty.
   self.assertEqual(schemas.e0_replay(L,'R',3)['success'],1)
  L=Level(['######','#@$_.#','#____#','#____#','#____#','######'])
  with patch.object(L,'solve',side_effect=SolverLimit('fixture')):
   s=schemas.e0_replay(L,'R',3);self.assertEqual(s['solvability'],'UNKNOWN');self.assertEqual(s['unknown_steps'],[1])
   self.assertEqual(schemas.e0_replay(L,'RR',3)['success'],1)
 def test_source_actions(self):
  # sokobench 方案 E0/score.py clean_actions.
  for x,y in (('UDLR','UDLR'),('r','R'),('U D','UD'),('U,R','UR'),('u-d; l\nr','UDLR'),('["U","D"]','UD'),("'L'",'L')):self.assertEqual(schemas.actions(x),y)
  for x in ('move R','UDX',5,None,'',' , ',['U','D']):self.assertIsNone(schemas.actions(x))
 def test_source_e3_type_synonyms(self):
  rows=['#####','#@$_#','#___#','#####'];truth={'start':[2,2],'type':'push','end':[2,3]};index={'rows':rows,'n':4,'m':5,'action':'R'}
  for typ,ok in (('push',1),(' Push ',1),('PUSH',1),('move',0),('pushes',0)):
   self.assertEqual(schemas.score('E3',truth,index,response({'start':'(2, 2)','type':typ,'end':{'row':2,'col':3}}))['type'],ok)
  for typ,want in (('move','walk'),('blocked_by_wall','wall'),('Box-Wall','box_wall'),('box-box','box_box'),('boxwall','box_wall'),('BoxBox','box_box'),(None,'none')):
   self.assertEqual(schemas.step_type_answer(typ),want)
  s=schemas.score('E3',truth,index,response({'start':'(2, 2)','type':'push','end':{'row':2,'col':3}}))
  self.assertEqual((s['start'],s['end'],s['consistent'],s['joint']),(1,1,1,1))
 def test_trajectory_failure_categories(self):
  truth={'trajectory':[[2,2]]*3};index={'rows':R,'h':2}
  for value,error in [([[2,2]]*2,'MISSING_ITEMS'),([[2,2]]*4,'EXTRA_ITEMS'),([[2,2],[2.0,2],[2,2]],'NONINTEGER_FLOAT'),([[2,2],[0,2],[2,2]],'OUT_OF_RANGE')]:
   self.assertEqual(schemas.score('E4',truth,index,response({'trajectory':value}))['format_error'],error)
if __name__=='__main__':unittest.main()
class TerminalGate(unittest.TestCase):
 def test_refusal_and_backend_truncation(self):
  for status in ('REFUSAL','TRUNCATED_THINKING','RUNTIME_TIMEOUT'):
   r=response({'object':'wall','position':[1,1]},response_status=status)
   self.assertIsNone(schemas.parse_response(r)['answer'])
 def test_non_json_constants_parse_like_source(self):
  # Source json.loads accepts NaN/Infinity, so a later object holding one still wins.
  r=schemas.last_json('{"position":[1,1],"extra":NaN}');self.assertEqual(r['position'],[1,1]);self.assertNotEqual(r['extra'],r['extra'])
  self.assertEqual(schemas.last_json('{"position":[1,1]} fix: {"position":[3,4],"confidence":Infinity}'),{'position':[3,4],'confidence':float('inf')})
 def test_non_finite_answers_score_to_strict_json(self):
  rows=['#####','#@__#','#__$#','#__.#','#####'];index={'rows':rows,'n':5,'m':5,'h':2,'actions':'RR','cap':6,'action':'R'}
  cases=[('E12',{'object':'wall','position':[1,1]},'{"object":NaN,"position":[NaN,Infinity]}'),
         ('E3',{'start':[2,2],'type':'walk','end':[2,3]},'{"start":[2,NaN],"type":NaN,"end":-Infinity}'),
         ('E4',{'trajectory':[[2,2],[2,3],[2,4]]},'{"trajectory":[[2,2],[2,NaN],[Infinity,-Infinity]]}'),
         ('E0',{'actions':'RR'},'{"actions":NaN}')]
  for task,truth,final in cases:
   with self.subTest(task=task):
    s=schemas.score(task,truth,index,dict(final=final,independent_final=True))
    self.assertTrue(s['invalid']);self.assertIsNone(s['parse_error']);json.dumps(s,allow_nan=False)
  s=schemas.score('E4',cases[2][1],index,dict(final=cases[2][2],independent_final=True))
  self.assertEqual((s['format_error'],s['pred_trajectory']),('NONINTEGER_FLOAT',[[2,2],[2,'NaN'],['Infinity','-Infinity']]))
