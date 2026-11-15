"""Regression cases from the supplied v0.6 manual, plus oracle edge cases."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from runtime import schemas
from soko_engine import Level,SolverLimit

ROWS=['########','#______#','#@#._$_#','#_.____#','#______#','#_#__$_#','##____##','########']
REFERENCE='URRRRRDLLDDDDRUURULLL'
OUTCOMES=('success','deadlock','unfinished','no_push','no_output')

def response(answer,**extra):
 return dict(final=json.dumps(answer),independent_final=True,finish_reason='eos',**extra)

def board(n,player,boxes,goals,walls=()):
 grid=[['#' if r in (1,n) or c in (1,n) or (r,c) in walls else '_' for c in range(1,n+1)] for r in range(1,n+1)]
 for r,c in goals:grid[r-1][c-1]='.'
 for r,c in boxes:grid[r-1][c-1]='*' if (r,c) in goals else '$'
 r,c=player;grid[r-1][c-1]='+' if player in goals else '@'
 return [''.join(row) for row in grid]

class ManualOutcomes(unittest.TestCase):
 def test_five_examples(self):
  cases=[(REFERENCE,'success',21,None,None),('DRRRRU','deadlock',6,6,'wall'),('URRRRRDL','unfinished',8,None,None),('LLUUUUUD','no_push',8,None,None),(None,'no_output',0,None,None)]
  for seq,outcome,used,dead_at,dead_type in cases:
   with self.subTest(outcome=outcome):
    result=schemas.e0_replay(Level(ROWS),seq,63)
    self.assertEqual(result['outcome'],outcome);self.assertEqual(result['used'],used)
    self.assertEqual(result['dead_at'],dead_at);self.assertEqual(result['dead_type'],dead_type)
    self.assertEqual(result['solved_at'],21 if outcome=='success' else None)
 def test_deadlock_stops_at_first_proof(self):
  result=schemas.e0_replay(Level(ROWS),'DRRRRU'+REFERENCE,63)
  self.assertEqual(result['outcome'],'deadlock');self.assertEqual(result['used'],6)
  self.assertEqual(result['first_confirmed_deadlock_step'],6)
 def test_cap_blocked_moves_and_initially_solved(self):
  self.assertEqual(schemas.e0_replay(Level(ROWS),REFERENCE,8)['outcome'],'unfinished')
  solved=Level(['#####','#@*_#','#####'])
  r=schemas.e0_replay(solved,'UUU',3);self.assertEqual((r['outcome'],r['used'],r['solved_at']),('success',0,0))
 def test_invalid_refusal_truncation_are_no_output(self):
  cut=dict(final='{"actions": "URRRRRD',independent_final=True,truncated=True)
  replies=[response({'actions':'move R'}),response({'actions':''}),dict(final='not JSON',independent_final=True),response({'actions':REFERENCE},response_status='REFUSAL'),cut]
  for reply in replies:
   with self.subTest(reply=reply):
    r=schemas.score('E0',{'actions':REFERENCE},{'rows':ROWS,'cap':63},reply)
    self.assertEqual(r['outcome'],'no_output');self.assertEqual(r['success'],0);self.assertTrue(r['invalid'])
    self.assertEqual(r['used'],0);self.assertIsNone(r['dead_type'])
 def test_truncated_complete_answer_is_replayed_like_source(self):
  # E0/score.py parses final_text whatever the finish reason; truncation stays a flag.
  for extra in (dict(truncated=True),dict(finish_reason='length'),dict(response_status='TRUNCATED')):
   with self.subTest(extra=extra):
    r=schemas.score('E0',{'actions':REFERENCE},{'rows':ROWS,'cap':63},dict(response({'actions':REFERENCE}),**extra))
    self.assertEqual((r['outcome'],r['solved_at'],r['invalid'],r['truncated'],r['parse_error']),('success',21,False,True,None))
 def test_source_action_cleaning_keeps_formatted_solutions(self):
  # sokobench 方案 E0/score.py clean_actions: separators dropped, case folded.
  for text in (REFERENCE.lower(),', '.join(REFERENCE),'-'.join(REFERENCE)):
   with self.subTest(text=text):
    r=schemas.score('E0',{'actions':REFERENCE},{'rows':ROWS,'cap':63},response({'actions':text}))
    self.assertEqual((r['outcome'],r['solved_at'],r['invalid']),('success',21,False))
 def test_oracle_limit_counts_as_still_solvable_like_source(self):
  # E0/score.py: SolverLimit -> solvable = True ("没算完时按仍可解处理，并在明细里标注").
  L=Level(['######','#@$_.#','#____#','#____#','#____#','######'])
  with patch.object(L,'solve',side_effect=SolverLimit('fixture')):
   r=schemas.e0_replay(L,'R',3)
  self.assertEqual(r['outcome'],'unfinished');self.assertIsNone(r['dead_type']);self.assertIsNone(r['dead_at'])
  self.assertEqual((r['solvability'],r['unknown_steps'],r['outcome_status']),('UNKNOWN',[1],'ORACLE_LIMIT_ASSUMED_SOLVABLE'))
  with patch.object(L,'solve',side_effect=SolverLimit('fixture')):
   r=schemas.e0_replay(L,'RR',3)
  self.assertEqual((r['outcome'],r['outcome_status']),('success','CLASSIFIED'))
  self.assertEqual(schemas.e0_replay(L,'R',3)['outcome_status'],'CLASSIFIED')
 def test_four_deadlock_subtypes_match_reference_engine(self):
  fixtures={
   'corner':board(6,(3,3),[(2,2)],[(4,4)]),
   'wall':board(8,(4,4),[(2,4)],[(5,4)]),
   'freeze':board(8,(4,6),[(3,3),(3,4),(4,3),(4,4)],[(6,2),(6,3),(6,4),(6,5)]),
   'deep':board(8,(3,2),[(3,6),(5,6)],[(6,2),(6,5)],[(r,4) for r in range(2,8)])}
  for expected,rows in fixtures.items():
   L=Level(rows)
   with self.subTest(kind=expected):
    self.assertEqual(L.solve()[0],None)
    self.assertEqual(L.deadlock_type(L.player,L.boxes),expected)
    self.assertEqual(schemas.confirmed_deadlock_type(L,L.player,L.boxes),expected)
 def test_freeze_reached_by_push(self):
  rows=board(8,(4,6),[(3,3),(3,4),(4,3),(4,5)],[(6,2),(6,3),(6,4),(6,5)])
  r=schemas.e0_replay(Level(rows),'L',1)
  self.assertEqual((r['outcome'],r['dead_at'],r['dead_type']),('deadlock',1,'freeze'))

class OutcomeReporting(unittest.TestCase):
 def test_full_analysis_uses_five_outcomes(self):
  from runtime import analysis
  sequences=[REFERENCE,'DRRRRU','URRRRRDL','LLUUUUUD',None]
  pub=[];ix={};truth={};responses=[]
  for j,seq in enumerate(sequences):
   sid='fixture-'+str(j);pub.append(dict(sample_id=sid,base_case_id=sid,condition={'name':'text'},images=[],prompt='Explicit offline fixture'))
   ix[sid]=dict(rows=ROWS,n=8,k=2,cap=63,wall_family_id='manual',board_id='manual',p_star=7)
   truth[sid]={'actions':REFERENCE}
   responses.append(dict(response({'actions':seq}),source='mock',run_id='offline-fixture',model_id='MOCK_FIXTURE',sample_id=sid,repeat=0))
  with tempfile.TemporaryDirectory() as d,patch.object(analysis,'ROOT',Path(d)),patch.object(analysis,'load_task',return_value=(pub,ix,truth)),patch.object(analysis,'load_responses',return_value=responses):
   (Path(d)/'data/public').mkdir(parents=True);(Path(d)/'data/public/E0.jsonl').touch()
   analysis.analyze('mock','E0')
   dest=Path(d)/'reports/mock/E0';metrics=json.loads((dest/'metrics.json').read_text())
   self.assertEqual(metrics['outcomes'],dict.fromkeys(OUTCOMES,1))
   self.assertEqual(metrics['deadlock_types']['wall'],1)
   self.assertIn('dead_type',(dest/'per-item.csv').read_text())
   self.assertIn('no_output',(dest/'e0-outcomes.svg').read_text())
   self.assertNotIn('format_failure',(dest/'report.md').read_text())
 def test_final_outcome_csv_keeps_subtypes_and_oracle_limit_note(self):
  # analysis.e0_outcomes writes the wide table; the manual long table must not overwrite it.
  from runtime import analysis
  import csv
  sequences=[REFERENCE,'DRRRRU','URRRRRDL']
  pub=[];ix={};truth={};responses=[]
  for j,seq in enumerate(sequences):
   sid='fixture-'+str(j);pub.append(dict(sample_id=sid,base_case_id=sid,condition={'name':'text'},images=[],prompt='Explicit offline fixture'))
   ix[sid]=dict(rows=ROWS,n=8,k=2,cap=63,wall_family_id='manual',board_id=sid,p_star=7)
   truth[sid]={'actions':REFERENCE}
   responses.append(dict(response({'actions':seq}),source='mock',run_id='offline-fixture',model_id='MOCK_FIXTURE',sample_id=sid,repeat=0))
  with tempfile.TemporaryDirectory() as d,patch.object(analysis,'ROOT',Path(d)),patch.object(analysis,'load_task',return_value=(pub,ix,truth)),patch.object(analysis,'load_responses',return_value=responses):
   (Path(d)/'data/public').mkdir(parents=True);(Path(d)/'data/public/E0.jsonl').touch()
   analysis.analyze('mock','E0')
   dest=Path(d)/'reports/mock/E0'
   with (dest/'e0_outcomes.csv').open(encoding='utf-8-sig') as f:wide=list(csv.DictReader(f))
   with (dest/'e0_outcomes_long.csv').open(encoding='utf-8-sig') as f:long=list(csv.DictReader(f))
  # E0/score.py: model, condition, the five outcome rates, deadlock_types = Counter of observed subtypes.
  self.assertEqual(list(wide[0])[:8],['model','condition','success','deadlock','unfinished','no_push','no_output','deadlock_types'])
  text=next(r for r in wide if r['condition']=='text')
  self.assertEqual(text['model'],'MOCK_FIXTURE')
  for outcome,rate in dict(success=1/3,deadlock=1/3,unfinished=1/3,no_push=0,no_output=0).items():self.assertAlmostEqual(float(text[outcome]),rate)
  self.assertEqual(json.loads(text['deadlock_types']),{'wall':1})
  self.assertEqual((text['total'],text['success_count'],text['deadlock_count'],text['oracle_limit_unfinished_count']),('3','1','1','0'))
  self.assertNotIn('outcome',wide[0])
  deadlock=next(r for r in long if r['condition']=='text' and r['outcome']=='deadlock')
  self.assertEqual((deadlock['count'],deadlock['report_source']),('1','mock'))
 def test_oracle_limit_is_unfinished_in_full_analysis(self):
  # E0/score.py: SolverLimit -> still solvable; the reports keep five bins and a separate note.
  from runtime import analysis
  pub=[dict(sample_id='fixture-0',base_case_id='fixture-0',condition={'name':'text'},images=[],prompt='Explicit offline fixture')]
  ix={'fixture-0':dict(rows=ROWS,n=8,k=2,cap=63,wall_family_id='manual',board_id='manual',p_star=7)};truth={'fixture-0':{'actions':REFERENCE}}
  responses=[dict(response({'actions':'URRRRRDL'}),source='mock',run_id='offline-fixture',model_id='MOCK_FIXTURE',sample_id='fixture-0',repeat=0)]
  with tempfile.TemporaryDirectory() as d,patch.object(analysis,'ROOT',Path(d)),patch.object(analysis,'load_task',return_value=(pub,ix,truth)),patch.object(analysis,'load_responses',return_value=responses),patch.object(Level,'solve',side_effect=SolverLimit('fixture')):
   (Path(d)/'data/public').mkdir(parents=True);(Path(d)/'data/public/E0.jsonl').touch()
   analysis.analyze('mock','E0')
   dest=Path(d)/'reports/mock/E0';metrics=json.loads((dest/'metrics.json').read_text())
   self.assertEqual(metrics['outcomes'],dict(dict.fromkeys(OUTCOMES,0),unfinished=1))
   self.assertEqual(metrics['oracle_limit_unfinished_count'],1)
   self.assertNotIn('unresolved_oracle_count',metrics)
   self.assertIn('ORACLE_LIMIT_ASSUMED_SOLVABLE',(dest/'per-item.csv').read_text())
   self.assertIn('计入 unfinished：1',(dest/'report.md').read_text())
   self.assertNotIn('#bbb',(dest/'e0-outcomes.svg').read_text())
   self.assertNotIn('UNRESOLVED',(dest/'e0_outcomes_long.csv').read_text()+(dest/'examples/index.html').read_text())
 def test_no_sixth_outcome_bin(self):
  from runtime.analysis import e0_outcomes
  with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'UNKNOWN_E0_OUTCOME'):
   e0_outcomes([dict(condition='text',outcome=None,dead_at=None,dead_type=None,first_deadlock_step_known=False)],Path(d))
 def test_zero_deadlocks_keeps_csv_schema(self):
  from runtime.analysis import e0_outcomes
  with tempfile.TemporaryDirectory() as d:
   r=e0_outcomes([],Path(d))
   self.assertEqual(r['outcomes'],dict.fromkeys(OUTCOMES,0))
   self.assertIn('dead_type',(Path(d)/'e0_deadlocks.csv').read_text())
   self.assertIn('no_output',(Path(d)/'e0_outcomes.csv').read_text())
 def test_five_bins_and_deadlock_distributions(self):
  from runtime.analysis import e0_outcomes
  rows=[dict(condition='image',outcome=o,dead_at=6 if o=='deadlock' else None,dead_type='wall' if o=='deadlock' else None,first_deadlock_step_known=True) for o in OUTCOMES]
  # E0/score.py: a solver limit counts as still solvable -> unfinished; only the note counts it.
  rows.append(dict(condition='text',outcome='unfinished',outcome_status='ORACLE_LIMIT_ASSUMED_SOLVABLE',dead_at=None,dead_type=None,first_deadlock_step_known=False))
  with tempfile.TemporaryDirectory() as d:
   result=e0_outcomes(rows,Path(d))
   self.assertEqual(result['outcomes'],dict(dict.fromkeys(OUTCOMES,1),unfinished=2))
   self.assertEqual(result['oracle_limit_unfinished_count'],1)
   self.assertEqual(result['outcomes_by_condition']['text']['oracle_limit_unfinished_count'],1)
   self.assertNotIn('unresolved_oracle_count',result)
   self.assertEqual(result['deadlock_types'],{'corner':0,'wall':1,'freeze':0,'deep':0})
   self.assertEqual(result['deadlock_steps'],[dict(step=6,count=1,known_first_count=1)])
   self.assertEqual(set(result['outcomes_by_condition']['image']['counts']),set(OUTCOMES))
   self.assertEqual(result['outcomes_by_condition']['image']['deadlock_types']['wall'],1)
   self.assertTrue((Path(d)/'e0_outcomes.csv').exists());self.assertTrue((Path(d)/'e0_deadlocks.csv').exists())

if __name__=='__main__':unittest.main()
