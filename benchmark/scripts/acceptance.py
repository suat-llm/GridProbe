#!/usr/bin/env python3
"""Offline HTML v0.6 acceptance; preserves old inputs and saved real outputs."""
import importlib.util,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.common import ROOT,TASKS,EXPECTED,read_json,read_jsonl,write_json,sha,now
from runtime import workflow as w
from runtime.schemas import score,actions,position,E0_OUTCOMES,E0_VERSION
from runtime.e4_manual import VERSION as E4_MANUAL_VERSION
from runtime.release import preserved_source_file

def source_wall_rule():
 """sokobench 方案 soko_engine wall rule: only '#' blocks (Level.step, step_type wall/box_wall).
 An open board edge tells it apart from the old integrated rule, which blocked every non-floor cell."""
 from soko_engine import Level,step_type
 edge=Level(['@__','_$.','___']);box=Level(['$@_'])
 return (edge.step(edge.player,edge.boxes,'U')[0]==(0,1) and step_type(edge,edge.player,edge.boxes,'U')=='walk'
         and step_type(box,box.player,box.boxes,'L')=='push')

def main():
 started=now();out=ROOT/'reports/offline';w.manifests()
 provenance=read_json(ROOT/'manifests/migration-source.json');source=Path(provenance['source_root'])
 for n,h in provenance['files'].items():
  if sha(source/n)!=h:raise ValueError('ORIGINAL_SOURCE_INPUT_CHANGED:'+n)
  preserved_source_file(n,h)
 # Legacy E12 responses (superseded code) were retired by the user on 2026-10-18; they must stay out of the active tree.
 retired=read_json(ROOT/'manifests/legacy-e12-retired.json')
 if retired.get('status')!='RETIRED' or any((ROOT/n).exists() for n in retired['files']):raise ValueError('RETIRED_LEGACY_E12_PRESENT')
 data=read_json(out/'data-verification.json')
 if set(data)!=set(TASKS) or not all(x['passed'] for x in data.values()):raise ValueError('CORE_DATA_FAILED')
 render=read_json(out/'render-groundtruth-verification.json')
 if render['status']!='PASS' or render['total']!=3600:raise ValueError('RENDER_PIXELS_METADATA_REQUIRED')
 with (out/'tests.log').open('w') as log:
  tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.discover(str(ROOT/'tests')))
 if not tests.wasSuccessful():raise ValueError('TESTS_FAILED')
 old_spec=importlib.util.spec_from_file_location('runtime._original_scoring',source/'runtime/schemas.py')
 old=importlib.util.module_from_spec(old_spec);old_spec.loader.exec_module(old)
 # Answer decoding follows the sokobench 方案 scorers (clean_actions / as_pos), not the old strict parser.
 if [actions(x) for x in ('URDL','u, r','u-d',' L ','move R','',5)]!=['URDL','UR','UD','L',None,None,None]:raise ValueError('ACTION_PARSER_NOT_SOURCE_COMPATIBLE')
 if [position(x) for x in ([3,2],'(3, 2)',{'row':3,'col':2},[3.9,2],[0,2],[3])]!=[(3,2)]*4+[(0,2),None]:raise ValueError('POSITION_PARSER_NOT_SOURCE_COMPATIBLE')
 def versionless(value):return {k:({kk:vv for kk,vv in v.items() if kk not in ('score_version','diagnostic_policy')} if k in ('e4_manual','e4_observed_prefix') and isinstance(v,dict) else v) for k,v in value.items()}
 if E0_OUTCOMES!=('success','deadlock','unfinished','no_push','no_output'):raise ValueError('E0_OUTCOME_CONTRACT')
 if not source_wall_rule():raise ValueError('ENGINE_WALL_RULE_NOT_SOURCE')
 parity={};exported={}
 for task in TASKS:
  pub,ix,truth=w.load(task)
  responses={read_json(p)['sample_id']:read_json(p) for p in (ROOT/'runs/mock'/task/'raw').glob('*.json')}
  if set(responses)!={q['sample_id'] for q in pub}:raise ValueError('MOCK_SET:'+task)
  for q in pub:
   sid=q['sample_id'];r=responses[sid]
   if json.loads(r['final'])!=truth[sid]:raise ValueError('MOCK_TRUTH_CHANGED:'+sid)
   if task in ('E12','E3') and score(task,truth[sid],ix[sid],r)!=old.score(task,truth[sid],ix[sid],r):raise ValueError('SAVED_TASK_SCORING_CHANGED:'+sid)
   if task=='E4':
    new=versionless(score(task,truth[sid],ix[sid],r));prior=versionless(old.score(task,truth[sid],ix[sid],r))
    if any(new[k]!=v for k,v in prior.items()):raise ValueError('VALID_E4_STRICT_PARITY:'+sid)
  parity[task]=len(pub);exported[task]=len(w.export_rows(task,pub))
  metric=read_json(ROOT/f'reports/mock/{task}/metrics.json')
  if metric['coverage']['status']!='COMPLETE' or metric['coverage']['observed_count']!=EXPECTED[task]:raise ValueError('CURRENT_MOCK_ANALYSIS_REQUIRED:'+task)
 e0=read_json(ROOT/'reports/mock/E0/metrics.json')
 if e0.get('scoring_version')!=E0_VERSION or e0['outcomes']['success']!=1125 or e0['oracle_limit_unfinished_count']!=0:raise ValueError('E0_MOCK_OUTCOMES')
 for name in ('code-build-004.json','input-freeze.json'):
  frozen=read_json(source/'manifests'/name)
  for n,h in frozen['files'].items():
   if sha(source/n)!=h:raise ValueError('ORIGINAL_FROZEN_FILE_CHANGED:'+n)
 stop=read_json(out/'html-audit-stop-check.json')
 if stop.get('runtime_enabled') is not False or not stop.get('stop_exists'):raise ValueError('STOP_REQUIRED')
 result=dict(status='PASS',scope_id='sokostate-e0-e4-v1',revision='html-v06-001',started_at=started,finished_at=now(),formal_unique_inputs=sum(EXPECTED.values()),tasks=data,tests=dict(run=tests.testsRun,failures=len(tests.failures),errors=len(tests.errors)),truth_fixture_cases=parity,unchanged_existing_task_score_cases={k:parity[k] for k in ('E12','E3')},parser_correction='方案 soko_eval.parse_answer: last parseable {...} in the final answer (a valid object nested in an invalid outer one counts), truncation does not fail a parsed answer; deviations: unclosed <think> has no final answer, a } inside a JSON string still parses; tested separately',E0_scoring_version=E0_VERSION,E4_manual_scoring_version=E4_MANUAL_VERSION,public_exports=exported,preserved_original_inputs=len(provenance['files']),legacy_e12_retired=retired['raw_responses'],rendered_images=render['total'],model_calls=0,runtime_enabled=False,input_inventory=w.input_inventory())
 write_json(out/'scope-acceptance.json',result);f=w.freeze();w.status(write=True)
 print(json.dumps(dict(status='PASS',tests=tests.testsRun,input_counts=EXPECTED,legacy_e12_retired=result['legacy_e12_retired'],freeze=f,model_calls=0,runtime_enabled=False),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
