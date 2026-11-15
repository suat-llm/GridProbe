#!/usr/bin/env python3
"""Official E0--E4 entry; E1/E2 share E12 input and output."""
import argparse,json
from runtime.common import ROOT,TASKS,write_json
def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['build','verify','mock','analyze','freeze','status','gallery','analyze-models']);p.add_argument('--tasks');p.add_argument('--task');p.add_argument('--source',choices=['mock','real'],default='mock');p.add_argument('--run-id');p.add_argument('--run-directory');a=p.parse_args()
 from runtime import workflow as w
 tasks=a.tasks.split(',') if a.tasks else [a.task] if a.task else list(TASKS)
 for task in tasks:w.check_task(task)
 if a.command=='build':
  from runtime.dataset import build
  result=build(tasks);w.manifests()
 elif a.command=='verify':
  from runtime.dataset import verify
  result=verify(tasks);write_json(ROOT/'reports/offline/data-verification.json',result)
  if not all(x['passed'] for x in result.values()):raise ValueError('DATA_VERIFICATION_FAILED')
 elif a.command=='mock':result={t:w.mock(t) for t in tasks}
 elif a.command=='analyze':
  from runtime.analysis import analyze
  result={}
  for task in tasks:result.update(analyze(a.source,task,a.run_id,a.run_directory))
 elif a.command=='analyze-models':
  from runtime.model_aggregation import aggregate_saved_reports
  result={t:aggregate_saved_reports(ROOT,t) for t in tasks}
 elif a.command=='gallery':
  from runtime.analysis import gallery
  gallery();result={'path':'review/gallery.html'}
 elif a.command=='freeze':result=w.freeze()
 else:result=w.status(run_directory=a.run_directory,write=True)
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
