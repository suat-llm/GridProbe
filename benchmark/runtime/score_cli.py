"""Legacy directory entry points now use the unified strict task scorer."""
def main(task):
 import argparse,json
 from .analysis import analyze
 from .workflow import mock
 p=argparse.ArgumentParser();p.add_argument('--source',choices=['mock','real'],default='real');p.add_argument('--run-id');p.add_argument('--selftest',action='store_true');a=p.parse_args()
 if a.selftest:mock(task)
 print(json.dumps(analyze('mock' if a.selftest else a.source,task,a.run_id),ensure_ascii=False,indent=2))
