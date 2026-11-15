"""Immutable terminal records; coverage denominators come from expected inputs."""
import json,os,hashlib,tempfile
from pathlib import Path
from .common import read_json,write_json,write_jsonl,now
KEY=('run_id','model_id','sample_id','repeat')
def key(r):return tuple(r[k] for k in KEY)
def filename(r):return hashlib.sha256(json.dumps(key(r),separators=(',',':')).encode()).hexdigest()+'.json'
def coverage(expected,responses,scores=None):
 expected=list(expected)
 if len(set(expected))!=len(expected):raise ValueError('DUPLICATE_EXPECTED')
 seen=set();ids=set();contexts=set()
 for r in responses:
  if r.get('response_status','COMPLETED') not in ('COMPLETED','TRUNCATED','REFUSAL'):raise ValueError('NONTERMINAL_RESPONSE')
  if r['sample_id'] not in expected:raise ValueError('UNKNOWN_SAMPLE_ID:'+r['sample_id'])
  k=key(r)
  if k in seen:raise ValueError('DUPLICATE_RESPONSE:'+r['sample_id'])
  seen.add(k);ids.add(r['sample_id']);contexts.add((r['run_id'],r['model_id'],r['repeat']))
 if len(contexts)>1:raise ValueError('MIXED_RUN_MODEL_REPEAT')
 n=len(ids);total=len(expected);obs=sum(scores.get(x,0) for x in ids)/n if n and scores is not None else None
 return dict(expected_count=total,observed_count=n,missing_count=total-n,coverage=n/total if total else 0,observed_accuracy=obs,formal_accuracy=obs if n==total and total else None,status='COMPLETE' if total and n==total else 'NOT_RUN' if n==0 else 'RUNNING',missing_sample_ids=sorted(set(expected)-ids))
def save_response(directory,expected,r):
 coverage(expected,[r]);raw=Path(directory)/'raw';raw.mkdir(parents=True,exist_ok=True);p=raw/filename(r)
 b=(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode();fd,tmp=tempfile.mkstemp(prefix='.response-',dir=raw)
 try:
  with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
  try:os.link(tmp,p)
  except FileExistsError:raise ValueError('DUPLICATE_RESPONSE:'+r['sample_id'])
 finally:os.unlink(tmp)
 return p
def load_responses(directory,source):
 out=[]
 for p in sorted((Path(directory)/'raw').glob('*.json')):
  r=read_json(p)
  if r.get('source')!=source:raise ValueError('SOURCE_MISMATCH:'+str(p))
  out.append(r)
 return out
def event(directory,kind,**fields):
 p=Path(directory)/'events.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
 record=dict(fields);record.setdefault('time',now());record['event']=kind
 with p.open('a') as f:f.write(json.dumps(record,ensure_ascii=False,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
def reconcile(directory,expected,source):
 r=load_responses(directory,source);c=coverage(expected,r);write_jsonl(Path(directory)/'responses.jsonl',r);write_json(Path(directory)/'coverage.json',c);return c
