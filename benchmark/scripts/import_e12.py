#!/usr/bin/env python3
"""Import an already verified local snapshot. Never contact or launch a model."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.release import preserved_source_file
from runtime.common import ROOT,now,read_json,read_jsonl,sha,write_json,write_bytes,relative_file

def import_snapshot(source):
 # Retired 2026-10-18 by user decision (manifests/legacy-e12-retired.json): legacy E12 responses come from
 # superseded code and must not re-enter the benchmark; E12 is re-run under the current freeze instead.
 raise ValueError('LEGACY_E12_RETIRED: see manifests/legacy-e12-retired.json')
 source=Path(source).resolve()
 sync=read_json(source/'manifests/sync-latest.json')
 if sync.get('status')!='PASS' or not sync.get('raw_sets_equal'):raise ValueError('VERIFIED_SYNC_REQUIRED')
 snapshot=read_json(sync['snapshot_manifest'])
 provenance=read_json(ROOT/'manifests/migration-source.json')
 for name,h in provenance['files'].items():
  if sha(source/name)!=h:raise ValueError('SOURCE_QUESTION_CHANGED:'+name)
  preserved_source_file(name,h)
 formal='runs/formal/qwen-thinking-e12-formal-v1'
 selected={n:h for n,h in snapshot['files'].items() if n.startswith(formal+'/') or n.startswith('runs/compat/qwen-thinking-e12/')}
 blobs={n:relative_file(source,n).read_bytes() for n in selected}
 import hashlib
 if any(hashlib.sha256(blobs[n]).hexdigest()!=h for n,h in selected.items()):raise ValueError('SOURCE_SNAPSHOT_CHANGED')
 ids=sorted(json.loads(b)['sample_id'] for n,b in blobs.items() if n.startswith(formal+'/raw/'))
 if ids!=snapshot['formal_raw_sample_ids'] or len(ids)!=len(set(ids)):raise ValueError('FORMAL_ID_MISMATCH')
 expected={q['sample_id'] for q in read_jsonl(ROOT/'data/public/E12.jsonl')}
 if not set(ids)<=expected:raise ValueError('OUT_OF_SCOPE_RESPONSE')
 existing={read_json(p)['sample_id'] for p in (ROOT/formal/'raw').glob('*.json')}
 if not existing<=set(ids):raise ValueError('OLDER_SNAPSHOT_WOULD_DROP_RESPONSES')
 for name,data in blobs.items():write_bytes(relative_file(ROOT,name),data,immutable='/raw/' in name)
 raw_count=0
 for name,h in selected.items():
  if '/raw/' in name:
   if sha(ROOT/name)!=h:raise ValueError('IMPORTED_RAW_HASH_MISMATCH')
   raw_count+=1
 remote=read_json(source/'status/remote-status.json')
 result=dict(status='PASS',imported_at=now(),snapshot_time=snapshot['time'],source_root=str(source),formal_saved=len(ids),raw_hashes_verified=raw_count,formal_id_sets_equal=True,remote_state=remote.get('state'),remote_observed_at=remote.get('time'),new_model_calls=0,files=selected)
 write_json(ROOT/'manifests/e12-import-latest.json',result)
 history=ROOT/'manifests/e12-import-history'/snapshot['time'].replace(':','-')
 write_json(history/'snapshot.json',snapshot,immutable=True)
 write_json(history/'import.json',result)
 from runtime.workflow import status
 status(write=True)
 return {k:v for k,v in result.items() if k!='files'}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);a=p.parse_args()
 print(json.dumps(import_snapshot(a.source),ensure_ascii=False,indent=2))
