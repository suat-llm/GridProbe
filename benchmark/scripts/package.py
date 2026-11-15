#!/usr/bin/env python3
"""Package only this E0--E4 release; never traverse the historical project."""
import json,sys,tarfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime.release import active_freeze
from runtime.common import ROOT,read_json,write_json,sha,now,TASKS

def main():
 if read_json(ROOT/'reports/offline/scope-acceptance.json')['status']!='PASS':raise ValueError('ACCEPTANCE_REQUIRED')
 if set(p.stem for p in (ROOT/'data/public').glob('*.jsonl'))!=set(TASKS):raise ValueError('EXTRA_TASK_DATA')
 for n,h in read_json(active_freeze())['files'].items():
  if sha(ROOT/n)!=h:raise ValueError('FROZEN_DATA_CHANGED:'+n)
 builds=sorted((ROOT/'manifests').glob('code-build-scope-*.json'))
 if not builds:raise ValueError('CODE_FREEZE_REQUIRED')
 for n,h in read_json(builds[-1])['files'].items():
  if sha(ROOT/n)!=h:raise ValueError('FROZEN_CODE_CHANGED:'+n)
 excluded={'deliverables','revisions','__pycache__','.git'}
 files=[p for p in ROOT.rglob('*') if p.is_file() and not p.is_symlink() and not set(p.relative_to(ROOT).parts)&excluded and not p.name.endswith('.tmp')]
 # Include only recorded immutable ancestry, never the duplicate draft or old mock reports.
 revision=read_json(ROOT/'manifests/html-data-revision.json')
 files+= [ROOT/n for n in revision['previous_files'].values()]
 files=sorted(set(files))
 inventory={str(p.relative_to(ROOT)):sha(p) for p in files}
 stamp=now().replace(':','-');dest=ROOT/'deliverables';dest.mkdir(exist_ok=True)
 manifest=dest/(stamp+'-checksums.json');write_json(manifest,dict(scope_id='sokostate-e0-e4-v1',created_at=now(),files=inventory))
 archive=dest/('sokostate-e0-e4-'+stamp+'.tar.gz')
 with tarfile.open(archive,'w:gz') as tf:
  for p in sorted(files):tf.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
  tf.add(manifest,arcname='package-file-checksums.json',recursive=False)
 with tarfile.open(archive,'r:gz') as tf:
  names=tf.getnames()
  if set(names)!=set(inventory)|{'package-file-checksums.json'} or len(names)!=len(set(names)):raise ValueError('PACKAGE_MEMBERS')
  for n,h in inventory.items():
   if hashlib.sha256(tf.extractfile(n).read()).hexdigest()!=h:raise ValueError('PACKAGE_HASH:'+n)
 result=dict(status='PASS',path=str(archive),sha256=sha(archive),verified_members=len(names),created_at=now(),benchmark_inputs=5085,kind='HTML_V06_OFFLINE_CORRECTION_WITH_PRESERVED_PARTIAL_E12_SNAPSHOT')
 write_json(dest/'latest-package.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
