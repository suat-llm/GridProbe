"""Download pinned model snapshots from the HF mirror into $SOKO_ROOT/models/<org>--<name>/<sha>/ (data disk only)."""
import json, os, sys, time
from huggingface_hub import HfApi, snapshot_download
root = os.path.join(os.environ['SOKO_ROOT'], 'models'); api = HfApi()
record_path = os.path.join(root, 'downloads.json')
record = json.load(open(record_path)) if os.path.exists(record_path) else {}
for repo in sys.argv[1:]:
    info = api.model_info(repo, files_metadata=True); sha = info.sha
    dest = os.path.join(root, repo.replace('/', '--'), sha)
    t = time.time(); print('START', repo, sha, flush=True)
    for attempt in range(5):
        try:
            snapshot_download(repo, revision=sha, local_dir=dest, max_workers=8, ignore_patterns=['*.mp4', '*.gif', '*.jpg', '*.png', 'examples/*'])
            break
        except Exception as e:
            print('RETRY', repo, attempt, repr(e)[:200], flush=True); time.sleep(30)
    else:
        print('FAILED', repo, flush=True); continue
    lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    record[repo] = dict(sha=sha, path=dest, lfs_sha256=lfs, finished=time.strftime('%Y-%m-%dT%H:%M:%S'), seconds=round(time.time() - t))
    json.dump(record, open(record_path, 'w'), indent=1)
    print('DONE', repo, sha, round(time.time() - t), 's', flush=True)
