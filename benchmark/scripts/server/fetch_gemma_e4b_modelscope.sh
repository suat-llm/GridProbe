#!/usr/bin/env bash
# Fetch gemma-4-E4B-it model.safetensors from ModelScope (hf-mirror was throttled to ~1 MB/s) and accept it only if its
# sha256 equals the Hugging Face LFS digest at revision ee0ef602...; then record the download like download_models.py.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; REV=ee0ef6023621cff504d758262d4e04895a5af4a2; D=$R/models/google--gemma-4-E4B-it/$REV
WANT=cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503
aria2c -x 8 -s 8 -k 64M --file-allocation=none --console-log-level=warn --summary-interval=60 -d $D -o model.safetensors.part \
  "https://www.modelscope.cn/models/google/gemma-4-E4B-it/resolve/master/model.safetensors" || { echo FETCH_FAILED; exit 1; }
GOT=$(sha256sum $D/model.safetensors.part | cut -d" " -f1)
[ "$GOT" = "$WANT" ] || { echo "SHA_MISMATCH $GOT"; exit 2; }
mv $D/model.safetensors.part $D/model.safetensors
python3 - <<PY
import json, os, time, urllib.request
R = '$R'; rec_path = R + '/models/downloads.json'; rec = json.load(open(rec_path))
info = json.load(urllib.request.urlopen(urllib.request.Request('https://hf-mirror.com/api/models/google/gemma-4-E4B-it/revision/$REV?blobs=true', headers={'User-Agent': 'curl/7.81.0'}), timeout=60))
rec['google/gemma-4-E4B-it'] = dict(sha='$REV', path='$D', lfs_sha256={s['rfilename']: s['lfs']['sha256'] for s in info['siblings'] if s.get('lfs')},
                                    finished=time.strftime('%Y-%m-%dT%H:%M:%S'), source='small files: hf-mirror; model.safetensors: ModelScope, sha256 checked against HF LFS digest')
json.dump(rec, open(rec_path, 'w'), indent=1); print('RECORDED')
PY
