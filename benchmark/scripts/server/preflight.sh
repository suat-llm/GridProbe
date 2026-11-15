#!/usr/bin/env bash
# Usage: preflight.sh <gpus> <model>...  — one E12 question per model, sequentially on the given GPUs.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; CFG=${SOKO_CFG:-$R/smoke-config}; gpus=$1; shift
case ",$gpus," in *,2,*) echo "REFUSING GPU 2"; exit 1;; esac
VLM_SID=$(python3 -c "import json;print(json.load(open('$R/code/configs/smoke/E12-vlm.json'))['items'][0]['sample_id'])")
TXT_SID=$(python3 -c "import json;print(json.load(open('$R/code/configs/smoke/E12-text.json'))['items'][0]['sample_id'])")
for m in "$@"; do
  slug=$(echo "$m" | sed 's|/|--|; s|:|@|')
  if [ ! -f "$CFG/models/$slug.json" ]; then py=$R/envs/tf457/bin/python; role=vlm   # legacy native Thinking config
  else py=$(python3 -c "import json;print(json.load(open('$CFG/models/$slug.json'))['env_python'])"); role=$(python3 -c "import json;print(json.load(open('$CFG/models/$slug.json'))['model_role'])"); fi
  sid=$VLM_SID; [ "$role" = pure_text ] && sid=$TXT_SID
  echo "== $(date +%T) $m on GPUs $gpus ($py)"
  (cd $R/code && CUDA_VISIBLE_DEVICES=$gpus $py -B scripts/preflight_backend.py --config-root $CFG --model "$m" --task E12 --sample-id "$sid" --out $R/${SOKO_PREFLIGHT:-preflight}/$slug) 2>&1 | grep -v -E "^\s*$|it/s\]|s/it\]"
done
echo "== $(date +%T) GROUP END"
