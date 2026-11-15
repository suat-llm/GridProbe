#!/usr/bin/env bash
# Add google/gemma-4-E4B-it (smaller Gemma-4, ~4B effective): verified HF + vLLM configs, HF smoke, vLLM smoke, report.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; M=google/gemma-4-E4B-it; REV=ee0ef6023621cff504d758262d4e04895a5af4a2; PATH_M=$R/models/google--gemma-4-E4B-it/$REV; SLUG=google--gemma-4-E4B-it
until python3 -c "import json,sys;sys.exit(0 if '$M' in json.load(open('$R/models/downloads.json')) else 1)" 2>/dev/null; do sleep 30; done
echo "== $(date +%T) downloaded"
for cfg in smoke-config vllm-config; do python3 - $R/$cfg/run-scope.json "$M" <<'PY'
import json, sys
p, m = sys.argv[1:]; s = json.load(open(p))
if m not in s['allowed_models']: s['allowed_models'].append(m)
json.dump(s, open(p, 'w'), ensure_ascii=False, indent=1)
PY
done
COMMON="--model-id $M --hf-repo $M --revision $REV --path $PATH_M --role vlm --decode-kind instruct --family-id gemma-4 --verify-weights"
CUDA_VISIBLE_DEVICES= $R/envs/tf5/bin/python -B $R/code/scripts/build_model_config.py --config-root $R/smoke-config --backend transformers_vlm --gpus 1 --env-python $R/envs/tf5/bin/python $COMMON | tail -1 | cut -c1-200
CUDA_VISIBLE_DEVICES= $R/envs/vllm/bin/python -B $R/code/scripts/build_model_config.py --config-root $R/vllm-config --backend vllm --max-model-len 8192 --env-python $R/envs/vllm/bin/python $COMMON | tail -1 | cut -c1-200
gpu=""
while [ -z "$gpu" ]; do  # first allowed GPU free (<1.5 GB) on two consecutive checks
  for g in 7 6 5 4 3 1 0; do
    u1=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); sleep 30; u2=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$u1" -lt 1500 ] && [ "$u2" -lt 1500 ] && { gpu=$g; break; }
  done
done
echo "== $(date +%T) using GPU $gpu"
cd $R/code
for task in E12 E3 E4 E0; do
  CUDA_VISIBLE_DEVICES=$gpu $R/envs/tf5/bin/python -B run_model.py --exp $task --model $M --mode real --sample-list configs/smoke/$task-vlm.json --run-id smoke-$SLUG-$task \
    --output-root runs/smoke --config-root $R/smoke-config --worker-lock gpu$gpu > $R/logs/smoke/smoke-$SLUG-$task.log 2>&1
  echo "== $(date +%T) HF $task exit=$? $(grep -o '"new_generations": [0-9]*' $R/logs/smoke/smoke-$SLUG-$task.log | tail -1)"
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for task in E12 E3 E4 E0; do
  sleep 20
  CUDA_VISIBLE_DEVICES=$gpu $R/envs/vllm/bin/python -B run_model.py --exp $task --model $M --mode real --sample-list configs/smoke/$task-vlm.json --run-id vsmoke-$SLUG-$task \
    --output-root runs/vllm-smoke --config-root $R/vllm-config --worker-lock gpu$gpu > $R/logs/vsmoke/vsmoke-$SLUG-$task.log 2>&1
  echo "== $(date +%T) vLLM $task exit=$? $(grep -o '"new_generations": [0-9]*' $R/logs/vsmoke/vsmoke-$SLUG-$task.log | tail -1)"
done
until [ -f $R/logs/vvalidate.DONE ]; do sleep 60; done
$R/envs/tf457/bin/python -B scripts/vllm_validation_report.py runs/smoke runs/vllm-smoke --probes reports/vllm/throughput --out reports/vllm | tail -1
echo "== $(date +%T) GEMMA_E4B_DONE" > $R/logs/gemma-e4b.DONE
