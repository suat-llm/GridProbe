#!/usr/bin/env bash
# vLLM validation on the smoke questions (active formal input freeze). Usage: vsmoke.sh <lock-name> <gpus>=<model> ...   P0 smoke: each model × E12,E3,E4,E0 on its 5-item sample list.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; CFG=$R/vllm-config; export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; lock=$1; shift
for entry in "$@"; do
  gpus=${entry%%=*}; m=${entry#*=}
  case ",$gpus," in *,2,*) echo "REFUSING GPU 2 for $m"; continue;; esac
  slug=$(echo "$m" | sed 's|/|--|; s|:|@|')
  if [ ! -f "$CFG/models/$slug.json" ]; then py=$R/envs/tf457/bin/python; role=vlm   # legacy native Thinking config
  else py=$(python3 -c "import json;print(json.load(open('$CFG/models/$slug.json'))['env_python'])"); role=$(python3 -c "import json;print(json.load(open('$CFG/models/$slug.json'))['model_role'])"); fi
  list=vlm; [ "$role" = pure_text ] && list=text
  for task in E12 E3 E4 E0; do
    run_id="vsmoke-$(echo $slug | tr '@' '_')-$task"
    echo "== $(date +%T) START $m $task on GPUs $gpus run=$run_id"
    (cd $R/code && CUDA_VISIBLE_DEVICES=$gpus $py -B run_model.py --exp $task --model "$m" --mode real --sample-list configs/smoke/$task-$list.json \
       --run-id "$run_id" --output-root runs/vllm-smoke --config-root $CFG --worker-lock "$lock") \
       > $R/logs/vsmoke/$run_id.log 2>&1
    status=$?
    echo "== $(date +%T) END $m $task exit=$status $(grep -o '"status": "[A-Z_]*"' $R/logs/vsmoke/$run_id.log | tail -1) $(grep -o '"new_generations": [0-9]*' $R/logs/vsmoke/$run_id.log | tail -1)"
    [ $status -ne 0 ] && tail -n 3 $R/logs/vsmoke/$run_id.log
  done
done
echo "== $(date +%T) STREAM $lock DONE"
