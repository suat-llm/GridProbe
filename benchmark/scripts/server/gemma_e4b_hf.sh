#!/usr/bin/env bash
# Redo the HF smoke baseline for google/gemma-4-E4B-it: its audio tower has no SDPA in transformers 5, so the
# audio sub-model alone uses eager attention (unused for image+text inputs); text and vision stay on SDPA.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; M=google/gemma-4-E4B-it; REV=ee0ef6023621cff504d758262d4e04895a5af4a2; SLUG=google--gemma-4-E4B-it
cd $R/code
mkdir -p runs/smoke/_failed-attempt-gemma-e4b-sdpa
for t in E0 E12 E3 E4; do [ -d runs/smoke/smoke-$SLUG-$t ] && mv runs/smoke/smoke-$SLUG-$t runs/smoke/_failed-attempt-gemma-e4b-sdpa/; done
CUDA_VISIBLE_DEVICES= $R/envs/tf5/bin/python -B scripts/build_model_config.py --config-root $R/smoke-config --backend transformers_vlm --gpus 1 \
  --env-python $R/envs/tf5/bin/python --model-id $M --hf-repo $M --revision $REV --path $R/models/$SLUG/$REV --role vlm --decode-kind instruct \
  --family-id gemma-4 --verify-weights --attn-implementation '{"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}' | tail -1 | cut -c1-200
gpu=""
while [ -z "$gpu" ]; do
  for g in 7 6 5 4 3 1 0; do
    u1=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); sleep 20; u2=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$u1" -lt 1500 ] && [ "$u2" -lt 1500 ] && { gpu=$g; break; }
  done
done
echo "== $(date +%T) using GPU $gpu"
for task in E12 E3 E4 E0; do
  CUDA_VISIBLE_DEVICES=$gpu $R/envs/tf5/bin/python -B run_model.py --exp $task --model $M --mode real --sample-list configs/smoke/$task-vlm.json --run-id smoke-$SLUG-$task \
    --output-root runs/smoke --config-root $R/smoke-config --worker-lock gpu$gpu > $R/logs/smoke/smoke-$SLUG-$task.log 2>&1
  status=$?
  echo "== $(date +%T) HF $task exit=$status $(grep -o '"new_generations": [0-9]*' $R/logs/smoke/smoke-$SLUG-$task.log | tail -1)"
  [ $status -ne 0 ] && tail -n 3 $R/logs/smoke/smoke-$SLUG-$task.log
done
$R/envs/tf457/bin/python -B scripts/vllm_validation_report.py runs/smoke runs/vllm-smoke --probes reports/vllm/throughput --out reports/vllm | tail -1
echo "== $(date +%T) GEMMA_E4B_HF_DONE"
