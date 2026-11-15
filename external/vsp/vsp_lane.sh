#!/bin/bash
# usage: vsp_lane.sh GPUS "tag:shard:model_path" ...   runs the listed shards one after another on GPUS (TP2), nshards=3.
# Each shard resumes (skips items already written). GPUs are freed when the lane ends (no holder processes).
R=/path/to/gridprobe-workdir; V=$R/vsp-v11; G=$1; shift
source $R/env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G
for spec in "$@"; do
  IFS=: read -r tag shard mp <<< "$spec"
  for try in 1 2; do
    echo "$(date -u '+%F %T UTC') lane $G start $tag s$shard try $try ($mp)"
    $R/envs/vllm/bin/python -I $V/adapter/vsp_run.py --model-path $mp --tag $tag --out $V/runs/$tag --shard $shard --nshards 3 --tp 2 \
      >> $V/logs/run-$tag-s$shard.log 2>&1
    rc=$?; echo "$(date -u '+%F %T UTC') lane $G end $tag s$shard rc=$rc"; [ $rc = 0 ] && break
  done
done
echo "$(date -u '+%F %T UTC') lane $G finished"
