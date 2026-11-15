#!/usr/bin/env bash
# One vLLM validation job: preflight (1 question), then the 4 smoke-question runs. Usage: vjob.sh <gpus> <model>
# Exit 10 = engine never started (nothing dispatched; safe to retry later), 20 = a smoke run failed, 0 = done.
set -uo pipefail
source /path/to/gridprobe-workdir/env.sh
R=$SOKO_ROOT; gpus=$1; m=$2; slug=$(echo "$m" | sed 's|/|--|; s|:|@|')
export SOKO_CFG=$R/vllm-config SOKO_PREFLIGHT=preflight-vllm HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p $R/logs/vjob
cd $R && setup/preflight.sh "$gpus" "$m" > logs/vjob/$slug.preflight.log 2>&1
grep -q '^{"model"' logs/vjob/$slug.preflight.log || exit 10
cd $R && setup/vsmoke.sh "gpu$(echo $gpus | tr , _)" "$gpus=$m" > logs/vjob/$slug.vsmoke.log 2>&1
grep -q 'exit=[1-9]' logs/vjob/$slug.vsmoke.log && exit 20
exit 0
