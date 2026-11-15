#!/bin/bash
R=/path/to/gridprobe-workdir; source $R/ft-v11/ft_env.sh; cd $R/code-v11
D=$R/ft-v11/rl/data; mkdir -p $D/logs
for s in $(seq 0 23); do
  $VLLM_PY -B $R/ft-v11/rl/gen/make_e3_rl_data.py --out $D --shard $s --nshards 24 --exclude_hashes $R/ft-v11/gen/benchmark_layout_hashes.txt > $D/logs/shard$s.log 2>&1 &
done
wait
$VLLM_PY -B $R/ft-v11/rl/gen/make_e3_rl_data.py --out $D --finalize --exclude_hashes $R/ft-v11/gen/benchmark_layout_hashes.txt > $D/logs/finalize.log 2>&1
$VLLM_PY -B $R/ft-v11/rl/gen/check_e3_data.py $D > $D/logs/check.log 2>&1
touch $D/GEN_DONE
