#!/bin/bash
# exp2 data: 20,000 train + 1,000 val pure-text E3-style rule items (make_rule_data.py), 16 CPU shards, max 12 boards per wall layout (nice), then finalize + CHECKS.
R=/path/to/gridprobe-workdir; source $R/ft-v11/ft_env.sh; cd $R/code-v11
D=$R/ft-v11/exp2/data; mkdir -p $D/logs; G=$R/ft-v11/exp2/gen/make_rule_data.py
for s in $(seq 0 15); do
  nice -n 10 $VLLM_PY -B $G --out $D --n_train 20000 --n_val 1000 --shard $s --nshards 16 --max_per_layout 12 > $D/logs/shard$s.log 2>&1 &
done
wait
$VLLM_PY -B $G --out $D --n_train 20000 --n_val 1000 --max_per_layout 12 --finalize > $D/logs/finalize.log 2>&1; echo "finalize rc=$?" >> $D/logs/finalize.log
touch $D/GEN_DONE
