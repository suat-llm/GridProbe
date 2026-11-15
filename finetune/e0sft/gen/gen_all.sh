#!/bin/bash
R=/path/to/gridprobe-workdir; cd $R/code-v11; D=/path/to/gridprobe-workdir/ft-v11/e0sft/data
for s in $(seq 0 47); do $R/envs/vllm/bin/python -B $R/ft-v11/e0sft/gen/make_e0sft_data.py --out $D --shard $s --nshards 48 --exclude_hashes $R/ft-v11/gen/benchmark_layout_hashes.txt > $D/logs/shard$s.log 2>&1 & done; wait
$R/envs/vllm/bin/python -B $R/ft-v11/e0sft/gen/make_e0sft_data.py --out $D --finalize --exclude_hashes $R/ft-v11/gen/benchmark_layout_hashes.txt > $D/logs/finalize.log 2>&1 && touch $D/GEN_DONE
