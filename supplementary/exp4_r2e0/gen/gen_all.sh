#!/bin/bash
# Experiment 4 data: 20,000 train + 1,000 val E0 image items with solver solutions as targets, in 80 shards, then finalize.
# Boards whose wall layout appears in the benchmark (E0-E4 and the maze) are excluded: ../../common/benchmark_layout_hashes.txt.
set -eu
R=${GP_WORK:?set GP_WORK to your work root}; HERE=$(cd "$(dirname "$0")" && pwd); D=$R/gp1118/r2e0/data
EXCL=${EXCL:-$HERE/../../common/benchmark_layout_hashes.txt}; mkdir -p $D/logs; cd $R/code-v11
for s in $(seq 0 79); do nice -n 5 python -B $HERE/make_r2e0_data.py --out $D --shard $s --nshards 80 --exclude_hashes $EXCL > $D/logs/shard$s.log 2>&1 & done; wait
NPROC=${NPROC:-64} python -B $HERE/make_r2e0_data.py --out $D --finalize --exclude_hashes $EXCL > $D/logs/finalize.log 2>&1 && touch $D/GEN_DONE
