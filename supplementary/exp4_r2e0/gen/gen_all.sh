#!/bin/bash
R=${GP_WORK:?set GP_WORK to your work root}; cd $R/code-v11; D=${GP_WORK:?set GP_WORK to your work root}/gp1118/r2e0/data
for s in $(seq 0 79); do nice -n 5 python -B ${GP_WORK:?set GP_WORK to your work root}/gp1118/r2e0/gen/make_r2e0_data.py --out $D --shard $s --nshards 80 --exclude_hashes $R/ft-v11/gen/benchmark_layout_hashes.txt > $D/logs/shard$s.log 2>&1 & done; wait
NPROC=64 python -B ${GP_WORK:?set GP_WORK to your work root}/gp1118/r2e0/gen/make_r2e0_data.py --out $D --finalize --exclude_hashes $R/ft-v11/gen/benchmark_layout_hashes.txt > $D/logs/finalize.log 2>&1 && touch $D/GEN_DONE
