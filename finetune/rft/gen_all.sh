#!/bin/bash
# RFT v0.14 problem pool: 2000 E3-style text + 3000 E4-style text/text_ruler (CPU only). Output ft-v11/rft/data.
R=/path/to/gridprobe-workdir; source $R/ft-v11/ft_env.sh; cd $R/code-v11
D=$R/ft-v11/rft/data; mkdir -p $D/logs
for s in $(seq 0 7); do $VLLM_PY -B $R/ft-v11/rft/make_rft_data.py --out $D --task E3 --shard $s --nshards 8 > $D/logs/E3-shard$s.log 2>&1 & done
for s in $(seq 0 9); do $VLLM_PY -B $R/ft-v11/rft/make_rft_data.py --out $D --task E4 --shard $s --nshards 10 > $D/logs/E4-shard$s.log 2>&1 & done
wait
$VLLM_PY -B $R/ft-v11/rft/make_rft_data.py --out $D --finalize > $D/logs/finalize.log 2>&1 && touch $D/GEN_DONE
