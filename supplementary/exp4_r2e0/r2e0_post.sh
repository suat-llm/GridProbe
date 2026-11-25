#!/bin/bash
# Experiment 4, after R2-E0 training (train_r2e0.sh): CPU merge of the LAST checkpoint (as R2: swift export, then the repo's
# finetune/finalize_merge_v12.py checks), configs, then the three image evals.
# usage: r2e0_post.sh GPUS
set -eu
GPUS=$1; R=${GP_WORK:?set GP_WORK}; G=$R/gp1118; D=$G/r2e0; HERE=$(cd "$(dirname "$0")" && pwd); EV=$HERE/../common/run_eval.sh
REPO=$(cd "$HERE/../.." && pwd)
# eval copies: Sokoban items (code-v11) and the paper maze (maze-v11/code); runner unchanged
[ -e $D/code ] || cp -r $R/code-v11 $D/code; [ -e $D/mazecode ] || cp -r $R/maze-v11/code $D/mazecode
CK=$(ls -d $D/ckpt/checkpoint-* | sort -t- -k2 -n | tail -1); echo "merge $CK"
[ -e $D/merged ] || CUDA_VISIBLE_DEVICES= swift export --adapters $CK --merge_lora true --output_dir $D/merged --device_map cpu \
  --torch_dtype bfloat16 --use_hf true --safe_serialization true
python $REPO/finetune/finalize_merge_v12.py $D/merged $CK
python $HERE/make_r2e0_config.py
M=gp1118/Qwen3-VL-8B-Thinking-R2E0
$EV $GPUS r2e0-E12 $D/code manifests/input-freeze-003.json $R/formal-config-gp1118-r2e0 $M E12 img_warehouse_line   # Sokoban P2 (240)
$EV $GPUS r2e0-E0  $D/code manifests/input-freeze-003.json $R/formal-config-gp1118-r2e0 $M E0 img_warehouse_line    # single-turn (225)
$EV $GPUS r2e0-M0  $D/mazecode manifests/input-freeze-maze-v11.json $R/formal-config-gp1118-r2e0-maze $M M0 img_warehouse_line  # paper maze (225)
