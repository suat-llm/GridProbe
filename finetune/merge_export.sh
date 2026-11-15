#!/bin/bash
# v0.11 FT eval: CPU-only LoRA merge of the best Thinking checkpoints (ms-swift export). Usage: merge_export.sh <A|B> <ckpt_dir>
set -euo pipefail
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
export CUDA_VISIBLE_DEVICES=
G=$1; CK=$2; OUT=$FT/merged/thinking-$G
[ -e $OUT ] && { echo "EXISTS $OUT"; exit 3; }
echo "# $(date -u "+%F %T UTC") merge thinking-$G from $CK -> $OUT (CPU)"
exec $R/envs/swift/bin/swift export --adapters $CK --merge_lora true --output_dir $OUT --device_map cpu \
  --torch_dtype bfloat16 --use_hf true --safe_serialization true
