#!/bin/bash
# E0-SFT (user-approved 2026-11-11, "开跑，E0+先K3"): direct fine-tuning on E0 (full solve). ORIGINAL Qwen3-VL-8B-Thinking.
# VISION FROZEN (ViT + merger + deepstack), LoRA r16/a32/d0.05 on every LM linear (q,k,v,o,gate,up,down) as A+SFT (rl/train_rl.sh sft arm).
# Data e0sft/data (gen/make_e0sft_data.py): 8000 train (4000 img_warehouse_line + 4000 text), 300 val; target = empty think + {"actions": solver solution}.
# --loss_scale ignore_empty_think as R2 (empty think NOT in the loss; template check e0sft/TEMPLATE_CHECK.json).
# lr 1e-4 cosine warmup 3%, eff batch 32, 1 epoch (250 steps), bf16, grad ckpt, ZeRO-2, max_length 4096 (truncation delete), max_pixels 1048576,
# save/eval every 50 steps, sdpa, seed 2027. Copy of ft-v11/train_r2.sh with tuned part / data / output changed.
# Usage: train_e0sft.sh <gpus e.g. 0,7> [extra swift args...]  (env PER_DEV, OUT, DRY, MASTER_PORT)
set -euo pipefail
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
GPUS=$1; shift 1
MP=/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b; DATA=$FT/e0sft/data
TGT='^model\.language_model\.layers\.[0-9]+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'; FRZ=(--freeze_llm false --freeze_vit true --freeze_aligner true)
NG=$(echo $GPUS | tr ',' '\n' | wc -l); PER_DEV=${PER_DEV:-2}
GA=$(( 32 / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq 32 ] || { echo "effective batch 32 not reachable with PER_DEV=$PER_DEV x $NG GPUs"; exit 2; }
OUT=${OUT:-$FT/e0sft/ckpt}
FIRST=${GPUS%%,*}; export MASTER_PORT=${MASTER_PORT:-$((29700 + 11 * FIRST))}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$NG MAX_PIXELS=1048576 IMAGE_MAX_TOKEN_NUM=1024
CMD=( $R/envs/swift/bin/swift sft
  --model "$MP" --model_type qwen3_vl --template qwen3_vl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa
  --dataset "$DATA/train_swift.jsonl" --val_dataset "$DATA/val_swift.jsonl" --split_dataset_ratio 0
  --loss_scale ignore_empty_think
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$TGT"
  "${FRZ[@]}"
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0
  --num_train_epochs 1 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --per_device_eval_batch_size 2
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing false --deepspeed zero2
  --max_length 4096 --truncation_strategy delete --max_pixels 1048576
  --save_strategy steps --save_steps 50 --eval_strategy steps --eval_steps 50 --save_total_limit 1000 --save_only_model false
  --logging_steps 5 --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 4 --dataset_num_proc 8
  --output_dir "$OUT" --add_version false "$@" )
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"; cd $FT
{ echo "# $(date -u '+%F %T UTC') train_e0sft.sh $GPUS PER_DEV=$PER_DEV GA=$GA NG=$NG MASTER_PORT=$MASTER_PORT"; printf '%q ' "${CMD[@]}"; echo; } >> "$OUT/COMMAND.txt"
exec "${CMD[@]}"
