#!/bin/bash
# gp1118 experiment 4 R2-E0 (advisor answers 2026-11-18): byte copy of ft-v11/train_r2.sh (Read = R2) with ONLY the data and the
# output dir changed: data = gp1118/r2e0/data (make_r2e0_data.py: 20000 train / 1000 val E0 image items, target = empty think + solver
# solution JSON; empty think excluded from the loss as in R2). Everything else (ViT LoRA r16 + merger/deepstack, LM frozen, lr, batch 32,
# 1 epoch, seed 2027, max_length 2048, 768 px) identical; the last step is used. Original header follows.
# v0.12 R2 (user-approved 2026-11-01): Qwen3-VL-8B-Thinking, LANGUAGE MODEL FROZEN, ViT LoRA r16/a32/d0.05 on
# model.visual.blocks.N.{attn.qkv, attn.proj, mlp.linear_fc1, mlp.linear_fc2} + merger/deepstack mergers fully trained (= train_v12.sh R1),
# data = the ORIGINAL empty-think image data (data-think/train_image_swift.jsonl, val likewise; same as Thinking-V) but the empty think
# block is EXCLUDED from the loss: --loss_scale ignore_empty_think (swift 4.6 swift/loss_scale/other.py, regex '^<think>\s*</think>\s*'
# -> weight 0 -> label -100; verified in v12/R2/TEMPLATE_CHECK_R2.json: labels = answer JSON + <|im_end|>\n only).
# Same hyperparameters as R1: lr 1e-4 cosine, warmup 3%, eff. batch 32 (PER_DEV 1 x GA 16 x 2 GPUs), 1 epoch, bf16, grad ckpt + ViT grad
# ckpt, ZeRO-2, max_length 2048, 768x768 (max_pixels 1048576), save/eval every 200 steps, sdpa, seed 2027.
# Copy of train_v12.sh (unchanged). Usage: train_r2.sh <gpus e.g. 1,2> [extra swift args...]  (env PER_DEV, OUT, DRY, MASTER_PORT)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/../../finetune/ft_env.sh"
GPUS=$1; shift 1
MP=${QWEN3VL_8B_THINKING_DIR:?path to the Qwen3-VL-8B-Thinking checkpoint (rev 92f3c4b4)}; DATA=$R/gp1118/r2e0/data
TGT='^model\.visual\.blocks\.[0-9]+\.(attn\.(qkv|proj)|mlp\.linear_fc(1|2))$'; FRZ=(--freeze_llm true --freeze_vit false --freeze_aligner true); VGC=true
NG=$(echo $GPUS | tr ',' '\n' | wc -l); PER_DEV=${PER_DEV:-1}
GA=$(( 32 / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq 32 ] || { echo "effective batch 32 not reachable with PER_DEV=$PER_DEV x $NG GPUs"; exit 2; }
OUT=${OUT:-$R/gp1118/r2e0/ckpt}
FIRST=${GPUS%%,*}; export MASTER_PORT=${MASTER_PORT:-$((29500 + 11 * FIRST))}
export CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$NG MAX_PIXELS=1048576 IMAGE_MAX_TOKEN_NUM=1024
CMD=( swift sft
  --model "$MP" --model_type qwen3_vl --template qwen3_vl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa
  --dataset "$DATA/train_swift.jsonl" --val_dataset "$DATA/val_swift.jsonl" --split_dataset_ratio 0
  --loss_scale ignore_empty_think
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$TGT"
  "${FRZ[@]}"
  --modules_to_save visual.merger deepstack_merger_list.0 deepstack_merger_list.1 deepstack_merger_list.2
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0
  --num_train_epochs 1 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --per_device_eval_batch_size 1
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing $VGC --deepspeed zero2
  --max_length 2048 --truncation_strategy delete --max_pixels 1048576
  --save_strategy steps --save_steps 200 --eval_strategy steps --eval_steps 200 --save_total_limit 1000 --save_only_model false
  --logging_steps 5 --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 4 --dataset_num_proc 8
  --output_dir "$OUT" --add_version false "$@" )
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"; cd $FT
{ echo "# $(date -u '+%F %T UTC') train_r2e0.sh $GPUS PER_DEV=$PER_DEV GA=$GA NG=$NG MASTER_PORT=$MASTER_PORT"; printf '%q ' "${CMD[@]}"; echo; } >> "$OUT/COMMAND.txt"
exec "${CMD[@]}"
