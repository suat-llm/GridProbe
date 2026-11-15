#!/bin/bash
# FT lane v0.11: ms-swift LoRA SFT for SokoState grounding data.
# Usage: train.sh <thinking|instruct> <A|B> <gpus e.g. 1,2> [extra swift args...]   (env: PER_DEV=2 default, OUT=override dir,
#        DRY=1 prints the command only, MASTER_PORT auto from the first GPU)
# A = image items (train_image), B = text twin (train_text). Thinking uses data-think (answers prefixed by an empty think block).
# Recipe (approved): LoRA r16/a32/d0.05 on LM q,k,v,o,gate,up,down; ViT frozen; merger + deepstack mergers fully trained
# (modules_to_save); lr 1e-4 cosine, warmup 3%; effective batch 32; 2 epochs; bf16; grad ckpt; ZeRO-2 (ZeRO-3 was ~17 h/run on PCIe 4090s without P2P; ZeRO-2 2.3-3.2 h, same math, measured on 4090-173 10-30); max_length 2048;
# images unresized (768x768, max_pixels 1048576); save every 500 steps, keep all; sdpa attention.
set -euo pipefail
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
MODEL=$1; GROUP=$2; GPUS=$3; shift 3
case $MODEL in
  thinking) MP=/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b; DATA=$FT/data-think;;
  instruct) MP=/data/shared/models/Qwen/Qwen3-VL-8B-Instruct; DATA=$FT/data;;
  *) echo "bad model $MODEL"; exit 2;;
esac
case $GROUP in A) MOD=image;; B) MOD=text;; *) echo "bad group $GROUP"; exit 2;; esac
NG=$(echo $GPUS | tr ',' '\n' | wc -l); PER_DEV=${PER_DEV:-2}
GA=$(( 32 / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq 32 ] || { echo "effective batch 32 not reachable with PER_DEV=$PER_DEV x $NG GPUs"; exit 2; }
OUT=${OUT:-$FT/ckpt/$MODEL-$GROUP}
FIRST=${GPUS%%,*}; export MASTER_PORT=${MASTER_PORT:-$((29500 + 11 * FIRST))}
export CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$NG MAX_PIXELS=1048576 IMAGE_MAX_TOKEN_NUM=1024
LM_REGEX='^model\.language_model\.layers\.[0-9]+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
CMD=( $R/envs/swift/bin/swift sft
  --model "$MP" --model_type qwen3_vl --template qwen3_vl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa
  --dataset "$DATA/train_${MOD}_swift.jsonl" --val_dataset "$DATA/val_${MOD}_swift.jsonl" --split_dataset_ratio 0
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$LM_REGEX"
  --freeze_llm false --freeze_vit true --freeze_aligner true
  --modules_to_save visual.merger deepstack_merger_list.0 deepstack_merger_list.1 deepstack_merger_list.2
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0
  --num_train_epochs 2 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --per_device_eval_batch_size 1
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing false --deepspeed zero2
  --max_length 2048 --truncation_strategy delete --max_pixels 1048576
  --save_strategy steps --save_steps 500 --eval_strategy steps --eval_steps 500 --save_total_limit 1000 --save_only_model false
  --logging_steps 5 --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 4 --dataset_num_proc 8
  --output_dir "$OUT" --add_version false "$@" )
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"; cd $FT
{ echo "# $(date -u '+%F %T UTC') train.sh $MODEL $GROUP $GPUS PER_DEV=$PER_DEV GA=$GA NG=$NG MASTER_PORT=$MASTER_PORT"; printf '%q ' "${CMD[@]}"; echo; } >> "$OUT/COMMAND.txt"
exec "${CMD[@]}"
