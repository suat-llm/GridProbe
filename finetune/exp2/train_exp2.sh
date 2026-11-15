#!/bin/bash
# FT plan v2.1 section 3, Experiment 2 (Instruct "fix the brain", Instruct-E2rule), 2026-11-02. Copy of rl/train_rl.sh (sft arm) with:
#   base = ORIGINAL Qwen/Qwen3-VL-8B-Instruct (formal config revision 0c351dd0..., local $IBASE), NOT instruct-A;
#   data = exp2/data/train_sft_swift.jsonl (20,000 pure-text E3-style rule items, answer-only JSON target), val = 1,000 (loss only here);
#   LoRA r16/a32/d0.05 on all LM linear layers (q,k,v,o,gate,up,down); ViT + merger + deepstack mergers FROZEN; lr 1e-4 cosine warmup 3%;
#   effective batch 32; 2 epochs; max_length 2048; bf16; grad ckpt; ZeRO-2; save + eval-loss every 200 steps (keep all).
# Usage: train_exp2.sh <gpus e.g. 3,4> [extra swift args]   (env: OUT, PER_DEV (default 4), DRY=1)
set -euo pipefail
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
GPUS=$1; shift
MP=/data/shared/models/Qwen/Qwen3-VL-8B-Instruct; D=$FT/exp2/data
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
FIRST=${GPUS%%,*}; export MASTER_PORT=${MASTER_PORT:-$((29700 + 11 * FIRST))}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$NG
LM_REGEX='^model\.language_model\.layers\.[0-9]+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
PER_DEV=${PER_DEV:-4}; GA=$(( 32 / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq 32 ] || { echo "batch 32 unreachable"; exit 2; }
OUT=${OUT:-$FT/exp2/ckpt}
CMD=( $R/envs/swift/bin/swift sft --model "$MP" --model_type qwen3_vl --template qwen3_vl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$LM_REGEX"
  --freeze_llm false --freeze_vit true --freeze_aligner true
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing false --deepspeed zero2
  --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0 --save_strategy steps --save_steps 200 --save_total_limit 1000
  --save_only_model false --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 4 --dataset_num_proc 8 --add_version false
  --dataset "$D/train_sft_swift.jsonl" --val_dataset "$D/val_sft_swift.jsonl" --split_dataset_ratio 0
  --learning_rate 1e-4 --num_train_epochs 2 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --per_device_eval_batch_size 1
  --max_length 2048 --truncation_strategy delete --eval_strategy steps --eval_steps 200 --logging_steps 5 --output_dir "$OUT" "$@" )
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"; cd $FT/exp2
{ echo "# $(date -u '+%F %T UTC') train_exp2.sh $GPUS PER_DEV=$PER_DEV GA=$GA NG=$NG MASTER_PORT=$MASTER_PORT"; printf '%q ' "${CMD[@]}"; echo; } >> "$OUT/COMMAND.txt"
exec "${CMD[@]}"
