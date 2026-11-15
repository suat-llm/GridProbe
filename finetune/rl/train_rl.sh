#!/bin/bash
# RL pilot (user-approved 2026-11-01; vision-frozen amendment same day): both arms start from merged/instruct-A.
# Usage: train_rl.sh <sft|grpo> <gpus e.g. 0,7> [extra swift args...]   (env: OUT=override dir, DRY=1, MAX_STEPS for grpo)
# Recipe (both arms): LoRA r16/a32/d0.05 on LM q,k,v,o,gate,up,down only; ViT, merger and deepstack mergers FROZEN
#   (--freeze_vit true --freeze_aligner true, no modules_to_save); bf16; grad ckpt; ZeRO-2; max_pixels 1048576; Qwen3-VL template.
# sft : 8000 new E3-style image items (answer-only JSON target), 1 epoch, effective batch 32, lr 1e-4 cosine warmup 3%, save/eval every 100.
# grpo: swift rlhf grpo, reward 0.25*start + 0.5*type + 0.25*end (official scorer, plugin rl/e3_reward_plugin.py), 8 generations, T 1.0,
#       16 prompts (128 completions) per optimizer step, lr 2e-5 (cosine, warmup 3%), beta 0.04, max_completion_length 128, HF generation
#       (no vLLM; rollouts generated in chunks of PER_DEV*STEPS_PER_GEN completions per GPU, all within one optimizer step = on-policy),
#       save every 100.
set -euo pipefail
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
ARM=$1; GPUS=$2; shift 2
MP=$FT/merged/instruct-A; D=$FT/rl/data
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
FIRST=${GPUS%%,*}; export MASTER_PORT=${MASTER_PORT:-$((29600 + 11 * FIRST))}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$NG MAX_PIXELS=1048576 IMAGE_MAX_TOKEN_NUM=1024
LM_REGEX='^model\.language_model\.layers\.[0-9]+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
COMMON=( --model "$MP" --model_type qwen3_vl --template qwen3_vl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$LM_REGEX"
  --freeze_llm false --freeze_vit true --freeze_aligner true
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing false --deepspeed zero2 --max_pixels 1048576
  --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0 --save_strategy steps --save_steps 100 --save_total_limit 1000
  --save_only_model false --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 4 --dataset_num_proc 8 --add_version false )
case $ARM in
  sft)
    PER_DEV=${PER_DEV:-2}; GA=$(( 32 / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq 32 ] || { echo "batch 32 unreachable"; exit 2; }
    OUT=${OUT:-$FT/rl/ckpt/sft}
    CMD=( $R/envs/swift/bin/swift sft "${COMMON[@]}"
      --dataset "$D/train_sft_swift.jsonl" --val_dataset "$D/val_sft_swift.jsonl" --split_dataset_ratio 0
      --learning_rate 1e-4 --num_train_epochs 1 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --per_device_eval_batch_size 2
      --max_length 2048 --truncation_strategy delete --eval_strategy steps --eval_steps 100 --logging_steps 5 --output_dir "$OUT" "$@" );;
  grpo)
    PER_DEV=${PER_DEV:-2}; SPG=${STEPS_PER_GEN:-4}; GA=$(( 128 / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq 128 ] || { echo "128 completions/step unreachable"; exit 2; }
    OUT=${OUT:-$FT/rl/ckpt/grpo}
    CMD=( $R/envs/swift/bin/swift rlhf --rlhf_type grpo "${COMMON[@]}"
      --dataset "$D/train_grpo_swift.jsonl" --split_dataset_ratio 0
      --external_plugins $FT/rl/e3_reward_plugin.py --reward_funcs e3_start e3_type e3_end --reward_weights 0.25 0.5 0.25
      --num_generations 8 --temperature 1.0 --top_p 1.0 --top_k -1 --max_completion_length 128 --beta 0.04 --use_vllm false
      --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --steps_per_generation $SPG --learning_rate 2e-5 --max_steps ${MAX_STEPS:-500}
      --max_length 2048 --logging_steps 1 --log_completions true --output_dir "$OUT" "$@" );;
  *) echo "bad arm $ARM"; exit 2;;
esac
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"; cd $FT/rl
{ echo "# $(date -u '+%F %T UTC') train_rl.sh $ARM $GPUS PER_DEV=$PER_DEV GA=$GA NG=$NG MASTER_PORT=$MASTER_PORT"; printf '%q ' "${CMD[@]}"; echo; } >> "$OUT/COMMAND.txt"
exec "${CMD[@]}"
