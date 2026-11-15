#!/bin/bash
# RFT v0.14 (rejection-sampling SFT; coordinator-approved design 2026-11-02). Copy of exp2/train_exp2.sh with:
#   base = ORIGINAL Qwen3-VL-8B-Thinking (formal revision 92f3c4b4..., $TBASE); data = rft/sft/train_swift.jsonl = the base model's own
#   shortest correct trace per problem (think + answer), text-only; loss on the WHOLE assistant part (think + answer; loss_scale default,
#   verified in rft/sft/TEMPLATE_CHECK.json);
#   LoRA r16/a32/d0.05 on all LM linear layers (q,k,v,o,gate,up,down); ViT + merger + deepstack mergers FROZEN; lr 1e-4 cosine warmup 3%;
#   effective batch 16 (PER_DEV 1 x GA 8 x 2 GPUs); 2 epochs; max_length MAXLEN (smallest multiple of 128 >= longest kept trace + 64);
#   bf16; grad ckpt; DeepSpeed ZERO (zero2 default, zero3 = memory fallback chosen by the probe); save every 100 steps (keep all);
#   NO eval during training (eval forward would materialize full-vocab logits at ~17k tokens; val accuracy is measured by the gate).
#   Long sequences: Liger fused linear cross-entropy for Qwen3-VL (liger-kernel 0.6.5, private dir rft/pylib-liger-0.6.5, loaded by
#   rft/pyhook/sitecustomize.py when RFT_LIGER=1; swift 4.6 maps qwen3_vl to the qwen2_5_vl Liger patch, which would not apply, so swift's
#   own --use_liger_kernel is NOT used). Only fused_linear_cross_entropy is patched (rope/rms_norm/swiglu stay HF).
# Usage: train_rft.sh <gpus e.g. 3,4> [extra swift args]   env: OUT, MAXLEN (required), ZERO (zero2|zero3), DATA (default rft/sft/train_swift.jsonl),
#        PER_DEV (1), EFF (16), DRY=1
set -euo pipefail
source /path/to/gridprobe-workdir/ft-v11/ft_env.sh
GPUS=$1; shift
MP=/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b
RFT=$FT/rft; DATA=${DATA:-$RFT/sft/train_swift.jsonl}; ZERO=${ZERO:-zero2}; : ${MAXLEN:?MAXLEN required}
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
FIRST=${GPUS%%,*}; export MASTER_PORT=${MASTER_PORT:-$((29800 + 11 * FIRST))}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPUS NPROC_PER_NODE=$NG
export TRITON_LIBCUDA_PATH=$RFT/libcuda   # dir with a libcuda.so symlink: the host has only libcuda.so.1, Triton JIT links -lcuda
export RFT_LIGER=1 PYTHONPATH=$RFT/pyhook:$RFT/pylib-liger-0.6.5${PYTHONPATH:+:$PYTHONPATH}
LM_REGEX='^model\.language_model\.layers\.[0-9]+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'
PER_DEV=${PER_DEV:-1}; EFF=${EFF:-16}; GA=$(( EFF / (PER_DEV * NG) )); [ $(( GA * PER_DEV * NG )) -eq $EFF ] || { echo "batch $EFF unreachable"; exit 2; }
OUT=${OUT:-$RFT/ckpt}
CMD=( $R/envs/swift/bin/swift sft --model "$MP" --model_type qwen3_vl --template qwen3_vl --use_hf true --torch_dtype bfloat16 --attn_impl sdpa
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$LM_REGEX"
  --freeze_llm false --freeze_vit true --freeze_aligner true --loss_scale default
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing false --deepspeed $ZERO
  --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0 --save_strategy steps --save_steps 100 --save_total_limit 1000
  --save_only_model false --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 2 --dataset_num_proc 8 --add_version false
  --dataset "$DATA" --split_dataset_ratio 0 --eval_strategy no
  --learning_rate 1e-4 --num_train_epochs 2 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA
  --max_length $MAXLEN --truncation_strategy delete --logging_steps 1 --output_dir "$OUT" "$@" )
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
mkdir -p "$OUT"; cd $RFT
{ echo "# $(date -u '+%F %T UTC') train_rft.sh $GPUS ZERO=$ZERO MAXLEN=$MAXLEN PER_DEV=$PER_DEV GA=$GA NG=$NG MASTER_PORT=$MASTER_PORT DATA=$DATA"; printf '%q ' "${CMD[@]}"; echo; } >> "$OUT/COMMAND.txt"
exec "${CMD[@]}"
