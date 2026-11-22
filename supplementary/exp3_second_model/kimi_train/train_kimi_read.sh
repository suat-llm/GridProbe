#!/bin/bash
# gp1118 exp 3: Kimi-VL-A3B-Thinking-2506 + Read, mirroring ft-v11/train_r2.sh (R2 = the paper's Read):
#  LM frozen; LoRA r16/a32/d0.05 on every vision-tower block's attention and MLP linears (Kimi MoonViT: wqkv, wo, mlp.fc0, mlp.fc1 =
#  Qwen's attn.qkv, attn.proj, mlp.linear_fc1/2); projector (multi_modal_projector = Qwen's merger) fully trained; empty think excluded
#  from the loss (ignore_empty_think); lr 1e-4 cosine, warmup 3 %, effective batch 32, 1 epoch (625 steps), bf16, grad ckpt (LM and ViT),
#  max_length 2048, seed 2027; last step used. SERVER version (11-19, Colab dropped): model split over the GPUs of the job (3 on 4090-05)
#  with --device_map auto (Kimi bf16 = 32 GB does not fit one 4090); one process, PER_DEV 1 x GA 32 = 32 (PER_DEV 4 ran out of memory in the vision attention on a 24 GB card). Attention: eager (Kimi remote code supports only eager or flash-attention-2; R2 used sdpa).
set -euo pipefail
MP=${GP_WORK:?set GP_WORK to your work root}/gp1118/kimi/train-model/aa1730989e7558695b44ee493623e03bd325a994; D=${GP_WORK:?set GP_WORK to your work root}/gp1118/kimi/read; OUT=${OUT:-${GP_WORK:?set GP_WORK to your work root}/gp1118/kimi/read/ckpt}
TGT='^vision_tower\.encoder\.blocks\.[0-9]+\.(wqkv|wo|mlp\.fc0|mlp\.fc1)$'
PER_DEV=${PER_DEV:-4}; GA=$(( 32 / PER_DEV ))
source "$(cd "$(dirname "$0")" && pwd)/../../../finetune/ft_env.sh"; export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # CUDA_VISIBLE_DEVICES set by gpcmd
CMD=( swift sft --model $MP --model_type kimi_vl --template kimi_vl --use_hf true --torch_dtype bfloat16 --device_map auto
  --dataset $D/train_swift.jsonl --val_dataset $D/val_swift.jsonl --split_dataset_ratio 0 --loss_scale ignore_empty_think
  --tuner_type lora --lora_rank 16 --lora_alpha 32 --lora_dropout 0.05 --target_regex "$TGT"
  --freeze_llm true --freeze_vit false --freeze_aligner true --modules_to_save multi_modal_projector
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.03 --weight_decay 0.0
  --num_train_epochs 1 --per_device_train_batch_size $PER_DEV --gradient_accumulation_steps $GA --per_device_eval_batch_size 2
  --bf16 true --gradient_checkpointing true --vit_gradient_checkpointing true
  --max_length 2048 --truncation_strategy delete
  --save_strategy steps --save_steps 200 --eval_strategy steps --eval_steps 200 --save_total_limit 1000 --save_only_model false
  --logging_steps 5 --report_to none --seed 2027 --data_seed 2027 --dataloader_num_workers 8 --dataset_num_proc 16
  --output_dir $OUT --add_version false "$@" )
mkdir -p $OUT; { echo "# $(date -u '+%F %T UTC') train_kimi_read.sh PER_DEV=$PER_DEV GA=$GA"; printf '%q ' "${CMD[@]}"; echo; } >> $OUT/COMMAND.txt
exec "${CMD[@]}"
