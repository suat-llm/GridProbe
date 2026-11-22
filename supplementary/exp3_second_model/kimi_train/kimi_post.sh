#!/bin/bash
# Experiment 3, after Kimi Read training (train_kimi_read.sh): merge the LAST checkpoint on CPU, restore the frozen LM's F32 router
# biases, check the merged tensors, write the -read configs, then run the post-training image evals.
# usage: kimi_post.sh GPUS        (GPUS = one tensor-parallel pair, e.g. 0,1; evals run one after another)
# Layout under $GP_WORK/gp1118/kimi: read/ckpt (training output), train-model-orig (original Kimi files), code / mazecode / code-e0p
# (benchmark copies with the Kimi backend patch applied, see ../kimi_vllm_backend.patch).
set -eu
GPUS=$1; R=${GP_WORK:?set GP_WORK}; G=$R/gp1118; K=$G/kimi; HERE=$(cd "$(dirname "$0")" && pwd); EV=$HERE/../../common/run_eval.sh
BASE=$K/train-model-orig
CK=$(ls -d $K/read/ckpt/checkpoint-* | sort -t- -k2 -n | tail -1); echo "merge $CK"
[ -e $K/merged ] || CUDA_VISIBLE_DEVICES= swift export --adapters $CK --merge_lora true --output_dir $K/merged --device_map cpu \
  --torch_dtype bfloat16 --use_hf true --safe_serialization true
# swift casts language_model.*.mlp.gate.e_score_correction_bias (F32 in the original checkpoint) to BF16; the LM is frozen, so put the
# exact base F32 tensors back. kimi_merge_check.py then requires: LM bitwise equal to base, every LoRA target changed, projector changed.
python $HERE/kimi_fix_fp32.py $K/merged $BASE
python $HERE/kimi_merge_check.py $K/merged $BASE
MID=gp1118/Kimi-VL-A3B-Thinking-2506-Read; C=$R/formal-config-gp1118-kimi-read
python $HERE/../kimi_cfg_variant.py $MID $K/merged -read "Read (R2 recipe) on Kimi: $CK merged; LM frozen, vision LoRA r16 + projector"
# single-turn probes: P1+P2 (E12, 240), P3 (E3, 300), P4 (E4 with ruler, 480), paper maze single-turn (M0, 225)
$EV $GPUS kimiR-E12-img $K/code manifests/input-freeze-003.json $C $MID E12 img_warehouse_line
$EV $GPUS kimiR-E3-img  $K/code manifests/input-freeze-003.json $C $MID E3 image
$EV $GPUS kimiR-E4-img  $K/code manifests/input-freeze-003.json $C $MID E4 image_ruler
$EV $GPUS kimiR-M0      $K/mazecode manifests/input-freeze-maze-v11-kimi.json $C-maze $MID M0 img_warehouse_line
# MMStar (1,500 items)
mkdir -p $K/genqa/read && CUDA_VISIBLE_DEVICES=$GPUS python -B $HERE/../run_genqa_kimi.py \
  --config $C/models/gp1118--Kimi-VL-A3B-Thinking-2506-Read.json --tasks mmstar --out $K/genqa/read
# interactive play, K = 3 actions per turn, image, the 225 E0 levels (split into parts to run in parallel if you have more GPUs;
# the runner resumes from episodes/<level>.json, so parts can be merged with common/gp_e0p_score.py)
LV=$(python -c "import json; lv = json.load(open('$G/glm/e0plus/levels.json'))['levels']['img_warehouse_line']; print(','.join(sorted(lv['a'] + lv['b'])))")
cd $K/code-e0p && CUDA_VISIBLE_DEVICES=$GPUS python -B scripts/run_e0plus.py --model $MID --condition img_warehouse_line \
  --actions-per-turn 3 --run-id kimiR-e0plus-k3-img --output-root $K/e0plus/runs --config-root $C-e0plus --levels "$LV"
