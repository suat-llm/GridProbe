#!/bin/bash
# Experiment 0 evaluations. usage: run_skin.sh base|r2 GPUS   (items built by build_skin.py into $GP_WORK/gp1118/skin/code)
R=${GP_WORK:?set GP_WORK to your work root}; G=${GP_WORK:?set GP_WORK to your work root}/gp1118; C=${GP_WORK:?set GP_WORK to your work root}/gp1118/skin/code; F=manifests/input-freeze-gp1118-skin.json
case $1 in base) M=Qwen/Qwen3-VL-8B-Thinking; CFG=$R/formal-config;; r2) M=ft11/Qwen3-VL-8B-Thinking-R2; CFG=$R/formal-config-v12-ft;; esac
$(dirname "$0")/../common/run_eval.sh $2 sk-$1-E12 $C $F $CFG $M E12 img_bluebrick_line,img_meadow_line
$(dirname "$0")/../common/run_eval.sh $2 sk-$1-E3 $C $F $CFG $M E3 image_bluebrick
