#!/bin/bash
# Run one formal evaluation with the benchmark runner (benchmark/run_model.py, --mode real).
# usage: run_eval.sh GPUS RUN_ID CODE_DIR FREEZE CONFIG_ROOT MODEL EXP [CONDITIONS|-] [extra run_model.py args...]
#   GPUS        e.g. 0,1 (the model config sets the tensor-parallel size)
#   CODE_DIR    a benchmark/ copy that holds the items for this experiment (built by the exp*/ build scripts)
#   FREEZE      input-freeze manifest inside CODE_DIR (e.g. manifests/input-freeze-003.json)
#   CONFIG_ROOT model/decoding config root (formal-config-*; see benchmark/configs and the exp*/make_*config*.py scripts)
# Outputs go to $GP_WORK/gp1118/runs/<RUN_ID> (raw/*.json + run-manifest.json); score them with common/gp_score.py.
set -eu
GP=$1 RID=$2 CODE=$3 FZ=$4 CFG=$5 M=$6 EXP=$7 CONDS=${8:--}; shift 8 || shift $#
OUT=${GP_WORK:?set GP_WORK}/gp1118/runs; mkdir -p "$OUT"
ex=(); [ "$CONDS" != - ] && ex=(--conditions "$CONDS")
cd "$CODE" && CUDA_VISIBLE_DEVICES=$GP python -B run_model.py --exp "$EXP" --model "$M" "${ex[@]}" "$@" --mode real \
  --output-root "$OUT" --config-root "$CFG" --input-freeze "$FZ" --run-id "$RID"
