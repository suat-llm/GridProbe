#!/bin/bash
# v0.18 FT E0-plus job body (copy of r2e0plus-v17/r2e0plus_job.sh with the model as an argument). Usage: ft_e0plus_job.sh GPUS MODEL_ID K COND PART
G=$1; M=$2; K=$3; C=$4; P=$5
export LOG=/path/to/gridprobe-workdir/ft-e0plus-v18/ft_e0plus.log
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
RID=v18-e0plus-k$K-${M//\//--}-$C-$P; D=$R/code-v11e/runs/e0plus-v18/$RID
LV=$($PY -c "import json;print(\",\".join(json.load(open(\"$R/ft-e0plus-v18/levels.json\"))[\"levels\"][\"$C\"][\"$P\"]))")
done_ok() { [ -f $D/episodes-summary.json ] && $PY -c "import json,sys;s=json.load(open(\"$D/episodes-summary.json\"));print(\"$RID\",s[\"finished\"],s[\"total\"],s[\"unknown\"]);sys.exit(0 if s[\"finished\"]==s[\"total\"] else 1)" >> $LOG 2>&1; }
done_ok && exit 0
mkdir -p $R/logs/v18
for try in 1 2; do
  log "start $RID on $G try $try"
  ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
    && cd $R/code-v11e && $PY -B scripts/run_e0plus.py --model "$M" --condition $C --actions-per-turn $K --run-id $RID \
       --output-root runs/e0plus-v18 --config-root $R/formal-config-v18-ft-e0plus --levels $LV ) </dev/null >> $R/logs/v18/$RID.log 2>&1
  log "end $RID rc=$?"; done_ok && exit 0
done; exit 1
