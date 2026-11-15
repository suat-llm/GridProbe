#!/bin/bash
# R2 E0-plus K3 job body (copy of setup-v11/e0plus_job.sh; model/config root/levels/output changed). Usage: r2e0plus_job.sh GPUS K COND PART
G=$1; K=$2; C=$3; P=$4
export LOG=/path/to/gridprobe-workdir/r2e0plus-v17/r2e0plus.log
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
M=ft11/Qwen3-VL-8B-Thinking-R2; RID=v17-e0plus-k$K-ft11--Qwen3-VL-8B-Thinking-R2-$C-$P; D=$R/code-v11e/runs/e0plus-v17/$RID
LV=$($PY -c "import json;print(\",\".join(json.load(open(\"$R/r2e0plus-v17/levels.json\"))[\"levels\"][\"$C\"][\"$P\"]))")
done_ok() { [ -f $D/episodes-summary.json ] && $PY -c "import json,sys;s=json.load(open(\"$D/episodes-summary.json\"));print(s[\"finished\"],s[\"total\"],s[\"unknown\"]);sys.exit(0 if s[\"finished\"]==s[\"total\"] else 1)" >> $LOG 2>&1; }
done_ok && exit 0
mkdir -p $R/logs/v17
for try in 1 2; do
  log "start $RID on $G try $try"
  ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
    && cd $R/code-v11e && $PY -B scripts/run_e0plus.py --model "$M" --condition $C --actions-per-turn $K --run-id $RID \
       --output-root runs/e0plus-v17 --config-root $R/formal-config-v17-r2-e0plus --levels $LV ) </dev/null >> $R/logs/v17/$RID.log 2>&1
  log "end $RID rc=$?"; done_ok && exit 0
done; exit 1
