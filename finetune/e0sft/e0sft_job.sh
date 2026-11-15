#!/bin/bash
# E0-SFT job bodies (user-approved design 2026-11-11, "开跑，E0+先K3") for ft_eval_queue_v12.sh (RUN called as "<script> GPUS what args").
#   e0sft_job.sh pre-train                 CPU: data CHECKS + prompt check + template check (TEMPLATE_CHECK.json) must pass
#   e0sft_job.sh GPUS train                train_e0sft.sh (PER_DEV 2, retry PER_DEV 1 on failure before any checkpoint)
#   e0sft_job.sh GPUS ckgate checkpoint-N  CPU merge (LM-only, vision bitwise base) -> eval-merged/thinking-E0SFT-N, gate config
#                                          (formal-config-v12-gate), val 300 E0 (eval_e0val.py) + first 100 formal E3 text, e0sft_gate.py one
#   e0sft_job.sh GPUS select               e0sft_gate.py select -> ckpt/BEST.json; merge best -> merged/thinking-E0SFT; config formal-config-v12-ft
#   e0sft_job.sh GPUS eval E0|E3|E4        formal evals (runs code-v11/runs/v12-ft, run ids v12ft-E0SFT-<exp>; E0 = img_warehouse_line + text)
#   e0sft_job.sh GPUS genqa                MMStar 1500 + GSM8K 300 (v11-genqa/runs/genqa-ft17-thinking-E0SFT)
#   e0sft_job.sh GPUS e0plus K COND PART   E0-plus (code-v11e, config root formal-config-v17-r2-e0plus, levels r2e0plus-v17/levels.json)
LOG=${LOG:-/path/to/gridprobe-workdir/ft-v11/e0sft/e0sft.log}
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
E=$FT/e0sft; CK=$E/ckpt; MID=ft17/Qwen3-VL-8B-Thinking-E0SFT; MERGED=$FT/merged/thinking-E0SFT
mid_of() { echo $MID; }; merged_of() { echo $MERGED; }; gq_of() { echo genqa-ft17-thinking-E0SFT; }
NOTE="E0-SFT: ORIGINAL Thinking, vision frozen, LM LoRA r16 all linears; e0sft/data 8000 E0 full-solve items (4000 img_warehouse_line + 4000 text), empty think masked (ignore_empty_think), 1 epoch"

pre_train() {
  grep -q '"ALL_CHECKS_PASS": true' $E/data/CHECKS.json || { log "ERROR e0sft data CHECKS not passed"; return 1; }
  ( cd $CODE && $PY -B $E/gen/check_prompts.py $E/PROMPT_CHECK.json ) >> $LOG 2>&1 && grep -q '"pass": true' $E/PROMPT_CHECK.json || { log "ERROR prompt check"; return 1; }
  [ -f $E/TEMPLATE_CHECK.json ] && grep -q '"ok": true' $E/TEMPLATE_CHECK.json && return 0
  ( export CUDA_VISIBLE_DEVICES=; cd $FT && $SWIFT_PY -B $E/check_tmpl_e0sft.py $E/TEMPLATE_CHECK.json 300 ) > $FT/logs/e0sft-tmplcheck.log 2>&1 \
    || { log "ERROR e0sft template check (logs/e0sft-tmplcheck.log)"; return 1; }
  log "e0sft pre-train checks OK"; }

train_done() { ckpt_ready $CK/checkpoint-250; }
job_train() {
  local G=$1 try
  train_done && return 0
  for try in 1 2; do
    log "e0sft train on $G try $try"
    if [ $try = 1 ]; then ( $E/train_e0sft.sh $G ) </dev/null >> $E/logs-train.log 2>&1
    else ls -d $CK/checkpoint-* >/dev/null 2>&1 && { log "e0sft train try 2 skipped: checkpoints exist (resume by hand)"; return 1; }
         [ -d $CK ] && mv $CK $CK.failed-try1-$(date -u +%Y%m%dT%H%M%S); ( PER_DEV=1 $E/train_e0sft.sh $G ) </dev/null >> $E/logs-train.log 2>&1; fi
    log "e0sft train try $try rc=$?"; sleep 200; train_done && { note "E0-SFT training done ($CK)"; return 0; }
  done; return 1; }

job_ckgate() {
  local G=$1 ck=$2 n=${2#checkpoint-} md=$EM/thinking-E0SFT-${2#checkpoint-} out=$CK/eval/$2 gm=ft17gate/Qwen3-VL-8B-Thinking-E0SFT-${2#checkpoint-}
  local RT=v12gate-E0SFT-$n-E3text slug try
  slug=${gm//\//--}; mkdir -p $out
  [ -f $out/GATE.json ] && return 0
  merge_to $CK/$ck $md thinking 1 thinking-E0SFT-$n || return 1
  [ -f $CFGG/models/$slug.json ] || $PY -B $FT/make_configs_v12.py formal-config-v12-gate $gm thinking $md $CK/$ck "E0-SFT checkpoint gate candidate $n. $NOTE" \
      >> $FT/logs/e0sft-gate-config-$n.log 2>&1 || { log "ERROR gate config E0SFT $n"; return 1; }
  if [ ! -f $out/summary.json ]; then
    log "e0sft val E0 300 $ck on $G"
    ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
      && cd $CODE && $PY -B $E/eval_e0val.py --config $CFGG/models/$slug.json --out $out ) </dev/null > $FT/logs/e0sft-val-$n.log 2>&1
    log "e0sft val $ck rc=$?"; [ -f $out/summary.json ] || return 1
  fi
  for try in 1 2; do complete_run runs/v12-gate/$RT && break; log "gate E3 text 100 E0SFT $n on $G try $try"
    run_rm $G $RT runs/v12-gate $CFGG --exp E3 --model $gm --conditions text --limit 100; log "gate text run E0SFT $n rc=$?"; done
  complete_run runs/v12-gate/$RT || return 1
  $PY -B $E/e0sft_gate.py one $out/summary.json $CODE/runs/v12-gate/$RT $out/GATE.json >> $LOG 2>&1; }

job_select() {
  local best rc
  if [ ! -f $CK/BEST.json ]; then
    $PY -B $E/e0sft_gate.py select $CK $CK/BEST.json checkpoint-100 checkpoint-150 checkpoint-200 checkpoint-250 >> $LOG 2>&1; rc=$?
    [ $rc = 3 ] && { log "E0SFT gate: NO checkpoint passes -> STOP (ask the user)"; note "E0-SFT gate: no checkpoint passed (ckpt/BEST.json)"; touch $E/GATE_FAILED; return 1; }
    [ -f $CK/BEST.json ] || return 1
  fi
  best=$($PY -c "import json;print(json.load(open('$CK/BEST.json'))['best'])")
  merge_to $CK/$best $MERGED thinking 1 thinking-E0SFT || return 1
  [ -f $CFG12/models/${MID//\//--}.json ] || $PY -B $FT/make_configs_v12.py formal-config-v12-ft $MID thinking $MERGED $CK/$best "$NOTE; selected $best (ckpt/BEST.json)" \
      >> $FT/logs/e0sft-config.log 2>&1 || { log "ERROR E0SFT final config"; return 1; }
  # E0-plus: add the model to the R2 E0-plus config root (same code/gate/levels), config byte-copied from formal-config-v12-ft
  $PY - <<EOF >> $LOG 2>&1 || { log "ERROR E0SFT e0plus config"; return 1; }
import json, hashlib, shutil
from pathlib import Path
R = Path("$R"); d = R/"formal-config-v17-r2-e0plus"; mid = "$MID"; mf = mid.replace("/", "--") + ".json"
shutil.copy2(R/"formal-config-v12-ft/models"/mf, d/"models"/mf); sha = hashlib.sha256((d/"models"/mf).read_bytes()).hexdigest()
m = json.load(open(d/"models.json")); m["models"][mid] = json.load(open(R/"formal-config-v12-ft/models.json"))["models"][mid]; json.dump(m, open(d/"models.json", "w"), indent=1)
s = json.load(open(d/"run-scope.json")); s["allowed_models"] = sorted(set(s["allowed_models"]) | {mid}); s["configs"][mid] = {"config": "models/" + mf, "sha256": sha}
s["purpose"] += " + E0-SFT (same design, added after its checkpoint selection)"; json.dump(s, open(d/"run-scope.json", "w"), indent=1); print("e0plus config ok", sha[:12])
EOF
  note "E0-SFT selected $best -> $MERGED, config $MID"; }

job_e0plus() {
  local G=$1 K=$2 C=$3 P=$4 RID D LV try
  RID=v17-e0plus-k$K-ft17--Qwen3-VL-8B-Thinking-E0SFT-$C-$P; D=$R/code-v11e/runs/e0plus-v17/$RID
  LV=$($PY -c "import json;print(','.join(json.load(open('$R/r2e0plus-v17/levels.json'))['levels']['$C']['$P']))")
  done_ok() { [ -f $D/episodes-summary.json ] && $PY -c "import json,sys;s=json.load(open('$D/episodes-summary.json'));print(s['finished'],s['total'],s['unknown']);sys.exit(0 if s['finished']==s['total'] else 1)" >> $LOG 2>&1; }
  done_ok && return 0; mkdir -p $R/logs/v17
  for try in 1 2; do
    log "start $RID on $G try $try"
    ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
      && cd $R/code-v11e && $PY -B scripts/run_e0plus.py --model "$MID" --condition $C --actions-per-turn $K --run-id $RID \
         --output-root runs/e0plus-v17 --config-root $R/formal-config-v17-r2-e0plus --levels $LV ) </dev/null >> $R/logs/v17/$RID.log 2>&1
    log "end $RID rc=$?"; done_ok && return 0
  done; return 1; }

if [ "$1" = pre-train ]; then pre_train; exit $?; fi
G=$1; what=$2; shift 2
case $what in
  train) job_train $G;;
  ckgate) job_ckgate $G "$@";;
  select) job_select;;
  eval) job_eval $G E0SFT "$@";;
  genqa) job_genqa $G E0SFT;;
  e0plus) job_e0plus $G "$@";;
  *) echo "bad job $what"; exit 2;;
esac
