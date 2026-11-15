#!/bin/bash
# RL pilot job bodies, run by ft_eval_queue_v12.sh as RUN="<this script> <sub> args" -> called as: rl_job.sh GPUS <sub> args...
# (the scheduler locks the GPUs in v12/gpulock, releases our holders before and puts them back after). PRE hooks call it with GPUS="-".
#   sft GPUS                 A+SFT training (train_rl.sh sft)
#   pilot GPUS               GRPO 20-step speed/reward pilot (ckpt/grpo-pilot)
#   grpo GPUS                full GRPO (MAX_STEPS from rl/GRPO_MAX_STEPS)
#   merge - ARM CK           CPU merge of ckpt/ARM/CK onto merged/instruct-A -> eval-merged/ARM-CK (finalize + checks)
#   gate GPUS ARM CK         val-500 gate eval of the merged copy (eval_e3val.py)
#   basegate GPUS            Instruct-A (and base Instruct) on the same val 500
#   eval GPUS KEY EXP        formal run (config root formal-config-v13-rl, output code-v11/runs/v13-rl), KEY = RL|SFT
#   genqa GPUS KEY           MMStar 1500 + GSM8K 300 (v11-genqa/scripts/run_genqa.py)
G=$1; SUB=$2; shift 2
export LOG=/path/to/gridprobe-workdir/ft-v11/rl/rl.log
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
RL=$FT/rl; IA=$FT/merged/instruct-A; CFGR=$R/formal-config-v13-rl; mkdir -p $RL/logs $RL/eval-merged $RL/gate
mid_rl() { echo ft13/Qwen3-VL-8B-Instruct-A-$1; }
merged_rl() { echo $FT/merged/instruct-A-$1; }
rl_merge() {   # $1 ckpt dir, $2 out dir, $3 tag
  local ck=$1 md=$2 tag=$3
  [ -f $md/MERGE_MANIFEST.json ] && grep -q '"all_checks_pass": true' $md/MERGE_MANIFEST.json && return 0
  [ -e $md ] && mv $md $md.incomplete-$(date -u +%Y%m%dT%H%M%S)
  log "CPU merge $ck -> $md"
  ( export CUDA_VISIBLE_DEVICES=; $R/envs/swift/bin/swift export --adapters $ck --merge_lora true --output_dir $md --device_map cpu \
      --torch_dtype bfloat16 --use_hf true --safe_serialization true ) </dev/null > $RL/logs/merge-$tag.log 2>&1 || { log "ERROR merge $tag failed"; return 1; }
  ( export CUDA_VISIBLE_DEVICES= FT_BASE=$IA FT_TEXT_ONLY=0; $SWIFT_PY -B $FT/finalize_merge_v12.py $md $ck ) </dev/null > $RL/logs/finalize-$tag.log 2>&1 \
    || { log "ERROR finalize $tag failed (logs/finalize-$tag.log)"; return 1; }
  log "CPU merge $tag OK"; }
case $SUB in
  sft|pilot|grpo)
    arm=$SUB; out=$RL/ckpt/sft; extra=()
    [ $SUB = pilot ] && { out=$RL/ckpt/grpo-pilot; export MAX_STEPS=20; extra=(--save_steps 20); arm=grpo; }
    [ $SUB = grpo ] && { out=$RL/ckpt/grpo; export MAX_STEPS=$(cat $RL/GRPO_MAX_STEPS); }
    [ -e $out ] && mv $out $out.prev-$(date -u +%Y%m%dT%H%M%S)
    log "train $SUB on $G -> $out"; t0=$(date +%s)
    OUT=$out bash $RL/train_rl.sh $arm $G "${extra[@]}" </dev/null > $RL/logs/train-$SUB.log 2>&1; rc=$?
    t1=$(date +%s); echo "{\"sub\": \"$SUB\", \"gpus\": \"$G\", \"rc\": $rc, \"start\": $t0, \"end\": $t1, \"hours\": $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.3f",(b-a)/3600}')}" > $out/TRAIN_DONE.json
    log "train $SUB rc=$rc ($(( (t1 - t0) / 60 )) min)"; exit $rc;;
  merge)
    arm=$1; ck=$2; rl_merge $RL/ckpt/$arm/$ck $RL/eval-merged/$arm-$ck $arm-$ck; exit $?;;
  gate)
    arm=$1; ck=$2; out=$RL/gate/$arm-$ck; md=$RL/eval-merged/$arm-$ck
    [ -f $out/summary.json ] && exit 0
    rl_merge $RL/ckpt/$arm/$ck $md $arm-$ck || exit 1
    log "gate $arm $ck on $G"
    ( cd $RL && CUDA_VISIBLE_DEVICES=$G $VLLM_PY -B $RL/eval_e3val.py --model $md --out $out ) </dev/null > $RL/logs/gate-$arm-$ck.log 2>&1; rc=$?
    log "gate $arm $ck rc=$rc $(python3 -c "import json;d=json.load(open('$out/summary.json'));print('start',d['start'],'type',d['type'],'end',d['end'])" 2>/dev/null)"
    [ -f $out/summary.json ]; exit $?;;
  basegate)
    for pair in "instruct-A $IA" "base-instruct $IBASE"; do set -- $pair; out=$RL/gate/$1
      [ -f $out/summary.json ] && continue
      log "basegate $1 on $G"
      ( cd $RL && CUDA_VISIBLE_DEVICES=$G $VLLM_PY -B $RL/eval_e3val.py --model $2 --out $out ) </dev/null > $RL/logs/gate-$1.log 2>&1
      [ -f $out/summary.json ] || exit 1
    done; exit 0;;
  eval)
    k=$1; exp=$2; RID=v13rl-$1-$2; extra=(); [ $exp = E0 ] && extra=(--conditions img_warehouse_line,text)
    for try in 1 2; do
      log "start $RID on $G try $try"; run_rm $G $RID runs/v13-rl $CFGR --exp $exp --model $(mid_rl $k) "${extra[@]}"; log "end $RID rc=$?"
      complete_run runs/v13-rl/$RID && exit 0
    done; exit 1;;
  genqa)
    k=$1; OUT=$GQ/runs/genqa-v13rl-instruct-A-$k; slug=$(mid_rl $k); slug=${slug//\//--}
    for try in 1 2; do
      log "genqa $k on $G try $try -> $OUT"
      ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
        && mkdir -p $OUT && $PY -B $GQ/scripts/run_genqa.py --config $CFGR/models/$slug.json --merged $(merged_rl $k) --tasks mmstar,gsm8k --out $OUT ) \
        </dev/null >> $L12/genqa-v13rl-$k.log 2>&1; log "genqa $k rc=$?"; [ -f $OUT/DONE ] && exit 0
    done; exit 1;;
  *) echo "bad sub $SUB"; exit 2;;
esac
