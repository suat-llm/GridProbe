#!/bin/bash
# v0.12 R2 job bodies for ft_eval_queue_v12.sh (which calls RUN as "<fn> GPUS args", PRE via eval). v12_lib.sh is reused unchanged;
# mid_of/merged_of/gq_of are extended here for key R2 (ft11/Qwen3-VL-8B-Thinking-R2, merged/thinking-R2, genqa-ft12-thinking-R2).
#   r2_job.sh pre <ckpt>            CPU: merge checkpoint -> eval-merged/thinking-R2-<ckpt> + LM identity check (check_v_merge.py)
#   r2_job.sh <gpus> ckgate <ckpt>  gate: (a) valloc 588 image locate (eval_locate_v.py, as R1); (b) first 200 formal E3 IMAGE items;
#                                   (c) first 100 formal E3 TEXT items (formal pipeline code-v11 run_model, config formal-config-v12-gate,
#                                   runs code-v11/runs/v12-gate), scored by r2_gate_score.py -> ckpt/thinking-R2/eval/<ckpt>/GATE_R2.json
#   r2_job.sh <gpus> pilot | eval <E12|E3|E4|E0> | genqa     final evals of merged/thinking-R2 (same bodies as R1)
LOG=${LOG:-/path/to/gridprobe-workdir/ft-v11/ft_r2_queue.log}
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
mid_of() { case $1 in R1|R1b|R2) echo ft11/Qwen3-VL-8B-Thinking-$1;; IA) echo ft11/Qwen3-VL-8B-Instruct-A;; IB) echo ft11/Qwen3-VL-8B-Instruct-B;; esac; }
merged_of() { case $1 in R1|R1b|R2) echo $FT/merged/thinking-$1;; IA) echo $FT/merged/instruct-A;; IB) echo $FT/merged/instruct-B;; esac; }
gq_of() { case $1 in R1|R1b|R2) echo genqa-ft12-thinking-$1;; IA) echo genqa-ft12-instruct-A;; IB) echo genqa-ft12-instruct-B;; esac; }
OUTD=$FT/ckpt/thinking-R2
r2_merge() {   # $1 ckpt dir, $2 merged dir, $3 tag: merge_to + relaxed acceptance (r2_merge_accept.py, coordinator decision 2026-11-01)
  local ck=$1 md=$2 tag=$3
  if [ -f $md/MERGE_MANIFEST.json ] && ! grep -q '"all_checks_pass": true' $md/MERGE_MANIFEST.json; then
    ( export CUDA_VISIBLE_DEVICES=; $SWIFT_PY -B $FT/r2_merge_accept.py $md $ck ) > $FT/logs/v12accept-$tag.log 2>&1 && { log "R2 relaxed merge accept $tag (MERGE_ACCEPT_R2.json)"; return 0; }
  fi
  merge_to $ck $md thinking 0 $tag && return 0
  ( export CUDA_VISIBLE_DEVICES=; $SWIFT_PY -B $FT/r2_merge_accept.py $md $ck ) > $FT/logs/v12accept-$tag.log 2>&1 \
    && { log "R2 relaxed merge accept $tag (MERGE_ACCEPT_R2.json)"; return 0; }
  log "ERROR R2 merge $tag not accepted (logs/v12accept-$tag.log)"; return 1; }
r2_pre() {   # $1 ckpt
  local n=$1 md=$EM/thinking-R2-$1
  r2_merge $OUTD/$n $md thinking-R2-$n || return 1
  [ -f $md/V_LM_IDENTITY.json ] && grep -q '"ok": true' $md/V_LM_IDENTITY.json && return 0
  ( export CUDA_VISIBLE_DEVICES=; $SWIFT_PY -B $FT/check_v_merge.py $md ) > $FT/logs/v12check-merge-R2-$n.log 2>&1 \
    || { log "ERROR LM identity check failed for R2 $n (logs/v12check-merge-R2-$n.log)"; return 1; }
  log "R2 $n merged + LM bitwise identical to base"; }
r2_ckgate() {   # $1 gpus, $2 ckpt
  local G=$1 n=$2 md=$EM/thinking-R2-$2 out=$OUTD/eval/$2 rc
  r2_pre $n || return 1
  if [ ! -f $out/summary.json ]; then
    log "valloc eval thinking-R2 $n on $G"
    ( cd $FT && CUDA_VISIBLE_DEVICES=$G $VLLM_PY -B $FT/eval_locate_v.py --merged $md --checkpoint $OUTD/$n --out $out \
        --items $FT/data-rationale/valloc.jsonl --modalities image ) </dev/null > $FT/logs/v12eval-thinking-R2-$n.log 2>&1; rc=$?
    log "valloc eval thinking-R2 $n rc=$rc"; [ -f $out/summary.json ] || return 1
  fi
  $PY -B $FT/valloc_extra_v12.py $out >> $LOG 2>&1
  local gm=ft12gate/Qwen3-VL-8B-Thinking-R2-$n RI=v12gate-R2-$n-E3image RT=v12gate-R2-$n-E3text
  [ -f $CFGG/models/ft12gate--Qwen3-VL-8B-Thinking-R2-$n.json ] || \
    $PY -B $FT/make_configs_v12.py formal-config-v12-gate $gm thinking $md $OUTD/$n "R2 checkpoint gate candidate $n (LM frozen, ViT LoRA + merger, empty-think data, think masked)" \
      >> $FT/logs/v12gate-config-R2-$n.log 2>&1 || { log "ERROR gate config R2 $n"; return 1; }
  local try
  for try in 1 2; do complete_run runs/v12-gate/$RI && break; log "gate E3 image 200 R2 $n on $G try $try"
    run_rm $G $RI runs/v12-gate $CFGG --exp E3 --model $gm --conditions image --limit 200; log "gate image run R2 $n rc=$?"; done
  complete_run runs/v12-gate/$RI || return 1
  for try in 1 2; do complete_run runs/v12-gate/$RT && break; log "gate E3 text 100 R2 $n on $G try $try"
    run_rm $G $RT runs/v12-gate $CFGG --exp E3 --model $gm --conditions text --limit 100; log "gate text run R2 $n rc=$?"; done
  complete_run runs/v12-gate/$RT || return 1
  $PY -B $FT/r2_gate_score.py $CODE/runs/v12-gate/$RI $CODE/runs/v12-gate/$RT $out/GATE_R2.json >> $LOG 2>&1; }
if [ "$1" = pre ]; then r2_pre $2; exit $?; fi
if [ "$1" = merge ]; then r2_merge $2 $3 $4; exit $?; fi
G=$1; what=$2; shift 2
case $what in
  ckgate) r2_ckgate $G "$@";;
  pilot) job_pilot $G R2;;
  eval) job_eval $G R2 "$@";;
  genqa) job_genqa $G R2;;
  *) echo "bad job $what"; exit 2;;
esac
