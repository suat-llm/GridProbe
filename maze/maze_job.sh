#!/bin/bash
# M_maze GPU job bodies, run by $R/ft-v11/ft_eval_queue_v12.sh as RUN="<this script> <sub> args" -> called as: maze_job.sh GPUS <sub> args
# (the scheduler locks the GPUs in v12/gpulock, releases our holders before and puts them back after). Mirrors rl/rl_job.sh "eval":
# formal runner run_model.py --mode real with an explicit config root and output root, but in the maze code copy maze-v11/code
# (code-v11 + registration of tasks M0/M12/M3/M4) with the maze input freeze.
#   smoke GPUS                        Qwen3-VL-8B-Instruct, first 5 items per task -> maze-v11/runs/smoke, then smoke_check.py (rc 1 if outputs do not parse/score)
#   eval  GPUS KEY TASK [CONDS] [TAG] formal run, output maze-v11/runs/v11maze/mz-KEY-TASK[-TAG]
#   evalseq GPUS KEY TASK[:CONDS[:TAG]] ...   several eval runs of one model in sequence (rc 1 if any is incomplete after its 2 tries)
#   score GPUS                         CPU only: score.py --exp all (+ --selftest) -> M*/reports, log $MZ/logs/score-*.log
# KEY -> model id and config root (config = byte-identical copy of the config that produced the model's Sokoban results):
#   IN | TH | I32                       Qwen3-VL-8B-Instruct / -8B-Thinking / -32B-Instruct   formal-config-maze-v11
#   FR2 | FIA | FIB | FE2               merged FT thinking-R2 / instruct-A / instruct-B / exp2 (id from $MZ/FE2.model_id)   formal-config-maze-v11-ft
#   IVL | MCP | Q8N | Q8T               InternVL3.5-8B (v11 budget) / MiniCPM-V-4.6 / Qwen3-8B nothink / thinking   formal-config-maze-v11-p12
#   IVE                                 InternVL3.5-8B M12 only, formal Sokoban E12 config (greedy 1024, TP1)   formal-config-maze-v11-p12-e12
# After each complete eval run the task is re-scored (score.py --exp TASK, flock, CPU) so reports stay current even if a later job fails.
# v2 2026-11-02: keys FR2..Q8T, per-key config root, evalseq, score, incremental scoring (v1 kept as maze_job.sh.v1-20261102).
G=$1; SUB=$2; shift 2
export LOG=/path/to/gridprobe-workdir/maze-v11/maze.log
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
MZ=$R/maze-v11; MCODE=$MZ/code; mkdir -p $MZ/logs $MZ/runs/v11maze $MZ/runs/smoke
mid_mz() { case $1 in IN) echo Qwen/Qwen3-VL-8B-Instruct;; TH) echo Qwen/Qwen3-VL-8B-Thinking;; I32) echo Qwen/Qwen3-VL-32B-Instruct;;
  FR2) echo ft11/Qwen3-VL-8B-Thinking-R2;; FIA) echo ft11/Qwen3-VL-8B-Instruct-A;; FIB) echo ft11/Qwen3-VL-8B-Instruct-B;; FE2) cat $MZ/FE2.model_id;;
  IVL|IVE) echo OpenGVLab/InternVL3_5-8B-HF;; MCP) echo openbmb/MiniCPM-V-4_6;; Q8N) echo Qwen/Qwen3-8B:nothink;; Q8T) echo Qwen/Qwen3-8B:thinking;; esac; }
cfg_mz() { case $1 in IN|TH|I32) echo $R/formal-config-maze-v11;; FR2|FIA|FIB|FE2) echo $R/formal-config-maze-v11-ft;; IVL|MCP|Q8N|Q8T) echo $R/formal-config-maze-v11-p12;; IVE) echo $R/formal-config-maze-v11-p12-e12;; esac; }
run_mz() {   # $1 gpus, $2 run id, $3 output root, $4 config root, rest: run_model args
  local G=$1 RID=$2 OUT=$3 CFGM=$4; shift 4; local wl=gpu${G//,/_}
  ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
    && cd $MCODE && $PY -B run_model.py "$@" --mode real --output-root $OUT --config-root $CFGM \
       --input-freeze manifests/input-freeze-maze-v11.json --worker-lock $wl --run-id $RID ) </dev/null >> $MZ/logs/$RID.log 2>&1; }
complete_mz() {   # $1 run dir: raw records (incl. stability repeats) == plan request count
  local d=$1; [ -f $d/run-manifest.json ] || return 1
  local want got; want=$($PY -c "import json;print(json.load(open('$d/run-manifest.json'))['plan']['request_count'])")
  got=$(find $d -path '*/raw/*.json' | wc -l); log "$(basename $d): $got/$want rows"; [ "$got" = "$want" ]; }
score_mz() {   # $1 task list (all | M0,M12...): CPU, serialized
  ( flock 9; cd $MZ && CUDA_VISIBLE_DEVICES= $PY -B score.py --exp $1 ) 9>$MZ/.score.lock >> $MZ/logs/score-$1.log 2>&1; log "score $1 rc=$?"; }
eval_one() {   # $1 key, $2 task, $3 conds (- = all), $4 tag
  local k=$1 t=$2 conds=${3:--} tag=${4:-} RID try extra=(); RID=mz-$1-$2${tag:+-$tag}; [ "$conds" != - ] && extra=(--conditions $conds)
  [ -n "$(mid_mz $k)" ] && [ -n "$(cfg_mz $k)" ] || { log "bad key $k"; return 2; }
  complete_mz $MZ/runs/v11maze/$RID && return 0
  for try in 1 2; do
    log "start $RID on $G try $try ($(mid_mz $k), $(cfg_mz $k))"; run_mz $G $RID $MZ/runs/v11maze $(cfg_mz $k) --exp $t --model "$(mid_mz $k)" "${extra[@]}"; log "end $RID rc=$?"
    complete_mz $MZ/runs/v11maze/$RID && { score_mz $t; return 0; }
  done; return 1; }
case $SUB in
  smoke)
    for t in M0 M12 M3 M4; do
      RID=mzsmoke-IN-$t; complete_mz $MZ/runs/smoke/$RID && continue
      log "smoke $RID on $G"; run_mz $G $RID $MZ/runs/smoke $(cfg_mz IN) --exp $t --model $(mid_mz IN) --limit 5; log "smoke $RID rc=$?"
    done
    ( cd $MZ && $PY -B smoke_check.py $MZ/runs/smoke ) >> $LOG 2>&1; rc=$?; log "smoke_check rc=$rc"; exit $rc;;
  eval)
    eval_one "$@"; exit $?;;
  evalseq)
    k=$1; shift; rc=0
    for spec in "$@"; do IFS=: read -r t conds tag <<< "$spec"; eval_one $k $t "${conds:--}" "$tag" || rc=1; done; exit $rc;;
  score)
    ( flock 9; cd $MZ && CUDA_VISIBLE_DEVICES= $PY -B score.py --exp all --selftest && CUDA_VISIBLE_DEVICES= $PY -B score.py --exp all ) 9>$MZ/.score.lock \
      >> $MZ/logs/score-all-$(date -u +%Y%m%dT%H%M%S).log 2>&1; rc=$?; log "score all rc=$rc"; exit $rc;;
  *) echo "bad sub $SUB"; exit 2;;
esac
