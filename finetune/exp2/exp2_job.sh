#!/bin/bash
# FT plan v2.1 Exp2 (Instruct-E2rule) job bodies, run by ft_eval_queue_v12.sh as RUN="<this script> <sub> args" -> called as
# exp2_job.sh GPUS <sub> args... (scheduler locks the GPUs, releases our holders before and puts them back after). PRE hooks: GPUS="-".
# Modelled on rl/rl_job.sh (2026-11-02).
#   train GPUS        LoRA training (train_exp2.sh) -> exp2/ckpt (retry once with PER_DEV=2 if the first try dies before any checkpoint)
#   pick GPUS         val-1000 (pure text) for base Instruct + every checkpoint (vLLM LoRA serving; HF+peft fallback) -> exp2/ckpt/BEST.json
#   merge -           CPU merge of the BEST checkpoint onto ORIGINAL Instruct -> merged/instruct-E2rule (+SELECTED.json) + formal config
#   gate GPUS         merged copy on val-1000 (must match the LoRA score) + 20-item formal E3 text pilot -> exp2/GATE.json (exit 1 = fail)
#   eval GPUS EXP     formal run (config root formal-config-v15-exp2, output code-v11/runs/v15-exp2), as rl_job.sh eval
#   genqa GPUS        MMStar 1500 + GSM8K 300 (v11-genqa/scripts/run_genqa.py)
#   analyze GPUS      CPU analysis (analyze_exp2.py) -> exp2/RESULTS.json + RESULTS.md (GPU unused)
G=$1; SUB=$2; shift 2
export LOG=/path/to/gridprobe-workdir/ft-v11/exp2/exp2.log
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
E2=$FT/exp2; CK=$E2/ckpt; MDIR=$FT/merged/instruct-E2rule; CFGR=$R/formal-config-v15-exp2; MID=ft15/Qwen3-VL-8B-Instruct-E2rule
mkdir -p $E2/logs $E2/val
case $SUB in
  train)
    for try in 1 2; do
      pd=4; [ $try = 2 ] && pd=2
      [ -e $CK ] && mv $CK $CK.prev-$(date -u +%Y%m%dT%H%M%S); mkdir -p $CK
      log "train try $try on $G PER_DEV=$pd -> $CK"; t0=$(date +%s)
      PER_DEV=$pd OUT=$CK bash $E2/train_exp2.sh $G </dev/null > $E2/logs/train-try$try.log 2>&1; rc=$?
      t1=$(date +%s); log "train try $try rc=$rc ($(( (t1 - t0) / 60 )) min)"
      echo "{\"gpus\": \"$G\", \"per_dev\": $pd, \"try\": $try, \"rc\": $rc, \"start\": $t0, \"end\": $t1, \"hours\": $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.3f",(b-a)/3600}')}" > $CK/TRAIN_DONE.json
      [ $rc = 0 ] && exit 0
      ls -d $CK/checkpoint-* >/dev/null 2>&1 && exit $rc   # died after saving checkpoints: do not silently restart
    done; exit 1;;
  pick)
    vl() {   # $1 tag, rest: eval args
      local tag=$1; shift; local out=$E2/val/$tag
      [ -f $out/summary.json ] && return 0
      log "val $tag on $G (vllm)"
      ( cd $E2 && CUDA_VISIBLE_DEVICES=$G $VLLM_PY -B $E2/eval_val_text.py "$@" --out $out ) </dev/null > $E2/logs/val-$tag.log 2>&1
      [ -f $out/summary.json ] && return 0
      log "val $tag vllm failed -> hf fallback"
      ( cd $E2 && CUDA_VISIBLE_DEVICES=$G $SWIFT_PY -B $E2/eval_val_text.py "$@" --engine hf --out $out ) </dev/null > $E2/logs/val-$tag-hf.log 2>&1
      [ -f $out/summary.json ]; }
    vl base-instruct --model $IBASE || exit 1
    for c in $(ls -d $CK/checkpoint-* | sort -V); do vl $(basename $c) --model $IBASE --lora $c || exit 1; done
    $PY -B - $CK $E2/val <<'EOF' >> $LOG 2>&1
import json, sys, glob, os
ck, vd = sys.argv[1], sys.argv[2]; rows = []
for d in sorted(glob.glob(ck + '/checkpoint-*'), key=lambda p: int(p.rsplit('-', 1)[1])):
    s = json.load(open(f'{vd}/{os.path.basename(d)}/summary.json')); rows.append(dict(checkpoint=os.path.basename(d), step=int(d.rsplit('-', 1)[1]),
        **{k: s[k] for k in ('joint', 'type', 'start', 'end', 'invalid', 'pred_blocked', 'engine')}))
best = max(rows, key=lambda r: (r['joint'], r['type'], -r['step']))   # highest joint; ties -> higher type, then the earlier step
b = json.load(open(f'{vd}/base-instruct/summary.json'))
out = dict(rule='highest joint (start+type+end) accuracy on exp2 val 1000 (pure text, greedy, 1024 tokens, direct answer); ties: type, then earlier step',
           best=best['checkpoint'], best_dir=f"{ck}/{best['checkpoint']}", candidates=rows,
           base_instruct={k: b[k] for k in ('joint', 'type', 'start', 'end', 'invalid', 'pred_blocked', 'engine')})
json.dump(out, open(ck + '/BEST.json', 'w'), indent=1); print('exp2 BEST', json.dumps(out))
EOF
    [ -f $CK/BEST.json ] && note "exp2 (Instruct-E2rule) checkpoint pick: $($PY -c "import json;d=json.load(open('$CK/BEST.json'));print(d['best'], 'val joint', d['candidates'][[c['checkpoint'] for c in d['candidates']].index(d['best'])]['joint'], 'base', d['base_instruct']['joint'])")"
    [ -f $CK/BEST.json ]; exit $?;;
  merge)
    best=$($PY -c "import json;print(json.load(open('$CK/BEST.json'))['best'])") || exit 1
    merge_to $CK/$best $MDIR instruct 1 instruct-E2rule-$best || exit 1
    $PY -c "
import json; b = json.load(open('$CK/BEST.json'))
json.dump(dict(selected=b['best'], adapter='$CK/' + b['best'], base='$IBASE', selection=b, merged_dir='$MDIR', model_id='$MID', config_root='$CFGR',
               note='FT plan v2.1 Exp2 Instruct-E2rule: ORIGINAL Qwen3-VL-8B-Instruct + LM LoRA (r16) on 20k pure-text E3 rule items, 2 epochs'),
          open('$MDIR/SELECTED.json', 'w'), indent=1)" || exit 1
    $PY -B $E2/make_configs_exp2.py formal-config-v15-exp2 $MID instruct $MDIR $CK/$best "exp2 Instruct-E2rule, selected $best by val-1000 joint" \
      >> $E2/logs/config.log 2>&1 || { log "ERROR config"; exit 1; }
    log "merge + config OK ($best)"; exit 0;;
  gate)
    out=$E2/val/merged
    if [ ! -f $out/summary.json ]; then
      log "gate val merged on $G"
      ( cd $E2 && CUDA_VISIBLE_DEVICES=$G $VLLM_PY -B $E2/eval_val_text.py --model $MDIR --out $out ) </dev/null > $E2/logs/val-merged.log 2>&1
    fi
    RID=v15exp2-pilot-E3text
    complete_run runs/v15-exp2/$RID || { run_rm $G $RID runs/v15-exp2 $CFGR --exp E3 --model $MID --conditions text --limit 20; log "pilot rc=$?"; }
    $PY -B - $CK/BEST.json $out/summary.json $CODE/runs/v15-exp2/$RID $E2/GATE.json <<'EOF' >> $LOG 2>&1
import json, sys, glob
best, ms, rd, gp = sys.argv[1:5]; b = json.load(open(best)); m = json.load(open(ms))
lj = next(c['joint'] for c in b['candidates'] if c['checkpoint'] == b['best'])
raws = [json.load(open(p)) for p in glob.glob(rd + '/**/raw/*.json', recursive=True)]
g = dict(merged_val=dict(joint=m['joint'], type=m['type'], invalid=m['invalid']), lora_val_joint=lj, base_val_joint=b['base_instruct']['joint'],
         pilot_rows=len(raws), checks={})
g['checks']['merged_matches_lora(|d|<=0.03)'] = abs(m['joint'] - lj) <= 0.03
g['checks']['merged_beats_base(+0.05)'] = m['joint'] >= b['base_instruct']['joint'] + 0.05
g['checks']['formal_pilot_20_rows'] = len(raws) == 20
g['PASS'] = all(g['checks'].values()); json.dump(g, open(gp, 'w'), indent=1); print('exp2 GATE', json.dumps(g))
sys.exit(0 if g['PASS'] else 1)
EOF
    rc=$?; note "exp2 (Instruct-E2rule) gate rc=$rc: $(cat $E2/GATE.json 2>/dev/null | tr -d '\n ' | cut -c1-400)"; exit $rc;;
  eval)
    exp=$1; RID=v15exp2-E2rule-$exp; extra=(); [ $exp = E0 ] && extra=(--conditions img_warehouse_line,text)
    for try in 1 2; do
      log "start $RID on $G try $try"; run_rm $G $RID runs/v15-exp2 $CFGR --exp $exp --model $MID "${extra[@]}"; log "end $RID rc=$?"
      complete_run runs/v15-exp2/$RID && exit 0
    done; exit 1;;
  genqa)
    OUT=$GQ/runs/genqa-v15exp2-instruct-E2rule; slug=${MID//\//--}
    for try in 1 2; do
      log "genqa on $G try $try -> $OUT"
      ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
        && mkdir -p $OUT && $PY -B $GQ/scripts/run_genqa.py --config $CFGR/models/$slug.json --merged $MDIR --tasks mmstar,gsm8k --out $OUT ) \
        </dev/null >> $L12/genqa-v15exp2.log 2>&1; log "genqa rc=$?"; [ -f $OUT/DONE ] && exit 0
    done; exit 1;;
  analyze)
    ( cd $CODE && CUDA_VISIBLE_DEVICES= $PY -B $E2/analyze_exp2.py $E2/RESULTS.json ) </dev/null > $E2/logs/analyze.log 2>&1; rc=$?
    note "exp2 (Instruct-E2rule) analysis rc=$rc -> ft-v11/exp2/RESULTS.json, RESULTS.md"; exit $rc;;
  *) echo "bad sub $SUB"; exit 2;;
esac
