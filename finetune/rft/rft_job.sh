#!/bin/bash
# RFT (rejection-sampling SFT, v0.14) job bodies, run by ft_eval_queue_v12.sh as RUN="<this script> <sub> args" -> called as:
# rft_job.sh GPUS <sub> args...  (the scheduler locks the GPUs in v12/gpulock, releases our holders before and puts them back after).
# PRE hooks (CPU, run while holders still sit) are called with GPUS="-".
#   consistency GPUS            (66, stopped as redundant) BASE Thinking on the 480 benchmark E4 text_ruler items through the R2 run path
#   sample GPUS NAME ITEMS...   vLLM offline sampling of the base Thinking model (sample_rft.py) on item jsonl files -> rft/samples/NAME
#   --- v0.14 training pipeline (coordinator-approved design 2026-11-02; jobs 78*) ---
#   select -                    CPU: select_rft.py over all pilot+full sample dirs -> rft/sft (old copy renamed), template check, MAXLEN
#   prep -                      CPU (PRE of 78a, v2): select if missing; swift-encoded lengths -> MAXLEN check + probe files
#   train GPUS                  memory probe ladder (zero2 -> zero3 at MAXLEN; <=12k cut only on genuine OOM AND rft/APPROVE_CUT12K), then
#                               2-epoch LM-LoRA training (train_rft.sh) -> rft/ckpt
#   gatepre - K                 CPU: K-th gate checkpoint -> LM-only merge (base vision + RFT LM) rft/eval-merged/lm-<ck> + gate config
#   gate GPUS K                 formal E3 text 300 + held-out val problems (1 sample) + GSM8K 300 -> rft/gate/<ck>/GATE.json (gate_rft.py)
#   finalpre -                  CPU: pick_rft.py (BEST.json) -> merged/thinking-RFT (R2 + LoRA) and merged/thinking-RFTlm (base + LoRA),
#                               check_rft_merge.py, SELECTED.json, configs formal-config-v16-rft
#   final GPUS                  smoke: formal E3 first 20 requests with ft16/Qwen3-VL-8B-Thinking-RFT (image + text path)
#   eval GPUS EXP               formal run (config root formal-config-v16-rft, output code-v11/runs/v16-rft); E0 = img_warehouse_line,text
#   genqa GPUS                  MMStar 1500 + GSM8K 300
#   analyze GPUS                CPU analysis analyze_rft.py -> rft/analysis/COMPARE.{json,md} (GPU unused)
export LOG=/path/to/gridprobe-workdir/ft-v11/rft/rft.log
source /path/to/gridprobe-workdir/ft-v11/v12_lib.sh
G=$1; SUB=$2; shift 2
RFT=$FT/rft; CFGV14=$R/formal-config-v14-rft; CFGV16=$R/formal-config-v16-rft; CFGV16G=$R/formal-config-v16-rft-gate
SFT=$RFT/sft; CK=$RFT/ckpt; MID=ft16/Qwen3-VL-8B-Thinking-RFT; MIDLM=ft16/Qwen3-VL-8B-Thinking-RFTlm
MRFT=$FT/merged/thinking-RFT; MRFTLM=$FT/merged/thinking-RFTlm; R2M=$FT/merged/thinking-R2
SDIRS="pilot-a pilot-b full4-a full4-b full4-c full4-d full4-dx full4-dy full4-dz"
mkdir -p $RFT/logs $RFT/samples $RFT/gate $RFT/eval-merged
ts() { date -u +%Y%m%dT%H%M%S; }
gate_ckpts() {   # checkpoints to gate, sorted; when the last two are < 50 steps apart the earlier one is dropped (final ckpt kept)
  local l; l=$(ls -d $CK/checkpoint-* 2>/dev/null | sort -V | xargs -n1 basename 2>/dev/null)
  $PY - $l <<'EOF'
import sys
c = sys.argv[1:]; s = [int(x.rsplit('-', 1)[1]) for x in c]
if len(c) >= 2 and s[-1] - s[-2] < 50: c.pop(-2)
print(' '.join(c))
EOF
}
ck_k() { local a=($(gate_ckpts)); local i=$(( $1 - 1 )); [ $i -lt ${#a[@]} ] && echo ${a[$i]}; }
case $SUB in
  consistency)
    RID=v14rft-base-E4textruler
    for try in 1 2; do
      log "start $RID on $G try $try"; run_rm $G $RID runs/v14-rft $CFGV14 --exp E4 --model Qwen/Qwen3-VL-8B-Thinking --conditions text_ruler; log "end $RID rc=$?"
      complete_run runs/v14-rft/$RID && exit 0
    done; exit 1;;
  sample)
    name=$1; shift; out=$RFT/samples/$name; mkdir -p $out
    log "sample $name on $G: $*"
    ( cd $CODE && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
      && $VLLM_PY -B $RFT/sample_rft.py --out $out --items "$@" ) </dev/null >> $RFT/logs/sample-$name.log 2>&1; rc=$?
    log "sample $name rc=$rc"; [ -f $out/DONE ]; exit $?;;
  select)
    dirs=""; for d in $SDIRS; do ls $RFT/samples/$d/chunks/chunk_*.jsonl >/dev/null 2>&1 && dirs="$dirs $RFT/samples/$d"; done
    [ -e $SFT ] && mv $SFT $SFT.prev-$(ts)
    log "select over:$dirs"
    $PY -B $RFT/select_rft.py $SFT $dirs > $RFT/logs/select.log 2>&1 || { log "ERROR select"; exit 1; }
    mx=$($PY -c "import json;print(json.load(open('$SFT/SELECTION.json'))['max_total_tokens'])") || exit 1
    ML=$(( ( (mx + 64 + 127) / 128 ) * 128 )); echo $ML > $SFT/MAXLEN
    ( export CUDA_VISIBLE_DEVICES=; cd $RFT && $SWIFT_PY -B $RFT/check_tmpl_rft.py $SFT $ML 300 ) > $RFT/logs/tmplcheck.log 2>&1 || { log "ERROR template check (rft/logs/tmplcheck.log)"; exit 1; }
    note "RFT selection: $(cat $SFT/SELECTION.md | sed -n 3p | cut -c1-400); MAXLEN $ML; template check OK (rft/sft/TEMPLATE_CHECK.json)"
    log "select OK MAXLEN=$ML"; exit 0;;
  prep)   # PRE of 78a (v2, 2026-11-03): selection only if missing; then swift-encoded lengths (enc_len_rft.py): MAXLEN raised if any
          # train record encodes longer, and per-candidate probe files (8 longest records that FIT, so delete never empties a probe)
    [ -f $SFT/SELECTION.json ] || bash $0 - select || exit 1
    ML=$(cat $SFT/MAXLEN) || exit 1
    ( export CUDA_VISIBLE_DEVICES=; cd $RFT && $SWIFT_PY -B $RFT/enc_len_rft.py $SFT $ML $ML 12288 ) > $RFT/logs/enc_len.log 2>&1 || { log "ERROR enc_len"; exit 1; }
    read mx nover < <($PY -c "import json;d=json.load(open('$SFT/enc_len.json'));print(d['max'], d['n_over_maxlen'])")
    if [ "$nover" -gt 0 ]; then
      ML2=$(( ( (mx + 16 + 127) / 128 ) * 128 )); log "prep: $nover train records encode > MAXLEN $ML (max $mx) -> MAXLEN $ML2"
      cp -p $SFT/MAXLEN $SFT/MAXLEN.v1-$ML; echo $ML2 > $SFT/MAXLEN; ML=$ML2
      ( export CUDA_VISIBLE_DEVICES=; cd $RFT && $SWIFT_PY -B $RFT/enc_len_rft.py $SFT $ML $ML 12288 ) > $RFT/logs/enc_len2.log 2>&1 || exit 1
    fi
    note "RFT prep: swift-encoded train lengths max $mx, $nover over the selection MAXLEN; MAXLEN now $ML; probe files probe_$ML.jsonl / probe_12288.jsonl ($(cat $RFT/logs/enc_len*.log | grep -o '\"probes\": {[^}]*}' | tail -1))"
    exit 0;;
  train)
    ML=$(cat $SFT/MAXLEN) || exit 1
    [ -f $SFT/probe_$ML.jsonl ] && [ -s $SFT/probe_$ML.jsonl ] || { log "ERROR probe file probe_$ML.jsonl missing/empty (run prep)"; exit 4; }
    mkdir -p $RFT/memprobe; chosen=""; DATA=$SFT/train_swift.jsonl
    probe() {   # $1 config tag (zero2 | zero3nr | zero3off), $2 maxlen, $3 probe data -> sets P_STATUS = ok | oom | probe_bug | error
      local tag=$1 ml=$2 out=$RFT/memprobe/$1-$2 lg=$RFT/logs/memprobe-$1-$2.log z extra=()
      case $tag in zero2) z=zero2;; zero3nr) z=zero3; extra=(--gradient_checkpointing_kwargs '{"use_reentrant":false}');;
                   zero3off) z=zero3_offload; extra=(--gradient_checkpointing_kwargs '{"use_reentrant":false}');; esac
      [ -e $out ] && mv $out $out.prev-$(ts); [ -e $lg ] && mv $lg $lg.prev-$(ts)
      log "memprobe $tag ($z ${extra[*]}) maxlen $ml on $G ($3)"
      OUT=$out ZERO=$z MAXLEN=$ml EFF=2 DATA=$3 bash $RFT/train_rft.sh $G --max_steps 2 --save_strategy no "${extra[@]}" </dev/null > $lg 2>&1; local rc=$?
      local mem=$(grep -o "'memory(GiB)': '[0-9.]*'" $lg | tail -1) lig=$(grep -c "liger FLCE patched" $lg) oom=$(grep -c 'OutOfMemoryError\|CUDA out of memory' $lg)
      local empty=$(grep -c 'Failed to retrieve the dataset' $lg) sps=$(grep -o "'train_runtime': '*[0-9.]*" $lg | tail -1)
      if [ $rc = 0 ]; then P_STATUS=ok; elif [ $empty -gt 0 ]; then P_STATUS=probe_bug; elif [ $oom -gt 0 ]; then P_STATUS=oom; else P_STATUS=error; fi
      echo "{\"config\": \"$tag\", \"zero\": \"$z\", \"extra\": \"${extra[*]}\", \"maxlen\": $ml, \"rc\": $rc, \"status\": \"$P_STATUS\", \"swift_memory\": \"$mem\", \"runtime_2steps\": \"$sps\", \"liger_patched_processes\": $lig, \"oom_lines\": $oom, \"dataset_empty_lines\": $empty, \"log\": \"$lg\"}" > $RFT/memprobe/RESULT-$tag-$ml.json
      log "memprobe $tag $ml rc=$rc status=$P_STATUS $mem $sps liger=$lig"; }
    stop() {   # $1 verdict, $2 exit code
      echo "{\"verdict\": \"$1\", \"maxlen\": $ML, \"results\": \"rft/memprobe/RESULT-*.json\"}" > $RFT/memprobe/VERDICT.json
      note "RFT train NOT started: memory probe verdict $1 (rft/memprobe/VERDICT.json, RESULT-*.json)"; exit $2; }
    ladder() {   # $1 maxlen, $2 probe data: zero2 -> zero3 (non-reentrant ckpt) -> zero3 + CPU offload; sets chosen
      local c
      for c in zero2 zero3nr zero3off; do
        probe $c $1 $2
        case $P_STATUS in ok) chosen=$c; return 0;; probe_bug) stop PROBE_BUG_DATASET_EMPTY 4;; error) stop PROBE_ERROR_NOT_OOM_$c 5;; esac
      done; return 1; }
    # v2 (2026-11-03): run 1 showed genuine OOM for zero2 AND zero3 (reentrant ckpt) at 16896 and 12288 -> ladder extended
    ladder $ML $SFT/probe_$ML.jsonl
    if [ -z "$chosen" ]; then   # every full-length config ran genuinely out of memory
      [ -e $RFT/APPROVE_CUT12K ] || stop OOM_AT_FULL_LENGTH_NO_APPROVAL 3
      $PY - $SFT <<'EOF2' || exit 1
import json, sys
d = sys.argv[1]; L = json.load(open(f'{d}/enc_len.json'))['lengths']; recs = [json.loads(l) for l in open(f'{d}/train_swift.jsonl')]
keep = [r for r, l in zip(recs, L) if l <= 12288]
open(f'{d}/train_swift_cut12k.jsonl', 'w').write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in keep)); print('cut12k kept', len(keep), 'of', len(recs))
EOF2
      ML=12288; DATA=$SFT/train_swift_cut12k.jsonl
      note "RFT train: all full-length configs OOM -> approved fallback <=12k cut ($(wc -l < $DATA) of $(wc -l < $SFT/train_swift.jsonl) train traces)"
      ladder $ML $SFT/probe_12288.jsonl || stop NO_CONFIG_FITS_EVEN_AT_12K 3
    fi
    case $chosen in zero2) ZC=zero2; XA=();; zero3nr) ZC=zero3; XA=(--gradient_checkpointing_kwargs '{"use_reentrant":false}');; zero3off) ZC=zero3_offload; XA=(--gradient_checkpointing_kwargs '{"use_reentrant":false}');; esac
    echo "{\"verdict\": \"OK\", \"zero\": \"$chosen\", \"maxlen\": $ML, \"data\": \"$DATA\"}" > $RFT/memprobe/VERDICT.json
    note "RFT train: memory probe OK with $chosen at MAXLEN $ML ($(cat $RFT/memprobe/RESULT-$chosen-$ML.json | tr -d '\n'))"
    for try in 1 2; do
      z=$ZC; xa=("${XA[@]}"); [ $try = 2 ] && { z=zero3_offload; xa=(--gradient_checkpointing_kwargs '{"use_reentrant":false}'); }
      [ -e $CK ] && mv $CK $CK.prev-$(ts); mkdir -p $CK
      log "train try $try on $G $z ${xa[*]} MAXLEN=$ML -> $CK"; t0=$(date +%s)
      OUT=$CK ZERO=$z MAXLEN=$ML DATA=$DATA bash $RFT/train_rft.sh $G "${xa[@]}" </dev/null > $RFT/logs/train-try$try.log 2>&1; rc=$?
      t1=$(date +%s); log "train try $try rc=$rc ($(( (t1 - t0) / 60 )) min)"
      echo "{\"gpus\": \"$G\", \"zero\": \"$z\", \"extra\": \"${xa[*]}\", \"maxlen\": $ML, \"data\": \"$DATA\", \"try\": $try, \"rc\": $rc, \"start\": $t0, \"end\": $t1, \"hours\": $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.3f",(b-a)/3600}')}" > $CK/TRAIN_DONE.json
      [ $rc = 0 ] && { note "RFT train done ($z, $(( (t1 - t0) / 60 )) min): $(ls -d $CK/checkpoint-* | xargs -n1 basename | tr '\n' ' ')"; exit 0; }
      ls -d $CK/checkpoint-* >/dev/null 2>&1 && exit $rc   # died after saving checkpoints: do not silently restart
      [ $z = zero3_offload ] && exit $rc
    done; exit 1;;
  gatepre)
    k=$1; ck=$(ck_k $k)
    [ -z "$ck" ] && { log "gatepre $k: no checkpoint (nothing to gate)"; exit 0; }
    md=$RFT/eval-merged/lm-$ck
    merge_to $CK/$ck $md thinking 1 rftlm-$ck || exit 1
    $PY -B $RFT/make_configs_v16_rft.py formal-config-v16-rft-gate ft16gate/Qwen3-VL-8B-Thinking-RFTlm-$ck $md $CK/$ck "RFT gate candidate $ck (base vision + RFT LM LoRA)" \
      >> $RFT/logs/config-gate-$ck.log 2>&1 || { log "ERROR gate config $ck"; exit 1; }
    log "gatepre $k: $ck merged + config"; exit 0;;
  gate)   # run errors are noted and exit 0 (job DONE) so one broken checkpoint does not skip the final pick; pick uses existing GATE.json only
    k=$1; ck=$(ck_k $k)
    [ -z "$ck" ] && { log "gate $k: no checkpoint -> nothing to do"; exit 0; }
    md=$RFT/eval-merged/lm-$ck; gm=ft16gate/Qwen3-VL-8B-Thinking-RFTlm-$ck; gcfg=$CFGV16G/models/${gm//\//--}.json; out=$RFT/gate/$ck; mkdir -p $out
    RID=v16gate-RFTlm-$ck-E3text
    for try in 1 2; do complete_run runs/v16-rft-gate/$RID && break; log "gate E3 text 300 $ck on $G try $try"
      run_rm $G $RID runs/v16-rft-gate $CFGV16G --exp E3 --model $gm --conditions text; log "gate E3 text $ck rc=$?"; done
    complete_run runs/v16-rft-gate/$RID || { note "RFT gate $ck: E3 text run incomplete -> no GATE.json"; exit 0; }
    if [ ! -f $out/val/DONE ]; then
      log "gate val $ck on $G"
      ( cd $CODE && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
        && $VLLM_PY -B $RFT/sample_rft.py --out $out/val --items $SFT/val_problems.jsonl --config $gcfg --n 1 --chunk 400 ) </dev/null >> $RFT/logs/gate-val-$ck.log 2>&1
      [ -f $out/val/DONE ] || { note "RFT gate $ck: val sampling failed -> no GATE.json"; exit 0; }
    fi
    if [ ! -f $out/genqa/DONE ]; then
      log "gate gsm8k $ck on $G"
      ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
        && mkdir -p $out/genqa && $PY -B $GQ/scripts/run_genqa.py --config $gcfg --merged $md --tasks gsm8k --out $out/genqa ) </dev/null >> $RFT/logs/gate-gsm8k-$ck.log 2>&1
      [ -f $out/genqa/DONE ] || { note "RFT gate $ck: gsm8k failed -> no GATE.json"; exit 0; }
    fi
    $PY -B $RFT/gate_rft.py $ck $CODE/runs/v16-rft-gate/$RID $out/val $out/genqa $out/GATE.json >> $LOG 2>&1 || { note "RFT gate $ck: gate_rft.py error -> no GATE.json"; exit 0; }
    note "RFT gate $ck: $($PY -c "import json;g=json.load(open('$out/GATE.json'));print('PASS' if g['PASS'] else 'FAIL', 'E3text type', g['e3_text']['type'], 'base', g['e3_text_base_same_ids']['type'], 'think', g['e3_text']['think_nonempty'], 'gsm8k', g['gsm8k']['acc'], 'base', g['gsm8k']['base'], 'val', g['val'])")"
    exit 0;;
  finalpre)
    $PY -B $RFT/pick_rft.py >> $LOG 2>&1 || { note "RFT pick: NO checkpoint passed the gate -> no final merge/eval (rft/ckpt/BEST.json)"; exit 1; }
    best=$($PY -c "import json;print(json.load(open('$CK/BEST.json'))['best'])") || exit 1
    # LM-only variant = the gate merge of the best checkpoint (moved, symlink left for the gate config)
    if [ ! -f $MRFTLM/MERGE_MANIFEST.json ]; then
      [ -e $MRFTLM ] && mv $MRFTLM $MRFTLM.incomplete-$(ts)
      merge_to $CK/$best $RFT/eval-merged/lm-$best thinking 1 rftlm-$best || exit 1
      mv $RFT/eval-merged/lm-$best $MRFTLM && ln -s $MRFTLM $RFT/eval-merged/lm-$best
    fi
    # R2 vision + RFT LM: the LM LoRA merged onto merged/thinking-R2 (R2's LM is bitwise base)
    if ! { [ -f $MRFT/MERGE_MANIFEST.json ] && grep -q '"all_checks_pass": true' $MRFT/MERGE_MANIFEST.json; }; then
      [ -e $MRFT ] && mv $MRFT $MRFT.incomplete-$(ts)
      log "CPU merge $best onto R2 -> $MRFT"
      ( export CUDA_VISIBLE_DEVICES=; $R/envs/swift/bin/swift export --model $R2M --adapters $CK/$best --merge_lora true --output_dir $MRFT --device_map cpu \
          --torch_dtype bfloat16 --use_hf true --safe_serialization true ) </dev/null > $RFT/logs/merge-RFT-$best.log 2>&1 || { log "ERROR merge RFT"; exit 1; }
      ( export CUDA_VISIBLE_DEVICES= FT_BASE=$R2M FT_TEXT_ONLY=1; $SWIFT_PY -B $FT/finalize_merge_v12.py $MRFT $CK/$best ) </dev/null > $RFT/logs/finalize-RFT-$best.log 2>&1 \
        || { log "ERROR finalize RFT (rft/logs/finalize-RFT-$best.log)"; exit 1; }
      # finalize copied R2's non-weight files; R2's V_LM_IDENTITY.json (LM == base) is NOT true for RFT -> moved aside, renamed
      [ -f $MRFT/V_LM_IDENTITY.json ] && mv $MRFT/V_LM_IDENTITY.json $MRFT/_swift_export_meta/V_LM_IDENTITY.json.copied-from-R2-not-valid-for-RFT
    fi
    ( export CUDA_VISIBLE_DEVICES=; $SWIFT_PY -B $RFT/check_rft_merge.py $TBASE $R2M $MRFT $MRFTLM $MRFT/RFT_MERGE_CHECK.json ) > $RFT/logs/check-merge-RFT.log 2>&1 \
      || { log "ERROR tensor check (rft/logs/check-merge-RFT.log)"; exit 1; }
    cp $MRFT/RFT_MERGE_CHECK.json $MRFTLM/RFT_MERGE_CHECK.json
    for d in $MRFT $MRFTLM; do $PY -c "
import json; b = json.load(open('$CK/BEST.json'))
json.dump(dict(selected=b['best'], adapter='$CK/' + b['best'], base='$TBASE', vision_from=('$R2M' if '$d' == '$MRFT' else '$TBASE'), selection=b,
               merged_dir='$d', model_id=('$MID' if '$d' == '$MRFT' else '$MIDLM'), config_root='$CFGV16', tensor_check='$d/RFT_MERGE_CHECK.json',
               note='v0.14 RFT: ORIGINAL Qwen3-VL-8B-Thinking + LM LoRA r16 trained on its own shortest correct traces (think + answer); ' + ('vision = R2 (ViT LoRA + merger)' if '$d' == '$MRFT' else 'vision = base (LM-only variant)')),
          open('$d/SELECTED.json', 'w'), indent=1)" || exit 1; done
    $PY -B $RFT/make_configs_v16_rft.py formal-config-v16-rft $MID $MRFT $CK/$best "v0.14 RFT: R2 vision + RFT LM ($best)" >> $RFT/logs/config.log 2>&1 || { log "ERROR config RFT"; exit 1; }
    $PY -B $RFT/make_configs_v16_rft.py formal-config-v16-rft $MIDLM $MRFTLM $CK/$best "v0.14 RFT LM-only: base vision + RFT LM ($best)" >> $RFT/logs/config.log 2>&1 || { log "ERROR config RFTlm"; exit 1; }
    note "RFT final: picked $best -> merged/thinking-RFT (R2 vision + RFT LM) and merged/thinking-RFTlm (base vision + RFT LM), tensor check OK, configs formal-config-v16-rft"
    exit 0;;
  final)
    RID=v16rft-RFT-smoke-E3
    complete_run runs/v16-rft/$RID && exit 0
    run_rm $G $RID runs/v16-rft $CFGV16 --exp E3 --model $MID --limit 20; log "final smoke rc=$?"
    complete_run runs/v16-rft/$RID; exit $?;;
  eval)
    exp=$1; RID=v16rft-RFT-$exp; extra=(); [ $exp = E0 ] && extra=(--conditions img_warehouse_line,text)
    for try in 1 2; do
      log "start $RID on $G try $try"; run_rm $G $RID runs/v16-rft $CFGV16 --exp $exp --model $MID "${extra[@]}"; log "end $RID rc=$?"
      complete_run runs/v16-rft/$RID && exit 0
    done; exit 1;;
  genqa)
    OUT=$GQ/runs/genqa-v16rft-thinking-RFT; slug=${MID//\//--}
    for try in 1 2; do
      log "genqa on $G try $try -> $OUT"
      ( source $R/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$R/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G \
        && mkdir -p $OUT && $PY -B $GQ/scripts/run_genqa.py --config $CFGV16/models/$slug.json --merged $MRFT --tasks mmstar,gsm8k --out $OUT ) \
        </dev/null >> $L12/genqa-v16rft.log 2>&1; log "genqa rc=$?"; [ -f $OUT/DONE ] && exit 0
    done; exit 1;;
  analyze)
    ( cd $CODE && CUDA_VISIBLE_DEVICES= $PY -B $RFT/analyze_rft.py ) </dev/null > $RFT/logs/analyze.log 2>&1; rc=$?
    note "RFT analysis rc=$rc -> ft-v11/rft/analysis/COMPARE.json, COMPARE.md"; exit $rc;;
  *) echo "bad sub $SUB"; exit 2;;
esac
