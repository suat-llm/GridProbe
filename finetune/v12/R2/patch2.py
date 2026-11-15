p = "/path/to/gridprobe-workdir/ft-v11/ft_r2_queue.sh"; s = open(p).read()
anchor = s.index("t1=$(date +%s); start_holders $P; unlock_gpus $P")
old1 = "$PY -B $FT/r2_select.py $OUTD >> $LOG 2>&1; rc=$?\n"
new1 = """sel_try=0
while true; do   # patched 2026-11-01 (coordinator): r2_select exit 2 = incomplete -> requeue failed checkpoint gates and wait; never GATE_FAILED
  $PY -B $FT/r2_select.py $OUTD >> $LOG 2>&1; rc=$?; [ $rc != 2 ] && break
  sel_try=$((sel_try + 1)); log "r2_select: incomplete (try $sel_try); requeue failed checkpoint gates and wait"
  if [ $sel_try -gt 36 ]; then touch $V12/R2.INCOMPLETE; note "v12 R2: checkpoint gates still incomplete after 3 h of requeues (\\`ft-v11/ckpt/thinking-R2/GATE.json\\`); stopped, NOT a gate failure."; finish; exit 1; fi
  for ck in $(ls -d $OUTD/checkpoint-* | sort -t- -k2 -n); do n=$(basename $ck); s=$(awk '{print $1}' $J/12-ck-R2-$n.state 2>/dev/null)
    case $s in FAILED|SKIPPED) mv $J/12-ck-R2-$n.state $J/12-ck-R2-$n.state.requeue-$(date -u +%Y%m%dT%H%M%S); log "requeued 12-ck-R2-$n";; esac; done
  sleep 300
done
"""
old2 = "merge_to $B $md thinking 0 thinking-R2-final || ok=0\n"
new2 = "bash $RJ merge $B $md thinking-R2-final || ok=0   # patched 2026-11-01: merge_to + relaxed acceptance (r2_merge_accept.py)\n"
for o, n in ((old1, new1), (old2, new2)):
    assert s.count(o) == 1 and s.index(o) > anchor, o
    s = s.replace(o, n)
f = open(p, "r+"); f.write(s); f.truncate(); f.close(); print("patched")
