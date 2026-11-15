"""Smoke verdict: rc, peak GPU memory (MiB, from memlog), loss trend (logging.jsonl). Exit 0 = OK.
Usage: smoke_check.py OUT_DIR MEMLOG RC LIMIT_MIB [JOB_LOG]"""
import json, os, re, sys
out, memlog, rc, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
peak = {}
for l in open(memlog) if os.path.exists(memlog) else []:
    p = [x.strip() for x in l.split(',')]
    if len(p) == 2 and p[1].isdigit(): peak[p[0]] = max(peak.get(p[0], 0), int(p[1]))
loss = []
lj = os.path.join(out, 'logging.jsonl')
for l in open(lj) if os.path.exists(lj) else []:
    try: j = json.loads(l)
    except ValueError: continue
    if 'loss' in j and 'eval_loss' not in j: loss.append(float(j['loss']))
if not loss and len(sys.argv) > 5 and os.path.exists(sys.argv[5]):   # fallback: trainer stdout dicts
    loss = [float(x) for x in re.findall(r"'loss': '?([0-9.]+)", open(sys.argv[5], errors='replace').read())]
k = max(1, min(5, len(loss) // 3))
first, last = (sum(loss[:k]) / k, sum(loss[-k:]) / k) if loss else (None, None)
ok_mem = bool(peak) and max(peak.values()) < limit
ok_loss = len(loss) >= 6 and last < first
v = dict(rc=rc, peak_mib=peak, limit_mib=limit, mem_ok=ok_mem, n_loss=len(loss), loss_first=first, loss_last=last, loss=loss, loss_decreasing=ok_loss,
         ok=rc == 0 and ok_mem and ok_loss)
json.dump(v, open(os.path.join(out, 'SMOKE_VERDICT.json'), 'w'), indent=1); print(json.dumps({k2: v[k2] for k2 in v if k2 != 'loss'}))
sys.exit(0 if v['ok'] else 1)
