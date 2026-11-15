"""smoke_check.py RUNS_DIR -- every smoke run (5 items per task) must be complete, parse (no INVALID_JSON / NO_FINAL /
TRUNCATED) and score; writes RUNS_DIR/SMOKE.json; exit 0 only if all pass."""
import json, sys
from pathlib import Path
import score as SC
runs = Path(sys.argv[1]); out = {}; ok = True
for t in SC.TASKS:
    dirs = [str(p.parent) for p in runs.glob(f'*-{t}/run-manifest.json')]
    det, summ = SC.score_runs(t, dirs, root=runs)
    errs = [d['parse_error'] for d in det if d['parse_error']]
    main = {k: v for k, v in (summ[0] if summ else {}).items() if k not in ('group',)}
    out[t] = dict(rows=len(det), parse_errors=errs, first_group=main)
    ok &= len(det) == 5 and not errs
out['passed'] = ok
(runs / 'SMOKE.json').write_text(json.dumps(out, indent=1, default=str) + '\n'); print(json.dumps(out, default=str)); sys.exit(0 if ok else 1)
