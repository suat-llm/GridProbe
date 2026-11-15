"""E0-SFT vs base vs R2 on formal E0 / E3 (and E4 if present), formal scorer, paired on the sample ids E0-SFT has. Per repeat."""
import json, glob, sys, collections
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
B = 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking'
RUNS = {'E0': {'base': [B + '-E0'] + [B + f'-E0-p{i}' for i in range(1, 8)], 'R2': ['code-v11/runs/v12-ft/v12ft-R2-E0'], 'E0SFT': ['code-v11/runs/v12-ft/v12ft-E0SFT-E0']},
        'E3': {'base': [B + '-E3'], 'R2': ['code-v11/runs/v12-ft/v12ft-R2-E3'], 'E0SFT': ['code-v11/runs/v12-ft/v12ft-E0SFT-E3']},
        'E4': {'base': [B + '-E4', 'code-v11/runs/v11/v11-Qwen--Qwen3-VL-8B-Thinking-E4text-32k'], 'R2': ['code-v11/runs/v12-ft/v12ft-R2-E4'], 'E0SFT': ['code-v11/runs/v12-ft/v12ft-E0SFT-E4']}}
MET = {'E0': ('success',), 'E3': ('type', 'start', 'joint'), 'E4': ('strict_final_exact',)}
tasks = sys.argv[1:] or ['E0', 'E3']
for task in tasks:
    pub, ix, truth = load_task(task); cond = {q['sample_id']: q['condition']['name'] for q in pub}
    allrec = {}
    for m, ds in RUNS[task].items():
        rec = {}
        for d in ds:
            for p in glob.glob(str(R / d / '**/raw/*.json'), recursive=True):
                r = json.load(open(p)); sid = r['sample_id']
                if sid not in truth: continue
                key = (sid, r.get('repeat', 0))
                if task == 'E4' and m == 'base' and 'E4text-32k' not in d and cond[sid].startswith('text'): continue   # base E4 text: 32k rerun only
                rec[key] = r
        allrec[m] = rec
    ids = {k for k in allrec['E0SFT']}
    print(f'##### {task}  E0SFT records {len(ids)}')
    for m, rec in allrec.items():
        g = collections.defaultdict(list)
        for k in sorted(ids):
            if k in rec: g[(cond[k[0]], k[1])].append(score(task, truth[k[0]], ix[k[0]], rec[k]))
        for (c, rp), v in sorted(g.items()):
            print(f'{m:6s} {c:22s} rep{rp} n={len(v):4d} ' + ' '.join(f'{mt}={100*sum(int(bool(s.get(mt))) for s in v)/len(v):5.1f}' for mt in MET[task]))
