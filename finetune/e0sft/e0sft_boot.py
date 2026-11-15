"""Paired bootstrap (repeat 0, resample base cases = boards, 10000 reps, seed 20261015): E0-SFT minus base / minus R2."""
import json, glob, sys, collections, random
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
B = 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking'
RUNS = {'E0': {'base': [B + '-E0'] + [B + f'-E0-p{i}' for i in range(1, 8)], 'R2': ['code-v11/runs/v12-ft/v12ft-R2-E0'], 'E0SFT': ['code-v11/runs/v12-ft/v12ft-E0SFT-E0']},
        'E3': {'base': [B + '-E3'], 'R2': ['code-v11/runs/v12-ft/v12ft-R2-E3'], 'E0SFT': ['code-v11/runs/v12-ft/v12ft-E0SFT-E3']}}
MET = {'E0': 'success', 'E3': 'type'}
for task in ('E0', 'E3'):
    pub, ix, truth = load_task(task); q = {x['sample_id']: x for x in pub}
    S = {}
    for m, ds in RUNS[task].items():
        S[m] = {}
        for d in ds:
            for p in glob.glob(str(R / d / '**/raw/*.json'), recursive=True):
                r = json.load(open(p))
                if r.get('repeat', 0) == 0 and r['sample_id'] in truth: S[m][r['sample_id']] = int(bool(score(task, truth[r['sample_id']], ix[r['sample_id']], r).get(MET[task])))
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for sid in S['E0SFT']:
        if all(sid in S[m] for m in S):
            by[q[sid]['condition']['name']][q[sid].get('base_case_id', sid)].append(sid)
    for c, cl in sorted(by.items()):
        keys = sorted(cl); rng = random.Random(20261015)
        for ref in ('base', 'R2'):
            d0 = [sum(S['E0SFT'][s] - S[ref][s] for s in cl[k]) for k in keys]; n0 = [len(cl[k]) for k in keys]
            obs = 100 * sum(d0) / sum(n0); bs = []
            for _ in range(10000):
                idx = [rng.randrange(len(keys)) for _ in keys]; bs.append(100 * sum(d0[i] for i in idx) / sum(n0[i] for i in idx))
            bs.sort(); print(f'{task} {MET[task]:7s} {c:20s} E0SFT-{ref:4s} {obs:+6.1f}  95%CI [{bs[249]:+.1f}, {bs[9749]:+.1f}]  n={sum(n0)}')
