"""v12 quick summary (formal scorer runtime.schemas.score, repeat 0 only) of a v12-ft model vs its base formal runs.
E12: per condition position / joint accuracy; E3: type/start/joint per modality; E4: strict_final_exact per modality; E0: success per condition;
thinking chars median per modality. Usage: ft_quick_v12.py KEY(IA|IB|R1|R1b) OUT_JSON"""
import json, glob, sys, statistics, collections
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
k, out = sys.argv[1], sys.argv[2]
BASE = {'IA': 'Qwen--Qwen3-VL-8B-Instruct', 'IB': 'Qwen--Qwen3-VL-8B-Instruct', 'R1': 'Qwen--Qwen3-VL-8B-Thinking', 'R1b': 'Qwen--Qwen3-VL-8B-Thinking', 'R2': 'Qwen--Qwen3-VL-8B-Thinking'}[k]
res = {}
for task, metric in (('E12', 'joint'), ('E3', 'type'), ('E4', 'strict_final_exact'), ('E0', 'success')):
    pub, ix, truth = load_task(task); cond = {q['sample_id']: q['condition']['name'] for q in pub}
    for tag, d in (('ft', R / f'code-v11/runs/v12-ft/v12ft-{k}-{task}'), ('base', R / f'code/runs/formal/formal-{BASE}-{task}')):
        if not d.exists(): continue
        recs = {}
        for p in glob.glob(str(d / '**/raw/*.json'), recursive=True):
            r = json.load(open(p))
            if r.get('repeat', 0) == 0: recs[r['sample_id']] = r
        g = collections.defaultdict(list)
        for sid, r in recs.items():
            if sid not in truth: continue
            s = score(task, truth[sid], ix[sid], r); c = cond[sid]
            g[c].append((s, len(r.get('thinking') or '')))
        res.setdefault(task, {})[tag] = {c: dict(n=len(v), **{m: round(100 * sum(int(bool(s.get(m))) for s, _ in v) / len(v), 1) for m in
                                                       ({'E12': ('joint', 'position', 'object'), 'E3': ('type', 'start', 'joint'), 'E4': ('strict_final_exact', 'start'), 'E0': ('success',)}[task])},
                                              median_think=statistics.median(t for _, t in v)) for c, v in sorted(g.items())}
json.dump(res, open(out, 'w'), indent=1)
for task, d in res.items():
    for tag, cs in d.items():
        print(task, tag, '; '.join(f"{c}: " + ' '.join(f"{m}={v}" for m, v in x.items() if m not in ('n',)) for c, x in cs.items()))
