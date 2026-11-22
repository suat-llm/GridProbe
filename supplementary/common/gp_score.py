#!/usr/bin/env python3
"""gp1118 scorer for runner outputs (Sokoban E12/E3/E0 via runtime.schemas.score = the paper's strict scorer; maze M0/M12/M3 via the
maze-v11 rules). repeat 0 only (raw/*.json at the run root). CIs: 95 % bootstrap over boards (10,000, seed 20261015), as the paper.
usage: gp_score.py CODE_DIR OUT_JSON RUN_DIR [RUN_DIR ...] [--pair A:B ...] [--items ITEMS_CSV]   (pairs: run-dir basenames, diff = B - A on shared items;
       --items also writes one row per scored item: run, model, ids, condition, metrics, size n, maze shortest path L / bucket, E4 steps h)
Metrics: E12 object (P1) / position (P2) / joint; E3 type (P3) / start / joint; E4 strict_final_exact (P4) / strict_trajectory_exact; E0 success; M12 object / position; M3 type; M0 success.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
code = Path(sys.argv[1]); sys.path.insert(0, str(code)); sys.path.insert(0, str(code / 'shared'))
from runtime import schemas as S
args = sys.argv[3:]; items_csv = None
if '--items' in args: i = args.index('--items'); items_csv = args[i + 1]; del args[i:i + 2]
pairs = [a.split(':') for a in args[args.index('--pair') + 1:]] if '--pair' in args else []
runs = [Path(a) for a in (args[:args.index('--pair')] if '--pair' in args else args)]
REPS, SEED = 10000, 20261015


def load(task):
    idx = {json.loads(l)['sample_id']: json.loads(l) for l in open(code / f'data/private/{task}-index.jsonl')}
    ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(code / f'data/private/{task}-answers.jsonl')}
    return idx, ans


def maze_score(task, ix, gold, resp):
    sys.path.insert(0, str(code.parent))
    from maze_engine import Maze, displaced
    p = S.parse_response(resp); a = p['answer'] if isinstance(p['answer'], dict) else {}
    if task == 'M12':
        o = a.get('object'); o = {'goal': 'exit', 'ground': 'floor', 'target': 'exit'}.get(o.strip().lower(), o.strip().lower()) if isinstance(o, str) else None
        pos = S.position(a.get('position')); return dict(object=int(o == gold['object']), position=int(pos == tuple(gold['position'])))
    if task == 'M3':
        t = a.get('type'); t = t.strip().lower() if isinstance(t, str) else None
        st, en = S.position(a.get('start')), S.position(a.get('end'))
        return dict(type=int(t == gold['type']), start=int(st == tuple(gold['start'])), end=int(en == tuple(gold['end'])),
                    joint=int(t == gold['type'] and st == tuple(gold['start']) and en == tuple(gold['end'])))
    seq = S.actions(a.get('actions')); M = Maze(ix['rows']); pos = M.player; ok = 0
    if seq:
        for k, c in enumerate(seq[:ix['cap']]):
            pos, _ = M.step(pos, c)
            if pos == M.exit: ok = 1; break
    return dict(success=ok, truncated=int(bool(p['truncated'])), no_answer=int(seq is None))


def boot(vals, groups):
    by = defaultdict(list)
    for v, g in zip(vals, groups): by[g].append(v)
    keys = list(by); rng = random.Random(SEED); n = len(keys); est = []
    for _ in range(REPS):
        tot = cnt = 0
        for _ in range(n):
            b = by[keys[rng.randrange(n)]]; tot += sum(b); cnt += len(b)
        est.append(tot / cnt)
    est.sort(); return est[int(.025 * REPS)], est[int(.975 * REPS) - 1]


METRICS = {'E12': ('object', 'position', 'joint'), 'E3': ('type', 'start', 'joint'), 'E0': ('success',), 'M12': ('object', 'position'),
           'M3': ('type', 'start', 'joint'), 'M0': ('success', 'truncated', 'no_answer'),
           'E4': ('strict_final_exact', 'strict_trajectory_exact')}  # P4 = strict_final_exact (paper 43.1 for Thinking image_ruler)
res, per = [], {}
for rd in runs:
    man = json.load(open(rd / 'run-manifest.json')); task = man['plan']['task']; idx, ans = load(task)
    items = {}
    for f in (rd / 'raw').glob('*.json'):
        r = json.load(open(f)); sid = r['sample_id']; ix = idx[sid]
        sc = maze_score(task, ix, ans[sid], r) if task.startswith('M') else S.score(task, ans[sid], ix, r)
        items[sid] = dict(sc, cond=ix['condition']['name'], board=ix.get('board_id', sid.split('C')[0]), truncated_flag=int(bool(r.get('truncated'))))
        items[sid].update(_n=ix.get('n'), _L=ix.get('shortest'), _bucket=ix.get('bucket'), _h=ix.get('h'), _case=ix.get('base_case_id'), _model=man.get('model_id') or man['plan'].get('model_id'))
    per[rd.name] = (task, items)
    for cond in sorted({v['cond'] for v in items.values()}):
        sel = [v for v in items.values() if v['cond'] == cond]
        for m in METRICS[task]:
            vals = [int(v[m]) for v in sel]; lo, hi = boot(vals, [v['board'] for v in sel])
            res.append(dict(run=rd.name, task=task, condition=cond, metric=m, n=len(vals), acc=sum(vals) / len(vals), lo=lo, hi=hi))
        res.append(dict(run=rd.name, task=task, condition=cond, metric='truncated(out of budget)', n=len(sel), acc=sum(v['truncated_flag'] for v in sel) / len(sel), lo=None, hi=None))
for a, b in pairs:
    ta, A = per[a]; tb, B = per[b]
    for cond in sorted({v['cond'] for v in A.values()}):
        common = [s for s in A if A[s]['cond'] == cond and s in B]
        if not common: continue
        for m in METRICS[ta]:
            d = [int(B[s][m]) - int(A[s][m]) for s in common]; lo, hi = boot(d, [A[s]['board'] for s in common])
            res.append(dict(run=f'{b} - {a}', task=ta, condition=cond, metric=m, n=len(d), acc=sum(d) / len(d), lo=lo, hi=hi))
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
if items_csv:
    import csv
    with open(items_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['run', 'model', 'task', 'sample_id', 'base_case_id', 'board_id', 'condition', 'size_n', 'maze_L', 'maze_bucket', 'e4_steps_h', 'metric', 'value', 'truncated'])
        for rn, (task, items) in per.items():
            for sid, v in sorted(items.items()):
                for m in METRICS[task]:
                    w.writerow([rn, v['_model'], task, sid, v['_case'], v['board'], v['cond'], v['_n'], v['_L'], v['_bucket'], v['_h'], m, int(v[m]), v['truncated_flag']])
for r in res:
    ci = f"[{100 * r['lo']:.1f},{100 * r['hi']:.1f}]" if r['lo'] is not None else ''
    print(f"{r['run']:42s} {r['condition']:22s} {r['metric']:26s} n={r['n']:4d} {100 * r['acc']:6.1f} {ci}")
