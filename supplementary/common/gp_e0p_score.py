#!/usr/bin/env python3
"""gp1118 E0-plus (interactive K=3) scorer for runs that were split into parts: merges episodes/<case>.json across part dirs (a finished
status wins over a stale ACTIVE copy left in the source dir of a split), success = status SOLVED. CIs and paired differences use the
paper's runtime.statistics (board-clustered bootstrap, 10,000, seed 20261015).
usage: gp_e0p_score.py CODE_DIR OUT_JSON --set NAME=DIR[,DIR...] [--set ...] [--pair A:B ...] [--items CSV]   (diff = B - A on shared cases)"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('code'); ap.add_argument('out'); ap.add_argument('--set', action='append', default=[]); ap.add_argument('--pair', action='append', default=[]); ap.add_argument('--items')
a = ap.parse_args(); sys.path.insert(0, a.code)
from runtime.statistics import grouped, paired
sets, res = {}, dict(sets={}, pairs={})
for s in a.set:
    name, dirs = s.split('=', 1); ep = {}
    for d in dirs.split(','):
        for f in sorted(Path(d).glob('episodes/*.json')):
            e = json.loads(f.read_text()); old = ep.get(f.stem)
            if old is None or old['status'] == 'ACTIVE' or e['status'] != 'ACTIVE': ep[f.stem] = e
    rows = [dict(base_case_id=e['base_case_id'], board_id=e['board_id'], n=int(e['n']), condition=name, success=int(e['status'] == 'SOLVED'),
                 status=e['status'], turns=len(e['turns'])) for e in ep.values()]
    sets[name] = rows; g = grouped(rows, 'success')['ALL']; bn = grouped(rows, 'success', 'n')
    res['sets'][name] = dict(cases=len(rows), status=dict(Counter(r['status'] for r in rows)), success=g, by_size={k: v for k, v in bn.items()})
    print(f"{name:28s} cases={len(rows):3d} success={100 * g['mean']:.1f} [{100 * g['low']:.1f},{100 * g['high']:.1f}] status={dict(Counter(r['status'] for r in rows))}")
for p in a.pair:
    A, B = p.split(':'); common = {r['base_case_id'] for r in sets[A]} & {r['base_case_id'] for r in sets[B]}
    rows = [r for r in sets[A] + sets[B] if r['base_case_id'] in common]
    d = paired(rows, {B: 1, A: -1}, 'success'); res['pairs'][f'{B} - {A}'] = dict(d, cases=len(common))
    print(f"{B} - {A}: n={len(common)} diff={100 * d['mean']:.1f} [{100 * d['low']:.1f},{100 * d['high']:.1f}]")
Path(a.out).write_text(json.dumps(res, indent=1))
if a.items:
    import csv
    with open(a.items, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['set', 'base_case_id', 'board_id', 'size_n', 'status', 'success', 'turns_played'])
        for name, rows in sets.items():
            for r in sorted(rows, key=lambda r: r['base_case_id']): w.writerow([name, r['base_case_id'], r['board_id'], r['n'], r['status'], r['success'], r['turns']])
