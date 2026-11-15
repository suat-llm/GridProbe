#!/usr/bin/env python3
"""Maze final tables: dedupe detail CSVs by (model, sample_id), drop smoke runs, board-clustered bootstrap 95% CI (10000 reps, seed 20261015).
Writes maze-v11/final/MAZE_FINAL.md and MAZE_FINAL.json."""
import csv, json, random, sys
from collections import defaultdict
from pathlib import Path
M = Path('/path/to/gridprobe-workdir/maze-v11'); OUT = M / 'final'; OUT.mkdir(exist_ok=True)
REPS = 10000
# (task, metric columns)
SPEC = {'M0': ['success'], 'M12': ['object', 'position', 'joint'], 'M3': ['start', 'type', 'end', 'joint'], 'M4': ['start', 'strict_final_exact', 'strict_trajectory_exact']}
MODEL_ORDER = ['gemini-3.8-flash', 'Qwen3-VL-8B-Thinking', 'ft15/Qwen3-VL-8B-Thinking-R2', 'Qwen3-VL-8B-Instruct', 'Qwen3-VL-32B-Instruct', 'Qwen3-8B']


def load(task):
    rows = {}
    for r in csv.DictReader(open(M / task / 'reports' / f'{task}_detail.csv')):
        if 'smoke' in r['run']:
            continue
        rows[(r['model'], r['sample_id'])] = r   # later run wins (retry rounds)
    return list(rows.values())


def num(x):
    try: return float(x)
    except Exception: return None


def boot(vals_by_board):
    boards = list(vals_by_board); n = len(boards)
    flat = [v for b in boards for v in vals_by_board[b]]
    mean = 100 * sum(flat) / len(flat)
    if n < 2: return mean, mean, mean
    rng = random.Random(20261015); sums = [(sum(vals_by_board[b]), len(vals_by_board[b])) for b in boards]; ms = []
    for _ in range(REPS):
        s = c = 0
        for _ in range(n):
            a, k = sums[rng.randrange(n)]; s += a; c += k
        ms.append(100 * s / c)
    ms.sort(); return mean, ms[int(.025 * REPS)], ms[int(.975 * REPS) - 1]


def cell(rows, metric):
    by = defaultdict(list)
    for r in rows:
        v = num(r.get(metric))
        if v is None: continue
        by[r['sample_id'].split('__')[0]].append(v)
    if not by: return None
    m, lo, hi = boot(by); return dict(mean=round(m, 1), lo=round(lo, 1), hi=round(hi, 1), n=sum(len(v) for v in by.values()))


def fmt(c): return '-' if not c else f"{c['mean']:.1f} [{c['lo']:.1f},{c['hi']:.1f}] n={c['n']}"


res = {}; md = ['# Maze final tables (%; board-clustered bootstrap 95% CI, 10000 reps; deduped per model x sample_id; smoke runs excluded)\n']
for task, metrics in SPEC.items():
    rows = load(task); models = sorted({r['model'] for r in rows}, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))
    conds = sorted({r['condition'] for r in rows}); res[task] = {}
    for met in metrics:
        md.append(f'\n## {task} {met}\n'); md.append('| model | ' + ' | '.join(conds) + ' |'); md.append('|---|' + '---|' * len(conds))
        for m in models:
            line = []
            for c in conds:
                x = cell([r for r in rows if r['model'] == m and r['condition'] == c], met)
                res[task].setdefault(met, {}).setdefault(m, {})[c] = x; line.append(fmt(x))
            md.append(f'| {m} | ' + ' | '.join(line) + ' |')
    # truncation (output budget exhausted) per model x condition
    md.append(f'\n### {task} truncated share (%) / median output tokens\n'); md.append('| model | ' + ' | '.join(conds) + ' |'); md.append('|---|' + '---|' * len(conds))
    for m in models:
        line = []
        for c in conds:
            rs = [r for r in rows if r['model'] == m and r['condition'] == c]
            if not rs: line.append('-'); continue
            tr = 100 * sum(int(r['truncated'] or 0) for r in rs) / len(rs); ot = sorted(num(r['output_tokens']) or 0 for r in rs)[len(rs) // 2]
            line.append(f'{tr:.1f} / {int(ot)}')
            res[task].setdefault('_trunc', {}).setdefault(m, {})[c] = dict(truncated=round(tr, 1), median_tokens=int(ot), n=len(rs))
        md.append(f'| {m} | ' + ' | '.join(line) + ' |')
    # M12 by size for position; M3 by gold_type for type; M4 by horizon
    split = {'M12': ('size', 'position'), 'M4': ('h', 'strict_final_exact'), 'M0': ('size', 'success'), 'M3': ('gold_type', 'type')}[task]
    keys = sorted({r[split[0]] for r in rows}, key=lambda k: (len(k), k))
    md.append(f'\n### {task} {split[1]} by {split[0]} (point estimate only)\n'); md.append('| model | condition | ' + ' | '.join(keys) + ' |'); md.append('|---|---|' + '---|' * len(keys))
    for m in models:
        for c in conds:
            rs = [r for r in rows if r['model'] == m and r['condition'] == c]
            if not rs: continue
            cells = []
            for k in keys:
                s = [num(r[split[1]]) for r in rs if r[split[0]] == k and num(r[split[1]]) is not None]
                cells.append(f'{100 * sum(s) / len(s):.0f} (n={len(s)})' if s else '-')
            md.append(f'| {m} | {c} | ' + ' | '.join(cells) + ' |')
(OUT / 'MAZE_FINAL.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); (OUT / 'MAZE_FINAL.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md)[:200000])
