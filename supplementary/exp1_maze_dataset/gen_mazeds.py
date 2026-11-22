#!/usr/bin/env python3
"""gp1118 experiment 1 (advisor answers 2026-11-18 深夜版): maze-dataset 9x9 mazes -> boards for M0 / M12 / M3.
Library: maze-dataset 1.4.2 (muutils 0.8.12). MazeDatasetConfig(grid_n=4, maze_ctor=gen_dfs, default endpoint_kwargs = library
default random start/end), seed 20261118. Lattice node (r,c) -> board cell (2r+2, 2c+2) 1-based; walls occupy cells; 9x9 incl. border.
The first 150 mazes (library order) with start != end and a unique layout are kept; shortest path L is NOT controlled.
  M0  150 boards: player = library start, exit = library end, cap = 3L (paper maze rule); reference = BFS shortest path.
  M12 the first 60 M0 boards x 2 dots = 120 dots, 30 per class (wall/floor/exit/player), class pairs 6 x 10 boards.
      Wall and floor dots only on interior mixed-parity cells ((r+c) odd, 2<=r,c<=8): (odd,odd) cells are always wall and
      (even,even) cells always floor in this format, so a dot there would give the answer away (advisor item 2).
      Player / exit dots sit on the player / exit cell as usual.
  M3  all 150 boards, one item each, types walk/wall/exit 50 each, actions cycled U/D/L/R (next feasible action if the
      assigned one is impossible); the player is moved to a random floor cell that gives the required type (exit unchanged).
Usage: gen_mazeds.py OUT_DIR
"""
import json, random, sys, hashlib
from collections import Counter
from pathlib import Path
from maze_dataset import MazeDatasetConfig, MazeDataset, LatticeMazeGenerators
from maze_engine import Maze, layout_hash, DIRS, quadrant
import importlib.metadata as md

SEED, N_M0, N_M12, OUT = 20261118, 150, 60, Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
cfg = MazeDatasetConfig(name='gp1118', grid_n=4, n_mazes=400, maze_ctor=LatticeMazeGenerators.gen_dfs, seed=SEED)
ds = MazeDataset.from_config(cfg, load_local=False, do_download=False, save_local=False, verbose=False)
CH = {'#': '#', ' ': '_', 'S': '@', 'E': '.', 'X': '_'}
seen, boards, rep = set(), [], Counter()
for k, mz in enumerate(ds):
    if tuple(mz.start_pos) == tuple(mz.end_pos): rep['same_start_end'] += 1; continue
    rows = [''.join(CH[ch] for ch in line) for line in mz.as_ascii().splitlines()]
    assert len(rows) == 9 and all(len(r) == 9 for r in rows)
    M = Maze(rows); L, ref = M.shortest()
    assert L == 2 * (len(mz.solution) - 1), (k, L, len(mz.solution))   # one lattice edge = 2 cells
    assert M.player == (2 * mz.start_pos[0] + 2, 2 * mz.start_pos[1] + 2) and M.exit == (2 * mz.end_pos[0] + 2, 2 * mz.end_pos[1] + 2)
    lh = layout_hash(rows)
    if lh in seen: rep['duplicate_layout'] += 1; continue
    seen.add(lh)
    boards.append(dict(board_id=f'D0B{len(boards) + 1:04d}', task='M0', n=9, m=9, rows=rows, player=list(M.player), exit=list(M.exit),
                       shortest=L, reference=ref, cap=3 * L, bucket=('le8' if L <= 8 else '10to16' if L <= 16 else 'ge18'),
                       layout_hash=lh, quadrant=quadrant(rows), n_floor=sum(r.count('_') for r in rows) + 2,
                       generation=dict(library='maze-dataset', version=md.version('maze-dataset'), grid_n=4, maze_ctor='gen_dfs',
                                       seed=SEED, dataset_index=k, start_pos=list(map(int, mz.start_pos)), end_pos=list(map(int, mz.end_pos)))))
    if len(boards) == N_M0: break
assert len(boards) == N_M0
rng = random.Random(SEED + 12)
# ---- M12
pairs = [('wall', 'floor'), ('wall', 'exit'), ('wall', 'player'), ('floor', 'exit'), ('floor', 'player'), ('exit', 'player')]
m12 = []
for i, b in enumerate(boards[:N_M12]):
    rows = b['rows']; cats = pairs[i % 6]
    mixed = [(r, c) for r in range(2, 9) for c in range(2, 9) if (r + c) % 2 == 1]
    cand = {'wall': [p for p in mixed if rows[p[0] - 1][p[1] - 1] == '#'], 'floor': [p for p in mixed if rows[p[0] - 1][p[1] - 1] == '_'],
            'exit': [tuple(b['exit'])], 'player': [tuple(b['player'])]}
    dots = []
    for cat in cats:
        p = rng.choice(cand[cat]); dots.append(dict(category=cat, dot=list(p), parity='mixed' if sum(p) % 2 else 'even'))
    m12.append(dict(b, board_id=b['board_id'].replace('D0B', 'D12B'), task='M12', dots=dots))
assert Counter(d['category'] for x in m12 for d in x['dots']) == Counter({c: 30 for c in ('wall', 'floor', 'exit', 'player')})
# ---- M3
m3 = []
for i, b in enumerate(boards):
    typ = ('walk', 'wall', 'exit')[i % 3]; want = 'UDLR'[(i // 3) % 4]
    M = Maze(b['rows']); ex = tuple(b['exit']); floor = [(r, c) for r in range(1, 10) for c in range(1, 10) if (r, c) not in M.walls and (r, c) != ex]
    for a in want + ''.join(x for x in 'UDLR' if x != want):
        ok = [p for p in floor if M.step(p, a)[1] == typ]
        if ok: break
    else: raise RuntimeError(b['board_id'])
    p = rng.choice(ok); end, t = M.step(p, a); assert t == typ
    rows = [list(r.replace('@', '_')) for r in b['rows']]; rows[p[0] - 1][p[1] - 1] = '@'; rows = [''.join(r) for r in rows]
    M2 = Maze(rows); L, ref = M2.shortest()
    m3.append(dict(board_id=b['board_id'].replace('D0B', 'D3B'), task='M3', n=9, m=9, rows=rows, player=list(p), exit=list(ex), start=list(p),
                   end=list(end), action=a, type=typ, assigned_action=want, shortest=L, reference=ref, layout_hash=b['layout_hash'],
                   quadrant=quadrant(rows), n_floor=b['n_floor'], wall_interior=(typ == 'wall' and 1 < end[0] < 9 and 1 < end[1] < 9) if typ == 'wall' else None,
                   generation=dict(b['generation'], m3_seed=SEED + 12, source_board=b['board_id'])))
wl = lambda p, rs: (OUT / p).write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in rs))
wl('boards_M0.jsonl', boards); wl('boards_M12.jsonl', m12); wl('boards_M3.jsonl', m3)
Ls = [b['shortest'] for b in boards]
report = dict(kept=len(boards), skipped=dict(rep), L_mean=sum(Ls) / len(Ls), L_median=sorted(Ls)[len(Ls) // 2], L_max=max(Ls), L_min=min(Ls),
              L_groups=Counter(b['bucket'] for b in boards), pilot_first20_L=Ls[:20],
              m3_types=Counter(x['type'] for x in m3), m3_actions=Counter(x['action'] for x in m3), m3_action_changed=sum(x['action'] != x['assigned_action'] for x in m3),
              m12_classes=Counter(d['category'] for x in m12 for d in x['dots']), m12_wall_floor_parity=Counter(d['parity'] for x in m12 for d in x['dots'] if d['category'] in ('wall', 'floor')))
(OUT / 'gen_report.json').write_text(json.dumps(report, indent=1, default=dict) + '\n'); print(json.dumps(report, default=dict))
