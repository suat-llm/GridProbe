"""gen_boards.py -- deterministic board generation for M_maze (M0 / M12 / M3 / M4). Rebuilt from 迷宫对照实验手册.md §2.

Procedure per slot (fixed seeds, SHA-256 derived like the Sokoban builder runtime/dataset.derived_seed):
  random interior walls (ratio drawn per attempt) -> reachability check (every floor cell connected, exit reachable)
  -> player placed in the slot's target quadrant -> exit placed by shortest-path target (M0 bucket) or constraint
  -> wall-layout dedupe within each task (as the Sokoban builder; 6x6 boards have only a few hundred connected layouts at
     these wall ratios, so cross-task reuse of a wall layout is allowed and reported, as is overlap with Sokoban v11 layouts).
Outputs data/boards_M0.jsonl, data/boards_M12.jsonl, data/boards_M3.jsonl, data/boards_M4.jsonl, data/gen_report.json.
Usage: python gen_boards.py [--sokoban-index DIR (code-v11/data/private)]
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from maze_engine import Maze, rows_of, layout_hash, quadrant, cell_quad, DIRS, ORDER

PROTOCOL = 'sokostate-maze-v11-1'
SEEDS = {'M0': 20261102, 'M12': 20261103, 'M3': 20261104, 'M4': 20261105, 'M4seq': 20261106}
QUADS = ('TL', 'TR', 'BL', 'BR')
WALL_RATIOS = {'M0': (0.2, 0.3), 'M12': (0.1, 0.2), 'M3': (0.1, 0.2), 'M4': (0.1, 0.2)}   # M12/M3/M4 = Sokoban E12/E3/E4 choice
MAX_ATTEMPTS = 20000
LENGTHS = (5, 10, 15, 20)


def derived_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'big')


def buckets(n):
    """Shortest-path buckets, s = interior side n-2: short [2, s-1], mid [s, 2s-3], long [2s-2, 3s-3]."""
    s = n - 2
    return {'short': (2, s - 1), 'mid': (s, 2 * s - 3), 'long': (2 * s - 2, 3 * s - 3)}


def random_walls(n, wr, rng):
    inner = [(r, c) for r in range(2, n) for c in range(2, n)]
    w = set(rng.sample(inner, round(wr * len(inner))))
    border = {(r, c) for r in range(1, n + 1) for c in range(1, n + 1) if r in (1, n) or c in (1, n)}
    floor = [x for x in inner if x not in w]
    return border | w, floor


def connected(n, walls, floor):
    if len(floor) < 4: return False
    M = Maze(rows_of(n, walls, floor[0], floor[1]))
    return len(M.dist_from(floor[0])) == len(floor)


def in_quad(cells, q, n):
    return [x for x in cells if cell_quad(x, n) == q]


class Gen:
    def __init__(self):
        self.seen = set(); self.report = Counter()

    def accept(self, rows):
        lh = layout_hash(rows)
        if lh in self.seen: return None
        self.seen.add(lh); return lh

    def attempts(self, task, *slot):
        for attempt in range(MAX_ATTEMPTS):
            seed = derived_seed(PROTOCOL, SEEDS[task], task, *slot, attempt)
            yield attempt, seed, random.Random(seed)
        raise RuntimeError(f'{task} slot {slot}: {MAX_ATTEMPTS} attempts exhausted')

    def base(self, task, n, rng, reason):
        wr = rng.choice(WALL_RATIOS[task]); walls, floor = random_walls(n, wr, rng)
        if not connected(n, walls, floor): self.report[f'{task}:DISCONNECTED_FLOOR'] += 1; return None
        return wr, walls, floor

    def record(self, task, bid, n, rows, wr, seed, attempt, slot, **extra):
        M = Maze(rows); L, ref = M.shortest()
        return dict(board_id=bid, task=task, n=n, m=n, rows=rows, player=list(M.player), exit=list(M.exit), shortest=L, reference=ref,
                    wall_ratio=wr, layout_hash=layout_hash(rows), quadrant=quadrant(rows), n_floor=sum(r.count('_') for r in rows) + 2,
                    generation=dict(protocol=PROTOCOL, base_seed=SEEDS[task], seed=seed, attempt=attempt, slot=slot), **extra)

    # ------------------------------------------------------------------ M0: size x shortest-path bucket, 25 boards each
    def m0(self):
        self.seen = set()
        boards = []
        for n in (6, 8, 10):
            for bi, (bname, (lo, hi)) in enumerate(buckets(n).items()):
                cell_no = 3 * (n - 6) // 2 + bi          # 0..8: rotates which quadrant gets the 7th board -> 57/56/56/56 overall
                for i in range(25):
                    target_L = lo + i % (hi - lo + 1); q = QUADS[(i + cell_no) % 4]
                    for attempt, seed, rng in self.attempts('M0', n, bname, i):
                        b = self.base('M0', n, rng, 'M0')
                        if not b: continue
                        wr, walls, floor = b
                        pcs = in_quad(floor, q, n)
                        if not pcs: self.report['M0:NO_PLAYER_CELL_IN_QUADRANT'] += 1; continue
                        p = rng.choice(pcs); d = Maze(rows_of(n, walls, floor[0], p)).dist_from(p)
                        ex = sorted(c for c, v in d.items() if v == target_L)
                        if not ex: self.report['M0:NO_EXIT_AT_TARGET_LENGTH'] += 1; continue
                        rows = rows_of(n, walls, rng.choice(ex), p)
                        if not self.accept(rows): self.report['M0:DUPLICATE_LAYOUT'] += 1; continue
                        bid = f'M0B{len(boards) + 1:04d}'
                        rec = self.record('M0', bid, n, rows, wr, seed, attempt, dict(size=n, bucket=bname, index=i, target_quadrant=q, target_length=target_L),
                                          bucket=bname, bucket_range=[lo, hi])
                        rec['cap'] = 3 * rec['shortest']; assert rec['shortest'] == target_L and rec['quadrant'] == q
                        boards.append(rec); break
        return boards

    # ------------------------------------------------------------------ M12: 30 boards per size 6/8/10/12, 2 dots each
    def m12(self):
        self.seen = set()
        pairs = [('wall', 'floor'), ('wall', 'exit'), ('wall', 'player'), ('floor', 'exit'), ('floor', 'player'), ('exit', 'player')]
        boards = []
        for si, n in enumerate((6, 8, 10, 12)):
            plan = [pairs[j % 6] for j in range(30)]                  # 5 x each pair -> 15 dots per class per size
            qcount = Counter(); wallk = 0
            dots_plan = []
            for j, pr in enumerate(plan):
                qs = []
                for cat in pr:   # class-wise quadrant cycle, start rotated by size -> 15 per quadrant per class over 4 sizes
                    qs.append(QUADS[(qcount[cat] + si) % 4]); qcount[cat] += 1
                dots_plan.append(list(zip(pr, qs)))
            for j, dots in enumerate(dots_plan):
                want = dict(dots)
                for attempt, seed, rng in self.attempts('M12', n, j):
                    b = self.base('M12', n, rng, 'M12')
                    if not b: continue
                    wr, walls, floor = b
                    pc = in_quad(floor, want['player'], n) if 'player' in want else floor
                    if not pc: self.report['M12:NO_PLAYER_CELL'] += 1; continue
                    p = rng.choice(pc)
                    ec = [c for c in (in_quad(floor, want['exit'], n) if 'exit' in want else floor) if abs(c[0] - p[0]) + abs(c[1] - p[1]) >= 2]
                    if not ec: self.report['M12:NO_EXIT_CELL'] += 1; continue
                    e = rng.choice(ec)
                    chosen = []; ok = True
                    for cat, q in dots:
                        if cat == 'player': cell = p
                        elif cat == 'exit': cell = e
                        elif cat == 'floor':
                            cs = [c for c in in_quad(floor, q, n) if c not in (p, e)]
                            if not cs: ok = False; break
                            cell = rng.choice(cs)
                        else:   # wall: alternate interior / outer wall (as Sokoban E12), never a corner
                            corners = {(1, 1), (1, n), (n, 1), (n, n)}
                            ws = [c for c in in_quad(sorted(walls), q, n) if c not in corners]
                            inner = [c for c in ws if 1 < c[0] < n and 1 < c[1] < n]
                            pref = inner if wallk % 2 == 0 else [c for c in ws if c not in inner]
                            if not pref: ok = False; break
                            cell = rng.choice(pref)
                        chosen.append(dict(category=cat, dot=list(cell), query_quadrant=q))
                    if not ok: self.report['M12:NO_DOT_CELL'] += 1; continue
                    rows = rows_of(n, walls, e, p)
                    if not self.accept(rows): self.report['M12:DUPLICATE_LAYOUT'] += 1; continue
                    if any(d['category'] == 'wall' for d in chosen): wallk += 1
                    for d in chosen:
                        d['interior_wall'] = d['category'] == 'wall' and 1 < d['dot'][0] < n and 1 < d['dot'][1] < n
                        d['d0'] = sum(d['dot']) - 2
                    bid = f'M12B{len(boards) + 1:04d}'
                    boards.append(self.record('M12', bid, n, rows, wr, seed, attempt, dict(size=n, index=j, dots=dots), dots=chosen)); break
        return boards

    # ------------------------------------------------------------------ M3: 300 one-step items, 100 per type
    def m3(self):
        self.seen = set()
        boards = []; tcount = Counter(); acount = Counter(); qcount = Counter(); wallk = 0
        for si, n in enumerate((6, 8, 10)):
            types = ['walk', 'wall', 'exit']; types = types[si:] + types[:si]
            per = [34, 33, 33]
            plan = [t for t, k in zip(types, per) for _ in range(k)]
            for j, typ in enumerate(plan):
                a = ORDER[acount[typ] % 4]; acount[typ] += 1
                q = QUADS[(qcount[typ] // 4 + qcount[typ]) % 4]; qcount[typ] += 1   # decorrelate quadrant from action
                dr, dc = DIRS[a]
                # wall items alternate interior / outer wall where an outer-wall bump is geometrically possible for this
                # (quadrant, action) pair (e.g. U from a top-quadrant cell); otherwise the wall is interior
                outer_ok = (a == 'U' and q[0] == 'T') or (a == 'D' and q[0] == 'B') or (a == 'L' and q[1] == 'L') or (a == 'R' and q[1] == 'R')
                want_inner = (not outer_ok) or wallk % 2 == 0
                for attempt, seed, rng in self.attempts('M3', n, j):
                    b = self.base('M3', n, rng, 'M3')
                    if not b: continue
                    wr, walls, floor = b
                    cands = []
                    for p in in_quad(floor, q, n):
                        t = (p[0] + dr, p[1] + dc)
                        if typ == 'wall':
                            inner = 1 < t[0] < n and 1 < t[1] < n
                            if t in walls and inner == want_inner: cands.append(p)
                        elif t not in walls: cands.append(p)
                    if not cands: self.report[f'M3:{typ}:NO_START_CELL'] += 1; continue
                    p = rng.choice(cands); t = (p[0] + dr, p[1] + dc)
                    if typ == 'exit': e = t
                    else:
                        ec = [c for c in floor if c != p and c != t and abs(c[0] - p[0]) + abs(c[1] - p[1]) >= 2]
                        if not ec: self.report['M3:NO_EXIT_CELL'] += 1; continue
                        e = rng.choice(ec)
                    rows = rows_of(n, walls, e, p)
                    if not self.accept(rows): self.report['M3:DUPLICATE_LAYOUT'] += 1; continue
                    M = Maze(rows); end, got = M.step(M.player, a); assert got == typ
                    if typ == 'wall' and outer_ok: wallk += 1
                    bid = f'M3B{len(boards) + 1:04d}'
                    boards.append(self.record('M3', bid, n, rows, wr, seed, attempt, dict(size=n, index=j, type=typ, action=a, target_quadrant=q),
                                              action=a, type=typ, start=list(M.player), end=list(end),
                                              wall_interior=(typ == 'wall' and 1 < t[0] < n and 1 < t[1] < n) if typ == 'wall' else None)); break
        return boards

    # ------------------------------------------------------------------ M4: 120 boards x H in 5/10/15/20
    @staticmethod
    def quota(h, nw):
        return nw >= 1 if h <= 5 else 0.15 * h <= nw <= 0.4 * h

    def sequence(self, M, bid, h, tries=20000):
        seed = derived_seed(PROTOCOL, SEEDS['M4seq'], 'M4', bid, h); rng = random.Random(seed)
        for attempt in range(tries):
            acts = ''.join(rng.choice(ORDER) for _ in range(h)); traj, types = M.trajectory(acts)
            if 'exit' in types: continue          # the exit is never entered: every step is walk or wall (game never ends mid-sequence)
            nw = types.count('wall')
            if self.quota(h, nw):
                return dict(h=h, actions=acts, types=types, n_wall=nw, trajectory=[list(x) for x in traj], sequence_seed=seed,
                            sequence_attempts=attempt + 1, sequence_rule='SHA256(protocol|20261106|M4|board_id|h) first 8 bytes; uniform UDLR; '
                            'reject if the exit is entered; quota H=5: >=1 wall bump, H>=10: 15%-40% wall bumps')
        return None

    def m4(self):
        self.seen = set()
        boards = []
        for n in (6, 8, 10):
            for j in range(40):
                q = QUADS[j % 4]
                for attempt, seed, rng in self.attempts('M4', n, j):
                    b = self.base('M4', n, rng, 'M4')
                    if not b: continue
                    wr, walls, floor = b
                    pcs = in_quad(floor, q, n)
                    if not pcs: self.report['M4:NO_PLAYER_CELL'] += 1; continue
                    p = rng.choice(pcs)
                    ec = [c for c in floor if abs(c[0] - p[0]) + abs(c[1] - p[1]) >= 3]
                    if not ec: self.report['M4:NO_EXIT_CELL'] += 1; continue
                    rows = rows_of(n, walls, rng.choice(ec), p)
                    lh = layout_hash(rows)
                    if lh in self.seen: self.report['M4:DUPLICATE_LAYOUT'] += 1; continue
                    bid = f'M4B{len(boards) + 1:04d}'; M = Maze(rows)
                    seqs = [self.sequence(M, bid, h) for h in LENGTHS]
                    if any(s is None for s in seqs): self.report['M4:SEQUENCE_QUOTA_EXHAUSTED'] += 1; continue
                    self.accept(rows)
                    boards.append(self.record('M4', bid, n, rows, wr, seed, attempt, dict(size=n, index=j, target_quadrant=q), sequences=seqs)); break
        return boards


def sokoban_hashes(index_dir):
    out = set()
    if index_dir:
        for t in ('E0', 'E12', 'E3', 'E4'):
            for line in open(Path(index_dir) / f'{t}-index.jsonl'):
                out.add(json.loads(line)['layout_hash'])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sokoban-index', default=None); ap.add_argument('--out', default=str(HERE / 'data'))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    soko = sokoban_hashes(a.sokoban_index); g = Gen(); res = {}; overlap = {}; allh = Counter()
    for task, fn in (('M0', g.m0), ('M12', g.m12), ('M3', g.m3), ('M4', g.m4)):
        bs = fn(); res[task] = len(bs); overlap[task] = sum(b['layout_hash'] in soko for b in bs); allh.update(b['layout_hash'] for b in bs)
        with open(out / f'boards_{task}.jsonl', 'w') as f:
            for b in bs: f.write(json.dumps(b, ensure_ascii=False, sort_keys=True) + '\n')
        print(task, len(bs), flush=True)
    rep = dict(boards=res, wall_layout_shared_with_sokoban_v11=overlap, wall_layouts_used_by_more_than_one_maze_task=sum(v > 1 for v in allh.values()), rejections=dict(sorted(g.report.items())), protocol=PROTOCOL, seeds=SEEDS,
               wall_ratios=WALL_RATIOS, buckets={n: buckets(n) for n in (6, 8, 10)})
    (out / 'gen_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False) + '\n'); print(json.dumps(rep['boards']))


if __name__ == '__main__':
    main()
