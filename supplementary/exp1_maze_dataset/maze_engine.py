"""maze_engine.py -- M_maze (SokoState-Bench second game) rules engine. Rebuilt from 迷宫对照实验手册.md (v0 package unavailable).

Maze = Sokoban without boxes. Board characters are the Sokoban ones:  # wall, _ floor, . exit (drawn with the goal tile),
@ player, + player standing on the exit (never occurs in an input: every input has the player off the exit).
Rules: one cell per action (U/D/L/R); walking into a wall does nothing; the puzzle is solved as soon as the player stands on
the exit. Step types (M3/M4): walk (into floor), wall (blocked, no move), exit (into the exit cell).
Positions are 1-based [row, column] with the outer wall included, exactly as in Sokoban.
"""
from __future__ import annotations
import hashlib
from collections import deque

DIRS = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
ORDER = 'UDLR'
STEP_TYPES = ('walk', 'wall', 'exit')
CATS = ('wall', 'floor', 'exit', 'player')


class Maze:
    def __init__(self, rows):
        rows = [r.replace(' ', '_') for r in rows]
        self.n, self.m = len(rows), len(rows[0])
        if any(len(r) != self.m for r in rows): raise ValueError('RAGGED_ROWS')
        if set(''.join(rows)) - set('#_.@+'): raise ValueError('BAD_CHAR')
        self.walls = {(r + 1, c + 1) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == '#'}
        ex = [(r + 1, c + 1) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch in '.+']
        pl = [(r + 1, c + 1) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch in '@+']
        if len(ex) != 1 or len(pl) != 1: raise ValueError('NEED_ONE_EXIT_ONE_PLAYER')
        self.exit, self.player = ex[0], pl[0]
        for r in range(1, self.n + 1):
            for c in range(1, self.m + 1):
                if (r in (1, self.n) or c in (1, self.m)) and (r, c) not in self.walls: raise ValueError('OPEN_BORDER')

    def step(self, p, a):
        """-> (new position, step type)."""
        dr, dc = DIRS[a]; q = (p[0] + dr, p[1] + dc)
        if q in self.walls: return p, 'wall'
        if q == self.exit: return q, 'exit'
        return q, 'walk'

    def dist_from(self, src):
        """BFS distances over non-wall cells."""
        d = {src: 0}; dq = deque([src])
        while dq:
            p = dq.popleft()
            for a in ORDER:
                q = (p[0] + DIRS[a][0], p[1] + DIRS[a][1])
                if q not in self.walls and q not in d and 1 <= q[0] <= self.n and 1 <= q[1] <= self.m:
                    d[q] = d[p] + 1; dq.append(q)
        return d

    def shortest(self, src=None):
        """(length, action string) of a shortest path player -> exit; deterministic (first action in U,D,L,R order that
        decreases the distance to the exit). None if unreachable."""
        src = src or self.player; d = self.dist_from(self.exit)
        if src not in d: return None
        p, out = src, []
        while p != self.exit:
            for a in ORDER:
                q = (p[0] + DIRS[a][0], p[1] + DIRS[a][1])
                if q in d and d[q] == d[p] - 1: out.append(a); p = q; break
        return d[src], ''.join(out)

    def replay(self, seq, cap):
        """M0 replay of an action string with step budget `cap` (as Sokoban E0: only the first `cap` actions count).
        Outcomes: success / unfinished (budget exhausted or string ended before the exit) / no_output (no valid string)."""
        if not seq:
            return dict(success=0, outcome='no_output', solved_at=None, used=0, n_wall=0, legal_prefix=0, legal_prefix_ratio=0.0)
        p, used, n_wall, first_wall, solved = self.player, 0, 0, None, None
        for a in seq[:cap]:
            used += 1; p, t = self.step(p, a)
            if t == 'wall':
                n_wall += 1
                if first_wall is None: first_wall = used
            if t == 'exit': solved = used; break
        # legal prefix: actions before the first wall bump, over the actions that were evaluated (capped, stop at exit)
        legal = (first_wall - 1) if first_wall is not None else used
        return dict(success=int(solved is not None), outcome='success' if solved is not None else 'unfinished', solved_at=solved,
                    used=used, n_wall=n_wall, legal_prefix=legal, legal_prefix_ratio=legal / used if used else 0.0)

    def trajectory(self, actions, start=None):
        p = start or self.player; traj = [p]; types = []
        for a in actions:
            p, t = self.step(p, a); traj.append(p); types.append(t)
        return traj, types

    def cell_class(self, cell):
        if cell in self.walls: return 'wall'
        if cell == self.player: return 'player'
        if cell == self.exit: return 'exit'
        return 'floor'


def rows_of(n, walls, exit_cell, player):
    out = []
    for r in range(1, n + 1):
        s = ''
        for c in range(1, n + 1):
            s += '#' if (r, c) in walls else '+' if (r, c) == exit_cell == player else '.' if (r, c) == exit_cell else '@' if (r, c) == player else '_'
        out.append(s)
    return out


def layout_hash(rows):
    """Wall-layout fingerprint, identical to soko_engine.layout_hash (walls only)."""
    return hashlib.md5('\n'.join(''.join('#' if ch == '#' else '_' for ch in r) for r in rows).encode()).hexdigest()[:12]


def quadrant(rows):
    """Player quadrant, identical to soko_engine.quadrant (middle row/column belongs to top/left)."""
    n, m = len(rows), len(rows[0])
    r, c = [(i + 1, j + 1) for i, row in enumerate(rows) for j, ch in enumerate(row) if ch in '@+'][0]
    return ('T' if r <= (n + 1) / 2 else 'B') + ('L' if c <= (m + 1) / 2 else 'R')


def cell_quad(cell, n):
    """Dot quadrant, identical to runtime.dataset.cell_quad (Sokoban E12)."""
    return ('T' if cell[0] <= n / 2 else 'B') + ('L' if cell[1] <= n / 2 else 'R')


def displaced(start, action, typ):
    if typ == 'wall': return tuple(start)
    return (start[0] + DIRS[action][0], start[1] + DIRS[action][1])
