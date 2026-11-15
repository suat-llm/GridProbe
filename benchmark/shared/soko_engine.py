"""
soko_engine.py —— 推箱子规则、最优求解、死局判断、关卡生成          SokoState-Bench v0.6 共享代码
================================================================================================
【输入】规范化地图 rows（字符串列表，只含 # _ . $ * @ +），由 soko_map.parse_level 得到；
        公开数据集的关卡先用 soko_map.parse_level / load_levels 读进来即可，不用手工转换。
            L = Level(rows)
        箱子编号 = 按"从上到下、从左到右"的顺序，第 1、2、3 ... 个箱子。
【坐标】(行, 列)，从左上角 (1, 1) 开始；方向 U 上 (-1,0)、D 下 (+1,0)、L 左 (0,-1)、R 右 (0,+1)。

【这里有什么】
  规则        L.step(player, boxes, a)        走一步：返回 (新玩家位置, 新箱子位置, 'walk'|'push'|'blocked')
              step_type(L, player, boxes, a)  这一步属于哪类：walk / wall / push / box_wall / box_box
              displaced(pos, a, type)         按类型算出玩家走完这一步的位置
  求解        L.solve()                        按"推箱子次数"最优的广度优先搜索：返回 (最少推数, 参考解动作串)；
                                               推与推之间走最短路。注意：总步数接近最短，但不保证绝对最短。
              L.min_pushes(player, boxes)      最少推数；无解返回 None
              L.is_solvable(player, boxes)     True / False
              搜索状态数超过上限时抛出 SolverLimit（表示"没算完"，不是"无解"）。
  死局判断    L.dead_squares()                 静态死格：箱子推进去就再也到不了任何目标点的格（从目标点倒拉求出）
              L.frozen_boxes(boxes)            互卡：被墙和其它箱子卡住、永远推不动的箱子
              L.deadlock_type(player, boxes)   已无解时属于哪类：corner 墙角 / wall 贴墙 / freeze 互卡 / deep 要往后想
  生成        generate_by_pushes(n, k, wall_ratio, lo, hi, rng)
                                               从"箱子都在目标点上"的终局倒着拉箱子（广度优先），
                                               得到最少推数恰好在 [lo, hi] 之间、保证有解的 n×n 关卡。
================================================================================================
"""
from __future__ import annotations
from collections import deque
import random

DIRS = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
WORD = {'U': 'up', 'D': 'down', 'L': 'left', 'R': 'right'}
STEP_TYPES = ['walk', 'wall', 'push', 'box_wall', 'box_box']
STEP_TYPES_CN = {'walk': '自由行走', 'wall': '撞墙', 'push': '推动箱子',
                 'box_wall': '推不动（箱子撞墙）', 'box_box': '推不动（箱子撞箱子）'}


class SolverLimit(Exception):
    """搜索状态数超过上限：没算完，不代表无解。"""


class Level:
    def __init__(self, rows):
        rows = [r.replace(' ', '_') for r in rows]
        self.n, self.m = len(rows), len(rows[0])
        self.walls, self.goals, boxes = set(), set(), []
        self.player = None
        for r, row in enumerate(rows, 1):
            for c, ch in enumerate(row, 1):
                if ch == '#': self.walls.add((r, c))
                if ch in '.*+': self.goals.add((r, c))
                if ch in '$*': boxes.append((r, c))
                if ch in '@+': self.player = (r, c)
        self.boxes = tuple(boxes)
        self.floor = {(r, c) for r in range(1, self.n + 1) for c in range(1, self.m + 1)} - self.walls
        self._dead = None

    # ------------------------------------------------------------ 画回地图
    def rows(self, boxes=None, player=None):
        boxes = set(self.boxes if boxes is None else boxes)
        player = self.player if player is None else tuple(player)
        out = []
        for r in range(1, self.n + 1):
            s = ''
            for c in range(1, self.m + 1):
                p = (r, c)
                if p in self.walls: s += '#'
                elif p == player: s += '+' if p in self.goals else '@'
                elif p in boxes: s += '*' if p in self.goals else '$'
                elif p in self.goals: s += '.'
                else: s += '_'
            out.append(s)
        return out

    # ------------------------------------------------------------ 规则
    def free(self, p, boxes):
        return p in self.floor and p not in boxes

    def step(self, player, boxes, a):
        """走一步。撞墙、或推的箱子前面是墙/箱子时，什么都不变（'blocked'）。"""
        player = tuple(player); dr, dc = DIRS[a]
        t = (player[0] + dr, player[1] + dc)
        if t in self.walls: return player, boxes, 'blocked'
        if t in boxes:
            b2 = (t[0] + dr, t[1] + dc)
            if not self.free(b2, boxes): return player, boxes, 'blocked'
            return t, tuple(b2 if b == t else b for b in boxes), 'push'
        return t, boxes, 'walk'

    def replay(self, actions, player=None, boxes=None):
        player = self.player if player is None else tuple(player)
        boxes = self.boxes if boxes is None else tuple(boxes)
        log = []
        for a in actions:
            player, boxes, k = self.step(player, boxes, a); log.append(k)
        return player, boxes, log

    def solved(self, boxes):
        return set(boxes) <= self.goals and len(self.goals) == len(boxes)

    def reach(self, player, boxes):
        """不推箱子能走到的所有格（带 BFS 父指针）。"""
        bs = set(boxes); player = tuple(player); seen = {player: None}; q = deque([player])
        while q:
            p = q.popleft()
            for a, (dr, dc) in DIRS.items():
                t = (p[0] + dr, p[1] + dc)
                if t not in seen and t in self.floor and t not in bs:
                    seen[t] = (p, a); q.append(t)
        return seen

    def walk_path(self, seen, target):
        path = []
        while seen[target] is not None:
            p, a = seen[target]; path.append(a); target = p
        return path[::-1]

    def pushes(self, player, boxes):
        """现在能做的所有推动：[(箱子下标, 方向, 推后箱子位置, 推后玩家位置)]。"""
        seen = self.reach(player, boxes); bs = set(boxes); out = []
        for i, b in enumerate(boxes):
            for a, (dr, dc) in DIRS.items():
                behind = (b[0] - dr, b[1] - dc); front = (b[0] + dr, b[1] + dc)
                if behind in seen and front in self.floor and front not in bs:
                    nb = list(boxes); nb[i] = front
                    out.append((i, a, tuple(nb), b))
        return out

    # ------------------------------------------------------------ 求解（推数最优）
    def _key(self, player, boxes):
        return (tuple(sorted(boxes)), min(self.reach(player, boxes)))

    def solve(self, player=None, boxes=None, limit=400000):
        """返回 (最少推数, 参考解动作串)；已证明无解返回 (None, None)；没算完抛 SolverLimit。"""
        player = self.player if player is None else tuple(player)
        boxes = self.boxes if boxes is None else tuple(boxes)
        if any(b in self.dead_squares() and b not in self.goals for b in boxes): return None, None
        start = (player, boxes); k0 = self._key(*start)
        parent = {k0: None}; q = deque([(start, 0)])
        while q:
            (pl, bx), d = q.popleft()
            if self.solved(bx):
                return d, self._rebuild(parent, self._key(pl, bx))
            for i, a, nb, npl in self.pushes(pl, bx):
                if nb[i] in self.dead_squares() and nb[i] not in self.goals: continue
                k = self._key(npl, nb)
                if k in parent: continue
                parent[k] = ((pl, bx), i, a)
                if len(parent) > limit: raise SolverLimit(f'搜索超过 {limit} 个状态')
                q.append(((npl, nb), d + 1))
        return None, None

    def _rebuild(self, parent, k):
        seq = []
        while parent[k] is not None:
            prev, i, a = parent[k]; seq.append((prev, i, a)); k = self._key(*prev)
        seq.reverse(); acts = []
        for (pl, bx), i, a in seq:
            b = bx[i]; dr, dc = DIRS[a]
            acts += self.walk_path(self.reach(pl, bx), (b[0] - dr, b[1] - dc)); acts.append(a)
        return ''.join(acts)

    def min_pushes(self, player=None, boxes=None):
        return self.solve(player, boxes)[0]

    def is_solvable(self, player=None, boxes=None):
        return self.min_pushes(player, boxes) is not None

    # ------------------------------------------------------------ 死局判断
    def dead_squares(self):
        """静态死格：从每个目标点"倒拉"箱子，拉不到的空地就是死格（与玩家位置、其它箱子无关）。"""
        if self._dead is None:
            live = set(self.goals); q = deque(self.goals)
            while q:
                b = q.popleft()
                for dr, dc in DIRS.values():
                    p1 = (b[0] + dr, b[1] + dc); p2 = (b[0] + 2 * dr, b[1] + 2 * dc)
                    if p1 in self.floor and p2 in self.floor and p1 not in live:
                        live.add(p1); q.append(p1)
            self._dead = self.floor - live
        return self._dead

    def is_corner(self, p):
        w = lambda d: (p[0] + DIRS[d][0], p[1] + DIRS[d][1]) in self.walls
        return (w('U') or w('D')) and (w('L') or w('R'))

    def frozen_boxes(self, boxes):
        """互卡（freeze）：上下方向和左右方向都被挡住、永远推不动的箱子。"""
        bs = set(boxes)
        def blocked_axis(b, axis, visiting):
            d1, d2 = ('U', 'D') if axis == 'v' else ('L', 'R')
            ps = [(b[0] + DIRS[d][0], b[1] + DIRS[d][1]) for d in (d1, d2)]
            if any(p in self.walls for p in ps): return True
            if all(p in self.dead_squares() for p in ps): return True
            for p in ps:
                if p in bs and (p in visiting or frozen(p, visiting | {b})): return True
            return False
        def frozen(b, visiting=frozenset()):
            return blocked_axis(b, 'v', visiting | {b}) and blocked_axis(b, 'h', visiting | {b})
        return [b for b in boxes if frozen(b)]

    def deadlock_type(self, player, boxes):
        """可解返回 None；无解返回 corner / wall / freeze / deep。"""
        if self.is_solvable(player, boxes): return None
        off = [b for b in boxes if b not in self.goals]
        if any(b in self.dead_squares() and self.is_corner(b) for b in off): return 'corner'
        if any(b in self.dead_squares() for b in off): return 'wall'
        if any(b not in self.goals for b in self.frozen_boxes(boxes)): return 'freeze'
        return 'deep'


# -------------------------------------------------------------- 单步类型
def step_type(L: Level, player, boxes, a) -> str:
    """从 player 按 a：walk 自由行走 / wall 撞墙 / push 推动箱子 /
    box_wall 推不动（箱子前面是墙）/ box_box 推不动（箱子前面是另一个箱子）。"""
    player = tuple(player); bs = set(map(tuple, boxes)); dr, dc = DIRS[a]
    t = (player[0] + dr, player[1] + dc)
    if t in L.walls: return 'wall'
    if t in bs:
        b2 = (t[0] + dr, t[1] + dc)
        if b2 in L.walls: return 'box_wall'
        if b2 in bs: return 'box_box'
        return 'push'
    return 'walk'


def displaced(pos, a, stype):
    """walk 和 push 往前走一格，其余三类原地不动。"""
    if stype in ('walk', 'push'):
        dr, dc = DIRS[a]; return (pos[0] + dr, pos[1] + dc)
    return tuple(pos)


# -------------------------------------------------------------- 关卡生成
def random_room(n, wall_ratio, rng):
    """n×n 房间：最外圈是墙，内部按 wall_ratio 随机放墙，保证所有空地四连通。"""
    inner = [(r, c) for r in range(2, n) for c in range(2, n)]
    for _ in range(200):
        walls = set(rng.sample(inner, int(round(wall_ratio * len(inner)))))
        floor = [p for p in inner if p not in walls]
        if not floor: continue
        q = deque([floor[0]]); seen = {floor[0]}
        while q:
            p = q.popleft()
            for dr, dc in DIRS.values():
                t = (p[0] + dr, p[1] + dc)
                if t in seen or t not in floor: continue
                seen.add(t); q.append(t)
        if len(seen) == len(floor): return walls, floor
    return None, None


def generate_by_pushes(n, n_boxes, wall_ratio, lo, hi, rng, node_limit=300000):
    """倒拉生成：返回 (rows, 最少推数) 或 None（这个房间凑不出要求的推数，换随机数再试）。"""
    walls, floor = random_room(n, wall_ratio, rng)
    if walls is None or len(floor) < 2 * n_boxes + 3: return None
    goals = tuple(sorted(rng.sample(floor, n_boxes)))
    base = ['#' * n] + ['#' + ''.join('#' if (r, c) in walls else '_' for c in range(2, n)) + '#'
                        for r in range(2, n)] + ['#' * n]
    L = Level(base); L.goals = set(goals); fl = L.floor
    starts, depth = [], {}
    for p in fl:
        if p in goals: continue
        k = (goals, min(L.reach(p, goals)))
        if k not in depth: depth[k] = 0; starts.append((p, goals))
    q = deque((s, 0) for s in starts); found = []; exhausted = False
    while q:
        (pl, bx), d = q.popleft()
        if lo <= d <= hi: found.append((pl, bx, d))
        if d >= hi: continue
        reg = L.reach(pl, bx); bs = set(bx)
        for i, b in enumerate(bx):
            for a, (dr, dc) in DIRS.items():
                p1 = (b[0] + dr, b[1] + dc); p2 = (b[0] + 2 * dr, b[1] + 2 * dc)
                if p1 in reg and p2 in fl and p2 not in bs:
                    nb = list(bx); nb[i] = p1; nb = tuple(sorted(nb))
                    k = (nb, min(L.reach(p2, nb)))
                    if k in depth: continue
                    # Stop before allocating beyond the reverse-search node cap.
                    # Already collected candidates remain eligible for forward proof.
                    if len(depth) >= node_limit:
                        q.clear(); exhausted = True; break
                    depth[k] = d + 1; q.append(((p2, nb), d + 1))
            if exhausted: break
    if not found: return None
    pl, bx, d = rng.choice(found)
    player = rng.choice(list(L.reach(pl, bx)))
    rows = L.rows(boxes=bx, player=player)
    return rows, d


def layout_hash(rows):
    """墙布局指纹：用于去重（同一墙布局只保留一关）。"""
    import hashlib
    return hashlib.md5('\n'.join(''.join('#' if ch == '#' else '_' for ch in r) for r in rows).encode()).hexdigest()[:12]


def quadrant(rows):
    """玩家所在象限：TL / TR / BL / BR（以 (n+1)/2 为界，正中间的行列归上、左）。"""
    n, m = len(rows), len(rows[0])
    r, c = [(i + 1, j + 1) for i, row in enumerate(rows) for j, ch in enumerate(row) if ch in '@+'][0]
    return ('T' if r <= (n + 1) / 2 else 'B') + ('L' if c <= (m + 1) / 2 else 'R')


def generate_pool(specs, rng, prefix, seen_layouts=None, quadrant_balance=False, log=print):
    """按规格批量生成关卡（墙布局去重、可选玩家象限均衡），每关都用求解器复核最少推数。
    specs: [{'n': 8, 'k': 2, 'count': 25, 'lo': 4, 'hi': 20, 'wall': [0.1, 0.2]}, ...]
    返回 [{'board_id', 'n', 'k', 'rows', 'p_star', 'reference', 'moves', 'wall_ratio', 'quadrant', 'layout_hash'}, ...]
    象限均衡：玩家在可走区域内换位置不影响可解性和最少推数，所以生成后把玩家挪到还缺的象限。"""
    seen = seen_layouts if seen_layouts is not None else set(); out = []
    for sp in specs:
        n, k, cnt = sp['n'], sp['k'], sp['count']
        quota = {q: cnt // 4 + (1 if i < cnt % 4 else 0) for i, q in enumerate(['TL', 'TR', 'BL', 'BR'])} if quadrant_balance else None
        got = tries = 0
        while got < cnt:
            tries += 1
            if tries > 300 * cnt: raise RuntimeError(f'规格 {sp} 生成失败，请放宽 lo/hi 或墙密度')
            wr = rng.choice(sp['wall'])
            r = generate_by_pushes(n, k, wr, sp['lo'], sp['hi'], rng, node_limit=sp.get('node_limit', 150000))
            if not r: continue
            rows, p = r; h = layout_hash(rows)
            if h in seen: continue
            if quota is not None:
                need = [q for q, v in quota.items() if v > 0]
                L0 = Level(rows); region = sorted(L0.reach(L0.player, L0.boxes))
                rng.shuffle(need); moved = False
                for q in need:
                    cells = [c for c in region if quadrant(Level(rows).rows(player=c)) == q]
                    if cells:
                        rows = Level(rows).rows(player=rng.choice(cells)); moved = True; break
                if not moved: continue
            L = Level(rows); p2, sol = L.solve()
            if p2 != p: raise AssertionError(f'求解器复核失败：生成 {p} 推，求解 {p2} 推')
            q = quadrant(rows)
            if quota is not None: quota[q] -= 1
            seen.add(h); got += 1
            out.append({'board_id': f'{prefix}_n{n}_k{k}_{got:03d}', 'n': n, 'k': k, 'rows': rows, 'p_star': p,
                        'reference': sol, 'moves': len(sol), 'wall_ratio': wr, 'quadrant': q, 'layout_hash': h})
        log(f'  n={n} k={k}: {cnt} 关（尝试 {tries} 次）')
    return out
