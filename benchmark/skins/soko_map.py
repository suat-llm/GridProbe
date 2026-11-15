"""
soko_map.py —— 读取、规范化、转换符号化地图                SokoState-Bench v0.6 共享代码
================================================================================================
【输入】一关推箱子的符号化地图（XSB 格式）。下面三种形式都可以：
    1. 多行字符串             parse_level("####\\n#@$.#\\n####")
    2. 字符串列表（每行一个）  parse_level(["####", "#@$.#", "####"])
    3. 关卡文件（单关或多关合集，如 Boxoban 的 000.txt、常见的 .xsb/.txt 合集）
                              load_levels("boxoban/000.txt")

    支持的符号（公开数据集里常见的几种写法都能直接读，不需要事先把空格改成下划线）：
        #           墙
        空格 _ -    空地
        .           目标点
        $  b        箱子
        *  B        在目标点上的箱子
        @  p        玩家
        +  P        站在目标点上的玩家
    不规则关卡（外墙外面还有空格的，例如很多人工设计关卡）：先补齐成矩形，再把"墙外面"
    的空地识别出来、填成墙。Boxoban 这种 10x10 方形关卡不受影响。

【输出】规范化地图 rows：等长字符串列表，只含 # _ . $ * @ + 七种字符。
    - 程序内部（求解、死局判断、渲染、评分）一律用 rows。
    - 给模型看的文字版用 to_text(rows)：空地写成 "_"。原因：连续空格会被分词器合并，
      也常被聊天模板吞掉，模型就数不准列了。所以"空格改下划线"只在给模型看时做一次，
      原始数据文件不用改。

【坐标】[行, 列]，从左上角的格子 [1, 1] 开始数（外墙也算），行向下增大，列向右增大。
================================================================================================
"""
from __future__ import annotations
from collections import deque
import re

FLOOR_IN = {' ', '_', '-'}
ALIAS = {'p': '@', 'P': '+', 'b': '$', 'B': '*'}
MAP_CHARS = set('#_- .$*@+pPbB')
CANON = set('#_.$*@+')
CLASS = {'#': 'wall', '_': 'floor', '.': 'goal', '$': 'box', '*': 'box_on_goal',
         '@': 'player', '+': 'player_on_goal'}
CLASS_CN = {'wall': '墙', 'floor': '空地', 'goal': '目标点', 'box': '箱子', 'player': '人物',
            'box_on_goal': '箱子在目标点上', 'player_on_goal': '人物在目标点上'}


class MapError(ValueError):
    pass


def _is_map_line(line: str) -> bool:
    s = line.rstrip('\r\n')
    return bool(s.strip()) and '#' in s and set(s) <= MAP_CHARS


def parse_level(src) -> list[str]:
    """把一关地图（字符串或字符串列表）规范化成 rows。见文件开头说明。"""
    lines = src.splitlines() if isinstance(src, str) else list(src)
    lines = [l.rstrip('\r\n') for l in lines]
    lines = [l for l in lines if _is_map_line(l)]
    if not lines:
        raise MapError('没有找到地图行（地图行只能包含 # _ - 空格 . $ * @ + p P b B，且至少有一个 #）')
    w = max(len(l) for l in lines)
    g = [[ALIAS.get(ch, ch) for ch in l.ljust(w)] for l in lines]
    g = [['_' if ch in FLOOR_IN else ch for ch in row] for row in g]
    n = len(g)
    # 墙外区域：从地图边缘的非墙格出发，经非墙格能走到的格都算"关外"
    outside = set(); q = deque()
    for r in range(n):
        for c in range(w):
            if (r in (0, n - 1) or c in (0, w - 1)) and g[r][c] != '#':
                outside.add((r, c)); q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < w and (rr, cc) not in outside and g[rr][cc] != '#':
                outside.add((rr, cc)); q.append((rr, cc))
    for r, c in outside:
        if g[r][c] != '_':
            raise MapError(f'第 {r + 1} 行第 {c + 1} 列的 "{g[r][c]}" 在外墙外面：这一关没有被墙围住')
        g[r][c] = '#'
    rows = [''.join(row) for row in g]
    problems = validate(rows)
    if problems:
        raise MapError('；'.join(problems))
    return rows


def validate(rows) -> list[str]:
    """检查规范化地图是否合法，返回问题列表（空列表 = 合法）。"""
    p = []
    if len({len(r) for r in rows}) != 1: p.append('各行长度不一致')
    if any(set(r) - CANON for r in rows): p.append('含有非法字符')
    s = ''.join(rows)
    if s.count('@') + s.count('+') != 1: p.append('玩家必须恰好 1 个')
    nb = s.count('$') + s.count('*'); ng = s.count('.') + s.count('*') + s.count('+')
    if nb == 0: p.append('至少要有 1 个箱子')
    if nb != ng: p.append(f'箱子数 {nb} 与目标点数 {ng} 不相等')
    return p


def load_levels(path: str, encoding: str = 'utf-8') -> list[dict]:
    """读一个关卡文件（Boxoban 的 '; 0' 分隔格式、或常见 .xsb/.txt 合集都可以）。
    返回 [{'name': 关卡名或序号, 'rows': 规范化地图}, ...]。
    规则：连续的地图行算一关；地图行之间的其它行（'; 3'、'Title: ...'、空行等）作分隔，
    紧挨在地图前面的那一行非空文字当作关卡名。"""
    out, block, name, last_text = [], [], None, None
    with open(path, encoding=encoding) as source: text = source.read().splitlines()
    for line in text + ['']:
        if _is_map_line(line):
            if not block: name = last_text
            block.append(line)
        else:
            if block:
                out.append({'name': name if name else str(len(out)), 'rows': parse_level(block)})
                block = []
            t = line.strip()
            if t:
                last_text = re.sub(r'^[;\s]*(title:)?\s*', '', t, flags=re.I) or t
    return out


# ------------------------------------------------------------------ 查询
def find(rows, chars) -> list[tuple[int, int]]:
    return [(r + 1, c + 1) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch in chars]


def player(rows): return find(rows, '@+')[0]
def boxes(rows): return find(rows, '$*')
def goals(rows): return find(rows, '.*+')


def cell_class(rows, r, c) -> str:
    """wall / floor / goal / box / player / box_on_goal / player_on_goal"""
    return CLASS[rows[r - 1][c - 1]]


def with_player(rows, pos) -> list[str]:
    """把玩家挪到 pos（必须是空地或空目标点），返回新地图。"""
    g = [list(r) for r in rows]
    for r, c in find(rows, '@+'):
        g[r - 1][c - 1] = '.' if g[r - 1][c - 1] == '+' else '_'
    r, c = pos; ch = g[r - 1][c - 1]
    if ch not in '_.': raise MapError(f'{pos} 不是空地或空目标点，玩家不能放在这里')
    g[r - 1][c - 1] = '+' if ch == '.' else '@'
    return [''.join(x) for x in g]


# ------------------------------------------------------------------ 给模型看的文字形式
def to_text(rows) -> str:
    """给模型看的文字地图：一行一个字符串，空地写 '_'。"""
    return '\n'.join(r.replace(' ', '_') for r in rows)


def mark_layer(rows, marks: dict) -> str:
    """与地图同形状的标记层：marks = {(r, c): 'X'}，其余格写 '-'。"""
    g = [['-'] * len(rows[0]) for _ in rows]
    for (r, c), s in marks.items():
        g[r - 1][c - 1] = str(s)[0]
    return '\n'.join(''.join(x) for x in g)


def to_text_ruler(grid_text: str) -> str:
    """给任何同形状的文字网格（地图或标记层）加行列号：左边写行号、上面写列号；
    10 列及以上时上面用两行（十位、个位），保证每个列号都正好在它那一列上方。"""
    rows = grid_text.split('\n'); m = len(rows[0]); w = len(str(len(rows))); pad = ' ' * (w + 1)
    head = []
    if m >= 10:
        head.append(pad + ''.join(str((j + 1) // 10) if j + 1 >= 10 else ' ' for j in range(m)))
    head.append(pad + ''.join(str((j + 1) % 10) for j in range(m)))
    return '\n'.join(head + [f'{i + 1:>{w}} ' + r for i, r in enumerate(rows)])


if __name__ == '__main__':
    demo = ['  #####', '###   #', '#.@$  #', '### $.#', '#.##$ #', '# # . ##', '#$ *$$.#', '#   .  #', '########']
    rows = parse_level(demo)
    print('\n'.join(rows)); print(); print(to_text_ruler(to_text(rows)))
