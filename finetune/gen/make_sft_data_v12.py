# -*- coding: utf-8 -*-
"""
make_sft_data_v12.py —— 生成"只教定位、不教规则"的微调数据（SokoState-Bench 微调实验，v12 = v11 + --think rationale）
v12 change vs make_sft_data_v11.py (plan v2.1, 2026-10-31): --think rationale also writes *_rationale.jsonl / *_rationale_swift.jsonl
  whose assistant answer is "<think>\n{rationale}\n</think>\n\n{answer}"; the rationale is a 3-5 sentence (transcribe: row by row)
  English cell-counting explanation built ONLY from the ground truth of that item (board size, ruler on/off, row/column counts,
  the cell content); it never mentions actions, rules or solving. Never an empty think. Boards, images, prompts, answers, RNG
  stream (seed 2027) are identical to v11: the rationale is computed after generation and draws no random numbers.
v11 changes vs make_sft_data.py (see ft-v11/GEN-PATCH.md):
  (a) board size: exact per-size quotas (each of 6..12 gets ~1/7 of train and of val). Within-run dedup is on the FULL board
      (walls + boxes + goals + player) instead of the walls-only layout, with at most --max_per_layout boards per wall layout;
      the walls-only layout_hash is still used for --exclude_hashes (benchmark layouts never appear) and train/val are split
      by wall layout (no wall layout is shared between train and val).
  (b) box-on-goal (*) and player-on-goal (+): with prob --p_star one box is placed on a goal, with prob --p_plus the player
      stands on a free goal.
  (c) --think_tag also writes *_think.jsonl / *_think_swift.jsonl whose assistant answer is prefixed by "<think>\n\n</think>\n\n".
  Prompts, rendering, task mix and answer format are unchanged.
================================================================================================
放在 `sokobench 方案/` 目录下运行（需要 shared/ 和 skins/）：
    python make_sft_data.py --out ft_data --n_train 20000 --n_val 1000 --seed 2027
输出
    ft_data/images/*.png                 训练图片（768×768，与基准完全相同的渲染器）
    ft_data/train_image.jsonl            A 组：看图 → 答案（LLaMA-Factory sharegpt 格式，带 images）
    ft_data/train_text.jsonl             B 组（对照）：同一批题的文字孪生 → 同样的答案（不带图片）
    ft_data/val_image.jsonl / val_text.jsonl
    ft_data/train_image_swift.jsonl …    同样内容的 ms-swift 格式（messages + images）
    ft_data/dataset_info.json            直接合并进 LLaMA-Factory 的 data/dataset_info.json
    ft_data/stats.json                   题型/尺寸/皮肤分布，写论文用
三种题型（都不涉及动作、规则、求解）：
    locate     60%   品红点所在格是什么 + 在第几行第几列         ← 与基准 E1/E2 同一 prompt 模板
    lookup     20%   "[r, c] 这一格是什么"                         ← 反向定位
    transcribe 20%   把整张棋盘抄写成文字（每行一个字符串）        ← 与基准 E5 同一思路
棋盘全部新生成，并用布局指纹去掉与基准 E0–E4 / M_maze 重复的布局（--exclude_hashes）。
================================================================================================
"""
from __future__ import annotations
import argparse, json, os, random, sys, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'shared'))
from soko_engine import random_room, layout_hash          # noqa: E402
from soko_map import to_text, to_text_ruler, mark_layer, CLASS  # noqa: E402
from skin_maker import render_map, legend_for               # noqa: E402
import prompts as P                                         # noqa: E402

TILES = os.path.join(HERE, 'skins')
SKINS = ('warehouse', 'flat')
OBJ = {'#': 'wall', '_': 'floor', '.': 'goal', '$': 'box', '@': 'player', '*': 'box', '+': 'player'}  # 与 E1/E2 的五类一致


SIZES = [6, 7, 8, 9, 10, 11, 12]


def make_board(rng, n, p_star=0.0, p_plus=0.0):
    """随机房间 + 随机放 1–3 个箱子、同数目标、1 个玩家；不要求可解（定位训练不需要）。
    v11: n is given by the caller (per-size quotas); with prob p_star one box sits on a goal (*), with prob p_plus the
    player stands on a goal that has no box (+)."""
    wall_ratio = rng.uniform(0.08, 0.22)
    walls, floor = random_room(n, wall_ratio, rng)
    if walls is None or len(floor) < 8: return None
    k = rng.choice([1, 2, 3]); cells = rng.sample(floor, 2 * k + 1)
    boxes, goals, player = cells[:k], cells[k:2 * k], cells[2 * k]
    if rng.random() < p_star:
        j = rng.randrange(k); goals[j] = boxes[j]
    if rng.random() < p_plus:
        free_goals = [g for g in goals if g not in boxes]
        if free_goals: player = rng.choice(free_goals)
    rows = []
    for r in range(1, n + 1):
        s = ''
        for c in range(1, n + 1):
            p = (r, c)
            if r in (1, n) or c in (1, n) or p in walls: s += '#'
            elif p == player: s += '+' if p in goals else '@'
            elif p in boxes: s += '*' if p in goals else '$'
            elif p in goals: s += '.'
            else: s += '_'
        rows.append(s)
    return rows


def pick_cell(rows, rng, kind=None):
    """按五类均衡抽一个格子（不抽外圈墙以外的位置也可以，这里内圈外圈都抽）。"""
    by = collections.defaultdict(list)
    for r, row in enumerate(rows, 1):
        for c, ch in enumerate(row, 1):
            if ch in '*+': continue   # v11: composite cells are never asked about (as in E12; render_map refuses a dot there)
            by[OBJ[ch]].append((r, c))
    kinds = [k for k in ('wall', 'floor', 'goal', 'box', 'player') if by[k]]
    kind = kind or rng.choice(kinds)
    return kind, rng.choice(by[kind])


TRANSCRIBE_ASK = ("Transcribe the board as text, one string per row from top to bottom, using exactly these characters: "
                  "# wall, _ floor, . goal, $ box, * box on a goal, @ player, + player on a goal.")
TRANSCRIBE_FMT = '{"board": ["<row 1>", "<row 2>", "..."]}'
LOOKUP_FMT = '{"object": "<wall|floor|goal|box|player>"}'


def build_item(i, rows, rng, out_img, task):
    n = len(rows); skin = rng.choice(SKINS); line = rng.random() < 0.5; ruler = rng.random() < 0.5
    legend = legend_for(skin, TILES); text = to_text(rows); meta = dict(n=n, skin=skin, line=line, ruler=ruler, task=task)
    if task == 'locate':
        kind, (r, c) = pick_cell(rows, rng)
        img = os.path.join(out_img, f'{i:06d}.png')
        render_map(rows, img, tiles_root=TILES, skin=skin, line=line, ruler=ruler, hotspot_cell=(r, c))
        marks = mark_layer(rows, {(r, c): 'X'})
        q_img = P.prompt_e12('image', n=n, m=n, ruler=ruler, legend=legend)
        q_txt = P.prompt_e12('text', n=n, m=n, ruler=ruler, text=to_text_ruler(text) if ruler else text, marks=to_text_ruler(marks) if ruler else marks)
        ans = json.dumps({"object": kind, "position": [r, c]})
        meta.update(object=kind, position=[r, c])
    elif task == 'lookup':
        kind, (r, c) = pick_cell(rows, rng)
        img = os.path.join(out_img, f'{i:06d}.png')
        render_map(rows, img, tiles_root=TILES, skin=skin, line=line, ruler=ruler)
        ask = f"What does the cell at position [{r}, {c}] contain? Choose one of: wall, floor, goal, box, player."
        q_img = P._join(P.legend_img(legend), P.RULER_IMG if ruler else '', P.coord_img(n, n), ask, f"{P.JSON} {LOOKUP_FMT}")
        q_txt = P._join(P.LEGEND_TXT, P.RULER_TXT if ruler else '', P.coord_txt(n, n), P.board_txt(to_text_ruler(text) if ruler else text), ask, f"{P.JSON} {LOOKUP_FMT}")
        ans = json.dumps({"object": kind}); meta.update(object=kind, position=[r, c])
    else:  # transcribe
        img = os.path.join(out_img, f'{i:06d}.png')
        render_map(rows, img, tiles_root=TILES, skin=skin, line=line, ruler=ruler)
        q_img = P._join(P.legend_img(legend), P.RULER_IMG if ruler else '', P.coord_img(n, n), TRANSCRIBE_ASK, f"{P.JSON} {TRANSCRIBE_FMT}")
        # 文字对照组：把带行列号的文字版抄成不带行列号的纯棋盘（同样是"读格子"，但输入是文字）
        q_txt = P._join(P.LEGEND_TXT, P.RULER_TXT, P.coord_txt(n, n), P.board_txt(to_text_ruler(text)),
                        "Rewrite the board without the row and column numbers, one string per row.", f"{P.JSON} {TRANSCRIBE_FMT}")
        ans = json.dumps({"board": rows})
    return dict(id=f'ft{i:06d}', image=img, q_img=q_img, q_txt=q_txt, answer=ans, meta=meta)


def to_sharegpt(it, modality):
    q = ('<image>' + it['q_img']) if modality == 'image' else it['q_txt']
    rec = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": it['answer']}]}
    if modality == 'image': rec["images"] = [it['image']]
    return rec


def to_swift(it, modality):
    q = ('<image>' + it['q_img']) if modality == 'image' else it['q_txt']
    rec = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": it['answer']}]}
    if modality == 'image': rec["images"] = [it['image']]
    return rec


THINK_PREFIX = '<think>\n\n</think>\n\n'   # empty think block (Qwen3 non-thinking data format), for the Thinking model


def with_think(rec):
    rec = json.loads(json.dumps(rec)); rec['messages'][-1]['content'] = THINK_PREFIX + rec['messages'][-1]['content']
    return rec


NUM = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven'}
ART = {'wall': 'a wall', 'floor': 'an empty floor cell', 'goal': 'a goal', 'box': 'a box', 'player': 'the player'}


def _more(k, word):
    return f"{NUM[k]} more {word}{'s' if k > 1 else ''}" if k else None


def rationale(it, mod):
    """v12: programmatic cell-counting rationale from the item's ground truth (no RNG, no rules/actions)."""
    m = it['meta']; n = m['n']; task = m['task']; ruler = m['ruler']
    img = mod == 'image'
    s = [f"The board has {n} rows and {n} columns, counting the outer wall."]
    if task in ('locate', 'lookup'):
        r, c = m['position']; kind = m['object']
        if ruler:
            s.append("Row numbers are printed to the left of the board and column numbers above it, so I can check my counts against them."
                     if img else "Row numbers are written to the left of each line and column numbers above the board, so I can read them off.")
        else:
            s.append("There are no printed row or column numbers, so I count the cells myself, starting from the top-left wall cell [1, 1].")
        below = _more(n - r, 'row'); right = _more(n - c, 'column')
        rs = f"row {r}" + (f", with {below} below it" if below else ", the bottom row")
        cs = f"column {c}" + (f", with {right} to its right" if right else ", the rightmost column")
        border = r in (1, n) or c in (1, n)
        what = 'part of the outer wall' if (kind == 'wall' and border) else ART[kind]
        if task == 'locate':
            mark = f"the {P.DOT_COLOR_NAME} dot" if img else "the X in the mark layer"
            s.append(f"Counting rows from the top, {mark} is in {rs}; counting columns from the left, it is in {cs}.")
            s.append(f"The cell under the dot is {what}." if img else f"The board character at that cell shows {what}.")
            s.append(f"So the object is {kind} and the position is [{r}, {c}].")
        else:
            s.append(f"The question asks about [{r}, {c}]. Counting {r} rows down from the top gives {rs}, and counting {c} columns in from the left gives {cs}.")
            s.append(f"That cell is {what}, so the answer is {kind}.")
    else:
        rows = json.loads(it['answer'])['board']
        s.append("I go row by row from the top and read every cell from left to right." if img
                 else "I copy each line without its row number, keeping every character in order.")
        for i, row in enumerate(rows, 1): s.append(f"Row {i}: {row}")
        s.append(f"That is {n} rows of {n} cells each.")
    if task == 'transcribe':   # header sentences, then one line per row, then the closing check
        return ' '.join(s[:2]) + '\n' + '\n'.join(s[2:-1]) + '\n' + s[-1]
    return ' '.join(s)


def with_rationale(rec, it, mod):
    rec = json.loads(json.dumps(rec)); ans = rec['messages'][-1]['content']
    rec['messages'][-1]['content'] = '<think>\n' + rationale(it, mod) + '\n</think>\n\n' + ans
    return rec


def board_hash(rows):
    return hashlib.md5('\n'.join(rows).encode()).hexdigest()[:16]


def split_quota(total, k=len(SIZES)):
    base, extra = divmod(total, k)
    return {n: base + (1 if i < extra else 0) for i, n in enumerate(SIZES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='ft_data'); ap.add_argument('--n_train', type=int, default=20000); ap.add_argument('--n_val', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=2027); ap.add_argument('--exclude_hashes', default=None, help='基准棋盘布局指纹文件（每行一个），用于去重')
    ap.add_argument('--mix', default='0.6,0.2,0.2', help='locate,lookup,transcribe 比例')
    ap.add_argument('--p_star', type=float, default=0.13, help='v11: prob. that one box is placed on a goal (*)')
    ap.add_argument('--p_plus', type=float, default=0.08, help='v11: prob. that the player stands on a free goal (+)')
    ap.add_argument('--max_per_layout', type=int, default=8, help='v11: max boards sharing one walls-only layout')
    ap.add_argument('--think_tag', action='store_true', help='v11: also write *_think*.jsonl with an empty <think> block')
    ap.add_argument('--think', default=None, choices=['rationale'], help='v12: also write *_rationale*.jsonl (cell-counting think segment)')
    a = ap.parse_args(); rng = random.Random(a.seed)
    out_img = os.path.join(a.out, 'images'); os.makedirs(out_img, exist_ok=True)
    excl = set(open(a.exclude_hashes).read().split()) if a.exclude_hashes else set()
    mix = [float(x) for x in a.mix.split(',')]; tasks = ['locate', 'lookup', 'transcribe']
    # v11: per-size quotas per split; dedup on the full board; wall layouts are owned by one split only.
    quota = {'train': split_quota(a.n_train), 'val': split_quota(a.n_val)}
    seen_board = set(); layout_split = {}; layout_uses = collections.Counter()
    gen = collections.Counter(); split_items = {'train': [], 'val': []}; i = 0
    while any(q for sp in quota.values() for q in sp.values()):
        n = rng.choice([s for s in SIZES if quota['train'][s] or quota['val'][s]])
        rows = make_board(rng, n, a.p_star, a.p_plus); gen['drawn'] += 1
        if rows is None: gen['room_fail'] += 1; continue
        h = layout_hash(rows)
        if h in excl: gen['excluded_benchmark_layout'] += 1; continue
        bh = board_hash(rows)
        if bh in seen_board: gen['duplicate_board'] += 1; continue
        if layout_uses[h] >= a.max_per_layout: gen['layout_cap'] += 1; continue
        sp = layout_split.get(h)
        if sp is None:
            qv, qt = quota['val'][n], quota['train'][n]
            sp = 'val' if rng.random() < qv / (qv + qt) else 'train'
            layout_split[h] = sp
        if not quota[sp][n]: gen['split_size_full'] += 1; continue
        seen_board.add(bh); layout_uses[h] += 1; quota[sp][n] -= 1
        task = rng.choices(tasks, weights=mix)[0]
        it = build_item(i, rows, rng, out_img, task); it['meta']['split'] = sp; it['meta']['layout_hash'] = h
        it['meta']['has_star'] = any('*' in r for r in rows); it['meta']['has_plus'] = any('+' in r for r in rows)
        split_items[sp].append(it); i += 1
        if i % 500 == 0: print(i, 'items', flush=True)
    train, val = split_items['train'], split_items['val']
    rng.shuffle(train); rng.shuffle(val); items = val + train
    variants = [('', lambda r, it, mod: r)] + ([('_think', lambda r, it, mod: with_think(r))] if a.think_tag else []) \
        + ([('_rationale', with_rationale)] if a.think == 'rationale' else [])
    for name, arr in [('train', train), ('val', val)]:
        for mod in ('image', 'text'):
            for suf, fx in variants:
                with open(os.path.join(a.out, f'{name}_{mod}{suf}.jsonl'), 'w', encoding='utf-8') as f:
                    for it in arr: f.write(json.dumps(fx(to_sharegpt(it, mod), it, mod), ensure_ascii=False) + '\n')
                with open(os.path.join(a.out, f'{name}_{mod}{suf}_swift.jsonl'), 'w', encoding='utf-8') as f:
                    for it in arr: f.write(json.dumps(fx(to_swift(it, mod), it, mod), ensure_ascii=False) + '\n')
    with open(os.path.join(a.out, 'items_meta.jsonl'), 'w', encoding='utf-8') as f:
        for it in items: f.write(json.dumps({k: it[k] for k in ('id', 'image', 'answer', 'meta')}, ensure_ascii=False) + '\n')
    info = {f'soko_ground_{name}_{mod}': {"file_name": f'{name}_{mod}.jsonl', "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"} if mod == 'image' else {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
            for name in ('train', 'val') for mod in ('image', 'text')}
    if a.think_tag:
        info.update({f'soko_ground_{name}_{mod}_think': dict(info[f'soko_ground_{name}_{mod}'], file_name=f'{name}_{mod}_think.jsonl')
                     for name in ('train', 'val') for mod in ('image', 'text')})
    if a.think == 'rationale':
        info.update({f'soko_ground_{name}_{mod}_rationale': dict(info[f'soko_ground_{name}_{mod}'], file_name=f'{name}_{mod}_rationale.jsonl')
                     for name in ('train', 'val') for mod in ('image', 'text')})
    json.dump(info, open(os.path.join(a.out, 'dataset_info.json'), 'w'), indent=1)
    stats = {'n_train': len(train), 'n_val': len(val),
             'task': dict(collections.Counter(it['meta']['task'] for it in items)), 'size': dict(collections.Counter(it['meta']['n'] for it in items)),
             'skin': dict(collections.Counter(it['meta']['skin'] for it in items)), 'ruler': dict(collections.Counter(it['meta']['ruler'] for it in items)),
             'object(locate+lookup)': dict(collections.Counter(it['meta'].get('object') for it in items if it['meta'].get('object')))}
    C = collections.Counter
    for name, arr in [('train', train), ('val', val)]:
        stats[name] = {'size': dict(sorted(C(it['meta']['n'] for it in arr).items())),
                       'task': dict(C(it['meta']['task'] for it in arr)),
                       'object(locate+lookup)': dict(C(it['meta'].get('object') for it in arr if it['meta'].get('object'))),
                       'boards_with_star': sum(it['meta']['has_star'] for it in arr),
                       'boards_with_plus': sum(it['meta']['has_plus'] for it in arr),
                       'boards_with_star_or_plus': sum(it['meta']['has_star'] or it['meta']['has_plus'] for it in arr),
                       'transcribe_answers_with_star_or_plus': sum(1 for it in arr if it['meta']['task'] == 'transcribe' and (it['meta']['has_star'] or it['meta']['has_plus'])),
                       'skin': dict(C(it['meta']['skin'] for it in arr)), 'line': dict(C(str(it['meta']['line']) for it in arr)),
                       'ruler': dict(C(str(it['meta']['ruler']) for it in arr)),
                       'wall_layouts': len({it['meta']['layout_hash'] for it in arr})}
    stats['star_or_plus_fraction'] = round(sum(it['meta']['has_star'] or it['meta']['has_plus'] for it in items) / len(items), 4)
    stats['layout_overlap_train_val'] = len({it['meta']['layout_hash'] for it in train} & {it['meta']['layout_hash'] for it in val})
    stats['max_boards_per_layout'] = max(layout_uses.values())
    stats['generator'] = dict(gen, args=vars(a))
    json.dump(stats, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1); print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
