# -*- coding: utf-8 -*-
"""
make_sft_data.py —— 生成"只教定位、不教规则"的微调数据（SokoState-Bench 微调实验）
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


def make_board(rng):
    """随机房间 + 随机放 1–3 个箱子、同数目标、1 个玩家；不要求可解（定位训练不需要）。"""
    n = rng.choice([6, 7, 8, 9, 10, 11, 12]); wall_ratio = rng.uniform(0.08, 0.22)
    walls, floor = random_room(n, wall_ratio, rng)
    if walls is None or len(floor) < 8: return None
    k = rng.choice([1, 2, 3]); cells = rng.sample(floor, 2 * k + 1)
    boxes, goals, player = cells[:k], cells[k:2 * k], cells[2 * k]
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
        for c, ch in enumerate(row, 1): by[OBJ[ch]].append((r, c))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='ft_data'); ap.add_argument('--n_train', type=int, default=20000); ap.add_argument('--n_val', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=2027); ap.add_argument('--exclude_hashes', default=None, help='基准棋盘布局指纹文件（每行一个），用于去重')
    ap.add_argument('--mix', default='0.6,0.2,0.2', help='locate,lookup,transcribe 比例')
    a = ap.parse_args(); rng = random.Random(a.seed)
    out_img = os.path.join(a.out, 'images'); os.makedirs(out_img, exist_ok=True)
    excl = set(open(a.exclude_hashes).read().split()) if a.exclude_hashes else set()
    mix = [float(x) for x in a.mix.split(',')]; tasks = ['locate', 'lookup', 'transcribe']
    seen = set(); items = []; total = a.n_train + a.n_val; i = 0
    while len(items) < total:
        rows = make_board(rng)
        if rows is None: continue
        h = layout_hash(rows)
        if h in excl or h in seen: continue
        seen.add(h)
        task = rng.choices(tasks, weights=mix)[0]
        items.append(build_item(i, rows, rng, out_img, task)); i += 1
        if i % 500 == 0: print(i, 'items', flush=True)
    rng.shuffle(items); val, train = items[:a.n_val], items[a.n_val:]
    for name, arr in [('train', train), ('val', val)]:
        for mod in ('image', 'text'):
            with open(os.path.join(a.out, f'{name}_{mod}.jsonl'), 'w', encoding='utf-8') as f:
                for it in arr: f.write(json.dumps(to_sharegpt(it, mod), ensure_ascii=False) + '\n')
            with open(os.path.join(a.out, f'{name}_{mod}_swift.jsonl'), 'w', encoding='utf-8') as f:
                for it in arr: f.write(json.dumps(to_swift(it, mod), ensure_ascii=False) + '\n')
    with open(os.path.join(a.out, 'items_meta.jsonl'), 'w', encoding='utf-8') as f:
        for it in items: f.write(json.dumps({k: it[k] for k in ('id', 'image', 'answer', 'meta')}, ensure_ascii=False) + '\n')
    info = {f'soko_ground_{name}_{mod}': {"file_name": f'{name}_{mod}.jsonl', "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"} if mod == 'image' else {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
            for name in ('train', 'val') for mod in ('image', 'text')}
    json.dump(info, open(os.path.join(a.out, 'dataset_info.json'), 'w'), indent=1)
    stats = {'n_train': len(train), 'n_val': len(val),
             'task': dict(collections.Counter(it['meta']['task'] for it in items)), 'size': dict(collections.Counter(it['meta']['n'] for it in items)),
             'skin': dict(collections.Counter(it['meta']['skin'] for it in items)), 'ruler': dict(collections.Counter(it['meta']['ruler'] for it in items)),
             'object(locate+lookup)': dict(collections.Counter(it['meta'].get('object') for it in items if it['meta'].get('object')))}
    json.dump(stats, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1); print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
