"""build_items_ds_wh.py: diagnostic copy (gp1118 exp 1: if +Read gives no clear gain on the new mazes, rerun them in the main skin): the same 150 M0 boards, condition img_warehouse_line only (paper maze skin + legend).
build_items_ds.py -- gp1118 experiment 1: maze-dataset 9x9 items. Copy of maze-v11/build_items.py with only these changes:
  boards from gen_mazeds.py (data/boards_M{0,12,3}.jsonl); skin meadow + grid line (legend below); conditions
  M0 img_meadow_line/text, M12 img_meadow_line/img_meadow_line_ruler/text, M3 text; no M4.
Original docstring follows.
build_items.py -- M_maze items (prompts, images, gold answers) in the exact SokoState v11 runner format.

Prompts are produced by calling the Sokoban prompt functions of code-v11 (shared/prompts.py) on the maze board and then
replacing a fixed list of Sokoban segments by maze segments (SEGMENTS below; each Sokoban segment must occur exactly once).
So every byte outside those segments is the Sokoban prompt by construction; check_prompts() re-verifies it.
Images: the Sokoban renderer (skin_maker.render_map, same skins, cell 48 px, 768 canvas, line/ruler/magenta dot); the exit is
drawn with the goal tile (red ring), so a maze image is a Sokoban image without boxes.
Writes (CODE = maze copy of code-v11):
  CODE/data/public/M*.jsonl, CODE/data/public/images/*.png, CODE/data/private/M*-index.jsonl, M*-answers.jsonl
  ROOT/M*/data/items.jsonl (handbook layout: sample_id/condition/images/prompt/answer/meta/max_new_tokens), ROOT/data/check_sheet.png
Usage: python build_items.py --code CODE [--no-images]
"""
from __future__ import annotations
import argparse, json, sys, random
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from maze_engine import Maze

PROTOCOL = 'sokostate-maze-v11-1'
TASKS = ('M0',)
EXPECTED = {'M0': 150}
MAX_NEW_TOKENS = {'M0': {'instruct': 1024, 'thinking': 32768}, 'M12': {'instruct': 1024, 'thinking': 16384},
                  'M3': {'instruct': 1024, 'thinking': 16384}, 'M4': {'instruct': 1024, 'thinking': 16384}}
SOKO_TASK = {'M0': 'E0', 'M12': 'E12', 'M3': 'E3', 'M4': 'E4'}

# ---------------------------------------------------------------- maze texts (the only prompt differences)
MAZE_RULES = ("This is a maze puzzle. The player moves one cell per action: U = up, D = down, L = left, R = right. "
              "The player cannot walk into a wall. If a move is blocked, nothing changes. "
              "The puzzle is solved when the player reaches the exit.")
MAZE_SKIN_LEGEND = {
    'flat': "Dark navy cells are walls, cream cells are floor, the red ring is the exit, and the blue figure is the player.",
    'warehouse': "Red-brown brick cells are walls, beige plank cells are floor, the red ring is the exit, and the blue figure is the player.",
    'meadow': "Light green hedge blocks are walls, brown soil cells are floor, the black hole with a cyan rim is the exit, and the blue block-shaped figure is the player."}
MAZE_LEGEND_TXT = "The maze board is given as text, one line per row: # wall, _ floor, . exit, @ player."
M0_GOAL_SOKO, M0_GOAL_MAZE = "until every box is on a goal", "until the player reaches the exit"
M12_CHOICE_SOKO, M12_CHOICE_MAZE = "Choose one of: wall, floor, goal, box, player.", "Choose one of: wall, floor, exit, player."
M12_FMT_SOKO, M12_FMT_MAZE = '"<wall|floor|goal|box|player>"', '"<wall|floor|exit|player>"'
M3_TYPES_MAZE = ('"type": what this action does. Choose one:\n'
                 '  "walk": the player moves into an empty floor cell;\n'
                 '  "wall": the player walks into a wall and does not move;\n'
                 '  "exit": the player moves into the exit cell.')
M3_FMT_SOKO, M3_FMT_MAZE = '"<walk|wall|push|box_wall|box_box>"', '"<walk|wall|exit>"'


def load_shared(code):
    sys.path.insert(0, str(Path(code) / 'shared'))
    import prompts, skin_maker, soko_map
    return prompts, skin_maker, soko_map


def segments(P, SK, task, skin):
    """[(sokoban text, maze text)] for one task/condition, in prompt order."""
    seg = []
    if task in ('M0', 'M3', 'M4'): seg.append((P.RULES, MAZE_RULES))
    if skin: seg.append((f"The image shows a Sokoban board. {SK.legend_for(skin)}", f"The image shows a maze board. {MAZE_SKIN_LEGEND[skin]}"))
    else: seg.append((P.LEGEND_TXT, MAZE_LEGEND_TXT))
    if task == 'M0': seg.append((M0_GOAL_SOKO, M0_GOAL_MAZE))
    if task == 'M12': seg += [(M12_CHOICE_SOKO, M12_CHOICE_MAZE), (M12_FMT_SOKO, M12_FMT_MAZE)]
    if task == 'M3': seg += [(P.E3_TYPES, M3_TYPES_MAZE), (M3_FMT_SOKO, M3_FMT_MAZE)]
    return seg


def swap(text, pairs, forward=True):
    for a, b in pairs:
        src, dst = (a, b) if forward else (b, a)
        if text.count(src) != 1: raise ValueError(f'SEGMENT_NOT_UNIQUE: {src[:60]!r} x{text.count(src)}')
        text = text.replace(src, dst)
    return text


def soko_prompt(P, SK, SM, task, rows, cond, extra):
    """The Sokoban prompt function applied to this maze board (with the Sokoban legend for the skin)."""
    name, skin, line, ruler = cond; n, m = len(rows), len(rows[0]); mod = 'image' if skin else 'text'
    legend = SK.legend_for(skin) if skin else None; text = SM.to_text(rows)
    if task == 'M0': return P.prompt_e0(mod, legend=legend, text=text)
    if task == 'M12':
        marks = SM.mark_layer(rows, {tuple(extra['dot']): 'X'})
        return P.prompt_e12(mod, n=n, m=m, ruler=ruler, legend=legend, text=SM.to_text_ruler(text) if ruler else text,
                            marks=SM.to_text_ruler(marks) if ruler else marks)
    if task == 'M3': return P.prompt_e3(mod, action=extra['action'], n=n, m=m, legend=legend, text=text)
    return P.prompt_e4(mod, actions=extra['actions'], n=n, m=m, legend=legend, text_ruler=SM.to_text_ruler(text))


def conditions(task):
    """gp1118: meadow + grid line images; text without ruler; P3 text only."""
    if task == 'M12': return [('img_meadow_line', 'meadow', True, False), ('img_meadow_line_ruler', 'meadow', True, True), ('text', None, None, False)]
    if task == 'M0': return [('img_warehouse_line', 'warehouse', True, False)]
    return [('text', None, None, False)]


def cases(task, boards):
    """(board, case_id, extra, answer) like runtime/dataset."""
    out = []
    for b in boards:
        if task == 'M0':
            out.append((b, b['board_id'] + 'C01', dict(cap=b['cap'], shortest=b['shortest'], bucket=b['bucket']), {'actions': b['reference']}))
        elif task == 'M12':
            for i, d in enumerate(b['dots'], 1):
                out.append((b, f"{b['board_id']}C{i:02d}", dict(d), {'object': d['category'], 'position': list(d['dot'])}))
        elif task == 'M3':
            out.append((b, b['board_id'].replace('B', 'C', 1), dict(action=b['action'], type=b['type'], start=b['start'], end=b['end']),
                        {'start': list(b['start']), 'type': b['type'], 'end': list(b['end'])}))
        else:
            for s in b['sequences']:
                ex = {k: v for k, v in s.items()}; out.append((b, f"{b['board_id']}H{s['h']:02d}", ex, {'trajectory': s['trajectory']}))
    return out


def build(code, root, images=True):
    P, SK, SM = load_shared(code); code = Path(code); root = Path(root)
    pub_dir = code / 'data/public'; (pub_dir / 'images').mkdir(parents=True, exist_ok=True); (code / 'data/private').mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in TASKS:
        boards = [json.loads(l) for l in open(root / f'data/boards_{task}.jsonl')]
        public, index, answers, handbook = [], [], [], []
        for b, case, extra, answer in cases(task, boards):
            rows = b['rows']
            for cond in conditions(task):
                name, skin, line, ruler = cond; imgs = []
                if skin:
                    rel = f'images/{case}__{name}.png'; imgs = [rel]
                    if images: SK.render_map(rows, str(pub_dir / rel), tiles_root=str(Path(code) / 'skins'), skin=skin, line=line, ruler=ruler, hotspot_cell=extra.get('dot') if task == 'M12' else None)
                prompt = swap(soko_prompt(P, SK, SM, task, rows, cond, extra), segments(P, SK, task, skin))
                pub = {'sample_id': f'{case}__{name}', 'protocol_id': PROTOCOL, 'task': task, 'base_case_id': case,
                       'condition': {'name': name, 'modality': 'image' if skin else 'text', 'skin': skin, 'line': line, 'ruler': ruler, 'assistance': None},
                       'prompt': prompt, 'images': imgs, 'max_new_tokens': MAX_NEW_TOKENS[task]}
                meta = {k: v for k, v in b.items() if k not in ('dots', 'sequences')}
                meta.update(extra); meta.update(sample_id=pub['sample_id'], task=task, base_case_id=case, condition=pub['condition'])
                public.append(pub); index.append(meta); answers.append({'sample_id': pub['sample_id'], 'answer': answer})
                handbook.append(dict(sample_id=pub['sample_id'], condition=pub['condition'], images=imgs, prompt=prompt, answer=answer,
                                     meta=meta, max_new_tokens=MAX_NEW_TOKENS[task]))
        assert len(public) == EXPECTED[task], (task, len(public))
        wl = lambda p, rs: Path(p).write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for r in rs))
        wl(pub_dir / f'{task}.jsonl', public); wl(code / f'data/private/{task}-index.jsonl', index); wl(code / f'data/private/{task}-answers.jsonl', answers)
        (root / task / 'data').mkdir(parents=True, exist_ok=True); wl(root / task / 'data/items.jsonl', handbook)
        summary[task] = dict(items=len(public), cases=len(public) // len(conditions(task)), boards=len(boards))
        print(task, summary[task], flush=True)
    return summary


def check_sheet(code, root):
    P, SK, SM = load_shared(code); code = Path(code); root = Path(root); entries = []
    rng = random.Random(7)
    for task in TASKS:
        idx = [json.loads(l) for l in open(code / f'data/private/{task}-index.jsonl')]
        ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(code / f'data/private/{task}-answers.jsonl')}
        pub = {json.loads(l)['sample_id']: json.loads(l) for l in open(code / f'data/public/{task}.jsonl')}
        picks = []
        for cn in [c[0] for c in conditions(task)]:
            cand = [r for r in idx if r['condition']['name'] == cn]; picks.append(rng.choice(cand))
        if task == 'M12': picks = picks[:4] + [r for r in picks if r['condition']['name'] == 'text_ruler']
        for r in picks:
            a = json.dumps(ans[r['sample_id']], separators=(',', ':'))
            if task == 'M4': a = r['actions'] + ' -> final ' + str(ans[r['sample_id']]['trajectory'][-1])
            if task == 'M0': a = f"L={r['shortest']} {r['bucket']} cap={r['cap']} {a}"
            cap = f"{r['sample_id']}\n{a[:70]}"
            text = None
            if not pub[r['sample_id']]['images']:
                text = SM.to_text_ruler(SM.to_text(r['rows'])) if r['condition']['ruler'] else SM.to_text(r['rows'])
                if task == 'M12': text += '\n\n' + SM.mark_layer(r['rows'], {tuple(r['dot']): 'X'})
            entries.append((str(code / 'data/public' / pub[r['sample_id']]['images'][0]) if pub[r['sample_id']]['images'] else None, cap, text))
    SK.contact_sheet(entries, str(root / 'data/check_sheet.png'), cols=5)
    return len(entries)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--code', required=True); ap.add_argument('--root', default=str(HERE)); ap.add_argument('--no-images', action='store_true')
    a = ap.parse_args()
    s = build(a.code, a.root, images=not a.no_images)
    if not a.no_images: print('check_sheet entries', check_sheet(a.code, a.root))
    print(json.dumps(s))
