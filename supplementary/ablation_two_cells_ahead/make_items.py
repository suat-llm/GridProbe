# -*- coding: utf-8 -*-
"""Build the P3-local items (experiment A) from the 300 formal P3 (E3) text items.

Each formal item keeps its board, action and answer. Two new conditions are written:
  text_local : the board is NOT shown; the prompt states what the two cells in front of the player contain; asks for "type" only.
  text_hint  : the formal text prompt, plus one sentence that states what the two cells in front of the player contain; asks start / type / end.
The formal items are recovered from the raw outputs of the formal E3 run (rendered_prompt of the text condition).
Usage: python3 make_items.py <dir of formal E3 raw outputs> <path to sokobench 方案/E3> <out items.jsonl>
"""
import glob, json, os, re, sys
raw_dir, e3_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, e3_dir)
from soko_engine import Level, step_type, DIRS
from prompts import RULES, LEGEND_TXT, JSON, WORD, E3_TYPES, E3_FMT, coord_txt, board_txt, _join, prompt_e3

CELL = {'#': 'a wall', '_': 'an empty floor cell', '.': 'an empty goal cell', '$': 'a box', '*': 'a box (standing on a goal)'}
LOCAL_FMT = '{"type": "<walk|wall|push|box_wall|box_box>"}'

def cell(rows, r, c):
    if not (1 <= r <= len(rows) and 1 <= c <= len(rows[0])): return 'nothing (it is outside the board)'
    return CELL[rows[r - 1][c - 1]]

items = []
for f in sorted(glob.glob(os.path.join(raw_dir, '*.json'))):
    rec = json.load(open(f))
    iid, cond = rec['sample_id'].split('__', 1)
    if cond != 'text' or rec.get('repeat', 0) != 0: continue
    p = rec['rendered_prompt']
    rows = re.search(r'Board:\s*```\s*\n(.*?)```', p, re.S).group(1).strip('\n').split('\n')
    a = re.search(r'about to press ([UDLR])', p).group(1)
    L = Level(rows); n, m = len(rows), len(rows[0]); (r0, c0) = L.player; dr, dc = DIRS[a]
    typ = step_type(L, L.player, L.boxes, a)
    end = [r0 + dr, c0 + dc] if typ in ('walk', 'push') else [r0, c0]
    c1, c2 = cell(rows, r0 + dr, c0 + dc), cell(rows, r0 + 2 * dr, c0 + 2 * dc)
    # the formal prompt must be reproduced exactly by prompt_e3 (guards against a prompt mismatch)
    formal = prompt_e3('text', action=a, n=n, m=m, text='\n'.join(rows))
    assert formal in p, iid
    hint = f"The cell directly in front of the player in that direction contains {c1}, and the next cell in the same direction contains {c2}."
    p_hint = _join(RULES, LEGEND_TXT, coord_txt(n, m), board_txt('\n'.join(rows)),
                   f"The player is about to press {a} (move {WORD[a]}). {hint} Answer three questions.",
                   "\"start\": the player's position now.", E3_TYPES, "\"end\": the player's position after the action.", f"{JSON} {E3_FMT}")
    p_local = _join(RULES, "The board is not shown. Instead, you are told what the two cells in front of the player contain.",
                    f"The player is about to press {a} (move {WORD[a]}).",
                    f"The cell directly in front of the player in that direction contains {c1}.",
                    f"The next cell in the same direction contains {c2}.",
                    "Answer one question.", E3_TYPES, f"{JSON} {LOCAL_FMT}")
    ans = {'start': [r0, c0], 'action': a, 'type': typ, 'end': end, 'ahead1': c1, 'ahead2': c2}
    for name, prompt in (('text_local', p_local), ('text_hint', p_hint)):
        items.append({'sample_id': f'{iid}__{name}', 'exp': 'E3L', 'item_id': iid, 'board_id': iid,
                      'condition': {'name': name, 'modality': 'text', 'skin': None, 'line': None, 'ruler': False},
                      'images': [], 'prompt': prompt, 'answer': ans, 'meta': {'n': n, 'm': m, 'rows': rows},
                      'max_new_tokens': {'instruct': 1024, 'thinking': 16384}})
with open(out, 'w', encoding='utf-8') as f:
    for it in items: f.write(json.dumps(it, ensure_ascii=False) + '\n')
from collections import Counter
print(len(items), 'items;', Counter((i['condition']['name'], i['answer']['type']) for i in items))
