#!/usr/bin/env python3
"""Build the SokoState-Bench v0.7 add-on inputs from the frozen v0.6 cases (data/v06/).

Every add-on item reuses a v0.6 base case (same board, same answer) and changes exactly one thing:
  E0  img_warehouse_line_ruler      row/column numbers drawn on the main-skin image          (225)
  E0  text_reason                   'Return ONLY ... no explanation' relaxed (thinking control) (225)
  E0  text_budget4096, img_warehouse_line_budget4096
                                    non-thinking token limit 1,024 -> 4,096; 6x6 levels, 1-2 boxes (2 x 50)
  E3  image_ruler, text_ruler       row/column numbers on image / text                        (2 x 300)
  E4  text_ruler_reason             reasoning-allowed prompt for the text input                (480)
  E12 cell{32,48,64,96}_{a,s}       main skin, no ruler; cell size in px, board aligned to the 32-px token grid
                                    (a) or shifted by 16 px (s)                                  (8 x 240)
  E5  e0_board, e3_board            copy the whole board from the main-skin image (new task)    (225 + 300)
Usage: build_v07.py   (writes data/public, data/private; never touches data/v06)
"""
import json, math, sys
from collections import OrderedDict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'shared'))
from runtime.common import V07_PROTOCOL, write_jsonl, read_jsonl
from soko_map import to_text, to_text_ruler, mark_layer
from skin_maker import render_map, legend_for
import prompts as P

PUB, PRIV, V06 = ROOT / 'data/public', ROOT / 'data/private', ROOT / 'data/v06'
BUDGET = {'E0': 32768, 'E12': 16384, 'E3': 16384, 'E4': 16384, 'E5': 16384}


def base_rows(task, condition):
    """One v0.6 private row per base case, taken from the named v0.6 condition, with its answer."""
    ix = [r for r in read_jsonl(V06 / f'private/{task}-index.jsonl') if r['condition']['name'] == condition]
    ans = {r['sample_id']: r['answer'] for r in read_jsonl(V06 / f'private/{task}-answers.jsonl')}
    return [(r, ans[r['sample_id']]) for r in ix]


def cond(name, skin, line, ruler):
    return {'name': name, 'modality': 'image' if skin else 'text', 'skin': skin, 'line': line, 'ruler': ruler, 'assistance': None}


def render(rows, image, **kw):
    render_map(rows, str(PUB / image), skin=kw.pop('skin', 'warehouse'), line=kw.pop('line', True), **kw)
    return [image]


class Out:
    def __init__(self):
        self.items = {t: [] for t in BUDGET}

    def add(self, task, base, answer, condition, prompt, images, source_condition, extra=None):
        sid = f"{base['base_case_id']}__{condition['name']}"
        instruct = 4096 if condition['name'].endswith('_budget4096') else 1024
        pub = OrderedDict(sample_id=sid, protocol_id=V07_PROTOCOL, task=task, base_case_id=base['base_case_id'],
                          condition=condition, prompt=prompt, images=images,
                          max_new_tokens={'instruct': instruct, 'thinking': BUDGET[task]})
        private = dict(base, **(extra or {}))
        private.update(sample_id=sid, task=task, condition=condition, v06_source_sample_id=base['sample_id'],
                       v06_source_condition=source_condition)
        self.items[task].append((pub, private, {'sample_id': sid, 'answer': answer}))


def canvas_for(n, cell):
    need = n * cell + 2 * 32 + 16
    return 768 if need <= 768 else int(math.ceil(need / 32) * 32)


def main():
    out = Out(); legend = legend_for('warehouse')
    # ---- E0
    for b, a in base_rows('E0', 'img_warehouse_line'):
        c = cond('img_warehouse_line_ruler', 'warehouse', True, True)
        out.add('E0', b, a, c, P.prompt_e0_ruler(legend=legend), render(b['rows'], f"images/{b['base_case_id']}__{c['name']}.png", ruler=True), 'img_warehouse_line')
    for b, a in base_rows('E0', 'text'):
        out.add('E0', b, a, cond('text_reason', None, None, False), P.with_reason(P.prompt_e0('text', text=to_text(b['rows']))), [], 'text')
    for src in ('img_warehouse_line', 'text'):
        for b, a in base_rows('E0', src):
            if b['n'] != 6 or b['k'] not in (1, 2):
                continue
            c = cond(src + '_budget4096', 'warehouse' if src != 'text' else None, True if src != 'text' else None, False)
            images = render(b['rows'], f"images/{b['base_case_id']}__{c['name']}.png") if src != 'text' else []
            prompt = P.prompt_e0('image', legend=legend) if src != 'text' else P.prompt_e0('text', text=to_text(b['rows']))
            out.add('E0', b, a, c, prompt, images, src)
    # ---- E3
    for b, a in base_rows('E3', 'image'):
        c = cond('image_ruler', 'warehouse', True, True)
        out.add('E3', b, a, c, P.prompt_e3_ruler('image', action=b['action'], n=b['n'], m=b['m'], legend=legend),
                render(b['rows'], f"images/{b['base_case_id']}__{c['name']}.png", ruler=True), 'image')
    for b, a in base_rows('E3', 'text'):
        out.add('E3', b, a, cond('text_ruler', None, None, True),
                P.prompt_e3_ruler('text', action=b['action'], n=b['n'], m=b['m'], text_ruler=to_text_ruler(to_text(b['rows']))), [], 'text')
    # ---- E4
    for b, a in base_rows('E4', 'text_ruler'):
        prompt = P.with_reason(P.prompt_e4('text', actions=b['actions'], n=b['n'], m=b['m'], text_ruler=to_text_ruler(to_text(b['rows']))))
        out.add('E4', b, a, cond('text_ruler_reason', None, None, True), prompt, [], 'text_ruler')
    # ---- E12 cell size x token alignment (main skin with grid lines, no ruler)
    for b, a in base_rows('E12', 'img_warehouse_line'):
        for cell in (32, 48, 64, 96):
            for tag, offset in (('a', (0, 0)), ('s', (16, 16))):
                c = cond(f'cell{cell}_{tag}', 'warehouse', True, False)
                canvas = canvas_for(b['n'], cell)
                images = render(b['rows'], f"images/{b['base_case_id']}__{c['name']}.png", cell=cell, canvas=canvas,
                                offset=offset, align=32, hotspot_cell=tuple(b['dot']))
                prompt = P.prompt_e12('image', n=b['n'], m=b['m'], legend=legend)
                out.add('E12', b, a, c, prompt, images, 'img_warehouse_line',
                        extra=dict(cell_px=cell, canvas_px=canvas, token_alignment='aligned' if tag == 'a' else 'shifted_16px'))
    # ---- E5 whole-board copy
    for task, src, name in (('E0', 'img_warehouse_line', 'e0_board'), ('E3', 'image', 'e3_board')):
        for b, _ in base_rows(task, src):
            c = cond(name, 'warehouse', True, False)
            image = f"images/{b['base_case_id']}__{name}.png"
            out.add('E5', b, {'board': list(b['rows'])}, c, P.prompt_e5(legend=legend, n=b['n'], m=b['m']),
                    render(b['rows'], image), src, extra=dict(source_task=task))
    counts = {}
    for task, items in out.items.items():
        write_jsonl(PUB / f'{task}.jsonl', [p for p, _, _ in items])
        write_jsonl(PRIV / f'{task}-index.jsonl', [i for _, i, _ in items])
        write_jsonl(PRIV / f'{task}-answers.jsonl', [x for _, _, x in items])
        counts[task] = len(items)
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
