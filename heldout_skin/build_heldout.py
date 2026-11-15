#!/usr/bin/env python3
"""Held-out skin E12 (2026-11-07): the formal E12 main-skin items (img_warehouse_line, img_warehouse_line_ruler;
240 + 240) re-rendered in the 'garden' skin (green hedge walls, sand floor, purple-diamond goals, grey-blue metal crates, red player)
which R2 never saw (R2 training skins: warehouse, flat; ft-v11/gen/make_sft_data_v12.py SKINS). Same boards, same dot cells, same
answers, same prompt except the legend sentence (warehouse legend -> garden legend from 皮肤说明.json) and the image.
Usage: build_heldout.py <code-v11 dir> <new code dir>   (new dir must be a fresh copy of code-v11; only E12 data + a freeze are rewritten)
"""
import hashlib, json, sys
from pathlib import Path
SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(DST / 'shared'))
from skin_maker import render_map, legend_for

MAIN = {'img_warehouse_line': 'img_garden_line', 'img_warehouse_line_ruler': 'img_garden_line_ruler'}
tiles = str(DST / 'skins')
L_OLD, L_NEW = legend_for('warehouse', tiles), legend_for('garden', tiles)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rename(sid):
    case, cond = sid.split('__'); return f'{case}__{MAIN[cond]}'


pub = [r for r in rd(SRC / 'data/public/E12.jsonl') if r['condition']['name'] in MAIN]
idx = {r['sample_id']: r for r in rd(SRC / 'data/private/E12-index.jsonl') if r['condition']['name'] in MAIN}
ans = {r['sample_id']: r for r in rd(SRC / 'data/private/E12-answers.jsonl') if r['sample_id'] in idx}
assert len(pub) == 480 and len(idx) == 480 and len(ans) == 480, (len(pub), len(idx), len(ans))
out_pub, out_idx, out_ans = [], [], []
for r in pub:
    sid = r['sample_id']; ix = idx[sid]; new = rename(sid); name = MAIN[r['condition']['name']]
    assert r['prompt'].count(L_OLD) == 1, sid
    img = f'images/{new}.png'
    meta = render_map(ix['rows'], str(DST / 'data/public' / img), tiles_root=tiles, skin='garden', line=ix['condition']['line'],
                      ruler=ix['condition']['ruler'], hotspot_cell=tuple(ix['dot']))
    assert meta['hotspot']['cell'] == list(ix['dot']) and meta['hotspot']['category'] == ans[sid]['answer']['object'], sid
    cond = dict(r['condition'], name=name, skin='garden')
    out_pub.append(dict(r, sample_id=new, condition=cond, images=[img], prompt=r['prompt'].replace(L_OLD, L_NEW)))
    out_idx.append(dict(ix, sample_id=new, condition=cond, heldout_source_sample_id=sid))
    out_ans.append(dict(ans[sid], sample_id=new))
wl = lambda p, rows: Path(p).write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for x in rows))
for p in ('data/public/E12.jsonl', 'data/private/E12-index.jsonl', 'data/private/E12-answers.jsonl'):
    q = DST / p; q.rename(q.with_name(q.name + '.formal-v11'))   # keep the formal copy beside it
wl(DST / 'data/public/E12.jsonl', out_pub); wl(DST / 'data/private/E12-index.jsonl', out_idx); wl(DST / 'data/private/E12-answers.jsonl', out_ans)
files = {p: sha(DST / p) for p in ['data/public/E12.jsonl', 'data/private/E12-index.jsonl', 'data/private/E12-answers.jsonl',
                                    'shared/prompts.py', 'shared/skin_maker.py'] + [x['images'][0] and 'data/public/' + x['images'][0] for x in out_pub]}
fz = dict(files=files, fingerprint=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), protocol_id=out_pub[0]['protocol_id'],
          scope_id='sokostate-heldout-skin-v11', created_by='heldout-skin-v11 (2026-11-07)',
          sources=dict(code_v11_E12_public=sha(SRC / 'data/public/E12.jsonl'), skin='garden', legend_old=L_OLD, legend_new=L_NEW))
(DST / 'manifests/input-freeze-heldout-skin-v11.json').write_text(json.dumps(fz, ensure_ascii=False, indent=1) + '\n')
print('items', len(out_pub), 'freeze files', len(files))
