#!/usr/bin/env python3
"""gp1118 step 0 (advisor answers 11-18, "换皮肤"): Sokoban skin-only control. The formal items re-rendered in two new skins
(meadow, bluebrick; tiles cut from the advisor's 48-px examples, see tiles/README_gp1118.md):
  E12 img_warehouse_line (240: 120 boards x 2 dots, no ruler) -> img_bluebrick_line, img_meadow_line
  E3  image (300, warehouse + grid line)                         -> image_bluebrick
Same boards, dots, actions and answers; prompt changes only in the legend sentence (warehouse legend -> new legend from
皮肤说明.json). Self-check: re-rendering every source item in warehouse reproduces the formal PNG pixel-for-pixel (PNG bytes differ only by encoder).
Usage: build_skin.py <code-v11 dir> <new code dir (fresh copy of code-v11 incl. new tiles)>
"""
import hashlib, json, sys
from pathlib import Path
SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(DST / 'shared'))
from skin_maker import render_map, legend_for
tiles = str(DST / 'skins')
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
from PIL import Image
px = lambda p: hashlib.sha256(Image.open(p).convert('RGB').tobytes()).hexdigest()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
wl = lambda p, rows: Path(p).write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n' for x in rows))
L_OLD = legend_for('warehouse', tiles)
PLAN = {'E12': ('img_warehouse_line', [('bluebrick', 'img_bluebrick_line'), ('meadow', 'img_meadow_line')], 240),
        'E3': ('image', [('bluebrick', 'image_bluebrick')], 300)}
files, chk = {}, {}
for task, (src_cond, targets, nexp) in PLAN.items():
    pub = [r for r in rd(SRC / f'data/public/{task}.jsonl') if r['condition']['name'] == src_cond]
    idx = {r['sample_id']: r for r in rd(SRC / f'data/private/{task}-index.jsonl')}
    ans = {r['sample_id']: r for r in rd(SRC / f'data/private/{task}-answers.jsonl')}
    assert len(pub) == nexp, (task, len(pub))
    out_pub, out_idx, out_ans = [], [], []; same = 0
    for r in pub:
        sid = r['sample_id']; ix = idx[sid]; c = ix['condition']; dot = tuple(ix['dot']) if task == 'E12' else None
        tmp = DST / 'tmp_recheck.png'
        render_map(ix['rows'], str(tmp), tiles_root=tiles, skin='warehouse', line=c['line'], ruler=c['ruler'], hotspot_cell=dot)
        same += px(tmp) == px(SRC / 'data/public' / r['images'][0])
        assert r['prompt'].count(L_OLD) == 1, sid
        for skin, name in targets:
            new = f"{r['base_case_id']}__{name}"; img = f'images/{new}.png'
            meta = render_map(ix['rows'], str(DST / 'data/public' / img), tiles_root=tiles, skin=skin, line=c['line'], ruler=c['ruler'], hotspot_cell=dot)
            if task == 'E12': assert meta['hotspot']['cell'] == list(dot) and meta['hotspot']['category'] == ans[sid]['answer']['object'], sid
            cond = dict(r['condition'], name=name, skin=skin)
            out_pub.append(dict(r, sample_id=new, condition=cond, images=[img], prompt=r['prompt'].replace(L_OLD, legend_for(skin, tiles))))
            out_idx.append(dict(ix, sample_id=new, condition=cond, skin_source_sample_id=sid))
            out_ans.append(dict(ans[sid], sample_id=new))
    (DST / 'tmp_recheck.png').unlink()
    assert same == nexp, (task, 'warehouse re-render mismatch', same, nexp)
    chk[task] = dict(source_items=nexp, warehouse_rerender_pixel_identical=same, new_items=len(out_pub))
    for p in (f'data/public/{task}.jsonl', f'data/private/{task}-index.jsonl', f'data/private/{task}-answers.jsonl'):
        q = DST / p; q.rename(q.with_name(q.name + '.formal-v11'))
    wl(DST / f'data/public/{task}.jsonl', out_pub); wl(DST / f'data/private/{task}-index.jsonl', out_idx); wl(DST / f'data/private/{task}-answers.jsonl', out_ans)
    for p in (f'data/public/{task}.jsonl', f'data/private/{task}-index.jsonl', f'data/private/{task}-answers.jsonl'): files[p] = sha(DST / p)
    for x in out_pub: files['data/public/' + x['images'][0]] = sha(DST / 'data/public' / x['images'][0])
for p in ('shared/prompts.py', 'shared/skin_maker.py', 'skins/皮肤说明.json'): files[p] = sha(DST / p)
fz = dict(files=files, fingerprint=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), protocol_id=out_pub[0]['protocol_id'],
          scope_id='gp1118-skin', created_by='gp1118 step 0 skin-only control (advisor answers 2026-11-18)', checks=chk)
(DST / 'manifests/input-freeze-gp1118-skin.json').write_text(json.dumps(fz, ensure_ascii=False, indent=1) + '\n')
print(json.dumps(chk), 'freeze files', len(files))
