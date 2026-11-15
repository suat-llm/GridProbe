"""Rebuild all benchmark E12 prompts with the generator's own prompt calls (gen/shared) and compare byte-for-byte.
Usage: python -I -B verify_e12_prompts.py CODE_ROOT OUT_JSON   (CODE_ROOT = $R/code)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'shared'))
from soko_map import to_text, to_text_ruler, mark_layer   # noqa: E402
from skin_maker import legend_for                          # noqa: E402
import prompts as P                                        # noqa: E402
TILES = os.path.join(HERE, 'skins')
code, out = sys.argv[1], sys.argv[2]
pub = [json.loads(l) for l in open(os.path.join(code, 'data/public/E12.jsonl'))]
idx = {d['sample_id']: d for d in map(json.loads, open(os.path.join(code, 'data/private/E12-index.jsonl')))}
ok = bad = 0; examples = []
for q in pub:
    b = idx[q['sample_id']]; rows = b['rows']; n = len(rows); c = q['condition']; ruler = bool(c['ruler'])
    assert len(rows[0]) == n
    r, cc = b['dot']
    if c['modality'] == 'image':   # exactly the generator's locate q_img call
        p = P.prompt_e12('image', n=n, m=n, ruler=ruler, legend=legend_for(c['skin'], TILES))
    else:                          # exactly the generator's locate q_txt call
        text = to_text(rows); marks = mark_layer(rows, {(r, cc): 'X'})
        p = P.prompt_e12('text', n=n, m=n, ruler=ruler, text=to_text_ruler(text) if ruler else text, marks=to_text_ruler(marks) if ruler else marks)
    if p == q['prompt']: ok += 1
    else:
        bad += 1
        if len(examples) < 3: examples.append(dict(sample_id=q['sample_id'], got=p, want=q['prompt']))
res = dict(items=len(pub), match=ok, mismatch=bad, examples=examples)
json.dump(res, open(out, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'examples'}))
sys.exit(0 if bad == 0 and ok == 2400 else 1)
