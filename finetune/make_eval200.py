"""Fixed 200-item eval set from the val split: 120 locate / 40 lookup / 40 transcribe (Random(2027)), both modalities.
Usage: python make_eval200.py DATA_DIR OUT_JSONL"""
import json, random, sys, collections
data, out = sys.argv[1:3]
meta = [json.loads(l) for l in open(f'{data}/items_meta.jsonl')]
vi = [json.loads(l) for l in open(f'{data}/val_image_swift.jsonl')]; vt = [json.loads(l) for l in open(f'{data}/val_text_swift.jsonl')]
assert len(vi) == len(vt) == 1000
rows = []
for m, a, b in zip(meta[:1000], vi, vt):
    assert m['meta']['split'] == 'val' and a['images'] == [m['image']] and a['messages'][1]['content'] == m['answer'] == b['messages'][1]['content']
    assert a['messages'][0]['content'].startswith('<image>')
    rows.append(dict(id=m['id'], task=m['meta']['task'], image=m['image'], prompt_image=a['messages'][0]['content'][len('<image>'):],
                     prompt_text=b['messages'][0]['content'], answer=json.loads(m['answer']), meta=m['meta']))
rng = random.Random(2027); by = collections.defaultdict(list)
for r in rows: by[r['task']].append(r)
pick = []
for task, k in (('locate', 120), ('lookup', 40), ('transcribe', 40)): pick += rng.sample(sorted(by[task], key=lambda r: r['id']), k)
pick.sort(key=lambda r: r['id'])
with open(out, 'w') as f:
    for r in pick: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(json.dumps(dict(n=len(pick), task=dict(collections.Counter(r['task'] for r in pick)), size=dict(sorted(collections.Counter(r['meta']['n'] for r in pick).items())),
                      ruler=dict(collections.Counter(str(r['meta']['ruler']) for r in pick)))))
