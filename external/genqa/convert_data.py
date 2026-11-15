#!/usr/bin/env python3
"""v11 genqa: convert the downloaded MMStar / GSM8K parquets into items jsonl (+ image files).
Run with the relcf benchmarks env (pyarrow):  python -I convert_data.py <G=$R/v11-genqa/data>
Prompts are fixed here (see PROVENANCE.md). Images are written with their ORIGINAL bytes (no re-encode)."""
import sys, json, random, hashlib, re
import pyarrow.parquet as pq
G = sys.argv[1]
MMSTAR_SUFFIX = "\nAnswer with the option's letter from the given choices directly."
GSM_SUFFIX = "\nPut the final answer after '####'."
def ext(b):
    if b[:3] == b'\xff\xd8\xff': return 'jpg'
    if b[:8] == b'\x89PNG\r\n\x1a\n': return 'png'
    raise ValueError('unknown image format ' + repr(b[:8]))
import os
os.makedirs(G + '/mmstar/images', exist_ok=True)
rows = pq.read_table(G + '/raw/mmstar.parquet').to_pylist()
assert len(rows) == 1500
exts = {}
with open(G + '/mmstar/items.jsonl', 'w') as f:
    for r in rows:
        e = ext(r['image']); exts[e] = exts.get(e, 0) + 1
        rel = 'images/%04d.%s' % (r['index'], e)
        open(G + '/mmstar/' + rel, 'wb').write(r['image'])
        assert r['answer'] in 'ABCD' and len(r['answer']) == 1
        f.write(json.dumps(dict(id='mmstar-%04d' % r['index'], index=r['index'], category=r['category'], l2_category=r['l2_category'],
                                image=rel, image_sha256=hashlib.sha256(r['image']).hexdigest(), question=r['question'],
                                prompt=r['question'] + MMSTAR_SUFFIX, gold=r['answer'], meta_info=r['meta_info']), ensure_ascii=False) + '\n')
print('mmstar', len(rows), exts)
os.makedirs(G + '/gsm8k', exist_ok=True)
rows = pq.read_table(G + '/raw/gsm8k-main-test-00000-of-00001.parquet').to_pylist()
assert len(rows) == 1319
idx = sorted(random.Random(2027).sample(range(len(rows)), 300))
with open(G + '/gsm8k/items.jsonl', 'w') as f:
    for i in idx:
        r = rows[i]
        gold = r['answer'].split('####')[-1].strip().replace(',', '')
        float(gold)
        f.write(json.dumps(dict(id='gsm8k-test-%04d' % i, row=i, question=r['question'], prompt=r['question'] + GSM_SUFFIX,
                                gold=gold, gold_solution=r['answer']), ensure_ascii=False) + '\n')
print('gsm8k', len(idx), 'first rows', idx[:10])
