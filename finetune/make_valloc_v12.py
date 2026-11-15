"""v12: (1) determinism check: data-rationale plain records == ft-v11/data plain records (image path prefix aside), images md5-identical,
items_meta identical except image paths -> the rationale data is exactly the v11 boards/prompts/answers + a think segment;
(2) rationale records == plain records except the answer prefix "<think>\n...\n</think>\n\n" (non-empty);
(3) valloc.jsonl = ALL val locate items (eval200 format: id, task, image, prompt_image, prompt_text, answer, meta) for checkpoint selection;
    eval200 locate ids are a subset (recorded). Usage: make_valloc_v12.py  (writes data-rationale/valloc.jsonl + DATA_CHECK_V12.json)"""
import json, hashlib, os, sys, collections
FT = '/path/to/gridprobe-workdir/ft-v11'; A = FT + '/data'; B = FT + '/data-rationale'
res = dict(); sub = lambda s: s.replace(B + '/images/', A + '/images/')
for split in ('train', 'val'):
    for mod in ('image', 'text'):
        for fmt in ('', '_swift'):
            fa, fb = f'{A}/{split}_{mod}{fmt}.jsonl', f'{B}/{split}_{mod}{fmt}.jsonl'
            la, lb = open(fa).read(), sub(open(fb).read()); res[f'plain_identical_{split}_{mod}{fmt}'] = la == lb
            nr = 0; ok = True
            for x, y in zip(open(fb), open(f'{B}/{split}_{mod}_rationale{fmt}.jsonl')):
                rx, ry = json.loads(x), json.loads(y); ans = rx['messages'][-1]['content']; t = ry['messages'][-1]['content']
                th = t[len('<think>\n'):t.index('\n</think>\n\n')] if t.startswith('<think>\n') and '\n</think>\n\n' in t else ''
                ok &= t.endswith('\n</think>\n\n' + ans) and len(th.strip()) > 20
                ry['messages'][-1]['content'] = ans; ok &= rx == ry; nr += 1
            res[f'rationale_ok_{split}_{mod}{fmt}'] = dict(ok=bool(ok), n=nr)
ma = [json.loads(l) for l in open(A + '/items_meta.jsonl')]; mb = [json.loads(l) for l in open(B + '/items_meta.jsonl')]
res['items_meta_identical'] = len(ma) == len(mb) and all(json.loads(sub(json.dumps(b))) == a for a, b in zip(ma, mb))
bad = 0
for a, b in zip(ma, mb):
    if hashlib.md5(open(a['image'], 'rb').read()).digest() != hashlib.md5(open(b['image'], 'rb').read()).digest(): bad += 1
res['images_md5_mismatch'] = bad; res['images_checked'] = len(ma)
vi = [json.loads(l) for l in open(B + '/val_image_swift.jsonl')]; vt = [json.loads(l) for l in open(B + '/val_text_swift.jsonl')]
rows = []
for m, a, b in zip(mb[:1000], vi, vt):
    assert m['meta']['split'] == 'val' and a['images'] == [m['image']] and a['messages'][1]['content'] == m['answer'] == b['messages'][1]['content']
    if m['meta']['task'] != 'locate': continue
    rows.append(dict(id=m['id'], task='locate', image=m['image'], prompt_image=a['messages'][0]['content'][len('<image>'):],
                     prompt_text=b['messages'][0]['content'], answer=json.loads(m['answer']), meta=m['meta']))
rows.sort(key=lambda r: r['id'])
with open(B + '/valloc.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
e200 = [json.loads(l) for l in open(A + '/eval200.jsonl')]; ids = {r['id'] for r in rows}
e200loc = [r['id'] for r in e200 if r['task'] == 'locate']
res['valloc'] = dict(n=len(rows), size=dict(sorted(collections.Counter(r['meta']['n'] for r in rows).items())),
                     ruler=dict(collections.Counter(str(r['meta']['ruler']) for r in rows)), skin=dict(collections.Counter(r['meta']['skin'] for r in rows)),
                     eval200_locate_n=len(e200loc), eval200_locate_subset=all(i in ids for i in e200loc))
pr = {r['id']: r for r in rows}
res['valloc_prompts_equal_eval200'] = all(pr[r['id']]['prompt_image'] == r['prompt_image'] and pr[r['id']]['answer'] == r['answer'] for r in e200 if r['task'] == 'locate')
res['ok'] = all(v if isinstance(v, bool) else v.get('ok', True) if isinstance(v, dict) else True for v in res.values()) and bad == 0
json.dump(res, open(B + '/DATA_CHECK_V12.json', 'w'), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res['ok'] else 1)
