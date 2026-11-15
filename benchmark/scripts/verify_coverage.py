#!/usr/bin/env python3
"""Completeness check of every formal result against the guide (2.2 inputs per experiment, 2.5 item counts).
Reads the frozen v0.6 per-item results (reports/final) and the v0.7 closed-model second-half runs; no model calls."""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
V07 = Path(__file__).resolve().parents[1]; V06 = V07.parent
csv.field_size_limit(10 ** 9)
OPEN_VLM = ['Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-VL-32B-Instruct', 'OpenGVLab/InternVL3_5-8B-HF', 'openbmb/MiniCPM-V-4_6']
TEXT = ['Qwen/Qwen3-8B:nothink', 'Qwen/Qwen3-8B:thinking', 'Qwen/Qwen3-32B:nothink']
CLOSED = ['gpt-6.1-sol', 'gemini-3.8-flash']
THINK = {'Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-8B:thinking'}
# guide 2.2 / 2.5: inputs per experiment and unique items per input
GUIDE = dict(E0=dict(vlm=['img_flat_line', 'img_flat_noline', 'img_warehouse_line', 'img_warehouse_noline', 'text'], text=['text'], per=225),
             E12=dict(vlm=['img_flat_line', 'img_flat_line_ruler', 'img_flat_noline', 'img_flat_noline_ruler', 'img_warehouse_line', 'img_warehouse_line_ruler',
                           'img_warehouse_noline', 'img_warehouse_noline_ruler', 'text', 'text_ruler'], text=None, per=240),
             E3=dict(vlm=['image', 'text'], text=['text'], per=300), E4=dict(vlm=['image_ruler', 'text_ruler'], text=['text_ruler'], per=480))
CLOSED_PLAN = dict(E0=(['img_warehouse_line', 'text'], 'full (v0.6 first half + v0.7 second half)'), E12=(None, 'full (v0.6 first half + v0.7 second half)'),
                   E3=(['image', 'text'], 'first half (guide 2.4)'), E4=(['image_ruler', 'text_ruler'], 'first half (guide 2.4)'))
pub = {t: {json.loads(l)['sample_id']: json.loads(l) for l in open(V07 / f'data/v06/public/{t}.jsonl')} for t in GUIDE}

def per_item(task):
    out = defaultdict(list)
    for f in sorted((V06 / 'reports/final' / task / 'runs').glob('*/per-item.csv')):
        for r in csv.DictReader(open(f, encoding='utf-8-sig')): out[r['model_id']].append(r)
    return out

def h2_items(m, t):
    base = V07 / 'runs/server/h2'
    ids = set()
    for d in sorted(base.glob(f'v07-h2-{m}-{t}*')):
        for p in (d / 'raw').glob('*.json'):
            r = json.loads(p.read_text())
            if r.get('repeat') == 0: ids.add(r['sample_id'])
    return ids

rows, problems = [], []
for t, g in GUIDE.items():
    items = per_item(t)
    half_cases = None
    for m in OPEN_VLM + TEXT + CLOSED:
        if m in TEXT and g['text'] is None: continue
        rs = items.get(m, [])
        main = [r for r in rs if r.get('repeat', '0') == '0']
        reps = Counter(r.get('repeat', '0') for r in rs)
        conds = Counter(r['condition'] for r in main)
        if m in CLOSED:
            want_conds = CLOSED_PLAN[t][0] or g['vlm']; scope = CLOSED_PLAN[t][1]
            extra = h2_items(m, t) if t in ('E0', 'E12') else set()
            ids = {r['sample_id'] for r in main} | extra
            per_cond = Counter(pub[t][s]['condition']['name'] for s in ids)
            want = {c: (g['per'] if t in ('E0', 'E12') else None) for c in want_conds}
        else:
            want_conds = g['text'] if m in TEXT else g['vlm']; scope = 'full'
            per_cond = conds; want = {c: g['per'] for c in want_conds}
        missing_conds = sorted(set(want_conds) - set(per_cond)); extra_conds = sorted(set(per_cond) - set(want_conds))
        short = {c: (per_cond.get(c, 0), n) for c, n in want.items() if n is not None and per_cond.get(c, 0) != n}
        dup = len(main) - len({r['sample_id'] for r in main})
        ok = not (missing_conds or extra_conds or short or dup)
        if m in CLOSED and t in ('E3', 'E4'):
            ok = ok and len(set(per_cond.values())) == 1
        rows.append(dict(task=t, model=m, scope=scope, items_main=sum(per_cond.values()), per_condition=dict(sorted(per_cond.items())),
                         repeats=dict(sorted(reps.items())) if m in THINK else None, missing_conditions=missing_conds, extra_conditions=extra_conds,
                         count_mismatch=short, duplicate_items=dup, status='OK' if ok else 'CHECK'))
        if not ok: problems.append(rows[-1])
out = V07 / 'reports/verification/coverage.json'
out.write_text(json.dumps(dict(rows=rows, problems=problems), ensure_ascii=False, indent=1))
for r in rows:
    print(f"{r['status']:5} {r['task']:4} {r['model']:28} {r['items_main']:5} {r['scope'][:28]:28} reps={r['repeats']} {r['count_mismatch'] or ''} {r['missing_conditions'] or ''}")
print('problems:', len(problems))
