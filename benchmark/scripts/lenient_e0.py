#!/usr/bin/env python3
"""Robustness check (appendix only): re-score v0.6 E0 answers with a lenient action parser that also accepts a list of
letters (["R","D",...]) or a bare letter string. Main v0.6 scores are unchanged. Reads the frozen v0.6 per-item files."""
import ast, csv, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
V06 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V06)); sys.path.insert(0, str(V06 / 'shared'))
from runtime.schemas import e0_replay, actions
from soko_engine import Level
csv.field_size_limit(10**9)

def lenient(final):
    text = re.sub(r'<think>.*?</think>', '', final or '', flags=re.S)
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', text, flags=re.S))):
        try:
            obj = ast.literal_eval(m.group(0).replace('true', 'True').replace('false', 'False'))
        except Exception:
            continue
        v = obj.get('actions') if isinstance(obj, dict) else None
        if isinstance(v, list) and all(isinstance(x, str) for x in v): v = ''.join(v)
        if isinstance(v, str):
            s = re.sub(r'[\s,]', '', v.upper())
            if s and set(s) <= set('UDLR'): return s
    return None

index = {}
for line in open(V06 / 'data/private/E0-index.jsonl'):
    r = json.loads(line); index[r['sample_id']] = r
rows_out = []; summary = defaultdict(Counter)
for f in sorted((V06 / 'reports/final/E0/runs').glob('*/per-item.csv')):
    for r in csv.DictReader(open(f, encoding='utf-8-sig')):
        if r.get('repeat', '0') != '0': continue
        model, cond = r['model_id'], r['condition']
        strict = int(r['success'])
        new = strict; recovered = 0
        if r['outcome'] == 'no_output' and r.get('truncated') != 'True':
            seq = lenient(r['final'])
            if seq is not None:
                ix = index[r['sample_id']]
                res = e0_replay(Level(ix['rows']), seq, ix.get('cap'))
                new = res['success']; recovered = 1
        s = summary[(model, cond)]; s['n'] += 1; s['strict'] += strict; s['lenient'] += new; s['recovered_parse'] += recovered
for (model, cond), s in sorted(summary.items()):
    rows_out.append(dict(model=model, condition=cond, n=s['n'], strict_success=s['strict'], lenient_success=s['lenient'],
                         answers_recovered_by_lenient_parse=s['recovered_parse']))
out = Path(__file__).resolve().parents[1] / 'reports/robustness/e0-lenient-parse.csv'
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
for r in rows_out:
    if r['answers_recovered_by_lenient_parse'] or r['strict_success'] != r['lenient_success']: print(r)
print('written', out)
