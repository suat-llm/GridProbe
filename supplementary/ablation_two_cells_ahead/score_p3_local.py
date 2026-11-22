# -*- coding: utf-8 -*-
"""Score experiment A (P3 with the two cells ahead given).

Usage:
  python3 score_p3_local.py --items items.jsonl --raw "outputs/**/*.json" "outputs/*.jsonl" [--out report]
  python3 score_p3_local.py --items items.jsonl --selftest

--raw accepts one JSON file per call (formal raw/<sample_id>.json) and/or .jsonl files. Each record needs
"sample_id" and the model answer in "final_text" (or "final" / "raw_text" / "raw"); the model name is read from
"model_id" or "model" (or pass --model NAME when every file is from one model). Only repeat 0 is scored.
Output: report.md and report.csv with, per model and condition: outcome-type accuracy with a 95% bootstrap interval
(10,000 resamples over items), accuracy per true type, the predicted-type counts, the share of "blocked" predictions
(60% of the items are blocked), and the share of answers that could not be parsed.
"""
import argparse, glob, json, os, random, re
from collections import Counter, defaultdict
TYPES = ['walk', 'wall', 'push', 'box_wall', 'box_box']; BLOCKED = {'wall', 'box_wall', 'box_box'}

def parse_answer(text):
    if text is None: return None
    if '</think>' in text: text = text.split('</think>')[-1]
    s = re.sub(r'<think>.*?</think>', '', text, flags=re.S).replace('```json', '```')
    for e in reversed([i for i, ch in enumerate(s) if ch == '}']):
        depth = 0
        for b in range(e, -1, -1):
            if s[b] == '}': depth += 1
            elif s[b] == '{':
                depth -= 1
                if depth == 0:
                    try:
                        v = json.loads(s[b:e + 1])
                        if isinstance(v, dict): return v
                    except Exception: pass
                    break
    return None

def as_pos(v):
    try:
        if isinstance(v, dict): v = [v.get('row'), v.get('column', v.get('col'))]
        if isinstance(v, str): v = [int(x) for x in re.findall(r'-?\d+', v)]
        if isinstance(v, (list, tuple)) and len(v) == 2: return [int(v[0]), int(v[1])]
    except Exception: pass
    return None

def boot(xs, n=10000, seed=20261015):
    rng = random.Random(seed); m = len(xs); mean = 100 * sum(xs) / m
    bs = sorted(100 * sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return mean, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]

def load(patterns, model=None):
    out = []
    for pat in patterns:
        for f in sorted(glob.glob(pat, recursive=True)):
            recs = [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()] if f.endswith('.jsonl') else [json.load(open(f, encoding='utf-8'))]
            for r in recs:
                if not isinstance(r, dict) or 'sample_id' not in r or r.get('repeat', 0) != 0: continue
                out.append({'sample_id': r['sample_id'], 'model': model or r.get('model_id') or r.get('model') or 'model',
                            'text': r.get('final_text') or r.get('final') or r.get('raw_text') or r.get('raw') or ''})
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--items', default='items.jsonl'); ap.add_argument('--raw', nargs='*', default=[])
    ap.add_argument('--model', default=None); ap.add_argument('--out', default='report'); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    items = {}
    for l in open(a.items, encoding='utf-8'):
        it = json.loads(l); items[it['sample_id']] = it
    if a.selftest:
        recs = [{'sample_id': k, 'model': 'oracle', 'text': json.dumps({'start': v['answer']['start'], 'type': v['answer']['type'], 'end': v['answer']['end']})} for k, v in items.items()]
        recs += [{'sample_id': k, 'model': 'always_push', 'text': '{"type": "push"}'} for k in items]
    else: recs = load(a.raw, a.model)
    G = defaultdict(dict)
    for r in recs:
        if r['sample_id'] in items: G[(r['model'], items[r['sample_id']]['condition']['name'])][r['sample_id']] = r['text']
    rows = []; md = ['| model | condition | n | type acc. [95% CI] | walk | wall | push | box_wall | box_box | predicted blocked % | unparsed % | start acc. | predicted counts |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (model, cond), d in sorted(G.items()):
        ok = []; by = defaultdict(list); pred = Counter(); bad = 0; st = []
        for sid, text in d.items():
            ans = items[sid]['answer']; v = parse_answer(text) or {}; t = v.get('type') if isinstance(v.get('type'), str) else None
            if t not in TYPES: bad += 1; t = None
            ok.append(int(t == ans['type'])); by[ans['type']].append(int(t == ans['type'])); pred[t or 'unparsed'] += 1
            if cond == 'text_hint': st.append(int(as_pos(v.get('start')) == ans['start']))
        n = len(ok); m, lo, hi = boot(ok); blocked = 100 * sum(pred[t] for t in BLOCKED) / n
        row = {'model': model, 'condition': cond, 'n': n, 'type_acc': round(m, 1), 'ci_low': round(lo, 1), 'ci_high': round(hi, 1),
               **{f'acc_{t}': round(100 * sum(by[t]) / max(len(by[t]), 1), 1) for t in TYPES}, 'pred_blocked_pct': round(blocked, 1),
               'unparsed_pct': round(100 * bad / n, 1), 'start_acc': round(100 * sum(st) / len(st), 1) if st else '', 'pred_counts': dict(pred)}
        rows.append(row)
        md.append(f"| {model} | {cond} | {n} | {m:.1f} [{lo:.1f}, {hi:.1f}] | " + ' | '.join(str(row[f'acc_{t}']) for t in TYPES) + f" | {blocked:.1f} | {row['unparsed_pct']} | {row['start_acc']} | {dict(pred)} |")
        if n != 300: md.append(f"| ⚠ {model} / {cond}: {n} items scored, 300 expected | | | | | | | | | | | | |")
    open(a.out + '.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    import csv
    with open(a.out + '.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['model']); w.writeheader(); [w.writerow(r) for r in rows]
    print('\n'.join(md))

if __name__ == '__main__':
    main()
