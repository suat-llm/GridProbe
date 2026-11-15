import json, sys, glob, os
ck, vd = sys.argv[1], sys.argv[2]; rows = []
for d in sorted(glob.glob(ck + '/checkpoint-*'), key=lambda p: int(p.rsplit('-', 1)[1])):
    s = json.load(open(f'{vd}/{os.path.basename(d)}/summary.json')); rows.append(dict(checkpoint=os.path.basename(d), step=int(d.rsplit('-', 1)[1]),
        **{k: s[k] for k in ('joint', 'type', 'start', 'end', 'invalid', 'pred_blocked', 'engine')}))
best = max(rows, key=lambda r: (r['joint'], r['type'], -r['step']))   # highest joint; ties -> higher type, then the earlier step
b = json.load(open(f'{vd}/base-instruct/summary.json'))
out = dict(rule='highest joint (start+type+end) accuracy on exp2 val 1000 (pure text, greedy, 1024 tokens, direct answer); ties: type, then earlier step',
           best=best['checkpoint'], best_dir=f"{ck}/{best['checkpoint']}", candidates=rows,
           base_instruct={k: b[k] for k in ('joint', 'type', 'start', 'end', 'invalid', 'pred_blocked', 'engine')})
json.dump(out, open(ck + '/BEST.json', 'w'), indent=1); print('exp2 BEST', json.dumps(out))
