"""v12: extra stats for one checkpoint valloc eval dir (eval_locate preds.jsonl): accuracy on the eval200 locate subset (120 items),
by ruler / board size, thinking stats (empty-think rate = thinking < 5 chars). Writes EVAL_DIR/EXTRA.json. Usage: valloc_extra_v12.py EVAL_DIR"""
import json, sys, statistics, collections
d = sys.argv[1]; FT = '/path/to/gridprobe-workdir/ft-v11'
e200 = {json.loads(l)['id'] for l in open(FT + '/data/eval200.jsonl') if json.loads(l)['task'] == 'locate'}
rows = [json.loads(l) for l in open(d + '/preds.jsonl')]
acc = lambda rs: round(sum(r['correct'] for r in rs) / len(rs), 4) if rs else None
def by(key):
    g = collections.defaultdict(list)
    for r in rows: g[r[key]].append(r)
    return {str(k): dict(n=len(v), acc=acc(v)) for k, v in sorted(g.items())}
out = dict(n=len(rows), locate_acc=acc(rows), eval200_locate_subset=dict(n=sum(r['id'] in e200 for r in rows), acc=acc([r for r in rows if r['id'] in e200])),
           by_ruler=by('ruler'), by_size=by('n'), empty_think_rate=round(sum(r['thinking_chars'] < 5 for r in rows) / len(rows), 4),
           think_closed_rate=round(sum(bool(r['think_closed']) for r in rows) / len(rows), 4),
           median_thinking_chars=statistics.median(r['thinking_chars'] for r in rows), mean_out_tokens=round(statistics.mean(r['out_tokens'] for r in rows), 1),
           truncated=sum(r['finish'] == 'length' for r in rows), parse_rate=round(sum(bool(r['parsed']) for r in rows) / len(rows), 4))
json.dump(out, open(d + '/EXTRA.json', 'w'), indent=1); print(json.dumps(out))
