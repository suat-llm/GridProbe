"""Thinking-preservation stats from eval_locate preds.jsonl: empty-think rate (thinking text < 5 chars), mean/median thinking chars,
mean output tokens, truncation, per modality. Usage: think_stats.py OUT_JSON NAME=PREDS.jsonl [NAME=PREDS.jsonl ...]"""
import json, statistics, sys, collections
res = {}
for a in sys.argv[2:]:
    name, p = a.split('=', 1); g = collections.defaultdict(list)
    for l in open(p):
        r = json.loads(l); g[r['modality']].append(r)
    res[name] = {m: dict(n=len(rs), empty_think_rate=round(sum(r['thinking_chars'] < 5 for r in rs) / len(rs), 4),
                         think_closed_rate=round(sum(bool(r['think_closed']) for r in rs) / len(rs), 4),
                         mean_thinking_chars=round(statistics.mean(r['thinking_chars'] for r in rs), 1),
                         median_thinking_chars=statistics.median(r['thinking_chars'] for r in rs),
                         mean_out_tokens=round(statistics.mean(r['out_tokens'] for r in rs), 1),
                         median_out_tokens=statistics.median(r['out_tokens'] for r in rs),
                         truncated=sum(r['finish'] == 'length' for r in rs)) for m, rs in g.items()}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res, indent=1))
