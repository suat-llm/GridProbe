"""v12 analysis (no GPU): R1 vs base Qwen3-VL-8B-Thinking on IMAGE items, formal scorer (code-v11 runtime.schemas.score), repeat 0.
E3: type accuracy conditional on start correct / wrong; type accuracy by thinking-length bins; by gold type; paired transitions.
E4: first-step (start) error, first-error-step distribution, strict final / trajectory accuracy by thinking-length bins.
Usage: analysis_r1_v12.py OUT_JSON [E3] [E4]   (writes OUT_JSON; prints a compact summary)"""
import json, sys, glob, statistics, collections
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
RUNS = {'E3': {'base': R / 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-E3', 'R1': R / 'code-v11/runs/v12-ft/v12ft-R1-E3'},
        'E4': {'base': R / 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-E4', 'R1': R / 'code-v11/runs/v12-ft/v12ft-R1-E4'}}
BINS = [(0, 1000), (1000, 2000), (2000, 5000), (5000, 10000), (10000, 20000), (20000, 10 ** 9)]
bname = lambda b: f'{b[0]}-{b[1]}' if b[1] < 10 ** 9 else f'{b[0]}+'
pct = lambda a, n: round(100 * a / n, 2) if n else None


def load(d, ix):
    out = {}
    for p in glob.glob(str(Path(d) / '**/raw/*.json'), recursive=True):
        r = json.load(open(p))
        if r.get('repeat', 0) != 0: continue
        s = r['sample_id']
        if s in ix and ix[s]['condition']['modality'] == 'image': out[s] = r
    return out


def tl(r): return len((r.get('thinking') or '').strip())


def e3(rs, truth, ix):
    rows = {s: (r, score('E3', truth[s], ix[s], r)) for s, r in rs.items()}
    n = len(rows); sc = [x for _, x in rows.values()]
    sw = [x for x in sc if x['start']]; sx = [x for x in sc if not x['start']]
    res = dict(n=n, start_acc=pct(sum(x['start'] for x in sc), n), type_acc=pct(sum(x['type'] for x in sc), n), joint_acc=pct(sum(x['joint'] for x in sc), n),
               invalid=sum(bool(x['invalid']) for x in sc), median_thinking_chars=statistics.median(tl(r) for r, _ in rows.values()),
               type_acc_given_start_correct=dict(n=len(sw), type_acc=pct(sum(x['type'] for x in sw), len(sw))),
               type_acc_given_start_wrong=dict(n=len(sx), type_acc=pct(sum(x['type'] for x in sx), len(sx))))
    byb = collections.defaultdict(list)
    for s, (r, x) in rows.items(): byb[next(bname(b) for b in BINS if b[0] <= tl(r) < b[1])].append(x)
    res['by_thinking_chars'] = {bname(b): dict(n=len(byb[bname(b)]), start_acc=pct(sum(x['start'] for x in byb[bname(b)]), len(byb[bname(b)])),
                                               type_acc=pct(sum(x['type'] for x in byb[bname(b)]), len(byb[bname(b)]))) for b in BINS if byb[bname(b)]}
    srt = sorted(rows.items(), key=lambda kv: tl(kv[1][0])); q = {}
    for i in range(4):
        part = srt[i * n // 4:(i + 1) * n // 4]
        q[f'Q{i + 1}'] = dict(n=len(part), chars=[tl(part[0][1][0]), tl(part[-1][1][0])], type_acc=pct(sum(x['type'] for _, (_, x) in part), len(part)),
                              start_acc=pct(sum(x['start'] for _, (_, x) in part), len(part)))
    res['by_thinking_quartile_within_model'] = q
    byg = collections.defaultdict(list)
    for s, (r, x) in rows.items(): byg[truth[s]['type']].append(x)
    res['by_gold_type'] = {g: dict(n=len(v), type_acc=pct(sum(x['type'] for x in v), len(v)), start_acc=pct(sum(x['start'] for x in v), len(v))) for g, v in sorted(byg.items())}
    conf = collections.defaultdict(collections.Counter)
    for s, (r, x) in rows.items(): conf[truth[s]['type']][str(x['pred_type'])] += 1
    res['confusion_gold_to_pred'] = {g: dict(c) for g, c in sorted(conf.items())}
    return res, {s: x for s, (_, x) in rows.items()}


def e4(rs, truth, ix):
    rows = {s: (r, score('E4', truth[s], ix[s], r)) for s, r in rs.items()}
    n = len(rows); sc = [x for _, x in rows.values()]
    fe = collections.Counter('none' if x['first_error_step'] is None and not x['invalid'] else ('invalid' if x['invalid'] else x['first_error_step']) for x in sc)
    res = dict(n=n, first_step_error_rate=pct(sum(1 for x in sc if not x['invalid'] and x['first_error_step'] == 0), n),
               start_acc=pct(sum(x['start'] for x in sc), n), strict_final=pct(sum(x['strict_final_exact'] for x in sc), n),
               strict_trajectory=pct(sum(x['strict_trajectory_exact'] for x in sc), n), invalid=sum(bool(x['invalid']) for x in sc),
               median_thinking_chars=statistics.median(tl(r) for r, _ in rows.values()), first_error_step_hist={str(k): v for k, v in sorted(fe.items(), key=lambda kv: str(kv[0]))})
    byb = collections.defaultdict(list)
    for s, (r, x) in rows.items(): byb[next(bname(b) for b in BINS if b[0] <= tl(r) < b[1])].append(x)
    res['by_thinking_chars'] = {bname(b): dict(n=len(v), first_step_error_rate=pct(sum(1 for x in v if not x['invalid'] and x['first_error_step'] == 0), len(v)),
                                               strict_final=pct(sum(x['strict_final_exact'] for x in v), len(v)), strict_trajectory=pct(sum(x['strict_trajectory_exact'] for x in v), len(v)))
                                for b in BINS for v in [byb[bname(b)]] if v}
    srt = sorted(rows.items(), key=lambda kv: tl(kv[1][0])); q = {}
    for i in range(4):
        part = [x for _, (_, x) in srt[i * n // 4:(i + 1) * n // 4]]
        q[f'Q{i + 1}'] = dict(n=len(part), chars=[tl(srt[i * n // 4][1][0]), tl(srt[(i + 1) * n // 4 - 1][1][0])], strict_final=pct(sum(x['strict_final_exact'] for x in part), len(part)),
                              first_step_error_rate=pct(sum(1 for x in part if not x['invalid'] and x['first_error_step'] == 0), len(part)))
    res['by_thinking_quartile_within_model'] = q
    return res, {s: x for s, (_, x) in rows.items()}


out = dict(scorer='code-v11 runtime.schemas.score (formal), repeat 0, image modality only', bins_chars=[bname(b) for b in BINS], runs={k: {m: str(p) for m, p in v.items()} for k, v in RUNS.items()})
for task in sys.argv[2:] or ['E3']:
    pub, ix, truth = load_task(task); ix = {q['sample_id']: q for q in pub} if not all('condition' in v for v in list(ix.values())[:3]) else ix
    fn = e3 if task == 'E3' else e4; res = {}; per = {}
    for m, d in RUNS[task].items():
        rs = load(d, ix); res[m], per[m] = fn(rs, truth, ix)
    common = sorted(set(per['base']) & set(per['R1'])); res['paired_items'] = len(common)
    k = 'type' if task == 'E3' else 'strict_final_exact'
    res[f'paired_{k}_transitions'] = dict(collections.Counter(f"base{per['base'][s][k]}->R1{per['R1'][s][k]}" for s in common))
    if task == 'E3':
        res['paired_start_transitions'] = dict(collections.Counter(f"base{per['base'][s]['start']}->R1{per['R1'][s]['start']}" for s in common))
    out[task] = res
    print(task, json.dumps({m: {kk: res[m][kk] for kk in res[m] if not kk.startswith('by_')} for m in ('base', 'R1')}))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
