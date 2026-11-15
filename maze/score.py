"""score.py -- M_maze scorer (M0 / M12 / M3 / M4), metrics of 迷宫对照实验手册.md §4 (H1-H3).

Answer extraction is the Sokoban one (code copy runtime/schemas.parse_response: strip thinking, last parseable JSON object,
truncation/no-final handling; position() and actions() decoders), so maze and Sokoban outputs are parsed identically.
  python score.py --exp all --selftest          gold answers fed as model outputs -> every accuracy 1.000, every error rate 0
  python score.py --exp all [--runs DIR ...]    score run dirs (run-manifest.json + raw/*.json; repeat 0 only)
Writes ROOT/M*/reports/M*_summary.csv, M*_detail.csv, M*_summary.json.
Metrics
  M12: object / position / joint / row / column accuracy by condition, by size 6/8/10/12, by class; object confusion;
       ruler pairing effect (same dot, same skin/line, ruler minus no ruler) for position and object.
  M3 : start / type / end / joint / consistent accuracy by modality and by gold type; type confusion (gold -> pred);
       error decomposition: type wrong with start wrong ("start error") vs type wrong with start right ("adjacent-cell error").
  M4 : start accuracy; per-step NEW-error rate (step t eligible when the predicted position at t-1 is right; new error when
       the position at t is then wrong) overall, by gold step type (walk / wall) and at step 1; strict final / trajectory exact.
  M0 : success rate; outcome distribution (success / unfinished = step budget 3 x shortest path exhausted or string ended
       before the exit / no_output = no valid action string); legal-prefix ratio (actions before the first wall bump over
       actions evaluated); by condition x size x shortest-path bucket.
"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
CODE = HERE / 'code'
sys.path.insert(0, str(HERE))
from maze_engine import Maze, STEP_TYPES, CATS, displaced

TASKS = ('M0', 'M12', 'M3', 'M4')
OBJ_SYN = {'ground': 'floor', 'empty': 'floor', 'person': 'player', 'man': 'player', 'goal': 'exit', 'target': 'exit'}
TYPE_SYN = {'move': 'walk', 'blocked_by_wall': 'wall', 'blocked': 'wall'}


def schemas(code=CODE):
    sys.path.insert(0, str(code))
    from runtime import schemas as S
    return S


def load_items(task, code=CODE):
    idx = [json.loads(l) for l in open(Path(code) / f'data/private/{task}-index.jsonl')]
    ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(Path(code) / f'data/private/{task}-answers.jsonl')}
    return idx, ans


def pos(S, v):
    p = S.position(v); return list(p) if p else None


def score_one(S, task, ix, gold, response):
    parsed = S.parse_response(response); a = parsed['answer'] if isinstance(parsed['answer'], dict) else {}
    out = dict(sample_id=ix['sample_id'], condition=ix['condition']['name'], modality=ix['condition']['modality'], size=ix['n'],
               parse_error=parsed['error'], truncated=int(bool(parsed['truncated'])))
    if task == 'M12':
        p = pos(S, a.get('position')); o = a.get('object'); o = OBJ_SYN.get(o.strip().lower(), o.strip().lower()) if isinstance(o, str) else None
        t = gold['position']
        out.update(category=ix['category'], query_quadrant=ix['query_quadrant'], ruler=int(bool(ix['condition']['ruler'])),
                   skin=ix['condition']['skin'], line=ix['condition']['line'], base_case_id=ix['base_case_id'],
                   object=int(o == gold['object']), position=int(p == t), row=int(p is not None and p[0] == t[0]), column=int(p is not None and p[1] == t[1]),
                   pred_object=o if o in CATS else 'INVALID', pred_position=p, invalid=int(p is None or o not in CATS))
        out['joint'] = out['object'] * out['position']
    elif task == 'M3':
        st, en = pos(S, a.get('start')), pos(S, a.get('end')); ty = S.step_type_answer(a.get('type', '')); ty = TYPE_SYN.get(ty, ty)
        out.update(gold_type=gold['type'], action=ix['action'], start=int(st == gold['start']), type=int(ty == gold['type']), end=int(en == gold['end']),
                   pred_type=ty if ty in STEP_TYPES else 'INVALID', pred_start=st, pred_end=en,
                   consistent=int(st is not None and en is not None and ty in STEP_TYPES and list(displaced(st, ix['action'], ty)) == en),
                   invalid=int(st is None or en is None or ty not in STEP_TYPES))
        out['joint'] = out['start'] * out['type'] * out['end']
    elif task == 'M4':
        h = ix['h']; g = gold['trajectory']; traj = a.get('trajectory'); types = ix['types']
        pred = [pos(S, x) for x in traj] if isinstance(traj, list) else []
        strict_ok = isinstance(traj, list) and len(traj) == h + 1 and all(isinstance(x, list) and len(x) == 2 and all(type(v) is int for v in x) for x in traj)
        ok = [int(t < len(pred) and pred[t] is not None and pred[t] == g[t]) for t in range(h + 1)]
        elig = {k: 0 for k in STEP_TYPES[:2]}; new = {k: 0 for k in STEP_TYPES[:2]}
        for t in range(1, h + 1):
            if ok[t - 1]:
                elig[types[t - 1]] += 1; new[types[t - 1]] += int(not ok[t])
        out.update(h=h, start=ok[0], strict_trajectory_exact=int(strict_ok and all(ok)), strict_final_exact=int(strict_ok and ok[-1]),
                   observed_final_exact=ok[-1], step_exact=ok, first_error_step=next((t for t, v in enumerate(ok) if not v), None),
                   elig_walk=elig['walk'], new_walk=new['walk'], elig_wall=elig['wall'], new_wall=new['wall'],
                   elig_step1=ok[0], new_step1=int(ok[0] and not ok[1]), step1_type=types[0], n_wall=types.count('wall'),
                   invalid=int(not strict_ok), pred_len=len(traj) if isinstance(traj, list) else None)
    else:
        seq = S.actions(a.get('actions')); r = Maze(ix['rows']).replay(seq, ix['cap'])
        out.update(bucket=ix['bucket'], shortest=ix['shortest'], cap=ix['cap'], invalid=int(seq is None), pred_len=len(seq) if seq else 0, **r)
    return out


def mean(xs):
    xs = list(xs); return sum(xs) / len(xs) if xs else None


def ratio(num, den):
    return num / den if den else None


def aggregate(task, rows):
    """-> list of summary rows (one per group) with the task's metrics."""
    def grp(keyf):
        g = defaultdict(list)
        for r in rows: g[keyf(r)].append(r)
        return g
    out = []
    if task == 'M12':
        keys = [('condition', lambda r: r['condition']), ('condition_size', lambda r: f"{r['condition']}|{r['size']}"),
                ('modality_ruler_size', lambda r: f"{r['modality']}|ruler{r['ruler']}|{r['size']}"), ('condition_class', lambda r: f"{r['condition']}|{r['category']}"),
                ('modality_ruler', lambda r: f"{r['modality']}|ruler{r['ruler']}")]
        for kname, kf in keys:
            for k, rs in sorted(grp(kf).items()):
                out.append(dict(group=kname, key=k, n=len(rs), **{m: mean(r[m] for r in rs) for m in ('object', 'position', 'joint', 'row', 'column', 'invalid')}))
        # ruler pairing: same case, same skin/line (or text), ruler - no ruler
        by = {(r['base_case_id'], r['condition'].replace('_ruler', '')): r for r in rows if not r['ruler']}
        pairs = defaultdict(list)
        for r in rows:
            if r['ruler']:
                b = by.get((r['base_case_id'], r['condition'].replace('_ruler', '')))
                if b: pairs[r['modality']].append((r, b))
        for mod, ps in sorted(pairs.items()):
            out.append(dict(group='ruler_pair_effect', key=mod, n=len(ps), position=mean(a['position'] - b['position'] for a, b in ps),
                            object=mean(a['object'] - b['object'] for a, b in ps), joint=mean(a['joint'] - b['joint'] for a, b in ps)))
        conf = Counter((r['modality'], r['category'], r['pred_object']) for r in rows)
        for (mod, g, p), c in sorted(conf.items()): out.append(dict(group='object_confusion', key=f'{mod}|{g}->{p}', n=c))
    elif task == 'M3':
        for kname, kf in (('modality', lambda r: r['modality']), ('modality_type', lambda r: f"{r['modality']}|{r['gold_type']}"),
                          ('modality_size', lambda r: f"{r['modality']}|{r['size']}")):
            for k, rs in sorted(grp(kf).items()):
                tw = [r for r in rs if not r['type']]
                out.append(dict(group=kname, key=k, n=len(rs), **{m: mean(r[m] for r in rs) for m in ('start', 'type', 'end', 'joint', 'consistent', 'invalid')},
                                type_wrong=len(tw), type_wrong_start_wrong=sum(not r['start'] for r in tw), type_wrong_start_right=sum(r['start'] for r in tw)))
        conf = Counter((r['modality'], r['gold_type'], r['pred_type']) for r in rows)
        for (mod, g, p), c in sorted(conf.items()): out.append(dict(group='type_confusion', key=f'{mod}|{g}->{p}', n=c))
    elif task == 'M4':
        for kname, kf in (('condition', lambda r: r['condition']), ('condition_h', lambda r: f"{r['condition']}|H{r['h']}"),
                          ('condition_size', lambda r: f"{r['condition']}|{r['size']}")):
            for k, rs in sorted(grp(kf).items()):
                ew, nw, el, nl = (sum(r[x] for r in rs) for x in ('elig_walk', 'new_walk', 'elig_wall', 'new_wall'))
                e1, n1 = sum(r['elig_step1'] for r in rs), sum(r['new_step1'] for r in rs)
                out.append(dict(group=kname, key=k, n=len(rs), start=mean(r['start'] for r in rs), strict_final_exact=mean(r['strict_final_exact'] for r in rs),
                                strict_trajectory_exact=mean(r['strict_trajectory_exact'] for r in rs), observed_final_exact=mean(r['observed_final_exact'] for r in rs),
                                new_error_rate=ratio(nw + nl, ew + el), new_error_rate_walk=ratio(nw, ew), new_error_rate_wall=ratio(nl, el),
                                new_error_rate_step1=ratio(n1, e1), eligible_steps=ew + el, invalid=mean(r['invalid'] for r in rs)))
    else:
        for kname, kf in (('condition', lambda r: r['condition']), ('condition_size', lambda r: f"{r['condition']}|{r['size']}"),
                          ('condition_bucket', lambda r: f"{r['condition']}|{r['bucket']}"), ('condition_size_bucket', lambda r: f"{r['condition']}|{r['size']}|{r['bucket']}"),
                          ('modality', lambda r: r['modality'])):
            for k, rs in sorted(grp(kf).items()):
                withseq = [r for r in rs if r['outcome'] != 'no_output']
                out.append(dict(group=kname, key=k, n=len(rs), success=mean(r['success'] for r in rs),
                                **{f'outcome_{o}': mean(r['outcome'] == o for r in rs) for o in ('success', 'unfinished', 'no_output')},
                                legal_prefix_ratio=mean(r['legal_prefix_ratio'] for r in withseq), legal_prefix_ratio_all=mean(r['legal_prefix_ratio'] for r in rs),
                                mean_wall_bumps=mean(r['n_wall'] for r in withseq), invalid=mean(r['invalid'] for r in rs)))
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows: w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def run_responses(run_dir):
    run_dir = Path(run_dir); man = json.loads((run_dir / 'run-manifest.json').read_text())
    rs = [json.loads(p.read_text()) for p in sorted((run_dir / 'raw').glob('*.json'))]
    return man['model_id'], man['plan']['task'], man['plan']['request_count'] - sum(i['repeat'] > 0 for i in man['plan']['items']), rs


def selftest(task, code=CODE):
    S = schemas(code); idx, ans = load_items(task, code)
    rows = [score_one(S, task, ix, ans[ix['sample_id']], dict(final_text=json.dumps(ans[ix['sample_id']]), response_status='COMPLETED')) for ix in idx]
    summ = aggregate(task, rows)
    acc_keys = {'M12': ('object', 'position', 'joint', 'row', 'column'), 'M3': ('start', 'type', 'end', 'joint', 'consistent'),
                'M4': ('start', 'strict_final_exact', 'strict_trajectory_exact', 'observed_final_exact'), 'M0': ('success', 'outcome_success', 'legal_prefix_ratio')}[task]
    err_keys = {'M12': ('invalid',), 'M3': ('invalid',), 'M4': ('new_error_rate', 'new_error_rate_walk', 'new_error_rate_wall', 'new_error_rate_step1', 'invalid'),
                'M0': ('outcome_unfinished', 'outcome_no_output', 'invalid')}[task]
    bad = []
    for s in summ:
        if s['group'] in ('object_confusion', 'type_confusion'):
            g, p = s['key'].split('|')[1].split('->')
            if g != p: bad.append(s)
            continue
        if s['group'] == 'ruler_pair_effect':
            if any(s[k] != 0 for k in ('position', 'object', 'joint')): bad.append(s)
            continue
        if any(s.get(k) is not None and s[k] != 1 for k in acc_keys) or any(s.get(k) not in (None, 0) for k in err_keys): bad.append(s)
    overall = {k: mean(r[k] for r in rows) for k in acc_keys if k in rows[0]}
    if task == 'M4':
        overall['new_error_rate'] = ratio(sum(r['new_walk'] + r['new_wall'] for r in rows), sum(r['elig_walk'] + r['elig_wall'] for r in rows))
    if task == 'M0': overall['outcome_success'] = mean(r['outcome'] == 'success' for r in rows)
    # negative control: corrupted gold must NOT score 1.000 (the scorer is not trivially accepting)
    def corrupt(a):
        a = json.loads(json.dumps(a))
        if task == 'M12': a['position'][0] += 1
        elif task == 'M3': a['end'] = [a['end'][0], a['end'][1] + 1]
        elif task == 'M4': a['trajectory'][-1][1] += 1
        else: a['actions'] = a['actions'][:-1]
        return a
    neg = [score_one(S, task, ix, ans[ix['sample_id']], dict(final_text=json.dumps(corrupt(ans[ix['sample_id']])), response_status='COMPLETED')) for ix in idx]
    negk = {'M12': 'position', 'M3': 'end', 'M4': 'strict_final_exact', 'M0': 'success'}[task]
    return dict(items=len(rows), groups_checked=len(summ), failing_groups=bad[:5], n_failing=len(bad), overall=overall,
                negative_control={negk: mean(r[negk] for r in neg)}, passed=not bad and all(v == 1 for k, v in overall.items() if k != 'new_error_rate')
                and overall.get('new_error_rate', 0) == 0 and mean(r[negk] for r in neg) == 0)


def score_runs(task, run_dirs, code=CODE, root=HERE):
    S = schemas(code); idx, ans = load_items(task, code); by = {ix['sample_id']: ix for ix in idx}
    detail, summary = [], []
    for d in run_dirs:
        try: model, t, expected, rs = run_responses(d)
        except FileNotFoundError: continue
        if t != task: continue
        rows = []
        for r in rs:
            if r.get('repeat', 0) != 0: continue
            x = score_one(S, task, by[r['sample_id']], ans[r['sample_id']], r); x.update(model=model, run=Path(d).name, output_tokens=r.get('output_tokens'))
            rows.append(x)
        detail += rows
        for s in aggregate(task, rows): summary.append(dict(model=model, run=Path(d).name, coverage=f'{len(rows)}/{expected}', **s))
    out = Path(root) / task / 'reports'
    write_csv(out / f'{task}_detail.csv', detail); write_csv(out / f'{task}_summary.csv', summary)
    (out / f'{task}_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
    return detail, summary


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', default='all'); ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--runs', nargs='*', help='run directories (default: ROOT/runs/*/*)'); ap.add_argument('--code', default=str(CODE))
    a = ap.parse_args(); tasks = TASKS if a.exp == 'all' else tuple(a.exp.split(','))
    if a.selftest:
        res = {t: selftest(t, a.code) for t in tasks}; print(json.dumps(res, indent=1))
        sys.exit(0 if all(r['passed'] for r in res.values()) else 1)
    runs = a.runs if a.runs else sorted(str(p.parent) for p in (HERE / 'runs').glob('*/*/run-manifest.json') if p.parent.parent.name != 'smoke')
    for t in tasks:
        d, s = score_runs(t, runs, a.code)
        for row in s:
            if row['group'] in ('condition', 'modality'): print(t, row['model'], row['key'], row['coverage'], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ('model', 'run', 'group', 'key', 'coverage')})


if __name__ == '__main__':
    main()
