"""RL pilot full-eval analysis: base Instruct / Instruct-A / A+SFT / A+RL on E3, E12, E4, E0 (formal runs, rescored with code-v11
runtime.schemas.score) + general QA. Board-clustered bootstrap CIs (runtime.statistics.grouped, cluster = index board_id) and paired
differences vs Instruct-A (runtime.statistics.paired, pairs = same sample_id, cluster = board_id). Writes rl/RESULTS.json.
Usage: analyze_rl.py OUT.json   (run with cwd = code-v11, vllm env python)"""
import collections, glob, json, os, sys
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'shared')]
from runtime.schemas import score
from runtime.statistics import grouped, paired, cluster_ci
R = '/path/to/gridprobe-workdir'
RUNS = {'base': R + '/code/runs/formal/formal-Qwen--Qwen3-VL-8B-Instruct-{E}', 'IA': R + '/code-v11/runs/v12-ft/v12ft-IA-{E}',
        'SFT': R + '/code-v11/runs/v13-rl/v13rl-SFT-{E}', 'RL': R + '/code-v11/runs/v13-rl/v13rl-RL-{E}'}
GQ = {'base': 'genqa-base-instruct', 'IA': 'genqa-ft12-instruct-A', 'SFT': 'genqa-v13rl-instruct-A-SFT', 'RL': 'genqa-v13rl-instruct-A-RL'}
TYPES = ['walk', 'wall', 'push', 'box_wall', 'box_box']
METRICS = {'E3': ['start', 'type', 'end', 'joint'], 'E12': ['position', 'object', 'joint'], 'E4': ['strict_final_exact', 'strict_trajectory_exact'],
           'E0': ['success']}
FT_E0_CONDS = {'img_warehouse_line', 'text'}


def load(task):
    ix = {json.loads(l)['sample_id']: json.loads(l) for l in open(f'data/private/{task}-index.jsonl')}
    ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(f'data/private/{task}-answers.jsonl')}
    rows = collections.defaultdict(dict)
    for m, pat in RUNS.items():
        d = pat.format(E=task)
        for p in glob.glob(d + '/**/raw/*.json', recursive=True):
            r = json.load(open(p))
            if int(r.get('repeat', 0) or 0) != 0: continue
            s = r['sample_id']
            if s not in ix: continue
            if task == 'E0' and ix[s]['condition']['name'] not in FT_E0_CONDS: continue
            x = ix[s]; sc = score(task, ans[s], x, r)
            row = dict(sample_id=s, base_case_id=s, condition=m, board_id=x.get('board_id'), modality=x['condition']['modality'],
                       cond=x['condition']['name'], truth_type=ans[s].get('type') if task == 'E3' else None)
            for k in METRICS[task]: row[k] = int(sc.get(k) or 0)
            if task == 'E3': row['pred_type'] = sc['pred_type']
            rows[m][s] = row
    return rows


def pct(ci):
    return {k: (round(100 * v, 2) if isinstance(v, float) and k in ('mean', 'low', 'high') else v) for k, v in ci.items() if k != 'case_ids'}


def main():
    out = {'models': {k: v.format(E='<E>') for k, v in RUNS.items()}, 'tasks': {}}
    for task in ('E3', 'E12', 'E4', 'E0'):
        rows = load(task); T = out['tasks'][task] = {'n_rows': {m: len(v) for m, v in rows.items()}}
        common = set.intersection(*[set(v) for v in rows.values() if v]) if all(rows.get(m) for m in RUNS) else None
        T['common_samples'] = len(common) if common is not None else None
        for m, rs in rows.items():
            lst = list(rs.values()); T.setdefault('by_model', {})[m] = {}
            for metric in METRICS[task]:
                T['by_model'][m][metric] = {k: pct(v) for k, v in grouped(lst, metric, 'modality').items()}
                if task == 'E0': T['by_model'][m][metric + '_by_condition'] = {k: pct(v) for k, v in grouped(lst, metric, 'cond').items()}
            if task == 'E3':
                for mod in ('image', 'text'):
                    sub = [r for r in lst if r['modality'] == mod]
                    T['by_model'][m].setdefault('confusion', {})[mod] = {t: dict(collections.Counter(r['pred_type'] for r in sub if r['truth_type'] == t)) for t in TYPES}
                    T['by_model'][m].setdefault('type_acc_by_true_type', {})[mod] = {t: round(100 * sum(r['type'] for r in sub if r['truth_type'] == t) / max(1, sum(r['truth_type'] == t for r in sub)), 2) for t in TYPES}
                    T['by_model'][m].setdefault('type_given_start', {})[mod] = {
                        k: dict(n=len(g), type=round(100 * sum(r['type'] for r in g) / len(g), 2) if g else None)
                        for k, g in (('start_correct', [r for r in sub if r['start']]), ('start_wrong', [r for r in sub if not r['start']]))}
        # paired vs Instruct-A
        for m in ('base', 'SFT', 'RL'):
            if not rows.get(m) or not rows.get('IA'): continue
            for mod in sorted({r['modality'] for r in rows['IA'].values()}):
                both = [r for mm in (m, 'IA') for r in rows[mm].values() if r['modality'] == mod]
                for metric in METRICS[task]:
                    p = paired(both, {m: 1, 'IA': -1}, metric)
                    T.setdefault('paired_vs_IA', {}).setdefault(m, {}).setdefault(mod, {})[metric] = pct(p)
        if task == 'E3' and rows.get('RL') and rows.get('SFT'):
            for mod in ('image', 'text'):
                both = [r for mm in ('RL', 'SFT') for r in rows[mm].values() if r['modality'] == mod]
                T.setdefault('paired_RL_minus_SFT', {})[mod] = {metric: pct(paired(both, {'RL': 1, 'SFT': -1}, metric)) for metric in METRICS[task]}
    # general QA
    G = out['general_qa'] = {}
    per = {}
    for m, d in GQ.items():
        p = f'{R}/v11-genqa/runs/{d}'
        if not os.path.exists(p + '/DONE'): continue
        per[m] = {}
        for t in ('mmstar', 'gsm8k'):
            items = {json.loads(l)['id']: int(bool(json.loads(l)['correct'])) for l in open(f'{p}/raw-{t}.jsonl')}
            per[m][t] = items
            G.setdefault(m, {})[t] = pct(cluster_ci({k: [v] for k, v in items.items()}))
    for m in ('base', 'SFT', 'RL'):
        if m in per and 'IA' in per:
            for t in ('mmstar', 'gsm8k'):
                ks = sorted(set(per[m][t]) & set(per['IA'][t]))
                G.setdefault('paired_vs_IA', {}).setdefault(m, {})[t] = pct(cluster_ci({k: [per[m][t][k] - per['IA'][t][k]] for k in ks}))
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(json.dumps(out, indent=1)[:20000])


if __name__ == '__main__':
    main()
