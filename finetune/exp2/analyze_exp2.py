"""FT plan v2.1 Exp2 (Instruct-E2rule) full-eval analysis, clone of rl/analyze_rl.py (2026-11-02): base Instruct (formal runs) vs
Instruct-E2rule (code-v11/runs/v15-exp2) on E3, E12, E4, E0 (rescored with code-v11 runtime.schemas.score) + general QA (MMStar 1500,
GSM8K 300). Board-clustered bootstrap CIs (runtime.statistics.grouped, cluster = index board_id) and paired differences E2rule - base
(runtime.statistics.paired, pairs = same sample_id, cluster = board_id). Also: E3 predicted-blocked rates and the plan's predictions.
Usage: analyze_exp2.py OUT.json   (cwd = code-v11, vllm env python). Writes OUT.json and OUT with .md."""
import collections, glob, json, os, sys
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'shared')]
from runtime.schemas import score
from runtime.statistics import grouped, paired, cluster_ci
R = '/path/to/gridprobe-workdir'
RUNS = {'base': R + '/code/runs/formal/formal-Qwen--Qwen3-VL-8B-Instruct-{E}', 'E2rule': R + '/code-v11/runs/v15-exp2/v15exp2-E2rule-{E}'}
GQ = {'base': 'genqa-base-instruct', 'E2rule': 'genqa-v15exp2-instruct-E2rule'}
TYPES = ['walk', 'wall', 'push', 'box_wall', 'box_box']; NOMOVE = {'wall', 'box_wall', 'box_box'}; BOXBLOCK = {'box_wall', 'box_box'}
METRICS = {'E3': ['start', 'type', 'end', 'joint'], 'E12': ['position', 'object', 'joint'], 'E4': ['strict_final_exact', 'strict_trajectory_exact'],
           'E0': ['success']}
FT_E0_CONDS = {'img_warehouse_line', 'text'}


def load(task):
    ix = {json.loads(l)['sample_id']: json.loads(l) for l in open(f'data/private/{task}-index.jsonl')}
    ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(f'data/private/{task}-answers.jsonl')}
    rows = collections.defaultdict(dict)
    for m, pat in RUNS.items():
        for p in glob.glob(pat.format(E=task) + '/**/raw/*.json', recursive=True):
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
        T['common_samples'] = len(set(rows['base']) & set(rows['E2rule'])) if rows.get('base') and rows.get('E2rule') else None
        for m, rs in rows.items():
            lst = list(rs.values()); T.setdefault('by_model', {})[m] = {}
            for metric in METRICS[task]:
                T['by_model'][m][metric] = {k: pct(v) for k, v in grouped(lst, metric, 'modality').items()}
                if task != 'E3': T['by_model'][m][metric + '_by_condition'] = {k: pct(v) for k, v in grouped(lst, metric, 'cond').items()}
            if task == 'E3':
                for mod in ('image', 'text'):
                    sub = [r for r in lst if r['modality'] == mod]
                    if not sub: continue
                    B = T['by_model'][m]
                    B.setdefault('confusion', {})[mod] = {t: dict(collections.Counter(r['pred_type'] for r in sub if r['truth_type'] == t)) for t in TYPES}
                    B.setdefault('type_acc_by_true_type', {})[mod] = {t: round(100 * sum(r['type'] for r in sub if r['truth_type'] == t) / max(1, sum(r['truth_type'] == t for r in sub)), 2) for t in TYPES}
                    B.setdefault('pred_type_dist', {})[mod] = dict(collections.Counter(r['pred_type'] for r in sub))
                    B.setdefault('blocked_rates', {})[mod] = dict(
                        pred_box_blocked=round(100 * sum(r['pred_type'] in BOXBLOCK for r in sub) / len(sub), 2),
                        true_box_blocked=round(100 * sum(r['truth_type'] in BOXBLOCK for r in sub) / len(sub), 2),
                        pred_no_move=round(100 * sum(r['pred_type'] in NOMOVE for r in sub) / len(sub), 2),
                        true_no_move=round(100 * sum(r['truth_type'] in NOMOVE for r in sub) / len(sub), 2))
                    B.setdefault('type_given_start', {})[mod] = {
                        k: dict(n=len(g), type=round(100 * sum(r['type'] for r in g) / len(g), 2) if g else None)
                        for k, g in (('start_correct', [r for r in sub if r['start']]), ('start_wrong', [r for r in sub if not r['start']]))}
        if rows.get('base') and rows.get('E2rule'):
            for mod in sorted({r['modality'] for r in rows['base'].values()}):
                both = [r for mm in ('E2rule', 'base') for r in rows[mm].values() if r['modality'] == mod]
                for metric in METRICS[task]:
                    T.setdefault('paired_E2rule_minus_base', {}).setdefault(mod, {})[metric] = pct(paired(both, {'E2rule': 1, 'base': -1}, metric))
    G = out['general_qa'] = {}; per = {}
    for m, d in GQ.items():
        p = f'{R}/v11-genqa/runs/{d}'
        if not os.path.exists(p + '/DONE'): continue
        per[m] = {}
        for t in ('mmstar', 'gsm8k'):
            items = {json.loads(l)['id']: int(bool(json.loads(l)['correct'])) for l in open(f'{p}/raw-{t}.jsonl')}
            per[m][t] = items; G.setdefault(m, {})[t] = pct(cluster_ci({k: [v] for k, v in items.items()}))
    if 'base' in per and 'E2rule' in per:
        for t in ('mmstar', 'gsm8k'):
            ks = sorted(set(per['E2rule'][t]) & set(per['base'][t]))
            G.setdefault('paired_E2rule_minus_base', {})[t] = pct(cluster_ci({k: [per['E2rule'][t][k] - per['base'][t][k]] for k in ks}))
    # plan v2.1 section 3 predictions
    def g(task, m, metric, mod):
        try: return out['tasks'][task]['by_model'][m][metric][mod]['mean']
        except Exception: return None
    def d(task, metric, mod):
        try: return out['tasks'][task]['paired_E2rule_minus_base'][mod][metric]
        except Exception: return None
    def br(m, mod):
        try: return out['tasks']['E3']['by_model'][m]['blocked_rates'][mod]
        except Exception: return None
    P = out['plan_predictions'] = {}
    P['E3 type text >= 70'] = dict(base=g('E3', 'base', 'type', 'text'), E2rule=g('E3', 'E2rule', 'type', 'text'), paired=d('E3', 'type', 'text'))
    P['E3 type image rises to 50-65'] = dict(base=g('E3', 'base', 'type', 'image'), E2rule=g('E3', 'E2rule', 'type', 'image'), paired=d('E3', 'type', 'image'))
    P['E3 predicted-blocked rate approaches true 40% (box_wall+box_box)'] = dict(base=br('base', 'text'), E2rule=br('E2rule', 'text'),
                                                                                base_image=br('base', 'image'), E2rule_image=br('E2rule', 'image'))
    P['E4 final small rise (10-20)'] = {mod: dict(base=g('E4', 'base', 'strict_final_exact', mod), E2rule=g('E4', 'E2rule', 'strict_final_exact', mod),
                                                  paired=d('E4', 'strict_final_exact', mod)) for mod in ('image', 'text')}
    P['E2 (E12) unchanged'] = {mod: dict(base=g('E12', 'base', 'joint', mod), E2rule=g('E12', 'E2rule', 'joint', mod), paired=d('E12', 'joint', mod)) for mod in ('image', 'text')}
    P['E0 unchanged'] = {mod: dict(base=g('E0', 'base', 'success', mod), E2rule=g('E0', 'E2rule', 'success', mod), paired=d('E0', 'success', mod)) for mod in ('image', 'text')}
    P['general QA'] = G.get('paired_E2rule_minus_base')
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    md = ['# Exp2 Instruct-E2rule vs base Instruct (auto-generated by ft-v11/exp2/analyze_exp2.py)', '',
          'Means in %, 95% board-clustered bootstrap CI; paired = E2rule - base on the same samples.', '']
    for k, v in P.items(): md.append(f'- **{k}**: `{json.dumps(v, ensure_ascii=False)}`')
    md += ['', '## Rows', '```', json.dumps(out['tasks'] and {t: out['tasks'][t]['n_rows'] for t in out['tasks']}), '```']
    open(os.path.splitext(sys.argv[1])[0] + '.md', 'w').write('\n'.join(md) + '\n')
    print(json.dumps(P, indent=1))


if __name__ == '__main__':
    main()
