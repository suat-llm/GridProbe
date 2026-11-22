#!/usr/bin/env python3
"""gp1118 exp 1 summary (maze-dataset 9x9): per-model P1/P2 (M12), P3 (M3 text), single-turn M0 by shortest-path group, visual costs
(text - image, paired on the same dot / board), +Read - base paired differences, and the advisor's verdict rule:
  rule-limited  = P3 text type accuracy CI lower bound <= 66.7 %;
  visual-limited = (P1 or P2 visual cost significantly > 0) AND single-turn visual cost significantly > 0;  else planning-limited.
Bootstrap 10,000 over boards, seed 20261015. Writes results/exp1_summary.json and prints the tables."""
import os
import json, random, sys
from collections import defaultdict
from pathlib import Path
G = Path(os.environ.get('GP_WORK', 'work') + '/gp1118'); sys.path.insert(0, str(G / 'mazeds/code')); sys.path.insert(0, str(G / 'mazeds'))
from runtime import schemas as S
from maze_engine import Maze
REPS, SEED = 10000, 20261015

def load(code, task):
    c = G / 'mazeds' / code
    idx = {json.loads(l)['sample_id']: json.loads(l) for l in open(c / f'data/private/{task}-index.jsonl')}
    ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(c / f'data/private/{task}-answers.jsonl')}
    return idx, ans

def items(runs, task, code='code'):
    idx, ans = load(code, task); out = {}
    for run in runs:
        for f in (G / 'runs' / run / 'raw').glob('*.json'):
            r = json.load(open(f)); sid = r['sample_id']; ix = idx[sid]; g = ans[sid]
            p = S.parse_response(r); a = p['answer'] if isinstance(p['answer'], dict) else {}
            if task == 'M12':
                o = a.get('object'); o = {'goal': 'exit', 'ground': 'floor', 'target': 'exit'}.get(o.strip().lower(), o.strip().lower()) if isinstance(o, str) else None
                v = dict(P1=int(o == g['object']), P2=int(S.position(a.get('position')) == tuple(g['position'])))
            elif task == 'M3':
                t = a.get('type'); v = dict(P3=int(isinstance(t, str) and t.strip().lower() == g['type']))
            else:
                seq = S.actions(a.get('actions')); M = Maze(ix['rows']); pos = M.player; ok = 0
                for c in (seq or '')[:ix['cap']]:
                    pos, _ = M.step(pos, c)
                    if pos == M.exit: ok = 1; break
                v = dict(M0=ok, trunc=int(bool(r.get('truncated'))))
            out[sid] = dict(v, cond=ix['condition']['name'], board=ix['board_id'], case=ix['base_case_id'], L=ix.get('shortest'), bucket=ix.get('bucket'))
    return out

def boot(vals, groups):
    by = defaultdict(list)
    for v, g in zip(vals, groups): by[g].append(v)
    keys = list(by); n = len(keys)
    if not n: return None, None
    rng = random.Random(SEED); est = []
    for _ in range(REPS):
        t = c = 0
        for _ in range(n): b = by[keys[rng.randrange(n)]]; t += sum(b); c += len(b)
        est.append(t / c)
    est.sort(); return est[int(.025 * REPS)], est[int(.975 * REPS) - 1]

def acc(d, cond, m, flt=lambda x: True):
    s = [x for x in d.values() if x['cond'] == cond and flt(x)]
    if not s: return None
    v = [x[m] for x in s]; lo, hi = boot(v, [x['board'] for x in s]); return dict(n=len(v), acc=sum(v) / len(v), lo=lo, hi=hi)

def pdiff(dA, cA, dB, cB, m, flt=lambda x: True):
    """B - A paired on base_case_id (A, B can be different runs/conditions)."""
    A = {x['case']: x for x in dA.values() if x['cond'] == cA and flt(x)}; B = {x['case']: x for x in dB.values() if x['cond'] == cB}
    ks = [k for k in A if k in B]
    if not ks: return None
    d = [B[k][m] - A[k][m] for k in ks]; lo, hi = boot(d, [A[k]['board'] for k in ks]); return dict(n=len(d), acc=sum(d) / len(d), lo=lo, hi=hi)

res = {}; MODELS = ['TH', 'IN', 'I32', 'IVL', 'MCP']
for m in MODELS:
    m12 = items([f'mz-{m}-M12'], 'M12'); m3 = items([f'mz-{m}-M3'], 'M3')
    r = dict(P3_text=acc(m3, 'text', 'P3'))
    for cond in ('img_meadow_line', 'img_meadow_line_ruler', 'text'):
        r[f'P1_{cond}'] = acc(m12, cond, 'P1'); r[f'P2_{cond}'] = acc(m12, cond, 'P2')
    r['P1_vcost'] = pdiff(m12, 'img_meadow_line', m12, 'text', 'P1'); r['P2_vcost'] = pdiff(m12, 'img_meadow_line', m12, 'text', 'P2')
    res[m] = r
# single-turn main task (Thinking base: image + text; +Read: image)
th = items(['mz-TH-M0-img', 'mz-TH-M0-pilot20', 'mz-TH-M0-rest130'], 'M0'); r2 = items(['mz-R2-M0-img'], 'M0')
GR = [('all', lambda x: True), ('L<=8', lambda x: x['L'] <= 8), ('L10-16', lambda x: 10 <= x['L'] <= 16), ('L>=18', lambda x: x['L'] >= 18)]
res['M0'] = {g: dict(TH_img=acc(th, 'img_meadow_line', 'M0', f), TH_text=acc(th, 'text', 'M0', f), R2_img=acc(r2, 'img_meadow_line', 'M0', f),
                     TH_vcost=pdiff(th, 'img_meadow_line', th, 'text', 'M0', f), R2_minus_TH_img=pdiff(th, 'img_meadow_line', r2, 'img_meadow_line', 'M0', f),
                     TH_trunc_img=acc(th, 'img_meadow_line', 'trunc', f), TH_trunc_text=acc(th, 'text', 'trunc', f))
             for g, f in GR}
r2m12 = items(['mz-R2-M12'], 'M12'); thm12 = items(['mz-TH-M12'], 'M12')
res['R2_M12'] = {f'{p}_{c}': acc(r2m12, c, p) for p in ('P1', 'P2') for c in ('img_meadow_line', 'img_meadow_line_ruler')}
res['R2_minus_TH_M12'] = {f'{p}_{c}': pdiff(thm12, c, r2m12, c, p) for p in ('P1', 'P2') for c in ('img_meadow_line', 'img_meadow_line_ruler')}
thw = items(['mz-TH-M0-wh'], 'M0', 'code-wh'); r2w = items(['mz-R2-M0-wh'], 'M0', 'code-wh')
res['M0_mainskin_diagnostic'] = dict(TH=acc(thw, 'img_warehouse_line', 'M0'), R2=acc(r2w, 'img_warehouse_line', 'M0'), R2_minus_TH=pdiff(thw, 'img_warehouse_line', r2w, 'img_warehouse_line', 'M0'))
sig = lambda x: x is not None and x['lo'] is not None and x['lo'] > 0
for m in MODELS:
    r = res[m]; rule = r['P3_text']['lo'] <= 0.667
    if rule: v = 'rule-limited'
    elif m == 'TH': v = 'visual-limited' if (sig(r['P1_vcost']) or sig(r['P2_vcost'])) and sig(res['M0']['all']['TH_vcost']) else 'planning-limited'
    else: v = 'planning-limited (main task not run: P3 not passed is required to run it)'
    r['verdict'] = v
(G / 'results/exp1_summary.json').write_text(json.dumps(res, indent=1))
f = lambda x: '-' if x is None else f"{100*x['acc']:.1f} [{100*x['lo']:.1f},{100*x['hi']:.1f}]"
for m in MODELS:
    r = res[m]; print(m, 'P3', f(r['P3_text']), '| P1 img/ruler/text', f(r['P1_img_meadow_line']), f(r['P1_img_meadow_line_ruler']), f(r['P1_text']),
                      '| P2 img/ruler/text', f(r['P2_img_meadow_line']), f(r['P2_img_meadow_line_ruler']), f(r['P2_text']), '| vcost P1', f(r['P1_vcost']), 'P2', f(r['P2_vcost']), '|', r['verdict'])
for g in res['M0']: print('M0', g, {k: f(v) for k, v in res['M0'][g].items()})
print('R2 M12', {k: f(v) for k, v in res['R2_M12'].items()}); print('R2-TH M12', {k: f(v) for k, v in res['R2_minus_TH_M12'].items()})
print('mainskin', {k: f(v) for k, v in res['M0_mainskin_diagnostic'].items()})
