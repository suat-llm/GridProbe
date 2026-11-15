#!/usr/bin/env python3
"""SokoState-Bench v0.7 analysis. Scores saved v0.7 responses with the frozen scoring code (runtime.schemas.score, identical to
v0.6 plus the E5 board-copy scorer) and compares them with the frozen v0.6 per-item results (../reports/final), pairing by
base case. Every interval is a 95% bootstrap CI clustered by board_id (10,000 replicates, runtime.statistics), as in v0.6.
Main analysis uses repeat 0 only. Never calls a model.

Inputs (copied from the server by sync step, read-only here):
  runs/server/v07/<run>            code-v07/runs/v07          (v0.7 add-on inputs)
  runs/server/h2/<run>             code-011/runs/formal/v07-h2-*  (closed models, second half of v0.6 items)
  runs/server/v06new/<run>         code/runs/formal-v07       (Qwen3-VL-32B-Thinking on v0.6 inputs)
Usage: v07_analysis.py [--out reports/v07-tables.json]
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; V06 = ROOT.parent
sys.path.insert(0, str(ROOT))
from runtime.common import read_jsonl
from runtime.records import load_responses
from runtime.schemas import score
from runtime.statistics import grouped, paired
from runtime.model_aggregation import _read_run
csv.field_size_limit(10 ** 9)

QT, Q8T, QI, Q8N = 'Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-8B:thinking', 'Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-8B:nothink'
VL32, Q32, IV, MC, QT32 = 'Qwen/Qwen3-VL-32B-Instruct', 'Qwen/Qwen3-32B:nothink', 'OpenGVLab/InternVL3_5-8B-HF', 'openbmb/MiniCPM-V-4_6', 'Qwen/Qwen3-VL-32B-Thinking'
GPT, GEM = 'gpt-6.1-sol', 'gemini-3.8-flash'
VLMS = [QI, QT, VL32, IV, MC]
CLOSED = [GPT, GEM]


def data(kind, task):
    base = ROOT / 'data' if kind == 'v07' else ROOT / 'data/v06'
    ix = {r['sample_id']: r for r in read_jsonl(base / f'private/{task}-index.jsonl')}
    truth = {r['sample_id']: r['answer'] for r in read_jsonl(base / f'private/{task}-answers.jsonl')}
    return ix, truth


_DATA = {}


def scored_rows(dirs, task, kind):
    """repeat-0 records of the given run directories, latest run wins per item, scored with the frozen scorer."""
    if (kind, task) not in _DATA: _DATA[(kind, task)] = data(kind, task)
    ix, truth = _DATA[(kind, task)]
    latest = {}
    for d in dirs:
        for r in load_responses(d, 'real'):
            if r['repeat'] == 0: latest[r['sample_id']] = r
    rows = []
    for sid, r in latest.items():
        i = ix[sid]; s = score(task, truth[sid], i, r)
        row = dict(sample_id=sid, base_case_id=i['base_case_id'], board_id=i['board_id'], condition=i['condition']['name'], n=i['n'], k=i.get('k'),
                   model=r['model_id'], output_tokens=r.get('output_tokens'), thinking_chars=len(r.get('thinking') or ''),
                   **{k: v for k, v in s.items() if k not in ('e4_manual', 'truncated')}, truncated=int(bool(s.get('truncated'))))
        if task == 'E4': row['final_exact'] = (s.get('e4_observed_prefix') or {}).get('diagnostic_final_exact')
        rows.append(row)
    return rows


def v06_rows(task):
    """Frozen v0.6 per-item results (repeat 0), keyed by model."""
    pub = {q['sample_id']: q for q in read_jsonl(ROOT / f'data/v06/public/{task}.jsonl')}
    out = {}
    for d in sorted((V06 / 'reports/final' / task / 'runs').glob('*')):
        if not (d / 'per-item.csv').is_file(): continue
        run = _read_run(d, task, pub)
        if run is None: continue
        rows = []
        for r in run['rows']:
            if task == 'E4': r['final_exact'] = (r.get('e4_observed_prefix') or {}).get('diagnostic_final_exact')
            rows.append(r)
        out[run['metadata']['model_id']] = rows
    return out


def runs(group, prefix):
    base = ROOT / 'runs/server' / group
    return sorted(p for p in base.glob(prefix + '*') if (p / 'run-manifest.json').exists()) if base.exists() else []


def st(rows, metric, field=None):
    rows = [r for r in rows if r.get(metric) is not None]
    if not rows: return {}
    g = grouped(rows, metric, field)
    return {k: [round(100 * v['mean'], 1), round(100 * v['low'], 1), round(100 * v['high'], 1), v['rows']] for k, v in g.items() if v['mean'] is not None}


def pd(rows, a, b, metric):
    """paired difference a - b (percentage points) over base cases holding both conditions."""
    rows = [r for r in rows if r['condition'] in (a, b) and r.get(metric) is not None]
    if not {r['condition'] for r in rows} >= {a, b}: return None
    s = paired(rows, {a: 1, b: -1}, metric)
    return None if s['mean'] is None else [round(100 * s['mean'], 1), round(100 * s['low'], 1), round(100 * s['high'], 1), s['paired_cases']]


def slug(m): return m.replace('/', '--').replace(':', '_')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', default=str(ROOT / 'reports/v07-tables.json'))
    a = p.parse_args(); out = {}
    v6 = {t: v06_rows(t) for t in ('E0', 'E12', 'E3', 'E4')}
    v7 = lambda m, t: scored_rows(runs('v07', f'v07-{slug(m)}-{t}'), t, 'v07') if runs('v07', f'v07-{slug(m)}-{t}') else []

    # A. closed models on the full v0.6 item set (first half from v0.6 + second half from v0.7), by board size
    A = {}
    for m in CLOSED:
        for t, metrics in (('E0', ['success']), ('E12', ['object', 'position'])):
            h2 = scored_rows(runs('h2', f'v07-h2-{m}-{t}'), t, 'v06') if runs('h2', f'v07-h2-{m}-{t}') else []
            rows = (v6[t].get(m) or []) + h2
            for r in rows:
                if t == 'E12': r['group'] = ('text' if r['condition'].startswith('text') else 'image') + ('+ruler' if r['condition'].endswith('ruler') else '')
            field = 'condition' if t == 'E0' else 'group'
            for metric in metrics:
                A.setdefault(m, {})[f'{t}.{metric}'] = dict(all=st(rows, metric, field), second_half_items=len(h2),
                                                           by_size={c: st([r for r in rows if r[field] == c], metric, 'n') for c in sorted({r[field] for r in rows})})
    for m in VLMS:  # open models, same breakdown from v0.6 (full set)
        for t, metrics in (('E0', ['success']), ('E12', ['object', 'position'])):
            rows = v6[t].get(m) or []
            for r in rows:
                if t == 'E12': r['group'] = ('text' if r['condition'].startswith('text') else 'image') + ('+ruler' if r['condition'].endswith('ruler') else '')
            field = 'condition' if t == 'E0' else 'group'
            conds = ['img_warehouse_line', 'text'] if t == 'E0' else sorted({r[field] for r in rows})
            for metric in metrics:
                A.setdefault(m, {})[f'{t}.{metric}'] = dict(by_size={c: st([r for r in rows if r[field] == c], metric, 'n') for c in conds})
    out['A_full_set_by_board_size'] = A

    # B. thinking control: reasoning-allowed prompt vs the v0.6 prompt (same items)
    B = {}
    for m in (Q8T, QT):
        for t, cond, src, metric in (('E0', 'text_reason', 'text', 'success'), ('E4', 'text_ruler_reason', 'text_ruler', 'final_exact')):
            rows = [r for r in v7(m, t) if r['condition'] == cond]
            old = [r for r in v6[t].get(m, []) if r['condition'] == src]
            if not rows: continue
            both = rows + old
            B.setdefault(m, {})[t] = dict(
                reason_prompt=st(rows, metric).get('ALL'), v06_prompt=st(old, metric).get('ALL'), diff_reason_minus_v06=pd(both, cond, src, metric),
                mean_output_tokens=dict(reason=round(sum(r['output_tokens'] or 0 for r in rows) / len(rows)),
                                        v06=round(sum(float(r.get('output_tokens') or 0) for r in old) / max(1, len(old)))),
                share_empty_thinking=dict(reason=round(100 * sum(r['thinking_chars'] == 0 for r in rows) / len(rows), 1)))
    # tier 2 vs tier 3 under the reasoning prompt
    for t, cond, metric in (('E0', 'text_reason', 'success'), ('E4', 'text_ruler_reason', 'final_exact')):
        r2 = [r for r in v7(Q8T, t) if r['condition'] == cond]; r3 = [r for r in v7(QT, t) if r['condition'] == cond]
        if r2 and r3:
            for r in r2: r['condition'] = 'tier2'
            for r in r3: r['condition'] = 'tier3'
            B.setdefault('tier3_minus_tier2', {})[t] = pd(r2 + r3, 'tier3', 'tier2', metric)
    out['B_thinking_control'] = B

    # C. token-limit check: 4,096 vs 1,024 on the same 50 six-by-six levels
    C = {}
    for m in (QI, VL32, IV, MC, Q8N, Q32):
        rows = v7(m, 'E0')
        for src in ('img_warehouse_line', 'text'):
            new = [r for r in rows if r['condition'] == src + '_budget4096']
            if not new: continue
            cases = {r['base_case_id'] for r in new}
            old = [r for r in v6['E0'].get(m, []) if r['condition'] == src and r['base_case_id'] in cases]
            C.setdefault(m, {})[src] = dict(n=len(new), success_1024=sum(int(r['success']) for r in old), success_4096=sum(r['success'] for r in new),
                                            truncated_1024=sum(str(r.get('truncated')) in ('True', '1') for r in old), truncated_4096=sum(r['truncated'] for r in new),
                                            outcomes_4096=dict(Counter(r['outcome'] for r in new)))
    out['C_token_limit'] = C

    # D. row/column numbers: E3 and E0
    D = {}
    for m in VLMS + [Q8N, Q8T, Q32]:
        rows = v7(m, 'E3') + (v6['E3'].get(m) or [])
        if any(r['condition'].endswith('ruler') for r in rows):
            d = {metric: st(rows, metric, 'condition') for metric in ('type', 'start', 'end')}
            d['visual_cost_no_ruler'] = pd(rows, 'text', 'image', 'type')
            d['visual_cost_ruler'] = pd(rows, 'text_ruler', 'image_ruler', 'type')
            d['ruler_effect_image'] = {mt: pd(rows, 'image_ruler', 'image', mt) for mt in ('type', 'start')}
            d['ruler_effect_text'] = {mt: pd(rows, 'text_ruler', 'text', mt) for mt in ('type', 'start')}
            D.setdefault(m, {})['E3'] = d
        e0 = [r for r in v7(m, 'E0') if r['condition'] == 'img_warehouse_line_ruler'] + [r for r in v6['E0'].get(m, []) if r['condition'] in ('img_warehouse_line', 'text')]
        if any(r['condition'] == 'img_warehouse_line_ruler' for r in e0):
            D.setdefault(m, {})['E0'] = dict(success=st(e0, 'success', 'condition'), visual_cost_no_ruler=pd(e0, 'text', 'img_warehouse_line', 'success'),
                              visual_cost_ruler=pd(e0, 'text', 'img_warehouse_line_ruler', 'success'),
                              ruler_effect_image=pd(e0, 'img_warehouse_line_ruler', 'img_warehouse_line', 'success'))
    out['D_ruler'] = D

    # E. cell size x token alignment (E1 object, E2 position)
    E = {}
    for m in VLMS:
        rows = v7(m, 'E12')
        if not rows: continue
        e = {metric: st(rows, metric, 'condition') for metric in ('position', 'object')}
        e['aligned_minus_shifted'] = {f'cell{c}': {mt: pd(rows, f'cell{c}_a', f'cell{c}_s', mt) for mt in ('position', 'object')} for c in (32, 48, 64, 96)}
        e['position_by_size'] = {c: st([r for r in rows if r['condition'] == c], 'position', 'n') for c in sorted({r['condition'] for r in rows})}
        E[m] = e
    out['E_cell_alignment'] = E

    # F. E5 whole-board copy
    F = {}
    for m in VLMS + CLOSED:
        rows = v7(m, 'E5')
        if not rows: continue
        f = {}
        for cond in ('e0_board', 'e3_board'):
            rs = [r for r in rows if r['condition'] == cond]
            if not rs: continue
            pc = defaultdict(lambda: [0, 0])
            for r in rs:
                for k, (ok, n) in r['per_class'].items(): pc[k][0] += ok; pc[k][1] += n
            shifted = [r for r in rs if r['best_shift'] and r['best_shift'] != [0, 0]]
            f[cond] = dict(n=len(rs), board_exact=st(rs, 'board_exact').get('ALL'), cell_acc_mean=round(100 * sum(r['cell_acc'] for r in rs) / len(rs), 1),
                           interior_acc_mean=round(100 * sum(r['interior_acc'] or 0 for r in rs) / len(rs), 1), dims_ok=round(100 * sum(r['dims_ok'] for r in rs) / len(rs), 1),
                           parsed=round(100 * sum(r['parsed_board'] for r in rs) / len(rs), 1),
                           recall_by_class={k: round(100 * v[0] / v[1], 1) for k, v in pc.items() if v[1]},
                           share_better_when_shifted=round(100 * len(shifted) / len(rs), 1),
                           board_exact_by_size=st(rs, 'board_exact', 'n'))
        F[m] = f
    out['F_e5_board_copy'] = F

    # G. Qwen3-VL-32B-Thinking on the v0.6 inputs
    G = {}
    for t, metrics, field in (('E3', ['type', 'start'], 'condition'), ('E4', ['final_exact', 'start'], 'condition'), ('E12', ['object', 'position'], 'group')):
        rows = scored_rows(runs('v06new', f'v07-{slug(QT32)}-{t}'), t, 'v06') if runs('v06new', f'v07-{slug(QT32)}-{t}') else []
        if not rows: continue
        for r in rows:
            if t == 'E12': r['group'] = ('text' if r['condition'].startswith('text') else 'image') + ('+ruler' if r['condition'].endswith('ruler') else '')
        G[t] = {metric: st(rows, metric, field) for metric in metrics}
        if t == 'E3': G[t]['visual_cost'] = pd(rows, 'text', 'image', 'type')
        if t == 'E4': G[t]['visual_cost'] = pd(rows, 'text_ruler', 'image_ruler', 'final_exact')
    out['G_qwen3_vl_32b_thinking'] = G

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: (list(v) if isinstance(v, dict) else v) for k, v in out.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
