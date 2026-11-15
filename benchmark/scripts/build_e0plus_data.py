#!/usr/bin/env python3
"""Data for the E0-plus analysis page: per level and model, plain E0 vs E0-plus (board re-shown every 3 actions), with
board-clustered bootstrap CIs (runtime.statistics, as in v0.6), outcome counts, per-turn traces for replay.
Reads runs/server/e0plus (synced), frozen v0.6 E0 results and the closed models' v0.7 second half. Writes reports/e0plus-page-data.json.
"""
import json, statistics, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from runtime.statistics import grouped, paired
from runtime.common import read_jsonl
import v07_analysis as A

MODELS = [('Qwen/Qwen3-VL-8B-Instruct', 'Qwen3-VL-8B-Instruct', 'vlm'), ('Qwen/Qwen3-VL-8B-Thinking', 'Qwen3-VL-8B-Thinking', 'vlm'),
          ('Qwen/Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B-Instruct', 'vlm'), ('OpenGVLab/InternVL3_5-8B-HF', 'InternVL3.5-8B', 'vlm'),
          ('openbmb/MiniCPM-V-4_6', 'MiniCPM-V-4.6', 'vlm'), ('Qwen/Qwen3-8B:nothink', 'Qwen3-8B 关闭思考', 'llm'),
          ('Qwen/Qwen3-8B:thinking', 'Qwen3-8B 开启思考', 'llm'), ('Qwen/Qwen3-32B:nothink', 'Qwen3-32B 关闭思考', 'llm'),
          ('gpt-6.1-sol', 'GPT-6.1 Sol', 'closed'), ('gemini-3.8-flash', 'Gemini 3.8 Flash', 'closed')]
CONDS = ('img_warehouse_line', 'text')
OUT5 = ('success', 'deadlock', 'unfinished', 'no_push', 'no_output')


def pct(s): return None if not s or s.get('mean') is None else [round(100 * s['mean'], 1), round(100 * s['low'], 1), round(100 * s['high'], 1)]


def main():
    idx = [r for r in read_jsonl(ROOT / 'data/v06/private/E0-index.jsonl') if r['condition']['name'] == 'text']
    levels = [dict(id=r['base_case_id'], board=r['board_id'], n=int(r['n']), k=int(r['k']), p=int(r['p_star']), cap=int(r['cap']),
                   rows=r['rows'], ref=r['reference']) for r in sorted(idx, key=lambda r: r['base_case_id'])]
    v6 = A.v06_rows('E0'); runs = {}; summary = {}
    for mid, name, kind in MODELS:
        base = list(v6.get(mid) or [])
        if kind == 'closed': base += A.scored_rows(A.runs('h2', f'v07-h2-{mid}-E0'), 'E0', 'v06')
        for c in CONDS:
            d = ROOT / 'runs/server/e0plus' / f'e0plus-{A.slug(mid)}-{c}'
            if not (d / 'episodes-summary.json').exists(): continue
            e0 = {r['base_case_id']: r for r in base if r['condition'] == c}
            eps = {json.loads(p.read_text())['base_case_id']: json.loads(p.read_text()) for p in (d / 'episodes').glob('*.json')}
            sc = {e['base_case_id']: e for e in json.loads((d / 'episodes-summary.json').read_text())['episodes']}
            per = {}
            for L in levels:
                i = L['id']; e = eps[i]; s = sc[i]; z = e0.get(i)
                per[i] = dict(e0=int(z['success']) if z else None, e0o=z['outcome'] if z else None, s=s['success'], o=s['outcome'], st=s['status'],
                              t=[[t['proposed'] or '', t['executed'], t['output_tokens'] or 0, int(t['valid'])] for t in e['turns']])
            rows_e0 = [dict(base_case_id=i, board_id=L['board'], condition='e0', success=per[i]['e0']) for L in levels for i in [L['id']] if per[i]['e0'] is not None]
            rows_p = [dict(base_case_id=L['id'], board_id=L['board'], condition='plus', success=per[L['id']]['s']) for L in levels]
            lv = {L['id']: L for L in levels}
            def by(rows, key, val): return pct(grouped([r for r in rows if lv[r['base_case_id']][key] == val], 'success')['ALL'])
            toks = [t[2] for p in per.values() for t in p['t']]
            trans = Counter((p['e0'], p['s']) for p in per.values())
            summary[f'{mid}|{c}'] = dict(
                e0=pct(grouped(rows_e0, 'success')['ALL']) if rows_e0 else None, plus=pct(grouped(rows_p, 'success')['ALL']),
                diff=pct(paired(rows_e0 + rows_p, {'plus': 1, 'e0': -1}, 'success')) if rows_e0 else None,
                size={str(n): [by(rows_e0, 'n', n), by(rows_p, 'n', n)] for n in (6, 8, 10)},
                boxes={str(k): [by(rows_e0, 'k', k), by(rows_p, 'k', k)] for k in (1, 2, 3)},
                cells={f'{n}x{k}': [round(100 * sum(per[L['id']]['e0'] or 0 for L in levels if L['n'] == n and L['k'] == k) / 25, 1),
                                    round(100 * sum(per[L['id']]['s'] for L in levels if L['n'] == n and L['k'] == k) / 25, 1)] for n in (6, 8, 10) for k in (1, 2, 3)},
                out_e0=dict(Counter(p['e0o'] for p in per.values() if p['e0o'])), out_plus=dict(Counter(p['o'] for p in per.values())),
                status=dict(Counter(p['st'] for p in per.values())),
                turns=round(statistics.mean(len(p['t']) for p in per.values()), 2), tok_turn=round(statistics.mean(toks)) if toks else 0,
                tok_med=round(statistics.median(toks)) if toks else 0,
                moves_turn=round(statistics.mean(len(t[1]) for p in per.values() for t in p['t']), 2),
                invalid=round(100 * sum(1 - t[3] for p in per.values() for t in p['t']) / max(1, sum(len(p['t']) for p in per.values())), 1),
                trans={'both': trans[(1, 1)], 'helped': trans[(0, 1)], 'hurt': trans[(1, 0)], 'neither': trans[(0, 0)]})
            runs[f'{mid}|{c}'] = per
        if all(f'{mid}|{c}' in runs for c in CONDS):
            def rows(stage):
                out = []
                for c in CONDS:
                    for L in levels:
                        v = runs[f'{mid}|{c}'][L['id']]['e0' if stage == 'e0' else 's']
                        if v is not None: out.append(dict(base_case_id=L['id'], board_id=L['board'], condition=c, success=v))
                return out
            summary[f'{mid}|vc'] = dict(e0=pct(paired(rows('e0'), {'text': 1, 'img_warehouse_line': -1}, 'success')),
                                        plus=pct(paired(rows('plus'), {'text': 1, 'img_warehouse_line': -1}, 'success')))
    out = dict(models=[dict(id=m, name=n, kind=k) for m, n, k in MODELS], levels=levels, summary=summary, runs=runs,
               note='E0: one-shot full action string. E0-plus: the current board is shown again after every 1-3 executed actions; '
                    'same 225 levels, action cap and scorer. CIs: board-clustered bootstrap, 10,000 replicates.')
    p = ROOT / 'reports/e0plus-page-data.json'; p.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    print(p, round(p.stat().st_size / 1024), 'KB', len(runs), 'runs')


if __name__ == '__main__':
    main()
