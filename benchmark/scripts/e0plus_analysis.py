#!/usr/bin/env python3
"""E0-plus analysis: success with the board re-shown every 3 actions vs plain E0 on the same level, model and input.
Reads runs/server/e0plus/<run>/episodes-summary.json (synced) and the frozen E0 results (v0.6 + closed second half).
95% CIs are board-clustered bootstraps (runtime.statistics), as in v0.6. Usage: e0plus_analysis.py [--out reports/e0plus-tables.json]
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from runtime.statistics import grouped, paired
import v07_analysis as A

MODELS = ['Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-VL-32B-Instruct', 'OpenGVLab/InternVL3_5-8B-HF', 'openbmb/MiniCPM-V-4_6',
          'Qwen/Qwen3-8B:nothink', 'Qwen/Qwen3-8B:thinking', 'Qwen/Qwen3-32B:nothink', 'gpt-6.1-sol', 'gemini-3.8-flash']
CONDS = ('img_warehouse_line', 'text')


def pct(s): return None if not s or s.get('mean') is None else [round(100 * s['mean'], 1), round(100 * s['low'], 1), round(100 * s['high'], 1)]


def e0_rows(m, v6):
    rows = list(v6.get(m) or [])
    if m in ('gpt-6.1-sol', 'gemini-3.8-flash'): rows += A.scored_rows(A.runs('h2', f'v07-h2-{m}-E0'), 'E0', 'v06')
    return [dict(base_case_id=r['base_case_id'], board_id=r['board_id'], n=int(r['n']), condition=r['condition'], success=int(r['success']), outcome=r['outcome'])
            for r in rows if r['condition'] in CONDS]


def plus_rows(m, cond):
    d = ROOT / 'runs/server/e0plus' / ('e0plus-' + A.slug(m) + '-' + cond)
    f = d / 'episodes-summary.json'
    if not f.exists(): return None, None
    s = json.loads(f.read_text())
    rows = [dict(e, condition='plus_' + cond, n=int(e['n'])) for e in s['episodes']]
    return rows, dict(finished=s['finished'], total=s['total'], unknown=s.get('unknown'), active=s.get('active'))


def main():
    a = argparse.ArgumentParser(); a.add_argument('--out', default=str(ROOT / 'reports/e0plus-tables.json')); a = a.parse_args()
    v6 = A.v06_rows('E0'); out = {}
    for m in MODELS:
        base = e0_rows(m, v6); res = {}
        for c in CONDS:
            plus, cov = plus_rows(m, c)
            if not plus: continue
            e0 = [r for r in base if r['condition'] == c]
            both = e0 + plus
            res[c] = dict(coverage=cov, e0=pct(grouped(e0, 'success')['ALL']) if e0 else None, plus=pct(grouped(plus, 'success')['ALL']),
                          plus_minus_e0=pct(paired(both, {'plus_' + c: 1, c: -1}, 'success')),
                          by_size={str(n): dict(e0=pct(grouped([r for r in e0 if r['n'] == n], 'success')['ALL']) if e0 else None,
                                                plus=pct(grouped([r for r in plus if r['n'] == n], 'success')['ALL'])) for n in (6, 8, 10)},
                          outcomes_e0=dict(Counter(r['outcome'] for r in e0)), outcomes_plus=dict(Counter(r['outcome'] for r in plus)),
                          end_status=dict(Counter(r['status'] for r in plus)), mean_turns=round(sum(r['turns'] for r in plus) / len(plus), 2),
                          invalid_turn_share=round(100 * sum(r['invalid_turns'] for r in plus) / max(1, sum(r['turns'] for r in plus)), 1))
        if 'img_warehouse_line' in res and 'text' in res:
            p_img, _ = plus_rows(m, 'img_warehouse_line'); p_txt, _ = plus_rows(m, 'text')
            res['visual_cost_plus'] = pct(paired(p_img + p_txt, {'plus_text': 1, 'plus_img_warehouse_line': -1}, 'success'))
            e0 = base; res['visual_cost_e0'] = pct(paired(e0, {'text': 1, 'img_warehouse_line': -1}, 'success')) if e0 else None
        if res: out[m] = res
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for m, r in out.items():
        for c in CONDS:
            if c in r: print(f"{m:28} {c:20} E0 {r[c]['e0']}  plus {r[c]['plus']}  diff {r[c]['plus_minus_e0']}  turns {r[c]['mean_turns']}  {r[c]['coverage']}")
        if 'visual_cost_plus' in r: print(f"{'':28} visual cost E0 {r['visual_cost_e0']} -> plus {r['visual_cost_plus']}")


if __name__ == '__main__':
    main()
