#!/usr/bin/env python3
"""Why does E0-plus help some models and hurt others? Per-turn behaviour from the synced episodes, compared across models
and inputs, plus total output tokens per level vs plain E0, and the quality of each model's FIRST moves (turn 1 shows the
same starting board as E0) vs the first moves of its own E0 answer. Read-only; writes reports/e0plus-diagnosis.json."""
import csv, glob, json, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'shared')); sys.path.insert(0, str(ROOT / 'scripts'))
from soko_engine import Level, SolverLimit
from runtime.schemas import parse_response, actions as clean
csv.field_size_limit(10 ** 9)
B = ROOT / 'runs/server/e0plus'
RUNS = [('gpt-6.1-sol', 'GPT-6.1 Sol'), ('gemini-3.8-flash', 'Gemini 3.8 Flash'), ('Qwen--Qwen3-VL-8B-Thinking', 'Qwen3-VL-8B-Thinking'),
        ('Qwen--Qwen3-8B_thinking', 'Qwen3-8B 开启思考'), ('Qwen--Qwen3-VL-8B-Instruct', 'Qwen3-VL-8B-Instruct')]
OPP = dict(U='D', D='U', L='R', R='L')
_memo = {}


def remaining(L, p, b):
    """Minimum pushes still needed from (p, b); None if unsolvable; 'UNK' if the solver hits its limit."""
    key = (id(L), p, b)
    if key not in _memo:
        try: m, _ = L.solve(p, b, limit=200000); _memo[key] = m
        except SolverLimit: _memo[key] = 'UNK'
    return _memo[key]


def play(L, p, b, seq):
    blocked = pushes = 0
    for a in seq:
        p2, b2, kind = L.step(p, b, a)
        if (p2, b2) == (p, b): blocked += 1
        pushes += kind == 'push'; p, b = p2, b2
    return p, b, blocked, pushes


def turn_stats(run):
    eps = [json.loads(f.read_text()) for f in sorted((B / run / 'episodes').glob('*.json'))]
    c = Counter(); per_level_tok = []
    for e in eps:
        L = Level(e['rows']); p, b = L.player, L.boxes; prev = ''
        per_level_tok.append(sum(t['output_tokens'] or 0 for t in e['turns']))
        for t in e['turns']:
            c['turns'] += 1; ex = t['executed']
            c['over3'] += bool(t.get('truncated_to_three')); c['invalid'] += not t['valid']
            before = remaining(L, p, b) if any(True for _ in [0]) else None
            p2, b2, blocked, pushes = play(L, p, b, ex)
            c['moves'] += len(ex); c['blocked'] += blocked; c['pushes'] += pushes
            if ex and prev and ex[0] == OPP.get(prev[-1]): c['undo'] += 1
            if pushes:
                after = remaining(L, p2, b2)
                c['push_turns'] += 1
                if after is None and before is not None: c['deadlocking_push_turns'] += 1
                elif isinstance(after, int) and isinstance(before, int) and after < before: c['progress_push_turns'] += 1
            p, b, prev = p2, b2, ex or prev
    n = max(1, c['turns'])
    return dict(turns=c['turns'], blocked_move_share=round(100 * c['blocked'] / max(1, c['moves']), 1), undo_turn_share=round(100 * c['undo'] / n, 1),
                over3_share=round(100 * c['over3'] / n, 1), invalid_share=round(100 * c['invalid'] / n, 1), moves_per_turn=round(c['moves'] / n, 2),
                push_turn_share=round(100 * c['push_turns'] / n, 1), deadlock_per_push_turn=round(100 * c['deadlocking_push_turns'] / max(1, c['push_turns']), 1),
                progress_per_push_turn=round(100 * c['progress_push_turns'] / max(1, c['push_turns']), 1),
                tokens_per_level_mean=round(statistics.mean(per_level_tok)), tokens_per_level_median=round(statistics.median(per_level_tok)))


def e0_answers(model_id, cond):
    """Executed-action strings of the model's plain E0 answers, keyed by level (v0.6 per-item final + closed second half)."""
    out = {}; tok = []
    for f in glob.glob(str(ROOT.parent / 'reports/final/E0/runs/*/per-item.csv')):
        with open(f, encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                if r['model_id'] != model_id or r['condition'] != cond or r.get('repeat', '0') != '0': continue
                a = parse_response(dict(final=r['final'], response_status='COMPLETED'))['answer']
                out[r['base_case_id']] = clean(a.get('actions')) if isinstance(a, dict) else None
                if r.get('output_tokens'): tok.append(float(r['output_tokens']))
    for f in glob.glob(str(ROOT / f'runs/server/h2/v07-h2-{model_id}-E0*/raw/*.json')):
        r = json.loads(Path(f).read_text())
        if not r['sample_id'].endswith('__' + cond) or r.get('repeat') != 0: continue
        a = parse_response(r)['answer']; out[r['sample_id'].split('__')[0]] = clean(a.get('actions')) if isinstance(a, dict) else None
        if r.get('output_tokens'): tok.append(r['output_tokens'])
    return out, tok


def first_moves(run, model_id, cond):
    """First 3 actions: E0-plus turn 1 vs the first 3 actions of the E0 answer, from the same starting board."""
    e0, e0tok = e0_answers(model_id, cond)
    c = Counter()
    for f in sorted((B / run / 'episodes').glob('*.json')):
        e = json.loads(f.read_text()); L = Level(e['rows']); start = remaining(L, L.player, L.boxes)
        for tag, seq in (('plus', (e['turns'][0]['proposed'] or '')[:3] if e['turns'] else ''), ('e0', (e0.get(e['base_case_id']) or '')[:3])):
            c[tag + '_n'] += 1
            if not seq: c[tag + '_empty'] += 1; continue
            p, b, blocked, pushes = play(L, L.player, L.boxes, seq)
            c[tag + '_blocked'] += blocked > 0
            r = remaining(L, p, b) if pushes else start
            c[tag + '_dead'] += r is None
        c['same_first3'] += bool(e['turns']) and (e['turns'][0]['proposed'] or '')[:3] == (e0.get(e['base_case_id']) or '')[:3]
    n = max(1, c['plus_n'])
    return dict(levels=c['plus_n'], same_first_3_moves_as_e0=round(100 * c['same_first3'] / n, 1),
                plus_first3_blocked=round(100 * c['plus_blocked'] / n, 1), e0_first3_blocked=round(100 * c['e0_blocked'] / n, 1),
                plus_first3_deadlock=round(100 * c['plus_dead'] / n, 1), e0_first3_deadlock=round(100 * c['e0_dead'] / n, 1),
                e0_tokens_per_level_mean=round(statistics.mean(e0tok)) if e0tok else None)


def main():
    out = {}
    for slug, name in RUNS:
        mid = {'Qwen--Qwen3-VL-8B-Thinking': 'Qwen/Qwen3-VL-8B-Thinking', 'Qwen--Qwen3-8B_thinking': 'Qwen/Qwen3-8B:thinking',
               'Qwen--Qwen3-VL-8B-Instruct': 'Qwen/Qwen3-VL-8B-Instruct'}.get(slug, slug)
        for cond in ('img_warehouse_line', 'text'):
            run = f'e0plus-{slug}-{cond}'
            if not (B / run).exists(): continue
            r = dict(model=name, condition=cond, **turn_stats(run), **first_moves(run, mid, cond)); out[run] = r
            print(json.dumps(r, ensure_ascii=False), flush=True)
    (ROOT / 'reports/e0plus-diagnosis.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
