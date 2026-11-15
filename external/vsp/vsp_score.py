#!/usr/bin/env python3
"""Score VSP maze outputs with the official eval logic (VSP-main/maze/task1/eval.py, task-main/eval.py @ 6d74d7bb).
The answer parsers below are copied line for line from those files; the only changes: (1) read from our JSON outputs, with the
thinking part removed first (text after the last '</think>'; no '</think>' = thinking never closed = empty answer -> counted
wrong/invalid, as a missing output is in eval.py); (2) task-main's FrozenLake rollout uses a pure-python copy of gym
FrozenLake-v1(is_slippery=False) dynamics (gym is not installed; map desc rows rebuilt from maps/levelN/table, checked against
pure_text) -- verified by --selftest (BFS gold plans: 100 % success; hole/edge/garbage cases).
usage: vsp_score.py --runs DIR [DIR ...] --out RESULTS_DIR   |   vsp_score.py --selftest
"""
import argparse, json, random, re, statistics, sys
from collections import deque
from pathlib import Path
MAZE = Path('/path/to/gridprobe-workdir/vsp-v11/src/Visual-Spatial-Planning/VSP-main/maze')
LEVELS = range(3, 9)


def strip_think(text):
    if '</think>' not in text: return ''
    a = text.split('</think>')[-1]
    for tok in ('<|im_end|>', '<|endoftext|>'): a = a.replace(tok, '')
    return a


# ---- task1: copied from task1/eval.py ----
def task1_correct(contents, gt_letter):
    """returns (correct, invalid)"""
    try:
        answer_index = contents.find("<Output>")
        answer = contents[answer_index + len("<Output>"):]
        answer = answer.replace('"', '')
        answer = answer.replace("'", '')
        answer = answer.replace("\n", '')
        answer = answer.replace(".", '')
        answer = answer.replace("(", '')
        answer = answer.replace(")", '')
        answer = answer.lstrip()
        answer = answer.rstrip()
        answer = answer.lower()
        assert answer in ['yes', 'no']
        key_dict = {'Y': 'yes', 'N': 'no'}
        gt = key_dict[gt_letter]
        return int(answer == gt), 0
    except Exception:
        return 0, 1


# ---- task-main ----
def desc_rows(level, i):
    """FrozenLake desc rows from maps/levelN/table/<i>.txt ('#' hole H, '_' land F, '@' player S, '*' goal G)."""
    t = (MAZE / 'task-main/maps' / f'level{level}' / 'table' / f'{i}.txt').read_text().strip().split('\n')
    m = {'#': 'H', '_': 'F', '@': 'S', '*': 'G'}
    rows = [''.join(m[c.strip()] for c in ln.split('|')[2:-1]) for ln in t[1:]]
    assert len(rows) == level and all(len(r) == level for r in rows), (level, i, rows)
    return rows


def check_pure_text(level, i, rows):
    s = (MAZE / 'task-main/maps' / f'level{level}' / 'pure_text' / f'{i}.txt').read_text()
    cells = lambda ch: sorted((r + 1, c + 1) for r in range(level) for c in range(level) if rows[r][c] == ch)
    pr = [tuple(map(int, x)) for x in re.findall(r'[Rr]ow (\d+), [Cc]olumn (\d+)', s)]
    player, goal = cells('S'), cells('G')
    assert pr[0] == player[0] and pr[-1] == goal[0] and sorted(pr[1:-1]) == cells('H'), (level, i)


class FrozenLake:   # gym FrozenLake-v1, is_slippery=False: L0 D1 R2 U3, clamp at edges, terminate on H/G, reward 1 on G
    def __init__(self, rows):
        self.rows = rows; self.n = len(rows); self.pos = next((r, c) for r in range(self.n) for c in range(self.n) if rows[r][c] == 'S')

    def step(self, a):
        r, c = self.pos
        if a == 0: c = max(c - 1, 0)
        elif a == 1: r = min(r + 1, self.n - 1)
        elif a == 2: c = min(c + 1, self.n - 1)
        elif a == 3: r = max(r - 1, 0)
        self.pos = (r, c); ch = self.rows[r][c]
        return None, float(ch == 'G'), ch in 'GH', False, {}


def taskmain_correct(contents, rows):
    """copied from task-main/eval.py (gym env replaced by FrozenLake above)"""
    try:
        answer_index = contents.find('Action plan: ')
        if answer_index == -1:
            answer_index = contents.find('Action Plan: ')
        answer = contents[answer_index + 13:]
        answer = answer.split(',')
        for answer_index in range(len(answer)):
            answer[answer_index] = answer[answer_index].replace('"', '')
            answer[answer_index] = answer[answer_index].replace("'", '')
            answer[answer_index] = answer[answer_index].replace("\n", '')
            answer[answer_index] = answer[answer_index].replace(".", '')
            answer[answer_index] = answer[answer_index].lstrip()
            answer[answer_index] = answer[answer_index].rstrip()
        env = FrozenLake(rows)
        action_number_map = {'L': 0, 'D': 1, 'R': 2, 'U': 3}
        for action_index in range(len(answer)):
            observation, reward, terminated, truncated, info = env.step(action_number_map[answer[action_index]])
            if terminated or truncated:
                return int(reward > 0)
        return 0
    except Exception:
        return 0


def bfs_plan(rows):
    n = len(rows); s = next((r, c) for r in range(n) for c in range(n) if rows[r][c] == 'S')
    prev = {s: None}; q = deque([s]); D = {'L': (0, -1), 'D': (1, 0), 'R': (0, 1), 'U': (-1, 0)}
    while q:
        p = q.popleft()
        if rows[p[0]][p[1]] == 'G':
            out = []
            while prev[p]: p, a = prev[p]; out.append(a)
            return out[::-1]
        for a, (dr, dc) in D.items():
            r, c = min(max(p[0] + dr, 0), n - 1), min(max(p[1] + dc, 0), n - 1)
            if (r, c) not in prev and rows[r][c] != 'H': prev[(r, c)] = (p, a); q.append((r, c))
    return None


def selftest():
    ok = bad = 0
    for L in LEVELS:
        for i in range(100):
            rows = desc_rows(L, i); check_pure_text(L, i, rows); plan = bfs_plan(rows); assert plan, (L, i)
            ok += taskmain_correct('blah\nAction plan: ' + ','.join(plan), rows)
            bad += taskmain_correct('Action plan: ' + ','.join(plan[:-1]), rows) if len(plan) > 1 else 0
            gt = (MAZE / 'task1/maps' / f'level{L}' / 'answer' / f'{i}.txt').read_text().strip()
            assert task1_correct('<Output> ' + {'Y': 'Yes', 'N': 'No'}[gt] + '.', gt) == (1, 0)
            assert task1_correct('<Output> ' + {'Y': 'No', 'N': 'Yes'}[gt], gt) == (0, 0)
            assert task1_correct('I am not sure', gt) == (0, 1)
    assert ok == 600, ok
    assert bad == 0, bad
    rows = ['SH', 'FG']; assert taskmain_correct('Action plan: R', rows) == 0 and taskmain_correct('Action plan: D,R', rows) == 1
    assert taskmain_correct('Action plan: U,L,D,R', rows) == 1 and taskmain_correct('no plan', rows) == 0
    print('selftest OK: 600/600 BFS gold plans succeed, truncated gold plans fail, task1 parser cases OK, pure_text == table')


def boot(v, reps=10000, seed=20261015):
    rng = random.Random(seed); n = len(v); ms = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return round(100 * ms[int(.025 * reps)], 1), round(100 * ms[int(.975 * reps) - 1], 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='*', default=[]); ap.add_argument('--out'); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: selftest(); return
    rows_out = []
    for rd in a.runs:
        rd = Path(rd); model = rd.name
        for task in ('task1', 'task-main'):
            for mode in ('img', 'text'):
                for L in LEVELS:
                    for i in range(100):
                        p = rd / task / mode / f'level{L}' / f'{i}.json'
                        if not p.exists(): rows_out.append(dict(model=model, task=task, mode=mode, level=L, id=i, missing=1)); continue
                        d = json.loads(p.read_text()); ans = strip_think(d['text'])
                        if task == 'task1':
                            gt = (MAZE / 'task1/maps' / f'level{L}' / 'answer' / f'{i}.txt').read_text().strip()
                            c, inv = task1_correct(ans, gt)
                        else:
                            c = taskmain_correct(ans, desc_rows(L, i)); inv = int('Action plan: ' not in ans and 'Action Plan: ' not in ans)
                        rows_out.append(dict(model=model, task=task, mode=mode, level=L, id=i, missing=0, correct=c, invalid=inv,
                                             truncated=int(d['finish_reason'] == 'length'), no_think_close=int('</think>' not in d['text']),
                                             output_tokens=d['output_tokens']))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'vsp_detail.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows_out))
    summ = []; md = ['# VSP maze transfer (official VSP eval logic; % correct, 95% bootstrap CI over items)\n',
                     '| model | task | mode | level | n | correct | 95% CI | invalid % | truncated % | median out tokens |', '|---|---|---|---|---|---|---|---|---|---|']
    for model in sorted({r['model'] for r in rows_out}):
        for task in ('task1', 'task-main'):
            for mode in ('img', 'text'):
                for L in list(LEVELS) + ['all']:
                    rs = [r for r in rows_out if r['model'] == model and r['task'] == task and r['mode'] == mode and (L == 'all' or r['level'] == L)]
                    got = [r for r in rs if not r['missing']]
                    if not got: continue
                    v = [r['correct'] for r in got]; lo, hi = boot(v, 2000 if L != 'all' else 10000)
                    s = dict(model=model, task=task, mode=mode, level=L, n=len(got), missing=len(rs) - len(got), correct=round(100 * sum(v) / len(v), 1),
                             ci=[lo, hi], invalid=round(100 * sum(r['invalid'] for r in got) / len(got), 1),
                             truncated=round(100 * sum(r['truncated'] for r in got) / len(got), 1), median_tokens=int(statistics.median(r['output_tokens'] for r in got)))
                    summ.append(s)
                    md.append(f"| {model} | {task} | {mode} | {L} | {s['n']}{'' if not s['missing'] else ' (+' + str(s['missing']) + ' missing)'} | {s['correct']} | [{lo}, {hi}] | {s['invalid']} | {s['truncated']} | {s['median_tokens']} |")
    # paired R2 - base (same items), overall per task x mode
    models = sorted({r['model'] for r in rows_out}, key=lambda m: (m != 'base', m))   # base first: diff = other - base
    if len(models) == 2:
        md += ['\n## Paired difference (second - first model, same items; bootstrap over items)\n', f'{models[1]} minus {models[0]}\n',
               '| task | mode | n | diff | 95% CI |', '|---|---|---|---|---|']
        idx = {(r['model'], r['task'], r['mode'], r['level'], r['id']): r for r in rows_out if not r['missing']}
        for task in ('task1', 'task-main'):
            for mode in ('img', 'text'):
                d = [idx[(models[1], task, mode, L, i)]['correct'] - idx[(models[0], task, mode, L, i)]['correct'] for L in LEVELS for i in range(100)
                     if (models[0], task, mode, L, i) in idx and (models[1], task, mode, L, i) in idx]
                if not d: continue
                lo, hi = boot(d); s = dict(paired=f'{models[1]}-{models[0]}', task=task, mode=mode, n=len(d), diff=round(100 * sum(d) / len(d), 1), ci=[lo, hi]); summ.append(s)
                md.append(f"| {task} | {mode} | {len(d)} | {s['diff']} | [{lo}, {hi}] |")
    (out / 'vsp_summary.json').write_text(json.dumps(summ, indent=1)); (out / 'VSP_RESULTS.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))


if __name__ == '__main__':
    main()
