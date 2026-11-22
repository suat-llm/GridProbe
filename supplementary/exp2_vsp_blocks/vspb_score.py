#!/usr/bin/env python3
"""Score VSP blocks outputs (gp1118 experiment 2). usage: vspb_score.py RUNS_DIR OUT_DIR [--selftest]
Answer text: thinking models -> text after the last '</think>' (no '</think>' = thinking never closed = no answer), except configs
with final_is_whole_output (InternVL: '<think>...</think>' stripped if present, else the whole output). Then the text after the LAST
'<Output>' (advisor: the first one is often an echo of the prompt), parsed with the official eval.py rules:
  task1 (P1): first line after <Output>, quotes/dots/'*' removed, == colour (case-insensitive)      [task1/eval.py clear_answer]
  task1r (P2): 'stack <s>, level <l>' (first match after <Output>) == gold position
  task4 (P3/P4): text after <Output> with quotes, newlines and dots removed, lower-cased, must be exactly 'yes' or 'no'  [task4/eval.py]
  task-main: lines after <Output> that start with 'move' (after dropping a 2-char '1.' prefix as eval.py does) replayed with eval.py's
             move() (invalid moves skipped) and the final state compared with equivalence()  [task-main/eval.py, copied]
CIs: items are independent, plain bootstrap over items (10,000, seed 20261015); visual cost = text - img paired on the same items.
"""
import copy, json, random, re, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vspb_items import items


# ---- task-main/eval.py (copied; only the debugger line and the file loop removed)
def move(input_s, action):
    elems = action[len("move("):-1].split(',')
    action_from = elems[0][0]; action_to = elems[1]
    action_from = action_from.lstrip().rstrip(); action_to = action_to.lstrip().rstrip()
    if action_to != "table": action_to = action_to[0]
    FOUND_FROM_BLOCK = False
    for stack_id, each_stack in enumerate(input_s):
        if len(each_stack) == 0: continue
        if each_stack[-1] == action_from.upper(): FOUND_FROM_BLOCK = True; break
    if not FOUND_FROM_BLOCK: return False
    input_s[stack_id] = input_s[stack_id][:-1]
    FOUND_TO_BLOCK = False
    if action_to == "table": FOUND_TO_BLOCK = True
    for stack_id, each_stack in enumerate(input_s):
        if len(each_stack) != 0 and each_stack[-1] == action_to.upper(): FOUND_TO_BLOCK = True; to_stack_id = stack_id; break
    if not FOUND_TO_BLOCK: return False
    if action_to == "table":
        for stack_id, each_stack in enumerate(input_s):
            if len(each_stack) == 0: each_stack.append(action_from.upper()); break
    else: input_s[to_stack_id].append(action_from.upper())
    return input_s


def equivalence(stacks_1, stacks_2):
    stack2_ids = []
    for each_stack_1 in stacks_1:
        if len(each_stack_1) == 0: continue
        FOUND_CURR_STACK = False; curr_checking_block = each_stack_1[-1]
        for stack2_id, each_stack_2 in enumerate(stacks_2):
            if len(each_stack_2) == 0: continue
            if each_stack_2[-1] != curr_checking_block: continue
            while True:
                if len(each_stack_1) == 0 or len(each_stack_2) == 0 or each_stack_1[:-1] != each_stack_2[:-1]: break
                each_stack_1 = each_stack_1[:-1]; each_stack_2 = each_stack_2[:-1]
                if len(each_stack_1) == len(each_stack_2) and len(each_stack_1) == 0:
                    FOUND_CURR_STACK = True; stack2_ids.append(stack2_id); break
        if not FOUND_CURR_STACK: return False
    for stack2_id, each_stack_2 in enumerate(stacks_2):
        if stack2_id not in stack2_ids and len(each_stack_2) != 0: return False
    return True


def eval_plan(input_s, output_s, actions):
    stacks = [[b for b in s if b != '0'] for s in input_s.split('-')]
    target = [[b for b in s if b != '0'] for s in output_s.split('-')]
    for a in actions:
        if a == "": continue
        try: new = move(copy.deepcopy(stacks), a)
        except Exception: new = False            # malformed move(...) text: eval.py would raise inside its try -> invalid item; we skip the move
        if new: stacks = new
    return equivalence(stacks, target)


def final_text(text, cfg_whole):
    if cfg_whole:
        return text.split('</think>')[-1] if '</think>' in text else text
    return text.split('</think>')[-1] if '</think>' in text else None


def after_output(t):
    i = t.rfind('<Output>'); return None if i < 0 else t[i + len('<Output>'):]


def score_item(it, text, think, whole):
    t = text if not think else final_text(text, whole)
    if t is None: return False, 'no_think_close'
    a = after_output(t)
    if a is None: return False, 'no_output_tag'
    if it['task'] == 'task1':
        a = a.lstrip('\n'); line = a.split('\n')[0]
        for ch in ('"', "'", '.', '*'): line = line.replace(ch, '')
        return line.strip().lower() == it['gold'], 'ok'
    if it['task'] == 'task1r':
        m = re.search(r'stack\s*(\d+)\s*,?\s*level\s*(\d+)', a, re.I)
        return (m is not None and [int(m.group(1)), int(m.group(2))] == it['gold']), ('ok' if m else 'unparsed')
    if it['task'] == 'task4':
        for ch in ('"', "'", '\n', '.'): a = a.replace(ch, '')
        a = a.strip().lower(); return a == it['gold'], ('ok' if a in ('yes', 'no') else 'unparsed')
    plans = []
    for p in a.split('\n'):
        p = p[2:]
        for ch in ('"', "'", '\n', '.'): p = p.replace(ch, '')
        p = p.strip(); plans.append(p if p[:4] == 'move' else '')
    if not any(plans): return False, 'no_moves'
    return eval_plan(it['gold']['start'], it['gold']['end'], plans), 'ok'


def boot(v, reps=10000, seed=20261015):
    rng = random.Random(seed); n = len(v)
    if n == 0: return (None, None)
    s = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return s[int(0.025 * reps)], s[int(0.975 * reps) - 1]


def selftest():
    its = items(); ok = 0; tot = 0
    for it in its:
        if it['task'] == 'task-main':
            for ref in it['gold']['refs']:
                acts = ['move(' + ','.join(x.split(',')[:2]) + ')' for x in re.findall(r'move\(([^)]*)\)', ref)]
                txt = '<Output>\n' + '\n'.join(f'{k + 1}. {a}' for k, a in enumerate(acts))
                r, _ = score_item(it, txt, False, False); ok += r; tot += 1
                r2, _ = score_item(it, '<Output>\n' + '\n'.join(f'{k + 1}. {a}' for k, a in enumerate(acts[:-1])), False, False)
                assert not r2 or it['gold']['shortest'] == 0
        elif it['task'] == 'task1':
            r, _ = score_item(it, f'<Output> "x"\nblah <Output> {it["gold"].title()}.\n', False, False); ok += r; tot += 1
        elif it['task'] == 'task1r':
            r, _ = score_item(it, f'<Output> stack {it["gold"][0]}, level {it["gold"][1]}', False, False); ok += r; tot += 1
        else:
            r, _ = score_item(it, f'analysis <Output> No"\n... <Output> {it["gold"].title()}', False, False); ok += r; tot += 1
    print('selftest gold correct', ok, '/', tot); assert ok == tot


if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest(); sys.exit()
    runs, outd = Path(sys.argv[1]), Path(sys.argv[2]); outd.mkdir(parents=True, exist_ok=True)
    its = {(x['task'], x['level'], x['id']): x for x in items()}
    rows, detail = [], []
    for mdir in sorted(p for p in runs.iterdir() if p.is_dir()):
        man = sorted(mdir.glob('manifest-*.json'))
        if not man: continue
        try: cfg = json.load(open(json.load(open(man[0]))['config']))
        except Exception: cfg = {}   # API models (config on another host): provider-default decoding, whole content is the answer
        think = cfg.get('decode_kind') == 'thinking'; whole = bool(cfg.get('final_is_whole_output'))
        res = defaultdict(dict)
        for (t, L, i), it in its.items():
            for m in ('img', 'text'):
                p = mdir / t / m / f'level{L}' / f'{i}.json'
                if not p.exists(): continue
                r = json.load(open(p)); c, why = score_item(it, r['text'], think, whole)
                res[(it['probe'], m)][(t, L, i)] = int(c)
                detail.append(dict(model=mdir.name, probe=it['probe'], task=t, level=L, id=i, mode=m, correct=int(c), parse=why,
                                   finish_reason=r['finish_reason'], output_tokens=r['output_tokens']))
        groups = [('P1', None), ('P2', None), ('P3', None), ('P4', None), ('P4', 3), ('P4', 5), ('P4', 7), ('main', None), ('main', 1), ('main', 3), ('main', 5), ('main', 7)]
        for probe, lev in groups:
            for m in ('img', 'text'):
                v = [c for k, c in res[(probe, m)].items() if lev is None or k[1] == lev]
                if not v: continue
                lo, hi = boot(v); rows.append(dict(model=mdir.name, probe=probe, level=lev or 'all', mode=m, n=len(v), acc=sum(v) / len(v), lo=lo, hi=hi))
            a, b = res[(probe, 'img')], res[(probe, 'text')]
            keys = [k for k in a if k in b and (lev is None or k[1] == lev)]
            if keys:
                d = [b[k] - a[k] for k in keys]; lo, hi = boot(d)
                rows.append(dict(model=mdir.name, probe=probe, level=lev or 'all', mode='visual_cost(text-img)', n=len(d), acc=sum(d) / len(d), lo=lo, hi=hi))
    import csv
    with open(outd / 'vspb_results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'probe', 'level', 'mode', 'n', 'acc', 'lo', 'hi']); w.writeheader(); w.writerows(rows)
    with open(outd / 'vspb_detail.jsonl', 'w') as f:
        for d in detail: f.write(json.dumps(d) + '\n')
    for r in rows:
        if r['level'] == 'all': print(f"{r['model']:28s} {r['probe']:5s} {r['mode']:22s} n={r['n']:4d} {100 * r['acc']:6.1f} [{100 * r['lo']:.1f},{100 * r['hi']:.1f}]")
