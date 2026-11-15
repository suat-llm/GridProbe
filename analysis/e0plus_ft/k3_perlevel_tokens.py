"""E0-plus K3: per-level results CSV (FT vs same-family base) + output tokens per turn.
Results: same data as ft_e0plus_cmp.py (finished runs only, parts a/b merged). Tokens: tokens/tok-*.jsonl, dumped from the raw
episodes/*.json of each run by tokens/tokdump.py (field turns[].output_tokens); an episode is matched to the counted one by
(status, turns, executed moves), which picks the right copy when a base run was sharded/resumed."""
import json, glob, re, collections, csv, sys, statistics as stt
from pathlib import Path
sys.argv = ['x', '3']; H = Path(__file__).parent
src = (H / 'ft_e0plus_cmp.py').read_text().split("print(f'K{K}")[0]; ns = {'__file__': str(H / 'ft_e0plus_cmp.py')}; exec(src, ns)
runs, eps, BASEF = ns['runs'], ns['eps'], ns['BASEF']
CONDS = ('img_warehouse_line', 'text_current')

def key_of(run):  # run id -> (model, cond)
    m = re.match(r'v1[78]-e0plus-k3-[^-]+--Qwen3-VL-8B-(.+)-(img_warehouse_line|text_current)-(a|b|all)$', run)
    if m: return m.group(1), m.group(2)
    m = re.match(r'e0plus-(?:ctl-)?Qwen--Qwen3-VL-8B-Thinking-(img_warehouse_line|text_current)$', run)
    if m: return 'base-Thinking', m.group(1)
    return None
dump = collections.defaultdict(list)  # (model, cond, base_case_id) -> episode dumps
for f in sorted(glob.glob(str(H / 'tokens/tok-*.jsonl'))):
    for line in open(f):
        d = json.loads(line); k = key_of(d['run'])
        if k: dump[k + (d['base_case_id'],)].append(d)

def toks_for(model, cond, i, ep):
    c = [d for d in dump.get((model, cond, i), []) if d['status'] == ep['status'] and d['n_turns'] == ep['turns'] and d['executed'] == ep['executed']]
    if not c: return None
    ts = [t for t in c[0]['toks'] if t is not None]
    return ts, c[0]['resp_status']

ORDER = ['Thinking-R2', 'Thinking-R1', 'Thinking-V', 'Thinking-E0SFT', 'Thinking-A', 'Thinking-B', 'Instruct-A', 'Instruct-A-SFT', 'Instruct-A-RL', 'Instruct-B', 'Instruct-E2rule']
rows, tokrows, alltoks = [], [], {}
def add_tok(model, cond, e):
    T, st, miss = [], collections.Counter(), 0
    for i, ep in e.items():
        r = toks_for(model, cond, i, ep)
        if r is None: miss += 1; continue
        T += r[0]; st.update(r[1])
    alltoks[(model, cond)] = T
    tokrows.append(dict(model=model, cond=cond, episodes=len(e), episodes_missing_tokens=miss, turns=len(T),
                        mean_tok_per_turn=round(stt.mean(T)) if T else None, median_tok_per_turn=round(stt.median(T)) if T else None,
                        p90_tok_per_turn=round(sorted(T)[int(.9 * len(T))]) if T else None,
                        pct_turns_ge_32768=round(100 * sum(t >= 32768 for t in T) / len(T), 1) if T else None,
                        pct_turns_lt_200=round(100 * sum(t < 200 for t in T) / len(T), 1) if T else None,
                        response_status=dict(st)))
for c in CONDS:
    _, b = eps(BASEF('Thinking', c)); add_tok('base-Thinking', c, b)
for m in ORDER:
    for c in CONDS:
        e = runs.get(('Qwen3-VL-8B-' + m, c))
        if not e: continue
        fam = 'Instruct' if m.startswith('Instruct') else 'Thinking'; _, b = eps(BASEF(fam, c))
        add_tok(m, c, e)
        for i in sorted(set(e) & set(b)):
            ep, be = e[i], b[i]; r = toks_for(m, c, i, ep); rb = toks_for('base-Thinking', c, i, be) if fam == 'Thinking' else None
            rows.append(dict(model=m, base_family=fam, cond=c, base_case_id=i, board_id=ep['board_id'], board_size=ep['n'], boxes=ep['k'], cap=ep['cap'],
                             status=ep['status'], success=ep['success'], turns=ep['turns'], moves=ep['moves'], invalid_turns=ep['invalid_turns'],
                             mean_tok_per_turn=round(stt.mean(r[0])) if r and r[0] else '',
                             base_status=be['status'], base_success=be['success'], base_turns=be['turns'], base_moves=be['moves'],
                             base_mean_tok_per_turn=round(stt.mean(rb[0])) if rb and rb[0] else ''))
with open(H / 'K3-perlevel.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(H / 'K3-tokens.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(tokrows[0])); w.writeheader(); w.writerows(tokrows)
json.dump(tokrows, open(H / 'K3-tokens.json', 'w'), indent=1)
print(len(rows), 'per-level rows')
for r in tokrows: print(r)
# by board size: R2 / base image and text, success %
print('\nby board size (success %, FT vs base, same levels)')
for m in ('Thinking-R2', 'Thinking-R1', 'Thinking-V', 'Thinking-E0SFT'):
    for c in CONDS:
        g = collections.defaultdict(list)
        for r in rows:
            if r['model'] == m and r['cond'] == c: g[r['board_size']].append((r['success'], r['base_success']))
        if g: print(m, c, {n: (len(v), round(100 * sum(x for x, _ in v) / len(v), 1), round(100 * sum(y for _, y in v) / len(v), 1)) for n, v in sorted(g.items())})
