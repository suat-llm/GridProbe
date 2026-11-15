"""Build E0-plus K3 results table (markdown + CSV) for all fine-tuned models vs their base; reuses ft_e0plus_cmp.py data/bootstrap."""
import json, glob, re, collections, csv, sys
from pathlib import Path
sys.argv = ['x', '3']; H = Path(__file__).parent
src = (H / 'ft_e0plus_cmp.py').read_text().split("print(f'K{K}")[0]; ns = {'__file__': str(H / 'ft_e0plus_cmp.py')}; exec(src, ns)
runs, eps, BASEF, boot = ns['runs'], ns['eps'], ns['BASEF'], ns['boot']
DESC = {'Thinking-R2': 'vision only (ViT LoRA + merger), empty think masked, 1 ep', 'Thinking-R1': 'vision only, empty think trained, 1 ep',
        'Thinking-V': 'vision only, empty think trained, 2 ep', 'Thinking-A': 'LM LoRA + merger, empty-think answers', 'Thinking-B': 'LM LoRA + merger (group B data), empty-think answers',
        'Thinking-E0SFT': 'LM LoRA, E0 full-solve data (ck100)', 'Instruct-A': 'LM LoRA + merger', 'Instruct-B': 'LM LoRA + merger (group B data)',
        'Instruct-A-SFT': 'Instruct-A + SFT stage', 'Instruct-A-RL': 'Instruct-A + RL stage', 'Instruct-E2rule': 'Instruct, E2 rule data'}
ORDER = ['Thinking-R2', 'Thinking-R1', 'Thinking-V', 'Thinking-E0SFT', 'Thinking-A', 'Thinking-B', 'Instruct-A', 'Instruct-A-SFT', 'Instruct-A-RL', 'Instruct-B', 'Instruct-E2rule']
rows = []
for m in ORDER:
    for c in ('img_warehouse_line', 'text_current'):
        e = runs.get(('Qwen3-VL-8B-' + m, c))
        if not e: rows.append(dict(model=m, cond=c, n=0)); continue
        fam = 'Instruct' if m.startswith('Instruct') else 'Thinking'; _, b = eps(BASEF(fam, c)); ids = sorted(set(e) & set(b))
        d = [(e[i]['board_id'], e[i]['success'] - b[i]['success']) for i in ids]; lo, hi = boot(d)
        ft = 100 * sum(e[i]['success'] for i in ids) / len(ids); ba = 100 * sum(b[i]['success'] for i in ids) / len(ids)
        st = collections.Counter(e[i]['status'] for i in ids); T = sum(e[i]['turns'] for i in ids)
        rows.append(dict(model=m, cond=c, n=len(ids), solved=st['SOLVED'], ft=round(ft, 1), base=round(ba, 1), diff=round(ft - ba, 1), lo=round(lo, 1), hi=round(hi, 1),
                         sig='*' if lo > 0 or hi < 0 else '', deadlock=st['DEADLOCK'], turn_limit=st['TURN_LIMIT'], cap=st['CAP'],
                         moves_per_turn=round(sum(e[i]['moves'] for i in ids) / T, 2), invalid_pct=round(100 * sum(e[i]['invalid_turns'] for i in ids) / T, 1), base_family=fam))
with open(H / 'K3-results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + [k for k in rows[2] if k not in rows[0]]); w.writeheader(); [w.writerow(r) for r in rows]
json.dump(rows, open(H / 'K3-results.json', 'w'), indent=1, ensure_ascii=False)
for r in rows: print(r)
