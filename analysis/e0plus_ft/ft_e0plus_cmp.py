"""E0-plus K3 fine-tuned models vs their base (Qwen3-VL-8B-Thinking or -Instruct): per-level success, paired board-clustered bootstrap (10000, seed 20261015).
Inputs: <host>/e0plus-v1[78]/<run-id>/episodes-summary.json (parts a/b merged by model+condition); base from v07/runs/server."""
import json, glob, re, random, collections, sys
from pathlib import Path
H = Path(__file__).parent; S = H.parent.parent / 'v07/runs/server'
def BASEF(fam, c):  # base of the same family (Thinking / Instruct); K3 img = v0.8 E0-plus, K3 text = v0.9 ctl (Thinking) or v0.10 k3 (Instruct)
    if c == 'img_warehouse_line': return S / f'e0plus/e0plus-Qwen--Qwen3-VL-8B-{fam}-img_warehouse_line/episodes-summary.json'
    t = 'ctl' if fam == 'Thinking' else 'k3'
    return S / f'e0plus-steps-merged/e0plus-{t}-Qwen--Qwen3-VL-8B-{fam}-text_current/episodes-summary.json'
K = sys.argv[1] if len(sys.argv) > 1 else '3'
def eps(f): s = json.load(open(f)); return s, {e['base_case_id']: e for e in s['episodes']}
runs = collections.defaultdict(dict); notes = []
for f in sorted(glob.glob(str(H / f'*/e0plus-v1[78]/v1[78]-e0plus-k{K}-*/episodes-summary.json'))):
    rid = Path(f).parent.name; m = re.match(rf'v1[78]-e0plus-k{K}-(.+)-(img_warehouse_line|text_current)(?:-(a|b|all))?$', rid)
    s, e = eps(f)
    if s['finished'] != s['total']: notes.append(f'{rid}: {s["finished"]}/{s["total"]} (skipped, not finished)'); continue
    runs[(m.group(1).split('--')[-1], m.group(2))].update(e)
def boot(d, B=10000, seed=20261015):
    by = collections.defaultdict(list)
    for b, v in d: by[b].append(v)
    ks = sorted(by); rng = random.Random(seed); xs = []
    for _ in range(B):
        t = n = 0
        for k in (rng.choice(ks) for _ in ks): t += sum(by[k]); n += len(by[k])
        xs.append(100 * t / n)
    xs.sort(); return xs[int(.025 * B)], xs[int(.975 * B) - 1]
print(f'K{K}  model / condition: n, FT solved %, base %, FT-base [95% CI]')
for (mdl, c), e in sorted(runs.items()):
    _, b = eps(BASEF('Instruct' if 'Instruct' in mdl else 'Thinking', c)); ids = sorted(set(e) & set(b))
    d = [(e[i]['board_id'], e[i]['success'] - b[i]['success']) for i in ids]
    ft = 100 * sum(e[i]['success'] for i in ids) / len(ids); ba = 100 * sum(b[i]['success'] for i in ids) / len(ids)
    lo, hi = boot(d); st = collections.Counter(e[i]['status'] for i in ids)
    print(f'{mdl:28} {c:18} n={len(ids):3}  FT {ft:5.1f}  base {ba:5.1f}  diff {ft-ba:+5.1f} [{lo:+.1f}, {hi:+.1f}]  {dict(st)}')
for n in notes: print('NOTE', n)
