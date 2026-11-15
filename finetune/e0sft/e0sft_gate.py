"""E0-SFT checkpoint gate (rule fixed before training, user-approved design 2026-11-11):
  (a) E0-SFT val 300 (150 image + 150 text) solve rate (eval_e0val.py summary.json)         -> selection metric
  (b) non-empty think (>= 5 chars) on the val outputs >= 95%
  (c) first 100 formal E3 TEXT items (formal pipeline, gate config): type acc >= base - 5 on the same items (base = formal
      Qwen3-VL-8B-Thinking E3 run, repeat 0; scorer = r2_gate_score.recs/summ = code-v11 runtime.schemas.score)
  best = highest (a) among checkpoints passing (b)+(c); tie -> earlier step. None passing -> NO_PASS (stop, ask the user).
Usage: e0sft_gate.py one VAL_SUMMARY E3TEXT_RUN OUT_JSON | e0sft_gate.py select CKPT_ROOT OUT_JSON ck1 ck2 ..."""
import json, sys
from pathlib import Path
sys.path.insert(0, '/path/to/gridprobe-workdir/ft-v11')
if sys.argv[1] == 'one':
    import r2_gate_score as G
    val, txt, out = sys.argv[2:5]
    v = json.load(open(val)); nt = G.recs(txt, 'text'); ft = G.summ(nt); bt = G.summ(G.recs(G.BASE, 'text', set(nt)))
    ok_n = v['all']['n'] == 300 and ft.get('n') == 100 and bt.get('n') == 100
    gb = ok_n and v['all']['think_nonempty'] >= 0.95; gc = ok_n and ft['type_acc'] >= bt['type_acc'] - 5
    res = dict(val=v, e3_text=dict(run=txt, ft=ft, base_same_items=bt),
               gate=dict(complete=ok_n, a_val_solve=v['all']['solve'], a_val_solve_image=v['image']['solve'], a_val_solve_text=v['text']['solve'],
                         b_think_nonempty=v['all']['think_nonempty'], b_pass=bool(gb),
                         c_text_type=ft.get('type_acc'), c_base_text_type=bt.get('type_acc'), c_pass=bool(gc), pass_bc=bool(gb and gc)),
               rule=__doc__)
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res['gate'])); sys.exit(0)
root, out = Path(sys.argv[2]), sys.argv[3]; cks = sys.argv[4:]
rows = []
for ck in cks:
    p = root / 'eval' / ck / 'GATE.json'
    if not p.exists(): print('INCOMPLETE', ck); sys.exit(2)
    g = json.load(open(p))['gate']; rows.append(dict(checkpoint=ck, step=int(ck.split('-')[-1]), **g))
ok = [r for r in rows if r['pass_bc']]
best = max(ok, key=lambda r: (r['a_val_solve'], -r['step'])) if ok else None
res = dict(rule=__doc__, candidates=rows, best=best['checkpoint'] if best else None, best_dir=str(root / best['checkpoint']) if best else None,
           status='OK' if best else 'NO_PASS')
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if best else 3)
