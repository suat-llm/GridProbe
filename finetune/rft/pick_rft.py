"""RFT v0.14 checkpoint pick: among checkpoints whose gate PASSES (rft/gate/<ck>/GATE.json), take the highest held-out val pass@1 (all
val problems, E3+E4); ties -> higher E3 text type, then the earlier step. Writes rft/ckpt/BEST.json; exit 1 if no checkpoint passes.
Usage: pick_rft.py"""
import json, glob, sys
from pathlib import Path
RFT = Path('/path/to/gridprobe-workdir/ft-v11/rft')
rows = []
for p in sorted(glob.glob(str(RFT / 'gate/*/GATE.json'))):
    g = json.load(open(p)); ck = g['checkpoint']
    rows.append(dict(checkpoint=ck, step=int(ck.rsplit('-', 1)[1]), PASS=g['PASS'], checks=g['checks'], e3_text_type=g['e3_text']['type'],
                     e3_text_base=g['e3_text_base_same_ids']['type'], think_nonempty=g['e3_text']['think_nonempty'], gsm8k=g['gsm8k']['acc'],
                     val_pass1=(g.get('val', {}).get('all') or {}).get('pass1', -1), val=g.get('val')))
ok = [r for r in rows if r['PASS']]
out = dict(rule='among gate-passing checkpoints: highest held-out val pass@1 (E3+E4); ties -> higher E3 text type, then earlier step',
           candidates=rows, best=None)
if ok:
    b = max(ok, key=lambda r: (r['val_pass1'], r['e3_text_type'], -r['step']))
    out.update(best=b['checkpoint'], best_dir=str(RFT / 'ckpt' / b['checkpoint']))
json.dump(out, open(RFT / 'ckpt/BEST.json', 'w'), indent=1); print('RFT PICK', json.dumps(out))
sys.exit(0 if ok else 1)
