"""Pick the checkpoint with the highest eval200 locate accuracy in the group's training modality (A: image, B: text);
ties -> higher overall accuracy, then later step. Usage: best_ckpt.py RUN_DIR GROUP"""
import json, glob, os, re, sys
run, group = sys.argv[1:3]; mod = 'image' if group == 'A' else 'text'; rows = []
for s in glob.glob(os.path.join(run, 'eval', 'checkpoint-*', 'summary.json')):
    j = json.load(open(s)); ck = os.path.basename(os.path.dirname(s)); step = int(re.findall(r'\d+', ck)[-1])
    rows.append(dict(checkpoint=ck, step=step, path=os.path.join(run, ck), results=j['results']))
if not rows: sys.exit('no checkpoint evals')
rows.sort(key=lambda r: r['step'])
best = max(rows, key=lambda r: (r['results'][mod]['locate_acc'] or 0, r['results'][mod]['overall_acc'] or 0, r['step']))
out = dict(best=best['checkpoint'], best_path=best['path'], select_modality=mod, best_locate_acc=best['results'][mod]['locate_acc'],
           rule='max eval200 locate accuracy (object+position exact) in the training modality; ties: overall acc, later step',
           checkpoints=[dict(checkpoint=r['checkpoint'], step=r['step'], **{f'{m}_{k}': v[k] for m, v in r['results'].items()
                        for k in ('locate_acc', 'lookup_acc', 'transcribe_acc', 'overall_acc', 'parse_rate')}) for r in rows])
json.dump(out, open(os.path.join(run, 'BEST.json'), 'w'), indent=1); print(json.dumps(out, indent=1))
