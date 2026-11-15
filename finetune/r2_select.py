"""v12 R2 checkpoint selection: among checkpoints that pass gate (b) and (c) (eval/<ck>/GATE_R2.json), pick the highest valloc image
locate accuracy (eval/<ck>/summary.json, 588 val locate items); ties -> later step. Writes GATE.json (table, always) and BEST.json
(only if one passes). Exit 0 = a checkpoint passed, 1 = none passed, 2 = incomplete. Usage: r2_select.py CKPT_RUN_DIR"""
import json, glob, os, re, sys
run = sys.argv[1]; rows = []
for ck in sorted(glob.glob(os.path.join(run, 'checkpoint-*')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[-1])):
    n = os.path.basename(ck); e = os.path.join(run, 'eval', n)
    try: s = json.load(open(e + '/summary.json')); g = json.load(open(e + '/GATE_R2.json'))
    except Exception as ex: rows.append(dict(checkpoint=n, error=str(ex))); continue
    im = s['results']['image']; gi, gt = g['image'], g['text']
    rows.append(dict(checkpoint=n, step=int(n.split('-')[-1]), path=ck, valloc_locate_acc=im['locate_acc'],
                     e3img_nonempty_think=gi['ft']['nonempty_think_rate'], e3img_median_think=gi['ft']['median_thinking_chars'],
                     e3img_median_think_base=gi['base_same_items']['median_thinking_chars'], think_ratio=g['gate']['b_median_think_ratio_vs_base'],
                     e3img_start=gi['ft']['start_acc'], e3img_start_base=gi['base_same_items']['start_acc'],
                     e3img_type=gi['ft']['type_acc'], e3img_type_base=gi['base_same_items']['type_acc'],
                     e3img_start_r1=gi['r1_same_items'].get('start_acc'), e3img_type_r1=gi['r1_same_items'].get('type_acc'),
                     e3txt_type=gt['ft']['type_acc'], e3txt_type_base=gt['base_same_items']['type_acc'],
                     e3txt_median_think=gt['ft']['median_thinking_chars'], b_pass=g['gate']['b_pass'], c_pass=g['gate']['c_pass'], pass_bc=g['gate']['pass_bc']))
inc = [r for r in rows if 'error' in r]
ok = [r for r in rows if r.get('pass_bc')]
best = max(ok, key=lambda r: (r['valloc_locate_acc'] or 0, r['step'])) if ok else None
out = dict(rule_change='2026-11-01 user decision ("放宽并跑全量"), post-hoc after seeing checkpoint-400 (think 0.14x base but E3 image type 49->87): '
                'the +-30% think-length rule (meant to catch R1-style accuracy loss) replaced by type acc >= base; think_ratio still recorded',
           rule='gate v2 (b) E3 image 200: non-empty think >= 95% and type acc >= base on the same items; '
                '(c) E3 text 100: type acc within base +-5; best = max valloc image locate among passing, ties later step',
           checkpoints=rows, incomplete=[r['checkpoint'] for r in inc], best=best and best['checkpoint'], best_path=best and best['path'])
json.dump(out, open(os.path.join(run, 'GATE.json'), 'w'), indent=1); print(json.dumps(out, indent=1))
if inc: sys.exit(2)
if best:
    json.dump(dict(best=best['checkpoint'], best_path=best['path'], rule=out['rule'], best_valloc_locate_acc=best['valloc_locate_acc'], gate_table='GATE.json'),
              open(os.path.join(run, 'BEST.json'), 'w'), indent=1); sys.exit(0)
sys.exit(1)
