"""v12 exp1-backup (R1b) checkpoint gate (plan v2.1 §5) + selection. Per checkpoint:
  (1) image locate accuracy on the validation locate items >= 0.90 (valloc = ALL val locate items; the eval200 120-item locate subset
      is reported too);
  (2) 200 formal E3 TEXT items (code-v11 pipeline, formal decoding/scoring): non-empty <think> >= 95% AND type accuracy within 81.0 +- 5.
Best = highest valloc locate accuracy among checkpoints passing both (ties: later step). Writes RUN_DIR/GATE.json, and BEST.json only if
some checkpoint passes (exit 0); otherwise exit 3 (no rehearsal fallback available -> report to the user).
Usage: best_gate_v12.py RUN_DIR"""
import json, glob, os, re, sys
run = sys.argv[1]; rows = []
for s in glob.glob(os.path.join(run, 'eval', 'checkpoint-*', 'summary.json')):
    d = os.path.dirname(s); ck = os.path.basename(d); step = int(re.findall(r'\d+', ck)[-1]); j = json.load(open(s))
    ex = json.load(open(d + '/EXTRA.json')) if os.path.exists(d + '/EXTRA.json') else {}
    g = json.load(open(d + '/GATE_E3.json')) if os.path.exists(d + '/GATE_E3.json') else None
    loc = j['results']['image']['locate_acc']; ft = (g or {}).get('ft', {})
    g1 = loc is not None and loc >= 0.90
    g2 = bool(g) and ft.get('n') == 200 and ft['nonempty_think_rate'] >= 95 and abs(ft['type_acc'] - 81.0) <= 5
    rows.append(dict(checkpoint=ck, step=step, path=os.path.join(run, ck), valloc_n=j['items'], valloc_locate_acc=loc,
                     eval200_locate_subset=ex.get('eval200_locate_subset'), image_empty_think_rate=ex.get('empty_think_rate'),
                     e3_text_n=ft.get('n'), e3_text_type_acc=ft.get('type_acc'), e3_text_joint_acc=ft.get('joint_acc'),
                     e3_text_nonempty_think=ft.get('nonempty_think_rate'), e3_text_median_out_tokens=ft.get('median_out_tokens'),
                     base_same_items_type_acc=(g or {}).get('base_same_items', {}).get('type_acc'), gate1_locate=g1, gate2_e3_text=g2, pass_both=g1 and g2))
rows.sort(key=lambda r: r['step'])
ok = [r for r in rows if r['pass_both']]
gate = dict(rule='(1) valloc image locate >= 0.90; (2) 200 formal E3 text items: non-empty think >= 95% and type acc in [76.0, 86.0] (81.0 +- 5); '
                 'best = max valloc locate among passing checkpoints', checkpoints=rows, passing=[r['checkpoint'] for r in ok])
json.dump(gate, open(os.path.join(run, 'GATE.json'), 'w'), indent=1); print(json.dumps(gate, indent=1))
if not ok: sys.exit(3)
b = max(ok, key=lambda r: (r['valloc_locate_acc'], r['step']))
json.dump(dict(best=b['checkpoint'], best_path=b['path'], select_modality='image', best_locate_acc=b['valloc_locate_acc'], rule=gate['rule'],
               checkpoints=rows), open(os.path.join(run, 'BEST.json'), 'w'), indent=1)
