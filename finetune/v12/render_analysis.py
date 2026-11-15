"""Render ft-v11/v12/ANALYSIS-R1-E3.json -> ANALYSIS-R1-E3.md (E3 always, E4 if present)."""
import json, sys
J = sys.argv[1]; d = json.load(open(J)); L = []
L += ['# R1 vs base Qwen3-VL-8B-Thinking on IMAGE items (v0.12 analysis, no GPU)', '',
      f"Scorer: {d['scorer']}. Runs: " + '; '.join(f"{t} {m} `{p}`" for t, v in d['runs'].items() for m, p in v.items()) + '.',
      'Script: `ft-v11/v12/analysis_r1_v12.py`; data: `' + J.split('/')[-1] + '`. Thinking length = characters of the thinking segment.', '']
if 'E3' in d:
    e = d['E3']; b, r = e['base'], e['R1']
    L += ['## E3 image (300 items)', '', '| | base | R1 |', '|---|---|---|']
    for k, lab in [('n', 'n'), ('start_acc', 'start acc %'), ('type_acc', 'type acc %'), ('joint_acc', 'joint %'), ('median_thinking_chars', 'median thinking chars')]:
        L.append(f'| {lab} | {b[k]} | {r[k]} |')
    for k, lab in [('type_acc_given_start_correct', 'type acc given start CORRECT'), ('type_acc_given_start_wrong', 'type acc given start WRONG')]:
        L.append(f"| {lab} | {b[k]['type_acc']} (n={b[k]['n']}) | {r[k]['type_acc']} (n={r[k]['n']}) |")
    L += ['', f"Paired (same {e['paired_items']} items) type correct transitions: {e['paired_type_transitions']}; start: {e['paired_start_transitions']}.", '',
          '### Type accuracy by thinking length (fixed bins, chars)', '', '| bin | base n | base type % | base start % | R1 n | R1 type % | R1 start % |', '|---|---|---|---|---|---|---|']
    for bn in d['bins_chars']:
        x, y = b['by_thinking_chars'].get(bn, {}), r['by_thinking_chars'].get(bn, {})
        if x or y: L.append(f"| {bn} | {x.get('n', 0)} | {x.get('type_acc', '-')} | {x.get('start_acc', '-')} | {y.get('n', 0)} | {y.get('type_acc', '-')} | {y.get('start_acc', '-')} |")
    L += ['', '### Within-model thinking-length quartiles', '', '| quartile | base chars | base type % | base start % | R1 chars | R1 type % | R1 start % |', '|---|---|---|---|---|---|---|']
    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
        x, y = b['by_thinking_quartile_within_model'][q], r['by_thinking_quartile_within_model'][q]
        L.append(f"| {q} | {x['chars'][0]}-{x['chars'][1]} | {x['type_acc']} | {x['start_acc']} | {y['chars'][0]}-{y['chars'][1]} | {y['type_acc']} | {y['start_acc']} |")
    L += ['', '### By gold move type', '', '| gold type | base type % | base start % | R1 type % | R1 start % | R1 predicted (counts) |', '|---|---|---|---|---|---|']
    for g in b['by_gold_type']:
        L.append(f"| {g} | {b['by_gold_type'][g]['type_acc']} | {b['by_gold_type'][g]['start_acc']} | {r['by_gold_type'][g]['type_acc']} | {r['by_gold_type'][g]['start_acc']} | {r['confusion_gold_to_pred'][g]} |")
    L += ['', '**Reading.** ' + d.get('notes', {}).get('E3', ''), '']
if 'E4' in d:
    e = d['E4']; b, r = e['base'], e['R1']
    L += [f"## E4 image ({b['n']} base / {r['n']} R1 items)", '', '| | base | R1 |', '|---|---|---|']
    for k, lab in [('n', 'n'), ('first_step_error_rate', 'first-step error %'), ('start_acc', 'step-0 (start) acc %'), ('strict_final', 'strict final %'),
                   ('strict_trajectory', 'strict trajectory %'), ('invalid', 'invalid'), ('median_thinking_chars', 'median thinking chars')]:
        L.append(f'| {lab} | {b[k]} | {r[k]} |')
    L += ['', f"First-error-step histogram: base {b['first_error_step_hist']}; R1 {r['first_error_step_hist']}.",
          f"Paired strict-final transitions ({e['paired_items']} items): {e['paired_strict_final_exact_transitions']}.", '',
          '### By thinking length (fixed bins, chars)', '', '| bin | base n | base first-step err % | base final % | R1 n | R1 first-step err % | R1 final % |', '|---|---|---|---|---|---|---|']
    for bn in d['bins_chars']:
        x, y = b['by_thinking_chars'].get(bn, {}), r['by_thinking_chars'].get(bn, {})
        if x or y: L.append(f"| {bn} | {x.get('n', 0)} | {x.get('first_step_error_rate', '-')} | {x.get('strict_final', '-')} | {y.get('n', 0)} | {y.get('first_step_error_rate', '-')} | {y.get('strict_final', '-')} |")
    L += ['', '### Within-model quartiles', '', '| quartile | base chars | base first-step err % | base final % | R1 chars | R1 first-step err % | R1 final % |', '|---|---|---|---|---|---|---|']
    for q in ('Q1', 'Q2', 'Q3', 'Q4'):
        x, y = b['by_thinking_quartile_within_model'][q], r['by_thinking_quartile_within_model'][q]
        L.append(f"| {q} | {x['chars'][0]}-{x['chars'][1]} | {x['first_step_error_rate']} | {x['strict_final']} | {y['chars'][0]}-{y['chars'][1]} | {y['first_step_error_rate']} | {y['strict_final']} |")
    L += ['', '**Reading.** ' + d.get('notes', {}).get('E4', ''), '']
else:
    L += ['## E4 image', '', 'Pending: R1-E4 (job 33-R1-E4) not complete when this was written.', '']
open(J[:-5] + '.md', 'w').write('\n'.join(L)); print('wrote', J[:-5] + '.md')
