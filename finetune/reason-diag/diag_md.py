"""Render DIAG.md from DIAG.json (written by diag_reason.py). Usage: diag_md.py"""
import json
from pathlib import Path
OUT = Path('/path/to/gridprobe-workdir/ft-v11/reason-diag')
D = json.load(open(OUT / 'DIAG.json'))
L = []
w = L.append
INTERP = """## 4. Interpretation: which errors dominate, and what is learnable

**E3 (one step).** Text: base and R2 are the same LM and score the same (joint 74.7 vs 76.7). Start errors are 45 of 76 (base) and 48 of 70 (R2) failures and
44/45 and 47/48 of them are off-by-one coordinates (counting characters in an unruled text grid); once the start is wrong the type is right only ~44% of the time,
because the model then reasons about the wrong neighbour cells. Given a correct start, type accuracy is 88-91%; the remaining type errors are
mostly "box not seen": push->walk, box_wall->walk/push, box_box->walk (the model reads the cell next to the player, or the one beyond the box,
incorrectly). Accuracy drops with board size (joint 92 -> 71 -> 61 for n=6/8/10 base text), again pointing at grid indexing, not at the rule.
`consistent` is 100%: the end coordinate always follows from (start, type); there are no rule-application errors once the two lookups are right.
Image after the vision fix (R2): joint 87.0 (from 22.7), start 97%; left are 30 type errors, mainly box_box->push (8/60: second box not seen) and
walk->wall. R2 thinks only ~400 tokens on E3 images vs ~4.9k on text. Learnable: yes, cheaply: E3-style one-step items with generated gold
(start lookup, neighbour/beyond-cell lookup, type) are unlimited; the target skill is "read cell (r,c) and its neighbours correctly", which a
short rejection-sampled trace or a templated trace teaches. No truncation (max 15k tokens) and nothing to gain from longer budgets.

**E4 (multi-step), text.** After removing the budget artefact (Section 0) the base LM reaches ~60% strict final with 32k tokens; 3-8% still truncate.
First errors (base32k + R2 text, 481 wrong trajectories): ~46% are *false blocks* (model keeps the player in place on a legal move:
walk onto a free cell 129, push with a free cell beyond 94); ~18% wrong start (text-grid indexing); ~14% wrong direction, of which ~2/3 equal the
*next* action's direction, and 23-27% of first errors after step 0 carry the `desync_skip` flag (the model lost its place in the action string);
~12% illegal moves (through a wall / box into wall or box); ~7% truncation. Stale-box memory (a box that was pushed away earlier still blocking)
is rare as a direct cause (6 cases), but box interactions have 2-3x higher per-step hazard (push 7-10%, box_wall 10-14%) than walk/wall (3-5%),
and in ~50% of first errors at least one box had already been moved. Errors spread over the whole sequence (median at ~53% of the actions), so
accuracy falls roughly linearly with length (h=5/10/15/20: 77/72/50/43% base32k). Board size matters less (n=6 71%, n=8/10 ~55%).
Dominant fix targets: (1) exact cell lookup of the destination cell (false blocks, illegal moves, start), (2) action-index bookkeeping
(skip/desync), (3) box-push rule on the beyond cell. All three are learnable from generated multi-step data with per-step gold states.
E4 image (R2): 67.9%, more than text (shorter thinking, 3.9k tokens, 0 truncation); its first errors are wrong direction (38%, 51/72 equal the
next action => desync), false blocks (30%) and box into wall (15%, 23/29 with a box that had already been pushed): same reasoning failures.

**E0 (play).** Success is ~9-11% for text (base and R2 equal, same LM) and 10.2% for R2 image (base image 1.3%). Failure is dominated by
state tracking inside the plan, not by search: ~45% of episodes contain an illegal (blocked) move before any deadlock (blocked moves are
~20% of all executed moves; median first blocked move at step 6), ~25% deadlock with all moves legal (planning; 40% of deadlocks happen at the
very first push; 63% for base image), 7-13% are legal but incomplete, 7-16% give no answer (truncation 4-10% at 32k, or invalid).
Base image is worse: 64% of its episodes hit a blocked move first (perception), R2 image is now indistinguishable from text.
Success collapses with board size and box count (text: n=6 16-19%, n=10 1-3%; 1 box ~21%, 3 boxes ~1%). The planning part needs real search
and is the hardest to learn; the state-tracking part is the same skill as E4. Deadlock avoidance ("never push a box into a non-goal corner /
along a goal-less wall") is a learnable local rule (dead-square check) and covers most deadlock types seen (corner + wall = 67-76%).

**Rejection sampling estimate (E4-style text).** Same-LM pooled 32k samples (1,172 samples on 480 items): per-sample pass 58.1% (strict final),
49.7% (strict trajectory); per h: 76/63/50/42%. 75% of items get >=1 correct in 2 samples; ~25% got 0/2 (hard tail: long h, large n).
Median length of correct traces 9.2k tokens (p90 22.4k; by h: 6.8k/8.6k/10.8k/13.4k); mean over all samples 13.6k tokens.
Cost: the R2 E4 run produced ~10.5M output tokens (1,160 records incl. repeats; text 586 x 13.7k + image 574 x 4.3k) in ~10 GPU-h => ~1M tokens/GPU-h on
vLLM TP2 batch 256. Per correct text trace ~23k tokens sampled (final) or ~27k (trajectory-exact) => ~35-45 accepted traces per GPU-h,
~25-30 GPU-h per 1,000 accepted traces (cheaper with h<=10 items: ~75% pass, ~8-10k tokens). Accepted traces are long (median 9k tokens);
consider keeping only traces below ~16k tokens (which also teaches finishing within budget) and filtering on strict trajectory, not just final
position, because ~15% of final-correct answers have a wrong trajectory (lucky final). E3-style one-step items: ~75-77% pass with ~4.8k tokens per
correct trace.
"""
def table(head, rows):
    w('| ' + ' | '.join(head) + ' |'); w('|' + '---|' * len(head))
    for r in rows: w('| ' + ' | '.join('' if v is None else str(v) for v in r) + ' |')
    w('')

w('# SokoState reasoning-error diagnosis: Qwen3-VL-8B-Thinking base vs R2 (vision-only FT)\n')
w('Generated by `diag_reason.py` (numbers -> DIAG.json, per-item rows -> items_*.jsonl) and `diag_md.py` (this file). '
  'CPU only; formal scorer `runtime.schemas.score`, gold states simulated with the frozen `soko_engine`. Repeat 0 unless stated.\n')
w('Runs: base E3/E4/E12 = `code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-{E3,E4,E12}` (E4: max_tokens 16384, "base16k"); '
  'base E4 text rerun = `code-v11/runs/v11/v11-Qwen--Qwen3-VL-8B-Thinking-E4text-32k` (max_tokens 32768, "base32k"); '
  'base E0 = `formal-...-E0` + pieces `-E0-p1..p7` (see qvl-thinking-e0-split.json); R2 = `code-v11/runs/v12-ft/v12ft-R2-{E3,E4,E0,E12}` (E4 max_tokens 32768). '
  'All runs: vLLM 0.31, TP2, T=1.0, top_p 0.95, top_k 20.\n')

# ---------------- E4 discrepancy
e4 = D['E4']; P = e4['paired_text_ruler']; cf = e4['cap16k_counterfactual']
w('## 0. Why base E4 text_ruler is 47.3 but R2 is 57.5 (LM identical)\n')
w('**It is the generation budget, not the model.** The formal base E4 run used `max_new_tokens=16384`; the R2 run (and the v11 base rerun) used 32768.\n')
rows = []
for run in ('base16k', 'base32k', 'R2'):
    x = e4[run]['conditions']['text_ruler']
    rows.append([run, e4[run]['gen']['max_tokens'], x['strict_final'], x['strict_traj'], f"{x['truncated']} ({x['n_truncated']})", x['final_acc_non_truncated'], x['wrong_final_that_are_truncated'], x['tokens_median'], x['tokens_p90']])
table(['run (text_ruler, n=480)', 'max_tokens', 'strict_final %', 'strict_traj %', 'truncated % (n)', 'final % on non-truncated', '% of wrong that are truncated', 'median out tokens', 'p90'], rows)
a = P['base16k_vs_R2']; b = P['base32k_vs_R2']
w(f"- Paired base16k vs R2: on the {a['both_nontrunc_n']} items truncated in neither run both score **{a['a_acc_both_nontrunc']}% vs {a['b_acc_both_nontrunc']}%**. "
  f"Of the {a['a_truncated']} items base16k truncated, R2 got {a['b_correct_on_a_truncated']} right, with median {a['b_tokens_median_on_a_truncated']} output tokens ({a['b_over16k_on_a_truncated']} of them >16k).")
w(f"- Counterfactual: scoring R2 text_ruler as wrong whenever it used >16384 tokens gives {cf['R2']['acc_if_cap16k']}% (base16k: 47.3%); base32k gives {cf['base32k']['acc_if_cap16k']}%. "
  f"{cf['R2']['over16k']}% of R2 text answers need >16k tokens; for R2 image_ruler only {cf['R2_image_ruler']['over16k']}% (image unaffected).")
w(f"- Same LM, same budget: base32k {b['a_acc']}% vs R2 {b['b_acc']}% (discordant {b['a_only']} vs {b['b_only']}, McNemar p~0.25): sampling noise, as expected for an identical LM.")
w('- Consequence: `ft_quick_v12.py` compares R2 E4 against the 16k formal base. For E4 text the correct base is the v11 32k run (60.4%), so the apparent +10 point text gain is an artifact; '
  'the base E4 image_ruler number (43.1) is not affected (0.6% truncated). Other E-tasks: base E3/E12 used 16384 too but E3 truncation is 0%. '
  '(Also: ft_quick_v12 loads base E0 only from `formal-...-E0`, which holds 768/1355 saved requests; the p1..p7 pieces are missing there.)\n')

# ---------------- E3
w('## 1. E3 (one step)\n')
rows = []
for run in ('base', 'R2'):
    for c, x in D['E3'][run]['conditions'].items():
        cat = x['categories']
        rows.append([run, c, x['n'], x['joint'], x['start'], x['type'], x['end'], x['type_acc_given_start_correct'], cat.get('start_wrong', 0), cat.get('type_wrong', 0), cat.get('end_wrong', 0),
                     x['invalid'], x['truncated'], f"{x['tokens_correct_median']} / {x['tokens_wrong_median']}"])
table(['run', 'cond', 'n', 'joint', 'start', 'type', 'end', 'type acc given start ok', '#start wrong', '#type wrong (start ok)', '#end wrong only', 'invalid %', 'trunc %', 'median tokens correct / wrong'], rows)
w('Exclusive error categories: start wrong > type wrong > end wrong. `consistent` (end = start displaced by predicted type) is 100% in all four cells, so end errors are never independent errors.\n')
w('Start-error kinds (pred start vs gold): ' + '; '.join(f"{run} {c}: {x['start_error_kinds']} (type still right in {x['type_acc_when_start_wrong']}%)" for run in ('base', 'R2') for c, x in D['E3'][run]['conditions'].items()) + '\n')
for run in ('base', 'R2'):
    for c in ('text', 'image'):
        x = D['E3'][run]['conditions'][c]; types = ['walk', 'wall', 'push', 'box_wall', 'box_box']
        w(f'Confusion {run} {c} (rows gold, cols predicted):\n')
        table(['gold \\ pred'] + types + ['INVALID'], [[g] + [x['confusion'].get(g, {}).get(p, 0) for p in types + ['INVALID']] for g in types])
rows = []
for run in ('base', 'R2'):
    for c, x in D['E3'][run]['conditions'].items():
        rows.append([run, c] + [f"{v[1]} / {v[2]}" for k, v in x['by_n'].items()])
table(['run', 'cond', 'n=6 type/joint', 'n=8', 'n=10'], rows)

# ---------------- E4
w('## 2. E4 (multi-step trajectory)\n')
w('Answer schema: `{"trajectory": [[r,c] x (h+1)]}` (player positions only). For each item whose trajectory is not exactly right, the gold state (player + boxes) is simulated step by step; '
  'at the first step t where the predicted position differs, the previous position equals gold, so the gold step type (walk/wall/push/box_wall/box_box) and the model\'s displacement classify the error:\n'
  '- `false_block_walk`: gold = walk, model stayed (treated a free floor cell as blocked); sub `stale_box_at_target` = the cell had a box that was pushed away earlier.\n'
  '- `false_block_push`: gold = push, model stayed (treated a pushable box as blocked); sub `box_moved_earlier` = that box had been pushed before.\n'
  '- `moved_through_wall` / `pushed_box_into_wall` / `pushed_box_into_box`: gold blocked, model moved one cell in the action direction.\n'
  '- `wrong_dir_perpendicular` / `wrong_dir_opposite`: model moved one cell in another direction; `coordinate_off_by_one`: other off-by-one; `start_wrong`: t=0; `truncated_no_answer`: no final JSON (hit max tokens).\n'
  '- Flags: `desync_skip` = predicted position equals gold position one action later (an action was skipped); `wrong_dir_is_next_action` = the wrong direction is the next action\'s direction.\n')
rows = []
for run in ('base16k', 'base32k', 'R2'):
    for c, x in e4[run]['conditions'].items():
        rows.append([run, c, x['strict_final'], x['strict_traj'], x['truncated'], x['n_traj_wrong']])
table(['run', 'cond', 'strict_final', 'strict_traj', 'trunc %', '#traj wrong'], rows)
cats = ['false_block_walk', 'false_block_push', 'start_wrong', 'wrong_dir_perpendicular', 'wrong_dir_opposite', 'moved_through_wall', 'pushed_box_into_wall', 'pushed_box_into_box', 'coordinate_off_by_one', 'moved_two_cells', 'position_jump', 'truncated_no_answer', 'too_short_prefix_correct', 'too_long_prefix_correct', 'unparseable']
w('First-error category, % of trajectory-wrong items:\n')
cols = [(run, c) for run in ('base16k', 'base32k', 'R2') for c in e4[run]['conditions']]
table(['category'] + [f'{r} {c}' for r, c in cols], [[k] + [e4[r]['conditions'][c]['first_error_pct'].get(k, 0) for r, c in cols] for k in cats])
table(['flag / extra'] + [f'{r} {c}' for r, c in cols], [
    ['desync_skip (count)'] + [e4[r]['conditions'][c]['desync_skip'] for r, c in cols],
    ['wrong dir = next action (count)'] + [e4[r]['conditions'][c]['wrong_dir_is_next_action'] for r, c in cols],
    ['box involved / stepped first errors'] + ['%d/%d' % tuple(e4[r]['conditions'][c]['box_related_first_errors']) for r, c in cols],
    ['some box already moved before error'] + ['%d/%d' % tuple(e4[r]['conditions'][c]['first_error_with_boxes_already_moved']) for r, c in cols],
    ['first-error rel. position q25/50/75'] + [e4[r]['conditions'][c]['first_error_rel_pos_quartiles'] for r, c in cols],
    ['sub-categories'] + [json.dumps(e4[r]['conditions'][c]['first_error_sub']).replace('|', '/') for r, c in cols]])
w('Per-step hazard: first errors on a step of gold type g / steps of type g reached with an all-correct prefix (reached, failed, %):\n')
table(['gold step type'] + [f'{r} {c}' for r, c in cols], [[g] + ['%d / %d / %s' % tuple(e4[r]['conditions'][c]['hazard_by_step_type'][g]) for r, c in cols] for g in ('walk', 'wall', 'push', 'box_wall', 'box_box')])
w('Accuracy by number of actions h (strict_final / strict_traj / trunc% / median tokens):\n')
hs = ['5', '10', '15', '20']
table(['run cond'] + [f'h={h}' for h in hs], [[f'{r} {c}'] + ['%s / %s / %s / %s' % tuple(e4[r]['conditions'][c]['by_h'][h][1:]) for h in hs] for r, c in cols])
w('Accuracy by board size n (strict_final / strict_traj / trunc%):\n')
table(['run cond'] + ['n=6', 'n=8', 'n=10'], [[f'{r} {c}'] + ['%s / %s / %s' % tuple(e4[r]['conditions'][c]['by_n'][n][1:]) for n in ('6', '8', '10')] for r, c in cols])
pr = e4['pass_rate']
w('### Pass rate per sample (all repeats) and trace length\n')
rows = []
for k in ('base16k|text_ruler', 'base32k|text_ruler', 'R2|text_ruler', 'pooled_same_LM_32k|text_ruler', 'base16k|image_ruler', 'R2|image_ruler'):
    x = pr[k]
    rows.append([k.replace('|', ' '), x['samples'], x['sample_pass'], x['sample_traj_pass'], x['multi_items'], x['multi_mean_item_pass'], x['multi_any_correct'], x['multi_all_correct'], x['correct_tokens_median'], x['correct_tokens_p90'], x['all_tokens_mean']])
table(['source', 'samples', 'final pass %', 'traj pass %', 'items with >=2 samples', 'mean per-item pass %', 'items >=1 correct %', 'items all correct %', 'median tokens (correct)', 'p90 tokens (correct)', 'mean tokens (all)'], rows)
table(['h', 'samples (pooled 32k text)', 'final pass %', 'median tokens correct', 'median tokens all'], [[h] + v for h, v in pr['pooled_same_LM_32k|text_ruler|by_h'].items()])
w('Pooled = base32k + R2 text_ruler (identical LM, identical settings; R2 text inputs never reach the vision tower).\n')

# ---------------- E0
w('## 3. E0 (play episodes)\n')
rows = []
for run in ('base', 'R2'):
    for c, x in D['E0'][run]['conditions'].items():
        o = {k: v[1] for k, v in x['outcomes'].items()}
        rows.append([run, c, x['n'], x['success'], o.get('deadlock', 0), o.get('unfinished_stopped_early', 0), o.get('unfinished_cap_hit', 0), o.get('no_push', 0), o.get('no_output_truncated', 0), o.get('no_output_invalid', 0), x['blocked_move_share'], x['episodes_with_any_blocked_move']])
table(['run', 'cond', 'n', 'success %', 'deadlock %', 'unfinished (seq ended) %', 'cap hit %', 'no push %', 'no output: truncated %', 'no output: invalid %', 'blocked moves % of executed moves', 'episodes with >=1 blocked move %'], rows)
w('Root cause per episode (first event wins): a blocked move (into wall / immovable box) before any deadlock means the model\'s own state tracking diverged from the board while planning.\n')
rc = ['success', 'blocked_move_before_failure (state-tracking/rule error in plan)', 'deadlock_with_all_moves_legal (planning)', 'all_moves_legal_but_not_solved (incomplete/wrong plan)', 'no_output_truncated', 'no_output_invalid']
ecols = [(run, c) for run in ('base', 'R2') for c in D['E0'][run]['conditions']]
table(['root cause %'] + [f'{r} {c}' for r, c in ecols], [[k] + [D['E0'][r]['conditions'][c]['root_cause'].get(k, [0, 0])[1] for r, c in ecols] for k in rc])
table(['deadlocks'] + [f'{r} {c}' for r, c in ecols], [
    ['types'] + [json.dumps(D['E0'][r]['conditions'][c]['deadlock_types']) for r, c in ecols],
    ['% at the first push'] + [D['E0'][r]['conditions'][c]['deadlock_at_first_push'] for r, c in ecols],
    ['push index of deadlock'] + [json.dumps(D['E0'][r]['conditions'][c]['deadlock_push_index']) for r, c in ecols],
    ['median step / relative position'] + ['%s / %s' % (D['E0'][r]['conditions'][c]['deadlock_step_median'], D['E0'][r]['conditions'][c]['deadlock_rel_step_median']) for r, c in ecols],
    ['median first blocked move step'] + [D['E0'][r]['conditions'][c]['first_blocked_step_median'] for r, c in ecols],
    ['seq length / reference length (median)'] + [D['E0'][r]['conditions'][c]['seq_len_over_ref_median'] for r, c in ecols]])
table(['success % (deadlock %) by n'] + [f'{r} {c}' for r, c in ecols], [[f'n={n}'] + ['%s (%s)' % tuple(D['E0'][r]['conditions'][c]['success_by_n'][n][1:]) for r, c in ecols] for n in ('6', '8', '10')] +
      [[f'boxes={k}'] + [D['E0'][r]['conditions'][c]['success_by_boxes'][k][1] for r, c in ecols] for k in ('1', '2', '3')])

# ---------------- E12
w('## E12 (locate) reference, joint %\n')
conds = list(D['E12']['base'])
table(['run'] + conds, [[run] + [D['E12'][run][c]['joint'] for c in conds] for run in ('base', 'R2')])

w(INTERP)
(OUT / 'DIAG.md').write_text('\n'.join(L) + '\n')
print('wrote', OUT / 'DIAG.md')
