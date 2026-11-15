"""Reasoning-error diagnosis for Qwen3-VL-8B-Thinking (base) vs v12-ft R2 (vision-only FT, LM identical).
CPU only; reads raw run records, scores with the formal scorer (runtime.schemas.score), simulates gold Sokoban
states with the frozen engine (soko_engine) to classify E4 first errors. Writes DIAG.json (+ per-item jsonl).
Usage: diag_reason.py [TASK ...]   (default: E3 E4 E0 E12)"""
import json, glob, sys, statistics as st, collections, math
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score, parse_response, position, actions as clean_actions
from soko_engine import Level, step_type, DIRS
OUT = R / 'ft-v11/reason-diag'
F = R / 'code/runs/formal'; V = R / 'code-v11/runs'
TH = 'Qwen--Qwen3-VL-8B-Thinking'
RUNS = {
 'E3': {'base': [F / f'formal-{TH}-E3'], 'R2': [V / 'v12-ft/v12ft-R2-E3']},
 'E4': {'base16k': [F / f'formal-{TH}-E4'], 'base32k': [V / f'v11/v11-{TH}-E4text-32k'], 'R2': [V / 'v12-ft/v12ft-R2-E4']},
 'E0': {'base': [F / f'formal-{TH}-E0'] + [F / f'formal-{TH}-E0-p{i}' for i in range(1, 8)], 'R2': [V / 'v12-ft/v12ft-R2-E0']},
 'E12': {'base': [F / f'formal-{TH}-E12'], 'R2': [V / 'v12-ft/v12ft-R2-E12']},
}
BLOCKED = ('wall', 'box_wall', 'box_box')

def load(dirs):
    recs, dup = {}, 0
    for d in dirs:
        for p in glob.glob(str(d / '**/raw/*.json'), recursive=True):
            r = json.load(open(p)); k = (r['sample_id'], r.get('repeat', 0))
            dup += k in recs; recs[k] = r
    return recs, dup

def pct(a, b): return round(100 * a / b, 1) if b else None
def med(v): return round(st.median(v)) if v else None
def q(v, f):
    v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))] if v else None
def trunc(r): return bool(r.get('truncated') or r.get('finish_reason') in ('length', 'max_tokens') or r.get('response_status') == 'TRUNCATED')
def tok(r): return r.get('output_tokens') or 0
def think_chars(r): return len(r.get('thinking') or '')

def gen_info(r):
    g = r.get('actual_generation') or {}
    return dict(max_tokens=g.get('max_tokens'), tp=(g.get('engine') or {}).get('tensor_parallel_size'), model=(g.get('engine') or {}).get('model'))

# ---------------------------------------------------------------- E3
def do_e3(pub, ix, truth):
    cond = {x['sample_id']: x['condition']['name'] for x in pub}; out = {}; items = []
    for run, dirs in RUNS['E3'].items():
        recs, dup = load(dirs); groups = collections.defaultdict(list)
        for (sid, rep), r in recs.items():
            if rep != 0 or sid not in truth: continue
            s = score('E3', truth[sid], ix[sid], r); t = truth[sid]
            cat = ('invalid_truncated' if s['invalid'] and s['truncated'] else 'invalid_format' if s['invalid'] else
                   'start_wrong' if not s['start'] else 'type_wrong' if not s['type'] else 'end_wrong' if not s['end'] else 'correct')
            row = dict(run=run, sid=sid, cond=cond[sid], n=ix[sid]['n'], gold=t['type'], pred=s['pred_type'], start=s['start'], type=s['type'],
                       end=s['end'], joint=s['joint'], consistent=s['consistent'], invalid=s['invalid'], truncated=s['truncated'], cat=cat,
                       tokens=tok(r), chars=think_chars(r), action=ix[sid].get('action'))
            ps, gs = s['pred_start'], tuple(t['start'])
            if ps and ps != gs:
                dr_, dc_ = ps[0] - gs[0], ps[1] - gs[1]
                row['start_err'] = ('row_col_swap' if ps == (gs[1], gs[0]) else 'off_by_one' if abs(dr_) + abs(dc_) == 1 else
                                    'same_row_col_off' if dr_ == 0 else 'same_col_row_off' if dc_ == 0 else 'other')
                # what was the type answer when start was wrong
                row['type_ok_when_start_wrong'] = s['type']
            groups[cond[sid]].append(row); items.append(row)
        res = {}
        for c, rows in sorted(groups.items()):
            N = len(rows); conf = collections.defaultdict(collections.Counter)
            for x in rows: conf[x['gold']][x['pred']] += 1
            by_n = collections.defaultdict(list)
            for x in rows: by_n[x['n']].append(x)
            by_gold = collections.defaultdict(list)
            for x in rows: by_gold[x['gold']].append(x)
            # among start-correct valid items: type accuracy (pure rule application given correct localisation)
            sc = [x for x in rows if x['start'] and not x['invalid']]
            res[c] = dict(n=N, type=pct(sum(x['type'] for x in rows), N), start=pct(sum(x['start'] for x in rows), N), end=pct(sum(x['end'] for x in rows), N),
                          joint=pct(sum(x['joint'] for x in rows), N), consistent=pct(sum(x['consistent'] for x in rows), N),
                          invalid=pct(sum(x['invalid'] for x in rows), N), truncated=pct(sum(x['truncated'] for x in rows), N),
                          categories={k: v for k, v in collections.Counter(x['cat'] for x in rows).most_common()},
                          type_acc_given_start_correct=pct(sum(x['type'] for x in sc), len(sc)), n_start_correct=len(sc),
                          start_error_kinds=dict(collections.Counter(x['start_err'] for x in rows if 'start_err' in x).most_common()),
                          type_acc_when_start_wrong=pct(sum(x['type_ok_when_start_wrong'] for x in rows if 'start_err' in x), sum(1 for x in rows if 'start_err' in x)),
                          confusion={g: dict(conf[g]) for g in ('walk', 'wall', 'push', 'box_wall', 'box_box') if g in conf},
                          type_acc_by_gold={g: [len(v), pct(sum(x['type'] for x in v), len(v)), pct(sum(x['joint'] for x in v), len(v))] for g, v in sorted(by_gold.items())},
                          by_n={k: [len(v), pct(sum(x['type'] for x in v), len(v)), pct(sum(x['joint'] for x in v), len(v)), pct(sum(x['start'] for x in v), len(v))] for k, v in sorted(by_n.items())},
                          tokens_correct_median=med([x['tokens'] for x in rows if x['joint']]), tokens_wrong_median=med([x['tokens'] for x in rows if not x['joint']]),
                          chars_correct_median=med([x['chars'] for x in rows if x['joint']]), chars_wrong_median=med([x['chars'] for x in rows if not x['joint']]),
                          tokens_p90=q([x['tokens'] for x in rows], .9), tokens_max=max(x['tokens'] for x in rows))
        out[run] = dict(conditions=res, duplicates=dup, gen=gen_info(next(iter(recs.values()))))
    return out, items

# ---------------------------------------------------------------- E4
def gold_states(L, acts):
    p, b = L.player, L.boxes; S = [(p, b)]
    for a in acts:
        p, b, _ = L.step(p, b, a); S.append((p, b))
    return S

def e4_classify(ix, t, r):
    parsed = parse_response(r); a = parsed['answer'] or {}
    L = Level(ix['rows']); acts = ix['actions']; S = gold_states(L, acts); gold = [s[0] for s in S]
    assert [list(g) for g in gold] == [list(x) for x in t['trajectory']], 'gold mismatch'
    if parsed['error']:
        return dict(cat='truncated_no_answer' if parsed['truncated'] else 'unparseable', t=None)
    traj = a.get('trajectory')
    if not isinstance(traj, list): return dict(cat='bad_format', t=None)
    pred = [position(p) if isinstance(p, (list, tuple, str, dict)) else None for p in traj]
    B0 = set(L.boxes)
    for k in range(len(gold)):
        if k >= len(pred): return dict(cat='too_short_prefix_correct', t=k)
        p = pred[k]
        if p == gold[k]: continue
        info = dict(t=k, h=len(acts), frac=k / len(acts))
        if p is None: return dict(info, cat='bad_coordinate')
        if p == (gold[k][1], gold[k][0]) and gold[k][0] != gold[k][1]: info['row_col_swap'] = True
        if k == 0: return dict(info, cat='start_wrong', dist=abs(p[0] - gold[0][0]) + abs(p[1] - gold[0][1]))
        pl, bx = S[k - 1]; act = acts[k - 1]; g = step_type(L, pl, bx, act); dr, dc = DIRS[act]
        d = (p[0] - pl[0], p[1] - pl[1]); tgt = (pl[0] + dr, pl[1] + dc); bey = (tgt[0] + dr, tgt[1] + dc)
        moved = set(bx) - B0; vacated = B0 - set(bx)
        info.update(gold_type=g, boxes_moved_before=bool(moved), prior_pushes=sum(1 for j in range(k - 1) if step_type(L, *S[j], acts[j]) == 'push'))
        # desync flags: model skipped one action / repeated one position
        if k + 1 < len(gold) and p == gold[k + 1] and gold[k + 1] != gold[k]: info['desync_skip'] = True
        if d == (0, 0):
            if g == 'walk':
                sub = 'stale_box_at_target' if tgt in vacated else 'goal_cell' if tgt in L.goals else 'plain_floor'
                return dict(info, cat='false_block_walk', sub=sub)
            if g == 'push':
                sub = 'stale_box_beyond' if bey in vacated else 'goal_beyond' if bey in L.goals else 'floor_beyond'
                return dict(info, cat='false_block_push', sub=sub, box_moved_earlier=tgt in moved)
        if d == (dr, dc):
            if g == 'wall': return dict(info, cat='moved_through_wall')
            if g == 'box_wall': return dict(info, cat='pushed_box_into_wall', box_moved_earlier=tgt in moved)
            if g == 'box_box': return dict(info, cat='pushed_box_into_box', box_moved_earlier=tgt in moved or bey in moved)
        md = abs(p[0] - gold[k][0]) + abs(p[1] - gold[k][1]); info['dist'] = md
        if abs(d[0]) + abs(d[1]) == 1:
            if k < len(acts) and d == DIRS[acts[k]]: info['dir_is_next_action'] = True
            if k >= 2 and d == DIRS[acts[k - 2]]: info['dir_is_prev_action'] = True
            if d == (-dr, -dc): return dict(info, cat='wrong_dir_opposite')
            return dict(info, cat='wrong_dir_perpendicular')
        if d == (2 * dr, 2 * dc): return dict(info, cat='moved_two_cells')
        if md == 1: return dict(info, cat='coordinate_off_by_one')
        return dict(info, cat='position_jump')
    if len(pred) > len(gold): return dict(cat='too_long_prefix_correct', t=len(gold))
    return dict(cat='correct_but_invalid_format', t=None)

def do_e4(pub, ix, truth):
    cond = {x['sample_id']: x['condition']['name'] for x in pub}; out = {}; items = []; passrate_samples = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, dirs in RUNS['E4'].items():
        recs, dup = load(dirs); groups = collections.defaultdict(list)
        for (sid, rep), r in recs.items():
            if sid not in truth: continue
            s = score('E4', truth[sid], ix[sid], r)
            passrate_samples[(run, cond[sid])][sid].append(dict(ok=s['strict_final_exact'], traj=s['strict_trajectory_exact'], tokens=tok(r), trunc=s['truncated'], rep=rep))
            if rep != 0: continue
            row = dict(run=run, sid=sid, cond=cond[sid], h=ix[sid]['h'], n=ix[sid]['n'], k=ix[sid].get('k'), n_push=ix[sid].get('n_push'), n_blocked=ix[sid].get('n_blocked'),
                       final=s['strict_final_exact'], traj=s['strict_trajectory_exact'], invalid=s['invalid'], truncated=s['truncated'],
                       fmt=s.get('format_error'), tokens=tok(r), chars=think_chars(r), finish=r.get('finish_reason'))
            if not row['traj']: row['err'] = e4_classify(ix[sid], truth[sid], r)
            # step-type exposure for hazard: steps reached with all previous positions correct
            L = Level(ix[sid]['rows']); S = gold_states(L, ix[sid]['actions'])
            ft = row['err'].get('t') if not row['traj'] else None
            if not row['traj'] and row['err']['cat'] in ('truncated_no_answer', 'unparseable', 'bad_format', 'correct_but_invalid_format'): ft = -1
            reached = collections.Counter(); failed = None
            if ft != -1:
                for j, act in enumerate(ix[sid]['actions'], 1):
                    if ft is not None and j > ft: break
                    gt = step_type(L, *S[j - 1], act); reached[gt] += 1
                    if ft == j: failed = gt
            row['reached'] = dict(reached); row['failed_type'] = failed
            groups[cond[sid]].append(row); items.append(row)
        res = {}
        for c, rows in sorted(groups.items()):
            N = len(rows); wrong = [x for x in rows if not x['traj']]
            cats = collections.Counter(x['err']['cat'] for x in wrong)
            fwrong = [x for x in rows if not x['final']]
            hz_reached = collections.Counter(); hz_fail = collections.Counter()
            for x in rows:
                hz_reached.update(x['reached'])
                if x['failed_type']: hz_fail[x['failed_type']] += 1
            sub = collections.defaultdict(collections.Counter)
            for x in wrong:
                e = x['err']
                if 'sub' in e: sub[e['cat']][e['sub']] += 1
                if e.get('box_moved_earlier'): sub[e['cat']]['box_moved_earlier'] += 1
            stepped = [x for x in wrong if x['err'].get('gold_type')]
            box_rel = sum(1 for x in stepped if x['err']['gold_type'] != 'walk' and x['err']['gold_type'] != 'wall' or x['err'].get('sub') == 'stale_box_at_target')
            by_h = collections.defaultdict(list); by_n = collections.defaultdict(list)
            for x in rows: by_h[x['h']].append(x); by_n[x['n']].append(x)
            fe_frac = [x['err']['frac'] for x in stepped]
            res[c] = dict(n=N, strict_final=pct(sum(x['final'] for x in rows), N), strict_traj=pct(sum(x['traj'] for x in rows), N),
                          final_correct_traj_wrong=sum(1 for x in rows if x['final'] and not x['traj']),
                          truncated=pct(sum(x['truncated'] for x in rows), N), n_truncated=sum(x['truncated'] for x in rows),
                          final_acc_non_truncated=pct(sum(x['final'] for x in rows if not x['truncated']), sum(1 for x in rows if not x['truncated'])),
                          wrong_final_that_are_truncated=pct(sum(1 for x in fwrong if x['truncated']), len(fwrong)),
                          tokens_median=med([x['tokens'] for x in rows]), tokens_p90=q([x['tokens'] for x in rows], .9), tokens_max=max(x['tokens'] for x in rows),
                          tokens_correct_median=med([x['tokens'] for x in rows if x['final']]), tokens_wrong_median=med([x['tokens'] for x in rows if not x['final']]),
                          tokens_wrong_nontrunc_median=med([x['tokens'] for x in rows if not x['final'] and not x['truncated']]),
                          chars_correct_median=med([x['chars'] for x in rows if x['final']]),
                          n_traj_wrong=len(wrong), first_error=dict(cats.most_common()), first_error_pct={k: pct(v, len(wrong)) for k, v in cats.most_common()},
                          first_error_sub={k: dict(v) for k, v in sub.items()},
                          box_related_first_errors=[box_rel, len(stepped)],
                          first_error_with_boxes_already_moved=[sum(1 for x in stepped if x['err'].get('boxes_moved_before')), len(stepped)],
                          desync_skip=sum(1 for x in stepped if x['err'].get('desync_skip')),
                          wrong_dir_is_next_action=sum(1 for x in stepped if x['err'].get('dir_is_next_action')),
                          wrong_dir_is_prev_action=sum(1 for x in stepped if x['err'].get('dir_is_prev_action')), row_col_swap=sum(1 for x in wrong if x['err'].get('row_col_swap')),
                          first_error_rel_pos_quartiles=[round(q(fe_frac, f), 2) for f in (.25, .5, .75)] if fe_frac else None,
                          first_error_gold_type=dict(collections.Counter(x['err']['gold_type'] for x in stepped)),
                          hazard_by_step_type={g: [hz_reached[g], hz_fail[g], pct(hz_fail[g], hz_reached[g])] for g in ('walk', 'wall', 'push', 'box_wall', 'box_box')},
                          by_h={k: [len(v), pct(sum(x['final'] for x in v), len(v)), pct(sum(x['traj'] for x in v), len(v)), pct(sum(x['truncated'] for x in v), len(v)), med([x['tokens'] for x in v])] for k, v in sorted(by_h.items())},
                          by_n={k: [len(v), pct(sum(x['final'] for x in v), len(v)), pct(sum(x['traj'] for x in v), len(v)), pct(sum(x['truncated'] for x in v), len(v))] for k, v in sorted(by_n.items())},
                          finish_reason=dict(collections.Counter(x['finish'] for x in rows)))
        out[run] = dict(conditions=res, duplicates=dup, gen=gen_info(next(iter(recs.values()))))
    # pass rates (per item, all repeats); same-LM pooling for text: base32k + R2 text_ruler
    pr = {}
    def summarize(d):
        items_ = list(d.values()); multi = [v for v in items_ if len(v) >= 2]
        allv = [s for v in items_ for s in v]
        return dict(items=len(items_), samples=len(allv), sample_pass=pct(sum(s['ok'] for s in allv), len(allv)),
                    sample_traj_pass=pct(sum(s['traj'] for s in allv), len(allv)),
                    multi_items=len(multi), multi_mean_item_pass=pct(sum(sum(s['ok'] for s in v) / len(v) for v in multi), len(multi)),
                    multi_any_correct=pct(sum(any(s['ok'] for s in v) for v in multi), len(multi)),
                    multi_all_correct=pct(sum(all(s['ok'] for s in v) for v in multi), len(multi)),
                    multi_item_pass_hist=dict(collections.Counter(f"{sum(s['ok'] for s in v)}/{len(v)}" for v in multi)),
                    correct_tokens_median=med([s['tokens'] for s in allv if s['ok']]), correct_tokens_p90=q([s['tokens'] for s in allv if s['ok']], .9),
                    all_tokens_median=med([s['tokens'] for s in allv]), all_tokens_mean=round(sum(s['tokens'] for s in allv) / len(allv)))
    for key, d in passrate_samples.items(): pr['%s|%s' % key] = summarize(d)
    pooled = collections.defaultdict(list)
    for run in ('base32k', 'R2'):
        for sid, v in passrate_samples[(run, 'text_ruler')].items(): pooled[sid] += v
    pr['pooled_same_LM_32k|text_ruler'] = summarize(pooled)
    # pass rate by h (pooled 32k text)
    byh = collections.defaultdict(list)
    for sid, v in pooled.items(): byh[ix[sid]['h']] += v
    pr['pooled_same_LM_32k|text_ruler|by_h'] = {h: [len(v), pct(sum(s['ok'] for s in v), len(v)), med([s['tokens'] for s in v if s['ok']]), med([s['tokens'] for s in v])] for h, v in sorted(byh.items())}
    out['pass_rate'] = pr
    # paired comparison base16k vs base32k vs R2 on text_ruler (repeat 0)
    rows0 = {(x['run'], x['sid']): x for x in items if x['cond'] == 'text_ruler'}
    sids = sorted({x['sid'] for x in items if x['cond'] == 'text_ruler'})
    def pair(a, b):
        both = [s for s in sids if (a, s) in rows0 and (b, s) in rows0]
        c = collections.Counter((rows0[(a, s)]['final'], rows0[(b, s)]['final']) for s in both)
        nt = [s for s in both if not rows0[(a, s)]['truncated'] and not rows0[(b, s)]['truncated']]
        # items where run a truncated: what did run b do
        at = [s for s in both if rows0[(a, s)]['truncated']]
        return dict(n=len(both), a_acc=pct(sum(rows0[(a, s)]['final'] for s in both), len(both)), b_acc=pct(sum(rows0[(b, s)]['final'] for s in both), len(both)),
                    a_only=c[(1, 0)], b_only=c[(0, 1)], both=c[(1, 1)], neither=c[(0, 0)],
                    both_nontrunc_n=len(nt), a_acc_both_nontrunc=pct(sum(rows0[(a, s)]['final'] for s in nt), len(nt)), b_acc_both_nontrunc=pct(sum(rows0[(b, s)]['final'] for s in nt), len(nt)),
                    a_truncated=len(at), b_correct_on_a_truncated=sum(rows0[(b, s)]['final'] for s in at), b_tokens_median_on_a_truncated=med([rows0[(b, s)]['tokens'] for s in at]),
                    b_over16k_on_a_truncated=sum(1 for s in at if rows0[(b, s)]['tokens'] > 16384))
    out['paired_text_ruler'] = {'base16k_vs_R2': pair('base16k', 'R2'), 'base16k_vs_base32k': pair('base16k', 'base32k'), 'base32k_vs_R2': pair('base32k', 'R2')}
    # counterfactual: R2/base32k scored as if capped at 16384 output tokens
    cf = {}
    for run in ('base32k', 'R2'):
        v = [x for x in items if x['run'] == run and x['cond'] == 'text_ruler']
        cf[run] = dict(n=len(v), acc=pct(sum(x['final'] for x in v), len(v)), acc_if_cap16k=pct(sum(x['final'] and x['tokens'] <= 16384 for x in v), len(v)),
                       over16k=pct(sum(x['tokens'] > 16384 for x in v), len(v)))
    v = [x for x in items if x['run'] == 'R2' and x['cond'] == 'image_ruler']
    cf['R2_image_ruler'] = dict(n=len(v), acc=pct(sum(x['final'] for x in v), len(v)), acc_if_cap16k=pct(sum(x['final'] and x['tokens'] <= 16384 for x in v), len(v)), over16k=pct(sum(x['tokens'] > 16384 for x in v), len(v)))
    out['cap16k_counterfactual'] = cf
    return out, items

# ---------------------------------------------------------------- E0
def do_e0(pub, ix, truth):
    cond = {x['sample_id']: x['condition']['name'] for x in pub}; out = {}; items = []
    for run, dirs in RUNS['E0'].items():
        recs, dup = load(dirs); groups = collections.defaultdict(list)
        for (sid, rep), r in recs.items():
            if rep != 0 or sid not in truth or cond[sid] not in ('text', 'img_warehouse_line'): continue
            s = score('E0', truth[sid], ix[sid], r); x = ix[sid]; L = Level(x['rows']); cap = x.get('cap')
            parsed = parse_response(r); seq = clean_actions((parsed['answer'] or {}).get('actions'))
            blocked = 0; kinds = collections.Counter(); p, b = L.player, L.boxes
            first_blocked = None
            for j, a in enumerate((seq or '')[:s['used']], 1):
                kt = step_type(L, p, b, a); kinds[kt] += 1; p, b, _ = L.step(p, b, a)
                if kt in BLOCKED and first_blocked is None: first_blocked = j
            outcome = s['outcome']
            if outcome == 'no_output': outcome = 'no_output_truncated' if s['truncated'] else 'no_output_invalid'
            if outcome == 'unfinished': outcome = 'unfinished_cap_hit' if seq and len(seq) >= cap else 'unfinished_stopped_early'
            if s['success']: root = 'success'
            elif outcome.startswith('no_output'): root = outcome
            elif first_blocked is not None and (s['dead_at'] is None or first_blocked < s['dead_at']): root = 'blocked_move_before_failure (state-tracking/rule error in plan)'
            elif s['dead_at'] is not None: root = 'deadlock_with_all_moves_legal (planning)'
            else: root = 'all_moves_legal_but_not_solved (incomplete/wrong plan)'
            row = dict(root=root, first_blocked=first_blocked, run=run, sid=sid, cond=cond[sid], n=x['n'], k=x.get('k'), p_star=x.get('p_star'), ref_len=len(x.get('reference') or ''), cap=cap,
                       outcome=outcome, success=s['success'], dead_at=s['dead_at'], dead_type=s['dead_type'], n_pushes=s['n_pushes'], used=s['used'],
                       seq_len=len(seq) if seq else 0, kinds=dict(kinds), truncated=s['truncated'], tokens=tok(r), chars=think_chars(r))
            groups[cond[sid]].append(row); items.append(row)
        res = {}
        for c, rows in sorted(groups.items()):
            N = len(rows); acted = [x for x in rows if x['used']]
            tot = collections.Counter()
            for x in acted: tot.update(x['kinds'])
            T = sum(tot.values()); dl = [x for x in rows if x['dead_at'] is not None]
            by_n = collections.defaultdict(list); by_k = collections.defaultdict(list)
            for x in rows: by_n[x['n']].append(x); by_k[x['k']].append(x)
            res[c] = dict(root_cause={k: [v, pct(v, N)] for k, v in collections.Counter(x['root'] for x in rows).most_common()},
                          first_blocked_step_median=med([x['first_blocked'] for x in rows if x['first_blocked']]),
                          n=N, success=pct(sum(x['success'] for x in rows), N), outcomes={k: [v, pct(v, N)] for k, v in collections.Counter(x['outcome'] for x in rows).most_common()},
                          truncated=pct(sum(x['truncated'] for x in rows), N),
                          move_kinds_share={k: pct(v, T) for k, v in tot.most_common()}, blocked_move_share=pct(sum(tot[k] for k in BLOCKED), T),
                          episodes_with_any_blocked_move=pct(sum(1 for x in acted if any(x['kinds'].get(k) for k in BLOCKED)), len(acted)),
                          deadlock_types=dict(collections.Counter(x['dead_type'] for x in dl)),
                          deadlock_push_index=dict(sorted(collections.Counter(x['n_pushes'] for x in dl).items())),
                          deadlock_at_first_push=pct(sum(1 for x in dl if x['n_pushes'] == 1), len(dl)),
                          deadlock_step_median=med([x['dead_at'] for x in dl]), deadlock_rel_step_median=round(st.median([x['dead_at'] / x['seq_len'] for x in dl if x['seq_len']]), 2) if dl else None,
                          seq_len_over_ref_median=round(st.median([x['seq_len'] / x['ref_len'] for x in rows if x['seq_len'] and x['ref_len']]), 2),
                          success_by_n={k: [len(v), pct(sum(x['success'] for x in v), len(v)), pct(sum(x['dead_at'] is not None for x in v), len(v))] for k, v in sorted(by_n.items())},
                          success_by_boxes={k: [len(v), pct(sum(x['success'] for x in v), len(v))] for k, v in sorted(by_k.items())},
                          tokens_success_median=med([x['tokens'] for x in rows if x['success']]), tokens_fail_median=med([x['tokens'] for x in rows if not x['success']]))
        out[run] = dict(conditions=res, duplicates=dup, gen=gen_info(next(iter(recs.values()))))
    return out, items

def do_e12(pub, ix, truth):
    cond = {x['sample_id']: x['condition']['name'] for x in pub}; out = {}
    for run, dirs in RUNS['E12'].items():
        recs, _ = load(dirs); g = collections.defaultdict(list)
        for (sid, rep), r in recs.items():
            if rep != 0 or sid not in truth: continue
            s = score('E12', truth[sid], ix[sid], r); g[cond[sid]].append(s)
        out[run] = {c: dict(n=len(v), joint=pct(sum(s['joint'] for s in v), len(v)), position=pct(sum(s['position'] for s in v), len(v)), object=pct(sum(s['object'] for s in v), len(v))) for c, v in sorted(g.items())}
    return out, []

if __name__ == '__main__':
    tasks = sys.argv[1:] or ['E3', 'E4', 'E0', 'E12']
    for task in tasks:
        pub, ix, truth = load_task(task)
        res, items = {'E3': do_e3, 'E4': do_e4, 'E0': do_e0, 'E12': do_e12}[task](pub, ix, truth)
        json.dump(res, open(OUT / f'part_{task}.json', 'w'), indent=1, default=str)
        with open(OUT / f'items_{task}.jsonl', 'w') as f:
            for x in items: f.write(json.dumps(x, default=str) + '\n')
        print(task, 'done', flush=True)
    parts = {t: json.load(open(OUT / f'part_{t}.json')) for t in ('E3', 'E4', 'E0', 'E12') if (OUT / f'part_{t}.json').exists()}
    json.dump(parts, open(OUT / 'DIAG.json', 'w'), indent=1)
    print('ALL DONE', flush=True)
