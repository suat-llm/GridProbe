"""E4 v0.6 model-eye diagnostics, separate from strict trajectory metrics.

No model calls or file writes. ``score_e4_manual`` consumes decoded coordinates;
``aggregate_e4_manual`` consumes metadata rows containing its ``e4_manual`` result.
Rates here count *every* rule-inconsistent transition, even after an earlier
error. They are neither first-error conditional hazards nor deviation slopes.
"""
import math
from collections import defaultdict

from . import common  # Makes the bundled, frozen engine importable.
from .statistics import cluster_ci
from soko_engine import DIRS, STEP_TYPES, Level, step_type

VERSION = 'v06-e4-model-eye-2'


def score_e4_manual(rows, actions, trajectory, *, parse_error=None):
    """Replay the original E4 scorer's model-eye state, after explicit diagnostic format gates.

    The starting coordinate is reported independently of later format errors.
    In-bounds wall predictions are replayed literally for the HTML example and
    flagged, while strict_valid remains false. Out-of-bounds/noninteger/malformed
    paths have no diagnostic replay. No prefix, padding, rounding, clipping, or
    replacement path is constructed.
    The original scorer's box convention is preserved: an incorrect reported
    position in a box moves that box along the action only if its destination is
    free. This diagnostic convention does not repair the reported coordinate.
    """
    from .schemas import position, trajectory_error
    if not isinstance(actions, (str, list, tuple)) or any(a not in DIRS for a in actions):
        raise ValueError('INVALID_REFERENCE_ACTIONS')
    level = rows if isinstance(rows, Level) else Level(rows)
    h = len(actions)
    length_ok = isinstance(trajectory, list) and len(trajectory) == h + 1
    start = position(trajectory[0]) if isinstance(trajectory, list) and trajectory else None
    start_ok = parse_error is None and start == level.player
    error = parse_error or trajectory_error(trajectory, h, level.n, level.m, level.walls)
    diagnostic_error = parse_error or trajectory_error(trajectory, h, level.n, level.m, ())
    result = dict(score_version=VERSION, h=h, start_ok=bool(start_ok), length_ok=length_ok,
                  format_error=error, strict_valid=error is None, diagnostic_valid=diagnostic_error is None,
                  diagnostic_error=diagnostic_error, tracking_eligible=bool(start_ok and diagnostic_error is None), steps=[],
                  final_exact=0, diagnostic_final_exact=0)
    if not result['tracking_eligible']:
        return result
    traj = [tuple(p) for p in trajectory]
    true_player, true_boxes, model_boxes = level.player, level.boxes, level.boxes
    for t, action in enumerate(actions, 1):
        true_type = step_type(level, true_player, true_boxes, action)
        true_player, true_boxes, _ = level.step(true_player, true_boxes, action)
        previous, current = traj[t - 1], traj[t]
        model_type = step_type(level, previous, model_boxes, action)
        expected, expected_boxes, _ = level.step(previous, model_boxes, action)
        new_error = int(current != expected)
        if not new_error:
            model_boxes = expected_boxes
        elif current in model_boxes:
            dr, dc = DIRS[action]
            destination = current[0] + dr, current[1] + dc
            if level.free(destination, model_boxes):
                model_boxes = tuple(destination if box == current else box for box in model_boxes)
        result['steps'].append(dict(t=t, action=action, pos_model=list(current), pos_true=list(true_player),
                                    expected_pos_model=list(expected), model_boxes_after=[list(b) for b in model_boxes],
                                    deviation=abs(current[0] - true_player[0]) + abs(current[1] - true_player[1]),
                                    new_error=new_error, type_model=model_type, type_true=true_type,
                                    wall_prediction=current in level.walls))
    result['diagnostic_final_exact'] = int(traj[-1] == true_player)
    result['final_exact'] = int(result['strict_valid'] and traj[-1] == true_player)
    return result


def score_e4_observed_prefix(rows, actions, trajectory, *, parse_error=None):
    """Source E4/score.py e4_score, step by step; the main HTML E4 tables use this.

    Each coordinate is decoded on its own with the source as_pos rules (no bounds
    or wall check). Step t is missing only when coordinate t or t-1 is absent or
    undecodable; every other step of the same answer is still replayed, and the
    model-eye boxes carry over unchanged across missing steps, as in the source.
    Start-incorrect items keep their start score but all their steps are missing
    (START_INCORRECT), so they never enter tracking. Strict exact-length replay
    stays in score_e4_manual.
    """
    from .schemas import position, trajectory_error
    if not isinstance(actions, (str, list, tuple)) or any(a not in DIRS for a in actions):
        raise ValueError('INVALID_REFERENCE_ACTIONS')
    level = rows if isinstance(rows, Level) else Level(rows)
    h = len(actions)
    traj = [position(p) for p in trajectory] if parse_error is None and isinstance(trajectory, list) else []
    start_ok = bool(traj) and traj[0] == level.player
    format_error = parse_error or trajectory_error(trajectory, h, level.n, level.m, level.walls)
    diagnostic_error = parse_error or ('NOT_ARRAY' if not isinstance(trajectory, list) else
                                       'UNPARSEABLE_COORDINATE' if any(p is None for p in traj[:h + 1]) else None)
    steps = []
    true_player, true_boxes, model_boxes = level.player, level.boxes, level.boxes
    for t, action in enumerate(actions, 1):
        true_type = step_type(level, true_player, true_boxes, action)
        true_player, true_boxes, _ = level.step(true_player, true_boxes, action)
        if not start_ok or t >= len(traj) or traj[t] is None or traj[t - 1] is None:
            reason = ((parse_error or 'START_INCORRECT') if not start_ok else 'MISSING_COORDINATE' if t >= len(traj)
                      else 'UNPARSEABLE_COORDINATE' if traj[t] is None else 'PREVIOUS_COORDINATE_UNAVAILABLE')
            steps.append(dict(t=t, action=action, missing=True, missing_reason=reason))
            continue
        previous, current = traj[t - 1], traj[t]
        model_type = step_type(level, previous, model_boxes, action)
        expected, expected_boxes, _ = level.step(previous, model_boxes, action)
        new_error = int(current != expected)
        if not new_error:
            model_boxes = expected_boxes
        elif current in model_boxes:
            dr, dc = DIRS[action]
            destination = current[0] + dr, current[1] + dc
            if level.free(destination, model_boxes):
                model_boxes = tuple(destination if box == current else box for box in model_boxes)
        steps.append(dict(t=t, action=action, pos_model=list(current), pos_true=list(true_player),
                          expected_pos_model=list(expected), model_boxes_after=[list(b) for b in model_boxes],
                          deviation=abs(current[0] - true_player[0]) + abs(current[1] - true_player[1]),
                          new_error=new_error, type_model=model_type, type_true=true_type,
                          wall_prediction=current in level.walls, missing=False))
    n_tracked = sum(not s['missing'] for s in steps)
    endpoint_observed = bool(steps) and not steps[-1]['missing']
    final = int(endpoint_observed and steps[-1]['deviation'] == 0)
    return dict(score_version=VERSION, h=h, start_ok=start_ok,
                length_ok=isinstance(trajectory, list) and len(trajectory) == h + 1,
                format_error=format_error, strict_valid=format_error is None,
                diagnostic_policy='source e4_score: per-coordinate as_pos; a step is missing only when its own or the previous coordinate is missing or undecodable',
                diagnostic_error=diagnostic_error, diagnostic_valid=diagnostic_error is None,
                tracking_eligible=start_ok, steps=steps, n_tracked=n_tracked, n_missing=h - n_tracked,
                extra_coordinates=max(0, len(trajectory) - h - 1) if isinstance(trajectory, list) else 0,
                endpoint_observed=endpoint_observed, diagnostic_final_exact=final,
                final_exact=int(format_error is None and final))


def _cluster_key(row):
    return row.get('board_id') or row['wall_family_id']


def _cluster_basis(rows):
    return 'board_id' if all(r.get('board_id') for r in rows) else 'board_id with wall_family_id fallback'


def regression(steps, outcome, *, logistic=False):
    """Fit outcome ~ t + h, with board clustered sandwich uncertainty.

    board_id is primary; wall_family_id is a fallback only if board_id is absent.
    A constant h is absorbed by the intercept. Singular or separated logistic
    designs explicitly return null estimates. Intervals use a normal 1.96
    approximation and require at least two board clusters.
    """
    import numpy as np
    result = dict(outcome=outcome, formula=f'{outcome} ~ t + h', method='logistic' if logistic else 'OLS',
                  uncertainty='board cluster-robust sandwich; normal 95% approximation',
                  cluster_basis=_cluster_basis(steps),
                  rows=len(steps), clusters=len({_cluster_key(s) for s in steps}),
                  coef_t=None, ci_low=None, ci_high=None, se_t=None, status='NO_DATA')
    if not steps:
        return result
    ys = [s[outcome] for s in steps]
    if logistic and len(set(ys)) < 2:
        return dict(result, status='CONSTANT_OUTCOME')
    varying_h = len({s['h'] for s in steps}) > 1
    result['length_adjustment'] = 'h covariate' if varying_h else 'h constant; absorbed by intercept'
    X = np.array([[1., s['t'], *([s['h']] if varying_h else [])] for s in steps], dtype=float)
    y = np.array(ys, dtype=float)
    n, p = X.shape
    if n <= p or np.linalg.matrix_rank(X) < p:
        return dict(result, status='INSUFFICIENT_OR_SINGULAR_DESIGN')
    if logistic:
        beta = np.zeros(p)
        converged = False
        for _ in range(100):
            eta = X @ beta
            probability = 1 / (1 + np.exp(-np.clip(eta, -700, 700)))
            weight = probability * (1 - probability)
            information = X.T @ (X * weight[:, None])
            if np.linalg.matrix_rank(information) < p or np.linalg.cond(information) > 1e12:
                break
            delta = np.linalg.solve(information, X.T @ (y - probability))
            beta += delta
            if np.max(np.abs(X @ beta)) > 40:
                break
            if np.max(np.abs(delta)) < 1e-8:
                converged = True
                break
        if not converged:
            return dict(result, status='SEPARATED_OR_NONCONVERGENT')
        probability = 1 / (1 + np.exp(-(X @ beta)))
        information = X.T @ (X * (probability * (1 - probability))[:, None])
        residual = y - probability
    else:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        information = X.T @ X
        residual = y - X @ beta
    result['coef_t'] = float(beta[1])
    result['status'] = 'ESTIMATED'
    clusters = defaultdict(lambda: np.zeros(p))
    for x, error, row in zip(X, residual, steps):
        clusters[_cluster_key(row)] += x * error
    g = len(clusters)
    if g < 2:
        return dict(result, status='ESTIMATED_NO_CLUSTER_UNCERTAINTY')
    bread = np.linalg.inv(information)
    meat = sum((np.outer(v, v) for v in clusters.values()), np.zeros((p, p)))
    covariance = (g / (g - 1)) * ((n - 1) / (n - p)) * (bread @ meat @ bread)
    se = math.sqrt(max(float(covariance[1, 1]), 0.))
    result.update(se_t=se, ci_low=float(beta[1] - 1.96 * se), ci_high=float(beta[1] + 1.96 * se))
    return result


def _estimate(rows, metric, n_boot):
    groups = defaultdict(list)
    for row in rows:
        groups[_cluster_key(row)].append(row[metric])
    if len(groups) == 1:
        values = next(iter(groups.values()))
        return dict(mean=sum(values) / len(values), low=None, high=None, clusters=1,
                    rows=len(values), uncertainty_status='ONE_CLUSTER', cluster_basis=_cluster_basis(rows))
    return dict(cluster_ci(groups, n_boot=n_boot), cluster_basis=_cluster_basis(rows), uncertainty_status='CLUSTER_BOOTSTRAP' if groups else 'NO_DATA')


def aggregate_e4_manual(rows, *, expected_cases=None, n_boot=10000, include_robustness=True):
    """Return manual CSV-ready tables and matched image-minus-text diagnostics.

    Each input row needs condition, base_case_id, board_id, wall_family_id and
    e4_manual. model defaults to UNKNOWN_MODEL; h comes from the replay result.
    ``expected_cases`` optionally includes absent base cases for pairing coverage.
    All table values are observed diagnostics; no completeness claim is made.
    """
    rows = list(rows)
    output = {key: [] for key in ('e4_start', 'e4_steps', 'e4_curve_deviation', 'e4_curve_newerror',
                                  'e4_by_type', 'e4_final', 'e4_slope', 'e4_paired', 'e4_missing_steps')}
    metadata = ('sample_id', 'base_case_id', 'board_id', 'wall_family_id', 'condition', 'model', 'h', 'quota_level')
    clean_rows = []
    for row in rows:
        replay = row['e4_manual']
        r = dict(row, model=row.get('model', 'UNKNOWN_MODEL'), h=replay['h'])
        clean_rows.append(r)
        for step in replay['steps']:
            target = 'e4_missing_steps' if step.get('missing') else 'e4_steps'
            output[target].append({**{k: r.get(k) for k in metadata}, **step})
    rows = clean_rows
    for model, condition in sorted({(r['model'], r['condition']) for r in rows}):
        subset = [r for r in rows if (r['model'], r['condition']) == (model, condition)]
        key = dict(model=model, condition=condition)
        output['e4_start'].append(dict(key, n_items=len(subset), start_acc=sum(r['e4_manual']['start_ok'] for r in subset) / len(subset),
                                       wrong_length=sum(not r['e4_manual']['length_ok'] for r in subset),
                                       invalid_format=sum(r['e4_manual']['format_error'] is not None for r in subset),
                                       n_tracking=sum(r['e4_manual']['tracking_eligible'] for r in subset),
                                       n_tracked=sum(sum(not s.get('missing') for s in r['e4_manual']['steps']) for r in subset),
                                       n_missing=sum(r['h'] - sum(not s.get('missing') for s in r['e4_manual']['steps']) for r in subset if r['e4_manual']['start_ok']),
                                       diagnostic_invalid=sum(not r['e4_manual']['diagnostic_valid'] for r in subset)))
        for h in sorted({r['h'] for r in subset}):
            eligible = [dict(r, manual_final_exact=r['e4_manual']['diagnostic_final_exact']) for r in subset if r['h'] == h and r['e4_manual']['start_ok']]
            n_endpoint = sum(r['e4_manual'].get('endpoint_observed', r['e4_manual']['tracking_eligible']) for r in eligible)
            output['e4_final'].append(dict(key, h=h, n_items=len(eligible), n_tracked=n_endpoint, n_missing=len(eligible)-n_endpoint,
                                           denominator='all independently start-correct items; diagnostic-invalid trajectories fail; wall predictions retained literally',
                                           **_estimate(eligible, 'manual_final_exact', n_boot)))
        steps = [s for s in output['e4_steps'] if (s['model'], s['condition']) == (model, condition)]
        eligible_items = [r for r in subset if r['e4_manual']['start_ok']]
        for h, t in sorted({(r['h'], t) for r in eligible_items for t in range(1, r['h'] + 1)}):
            group = [s for s in steps if (s['h'], s['t']) == (h, t)]
            output['e4_curve_deviation'].append(dict(key, h=h, t=t, n_tracked=len(group), n_missing=sum(r['h']==h for r in eligible_items)-len(group), **_estimate(group, 'deviation', n_boot)))
        for h in [None, *sorted({r['h'] for r in eligible_items})]:
            for t in sorted({t for r in eligible_items if h is None or r['h']==h for t in range(1, r['h'] + 1)}):
                group = [s for s in steps if s['t'] == t and (h is None or s['h'] == h)]
                output['e4_curve_newerror'].append(dict(key, h=h, t=t, metric='empirical_new_error_rate', n_tracked=len(group),
                                                      n_missing=sum(r['h']>=t and (h is None or r['h']==h) for r in eligible_items)-len(group),
                                                      denominator='all replay-eligible transitions at this t',
                                                      **_estimate(group, 'new_error', n_boot)))
        for kind in STEP_TYPES:
            group = [s for s in steps if s['type_model'] == kind]
            output['e4_by_type'].append(dict(key, type_model=kind, n_tracked=len(group),
                                             n_missing_type_unknown=sum(r['h'] for r in eligible_items)-len(steps), n_new_errors=sum(s['new_error'] for s in group),
                                             denominator='all model-eye steps of this type', **_estimate(group, 'new_error', n_boot)))
        output['e4_slope'].append(dict(key, metric='new_error_logistic_t_coefficient', n_tracked=len(steps), n_missing=sum(r['h'] for r in eligible_items)-len(steps), **regression(steps, 'new_error', logistic=True)))
        output['e4_slope'].append(dict(key, metric='deviation_drift_OLS_t_coefficient', n_tracked=len(steps), n_missing=sum(r['h'] for r in eligible_items)-len(steps), **regression(steps, 'deviation')))
    _paired_tables(rows, output, expected_cases, n_boot)
    result = dict(score_version=VERSION, scope='observed E4 diagnostics; strict metrics are separate', **output)
    if include_robustness and any(r.get('quota_level') is not None for r in rows):
        quota_one = [r for r in rows if r.get('quota_level') == 1]
        result['quota_level_1_robustness'] = aggregate_e4_manual(
            quota_one, expected_cases={r['base_case_id'] for r in quota_one},
            n_boot=n_boot, include_robustness=False)
        result['quota_level_1_robustness']['selection'] = 'quota_level == 1; expected pairing universe from observed quota metadata'
    return result


def _paired_tables(rows, output, expected_cases, n_boot):
    for model in sorted({r['model'] for r in rows}):
        cases = defaultdict(dict)
        for row in rows:
            if row['model'] != model or row['condition'] not in ('image_ruler', 'text_ruler'):
                continue
            by = cases[row['base_case_id']]
            if row['condition'] in by:
                raise ValueError('DUPLICATE_E4_PAIR_CONDITION')
            by[row['condition']] = row
        for case in expected_cases or ():
            cases.setdefault(case, {})
        matched = []
        all_pairs = []
        missing = excluded = 0
        for case, by in cases.items():
            if len(by) != 2:
                missing += 1
                continue
            image, text = by['image_ruler'], by['text_ruler']
            if image['wall_family_id'] != text['wall_family_id'] or image['board_id'] != text['board_id'] or image['h'] != text['h']:
                raise ValueError('E4_PAIR_METADATA_MISMATCH')
            all_pairs.append((image, text))
            if not (image['e4_manual']['tracking_eligible'] and text['e4_manual']['tracking_eligible']):
                excluded += 1
                continue
            matched.append((image, text))
        coverage = dict(model=model, paired_cases=len(matched), all_matched_cases=len(matched), all_available_pairs=len(all_pairs), missing_cases=missing, excluded_start_or_format=excluded,
                        contrast='image_ruler minus text_ruler', subset='both start-correct and diagnostic-valid; wall predictions retained literally')
        output['e4_paired'].append(dict(coverage, metric='coverage', mean=None, low=None, high=None))
        start_differences = [dict(board_id=i['board_id'], wall_family_id=i['wall_family_id'],
                                  start_difference=int(i['e4_manual']['start_ok']) - int(t['e4_manual']['start_ok']))
                             for i, t in all_pairs]
        output['e4_paired'].append(dict(coverage, metric='start_accuracy_difference', paired_cases=len(all_pairs),
                                        subset='all matched items before start conditioning',
                                        **_estimate(start_differences, 'start_difference', n_boot)))
        for h in sorted({i['h'] for i, t in matched}):
            differences = [dict(board_id=i['board_id'], wall_family_id=i['wall_family_id'],
                                final_difference=i['e4_manual']['diagnostic_final_exact'] - t['e4_manual']['diagnostic_final_exact'])
                           for i, t in matched if i['h'] == h]
            observed_endpoints=sum(i['e4_manual'].get('endpoint_observed',i['e4_manual']['tracking_eligible']) and t['e4_manual'].get('endpoint_observed',t['e4_manual']['tracking_eligible']) for i,t in matched if i['h']==h)
            output['e4_paired'].append(dict(coverage, metric='manual_final_exact_difference', h=h, paired_cases=len(differences), n_tracked=observed_endpoints, n_missing=len(differences)-observed_endpoints,
                                            **_estimate(differences, 'final_difference', n_boot)))
        paired_steps = []
        for image, text in matched:
            for si, st in zip(image['e4_manual']['steps'], text['e4_manual']['steps']):
                if si.get('missing') or st.get('missing'):continue
                paired_steps.append(dict(board_id=image['board_id'], wall_family_id=image['wall_family_id'], h=image['h'], t=si['t'],
                                         deviation=si['deviation'] - st['deviation'], new_error=si['new_error'] - st['new_error']))
        for h, t in sorted({(s['h'], s['t']) for s in paired_steps}):
            group = [s for s in paired_steps if (s['h'], s['t']) == (h, t)]
            for metric in ('deviation', 'new_error'):
                output['e4_paired'].append(dict(coverage, metric=metric + '_difference', h=h, t=t, paired_cases=len(group), n_tracked=len(group),
                                                n_missing=sum(i['h']==h for i, j in matched)-len(group),
                                                **_estimate(group, metric, n_boot)))
