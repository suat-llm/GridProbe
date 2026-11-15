"""Pure v0.6 stability analysis of saved outputs; never dispatches requests.

Planned-slot rates retain absent responses as zero and are labelled explicitly.
Observed stability uses complete terminal triples or the matching terminal pair.
Repeat 0 is a comparison baseline and never enters extra-generation counts.
"""
import json
import math
from collections import defaultdict

from .common import fingerprint, valid_protocol
from .run_plan import STABILITY_RULE, stability_selected
from .schemas import parse_response, score
from .statistics import cluster_ci

METRICS = {
    'E0': ('success',),
    'E12': ('object', 'position', 'joint'),
    'E3': ('type', 'start', 'end', 'joint', 'consistent'),
    'E4': ('strict_trajectory_exact', 'strict_final_exact', 'start', 'strict_start'),
}


def _semantic_answer(task, response, scored):
    """Canonical required answer fields, separate from correctness agreement."""
    if scored['invalid']:
        return None
    answer = parse_response(response)['answer']
    if task == 'E0':
        value = {'actions': answer['actions']}
    elif task == 'E12':
        value = {'object': scored['pred_object'], 'position': scored['pred_position']}
    elif task == 'E3':
        value = {'type': scored['pred_type'], 'start': scored['pred_start'], 'end': scored['pred_end']}
    else:
        value = {'trajectory': scored['pred_trajectory']}
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _ci(rows, field, scope=None):
    planned_n = len({r['sample_id'] for r in rows})
    rows = [row for row in rows if row[field] is not None]
    groups = defaultdict(list)
    for row in rows:
        groups[row['board_id']].append(row[field])
    result = cluster_ci(groups, n_boot=10000)
    result.update(sample_n=len({r['sample_id'] for r in rows}),
                  planned_sample_n=planned_n, bootstrap_unit='board_id', bootstrap_replicates=10000)
    if scope:
        result['statistic_scope'] = scope
    return result


def _accuracy(rows, metric, scope):
    correct = sum(row[metric] for row in rows)
    return dict(_ci(rows, metric, scope), correct_count=correct, incorrect_count=len(rows) - correct)


def summarize_stability(task, public, index, truth, responses, *, selected_sample_ids=None):
    """Return ``(summary, {csv_filename: rows})`` without any writes.

    Real records must share run, model, revision and frozen input identity.
    ``selected_sample_ids`` is an explicitly labelled mock-fixture override;
    real runs always use the sample-ID MD5 modulo 10 rule. Public inputs define
    the planned denominator. Callers analysing a bounded run can pass its frozen
    public question subset. Missing slots retain zero only in explicitly labelled
    planned rates. Observed rates use saved terminal responses; three-way
    stability requires a complete terminal triple and a difference requires both
    terminal responses. Valid fields use the existing scorer's independent field
    semantics; unparseable terminal responses score zero, including truncations that leave no
    parseable answer. A truncated response with a complete answer is scored like the 方案 scorers.
    """
    if task not in METRICS:
        raise ValueError('OUT_OF_BENCHMARK_SCOPE:' + str(task))
    public, responses = list(public), list(responses)
    questions = {q['sample_id']: q for q in public}
    if len(questions) != len(public):
        raise ValueError('DUPLICATE_EXPECTED')
    if any(q.get('task') != task or not valid_protocol(task, q.get('protocol_id')) for q in public):
        raise ValueError('STABILITY_INPUT_PROTOCOL_IDENTITY')
    if any(sid not in index or sid not in truth for sid in questions):
        raise ValueError('STABILITY_MISSING_REFERENCE')
    sources = {r.get('source') for r in responses}
    if len(sources) > 1 or sources - {'mock', 'real'}:
        raise ValueError('STABILITY_MIXED_SOURCE')
    source = next(iter(sources), None)
    selected = {sid for sid in questions if stability_selected(sid)}
    selection_rule = STABILITY_RULE
    if selected_sample_ids is not None:
        if source != 'mock':
            raise ValueError('STABILITY_SELECTION_OVERRIDE_MOCK_ONLY')
        values = list(selected_sample_ids)
        if len(values) != len(set(values)) or not set(values) <= set(questions):
            raise ValueError('STABILITY_INVALID_MOCK_SELECTION')
        selected, selection_rule = set(values), 'EXPLICIT_MOCK_FIXTURE'

    # Validate all supplied records, including primary rows outside the subset.
    # Null mock revision/freeze is allowed, but mixing null and populated is not.
    context_fields = ('run_id', 'model_id', 'revision', 'input_freeze_sha256',
                      'input_manifest_sha256', 'input_manifest_version')
    for field in context_fields:
        if len({r.get(field) for r in responses}) > 1:
            raise ValueError('STABILITY_MIXED_IDENTITY:' + field)
    records = {}
    for response in responses:
        sid, repeat = response.get('sample_id'), response.get('repeat')
        if sid not in questions:
            raise ValueError('STABILITY_UNKNOWN_SAMPLE_ID:' + str(sid))
        if type(repeat) is not int or repeat not in (0, 1, 2):
            raise ValueError('STABILITY_INVALID_REPEAT')
        if (sid, repeat) in records:
            raise ValueError('STABILITY_DUPLICATE_RESPONSE:' + sid)
        if repeat and sid not in selected:
            raise ValueError('STABILITY_UNSELECTED_REPEAT:' + sid)
        if not response.get('run_id') or not response.get('model_id'):
            raise ValueError('STABILITY_MISSING_RUN_MODEL_IDENTITY')
        expected_fingerprint = fingerprint(questions[sid])
        if 'input_fingerprint' in response and response['input_fingerprint'] != expected_fingerprint:
            raise ValueError('STABILITY_INPUT_IDENTITY:' + sid)
        if response.get('input_manifest_version', questions[sid]['protocol_id']) != questions[sid]['protocol_id']:
            raise ValueError('STABILITY_INPUT_PROTOCOL_IDENTITY:' + sid)
        if source == 'real' and any(not response.get(field) for field in
                                    ('revision', 'input_freeze_sha256', 'input_fingerprint', 'input_manifest_version')):
            raise ValueError('STABILITY_MISSING_INPUT_IDENTITY:' + sid)
        records[sid, repeat] = response

    repeats, items, score_cache = [], [], {}
    for sid in sorted(selected):
        q, reference = questions[sid], index[sid]
        board = reference.get('board_id', reference.get('level_id'))
        if not isinstance(board, str) or not board:
            raise ValueError('STABILITY_MISSING_BOARD_IDENTITY:' + sid)
        item = dict(sample_id=sid, board_id=board, base_case_id=q['base_case_id'],
                    condition=q['condition']['name'], missing_repeats=[], unresolved_repeats=[],
                    semantic_answers=[], terminal_repeats=[],
                    score_vector_scope='planned_zero_fill_not_observed_accuracy')
        for repeat in (0, 1, 2):
            response = records.get((sid, repeat))
            missing = response is None
            if missing:
                item['missing_repeats'].append(repeat)
                response = {'response_status': 'MISSING'}
            terminal = not missing and response.get('response_status', 'COMPLETED') in ('COMPLETED', 'TRUNCATED', 'REFUSAL')
            if not missing and not terminal:
                item['unresolved_repeats'].append(repeat)
            if terminal:
                item['terminal_repeats'].append(repeat)
            # E0 replay can use its bounded oracle. Cache identical board/action
            # triples inside this pure call; no model or network is involved.
            cache_key = json.dumps([task, truth[sid], reference, parse_response(response)], sort_keys=True)
            if cache_key not in score_cache:
                score_cache[cache_key] = score(task, truth[sid], reference, response)
            scored = score_cache[cache_key]
            values = {metric: scored['step_exact'][0] if metric == 'strict_start' else scored[metric]
                      for metric in METRICS[task]}
            semantic = _semantic_answer(task, response, scored)
            item['semantic_answers'].append(semantic)
            repeats.append(dict(sample_id=sid, board_id=board, condition=item['condition'], repeat=repeat,
                                missing=missing, terminal=terminal, response_status=response.get('response_status', 'COMPLETED'),
                                invalid=scored['invalid'], truncated=scored['truncated'],
                                parse_error=scored['parse_error'], semantic_answer=semantic, **values))
            for metric, value in values.items():
                item.setdefault(metric + '_scores', []).append(value)
                item.setdefault(metric + '_observed_scores', []).append(value if terminal else None)
        item['complete_triple'] = int(not item['missing_repeats'] and not item['unresolved_repeats'])
        semantic = item['semantic_answers']
        item['semantic_answer_agreement'] = int(all(v is not None for v in semantic) and len(set(semantic)) == 1) if item['complete_triple'] else None
        for metric in METRICS[task]:
            values = item[metric + '_scores']
            mean = sum(values) / 3
            item[metric + '_score_agreement'] = int(len(set(values)) == 1) if item['complete_triple'] else None
            item[metric + '_range'] = max(values) - min(values) if item['complete_triple'] else None
            item[metric + '_population_std'] = math.sqrt(sum((v - mean) ** 2 for v in values) / 3) if item['complete_triple'] else None
            for a, b in ((1, 0), (2, 0), (2, 1)):
                item[f'{metric}_difference_{a}-{b}'] = values[a] - values[b] if a in item['terminal_repeats'] and b in item['terminal_repeats'] else None
        items.append(item)

    complete = bool(items) and all(r['complete_triple'] for r in items)
    extra_saved = sum(repeat != 0 for _, repeat in records)
    summary = dict(task=task, source=source, status='COMPLETE' if complete else 'PARTIAL' if any((sid, r) in records for sid in selected for r in (0, 1, 2)) else 'NOT_RUN',
                   selection_rule=selection_rule, selected_sample_ids=sorted(selected), planned_triples=len(items),
                   complete_triples=sum(r['complete_triple'] for r in items),
                   complete_triple_rate=_ci(items, 'complete_triple', 'planned_triple_completion_rate'),
                   planned_slots=dict(count=len(repeats), missing_count=sum(row['missing'] for row in repeats),
                                      unresolved_count=sum(not row['missing'] and not row['terminal'] for row in repeats),
                                      score_policy='planned_zero_fill_not_observed_accuracy'),
                   planned_extra_records=2 * len(items), saved_repeats=extra_saved,
                   missing_extra_records=2 * len(items) - extra_saved,
                   unresolved_extra_records=sum(row['repeat'] != 0 and not row['missing'] and not row['terminal'] for row in repeats),
                   by_repeat={}, included_in_primary=False, primary_repeat=0,
                   comparison_repeats=[0, 1, 2], bootstrap_unit='board_id', bootstrap_replicates=10000,
                   semantic_answer_agreement=_ci(items, 'semantic_answer_agreement', 'observed_complete_terminal_triples'),
                   semantic_answer_definition='Exact canonical required answer agreement; all three must parse and satisfy schema. E0 different valid solves are different answers.',
                   score_agreement_definition='Agreement of strict per-metric correctness scores among complete terminal triples only; missing/nonterminal slots are excluded.',
                   metrics={}, differences={}, identity={field: responses[0].get(field) if responses else None for field in context_fields})
    for repeat in (0, 1, 2):
        subset = [row for row in repeats if row['repeat'] == repeat]
        observed = [row for row in subset if row['terminal']]
        summary['by_repeat'][str(repeat)] = dict(planned_count=len(items),
                saved_count=sum(not row['missing'] for row in subset), missing_count=sum(row['missing'] for row in subset),
                observed_terminal_count=len(observed),
                invalid_saved_count=sum(row['invalid'] and not row['missing'] for row in subset),
                truncated_count=sum(row['truncated'] for row in subset),
                metrics={metric: _accuracy(subset, metric, 'planned_zero_fill_not_observed_accuracy') for metric in METRICS[task]},
                observed_metrics={metric: _accuracy(observed, metric, 'observed_saved_terminal_responses') for metric in METRICS[task]})
    for metric in METRICS[task]:
        planned = _ci(repeats, metric, 'planned_zero_fill_not_observed_accuracy')
        summary['metrics'][metric] = dict(planned=planned,
                formal_accuracy=planned['mean'] if complete and source == 'real' else None,
                score_agreement=_ci(items, metric + '_score_agreement', 'observed_complete_terminal_triples'),
                range=_ci(items, metric + '_range', 'observed_complete_terminal_triples'),
                population_std=_ci(items, metric + '_population_std', 'observed_complete_terminal_triples'))
    for difference in ('1-0', '2-0', '2-1'):
        summary['differences'][difference] = {metric: _ci(items, f'{metric}_difference_{difference}', 'observed_terminal_pairs') for metric in METRICS[task]}
    metric_rows = [dict(metric=metric, statistic=statistic, **value)
                   for metric, values in summary['metrics'].items() for statistic, value in values.items()
                   if isinstance(value, dict)]
    difference_rows = [dict(difference=difference, metric=metric, **value)
                       for difference, values in summary['differences'].items() for metric, value in values.items()]
    rate_rows = [dict(repeat=repeat, metric=metric, planned_count=row['planned_count'],
                     saved_count=row['saved_count'], missing_count=row['missing_count'],
                     invalid_saved_count=row['invalid_saved_count'], truncated_count=row['truncated_count'], **value)
                 for repeat, row in summary['by_repeat'].items()
                 for scope in ('metrics', 'observed_metrics') for metric, value in row[scope].items()]
    return summary, {'stability_per_item.csv': items, 'stability_per_repeat.csv': repeats,
                     'stability_repeat_accuracy.csv': rate_rows, 'stability_metrics.csv': metric_rows,
                     'stability_differences.csv': difference_rows}
