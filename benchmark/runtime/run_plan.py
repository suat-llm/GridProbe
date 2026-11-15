"""Pure offline request planning. This module never loads or calls a model."""
import hashlib

from .common import PROTOCOL, TASKS

THINKING_MODEL = 'Qwen/Qwen3-VL-8B-Thinking'
STABILITY_RULE = 'int(md5(sample_id UTF-8).hexdigest(),16) % 10 == 0'


def canonical_task(task):
    if task == 'E2':
        raise ValueError('E2_SHARED_WITH_E12: E2 scores the existing E1/E12 outputs')
    task = 'E12' if task == 'E1' else task
    if task not in TASKS:
        raise ValueError('OUT_OF_BENCHMARK_SCOPE:' + str(task))
    return task


def stability_selected(sample_id):
    return int(hashlib.md5(sample_id.encode('utf-8')).hexdigest(), 16) % 10 == 0


def board_key(task, row):
    # The integrated E0 index normalizes original level_id to board_id.
    value = row.get('level_id') if task == 'E0' else None
    value = value or row.get('board_id')
    if not isinstance(value, str) or not value:
        raise ValueError('MISSING_BOARD_ID')
    return value


def build_run_plan(task, questions, index, *, model=THINKING_MODEL, sample_ids=None,
                   conditions=None, only_text=False, half=False, limit=None,
                   repeat=0, stability=False):
    """Select frozen questions, then create separate repeat request identities.

    --half keeps floor(N_boards/2) sorted board groups, before other filters.
    --limit limits unique questions, before repeat expansion. --stability includes
    main repeat 0 and extra repeats 1/2 only for the fixed MD5-selected questions.
    Explicit repeat 1 or 2 selects only that fixed stability subset.
    """
    task = canonical_task(task)
    questions = list(questions)
    if type(repeat) is not int or repeat not in (0, 1, 2):
        raise ValueError('INVALID_REPEAT')
    if stability and repeat != 0:
        raise ValueError('STABILITY_REQUIRES_MAIN_REPEAT_ZERO')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('INVALID_LIMIT')
    by_id = {q['sample_id']: q for q in questions}
    if len(by_id) != len(questions):
        raise ValueError('DUPLICATE_SAMPLE_ID')
    if any(q['task'] != task for q in questions):
        raise ValueError('PLAN_TASK_MISMATCH')
    known_conditions = {q['condition']['name'] for q in questions}
    if conditions is not None and not set(conditions) <= known_conditions:
        raise ValueError('UNKNOWN_CONDITION')
    boards = sorted({board_key(task, index[q['sample_id']]) for q in questions})
    selected_boards = set(boards[:len(boards) // 2]) if half else set(boards)
    selected = questions
    if sample_ids is not None:
        sample_ids = list(sample_ids)
        if len(sample_ids) != len(set(sample_ids)) or not set(sample_ids) <= set(by_id):
            raise ValueError('INVALID_SAMPLE_LIST')
        selected = [by_id[s] for s in sample_ids]
    selected = [q for q in selected if board_key(task, index[q['sample_id']]) in selected_boards
                and (conditions is None or q['condition']['name'] in conditions)
                and (not only_text or q['condition']['modality'] == 'text')]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError('EMPTY_SELECTION')
    repeats = (0, 1, 2) if stability else (repeat,)
    items = []
    for number in repeats:
        for q in selected:
            if number and not stability_selected(q['sample_id']):
                continue
            items.append(dict(task=task, sample_id=q['sample_id'],
                              board_id=board_key(task, index[q['sample_id']]), repeat=number))
    model = THINKING_MODEL if model in ('thinking', THINKING_MODEL) else model
    protocols = sorted({q['protocol_id'] for q in selected})
    return dict(protocol_id=protocols[0] if len(protocols) == 1 else PROTOCOL, input_protocols=protocols, task=task, model_id=model, runtime_enabled=False,
                real_generations=0, status='EXPORT_ONLY' if items else 'EMPTY_STABILITY_SELECTION',
                model_status='CONFIRMED_THINKING_ONLY_STOPPED' if model == THINKING_MODEL else 'NOT_RUN_UNCONFIRMED',
                selection=dict(half=half, half_rule='sorted board groups; floor(N/2); E0 original level_id normalized to board_id',
                               total_boards=len(boards), retained_boards=len(selected_boards),
                               conditions=list(conditions) if conditions is not None else None,
                               only_text=only_text, limit=limit, stability=stability, repeat=repeat,
                               stability_rule=STABILITY_RULE),
                unique_question_count=len({i['sample_id'] for i in items}), request_count=len(items),
                selected_sample_ids=[q['sample_id'] for q in selected], items=items)

# Shared manifest API; the explicit stability name remains available to callers.
repeat_selected = stability_selected
