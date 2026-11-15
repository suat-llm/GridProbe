#!/usr/bin/env python3
"""Export/mock by default; real dispatch requires an explicit verified resume."""
import argparse
import json
import re

from runtime.common import ROOT, PROTOCOL, fingerprint, now, read_json, write_json, write_jsonl
from runtime.run_plan import THINKING_MODEL, build_run_plan, canonical_task


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp', required=True)
    p.add_argument('--model', default=THINKING_MODEL)
    p.add_argument('--mode', choices=['export', 'mock', 'real'], default='export')
    p.add_argument('--sample-list')
    p.add_argument('--conditions')
    p.add_argument('--only-text', action='store_true')
    p.add_argument('--half', action='store_true')
    p.add_argument('--limit', type=int)
    p.add_argument('--repeat', type=int, choices=[0, 1, 2], default=0)
    p.add_argument('--stability', action='store_true')
    p.add_argument('--out', help='Offline export destination only')
    p.add_argument('--run-id', help='Explicit new real-run ownership identity')
    p.add_argument('--output-root', help='Explicit real-run output directory')
    p.add_argument('--config-root', help='Explicit verified local configuration directory')
    p.add_argument('--input-freeze', help='Explicit input-freeze manifest for this run (default: the active formal freeze)')
    p.add_argument('--worker-lock', help='Worker lock name, one per GPU group (default: the global lock)')
    return p


def mock_plan(plan, questions, truth, *, root=ROOT):
    """Save synthetic fixtures by repeat, never as model stability observations."""
    from runtime.records import save_response, load_responses, reconcile
    by_id = {q['sample_id']: q for q in questions}
    result = {}
    for repeat in sorted({i['repeat'] for i in plan['items']}):
        items = [i for i in plan['items'] if i['repeat'] == repeat]
        selected = {i['sample_id'] for i in items}
        # Main mock retains the established full-task denominator. Extra repeat
        # fixtures have separate directories and a request-plan denominator.
        expected = list(by_id) if repeat == 0 else [i['sample_id'] for i in items]
        destination = root / ('runs/mock' if repeat == 0 else 'runs/mock-stability') / plan['task']
        if repeat:
            destination = destination / ('repeat-' + str(repeat))
        existing = load_responses(destination, 'mock')
        known = {r['sample_id'] for r in existing if r['repeat'] == repeat}
        for sid in (i['sample_id'] for i in items):
            if sid in known:
                continue
            final = json.dumps(truth[sid], ensure_ascii=False)
            record = dict(source='mock', run_id='mock-' + plan['task'],
                          model_id='MOCK_TRUTH', revision=None, sample_id=sid, repeat=repeat, seed=None,
                          attempt=1, input_manifest_version=by_id[sid]['protocol_id'], input_fingerprint=fingerprint(by_id[sid]),
                          raw=final, thinking='', final=final, final_text=final, independent_final=True,
                          response_status='COMPLETED', finish_reason='mock', truncated=False,
                          input_tokens=None, output_tokens=None, started_at=now(), finished_at=now(),
                          elapsed_seconds=None, processed_image_sizes=None, visual_tokens=None,
                          error_category=None, unavailable_reason='Synthetic truth fixture, not model inference or stability evidence')
            save_response(destination, expected, record)
        # A later narrower repeat export must not relabel existing records unknown.
        if repeat:
            expected = sorted(selected | {r['sample_id'] for r in existing})
        result[str(repeat)] = reconcile(destination, expected, 'mock')
    return dict(task=plan['task'], source='mock', real_generations=0, repeats=result,
                interpretation='Synthetic offline fixtures; not model scores or stochastic stability results')


def main(argv=None):
    a = parser().parse_args(argv)
    task = canonical_task(a.exp)
    if a.mode == 'real':
        from runtime.local_runner import load_execution_config
        model_id = THINKING_MODEL if a.model in ('thinking', THINKING_MODEL) else a.model
        _, _, execution_model = load_execution_config(a.config_root, model_id=model_id, task=task)
        if execution_model.get('decode_kind') == 'thinking' and a.repeat == 0:
            a.stability = True
        if not a.run_id or not a.output_root:
            raise ValueError('EXPLICIT_RUN_ID_AND_OUTPUT_ROOT_REQUIRED')
        if a.out:
            raise ValueError('OUT_IS_EXPORT_ONLY')
    from runtime.analysis import load_task
    questions, index, truth = load_task(task)
    sample_ids = None
    if a.sample_list:
        spec = read_json(ROOT / a.sample_list)
        sample_ids = [r['sample_id'] for r in spec['items'] if canonical_task(r.get('task', task)) == task]
    plan = build_run_plan(task, questions, index, model=a.model, sample_ids=sample_ids,
                          conditions=a.conditions.split(',') if a.conditions else None,
                          only_text=a.only_text, half=a.half, limit=a.limit,
                          repeat=a.repeat, stability=a.stability)
    if a.mode == 'real':
        from runtime.local_runner import execute_plan
        lock = None
        if a.worker_lock:
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,60}', a.worker_lock):
                raise ValueError('INVALID_WORKER_LOCK_NAME')
            lock = ROOT / 'runs' / ('.worker-' + a.worker_lock + '.lock')
        result = execute_plan(plan, questions, run_id=a.run_id, output_root=a.output_root, config_root=a.config_root,
                              lock_path=lock, input_freeze_path=a.input_freeze)
    elif a.mode == 'export':
        from runtime.public_input import messages
        by_id = {q['sample_id']: q for q in questions}
        exports = [dict(sample_id=i['sample_id'], task=task, repeat=i['repeat'], model_id=plan['model_id'],
                        source='EXPORT_ONLY', model_generation=False, messages=messages(by_id[i['sample_id']]),
                        max_new_tokens=by_id[i['sample_id']]['max_new_tokens'],
                        public_fingerprint=fingerprint(by_id[i['sample_id']])) for i in plan['items']]
        label = re.sub(r'[^A-Za-z0-9_.-]', '_', plan['model_id'])
        suffix = '-stability' if a.stability else '-repeat-' + str(a.repeat)
        destination = ROOT / a.out if a.out else ROOT / 'reports/offline/exports' / (task + '-' + label + suffix + '.jsonl')
        write_jsonl(destination, exports)
        write_json(destination.with_suffix('.plan.json'), plan)
        result = dict(path=str(destination), requests=len(exports), real_generations=0, plan=plan)
    else:
        if a.out:
            raise ValueError('OUT_IS_EXPORT_ONLY')
        result = mock_plan(plan, questions, truth)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    main()
