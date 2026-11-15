"""Future local execution, gated by explicit resume; no model imports at import time.

The currently disabled scope rejects before model loading. Raw records are atomic,
repeat streams stay separate, and an unknown in-flight request is never retried.
"""
import contextlib
import fcntl
import os
import re
from pathlib import Path

from .common import ROOT, fingerprint, now, read_json, sha, write_json
from .records import event, load_responses, save_response
from .run_plan import THINKING_MODEL
from .public_input import validate


class UnknownAfterDispatch(RuntimeError):
    pass


def execution_gate(scope, *, model_id=THINKING_MODEL, task=None):
    flags = ('runtime_enabled', 'explicit_user_resume', 'offline_passed',
             'preflight_passed', 'deployment_verified')
    if any(scope.get(key) is not True for key in flags) or scope.get('stop_requested') is not False or scope.get('user_stop') is True:
        raise ValueError('EXISTING_FROZEN_RUN_OWNS_DISPATCH: USER_STOP or explicit resume/gates missing')
    if model_id not in scope.get('allowed_models', [THINKING_MODEL]):
        raise ValueError('UNCONFIRMED_MODEL')
    allowed = scope.get('allowed_tasks', [])
    if not allowed or any(t not in ('E0', 'E12', 'E3', 'E4', 'E5') for t in allowed) or (task is not None and task not in allowed):
        raise ValueError('TASK_NOT_ALLOWED')
    return True


def load_execution_config(config_root, *, model_id=THINKING_MODEL, task=None):
    if config_root is None:
        # Preserve the stopped default without reading checkpoints or models.
        raise ValueError('EXISTING_FROZEN_RUN_OWNS_DISPATCH: USER_STOP; explicit config root required')
    config_root = Path(config_root).expanduser().resolve()
    scope = read_json(config_root / 'run-scope.json')
    execution_gate(scope, model_id=model_id, task=task)
    from .model_backends import resolve_configuration
    model = resolve_configuration(config_root, model_id)
    if model.get('model_id') != model_id or not model.get('revision'):
        raise ValueError('UNCONFIRMED_MODEL_CONFIGURATION')
    return config_root, scope, model


@contextlib.contextmanager
def worker_lock(path, owner):
    """OS advisory lock: automatically released on exit/crash; shared globally."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('GLOBAL_WORKER_ALREADY_RUNNING') from exc
        try:
            handle.seek(0)
            handle.truncate()
            import json
            handle.write(json.dumps(dict(owner, pid=os.getpid(), acquired_at=now()), sort_keys=True) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_events(directory):
    import json
    path = directory / 'events.jsonl'
    if not path.exists():
        return []
    # A torn event is a blocker, never silently discarded after dispatch.
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (ValueError, TypeError) as exc:
        raise UnknownAfterDispatch('UNREADABLE_EVENT_LOG: manual reconciliation required') from exc


def saved_and_pending(directory, plan, run_id):
    """Reconcile STARTED→atomic raw→SAVED crash windows from saved evidence."""
    expected = {(i['sample_id'], i['repeat']) for i in plan['items']}
    saved = {}
    manifest = read_json(directory / 'run-manifest.json')
    manifest_inputs = {(i['sample_id'], i['repeat']): i for i in manifest['inputs']}
    for repeat in (0, 1, 2):
        for row in load_responses(directory if repeat == 0 else directory / ('repeat-' + str(repeat)), 'real'):
            key = row['sample_id'], row['repeat']
            if key not in expected or row['repeat'] != repeat or row['run_id'] != run_id or row['model_id'] != plan['model_id']:
                raise ValueError('SAVED_RECORD_PLAN_MISMATCH')
            entry = manifest_inputs[key]
            if row.get('input_fingerprint') != entry['public_fingerprint'] or row.get('input_manifest_version') != entry['protocol_id']:
                raise ValueError('SAVED_INPUT_IDENTITY_MISMATCH')
            if key in saved:
                raise ValueError('DUPLICATE_SAVED_IDENTITY')
            if row.get('response_status') not in ('COMPLETED', 'TRUNCATED', 'REFUSAL'):
                raise UnknownAfterDispatch('NONTERMINAL_SAVED_RECORD')
            saved[key] = row
    states = {}
    for row in _read_events(directory):
        if row['event'] in ('STARTED', 'SAVED', 'UNKNOWN'):
            key = row['sample_id'], row['repeat']
            if key not in expected:
                raise ValueError('EVENT_PLAN_MISMATCH')
            states[key] = row['event']
    for key, state in list(states.items()):
        if state in ('STARTED', 'UNKNOWN') and key in saved:
            event(directory, 'SAVED', sample_id=key[0], repeat=key[1], run_id=run_id,
                  recovery='atomic terminal raw record confirmed after interrupted event sequence')
            states[key] = 'SAVED'
        elif state == 'SAVED' and key not in saved:
            raise UnknownAfterDispatch('SAVED_EVENT_WITHOUT_ATOMIC_RAW')
    pending = [key for key, state in states.items() if state in ('STARTED', 'UNKNOWN')]
    if pending:
        raise UnknownAfterDispatch('UNKNOWN_AFTER_DISPATCH: manual reconciliation required; no blind retry: ' + repr(pending))
    return saved


def legacy_e12_conflicts(plan, model_config):
    """Existing main E12 outputs retain their original continuation ownership."""
    if plan['task'] != 'E12':
        return []
    expected = {(i['sample_id'], i['repeat']) for i in plan['items']}
    directory = ROOT / 'runs/formal/qwen-thinking-e12-formal-v1'
    conflicts = []
    for row in load_responses(directory, 'real'):
        key = row['sample_id'], row['repeat']
        if key in expected and row['model_id'] == plan['model_id'] and row.get('revision') in (None, model_config['revision']):
            conflicts.append(key)
    return sorted(set(conflicts))


def execute_plan(plan, questions, *, run_id, output_root, config_root, backend_factory=None,
                 lock_path=None, input_freeze_path=None):
    """Execute precisely an offline plan after all gates. No quality retries.

    Production uses the fixed global lock in this benchmark root. lock_path and
    backend_factory are injection seams for offline fake-backend tests only.
    Output ownership is a new explicit directory, never the existing frozen run.
    """
    config_root, scope, model_config = load_execution_config(config_root, model_id=plan['model_id'], task=plan['task'])
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run_id):
        raise ValueError('EXPLICIT_SAFE_RUN_ID_REQUIRED')
    if output_root is None:
        raise ValueError('EXPLICIT_OUTPUT_ROOT_REQUIRED')
    output_root = Path(output_root).expanduser().resolve()
    directory = (output_root / run_id).resolve()
    if not directory.is_relative_to(output_root):
        raise ValueError('RUN_PATH_ESCAPE')
    # Known immutable legacy ownership is reserved, wherever its name appears.
    if 'qwen-thinking-e12-formal-v1' in directory.parts or 'qwen-thinking-e12' in directory.parts:
        raise ValueError('EXISTING_FROZEN_RUN_OWNS_DISPATCH: RESERVED_RUN_OWNERSHIP')
    by_id = {q['sample_id']: q for q in questions}
    if len(by_id) != len(questions):
        raise ValueError('DUPLICATE_PUBLIC_INPUT')
    identities = [(i['sample_id'], i['repeat']) for i in plan['items']]
    if len(identities) != len(set(identities)):
        raise ValueError('DUPLICATE_REQUEST_IDENTITY')
    from .model_backends import validate_backend_question, effective_generation
    for item in plan['items']:
        if item['task'] != plan['task'] or item['sample_id'] not in by_id or item['repeat'] not in (0, 1, 2):
            raise ValueError('INVALID_REQUEST_PLAN')
        validate(by_id[item['sample_id']])
        validate_backend_question(model_config, by_id[item['sample_id']])
        if by_id[item['sample_id']]['task'] != plan['task']:
            raise ValueError('PUBLIC_TASK_PLAN_MISMATCH')
    from .release import active_freeze
    freeze_path = Path(input_freeze_path) if input_freeze_path is not None else active_freeze(ROOT)
    if not freeze_path.is_file():
        raise ValueError('ACTIVE_INPUT_FREEZE_REQUIRED')
    freeze = read_json(freeze_path)
    for relative, expected_hash in freeze.get('files', {}).items():
        # Validate frozen input identity before calling any backend.
        path = ROOT / relative
        if not path.is_file() or sha(path) != expected_hash:
            raise ValueError('FROZEN_INPUT_CHANGED:' + relative)
    conflicts = legacy_e12_conflicts(plan, model_config)
    if conflicts:
        raise ValueError('EXISTING_E12_RESPONSES_REQUIRE_ORIGINAL_CONTINUATION: ' + repr(conflicts))
    manifest = dict(run_id=run_id, source='real', execution_enabled=True, explicit_user_resume=True, model_id=plan['model_id'], revision=model_config['revision'],
                    config_root=str(config_root), output_root=str(output_root),
                    input_freeze_path=str(freeze_path.resolve()), input_freeze_sha256=sha(freeze_path),
                    input_freeze_fingerprint=freeze.get('fingerprint'), plan=plan,
                    model_configuration=model_config,
                    generation_by_task={plan['task']: effective_generation(model_config, by_id[plan['items'][0]['sample_id']])} if plan['items'] else {},
                    inputs=[dict(sample_id=i['sample_id'], repeat=i['repeat'], task=plan['task'],
                                 protocol_id=by_id[i['sample_id']]['protocol_id'],
                                 public_fingerprint=fingerprint(by_id[i['sample_id']])) for i in plan['items']])
    lock_path = Path(lock_path) if lock_path is not None else ROOT / 'runs/.native-global-worker.lock'
    with worker_lock(lock_path, dict(run_id=run_id, directory=str(directory))):
        if directory.exists() and any(directory.iterdir()) and not (directory / 'run-manifest.json').exists():
            raise ValueError('EXISTING_RUN_DIRECTORY_UNOWNED')
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / 'run-manifest.json', manifest, immutable=True)
        from .run_registry import register_run
        register_run(ROOT, directory)
        saved = saved_and_pending(directory, plan, run_id)
        remaining = [i for i in plan['items'] if (i['sample_id'], i['repeat']) not in saved]
        if not remaining:
            return dict(status='COMPLETE', run_id=run_id, saved=len(saved), new_generations=0, skipped=len(saved))
        if backend_factory is None:
            from .model_backends import create_backend
            backend = create_backend(model_config, scope_path=config_root / 'run-scope.json', metadata_root=directory)
        else:
            backend = backend_factory(model_config)
        # Loading failures happen before STARTED and can be investigated without
        # incorrectly marking an inference request as sent.
        if callable(getattr(backend, 'load', None)):
            backend.load()
        new = 0
        def save_result(q, repeat, result, started):
            if result.get('response_status') not in ('COMPLETED', 'TRUNCATED', 'REFUSAL'):
                raise UnknownAfterDispatch('NONTERMINAL_BACKEND_RESULT')
            if result.get('model_id', plan['model_id']) != plan['model_id'] or result.get('revision', model_config['revision']) != model_config['revision']:
                raise ValueError('BACKEND_MODEL_IDENTITY_MISMATCH')
            required_metadata = ('actual_generation', 'output_tokens', 'input_tokens', 'visual_tokens',
                                 'processed_image_sizes', 'image_grid_thw', 'seed')
            if any(key not in result for key in required_metadata):
                raise ValueError('BACKEND_PER_ITEM_METADATA_MISSING')
            record = dict(result, source='real', run_id=run_id, model_id=plan['model_id'],
                          revision=model_config['revision'], model_role=model_config.get('model_role'),
                          role_confirmed=model_config.get('role_confirmed', False),
                          model_family_id=model_config.get('family_id'), pairing_id=model_config.get('pairing_id'),
                          comparison_config=model_config.get('comparison_config'), sample_id=q['sample_id'], repeat=repeat,
                          attempt=1, task=q['task'], input_manifest_version=q['protocol_id'],
                          input_fingerprint=fingerprint(q), input_freeze_sha256=manifest['input_freeze_sha256'],
                          run_manifest_sha256=sha(directory / 'run-manifest.json'),
                          resolved_config_fingerprint=model_config.get('fingerprint') or fingerprint(model_config),
                          started_at=started, finished_at=now())
            save_response(directory if repeat == 0 else directory / ('repeat-' + str(repeat)), sorted(by_id), record)

        def unknown(q, repeat, exc):
            event(directory, 'UNKNOWN', run_id=run_id, sample_id=q['sample_id'], repeat=repeat,
                  error_category=type(exc).__name__, error_message=str(exc)[:1000])

        # Batch backends (vLLM) receive many independent single-question requests at once;
        # each keeps its own STARTED -> atomic raw -> SAVED sequence and is never retried.
        # API batches may return an exception in place of one item's result: that item alone is UNKNOWN
        # (never retried), the rest are saved; a batch where every item failed stops the run.
        generate_many = getattr(backend, 'generate_many', None)
        size = int(model_config.get('batch_size', 1)) if callable(generate_many) else 1
        unknown_items = 0
        for start in range(0, len(remaining), size):
            chunk = remaining[start:start + size]
            execution_gate(read_json(config_root / 'run-scope.json'), model_id=plan['model_id'], task=plan['task'])
            questions_chunk = [by_id[i['sample_id']] for i in chunk]
            started = now()
            for q, item in zip(questions_chunk, chunk):
                event(directory, 'STARTED', run_id=run_id, sample_id=q['sample_id'], repeat=item['repeat'],
                      public_fingerprint=fingerprint(q))
            done = 0
            try:
                if callable(generate_many):
                    results = generate_many(questions_chunk, stage='formal', repeats=[i['repeat'] for i in chunk])
                    if len(results) != len(chunk):
                        raise UnknownAfterDispatch('BATCH_RESULT_COUNT_MISMATCH')
                else:
                    results = [backend.generate(questions_chunk[0], stage='formal', repeat=chunk[0]['repeat'])]
                failed = 0
                for q, item, result in zip(questions_chunk, chunk, results):
                    if isinstance(result, BaseException):
                        unknown(q, item['repeat'], result)
                        failed += 1
                    else:
                        save_result(q, item['repeat'], result, started)
                        event(directory, 'SAVED', run_id=run_id, sample_id=q['sample_id'], repeat=item['repeat'])
                        new += 1
                    done += 1
                unknown_items += failed
                if failed == len(chunk):
                    raise UnknownAfterDispatch('WHOLE_BATCH_FAILED: ' + repr(results[0])[:300])
            except Exception as exc:
                for q, item in list(zip(questions_chunk, chunk))[done:]:
                    unknown(q, item['repeat'], exc)
                raise UnknownAfterDispatch('UNKNOWN_AFTER_DISPATCH: no retry; inspect atomic raw/events') from exc
        if unknown_items:
            return dict(status='INCOMPLETE_UNKNOWN', run_id=run_id, saved=len(saved) + new, new_generations=new, skipped=len(saved),
                        unknown=unknown_items, note='UNKNOWN items are never retried automatically; reconcile them explicitly')
        return dict(status='COMPLETE', run_id=run_id, saved=len(saved) + new, new_generations=new, skipped=len(saved))
