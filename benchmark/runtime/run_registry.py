"""Read-only discovery and per-run progress; registration follows owned manifests.

No model imports, dispatch, recovery writes, or cross-run response aggregation.
Paths inside the benchmark root are persisted relatively for portable copies.
"""
from pathlib import Path

from .common import TASKS, read_json, read_jsonl, write_json
from .records import load_responses

REGISTRY = 'runs/registry.json'
TERMINAL = ('COMPLETED', 'TRUNCATED', 'REFUSAL')


def _path(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _portable(root, path):
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def _manifest(directory):
    path = directory / 'run-manifest.json'
    if not path.is_file():
        raise ValueError('RUN_MANIFEST_REQUIRED:' + str(directory))
    manifest = read_json(path)
    plan = manifest.get('plan', {})
    if (manifest.get('source') != 'real' or manifest.get('execution_enabled') is not True
            or not isinstance(manifest.get('run_id'), str) or not manifest['run_id']
            or not manifest.get('model_id') or plan.get('task') not in TASKS
            or plan.get('model_id') != manifest['model_id']
            or not isinstance(plan.get('items'), list)):
        raise ValueError('INVALID_OWNED_RUN_MANIFEST:' + str(path))
    return manifest


def register_run(root, directory):
    """Persist an explicit active pointer after creating its owned manifest.

    Called by future gated execution only. Discovery/status never registers runs.
    """
    import fcntl
    root = Path(root).expanduser().resolve()
    directory = _path(root, directory)
    manifest = _manifest(directory)
    registry_path = root / REGISTRY
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    # Workers on separate GPU groups register concurrently; serialize the read-modify-write.
    with (registry_path.parent / '.registry.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        registry = read_json(registry_path) if registry_path.exists() else {}
        directories = {_path(root, p) for p in registry.get('run_directories', [])}
        directories.add(directory)
        roots = {_path(root, p) for p in registry.get('output_roots', [])}
        roots.add(directory.parent)
        registry = dict(version=1, run_directories=[_portable(root, p) for p in sorted(directories)],
                        output_roots=[_portable(root, p) for p in sorted(roots)],
                        active_run_directory=_portable(root, directory))
        write_json(registry_path, registry)
    return dict(run_id=manifest['run_id'], directory=str(directory), registry=str(registry_path))


def _counts(expected, saved):
    missing = sorted(expected - saved)
    return dict(planned=len(expected), saved=len(saved), missing=len(missing),
                missing_sample_ids=missing,
                status='RESPONSES_SAVED' if expected and not missing else 'PARTIAL' if saved else 'NOT_RUN')


def run_status(directory, *, global_scope=None):
    """Report terminal atomic records and event evidence without reconciliation."""
    directory = Path(directory).resolve()
    manifest = _manifest(directory)
    plan = manifest['plan']
    task = plan['task']
    expected = set()
    for item in plan['items']:
        identity = item.get('sample_id'), item.get('repeat')
        if (item.get('task') != task or not isinstance(identity[0], str)
                or type(identity[1]) is not int or identity[1] not in (0, 1, 2)):
            raise ValueError('INVALID_REQUEST_IDENTITY')
        if identity in expected:
            raise ValueError('DUPLICATE_REQUEST_IDENTITY')
        expected.add(identity)
    inputs = {(i.get('sample_id'), i.get('repeat')) for i in manifest.get('inputs', [])}
    if inputs != expected or len(inputs) != len(manifest.get('inputs', [])):
        raise ValueError('MANIFEST_INPUT_IDENTITY_MISMATCH')
    input_rows = {(i.get('sample_id'), i.get('repeat')): i for i in manifest['inputs']}
    saved = set()
    for repeat in (0, 1, 2):
        location = directory if repeat == 0 else directory / f'repeat-{repeat}'
        for row in load_responses(location, 'real'):
            identity = row.get('sample_id'), row.get('repeat')
            if (identity not in expected or row.get('repeat') != repeat
                    or row.get('run_id') != manifest['run_id'] or row.get('model_id') != manifest['model_id']
                    or row.get('revision') != manifest.get('revision')):
                raise ValueError('SAVED_RECORD_IDENTITY_MISMATCH')
            entry = input_rows[identity]
            if (('public_fingerprint' in entry and row.get('input_fingerprint') != entry['public_fingerprint'])
                    or ('protocol_id' in entry and row.get('input_manifest_version') != entry['protocol_id'])):
                raise ValueError('SAVED_INPUT_IDENTITY_MISMATCH')
            if identity in saved:
                raise ValueError('DUPLICATE_SAVED_IDENTITY')
            if row.get('response_status') not in TERMINAL:
                raise ValueError('NONTERMINAL_SAVED_RECORD')
            saved.add(identity)
    repeats = {str(r): _counts({s for s, n in expected if n == r}, {s for s, n in saved if n == r})
               for r in (0, 1, 2)}
    stability = dict(planned=sum(repeats[str(r)]['planned'] for r in (1, 2)),
                     saved=sum(repeats[str(r)]['saved'] for r in (1, 2)),
                     missing=sum(repeats[str(r)]['missing'] for r in (1, 2)),
                     missing_requests=[dict(sample_id=s, repeat=n) for s, n in sorted(expected - saved) if n])
    stability['status'] = ('NOT_PLANNED' if not stability['planned'] else 'RESPONSES_SAVED'
                           if not stability['missing'] else 'PARTIAL' if stability['saved'] else 'NOT_RUN')
    event_path = directory / 'events.jsonl'
    events = read_jsonl(event_path) if event_path.exists() else []
    states = {}
    for row in events:
        if row.get('event') in ('STARTED', 'SAVED', 'UNKNOWN'):
            identity = row.get('sample_id'), row.get('repeat')
            if identity not in expected or row.get('run_id', manifest['run_id']) != manifest['run_id']:
                raise ValueError('EVENT_PLAN_IDENTITY_MISMATCH')
            states[identity] = row['event']
    pending = [identity for identity, state in states.items()
               if state in ('STARTED', 'UNKNOWN') and identity not in saved]
    if any(identity not in saved for identity, state in states.items() if state == 'SAVED'):
        pending.extend(identity for identity, state in states.items() if state == 'SAVED' and identity not in saved)
    dispatch = ('UNKNOWN_AFTER_DISPATCH' if pending else 'RESPONSES_SAVED' if expected and saved == expected
                else 'PARTIAL' if saved else 'NOT_RUN')
    # A manifest records historical authorization, never proof of current dispatch.
    scope = global_scope or {}
    stopped = scope.get('runtime_enabled') is False or scope.get('stop_requested') is True or scope.get('user_stop') is True
    config_root = manifest.get('config_root')
    if config_root:
        scope_path = _path(directory, config_root) / 'run-scope.json'
        if scope_path.exists():
            run_scope = read_json(scope_path)
            stopped = stopped or run_scope.get('runtime_enabled') is False or run_scope.get('stop_requested') is True or run_scope.get('user_stop') is True
    observed = dispatch
    if stopped:
        dispatch = 'STOPPED_BY_SCOPE'
    complete = bool(expected) and saved == expected
    return dict(directory=str(directory), manifest=str(directory / 'run-manifest.json'),
                run_id=manifest['run_id'], model_id=manifest['model_id'], revision=manifest.get('revision'), task=task,
                main=repeats['0'], stability=stability, repeats=repeats,
                planned_requests=len(expected), saved_requests=len(saved), missing_requests=len(expected - saved),
                raw_status='RESPONSES_SAVED' if complete else 'PARTIAL' if saved else 'NOT_RUN',
                status='RESPONSES_SAVED' if complete else dispatch,
                dispatch_status=dispatch, observed_dispatch_status=observed,
                unknown_after_dispatch=[dict(sample_id=s, repeat=r) for s, r in sorted(set(pending))],
                analysis_status='NOT_CHECKED', formal_accuracy=None)


def discover_runs(root, *, output_roots=None, run_directory=None):
    """List each owned run separately; select only explicit or persisted paths.

    Configured roots may be declared as output_root/output_roots in run-scope.json.
    Invalid manifests stay visible with an error, rather than hiding run folders.
    """
    root = Path(root).expanduser().resolve()
    registry_path = root / REGISTRY
    registry = read_json(registry_path) if registry_path.exists() else {}
    scope_path = root / 'configs/run-scope.json'
    scope = read_json(scope_path) if scope_path.exists() else {}
    roots = {_path(root, p) for p in (output_roots or [])}
    roots.add(root / 'runs/formal')
    roots.update(_path(root, p) for p in registry.get('output_roots', []))
    roots.update(_path(root, p) for p in scope.get('output_roots', []))
    if scope.get('output_root'):
        roots.add(_path(root, scope['output_root']))
    directories = {_path(root, p) for p in registry.get('run_directories', [])}
    selected_value = run_directory if run_directory is not None else registry.get('active_run_directory')
    selected = _path(root, selected_value) if selected_value is not None else None
    if run_directory is not None:
        _manifest(selected)
    if selected is not None:
        directories.add(selected)
    for output_root in roots:
        if (output_root / 'run-manifest.json').exists():
            directories.add(output_root)
        directories.update(p.parent.resolve() for p in output_root.rglob('run-manifest.json'))
    runs = []
    for directory in sorted(directories):
        try:
            row = run_status(directory, global_scope=scope)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            row = dict(directory=str(directory), status='INVALID_RUN', error=str(exc), analysis_status='NOT_CHECKED')
        runs.append(row)
    return dict(runs=runs, active_run_directory=str(selected) if selected is not None else None,
                active_run=next((r for r in runs if r['directory'] == str(selected)), None),
                selection_policy='explicit directory or persisted active pointer; never sum across runs',
                discovery_roots=[str(p) for p in sorted(roots)],
                global_dispatch_status='STOPPED_BY_SCOPE' if scope.get('runtime_enabled') is False else 'NOT_ASSERTED')
