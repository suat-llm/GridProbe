#!/usr/bin/env python3
"""Final analysis of the formal runs (offline; no model calls).

For every (model, experiment): merge the original run with its re-send runs (-rN: items that never received an
answer) and split pieces (-pN: never-dispatched items of a paused run), score with the frozen scorers
(runtime.analysis.analyze, merge mode: every item answered by exactly one run), then build the cross-model tables
(four-tier ladder and comparisons, bootstrap by board, 10,000 replicates) and SVG figures under reports/real/.
Usage: final_analysis.py --roots RUNS_DIR[,RUNS_DIR...] --registry MODELS_JSON[,...] [--tasks E0,E12,E3,E4] [--out FILE]
       [--models ID,ID...] [--no-aggregate | --aggregate-only]   (split one pass over several processes, then aggregate once)
       [--jobs N]   (analyse the selected groups in N worker processes; each writes only its own report directory)
"""
import argparse, json, re, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_order(name, base):
    """Original run first, then re-sends (-r2, -r3, ...), then split pieces (-p1, -p2, ...)."""
    if name == base: return (0, 0)
    m = re.fullmatch(re.escape(base) + r'-([rp])(\d+)', name)
    if not m: raise SystemExit('UNEXPECTED_RUN_NAME: ' + name)
    return (1 if m.group(1) == 'r' else 2, int(m.group(2)))


def run_groups(roots):
    found = defaultdict(list)
    for root in roots:
        for d in sorted(Path(root).glob('formal-*')):
            if (d / 'run-manifest.json').is_file():
                m = json.loads((d / 'run-manifest.json').read_text()); found[(m['model_id'], m['plan']['task'])].append(d)
    groups = {}
    for key, dirs in found.items():
        base = min(dirs, key=lambda d: len(d.name)).name
        groups[key] = sorted(dirs, key=lambda d: run_order(d.name, base))
    return groups


def analyze_group(item):
    (model, task), dirs = item
    from runtime.analysis import analyze
    t0 = time.time()
    cov = analyze('real', task, run_directories=[str(d) for d in dirs])[task]
    return dict(model=model, task=task, runs=[d.name for d in dirs], coverage=cov.get('status'),
                execution_state=cov.get('execution_state'), seconds=round(time.time() - t0, 1))


def load_registry(paths):
    registry = {}
    for path in paths:
        for model, entry in json.loads(Path(path).read_text())['models'].items():
            if entry.get('confirmed') is not True: raise SystemExit('UNCONFIRMED_MODEL_IN_REGISTRY: ' + model)
            registry[model] = dict(role=entry['role'], confirmed=True, family_id=entry.get('family_id'), pairing_id=entry.get('pairing_id'))
    return registry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots', required=True); p.add_argument('--registry', required=True)
    p.add_argument('--tasks', default='E0,E12,E3,E4'); p.add_argument('--out', default=str(ROOT / 'reports/real/final-analysis.json'))
    p.add_argument('--models', help='only these model ids (comma-separated)')
    p.add_argument('--jobs', type=int, default=1, help='worker processes for the per-group analysis')
    g = p.add_mutually_exclusive_group(); g.add_argument('--no-aggregate', action='store_true'); g.add_argument('--aggregate-only', action='store_true')
    a = p.parse_args(); tasks = a.tasks.split(',')
    from runtime.model_aggregation import aggregate_saved_reports
    registry = load_registry(a.registry.split(','))
    groups = run_groups(a.roots.split(','))
    missing = sorted({m for m, t in groups} - set(registry))
    if missing: raise SystemExit('MODELS_WITHOUT_REGISTRY_ENTRY: ' + ', '.join(missing))
    record = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), roots=a.roots.split(','), runs=[], tasks={})
    only = set(a.models.split(',')) if a.models else None
    todo = [(k, v) for k, v in sorted(groups.items(), key=lambda kv: (kv[0][1] != 'E12', kv[0][1], kv[0][0]))
            if k[1] in tasks and not a.aggregate_only and not (only and k[0] not in only)]
    if a.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for f in as_completed([pool.submit(analyze_group, item) for item in todo]):
                record['runs'].append(f.result()); print(json.dumps(record['runs'][-1], ensure_ascii=False), flush=True)
    else:
        for item in todo:
            record['runs'].append(analyze_group(item)); print(json.dumps(record['runs'][-1], ensure_ascii=False), flush=True)
    for task in ([] if a.no_aggregate else tasks):
        s = aggregate_saved_reports(ROOT, task, model_registry=registry)
        record['tasks'][task] = dict(output=s.get('output_directory'), runs=s.get('run_count'), expected_cases=s.get('expected_cases'))
        print(json.dumps({task: record['tasks'][task]}, ensure_ascii=False), flush=True)
    record['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(record, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
