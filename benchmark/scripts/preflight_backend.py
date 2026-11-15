#!/usr/bin/env python3
"""Adapter preflight: load one configured model and answer one public question.

Writes only to --out (a scratch directory, never a run directory); the result is
not a benchmark record. Requires the same explicit config root and gates as real runs.
Usage: python scripts/preflight_backend.py --config-root C --model M --task E12 --sample-id S --out DIR
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('--config-root', '--model', '--task', '--sample-id', '--out'):
        p.add_argument(name, required=True)
    a = p.parse_args()
    from runtime.local_runner import load_execution_config
    from runtime.model_backends import create_backend
    from runtime.analysis import load_task
    from runtime.schemas import parse_response, score
    config_root, _, config = load_execution_config(a.config_root, model_id=a.model, task=a.task)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    questions, index, truth = load_task(a.task); q = {x['sample_id']: x for x in questions}[a.sample_id]
    backend = create_backend(config, scope_path=config_root / 'run-scope.json', metadata_root=out)
    t = time.monotonic(); backend.load(); load_seconds = time.monotonic() - t
    r = backend.generate(q, stage='preflight', repeat=0)
    parsed = parse_response(r); s = score(a.task, truth[a.sample_id], index[a.sample_id], r)
    slug = a.model.replace('/', '--').replace(':', '@')
    (out / f'{slug}--{a.sample_id}.json').write_text(json.dumps(dict(r, preflight=True), ensure_ascii=False, indent=1, default=str))
    keep = ('response_status', 'finish_reason', 'output_tokens', 'input_tokens', 'visual_tokens', 'visual_token_source',
            'processed_image_sizes', 'image_grid_thw', 'elapsed_seconds', 'has_native_final_boundary')
    print(json.dumps(dict(model=a.model, sample_id=a.sample_id, load_seconds=round(load_seconds, 1),
                          **{k: r.get(k) for k in keep}, final=(r.get('final') or '')[:300], answer=parsed['answer'],
                          parse_error=parsed['error'], score={k: s.get(k) for k in ('object', 'position', 'invalid')}),
                     ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
