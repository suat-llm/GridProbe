#!/usr/bin/env python3
"""vLLM throughput probe for planning: the 5 smoke questions of one experiment, sent N times each in one
batch (distinct seeds per copy, prefix caching off so copies do not flatter the numbers).
Writes only the probe summary JSON; no benchmark records, no run directory.
Usage: python scripts/vllm_throughput_probe.py --config-root C --model M --task E0 --list vlm --copies 8 --out FILE
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('--config-root', '--model', '--task', '--list', '--out'):
        p.add_argument(name, required=True)
    p.add_argument('--copies', type=int, required=True)
    a = p.parse_args()
    from runtime.local_runner import load_execution_config
    from runtime.analysis import load_task
    from runtime.vllm_backend import VLLMBackend
    config_root, _, config = load_execution_config(a.config_root, model_id=a.model, task=a.task)
    if config.get('backend') != 'vllm':
        raise ValueError('VLLM_CONFIG_REQUIRED')
    ids = [r['sample_id'] for r in json.loads((ROOT / f'configs/smoke/{a.task}-{a.list}.json').read_text())['items']]
    questions, _, _ = load_task(a.task); by_id = {q['sample_id']: q for q in questions}
    batch = [by_id[s] for _ in range(a.copies) for s in ids]
    repeats = [c for c in range(a.copies) for _ in ids]
    backend = VLLMBackend(dict(config, enable_prefix_caching=False), config_root / 'run-scope.json', tempfile.mkdtemp())
    t = time.monotonic(); backend.load(); load_seconds = time.monotonic() - t
    t = time.monotonic(); results = backend.generate_many(batch, stage='probe', repeats=repeats); wall = time.monotonic() - t
    out_tokens = sum(r['output_tokens'] for r in results); in_tokens = sum(r['input_tokens'] for r in results)
    summary = dict(model=a.model, task=a.task, sample_list=a.list, copies=a.copies, requests=len(results),
                   gpus=os.environ.get('CUDA_VISIBLE_DEVICES'), tensor_parallel_size=config.get('tensor_parallel_size'),
                   load_seconds=round(load_seconds, 1), wall_seconds=round(wall, 1), output_tokens=out_tokens, input_tokens=in_tokens,
                   output_tokens_per_second=round(out_tokens / wall, 1), requests_per_hour=round(len(results) / wall * 3600, 1),
                   mean_output_tokens=round(out_tokens / len(results)), max_output_tokens=max(r['output_tokens'] for r in results),
                   truncated=sum(bool(r['truncated']) for r in results), prompt_length_matches_hf=sum(bool(r['prompt_length_matches_hf']) for r in results),
                   engine=backend.engine_args, vllm_version=backend.vllm_version, note='planning probe on smoke questions only; not benchmark data')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: summary[k] for k in ('model', 'task', 'requests', 'wall_seconds', 'output_tokens_per_second', 'mean_output_tokens', 'truncated')}))


if __name__ == '__main__':
    main()
