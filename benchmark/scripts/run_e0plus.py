#!/usr/bin/env python3
"""Run E0-plus (board shown again every 3 actions) for one model and one input condition.
Real runs go through the frozen run gate and backends: --config-root holds run-scope.json (E0 allowed, model allowed,
stop_requested false). --mock {solver,random} uses an offline fake model instead (no model call; for testing the loop).
Usage: run_e0plus.py --model M --condition img_warehouse_line|text --run-id ID --output-root DIR [--config-root CFG]
                     [--levels case,case,...] [--mock solver|random] [--max-turn-batches N]
"""
import argparse, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from runtime.common import read_json
from runtime import e0plus


class MockBackend:
    """solver: answers the next 3 actions of a fresh optimal solution from the shown position; random: 1-3 random letters."""
    def __init__(self, kind): self.kind = kind; self.rng = random.Random(0)
    def generate_many(self, qs, stage, repeats):
        out = []
        for q in qs:
            if self.kind == 'random':
                acts = ''.join(self.rng.choice('UDLR') for _ in range(self.rng.randint(1, 3)))
            else:
                rows = q['prompt'].split('```\n')[1].split('\n```')[0].split('\n') if '```' in q['prompt'] else None
                from soko_engine import Level
                L = Level(rows); _, ref = L.solve(limit=400000); acts = (ref or 'U')[:7]
            final = json.dumps({'actions': acts})
            out.append(dict(model_id='MOCK', revision=None, response_status='COMPLETED', independent_final=True, final=final, final_text=final,
                            raw=final, output_tokens=5, input_tokens=None))
        return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--model', required=True); a.add_argument('--condition', required=True, choices=sorted(e0plus.CONDITIONS))
    a.add_argument('--run-id', required=True); a.add_argument('--output-root', required=True); a.add_argument('--config-root')
    a.add_argument('--levels'); a.add_argument('--mock', choices=['solver', 'random']); a.add_argument('--max-turn-batches', type=int)
    a.add_argument('--actions-per-turn', type=int, default=3, choices=[3, 5, 7], help='at most K actions per turn (v0.10: 3, 5 or 7)')
    a = a.parse_args()
    directory = Path(a.output_root) / a.run_id
    sample_ids = a.levels.split(',') if a.levels else None
    if a.mock:
        if a.mock == 'solver' and a.condition not in ('text', 'text_current'): raise SystemExit('MOCK_SOLVER_NEEDS_TEXT_CONDITION')
        cfg = dict(model_id='MOCK-' + a.mock, revision=None, batch_size=64); backend = MockBackend(a.mock); check = lambda: None
    else:
        from runtime.local_runner import load_execution_config, execution_gate
        from runtime.model_backends import create_backend
        config_root, _, cfg = load_execution_config(a.config_root, model_id=a.model, task='E0')
        directory.mkdir(parents=True, exist_ok=True)
        backend = create_backend(cfg, scope_path=Path(config_root) / 'run-scope.json', metadata_root=directory)
        if callable(getattr(backend, 'load', None)): backend.load()
        check = lambda: execution_gate(read_json(Path(config_root) / 'run-scope.json'), model_id=a.model, task='E0')
    result = e0plus.run(cfg, backend, condition=a.condition, run_id=a.run_id, directory=directory, config_root=a.config_root,
                        scope_check=check, sample_ids=sample_ids, max_turn_batches=a.max_turn_batches, k=a.actions_per_turn)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
