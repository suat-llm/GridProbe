"""CPU plan check for the maze runs queued 2026-11-02 (jobs 9c/9d/9e): for every planned run, the formal config gate loads
(load_execution_config: run-scope, model entry, config sha), the runner plan is built exactly as run_model.py --mode real would
(thinking -> stability repeats), and the per-request generation budget is derived as the vLLM backend does
(config max_tokens_by_task[task] else question max_new_tokens[decode_kind]). Writes maze-v11/plan-check-v2.json."""
import json, sys, collections
from pathlib import Path
CODE = Path('/path/to/gridprobe-workdir/maze-v11/code'); sys.path.insert(0, str(CODE))
import os; os.chdir(CODE)
from runtime.local_runner import load_execution_config
from runtime.analysis import load_task
from runtime.run_plan import build_run_plan
R = '/path/to/gridprobe-workdir'
FT, P12, BASE = R + '/formal-config-maze-v11-ft', R + '/formal-config-maze-v11-p12', R + '/formal-config-maze-v11'
M12M = 'img_warehouse_line,img_warehouse_line_ruler,text,text_ruler'
RUNS = [  # run id, config root, model, task, conditions
 ('mz-FR2-M12-main', FT, 'ft11/Qwen3-VL-8B-Thinking-R2', 'M12', M12M), ('mz-FR2-M3', FT, 'ft11/Qwen3-VL-8B-Thinking-R2', 'M3', None),
 ('mz-FR2-M4-img', FT, 'ft11/Qwen3-VL-8B-Thinking-R2', 'M4', 'image_ruler'), ('mz-FR2-M4-txt', FT, 'ft11/Qwen3-VL-8B-Thinking-R2', 'M4', 'text_ruler')]
for k, m in (('FIA', 'ft11/Qwen3-VL-8B-Instruct-A'), ('FIB', 'ft11/Qwen3-VL-8B-Instruct-B')):
    RUNS += [(f'mz-{k}-M12-main', FT, m, 'M12', M12M), (f'mz-{k}-M3', FT, m, 'M3', None), (f'mz-{k}-M4', FT, m, 'M4', None)]
RUNS += [(f'mz-I32-{t}', BASE, 'Qwen/Qwen3-VL-32B-Instruct', t, None) for t in ('M12', 'M3', 'M4', 'M0')]
for k, m in (('Q8T', 'Qwen/Qwen3-8B:thinking'), ('Q8N', 'Qwen/Qwen3-8B:nothink')):
    RUNS += [(f'mz-{k}-M0-txt', P12, m, 'M0', 'text'), (f'mz-{k}-M3-txt', P12, m, 'M3', 'text'), (f'mz-{k}-M4-txt', P12, m, 'M4', 'text_ruler')]
RUNS += [('mz-IVL-M0-wl', P12, 'OpenGVLab/InternVL3_5-8B-HF', 'M0', 'img_warehouse_line'), ('mz-IVL-M0-txt', P12, 'OpenGVLab/InternVL3_5-8B-HF', 'M0', 'text'),
         ('mz-IVL-M12-main', P12, 'OpenGVLab/InternVL3_5-8B-HF', 'M12', M12M), ('mz-IVL-M3', P12, 'OpenGVLab/InternVL3_5-8B-HF', 'M3', None),
         ('mz-IVL-M4', P12, 'OpenGVLab/InternVL3_5-8B-HF', 'M4', None),
         ('mz-MCP-M0-main', P12, 'openbmb/MiniCPM-V-4_6', 'M0', 'img_warehouse_line,text'), ('mz-MCP-M12-main', P12, 'openbmb/MiniCPM-V-4_6', 'M12', M12M),
         ('mz-MCP-M3', P12, 'openbmb/MiniCPM-V-4_6', 'M3', None), ('mz-MCP-M4', P12, 'openbmb/MiniCPM-V-4_6', 'M4', None)]
tasks = {}; out = []; ok = True
for rid, root, mid, task, conds in RUNS:
    if task not in tasks: tasks[task] = load_task(task)
    qs, index, _ = tasks[task]; by = {q['sample_id']: q for q in qs}
    _, _, cfg = load_execution_config(root, model_id=mid, task=task)
    stab = cfg.get('decode_kind') == 'thinking'
    plan = build_run_plan(task, qs, index, model=mid, conditions=conds.split(',') if conds else None, stability=stab)
    kind = cfg['decode_kind']; budgets = collections.Counter(int((cfg.get('max_tokens_by_task') or {}).get(task, by[i['sample_id']]['max_new_tokens'][kind])) for i in plan['items'])
    conds_seen = sorted({by[i['sample_id']]['condition']['name'] for i in plan['items']})
    text_only_ok = cfg['model_role'] != 'pure_text' or all(not by[i['sample_id']]['images'] for i in plan['items'])
    row = dict(run=rid, model=mid, root=root.split('/')[-1], task=task, conditions=conds_seen, unique=plan['unique_question_count'], requests=plan['request_count'],
               decode_kind=kind, role=cfg['model_role'], tp=cfg['tensor_parallel_size'], max_model_len=cfg['max_model_len'], budgets=dict(budgets),
               generation=cfg.get('generation'), text_only_ok=text_only_ok, fingerprint=cfg['fingerprint'][:12])
    ok &= text_only_ok and max(budgets) + 0 <= cfg['max_model_len']
    out.append(row); print(json.dumps({k: row[k] for k in ('run', 'conditions', 'unique', 'requests', 'decode_kind', 'tp', 'max_model_len', 'budgets', 'text_only_ok')}))
Path('/path/to/gridprobe-workdir/maze-v11/plan-check-v2.json').write_text(json.dumps(dict(ok=bool(ok), runs=out), indent=1, ensure_ascii=False, default=str) + '\n')
print('OK' if ok else 'PROBLEM', 'unique total', sum(r['unique'] for r in out), 'requests total', sum(r['requests'] for r in out))
