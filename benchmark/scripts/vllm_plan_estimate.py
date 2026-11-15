#!/usr/bin/env python3
"""Formal-run size and time estimate for planning (reads data, smoke records and throughput probes only; runs nothing).
Requests follow run_plan: VLMs get every condition, text-only models only the text conditions of E0/E3/E4 (no E1/E2,
guide 2.5); thinking models add repeats 1 and 2 on the md5-selected 10% (STABILITY_RULE). Mean output tokens per task
come from the 10 smoke records (HF + vLLM, repeat 0). Hours = requests x mean tokens / output tok/s of the same model's
probe with the closest mean length (500 tok/s instruct / 600 thinking assumed when a model has no probe).
Probe batches were 40-100 requests, so long-tail outputs weigh on them: treat the hours as conservative.
Usage: python scripts/vllm_plan_estimate.py OUT.json
"""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, '.')
from runtime.analysis import load_task
from runtime.records import load_responses
from runtime.run_plan import stability_selected
MODELS = [  # model id, slug, role, decode, TP
 ('Qwen/Qwen3-VL-8B-Instruct', 'Qwen--Qwen3-VL-8B-Instruct', 'vlm', 'instruct', 1),
 ('Qwen/Qwen3-VL-8B-Thinking', 'Qwen--Qwen3-VL-8B-Thinking', 'vlm', 'thinking', 2),
 ('Qwen/Qwen3-8B:nothink', 'Qwen--Qwen3-8B_nothink', 'pure_text', 'instruct', 1),
 ('Qwen/Qwen3-8B:thinking', 'Qwen--Qwen3-8B_thinking', 'pure_text', 'thinking', 2),
 ('OpenGVLab/InternVL3_5-8B-HF', 'OpenGVLab--InternVL3_5-8B-HF', 'vlm', 'instruct', 1),
 ('openbmb/MiniCPM-V-4_6', 'openbmb--MiniCPM-V-4_6', 'vlm', 'instruct', 1),
 ('Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen--Qwen2.5-VL-7B-Instruct', 'vlm', 'instruct', 1),
 ('Qwen/Qwen3.5-9B:nothink', 'Qwen--Qwen3.5-9B_nothink', 'vlm', 'instruct', 2),
 ('google/gemma-4-E4B-it', 'google--gemma-4-E4B-it', 'vlm', 'instruct', 1),
 ('zai-org/GLM-4.1V-9B-Thinking', 'zai-org--GLM-4.1V-9B-Thinking', 'vlm', 'thinking', 2)]
TASKS = ('E0', 'E3', 'E4', 'E12')
counts = {}
for t in TASKS:
    qs = load_task(t)[0]
    text = [q for q in qs if q['condition']['modality'] == 'text']
    counts[t] = dict(all=len(qs), all_stab=sum(stability_selected(q['sample_id']) for q in qs),
                     text=len(text), text_stab=sum(stability_selected(q['sample_id']) for q in text))
print('counts', counts)
probes = {(p['model'], p['task']): p for p in (json.loads(f.read_text()) for f in Path('reports/vllm/throughput').glob('*.json'))}
out = []
for mid, slug, role, kind, tp in MODELS:
    rowt = {}
    for t in TASKS:
        if role == 'pure_text' and t == 'E12': continue
        c = counts[t]; n = c['text' if role == 'pure_text' else 'all']; s = c['text_stab' if role == 'pure_text' else 'all_stab']
        calls = n + (2 * s if kind == 'thinking' else 0)
        toks = []
        for root, pre in (('runs/smoke', 'smoke-'), ('runs/vllm-smoke', 'vsmoke-')):
            d = Path(root) / f'{pre}{slug}-{t}'
            toks += [r['output_tokens'] for r in load_responses(d, 'real') if r['repeat'] == 0]
        mean = statistics.mean(toks); cap = sum(x >= (32768 if t == 'E0' else 16384) for x in toks) if kind == 'thinking' else sum(x >= 1024 for x in toks)
        own = [p for (m, _), p in probes.items() if m == mid]
        pr = probes.get((mid, t)) or (min(own, key=lambda p: abs(p['mean_output_tokens'] - mean)) if own else None)
        rate = pr['output_tokens_per_second'] if pr else (500.0 if kind == 'instruct' else 600.0)
        hours = calls * mean / rate / 3600
        rowt[t] = dict(calls=calls, mean_tokens=round(mean), at_cap=f'{cap}/{len(toks)}', rate=rate, rate_src=(pr['task'] if pr else 'assumed'), hours=round(hours, 2))
    tot_calls = sum(v['calls'] for v in rowt.values()); tot_h = sum(v['hours'] for v in rowt.values())
    out.append(dict(model=mid, kind=kind, role=role, tp=tp, tasks=rowt, calls=tot_calls, hours=round(tot_h, 2), gpu_hours=round(tot_h * tp, 2)))
    print(f"{mid:32s} {kind:8s} TP{tp} calls={tot_calls:5d} est_h={tot_h:6.2f} gpu_h={tot_h*tp:6.2f} | " +
          ' | '.join(f"{t} {v['calls']}x{v['mean_tokens']}tok cap {v['at_cap']} @{v['rate']}({v['rate_src']}) {v['hours']}h" for t, v in rowt.items()))
print('TOTAL calls', sum(o['calls'] for o in out), 'gpu_h', round(sum(o['gpu_hours'] for o in out), 1))
json.dump(dict(counts=counts, models=out), open(sys.argv[1], 'w'), indent=1)
