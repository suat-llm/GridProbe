#!/usr/bin/env python3
"""HF vs vLLM on identical smoke questions: same model identity/revision, same prompts, two engines.

Usage: python scripts/vllm_validation_report.py <runs/smoke> <runs/vllm-smoke> [--probes DIR] [--margins DIR] [--out reports/vllm]
Reads run directories only; writes validation.md / validation.json (and probe table if --probes).
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.workflow import load
from runtime.records import load_responses
from runtime.schemas import parse_response, score


def headline(task, s):
    if task == 'E0': return dict(success=s['success'])
    if task == 'E12': return dict(object=s['object'], position=s['position'])
    if task == 'E3': return dict(start=s['start'], type=s['type'], end=s['end'])
    m = s['e4_observed_prefix']; return dict(start=int(m['start_ok']), final=m['diagnostic_final_exact'])


def records(directory):
    return {r['sample_id']: r for r in load_responses(directory, 'real') if r['repeat'] == 0}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('hf'); p.add_argument('vllm'); p.add_argument('--probes'); p.add_argument('--margins'); p.add_argument('--out', default='reports/vllm')
    a = p.parse_args(); hf_root, v_root, out = Path(a.hf), Path(a.vllm), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tasks = {}; rows = []; per_model = defaultdict(lambda: defaultdict(int))
    for vdir in sorted(d for d in v_root.iterdir() if (d / 'run-manifest.json').exists()):
        vm = json.loads((vdir / 'run-manifest.json').read_text()); task = vm['plan']['task']; model = vm['model_id']
        hdir = hf_root / ('smoke-' + vdir.name[len('vsmoke-'):])
        if not (hdir / 'run-manifest.json').exists():
            rows.append(dict(model=model, task=task, error='HF_SMOKE_RUN_MISSING')); continue
        hm = json.loads((hdir / 'run-manifest.json').read_text())
        if hm['model_id'] != model or hm['revision'] != vm['revision']:
            rows.append(dict(model=model, task=task, error='MODEL_IDENTITY_MISMATCH')); continue
        if task not in tasks: tasks[task] = load(task)
        pub, ix, truth = tasks[task]; h_recs, v_recs = records(hdir), records(vdir)
        thinking = vm['model_configuration'].get('decode_kind') == 'thinking'
        c = defaultdict(int); c['items'] = len(set(h_recs) & set(v_recs)); c['missing'] = len(set(h_recs) ^ set(v_recs))
        if not c['items']:
            rows.append(dict(model=model, task=task, error='NO_COMMON_ITEMS (HF %d, vLLM %d)' % (len(h_recs), len(v_recs)))); continue
        for sid in sorted(set(h_recs) & set(v_recs)):
            h, v = h_recs[sid], v_recs[sid]
            ph, pv = parse_response(h), parse_response(v)
            sh, sv = headline(task, score(task, truth[sid], ix[sid], h)), headline(task, score(task, truth[sid], ix[sid], v))
            c['same_final_text'] += int((h.get('final') or '').strip() == (v.get('final') or '').strip())
            c['same_answer'] += int(ph['answer'] == pv['answer'])
            c['same_scores'] += int(sh == sv)
            for k in sh: c['hf_' + k] += sh[k]; c['vllm_' + k] += sv[k]
            c['hf_parsed'] += int(ph['answer'] is not None); c['vllm_parsed'] += int(pv['answer'] is not None)
            c['hf_truncated'] += int(bool(h.get('truncated'))); c['vllm_truncated'] += int(bool(v.get('truncated')))
            c['hf_tokens'] += h.get('output_tokens') or 0; c['vllm_tokens'] += v.get('output_tokens') or 0
            c['same_input_tokens'] += int(h.get('input_tokens') == v.get('input_tokens'))
            c['vllm_prompt_matches_hf_processor'] += int(bool(v.get('prompt_length_matches_hf')))
        rows.append(dict(model=model, task=task, thinking=thinking, **c))
        for k, val in c.items(): per_model[model][k] += val
        per_model[model]['thinking'] = int(thinking)
    lines = ['# HF vs vLLM on the smoke questions', '',
             'Same model, revision, prompt and image; only the inference engine differs. Non-thinking models decode greedily,',
             'so identical text is expected up to bf16 kernel differences; thinking models sample (different random streams),',
             'so only aggregate agreement is meaningful at 5 items per experiment.', '',
             '| model | items | same final text | same answer | same scores | parsed HF/vLLM | truncated HF/vLLM | mean tokens HF/vLLM | same prompt tokens |',
             '|---|---|---|---|---|---|---|---|---|']
    for model, c in sorted(per_model.items()):
        n = c['items'] or 1
        lines.append(f"| {model}{' (thinking)' if c['thinking'] else ''} | {c['items']} | {c['same_final_text']} | {c['same_answer']} | {c['same_scores']} | "
                     f"{c['hf_parsed']}/{c['vllm_parsed']} | {c['hf_truncated']}/{c['vllm_truncated']} | {round(c['hf_tokens'] / n)}/{round(c['vllm_tokens'] / n)} | "
                     f"{c['same_input_tokens']} (vLLM vs its HF processor: {c['vllm_prompt_matches_hf_processor']}) |")
    lines += ['', '## Per experiment', '', '| model | task | items | same answer | same scores | HF correct | vLLM correct |', '|---|---|---|---|---|---|---|']
    for r in rows:
        if 'error' in r: lines.append(f"| {r['model']} | {r['task']} | – | {r['error']} | | | |"); continue
        keys = [k[3:] for k in r if k.startswith('hf_') and k[3:] not in ('parsed', 'truncated', 'tokens')]
        hf_cells = ', '.join('%s %s' % (k, r['hf_' + k]) for k in keys)
        v_cells = ', '.join('%s %s' % (k, r['vllm_' + k]) for k in keys)
        lines.append(f"| {r['model']} | {r['task']} | {r['items']} | {r['same_answer']} | {r['same_scores']} | {hf_cells} | {v_cells} |")
    probes = []
    if a.probes and Path(a.probes).exists():
        probes = [json.loads(f.read_text()) for f in sorted(Path(a.probes).glob('*.json'))]
        lines += ['', '## Throughput probes (smoke questions × copies, one batch, prefix caching off)', '',
                  '| model | task | GPUs (TP) | requests | wall s | output tok/s | mean tokens | requests/h | truncated |', '|---|---|---|---|---|---|---|---|---|']
        for pr in probes:
            lines.append(f"| {pr['model']} | {pr['task']} | {pr['gpus']} ({pr['tensor_parallel_size']}) | {pr['requests']} | {pr['wall_seconds']} | "
                         f"{pr['output_tokens_per_second']} | {pr['mean_output_tokens']} | {pr['requests_per_hour']} | {pr['truncated']} |")
    margins = []
    if a.margins and Path(a.margins).exists():
        margins = [json.loads(f.read_text()) for f in sorted(Path(a.margins).glob('*.json'))]
        lines += ['', '## Greedy divergences: HF log-prob gap at the first differing token (scripts/vllm_divergence_margin.py)', '',
                  'gap = log p_HF(HF token) - log p_HF(vLLM token), teacher-forced in HF on the shared prefix. bf16 logits move in steps of',
                  'about 0.125 at these magnitudes, so |gap| <= 0.5 is a near-tie; "HF prefers vLLM token" counts divergences where HF\'s own',
                  'full forward pass ranks the vLLM token first (HF incremental decoding and HF prefill disagree there too).', '',
                  '| model | items compared | differing | median abs gap | max abs gap | abs gap <= 0.5 | HF prefers vLLM token |', '|---|---|---|---|---|---|---|']
        for m in margins:
            div = [r for r in m['rows'] if r['kind'] == 'DIVERGE']
            lines.append(f"| {m['model']} | {m['compared_items']} | {m['differing_items']} | {m['median_abs_gap']} | {m['max_abs_gap']} | "
                         f"{sum(abs(r['gap']) <= 0.5 for r in div)}/{len(div)} | {sum(r['teacher_forced_top'] == r['vllm_token'] for r in div)}/{len(div)} |")
    (out / 'validation.md').write_text('\n'.join(lines) + '\n')
    (out / 'validation.json').write_text(json.dumps(dict(rows=rows, per_model=per_model, probes=probes, margins=[{k: v for k, v in m.items() if k != 'rows'} for m in margins]), ensure_ascii=False, indent=1))
    print(json.dumps(dict(report=str(out / 'validation.md'), runs=len(rows), probes=len(probes), margins=len(margins))))


if __name__ == '__main__':
    main()
