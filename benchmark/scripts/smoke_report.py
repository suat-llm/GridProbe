#!/usr/bin/env python3
"""P0 smoke-test report: for every saved smoke record, the exact rendered prompt,
the raw output, the extracted answer and its score. Offline; reads run directories only.

Usage: python scripts/smoke_report.py <runs/smoke> [--out <dir>]   (default --out: <runs/smoke>/report)
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.workflow import load
from runtime.schemas import parse_response, score
from runtime.records import load_responses

HEADLINE = {'E0': ('success', 'outcome'), 'E12': ('object', 'position'), 'E3': ('type', 'start'), 'E4': ('start', 'strict_final_exact')}


def headline(task, s):
    if task == 'E0': return f"outcome={s['outcome']} success={s['success']}"
    if task == 'E12': return f"object={s['object']} position={s['position']} (E1 / E2)"
    if task == 'E3': return f"start={s['start']} type={s['type']} end={s['end']} consistent={s['consistent']}"
    m = s['e4_observed_prefix']
    tracked = [x for x in m['steps'] if not x['missing']]
    return (f"start={int(m['start_ok'])} length_ok={m['length_ok']} tracked_steps={len(tracked)}/{m['h']} "
            f"new_errors={sum(x['new_error'] for x in tracked)} final_exact={m['diagnostic_final_exact']}")


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('runs'); p.add_argument('--out')
    a = p.parse_args(); runs = Path(a.runs); out = Path(a.out) if a.out else runs / 'report'; out.mkdir(parents=True, exist_ok=True)
    tasks = {}; summary = []; blocks = defaultdict(list)
    for directory in sorted(d for d in runs.iterdir() if (d / 'run-manifest.json').exists()):
        manifest = json.loads((directory / 'run-manifest.json').read_text()); task = manifest['plan']['task']
        if task not in tasks: tasks[task] = load(task)
        pub, ix, truth = tasks[task]; by = {q['sample_id']: q for q in pub}
        records = load_responses(directory, 'real')
        for sub in sorted(directory.glob('repeat-*')): records += load_responses(sub, 'real')
        planned = len(manifest['plan']['items']); parsed = correct = truncated = 0; tokens = []; seconds = []
        for r in sorted(records, key=lambda r: (r['repeat'], r['sample_id'])):
            sid = r['sample_id']; parse = parse_response(r); s = score(task, truth[sid], ix[sid], r)
            parsed += parse['answer'] is not None; truncated += bool(r.get('truncated'))
            key = HEADLINE[task][0]; correct += int(bool(s.get(key))) if task != 'E0' else int(s['success'])
            tokens.append(r.get('output_tokens') or 0); seconds.append(r.get('elapsed_seconds') or 0)
            blocks[(manifest['model_id'], task)].append('\n'.join([
                f"#### {sid} (repeat {r['repeat']}, {by[sid]['condition']['name']})",
                f"- status: {r.get('response_status')}, finish: {r.get('finish_reason')}, output tokens: {r.get('output_tokens')}, "
                f"seconds: {round(r.get('elapsed_seconds') or 0, 1)}, visual tokens: {r.get('visual_tokens')}, processed image: {r.get('processed_image_sizes')}",
                f"- images sent: {by[sid]['images']}",
                f"- extracted answer: `{json.dumps(parse['answer'], ensure_ascii=False)}` (error: {parse['error']})",
                f"- truth: `{json.dumps(truth[sid], ensure_ascii=False)[:400]}`",
                f"- score: {headline(task, s)}",
                '', '<details><summary>rendered prompt (exactly what the model received; image placeholders included)</summary>', '',
                '```text', (r.get('rendered_prompt') or '(not recorded by this backend)'), '```', '</details>', '',
                '<details><summary>raw output</summary>', '', '```text', (r.get('raw') or '')[-6000:], '```', '</details>', '']))
        summary.append(dict(model=manifest['model_id'], task=task, run_id=manifest['run_id'], planned=planned, saved=len(records),
                            parsed=parsed, headline_correct=correct, truncated=truncated,
                            mean_output_tokens=round(sum(tokens) / len(tokens)) if tokens else None,
                            mean_seconds=round(sum(seconds) / len(seconds), 1) if seconds else None,
                            env=manifest['model_configuration'].get('environment', {}).get('transformers')))
    lines = ['# P0 smoke test', '', 'Headline correct = E0 success, E1 object (E12), E3 step type, E4 independent start.', '',
             '| model | task | saved/planned | parsed | headline correct | truncated | mean out tokens | mean s | transformers |', '|---|---|---|---|---|---|---|---|---|']
    for r in summary:
        lines.append(f"| {r['model']} | {r['task']} | {r['saved']}/{r['planned']} | {r['parsed']} | {r['headline_correct']} | {r['truncated']} | {r['mean_output_tokens']} | {r['mean_seconds']} | {r['env']} |")
    for (model, task), items in sorted(blocks.items()):
        lines += ['', f'## {model} — {task}', ''] + items
    (out / 'smoke-report.md').write_text('\n'.join(lines) + '\n')
    (out / 'smoke-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(dict(report=str(out / 'smoke-report.md'), runs=len(summary)), ensure_ascii=False))


if __name__ == '__main__':
    main()
