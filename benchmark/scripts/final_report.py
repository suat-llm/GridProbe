#!/usr/bin/env python3
"""Final summary tables from the saved per-run reports (reports/real/<task>/runs/*; produced by final_analysis.py).
Reads scored rows only (no rescoring, no model calls). Every interval is a 95% bootstrap CI clustered by board_id
(10,000 replicates, runtime.statistics). Writes a Markdown data appendix and a JSON copy of every number.
Usage: final_report.py [--out reports/real/final-tables.md]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.model_aggregation import _read_run
from runtime.statistics import grouped, paired

ORDER = ['Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-8B:nothink', 'Qwen/Qwen3-8B:thinking',
         'Qwen/Qwen3-VL-32B-Instruct', 'Qwen/Qwen3-32B:nothink', 'OpenGVLab/InternVL3_5-8B-HF', 'openbmb/MiniCPM-V-4_6',
         'gpt-6.1-sol', 'gemini-3.8-flash']
NAME = {'Qwen/Qwen3-VL-8B-Instruct': 'Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-VL-8B-Thinking': 'Qwen3-VL-8B-Thinking',
        'Qwen/Qwen3-8B:nothink': 'Qwen3-8B（关闭思考）', 'Qwen/Qwen3-8B:thinking': 'Qwen3-8B（开启思考）',
        'Qwen/Qwen3-VL-32B-Instruct': 'Qwen3-VL-32B-Instruct', 'Qwen/Qwen3-32B:nothink': 'Qwen3-32B（关闭思考）',
        'OpenGVLab/InternVL3_5-8B-HF': 'InternVL3.5-8B', 'openbmb/MiniCPM-V-4_6': 'MiniCPM-V-4.6',
        'gpt-6.1-sol': 'GPT-6.1 Sol', 'gemini-3.8-flash': 'Gemini 3.8 Flash'}
CLOSED = {'gpt-6.1-sol', 'gemini-3.8-flash'}
# VLM / text-only pairs for the guide's four-tier ladder (tier 2 = text-only model on text, tier 3 = VLM on text).
TIER2 = {'Qwen/Qwen3-VL-8B-Instruct': 'Qwen/Qwen3-8B:nothink', 'Qwen/Qwen3-VL-8B-Thinking': 'Qwen/Qwen3-8B:thinking',
         'Qwen/Qwen3-VL-32B-Instruct': 'Qwen/Qwen3-32B:nothink'}


def public(task):
    return {json.loads(l)['sample_id']: json.loads(l) for l in open(ROOT / f'data/public/{task}.jsonl', encoding='utf-8-sig') if l.strip()}


def load(task):
    pub = public(task); runs = {}
    for d in sorted((ROOT / 'reports/real' / task / 'runs').glob('*')):
        if not (d / 'per-item.csv').is_file(): continue
        run = _read_run(d, task, pub)
        if run is None: continue
        model = run['metadata']['model_id']
        if model in runs: raise SystemExit(f'TWO_REPORTS_FOR {model} {task}: {d}')
        m = json.loads((d / 'metrics.json').read_text())
        for r in run['rows']:
            c = r['condition']; r['ruler'] = c.endswith('ruler'); r['modality'] = 'text' if c.startswith('text') else 'image'
            r['group'] = r['modality'] + ('+行列号' if r['ruler'] else '')
            if task == 'E4':
                obs = r.get('e4_observed_prefix') or {}
                r['final_exact'] = obs.get('diagnostic_final_exact')
        runs[model] = dict(rows=run['rows'], metrics=m, directory=d)
    return runs, pub


def fmt(s):
    if not s or s.get('mean') is None: return '—'
    return f"{100 * s['mean']:.1f} [{100 * s['low']:.1f}, {100 * s['high']:.1f}]"


def stat(rows, metric, field=None):
    rows = [r for r in rows if r.get(metric) is not None]
    return grouped(rows, metric, field) if rows else {}


def table(lines, title, header, body):
    lines += ['', f'### {title}', '', '| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(row) + ' |' for row in body]


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', default=str(ROOT / 'reports/real/final-tables.md'))
    a = p.parse_args(); data = {}; lines = ['# SokoState-Bench v0.6 正式结果：数据表', '',
        '所有区间均为按棋盘（board_id）聚类的 bootstrap 95% 置信区间（10,000 次）。数值为百分比。思考模型只用主结果（repeat 0）。',
        '闭源模型按文档只跑"前一半棋盘"（E0 另限主皮肤图片和文字），这一半全是较小的棋盘；与开源模型的公平比较见最后一节。']
    spec = dict(E0=[('success', None)], E12=[('object', 'E1 认物'), ('position', 'E2 定位')], E3=[('type', '步类型'), ('start', '起点'), ('end', '终点')],
                E4=[('start', '起点'), ('final_exact', '终点全对')])
    loaded = {t: load(t) for t in spec}
    # coverage
    body = []
    for m in ORDER:
        cells = [NAME[m]]
        for t in spec:
            run = loaded[t][0].get(m)
            if not run: cells.append('—'); continue
            c = run['metrics']['coverage']; merged = run['metrics']['analysis_provenance'].get('merged_run_ids')
            cells.append(f"{c['observed_count']}/{c['expected_count']}" + (f"（合并 {len(merged)} 个运行）" if merged else ''))
        body.append(cells)
    table(lines, '数据完整性（已评分 / 计划主结果题数）', ['模型', 'E0', 'E1/E2', 'E3', 'E4'], body)
    data['coverage'] = body
    # main results
    groups = dict(E0=['img_warehouse_line', 'img_warehouse_noline', 'img_flat_line', 'img_flat_noline', 'text'],
                  E12=['image', 'image+行列号', 'text', 'text+行列号'], E3=['image', 'text'], E4=['image+行列号', 'text+行列号'])
    for t, metrics in spec.items():
        runs = loaded[t][0]
        for metric, label in metrics:
            field = 'condition' if t == 'E0' else 'group'
            body = []
            for m in ORDER:
                if m not in runs: continue
                s = stat(runs[m]['rows'], metric, field)
                data.setdefault('main', {}).setdefault(t, {}).setdefault(metric, {})[m] = s
                body.append([NAME[m]] + [fmt(s.get(g)) for g in groups[t]])
            title = 'E0 整关求解成功率' if t == 'E0' else label if t == 'E12' else f'{t} {label}正确率'
            table(lines, title, ['模型'] + groups[t], body)
    # four-tier ladder and visual cost (paired by case, image vs text of the same board state)
    pairs = dict(E0=('img_warehouse_line', 'text', 'success'), E3=('image', 'text', 'type'), E4=('image_ruler', 'text_ruler', 'final_exact'))
    body = []
    for t, (img, txt, metric) in pairs.items():
        runs, _ = loaded[t]
        for m in ORDER:
            if m not in runs or m in TIER2.values(): continue
            rows = [r for r in runs[m]['rows'] if r.get(metric) is not None]
            by = stat(rows, metric, 'condition'); tier2 = TIER2.get(m)
            t2 = stat(runs[tier2]['rows'], metric, 'condition').get(txt) if tier2 in runs else None
            expected = {r['base_case_id'] for r in rows}
            cost = paired(rows, {txt: 1, img: -1}, metric, expected_cases=expected) if by.get(img) and by.get(txt) else None
            data.setdefault('ladder', {}).setdefault(t, {})[m] = dict(tier2=t2, tier3=by.get(txt), tier4=by.get(img), visual_cost=cost)
            body.append([t, NAME[m], fmt(t2) if tier2 else '—', fmt(by.get(txt)), fmt(by.get(img)), fmt(cost) if cost else '—'])
    table(lines, '四档对照（文档 1.4）：档 1 算法 = 100%；视觉代价 = 档 3 − 档 4（同一局面配对）',
          ['实验', 'VLM', '档 2 纯文字模型·文字', '档 3 VLM·文字', '档 4 VLM·图片', '视觉代价'], body)
    # closed vs open on the closed half-set
    body = []
    for t, metrics in spec.items():
        runs, _ = loaded[t]
        half = set().union(*({r['sample_id'] for r in runs[c]['rows']} for c in CLOSED if c in runs)) if any(c in runs for c in CLOSED) else set()
        if not half: continue
        for metric in [dict(E0='success', E12='position', E3='type', E4='final_exact')[t]]:
            field = 'condition' if t == 'E0' else 'group'
            for m in ORDER:
                if m not in runs: continue
                rows = [r for r in runs[m]['rows'] if r['sample_id'] in half]
                s = stat(rows, metric, field)
                gs = ['img_warehouse_line', 'text'] if t == 'E0' else groups[t]
                data.setdefault('matched', {}).setdefault(t, {})[m] = s
                body.append([dict(E0='E0 成功率', E12='E2 定位', E3='E3 步类型', E4='E4 终点全对')[t], NAME[m]] + [fmt(s.get(g)) for g in gs] + [''] * (4 - len(gs)))
    table(lines, '开源与闭源在同一批题上的比较（闭源模型拿到的那一半题）', ['实验', '模型', '条件 1', '条件 2', '条件 3', '条件 4'], body)
    lines += ['', '条件顺序：E0 为主皮肤图片、文字；E1/E2 为图片、图片+行列号、文字、文字+行列号；E3 为图片、文字；E4 为图片+行列号、文字+行列号。',
              '', '每个模型每个实验的完整报告（逐题数据、文档要求的全部表格与图、错题图册）在 `reports/real/<实验>/runs/<运行>/`；跨模型四档表在 `reports/real/<实验>/models/`。']
    Path(a.out).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    Path(a.out).with_suffix('.json').write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print(json.dumps(dict(out=a.out, tasks={t: len(loaded[t][0]) for t in loaded})))


if __name__ == '__main__':
    main()
