#!/usr/bin/env python3
"""Held-out skin E12 tables: base vs R2, garden (held-out) vs warehouse (formal main skin), no ruler / ruler.
Board-clustered bootstrap (runtime.statistics, 10000 reps, seed 20261015). usage: hs_tables.py CODE_V11 ROWS_DIR OUT_PREFIX"""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from runtime.statistics import grouped, paired
D = Path(sys.argv[2]); OUT = sys.argv[3]
rows = [r for f in sorted(D.glob('rows-*.json')) for r in json.load(open(f))]
pct = lambda c: dict(mean=round(100 * c['mean'], 1), low=round(100 * c['low'], 1), high=round(100 * c['high'], 1), n=c['rows'])
res = {'cells': {}, 'paired': {}}; md = ['# 换皮测试（held-out skin）E12：基座 Thinking vs R2', '',
       '花园皮肤（garden：绿篱笆墙、沙地、紫色菱形目标、灰蓝铁箱、红色小人）R2 训练时从未见过（R2 只见过 warehouse 和 flat）。',
       '同一批 240 题（120 张棋盘 × 2 个点）× 不带/带行列号；warehouse 一栏取正式 E12 运行。% 与 95% 置信区间（按棋盘聚类自助法）。', '']
for metric in ('position', 'object', 'joint'):
    md += [f'## {metric}', '', '| 模型 | 皮肤 | 不带标尺 | 带标尺 |', '|---|---|---|---|']
    for model in ('base', 'R2'):
        for skin in ('warehouse', 'garden'):
            cells = []
            for ru in (0, 1):
                rs = [r for r in rows if r['model'] == model and r['skin'] == skin and r['ruler'] == ru]
                if not rs: cells.append('—'); continue
                c = pct(grouped(rs, metric)['ALL']); res['cells'][f'{metric}|{model}|{skin}|ruler{ru}'] = c
                cells.append(f"{c['mean']} [{c['low']}, {c['high']}] (n={c['n']})")
            md.append(f'| {model} | {skin} | ' + ' | '.join(cells) + ' |')
    md.append('')
md += ['## 配对差（同一题）', '', '| 对比 | 指标 | 不带标尺 | 带标尺 |', '|---|---|---|---|']
CMP = {'R2 − base（garden）': (('R2', 'garden'), ('base', 'garden')), 'R2 − base（warehouse）': (('R2', 'warehouse'), ('base', 'warehouse')),
       'garden − warehouse（R2）': (('R2', 'garden'), ('R2', 'warehouse')), 'garden − warehouse（base）': (('base', 'garden'), ('base', 'warehouse'))}
for name, (a, b) in CMP.items():
    for metric in ('position', 'joint'):
        cells = []
        for ru in (0, 1):
            pr = [dict(r, condition=f"{r['model']}|{r['skin']}") for r in rows if r['ruler'] == ru and (r['model'], r['skin']) in (a, b)]
            p = paired(pr, {f'{a[0]}|{a[1]}': 1, f'{b[0]}|{b[1]}': -1}, metric)
            if p['mean'] is None: cells.append('—'); continue
            c = dict(mean=round(100 * p['mean'], 1), low=round(100 * p['low'], 1), high=round(100 * p['high'], 1), pairs=p['paired_cases'])
            res['paired'][f'{name}|{metric}|ruler{ru}'] = c; cells.append(f"{c['mean']:+} [{c['low']}, {c['high']}] (pairs={c['pairs']})")
        md.append(f'| {name} | {metric} | ' + ' | '.join(cells) + ' |')
md += ['', '## 截断率 / 输出 token 中位数', '', '| 模型 | 皮肤 | 不带标尺 | 带标尺 |', '|---|---|---|---|']
for model in ('base', 'R2'):
    for skin in ('warehouse', 'garden'):
        cells = []
        for ru in (0, 1):
            rs = [r for r in rows if r['model'] == model and r['skin'] == skin and r['ruler'] == ru]
            cells.append('—' if not rs else f"{100 * sum(r['truncated'] for r in rs) / len(rs):.1f}% / {int(statistics.median(r['output_tokens'] or 0 for r in rs))}")
        md.append(f'| {model} | {skin} | ' + ' | '.join(cells) + ' |')
Path(OUT + '.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); Path(OUT + '.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
