#!/usr/bin/env python3
"""SokoState-Bench v0.6 results report (one self-contained HTML page) from the saved analysis tables only.

Reads reports/real/<task>/runs/*/ (per-model tables written by runtime.analysis.analyze) and
reports/real/<task>/models/ (cross-model four-tier ladder). Never rescores and never calls a model.
Every rate is shown with its 95% interval from the saved board-level bootstrap (10,000 replicates).
Usage: build_report.py --reports reports/real --notes NOTES.json --out OUT.html [--asof "..."]
"""
import argparse, csv, html, json, math
from collections import defaultdict
from pathlib import Path

MODELS = [  # (id, label, role, kind)
    ('Qwen/Qwen3-VL-8B-Instruct', 'Qwen3-VL-8B-Instruct', '主力·非思考', 'vlm'),
    ('Qwen/Qwen3-8B:nothink', 'Qwen3-8B（关闭思考）', '主力·非思考 · 纯文字', 'text'),
    ('Qwen/Qwen3-VL-8B-Thinking', 'Qwen3-VL-8B-Thinking', '主力·思考', 'vlm'),
    ('Qwen/Qwen3-8B:thinking', 'Qwen3-8B（开启思考）', '主力·思考 · 纯文字', 'text'),
    ('Qwen/Qwen3-VL-32B-Instruct', 'Qwen3-VL-32B-Instruct', '规模对照', 'vlm'),
    ('Qwen/Qwen3-32B:nothink', 'Qwen3-32B（关闭思考）', '规模对照 · 纯文字', 'text'),
    ('OpenGVLab/InternVL3_5-8B-HF', 'InternVL3.5-8B', '结构对照', 'vlm'),
    ('openbmb/MiniCPM-V-4_6', 'MiniCPM-V-4.6', '结构对照', 'vlm'),
    ('gpt-6.1-sol', 'GPT-6.1 Sol', '闭源参考（前一半题）', 'vlm'),
    ('gemini-3.8-flash', 'Gemini 3.8 Flash', '闭源参考（前一半题）', 'vlm'),
]
LABEL = {m: l for m, l, _, _ in MODELS}; ROLE = {m: r for m, _, r, _ in MODELS}; KIND = {m: k for m, _, _, k in MODELS}
VLMS = [m for m, _, _, k in MODELS if k == 'vlm']; TEXTS = [m for m, _, _, k in MODELS if k == 'text']
PAIRS = [('Qwen/Qwen3-VL-8B-Instruct', 'Qwen/Qwen3-8B:nothink'), ('Qwen/Qwen3-VL-8B-Thinking', 'Qwen/Qwen3-8B:thinking'),
         ('Qwen/Qwen3-VL-32B-Instruct', 'Qwen/Qwen3-32B:nothink'), ('OpenGVLab/InternVL3_5-8B-HF', None), ('openbmb/MiniCPM-V-4_6', None),
         ('gpt-6.1-sol', None), ('gemini-3.8-flash', None)]
E0C = [('img_warehouse_line', '主皮肤'), ('img_warehouse_noline', '纹理·无网格'), ('img_flat_line', '纯色·网格'), ('img_flat_noline', '纯色·无网格'), ('text', '文字')]
E12C = [(f'img_{s}_{g}{r}', f'{sl}·{gl}{rl}') for r, rl in (('', ''), ('_ruler', '+行列号')) for s, sl in (('warehouse', '纹理'), ('flat', '纯色'))
        for g, gl in (('line', '网格'), ('noline', '无网格'))] + [('text', '文字'), ('text_ruler', '文字+行列号')]
TYPES = [('walk', '走路'), ('wall', '撞墙'), ('push', '推箱'), ('box_wall', '箱撞墙'), ('box_box', '箱撞箱')]
OBJ = [('wall', '墙'), ('floor', '空地'), ('goal', '目标'), ('box', '箱子'), ('player', '人物')]
esc = html.escape


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def read(path):
    if not path.is_file(): return []
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


class Data:
    def __init__(self, root):
        self.root = Path(root); self.runs = {}; self.meta = {}
        for task in ('E0', 'E12', 'E3', 'E4'):
            for d in sorted((self.root / task / 'runs').glob('*')):
                if not (d / 'metrics.json').is_file(): continue  # still being written
                m = json.loads((d / 'metrics.json').read_text())
                model = m['analysis_provenance']['model_ids'][0]
                self.runs[(model, task)] = d; self.meta[(model, task)] = m

    def table(self, model, task, name):
        d = self.runs.get((model, task))
        return read(d / name) if d else []

    def models(self, task, name):
        return read(self.root / task / 'models' / name)


def pct(x, digits=1):
    return '—' if x is None else f'{100 * x:.{digits}f}'


def cell(mean, low=None, high=None, *, n=None, shade=True, signed=False, bad_pos=False):
    """A rate with its 95% interval; empty cells say why. bad_pos: a positive difference is the bad direction (a cost)."""
    m = num(mean)
    if m is None: return '<td class="na">—</td>'
    lo, hi = num(low), num(high)
    val = (('+' if m > 0 else '') if signed else '') + pct(m)
    ci = f'<span class="ci">{pct(lo)}–{pct(hi)}</span>' if lo is not None and hi is not None else ''
    style = f' style="--v:{max(0.0, min(1.0, m)):.3f}"' if shade and not signed else ''
    up, down = (' neg', ' pos') if bad_pos else (' pos', ' neg')
    cls = 'v' + (' diff' if signed else '') + (up if signed and lo is not None and lo > 0 else down if signed and hi is not None and hi < 0 else '')
    title = f' title="n={n}"' if n else ''
    return f'<td class="{cls}"{style}{title}><span class="m">{val}</span>{ci}</td>'


def row_by(rows, **key):
    for r in rows:
        if all(str(r.get(k)) == str(v) for k, v in key.items()): return r
    return None


def ci_of(r, m='mean', lo='ci_low', hi='ci_high'):
    if not r: return None, None, None
    low = r.get(lo) if r.get(lo) not in (None, '') else r.get('low')
    high = r.get(hi) if r.get(hi) not in (None, '') else r.get('high')
    return r.get(m), low, high


def table(head, rows, cls=''):
    h = ''.join(f'<th>{x}</th>' for x in head)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'


def mrow(model, cells, extra=''):
    return f'<tr><th class="mdl"><span>{esc(LABEL[model])}</span><small>{esc(ROLE[model])}</small></th>{cells}{extra}</tr>'


# ---------- charts (inline SVG, one linear scale per chart, colors from theme tokens) ----------
def hbars(groups, series, *, width=760, label_w=190, bar_h=9, gap=5, group_gap=16, ref=None, title=''):
    """groups: [(label, {series_key: value or None})]; series: [(key, label, css_class)]. Values 0..1."""
    plot_w = width - label_w - 56
    gh = len(series) * (bar_h + gap) - gap
    height = 34 + len(groups) * (gh + group_gap) + 26
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    y = 30
    for tick in (0, .25, .5, .75, 1):
        x = label_w + tick * plot_w
        out.append(f'<line class="grid" x1="{x:.1f}" y1="22" x2="{x:.1f}" y2="{height - 22}"/><text class="tick" x="{x:.1f}" y="{height - 6}" text-anchor="middle">{int(tick * 100)}%</text>')
    if ref is not None:
        x = label_w + ref * plot_w
        out.append(f'<line class="ref" x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{height - 22}"/><text class="tick" x="{x - 4:.1f}" y="15" text-anchor="end">算法 100%</text>')
    for label, vals in groups:
        out.append(f'<text class="glabel" x="{label_w - 10}" y="{y + gh / 2 + 4:.1f}" text-anchor="end">{esc(label)}</text>')
        for i, (key, _, cls) in enumerate(series):
            v = vals.get(key); yy = y + i * (bar_h + gap)
            if v is None:
                out.append(f'<text class="na" x="{label_w + 4}" y="{yy + bar_h - 1}">未跑</text>')
            else:
                w = max(0.0, min(1.0, v)) * plot_w
                out.append(f'<rect class="{cls}" x="{label_w}" y="{yy}" width="{max(w, 1.5):.1f}" height="{bar_h}" rx="1.5"/>'
                           f'<text class="val" x="{label_w + w + 5:.1f}" y="{yy + bar_h - 1}">{pct(v)}</text>')
        y += gh + group_gap
    out.append('</svg>')
    legend = ''.join(f'<span class="lg"><i class="{cls}"></i>{esc(lab)}</span>' for _, lab, cls in series)
    return f'<figure><figcaption>{title}</figcaption>{"".join(out)}<div class="legend">{legend}</div></figure>'


def stacks(groups, parts, *, width=760, label_w=230, bar_h=14, gap=8, title=''):
    """groups: [(label, {part: share})]; parts: [(key, label, css_class)]."""
    plot_w = width - label_w - 20; height = 26 + len(groups) * (bar_h + gap) + 24
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    for tick in (0, .5, 1):
        x = label_w + tick * plot_w
        out.append(f'<line class="grid" x1="{x:.1f}" y1="16" x2="{x:.1f}" y2="{height - 20}"/><text class="tick" x="{x:.1f}" y="{height - 5}" text-anchor="middle">{int(tick * 100)}%</text>')
    y = 20
    for label, shares in groups:
        out.append(f'<text class="glabel" x="{label_w - 10}" y="{y + bar_h - 3}" text-anchor="end">{esc(label)}</text>')
        x = label_w
        for key, _, cls in parts:
            w = (shares.get(key) or 0) * plot_w
            if w > 0: out.append(f'<rect class="{cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}"><title>{esc(key)} {pct(shares.get(key))}%</title></rect>')
            x += w
        y += bar_h + gap
    out.append('</svg>')
    legend = ''.join(f'<span class="lg"><i class="{cls}"></i>{esc(lab)}</span>' for _, lab, cls in parts)
    return f'<figure><figcaption>{title}</figcaption>{"".join(out)}<div class="legend">{legend}</div></figure>'


def lines(panels, *, tmax=20, ymax=1.0, title='', ylabel='新犯错率'):
    """panels: [(label, [(series_label, css_class, [(t, v)])])] small multiples on one shared scale."""
    pw, ph, ml, mb, mt = 230, 150, 34, 22, 22
    cols = 3; rows = math.ceil(len(panels) / cols)
    width, height = cols * (pw + 14), rows * (ph + mb + mt + 12)
    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    for i, (label, series) in enumerate(panels):
        ox, oy = (i % cols) * (pw + 14), (i // cols) * (ph + mb + mt + 12) + mt
        sx = lambda t: ox + ml + (t - 1) / (tmax - 1) * (pw - ml - 6)
        sy = lambda v: oy + ph - v / ymax * ph
        out.append(f'<text class="glabel" x="{ox + ml}" y="{oy - 7}">{esc(label)}</text>')
        for v in (0, ymax / 2, ymax):
            out.append(f'<line class="grid" x1="{ox + ml}" y1="{sy(v):.1f}" x2="{ox + pw - 6}" y2="{sy(v):.1f}"/><text class="tick" x="{ox + ml - 4}" y="{sy(v) + 3:.1f}" text-anchor="end">{int(v * 100)}%</text>')
        for t in (1, 5, 10, 15, 20):
            out.append(f'<text class="tick" x="{sx(t):.1f}" y="{oy + ph + 14}" text-anchor="middle">{t}</text>')
        for slabel, cls, pts in series:
            pts = [(t, v) for t, v in pts if v is not None]
            if len(pts) < 2: continue
            d = ' '.join(f'{"M" if k == 0 else "L"}{sx(t):.1f},{sy(min(v, ymax)):.1f}' for k, (t, v) in enumerate(pts))
            out.append(f'<path class="ln {cls}" d="{d}"/>')
    out.append('</svg>')
    return f'<figure><figcaption>{title}</figcaption>{"".join(out)}</figure>'


# ---------- sections ----------
def status_section(D, notes):
    rows = []
    for m, *_ in MODELS:
        cells = ''
        for t in ('E0', 'E12', 'E3', 'E4'):
            meta = D.meta.get((m, t))
            if not meta:
                cells += '<td class="na">不跑</td>' if (KIND[m] == 'text' and t == 'E12') else '<td class="na">—</td>'; continue
            c = meta['coverage']; obs, exp = c.get('observed_count'), c.get('expected_count')
            merged = len(meta['analysis_provenance'].get('merged_run_ids', [])) > 1
            done = c.get('coverage_state') == 'COMPLETE'
            cells += f'<td class="st {"ok" if done else "part"}">{"完成" if done else "进行中"}<small>{obs}/{exp}{" · 合并" if merged else ""}</small></td>'
        rows.append(mrow(m, cells))
    return (f'<section id="status"><h2>运行状态</h2>{notes.get("status", "")}'
            + table(['模型', 'E0 整关求解', 'E1+E2 认物·定位', 'E3 单步规则', 'E4 长程跟踪'], rows, 'status') + '</section>')


def ladder_section(D, notes):
    """Guide 1.4: algorithm 100% / text-only model + text / VLM + text / VLM + main image, for E0, E3, E4."""
    spec = [('E0', 'success', 'e0_success.csv', 'img_warehouse_line', 'text', '成功率'),
            ('E3', 'type', 'e3_type_acc.csv', 'image', 'text', '步类型正确率'),
            ('E4', 'final', None, 'image_ruler', 'text_ruler', '终点完全正确率')]
    html_parts, charts = [], []
    for task, metric, name, img, txt, mlabel in spec:
        def val(model, cond):
            if task == 'E4':
                return manual_final(D, model, cond)
            rows = D.table(model, task, name)
            r = row_by(rows, condition=cond, true_type='ALL') if task == 'E3' else row_by(rows, condition=cond)
            return ci_of(r)
        body, groups = [], []
        for vlm, text in PAIRS:
            t2 = val(text, txt) if text else (None, None, None)
            t3, t4 = val(vlm, txt), val(vlm, img)
            cost = visual_cost(D, vlm, task)
            gap = (1 - num(t3[0])) if num(t3[0]) is not None else None
            body.append(mrow(vlm, cell(*t2) + cell(*t3) + cell(*t4) + cell(*cost, signed=True, bad_pos=True) + (f'<td class="v">{pct(gap)}</td>' if gap is not None else '<td class="na">—</td>'),
                             extra=''))
            groups.append((LABEL[vlm], dict(t2=num(t2[0]), t3=num(t3[0]), t4=num(t4[0]))))
        html_parts.append(f'<h3>{task} · {mlabel}</h3>' + table(['VLM（与之配对的纯文字模型在档 2）', '档 2 纯文字模型+文字', '档 3 VLM+文字', '档 4 VLM+图片', '视觉代价 档3−档4', '规划差距 100%−档3'], body, 'ladder'))
        charts.append(hbars(groups, [('t2', '档 2 纯文字模型+文字', 'c-lang'), ('t3', '档 3 VLM+文字', 'c-text'), ('t4', '档 4 VLM+图片', 'c-image')],
                            ref=1.0, title=f'图 · {task} 分数阶梯（{mlabel}）'))
    return ('<section id="ladder"><h2>分数阶梯：四档对照</h2>' + notes.get('ladder', '') + ''.join(html_parts)
            + '<div class="charts">' + ''.join(charts) + '</div></section>')


_E4_ITEMS = {}


def e4_final_items(D, model, cond):
    """[(board_id, 0/1)] final-position exact for every primary item (start errors and invalid answers count as wrong)."""
    if (model, 'E4') not in D.runs: return []
    if model not in _E4_ITEMS:
        csv.field_size_limit(1 << 30); by = defaultdict(list)
        for r in read(D.runs[(model, 'E4')] / 'per-item.csv'):
            if str(r.get('repeat', '0')) != '0': continue
            try: obs = json.loads(r.get('e4_observed_prefix') or 'null')
            except ValueError: obs = None
            by[r.get('condition')].append((r.get('board_id'), 1 if (obs or {}).get('diagnostic_final_exact') else 0))
        _E4_ITEMS[model] = by
    return _E4_ITEMS[model].get(cond, [])


def manual_final(D, model, cond):
    """E4 final-position exact over all primary items, with a seeded board bootstrap."""
    vals = e4_final_items(D, model, cond)
    return board_bootstrap(vals) if vals else (None, None, None)


def board_bootstrap(vals, reps=10000, seed=20261015, other=None):
    """Cluster bootstrap by board, the same rule as runtime.statistics (seeded, 10,000 replicates).
    With `other`, the paired difference mean(vals) - mean(other): both conditions resample the same boards."""
    import random
    by, ob = defaultdict(list), defaultdict(list)
    for b, v in vals: by[b].append(v)
    for b, v in other or []: ob[b].append(v)
    boards = sorted(set(by) & set(ob)) if other is not None else sorted(by)
    sums = [(sum(by[b]), len(by[b]), sum(ob[b]), len(ob[b])) for b in boards]
    def est_of(rows):
        s, c, s2, c2 = (sum(x[i] for x in rows) for i in range(4))
        return s / c - (s2 / c2 if other is not None else 0)
    rng = random.Random(seed); mean = est_of(sums); est = []
    for _ in range(reps): est.append(est_of([sums[rng.randrange(len(sums))] for _ in sums]))
    est.sort()
    return mean, est[int(0.025 * reps)], est[int(0.975 * reps) - 1]


def visual_cost(D, model, task):
    """Guide 1.4: visual cost = tier 3 - tier 4 (VLM text minus VLM image, paired by board); positive = seeing costs points."""
    if task == 'E0':
        r = row_by(D.table(model, 'E0', 'e0_effects.csv'), comparison='img_warehouse_line-text')
    elif task == 'E3':
        r = row_by(D.table(model, 'E3', 'e3_effects.csv'), comparison='image-text', metric='type')
    else:  # E4: paired by board over all primary items, the same denominator as the ladder's tiers 3 and 4
        img, txt = e4_final_items(D, model, 'image_ruler'), e4_final_items(D, model, 'text_ruler')
        return board_bootstrap(txt, other=img) if img and txt else (None, None, None)
    if not r: return None, None, None
    v, lo, hi = (num(r.get('diff') if r.get('diff') not in (None, '') else r.get('mean')), num(r.get('ci_low') or r.get('low')), num(r.get('ci_high') or r.get('high')))
    neg = lambda x: None if x is None else 0.0 - x  # 0.0 - x avoids printing -0.0
    return (None, None, None) if v is None else (neg(v), neg(hi), neg(lo))  # saved effect is image - text


MATCHED = [('E0', 'E0 整关求解成功率', [('img_warehouse_line', '主皮肤图片'), ('text', '文字')]),
           ('E12', 'E2 坐标完全正确率', [('image', '图片（四种皮肤合并）'), ('image+行列号', '图片+行列号'), ('text', '文字'), ('text+行列号', '文字+行列号')]),
           ('E3', 'E3 步类型正确率', [('image', '图片'), ('text', '文字')]),
           ('E4', 'E4 终点完全正确率', [('image+行列号', '图片+行列号'), ('text+行列号', '文字+行列号')])]


def matched_section(D, notes):
    """Closed vs open on the same items (the half-set the closed models answered), from the final tables."""
    path = D.root / 'final-tables.json'
    if not path.is_file(): return ''
    m = json.loads(path.read_text()).get('matched', {})
    parts = []
    for task, title, conds in MATCHED:
        rows = []
        for model, *_ in MODELS:
            v = m.get(task, {}).get(model)
            if v: rows.append(mrow(model, ''.join(cell(*ci_of(v.get(c))) if v.get(c) else '<td class="na">—</td>' for c, _ in conds)))
        if rows: parts.append(f'<h3>{title}</h3>' + table(['模型'] + [l for _, l in conds], rows, 'heat'))
    return '<section id="matched"><h2>开源与闭源同题对比</h2>' + notes.get('matched', '') + ''.join(parts) + '</section>' if parts else ''


def e0_section(D, notes):
    body = []
    for m, *_ in MODELS:
        rows = D.table(m, 'E0', 'e0_success.csv')
        if not rows: continue
        cells = ''.join(cell(*ci_of(row_by(rows, condition=c))) for c, _ in E0C)
        body.append(mrow(m, cells + cell(*ci_of(row_by(rows, condition='image_four_skin_average')))))
    t1 = table(['模型'] + [l for _, l in E0C] + ['四皮肤平均'], body, 'heat')
    # Figure 3: outcome shares, main skin vs text
    parts = [('success', '过关', 'o-success'), ('deadlock', '走进无解局面', 'o-dead'), ('unfinished', '没推完', 'o-unfin'), ('no_push', '一次箱子都没推动', 'o-nopush'), ('no_output', '没有有效输出', 'o-none')]
    groups = []
    for m, *_ in MODELS:
        out = D.table(m, 'E0', 'e0_outcomes.csv')
        for cond, lab in (('img_warehouse_line', '图片'), ('text', '文字')):
            r = row_by(out, condition=cond)
            if r: groups.append((f'{LABEL[m]} · {lab}', {k: num(r.get(k)) for k, *_ in parts}))
    f3 = stacks(groups, parts, title='图 3 · E0 结局构成（主皮肤图片 vs 文字）')
    # Figure 2: 3x3 grid for models with any success
    grids = []
    for m, *_ in MODELS:
        g = D.table(m, 'E0', 'e0_success_grid.csv')
        if not g or not any(num(r['mean']) for r in g): continue
        for cond, lab in (('img_warehouse_line', '主皮肤图片'), ('text', '文字')):
            rows = []
            for n in (6, 8, 10):
                rows.append(f'<tr><th>{n}×{n}</th>' + ''.join(cell(*ci_of(row_by(g, condition=cond, n=n, k=k))) for k in (1, 2, 3)) + '</tr>')
            grids.append(f'<div class="grid3"><h4>{esc(LABEL[m])} · {lab}</h4>' + table(['尺寸 \\ 箱子', '1 箱', '2 箱', '3 箱'], rows, 'heat small') + '</div>')
    # Table 2: success by minimum pushes (bins pooled from the per-p* rows, point estimate)
    bins = [(2, 4), (5, 7), (8, 11), (12, 19)]; t2rows = []
    for m, *_ in MODELS:
        bp = D.table(m, 'E0', 'e0_by_pstar.csv')
        if not bp: continue
        cells = ''
        for cond in ('img_warehouse_line', 'text'):
            for lo, hi in bins:
                rs = [r for r in bp if r.get('condition') == cond and lo <= int(r['p_star']) <= hi and num(r.get('mean')) is not None]
                n = sum(int(r['n_items']) for r in rs)
                v = sum(num(r['mean']) * int(r['n_items']) for r in rs) / n if n else None
                cells += f'<td class="v" style="--v:{v or 0:.3f}"><span class="m">{pct(v)}</span><span class="ci">n={n}</span></td>' if v is not None else '<td class="na">—</td>'
        t2rows.append(mrow(m, cells))
    t2 = table(['模型'] + [f'图片 {lo}–{hi} 推' for lo, hi in bins] + [f'文字 {lo}–{hi} 推' for lo, hi in bins], t2rows, 'heat')
    return ('<section id="e0"><h2>E0 整关求解</h2>' + notes.get('e0', '') + '<h3>表 1 · 成功率 × 模型 × 输入</h3>' + t1
            + f3 + '<h3>图 2 · 尺寸 × 箱子数成功率（有成功的模型）</h3><div class="grids">' + ''.join(grids) + '</div>'
            + '<h3>表 2 · 成功率按最少推数分组</h3>' + t2 + '</section>')


def e1_section(D, notes):
    body = []
    for m in VLMS:
        rows = D.table(m, 'E12', 'e1_accuracy.csv')
        if rows: body.append(mrow(m, ''.join(cell(*ci_of(row_by(rows, condition=c))) for c, _ in E12C)))
    t1 = table(['模型'] + [l for _, l in E12C], body, 'heat dense')
    # Table 2 condensed: per-class recall on the main skin, plus the most common wrong answer
    rec = []
    for m in VLMS:
        cf = D.table(m, 'E12', 'e1_confusion.csv')
        if not cf: continue
        cells = ''
        for o, _ in OBJ:
            r = row_by(cf, condition='img_warehouse_line', truth=o, pred=o)
            cells += cell(*ci_of(r)) if r else cell(0, 0, 0)
        wrong = [r for r in cf if r['condition'] == 'img_warehouse_line' and r['truth'] != r['pred'] and int(r['count'] or 0) > 0]
        top = max(wrong, key=lambda r: int(r['count'])) if wrong else None
        name = dict(OBJ)
        cells += f'<td class="note">{name.get(top["truth"], top["truth"])}→{name.get(top["pred"], top["pred"])}（{top["count"]} 次）</td>' if top else '<td class="na">—</td>'
        rec.append(mrow(m, cells))
    t2 = table(['模型'] + [f'{l} 召回' for _, l in OBJ] + ['最常见的错答'], rec, 'heat')
    eff = []
    for m in VLMS:
        e = D.table(m, 'E12', 'e1_effects.csv')
        if not e: continue
        cells = ''.join(cell(*ci_of(row_by(e, comparison=c), m='diff'), signed=True) for c in ('grid:warehouse', 'grid:flat', 'whole-skin:line', 'whole-skin:noline'))
        eff.append(mrow(m, cells))
    t3 = table(['模型', '网格−无网格（纹理）', '网格−无网格（纯色）', '纹理−纯色（有网格）', '纹理−纯色（无网格）'], eff)
    size = []
    for m in VLMS:
        bs = D.table(m, 'E12', 'e1_by_size.csv')
        if bs: size.append(mrow(m, ''.join(cell(*ci_of(row_by(bs, condition='img_warehouse_line', n=n))) for n in (6, 8, 10, 12))))
    t4 = table(['模型', '6×6', '8×8', '10×10', '12×12'], size, 'heat')
    return ('<section id="e1"><h2>E1 认得出</h2>' + notes.get('e1', '') + '<h3>表 1 · 类别正确率 × 模型 × 输入（文字两列只作检查）</h3>' + t1
            + '<h3>表 2 · 主皮肤图片的每类召回（5×5 混淆矩阵的对角线）</h3>' + t2
            + '<h3>表 3 · 配对差（无行列号，按棋盘重采样）</h3>' + t3 + '<h3>图 · 类别正确率 vs 尺寸（主皮肤）</h3>' + t4 + '</section>')


def e2_section(D, notes):
    body = []
    for m in VLMS:
        rows = D.table(m, 'E12', 'e2_accuracy.csv')
        if rows: body.append(mrow(m, ''.join(cell(*ci_of(row_by(rows, condition=c))) for c, _ in E12C)))
    t1 = table(['模型'] + [l for _, l in E12C], body, 'heat dense')
    rc = []
    for m in VLMS:
        rows = D.table(m, 'E12', 'e2_accuracy.csv')
        if not rows: continue
        cells = ''
        for cond in ('img_warehouse_line', 'text'):
            r = row_by(rows, condition=cond) or {}
            cells += cell(r.get('row_ok'), r.get('row_ok_low'), r.get('row_ok_high')) + cell(r.get('col_ok'), r.get('col_ok_low'), r.get('col_ok_high')) \
                + cell(r.get('off1_share_of_errors'), r.get('off1_share_of_errors_ci_low'), r.get('off1_share_of_errors_ci_high'), shade=False)
        rc.append(mrow(m, cells))
    t1b = table(['模型', '图片 行对', '图片 列对', '图片 错误中偏一格', '文字 行对', '文字 列对', '文字 错误中偏一格'], rc, 'heat')
    comps = [('image-text:warehouse:line', '图片−文字（无行列号）'), ('image-text:warehouse:line_ruler', '图片−文字（有行列号）'),
             ('ruler:warehouse:line', '行列号效应·图片'), ('ruler:text', '行列号效应·文字'), ('grid:warehouse', '网格−无网格'), ('whole-skin:line', '纹理−纯色')]
    eff = []
    for m in VLMS:
        e = D.table(m, 'E12', 'e2_effects.csv')
        if e: eff.append(mrow(m, ''.join(cell(*ci_of(row_by(e, comparison=c), m='diff'), signed=True) for c, _ in comps)))
    t2 = table(['模型'] + [l for _, l in comps], eff)
    cross = []
    for m in VLMS:
        x = D.table(m, 'E12', 'e2_cross_e1.csv')
        if x: cross.append(mrow(m, ''.join(cell(*ci_of(row_by(x, condition=c))) for c in ('img_warehouse_line', 'img_warehouse_line_ruler', 'text', 'text_ruler'))))
    t3 = table(['模型', '主皮肤', '主皮肤+行列号', '文字', '文字+行列号'], cross, 'heat')
    size, d0 = [], []
    for m in VLMS:
        bs = D.table(m, 'E12', 'e2_by_size.csv')
        if bs: size.append(mrow(m, ''.join(cell(*ci_of(row_by(bs, condition='img_warehouse_line', n=n))) for n in (6, 8, 10, 12))
                                + ''.join(cell(*ci_of(row_by(bs, condition='text', n=n))) for n in (6, 8, 10, 12))))
        bd = D.table(m, 'E12', 'e2_by_d0.csv')
        if bd:
            binsd = []
            for r in bd:
                if r['d0_bin'] not in binsd: binsd.append(r['d0_bin'])
            d0.append((m, binsd, bd))
    t4 = table(['模型', '图片 6', '图片 8', '图片 10', '图片 12', '文字 6', '文字 8', '文字 10', '文字 12'], size, 'heat')
    t5 = ''
    if d0:
        binsd = d0[0][1]
        t5 = table(['模型'] + [f'图片 d0 {b}' for b in binsd], [mrow(m, ''.join(cell(*ci_of(pooled(bd, 'img_warehouse_line', b))) for b in binsd)) for m, _, bd in d0], 'heat')
    # Figure: ruler effect dot plot
    groups = []
    for m in VLMS:
        rows = D.table(m, 'E12', 'e2_accuracy.csv')
        if not rows: continue
        g = lambda c: num((row_by(rows, condition=c) or {}).get('mean'))
        groups.append((LABEL[m], dict(i=g('img_warehouse_line'), ir=g('img_warehouse_line_ruler'), t=g('text'), tr=g('text_ruler'))))
    fig = hbars(groups, [('i', '主皮肤图片', 'c-image'), ('ir', '主皮肤图片+行列号', 'c-image2'), ('t', '文字', 'c-text'), ('tr', '文字+行列号', 'c-text2')],
                bar_h=7, gap=3, title='图 · E2 坐标完全正确率：行列号的作用')
    return ('<section id="e2"><h2>E2 位置准</h2>' + notes.get('e2', '') + '<h3>表 1 · 坐标完全正确率 × 模型 × 10 种输入</h3>' + t1
            + '<h3>表 1（续）· 行对率、列对率、偏一格占错误的比例</h3>' + t1b + fig
            + '<h3>表 2 · 配对差</h3>' + t2 + '<h3>表 3 · 与 E1 联表：类别答对的题里坐标也答对的比例</h3>' + t3
            + '<h3>分层 · 正确率 vs 尺寸</h3>' + t4 + ('<h3>分层 · 正确率 vs 到左上角的距离 d0（主皮肤，无行列号）</h3>' + t5 if t5 else '') + '</section>')


def pooled(rows, cond, b):
    """Rows of one d0 bin pooled (n-weighted mean; interval shown only when the bin is a single row)."""
    rs = [r for r in rows if r['condition'] == cond and r['d0_bin'] == b and num(r.get('mean')) is not None]
    if not rs: return None
    if len(rs) == 1: return rs[0]
    n = sum(int(r['n_items']) for r in rs)
    return dict(mean=sum(num(r['mean']) * int(r['n_items']) for r in rs) / n)


def e3_section(D, notes):
    body = []
    for m, *_ in MODELS:
        rows = D.table(m, 'E3', 'e3_type_acc.csv')
        if not rows: continue
        cells = ''
        for cond in ('image', 'text'):
            cells += cell(*ci_of(row_by(rows, condition=cond, true_type='ALL'))) + ''.join(cell(*ci_of(row_by(rows, condition=cond, true_type=k))) for k, _ in TYPES)
        body.append(mrow(m, cells))
    head = ['模型'] + ['图片 总体'] + [f'图片 {l}' for _, l in TYPES] + ['文字 总体'] + [f'文字 {l}' for _, l in TYPES]
    t1 = table(head, body, 'heat dense')
    eff, start = [], []
    for m, *_ in MODELS:
        e = D.table(m, 'E3', 'e3_effects.csv')
        if e and KIND[m] == 'vlm':
            eff.append(mrow(m, ''.join(cell(*ci_of(row_by(e, comparison='image-text', metric=k), m='diff'), signed=True) for k in ('start', 'type', 'end', 'joint'))))
        s = D.table(m, 'E3', 'e3_start_effect.csv')
        if s:
            cells = ''
            for cond in ('image', 'text'):
                for flag in ('1', '0'):
                    r = row_by(s, condition=cond, start=flag)
                    cells += cell(*ci_of(r), n=(r or {}).get('n_items'))
            start.append(mrow(m, cells))
    t2 = table(['模型', '起点', '步类型', '终点', '三项全对'], eff)
    t3 = table(['模型', '图片 起点对', '图片 起点错', '文字 起点对', '文字 起点错'], start, 'heat')
    conf = []
    for m, *_ in MODELS:
        cf = D.table(m, 'E3', 'e3_confusion.csv')
        if not cf: continue
        cells = ''
        for cond in ('image', 'text'):
            wrong = [r for r in cf if r.get('condition') == cond and r.get('truth') != r.get('pred') and int(float(r.get('count') or 0)) > 0]
            wrong.sort(key=lambda r: -int(float(r['count'])))
            name = dict(TYPES)
            cells += '<td class="note">' + '；'.join(f'{name.get(r["truth"], r["truth"])}→{name.get(r["pred"], r["pred"])} {int(float(r["count"]))}' for r in wrong[:3]) + '</td>'
        conf.append(mrow(m, cells))
    t4 = table(['模型', '图片：最常见的三种错', '文字：最常见的三种错'], conf)
    return ('<section id="e3"><h2>E3 单步规则</h2>' + notes.get('e3', '') + '<h3>表 1 · 步类型正确率（总体 + 五类）</h3>' + t1
            + '<h3>表 2 · 图片−文字配对差</h3>' + t2 + '<h3>表 3 · 起点对 / 起点错两组的步类型正确率</h3>' + t3
            + '<h3>表 4 · 混淆矩阵摘要（真实类型→模型回答）</h3>' + t4 + '</section>')


def e4_section(D, notes):
    st, fin, slope, bytype, t5 = [], [], [], [], []
    panels = []
    for m, *_ in MODELS:
        s = D.table(m, 'E4', 'e4_start.csv')
        if not s: continue
        conds = ['image_ruler', 'text_ruler'] if KIND[m] == 'vlm' else ['text_ruler']
        cells = ''
        for cond in ('image_ruler', 'text_ruler'):
            r = row_by(s, condition=cond)
            cells += cell(r.get('start_acc'), r.get('low'), r.get('high')) + (f'<td class="num">{r.get("wrong_length")}</td>' if r else '<td class="na">—</td>') if r else '<td class="na">—</td><td class="na">—</td>'
        st.append(mrow(m, cells))
        f = D.table(m, 'E4', 'e4_final.csv')
        fin.append(mrow(m, ''.join(cell(*ci_of(row_by(f, condition=c, h=h), lo='low', hi='high')) for c in ('image_ruler', 'text_ruler') for h in (5, 10, 15, 20))))
        sl = D.table(m, 'E4', 'e4_slope.csv'); cells = ''
        for c in ('image_ruler', 'text_ruler'):
            r = row_by(sl, condition=c, metric='new_error_logistic_t_coefficient')
            cells +=(f'<td class="num">{num(r["coef_t"]):+.3f}<span class="ci">{num(r["ci_low"]):+.3f}–{num(r["ci_high"]):+.3f}</span></td>' if r and num(r.get('coef_t')) is not None else '<td class="na">—</td>')
        slope.append(mrow(m, cells))
        bt = D.table(m, 'E4', 'e4_by_type.csv')
        bytype.append(mrow(m, ''.join(cell(*ci_of(row_by(bt, condition=c, type_model=k), lo='low', hi='high'), shade=False) for c in ('image_ruler', 'text_ruler') for k, _ in TYPES)))
        tc = D.table(m, 'E4', 'e4_t5_comparison.csv')
        t5.append(mrow(m, ''.join(f'<td class="num">{num(r["mean"]):.2f}</td>' if (r := row_by(tc, condition=c, h=h)) and num(r.get('mean')) is not None else '<td class="na">—</td>' for c in ('image_ruler', 'text_ruler') for h in (5, 10, 15, 20))))
        cur = D.table(m, 'E4', 'e4_curve_newerror.csv')
        series = []
        for c, cls in (('image_ruler', 'c-image'), ('text_ruler', 'c-text')):
            pts = [(int(r['t']), num(r['mean'])) for r in cur if r.get('condition') == c and r.get('h') in ('', None) and r.get('metric') == 'empirical_new_error_rate']
            if pts: series.append((c, cls, sorted(pts)))
        if series: panels.append((LABEL[m], series))
    t1 = table(['模型', '图片 起点正确率', '图片 轨迹长度不对', '文字 起点正确率', '文字 轨迹长度不对'], st, 'heat')
    t2 = table(['模型'] + [f'图片 {h} 步' for h in (5, 10, 15, 20)] + [f'文字 {h} 步' for h in (5, 10, 15, 20)], fin, 'heat dense')
    t3 = table(['模型', '图片：t 的系数（95% 区间）', '文字：t 的系数（95% 区间）'], slope)
    t4 = table(['模型'] + [f'图片 {l}' for _, l in TYPES] + [f'文字 {l}' for _, l in TYPES], bytype, 'dense')
    t6 = table(['模型'] + [f'图片 长度{h}' for h in (5, 10, 15, 20)] + [f'文字 长度{h}' for h in (5, 10, 15, 20)], t5, 'dense')
    fig = lines(panels, title='图 2 · 每步新犯错率（所有长度合并，起点答对的题）：橙线图片，蓝线文字')
    return ('<section id="e4"><h2>E4 长程跟踪</h2>' + notes.get('e4', '') + '<h3>表 2a · 起点正确率</h3>' + t1
            + '<h3>表 2b · 每种长度的终点完全正确率（起点答对的题）</h3>' + t2 + fig
            + '<h3>逻辑回归：新犯错 ~ t + 长度 的 t 系数</h3>' + t3 + '<h3>表 1 · 按"模型眼中步类型"分组的新犯错率</h3>' + t4
            + '<h3>表 2c · 第 5 步的平均偏离距离（格），四种长度对比</h3>' + t6 + '</section>')


CSS = """
<style>
/* Layout: a lab report — one reading column for prose, full-width scrolling data tables, sticky section index of E0–E4. */
:root{
  --bg:#f5f7fa; --surface:#ffffff; --fg:#17202b; --muted:#5b6777; --line:#d6dce5;
  --accent:#b8611c; --image:#c8742b; --image2:#e9a96c; --text:#2f6aa3; --text2:#8cb4dc; --lang:#6f7d8c;
  --heat:#c8742b; --pos:#1f7a52; --neg:#b23b2e;
  --o-success:#2e8b57; --o-dead:#b23b2e; --o-unfin:#d49a3a; --o-nopush:#8d99a6; --o-none:#c9d1db;
  --f-display:"Noto Serif SC","Songti SC",serif; --f-body:"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif; --f-data:"IBM Plex Mono",ui-monospace,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#11161d; --surface:#18202a; --fg:#e5eaf1; --muted:#9aa6b5; --line:#2b3542;
  --accent:#e59a52; --image:#e08e45; --image2:#f2b98a; --text:#6ea8dc; --text2:#a9cbec; --lang:#97a5b4;
  --heat:#e08e45; --pos:#5cc493; --neg:#ef7a6c;
  --o-success:#4fb37f; --o-dead:#e2675a; --o-unfin:#e2b25c; --o-nopush:#7d8a98; --o-none:#3a4553; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#11161d; --surface:#18202a; --fg:#e5eaf1; --muted:#9aa6b5; --line:#2b3542;
  --accent:#e59a52; --image:#e08e45; --image2:#f2b98a; --text:#6ea8dc; --text2:#a9cbec; --lang:#97a5b4;
  --heat:#e08e45; --pos:#5cc493; --neg:#ef7a6c;
  --o-success:#4fb37f; --o-dead:#e2675a; --o-unfin:#e2b25c; --o-nopush:#7d8a98; --o-none:#3a4553; color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.7 var(--f-body);margin:0}
.page{max-width:1180px;margin:0 auto;padding-block:28px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header.top{display:grid;gap:6px;padding-block:8px 18px;border-bottom:2px solid var(--fg)}
.eyebrow{font:500 12px/1.4 var(--f-data);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:700 clamp(26px,4vw,38px)/1.2 var(--f-display);margin:0;text-wrap:balance}
h2{font:700 24px/1.3 var(--f-display);margin:44px 0 10px;padding-top:12px;border-top:1px solid var(--line);text-wrap:balance}
h3{font:600 16px/1.4 var(--f-body);margin:26px 0 8px}
h4{font:600 13px/1.4 var(--f-body);margin:0 0 4px;color:var(--muted)}
p,li{max-width:72ch} .lede{font-size:16px;color:var(--fg)}
nav.toc{position:sticky;top:env(safe-area-inset-top,0px);z-index:2;background:var(--bg);display:flex;flex-wrap:wrap;gap:4px 14px;padding-block:8px;border-bottom:1px solid var(--line);font:500 13px var(--f-body)}
nav.toc a{color:var(--muted);text-decoration:none} nav.toc a:hover,nav.toc a:focus-visible{color:var(--accent);outline:none;text-decoration:underline}
.callout{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--accent);padding:12px 16px;margin:14px 0;max-width:none}
.callout p,.callout li{max-width:none}
.keys{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:16px 0}
.key{background:var(--surface);border:1px solid var(--line);padding:12px 14px;min-width:0}
.key b{display:block;font:600 14px/1.5 var(--f-body);margin-bottom:4px}
.key p{margin:0;font-size:14px;color:var(--muted)}
.tw{overflow-x:auto;margin:6px 0 4px;border:1px solid var(--line);background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top;white-space:nowrap}
thead th{font:600 12px/1.35 var(--f-body);color:var(--muted);background:var(--bg);position:sticky;top:0;text-align:right;white-space:normal;min-width:64px}
thead th:first-child,th.mdl{text-align:left}
th.mdl{font-weight:600;min-width:170px} th.mdl span{display:block} th.mdl small{display:block;font-weight:400;color:var(--muted);font-size:11px}
td.v{font-family:var(--f-data);font-variant-numeric:tabular-nums;background:color-mix(in srgb,var(--heat) calc(var(--v,0)*42%),transparent)}
td .m{display:block;font-weight:500} td .ci{display:block;font-size:10.5px;color:var(--muted)}
td.diff{background:none} td.diff.pos .m{color:var(--pos)} td.diff.neg .m{color:var(--neg)}
td.na{color:var(--muted);text-align:center} td.num{font-family:var(--f-data);font-variant-numeric:tabular-nums}
td.note{text-align:left;white-space:normal;min-width:180px;font-size:12.5px}
td.st{text-align:left} td.st small{display:block;color:var(--muted);font-family:var(--f-data);font-size:11px}
td.st.ok{color:var(--pos)} td.st.part{color:var(--accent)}
table.small td,table.small th{padding:4px 7px}
.grids{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}
.grid3{min-width:0}
figure{margin:18px 0;min-width:0} figcaption{font:600 14px/1.4 var(--f-body);margin-bottom:6px}
.charts{display:grid;gap:8px}
svg.chart{width:100%;height:auto;display:block;background:var(--surface);border:1px solid var(--line)}
svg .grid{stroke:var(--line);stroke-width:1} svg .ref{stroke:var(--fg);stroke-dasharray:3 3}
svg text{fill:var(--muted);font:11px var(--f-body)} svg .glabel{fill:var(--fg);font-size:12px} svg .val{fill:var(--fg);font:10.5px var(--f-data)} svg .na{fill:var(--muted)}
svg .c-image,.lg i.c-image{fill:var(--image);background:var(--image)} svg .c-image2,.lg i.c-image2{fill:var(--image2);background:var(--image2)}
svg .c-text,.lg i.c-text{fill:var(--text);background:var(--text)} svg .c-text2,.lg i.c-text2{fill:var(--text2);background:var(--text2)}
svg .c-lang,.lg i.c-lang{fill:var(--lang);background:var(--lang)}
svg .o-success,.lg i.o-success{fill:var(--o-success);background:var(--o-success)} svg .o-dead,.lg i.o-dead{fill:var(--o-dead);background:var(--o-dead)}
svg .o-unfin,.lg i.o-unfin{fill:var(--o-unfin);background:var(--o-unfin)} svg .o-nopush,.lg i.o-nopush{fill:var(--o-nopush);background:var(--o-nopush)}
svg .o-none,.lg i.o-none{fill:var(--o-none);background:var(--o-none)}
svg path.ln{fill:none;stroke-width:2} svg path.ln.c-image{stroke:var(--image)} svg path.ln.c-text{stroke:var(--text)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--muted);margin-top:6px}
.lg i{display:inline-block;width:11px;height:11px;margin-right:5px;vertical-align:-1px;border-radius:2px}
.foot{font-size:12.5px;color:var(--muted)}
@media (max-width:600px){h2{font-size:21px} th.mdl{min-width:130px}}
</style>
"""


TITLE = 'SokoState-Bench v0.6 实验结果'


def render(D, notes, asof=''):
    """The whole page (a body fragment with its own <title> and <style>) as one string."""
    matched = matched_section(D, notes)
    toc = ''.join(f'<a href="#{i}">{l}</a>' for i, l in (('summary', '摘要'), ('status', '运行状态'), ('ladder', '四档对照'), ('e0', 'E0'), ('e1', 'E1'), ('e2', 'E2'),
                                                       ('e3', 'E3'), ('e4', 'E4')) + ((('matched', '同题对比'),) if matched else ())
                  + (('answers', '三个研究问题'), ('caveats', '解读时要注意'), ('method', '方法与数据')))
    page = [f'<title>{TITLE}</title>', '<meta name="claude:viewport-fit-sides" content="cover">',
            '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Noto+Sans+SC:wght@400;500;600;700&family=Noto+Serif+SC:wght@600;700&display=swap">',
            CSS, '<div class="page">',
            f'<header class="top"><span class="eyebrow">SokoState-Bench v0.6 · E0–E4 · {esc(asof)}</span><h1>{TITLE}</h1>{notes.get("lede", "")}</header>',
            f'<nav class="toc" aria-label="目录">{toc}</nav>',
            f'<section id="summary"><h2>摘要</h2>{notes.get("summary", "")}</section>',
            status_section(D, notes), ladder_section(D, notes), e0_section(D, notes), e1_section(D, notes), e2_section(D, notes), e3_section(D, notes), e4_section(D, notes),
            matched,
            f'<section id="answers"><h2>三个研究问题</h2>{notes.get("answers", "")}</section>',
            f'<section id="caveats"><h2>解读时要注意</h2>{notes.get("caveats", "")}</section>',
            f'<section id="method"><h2>方法与数据</h2>{notes.get("method", "")}</section>', '</div>']
    return '\n'.join(page)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports', required=True); p.add_argument('--notes', required=True); p.add_argument('--out', required=True); p.add_argument('--asof', default='')
    a = p.parse_args()
    D = Data(a.reports); notes = json.loads(Path(a.notes).read_text())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(render(D, notes, a.asof), encoding='utf-8')
    print(json.dumps(dict(out=a.out, runs=len(D.runs), bytes=Path(a.out).stat().st_size)))


if __name__ == '__main__':
    main()
