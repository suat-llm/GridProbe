"""
soko_eval.py —— 读模型输出、解析答案、统计区间                    SokoState-Bench v0.6 共享代码
================================================================================================
【输入】
  items.jsonl：出题脚本写出的题目，每行一题（必有 sample_id、answer、board_id/level_id）。
  raw 文件：推理脚本写出的模型输出，每行一条：
      {"sample_id": "...", "model": "Qwen3-VL-8B-Instruct", "repeat": 0, "final_text": "模型最终回答"}
      （没有 final_text 时用 raw_text；思考模型请把思考内容放在 thinking_text，或保留 </think> 标记）
【输出】parse_answer() 给出解析后的 dict；bootstrap_ci() 给出均值与 95% 区间。
================================================================================================
"""
from __future__ import annotations
import csv, glob, json, os, random, re


def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')


def write_csv(path, rows, header=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = list(rows)
    header = header or (list(rows[0].keys()) if rows else [])
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header); w.writeheader()
        for r in rows: w.writerow(r)


def load_raw(patterns):
    """读一个或多个 raw 文件（支持通配符），返回列表。repeat 缺省为 0。"""
    out = []
    for p in ([patterns] if isinstance(patterns, str) else patterns):
        for f in sorted(glob.glob(p)):
            for r in load_jsonl(f):
                r.setdefault('repeat', 0); out.append(r)
    return out


def _integrated():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from runtime import schemas
    return schemas

def strip_thinking(text):
    return _integrated().strip_thinking(text)

def parse_answer(text):
    return _integrated().last_json(strip_thinking(text))

def as_pos(v):
    return _integrated().position(v)


def bootstrap_ci(by_group: dict, n_boot=10000, seed=20261015):
    """by_group = {board_id: [0/1 或数值, ...]}。按棋盘重采样，返回 (均值, 下界, 上界)。"""
    keys = list(by_group); vals = [by_group[k] for k in keys]
    flat = [x for v in vals for x in v]
    if not flat: return (float('nan'),) * 3
    mean = sum(flat) / len(flat); rng = random.Random(seed); stats = []
    for _ in range(n_boot):
        s = c = 0
        for _ in keys:
            v = vals[rng.randrange(len(keys))]; s += sum(v); c += len(v)
        stats.append(s / c if c else 0)
    stats.sort()
    return mean, stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def paired_diff_ci(a: dict, b: dict, n_boot=10000, seed=20261015):
    """两条件之差（a − b），a、b = {board_id: [值...]}，只用两边都有的棋盘配对重采样。"""
    keys = [k for k in a if k in b and a[k] and b[k]]
    if not keys: return (float('nan'),) * 3
    da = {k: sum(a[k]) / len(a[k]) for k in keys}; db = {k: sum(b[k]) / len(b[k]) for k in keys}
    diff = [da[k] - db[k] for k in keys]; mean = sum(diff) / len(diff)
    rng = random.Random(seed); stats = []
    for _ in range(n_boot):
        smp = [diff[rng.randrange(len(diff))] for _ in diff]; stats.append(sum(smp) / len(smp))
    stats.sort()
    return mean, stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def fmt_ci(t):
    m, lo, hi = t
    return f'{m:.3f} [{lo:.3f}, {hi:.3f}]'
