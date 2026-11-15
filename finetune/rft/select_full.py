# v0.14 RFT full-sampling subset (2026-11-02, user: 2 GPU pairs): from the pools minus pilot items,
# E4 400 boards (all 4 lengths each, balanced by size) -> 1600 items; E3 900 items balanced size x type (60 each). seed 14.
import json, random
from collections import defaultdict
rng = random.Random(14)
load = lambda f: [json.loads(l) for l in open(f)]
e4 = [r for r in load("data/E4_pool.jsonl") if not r.get("pilot")]
e4p = {r["id"] for r in load("data/E4_pilot.jsonl")}; e4 = [r for r in e4 if r["id"] not in e4p]
boards = defaultdict(list)
for r in e4: boards[(r["n"], r["board_id"])].append(r)
by_n = defaultdict(list)
for (n, b), rs in sorted(boards.items()):
    if len(rs) == 4: by_n[n].append(b)
quota = {6: 134, 8: 133, 10: 133}; pick = set()
for n, bs in sorted(by_n.items()): rng.shuffle(bs); pick |= set(bs[:quota[n]]); print("E4 n", n, "boards avail", len(bs))
o4 = [r for r in e4 if r["board_id"] in pick]
e3p = {r["id"] for r in load("data/E3_pilot.jsonl")}
e3 = [r for r in load("data/E3_pool.jsonl") if r["id"] not in e3p and not r.get("pilot")]
cell = defaultdict(list)
for r in e3: cell[(r["n"], r["type"])].append(r)
o3 = []
for k, rs in sorted(cell.items()): rng.shuffle(rs); o3 += rs[:60]; print("E3", k, len(rs))
for f, rs in (("data/E4_full.jsonl", o4), ("data/E3_full.jsonl", o3)):
    open(f, "w").write("".join(json.dumps(r) + "\n" for r in rs)); print(f, len(rs))
