# -*- coding: utf-8 -*-
"""make_r2e0_data.py -- gp1118 experiment 4 (advisor answers 2026-11-18): R2-E0 = Read (R2) training with the targets swapped to full
solutions. Copy of ft-v11/e0sft/gen/make_e0sft_data.py with only: base seed 20261118, quotas 20000 train / 1000 val (Read: 20000/1000),
ALL items image (the LM is frozen, so text items would not train anything), skin warehouse/flat and grid line on/off drawn per item
from a seeded rng (as the Read data make_sft_data_v12.py: SKINS warehouse/flat, line 50 %; no ruler, E0 has no ruler variant),
legend sentence of that skin, condition name img_<skin>_<line|noline>. Original docstring:
make_e0sft_data.py -- E0-SFT (user 2026-11-11 "开跑"): new E0 (full solve) items for direct fine-tuning on E0.

Boards: the benchmark's own E0 bank recipe (runtime/dataset.py generate_bank, task E0): sizes 6/8/10 x box count k 1/2/3,
generate_by_pushes(n, k, wr, lo=2k, hi=20, node_limit=150000), wall ratio rng.choice([0.0,0.1]) for n=6 else [0.1,0.2],
forward Level.solve(limit=400000), minimum pushes in [2k, 20], reference = solver action string, verify_replay(rows, ref, True),
cap = 3*len(ref). Fresh base seed 20261111 (benchmark E0 = 20261015).
Exclusions: wall layouts in ft-v11/gen/benchmark_layout_hashes.txt (benchmark E0/E12/E3/E4 + maze) are never used; this removes the
6x6 empty room (the only wall-ratio-0 layout) so every 6x6 board here has the 2 interior walls of wall ratio 0.1 (23 such layouts
exist outside the benchmark) -- disclosed. Full board states unique. n=8/10: at most one board per wall layout.
Split by wall layout: n=6 -> the 3 layouts with smallest md5 are val; n=8/10 -> md5(layout_hash) last hex digit '0' is val.
Quotas: train 8000 boards (9 cells, 889 x 8 + 888), val 300 (34 x 3 + 33 x 6); each board is used in ONE modality, alternating
image / text inside each (split, cell) in slot order -> 50/50. Image = condition img_warehouse_line (render_map warehouse, line,
no ruler), text = condition text. Prompt = prompts.prompt_e0 exactly as runtime/dataset.py emit (checked byte-identical on the 450
benchmark E0 img_warehouse_line/text prompts). Target = '<think>\\n\\n</think>\\n\\n' + json.dumps({"actions": reference}).
Training uses swift --loss_scale ignore_empty_think, so only the answer JSON (+ <|im_end|>) is in the loss.
Run with cwd = code-v11. Shards: --shard s --nshards N generate over-quota candidates (slot i of cell c handled by shard i % N);
--finalize picks quotas deterministically (cell, slot order), dedupes, renders, writes swift jsonl + checks.
"""
import argparse, collections, hashlib, json, os, random, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
from soko_engine import Level, SolverLimit, generate_by_pushes, layout_hash, quadrant  # noqa
from soko_map import to_text  # noqa
from skin_maker import render_map, legend_for  # noqa
from prompts import prompt_e0  # noqa
from runtime.independent_validation import verify_replay, rows_to_state  # noqa

BASE = 20261118; SIZES = (6, 8, 10); KS = (1, 2, 3); CELLS = [(n, k) for n in SIZES for k in KS]
TRAIN, VAL = 20000, 1000; OVER = 1.30   # candidates per cell = OVER * (train+val quota); extra covers dedupe / split imbalance
THINK = '<think>\n\n</think>\n\n'


def quotas(total):
    b, e = divmod(total, len(CELLS)); return {c: b + (1 if i < e else 0) for i, c in enumerate(CELLS)}


def seed_of(n, k, slot, attempt):
    return int(hashlib.sha256(f'r2e0|{BASE}|{n}|{k}|{slot}|{attempt}'.encode()).hexdigest()[:16], 16)


def md5(s): return hashlib.md5(s.encode()).hexdigest()


def gen_one(n, k, slot, excl):
    lo, hi = 2 * k, 20
    for attempt in range(300):
        rng = random.Random(seed_of(n, k, slot, attempt)); wr = rng.choice([0.0, 0.1] if n == 6 else [0.1, 0.2])
        cand = generate_by_pushes(n, k, wr, lo, hi, rng, node_limit=150000)
        if cand is None: continue
        rows, _ = cand; lh = layout_hash(rows)
        if lh in excl: continue
        L = Level(rows)
        try: pstar, ref = L.solve(limit=400000)
        except SolverLimit: continue
        if pstar is None or not (lo <= pstar <= hi): continue
        verify_replay(rows, ref, True)
        return dict(n=n, m=n, k=k, slot=slot, attempt=attempt, seed=seed_of(n, k, slot, attempt), wall_ratio=wr, rows=rows,
                    p_star=pstar, reference=ref, moves=len(ref), cap=3 * len(ref), layout_hash=lh, quadrant=quadrant(rows))
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--shard', type=int); ap.add_argument('--nshards', type=int)
    ap.add_argument('--finalize', action='store_true'); ap.add_argument('--exclude_hashes', required=True); ap.add_argument('--limit', type=int)
    a = ap.parse_args(); os.makedirs(a.out + '/cand', exist_ok=True)
    excl = {l.split()[0] for l in open(a.exclude_hashes) if l.strip()}
    if a.finalize: return finalize(a, excl)
    qt, qv = quotas(TRAIN), quotas(VAL); path = f'{a.out}/cand/shard{a.shard:03d}.jsonl'
    done = set()
    if os.path.exists(path):
        for l in open(path): r = json.loads(l); done.add((r['n'], r['k'], r['slot']))
    f = open(path, 'a'); cnt = 0
    for (n, k) in CELLS:
        total = int((qt[(n, k)] + qv[(n, k)]) * OVER)
        for slot in range(a.shard, total, a.nshards):
            if (n, k, slot) in done: continue
            b = gen_one(n, k, slot, excl)
            f.write(json.dumps(b if b else dict(n=n, k=k, slot=slot, failed=True)) + '\n'); f.flush(); cnt += 1
            if a.limit and cnt >= a.limit: return
    f.close(); open(f'{a.out}/cand/shard{a.shard:03d}.DONE', 'w').write('ok\n')


def look(sid):
    """per-item skin and grid line (seeded by the sample id): skin warehouse/flat, line 50 % (as the Read data)."""
    rng = random.Random(int(md5('look|' + sid), 16)); return rng.choice(('warehouse', 'flat')), rng.random() < 0.5


def _gold_render(job):
    from runtime.schemas import e0_replay
    sid, mod, rows, ref, cap, out = job
    if mod == 'image':
        skin, line = look(sid); render_map(rows, f'{out}/images/{sid}.png', skin=skin, line=line, ruler=False)
    return sid, e0_replay(Level(rows), ref, cap)['success']


def finalize(a, excl):
    import glob
    sys.path.insert(0, os.getcwd())
    from runtime.schemas import e0_replay, actions as clean_actions
    allc = [json.loads(l) for p in sorted(glob.glob(f'{a.out}/cand/shard*.jsonl')) for l in open(p)]
    failed = sum(1 for r in allc if r.get('failed')); allc = [r for r in allc if not r.get('failed')]
    allc.sort(key=lambda r: (r['n'], r['k'], r['slot']))
    six = sorted({r['layout_hash'] for r in allc if r['n'] == 6}, key=md5); val6 = set(six[:3])
    is_val = lambda r: (r['layout_hash'] in val6) if r['n'] == 6 else md5(r['layout_hash'])[-1] == '0'
    qt, qv = quotas(TRAIN), quotas(VAL); seen_state, seen_layout = set(), set(); pick = collections.defaultdict(list)
    # 6x6 with 1 box has too few distinct states outside the benchmark layouts (2139 train boards available for a 2223 quota):
    # move the shortfall to 6x6 with 2 boxes (total stays 20000); disclosed in CHECKS.json
    SHIFT = 93; qt[(6, 1)] -= SHIFT; qt[(6, 2)] += SHIFT
    drops = collections.Counter()
    for r in allc:
        c = (r['n'], r['k']); sp = 'val' if is_val(r) else 'train'; st = '\n'.join(r['rows'])
        if st in seen_state: drops['dup_state'] += 1; continue
        if r['n'] != 6 and r['layout_hash'] in seen_layout: drops['dup_layout'] += 1; continue
        if len(pick[(sp, c)]) >= (qv if sp == 'val' else qt)[c]: drops['over_quota'] += 1; continue
        seen_state.add(st); seen_layout.add(r['layout_hash']); pick[(sp, c)].append(r)
    short = {f'{sp}/n{c[0]}k{c[1]}': (len(pick[(sp, c)]), (qv if sp == 'val' else qt)[c]) for sp in ('train', 'val') for c in CELLS
             if len(pick[(sp, c)]) < (qv if sp == 'val' else qt)[c]}
    if short: print('SHORT', short); sys.exit(2)
    os.makedirs(a.out + '/images', exist_ok=True); legend = legend_for('warehouse')
    # gold check + rendering in parallel (e0_replay's per-step solvability checks are slow on 10x10 k=3 boards)
    import multiprocessing as mp
    jobs = []
    for sp in ('train', 'val'):
        for c in CELLS:
            for i, r in enumerate(pick[(sp, c)]):
                jobs.append((f'R2E0-{sp}-n{c[0]}k{c[1]}-{i:05d}', 'image', r['rows'], r['reference'], r['cap'], a.out))
    with mp.Pool(int(os.environ.get('NPROC', '48'))) as pool: gold = dict(pool.map(_gold_render, jobs, chunksize=4))
    stats = collections.defaultdict(collections.Counter); gold_ok = 0; nitems = 0
    for sp in ('train', 'val'):
        meta, sw = open(f'{a.out}/{sp}_meta.jsonl', 'w'), open(f'{a.out}/{sp}_swift.jsonl', 'w')
        for c in CELLS:
            for i, r in enumerate(pick[(sp, c)]):
                mod = 'image'; sid = f'R2E0-{sp}-n{c[0]}k{c[1]}-{i:05d}'
                if mod == 'image':
                    img = f'{a.out}/images/{sid}.png'
                    skin, line = look(sid); prompt = prompt_e0('image', legend=legend_for(skin)); user = '<image>' + prompt; images = [img]
                    cond = f'img_{skin}_{"line" if line else "noline"}'; stats[sp][cond] += 1
                else:
                    prompt = prompt_e0('text', text=to_text(r['rows'])); user = prompt; images = []; cond = 'text'
                ans = json.dumps({'actions': r['reference']})
                assert clean_actions(json.loads(ans)['actions']) == r['reference']
                gold_ok += int(gold[sid] == 1); nitems += 1
                rec = {'messages': [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': THINK + ans}]}
                if images: rec['images'] = images
                sw.write(json.dumps(rec, ensure_ascii=False) + '\n')
                meta.write(json.dumps(dict(r, sample_id=sid, split=sp, modality=mod, condition=cond, prompt_sha=md5(prompt))) + '\n')
                stats[sp][f'n{c[0]}k{c[1]}'] += 1; stats[sp][mod] += 1; stats[sp][f'wr{r["wall_ratio"]}'] += 1
        meta.close(); sw.close()
    tr = {json.loads(l)['layout_hash'] for l in open(f'{a.out}/train_meta.jsonl')}; va = {json.loads(l)['layout_hash'] for l in open(f'{a.out}/val_meta.jsonl')}
    res = dict(quota_shift='train n6k1 -93 -> n6k2 +93 (n6k1 states exhausted)', candidates=len(allc) + failed, failed_slots=failed, drops=dict(drops), stats={k: dict(v) for k, v in stats.items()},
               layouts_train=len(tr), layouts_val=len(va), overlap_train_val_layouts=len(tr & va),
               overlap_benchmark_layouts=len((tr | va) & excl), gold_success=f'{gold_ok}/{nitems}')
    res['ALL_CHECKS_PASS'] = res['overlap_train_val_layouts'] == 0 and res['overlap_benchmark_layouts'] == 0 and gold_ok == nitems
    json.dump(res, open(f'{a.out}/CHECKS.json', 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
