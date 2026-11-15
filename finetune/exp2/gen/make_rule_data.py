# -*- coding: utf-8 -*-
"""make_rule_data.py -- FT plan v2.1 section 3, Experiment 2 (optional): "Instruct model, fix the brain" (Instruct-E2rule).
Written 2026-11-02 (the plan names this script but it was never delivered); adapted from ft-v11/rl/gen/make_e3_rl_data.py (board/candidate
logic) and ft-v11/rft/make_rft_data.py (text prompt + checks).
PURE TEXT E3-style one-step rule items: text board + one action -> {"start","type","end"}. No images, no localisation items, no thinking.
Boards: the benchmark's own reverse-push generator (soko_engine.generate_by_pushes, k in {2,3}, wall ratio 0.1/0.2, push range 2..15, as
runtime/dataset.py does for E3), fresh seed, sizes 6..12 with equal quotas, at most --max_per_layout boards per wall layout, wall layouts
listed in --exclude_hashes (benchmark E0/E12/E3/E4 + maze, 987 hashes) excluded, train/val split by wall layout (no shared layout).
Items: candidates enumerated exactly like runtime.dataset.e3_candidates (player on any non-box floor cell x UDLR, plus 'constructed'
box_box states only when the board has no natural one), the five types balanced per (split, size) => 20% each, directions balanced
within (size, type), at most 2 items per board (different types). Truth from soko_engine.step_type, verified by
runtime.independent_validation.verify_replay (second, independent engine).
Prompt: prompts.prompt_e3('text', ..., text=to_text(rows)) -- the formal E3 text prompt (checked byte-identical on all benchmark E3 text
items in --finalize). Target: json.dumps(answer) (answer-only, as the RL SFT arm).
Shards own disjoint wall-layout sets (layout hash mod nshards). Run with cwd = code-v11.
Usage: --out DIR --shard i --nshards N ; then --out DIR --finalize."""
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
from soko_engine import Level, generate_by_pushes, layout_hash, step_type, DIRS, STEP_TYPES  # noqa
from soko_map import to_text  # noqa
import prompts as P  # noqa
import soko_engine  # noqa
from runtime.independent_validation import verify_replay  # noqa

SIZES = list(range(6, 13))


def prompt_e3_text(rows, action):
    return P.prompt_e3('text', action=action, n=len(rows), m=len(rows[0]), legend=None, text=to_text(rows))


def candidates(rows):
    """same enumeration as runtime.dataset.e3_candidates (natural + constructed)."""
    L = Level(rows); out = []
    for q in sorted(L.floor - set(L.boxes)):
        r2 = L.rows(player=q)
        for a in 'UDLR': out.append((r2, a, step_type(L, q, L.boxes, a), False))
    for b1 in sorted(L.boxes):
        for a, (dr, dc) in DIRS.items():
            q = (b1[0] - dr, b1[1] - dc); front = (b1[0] + dr, b1[1] + dc)
            if q not in L.floor or q in L.boxes or front not in L.floor or front in L.boxes or front == L.player: continue
            for b2 in sorted(L.boxes):
                if b2 == b1: continue
                boxes = tuple(front if b == b2 else b for b in L.boxes); r2 = L.rows(player=q, boxes=boxes)
                if step_type(L, q, boxes, a) == 'box_box': out.append((r2, a, 'box_box', True))
    return out


def cell_quota(total):
    """(size, type) quotas: equal per cell, remainder spread so that every type gets exactly total/5 (total % 5 == 0) and sizes differ by <= 1."""
    base, extra = divmod(total, len(SIZES) * 5); q = {n: {t: base for t in STEP_TYPES} for n in SIZES}
    for j in range(extra): q[SIZES[j % len(SIZES)]][STEP_TYPES[j % 5]] += 1
    return q


def gen(a, excl):
    rng = random.Random(f'{a.seed}|shard{a.shard}')
    orig = soko_engine.random_room

    def room_in_shard(n, wall_ratio, rng_):
        for _ in range(5000):   # give up (generate_by_pushes then returns None) if this shard owns no layout for (n, wall_ratio)
            walls, floor = orig(n, wall_ratio, rng_)
            if walls is None: return walls, floor
            rows = ['#' * n] + ['#' + ''.join('#' if (r, c) in walls else '_' for c in range(2, n)) + '#' for r in range(2, n)] + ['#' * n]
            if int(layout_hash(rows), 16) % a.nshards == a.shard: return walls, floor
        return None, None
    soko_engine.random_room = room_in_shard
    gq = {sp: cell_quota(tot) for sp, tot in (('train', a.n_train), ('val', a.n_val))}
    units = [(sp, n, t) for sp in ('train', 'val') for n in SIZES for t in STEP_TYPES for _ in range(gq[sp][n][t])]
    q = {sp: {n: {t: 0 for t in STEP_TYPES} for n in SIZES} for sp in ('train', 'val')}
    for j, (sp, n, t) in enumerate(units):
        if j % a.nshards == a.shard: q[sp][n][t] += 1
    left = lambda sp, n: sum(q[sp][n].values())
    layout_uses = collections.Counter(); layout_split = {}; seen_board = set(); dir_used = collections.Counter(); g = collections.Counter()
    items = []; i = 0
    while any(left(sp, n) for sp in q for n in SIZES):
        n = rng.choice([s for s in SIZES if left('train', s) or left('val', s)])
        k = rng.choice([2, 3]); wr = rng.choice([0.1, 0.2]); g['drawn'] += 1
        if g['drawn'] % 2000 == 0: print('drawn', g['drawn'], 'items', i, 'left', {sp: {nn: left(sp, nn) for nn in SIZES if left(sp, nn)} for sp in q}, dict(g), flush=True)
        assert g['drawn'] < 3000000, ('STALLED', dict(g), {sp: {nn: left(sp, nn) for nn in SIZES} for sp in q})
        cand = generate_by_pushes(n, k, wr, 2, 15, rng, node_limit=60000)
        if cand is None: g['no_reverse_candidate'] += 1; continue
        rows, _ = cand; lh = layout_hash(rows)
        if lh in excl: g['excluded_benchmark_layout'] += 1; continue
        assert int(lh, 16) % a.nshards == a.shard
        if '\n'.join(rows) in seen_board: g['duplicate_board'] += 1; continue
        if layout_uses[lh] >= a.max_per_layout: g['layout_cap'] += 1; continue
        sp = layout_split.get(lh)
        if sp is None:
            lv, lt = left('val', n), left('train', n)
            if lv + lt == 0: g['size_full'] += 1; continue
            sp = layout_split[lh] = 'val' if rng.random() < lv / (lv + lt) else 'train'
        if not left(sp, n): g['split_size_full'] += 1; continue
        seen_board.add('\n'.join(rows)); layout_uses[lh] += 1
        bytype = collections.defaultdict(list)
        for c in candidates(rows): bytype[c[2]].append(c)
        used = 0
        need = sorted([t for t in STEP_TYPES if q[sp][n][t] and bytype[t]], key=lambda t: (-q[sp][n][t], rng.random()))
        for t in need[:a.per_board]:
            pool = bytype[t]; nat = [c for c in pool if not c[3]]
            if nat: pool = nat
            dmin = min(dir_used[(n, t, c[1])] for c in pool); pool = [c for c in pool if dir_used[(n, t, c[1])] == dmin]
            r2, act, typ, constructed = pool[rng.randrange(len(pool))]
            trace = verify_replay(r2, act); assert trace[0]['type'] == typ
            L = Level(r2); ans = {'start': list(L.player), 'type': typ, 'end': list(trace[-1]['player'])}
            items.append(dict(id=f'e2rule-s{a.shard:02d}-{i:05d}', split=sp, n=n, m=n, k=k, wall_ratio=wr, rows=r2, action=act, type=typ,
                              constructed=constructed, layout_hash=lh, source_rows=rows, prompt=prompt_e3_text(r2, act), answer=ans))
            q[sp][n][t] -= 1; dir_used[(n, t, act)] += 1; used += 1; i += 1
        if not used: g['board_no_needed_type'] += 1
    tmp = os.path.join(a.out, f'shard_{a.shard:02d}.jsonl')
    with open(tmp + '.tmp', 'w') as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + '\n')
    json.dump(dict(g), open(os.path.join(a.out, f'shard_{a.shard:02d}.gen.json'), 'w')); os.replace(tmp + '.tmp', tmp)


def finalize(a, excl):
    from runtime.schemas import score
    C = collections.Counter; res = {}
    rng = random.Random(f'{a.seed}|finalize'); items = []; gen_c = C(); seen = set(); dup = 0
    for fn in sorted(glob.glob(os.path.join(a.out, 'shard_*.jsonl'))):
        gen_c.update(json.load(open(fn[:-6] + '.gen.json')))
        sh = [json.loads(l) for l in open(fn)]; lay = {it['layout_hash'] for it in sh}
        dup += len(lay & seen); items.extend(sh); seen |= lay
    gen_c['cross_shard_shared_layouts'] = dup
    # 1) prompt reproduction on every benchmark E3 text item
    pub = {json.loads(l)['sample_id']: json.loads(l) for l in open('data/public/E3.jsonl')}
    idx = {t: [json.loads(l) for l in open(f'data/private/{t}-index.jsonl')] for t in ('E0', 'E12', 'E3', 'E4')}
    same = tot = 0
    for x in idx['E3']:
        if x['condition']['name'] != 'text': continue
        tot += 1; same += prompt_e3_text(x['rows'], x['action']) == pub[x['sample_id']]['prompt']
    res['benchmark_E3_text_prompt_identical'] = f'{same}/{tot}'
    # 2) leakage / duplicates
    bh = {layout_hash(x['rows']) for t in idx for x in idx[t]}; mine = {it['layout_hash'] for it in items}
    res['exclusion_file_hashes'] = len(excl); res['benchmark_layouts(E0,E12,E3,E4 index-recomputed)'] = len(bh)
    res['benchmark_layouts_missing_from_exclusion_file'] = len(bh - excl)
    res['new_layouts'] = len(mine); res['recomputed_hash_mismatch'] = sum(layout_hash(it['source_rows']) != it['layout_hash'] for it in items)
    res['overlap_with_benchmark_layouts'] = len(mine & bh); res['overlap_with_exclusion_file(benchmark+maze)'] = len(mine & excl)
    bstates = {'\n'.join(x['rows']) for t in ('E3', 'E4') for x in idx[t]}
    res['overlap_full_state_with_benchmark_E3_E4'] = len({'\n'.join(it['rows']) for it in items} & bstates)
    tr = {it['layout_hash'] for it in items if it['split'] == 'train'}; va = {it['layout_hash'] for it in items if it['split'] == 'val'}
    res['layout_overlap_train_val'] = len(tr & va); res['cross_shard_shared_layouts'] = dup
    res['duplicate_ids'] = len(items) - len({it['id'] for it in items})
    res['duplicate_state_action'] = len(items) - len({('\n'.join(it['rows']), it['action']) for it in items})
    for name, path in (('RL', '/path/to/gridprobe-workdir/ft-v11/rl/data/{sp}_meta.jsonl'),):
        try: res[f'overlap_with_{name}_data_layouts(info)'] = len(mine & {json.loads(l)['layout_hash'] for sp in ('train', 'val') for l in open(path.format(sp=sp))})
        except Exception as e: res[f'overlap_with_{name}_data_layouts(info)'] = str(e)
    try: res['overlap_with_RFT_pool_layouts(info)'] = len(mine & {json.loads(l)['layout_hash'] for t in ('E3', 'E4') for l in open(f'/path/to/gridprobe-workdir/ft-v11/rft/data/{t}_pool.jsonl')})
    except Exception as e: res['overlap_with_RFT_pool_layouts(info)'] = str(e)
    # 3) gold answers through the official scorer
    gs = C(); bad_prompt = 0
    for it in items:
        r = score('E3', it['answer'], {'rows': it['rows'], 'n': it['n'], 'm': it['m'], 'action': it['action']},
                  {'raw': json.dumps(it['answer']), 'response_status': 'COMPLETED'})
        gs[f"joint={r['joint']},start={r['start']},type={r['type']},end={r['end']}"] += 1
        bad_prompt += it['prompt'] != prompt_e3_text(it['rows'], it['action'])
    res['gold_scores'] = dict(gs); res['prompt_regenerated_mismatch'] = bad_prompt
    res['images_in_data'] = 0
    # 4) write
    for sp in ('train', 'val'):
        arr = sorted([it for it in items if it['split'] == sp], key=lambda it: it['id']); rng.shuffle(arr)
        with open(os.path.join(a.out, f'{sp}_meta.jsonl'), 'w') as f:
            for it in arr: f.write(json.dumps(it, ensure_ascii=False) + '\n')
        with open(os.path.join(a.out, f'{sp}_sft_swift.jsonl'), 'w') as f:
            for it in arr:
                f.write(json.dumps({'messages': [{'role': 'user', 'content': it['prompt']},
                                                 {'role': 'assistant', 'content': json.dumps(it['answer'])}]}, ensure_ascii=False) + '\n')
    stats = {'args': vars(a), 'generator': dict(gen_c)}
    for sp in ('train', 'val'):
        arr = [it for it in items if it['split'] == sp]
        stats[sp] = {'n': len(arr), 'type': dict(C(it['type'] for it in arr)), 'type_pct': {t: round(100 * c / len(arr), 2) for t, c in C(it['type'] for it in arr).items()},
                     'size': dict(sorted(C(it['n'] for it in arr).items())),
                     'type_x_size': {f'{t}/{n}': c for (t, n), c in sorted(C((it['type'], it['n']) for it in arr).items())},
                     'type_x_action': {f'{t}/{d}': c for (t, d), c in sorted(C((it['type'], it['action']) for it in arr).items())},
                     'k': dict(C(it['k'] for it in arr)), 'wall_ratio': dict(C(it['wall_ratio'] for it in arr)),
                     'constructed_box_box': sum(it['constructed'] for it in arr), 'wall_layouts': len({it['layout_hash'] for it in arr}),
                     'boards': len({'\n'.join(it['source_rows']) for it in arr}),
                     'blocked_rate(wall+box_wall+box_box)': round(sum(it['type'] in ('wall', 'box_wall', 'box_box') for it in arr) / len(arr), 4)}
    json.dump(stats, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
    s, t = res['benchmark_E3_text_prompt_identical'].split('/')
    n_tr = stats['train']['n']; n_va = stats['val']['n']
    ok = (s == t and int(t) > 0 and res['overlap_with_benchmark_layouts'] == 0 and res['overlap_with_exclusion_file(benchmark+maze)'] == 0
          and res['benchmark_layouts_missing_from_exclusion_file'] == 0 and res['overlap_full_state_with_benchmark_E3_E4'] == 0
          and res['layout_overlap_train_val'] == 0 and dup == 0 and res['duplicate_ids'] == 0 and res['duplicate_state_action'] == 0
          and res['recomputed_hash_mismatch'] == 0 and res['prompt_regenerated_mismatch'] == 0
          and list(gs) == ['joint=1,start=1,type=1,end=1'] and n_tr == a.n_train and n_va == a.n_val
          and all(c == a.n_train // 5 for c in stats['train']['type'].values()) and all(c == a.n_val // 5 for c in stats['val']['type'].values()))
    res['ALL_CHECKS_PASS'] = bool(ok)
    res['example_prompt'] = items[0]['prompt']; res['example_target'] = json.dumps(items[0]['answer'])
    json.dump(res, open(os.path.join(a.out, 'CHECKS.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith('example')}, indent=1)); print(json.dumps(stats, indent=1))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--n_train', type=int, default=20000); ap.add_argument('--n_val', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261102)
    ap.add_argument('--exclude_hashes', default='/path/to/gridprobe-workdir/ft-v11/gen/benchmark_layout_hashes.txt')
    ap.add_argument('--per_board', type=int, default=2)
    ap.add_argument('--max_per_layout', type=int, default=8, help='max boards (different box/goal/player placements) per wall layout')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--finalize', action='store_true')
    a = ap.parse_args(); excl = set(open(a.exclude_hashes).read().split())
    if a.finalize: sys.exit(finalize(a, excl))
    gen(a, excl)


if __name__ == '__main__':
    main()
