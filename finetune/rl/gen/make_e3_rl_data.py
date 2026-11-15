# -*- coding: utf-8 -*-
"""make_e3_rl_data.py -- new E3-style (one-step rule) items for the RL pilot (A+RL GRPO / A+SFT control), image modality only.
Boards: the benchmark's own reverse-push generator (soko_engine.generate_by_pushes, k in {2,3}, wall ratio 0.1/0.2, push range 2..15,
as runtime/dataset.py does for E3), fresh seed, sizes 6..12 with equal quotas, one board per wall layout, wall layouts in
benchmark_layout_hashes.txt excluded, train/val split by wall layout. Items: candidates enumerated exactly like
runtime.dataset.e3_candidates (player on any non-box floor cell x UDLR, plus the 'constructed' box_box states), the five types balanced
per (split,size), directions balanced within type, at most 2 items per board (different types). Ground truth from soko_engine.step_type /
Level.step, verified by runtime.independent_validation.verify_replay (second, independent engine).
Rendering: skin_maker.render_map (same renderer as the benchmark), skin warehouse/flat, line on/off, ruler on/off each 50% (as the FT data).
Prompt: prompts.prompt_e3 (byte-identical to the formal E3 template); for ruler=True images the E12 ruler sentence (prompts.RULER_IMG) is
inserted between the legend paragraph and the coordinate paragraph (the same position prompt_e12 uses), since prompt_e3 has no ruler option.
Run with cwd = code-v11 (imports runtime.*).
"""
import argparse, collections, json, os, random, sys, hashlib
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
from soko_engine import Level, generate_by_pushes, layout_hash, step_type, DIRS, STEP_TYPES  # noqa
from soko_map import to_text  # noqa
from skin_maker import render_map, legend_for  # noqa
import prompts as P  # noqa
import soko_engine  # noqa
from runtime.independent_validation import verify_replay  # noqa

SIZES = list(range(6, 13)); SKINS = ('warehouse', 'flat')


def prompt_for(rows, action, skin, ruler):
    n = len(rows); legend = legend_for(skin)
    p = P.prompt_e3('image', action=action, n=n, m=n, legend=legend)
    if ruler:
        head = P._join(P.RULES, P.legend_img(legend)); assert p.startswith(head + '\n')
        p = P._join(head, P.RULER_IMG, p[len(head) + 1:])
    return p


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


def split_quota(total):
    base, extra = divmod(total, len(SIZES)); return {n: base + (1 if i < extra else 0) for i, n in enumerate(SIZES)}


def type_quota(total):
    base, extra = divmod(total, 5); return {t: base + (1 if i < extra else 0) for i, t in enumerate(STEP_TYPES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--n_train', type=int, default=8000); ap.add_argument('--n_val', type=int, default=500)
    ap.add_argument('--seed', type=int, default=20261101); ap.add_argument('--exclude_hashes', required=True)
    ap.add_argument('--per_board', type=int, default=2)
    ap.add_argument('--max_per_layout', type=int, default=8, help='max boards (different box/goal/player placements) per wall layout')
    ap.add_argument('--shard', type=int, default=None); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--finalize', action='store_true', help='merge shard_*.jsonl into the final files')
    a = ap.parse_args()
    excl = set(open(a.exclude_hashes).read().split())
    if a.finalize: return finalize(a, excl)
    rng = random.Random(f'{a.seed}|shard{a.shard}')
    # shards own disjoint wall-layout sets (md5 layout hash mod nshards), so per-layout caps and the train/val split by layout hold globally
    _orig_room = soko_engine.random_room

    def room_in_shard(n, wall_ratio, rng_):
        while True:
            walls, floor = _orig_room(n, wall_ratio, rng_)
            if walls is None: return walls, floor
            rows = ['#' * n] + ['#' + ''.join('#' if (r, c) in walls else '_' for c in range(2, n)) + '#' for r in range(2, n)] + ['#' * n]
            if int(layout_hash(rows), 16) % a.nshards == a.shard: return walls, floor
    soko_engine.random_room = room_in_shard
    layout_uses = collections.Counter(); layout_split = {}; seen_board = set()
    out_img = os.path.join(a.out, 'images'); os.makedirs(out_img, exist_ok=True)
    gq = {sp: {n: type_quota(v) for n, v in split_quota(tot).items()} for sp, tot in (('train', a.n_train), ('val', a.n_val))}
    units = [(sp, n, t) for sp in ('train', 'val') for n in SIZES for t in STEP_TYPES for _ in range(gq[sp][n][t])]
    q = {sp: {n: {t: 0 for t in STEP_TYPES} for n in SIZES} for sp in ('train', 'val')}
    for j, (sp, n, t) in enumerate(units):
        if j % a.nshards == a.shard: q[sp][n][t] += 1
    left = lambda sp, n: sum(q[sp][n].values())
    dir_used = collections.Counter(); seen_layout = set(); gen = collections.Counter(); items = []; i = 0
    while any(left(sp, n) for sp in q for n in SIZES):
        n = rng.choice([s for s in SIZES if left('train', s) or left('val', s)])
        k = rng.choice([2, 3]); wr = rng.choice([0.1, 0.2]); gen['drawn'] += 1
        cand = generate_by_pushes(n, k, wr, 2, 15, rng, node_limit=60000)
        if cand is None: gen['no_reverse_candidate'] += 1; continue
        rows, _ = cand; lh = layout_hash(rows)
        if lh in excl: gen['excluded_benchmark_layout'] += 1; continue
        assert int(lh, 16) % a.nshards == a.shard
        if '\n'.join(rows) in seen_board: gen['duplicate_board'] += 1; continue
        if layout_uses[lh] >= a.max_per_layout: gen['layout_cap'] += 1; continue
        sp = layout_split.get(lh)
        if sp is None:
            lv, lt = left('val', n), left('train', n)
            sp = layout_split[lh] = 'val' if rng.random() < lv / (lv + lt) else 'train'
        if not left(sp, n): gen['split_size_full'] += 1; continue
        seen_board.add('\n'.join(rows)); layout_uses[lh] += 1; seen_layout.add(lh)
        bytype = collections.defaultdict(list)
        for c in candidates(rows): bytype[c[2]].append(c)
        used = 0
        need = sorted([t for t in STEP_TYPES if q[sp][n][t] and bytype[t]], key=lambda t: (-q[sp][n][t], rng.random()))
        for t in need[:a.per_board]:
            pool = bytype[t]
            nat = [c for c in pool if not c[3]]
            if nat: pool = nat   # constructed box_box states only when the board has no natural one (as the benchmark)
            dmin = min(dir_used[(t, c[1])] for c in pool)
            pool = [c for c in pool if dir_used[(t, c[1])] == dmin]
            r2, act, typ, constructed = pool[rng.randrange(len(pool))]
            trace = verify_replay(r2, act)   # independent engine
            assert trace[0]['type'] == typ
            L = Level(r2); start = list(L.player); end = trace[-1]['player']
            skin = rng.choice(SKINS); line = rng.random() < 0.5; ruler = rng.random() < 0.5
            img = os.path.join(out_img, f's{a.shard:02d}_{i:05d}.png')
            render_map(r2, img, skin=skin, line=line, ruler=ruler)
            ans = {'start': start, 'type': typ, 'end': list(end)}
            items.append(dict(id=f'e3rl-s{a.shard:02d}-{i:05d}', split=sp, n=n, k=k, skin=skin, line=line, ruler=ruler, rows=r2, action=act, type=typ,
                              constructed=constructed, layout_hash=lh, image=img, prompt=prompt_for(r2, act, skin, ruler), answer=ans))
            q[sp][n][t] -= 1; dir_used[(t, act)] += 1; used += 1; i += 1
            if i % 500 == 0: print(i, 'items', dict(gen), flush=True)
        if not used: gen['board_no_needed_type'] += 1
    with open(os.path.join(a.out, f'shard_{a.shard:02d}.jsonl'), 'w') as f:
        for it in items: f.write(json.dumps(it) + '\n')
    json.dump(dict(gen), open(os.path.join(a.out, f'shard_{a.shard:02d}.gen.json'), 'w'))


def finalize(a, excl):
    import glob
    rng = random.Random(f'{a.seed}|finalize'); items = []; gen = collections.Counter(); seen = set(); dup = 0
    for fn in sorted(glob.glob(os.path.join(a.out, 'shard_*.jsonl'))):
        gen.update(json.load(open(fn[:-6] + '.gen.json')))
        sh = [json.loads(l) for l in open(fn)]
        lay = {it['layout_hash'] for it in sh}
        dup += len(lay & seen)   # must stay 0 (layouts are shard-disjoint)
        items.extend(sh); seen |= lay
    gen['cross_shard_shared_layouts'] = dup; assert dup == 0
    for sp in ('train', 'val'):
        arr = [it for it in items if it['split'] == sp]; rng.shuffle(arr)
        with open(os.path.join(a.out, f'{sp}_meta.jsonl'), 'w') as f:
            for it in arr: f.write(json.dumps(it) + '\n')
        with open(os.path.join(a.out, f'{sp}_sft_swift.jsonl'), 'w') as f:
            for it in arr:
                f.write(json.dumps({'messages': [{'role': 'user', 'content': '<image>' + it['prompt']},
                                                 {'role': 'assistant', 'content': json.dumps(it['answer'])}], 'images': [it['image']]}, ensure_ascii=False) + '\n')
        with open(os.path.join(a.out, f'{sp}_grpo_swift.jsonl'), 'w') as f:
            for it in arr:
                f.write(json.dumps({'messages': [{'role': 'user', 'content': '<image>' + it['prompt']}], 'images': [it['image']],
                                    'solution': json.dumps(it['answer']), 'e3_action': it['action'], 'item_id': it['id']}, ensure_ascii=False) + '\n')
    C = collections.Counter
    stats = {'args': vars(a), 'generator': dict(gen)}
    for sp in ('train', 'val'):
        arr = [it for it in items if it['split'] == sp]
        stats[sp] = {'n': len(arr), 'type': dict(C(it['type'] for it in arr)), 'size': dict(sorted(C(it['n'] for it in arr).items())),
                     'type_x_action': {f'{t}/{d}': c for (t, d), c in sorted(C((it['type'], it['action']) for it in arr).items())},
                     'skin': dict(C(it['skin'] for it in arr)), 'line': dict(C(str(it['line']) for it in arr)), 'ruler': dict(C(str(it['ruler']) for it in arr)),
                     'k': dict(C(it['k'] for it in arr)), 'constructed_box_box': sum(it['constructed'] for it in arr),
                     'boards': len({it['layout_hash'] for it in arr}), 'has_star': sum(any('*' in r for r in it['rows']) for it in arr),
                     'player_on_goal': sum(any('+' in r for r in it['rows']) for it in arr)}
    tr = {it['layout_hash'] for it in items if it['split'] == 'train'}; va = {it['layout_hash'] for it in items if it['split'] == 'val'}
    stats['layout_overlap_train_val'] = len(tr & va); stats['max_boards_per_layout_cap'] = a.max_per_layout
    stats['wall_layouts'] = len(tr | va); stats['duplicate_state_action'] = len(items) - len({('\n'.join(it['rows']), it['action']) for it in items}); stats['layout_overlap_benchmark'] = len((tr | va) & excl)
    json.dump(stats, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1); print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
