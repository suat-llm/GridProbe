# -*- coding: utf-8 -*-
"""make_rft_data.py -- NEW text-input E3-style (one step) and E4-style (multi-step tracking) problems for the RFT (rejection-sampling SFT)
experiment, v0.14. Reasoning only (text inputs), no images.

Boards: the benchmark's own reverse-push generator soko_engine.generate_by_pushes with the benchmark's per-task settings
(runtime/dataset.py generate_bank): E3 k in {2,3}, push range 2..15; E4 k per size as dataset.slot_specs('E4', n) (n=6: k 1/2; n=8,10:
k 1/2/3 ~ 14/13/13), push range 1..15, player moved to a reachable cell of a target quadrant (TL/TR/BL/BR balanced), forward solve
(limit 400000, minimum pushes in range) as the benchmark. Wall ratio 0.1/0.2, sizes 6/8/10 (benchmark sizes) with equal quotas.
At most --max_per_layout (4) distinct boards per wall layout (n=6 has few layouts; shards owning few layouts stalled at 1); wall layouts listed in ft-v11/gen/benchmark_layout_hashes.txt (benchmark E0/E12/E3/E4 + maze) are excluded.
Shards own disjoint wall-layout sets (layout hash mod nshards), as the RL generator (ft-v11/rl/gen/make_e3_rl_data.py).
E3 items: candidates enumerated exactly like runtime.dataset.e3_candidates (natural, plus constructed box_box only when the board has no
natural one), 5 types balanced per size, directions balanced within type, <= 2 items per board (different types). Truth from
verify_replay (independent engine). Condition: text (the benchmark E3 text condition; E3 has no ruler condition).
E4 items: every board gets all four lengths h = 5/10/15/20 with runtime.html_dataset_repair.make_sequence (the benchmark's own uniform
UDLR proposals + original quota rejection; only quota level 1 accepted, as all benchmark sequences), new seed rule SHA256(rft-v14|20261102|E4|board_id|h). Conditions text_ruler (benchmark E4 text
condition) and text (no ruler) 50/50, balanced per (size, h).
Prompts: prompts.prompt_e3('text') / prompts.prompt_e4('text', text_ruler=to_text_ruler(to_text(rows))) exactly as runtime.dataset.emit.
E4 'text' (no ruler) is not a benchmark condition: it is the prompt_e4 text prompt with the RULER_TXT sentence removed and the plain board
(to_text) instead of the ruled one -- the same relation as E12 text vs text_ruler.
Run with cwd = code-v11. Usage: --task E3|E4 --shard i --nshards N --out DIR ; then --finalize --out DIR.
"""
import argparse, collections, glob, hashlib, json, os, random, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
from soko_engine import Level, SolverLimit, generate_by_pushes, layout_hash, step_type, DIRS, STEP_TYPES, quadrant  # noqa
from soko_map import to_text, to_text_ruler  # noqa
import prompts as P  # noqa
import soko_engine  # noqa
from runtime.independent_validation import verify_replay, rows_to_state  # noqa
from runtime import dataset as D  # noqa
from runtime.html_dataset_repair import make_sequence  # noqa

SIZES = (6, 8, 10); LENGTHS = (5, 10, 15, 20); QUADS = ('TL', 'TR', 'BL', 'BR')
N_E3 = 2000; N_E4_BOARDS = 750   # 750 boards x 4 lengths = 3000 E4 items
BUDGET = {'instruct': 1024, 'thinking': 16384}   # public budget fields as the benchmark items (E3/E4); E4 32768 comes from the config
PROTO = {'E3': 'sokostate-v06-integrated-1', 'E4': 'sokostate-html-v06-1'}


def prompt_e3_text(rows, action):
    n = len(rows); return P.prompt_e3('text', action=action, n=n, m=len(rows[0]), legend=None, text=to_text(rows))


def prompt_e4_text(rows, actions, ruler):
    n = len(rows); text = to_text(rows)
    p = P.prompt_e4('text', actions=actions, n=n, m=len(rows[0]), legend=None, text_ruler=to_text_ruler(text))
    if ruler: return p
    a, b = '\n' + P.RULER_TXT + '\n', P.board_txt(to_text_ruler(text))
    assert p.count(a) == 1 and p.count(b) == 1
    return p.replace(a, '\n').replace(b, P.board_txt(text))


def public(task, iid, cond, prompt):
    ruler = cond == 'text_ruler'
    return {'sample_id': f'{iid}__{cond}', 'protocol_id': PROTO[task], 'task': task, 'base_case_id': iid,
            'condition': {'name': cond, 'modality': 'text', 'skin': None, 'line': None, 'ruler': ruler, 'assistance': None},
            'prompt': prompt, 'images': [], 'max_new_tokens': dict(BUDGET)}


def shard_rooms(shard, nshards):
    orig = soko_engine.random_room

    def room_in_shard(n, wall_ratio, rng_):
        for _ in range(5000):   # a shard may own no layout for a small (n, wall_ratio): give up -> generate_by_pushes returns None
            walls, floor = orig(n, wall_ratio, rng_)
            if walls is None: return walls, floor
            rows = ['#' * n] + ['#' + ''.join('#' if (r, c) in walls else '_' for c in range(2, n)) + '#' for r in range(2, n)] + ['#' * n]
            if int(layout_hash(rows), 16) % nshards == shard: return walls, floor
        return None, None
    soko_engine.random_room = room_in_shard


def e3_candidates(rows):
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


def gen_e3(a, excl, rng):
    quota = {n: {t: 0 for t in STEP_TYPES} for n in SIZES}
    units = [(n, t) for i, n in enumerate(SIZES) for t in STEP_TYPES for _ in range(N_E3 // 15 + (1 if i * 5 + STEP_TYPES.index(t) < N_E3 % 15 else 0))]
    for j, (n, t) in enumerate(units):
        if j % a.nshards == a.shard: quota[n][t] += 1
    left = lambda n: sum(quota[n].values())
    dir_used = collections.Counter(); gen = collections.Counter(); seen_board = set(); uses = collections.Counter(); items = []; i = 0
    while any(left(n) for n in SIZES):
        n = rng.choice([s for s in SIZES if left(s)]); k = rng.choice([2, 3]); wr = rng.choice([0.1, 0.2]); gen['drawn'] += 1; assert gen['drawn'] < 2000000, ('STALLED', dict(gen))
        cand = generate_by_pushes(n, k, wr, 2, 15, rng, node_limit=60000)
        if cand is None: gen['no_reverse_candidate'] += 1; continue
        rows, _ = cand; lh = layout_hash(rows)
        if lh in excl: gen['excluded_benchmark_layout'] += 1; continue
        if '\n'.join(rows) in seen_board: gen['duplicate_board'] += 1; continue
        if uses[lh] >= a.max_per_layout: gen['layout_cap'] += 1; continue
        seen_board.add('\n'.join(rows)); uses[lh] += 1; bytype = collections.defaultdict(list)
        for c in e3_candidates(rows): bytype[c[2]].append(c)
        need = sorted([t for t in STEP_TYPES if quota[n][t] and bytype[t]], key=lambda t: (-quota[n][t], rng.random()))
        for t in need[:2]:
            pool = bytype[t]; nat = [c for c in pool if not c[3]]
            if nat: pool = nat
            dmin = min(dir_used[(n, t, c[1])] for c in pool); pool = [c for c in pool if dir_used[(n, t, c[1])] == dmin]
            r2, act, typ, constructed = pool[rng.randrange(len(pool))]
            trace = verify_replay(r2, act); assert trace[0]['type'] == typ
            L = Level(r2); iid = f'RFTE3s{a.shard:02d}i{i:04d}'
            ans = {'start': list(L.player), 'type': typ, 'end': list(trace[-1]['player'])}
            items.append(dict(id=iid, task='E3', cond='text', n=n, m=n, k=k, wall_ratio=wr, rows=r2, action=act, type=typ, constructed=constructed,
                              layout_hash=lh, source_rows=rows, answer=ans, q=public('E3', iid, 'text', prompt_e3_text(r2, act))))
            quota[n][t] -= 1; dir_used[(n, t, act)] += 1; i += 1
    return items, gen


def gen_e4(a, excl, rng):
    units = []
    for n in SIZES:
        specs = D.slot_specs('E4', n)   # benchmark (k, quadrant) slot list for this size (40 slots)
        per = N_E4_BOARDS // len(SIZES); reps = [specs[j % len(specs)] for j in range(per)]
        # interleave so that every prefix is balanced: order by (j // len(specs)) then a seeded shuffle within each copy
        units += [(n, k, q) for (k, q) in reps]
    units = [u for j, u in enumerate(units) if j % a.nshards == a.shard]
    gen = collections.Counter(); seen_board = set(); uses = collections.Counter(); items = []; b = 0
    for (n, k, tq) in units:
        while True:
            gen['drawn'] += 1; assert gen['drawn'] < 2000000, ('STALLED', dict(gen)); wr = rng.choice([0.1, 0.2])
            cand = generate_by_pushes(n, k, wr, 1, 15, rng, node_limit=60000)
            if cand is None: gen['no_reverse_candidate'] += 1; continue
            rows, _ = cand; lh = layout_hash(rows)
            if lh in excl: gen['excluded_benchmark_layout'] += 1; continue
            if uses[lh] >= a.max_per_layout: gen['layout_cap'] += 1; continue
            L = Level(rows); cells = [x for x in sorted(L.reach(L.player, L.boxes)) if D.cell_quad(x, n) == tq]
            if not cells: gen['quadrant_unreachable'] += 1; continue
            rows = L.rows(player=cells[rng.randrange(len(cells))]); L = Level(rows)
            if '\n'.join(rows) in seen_board: gen['duplicate_board'] += 1; continue
            try: pstar, ref = L.solve(limit=400000)
            except SolverLimit: gen['forward_limit'] += 1; continue
            if pstar is None or not 1 <= pstar <= 15: gen['forward_push_range'] += 1; continue
            bid = f'RFTE4s{a.shard:02d}b{b:03d}'; seqs = {}
            for h in LENGTHS:
                seed = int.from_bytes(hashlib.sha256(f'rft-v14|20261102|E4|{bid}|{h}'.encode()).digest()[:8], 'big')
                s = make_sequence(rows, h, seed)
                if s is None or s['quota_level'] != 1: break   # benchmark E4: all 480 sequences are quota level 1
                seqs[h] = s
            if len(seqs) < 4: gen['sequence_shortfall_or_not_level1'] += 1; continue
            break
        seen_board.add('\n'.join(rows)); uses[lh] += 1
        for j, h in enumerate(LENGTHS):
            s = seqs[h]; cond = 'text_ruler' if (b + j) % 2 == 0 else 'text'; iid = f'{bid}H{h:02d}'
            init = rows_to_state(rows)[1]
            assert s['trajectory'][0] == init['player']
            items.append(dict(id=iid, task='E4', cond=cond, n=n, m=n, k=k, wall_ratio=wr, quadrant_target=tq, quadrant=quadrant(rows), p_star=pstar,
                              board_id=bid, rows=rows, h=h, actions=s['actions'], types=s['types'], n_blocked=s['n_blocked'], n_push=s['n_push'],
                              quota_level=s['quota_level'], sequence_seed=s['sequence_seed'], layout_hash=lh, answer={'trajectory': s['trajectory']},
                              q=public('E4', iid, cond, prompt_e4_text(rows, s['actions'], cond == 'text_ruler'))))
        b += 1
    return items, gen


def finalize(a, excl):
    from runtime.schemas import score
    res = {}; C = collections.Counter
    # 1) prompt reproduction on benchmark items of the same condition
    pub = {json.loads(l)['sample_id']: json.loads(l) for t in ('E3', 'E4') for l in open(f'data/public/{t}.jsonl')}
    idx = {t: [json.loads(l) for l in open(f'data/private/{t}-index.jsonl')] for t in ('E0', 'E12', 'E3', 'E4')}
    same = tot = 0
    for x in idx['E3']:
        if x['condition']['name'] != 'text': continue
        tot += 1; same += prompt_e3_text(x['rows'], x['action']) == pub[x['sample_id']]['prompt']
    res['benchmark_E3_text_prompt_identical'] = f'{same}/{tot}'
    same = tot = 0
    for x in idx['E4']:
        if x['condition']['name'] != 'text_ruler': continue
        tot += 1; same += prompt_e4_text(x['rows'], x['actions'], True) == pub[x['sample_id']]['prompt']
    res['benchmark_E4_text_ruler_prompt_identical'] = f'{same}/{tot}'
    # public fields (budget/protocol/condition) identical to the benchmark item of the same condition
    q3 = next(pub[x['sample_id']] for x in idx['E3'] if x['condition']['name'] == 'text'); q4 = next(pub[x['sample_id']] for x in idx['E4'] if x['condition']['name'] == 'text_ruler')
    # 2) items
    out = {}
    for task in ('E3', 'E4'):
        items = []
        for fn in sorted(glob.glob(os.path.join(a.out, f'shard_{task}_*.jsonl'))): items += [json.loads(l) for l in open(fn)]
        out[task] = items
    allit = out['E3'] + out['E4']
    bh = {layout_hash(x['rows']) for t in idx for x in idx[t]}
    mine = {it['layout_hash'] for it in allit}
    res['exclusion_file_hashes'] = len(excl); res['benchmark_layouts(E0,E12,E3,E4 index-recomputed)'] = len(bh)
    res['benchmark_layouts_missing_from_exclusion_file'] = len(bh - excl)
    res['new_layouts'] = len(mine); res['recomputed_hash_mismatch'] = sum(layout_hash(it.get('source_rows', it['rows'])) != it['layout_hash'] for it in allit)
    res['overlap_with_benchmark_layouts'] = len(mine & bh); res['overlap_with_exclusion_file(benchmark+maze)'] = len(mine & excl)
    res['overlap_E3_vs_E4_layouts'] = len({it['layout_hash'] for it in out['E3']} & {it['layout_hash'] for it in out['E4']})
    bstates = {'\n'.join(x['rows']) for t in ('E3', 'E4') for x in idx[t]}
    res['overlap_full_state_with_benchmark_E3_E4'] = len({'\n'.join(it['rows']) for it in allit} & bstates)
    try:
        rl = {json.loads(l)['layout_hash'] for sp in ('train', 'val') for l in open(f'/path/to/gridprobe-workdir/ft-v11/rl/data/{sp}_meta.jsonl')}
        res['overlap_with_RL_data_layouts(info)'] = len(mine & rl)
    except Exception as e: res['overlap_with_RL_data_layouts(info)'] = str(e)
    res['duplicate_ids'] = len(allit) - len({it['id'] for it in allit})
    # 3) gold answers through the official scorer
    g = C()
    for it in allit:
        ix = {'rows': it['rows'], 'n': it['n'], 'm': it['m']}
        if it['task'] == 'E3': ix['action'] = it['action']
        else: ix.update(h=it['h'], actions=it['actions'])
        r = score(it['task'], it['answer'], ix, {'raw': json.dumps(it['answer']), 'response_status': 'COMPLETED'})
        key = (it['task'], r['joint']) if it['task'] == 'E3' else (it['task'], r['strict_trajectory_exact'], r['e4_observed_prefix']['final_exact'], r['e4_manual']['final_exact'])
        g[str(key)] += 1
    res['gold_scores(E3: joint; E4: strict_trajectory_exact, observed_final_exact, manual_final_exact)'] = dict(g)
    res['public_fields_match_benchmark'] = {
        'E3': all({k: v for k, v in it['q'].items() if k not in ('sample_id', 'base_case_id', 'prompt')} == {k: v for k, v in q3.items() if k not in ('sample_id', 'base_case_id', 'prompt')} for it in out['E3']),
        'E4_text_ruler': all({k: v for k, v in it['q'].items() if k not in ('sample_id', 'base_case_id', 'prompt')} == {k: v for k, v in q4.items() if k not in ('sample_id', 'base_case_id', 'prompt')} for it in out['E4'] if it['cond'] == 'text_ruler')}
    # 4) pilot subsets: E4 = 75 boards (25 per size, k/quadrant spread) x 4 lengths; E3 = 20 per (size, type)
    rng = random.Random('rft-v14-pilot')
    boards = collections.defaultdict(list)
    for it in out['E4']: boards[(it['n'], it['board_id'])].append(it)
    pil4 = set()
    for n in SIZES:
        bids = sorted(b for (nn, b) in boards if nn == n); rng.shuffle(bids)
        bybk = collections.defaultdict(list)
        for b in bids: bybk[boards[(n, b)][0]['k']].append(b)
        pick = []
        while len(pick) < 25:
            for kk in sorted(bybk):
                if bybk[kk] and len(pick) < 25: pick.append(bybk[kk].pop())
        pil4 |= set(pick)
    pil3 = set()
    for n in SIZES:
        for t in STEP_TYPES:
            ids = sorted(it['id'] for it in out['E3'] if it['n'] == n and it['type'] == t); rng.shuffle(ids); pil3 |= set(ids[:20])
    for it in out['E4']: it['pilot'] = it['board_id'] in pil4
    for it in out['E3']: it['pilot'] = it['id'] in pil3
    for task in ('E3', 'E4'):
        arr = sorted(out[task], key=lambda it: it['id'])
        with open(os.path.join(a.out, f'{task}_pool.jsonl'), 'w') as f:
            for it in arr: f.write(json.dumps(it, ensure_ascii=False) + '\n')
        with open(os.path.join(a.out, f'{task}_pilot.jsonl'), 'w') as f:
            for it in arr:
                if it['pilot']: f.write(json.dumps(it, ensure_ascii=False) + '\n')
    stats = {'args': vars(a)}
    for task in ('E3', 'E4'):
        for sub, arr in (('pool', out[task]), ('pilot', [it for it in out[task] if it['pilot']])):
            s = {'n': len(arr), 'size': dict(sorted(C(it['n'] for it in arr).items())), 'k': dict(sorted(C(it['k'] for it in arr).items())),
                 'cond': dict(C(it['cond'] for it in arr)), 'wall_ratio': dict(C(it['wall_ratio'] for it in arr))}
            if task == 'E3':
                s.update(type=dict(C(it['type'] for it in arr)), action=dict(C(it['action'] for it in arr)),
                         type_x_size={f'{t}/{n}': c for (t, n), c in sorted(C((it['type'], it['n']) for it in arr).items())},
                         constructed_box_box=sum(it['constructed'] for it in arr))
            else:
                s.update(h=dict(sorted(C(it['h'] for it in arr).items())), cond_x_h={f'{c}/{h}': v for (c, h), v in sorted(C((it['cond'], it['h']) for it in arr).items())},
                         quadrant_target=dict(C(it['quadrant_target'] for it in arr)), quota_level=dict(C(it['quota_level'] for it in arr)),
                         mean_n_push=round(sum(it['n_push'] for it in arr) / max(1, len(arr)), 3), mean_n_blocked=round(sum(it['n_blocked'] for it in arr) / max(1, len(arr)), 3),
                         boards=len({it['board_id'] for it in arr}))
            stats[f'{task}_{sub}'] = s
    # benchmark reference distribution for E4 text_ruler
    b4 = [x for x in idx['E4'] if x['condition']['name'] == 'text_ruler']
    stats['benchmark_E4_text_ruler'] = {'n': len(b4), 'size': dict(sorted(C(x['n'] for x in b4).items())), 'k': dict(sorted(C(x['k'] for x in b4).items())),
                                        'h': dict(sorted(C(x['h'] for x in b4).items())), 'quota_level': dict(C(x['quota_level'] for x in b4)),
                                        'mean_n_push': round(sum(x['n_push'] for x in b4) / len(b4), 3), 'mean_n_blocked': round(sum(x['n_blocked'] for x in b4) / len(b4), 3)}
    gen = C()
    for fn in glob.glob(os.path.join(a.out, 'shard_*.gen.json')): gen.update(json.load(open(fn)))
    stats['generator'] = dict(gen)
    json.dump(stats, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)
    res['example_E4_text_prompt'] = next(it['q']['prompt'] for it in out['E4'] if it['cond'] == 'text')
    res['example_E4_text_ruler_prompt'] = next(it['q']['prompt'] for it in out['E4'] if it['cond'] == 'text_ruler')
    ok = (res['benchmark_E3_text_prompt_identical'].split('/')[0] == res['benchmark_E3_text_prompt_identical'].split('/')[1]
          and res['benchmark_E4_text_ruler_prompt_identical'].split('/')[0] == res['benchmark_E4_text_ruler_prompt_identical'].split('/')[1]
          and res['overlap_with_benchmark_layouts'] == 0 and res['overlap_with_exclusion_file(benchmark+maze)'] == 0
          and res['overlap_full_state_with_benchmark_E3_E4'] == 0 and res['duplicate_ids'] == 0 and res['recomputed_hash_mismatch'] == 0
          and all(k.split(',')[1].strip(' )') == '1' and (k.startswith("('E3'") or k == "('E4', 1, 1, 1)") for k in g)
          and all(res['public_fields_match_benchmark'].values()) and len(out['E3']) == N_E3 and len(out['E4']) == 4 * N_E4_BOARDS)
    res['ALL_CHECKS_PASS'] = bool(ok)
    json.dump(res, open(os.path.join(a.out, 'CHECKS.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith('example')}, indent=1)); print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--task'); ap.add_argument('--shard', type=int); ap.add_argument('--nshards', type=int)
    ap.add_argument('--seed', type=int, default=20261102)
    ap.add_argument('--exclude_hashes', default='/path/to/gridprobe-workdir/ft-v11/gen/benchmark_layout_hashes.txt')
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--max_per_layout', type=int, default=4, help='max boards (different box/goal/player placements) per wall layout (n=6 has few layouts)')
    a = ap.parse_args(); excl = set(open(a.exclude_hashes).read().split())
    if a.finalize: return finalize(a, excl)
    shard_rooms(a.shard, a.nshards); rng = random.Random(f'{a.seed}|{a.task}|shard{a.shard}')
    items, gen = (gen_e3 if a.task == 'E3' else gen_e4)(a, excl, rng)
    tmp = os.path.join(a.out, f'shard_{a.task}_{a.shard:02d}.jsonl')
    with open(tmp + '.tmp', 'w') as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + '\n')
    json.dump(dict(gen), open(os.path.join(a.out, f'shard_{a.task}_{a.shard:02d}.gen.json'), 'w')); os.replace(tmp + '.tmp', tmp)


if __name__ == '__main__':
    main()
