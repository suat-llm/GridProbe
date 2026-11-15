"""checks.py -- M_maze release checks -> CHECKS.json (counts, balance, dedupe, prompt identity, gold re-derivation, images,
scorer self-test). python checks.py [--code CODE] [--sokoban-code code-v11] [--no-images]"""
from __future__ import annotations
import argparse, json, math, sys
from collections import Counter, deque
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_items as B
import score as SC

TASKS = B.TASKS


def C(it): return dict(sorted(Counter(it).items(), key=lambda kv: str(kv[0])))


def ck(x): return '|'.join(map(str, x)) if isinstance(x, tuple) else x


def table(rows, f): return {ck(k): v for k, v in C(f(r) for r in rows).items()}


def indep_bfs(rows, src, dst):
    """Independent grid BFS (does not use maze_engine)."""
    n, m = len(rows), len(rows[0]); d = {src: 0}; q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 1 <= rr <= n and 1 <= cc <= m and rows[rr - 1][cc - 1] != '#' and (rr, cc) not in d: d[(rr, cc)] = d[(r, c)] + 1; q.append((rr, cc))
    return d.get(dst), len(d)


def indep_walk(rows, start, acts):
    mv = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}; p = tuple(start); out = [list(p)]; types = []
    for a in acts:
        t = (p[0] + mv[a][0], p[1] + mv[a][1]); ch = rows[t[0] - 1][t[1] - 1]
        if ch == '#': types.append('wall')
        else: types.append('exit' if ch in '.+' else 'walk'); p = t
        out.append(list(p))
    return out, types


def find(rows, chars): return [(r + 1, c + 1) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch in chars]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--code', default=str(HERE / 'code')); ap.add_argument('--sokoban-code', default=None)
    ap.add_argument('--no-images', action='store_true'); args = ap.parse_args(); code = Path(args.code)
    P, SK, SM = B.load_shared(code)
    R = dict(protocol=B.PROTOCOL, counts={}, balance={}, dedupe={}, prompt_identity={}, gold={}, images={}, selftest={}, budgets={})
    data = {}
    for t in TASKS:
        pub = [json.loads(l) for l in open(code / f'data/public/{t}.jsonl')]
        idx = [json.loads(l) for l in open(code / f'data/private/{t}-index.jsonl')]
        ans = {json.loads(l)['sample_id']: json.loads(l)['answer'] for l in open(code / f'data/private/{t}-answers.jsonl')}
        boards = [json.loads(l) for l in open(HERE / f'data/boards_{t}.jsonl')]
        data[t] = (pub, idx, ans, boards)
        R['counts'][t] = dict(items=len(pub), expected=B.EXPECTED[t], ok=len(pub) == B.EXPECTED[t] == len(idx) == len(ans) and len({p['sample_id'] for p in pub}) == len(pub),
                              boards=len(boards), cases=len({p['base_case_id'] for p in pub}), conditions=C(p['condition']['name'] for p in pub))
        hs = [b['layout_hash'] for b in boards]
        R['dedupe'][t] = dict(boards=len(hs), unique_wall_layouts=len(set(hs)), duplicates=len(hs) - len(set(hs)),
                              unique_full_boards=len({'\n'.join(b['rows']) for b in boards}))
        R['budgets'][t] = C(json.dumps(p['max_new_tokens'], sort_keys=True) for p in pub)
    allh = Counter(h for t in TASKS for h in {b['layout_hash'] for b in data[t][3]})
    R['dedupe']['wall_layouts_shared_across_maze_tasks'] = sum(v > 1 for v in allh.values())
    R['dedupe']['gen_report'] = json.loads((HERE / 'data/gen_report.json').read_text())
    # ---------------- balance
    pub, idx, ans, boards = data['M0']; one = [r for r in idx if r['condition']['name'] == 'text']
    R['balance']['M0'] = dict(size_x_bucket=table(one, lambda r: (r['n'], r['bucket'])), size_bucket_x_quadrant=table(one, lambda r: (r['n'], r['bucket'], r['quadrant'])),
                              shortest_by_size_bucket={f"{n}|{bk}": [min(x['shortest'] for x in one if x['n'] == n and x['bucket'] == bk), max(x['shortest'] for x in one if x['n'] == n and x['bucket'] == bk),
                                                       round(sum(x['shortest'] for x in one if x['n'] == n and x['bucket'] == bk) / 25, 2)] for n in (6, 8, 10) for bk in ('short', 'mid', 'long')},
                              wall_ratio=table(one, lambda r: r['wall_ratio']), cap_rule='cap = 3 x shortest path (as Sokoban E0 cap = 3 x reference moves)')
    pub, idx, ans, boards = data['M12']; one = [r for r in idx if r['condition']['name'] == 'text']
    R['balance']['M12'] = dict(class_total=table(one, lambda r: r['category']), class_x_size=table(one, lambda r: (r['category'], r['n'])),
                               class_x_quadrant=table(one, lambda r: (r['category'], r['query_quadrant'])), quadrant_x_size=table(one, lambda r: (r['query_quadrant'], r['n'])),
                               wall_interior=table([r for r in one if r['category'] == 'wall'], lambda r: 'interior' if r['interior_wall'] else 'outer'),
                               dots_per_board=C(Counter(r['board_id'] for r in one).values()),
                               dot_quadrant_matches_label=all((('T' if r['dot'][0] <= r['n'] / 2 else 'B') + ('L' if r['dot'][1] <= r['n'] / 2 else 'R')) == r['query_quadrant'] for r in one))
    pub, idx, ans, boards = data['M3']; one = [r for r in idx if r['condition']['name'] == 'text']
    R['balance']['M3'] = dict(type_total=table(one, lambda r: r['type']), type_x_size=table(one, lambda r: (r['type'], r['n'])),
                              type_x_action=table(one, lambda r: (r['type'], r['action'])), type_x_player_quadrant=table(one, lambda r: (r['type'], r['quadrant'])),
                              wall_target=table([r for r in one if r['type'] == 'wall'], lambda r: 'interior' if r['wall_interior'] else 'outer'))
    pub, idx, ans, boards = data['M4']; one = [r for r in idx if r['condition']['name'] == 'text_ruler']
    fr = [r['n_wall'] / r['h'] for r in one if r['h'] >= 10]
    R['balance']['M4'] = dict(h_x_size=table(one, lambda r: (r['h'], r['n'])), board_quadrant_x_size=table([r for r in one if r['h'] == 5], lambda r: (r['quadrant'], r['n'])),
                              wall_steps_by_h={h: [min(r['n_wall'] for r in one if r['h'] == h), max(r['n_wall'] for r in one if r['h'] == h), sum(r['n_wall'] for r in one if r['h'] == h)] for h in (5, 10, 15, 20)},
                              quota_ok=all((r['n_wall'] >= 1) if r['h'] == 5 else (0.15 * r['h'] <= r['n_wall'] <= 0.4 * r['h']) for r in one),
                              wall_fraction_h_ge_10=[round(min(fr), 3), round(max(fr), 3), round(sum(fr) / len(fr), 3)],
                              step_types=C(t for r in one for t in r['types']), exit_never_entered=all('exit' not in r['types'] for r in one))
    # ---------------- gold re-derivation (independent BFS / walk)
    g = {}
    _, idx, ans, _ = data['M0']; bad = 0
    for r in idx:
        pl, ex = find(r['rows'], '@')[0], find(r['rows'], '.')[0]; d, reach = indep_bfs(r['rows'], pl, ex)
        tr, ty = indep_walk(r['rows'], pl, ans[r['sample_id']]['actions'])
        floors = sum(row.count('_') + row.count('.') + row.count('@') for row in r['rows'])
        bad += not (d == r['shortest'] == len(ans[r['sample_id']]['actions']) and ty[-1] == 'exit' and ty.count('exit') == 1 and 'wall' not in ty
                    and reach == floors and r['cap'] == 3 * d and r['bucket_range'][0] <= d <= r['bucket_range'][1])
    g['M0'] = dict(items=len(idx), mismatches=bad, rule='independent BFS length == gold length == shortest; gold reaches exit only at its last action; no wall bump; all floor connected; cap = 3L; L in bucket')
    _, idx, ans, _ = data['M12']; bad = 0
    for r in idx:
        rr, cc = r['dot']; ch = r['rows'][rr - 1][cc - 1]
        cls = {'#': 'wall', '_': 'floor', '.': 'exit', '@': 'player'}[ch]; corner = (rr, cc) in {(1, 1), (1, r['n']), (r['n'], 1), (r['n'], r['n'])}
        bad += not (cls == r['category'] == ans[r['sample_id']]['object'] and list(r['dot']) == ans[r['sample_id']]['position'] and not corner)
    g['M12'] = dict(items=len(idx), mismatches=bad, rule='board character at the dot == class == gold object; gold position == dot; never a corner wall')
    _, idx, ans, _ = data['M3']; bad = 0
    for r in idx:
        pl = find(r['rows'], '@')[0]; tr, ty = indep_walk(r['rows'], pl, r['action']); a = ans[r['sample_id']]
        bad += not (a['start'] == list(pl) and a['type'] == ty[0] == r['type'] and a['end'] == tr[1])
    g['M3'] = dict(items=len(idx), mismatches=bad)
    _, idx, ans, _ = data['M4']; bad = 0
    for r in idx:
        pl = find(r['rows'], '@')[0]; tr, ty = indep_walk(r['rows'], pl, r['actions'])
        bad += not (tr == ans[r['sample_id']]['trajectory'] and ty == r['types'] and len(tr) == r['h'] + 1 == len(r['actions']) + 1)
    g['M4'] = dict(items=len(idx), mismatches=bad)
    R['gold'] = g
    # ---------------- prompt identity: maze prompt with the declared segments swapped back == Sokoban prompt function output
    for t in TASKS:
        pub, idx, ans, _ = data[t]; byid = {r['sample_id']: r for r in idx}; bad = []; segs_used = Counter()
        for p in pub:
            r = byid[p['sample_id']]; c = r['condition']; cond = (c['name'], c['skin'], c['line'], c['ruler'])
            segs = B.segments(P, SK, t, c['skin']); segs_used[len(segs)] += 1
            back = B.swap(p['prompt'], segs, forward=False)
            soko = B.soko_prompt(P, SK, SM, t, r['rows'], cond, r)
            if back != soko: bad.append(p['sample_id'])
        examples = {}
        for cn in [x[0] for x in B.conditions(t)]:
            p = next(x for x in pub if x['condition']['name'] == cn)
            examples[cn] = [dict(sokoban=s, maze=m) for s, m in B.segments(P, SK, t, p['condition']['skin'])]
        R['prompt_identity'][t] = dict(items_checked=len(pub), mismatches=len(bad), first_mismatches=bad[:3], segments_per_item=C(segs_used.elements()),
                                       segments_by_condition={k: len(v) for k, v in examples.items()})
    R['prompt_identity']['segments'] = {t: {cn: [dict(sokoban=s, maze=m) for s, m in B.segments(P, SK, t, sk)] for cn, sk, _, _ in B.conditions(t)[:1] + B.conditions(t)[-1:]} for t in TASKS}
    # the Sokoban prompt functions reproduce the actual Sokoban v11 benchmark prompts (so "identical to Sokoban" is against the real items)
    if args.sokoban_code:
        sc = Path(args.sokoban_code); rep = {}
        for et, mt in (('E0', 'M0'), ('E12', 'M12'), ('E3', 'M3'), ('E4', 'M4')):
            spub = [json.loads(l) for l in open(sc / f'data/public/{et}.jsonl')]; sidx = {json.loads(l)['sample_id']: json.loads(l) for l in open(sc / f'data/private/{et}-index.jsonl')}
            n_ok = 0; badl = []
            for p in spub:
                r = sidx[p['sample_id']]; c = r['condition']; cond = (c['name'], c['skin'], c['line'], c['ruler'])
                if et == 'E4': r = dict(r, actions=list(r['actions']))
                got = B.soko_prompt(P, SK, SM, mt, r['rows'], cond, r)
                if got == p['prompt']: n_ok += 1
                else: badl.append(p['sample_id'])
            rep[et] = dict(items=len(spub), reproduced=n_ok, first_mismatch=badl[:2])
        R['prompt_identity']['sokoban_v11_items_reproduced_by_prompt_functions'] = rep
    # ---------------- images
    if not args.no_images:
        from PIL import Image
        im = {}
        for t in TASKS:
            pub, idx, ans, _ = data[t]; byid = {r['sample_id']: r for r in idx}; miss = 0; badsize = 0; dotbad = 0; checked = 0
            for p in pub:
                for rel in p['images']:
                    f = code / 'data/public' / rel
                    if not f.exists(): miss += 1; continue
                    if t == 'M12' or checked < 50:
                        img = Image.open(f).convert('RGB'); checked += 1
                        if img.size != (768, 768): badsize += 1
                        if t == 'M12':
                            r = byid[p['sample_id']]; n = r['n']; W = n * 48; x0 = 32 * math.floor((768 - W) / 2 / 32)
                            cx, cy = round(x0 + (r['dot'][1] - .5) * 48), round(x0 + (r['dot'][0] - .5) * 48)
                            if img.getpixel((cx, cy)) != (255, 0, 204): dotbad += 1
            im[t] = dict(images=sum(len(p['images']) for p in pub), missing=miss, opened=checked, wrong_size=badsize, **({'dot_pixel_not_magenta': dotbad} if t == 'M12' else {}))
        R['images'] = im
    # ---------------- scorer self-test
    for t in TASKS:
        s = SC.selftest(t, code); R['selftest'][t] = dict(passed=s['passed'], overall=s['overall'], negative_control=s['negative_control'], groups_checked=s['groups_checked'], n_failing=s['n_failing'])
    ok = (all(v['ok'] for v in R['counts'].values()) and all(R['dedupe'][t]['duplicates'] == 0 for t in TASKS)
          and all(R['gold'][t]['mismatches'] == 0 for t in TASKS) and all(R['prompt_identity'][t]['mismatches'] == 0 for t in TASKS)
          and all(v['passed'] for v in R['selftest'].values()) and R['balance']['M4']['quota_ok'] and R['balance']['M4']['exit_never_entered']
          and all(v.get('missing', 0) == 0 and v.get('wrong_size', 0) == 0 and v.get('dot_pixel_not_magenta', 0) == 0 for v in R['images'].values())
          and all(v['reproduced'] == v['items'] for v in R['prompt_identity'].get('sokoban_v11_items_reproduced_by_prompt_functions', {}).values()))
    R['ALL_PASSED'] = ok
    (HERE / 'CHECKS.json').write_text(json.dumps(R, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(ALL_PASSED=ok, counts={t: R['counts'][t]['items'] for t in TASKS}, gold={t: R['gold'][t]['mismatches'] for t in TASKS},
                          prompt={t: R['prompt_identity'][t]['mismatches'] for t in TASKS}, soko=R['prompt_identity'].get('sokoban_v11_items_reproduced_by_prompt_functions'),
                          selftest={t: R['selftest'][t]['passed'] for t in TASKS}, images=R['images'])))


if __name__ == '__main__':
    main()
