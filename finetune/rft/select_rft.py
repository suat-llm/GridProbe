# -*- coding: utf-8 -*-
"""select_rft.py -- RFT v0.14 trace selection (CPU). Coordinator-approved design 2026-11-02:
  * all pilot + full samples (rft/samples/<dir>/chunks/chunk_*.jsonl; duplicates (id, repeat) counted once);
  * per problem keep the SINGLE SHORTEST correct trace (E4: strict_trajectory_exact, E3: joint; field `correct` from sample_rft.py) with
    output_tokens <= 16384, finish eos (not truncated), native </think> boundary present exactly once, non-empty think, non-empty final,
    raw ending with <|im_end|>; ties -> lower repeat;
  * ~5% of problems held out as val, split by WALL LAYOUT (sha256('rft-v14-val|'+layout_hash) % 100 < 5; E3 and E4 problems on the same
    layout land on the same side);
  * training target = the model's own raw output: '<think>\\n' (the generation prompt's tail, see check_tmpl_rft.py) + raw minus the final
    <|im_end|> (the template appends it), so loss covers think + answer.
Outputs (OUT dir): train_swift.jsonl / val_swift.jsonl (messages only), kept.jsonl (meta of every kept trace), val_problems.jsonl (all val
problems, items as in data/*_pool.jsonl + base pass@1 from the samples), SELECTION.json (+ .md).
Usage: select_rft.py OUT SAMPLE_DIR [SAMPLE_DIR ...]"""
import collections, glob, hashlib, json, os, statistics, sys
from pathlib import Path
RFT = Path('/path/to/gridprobe-workdir/ft-v11/rft')
CAP = 16384; EOT = '<|im_end|>'


def is_val(lh): return int(hashlib.sha256(f'rft-v14-val|{lh}'.encode()).hexdigest(), 16) % 100 < 5


def ok_trace(r):
    raw = r.get('raw') or ''
    why = None
    if not r.get('correct'): why = 'wrong'
    elif r.get('truncated') or r.get('finish_reason') != 'eos': why = 'not_eos'
    elif r['output_tokens'] > CAP: why = 'over_16k'
    elif not r.get('has_native_final_boundary') or raw.count('</think>') != 1 or '<think>' in raw: why = 'boundary'
    elif not (r.get('thinking') or '').strip(): why = 'empty_think'
    elif not (r.get('final') or '').strip(): why = 'empty_final'
    elif not raw.endswith(EOT) or raw.count(EOT) != 1: why = 'eot'
    return why


def main():
    out = Path(sys.argv[1]); dirs = sys.argv[2:]; out.mkdir(parents=True, exist_ok=True)
    items = {}
    for f in ('E3_pool.jsonl', 'E4_pool.jsonl'):
        for l in open(RFT / 'data' / f): it = json.loads(l); items[it['id']] = it
    samples = collections.defaultdict(dict); src = collections.Counter(); dup = 0
    for d in dirs:
        for fn in sorted(glob.glob(f'{d}/chunks/chunk_*.jsonl')):
            for l in open(fn):
                r = json.loads(l); k = r['repeat']
                if k in samples[r['id']]: dup += 1; continue
                samples[r['id']][k] = r; src[os.path.basename(d)] += 1
    reasons = collections.Counter(); kept = []; nokeep = collections.Counter(); val_probs = []; correct_over = 0
    for pid, reps in sorted(samples.items()):
        it = items[pid]; lh = it['layout_hash']; v = is_val(lh)
        rs = sorted(reps.values(), key=lambda r: r['repeat'])
        base_p1 = sum(r['correct'] for r in rs) / len(rs)
        if v: val_probs.append(dict(it, base_pass1=base_p1, base_n=len(rs)))
        good = []
        for r in rs:
            w = ok_trace(r); reasons[w or 'kept_candidate'] += 1
            if w == 'over_16k' and r['correct']: correct_over += 1
            if w is None: good.append(r)
        if not good: nokeep[it['task']] += 1; continue
        b = min(good, key=lambda r: (r['output_tokens'], r['repeat']))
        kept.append(dict(id=pid, task=it['task'], cond=it['cond'], n=it['n'], k=it['k'], h=it.get('h'), type=it.get('type'), layout_hash=lh,
                         split='val' if v else 'train', repeat=b['repeat'], seed=b['seed'], output_tokens=b['output_tokens'], think_tokens=b['think_tokens'],
                         prompt_tokens=b['prompt_token_ids_len'], n_correct=sum(r['correct'] for r in rs), n_samples=len(rs),
                         prompt=b['prompt'], target='<think>\n' + b['raw'][:-len(EOT)]))
    for sp in ('train', 'val'):
        with open(out / f'{sp}_swift.jsonl', 'w') as f:
            for x in kept:
                if x['split'] == sp:
                    f.write(json.dumps({'messages': [{'role': 'user', 'content': x['prompt']}, {'role': 'assistant', 'content': x['target']}]}, ensure_ascii=False) + '\n')
    with open(out / 'kept.jsonl', 'w') as f:
        for x in kept: f.write(json.dumps({k: v for k, v in x.items() if k not in ('prompt', 'target')}) + '\n')
    with open(out / 'val_problems.jsonl', 'w') as f:
        for x in val_probs: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    C = collections.Counter; med = lambda v: statistics.median(v) if v else None
    def blk(xs): return dict(n=len(xs), median_output_tokens=med([x['output_tokens'] for x in xs]), p90_output_tokens=sorted(x['output_tokens'] for x in xs)[int(0.9 * len(xs))] if xs else None)
    tr = [x for x in kept if x['split'] == 'train']
    res = dict(sample_dirs=dirs, samples_by_dir=dict(src), duplicate_samples_skipped=dup, problems_sampled=len(samples),
               problems_by_task=dict(C(items[p]['task'] for p in samples)), sample_verdicts=dict(reasons),
               correct_but_over_16k_samples=correct_over, problems_without_kept_trace=dict(nokeep),
               kept=blk(kept), kept_train=blk(tr), kept_val=blk([x for x in kept if x['split'] == 'val']),
               val_problems=dict(n=len(val_probs), by_task=dict(C(x['task'] for x in val_probs)),
                                 base_pass1={t: round(statistics.mean([x['base_pass1'] for x in val_probs if x['task'] == t]), 4) for t in ('E3', 'E4') if any(x['task'] == t for x in val_probs)}),
               max_total_tokens=max(x['prompt_tokens'] + x['output_tokens'] for x in kept) if kept else None)
    for name, key in (('task/size', lambda x: f"{x['task']}/n{x['n']}"), ('task/cond', lambda x: f"{x['task']}/{x['cond']}"),
                      ('E3/type', lambda x: f"E3/{x['type']}" if x['task'] == 'E3' else None), ('E4/h', lambda x: f"E4/h{x['h']}" if x['task'] == 'E4' else None),
                      ('task/k', lambda x: f"{x['task']}/k{x['k']}")):
        g = collections.defaultdict(list)
        for x in tr:
            k = key(x)
            if k: g[k].append(x)
        res[f'train_{name}'] = {k: blk(v) for k, v in sorted(g.items())}
    res['train_by_task'] = {t: blk([x for x in tr if x['task'] == t]) for t in ('E3', 'E4')}
    json.dump(res, open(out / 'SELECTION.json', 'w'), indent=1)
    md = ['# RFT trace selection', '', f"problems sampled {res['problems_sampled']} {res['problems_by_task']}; kept {len(kept)} (train {len(tr)}, val {res['kept_val']['n']}); "
          f"val problems {res['val_problems']}; max prompt+output tokens {res['max_total_tokens']}", '', '| group | kept | median out tokens | p90 |', '|---|---|---|---|']
    for name in ('train_by_task', 'train_task/size', 'train_task/cond', 'train_E3/type', 'train_E4/h', 'train_task/k'):
        for k, v in res[name].items(): md.append(f"| {k} | {v['n']} | {v['median_output_tokens']} | {v['p90_output_tokens']} |")
    (out / 'SELECTION.md').write_text('\n'.join(md) + '\n'); print(json.dumps({k: v for k, v in res.items() if not k.startswith('train_')}, indent=1))


if __name__ == '__main__':
    main()
