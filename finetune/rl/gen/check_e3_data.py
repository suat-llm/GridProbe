# check_e3_data.py <data dir> : prompt byte-identity vs benchmark E3, gold answers score 1/1/1 with runtime.schemas.score, leakage stats.
import json, os, sys, random, collections
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_e3_rl_data import prompt_for
from soko_engine import layout_hash
from runtime.schemas import score
D = sys.argv[1]; FT = '/path/to/gridprobe-workdir/ft-v11'
res = {}
pub = {json.loads(l)['sample_id']: json.loads(l) for l in open('data/public/E3.jsonl')}
idx = [json.loads(l) for l in open('data/private/E3-index.jsonl')]
same = tot = 0
for x in idx:
    if x['condition']['modality'] != 'image': continue
    tot += 1; same += prompt_for(x['rows'], x['action'], x['condition']['skin'], False) == pub[x['sample_id']]['prompt']
res['benchmark_E3_image_prompt_identical'] = f'{same}/{tot}'
# all benchmark layouts (E0/E12/E3/E4) are in the exclusion file?
excl = set(open(f'{FT}/gen/benchmark_layout_hashes.txt').read().split())
bh = set()
for t in ('E0', 'E12', 'E3', 'E4'):
    for l in open(f'data/private/{t}-index.jsonl'): bh.add(layout_hash(json.loads(l)['rows']))
res['benchmark_layouts'] = len(bh); res['benchmark_layouts_missing_from_exclusion_file'] = len(bh - excl)
items = [json.loads(l) for sp in ('train', 'val') for l in open(f'{D}/{sp}_meta.jsonl')]
mine = {it['layout_hash'] for it in items}; mine_rows = {layout_hash(it['rows']) for it in items}
res['new_layouts'] = len(mine); res['recomputed_hash_mismatch'] = len(mine ^ mine_rows)
res['overlap_with_benchmark_layouts(index-recomputed)'] = len(mine & bh); res['overlap_with_exclusion_file'] = len(mine & excl)
ft = set()
for l in open(f'{FT}/data/items_meta.jsonl'): ft.add(json.loads(l)['meta']['layout_hash'])
res['overlap_with_FT_v11_train_val_layouts'] = len(mine & ft); res['FT_v11_layouts'] = len(ft)
ftb = set()
for l in open(f'{FT}/data/items_meta.jsonl'):
    a = json.loads(l)
res['overlap_full_state_with_benchmark_E3'] = len({'\n'.join(it['rows']) for it in items} & {'\n'.join(x['rows']) for x in idx})
# gold answers through the official scorer
rng = random.Random(0); C = collections.Counter()
for it in items:
    r = score('E3', it['answer'], {'rows': it['rows'], 'n': it['n'], 'action': it['action']}, {'raw': json.dumps(it['answer'])})
    C[(r['start'], r['type'], r['end'], r['consistent'], r['invalid'])] += 1
res['gold_scores(start,type,end,consistent,invalid)'] = {str(k): v for k, v in C.items()}
bad = '{"start": [1, 1], "type": "walk"'
r = score('E3', items[0]['answer'], {'rows': items[0]['rows'], 'n': items[0]['n'], 'action': items[0]['action']}, {'raw': bad})
res['invalid_json_example'] = {k: r[k] for k in ('start', 'type', 'end', 'invalid', 'parse_error')}
# a ruler prompt example
ex = next(it for it in items if it['ruler']); res['ruler_prompt_example_head'] = ex['prompt'][:1200]
print(json.dumps(res, indent=1, default=str))
json.dump(res, open(f'{D}/CHECKS.json', 'w'), indent=1, default=str)
