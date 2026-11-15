import json, sys, glob
best, ms, rd, gp = sys.argv[1:5]; b = json.load(open(best)); m = json.load(open(ms))
lj = next(c['joint'] for c in b['candidates'] if c['checkpoint'] == b['best'])
raws = [json.load(open(p)) for p in glob.glob(rd + '/**/raw/*.json', recursive=True)]
g = dict(merged_val=dict(joint=m['joint'], type=m['type'], invalid=m['invalid']), lora_val_joint=lj, base_val_joint=b['base_instruct']['joint'],
         pilot_rows=len(raws), checks={})
g['checks']['merged_matches_lora(|d|<=0.03)'] = abs(m['joint'] - lj) <= 0.03
g['checks']['merged_beats_base(+0.05)'] = m['joint'] >= b['base_instruct']['joint'] + 0.05
g['checks']['formal_pilot_20_rows'] = len(raws) == 20
g['PASS'] = all(g['checks'].values()); json.dump(g, open(gp, 'w'), indent=1); print('exp2 GATE', json.dumps(g))
sys.exit(0 if g['PASS'] else 1)
