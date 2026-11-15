"""RFT v0.14 checkpoint gate (coordinator-approved 2026-11-02). One checkpoint, LM-only merged copy (base vision + RFT LM LoRA; all gate
inputs are text, so vision is irrelevant here):
  (1) formal E3 TEXT, all 300 items, repeat 0 (code-v11 run_model, scored with runtime.schemas.score): type accuracy >= base + 5 points,
      base = formal Qwen3-VL-8B-Thinking E3 run (code/runs/formal/..., repeat 0, same sample ids; same 16384 budget);
  (2) think non-empty (>= 1 non-space char before </think>) on those E3 text records >= 95%;
  (3) GSM8K 300 accuracy >= base - 2 points (base = v11-genqa/runs/genqa-base-thinking);
  (4) INFO (not gated): held-out RFT val problems (rft/sft/val_problems.jsonl, ~5% of problems split by wall layout), 1 sample per problem
      with the SAME seed as base sample repeat 0 -> pass@1 vs base repeat 0 (paired) and vs base mean over its 4 samples.
Usage: gate_rft.py CKPT_NAME E3_RUN_DIR VAL_OUT_DIR GENQA_OUT_DIR OUT_JSON"""
import json, sys, glob, statistics
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); sys.path.insert(0, str(R / 'code-v11'))
from runtime.analysis import load_task
from runtime.schemas import score
BASE_E3 = R / 'code/runs/formal/formal-Qwen--Qwen3-VL-8B-Thinking-E3'; BASE_GQ = R / 'v11-genqa/runs/genqa-base-thinking/summary.json'
RFT = R / 'ft-v11/rft'
ck, e3d, vald, gqd, outp = sys.argv[1:6]
pub, ix, truth = load_task('E3')


def recs(d):
    out = {}
    for p in glob.glob(str(Path(d) / '**/raw/*.json'), recursive=True):
        r = json.load(open(p))
        if r.get('repeat', 0) != 0 or not r['sample_id'].endswith('__text'): continue
        out[r['sample_id']] = r
    return out


def e3(rs):
    rows = [score('E3', truth[s], ix[s], r) for s, r in sorted(rs.items())]
    th = [bool((r.get('thinking') or '').strip()) and r.get('has_native_final_boundary', True) for r in rs.values()]
    n = len(rows)
    return dict(n=n, type=round(100 * sum(x['type'] for x in rows) / n, 1), start=round(100 * sum(x['start'] for x in rows) / n, 1),
                joint=round(100 * sum(x['joint'] for x in rows) / n, 1), invalid=round(100 * sum(x['invalid'] for x in rows) / n, 1),
                think_nonempty=round(100 * sum(th) / n, 1), truncated=sum(bool(r.get('truncated')) for r in rs.values()),
                median_output_tokens=statistics.median([r.get('output_tokens') or 0 for r in rs.values()]))


mine = recs(e3d); base_all = recs(BASE_E3); base = {s: r for s, r in base_all.items() if s in mine}
g = dict(checkpoint=ck, e3_text=e3(mine), e3_text_base_same_ids=e3(base), e3_text_ids=len(mine))
gq = json.load(open(Path(gqd) / 'summary.json')); bgq = json.load(open(BASE_GQ))
g['gsm8k'] = dict(acc=round(100 * gq['gsm8k']['accuracy'], 1), base=round(100 * bgq['gsm8k']['accuracy'], 1), n=gq['gsm8k']['n'],
                  empty_think_rate=gq['gsm8k'].get('empty_think_rate'), truncation_rate=gq['gsm8k'].get('truncation_rate'))
# val (info)
vp = {json.loads(l)['id']: json.loads(l) for l in open(RFT / 'sft/val_problems.jsonl')}
samples = {}
for fn in glob.glob(str(Path(vald) / 'chunks/chunk_*.jsonl')):
    for l in open(fn): r = json.loads(l); samples[r['id']] = r
base_r0 = {}
for fn in glob.glob(str(RFT / 'samples/*/chunks/chunk_*.jsonl')):
    for l in open(fn):
        r = json.loads(l)
        if r['id'] in vp and r['repeat'] == 0: base_r0[r['id']] = r['correct']
val = {}
for t in ('E3', 'E4', 'all'):
    ids = [i for i in samples if t == 'all' or vp[i]['task'] == t]
    if not ids: continue
    val[t] = dict(n=len(ids), pass1=round(100 * sum(samples[i]['correct'] for i in ids) / len(ids), 1),
                  base_repeat0=round(100 * sum(base_r0.get(i, 0) for i in ids) / len(ids), 1),
                  base_mean4=round(100 * statistics.mean(vp[i]['base_pass1'] for i in ids), 1),
                  median_output_tokens=statistics.median([samples[i]['output_tokens'] for i in ids]),
                  truncated=sum(samples[i]['truncated'] for i in ids))
g['val'] = val
b = g['e3_text_base_same_ids']['type']
g['checks'] = {'e3_text_type>=base+5': g['e3_text']['type'] >= b + 5.0, 'think_nonempty>=95%': g['e3_text']['think_nonempty'] >= 95.0,
               'gsm8k>=base-2': g['gsm8k']['acc'] >= g['gsm8k']['base'] - 2.0, 'e3_text_all_300': g['e3_text_ids'] == 300}
g['PASS'] = all(g['checks'].values())
json.dump(g, open(outp, 'w'), indent=1); print('RFT GATE', json.dumps(g))
