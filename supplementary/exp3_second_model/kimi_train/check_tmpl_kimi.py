"""gp1118 Kimi copy of ft-v11/check_tmpl_r2.py: CPU-only check that swift's kimi_vl template with --loss_scale ignore_empty_think (plus the
Kimi regex added by kimi_read_prep.py) masks the empty think block: labels must cover ONLY the answer JSON + the end-of-turn token,
none of '◁think▷◁/think▷'. Contrast: loss_scale 'default'. Usage: python check_tmpl_kimi.py OUT_JSON [N]"""
import json, os, sys, random, collections
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from swift import get_processor, get_template
MP = os.environ.get('GP_WORK', 'work') + '/gp1118/kimi/train-model/aa1730989e7558695b44ee493623e03bd325a994'; D = os.environ.get('GP_WORK', 'work') + '/gp1118/kimi/read'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200; EMPTY = '◁think▷◁/think▷'
proc = get_processor(MP, use_hf=True, download_model=False, model_type='kimi_vl'); tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
def mk(ls):
    t = get_template(proc, template_type='kimi_vl', max_length=2048, truncation_strategy='raise', loss_scale=ls); t.set_mode('train'); return t
tpl, tpl0 = mk('ignore_empty_think'), mk('default')
out = dict(loss_scale='ignore_empty_think', swift_version=__import__('swift').__version__)
for split in ('train', 'val'):
    recs = [json.loads(l) for l in open(f'{D}/{split}_swift.jsonl')]; out[f'{split}_n'] = len(recs)
    rng = random.Random(2027); sample = rng.sample(range(len(recs)), min(N, len(recs))); cnt = collections.Counter(); bad = []; samples = {}
    for k, i in enumerate(sample):
        r = recs[i]; ans = r['messages'][-1]['content'][len(EMPTY):]
        enc = tpl.encode(r); ids, lab = enc['input_ids'], enc['labels']
        pos = [j for j, l in enumerate(lab) if l != -100]; lt = tok.decode([lab[j] for j in pos], skip_special_tokens=False)
        before = tok.decode(ids[max(0, pos[0] - 6):pos[0]], skip_special_tokens=False)
        ok = lt.startswith(ans) and len(lt) - len(ans) <= 16 and '◁' not in lt and pos == list(range(pos[0], pos[-1] + 1)) and before.rstrip().endswith('◁/think▷')
        cnt['ok' if ok else 'bad'] += 1; cnt['max_tokens'] = max(cnt['max_tokens'], len(ids))
        if not ok: bad.append(dict(i=i, loss_text=lt, ans=ans, before=before))
        if k < 2:
            enc0 = tpl0.encode(r); samples[k] = dict(n_tokens=len(ids), loss_text=lt, text_just_before_loss=before,
                                                      default_loss_text=tok.decode([l for l in enc0['labels'] if l != -100], skip_special_tokens=False))
    out[split] = dict(checked=len(sample), counts=dict(cnt), bad=bad[:3], samples=samples)
out['ok'] = all(out[s]['counts'].get('bad', 0) == 0 for s in ('train', 'val'))
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False)[:2500]); sys.exit(0 if out['ok'] else 1)
