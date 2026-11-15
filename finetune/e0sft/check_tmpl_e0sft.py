"""E0-SFT copy of check_tmpl_r2.py (data e0sft/data, max_length 4096; mixed image+text records). v12 R2: CPU-only check that swift's qwen3_vl template with --loss_scale ignore_empty_think masks the empty think block of the
data-think records: labels must cover ONLY the answer JSON + <|im_end|> (+ the template's trailing newline) and NONE of the
"<think>\n\n</think>\n\n" tokens. Contrast: loss_scale 'default' (as Thinking-V) keeps the think tokens in the loss.
Usage: CUDA_VISIBLE_DEVICES= python check_tmpl_r2.py OUT_JSON [N_RECORDS]"""
import json, os, sys, random, collections
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from swift import get_processor, get_template
FT = '/path/to/gridprobe-workdir/ft-v11'; D = FT + '/e0sft/data'
MP = '/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
EMPTY = '<think>\n\n</think>\n\n'
proc = get_processor(MP, use_hf=True, download_model=False, model_type='qwen3_vl')
tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
def mk(ls):
    t = get_template(proc, template_type='qwen3_vl', max_length=4096, truncation_strategy='raise', max_pixels=1048576, loss_scale=ls)
    t.set_mode('train'); return t
tpl, tpl0 = mk('ignore_empty_think'), mk('default')
out = dict(loss_scale='ignore_empty_think', swift_version=__import__('swift').__version__, template_is_thinking=tpl.template_meta.is_thinking,
           data_train=D + '/train_swift.jsonl', data_val=D + '/val_swift.jsonl')
think_ids = set(tok.convert_tokens_to_ids(['<think>', '</think>']))
for split in ('train', 'val'):
    recs = [json.loads(l) for l in open(f'{D}/{split}_swift.jsonl')]
    out[f'{split}_n'] = len(recs); out[f'{split}_all_start_with_empty_think'] = all(r['messages'][-1]['content'].startswith(EMPTY) for r in recs)
    rng = random.Random(2027); sample = rng.sample(range(len(recs)), min(N, len(recs)))
    bad = []; samples = {}; cnt = collections.Counter()
    for k, i in enumerate(sample):
        r = recs[i]; ans = r['messages'][-1]['content'][len(EMPTY):]
        enc = tpl.encode(r); ids, lab = enc['input_ids'], enc['labels']
        lt = tok.decode([l for l in lab if l != -100], skip_special_tokens=False)
        n_think_tok_in_loss = sum(1 for l in lab if l in think_ids)
        # contiguous label span?
        pos = [j for j, l in enumerate(lab) if l != -100]; contiguous = pos == list(range(pos[0], pos[-1] + 1))
        masked_tail = tok.decode(ids[max(0, pos[0] - 8):pos[0]], skip_special_tokens=False)
        ok = lt in (ans + '<|im_end|>\n', ans + '<|im_end|>') and n_think_tok_in_loss == 0 and contiguous and masked_tail.endswith(EMPTY)
        cnt['ok' if ok else 'bad'] += 1; cnt['max_tokens'] = max(cnt['max_tokens'], len(ids))
        if not ok: bad.append(dict(i=i, loss_text=lt, ans=ans, masked_tail=masked_tail))
        if k < 3:
            enc0 = tpl0.encode(r); lt0 = tok.decode([l for l in enc0['labels'] if l != -100], skip_special_tokens=False)
            samples[k] = dict(n_tokens=len(ids), n_label_tokens=len(pos), loss_text=lt, text_just_before_loss=masked_tail,
                              default_loss_text_for_contrast=lt0)
    out[split] = dict(checked=len(sample), counts=dict(cnt), bad_examples=bad[:5], samples=samples)
out['ok'] = all(out[s]['counts'].get('bad', 0) == 0 and out[f'{s}_all_start_with_empty_think'] for s in ('train', 'val'))
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False)); sys.exit(0 if out['ok'] else 1)
