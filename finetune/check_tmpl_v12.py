"""v12: CPU-only check that swift's qwen3_vl template encodes the rationale records as intended: the loss covers
"<think>\n{rationale}\n</think>\n\n{answer}" (non-empty think kept, not stripped), image = 576 visual tokens, length < 2048.
Also length stats over all train records (token count of user+assistant text; image items add 576 image tokens).
Usage: CUDA_VISIBLE_DEVICES= python check_tmpl_v12.py OUT_JSON"""
import json, os, sys, collections
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from swift import get_processor, get_template
FT = '/path/to/gridprobe-workdir/ft-v11'; D = FT + '/data-rationale'
MP = '/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b'
proc = get_processor(MP, use_hf=True, download_model=False, model_type='qwen3_vl')
tpl = get_template(proc, template_type='qwen3_vl', max_length=2048, truncation_strategy='raise', max_pixels=1048576); tpl.set_mode('train')
tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
meta = [json.loads(l) for l in open(D + '/items_meta.jsonl')]; task_of = {m['image']: m['meta']['task'] for m in meta}
recs = [json.loads(l) for l in open(D + '/train_image_rationale_swift.jsonl')]
out = dict(samples={}, template_is_thinking=tpl.template_meta.is_thinking)
for task in ('locate', 'lookup', 'transcribe'):
    rec = next(r for r in recs if task_of[r['images'][0]] == task)
    enc = tpl.encode(rec); ids, labels = enc['input_ids'], enc['labels']
    first = next(i for i, l in enumerate(labels) if l != -100)
    lt = tok.decode([l for l in labels if l != -100], skip_special_tokens=False)
    out['samples'][task] = dict(n_tokens=len(ids), n_image_tokens=sum(1 for t in ids if t == tpl.image_token_id),
                                text_before_loss_tail=tok.decode(ids[max(0, first - 8):first], skip_special_tokens=False), loss_text=lt,
                                gold=rec['messages'][-1]['content'], loss_has_rationale=lt.lstrip().startswith('<think>\nThe board has'))
mx = collections.Counter(); worst = 0
for r in recs:   # text-only token count (fast); image adds 576 tokens
    n = len(tok(r['messages'][0]['content'] + r['messages'][1]['content'])['input_ids']) + 576 + 16
    worst = max(worst, n); mx[task_of[r['images'][0]]] = max(mx[task_of[r['images'][0]]], n)
out['approx_max_tokens_by_task'] = dict(mx); out['approx_max_tokens'] = worst; out['ok'] = worst < 2048 and all(s['loss_has_rationale'] for s in out['samples'].values())
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False)); sys.exit(0 if out['ok'] else 1)
