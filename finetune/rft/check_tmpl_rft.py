"""RFT v0.14: CPU-only check that swift's qwen3_vl template (loss_scale default, as used by train_rft.sh) turns the selected traces into
EXACTLY the token sequence the base model saw/produced at sampling time:
  (1) decoded input == vLLM chat prompt (checkpoint chat template, add_generation_prompt, text-only content) + raw output body + '<|im_end|>\\n'
      (the generation prompt ends with '<|im_start|>assistant\\n<think>\\n'; the swift target starts with '<think>\\n');
  (2) INFO: len(input_ids) vs sampled prompt + output tokens (+1 trailing newline). The text is byte-identical, but re-encoding gives the
      canonical BPE segmentation while sampling can produce non-canonical splits, so a few tokens of drift are expected (recorded, not gated);
  (3) labels == the whole assistant part ('<think>\\n' + think + '</think>' + answer + '<|im_end|>\\n'): loss on think AND answer.
Usage: CUDA_VISIBLE_DEVICES= python check_tmpl_rft.py SFT_DIR MAX_LENGTH [N]"""
import json, os, sys, random, collections
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from swift import get_processor, get_template
MP = '/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b'
D, ML = sys.argv[1], int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
proc = get_processor(MP, use_hf=True, download_model=False, model_type='qwen3_vl'); tok = proc.tokenizer
tpl = get_template(proc, template_type='qwen3_vl', max_length=ML, truncation_strategy='raise', loss_scale='default'); tpl.set_mode('train')
kept = [json.loads(l) for l in open(f'{D}/kept.jsonl')]
recs = {sp: [json.loads(l) for l in open(f'{D}/{sp}_swift.jsonl')] for sp in ('train', 'val')}
meta = {sp: [k for k in kept if k['split'] == sp] for sp in ('train', 'val')}
out = dict(swift_version=__import__('swift').__version__, max_length=ML); bad = []; drift = []; cnt = collections.Counter(); ex = None
rng = random.Random(14)
for sp in ('train', 'val'):
    idx = list(range(len(recs[sp]))); rng.shuffle(idx)
    # always include the longest records
    longest = sorted(range(len(recs[sp])), key=lambda i: -(meta[sp][i]['prompt_tokens'] + meta[sp][i]['output_tokens']))[:5]
    for i in list(dict.fromkeys(longest + idx[:N])):
        r, m = recs[sp][i], meta[sp][i]
        enc = tpl.encode(r); ids, lab = enc['input_ids'], enc['labels']
        user, tgt = r['messages'][0]['content'], r['messages'][1]['content']
        vp = tok.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': user}]}], tokenize=False, add_generation_prompt=True)
        exp = vp + tgt[len('<think>\n'):] + '<|im_end|>\n'
        full = tok.decode(ids, skip_special_tokens=False)
        lt = tok.decode([l for l in lab if l != -100], skip_special_tokens=False)
        c1 = full == exp; c2 = len(ids) in (m['prompt_tokens'] + m['output_tokens'] + 1, m['prompt_tokens'] + m['output_tokens'])
        c3 = lt == tgt + '<|im_end|>\n'; c4 = 'loss_scale' not in enc or enc.get('loss_scale') is None
        cnt[(c1, c2, c3, c4)] += 1
        drift.append(len(ids) - (m['prompt_tokens'] + m['output_tokens'] + 1))
        if not (c1 and c3):
            bad.append(dict(split=sp, i=i, c=(c1, c2, c3, c4), n_ids=len(ids), want=m['prompt_tokens'] + m['output_tokens'],
                            full_head=full[:300], exp_head=exp[:300]))
        if ex is None: ex = dict(n_ids=len(ids), n_label=sum(l != -100 for l in lab), text_before_labels=tok.decode(ids[:[j for j, l in enumerate(lab) if l != -100][0]], skip_special_tokens=False)[-60:], label_head=lt[:120], label_tail=lt[-120:])
out['counts(prompt_ok,len_ok,labels_ok,no_loss_scale_tensor)'] = {str(k): v for k, v in cnt.items()}
out['token_drift_vs_sampling'] = dict(n=len(drift), zero=sum(d == 0 for d in drift), min=min(drift), max=max(drift))
out['bad_examples'] = bad[:5]; out['example'] = ex
out['ok'] = not bad
json.dump(out, open(f'{D}/TEMPLATE_CHECK.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False)[:3000])
sys.exit(0 if out['ok'] else 1)
