"""RL pilot gate: E3-style val items (rl/data/val_meta.jsonl, 500 image items) with vLLM, formal Instruct decoding (greedy, 1024 new
tokens, max_model_len 8192, image first then text, checkpoint chat template, no system prompt); scored with the official scorer
code-v11 runtime.schemas.score('E3', ...). --model = merged dir (or base dir) [--lora CKPT = LM-only LoRA served by vLLM].
Usage: eval_e3val.py --model DIR [--lora CKPT] --out DIR [--items FILE] [--limit N]"""
import argparse, base64, collections, json, os, sys, time
CODE = '/path/to/gridprobe-workdir/code-v11'
sys.path[:0] = [CODE, CODE + '/shared']
from runtime.schemas import score  # noqa
TYPES = ['walk', 'wall', 'push', 'box_wall', 'box_box']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--lora', default=None)
    ap.add_argument('--out', required=True); ap.add_argument('--items', default='/path/to/gridprobe-workdir/ft-v11/rl/data/val_meta.jsonl')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(a.items)]; items = items[:a.limit] if a.limit else items
    kw = dict(model=a.model, tokenizer=a.model, dtype='bfloat16', seed=0, tensor_parallel_size=1, max_model_len=8192, gpu_memory_utilization=0.9,
              generation_config='auto', limit_mm_per_prompt={'image': 1})
    lreq = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=16, max_loras=1); lreq = LoRARequest('ck', 1, a.lora)
    llm = LLM(**kw)
    convs = [[dict(role='user', content=[dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(open(it['image'], 'rb').read()).decode())),
                                         dict(type='text', text=it['prompt'])])] for it in items]
    sp = SamplingParams(temperature=0.0, max_tokens=1024, skip_special_tokens=False, spaces_between_special_tokens=False)
    t0 = time.time(); outs = llm.chat(convs, sampling_params=sp, use_tqdm=True, add_generation_prompt=True, lora_request=lreq); wall = time.time() - t0
    tok = llm.get_tokenizer(); os.makedirs(a.out, exist_ok=True)
    agg = collections.Counter(); bytype = collections.defaultdict(collections.Counter); conf = collections.defaultdict(collections.Counter)
    cond = collections.defaultdict(collections.Counter); tgs = collections.Counter()
    with open(os.path.join(a.out, 'preds.jsonl'), 'w') as f:
        for it, o in zip(items, outs):
            c = o.outputs[0]; raw = tok.decode(c.token_ids, skip_special_tokens=False)
            for eos in ('<|im_end|>', '<|endoftext|>'): raw = raw.split(eos)[0]
            r = score('E3', it['answer'], {'rows': it['rows'], 'n': it['n'], 'action': it['action']}, {'raw': raw, 'finish_reason': c.finish_reason})
            f.write(json.dumps(dict(id=it['id'], raw=raw, out_tokens=len(c.token_ids), finish=c.finish_reason, truth=it['answer'],
                                    **{k: r[k] for k in ('start', 'type', 'end', 'joint', 'consistent', 'invalid', 'pred_type')})) + '\n')
            agg['n'] += 1; agg['out_tokens'] += len(c.token_ids)
            for k in ('start', 'type', 'end', 'joint', 'invalid', 'consistent'): agg[k] += int(r[k])
            bytype[it['type']]['n'] += 1; bytype[it['type']]['type'] += r['type']; conf[it['type']][r['pred_type']] += 1
            tgs[('start_ok' if r['start'] else 'start_wrong', 'n')] += 1; tgs[('start_ok' if r['start'] else 'start_wrong', 'type')] += r['type']
            for key in (f"ruler={it['ruler']}", f"skin={it['skin']}", f"line={it['line']}", f"n={it['n']}"):
                cond[key]['n'] += 1; cond[key]['type'] += r['type']; cond[key]['start'] += r['start']
    n = agg['n']; S = dict(n=n, model=a.model, lora=a.lora, wall_s=round(wall, 1), mean_out_tokens=round(agg['out_tokens'] / n, 1),
                         **{k: round(agg[k] / n, 4) for k in ('start', 'type', 'end', 'joint', 'invalid', 'consistent')},
                         type_by_true_type={t: round(bytype[t]['type'] / max(1, bytype[t]['n']), 4) for t in TYPES},
                         confusion={t: dict(conf[t]) for t in TYPES},
                         type_given_start={k: dict(n=tgs[(k, 'n')], type=round(tgs[(k, 'type')] / max(1, tgs[(k, 'n')]), 4)) for k in ('start_ok', 'start_wrong')},
                         by_condition={k: dict(n=v['n'], type=round(v['type'] / v['n'], 4), start=round(v['start'] / v['n'], 4)) for k, v in sorted(cond.items())})
    json.dump(S, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1); print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
