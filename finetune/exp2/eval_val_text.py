"""Exp2 (Instruct-E2rule) checkpoint selection / gate: pure-text E3-style val items (exp2/data/val_meta.jsonl, 1,000 items), formal Instruct
decoding (greedy, 1024 new tokens, max_model_len 8192, checkpoint chat template, no system prompt; direct answer), scored with the official
scorer code-v11 runtime.schemas.score('E3', ...). Text-only copy of rl/eval_e3val.py.
--model DIR (merged or base dir) [--lora CKPT: LM-only LoRA served on top of --model]. --engine vllm (default) or hf (transformers + peft,
fallback used only if vLLM LoRA serving fails; recorded in summary.json).
Usage: eval_val_text.py --model DIR [--lora CKPT] --out DIR [--engine vllm|hf] [--items FILE] [--limit N]"""
import argparse, collections, json, os, sys, time
CODE = '/path/to/gridprobe-workdir/code-v11'
sys.path[:0] = [CODE, CODE + '/shared']
from runtime.schemas import score  # noqa
TYPES = ['walk', 'wall', 'push', 'box_wall', 'box_box']; BLOCKED = {'wall', 'box_wall', 'box_box'}


def gen_vllm(a, items):
    from vllm import LLM, SamplingParams
    kw = dict(model=a.model, tokenizer=a.model, dtype='bfloat16', seed=0, tensor_parallel_size=1, max_model_len=8192, gpu_memory_utilization=0.9,
              generation_config='auto', limit_mm_per_prompt={'image': 1})
    lreq = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        kw.update(enable_lora=True, max_lora_rank=16, max_loras=1); lreq = LoRARequest('ck', 1, a.lora)
    llm = LLM(**kw)
    convs = [[dict(role='user', content=[dict(type='text', text=it['prompt'])])] for it in items]
    sp = SamplingParams(temperature=0.0, max_tokens=1024, skip_special_tokens=False, spaces_between_special_tokens=False)
    outs = llm.chat(convs, sampling_params=sp, use_tqdm=True, add_generation_prompt=True, lora_request=lreq)
    tok = llm.get_tokenizer(); res = []
    for o in outs:
        c = o.outputs[0]; res.append((tok.decode(c.token_ids, skip_special_tokens=False), len(c.token_ids), c.finish_reason))
    return res


def gen_hf(a, items):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(a.model); tok = proc.tokenizer; tok.padding_side = 'left'
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    if a.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora).eval()
    gc = json.load(open(os.path.join(a.model, 'generation_config.json')))
    eos = gc.get('eos_token_id'); eos = eos if isinstance(eos, list) else [eos]
    res = [None] * len(items); order = sorted(range(len(items)), key=lambda i: len(items[i]['prompt'])); B = 32
    for s in range(0, len(order), B):
        idx = order[s:s + B]
        texts = [proc.apply_chat_template([dict(role='user', content=[dict(type='text', text=items[i]['prompt'])])], tokenize=False, add_generation_prompt=True) for i in idx]
        enc = tok(texts, return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=1024, do_sample=False, eos_token_id=eos, pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            ids = out[j, enc['input_ids'].shape[1]:].tolist(); n = len(ids)
            while ids and ids[-1] == tok.pad_token_id and tok.pad_token_id not in eos: ids.pop()
            fin = 'stop' if any(e in ids for e in eos) else 'length'
            if fin == 'stop': ids = ids[:min(ids.index(e) for e in eos if e in ids) + 1]
            res[i] = (tok.decode(ids, skip_special_tokens=False), len(ids), fin)
        print(f'hf {s + len(idx)}/{len(items)}', flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--lora', default=None)
    ap.add_argument('--out', required=True); ap.add_argument('--items', default='/path/to/gridprobe-workdir/ft-v11/exp2/data/val_meta.jsonl')
    ap.add_argument('--engine', default='vllm', choices=['vllm', 'hf']); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)]; items = items[:a.limit] if a.limit else items
    t0 = time.time(); outs = (gen_vllm if a.engine == 'vllm' else gen_hf)(a, items); wall = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    agg = collections.Counter(); bytype = collections.defaultdict(collections.Counter); conf = collections.defaultdict(collections.Counter)
    bysize = collections.defaultdict(collections.Counter)
    with open(os.path.join(a.out, 'preds.jsonl'), 'w') as f:
        for it, (raw, ntok, fin) in zip(items, outs):
            for e in ('<|im_end|>', '<|endoftext|>'): raw = raw.split(e)[0]
            r = score('E3', it['answer'], {'rows': it['rows'], 'n': it['n'], 'action': it['action']}, {'raw': raw, 'finish_reason': fin})
            f.write(json.dumps(dict(id=it['id'], raw=raw, out_tokens=ntok, finish=fin, truth=it['answer'],
                                    **{k: r[k] for k in ('start', 'type', 'end', 'joint', 'consistent', 'invalid', 'pred_type')})) + '\n')
            agg['n'] += 1; agg['out_tokens'] += ntok; agg['pred_blocked'] += r['pred_type'] in BLOCKED; agg['true_blocked'] += it['type'] in BLOCKED
            for k in ('start', 'type', 'end', 'joint', 'invalid', 'consistent'): agg[k] += int(r[k])
            bytype[it['type']]['n'] += 1; bytype[it['type']]['type'] += r['type']; conf[it['type']][r['pred_type']] += 1
            bysize[it['n']]['n'] += 1; bysize[it['n']]['joint'] += r['joint']
    n = agg['n']
    S = dict(n=n, model=a.model, lora=a.lora, engine=a.engine, wall_s=round(wall, 1), mean_out_tokens=round(agg['out_tokens'] / n, 1),
             **{k: round(agg[k] / n, 4) for k in ('start', 'type', 'end', 'joint', 'invalid', 'consistent', 'pred_blocked', 'true_blocked')},
             type_by_true_type={t: round(bytype[t]['type'] / max(1, bytype[t]['n']), 4) for t in TYPES},
             joint_by_size={str(k): round(v['joint'] / v['n'], 4) for k, v in sorted(bysize.items())},
             confusion={t: dict(conf[t]) for t in TYPES})
    json.dump(S, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1); print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
