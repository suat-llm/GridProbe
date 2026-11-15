"""Generation-based grounding accuracy on the fixed 200 val items (data/eval200.jsonl), image and text modality.
  locate: object AND position exact;  lookup: object exact;  transcribe: board rows exactly equal.
Decoding = formal model configs: Thinking T1.0/top_p0.95/top_k20, 16384 new tokens (final = text after </think>);
Instruct greedy, 1024 new tokens. Prompt layout = benchmark backends (image first, then the text; no system prompt;
checkpoint chat template with generation prompt).
Engines: vllm (base model only; $R/envs/vllm, formal TP / max_model_len) or hf (transformers+peft in $R/envs/swift; required for
LoRA checkpoints because the merger/deepstack mergers are trained as full modules_to_save, which vLLM LoRA cannot load).
Usage: eval_locate.py --model thinking|instruct [--adapter CKPT_DIR] [--engine vllm|hf] --out DIR [--modalities image,text] [--limit N]"""
import argparse, json, os, re, sys, time, hashlib, collections
R = '/path/to/gridprobe-workdir'; FT = R + '/ft-v11'
CFG = {'thinking': R + '/formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json', 'instruct': R + '/formal-config/models/Qwen--Qwen3-VL-8B-Instruct.json'}
BUDGET = {'thinking': 16384, 'instruct': 1024}   # E12 budgets (benchmark max_new_tokens)


def seed_of(item_id, mod):
    return int(hashlib.md5(f'evalloc|{item_id}|{mod}'.encode()).hexdigest()[:8], 16)


def parse_json(s):
    s = s.strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\s*|\s*```$', '', s)
    try: return json.loads(s)
    except Exception: pass
    best = None
    for i, ch in enumerate(s):          # last balanced {...} that parses
        if ch != '{': continue
        depth = 0
        for j in range(i, len(s)):
            depth += (s[j] == '{') - (s[j] == '}')
            if depth == 0:
                try: best = json.loads(s[i:j + 1])
                except Exception: pass
                break
    return best


def score(item, final):
    p = parse_json(final); g = item['answer']; t = item['task']
    if not isinstance(p, dict): return dict(parsed=False, correct=False)
    if t == 'locate':
        obj = str(p.get('object', '')).strip().lower() == g['object']
        pos = isinstance(p.get('position'), list) and [int(x) if isinstance(x, (int, float)) else x for x in p['position']] == g['position']
        return dict(parsed=True, correct=bool(obj and pos), object_ok=obj, position_ok=bool(pos))
    if t == 'lookup':
        return dict(parsed=True, correct=str(p.get('object', '')).strip().lower() == g['object'])
    return dict(parsed=True, correct=isinstance(p.get('board'), list) and p['board'] == g['board'])


def split_final(text, thinking):
    body = text
    for eos in ('<|im_end|>', '<|endoftext|>'):
        body = body.split(eos)[0]
    if not thinking: return body, '', True
    if '</think>' not in body: return '', body, False
    th, fin = body.split('</think>', 1); return fin, th, True


def run_vllm(cfg, kind, jobs):
    import base64
    from vllm import LLM, SamplingParams
    g = cfg.get('generation') or {}
    llm = LLM(model=cfg['model_path'], tokenizer=cfg['model_path'], dtype='bfloat16', trust_remote_code=False, seed=0,
              tensor_parallel_size=int(cfg.get('tensor_parallel_size', 1)), max_model_len=int(cfg['max_model_len']),
              gpu_memory_utilization=float(cfg.get('gpu_memory_utilization', 0.9)), generation_config='auto', limit_mm_per_prompt={'image': 1})
    convs, params = [], []
    for it, mod in jobs:
        if mod == 'image':
            url = 'data:image/png;base64,' + base64.b64encode(open(it['image'], 'rb').read()).decode('ascii')
            convs.append([dict(role='user', content=[dict(type='image_url', image_url=dict(url=url)), dict(type='text', text=it['prompt_image'])])])
        else:
            convs.append([dict(role='user', content=it['prompt_text'])])
        a = dict(max_tokens=BUDGET[kind], seed=seed_of(it['id'], mod), skip_special_tokens=False, spaces_between_special_tokens=False)
        if kind == 'instruct': a.update(temperature=0.0)
        else: a.update(temperature=g['temperature'], top_p=g['top_p'], top_k=g['top_k'], repetition_penalty=g.get('repetition_penalty', 1.0))
        params.append(SamplingParams(**a))
    t0 = time.time(); outs = llm.chat(convs, sampling_params=params, use_tqdm=True, add_generation_prompt=True); wall = time.time() - t0
    tok = llm.get_tokenizer(); res = []
    for o in outs:
        c = o.outputs[0]
        res.append(dict(raw=tok.decode(c.token_ids, skip_special_tokens=False), out_tokens=len(c.token_ids), finish=c.finish_reason))
    return res, wall, dict(engine='vllm', tp=cfg.get('tensor_parallel_size', 1), max_model_len=cfg['max_model_len'])


def run_hf(cfg, kind, jobs, adapter, bs):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    g = cfg.get('generation') or {}
    proc = AutoProcessor.from_pretrained(cfg['model_path'], local_files_only=True); proc.tokenizer.padding_side = 'left'
    model = Qwen3VLForConditionalGeneration.from_pretrained(cfg['model_path'], dtype=torch.bfloat16, device_map='auto',
                                                            attn_implementation='sdpa', local_files_only=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter); model.eval()
    eos = [151645, 151643]
    gen = dict(max_new_tokens=BUDGET[kind], eos_token_id=eos, pad_token_id=151643)
    gen.update(do_sample=False, temperature=None, top_p=None, top_k=None) if kind == 'instruct' else gen.update(
        do_sample=True, temperature=g['temperature'], top_p=g['top_p'], top_k=g['top_k'], repetition_penalty=g.get('repetition_penalty', 1.0))

    def msgs(it, mod):
        if mod == 'image':
            return [dict(role='user', content=[dict(type='image', image=Image.open(it['image']).convert('RGB')), dict(type='text', text=it['prompt_image'])])]
        return [dict(role='user', content=[dict(type='text', text=it['prompt_text'])])]

    order = sorted(range(len(jobs)), key=lambda i: (jobs[i][1], len(jobs[i][0]['prompt_text'])))
    res = [None] * len(jobs); t0 = time.time()

    def do(idx):
        batch = [msgs(*jobs[i]) for i in idx]
        inp = proc.apply_chat_template(batch, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt', padding=True)
        inp = {k: v.to(model.device) if hasattr(v, 'to') else v for k, v in inp.items()}
        torch.manual_seed(seed_of(jobs[idx[0]][0]['id'], jobs[idx[0]][1]))
        with torch.no_grad(): out = model.generate(**inp, **gen)
        new = out[:, inp['input_ids'].shape[1]:]
        for k, i in enumerate(idx):
            ids = new[k].tolist()
            n = next((j + 1 for j, t in enumerate(ids) if t in eos), len(ids))
            res[i] = dict(raw=proc.tokenizer.decode(ids[:n], skip_special_tokens=False), out_tokens=n,
                          finish='stop' if n < len(ids) or (ids and ids[n - 1] in eos) else 'length')

    def safe(idx):
        try: do(idx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(idx) == 1: raise
            h = len(idx) // 2; safe(idx[:h]); safe(idx[h:])
    done = 0
    for mod in dict.fromkeys(jobs[i][1] for i in order):           # never mix modalities in one batch
        grp = [i for i in order if jobs[i][1] == mod]
        for s in range(0, len(grp), bs):
            safe(grp[s:s + bs]); done += len(grp[s:s + bs]); print(f'{done}/{len(order)} done {time.time() - t0:.0f}s', flush=True)
    return res, time.time() - t0, dict(engine='hf', batch_size=bs, device_map='auto', adapter=adapter)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['thinking', 'instruct']); ap.add_argument('--adapter', default=None)
    ap.add_argument('--engine', default=None, choices=['vllm', 'hf']); ap.add_argument('--out', required=True)
    ap.add_argument('--items', default=FT + '/data/eval200.jsonl'); ap.add_argument('--modalities', default='image,text')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--bs', type=int, default=16)
    a = ap.parse_args(); engine = a.engine or ('hf' if a.adapter else 'vllm')
    if a.adapter and engine == 'vllm': sys.exit('LoRA checkpoints need --engine hf (trained merger is modules_to_save)')
    cfg = json.load(open(CFG[a.model])); kind = cfg['decode_kind']; assert kind == a.model
    items = [json.loads(l) for l in open(a.items)]; items = items[:a.limit] if a.limit else items
    mods = a.modalities.split(','); jobs = [(it, m) for m in mods for it in items]
    os.makedirs(a.out, exist_ok=True)
    res, wall, eng = run_vllm(cfg, kind, jobs) if engine == 'vllm' else run_hf(cfg, kind, jobs, a.adapter, a.bs)
    thinking = kind == 'thinking'; acc = collections.defaultdict(lambda: collections.Counter())
    with open(os.path.join(a.out, 'preds.jsonl'), 'w') as f:
        for (it, mod), r in zip(jobs, res):
            fin, th, closed = split_final(r['raw'], thinking); sc = score(it, fin)
            c = acc[mod]; c['n_' + it['task']] += 1; c['ok_' + it['task']] += sc['correct']; c['parsed'] += sc['parsed']; c['n'] += 1
            c['truncated'] += r['finish'] == 'length'; c['out_tokens'] += r['out_tokens']; c['think_closed'] += closed
            if it['task'] == 'locate': c['obj_ok'] += sc.get('object_ok', False); c['pos_ok'] += sc.get('position_ok', False)
            f.write(json.dumps(dict(id=it['id'], task=it['task'], modality=mod, n=it['meta']['n'], ruler=it['meta']['ruler'], gold=it['answer'],
                                    final=fin, thinking_chars=len(th), think_closed=closed, out_tokens=r['out_tokens'], finish=r['finish'], **sc), ensure_ascii=False) + '\n')
    summ = dict(model=a.model, model_path=cfg['model_path'], adapter=a.adapter, engine=eng, items=len(items), modalities=mods, wall_seconds=round(wall, 1),
                decoding=dict(max_new_tokens=BUDGET[kind], **({'greedy': True} if kind == 'instruct' else {k: cfg['generation'][k] for k in ('temperature', 'top_p', 'top_k')})),
                time=time.strftime('%F %T UTC', time.gmtime()), results={})
    for mod, c in acc.items():
        q = lambda k: round(c['ok_' + k] / c['n_' + k], 4) if c['n_' + k] else None
        summ['results'][mod] = dict(locate_acc=q('locate'), lookup_acc=q('lookup'), transcribe_acc=q('transcribe'),
                                    locate_object_acc=round(c['obj_ok'] / c['n_locate'], 4) if c['n_locate'] else None,
                                    locate_position_acc=round(c['pos_ok'] / c['n_locate'], 4) if c['n_locate'] else None,
                                    overall_acc=round(sum(c['ok_' + t] for t in ('locate', 'lookup', 'transcribe')) / c['n'], 4),
                                    parse_rate=round(c['parsed'] / c['n'], 4), truncated=c['truncated'], think_closed_rate=round(c['think_closed'] / c['n'], 4),
                                    mean_out_tokens=round(c['out_tokens'] / c['n'], 1), counts={k: c['n_' + k] for k in ('locate', 'lookup', 'transcribe')})
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1); print(json.dumps(summ['results'], indent=1))


if __name__ == '__main__':
    main()
