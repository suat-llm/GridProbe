#!/usr/bin/env python3
"""gp1118 Kimi copy of run_genqa.py: thinking close marker and trust_remote_code taken from the model config (Kimi-VL: '◁/think▷', remote processor); nothing else changed.
SokoState v11 general-capability control (MMStar full 1500 + GSM8K 300) on a vLLM offline engine.

Loads the model exactly as the formal pipeline does (code/runtime/vllm_backend.py): formal model config json gives
model_path, tensor_parallel_size, max_model_len, gpu_memory_utilization; engine seed 0, bfloat16, generation_config='auto',
limit_mm_per_prompt image=1; checkpoint metadata hashes verified; chat via LLM.chat with the checkpoint's own template,
image (data URL, original bytes) BEFORE the text, no system prompt; skip_special_tokens=False.
Decoding: instruct = greedy (temperature 0), max_tokens 1024; thinking = the config's official sampling
(temperature 1.0, top_p 0.95, top_k 20, repetition_penalty 1.0), max_tokens 16384, fixed per-item seed.

Fine-tuned checkpoints: --lora ADAPTER_DIR (vLLM LoRA on the base model) or --merged MODEL_DIR (replaces model_path; metadata
hash check is then skipped and recorded as such).

Usage: python -B run_genqa.py --config FORMAL_MODEL_JSON --tasks mmstar,gsm8k --out RUN_DIR [--limit N] [--lora P | --merged P]
Resumable: items already in RUN_DIR/raw-<task>.jsonl are skipped. Re-score only: --score-only.
"""
import argparse, base64, hashlib, json, os, re, statistics, sys, time
from pathlib import Path

DATA = Path(os.environ.get('GP_WORK', 'work') + '/v11-genqa/data')
MAX_TOKENS = dict(instruct=1024, thinking=16384)
CLOSE = '</think>'   # gp1118 kimi copy: replaced by the config thinking_close in main()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def item_seed(base, task, iid):
    return int(hashlib.sha256(f'{base}:{task}:{iid}'.encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


def load_items(task, limit):
    items = [json.loads(l) for l in open(DATA / task / 'items.jsonl')]
    return items[:limit] if limit else items


def split_final(text, kind):
    """final answer text = after the LAST </think>; a thinking model without </think> has no final (formal rule)."""
    if CLOSE in text:
        head, final = text.rsplit(CLOSE, 1)
        think = text.split(CLOSE, 1)[0].replace('<think>', '').replace('◁think▷', '')
        return final, think, True
    return ('' if kind == 'thinking' else text), (text if kind == 'thinking' else ''), False


LETTER = re.compile(r'(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])')
NUM = re.compile(r'-?\d[\d,]*(?:\.\d+)?')


def to_num(s):
    s = s.replace(',', '').rstrip('.')
    try:
        return float(s)
    except ValueError:
        return None


def score(task, final, gold):
    if task == 'mmstar':
        m = LETTER.search(final)
        pred = m.group(1) if m else None
        return pred, pred == gold
    text = final.replace('$', '')
    pred = None
    if '####' in text:
        m = NUM.search(text.rsplit('####', 1)[1])
        pred = m.group(0) if m else None
    if pred is None:
        nums = NUM.findall(text)
        pred = nums[-1] if nums else None
    v = to_num(pred) if pred is not None else None
    return pred, v is not None and abs(v - float(gold)) < 1e-6


def rescore(rec, kind):
    final, think, closed = split_final(rec['text'], kind)
    pred, ok = score(rec['task'], final, rec['gold'])
    rec.update(final=final, has_think_close=closed, empty_think=closed and think.strip() == '', pred=pred, correct=bool(ok))
    return rec


def summarize(task, recs, meta):
    n = len(recs)
    toks = [r['output_tokens'] for r in recs]
    s = dict(task=task, n=n, accuracy=sum(r['correct'] for r in recs) / n if n else None,
             correct=sum(r['correct'] for r in recs),
             mean_output_tokens=statistics.mean(toks) if toks else None,
             median_output_tokens=statistics.median(toks) if toks else None,
             max_output_tokens=max(toks) if toks else None,
             truncation_rate=sum(r['finish_reason'] == 'length' for r in recs) / n if n else None,
             has_think_close_rate=sum(r['has_think_close'] for r in recs) / n if n else None,
             empty_think_rate=sum(r['empty_think'] for r in recs) / n if n else None,
             no_pred_rate=sum(r['pred'] is None for r in recs) / n if n else None)
    if task == 'mmstar':
        cats = {}
        for r in recs:
            cats.setdefault(r['category'], []).append(r['correct'])
        s['accuracy_by_category'] = {k: dict(n=len(v), accuracy=sum(v) / len(v)) for k, v in sorted(cats.items())}
        s['pred_distribution'] = {k: sum(r['pred'] == k for r in recs) for k in ['A', 'B', 'C', 'D', None]}
    s.update(meta)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--tasks', default='mmstar,gsm8k')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--batch', type=int, default=0, help='requests per LLM.chat call; default = config batch_size')
    ap.add_argument('--lora', default=None)
    ap.add_argument('--merged', default=None)
    ap.add_argument('--max-lora-rank', type=int, default=0)
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--max-tokens', type=int, default=0, help='SMOKE TESTS ONLY: override max_tokens (formal runs never pass it)')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    kind = cfg['decode_kind']; globals()['CLOSE'] = cfg.get('thinking_close', '</think>')   # gp1118
    assert kind in MAX_TOKENS, kind
    assert not (a.lora and a.merged)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(',')
    meta = dict(config=a.config, config_sha256=sha_file(a.config), model_id=cfg['model_id'], revision=cfg['revision'],
                decode_kind=kind, max_tokens_override=a.max_tokens or None, lora=a.lora, merged=a.merged, seed_base=a.seed, limit=a.limit,
                runner=os.path.abspath(__file__), runner_sha256=sha_file(__file__))
    if not a.score_only:
        llm, engine, sargs, vver = None, None, None, None
        for task in tasks:
            items = load_items(task, a.limit)
            raw = out / f'raw-{task}.jsonl'
            done = {json.loads(l)['id'] for l in open(raw)} if raw.exists() else set()
            todo = [it for it in items if it['id'] not in done]
            print(time.strftime('%F %T'), task, 'items', len(items), 'done', len(done), 'todo', len(todo), flush=True)
            if not todo:
                continue
            if llm is None:
                llm, engine, sargs, vver, lora_req = build(cfg, a, meta)
            from vllm import SamplingParams
            bs = a.batch or int(cfg.get('batch_size', 256))
            for k in range(0, len(todo), bs):
                chunk = todo[k:k + bs]
                convs, params = [], []
                for it in chunk:
                    content = []
                    if task == 'mmstar':
                        b = (DATA / task / it['image']).read_bytes()
                        assert hashlib.sha256(b).hexdigest() == it['image_sha256']
                        mime = 'image/png' if it['image'].endswith('.png') else 'image/jpeg'
                        content.append(dict(type='image_url', image_url=dict(url=f'data:{mime};base64,' + base64.b64encode(b).decode('ascii'))))
                    content.append(dict(type='text', text=it['prompt']))
                    convs.append([dict(role='user', content=content)])
                    params.append(SamplingParams(**dict(sargs, seed=item_seed(a.seed, task, it['id']))))
                t0 = time.monotonic()
                kw = dict(sampling_params=params, use_tqdm=False, add_generation_prompt=True)
                if lora_req is not None:
                    kw['lora_request'] = lora_req
                outs = llm.chat(convs, **kw)
                wall = time.monotonic() - t0
                tok = llm.get_tokenizer()
                eos = set(cfg.get('checkpoint_generation_config', {}).get('eos_token_id') or []) | {tok.eos_token_id}
                with open(raw, 'a') as f:
                    for it, p, o in zip(chunk, params, outs):
                        c = o.outputs[0]; ids = list(c.token_ids)
                        body = ids[:-1] if ids and ids[-1] in eos else ids
                        text = tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        rec = dict(id=it['id'], task=task, gold=it['gold'], category=it.get('category'), text=text,
                                   finish_reason=str(c.finish_reason), output_tokens=len(ids),
                                   input_tokens=len(o.prompt_token_ids or []), seed=p.seed, batch_wall_seconds=wall,
                                   batch_size=len(chunk))
                        f.write(json.dumps(rescore(rec, kind), ensure_ascii=False) + '\n')
                print(time.strftime('%F %T'), task, 'chunk', k // bs, 'n', len(chunk), 'wall %.1fs' % wall, flush=True)
        meta.update(engine_args=engine, sampling=sargs, vllm_version=vver)
        json.dump(meta, open(out / 'run-meta.json', 'w'), indent=1)
    elif (out / 'run-meta.json').exists():
        meta = json.load(open(out / 'run-meta.json'))
    summ = {}
    for task in tasks:
        raw = out / f'raw-{task}.jsonl'
        if not raw.exists():
            continue
        recs = [rescore(json.loads(l), kind) for l in open(raw)]
        expected = len(load_items(task, a.limit))
        summ[task] = summarize(task, recs, dict(expected=expected, complete=len({r['id'] for r in recs}) == expected,
                                               items_sha256=sha_file(DATA / task / 'items.jsonl')))
    summ['meta'] = meta
    json.dump(summ, open(out / 'summary.json', 'w'), indent=1)
    for t in tasks:
        if t in summ:
            s = summ[t]
            print(t, 'n', s['n'], 'acc %.4f' % s['accuracy'], 'mean_tok %.1f' % s['mean_output_tokens'],
                  'trunc %.4f' % s['truncation_rate'], 'empty_think %.4f' % s['empty_think_rate'], 'no_pred %.4f' % s['no_pred_rate'], flush=True)
    if all(summ.get(t, {}).get('complete') for t in tasks):
        (out / 'DONE').write_text(time.strftime('%F %T') + '\n')


def build(cfg, a, meta):
    import vllm
    from vllm.lora.request import LoRARequest
    path = a.merged or cfg['model_path']
    if a.merged is None:
        for name, digest in cfg['checkpoint_metadata_hashes'].items():
            if sha_file(Path(path) / name) != digest:
                raise SystemExit('MODEL_METADATA_CHANGED:' + name)
        meta['metadata_hash_check'] = 'MATCH'
    else:
        meta['metadata_hash_check'] = 'SKIPPED (merged checkpoint)'
    engine = dict(model=path, tokenizer=path, dtype='bfloat16', trust_remote_code=bool(cfg.get('trust_remote_code', False)), seed=0,   # gp1118
                  tensor_parallel_size=int(cfg.get('tensor_parallel_size', 1)), max_model_len=int(cfg['max_model_len']),
                  gpu_memory_utilization=float(cfg.get('gpu_memory_utilization', 0.9)), generation_config='auto',
                  limit_mm_per_prompt={'image': 1})
    if 'enable_prefix_caching' in cfg:
        engine['enable_prefix_caching'] = bool(cfg['enable_prefix_caching'])
    lora_req = None
    if a.lora:
        ac = json.load(open(Path(a.lora) / 'adapter_config.json'))
        engine.update(enable_lora=True, max_loras=1, max_lora_rank=a.max_lora_rank or int(ac.get('r', 16)))
        lora_req = LoRARequest('ft', 1, a.lora)
        meta['lora_adapter_config'] = ac
    kind = cfg['decode_kind']
    sargs = dict(max_tokens=a.max_tokens or MAX_TOKENS[kind], skip_special_tokens=False, spaces_between_special_tokens=False)
    if kind == 'instruct':
        sargs.update(temperature=0.0)
    else:
        g = cfg['generation']
        sargs.update(temperature=g['temperature'], top_p=g['top_p'], top_k=g['top_k'] or -1,
                     repetition_penalty=g.get('repetition_penalty', 1.0))
    print(time.strftime('%F %T'), 'engine', json.dumps(engine), 'sampling', json.dumps(sargs), flush=True)
    llm = vllm.LLM(**engine)
    return llm, engine, sargs, vllm.__version__, lora_req


if __name__ == '__main__':
    main()
