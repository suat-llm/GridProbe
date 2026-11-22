#!/usr/bin/env python3
"""VSP blocks runner for open models (vLLM offline, one sample per item), gp1118 experiment 2.
usage: vspb_run.py --config MODEL_JSON --tag T --out DIR [--shard k --nshards n] [--limit N] [--modes img,text]
Model settings come from the model's formal config JSON (the one behind its paper results): model_path, TP, max_model_len, dtype,
gpu_memory_utilization, decoding (config 'generation' block if present = sampling as in the paper; no block = greedy, as the
formal runner does for instruct models), chat_template_kwargs. Output budget: thinking models 16384 (task1/task1r/task4) and
32768 (task-main), as the VSP maze run; instruct models 4096 (VSP asks for an analysis before the answer, so the paper's 1024
JSON-only budget would cut answers; 4096 + prompt fits their 8192 context). skip_special_tokens=False keeps '</think>'.
Per-request seed = 20261118 + item index. One JSON per item: out/<task>/<mode>/level<L>/<id>.json (skipped if present).
"""
import argparse, base64, hashlib, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from vspb_prompts import sequence, check_reverse
from vspb_items import items

SEED = 20261118


def data_url(p):
    p = Path(p); mime = 'image/jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
    return f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode()


def messages(seq):
    return [{'role': 'user', 'content': [{'type': 'text', 'text': v} if k == 'text' else {'type': 'image_url', 'image_url': {'url': data_url(v)}}
                                         for k, v in seq]}]


def all_requests(modes):
    out, k = [], 0
    for it in items():
        for m in modes:
            out.append((k, it, m)); k += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--modes', default='img,text'); ap.add_argument('--tasks', default='')
    a = ap.parse_args(); out = Path(a.out); cfg = json.load(open(a.config)); check_reverse()
    think = cfg.get('decode_kind') == 'thinking'
    budget = (lambda t: 32768 if t == 'task-main' else 16384) if think else (lambda t: 4096)
    gen = cfg.get('generation')
    reqs = [r for r in all_requests(a.modes.split(',')) if r[0] % a.nshards == a.shard and (not a.tasks or r[1]['task'] in a.tasks.split(','))]
    path = lambda it, m: out / it['task'] / m / f"level{it['level']}" / f"{it['id']}.json"
    todo = [r for r in reqs if not path(r[1], r[2]).exists()]
    if a.limit: todo = todo[:a.limit]
    print(time.strftime('%F %T'), f'{a.tag} shard {a.shard}/{a.nshards}: {len(todo)} to run', flush=True)
    if not todo: return
    from vllm import LLM, SamplingParams
    import vllm, torch, transformers
    llm = LLM(model=cfg['model_path'], tensor_parallel_size=cfg['tensor_parallel_size'], max_model_len=cfg['max_model_len'],
              gpu_memory_utilization=cfg.get('gpu_memory_utilization', 0.9), dtype=cfg.get('dtype', 'bfloat16'), seed=SEED,
              limit_mm_per_prompt={'image': 3}, trust_remote_code=cfg.get('trust_remote_code', False))
    samp = (dict(temperature=gen['temperature'], top_p=gen['top_p'], top_k=gen['top_k'], repetition_penalty=gen.get('repetition_penalty', 1.0))
            if gen and gen.get('do_sample') else dict(temperature=0.0))
    man = dict(tag=a.tag, config=a.config, config_sha256=hashlib.sha256(Path(a.config).read_bytes()).hexdigest(), model_id=cfg['model_id'],
               revision=cfg.get('revision'), model_path=cfg['model_path'], shard=a.shard, nshards=a.nshards, tp=cfg['tensor_parallel_size'],
               max_model_len=cfg['max_model_len'], seed=SEED, sampling=samp, budget='thinking 16384/32768(task-main)' if think else 'instruct 4096',
               skip_special_tokens=False, chat_template_kwargs=cfg.get('chat_template_kwargs') or {}, host=os.uname().nodename,
               gpus=os.environ.get('CUDA_VISIBLE_DEVICES'), versions=dict(vllm=vllm.__version__, torch=torch.__version__, transformers=transformers.__version__),
               started=time.strftime('%F %T'))
    out.mkdir(parents=True, exist_ok=True); (out / f'manifest-{a.tag}-s{a.shard}of{a.nshards}.json').write_text(json.dumps(man, indent=1))
    CH = 300
    for c0 in range(0, len(todo), CH):
        chunk = todo[c0:c0 + CH]; t0 = time.time()
        convs = [messages(sequence(it['task'], m, it['level'], it['id'], it.get('color'))) for _, it, m in chunk]
        sps = [SamplingParams(**samp, max_tokens=budget(it['task']), seed=SEED + k, skip_special_tokens=False) for k, it, m in chunk]
        kw = dict(chat_template_kwargs=cfg['chat_template_kwargs']) if cfg.get('chat_template_kwargs') else {}
        res = llm.chat(convs, sps, use_tqdm=False, **kw)
        for (k, it, m), r in zip(chunk, res):
            o = r.outputs[0]; p = path(it, m); p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dict(idx=k, key=it['key'], probe=it['probe'], task=it['task'], mode=m, level=it['level'], id=it['id'], seed=SEED + k,
                                         text=o.text, finish_reason=o.finish_reason, output_tokens=len(o.token_ids),
                                         prompt_tokens=len(r.prompt_token_ids or [])), ensure_ascii=False))
        print(time.strftime('%F %T'), f'{a.tag} s{a.shard}: {c0 + len(chunk)}/{len(todo)} ({time.time() - t0:.0f}s/chunk)', flush=True)
    print(time.strftime('%F %T'), 'DONE', flush=True)


if __name__ == '__main__':
    main()
