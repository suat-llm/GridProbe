#!/usr/bin/env python3
"""VSP maze transfer runner (vLLM offline, one sample per item).
usage: vsp_run.py --model-path P --tag T --out DIR --shard k --nshards n [--tp 2] [--limit N]
Items: task1 + task-main, img + text, levels 3-8, ids 0-99 (2,400 per model). Shard = items whose running index % n == k.
Decoding = formal Qwen3-VL-8B-Thinking config: do_sample, T 1.0, top_p 0.95, top_k 20, rep 1.0; max_new_tokens 16384 (task1) /
32768 (task-main); max_model_len 36864; bf16; per-request seed = SEED + running index. One JSON per item: out/<task>/<mode>/level<L>/<id>.json
(skipped if present, so reruns resume).
"""
import argparse, base64, hashlib, io, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from vsp_prompts import sequence

MAZE = Path('/path/to/gridprobe-workdir/vsp-v11/src/Visual-Spatial-Planning/VSP-main/maze')
SEED = 20261107
MAXTOK = {'task1': 16384, 'task-main': 32768}


def items():
    k = 0
    for task in ('task1', 'task-main'):
        for mode in ('img', 'text'):
            for level in range(3, 9):
                for i in range(100):
                    yield k, task, mode, level, i; k += 1


def data_url(p):
    return 'data:image/png;base64,' + base64.b64encode(Path(p).read_bytes()).decode()


def messages(seq):
    content = []
    for kind, v in seq:
        content.append({'type': 'text', 'text': v} if kind == 'text' else {'type': 'image_url', 'image_url': {'url': data_url(v)}})
    return [{'role': 'user', 'content': content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-path', required=True); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--tp', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out)
    todo = [it for it in items() if it[0] % a.nshards == a.shard]
    todo = [it for it in todo if not (out / it[1] / it[2] / f'level{it[3]}' / f'{it[4]}.json').exists()]
    if a.limit: todo = todo[:a.limit]
    print(time.strftime('%F %T'), f'{a.tag} shard {a.shard}/{a.nshards}: {len(todo)} to run', flush=True)
    if not todo: return
    from vllm import LLM, SamplingParams
    import vllm, torch, transformers
    llm = LLM(model=a.model_path, tensor_parallel_size=a.tp, max_model_len=36864, gpu_memory_utilization=0.9, dtype='bfloat16',
              seed=SEED, limit_mm_per_prompt={'image': 3}, trust_remote_code=False)
    man = dict(tag=a.tag, model_path=a.model_path, shard=a.shard, nshards=a.nshards, tp=a.tp, seed=SEED, max_model_len=36864,
               sampling=dict(temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.0, max_tokens=MAXTOK, skip_special_tokens=False), host=os.uname().nodename,
               gpus=os.environ.get('CUDA_VISIBLE_DEVICES'), versions=dict(vllm=vllm.__version__, torch=torch.__version__, transformers=transformers.__version__),
               config_sha256=hashlib.sha256(Path(a.model_path, 'config.json').read_bytes()).hexdigest(), started=time.strftime('%F %T'))
    out.mkdir(parents=True, exist_ok=True); (out / f'manifest-{a.tag}-s{a.shard}of{a.nshards}.json').write_text(json.dumps(man, indent=1))
    CH = 200
    for c0 in range(0, len(todo), CH):
        chunk = todo[c0:c0 + CH]; t0 = time.time()
        convs = [messages(sequence(t, m, MAZE, L, i)) for _, t, m, L, i in chunk]
        sps = [SamplingParams(temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.0, max_tokens=MAXTOK[t], seed=SEED + k,
                              skip_special_tokens=False)   # keep '</think>' (an added special token) so thinking can be split off
               for k, t, m, L, i in chunk]
        res = llm.chat(convs, sps, use_tqdm=False)
        for (k, t, m, L, i), r in zip(chunk, res):
            o = r.outputs[0]; p = out / t / m / f'level{L}' / f'{i}.json'; p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dict(idx=k, task=t, mode=m, level=L, id=i, seed=SEED + k, text=o.text, finish_reason=o.finish_reason,
                                         output_tokens=len(o.token_ids), prompt_tokens=len(r.prompt_token_ids or [])), ensure_ascii=False))
        print(time.strftime('%F %T'), f'{a.tag} s{a.shard}: {c0 + len(chunk)}/{len(todo)} ({time.time() - t0:.0f}s/chunk)', flush=True)
    print(time.strftime('%F %T'), 'DONE', flush=True)


if __name__ == '__main__':
    main()
