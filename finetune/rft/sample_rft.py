# -*- coding: utf-8 -*-
"""sample_rft.py -- RFT v0.14 rejection sampling: BASE Qwen3-VL-8B-Thinking on new text E3/E4-style problems (ft-v11/rft/data).
Same request path as the benchmark vLLM backend (code-v11 runtime/vllm_backend.py): engine args as VLLMBackend.load (bf16, seed 0,
TP/max_model_len/gpu_memory_utilization from the config, generation_config='auto', limit_mm_per_prompt image=1), text conversation
[{'role':'user','content':[{'type':'text','text':prompt}]}] through llm.chat(add_generation_prompt=True) with the checkpoint's own chat
template, SamplingParams from runtime.vllm_backend.sampling_args (T1.0/top_p0.95/top_k20, budget E3 16384 / E4 32768 via the config's
max_tokens_by_task), output split by runtime.vllm_backend.split_output, scored by runtime.schemas.score.
n samples per prompt = n independent requests with seeds runtime.qwen_adapter.sample_seed('rft-v14', id, repeat, task).
Resumable: chunk files out/chunks/chunk_XXXX.jsonl are written atomically and skipped when present. Summary out/summary.json.
Run with cwd = code-v11. Usage: sample_rft.py --out DIR --items F1.jsonl [F2.jsonl ...] [--part i --nparts k] [--n 4] [--chunk 150]
       sample_rft.py --summarize DIR [DIR ...] --out OUTDIR      (combined summary only, no GPU)"""
import argparse, collections, json, os, statistics, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
from pathlib import Path
from runtime.vllm_backend import sampling_args, split_output
from runtime.qwen_adapter import sample_seed
from runtime.schemas import score
from runtime.common import sha, relative_file

CFG = '/path/to/gridprobe-workdir/formal-config-v14-rft/models/Qwen--Qwen3-VL-8B-Thinking.json'
STAGE = 'rft-v14'


def correct(task, s):
    return int(s.get('joint', 0) == 1) if task == 'E3' else int(s.get('strict_trajectory_exact', 0) == 1)


def index_of(it):
    ix = {'rows': it['rows'], 'n': it['n'], 'm': it['m']}
    if it['task'] == 'E3': ix['action'] = it['action']
    else: ix.update(h=it['h'], actions=it['actions'])
    return ix


def summarize(dirs, out):
    rows = []; meta = []
    for d in dirs:
        for fn in sorted(Path(d, 'chunks').glob('chunk_*.jsonl')):
            rows += [json.loads(l) for l in open(fn)]
        for fn in sorted(Path(d, 'chunks').glob('chunk_*.meta.json')): meta.append(json.load(open(fn)))
    def block(rs):
        byp = collections.defaultdict(list)
        for r in rs: byp[r['id']].append(r)
        ct = [r['think_tokens'] for r in rs if r['correct']]; cc = [r['thinking_chars'] for r in rs if r['correct']]
        return dict(problems=len(byp), samples=len(rs), pass1=round(sum(r['correct'] for r in rs) / max(1, len(rs)), 4),
                    any_correct=round(sum(any(x['correct'] for x in v) for v in byp.values()) / max(1, len(byp)), 4),
                    all_correct=round(sum(all(x['correct'] for x in v) for v in byp.values()) / max(1, len(byp)), 4),
                    truncated=round(sum(r['truncated'] for r in rs) / max(1, len(rs)), 4),
                    no_final=round(sum(not r['has_native_final_boundary'] for r in rs) / max(1, len(rs)), 4),
                    median_think_tokens_correct=statistics.median(ct) if ct else None, median_think_chars_correct=statistics.median(cc) if cc else None,
                    median_think_tokens_all=statistics.median([r['think_tokens'] for r in rs]) if rs else None,
                    median_output_tokens=statistics.median([r['output_tokens'] for r in rs]) if rs else None)
    res = {'overall': block(rows)}
    keys = {'task': lambda r: r['task'], 'task/cond': lambda r: f"{r['task']}/{r['cond']}", 'task/size': lambda r: f"{r['task']}/n{r['n']}",
            'E4/h': lambda r: f"E4/h{r['h']}" if r['task'] == 'E4' else None, 'E4/cond/h': lambda r: f"E4/{r['cond']}/h{r['h']}" if r['task'] == 'E4' else None,
            'E3/type': lambda r: f"E3/{r['type']}" if r['task'] == 'E3' else None, 'task/k': lambda r: f"{r['task']}/k{r['k']}"}
    for name, f in keys.items():
        g = collections.defaultdict(list)
        for r in rows:
            k = f(r)
            if k is not None: g[k].append(r)
        res[name] = {k: block(v) for k, v in sorted(g.items())}
    wall = sum(m['wall_seconds'] for m in meta); gpus = max([m['gpus'] for m in meta] or [0])
    res['throughput'] = dict(chunks=len(meta), samples=sum(m['samples'] for m in meta), output_tokens=sum(m['output_tokens'] for m in meta),
                             wall_hours=round(wall / 3600, 3), gpus=gpus,
                             samples_per_gpu_hour=round(sum(m['samples'] for m in meta) / max(1e-9, wall / 3600 * gpus), 1) if wall else None,
                             output_tokens_per_s=round(sum(m['output_tokens'] for m in meta) / wall, 1) if wall else None)
    Path(out).mkdir(parents=True, exist_ok=True); json.dump(res, open(Path(out, 'summary.json'), 'w'), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--items', nargs='*', default=[]); ap.add_argument('--config', default=CFG)
    ap.add_argument('--n', type=int, default=4); ap.add_argument('--chunk', type=int, default=150)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--summarize', nargs='*')
    a = ap.parse_args()
    if a.summarize: print(json.dumps(summarize(a.summarize, a.out), indent=1)); return
    out = Path(a.out); (out / 'chunks').mkdir(parents=True, exist_ok=True)
    items = []
    for f in a.items: items += [json.loads(l) for l in open(f)]
    items = sorted(items, key=lambda it: it['id'])
    items = [it for j, it in enumerate(items) if j % a.nparts == a.part]
    # interleave tasks so every chunk mixes long (E4) and short (E3) requests
    by = collections.defaultdict(list)
    for it in items: by[it['task']].append(it)
    mixed = []; ks = sorted(by)
    for j in range(max(len(v) for v in by.values())):
        for k in ks:
            if j < len(by[k]): mixed.append(by[k][j])
    chunks = [mixed[i:i + a.chunk] for i in range(0, len(mixed), a.chunk)]
    cfg = json.loads(Path(a.config).read_text())
    json.dump(dict(config=a.config, config_fingerprint=cfg['fingerprint'], items=a.items, part=a.part, nparts=a.nparts, n=a.n, chunk=a.chunk,
                   problems=len(mixed), chunks=len(chunks), stage=STAGE), open(out / 'RUN.json', 'w'), indent=1)
    todo = [i for i in range(len(chunks)) if not (out / f'chunks/chunk_{i:04d}.jsonl').exists()]
    print(f'{len(mixed)} problems, {len(chunks)} chunks, todo {len(todo)}', flush=True)
    if todo:
        for name, digest in cfg['checkpoint_metadata_hashes'].items():
            if sha(relative_file(Path(cfg['model_path']), name)) != digest: raise ValueError('MODEL_METADATA_CHANGED:' + name)
        import vllm, transformers
        from vllm import SamplingParams
        engine = dict(model=cfg['model_path'], tokenizer=cfg['model_path'], dtype='bfloat16', trust_remote_code=False, seed=0,
                      tensor_parallel_size=int(cfg.get('tensor_parallel_size', 1)), max_model_len=int(cfg['max_model_len']),
                      gpu_memory_utilization=float(cfg.get('gpu_memory_utilization', 0.9)), generation_config='auto', limit_mm_per_prompt={'image': 1})
        llm = vllm.LLM(**engine); tok = llm.get_tokenizer()
        hf_config = transformers.AutoConfig.from_pretrained(cfg['model_path'], local_files_only=True, trust_remote_code=False)
        eos = set()
        for value in ((cfg.get('checkpoint_generation_config') or {}).get('eos_token_id'), getattr(hf_config, 'eos_token_id', None),
                      getattr(getattr(hf_config, 'text_config', None), 'eos_token_id', None), tok.eos_token_id):
            eos |= set(value if isinstance(value, list) else [value] if isinstance(value, int) else [])
        decode = lambda s: tok.decode(s, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        closing = tok.encode(cfg.get('thinking_close', '</think>'), add_special_tokens=False)
        kwargs = dict(cfg.get('chat_template_kwargs', {}))
        ngpu = len(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(','))
        for ci in todo:
            ch = chunks[ci]; convs, params, refs = [], [], []
            for it in ch:
                q = it['q']
                for r in range(a.n):
                    seed = sample_seed(STAGE, q['base_case_id'], r, task=q['task']); args = sampling_args(cfg, q, seed)
                    convs.append([dict(role='user', content=[dict(type='text', text=q['prompt'])])]); params.append(SamplingParams(**args)); refs.append((it, r, seed, args))
            t0 = time.monotonic()
            outs = llm.chat(convs, sampling_params=params, use_tqdm=False, add_generation_prompt=True, chat_template_kwargs=kwargs or None)
            wall = time.monotonic() - t0; recs = []; ntok = 0
            for (it, r, seed, args), o in zip(refs, outs):
                c = o.outputs[0]; ids = list(c.token_ids); ntok += len(ids)
                sp = split_output(ids, c.finish_reason, eos, decode, thinking=True, closing_ids=closing)
                final = sp.pop('final')
                at = next((j for j in range(len(ids) - len(closing) + 1) if ids[j:j + len(closing)] == closing), None)
                resp = dict(backend='vllm', response_status='TRUNCATED' if sp['truncated'] else 'COMPLETED', independent_final=False,
                            final=final, final_text=final, raw=decode(ids), **sp)
                s = score(it['task'], it['answer'], index_of(it), resp)
                recs.append(dict(id=it['id'], task=it['task'], cond=it['cond'], n=it['n'], k=it['k'], h=it.get('h'), type=it.get('type'),
                                 action=it.get('action'), actions=it.get('actions'), repeat=r, seed=seed, max_tokens=args['max_tokens'],
                                 prompt=it['q']['prompt'], prompt_token_ids_len=len(o.prompt_token_ids or []), raw=resp['raw'], thinking=sp['thinking'], final=final,
                                 thinking_chars=len(sp['thinking']), think_tokens=at if at is not None else len(ids), output_tokens=len(ids),
                                 finish_reason=sp['finish_reason'], truncated=sp['truncated'], has_native_final_boundary=sp['has_native_final_boundary'],
                                 correct=correct(it['task'], s), score=s))
            fn = out / f'chunks/chunk_{ci:04d}.jsonl'
            with open(str(fn) + '.tmp', 'w') as f:
                for x in recs: f.write(json.dumps(x, ensure_ascii=False, default=str) + '\n')
            os.replace(str(fn) + '.tmp', fn)
            if ci == todo[0]:
                rp = tok.apply_chat_template(convs[0], tokenize=False, add_generation_prompt=True, **kwargs)
                (out / 'rendered_prompt_example.txt').write_text(rp)
            m = dict(chunk=ci, problems=len(ch), samples=len(recs), wall_seconds=round(wall, 1), gpus=ngpu, output_tokens=ntok,
                     pass1=round(sum(x['correct'] for x in recs) / len(recs), 4), truncated=sum(x['truncated'] for x in recs),
                     vllm=vllm.__version__, engine=engine, finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            json.dump(m, open(out / f'chunks/chunk_{ci:04d}.meta.json', 'w'), indent=1)
            print(json.dumps({k: v for k, v in m.items() if k != 'engine'}), flush=True)
    summarize([out], out)
    if all((out / f'chunks/chunk_{i:04d}.jsonl').exists() for i in range(len(chunks))): (out / 'DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


if __name__ == '__main__':
    main()
