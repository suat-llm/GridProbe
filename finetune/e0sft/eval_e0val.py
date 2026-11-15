# -*- coding: utf-8 -*-
"""eval_e0val.py -- E0-SFT checkpoint gate (a)/(b): one sample per E0-SFT val board (e0sft/data/val_meta.jsonl, 300 = 150 image + 150 text)
with the benchmark vLLM request path (copied from rft/sample_rft.py = code-v11 runtime/vllm_backend.py: engine args, llm.chat with the
checkpoint's chat template, SamplingParams from runtime.vllm_backend.sampling_args = T1.0/top_p0.95/top_k20, E0 budget 32768,
split_output), scored by runtime.schemas.score('E0', ...) (e0_replay with cap = 3 x reference length, as the benchmark).
Image requests use the rendered PNG of the val board (img_warehouse_line), as the formal vLLM backend: [image_url data URL, text] content.
Seeds runtime.qwen_adapter.sample_seed('e0sft-gate', sample_id, 0, task='E0').
Run with cwd = code-v11. Usage: eval_e0val.py --config MODEL_CONFIG.json --out DIR [--limit N]"""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'shared'))
from pathlib import Path
from runtime.vllm_backend import sampling_args, split_output, data_url
from runtime.qwen_adapter import sample_seed
from runtime.schemas import score
from runtime.common import sha, relative_file

VAL = '/path/to/gridprobe-workdir/ft-v11/e0sft/data/val_meta.jsonl'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int); ap.add_argument('--val', default=VAL)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists(): print('EXISTS'); return
    cfg = json.loads(Path(a.config).read_text())
    for name, digest in cfg['checkpoint_metadata_hashes'].items():
        if sha(relative_file(Path(cfg['model_path']), name)) != digest: raise ValueError('MODEL_METADATA_CHANGED:' + name)
    items = [json.loads(l) for l in open(a.val)][:a.limit]
    from prompts import prompt_e0; from skin_maker import legend_for; from soko_map import to_text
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
    convs, params, refs = [], [], []
    for it in items:
        if it['modality'] == 'image':
            prompt = prompt_e0('image', legend=legend_for('warehouse'))
            img = str(Path(VAL).parent / 'images' / (it['sample_id'] + '.png'))
            content = [dict(type='image_url', image_url=dict(url=data_url(img))), dict(type='text', text=prompt)]
        else:
            prompt = prompt_e0('text', text=to_text(it['rows'])); content = [dict(type='text', text=prompt)]
        q = dict(task='E0', base_case_id=it['sample_id'], max_new_tokens={'instruct': 1024, 'thinking': 32768})
        seed = sample_seed('e0sft-gate', it['sample_id'], 0, task='E0'); args = sampling_args(cfg, q, seed)
        convs.append([dict(role='user', content=content)]); params.append(SamplingParams(**args)); refs.append((it, seed, args))
    t0 = time.monotonic()
    outs = llm.chat(convs, sampling_params=params, use_tqdm=False, add_generation_prompt=True, chat_template_kwargs=kwargs or None)
    wall = time.monotonic() - t0; recs = []
    for (it, seed, args), o in zip(refs, outs):
        c = o.outputs[0]; ids = list(c.token_ids)
        sp = split_output(ids, c.finish_reason, eos, decode, thinking=True, closing_ids=closing); final = sp.pop('final')
        at = next((j for j in range(len(ids) - len(closing) + 1) if ids[j:j + len(closing)] == closing), None)
        resp = dict(backend='vllm', response_status='TRUNCATED' if sp['truncated'] else 'COMPLETED', independent_final=False,
                    final=final, final_text=final, raw=decode(ids), **sp)
        s = score('E0', {'actions': it['reference']}, {'rows': it['rows'], 'n': it['n'], 'm': it['m'], 'cap': it['cap']}, resp)
        recs.append(dict(sample_id=it['sample_id'], modality=it['modality'], n=it['n'], k=it['k'], seed=seed, max_tokens=args['max_tokens'],
                         thinking_chars=len(sp['thinking'].strip()), think_tokens=at if at is not None else len(ids), output_tokens=len(ids),
                         truncated=sp['truncated'], final=final, success=s.get('success', 0), outcome=s.get('outcome'), invalid=s.get('invalid')))
    with open(out / 'records.jsonl', 'w') as f:
        for x in recs: f.write(json.dumps(x, ensure_ascii=False, default=str) + '\n')
    def blk(rs):
        return dict(n=len(rs), solve=round(sum(r['success'] for r in rs) / max(1, len(rs)), 4),
                    think_nonempty=round(sum(r['thinking_chars'] >= 5 for r in rs) / max(1, len(rs)), 4),
                    truncated=round(sum(r['truncated'] for r in rs) / max(1, len(rs)), 4), invalid=round(sum(bool(r['invalid']) for r in rs) / max(1, len(rs)), 4),
                    median_think_chars=statistics.median([r['thinking_chars'] for r in rs]) if rs else None,
                    median_output_tokens=statistics.median([r['output_tokens'] for r in rs]) if rs else None)
    S = dict(config=a.config, model_path=cfg['model_path'], fingerprint=cfg['fingerprint'], wall_s=round(wall, 1), all=blk(recs),
             image=blk([r for r in recs if r['modality'] == 'image']), text=blk([r for r in recs if r['modality'] == 'text']),
             by_size={f'n{n}': blk([r for r in recs if r['n'] == n]) for n in (6, 8, 10)}, by_k={f'k{k}': blk([r for r in recs if r['k'] == k]) for k in (1, 2, 3)},
             vllm=vllm.__version__)
    json.dump(S, open(out / 'summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
