#!/usr/bin/env python3
"""Greedy HF-vs-vLLM divergence check. For every smoke item where the two engines' greedy outputs differ, take the
first differing output token and ask the HF model itself (teacher-forced on the shared prefix) how far apart the two
choices are. A small log-prob gap is a near-tie that bf16 kernel differences can flip; a large gap would point to an
input or implementation mismatch in one engine.
Usage: python scripts/vllm_divergence_margin.py --config-root C --model M --hf-root runs/smoke --vllm-root runs/vllm-smoke --out FILE
Reads saved records and runs forward passes only; writes the summary JSON, no benchmark records.
"""
import argparse, json, statistics, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PER_TOKEN = ('input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids')


def first_diff(a, b):
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)


def prepare(backend, cfg, q):
    """Prompt inputs built exactly as TransformersBackend.generate builds them."""
    from runtime.common import relative_file
    from runtime.model_backends import tokenize_local_prompt, generic_image_metadata
    from runtime.public_input import messages
    from runtime.qwen_adapter import original_png
    proc = backend.processor
    ims = [original_png(relative_file(ROOT / 'data/public', p)) for p in q['images']]
    msg = [dict(role='user', content=q['prompt'])] if cfg['backend'] == 'transformers_text' else messages(q, ims)
    targs = dict(tokenize=False, add_generation_prompt=True, **cfg.get('chat_template_kwargs', {}))
    if cfg['backend'] == 'transformers_text':
        targs.setdefault('enable_thinking', False)
    text = proc.apply_chat_template(msg, **targs)
    if cfg['backend'] == 'transformers_text':
        inputs = tokenize_local_prompt(proc, text, [], text_only=True)
    elif cfg['backend'] == 'transformers_vlm':
        inputs = proc.apply_chat_template(msg, **dict(targs, tokenize=True, return_dict=True, return_tensors='pt'))
    else:
        inputs = tokenize_local_prompt(proc, text, ims)
    return text, dict(inputs)


def next_token_logprobs(backend, inputs, prefix):
    torch = backend.torch; model = backend.model
    length = inputs['input_ids'].shape[-1]; ext = {}
    for k, v in inputs.items():
        if k in PER_TOKEN and hasattr(v, 'dim') and v.dim() == 2 and v.shape[-1] == length:
            add = torch.tensor([prefix], dtype=v.dtype) if k == 'input_ids' else (torch.ones if k == 'attention_mask' else torch.zeros)(1, len(prefix), dtype=v.dtype)
            v = torch.cat([v, add], -1)
        ext[k] = v
    device = model.get_input_embeddings().weight.device
    ext = {k: (v.to(device, dtype=torch.bfloat16) if hasattr(v, 'is_floating_point') and v.is_floating_point() else v.to(device) if hasattr(v, 'to') else v)
           for k, v in ext.items()}
    with torch.inference_mode():
        try:
            logits = model(**ext, logits_to_keep=1).logits
        except TypeError:
            logits = model(**ext).logits
    return logits[0, -1].float().log_softmax(-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('--config-root', '--model', '--hf-root', '--vllm-root', '--out'):
        p.add_argument(n, required=True)
    a = p.parse_args()
    from runtime.local_runner import load_execution_config
    from runtime.analysis import load_task
    from runtime.records import load_responses
    from runtime.model_backends import create_backend
    slug = a.model.replace('/', '--').replace(':', '_')
    rows, backend, compared = [], None, 0
    for task in ('E0', 'E12', 'E3', 'E4'):
        hdir, vdir = Path(a.hf_root) / f'smoke-{slug}-{task}', Path(a.vllm_root) / f'vsmoke-{slug}-{task}'
        if not (hdir / 'run-manifest.json').exists() or not (vdir / 'run-manifest.json').exists():
            continue
        h = {r['sample_id']: r for r in load_responses(hdir, 'real') if r['repeat'] == 0}
        v = {r['sample_id']: r for r in load_responses(vdir, 'real') if r['repeat'] == 0}
        common = sorted(set(h) & set(v)); compared += len(common)
        todo = [s for s in common if h[s]['raw'] != v[s]['raw']]
        if not todo:
            continue
        config_root, _, cfg = load_execution_config(a.config_root, model_id=a.model, task=task)
        if cfg['decode_kind'] != 'instruct':
            raise ValueError('GREEDY_MODELS_ONLY')
        if backend is None:
            backend = create_backend(cfg, config_root / 'run-scope.json', tempfile.mkdtemp()); backend.load()
        tok = getattr(backend.processor, 'tokenizer', backend.processor)
        questions = {q['sample_id']: q for q in load_task(task)[0]}
        for sid in todo:
            text, inputs = prepare(backend, cfg, questions[sid])
            if h[sid].get('rendered_prompt') not in (None, text) or inputs['input_ids'].shape[-1] != h[sid]['input_tokens']:
                raise ValueError('HF_PROMPT_NOT_REPRODUCED:' + sid)
            hi, vi = tok.encode(h[sid]['raw'], add_special_tokens=False), tok.encode(v[sid]['raw'], add_special_tokens=False)
            k = first_diff(hi, vi)
            if k is None:  # one output is a strict prefix of the other: the shorter one stopped (eos) or was cut
                rows.append(dict(task=task, sample_id=sid, kind='PREFIX_ONLY', hf_tokens=len(hi), vllm_tokens=len(vi))); continue
            lp = next_token_logprobs(backend, inputs, hi[:k])
            top = int(lp.argmax())
            row = dict(task=task, sample_id=sid, kind='DIVERGE', position=k, hf_token=tok.decode([hi[k]]), vllm_token=tok.decode([vi[k]]),
                       hf_logprob=round(float(lp[hi[k]]), 4), vllm_logprob=round(float(lp[vi[k]]), 4),
                       gap=round(float(lp[hi[k]] - lp[vi[k]]), 4), vllm_token_rank=int((lp > lp[vi[k]]).sum()),
                       teacher_forced_top=tok.decode([top]), hf_choice_is_top=top == hi[k],
                       retokenized_lengths_match=[len(hi) == h[sid]['output_tokens'], len(vi) == v[sid]['output_tokens']])
            rows.append(row); print(json.dumps(row, ensure_ascii=False))
    gaps = [abs(r['gap']) for r in rows if r['kind'] == 'DIVERGE']
    summary = dict(model=a.model, compared_items=compared, differing_items=len(rows), diverging=len(gaps),
                   median_abs_gap=round(statistics.median(gaps), 4) if gaps else None, max_abs_gap=max(gaps) if gaps else None,
                   abs_gap_below_0_5=sum(g < 0.5 for g in gaps), abs_gap_below_1=sum(g < 1 for g in gaps),
                   hf_choice_not_teacher_forced_top=sum(not r['hf_choice_is_top'] for r in rows if r['kind'] == 'DIVERGE'),
                   rows=rows, note='diagnostic on smoke questions only; not benchmark data')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
