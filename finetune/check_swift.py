"""CPU-only check (no weights loaded): swift recognises both Qwen3-VL-8B checkpoints, and the qwen3_vl template encodes our
SFT records as intended (image tokens, where the loss applies, think prefix). Usage: CUDA_VISIBLE_DEVICES= python check_swift.py OUT_JSON"""
import json, os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from swift import get_processor, get_template
FT = '/path/to/gridprobe-workdir/ft-v11'
MODELS = dict(thinking='/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b',
              instruct='/data/shared/models/Qwen/Qwen3-VL-8B-Instruct')
out = {}
for name, path in MODELS.items():
    proc = get_processor(path, use_hf=True, download_model=False, model_type='qwen3_vl')
    info, meta = proc.model_info, proc.model_meta
    tpl = get_template(proc, template_type='qwen3_vl', max_length=2048, truncation_strategy='raise', max_pixels=1048576)
    tpl.set_mode('train')
    data = f'{FT}/data-think' if name == 'thinking' else f'{FT}/data'
    res = dict(model_type=info.model_type, template=meta.template, arch=str(meta.model_arch)[:300], is_multimodal=meta.is_multimodal, template_is_thinking=tpl.template_meta.is_thinking, non_thinking_prefix=tpl.template_meta.non_thinking_prefix,
               torch_dtype=str(info.torch_dtype), samples={})
    for mod in ('image', 'text'):
        rec = json.loads(open(f'{data}/train_{mod}_swift.jsonl').readline())
        enc = tpl.encode(rec)
        ids, labels = enc['input_ids'], enc['labels']
        first = next(i for i, l in enumerate(labels) if l != -100)
        tok = proc.tokenizer if hasattr(proc, 'tokenizer') else proc
        res['samples'][mod] = dict(
            n_tokens=len(ids), n_image_tokens=sum(1 for t in ids if t == tpl.image_token_id) if mod == 'image' else 0,
            image_grid_thw=enc['image_grid_thw'].tolist() if 'image_grid_thw' in enc else None,
            loss_text=tok.decode([l for l in labels if l != -100], skip_special_tokens=False),
            text_before_loss_tail=tok.decode(ids[max(0, first - 8):first], skip_special_tokens=False),
            gold=rec['messages'][-1]['content'])
    out[name] = res
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False))
