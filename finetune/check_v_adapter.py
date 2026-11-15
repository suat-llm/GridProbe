"""thinking-V: audit a saved swift checkpoint (what was actually trained). Usage: check_v_adapter.py CKPT_DIR [TRAIN_LOG]
Pass: adapter_config targets = the ViT regex; every lora_A/lora_B tensor is in model.visual.blocks; lora_B not all zero (ViT LoRA got
gradients); non-LoRA saved tensors are only visual.merger / deepstack_merger_list.*; nothing under language_model / lm_head.
Also extracts swift's printed trainable-parameter line(s) from the training log. Writes CKPT_DIR/V_ADAPTER_CHECK.json."""
import json, os, re, sys
from safetensors import safe_open
ck = sys.argv[1]; ac = json.load(open(os.path.join(ck, 'adapter_config.json')))
lora, saved, nz, lm = [], [], 0, []
with safe_open(os.path.join(ck, 'adapter_model.safetensors'), 'pt') as h:
    for k in h.keys():
        n = k[len('base_model.model.'):] if k.startswith('base_model.model.') else k
        if 'language_model' in n or n.startswith('lm_head'): lm.append(n)
        if '.lora_' in n:
            lora.append(n)
            if '.lora_B.' in n and h.get_tensor(k).abs().max().item() > 0: nz += 1
        else: saved.append(n)
mods = sorted({re.sub(r'\.lora_[AB]\..*$', '', n) for n in lora})
nb = sum(1 for n in lora if '.lora_B.' in n)
swift_lines = []
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]):
    swift_lines = sorted({l.strip()[:300] for l in open(sys.argv[2], errors='replace') if 'Trainable' in l or 'trainable params' in l})[:6]
out = dict(checkpoint=ck, target_modules=ac.get('target_modules'), modules_to_save=ac.get('modules_to_save'), r=ac.get('r'), alpha=ac.get('lora_alpha'),
           dropout=ac.get('lora_dropout'), lora_modules=len(mods), lora_modules_sample=mods[:4], lora_B_nonzero=nz, lora_B_total=nb,
           saved_non_lora_tensors=len(saved), saved_sample=saved[:6], lm_tensors_in_adapter=lm[:10], swift_trainable_lines=swift_lines)
out['ok'] = (not lm and len(mods) > 0 and all(m.startswith('model.visual.blocks.') for m in mods) and nz == nb and nb > 0
             and all(('visual.merger' in s or 'deepstack_merger_list' in s) for s in saved) and len(saved) > 0)
json.dump(out, open(os.path.join(ck, 'V_ADAPTER_CHECK.json'), 'w'), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if out['ok'] else 1)
