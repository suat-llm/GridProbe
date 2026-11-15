"""thinking-V merged model: explicit language-model identity check on top of finalize_merge.py (CPU).
Every tensor under model.language_model.* and lm_head.* must be bitwise identical to the base; LoRA-merged tensors must all be in
model.visual.blocks; changed tensors = ViT LoRA targets + merger/deepstack only. Usage: check_v_merge.py MERGED_DIR -> MERGED_DIR/V_LM_IDENTITY.json"""
import json, sys, torch
from pathlib import Path
from safetensors import safe_open
BASE = Path('/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b'); M = Path(sys.argv[1])


def index(d):
    return {k: d / f for k, f in json.loads((d / 'model.safetensors.index.json').read_text())['weight_map'].items()}


ib, im = index(BASE), index(M); lm_eq = lm_bad = 0; changed = []; bad_names = []
for k in sorted(ib):
    with safe_open(str(ib[k]), 'pt') as h: b = h.get_tensor(k)
    with safe_open(str(im[k]), 'pt') as h: m = h.get_tensor(k)
    same = b.dtype == m.dtype and b.shape == m.shape and torch.equal(b, m)
    if k.startswith('model.language_model.') or k.startswith('lm_head.'):
        if same: lm_eq += 1
        else: lm_bad += 1; bad_names.append(k)
    elif not same: changed.append(k)
man = json.loads((M / 'MERGE_MANIFEST.json').read_text())
unexpected = [k for k in changed if not (k.startswith('model.visual.blocks.') or 'visual.merger' in k or 'deepstack_merger_list' in k)]
out = dict(merged=str(M), tensors=len(ib), lm_tensors=lm_eq + lm_bad, lm_bitwise_equal=lm_eq, lm_differ=lm_bad, lm_differ_names=bad_names[:10],
           changed_non_lm=len(changed), changed_visual_blocks=sum(k.startswith('model.visual.blocks.') for k in changed),
           changed_merger=sum(('visual.merger' in k or 'deepstack_merger_list' in k) for k in changed), unexpected_changed=unexpected[:10],
           names_equal=set(ib) == set(im), finalize_all_checks_pass=man.get('all_checks_pass'))
out['ok'] = lm_bad == 0 and not unexpected and out['names_equal'] and bool(out['finalize_all_checks_pass'])
(M / 'V_LM_IDENTITY.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); sys.exit(0 if out['ok'] else 1)
