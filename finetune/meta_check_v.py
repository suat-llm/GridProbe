"""thinking-V pre-flight on the META device (no GPU, no weights): build Qwen3-VL-8B-Thinking from its config, apply the train_v.sh
LoRA config (peft, same regex / modules_to_save as swift passes), and count trainable parameters per region.
Pass: 0 trainable params in the language model (model.language_model.* and lm_head), LoRA only in model.visual.blocks (qkv/proj/fc1/fc2
of every block), full trainable copies only for visual.merger + deepstack_merger_list.{0,1,2}. Usage: meta_check_v.py OUT_JSON"""
import json, re, sys, collections, torch
from transformers import AutoConfig, Qwen3VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
MP = '/path/to/sokostate-bench/models/Qwen--Qwen3-VL-8B-Thinking/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b'
VIT_REGEX = r'^model\.visual\.blocks\.[0-9]+\.(attn\.(qkv|proj)|mlp\.linear_fc(1|2))$'
MTS = ['visual.merger', 'deepstack_merger_list.0', 'deepstack_merger_list.1', 'deepstack_merger_list.2']
cfg = AutoConfig.from_pretrained(MP, local_files_only=True)
with torch.device('meta'):
    m = Qwen3VLForConditionalGeneration._from_config(cfg, torch_dtype=torch.bfloat16)
names = [n for n, _ in m.named_modules()]
block0 = [n for n, mod in m.named_modules() if n.startswith('model.visual.blocks.0.') and isinstance(mod, torch.nn.Linear)]
targets = [n for n in names if re.fullmatch(VIT_REGEX, n)]
nblocks = len({n.split('.')[3] for n in names if n.startswith('model.visual.blocks.')})
for p in m.parameters(): p.requires_grad_(False)
pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=VIT_REGEX, modules_to_save=MTS))


def region(n):
    n = n.replace('base_model.model.', '', 1)
    if n.startswith('model.language_model.') or n.startswith('lm_head'): return 'language_model+lm_head'
    if n.startswith('model.visual.blocks.') and 'lora_' in n: return 'visual.blocks LoRA'
    if n.startswith('model.visual.blocks.'): return 'visual.blocks base'
    if '.modules_to_save.' in n and ('visual.merger' in n or 'deepstack_merger_list' in n): return 'merger/deepstack modules_to_save'
    if 'visual.merger' in n or 'deepstack_merger_list' in n: return 'merger/deepstack original (frozen copy)'
    if n.startswith('model.visual.'): return 'visual other (patch_embed/pos_embed)'
    return 'other'


tot, tr = collections.Counter(), collections.Counter(); tr_names = collections.Counter()
for n, p in pm.named_parameters():
    r = region(n); tot[r] += p.numel()
    if p.requires_grad: tr[r] += p.numel(); tr_names[r] += 1
lm_trainable = [n for n, p in pm.named_parameters() if p.requires_grad and region(n) == 'language_model+lm_head']
lora_outside = [n for n, p in pm.named_parameters() if 'lora_' in n and not n.replace('base_model.model.', '', 1).startswith('model.visual.blocks.')]
out = dict(vit_regex=VIT_REGEX, vit_blocks=nblocks, block0_linears=block0, lora_target_modules=len(targets), lora_targets_sample=targets[:4],
           params_total=dict(tot), params_trainable=dict(tr), trainable_tensors=dict(tr_names), trainable_total=sum(tr.values()),
           lm_trainable_params=sum(tr[k] for k in tr if k == 'language_model+lm_head'), lm_trainable_names=lm_trainable[:10], lora_outside_visual_blocks=lora_outside[:10])
out['ok'] = (out['lm_trainable_params'] == 0 and not lora_outside and len(targets) == 4 * nblocks and tr['visual.blocks LoRA'] > 0
             and tr['merger/deepstack modules_to_save'] > 0 and tr['other'] == 0 and tr['visual other (patch_embed/pos_embed)'] == 0)
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if out['ok'] else 1)
