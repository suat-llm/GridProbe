"""gp1118: finalize + check a CPU-merged Kimi-VL Read checkpoint (Kimi analogue of ft-v11/finalize_merge_v12.py).
1. every non-weight file of the ORIGINAL base checkpoint is copied over the merged dir (swift's versions moved to _swift_export_meta/),
   so the eval model uses the original remote code (the training-only modeling patches are NOT in the merged model);
2. tensors: same names/shapes/dtypes as base; all language_model.* tensors bitwise equal to base (LM frozen); every LoRA-targeted
   vision linear (wqkv, wo, mlp.fc0, mlp.fc1) changed; multi_modal_projector.* changed; all other vision tensors bitwise equal.
usage: kimi_merge_check.py MERGED_DIR BASE_DIR -> MERGE_CHECK.json in MERGED_DIR (exit 1 if a check fails)"""
import hashlib, json, re, shutil, sys
from pathlib import Path
from safetensors import safe_open
M, B = Path(sys.argv[1]), Path(sys.argv[2])
aside = M / '_swift_export_meta'; aside.mkdir(exist_ok=True); moved = []
for p in M.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors') and p.name != 'model.safetensors.index.json' and p.name != 'MERGE_CHECK.json':
        if not (B / p.name).exists() or (B / p.name).read_bytes() != p.read_bytes(): shutil.move(str(p), str(aside / p.name)); moved.append(p.name)
for p in B.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors') and p.name != 'model.safetensors.index.json' and not p.name.endswith('.orig'):
        shutil.copy2(p, M / p.name)
def tensors(d):
    out = {}
    for f in sorted({v for v in json.loads((d / 'model.safetensors.index.json').read_text())['weight_map'].values()}) if (d / 'model.safetensors.index.json').exists() else [p.name for p in d.glob('*.safetensors')]:
        with safe_open(str(d / f), 'pt') as h:
            for k in h.keys(): out[k] = (d / f, k)
    return out
def load(ref):
    with safe_open(str(ref[0]), 'pt') as h: return h.get_tensor(ref[1])
tm, tb = tensors(M), tensors(B)
missing, extra = sorted(set(tb) - set(tm)), sorted(set(tm) - set(tb))  # swift does not save the rotary inv_freq buffers (vLLM recomputes/skips them)
chk = dict(names_equal=not extra and all(k.endswith('rotary_emb.inv_freq') for k in missing), missing_in_merged=len(missing), missing_all_rotary_inv_freq=all(k.endswith('rotary_emb.inv_freq') for k in missing), extra_in_merged=extra); lora = re.compile(r'^vision_tower\.encoder\.blocks\.\d+\.(wqkv|wo|mlp\.fc0|mlp\.fc1)\.weight$')
cnt = dict(lm_equal=0, lm_diff=0, lora_changed=0, lora_same=0, proj_changed=0, proj_same=0, other_vis_equal=0, other_vis_diff=0, shape_dtype_bad=0)
for k in sorted(set(tb) & set(tm)):
    a, b = load(tm[k]), load(tb[k])
    if a.shape != b.shape or a.dtype != b.dtype: cnt['shape_dtype_bad'] += 1; continue
    eq = bool((a == b).all())
    if k.startswith('language_model.'): cnt['lm_equal' if eq else 'lm_diff'] += 1
    elif lora.match(k): cnt['lora_same' if eq else 'lora_changed'] += 1
    elif k.startswith('multi_modal_projector.'): cnt['proj_same' if eq else 'proj_changed'] += 1
    else: cnt['other_vis_equal' if eq else 'other_vis_diff'] += 1
chk.update(cnt); chk['moved_to_swift_export_meta'] = moved
chk['ok'] = chk['names_equal'] and cnt['lm_diff'] == 0 and cnt['lora_same'] == 0 and cnt['lora_changed'] > 0 and cnt['proj_changed'] > 0 and cnt['other_vis_diff'] == 0 and cnt['shape_dtype_bad'] == 0
chk['weights_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(M.glob('*.safetensors'))}
(M / 'MERGE_CHECK.json').write_text(json.dumps(chk, indent=1)); print(json.dumps({k: v for k, v in chk.items() if k != 'weights_sha256'})); sys.exit(0 if chk['ok'] else 1)
