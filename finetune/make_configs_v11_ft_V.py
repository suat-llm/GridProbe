"""Add ft11/Qwen3-VL-8B-Thinking-V (vision-only FT: LM frozen, ViT LoRA + merger) to formal-config-v11-ft with the SAME procedure as
make_configs_v11_ft.py (formal builder code/scripts/build_model_config.py with the formal Qwen3-VL-8B-Thinking args, then
max_tokens_by_task E4=32768 + ft provenance, fingerprint recomputed). A/B entries are not touched. run-scope.json gets V added to
allowed_models/configs (previous version kept as run-scope.json.pre-V-<ts>). Usage: make_configs_v11_ft_V.py CKPT_DIR"""
import json, hashlib, shutil, subprocess, sys, time
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); FT = R / 'ft-v11'; ROOT = R / 'formal-config-v11-ft'
PY = str(R / 'envs/vllm/bin/python')
BASE = json.loads((R / 'formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json').read_text())
CK = Path(sys.argv[1]); g = 'V'; mid = f'ft11/Qwen3-VL-8B-Thinking-{g}'; path = FT / f'merged/thinking-{g}'
slug = mid.replace('/', '--').replace(':', '@'); p = ROOT / f'models/{slug}.json'
if p.exists(): sys.exit('EXISTS ' + str(p))
assert json.loads((path / 'MERGE_MANIFEST.json').read_text())['all_checks_pass'] and json.loads((path / 'V_LM_IDENTITY.json').read_text())['ok']


def fp(cfg):
    c = {k: v for k, v in cfg.items() if k != 'fingerprint'}
    cfg['fingerprint'] = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return cfg


cmd = [PY, '-B', str(R / 'code/scripts/build_model_config.py'), '--config-root', str(ROOT), '--model-id', mid,
       '--hf-repo', BASE['hf_repo'], '--revision', f"{BASE['revision']}+ft11-{g}-{CK.name}", '--path', str(path),
       '--backend', 'vllm', '--role', 'vlm', '--decode-kind', 'thinking', '--family-id', 'qwen3', '--gpus', '2',
       '--tensor-parallel', str(BASE['tensor_parallel_size']), '--max-model-len', str(BASE['max_model_len']),
       '--gpu-memory-utilization', str(BASE['gpu_memory_utilization']), '--batch-size', str(BASE['batch_size']),
       '--thinking-close', BASE['thinking_close'], '--env-python', BASE['env_python']]
print(subprocess.check_output(cmd, text=True).strip())
cfg = json.loads(p.read_text()); manifest = json.loads((path / 'MERGE_MANIFEST.json').read_text())
cfg.update(max_tokens_by_task={'E4': 32768},
           ft=dict(base_model_id=BASE['model_id'], base_config=str(R / 'formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json'),
                   base_fingerprint=BASE['fingerprint'], adapter=str(CK), group=g,
                   train_data='image items (train_image, data-think) = group A data; vision-only recipe (LM frozen)',
                   selection=str(CK.parent / 'BEST.json'), merge=manifest.get('method'),
                   merged_weights_sha256=manifest.get('weights_sha256'), merge_manifest=str(path / 'MERGE_MANIFEST.json'),
                   lm_identity_check=str(path / 'V_LM_IDENTITY.json')),
           v11_note=('v0.11 post-FT eval, variant V (user 10-31: freeze the language model, train only the vision side): merged ViT LoRA '
                     '(r16/a32 on visual.blocks qkv/proj/fc1/fc2) + fully trained merger/deepstack mergers; language model bitwise identical '
                     'to the base; decoding, TP, max_model_len = formal Qwen3-VL-8B-Thinking; budgets E0 32768, E12/E3 16384, E4 32768 '
                     '(max_tokens_by_task, as A/B).'))
fp(cfg); p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
same = {k: cfg[k] == BASE.get(k) for k in ('backend', 'model_role', 'decode_kind', 'dtype', 'tensor_parallel_size', 'max_model_len',
                                           'gpu_memory_utilization', 'batch_size', 'generation', 'thinking_close', 'chat_template_kwargs',
                                           'checkpoint_metadata_hashes', 'checkpoint_generation_config', 'environment', 'env_python')}
sc_p = ROOT / 'run-scope.json'; ts = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
shutil.copy2(sc_p, ROOT / f'run-scope.json.pre-V-{ts}')
scope = json.loads(sc_p.read_text())
scope['allowed_models'] = sorted(set(scope['allowed_models']) | {mid})
scope['configs'][mid] = dict(config=f'models/{slug}.json', sha256=hashlib.sha256(p.read_bytes()).hexdigest())
scope['purpose_V'] = (f'2026-10-31: added variant V (vision-only FT, merged best checkpoint {CK.name}) with the same tasks/prompts/items/scoring.')
sc_p.write_text(json.dumps(scope, ensure_ascii=False, indent=1))
print(json.dumps({mid: dict(config=f'models/{slug}.json', fingerprint=cfg['fingerprint'], same_as_formal=same)}, indent=1))
sys.exit(0 if all(same.values()) else 1)
