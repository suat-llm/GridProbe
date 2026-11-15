"""Build the v0.11 post-fine-tuning eval config root formal-config-v11-ft (formal roots stay untouched).
Model entries are written by the formal builder code/scripts/build_model_config.py (same args as the formal
Qwen3-VL-8B-Thinking entry: vllm, TP2, max_model_len 36864, batch 256, gpu util 0.9, official sampling from the
checkpoint generation_config), then max_tokens_by_task E4=32768 (as the v0.11 A2 rerun of the base model) and FT
provenance are added and the fingerprint is recomputed exactly like the builder does."""
import json, hashlib, subprocess, sys
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); FT = R / 'ft-v11'
ROOT = R / 'formal-config-v11-ft'
PY = str(R / 'envs/vllm/bin/python')
BASE = json.loads((R / 'formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json').read_text())
V11 = json.loads((R / 'formal-config-v11/run-scope.json').read_text())
CK = {'A': FT / 'ckpt/thinking-A/checkpoint-1000', 'B': FT / 'ckpt/thinking-B/checkpoint-1250'}
DATA = {'A': 'image items (train_image, data-think)', 'B': 'text twin items (train_text, data-think)'}
if ROOT.exists(): sys.exit('EXISTS ' + str(ROOT))


def fp(cfg):
    c = {k: v for k, v in cfg.items() if k != 'fingerprint'}
    cfg['fingerprint'] = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return cfg


out = {}
for g in ('A', 'B'):
    mid = f'ft11/Qwen3-VL-8B-Thinking-{g}'; path = FT / f'merged/thinking-{g}'
    ckname = CK[g].name
    cmd = [PY, '-B', str(R / 'code/scripts/build_model_config.py'), '--config-root', str(ROOT), '--model-id', mid,
           '--hf-repo', BASE['hf_repo'], '--revision', f"{BASE['revision']}+ft11-{g}-{ckname}", '--path', str(path),
           '--backend', 'vllm', '--role', 'vlm', '--decode-kind', 'thinking', '--family-id', 'qwen3', '--gpus', '2',
           '--tensor-parallel', str(BASE['tensor_parallel_size']), '--max-model-len', str(BASE['max_model_len']),
           '--gpu-memory-utilization', str(BASE['gpu_memory_utilization']), '--batch-size', str(BASE['batch_size']),
           '--thinking-close', BASE['thinking_close'], '--env-python', BASE['env_python']]
    print(subprocess.check_output(cmd, text=True).strip())
    slug = mid.replace('/', '--').replace(':', '@'); p = ROOT / f'models/{slug}.json'
    cfg = json.loads(p.read_text())
    manifest = json.loads((path / 'MERGE_MANIFEST.json').read_text())
    cfg.update(max_tokens_by_task={'E4': 32768},
               ft=dict(base_model_id=BASE['model_id'], base_config=str(R / 'formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json'),
                       base_fingerprint=BASE['fingerprint'], adapter=str(CK[g]), group=g, train_data=DATA[g],
                       selection=str(CK[g].parent / 'BEST.json'), merge=manifest.get('method'),
                       merged_weights_sha256=manifest.get('weights_sha256'), merge_manifest=str(path / 'MERGE_MANIFEST.json')),
               v11_note=('v0.11 post-FT eval: merged LoRA (LM linear) + fully trained merger/deepstack mergers; decoding, TP, '
                         'max_model_len = formal Qwen3-VL-8B-Thinking; budgets E0 32768, E12/E3 16384, E4 32768 '
                         '(max_tokens_by_task, as the v0.11 A2 rerun of the base model; the formal base E4 image run used 16384).'))
    fp(cfg); p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
    same = {k: cfg[k] == BASE.get(k) for k in ('backend', 'model_role', 'decode_kind', 'dtype', 'tensor_parallel_size', 'max_model_len',
                                               'gpu_memory_utilization', 'batch_size', 'generation', 'thinking_close', 'chat_template_kwargs',
                                               'checkpoint_metadata_hashes', 'checkpoint_generation_config', 'environment', 'env_python')}
    out[mid] = dict(config=f'models/{slug}.json', sha256=hashlib.sha256(p.read_bytes()).hexdigest(), fingerprint=cfg['fingerprint'], same_as_formal=same)
scope = dict(purpose='v0.11 post-fine-tuning eval of Qwen3-VL-8B-Thinking (merged best checkpoints: A image ckpt-1000, B text ckpt-1250) on '
                     'E12 (all 10 conditions), E3, E4, E0 (img_warehouse_line + text); prompts, items and scoring unchanged (code-v11).',
             authorized_at='2026-10-31', **{k: V11[k] for k in ('runtime_enabled', 'explicit_user_resume', 'offline_passed', 'preflight_passed',
                                                                'deployment_verified', 'input_freeze', 'acceptance', 'validation')},
             stop_requested=False, user_stop=False, allowed_tasks=['E0', 'E12', 'E3', 'E4'], allowed_models=sorted(out),
             allowed_gpus=[0, 1, 2, 3, 4, 5, 6], output_root=str(R / 'code-v11/runs/v11-ft'),
             code_build_scope=V11['code_build_scope'], configs={m: dict(config=v['config'], sha256=v['sha256']) for m, v in out.items()},
             pause='Set stop_requested to true: every run re-checks this gate before each batch and stops before dispatching it.')
(ROOT / 'run-scope.json').write_text(json.dumps(scope, ensure_ascii=False, indent=1))
print(json.dumps(out, indent=1))
