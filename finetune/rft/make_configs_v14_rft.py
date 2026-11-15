"""v14 RFT config builder: put the BASE Qwen/Qwen3-VL-8B-Thinking into a NEW config root formal-config-v14-rft (output root
code-v11/runs/v14-rft) with the SAME procedure as make_configs_v12.py (formal builder code/scripts/build_model_config.py with the formal
base model's args) and the SAME per-task budget the v12 FT configs (R2) carry: max_tokens_by_task E4=32768 (E0 32768, E12/E3 16384 =
code defaults). Purpose: job 60-rft-consistency-E4base = apples-to-apples base rerun of E4 text_ruler through the R2 run path.
Existing roots are never modified. Usage: make_configs_v14_rft.py"""
import json, hashlib, subprocess, sys, time, fcntl
from pathlib import Path
R = Path('/path/to/gridprobe-workdir'); PY = str(R / 'envs/vllm/bin/python')
ROOT = R / 'formal-config-v14-rft'; OUTROOT = R / 'code-v11/runs/v14-rft'
BASE_P = R / 'formal-config/models/Qwen--Qwen3-VL-8B-Thinking.json'; R2_P = R / 'formal-config-v12-ft/models/ft11--Qwen3-VL-8B-Thinking-R2.json'
BASE = json.loads(BASE_P.read_text()); R2 = json.loads(R2_P.read_text()); V11 = json.loads((R / 'formal-config-v11/run-scope.json').read_text())
mid = BASE['model_id']
ROOT.mkdir(exist_ok=True); lockf = open(ROOT / '.lock', 'w'); fcntl.flock(lockf, fcntl.LOCK_EX)
slug = mid.replace('/', '--').replace(':', '@'); p = ROOT / f'models/{slug}.json'
if p.exists(): print('EXISTS', p); sys.exit(0)


def fp(cfg):
    c = {k: v for k, v in cfg.items() if k != 'fingerprint'}
    cfg['fingerprint'] = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return cfg


cmd = [PY, '-B', str(R / 'code/scripts/build_model_config.py'), '--config-root', str(ROOT), '--model-id', mid,
       '--hf-repo', BASE['hf_repo'], '--revision', BASE['revision'], '--path', BASE['model_path'],
       '--backend', 'vllm', '--role', 'vlm', '--decode-kind', 'thinking', '--family-id', 'qwen3', '--pairing-id', 'qwen3-8b-thinking',
       '--gpus', str(BASE.get('visible_gpu_count', BASE['tensor_parallel_size'])),
       '--tensor-parallel', str(BASE['tensor_parallel_size']), '--max-model-len', str(BASE['max_model_len']),
       '--gpu-memory-utilization', str(BASE['gpu_memory_utilization']), '--batch-size', str(BASE['batch_size']), '--env-python', BASE['env_python'],
       '--thinking-close', BASE['thinking_close']]
print(subprocess.check_output(cmd, text=True).strip())
cfg = json.loads(p.read_text())
cfg['max_tokens_by_task'] = dict(R2['max_tokens_by_task'])
cfg['v14_note'] = ('v14 RFT consistency: BASE Qwen3-VL-8B-Thinking with the R2 (v12-ft) budgets E0 32768, E12/E3 16384, E4 32768; '
                   'decoding, TP, max_model_len = formal. Built by ft-v11/rft/make_configs_v14_rft.py.')
fp(cfg); p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
keys = ('model_path', 'revision', 'backend', 'model_role', 'decode_kind', 'dtype', 'tensor_parallel_size', 'max_model_len', 'gpu_memory_utilization',
        'batch_size', 'generation', 'thinking_close', 'chat_template_kwargs', 'checkpoint_metadata_hashes', 'checkpoint_generation_config',
        'environment', 'env_python', 'visible_gpu_count')
same = {k: cfg.get(k) == BASE.get(k) for k in keys}
same_r2 = {k: cfg.get(k) == R2.get(k) for k in keys + ('max_tokens_by_task',) if k not in ('model_path', 'revision')}
sc_p = ROOT / 'run-scope.json'
if sc_p.exists():
    ts = time.strftime('%Y%m%dT%H%M%S', time.gmtime()); (ROOT / f'run-scope.json.pre-{slug}-{ts}').write_bytes(sc_p.read_bytes())
    scope = json.loads(sc_p.read_text())
else:
    scope = dict(purpose='v0.14 RFT (2026-11-02) [formal-config-v14-rft]: base Qwen3-VL-8B-Thinking rerun with the v12-ft (R2) budgets; prompts, '
                         'items, decoding and scoring unchanged (code-v11).', authorized_at='2026-11-02',
                 **{k: V11[k] for k in ('runtime_enabled', 'explicit_user_resume', 'offline_passed', 'preflight_passed', 'deployment_verified',
                                        'input_freeze', 'acceptance', 'validation')},
                 stop_requested=False, user_stop=False, allowed_tasks=['E0', 'E12', 'E3', 'E4'], allowed_models=[], allowed_gpus=[0, 1, 2, 3, 4, 5, 6, 7],
                 output_root=str(OUTROOT), code_build_scope=V11['code_build_scope'], configs={},
                 pause='Set stop_requested to true: every run re-checks this gate before each batch and stops before dispatching it.')
scope['allowed_models'] = sorted(set(scope['allowed_models']) | {mid})
scope['configs'][mid] = dict(config=f'models/{slug}.json', sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sc_p.write_text(json.dumps(scope, ensure_ascii=False, indent=1))
print(json.dumps({mid: dict(config=str(p), fingerprint=cfg['fingerprint'], same_as_formal=same, same_as_R2_except_weights=same_r2)}, indent=1))
sys.exit(0 if all(same.values()) and all(same_r2.values()) else 1)
